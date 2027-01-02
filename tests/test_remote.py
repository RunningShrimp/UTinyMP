"""远程目标：SSH 参数、探测解析与 CLI。不发真实网络请求（subprocess 被替换）。"""

from __future__ import annotations

import base64
import hashlib
import json
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import ftflow
from ftflow.adapters import container
from ftflow.cli.main import main
from ftflow.core import runtime_plan
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.deploy import remote


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    return tmp_path


def _options(argv: list[str]) -> list[str]:
    """取出 argv 里的 -o 选项值。"""
    return [argv[index + 1] for index, token in enumerate(argv) if token == "-o"]


def test_add_list_remove(workspace: Path) -> None:
    record = remote.add_remote(workspace, "lab", "10.0.0.5", "rs", 2222, "~/.ssh/id_ed25519")
    assert record["host"] == "10.0.0.5"
    assert record["key"].endswith(".ssh/id_ed25519")
    assert remote.list_remotes(workspace)["lab"]["port"] == 2222
    remote.remove_remote(workspace, "lab")
    assert remote.list_remotes(workspace) == {}


def test_duplicate_alias_rejected(workspace: Path) -> None:
    remote.add_remote(workspace, "lab", "h")
    with pytest.raises(FtwError):
        remote.add_remote(workspace, "lab", "h2")


def test_ssh_argv_has_batchmode_and_key(workspace: Path) -> None:
    target = {"host": "h", "user": "u", "port": 2200, "key": "/k"}
    argv = remote.ssh_argv(target, "uname -s")
    assert argv[0] == "ssh"
    assert "-o" in argv and "BatchMode=yes" in argv
    assert argv[argv.index("-p") + 1] == "2200"
    assert argv[argv.index("-i") + 1] == "/k"
    assert argv[-2] == "u@h" and argv[-1] == "uname -s"


def test_ssh_and_scp_share_the_same_options(workspace: Path) -> None:
    """ssh 与 scp 的选项必须一致：不能一个校验主机指纹、一个不校验。"""
    target = {"host": "h", "user": "u", "port": 2200, "key": "/k"}
    ssh = remote.ssh_argv(target, "uname -s")
    scp = remote.scp_argv(target, Path("/src/ftflow"), "~/.ftflow/agent/src/")
    assert _options(scp) == _options(ssh)
    # 主机公钥钉在平台自己的 known_hosts 上，默认只认已确认的指纹。
    assert "StrictHostKeyChecking=yes" in _options(scp)
    assert any(option.startswith("UserKnownHostsFile=") for option in _options(scp))
    assert "BatchMode=yes" in _options(scp)
    assert any(option.startswith("ConnectTimeout=") for option in _options(scp))


def test_accept_new_is_only_for_capturing_the_key() -> None:
    """accept-new 只在「抓一次公钥」时用；抓完要让人确认。"""
    target = {"host": "h", "user": "u", "port": 22, "key": None}
    argv = remote.ssh_argv(target, "true", accept_new=True)
    assert "StrictHostKeyChecking=accept-new" in _options(argv)
    assert "StrictHostKeyChecking=yes" in _options(remote.ssh_argv(target, "uname -s"))


def test_scp_remote_path_uses_tilde_form(workspace: Path) -> None:
    """OpenSSH 9 起 scp 默认走 SFTP：远端路径不走 shell，$HOME 不会被展开。"""
    target = {"host": "h", "user": "u", "port": 22, "key": None}
    argv = remote.scp_argv(target, Path("/src/ftflow"), "~/.ftflow/agent/src/")
    assert argv[-1] == "u@h:~/.ftflow/agent/src/"
    assert "$HOME" not in " ".join(argv)


def test_install_plan_falls_back_to_package_source(workspace: Path) -> None:
    """CLI 传进来的常常是 workspace：那里没有 src/ftflow，要回退到平台包自身。"""
    target = {"host": "h", "user": "u", "port": 22, "key": None}
    commands = remote.install_plan(target, workspace)
    package = Path(ftflow.__file__).resolve().parents[0]
    assert package.is_dir()
    assert str(package) in commands[1]
    assert "~/.ftflow/agent/src/" in commands[1]
    # 远端建目录走 shell：$HOME 双引号展开，其余路径由 shlex.quote 转义。
    assert '"$HOME"/.ftflow/agent/src' in commands[0]
    assert '"$HOME"/.ftflow/agent/bin' in commands[0]


def test_install_plan_honors_explicit_source_dir(workspace: Path) -> None:
    source = workspace / "platform"
    (source / "src" / "ftflow").mkdir(parents=True)
    target = {"host": "h", "user": "u", "port": 22, "key": None}
    commands = remote.install_plan(target, source)
    assert str(source / "src" / "ftflow") in commands[1]


def test_probe_parses_remote_output(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote.add_remote(workspace, "lab", "10.0.0.5")

    def fake_run(argv, **kwargs):
        return SimpleNamespace(returncode=0, stdout="Linux|Python 3.12.3|/usr/bin/nvidia-smi|yes\n",
                               stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    result = remote.probe(workspace, "lab")
    assert result["system"] == "Linux"
    assert result["python"] == "Python 3.12.3"
    assert result["gpu"] == "/usr/bin/nvidia-smi"
    # 只报目录是否存在，不宣称 agent 已装（本模块没有版本握手）。
    assert result["agent_dir_exists"] is True
    assert "agent" not in result


def test_probe_failure_is_actionable(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote.add_remote(workspace, "lab", "10.0.0.5")

    def fake_run(argv, **kwargs):
        return SimpleNamespace(returncode=255, stdout="", stderr="ssh: connect refused\n")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError) as caught:
        remote.probe(workspace, "lab")
    assert "connect refused" in caught.value.message
    assert "远程登录" in (caught.value.hint or "")


def test_probe_unreachable_uses_exit_code_13(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PRD §10.4：远程目标不可达是 13，不是默认的 2（配置错误）。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")

    def fake_run(argv, **kwargs):
        return SimpleNamespace(returncode=255, stdout="", stderr="ssh: connect refused\n")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError) as caught:
        remote.probe(workspace, "lab")
    assert caught.value.code == 13


def test_probe_host_key_failure_uses_exit_code_18(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PRD §10.4：主机指纹校验失败是 18。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")

    def fake_run(argv, **kwargs):
        return SimpleNamespace(returncode=255, stdout="",
                               stderr="Host key verification failed.\n")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError) as caught:
        remote.probe(workspace, "lab")
    assert caught.value.code == 18
    assert "指纹" in caught.value.message


def test_cli_remote_add_and_list(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["target", "add", "lab", "--host", "10.0.0.5", "--user", "rs"]) == 0
    assert main(["target", "list"]) == 0
    out = capsys.readouterr().out
    assert "rs@10.0.0.5:22" in out


def test_cli_remote_unknown_alias(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["target", "test", "nope"]) == 2
    assert "远程目标不存在" in capsys.readouterr().out


def test_state_file_shape(workspace: Path) -> None:
    remote.add_remote(workspace, "lab", "h")
    data = json.loads((workspace / "state" / "remotes.json").read_text(encoding="utf-8"))
    assert data["lab"]["host"] == "h"


def test_state_file_permissions_are_owner_only(workspace: Path) -> None:
    """登记文件里有私钥路径，权限收紧到 0600。"""
    remote.add_remote(workspace, "lab", "h", key="~/.ssh/id_ed25519")
    mode = (workspace / "state" / "remotes.json").stat().st_mode & 0o777
    assert mode == 0o600


# ---------------------------------------------------------------------------
# M5：部署、版本握手、状态
# ---------------------------------------------------------------------------

class FakeRemote:
    """按命令内容返回脚本化响应；argv 留下来断言装了哪些东西。"""

    def __init__(self, version: str = ftflow.__version__, linger: str = "no") -> None:
        self.version = version
        self.linger = linger
        # 远端 agent 自报的代码指纹：默认与本机一致，改了就代表远端跑的是旧代码。
        self.build = remote.local_build()
        # 远端镜像的 digest；空串表示远端还没这个镜像。
        self.image_digest = "sha256:" + "1" * 64
        # 远端能不能把 GPU 映射进容器：CDI 与显式绑定分开控。
        self.cdi_ok = True
        self.bind_ok = True
        self.calls: list[list[str]] = []
        self.running = False

    def __call__(self, argv, timeout=None):
        self.calls.append(argv)
        command = argv[-1]
        def done(out: str = "", rc: int = 0, err: str = ""):
            return SimpleNamespace(returncode=rc, stdout=out, stderr=err)
        if command.strip() == "uname -s":
            return done("Linux")
        if "podman image inspect" in command:
            return done(self.image_digest)
        if "podman build" in command:
            return done()
        if "podman run --rm --device" in command:
            if "nvidia.com/gpu" in command:
                if self.cdi_ok:
                    return done()
                return done("Error: setting up CDI devices: unresolvable CDI devices "
                            "nvidia.com/gpu=all", rc=125)
            if self.bind_ok:
                return done()
            return done("Error: cannot set up device /dev/nvidia0", rc=125)
        if "find /dev -maxdepth 1" in command:
            return done("/dev/nvidia-uvm\n/dev/nvidia-uvm-tools\n/dev/nvidia0\n/dev/nvidiactl\n")
        if "ls -1 /usr/lib" in command:
            return done("/usr/lib/x86_64-linux-gnu/libcuda.so.1\n"
                        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1\n")
        if 'echo "$HOME"' in command:
            return done("/home/rs")
        if "uname -s" in command:
            return done("Linux|x86_64|5000000|/usr/bin/podman|/usr/bin/nvidia-smi")
        if "for p in python3.13" in command:
            return done("python3.12|3.12.3")
        if "systemctl --user show-environment" in command:
            return done("yes")
        if "loginctl show-user" in command:
            return done(self.linger)
        if "getSockname" in command or "get sockname" in command:
            return done("41234")
        if "socket" in command and "print" in command:
            return done("41234")
        if "systemctl --user daemon-reload" in command:
            return done()
        if "systemctl --user enable --now" in command:
            self.running = True
            return done()
        if "systemctl --user show -p MainPID" in command:
            return done("4321")
        if "systemctl --user is-active" in command:
            return done("active" if self.running else "inactive")
        if "systemctl --user stop" in command:
            self.running = False
            return done()
        if command.startswith("mkdir -p"):
            return done()
        if argv[0] == "scp":
            return done()
        if command.startswith("printf '%s'"):
            return done()
        if "--version" in command:
            return done(json.dumps({"version": self.version, "python": "3.12.3"}))
        if "--status" in command:
            if not self.running:
                return done(json.dumps({"running": False, "pid": 0, "port": 0}))
            return done(json.dumps({"running": True, "pid": 4321, "port": 41234,
                                    "version": self.version, "build": self.build}))
        # 健康检查命令（remote._health_ok 的内嵌远端代码）：新实现走 http.client。
        if "http.client" in command and "/health" in command:
            return done('{"ok": true, "version": "0.1.0"}')
        if "urllib.request" in command:
            return done('{"ok": true, "version": "0.1.0"}')
        if "nohup" in command:
            self.running = True
            return done("4321")
        if command.startswith("kill"):
            self.running = False
            return done()
        return done()


def test_launcher_script_pins_pythonpath_and_python() -> None:
    script = remote.launcher_script("/usr/bin/python3.12")
    assert 'PYTHONPATH="$HOME/.ftflow/agent/src"' in script
    assert "exec /usr/bin/python3.12 -m ftflow.deploy.remote_agent" in script
    assert "--state" in script


def _pin_remote(
    workspace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alias: str,
    host: str = "10.0.0.5",
) -> Path:
    """将目标主机指纹钉进临时 known_hosts 与 remotes.json，供已确认连接用例复用。"""
    known = tmp_path / "known_hosts"
    line = KEY_LINE.replace("10.0.0.5", host, 1)
    known.write_text(line + "\n", encoding="utf-8")
    monkeypatch.setattr(remote, "_known_hosts_path", lambda: known)
    data = remote._read(workspace)
    data[alias]["fingerprint"] = remote.fingerprint_of(line)
    remote._write(workspace, data)
    return known


def test_deploy_installs_handshakes_and_starts(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    fake = FakeRemote()
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    result = remote.deploy(workspace, "gpu")
    assert result["status"] == "ready"
    assert result["action"] == "started"
    assert result["port"] == 41234
    assert result["python"] == "python3.12"
    assert result["preflight"]["runtime"] == "/usr/bin/podman"
    record = remote.list_remotes(workspace)["gpu"]
    assert record["status"] == "ready" and record["version"] == ftflow.__version__
    # 回归：agent 端口不能覆盖 SSH 端口，否则下一次 ssh 会连到 HTTP 端口上。
    assert record["port"] == 22 and record["agent_port"] == 41234
    joined = "\n".join(" ".join(call) for call in fake.calls)
    assert "scp" in joined and "~/.ftflow/agent/src.new/" in joined
    assert "nohup" in joined and "--serve" in joined


def test_deploy_rejects_version_mismatch(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    monkeypatch.setattr("ftflow.deploy.remote._run", FakeRemote(version="9.9.9"))
    with pytest.raises(FtwError) as caught:
        remote.deploy(workspace, "gpu")
    assert caught.value.code == 18
    assert "版本不匹配" in caught.value.message


def test_deploy_rejects_small_disk(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")

    def fake_run(argv, timeout=None):
        return SimpleNamespace(returncode=0, stdout="Linux|x86_64|1024|none|none", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError) as caught:
        remote.deploy(workspace, "gpu")
    assert caught.value.code == 10


def test_status_not_installed_is_not_an_error(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")

    def fake_run(argv, timeout=None):
        return SimpleNamespace(returncode=127, stdout="", stderr="sh: ftflow-agent: not found")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    payload = remote.status(workspace, "gpu")
    assert payload["running"] is False and payload["installed"] is False


def test_systemd_unit_pins_python_and_port() -> None:
    unit = remote.systemd_unit("/usr/bin/python3.12", 43210)
    assert "ExecStart=/usr/bin/python3.12 -m ftflow.deploy.remote_agent" in unit
    assert "--port 43210" in unit
    assert "Environment=PYTHONPATH=%h/.ftflow/agent/src" in unit
    assert "KillMode=process\n" in unit
    assert "WantedBy=default.target" in unit


def test_deploy_forced_systemd_writes_unit_and_enables(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    fake = FakeRemote()
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    result = remote.deploy(workspace, "gpu", unit="systemd")
    assert result["unit"] == "systemd" and result["status"] == "ready"
    joined = [" ".join(argv) for argv in fake.calls]
    assert any("systemctl --user enable --now ftflow-agent.service" in c for c in joined)
    record = remote.list_remotes(workspace)["gpu"]
    assert record["unit"] == "systemd"


def test_deploy_auto_falls_back_to_nohup_without_linger(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    fake = FakeRemote(linger="no")
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    result = remote.deploy(workspace, "gpu", unit="auto")
    assert result["unit"] == "nohup"
    joined = [" ".join(argv) for argv in fake.calls]
    assert not any("systemctl --user enable --now" in c for c in joined)


def test_unchanged_fast_path_respects_running_unit(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """记录说 systemd、实际在跑 nohup 时不能因为版本一致就跳过安装。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    data = remote._read(workspace)
    data["gpu"].update({"unit": "systemd", "agent_port": 41234,
                        "version": ftflow.__version__, "status": "ready"})
    remote._write(workspace, data)
    fake = FakeRemote()
    fake.running = True
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    result = remote.deploy(workspace, "gpu", unit="nohup")
    assert result["action"] == "started" and result["unit"] == "nohup"


def test_deploy_keeps_the_agent_when_the_code_matches(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端 agent 的代码指纹和本机一样：不重启。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    fake = FakeRemote()
    fake.running = True
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    result = remote.deploy(workspace, "gpu")
    assert result["action"] == "unchanged"


def test_status_reports_the_real_unit_not_the_recorded_one(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """登记里没写 unit，但 systemd 明明在管：status 要说实话。

    照登记判断会把 systemd 管的 agent 当成 nohup 杀掉再降级——真机上就这么
    把远端 agent 从 systemd 降成了 nohup。
    """
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    fake = FakeRemote()
    fake.running = True
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    payload = remote.status(workspace, "gpu")
    assert payload["unit"] == "systemd"


def test_deploy_does_not_downgrade_a_systemd_agent(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """auto 不该把 systemd 管的 agent 降级成 nohup。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    fake = FakeRemote(linger="no")
    fake.running = True
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    result = remote.deploy(workspace, "gpu", unit="auto")
    assert result["unit"] == "systemd"


def test_deploy_restarts_an_agent_running_stale_code(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """版本号一样但代码不同：远端跑的是旧 agent，必须重启换新的。

    版本号在开发周期里一直不变，只比版本号发现不了这种漂移——真机实测就是这么
    踩到的：deploy 说「unchanged」，派发时老 agent 没有任务接口，POST 直接 501。
    """
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    fake = FakeRemote()
    fake.running = True
    fake.build = "0000000000000000"  # 远端跑的是另一份代码
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    result = remote.deploy(workspace, "gpu")
    assert result["action"] == "started"


# ---------------------------------------------------------------------------
# M5：远端容器（镜像在目标机上构建、digest 钉死、CDI 按远端算）
# ---------------------------------------------------------------------------


def test_remote_image_digest_is_empty_when_the_image_is_missing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端没有这个镜像时返回空串，不当成失败。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    fake.image_digest = ""
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    target = remote.get_remote(workspace, "gpu")
    assert remote.remote_image_digest(target, "ftflow-runtime:0.1") == ""


def test_build_remote_image_syncs_the_context_and_builds(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """镜像在目标机上构建：控制面与远端架构不同，搬不过去。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    digest = remote.build_remote_image(remote.get_remote(workspace, "gpu"),
                                       "ftflow-runtime:0.1")

    assert digest == fake.image_digest
    joined = [" ".join(call) for call in fake.calls]
    assert any("podman build -t ftflow-runtime:0.1" in c for c in joined)
    assert any("scp" in c and "build/" in c for c in joined)
    # Dockerfile 按镜像 tag 选：ftflow-runtime 用数据段那张。
    assert any("ftflow-runtime.Dockerfile" in c for c in joined)


def test_build_remote_image_picks_the_training_dockerfile(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """换训练镜像就换 Dockerfile：镜像名 ftflow-train → ftflow-train.Dockerfile。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    remote.build_remote_image(remote.get_remote(workspace, "gpu"), "ftflow-train:0.1")

    joined = [" ".join(call) for call in fake.calls]
    assert any("podman build -t ftflow-train:0.1" in c for c in joined)
    assert any("ftflow-train.Dockerfile" in c for c in joined)


def test_ensure_remote_image_refuses_a_digest_mismatch(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端镜像与 Spec 钉的不一致就退 18：跑的就是校验过的那个镜像。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    fake.image_digest = "sha256:" + "2" * 64
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    with pytest.raises(FtwError) as caught:
        remote.ensure_remote_image(remote.get_remote(workspace, "gpu"),
                                   "ftflow-runtime:0.1", "sha256:" + "1" * 64)

    assert caught.value.code == 18
    assert "digest" in caught.value.message


def test_ensure_remote_image_builds_when_missing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端没有镜像就现场构建，构建完的 digest 对得上就放行。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    fake.image_digest = ""
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    calls: list[list[str]] = []
    original = fake.__call__

    def fake_run(argv, timeout=None):
        calls.append(argv)
        if any("podman build" in " ".join(argv) for argv in calls):
            fake.image_digest = "sha256:" + "3" * 64
        return original(argv, timeout=timeout)

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    digest = remote.ensure_remote_image(remote.get_remote(workspace, "gpu"),
                                        "ftflow-runtime:0.1")

    assert digest == "sha256:" + "3" * 64
    assert any("podman build" in " ".join(argv) for argv in calls)


def test_gpu_plan_prefers_cdi(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CDI 能用就用 CDI（ADR-0002 的首选）。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    args = remote.gpu_plan(remote.get_remote(workspace, "gpu"), "ftflow-runtime:0.1", "all")

    assert args[:2] == ["--device", "nvidia.com/gpu=all"]
    # podman 5.7 默认不搜家目录：规格目录要显式指明，否则 CDI 解析不了（实测）。
    assert "--cdi-spec-dir" in args and "/home/rs/.cdi" in args
    # 探针也得带这个参数：否则 CDI 明明可用也会被判成不通，白白退到显式绑定。
    assert any("--cdi-spec-dir /home/rs/.cdi" in " ".join(call) for call in fake.calls)


def test_gpu_plan_falls_back_to_explicit_binds(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CDI 不通就退到显式设备绑定：设备节点与驱动库都从宿主挂进去。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    fake.cdi_ok = False
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    args = remote.gpu_plan(remote.get_remote(workspace, "gpu"), "ftflow-runtime:0.1", "all")

    assert "--device" in args and "/dev/nvidia0" in args
    lib = "/usr/lib/x86_64-linux-gnu/libcuda.so.1"
    assert f"{lib}:{lib}:ro" in args
    assert "nvidia.com/gpu" not in " ".join(args)


def test_gpu_plan_refuses_when_both_fail(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """两种映射都不通就退 10：别让训练静悄悄退回 CPU 跑完。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    fake.cdi_ok = False
    fake.bind_ok = False
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    with pytest.raises(FtwError) as caught:
        remote.gpu_plan(remote.get_remote(workspace, "gpu"), "ftflow-runtime:0.1", "all")

    assert caught.value.code == 10
    assert "CDI" in caught.value.message


def test_gpu_plan_is_empty_without_gpu_requested(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gpu=none 就不探：没有 GPU 要映射。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    fake.cdi_ok = False
    fake.bind_ok = False
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    assert remote.gpu_plan(remote.get_remote(workspace, "gpu"), "ftflow-runtime:0.1", "none") == []


def test_ensure_remote_cache_creates_the_mount_source(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """容器挂载源要先存在：podman 不建不存在的挂载源，会退 125。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    fake = FakeRemote()
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    path = remote.ensure_remote_cache(remote.get_remote(workspace, "gpu"))

    assert path == "/home/rs/.ftflow/cache"
    assert any("mkdir -p" in " ".join(call) and path in " ".join(call) for call in fake.calls)


def test_container_train_argv_mounts_the_remote_run_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """容器命令：挂远端运行目录与模型缓存，配方走容器内路径。"""
    fake = FakeRemote()
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)
    job_id = "job-20260101-120000-abcd"
    argv = remote.container_train_argv(
        {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None},
        job_id, "experiments/exp-001/recipe.yaml",
        "ftflow-runtime:0.1", ["--device", "nvidia.com/gpu=all"])

    assert argv[0:4] == ["podman", "run", "--name", f"ftflow-{job_id}"]
    assert f"/home/rs/.ftflow/runs/{job_id}:/work" in argv
    # 模型缓存得落在挂进来的目录：容器里 HOME 不可写。
    assert "/home/rs/.ftflow/cache:/cache" in argv
    assert "MODELSCOPE_CACHE=/cache/modelscope" in argv
    assert "--device" in argv and "nvidia.com/gpu=all" in argv
    assert "ftflow-runtime:0.1" in argv
    assert "/work/experiments/exp-001/recipe.yaml" in argv


def test_gpu_args_gives_no_device_on_a_non_linux_host() -> None:
    """远端不是 Linux 就不给 GPU（ADR-0002 的规则按跑容器的那台机算）。"""
    assert container.gpu_args("all", host_is_linux=False) == []
    assert container.gpu_args("all", host_is_linux=True) == ["--device", "nvidia.com/gpu=all"]


def test_gpu_args_points_podman_at_the_cdi_spec_dir() -> None:
    """规格目录要显式指给 podman：它默认不搜 ~/.cdi（podman 5.7 实测）。"""
    args = container.gpu_args("all", host_is_linux=True, cdi_spec_dir="/home/rs/.cdi")
    assert args == ["--device", "nvidia.com/gpu=all",
                    "--cdi-spec-dir", "/home/rs/.cdi"]


# ---------------------------------------------------------------------------
# M5：任务派发与回收
# ---------------------------------------------------------------------------


def _fake_scp(calls: list[list[str]], payload: bytes = b"payload"):
    """假的 _run：记录调用；scp 拉回时把内容写到本地。"""

    def fake_run(argv, timeout=None):
        calls.append(argv)
        if argv[0] == "scp" and len(argv) > 1 and argv[1].startswith("-"):
            pass
        if argv[0] == "scp" and ":" in argv[-2]:
            local = Path(argv[-1])
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(payload)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return fake_run


def test_sync_project_keeps_relative_layout(tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """同步后远端目录结构与本地一致：数据集还得在 datasets/ 下面。"""
    project = tmp_path / "proj"
    (project / "datasets" / "processed" / "v001").mkdir(parents=True)
    (project / "train").mkdir()
    (project / "experiments" / "exp-001").mkdir(parents=True)
    (project / "project.yaml").write_text("x", encoding="utf-8")
    calls: list[list[str]] = []
    monkeypatch.setattr("ftflow.deploy.remote._run", _fake_scp(calls))

    synced = remote.sync_project(
        {"host": "h", "user": "u", "port": 22, "key": None},
        project, "job-1", extra=("experiments/exp-001",),
    )

    assert "datasets/processed" in synced and "experiments/exp-001" in synced
    destinations = [argv[-1] for argv in calls if argv[0] == "scp"]
    assert any(item.endswith("~/.ftflow/runs/job-1/") for item in destinations)
    assert any(item.endswith("~/.ftflow/runs/job-1/datasets/") for item in destinations)
    assert any(item.endswith("~/.ftflow/runs/job-1/experiments/") for item in destinations)
    # 远端建目录走 shell：$HOME 要展开，不能被单引号钉住；其余路径由 shlex.quote 转义。
    mkdirs = [argv[-1] for argv in calls if argv[-1].startswith("mkdir -p")]
    assert any('"$HOME"/.ftflow/runs/job-1/datasets' in command for command in mkdirs)


def test_fetch_artifacts_keeps_existing_and_fetches_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缺的重传、有的不覆盖：产物不能被远端版本悄悄顶掉（AGENTS §2.3 #1）。"""
    calls: list[list[str]] = []
    monkeypatch.setattr("ftflow.deploy.remote._run", _fake_scp(calls))
    import hashlib

    digest = hashlib.sha256(b"payload").hexdigest()
    project = tmp_path / "proj"
    project.mkdir()
    (project / "artifacts").mkdir()
    (project / "artifacts" / "old.txt").write_text("keep", encoding="utf-8")
    files = [
        {"path": "artifacts/old.txt", "sha256": digest, "size": 7},
        {"path": "artifacts/new.txt", "sha256": digest, "size": 7},
    ]

    results = remote.fetch_artifacts(
        {"host": "h", "user": "u", "port": 22, "key": None}, "job-1", project, files
    )

    by_path = {row["path"]: row["status"] for row in results}
    assert by_path["artifacts/old.txt"] == "conflict"
    assert by_path["artifacts/new.txt"] == "ok"
    assert (project / "artifacts" / "old.txt").read_text(encoding="utf-8") == "keep"
    assert (project / "artifacts" / "new.txt").read_text(encoding="utf-8") == "payload"


def test_fetch_artifacts_skips_matching_file(tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """哈希一致说明已经到位：不重复拉。"""
    import hashlib

    calls: list[list[str]] = []
    monkeypatch.setattr("ftflow.deploy.remote._run", _fake_scp(calls))
    project = tmp_path / "proj"
    (project / "artifacts").mkdir(parents=True)
    (project / "artifacts" / "a.bin").write_bytes(b"payload")
    digest = hashlib.sha256(b"payload").hexdigest()

    results = remote.fetch_artifacts(
        {"host": "h", "user": "u", "port": 22, "key": None}, "job-1", project,
        [{"path": "artifacts/a.bin", "sha256": digest, "size": 7}],
    )

    assert results[0]["status"] == "skipped"
    assert not [argv for argv in calls if argv[0] == "scp"]


def test_agent_call_goes_through_remote_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """agent 只绑 127.0.0.1：用远端自己的 python 打过去，不开隧道。"""
    calls: list[list[str]] = []

    def fake_run(argv, timeout=None):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout='{"id": "job-1"}', stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    payload = remote.dispatch_job(
        {"host": "h", "user": "u", "port": 22, "key": None, "agent_port": 41000,
         "python": "python3.12"},
        {"id": "job-1", "command": ["python3", "train/train.py"]},
    )

    assert payload["id"] == "job-1"
    command = calls[0][-1]
    # 健康检查/调用脚本统一走 http.client + 字面量回环主机（安全加固后的口径）。
    assert "python3.12" in command and "http.client.HTTPConnection" in command
    assert "127.0.0.1" in command and "41000" in command and "'/jobs'" in command


def test_job_log_query_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """日志接口要带 ?tail=N：路径白名单不能把合法 query 一起拒掉。"""
    calls: list[list[str]] = []

    def fake_run(argv, timeout=None):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout='{"log": "epoch 1"}', stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    text = remote.job_log(
        {"host": "h", "user": "u", "port": 22, "key": None, "agent_port": 41000},
        "job-1",
        tail=2000,
    )

    assert text == "epoch 1"
    assert "'/jobs/job-1/log?tail=2000'" in calls[0][-1]


def test_agent_call_rejects_arbitrary_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """query 只放行 tail=<数字>；其它参数不许拼进远端命令行。"""

    def fake_run(argv, timeout=None):  # pragma: no cover - 不该被调用
        raise AssertionError("非法 query 不应发 ssh")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError) as caught:
        remote.agent_call(
            {"host": "h", "user": "u", "port": 22, "key": None, "agent_port": 41000},
            "GET",
            "/jobs/job-1/log?tail=10&x=1",
        )
    assert caught.value.code == remote.EXIT_CONFIG


@pytest.mark.parametrize("kind", ["dotdot", "absolute", "symlink"])
def test_fetch_artifacts_refuses_manifest_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """远端 manifest 的 path 不可信：.. / 绝对路径 / 工程内符号链接指向外部都拒。

    三种写法分别命中词法拒绝、绝对路径拒绝、resolve 后工程根归属拒绝
    （review QA P1-2 补的两类：绝对路径与工程内符号链接）。
    """
    project = tmp_path / "proj"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    escaped = outside / "escaped.bin"
    # 工程内放一条指向工程外的符号链接，manifest 从它穿出去。
    (project / "link").symlink_to(outside, target_is_directory=True)
    path = {
        "dotdot": "../outside/escaped.bin",
        "absolute": str(escaped),
        "symlink": "link/escaped.bin",
    }[kind]

    def fake_run(argv, timeout=None):  # pragma: no cover - 不该被调用
        raise AssertionError("非法 manifest 不应发起 scp")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError) as caught:
        remote.fetch_artifacts(
            {"host": "h", "user": "u", "port": 22, "key": None},
            "job-1",
            project,
            [{"path": path, "sha256": "0" * 64}],
        )
    assert caught.value.code == remote.EXIT_CONFIG
    assert not escaped.exists()


def test_agent_call_without_port_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FtwError) as caught:
        remote.job_status({"host": "h", "user": "u", "port": 22, "key": None}, "job-1")
    assert caught.value.code == 13


def test_remote_run_dir_rejects_injected_job_id() -> None:
    """任务 id 会进远端路径与 shell 命令：外来字符直接拒。"""
    with pytest.raises(FtwError):
        remote.remote_run_dir("job-1; rm -rf /")
    assert remote.remote_run_dir("job-20260101-120000-abcd").endswith("job-20260101-120000-abcd")


# ---------------------------------------------------------------------------
# M5：主机指纹钉死与确认（US-DEPLOY-001）
# ---------------------------------------------------------------------------

KEY_LINE = "10.0.0.5 ssh-ed25519 c3NoLWVkMjU1MTktdGVzdC1rZXktbWF0ZXJpYWwtMzJieXRlcw=="


def _host_key_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str = KEY_LINE) -> Path:
    """known_hosts 指到临时文件；假的 _run 按实际 UserKnownHostsFile 写入主机公钥。"""
    known = tmp_path / "known_hosts"
    monkeypatch.setattr(remote, "_known_hosts_path", lambda: known)

    def fake_run(argv, timeout=None):
        opts = _options(argv)
        if "StrictHostKeyChecking=accept-new" in opts:
            kh_opt = next(opt for opt in opts if opt.startswith("UserKnownHostsFile="))
            target_kh = Path(kh_opt.split("=", 1)[1])
            target_kh.parent.mkdir(parents=True, exist_ok=True)
            target_kh.write_text(line + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="Linux\n", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    return known


def test_fingerprint_uses_openssh_sha256_format() -> None:
    """指纹格式跟 ssh-keygen -lf 一致：SHA256:前缀 + base64 无填充。"""
    fingerprint = remote.fingerprint_of(KEY_LINE)
    raw = base64.b64decode(KEY_LINE.split()[2])
    expected = "SHA256:" + base64.b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
    assert fingerprint == expected
    assert fingerprint.startswith("SHA256:")
    assert "=" not in fingerprint


def test_first_connect_asks_to_confirm_the_fingerprint(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """首次连接要人确认指纹：不给 --accept-new-host-key 就不连，且绝不污染 known_hosts。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")
    known = _host_key_env(monkeypatch, tmp_path)

    with pytest.raises(FtwError) as caught:
        remote.ensure_host_key(workspace, "lab")

    assert caught.value.code == 18
    assert "SHA256:" in caught.value.message
    assert "--accept-new-host-key" in (caught.value.hint or "")
    # 还没确认：登记里没有指纹，平台 known_hosts 也不含该主机行（SEC-03）。
    assert "fingerprint" not in remote.list_remotes(workspace)["lab"]
    assert not known.exists() or "10.0.0.5" not in known.read_text(encoding="utf-8")


def test_accept_new_records_the_fingerprint(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """确认过的指纹写进目标登记，并原子写入平台 known_hosts（0600）。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")
    known = _host_key_env(monkeypatch, tmp_path)

    fingerprint = remote.ensure_host_key(workspace, "lab", accept_new=True)

    record = remote.list_remotes(workspace)["lab"]
    assert record["fingerprint"] == fingerprint
    assert fingerprint.startswith("SHA256:")
    assert KEY_LINE in known.read_text(encoding="utf-8")
    assert (known.stat().st_mode & 0o777) == 0o600


def test_known_fingerprint_passes_without_connecting(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """指纹对得上就直接走，不重新抓。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")
    known = _host_key_env(monkeypatch, tmp_path)
    known.write_text(KEY_LINE + "\n", encoding="utf-8")
    fingerprint = remote.fingerprint_of(KEY_LINE)
    data = remote._read(workspace)
    data["lab"]["fingerprint"] = fingerprint
    remote._write(workspace, data)

    assert remote.ensure_host_key(workspace, "lab") == fingerprint


def test_recognised_fingerprint_survives_a_wiped_known_hosts(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """known_hosts 被清掉但登记里的指纹没变：不必再让人确认一次。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")
    _host_key_env(monkeypatch, tmp_path)
    fingerprint = remote.fingerprint_of(KEY_LINE)
    data = remote._read(workspace)
    data["lab"]["fingerprint"] = fingerprint
    remote._write(workspace, data)

    # known_hosts 是空的，只能重新抓；抓到的还是同一把钥匙 → 放行。
    assert remote.ensure_host_key(workspace, "lab") == fingerprint


def test_wiped_known_hosts_still_refuses_a_swapped_host(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """known_hosts 被清掉也不能放松：主机换了照样退 18。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")
    _host_key_env(monkeypatch, tmp_path, line=KEY_LINE.replace("c3No", "d3Ro"))
    data = remote._read(workspace)
    data["lab"]["fingerprint"] = remote.fingerprint_of(KEY_LINE)
    remote._write(workspace, data)

    with pytest.raises(FtwError) as caught:
        remote.ensure_host_key(workspace, "lab")

    assert caught.value.code == 18
    assert "指纹变了" in caught.value.message


def test_changed_fingerprint_is_refused(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """指纹变了要拒：换机器是人的决定，平台不自己改记录。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")
    known = _host_key_env(monkeypatch, tmp_path)
    known.write_text(KEY_LINE + "\n", encoding="utf-8")
    data = remote._read(workspace)
    data["lab"]["fingerprint"] = "SHA256:0000000000000000000000000000000000000000000"
    remote._write(workspace, data)

    with pytest.raises(FtwError) as caught:
        remote.ensure_host_key(workspace, "lab")

    assert caught.value.code == 18
    assert "指纹变了" in caught.value.message


def test_unreadable_host_key_line_says_so(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """公钥行读不懂就说读不懂：别报「指纹变了」把人引到错误的排查方向。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")
    known = _host_key_env(monkeypatch, tmp_path)
    known.write_text("10.0.0.5 ssh-ed25519 not-base64\n", encoding="utf-8")
    data = remote._read(workspace)
    data["lab"]["fingerprint"] = "SHA256:0000000000000000000000000000000000000000000"
    remote._write(workspace, data)

    with pytest.raises(FtwError) as caught:
        remote.ensure_host_key(workspace, "lab")

    assert caught.value.code == 18
    assert "看不懂" in caught.value.message


def test_cli_target_test_asks_for_confirmation(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI 走同一条确认流程：没确认过就退 18。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")
    _host_key_env(monkeypatch, tmp_path)

    assert main(["target", "test", "lab"]) == 18

    assert "SHA256:" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 纵深防御：gpu 值进远端 shell 前必须被 quote（Spec pattern 之外的第二层）
# ---------------------------------------------------------------------------


def test_remote_gpu_devices_quotes_the_pattern(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-13：gpu 值按设备拆分并逐个 shlex.quote，引号 breakout 拼不出第二条命令。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    target = remote.get_remote(workspace, "gpu")
    seen: list[list[str]] = []

    def fake_run(argv, timeout=None):
        seen.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)

    evil = "0'; rm -rf /"
    remote.remote_gpu_devices(target, evil)

    command = seen[0][-1]
    # 构造性断言：恶意 gpu 值作为单个 -name 参数被 shlex.quote，引号 breakout 不成立。
    assert f"-name {shlex.quote(f'nvidia{evil}')}" in command
    assert r"\(" in command and r"\)" in command
    assert "-o -name nvidiactl" in command
    assert "-o -name nvidia-uvm" in command
    assert "-o -name nvidia-uvm-tools" in command


def test_remote_gpu_devices_all_stays_unquoted(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """正常值不被 quote 改坏：gpu=all 的探测命令与既有行为一致。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    target = remote.get_remote(workspace, "gpu")
    seen: list[list[str]] = []

    def fake_run(argv, timeout=None):
        seen.append(argv)
        return SimpleNamespace(returncode=0, stdout="/dev/nvidia0\n", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    assert remote.remote_gpu_devices(target, "all") == ["/dev/nvidia0"]
    # shlex.quote 对 * 会加引号，与旧实现手工加的引号等价。
    assert f"-name {shlex.quote('nvidia*')}" in seen[0][-1]


def test_gpu_probe_quotes_device_args(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CDI 探测命令：device_args 逐个 quote，含引号的 gpu 值拼不出第二条命令。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    target = remote.get_remote(workspace, "gpu")
    seen: list[list[str]] = []

    def fake_run(argv, timeout=None):
        seen.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    evil_arg = "nvidia.com/gpu=0'; rm -rf /"
    remote._gpu_probe(target, "ftflow-train:0.1", ["--device", evil_arg])

    command = seen[0][-1]
    assert f"--device {shlex.quote(evil_arg)}" in command
    assert shlex.quote("ftflow-train:0.1") in command


# ---------------------------------------------------------------------------
# systemd unit 与登记文件的纵深
# ---------------------------------------------------------------------------


def test_systemd_unit_quotes_python_path() -> None:
    """python 路径带空格也不被 ExecStart 拆散：API pattern 之外的第二层。"""
    unit = remote.systemd_unit("/opt/my tools/python3.12", 43210)
    assert "ExecStart='/opt/my tools/python3.12' -m ftflow.deploy.remote_agent" in unit


def test_corrupt_remotes_file_raises_config_error(workspace: Path) -> None:
    """损坏的登记文件要报可定位的 FtwError（退 2），不许裸抛 JSONDecodeError。"""
    path = workspace / "state" / "remotes.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(FtwError) as caught:
        remote.list_remotes(workspace)
    assert caught.value.code == 2
    assert "remotes.json" in caught.value.message
    assert "remotes.json" in (caught.value.hint or "")
    with pytest.raises(FtwError):
        remote.get_remote(workspace, "lab")


def test_remotes_file_toplevel_must_be_an_object(workspace: Path) -> None:
    """合法 JSON 但不是对象（如被写成数组）同样按损坏处理。"""
    path = workspace / "state" / "remotes.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(FtwError) as caught:
        remote.list_remotes(workspace)
    assert caught.value.code == 2


def test_write_is_atomic_and_leaves_no_temp_files(workspace: Path) -> None:
    """写完的文件可 json 解析、权限 0600，同目录不残留临时文件。"""
    remote.add_remote(workspace, "lab", "10.0.0.5", "rs", key="/k")
    remote.add_remote(workspace, "gpu", "10.0.0.6", "rs")
    state_dir = workspace / "state"
    payload = json.loads((state_dir / "remotes.json").read_text(encoding="utf-8"))
    assert set(payload) == {"lab", "gpu"}
    mode = (state_dir / "remotes.json").stat().st_mode & 0o777
    assert mode == 0o600
    # chat.db（及 WAL 伴生文件）由 workspace init 建的会话域库（ADR-0014），不是写残留
    leftovers = [
        p
        for p in state_dir.iterdir()
        if p.name not in {"remotes.json", "chat.db", "chat.db-wal", "chat.db-shm"}
    ]
    assert leftovers == []


def test_unknown_alias_raises_remote_not_found(workspace: Path) -> None:
    """404 判据换成异常类型：get_remote 是「目标不存在」的类型化抛点。"""
    with pytest.raises(remote.RemoteNotFound) as caught:
        remote.get_remote(workspace, "nope")
    assert isinstance(caught.value, FtwError)
    assert caught.value.code == 2
    with pytest.raises(remote.RemoteNotFound):
        remote.remove_remote(workspace, "nope")


# ---------------------------------------------------------------------------
# Phase 2 安全与性能回归：SEC-01 / SEC-03 / SEC-08 / SEC-13 / ARCH-01 / PERF-08
# ---------------------------------------------------------------------------


def test_build_remote_image_rejects_invalid_tag_and_quotes_paths(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-01：非法镜像 tag 退 EXIT_CONFIG；合法镜像的 remote_ctx/dockerfile 均 quote。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    target = remote.get_remote(workspace, "gpu")

    def boom(argv, timeout=None):  # pragma: no cover - 不应被调用
        raise AssertionError("非法镜像名不应发 ssh")

    monkeypatch.setattr("ftflow.deploy.remote._run", boom)
    with pytest.raises(FtwError) as caught:
        remote.build_remote_image(target, "ftflow-runtime:0.1; rm -rf /")
    assert caught.value.code == remote.EXIT_CONFIG

    # 上下文目录或文件名含空格时，remote_ctx 与 dockerfile.name 均被 quote，且保留 $HOME 展开。
    ctx_dir = tmp_path / "my context"
    ctx_dir.mkdir()
    df = ctx_dir / "my image.Dockerfile"
    df.write_text("FROM scratch\n", encoding="utf-8")
    monkeypatch.setattr(container, "dockerfile_for", lambda _img: df)
    fake = FakeRemote()
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    remote.build_remote_image(target, "ftflow-runtime:0.1")
    mkdir_cmd = next(call[-1] for call in fake.calls if call[-1].startswith("mkdir -p"))
    build_cmd = next(call[-1] for call in fake.calls if "podman build" in call[-1])
    assert '"$HOME/.ftflow/build/"ftflow-runtime_0.1/' + shlex.quote("my context") in mkdir_cmd
    assert shlex.quote("my image.Dockerfile") in build_cmd


def test_accept_new_replaces_changed_host_key_and_preserves_other_hosts(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-03：换机后 accept_new=True 移除旧 host/port 行、写入新公钥行并更新 remotes.json。"""
    remote.add_remote(workspace, "lab", "10.0.0.5")
    new_line = KEY_LINE.replace("c3No", "d3Ro")
    other_line = "10.0.0.6 ssh-ed25519 c3NoLWVkMjU1MTktb3RoZXItaG9zdC1rZXktbWF0ZXJpYWw="
    known = _host_key_env(monkeypatch, tmp_path, line=new_line)
    known.write_text(f"{KEY_LINE}\n{other_line}\n", encoding="utf-8")
    data = remote._read(workspace)
    data["lab"]["fingerprint"] = remote.fingerprint_of(KEY_LINE)
    remote._write(workspace, data)

    # 场景 1：known_hosts 中行与 remotes.json 不符，未给 accept_new 时拒（退出 18）。
    known.write_text(f"{new_line}\n{other_line}\n", encoding="utf-8")
    with pytest.raises(FtwError) as refused:
        remote.ensure_host_key(workspace, "lab", accept_new=False)
    assert refused.value.code == remote.EXIT_REMOTE_VERIFY
    assert remote.HOST_KEY_MISMATCH_PREFIX in refused.value.message

    # 场景 2：known_hosts 仍钉着旧行但远端已换机，给 accept_new=True 移除旧行并写新行。
    known.write_text(f"{KEY_LINE}\n{other_line}\n", encoding="utf-8")
    new_fp = remote.ensure_host_key(workspace, "lab", accept_new=True)
    assert new_fp == remote.fingerprint_of(new_line)
    lines = known.read_text(encoding="utf-8").splitlines()
    assert new_line in lines
    assert other_line in lines
    assert KEY_LINE not in lines
    assert remote.list_remotes(workspace)["lab"]["fingerprint"] == new_fp


def test_deploy_and_status_reject_unconfirmed_host_key(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-03：deploy() 与 status() 入口强制 ensure_host_key，未确认前退 18 且不写 known_hosts。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    known = _host_key_env(monkeypatch, tmp_path)

    actions = (
        lambda: remote.deploy(workspace, "gpu"),
        lambda: remote.status(workspace, "gpu"),
    )
    for action in actions:
        with pytest.raises(FtwError) as caught:
            action()
        assert caught.value.code == remote.EXIT_REMOTE_VERIFY
        assert remote.HOST_KEY_CONFIRM_PREFIX in caught.value.message
        assert not known.exists()


def test_capture_host_key_uses_temp_known_hosts_and_disables_control_master(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-03 / PERF-08：抓公钥走临时 known_hosts 且禁用 ControlMaster，不污染平台 known_hosts。"""
    known = tmp_path / "known_hosts"
    monkeypatch.setattr(remote, "_known_hosts_path", lambda: known)
    seen_opts: list[list[str]] = []

    def fake_run(argv, timeout=None):
        opts = _options(argv)
        seen_opts.append(opts)
        kh_opt = next(opt for opt in opts if opt.startswith("UserKnownHostsFile="))
        target_kh = Path(kh_opt.split("=", 1)[1])
        assert target_kh != known
        target_kh.write_text(KEY_LINE + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    fp = remote.capture_host_key({"host": "10.0.0.5", "user": "rs", "port": 22, "key": None})
    assert fp == remote.fingerprint_of(KEY_LINE)
    assert not known.exists()
    assert "ControlMaster=no" in seen_opts[0]


def test_fetch_artifacts_atomic_leaves_no_corrupt_file_on_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-08：sha256 不匹配时删临时 .part，绝不在盘上遗留残损目标文件。"""
    calls: list[list[str]] = []
    monkeypatch.setattr("ftflow.deploy.remote._run", _fake_scp(calls, payload=b"corrupted"))
    project = tmp_path / "proj"
    project.mkdir()

    results = remote.fetch_artifacts(
        {"host": "h", "user": "u", "port": 22, "key": None},
        "job-1",
        project,
        [{"path": "artifacts/weights.bin", "sha256": hashlib.sha256(b"expected").hexdigest()}],
    )

    assert results[0]["status"] == "mismatch"
    assert not (project / "artifacts" / "weights.bin").exists()
    assert list((project / "artifacts").glob("*.part")) == []


def test_remote_gpu_devices_single_and_multi_gpu_build_or_clauses(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-13：非 all 的单卡/多卡按逗号拆分为 find \\( -name ... -o ... \\) 子句。"""
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    target = remote.get_remote(workspace, "gpu")
    seen: list[str] = []

    def fake_run(argv, timeout=None):
        seen.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout="/dev/nvidia0\n/dev/nvidiactl\n", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    assert remote.remote_gpu_devices(target, "0") == ["/dev/nvidia0", "/dev/nvidiactl"]
    assert (
        r"find /dev -maxdepth 1 \( -name nvidia0 -o -name nvidiactl "
        r"-o -name nvidia-uvm -o -name nvidia-uvm-tools \) -type c 2>/dev/null"
    ) == seen[0]

    remote.remote_gpu_devices(target, "0,1")
    assert (
        r"find /dev -maxdepth 1 \( -name nvidia0 -o -name nvidia1 -o -name nvidiactl "
        r"-o -name nvidia-uvm -o -name nvidia-uvm-tools \) -type c 2>/dev/null"
    ) == seen[1]


def test_run_ssh_uses_public_ssh_channel(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ARCH-01：公开 run_ssh 走统一 ssh_argv 并透传超时。"""
    remote.add_remote(workspace, "lab", "10.0.0.5", "rs")
    captured: dict[str, object] = {}

    def fake_run(argv, timeout=None):
        captured.update(argv=argv, timeout=timeout)
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    completed = remote.run_ssh(workspace, "lab", "echo ok", timeout=7)
    assert completed.stdout == "ok\n"
    assert captured["timeout"] == 7
    assert captured["argv"][-1] == "echo ok"


def test_ssh_options_include_control_master_and_token_auth_scripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PERF-08：正常 ssh/scp 启用 ControlMaster；agent_call/_health_ok 从远端文件读 token。"""
    target = {"host": "h", "user": "u", "port": 22, "key": None, "agent_port": 41000}
    opts = _options(remote.ssh_argv(target, "true"))
    assert "ControlMaster=auto" in opts
    assert "ControlPath=~/.ftflow/ssh-%C" in opts
    assert "ControlPersist=60" in opts
    assert "ControlMaster=no" in _options(remote.ssh_argv(target, "true", accept_new=True))

    calls: list[str] = []

    def fake_run(argv, timeout=None):
        calls.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    remote.agent_call(target, "GET", "/jobs")
    assert remote._health_ok(target, "python3", 41000) is True
    for cmd in calls:
        assert "agent.token" in cmd
        assert "Authorization" in cmd
        assert "Bearer" in cmd


# ---------------------------------------------------------------------------
# M3-A Task 2：SSH 解析与注入防护、指纹抓包修复、PTY 公钥引导、探针与原子升级
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "ssh -p 2222 root@connect.westb.seetacloud.com",
            {"host": "connect.westb.seetacloud.com", "user": "root", "port": 2222, "key": None},
        ),
        (
            "ssh -p 22022 -i ~/.ssh/id_ed25519 ubuntu@2001:db8::1",
            {
                "host": "2001:db8::1",
                "user": "ubuntu",
                "port": 22022,
                "key": str(Path("~/.ssh/id_ed25519").expanduser()),
            },
        ),
        (
            "root@10.0.0.5",
            {"host": "10.0.0.5", "user": "root", "port": 22, "key": None},
        ),
        (
            "-i /keys/gpu_key -p 65535 _ops-1.a@my-node.example",
            {"host": "my-node.example", "user": "_ops-1.a", "port": 65535, "key": "/keys/gpu_key"},
        ),
    ],
)
def test_parse_ssh_command_accepts_valid_forms(raw: str, expected: dict[str, object]) -> None:
    assert remote.parse_ssh_command(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "ssh",
        "ssh -p 22",
        "ssh root@",
        "ssh @10.0.0.5",
        "ssh 10.0.0.5",
        "ssh -p 22 -p 2222 root@10.0.0.5",
        "ssh -i /a -i /b root@10.0.0.5",
        "ssh root@[::1]",
        "ssh -p 22 -o ProxyCommand=id root@10.0.0.5",
        "ssh -L 8080:localhost:80 root@10.0.0.5",
        "ssh -R 8080:localhost:80 root@10.0.0.5",
        "ssh -D 1080 root@10.0.0.5",
        "ssh -J hop root@10.0.0.5",
        "ssh -F /tmp/cfg root@10.0.0.5",
        "ssh -- root@10.0.0.5",
        "ssh -p2222 root@10.0.0.5",
        "ssh -p 0 root@10.0.0.5",
        "ssh -p 65536 root@10.0.0.5",
        "ssh -p abc root@10.0.0.5",
        "ssh -p -1 root@10.0.0.5",
        "ssh -user@10.0.0.5",
        "ssh root@-host",
        "ssh root@10.0.0.5; id",
        "ssh root@10.0.0.5 | cat",
        "ssh root@10.0.0.5 && ls",
        "ssh $(id)@10.0.0.5",
        "ssh `id`@10.0.0.5",
        "ssh root@10.0.0.5 > /tmp/x",
        "ssh root@10.0.0.5 < /tmp/x",
        "ssh 'root@10.0.0.5'",
        'ssh "root@10.0.0.5"',
        "ssh root\\@10.0.0.5",
        "ssh root@{a,b}",
        "ssh root@10.0.0.5 (x)",
        "ssh root@10.0.0.5\nrm -rf /",
        "ssh root@10.0.0.5\r",
        "ssh root@10.0.0.5\x00",
        "ssh -i ../secret root@10.0.0.5",
        "ssh -i ~/../secret root@10.0.0.5",
        "ssh -i -foo root@10.0.0.5",
        "ssh -i /a\x00b root@10.0.0.5",
        "ssh root@10.0.0.5 uname",
        "ssh root@a@b",
        "ssh " + "a" * 33 + "@10.0.0.5",
        "ssh root@" + "a" * 254,
    ],
)
def test_parse_ssh_command_rejects_injection_and_bad_forms(raw: str) -> None:
    with pytest.raises(FtwError) as caught:
        remote.parse_ssh_command(raw)
    assert caught.value.code == remote.EXIT_CONFIG


@pytest.mark.parametrize(
    ("host", "user", "key"),
    [
        ("-bad", "root", None),
        ("[::1]", "root", None),
        ("10.0.0.5;id", "root", None),
        ("10.0.0.5\n", "root", None),
        ("10.0.0.5 bad", "root", None),
        ("a" * 254, "root", None),
        ("10.0.0.5", "-bad", None),
        ("10.0.0.5", "a;b", None),
        ("10.0.0.5", "a\nb", None),
        ("10.0.0.5", "", None),
        ("10.0.0.5", "a" * 33, None),
        ("10.0.0.5", "root", "-bad"),
        ("10.0.0.5", "root", "../id_ed25519"),
        ("10.0.0.5", "root", "~/../id_ed25519"),
        ("10.0.0.5", "root", "/a\x00b"),
        ("10.0.0.5", "root", "/a\nb"),
    ],
)
def test_add_remote_enforces_validation_parity(
    workspace: Path, host: str, user: str, key: str | None
) -> None:
    with pytest.raises(FtwError) as caught:
        remote.add_remote(workspace, "bad", host, user=user, key=key)
    assert caught.value.code == remote.EXIT_CONFIG


def test_add_remote_accepts_unbracketed_ipv6(workspace: Path) -> None:
    record = remote.add_remote(workspace, "v6", "2001:db8::1", user="ubuntu", port=22022)
    assert record["host"] == "2001:db8::1"


def test_ssh_options_sets_hash_known_hosts_no(tmp_path: Path) -> None:
    assert "HashKnownHosts=no" in remote._ssh_options(accept_new=True)
    assert "HashKnownHosts=no" in remote._ssh_options(known_hosts=tmp_path / "kh")


def test_capture_host_key_returns_fingerprint_on_auth_exit_255(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "pw", "10.0.0.5", "root", 22022)
    known = tmp_path / "known_hosts"
    monkeypatch.setattr(remote, "_known_hosts_path", lambda: known)
    line = f"[10.0.0.5]:22022 {KEY_LINE.split(' ', 1)[1]}"

    def fake_run(argv, timeout=None):
        opts = _options(argv)
        assert "HashKnownHosts=no" in opts
        kh_opt = next(opt for opt in opts if opt.startswith("UserKnownHostsFile="))
        Path(kh_opt.split("=", 1)[1]).write_text(line + "\n", encoding="utf-8")
        return SimpleNamespace(
            returncode=255, stdout="", stderr="root@10.0.0.5: Permission denied (password).\n"
        )

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    fp, captured = remote._capture_host_key_entry(remote.get_remote(workspace, "pw"))
    assert fp == remote.fingerprint_of(line)
    assert captured == line
    with pytest.raises(FtwError) as caught:
        remote.ensure_host_key(workspace, "pw", accept_new=False)
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert remote.HOST_KEY_CONFIRM_PREFIX in caught.value.message
    assert fp in caught.value.message


def test_capture_host_key_without_key_keeps_exit_13(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(remote, "_known_hosts_path", lambda: tmp_path / "known_hosts")

    def fake_run(argv, timeout=None):
        return SimpleNamespace(returncode=255, stdout="", stderr="ssh: connect refused\n")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError) as caught:
        remote._capture_host_key_entry({"host": "10.0.0.5", "user": "root", "port": 22})
    assert caught.value.code == remote.EXIT_REMOTE_UNREACHABLE


def _make_fake_pty_popen(
    prompts: list[bytes],
    *,
    final_rc: int = 0,
    echo_back: bytes = b"",
    recorder: dict[str, object],
):
    """基于真实 os.pipe/pty slave 的轻量假 Popen：验证单次密码状态机与硬化选项。"""
    import os
    import threading

    class FakePopen:
        def __init__(self, argv, **kwargs):
            self.argv = argv
            self.kwargs = kwargs
            self.pid = 999999
            self.returncode: int | None = None
            recorder["argv"] = list(argv)
            recorder["kwargs"] = dict(kwargs)
            self._slave_fd = os.dup(kwargs["stdin"])
            self._received = bytearray()
            recorder["received"] = self._received
            self._thread = threading.Thread(target=self._drive, daemon=True)
            self._thread.start()

        def _drive(self) -> None:
            for idx, prompt in enumerate(prompts):
                try:
                    os.write(self._slave_fd, prompt)
                except OSError:
                    break
                if idx < len(prompts):
                    try:
                        chunk = os.read(self._slave_fd, 4096)
                        self._received.extend(chunk)
                    except OSError:
                        break
            if echo_back:
                try:
                    os.write(self._slave_fd, echo_back)
                except OSError:
                    pass
            self.returncode = final_rc
            os.close(self._slave_fd)

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            self._thread.join(timeout=1.0)
            if self.returncode is None:
                self.returncode = -15
            return self.returncode

        def terminate(self) -> None:
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

    return FakePopen


def _setup_bootstrap_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    known = fake_home / ".ftflow" / "known_hosts"
    monkeypatch.setattr(remote, "_known_hosts_path", lambda: known)
    return fake_home


def test_bootstrap_public_key_openpty_state_machine_verify_first_and_scrub(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import pty
    import subprocess

    fake_home = _setup_bootstrap_home(tmp_path, monkeypatch)
    remote.add_remote(workspace, "cloud", "10.0.0.5", "root", 22)
    secret = "S3cr3t!Pw-DoNotLeak"
    pubkey = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKeyMaterialForUnitTest ftflow"

    # 1. 未确认指纹前直接拒绝，绝不生成密钥或打开 PTY。
    def fail_if_called(*args, **kwargs):  # pragma: no cover - 不应被调用
        raise AssertionError("指纹未确认前不应调用 keygen 或 openpty")

    monkeypatch.setattr(pty, "openpty", fail_if_called)
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: _write_kh_and_exit(argv, KEY_LINE, rc=255),
    )
    with pytest.raises(FtwError) as unconfirmed:
        remote.bootstrap_public_key(workspace, "cloud", secret, accept_new_host_key=False)
    assert unconfirmed.value.code == remote.EXIT_REMOTE_VERIFY
    assert secret not in unconfirmed.value.message

    # 2. 坏密码直接拒且不回显。
    for bad_pw in ("", "a\nb", "a\rb", "a\x00b"):
        with pytest.raises(FtwError) as bad:
            remote.bootstrap_public_key(workspace, "cloud", bad_pw)
        assert bad.value.code == remote.EXIT_CONFIG
        if bad_pw:
            assert bad_pw not in bad.value.message

    # 3. 正常引导：生成密钥（0700/0600/0644）、硬化选项、单次发送、先验免密再落盘 key。
    real_openpty = os.openpty
    openpty_calls = 0

    def spy_openpty():
        nonlocal openpty_calls
        openpty_calls += 1
        return real_openpty()

    monkeypatch.setattr(pty, "openpty", spy_openpty)
    monkeypatch.setattr(
        pty, "fork", lambda: (_ for _ in ()).throw(AssertionError("禁止调用 pty.fork"))
    )
    keygen_calls: list[list[str]] = []
    real_sub_run = subprocess.run

    def fake_sub_run(argv, **kwargs):
        if argv[0] == "ssh-keygen":
            keygen_calls.append(list(argv))
            out_path = Path(argv[argv.index("-f") + 1])
            out_path.write_text("PRIVATE-KEY-PLACEHOLDER\n", encoding="utf-8")
            out_path.with_suffix(".pub").write_text(pubkey + "\n", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_sub_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_sub_run)
    recorder: dict[str, object] = {}
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _make_fake_pty_popen([b"root@10.0.0.5's password: "], final_rc=0, recorder=recorder),
    )
    verify_calls: list[list[str]] = []

    def fake_ssh_run(argv, timeout=None):
        opts = _options(argv)
        if "StrictHostKeyChecking=accept-new" in opts:
            return _write_kh_and_exit(argv, KEY_LINE, rc=255)
        verify_calls.append(list(argv))
        assert "BatchMode=yes" in opts
        assert "IdentitiesOnly=yes" in opts
        assert "ControlMaster=no" in opts
        assert "ControlPath=none" in opts
        assert opts.index("ControlMaster=no") < opts.index("ControlMaster=auto")
        assert opts.index("ControlPath=none") < opts.index(
            f"ControlPath={remote.SSH_CONTROL_PATH}"
        )
        assert "-i" in argv
        assert argv[argv.index("-i") + 1] == str(fake_home / ".ftflow" / "id_ed25519")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    import sys

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_ssh_run)
    result = remote.bootstrap_public_key(workspace, "cloud", secret, accept_new_host_key=True)
    assert result["alias"] == "cloud" and result["bootstrapped"] is True
    assert result["fingerprint"] == remote.fingerprint_of(KEY_LINE)
    assert openpty_calls == 1
    assert len(keygen_calls) == 1
    assert (fake_home / ".ftflow").stat().st_mode & 0o777 == 0o700
    assert (fake_home / ".ftflow" / "id_ed25519").stat().st_mode & 0o777 == 0o600
    assert (fake_home / ".ftflow" / "id_ed25519.pub").stat().st_mode & 0o777 == 0o644
    argv = recorder["argv"]
    assert isinstance(argv, list)
    assert argv[:3] == [sys.executable, "-c", remote._PTY_TRAMPOLINE]
    assert secret not in " ".join(argv)
    ssh_argv = argv[3:]
    assert ssh_argv[0] == "ssh"
    opts = _options(ssh_argv)
    for required in (
        "BatchMode=no",
        "NumberOfPasswordPrompts=1",
        "GSSAPIAuthentication=no",
        "HostbasedAuthentication=no",
        "KbdInteractiveAuthentication=yes",
        "PubkeyAuthentication=no",
        "PreferredAuthentications=password,keyboard-interactive",
        "ForwardAgent=no",
        "ClearAllForwardings=yes",
        "IdentitiesOnly=yes",
        "ControlMaster=no",
        "ControlPath=none",
        "StrictHostKeyChecking=yes",
    ):
        assert required in opts
    remote_cmd = ssh_argv[-1]
    assert f"PUB={shlex.quote(pubkey)};" in remote_cmd
    assert 'grep -qxF -- "$PUB" "$HOME/.ssh/authorized_keys"' in remote_cmd
    assert "tail -c1" in remote_cmd
    assert bytes(recorder["received"]) == f"{secret}\n".encode()
    assert len(verify_calls) == 1
    stored = remote.list_remotes(workspace)["cloud"]
    assert stored["key"] == str(fake_home / ".ftflow" / "id_ed25519")
    assert (workspace / "state" / "remotes.json").stat().st_mode & 0o777 == 0o600


def _write_kh_and_exit(argv: list[str], line: str, *, rc: int) -> SimpleNamespace:
    opts = _options(argv)
    kh_opt = next(opt for opt in opts if opt.startswith("UserKnownHostsFile="))
    kh_path = Path(kh_opt.split("=", 1)[1])
    kh_path.parent.mkdir(parents=True, exist_ok=True)
    kh_path.write_text(line + "\n", encoding="utf-8")
    return SimpleNamespace(returncode=rc, stdout="", stderr="Permission denied (password).\n")


def test_bootstrap_public_key_abort_prompts_symlink_verify_fail_and_scrub(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess

    fake_home = _setup_bootstrap_home(tmp_path, monkeypatch)
    remote.add_remote(workspace, "cloud", "10.0.0.5", "root", 22)
    _pin_remote(workspace, fake_home, monkeypatch, "cloud")
    ftflow_dir = fake_home / ".ftflow"
    ftflow_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(os, "openpty", os.openpty)

    # 1. symlink 拒绝（~/.ftflow、私钥、公钥）。
    sym_home = tmp_path / "sym_home"
    real_dir = tmp_path / "real_dir"
    sym_home.mkdir()
    real_dir.mkdir()
    (sym_home / ".ftflow").symlink_to(real_dir)
    monkeypatch.setenv("HOME", str(sym_home))
    with pytest.raises(FtwError) as sym_err:
        remote._ensure_platform_keypair()
    assert sym_err.value.code == remote.EXIT_CONFIG

    monkeypatch.setenv("HOME", str(fake_home))
    priv = ftflow_dir / "id_ed25519"
    pub = ftflow_dir / "id_ed25519.pub"
    target_file = tmp_path / "dummy"
    target_file.write_text("x", encoding="utf-8")
    priv.symlink_to(target_file)
    with pytest.raises(FtwError):
        remote._ensure_platform_keypair()
    priv.unlink()
    pub.symlink_to(target_file)
    with pytest.raises(FtwError):
        remote._ensure_platform_keypair()
    pub.unlink()

    # 2. 私钥存在但缺 .pub 时调用 ssh-keygen -y -f 导出并设 0644。
    pubkey = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestDerivedPubKey ftflow"
    priv.write_text("PRIVATE\n", encoding="utf-8")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kwargs: (
            SimpleNamespace(returncode=0, stdout=pubkey + "\n", stderr="")
            if "-y" in argv
            else (_ for _ in ()).throw(AssertionError(f"unexpected {argv}"))
        ),
    )
    got_priv, got_pub = remote._ensure_platform_keypair()
    assert got_priv == priv and got_pub == pub
    assert pub.read_text(encoding="utf-8").strip() == pubkey
    assert pub.stat().st_mode & 0o777 == 0o644

    # 3. 公钥正则拒绝换行、\r、\x00 和未知类型。
    target = remote.get_remote(workspace, "cloud")
    for bad_pub in (
        pubkey + "\ninjected",
        pubkey + "\rinjected",
        pubkey + "\x00injected",
        "ssh-dss AAAAB3NzaC1kc3M= old",
    ):
        with pytest.raises(FtwError) as pub_err:
            remote._inject_pubkey_via_pty(target, bad_pub, "pw")
        assert pub_err.value.code == remote.EXIT_CONFIG

    # 4. 单次状态机中止：(yes/no)、OTP/2FA、二次密码提示。
    secret = "UltraSecret99"
    for prompts, expected_sends in (
        ([b"Are you sure you want to continue connecting (yes/no/[fingerprint])? "], 0),
        ([b"One-time password: "], 0),
        ([b"Verification code: "], 0),
        (
            [b"root@10.0.0.5's password: ", b"\r\nPermission denied\r\nroot@10.0.0.5's password: "],
            1,
        ),
    ):
        rec: dict[str, object] = {}
        monkeypatch.setattr(
            subprocess,
            "Popen",
            _make_fake_pty_popen(prompts, final_rc=255, recorder=rec),
        )
        with pytest.raises(FtwError) as aborted:
            remote._inject_pubkey_via_pty(target, pubkey, secret)
        assert secret not in aborted.value.message
        assert bytes(rec["received"]).count(secret.encode()) == expected_sends

    # 5. PTY 失败输出含密码时脱敏；免密验证失败时不写入 remotes.json。
    rec_scrub: dict[str, object] = {}
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _make_fake_pty_popen(
            [b"root@10.0.0.5's password: "],
            final_rc=255,
            echo_back=f"bad auth {secret}\r\n".encode(),
            recorder=rec_scrub,
        ),
    )
    with pytest.raises(FtwError) as scrubbed:
        remote._inject_pubkey_via_pty(target, pubkey, secret)
    assert secret not in scrubbed.value.message
    assert "***" in scrubbed.value.message

    rec_ok: dict[str, object] = {}
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _make_fake_pty_popen([b"root@10.0.0.5's password: "], final_rc=0, recorder=rec_ok),
    )
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=255, stdout="", stderr=f"Permission denied {secret}\n"
        ),
    )
    with pytest.raises(FtwError) as verify_fail:
        remote.bootstrap_public_key(workspace, "cloud", secret)
    assert verify_fail.value.code == remote.EXIT_REMOTE_UNREACHABLE
    assert secret not in verify_fail.value.message
    assert remote.list_remotes(workspace)["cloud"]["key"] is None


def test_probe_legacy_4field_and_with_hardware_opt_in(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.core import hardware as hw

    remote.add_remote(workspace, "lab", "10.0.0.5")
    saved: list[hw.HardwareProfile] = []
    monkeypatch.setattr(hw, "save_cache", lambda profile: saved.append(profile) or tmp_path / "x")
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=0,
            stdout="Linux|Python 3.12.3|/usr/bin/nvidia-smi|yes\n",
            stderr="",
        ),
    )
    collect_calls = 0

    def fail_collect(alias: str, root: Path):
        nonlocal collect_calls
        collect_calls += 1
        raise AssertionError("with_hardware=False 不应调用 collect_remote")

    monkeypatch.setattr(hw, "collect_remote", fail_collect)
    legacy = remote.probe(workspace, "lab")
    assert legacy["containers"] == {"podman": False, "docker": False}
    assert legacy["disk_free_gb"] is None
    assert collect_calls == 0

    # 扩展 7 字段输出解析。
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=0,
            stdout="Linux|Python 3.12.3|/usr/bin/nvidia-smi|yes|yes|no|104857600\n",
            stderr="",
        ),
    )
    good_profile = hw.HardwareProfile(
        target="lab",
        accelerator="cuda",
        gpu_name="RTX 4090",
        vram_total_mib=24564,
        arch="x86_64",
        stale=False,
    )
    monkeypatch.setattr(hw, "collect_remote", lambda alias, root: good_profile)
    extended = remote.probe(workspace, "lab", with_hardware=True)
    assert extended["containers"] == {"podman": True, "docker": False}
    assert extended["disk_free_gb"] == 100
    assert extended["hardware"]["gpu_name"] == "RTX 4090"
    assert saved == [good_profile]

    # collect_remote 抛 FtwError 时跳过 save_cache 并置 hardware=None。
    saved.clear()
    monkeypatch.setattr(
        hw, "collect_remote", lambda alias, root: (_ for _ in ()).throw(FtwError("boom", code=13))
    )
    res_err = remote.probe(workspace, "lab", with_hardware=True)
    assert res_err["hardware"] is None
    assert saved == []

    # collect_remote 返回 stale/unknown 兜底画像时跳过 save_cache 并置 hardware=None。
    for bad_profile in (
        hw.HardwareProfile(target="lab", accelerator="cpu", arch="unknown", stale=True),
        hw.HardwareProfile(target="lab", accelerator="cpu", arch="unknown", stale=False),
    ):
        monkeypatch.setattr(hw, "collect_remote", lambda alias, root, p=bad_profile: p)
        res_stale = remote.probe(workspace, "lab", with_hardware=True)
        assert res_stale["hardware"] is None
        assert saved == []

    # CLI target test 透传 with_hardware=True。
    _pin_remote(workspace, tmp_path, monkeypatch, "lab")
    seen_kw: dict[str, object] = {}

    def spy_probe(root: Path, alias: str, *, with_hardware: bool = False) -> dict[str, object]:
        seen_kw["with_hardware"] = with_hardware
        return {
            "alias": alias,
            "host": "10.0.0.5",
            "system": "Linux",
            "python": "Python 3.12.3",
            "gpu": None,
            "agent_dir_exists": False,
        }

    monkeypatch.setattr(remote, "probe", spy_probe)
    assert main(["target", "test", "lab"]) == 0
    assert seen_kw["with_hardware"] is True


def test_agent_call_allows_telemetry_query_and_blocks_unknown_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_run(argv, timeout=None):
        calls.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    target = {"host": "h", "user": "u", "port": 22, "key": None, "agent_port": 41000}
    remote.job_telemetry(target, "job-1", log_offset=10, vram_offset=20, max_bytes=4096)
    assert "'/jobs/job-1/telemetry?log_offset=10&vram_offset=20&max_bytes=4096'" in calls[0]
    remote.agent_call(target, "GET", "/jobs/job-1/log?offset=5&max_bytes=128")
    assert "'/jobs/job-1/log?offset=5&max_bytes=128'" in calls[1]

    for bad_path in (
        "/jobs/job-1/log?",
        "/jobs/job-1/log?tail=1&tail=2",
        "/jobs/job-1/log?foo=1",
        "/jobs/job-1/log?offset=-1",
        "/jobs/job-1/log?offset=abc",
        "/jobs/job-1/log?offset=1234567890",
        "/jobs/job-1/log?tail=1&",
    ):
        with pytest.raises(FtwError) as caught:
            remote.agent_call(target, "GET", bad_path)
        assert caught.value.code == remote.EXIT_CONFIG

    with pytest.raises(FtwError):
        remote.job_telemetry(target, "job-1;rm", log_offset=0)
    with pytest.raises(FtwError):
        remote.job_telemetry(target, "job-1", log_offset=-1)


def test_deploy_running_jobs_gate_fail_closed_and_atomic_rollback(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")

    # 1. DeployOptions 互斥与未知参数拒绝。
    with pytest.raises(FtwError) as unk:
        remote.deploy(workspace, "gpu", bogus=True)
    assert unk.value.code == remote.EXIT_CONFIG
    with pytest.raises(FtwError) as both:
        remote.deploy(workspace, "gpu", remote.DeployOptions(), unit="nohup")
    assert both.value.code == remote.EXIT_CONFIG

    # 2. status() 抛 13/18 时 fail-closed，不发 scp、不停旧进程。
    orig_status = remote.status
    for code in (remote.EXIT_REMOTE_UNREACHABLE, remote.EXIT_REMOTE_VERIFY):
        fake = FakeRemote()
        monkeypatch.setattr("ftflow.deploy.remote._run", fake)
        monkeypatch.setattr(
            remote,
            "status",
            lambda r, a, c=code: (_ for _ in ()).throw(FtwError("status fail", code=c)),
        )
        with pytest.raises(FtwError) as failed:
            remote.deploy(workspace, "gpu")
        assert failed.value.code == code
        assert not any(call[0] == "scp" for call in fake.calls)

    # 3. running_jobs > 0 且需升级时未确认抛 RunningJobsError（code=6）；unchanged 快路径不拦。
    fake = FakeRemote()
    fake.running = True
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    def status_with_jobs(root: Path, alias: str, *, build_override: str | None = None):
        payload = orig_status(root, alias)
        payload["running_jobs"] = 2
        if build_override is not None:
            payload["build"] = build_override
        return payload

    monkeypatch.setattr(remote, "status", lambda r, a: status_with_jobs(r, a))
    unchanged = remote.deploy(workspace, "gpu", remote.DeployOptions())
    assert unchanged["action"] == "unchanged"

    monkeypatch.setattr(remote, "status", lambda r, a: status_with_jobs(r, a, build_override="old"))
    with pytest.raises(remote.RunningJobsError) as blocked:
        remote.deploy(workspace, "gpu")
    assert blocked.value.code == 6
    assert blocked.value.running_jobs == 2
    assert not any(call[0] == "scp" for call in fake.calls)

    upgraded = remote.deploy(
        workspace, "gpu", remote.DeployOptions(confirm_with_running_jobs=True)
    )
    assert upgraded["action"] == "started"

    # 4. src.new 版本校验失败：停止旧进程前中止并清理 src.new。
    mismatch = FakeRemote(version="9.9.9")
    mismatch.running = True
    mismatch.build = "old"
    monkeypatch.setattr("ftflow.deploy.remote._run", mismatch)
    monkeypatch.setattr(remote, "status", orig_status)
    with pytest.raises(FtwError) as ver_err:
        remote.deploy(workspace, "gpu")
    assert ver_err.value.code == remote.EXIT_REMOTE_VERIFY
    joined_mismatch = [call[-1] for call in mismatch.calls]
    assert not any(
        cmd.startswith("systemctl --user stop") or cmd.startswith("kill ")
        for cmd in joined_mismatch
    )
    assert any("rm -rf" in cmd and "src.new" in cmd for cmd in joined_mismatch)

    # 5. _wait_ready 失败时回滚 src.failed / src.old / src、launcher.old 与 systemd unit.old。
    rb_fake = FakeRemote()
    rb_fake.running = True
    rb_fake.build = "old"
    monkeypatch.setattr("ftflow.deploy.remote._run", rb_fake)
    monkeypatch.setattr(
        remote,
        "_wait_ready",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            FtwError("agent 没有就绪", code=remote.EXIT_REMOTE_UNREACHABLE)
        ),
    )
    with pytest.raises(FtwError) as rb_err:
        remote.deploy(workspace, "gpu", unit="systemd")
    assert "回滚" in rb_err.value.message
    cmds = [call[-1] for call in rb_fake.calls]
    assert any("ftflow-agent.old" in c and "[ ! -f" in c for c in cmds)
    assert any("ftflow-agent.service.old" in c and "[ ! -f" in c for c in cmds)
    assert any("src.old" in c and "src.new" in c and "[ ! -d" in c for c in cmds)
    assert any("src.failed" in c and "src.old" in c for c in cmds)


def test_status_exposes_fields_on_all_three_return_paths(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    expected_build = remote.local_build()

    # 路径 1：systemd 登记但 inactive。
    data = remote._read(workspace)
    data["gpu"]["unit"] = "systemd"
    remote._write(workspace, data)
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(returncode=3, stdout="inactive\n", stderr=""),
    )
    p1 = remote.status(workspace, "gpu")
    assert p1["running"] is False
    assert p1["local_build"] == expected_build
    assert p1["drift"] is False
    assert p1["running_jobs"] == 0

    # 路径 2：未安装（exit 127）。
    data["gpu"]["unit"] = "nohup"
    remote._write(workspace, data)
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(returncode=127, stdout="", stderr="not found"),
    )
    p2 = remote.status(workspace, "gpu")
    assert p2["installed"] is False
    assert p2["local_build"] == expected_build
    assert p2["drift"] is False
    assert p2["running_jobs"] == 0

    # 路径 3：正常运行（匹配 build vs 漂移 build）。
    def run_active(build_val: str):
        def _fake(argv, timeout=None):
            cmd = argv[-1]
            if "is-active" in cmd:
                return SimpleNamespace(returncode=0, stdout="active\n", stderr="")
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "running": True,
                        "pid": 123,
                        "port": 41234,
                        "version": ftflow.__version__,
                        "build": build_val,
                        "running_jobs": 2,
                    }
                ),
                stderr="",
            )

        return _fake

    monkeypatch.setattr("ftflow.deploy.remote._run", run_active(expected_build))
    p3_ok = remote.status(workspace, "gpu")
    assert p3_ok["local_build"] == expected_build
    assert p3_ok["drift"] is False
    assert p3_ok["running_jobs"] == 2

    monkeypatch.setattr("ftflow.deploy.remote._run", run_active("stale-build"))
    p3_drift = remote.status(workspace, "gpu")
    assert p3_drift["drift"] is True
    assert p3_drift["running_jobs"] == 2


# ---------------------------------------------------------------------------
# M3-A Task 2 Fix：PTY 控制终端、提示正则锚点、原子升级回滚与边界加固
# ---------------------------------------------------------------------------


def test_pty_trampoline_acquires_controlling_tty_real_openpty() -> None:
    import os
    import pty
    import sys

    probe_code = (
        "import os; fd = os.open('/dev/tty', os.O_RDWR); "
        "os.close(fd); print('TTY_OK', flush=True)"
    )
    master_fd, slave_fd = pty.openpty()
    proc = None
    slave_open = True
    try:
        proc = remote._spawn_pty_ssh([sys.executable, "-c", probe_code], slave_fd)
        os.close(slave_fd)
        slave_open = False
        rc, output = remote._drain_pty_session(master_fd, proc, "unused", timeout=10)
    finally:
        if slave_open:
            os.close(slave_fd)
        os.close(master_fd)
        if proc is not None and proc.poll() is None:
            remote._terminate_process_group(proc)
    assert rc == 0
    assert b"TTY_OK" in output


def test_password_prompt_anchor_and_otp_prompt_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    assert remote._PASSWORD_PROMPT_RE.search("Contact support for your password: \n") is None
    assert remote._PASSWORD_PROMPT_RE.search("root@host's password: ") is not None
    assert remote._PASSWORD_PROMPT_RE.search("Enter passphrase for key: ") is not None
    for otp_banner in (
        "TOTP password: ",
        "HOTP code: ",
        "MFA verification:",
        "Second-factor token: ",
        "Security code: ",
        "One-time code: ",
        "2FA prompt: ",
    ):
        assert remote._OTP_PROMPT_RE.search(otp_banner) is not None, otp_banner

    target = {"host": "10.0.0.5", "user": "root", "port": 22}
    pubkey = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestOtpCheck ftflow"
    secret = "NeverSendMe123"
    rec_banner: dict[str, object] = {}
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _make_fake_pty_popen(
            [b"Contact support for your password: \n"], final_rc=255, recorder=rec_banner
        ),
    )
    with pytest.raises(FtwError):
        remote._inject_pubkey_via_pty(target, pubkey, secret)
    assert secret.encode() not in bytes(rec_banner["received"])

    rec_totp: dict[str, object] = {}
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _make_fake_pty_popen([b"TOTP password: "], final_rc=255, recorder=rec_totp),
    )
    with pytest.raises(FtwError) as totp_err:
        remote._inject_pubkey_via_pty(target, pubkey, secret)
    assert totp_err.value.code == remote.EXIT_REMOTE_VERIFY
    assert secret.encode() not in bytes(rec_totp["received"])


def test_backup_and_swap_is_single_command_and_partial_swap_rolls_back(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    fake = FakeRemote()
    fake.running = True
    fake.build = "old"
    swap_cmds: list[str] = []

    def partial_fail(argv, timeout=None):
        cmd = argv[-1]
        if "systemctl --user is-active" in cmd:
            return SimpleNamespace(returncode=3, stdout="inactive\n", stderr="")
        if "src.new" in cmd and "src.old" in cmd and "chmod 700" in cmd:
            swap_cmds.append(cmd)
            return SimpleNamespace(returncode=1, stdout="", stderr="mv failed")
        return fake(argv, timeout=timeout)

    monkeypatch.setattr("ftflow.deploy.remote._run", partial_fail)
    with pytest.raises(FtwError) as caught:
        remote.deploy(workspace, "gpu", unit="nohup")
    assert "已回滚至旧版本" in caught.value.message
    assert len(swap_cmds) == 1
    assert "ftflow-agent.old" in swap_cmds[0] and "src.new" in swap_cmds[0]
    cmds = [call[-1] for call in fake.calls]
    assert any('[ -d "$HOME/.ftflow/agent/src.old" ]' in c and "src.failed" in c for c in cmds)
    assert any('rm -rf "$HOME/.ftflow/agent/src.new"' in c for c in cmds)
    assert any(c.startswith("nohup ") and "--port 41234" in c for c in cmds)


def test_rollback_first_install_and_nohup_to_systemd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}
    events: list[str] = []

    def record_ok(argv, timeout=None):
        events.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout='{"running": false}', stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", record_ok)
    rb_first = remote._RollbackContext(
        mode="systemd",
        previous={"running": False, "unit": "nohup"},
        swapped=True,
        unit_written=True,
    )
    assert remote._rollback_deploy(target, rb_first) is True
    assert "systemctl --user stop" in events[0] and "systemctl --user disable" in events[0]
    restore_first = next(c for c in events if "daemon-reload" in c)
    assert 'rm -f "$HOME/.ftflow/agent/bin/ftflow-agent"' in restore_first
    assert 'rm -f "$HOME/.config/systemd/user/ftflow-agent.service"' in restore_first
    assert not any(c.startswith("nohup ") or "restart" in c for c in events)

    events.clear()
    rb_upgrade = remote._RollbackContext(
        mode="systemd",
        previous={"running": True, "unit": "nohup", "port": 41234},
        swapped=True,
        unit_written=True,
    )
    assert remote._rollback_deploy(target, rb_upgrade) is True
    stop_idx = next(i for i, c in enumerate(events) if "systemctl --user stop" in c)
    restore_idx = next(i for i, c in enumerate(events) if "src.old" in c)
    restart_idx = next(i for i, c in enumerate(events) if c.startswith("nohup "))
    assert stop_idx < restore_idx < restart_idx
    assert "systemctl --user disable" in events[stop_idx]


def test_rollback_restart_exit_code_and_unswapped_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}
    events: list[str] = []

    def restart_fails(argv, timeout=None):
        if "systemctl --user restart" in argv[-1]:
            return SimpleNamespace(returncode=1, stdout="", stderr="failed")
        return SimpleNamespace(returncode=0, stdout='{"running": false}', stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", restart_fails)
    rb_restart = remote._RollbackContext(
        mode="nohup",
        previous={"running": True, "unit": "systemd", "port": 41234},
        swapped=True,
        new_pid="9876",
    )
    assert remote._rollback_deploy(target, rb_restart) is False

    def record_ok(argv, timeout=None):
        events.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout='{"running": false}', stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", record_ok)
    rb_unswapped = remote._RollbackContext(
        mode="nohup", previous={"running": False, "unit": "nohup"}, swapped=False
    )
    assert remote._rollback_deploy(target, rb_unswapped) is True
    assert any('rm -rf "$HOME/.ftflow/agent/src.new"' in c for c in events)
    assert not any('rm -f "$HOME/.ftflow/agent/bin/ftflow-agent"' in c for c in events)


def test_restore_agent_files_shell_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}

    def run_local(argv, timeout=None):
        cp = subprocess.run(
            ["sh", "-c", argv[-1]],
            env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_local)
    agent = tmp_path / ".ftflow" / "agent"
    bin_dir = agent / "bin"
    bin_dir.mkdir(parents=True)

    # 场景 A：部分切换（src.old 存在、src 缺失、src.new 残留）-> 恢复 src.old 并删 src.new。
    (agent / "src.old").mkdir()
    (agent / "src.old" / "v.txt").write_text("old", encoding="utf-8")
    (agent / "src.new").mkdir()
    (bin_dir / "ftflow-agent.old").write_text("old-bin", encoding="utf-8")
    (bin_dir / "ftflow-agent.new").write_text("new-bin", encoding="utf-8")
    rb = remote._RollbackContext(mode="nohup", previous={"running": False}, swapped=True)
    assert remote._restore_agent_files(target, rb) is True
    assert (agent / "src" / "v.txt").read_text(encoding="utf-8") == "old"
    assert not (agent / "src.new").exists()
    assert (bin_dir / "ftflow-agent").read_text(encoding="utf-8") == "old-bin"
    assert not (bin_dir / "ftflow-agent.new").exists()

    # 场景 B：首次安装已切换（无 .old、无 .new）-> 移走 broken src 并删除 launcher。
    (bin_dir / "ftflow-agent").write_text("broken-first", encoding="utf-8")
    assert remote._restore_agent_files(target, rb) is True
    assert not (agent / "src").exists()
    assert (agent / "src.failed" / "v.txt").read_text(encoding="utf-8") == "old"
    assert not (bin_dir / "ftflow-agent").exists()


def test_rollback_stops_new_nohup_pid_before_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}
    events: list[str] = []

    def record(argv, timeout=None):
        events.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout='{"running": false}', stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", record)
    rb = remote._RollbackContext(
        mode="nohup",
        previous={"running": True, "unit": "nohup", "port": 41234},
        swapped=True,
        new_pid="9876",
    )
    assert remote._rollback_deploy(target, rb) is True
    kill_idx = next(i for i, c in enumerate(events) if c.startswith("kill 9876"))
    restore_idx = next(i for i, c in enumerate(events) if "src.old" in c)
    assert kill_idx < restore_idx


def test_hardening_probe_bootstrap_telemetry_and_ports(
    workspace: Path,
) -> None:
    parsed = remote._parse_probe_output("Linux|Python 3.12|/usr/bin/nvidia-smi|yes|yes|no|²")
    assert parsed["disk_free_gb"] is None
    boot_opts = _options(
        remote._bootstrap_ssh_argv({"host": "h", "user": "u", "port": 22}, "true")
    )
    assert "ControlPath=none" in boot_opts and "ControlMaster=no" in boot_opts

    target = {"host": "h", "user": "u", "port": 22, "key": None, "agent_port": 41000}
    for bad_id in ("job-1\n", ".", ".."):
        with pytest.raises(FtwError) as id_err:
            remote.job_telemetry(target, bad_id)
        assert id_err.value.code == remote.EXIT_CONFIG
    for bad_kw in (
        {"log_offset": True},
        {"vram_offset": False},
        {"max_bytes": True},
        {"max_bytes": "100"},
    ):
        with pytest.raises(FtwError) as kw_err:
            remote.job_telemetry(target, "job-1", **bad_kw)
        assert kw_err.value.code == remote.EXIT_CONFIG

    with pytest.raises(FtwError) as add_err:
        remote.add_remote(workspace, "b", "10.0.0.5", port=True)
    assert add_err.value.code == remote.EXIT_CONFIG
    for kwargs in (
        {"port": True},
        {"port": -1},
        {"port": 65536},
        {"port": "22"},
        {"unit": "bad"},
    ):
        with pytest.raises(FtwError) as opt_err:
            remote._resolve_deploy_options(None, kwargs)
        assert opt_err.value.code == remote.EXIT_CONFIG
    with pytest.raises(FtwError):
        remote._resolve_deploy_options(remote.DeployOptions(port=True), {})
    with pytest.raises(FtwError):
        remote._resolve_deploy_options(remote.DeployOptions(unit="bad"), {})


def test_hardening_chmod_before_derive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    fake_home = _setup_bootstrap_home(tmp_path, monkeypatch)
    priv = fake_home / ".ftflow" / "id_ed25519"
    priv.parent.mkdir(parents=True, exist_ok=True)
    priv.write_text("PRIV\n", encoding="utf-8")
    os.chmod(priv, 0o644)
    seen_mode: list[int] = []

    def fake_derive(p: Path, out: Path) -> None:
        seen_mode.append(p.stat().st_mode & 0o777)
        out.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest ftflow\n", encoding="utf-8")

    monkeypatch.setattr(remote, "_derive_pubkey_file", fake_derive)
    remote._ensure_platform_keypair()
    assert seen_mode == [0o600]


def test_hardening_timeout_wrapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess

    priv = tmp_path / "id_ed25519"
    pub = tmp_path / "id_ed25519.pub"
    priv.write_text("PRIV\n", encoding="utf-8")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired(argv, 1)),
    )
    with pytest.raises(FtwError) as d_err:
        remote._derive_pubkey_file(priv, pub)
    assert d_err.value.code == remote.EXIT_REMOTE_UNREACHABLE
    pub.unlink(missing_ok=True)
    priv.unlink(missing_ok=True)
    with pytest.raises(FtwError) as g_err:
        remote._generate_keypair_files(priv, pub)
    assert g_err.value.code == remote.EXIT_REMOTE_UNREACHABLE

    class HangingProc:
        def poll(self):
            return 0

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(["ssh"], timeout or 1)

    r_fd, w_fd = os.pipe()
    os.close(w_fd)
    try:
        with pytest.raises(FtwError) as pty_to:
            remote._drain_pty_session(r_fd, HangingProc(), "pw", timeout=5)  # type: ignore[arg-type]
        assert pty_to.value.code == remote.EXIT_REMOTE_UNREACHABLE
    finally:
        os.close(r_fd)


def test_stage_and_verify_cleans_up_on_launcher_write_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}
    cmds: list[str] = []

    def fake_run(argv, timeout=None):
        cmd = argv[-1]
        cmds.append(cmd)
        if "ftflow-agent.new" in cmd and "printf" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="disk full")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError):
        remote._stage_and_verify_agent(target, "python3.12")
    expected_rm = 'rm -rf "$HOME/.ftflow/agent/src.new" "$HOME/.ftflow/agent/bin/ftflow-agent.new"'
    assert any(expected_rm in c for c in cmds)


def test_restore_agent_files_scenario_c_preserves_unit_and_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    systemctl = fake_bin / "systemctl"
    systemctl.write_text(
        '#!/bin/sh\nif [ "$1" = "--user" ] && [ "$2" = "daemon-reload" ]; then '
        "exit 1; fi\nexit 0\n",
        encoding="utf-8",
    )
    systemctl.chmod(0o755)

    def run_local(argv, timeout=None):
        cp = subprocess.run(
            ["sh", "-c", argv[-1]],
            env={"HOME": str(tmp_path), "PATH": f"{fake_bin}:/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_local)
    agent = tmp_path / ".ftflow" / "agent"
    bin_dir = agent / "bin"
    bin_dir.mkdir(parents=True)
    unit_path = tmp_path / ".config" / "systemd" / "user" / "ftflow-agent.service"
    unit_path.parent.mkdir(parents=True)
    unit_text = "[Unit]\nDescription=pre-existing\n"
    unit_path.write_text(unit_text, encoding="utf-8")
    (agent / "src.old").mkdir()
    (agent / "src.old" / "v.txt").write_text("old", encoding="utf-8")
    (agent / "src.new").mkdir()
    (bin_dir / "ftflow-agent.old").write_text("old-bin", encoding="utf-8")
    (bin_dir / "ftflow-agent.new").write_text("new-bin", encoding="utf-8")

    rb = remote._RollbackContext(
        mode="systemd",
        previous={"running": True, "unit": "nohup"},
        swapped=True,
        unit_written=False,
    )
    assert remote._restore_agent_files(target, rb) is False
    assert unit_path.read_text(encoding="utf-8") == unit_text
    assert not (agent / "src.new").exists()
    assert not (bin_dir / "ftflow-agent.new").exists()


def test_spawn_pty_ssh_missing_binary_raises_env_precheck() -> None:
    import os
    import pty

    master_fd, slave_fd = pty.openpty()
    try:
        with pytest.raises(FtwError) as caught:
            remote._spawn_pty_ssh(["definitely_missing_ssh_bin_xyz"], slave_fd)
        assert caught.value.code == remote.EXIT_ENV_PRECHECK
    finally:
        os.close(slave_fd)
        os.close(master_fd)


def test_deploy_persists_build_on_fresh_and_unchanged_paths(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    _pin_remote(workspace, tmp_path, monkeypatch, "gpu")
    expected_build = remote.local_build()
    ready_build = "deadbeef12345678"

    # (a) 全新部署：优先持久化 ready["build"]。
    fake_custom = FakeRemote()
    orig_custom = fake_custom.__call__

    def run_custom(argv, timeout=None):
        if "--status" in argv[-1] and fake_custom.running:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({
                    "running": True,
                    "pid": 4321,
                    "port": 41234,
                    "version": fake_custom.version,
                    "build": ready_build,
                }),
                stderr="",
            )
        return orig_custom(argv, timeout=timeout)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_custom)
    res_fresh = remote.deploy(workspace, "gpu")
    assert res_fresh["action"] == "started"
    assert remote.list_remotes(workspace)["gpu"]["build"] == ready_build

    # (b) 全新部署但 ready 缺 build：回退 local_build()。
    fake_missing = FakeRemote()
    orig_missing = fake_missing.__call__

    def run_missing_build(argv, timeout=None):
        if "--status" in argv[-1] and fake_missing.running:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({
                    "running": True,
                    "pid": 4321,
                    "port": 41234,
                    "version": fake_missing.version,
                }),
                stderr="",
            )
        return orig_missing(argv, timeout=timeout)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_missing_build)
    res_fallback = remote.deploy(workspace, "gpu", force=True)
    assert res_fallback["action"] == "started"
    assert remote.list_remotes(workspace)["gpu"]["build"] == expected_build

    # (c) unchanged 复用路径：持久化 current["build"]。
    data = remote._read(workspace)
    data["gpu"].pop("build", None)
    remote._write(workspace, data)
    fake_same = FakeRemote()
    fake_same.running = True
    monkeypatch.setattr("ftflow.deploy.remote._run", fake_same)
    res_same = remote.deploy(workspace, "gpu")
    assert res_same["action"] == "unchanged"
    assert remote.list_remotes(workspace)["gpu"]["build"] == expected_build


def test_agent_call_maps_host_key_mismatch_to_exit_18(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None, "agent_port": 41000}
    long_prefix = "W" * 140
    for stderr_text, expected_code in (
        ("Host key verification failed.\n", remote.EXIT_REMOTE_VERIFY),
        (f"{long_prefix}\nREMOTE HOST IDENTIFICATION HAS CHANGED!\n", remote.EXIT_REMOTE_VERIFY),
        (
            "ssh: connect to host 10.0.0.5 port 22: Connection refused\n",
            remote.EXIT_REMOTE_UNREACHABLE,
        ),
    ):
        monkeypatch.setattr(
            "ftflow.deploy.remote._run",
            lambda argv, timeout=None, _err=stderr_text: SimpleNamespace(
                returncode=255, stdout="", stderr=_err
            ),
        )
        with pytest.raises(FtwError) as caught:
            remote.agent_call(target, "GET", "/jobs/job-1")
        assert caught.value.code == expected_code


def test_agent_call_preserves_exit_concurrent_and_blocker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None, "agent_port": 41000}

    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"error": "GPU busy", "code": 17, "blocking_job_id": "job-a"}),
            stderr="",
        ),
    )
    with pytest.raises(FtwError) as busy_err:
        remote.dispatch_job(target, {"id": "job-b"})
    assert busy_err.value.code == 17
    assert "job-a" in busy_err.value.message
    assert "job-a" in (busy_err.value.hint or "")

    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"error": "GPU busy", "code": 17, "blocking_job_id": ""}),
            stderr="",
        ),
    )
    with pytest.raises(FtwError) as busy_no_id:
        remote.dispatch_job(target, {"id": "job-c"})
    assert busy_no_id.value.code == 17
    assert "占用任务" not in busy_no_id.value.message

    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"error": "internal boom"}),
            stderr="",
        ),
    )
    with pytest.raises(FtwError) as generic_err:
        remote.dispatch_job(target, {"id": "job-d"})
    assert generic_err.value.code == remote.EXIT_REMOTE_VERIFY


def test_fetch_artifacts_skips_dot_logs_rejects_non_ascii_sha_and_cleans_dir_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    target = {"host": "h", "user": "u", "port": 22, "key": None}
    digest = hashlib.sha256(b"payload").hexdigest()

    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: pytest.fail("不得发起 scp"),
    )
    skipped = remote.fetch_artifacts(
        target,
        "job-1",
        project,
        [
            {"path": "./logs/train.log", "sha256": digest},
            {"path": "logs/train2.log", "sha256": "你好"},
        ],
    )
    assert skipped == []

    with pytest.raises(FtwError) as sha_err:
        remote.fetch_artifacts(
            target,
            "job-1",
            project,
            [{"path": "artifacts/a.bin", "sha256": "你好"}],
        )
    assert sha_err.value.code == remote.EXIT_REMOTE_VERIFY

    def _dir_scp(argv, timeout=None):
        part = Path(argv[-1])
        assert part.name.endswith(".part")
        part.unlink(missing_ok=True)
        part.mkdir()
        (part / "nested.txt").write_text("x", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", _dir_scp)
    results = remote.fetch_artifacts(
        target,
        "job-1",
        project,
        [{"path": "artifacts/dir.bin", "sha256": digest}],
    )
    assert results == [{"path": "artifacts/dir.bin", "status": "mismatch", "sha256": ""}]
    assert not list((project / "artifacts").glob("*.part"))


def test_fetch_artifacts_rejects_in_project_dangling_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    artifacts = project / "artifacts"
    artifacts.mkdir(parents=True)
    link = artifacts / "link.bin"
    link.symlink_to(artifacts / "target.bin")
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: pytest.fail("符号链接不得发起 scp"),
    )
    with pytest.raises(FtwError) as caught:
        remote.fetch_artifacts(
            {"host": "h", "user": "u", "port": 22, "key": None},
            "job-1",
            project,
            [{"path": "artifacts/link.bin", "sha256": "0" * 64}],
        )
    assert caught.value.code == remote.EXIT_CONFIG


@pytest.mark.parametrize("bad_sha", ["   ", " abc "])
def test_fetch_artifacts_rejects_whitespace_sha256_pre_scp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_sha: str
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: pytest.fail("非法 sha256 不得发起 scp"),
    )
    with pytest.raises(FtwError) as caught:
        remote.fetch_artifacts(
            {"host": "h", "user": "u", "port": 22, "key": None},
            "job-1",
            project,
            [{"path": "artifacts/a.bin", "sha256": bad_sha}],
        )
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY


def test_agent_call_treats_whitespace_blocking_job_id_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None, "agent_port": 41000}
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"error": "GPU busy", "code": 17, "blocking_job_id": "   "}),
            stderr="",
        ),
    )
    with pytest.raises(FtwError) as caught:
        remote.dispatch_job(target, {"id": "job-ws"})
    assert caught.value.code == 17
    assert "占用任务" not in caught.value.message
    assert caught.value.hint == "同一张远端 GPU 同时只跑一个训练；等它结束或先 ftflow stop"


def test_fetch_artifacts_skips_log_dir_but_not_bare_logs_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    payload = b"bare logs file"
    digest = hashlib.sha256(payload).hexdigest()
    (project / "logs").write_bytes(payload)
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: pytest.fail("不应发起 scp"),
    )
    results = remote.fetch_artifacts(
        {"host": "h", "user": "u", "port": 22, "key": None},
        "job-1",
        project,
        [
            {"path": "./logs/a.log", "sha256": digest},
            {"path": "logs/a.log", "sha256": digest},
            {"path": "logs", "sha256": digest},
        ],
    )
    assert results == [{"path": "logs", "status": "skipped", "sha256": digest}]


# ---------------------------------------------------------------------------
# M3-B Task 4：probe_environment、双引擎远端容器与托管隔离 venv
# ---------------------------------------------------------------------------


def _env_line(**overrides: str) -> str:
    fields = {
        "os_name": "Linux",
        "arch": "x86_64",
        "accelerator": "cuda",
        "driver_version": "550.54.14",
        "cuda_max_version": "12.4",
        "gpu_name": "RTX 4090",
        "gpu_count": "1",
        "compute_capability": "8.9",
        "uid_gid": "1000:1000",
        "podman_available": "no",
        "podman_working": "no",
        "docker_available": "yes",
        "docker_working": "yes",
        "in_container_instance": "no",
        "python_executable": "/usr/bin/python3",
        "python_version": "Python 3.12.3",
        "torch_version": "2.6.0",
        "torch_cuda_version": "12.4",
        "engine_cli_present": "no",
        "managed_venv_exists": "no",
        "managed_venv_python": "",
        "disk_free_gb_kb": str(100 * 1024 * 1024),
    }
    fields.update(overrides)
    return "|".join(fields.values())


def test_probe_environment_parses_docker_host_and_uid_gid_variants(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "dk", "10.0.0.8", "rs")
    seen_timeouts: list[int | None] = []

    def fake_probe_run(argv, timeout=None):
        seen_timeouts.append(timeout)
        return SimpleNamespace(returncode=0, stdout=_env_line() + "\n", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_probe_run)
    env = remote.probe_environment(workspace, "dk")
    assert seen_timeouts == [remote.ENV_PROBE_TIMEOUT]
    assert env.source == "remote"
    assert env.os_name == "Linux" and env.arch == "x86_64"
    assert env.accelerator == "cuda" and env.cuda_max_version == "12.4"
    assert env.gpu_name == "RTX 4090" and env.gpu_count == 1
    assert env.compute_capability == 8.9
    assert env.uid_gid == "1000:1000"
    assert env.docker_available is True and env.docker_working is True
    assert env.podman_available is False and env.podman_working is False
    assert env.disk_free_gb == 100

    assert remote._parse_env_probe(_env_line(uid_gid="0:0")).uid_gid == "0:0"
    for bad_uid in ("", "root:root", "1000", "1000:1000\nextra", "-1:0"):
        assert remote._parse_env_probe(_env_line(uid_gid=bad_uid)).uid_gid is None

    assert remote._parse_env_probe(_env_line(accelerator="mps")).accelerator == "mps"
    assert remote._parse_env_probe(_env_line(accelerator="cpu")).accelerator == "cpu"
    assert remote._parse_env_probe(_env_line(accelerator="unknown")).accelerator == "cpu"


def test_probe_environment_container_instance_sanitization_and_bad_count(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    no_venv = remote._parse_env_probe(
        _env_line(
            docker_available="no",
            docker_working="no",
            in_container_instance="yes",
            managed_venv_exists="no",
            managed_venv_python="",
        )
    )
    assert no_venv.in_container_instance is True
    assert no_venv.managed_venv_exists is False and no_venv.managed_venv_python is None

    with_venv = remote._parse_env_probe(
        _env_line(
            docker_available="no",
            docker_working="no",
            in_container_instance="yes",
            managed_venv_exists="yes",
            managed_venv_python="/home/rs/.ftflow/venv/bin/python",
        )
    )
    assert with_venv.managed_venv_exists is True
    assert with_venv.managed_venv_python == "/home/rs/.ftflow/venv/bin/python"

    # 管道/换行清洗：在真实 sh 中运行 ENV_PROBE_SCRIPT，注入含 | 与换行的 gpu_name / torch。
    fake_bin = workspace / "fake_probe_bin"
    fake_bin.mkdir()
    smi = fake_bin / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-L" ]; then printf "GPU 0: RTX\\n"; exit 0; fi\n'
        'if [ "$1" = "--query-gpu=driver_version,compute_cap,name" ]; then '
        'printf "550.54|14, 8.9, RTX|4090\\r\\nline2\\n"; exit 0; fi\n'
        'printf "CUDA Version: 12.4\\n"\n',
        encoding="utf-8",
    )
    smi.chmod(0o755)
    fake_torch_dir = workspace / "fake_torch_pkg"
    fake_torch_dir.mkdir()
    (fake_torch_dir / "torch.py").write_text(
        '__version__ = "2.6.0|cu124\\n"\n'
        "class _Ver:\n"
        '    cuda = "12.4|rc\\n"\n'
        "version = _Ver()\n",
        encoding="utf-8",
    )
    cp = subprocess.run(
        ["sh", "-c", remote.ENV_PROBE_SCRIPT],
        env={
            "HOME": str(workspace),
            "PATH": f"{fake_bin}:/usr/bin:/bin",
            "PYTHONPATH": str(fake_torch_dir),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0
    live = remote._parse_env_probe(cp.stdout)
    assert live.accelerator == "cuda" and live.gpu_count == 1
    assert live.gpu_name == "RTX 4090"
    assert live.driver_version == "550.54 14"
    assert live.compute_capability == 8.9
    assert live.cuda_max_version == "12.4"
    assert live.torch_version == "2.6.0 cu124"
    assert live.torch_cuda_version == "12.4 rc"

    with pytest.raises(FtwError) as caught:
        remote._parse_env_probe("Linux|x86_64|cpu")
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY


def test_probe_environment_multiline_host_key_error_maps_to_verify_exit(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote.add_remote(workspace, "gpu", "10.0.0.5", "rs")
    multiline_err = (
        "@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n"
        "@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @\n"
        "@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n"
        "Please contact your system administrator.\n"
    )
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda _argv, timeout=None: SimpleNamespace(
            returncode=255, stdout="", stderr=multiline_err
        ),
    )
    with pytest.raises(FtwError) as caught:
        remote.probe_environment(workspace, "gpu")
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert caught.value.code != remote.EXIT_REMOTE_UNREACHABLE


def _run_fake_smi(
    workspace: Path, shell: str, name: str, body: str
) -> subprocess.CompletedProcess[str]:
    fake_bin = workspace / name
    fake_bin.mkdir()
    smi = fake_bin / "nvidia-smi"
    smi.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    smi.chmod(0o755)
    return subprocess.run(
        [shell, "-c", remote.ENV_PROBE_SCRIPT],
        env={"HOME": str(workspace), "PATH": f"{fake_bin}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_env_probe_script_dash_handles_nvidia_smi_error_and_valid_gpu(
    workspace: Path,
) -> None:
    import platform
    import shutil

    shell = shutil.which("dash") or "/bin/sh"
    # 1. nvidia-smi 退出码 9 且向 stdout 打 NVML 错误时，不得误判成 cuda 或污染元数据。
    cp_err = _run_fake_smi(
        workspace,
        shell,
        "smi_err_bin",
        'printf "Failed to initialize NVML: Driver/library version mismatch\\n"\nexit 9\n',
    )
    assert cp_err.returncode == 0
    err_env = remote._parse_env_probe(cp_err.stdout)
    is_apple_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
    assert err_env.accelerator == ("mps" if is_apple_arm else "cpu")
    assert err_env.gpu_count == 0
    assert err_env.driver_version is None and err_env.gpu_name is None
    assert err_env.cuda_max_version is None and err_env.compute_capability is None

    # 2. 合法 nvidia-smi 输出（含 GPU 0: 行）应准确解析全部 GPU 字段。
    cp_ok = _run_fake_smi(
        workspace,
        shell,
        "smi_ok_bin",
        'if [ "$1" = "-L" ]; then '
        'printf "GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-1234)\\n"; exit 0; fi\n'
        'if [ "$1" = "--query-gpu=driver_version,compute_cap,name" ]; then '
        'printf "550.54.14, 8.0, NVIDIA A100-SXM4-80GB\\n"; exit 0; fi\n'
        'printf "| NVIDIA-SMI 550.54.14  Driver Version: 550.54.14  CUDA Version: 12.4 |\\n"\n',
    )
    assert cp_ok.returncode == 0
    ok_env = remote._parse_env_probe(cp_ok.stdout)
    assert ok_env.accelerator == "cuda" and ok_env.gpu_count == 1
    assert ok_env.driver_version == "550.54.14" and ok_env.gpu_name == "NVIDIA A100-SXM4-80GB"
    assert ok_env.compute_capability == 8.0 and ok_env.cuda_max_version == "12.4"

    # 3. -L 成功但 --query-gpu 与裸 nvidia-smi 退出非零时，不泄漏错误文本。
    cp_partial = _run_fake_smi(
        workspace,
        shell,
        "smi_partial_bin",
        'if [ "$1" = "-L" ]; then printf "GPU 0: NVIDIA A100-SXM4-80GB\\n"; exit 0; fi\n'
        'printf "Failed to query GPU: CUDA Version: 99.9\\n"\nexit 9\n',
    )
    assert cp_partial.returncode == 0
    partial_env = remote._parse_env_probe(cp_partial.stdout)
    assert partial_env.accelerator == "cuda" and partial_env.gpu_count == 1
    assert partial_env.driver_version is None and partial_env.gpu_name is None
    assert partial_env.compute_capability is None and partial_env.cuda_max_version is None


def test_docker_remote_image_digest_build_and_ensure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}
    seen_cmds: list[str] = []

    def fake_run(argv, timeout=None):
        seen_cmds.append(argv[-1])
        if "docker image inspect" in argv[-1]:
            return SimpleNamespace(
                returncode=0,
                stdout=f"repo.example/ftflow@sha256:{'abcdef0123456789' * 4}\n",
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    assert (
        remote.remote_image_digest(target, "ftflow-train-gpu:0.1", engine="docker")
        == f"sha256:{'abcdef0123456789' * 4}"
    )
    assert "RepoDigests" in seen_cmds[-1]
    assert "{{else}}{{.Id}}{{end}}" in seen_cmds[-1]

    # RepoDigests 为空时 Docker template 回退输出 {{.Id}}，normalize_digest 原样保留 sha256。
    seen_cmds.clear()
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: (
            seen_cmds.append(argv[-1])
            or SimpleNamespace(
                returncode=0, stdout=f"sha256:{'deadbeef01234567' * 4}\n", stderr=""
            )
        ),
    )
    assert (
        remote.remote_image_digest(target, "ftflow-train-gpu:0.1", engine="docker")
        == f"sha256:{'deadbeef01234567' * 4}"
    )
    assert "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}" in seen_cmds[-1]

    with pytest.raises(FtwError) as bad_eng:
        remote.remote_image_digest(target, "ftflow-runtime:0.1", engine="lxc")
    assert bad_eng.value.code == remote.EXIT_CONFIG

    # build_remote_image 必须将 engine 透传进 remote_image_digest，且仅 GPU 镜像带 build-arg。
    digest_engines: list[str] = []
    monkeypatch.setattr(
        remote,
        "remote_image_digest",
        lambda _t, _i, *, engine="podman": digest_engines.append(engine) or "sha256:1234",
    )
    seen_cmds.clear()
    build_args = {
        "TORCH_VERSION": "2.6.0",
        "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu124",
        "INSTALL_FLASH_ATTN": "0",
    }
    digest = remote.build_remote_image(
        target, "ftflow-train-gpu:0.1", engine="docker", build_args=build_args
    )
    assert digest == "sha256:1234"
    assert digest_engines == ["docker"]
    build_cmd = next(c for c in seen_cmds if "docker build" in c)
    assert "--build-arg TORCH_VERSION=2.6.0" in build_cmd
    assert (
        f"--build-arg {shlex.quote('TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124')}"
        in build_cmd
    )

    seen_cmds.clear()
    remote.build_remote_image(
        target, "ftflow-runtime:0.1", engine="docker", build_args=build_args
    )
    runtime_build = next(c for c in seen_cmds if "docker build" in c)
    assert "--build-arg" not in runtime_build

    # ensure_remote_image 在缺失时按 docker 构建并校验 digest。
    state = {"built": False}
    monkeypatch.setattr(
        remote,
        "remote_image_digest",
        lambda _t, _i, *, engine="podman": (
            "sha256:9999" if state["built"] and engine == "docker" else ""
        ),
    )

    def mark_built(_t, _i, *, engine="podman", build_args=None):
        assert engine == "docker" and build_args == build_args_expected
        state["built"] = True
        return "sha256:9999"

    build_args_expected = {"TORCH_VERSION": "2.6.0"}
    monkeypatch.setattr(remote, "build_remote_image", mark_built)
    assert (
        remote.ensure_remote_image(
            target,
            "ftflow-train-gpu:0.1",
            "sha256:9999",
            engine="docker",
            build_args=build_args_expected,
        )
        == "sha256:9999"
    )


@pytest.mark.parametrize(
    ("gpu", "expected_args"),
    [
        ("all", ["--gpus", "all"]),
        ("0", ["--gpus", "device=0"]),
        ("0,1", ["--gpus", '"device=0,1"']),
    ],
)
def test_docker_gpu_plan_quotes_csv_and_reports_engine_error(
    monkeypatch: pytest.MonkeyPatch, gpu: str, expected_args: list[str]
) -> None:
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}
    seen_cmds: list[str] = []

    def fake_run(argv, timeout=None):
        cmd = argv[-1]
        seen_cmds.append(cmd)
        if cmd.strip() == "uname -s":
            return SimpleNamespace(returncode=0, stdout="Linux\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    args = remote.gpu_plan(target, "ftflow-train-gpu:0.1", gpu, engine="docker")
    assert args == expected_args
    probe_cmd = next(c for c in seen_cmds if "docker run --rm" in c)
    assert shlex.quote(expected_args[1]) in probe_cmd

    def fail_probe(argv, timeout=None):
        if argv[-1].strip() == "uname -s":
            return SimpleNamespace(returncode=0, stdout="Linux\n", stderr="")
        return SimpleNamespace(returncode=125, stdout="", stderr="could not select device driver")

    monkeypatch.setattr("ftflow.deploy.remote._run", fail_probe)
    with pytest.raises(FtwError) as caught:
        remote.gpu_plan(target, "ftflow-train-gpu:0.1", gpu, engine="docker")
    assert caught.value.code == remote.EXIT_ENV_PRECHECK
    assert "docker" in caught.value.message


def test_build_container_train_argv_isolates_uid_gid_and_keeps_legacy_5arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(remote, "remote_home", lambda _t: "/home/rs")
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}
    job_id = "job-20260101-120000-abcd"

    with_user = remote.build_container_train_argv(
        target,
        job_id,
        "experiments/exp-001/recipe.yaml",
        remote.RemoteContainerOptions(
            image="ftflow-train-gpu:0.1",
            extra_args=["--gpus", "all"],
            engine="docker",
            user="1000:1000",
        ),
    )
    assert with_user[0] == "docker"
    rm_idx = with_user.index("--rm")
    assert with_user[rm_idx + 1 : rm_idx + 3] == ["--user", "1000:1000"]

    for omitted in ("0:0", None):
        argv = remote.build_container_train_argv(
            target,
            job_id,
            "experiments/exp-001/recipe.yaml",
            remote.RemoteContainerOptions(
                image="ftflow-train-gpu:0.1",
                extra_args=["--gpus", "all"],
                engine="docker",
                user=omitted,
            ),
        )
        assert "--user" not in argv

    legacy = remote.container_train_argv(
        target,
        job_id,
        "experiments/exp-001/recipe.yaml",
        "ftflow-runtime:0.1",
        ["--device", "nvidia.com/gpu=all"],
    )
    assert legacy[0] == "podman" and "--userns=keep-id" in legacy


def test_ensure_remote_managed_venv_reuse_bootstrap_cpu_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ftflow.core import runtime_plan

    target = {
        "host": "10.0.0.5",
        "user": "rs",
        "port": 22,
        "key": None,
        "python": "/opt/my py/python3",
    }
    monkeypatch.setattr(remote, "remote_home", lambda _t: "/home/rs")
    cmds: list[str] = []

    def fake_ok(argv, timeout=None):
        cmd = argv[-1]
        cmds.append(cmd)
        if "df -Pk" in cmd:
            return SimpleNamespace(returncode=0, stdout=str(20 * 1024 * 1024) + "\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_ok)

    # 1. 复用已有 venv：跳过 pip install。
    reuse_plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        python_executable="/home/rs/.ftflow/venv/bin/python",
        needs_venv_bootstrap=False,
    )
    assert remote.ensure_remote_managed_venv(target, reuse_plan) == (
        "/home/rs/.ftflow/venv/bin/python"
    )
    assert len(cmds) == 1 and "test -x" in cmds[0] and "pip" not in cmds[0]

    # 2. GPU 首次引导 + disk_free_gb=None 触发 df -Pk + 引号包裹 python 路径 + 两段均钉死 torch。
    cmds.clear()
    boot_plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        cuda_wheel=runtime_plan.CudaWheelSpec(
            cuda_tag="cu124",
            torch_version="2.6.0",
            torch_index_url="https://download.pytorch.org/whl/cu124",
        ),
        python_executable=".ftflow/venv/bin/python",
        needs_venv_bootstrap=True,
    )
    py_path = remote.ensure_remote_managed_venv(target, boot_plan, disk_free_gb=None)
    assert py_path == "/home/rs/.ftflow/venv/bin/python"
    assert any("df -Pk" in c for c in cmds)
    boot_cmd = next(c for c in cmds if "-m venv" in c)
    assert f'{shlex.quote("/opt/my py/python3")} -m venv "$stage"' in boot_cmd
    assert 'stage="$HOME/.ftflow/venv.staging.$$"' in boot_cmd
    assert 'backup="$HOME/.ftflow/venv.backup.$$"' in boot_cmd
    assert 'touch "$stage/.ftflow-venv-ready"' in boot_cmd
    assert 'mv "$target" "$backup"' in boot_cmd
    assert 'mv "$stage" "$target"' in boot_cmd
    assert 'mv "$backup" "$target"' in boot_cmd
    assert 'rm -rf "$backup"' in boot_cmd
    segments = [seg.strip() for seg in boot_cmd.split("&&")]
    pip_cmds = [seg for seg in segments if '"$stage/bin/pip" install' in seg]
    assert len(pip_cmds) == 2
    torch_cmd, pkgs_cmd = pip_cmds[0], pip_cmds[1]
    assert "torch==2.6.0" in torch_cmd
    assert "https://download.pytorch.org/whl/cu124" in torch_cmd
    for expected in (
        "torch==2.6.0",
        "llamafactory==0.9.5",
        "bitsandbytes==0.51.0",
        "modelscope==1.40.2",
        "liger-kernel==0.8.6",
    ):
        assert expected in pkgs_cmd

    # 3. CPU-only Linux（cuda_wheel is None）：无 --index-url，pkgs 无 torch==。
    cmds.clear()
    cpu_plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        cuda_wheel=None,
        python_executable=".ftflow/venv/bin/python",
        needs_venv_bootstrap=True,
    )
    assert remote.ensure_remote_managed_venv(target, cpu_plan, disk_free_gb=20) == (
        "/home/rs/.ftflow/venv/bin/python"
    )
    cpu_cmd = next(c for c in cmds if "-m venv" in c)
    cpu_pip_cmds = [seg.strip() for seg in cpu_cmd.split("&&") if '"$stage/bin/pip" install' in seg]
    cpu_pkgs_cmd = cpu_pip_cmds[-1]
    assert "--index-url" not in cpu_cmd and "llamafactory==0.9.5" in cpu_pkgs_cmd
    assert "torch==" not in cpu_pkgs_cmd

    # 4. 磁盘不足 fail-closed。
    with pytest.raises(FtwError) as low_disk:
        remote.ensure_remote_managed_venv(target, boot_plan, disk_free_gb=5)
    assert low_disk.value.code == remote.EXIT_ENV_PRECHECK

    # 5. 非白名单 torch_index_url fail-closed（不发 SSH）。
    cmds.clear()
    bad_plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        cuda_wheel=runtime_plan.CudaWheelSpec(
            cuda_tag="cu124",
            torch_version="2.6.0",
            torch_index_url="https://evil.example/whl/cu124",
        ),
        needs_venv_bootstrap=True,
    )
    with pytest.raises(FtwError) as bad_url:
        remote.ensure_remote_managed_venv(target, bad_plan, disk_free_gb=20)
    assert bad_url.value.code == remote.EXIT_CONFIG
    assert cmds == []


def test_ensure_remote_managed_venv_error_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    from ftflow.core import runtime_plan

    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None, "python": "python3"}
    reuse_plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        python_executable="/home/rs/.ftflow/venv/bin/python",
        needs_venv_bootstrap=False,
    )
    boot_plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        cuda_wheel=runtime_plan.CudaWheelSpec(
            cuda_tag="cu124",
            torch_version="2.6.0",
            torch_index_url="https://download.pytorch.org/whl/cu124",
        ),
        needs_venv_bootstrap=True,
    )

    # _verify_existing_venv 不可执行 -> EXIT_ENV_PRECHECK (10)。
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(returncode=1, stdout="", stderr=""),
    )
    with pytest.raises(FtwError) as non_exec:
        remote.ensure_remote_managed_venv(target, reuse_plan)
    assert non_exec.value.code == remote.EXIT_ENV_PRECHECK
    assert "不可执行" in non_exec.value.message

    # _verify_existing_venv 与 bootstrap 遇到 SSH returncode 255 -> 保留 13/18。
    for stderr_text, expected_code in (
        ("ssh: connect to host 10.0.0.5 port 22: Connection refused\n", 13),
        ("WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!\nHost key verification failed.\n", 18),
    ):
        monkeypatch.setattr(
            "ftflow.deploy.remote._run",
            lambda argv, timeout=None, _err=stderr_text: SimpleNamespace(
                returncode=255, stdout="", stderr=_err
            ),
        )
        with pytest.raises(FtwError) as verify_ssh:
            remote.ensure_remote_managed_venv(target, reuse_plan)
        assert verify_ssh.value.code == expected_code

        with pytest.raises(FtwError) as boot_ssh:
            remote.ensure_remote_managed_venv(target, boot_plan, disk_free_gb=20)
        assert boot_ssh.value.code == expected_code

    # bootstrap 非 255 失败 -> EXIT_ENV_PRECHECK (10)。
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=1, stdout="", stderr="No module named venv\n"
        ),
    )
    with pytest.raises(FtwError) as boot_fail:
        remote.ensure_remote_managed_venv(target, boot_plan, disk_free_gb=20)
    assert boot_fail.value.code == remote.EXIT_ENV_PRECHECK
    assert "No module named venv" in boot_fail.value.message


def test_stop_agent_validates_positive_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 1：_stop_agent 校验 pid 为正整数，拒绝注入串/布尔/非正数。"""
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None}
    calls: list[str] = []

    def fake_run(argv, timeout=None):
        calls.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout='{"running": false}', stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    for bad_pid in ("123; id", 0, -5, True, False, None, "abc", "12.3"):
        with pytest.raises(FtwError) as caught:
            remote._stop_agent(target, {"running": True, "unit": "nohup", "pid": bad_pid})
        assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert calls == []

    for ok_pid in (4321, "4321"):
        calls.clear()
        remote._stop_agent(target, {"running": True, "unit": "nohup", "pid": ok_pid})
        assert calls[0] == "kill 4321 2>/dev/null || true"


def test_remote_mkdir_paths_are_shell_quoted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1：ensure_remote_cache 与 sync_project 对含空格或元字符路径做 shell 转义。"""
    target = {"host": "h", "user": "u", "port": 22, "key": None}
    calls: list[str] = []

    def fake_run(argv, timeout=None):
        calls.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout="/home/my user/$(id)\n", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    remote.ensure_remote_cache(target)
    assert calls[-1] == f"mkdir -p {shlex.quote('/home/my user/$(id)/.ftflow/cache')}"

    calls.clear()
    project = tmp_path / "proj"
    evil_rel = "sub $(id)/item.txt"
    evil_file = project / evil_rel
    evil_file.parent.mkdir(parents=True)
    evil_file.write_text("x", encoding="utf-8")
    remote.sync_project(target, project, "job-1", extra=(evil_rel,))
    mkdir_cmd = next(c for c in calls if c.startswith("mkdir -p"))
    assert mkdir_cmd == f'mkdir -p "$HOME"/{shlex.quote(".ftflow/runs/job-1/sub $(id)")}'


def test_agent_call_script_timeout_and_unreachable_exit_13(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 1：_build_agent_call_script 设 timeout=15，网络异常返回 code=13。"""
    import socket
    import sys

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    script = remote._build_agent_call_script(closed_port, "GET", "/jobs/j1/telemetry", None)
    assert "timeout=15" in script
    cp = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert cp.returncode == 0
    payload = json.loads(cp.stdout)
    assert payload["code"] == remote.EXIT_REMOTE_UNREACHABLE
    assert payload["error"]

    # agent_call 将 code=13 透传为 FtwError(EXIT_REMOTE_UNREACHABLE)，且按 SSH timeout 收敛。
    target = {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None, "agent_port": 41000}
    seen_scripts: list[str] = []

    def fake_run(argv, timeout=None):
        seen_scripts.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout=cp.stdout, stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError) as caught:
        remote.agent_call(target, "GET", "/jobs/j1/telemetry", timeout=10)
    assert caught.value.code == remote.EXIT_REMOTE_UNREACHABLE
    assert "timeout=8" in seen_scripts[0]


def test_managed_venv_atomic_bootstrap_and_probe_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1：staging 引导失败自动清理且不留半成品；ENV_PROBE_SCRIPT 校验就绪哨兵。"""
    from ftflow.core import runtime_plan

    home = tmp_path / "home"
    home.mkdir()
    fake_py = tmp_path / "fake_py"
    fake_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        '  mkdir -p "$3/bin"\n'
        '  cat > "$3/bin/pip" <<\'EOF\'\n'
        "#!/bin/sh\n"
        'if [ "${FAIL_PIP:-0}" = "1" ]; then echo pip-boom >&2; exit 1; fi\n'
        'exit 0\n'
        "EOF\n"
        '  chmod 755 "$3/bin/pip"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/python"\n'
        '  chmod 755 "$3/bin/python"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    target = {"host": "h", "user": "u", "port": 22, "key": None, "python": str(fake_py)}
    plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        python_executable=".ftflow/venv/bin/python",
        needs_venv_bootstrap=True,
    )
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(home))

    for fail_pip in ("1", "0"):
        def run_local(argv, timeout=None, _fail=fail_pip):
            cp = subprocess.run(
                ["sh", "-c", argv[-1]],
                env={"HOME": str(home), "PATH": "/usr/bin:/bin", "FAIL_PIP": _fail},
                capture_output=True,
                text=True,
                check=False,
            )
            return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

        monkeypatch.setattr("ftflow.deploy.remote._run", run_local)
        if fail_pip == "1":
            with pytest.raises(FtwError) as caught:
                remote.ensure_remote_managed_venv(target, plan, disk_free_gb=20)
            assert caught.value.code == remote.EXIT_ENV_PRECHECK
            assert not (home / ".ftflow" / "venv").exists()
            assert not list((home / ".ftflow").glob("venv.staging.*"))
        else:
            py_path = remote.ensure_remote_managed_venv(target, plan, disk_free_gb=20)
            assert py_path == f"{home}/.ftflow/venv/bin/python"
            assert (home / ".ftflow" / "venv" / ".ftflow-venv-ready").is_file()
            assert not list((home / ".ftflow").glob("venv.staging.*"))

    # ENV_PROBE_SCRIPT：半成品 venv -> False；带哨兵 -> True；仅 llamafactory-cli -> True。
    def probe() -> bool:
        cp = subprocess.run(
            ["sh", "-c", remote.ENV_PROBE_SCRIPT],
            env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert cp.returncode == 0
        return remote._parse_env_probe(cp.stdout).managed_venv_exists

    assert probe() is True
    (home / ".ftflow" / "venv" / ".ftflow-venv-ready").unlink()
    assert probe() is False
    cli = home / ".ftflow" / "venv" / "bin" / "llamafactory-cli"
    cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    cli.chmod(0o755)
    assert probe() is True


def test_install_unit_and_managed_venv_backup_swap_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix round：_install_unit 转义远端路径；venv 切换失败回滚备份且保留旧 venv。"""
    seen_cmds: list[str] = []

    def fake_unit_run(argv, timeout=None):
        seen_cmds.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_unit_run)
    unit_target = {"host": "h", "user": "u", "port": 22, "key": None}
    remote._install_unit(unit_target, "/usr/bin/python3", 41234)
    assert 'mkdir -p "$HOME"/.config/systemd/user' in seen_cmds[0]
    assert '> "$HOME"/.config/systemd/user/ftflow-agent.service' in seen_cmds[0]

    from ftflow.core import runtime_plan

    home = tmp_path / "home"
    old_venv = home / ".ftflow" / "venv"
    old_venv.mkdir(parents=True)
    (old_venv / "old-marker").write_text("keep-old", encoding="utf-8")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_py = fake_bin / "fake_py"
    fake_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        '  mkdir -p "$3/bin"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/pip"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/python"\n'
        '  chmod 755 "$3/bin/pip" "$3/bin/python"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    # 仅在将 staging 移入 target 时失败，验证备份自动回滚到旧 venv。
    fake_mv = fake_bin / "mv"
    fake_mv.write_text(
        "#!/bin/sh\n"
        'case "$1" in *.staging.*) echo mv-boom >&2; exit 1;; esac\n'
        "exec /bin/mv \"$@\"\n",
        encoding="utf-8",
    )
    fake_mv.chmod(0o755)
    target = {"host": "h", "user": "u", "port": 22, "key": None, "python": str(fake_py)}
    plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        python_executable=".ftflow/venv/bin/python",
        needs_venv_bootstrap=True,
    )
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(home))

    def run_fail_swap(argv, timeout=None):
        cp = subprocess.run(
            ["sh", "-c", argv[-1]],
            env={"HOME": str(home), "PATH": f"{fake_bin}:/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_fail_swap)
    with pytest.raises(FtwError) as caught:
        remote.ensure_remote_managed_venv(target, plan, disk_free_gb=20)
    assert caught.value.code == remote.EXIT_ENV_PRECHECK
    assert (old_venv / "old-marker").read_text(encoding="utf-8") == "keep-old"
    assert not list((home / ".ftflow").glob("venv.staging.*"))
    assert not list((home / ".ftflow").glob("venv.backup.*"))

    # mv 正常时替换旧 venv 并清理 backup 与 staging。
    def run_ok_swap(argv, timeout=None):
        cp = subprocess.run(
            ["sh", "-c", argv[-1]],
            env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_ok_swap)
    assert remote.ensure_remote_managed_venv(target, plan, disk_free_gb=20) == (
        f"{home}/.ftflow/venv/bin/python"
    )
    assert not (old_venv / "old-marker").exists()
    assert (old_venv / ".ftflow-venv-ready").is_file()
    assert not list((home / ".ftflow").glob("venv.staging.*"))
    assert not list((home / ".ftflow").glob("venv.backup.*"))


def test_remote_module_imports_without_posix_modules() -> None:
    """Windows 兼容：import ftflow.deploy.remote 不在顶层导入 pty / fcntl / termios。"""
    import os
    import sys

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ftflow.__file__).resolve().parents[1])
    code = (
        "import sys; "
        "sys.modules['pty'] = None; "
        "sys.modules['fcntl'] = None; "
        "sys.modules['termios'] = None; "
        "import ftflow.deploy.remote as r; "
        "assert len(r.local_build()) == 16"
    )
    cp = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr


def test_stage_minimal_package_contains_only_stdlib_agent_files(tmp_path: Path) -> None:
    """_stage_minimal_package 仅打包最小 5 文件且可在隔离 PYTHONPATH 跑 --version。"""
    import sys

    package = remote._package_dir(Path.cwd())
    staged = remote._stage_minimal_package(tmp_path, package)
    rel_files = sorted(
        path.relative_to(staged).as_posix() for path in staged.rglob("*") if path.is_file()
    )
    assert rel_files == [
        "__init__.py",
        "core/__init__.py",
        "core/vram.py",
        "deploy/__init__.py",
        "deploy/remote_agent.py",
    ]
    assert (staged / "core" / "__init__.py").read_text(encoding="utf-8") == ""
    cp = subprocess.run(
        [sys.executable, "-m", "ftflow.deploy.remote_agent", "--version"],
        env={"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, cp.stderr
    assert json.loads(cp.stdout)["version"] == ftflow.__version__


def test_managed_venv_trap_restores_backup_when_terminated_mid_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """在 mv target->backup 与 mv stage->target 之间收到 SIGTERM 时，trap 自动恢复旧 venv。"""
    from ftflow.core import runtime_plan

    home = tmp_path / "home"
    old_venv = home / ".ftflow" / "venv"
    old_venv.mkdir(parents=True)
    (old_venv / "old-marker").write_text("keep-old", encoding="utf-8")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_py = fake_bin / "fake_py"
    fake_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        '  mkdir -p "$3/bin"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/pip"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/python"\n'
        '  chmod 755 "$3/bin/pip" "$3/bin/python"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    # 第一次 mv（target -> backup）完成后向父 shell 发 SIGTERM，模拟两次 mv 间被杀。
    fake_mv = fake_bin / "mv"
    fake_mv.write_text(
        "#!/bin/sh\n"
        '/bin/mv "$@" || exit $?\n'
        'case "$2" in *.backup.*) kill -TERM "$PPID";; esac\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake_mv.chmod(0o755)
    target = {"host": "h", "user": "u", "port": 22, "key": None, "python": str(fake_py)}
    plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        python_executable=".ftflow/venv/bin/python",
        needs_venv_bootstrap=True,
    )
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(home))

    def run_kill_mid_swap(argv, timeout=None):
        cp = subprocess.run(
            ["sh", "-c", argv[-1]],
            env={"HOME": str(home), "PATH": f"{fake_bin}:/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_kill_mid_swap)
    with pytest.raises(FtwError) as caught:
        remote.ensure_remote_managed_venv(target, plan, disk_free_gb=20)
    assert caught.value.code == remote.EXIT_ENV_PRECHECK
    assert (old_venv / "old-marker").read_text(encoding="utf-8") == "keep-old"
    assert not (old_venv / ".ftflow-venv-ready").exists()
    assert not list((home / ".ftflow").glob("venv.staging.*"))
    assert not list((home / ".ftflow").glob("venv.backup.*"))


def test_managed_venv_relocates_scripts_activate_preserves_binary_and_disables_mux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 1：改写 #! 脚本、sh wrapper 与 activate*（含 prompt），保留 ELF，禁用 mux。"""
    import sys

    from ftflow.core import runtime_plan

    home = tmp_path / "home"
    home.mkdir()
    elf_bytes = b"\x7fELF\x00\x01\x02" + b"payload-venv.staging-keep\x00\xff"
    elf_literal = repr(elf_bytes)
    fake_py = tmp_path / "fake_py"
    fake_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        f'  {shlex.quote(sys.executable)} -m venv --without-pip "$3" || exit $?\n'
        '  stage_name="${3##*/}"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/pip"\n'
        '  chmod 755 "$3/bin/pip"\n'
        '  printf "#!%s/bin/python\\nprint(\\"RELOC_OK\\")\\n" "$3" > "$3/bin/console-ok"\n'
        '  chmod 755 "$3/bin/console-ok"\n'
        '  printf "#! %s/bin/python\\nprint(\\"SPACE_BANG_OK\\")\\n" "$3" '
        '> "$3/bin/space-bang-ok"\n'
        '  chmod 755 "$3/bin/space-bang-ok"\n'
        '  printf "#!%s/bin/python\\nprint(\\"PRIV_OK\\")\\n" "$3" > "$3/bin/priv-ok"\n'
        '  chmod 700 "$3/bin/priv-ok"\n'
        '  printf "#!%s/bin/python\\nprint(\\"NONEXEC_OK\\")\\n" "$3" > "$3/bin/nonexec-ok"\n'
        '  chmod 644 "$3/bin/nonexec-ok"\n'
        '  ln -s console-ok "$3/bin/link-ok"\n'
        '  : > "$3/bin/empty-file"\n'
        '  printf "#!/bin/sh\\n\'\'\'exec\' \'%s/bin/python\' \\"\\$0\\" \\"\\$@\\"\\n'
        '\' \'\'\'\\nprint(\\"LONG_OK\\")\\n" "$3" > "$3/bin/long-ok"\n'
        '  chmod 755 "$3/bin/long-ok"\n'
        '  printf "#!/bin/sh -e\\n\'\'\'exec\' \'%s/bin/python\' \\"\\$0\\" \\"\\$@\\"\\n'
        '\' \'\'\'\\nprint(\\"FLAG_WRAPPER_OK\\")\\n" "$3" > "$3/bin/flag-wrapper-ok"\n'
        '  chmod 755 "$3/bin/flag-wrapper-ok"\n'
        '  printf "VIRTUAL_ENV=\\"%s\\"\\nVIRTUAL_ENV_PROMPT=\'(%s) \'\\n" "$3" "$stage_name" '
        '>> "$3/bin/activate"\n'
        '  printf "setenv VIRTUAL_ENV \\"%s\\"\\nset prompt = \\"(%s) \\$prompt\\"\\n" '
        '"$3" "$stage_name" >> "$3/bin/activate.csh"\n'
        '  printf "set -gx VIRTUAL_ENV \\"%s\\"\\nprintf \\"(%s) \\"\\n" '
        '"$3" "$stage_name" >> "$3/bin/activate.fish"\n'
        '  printf "\\$env:VIRTUAL_ENV = \\"%s\\"\\n" "$3" > "$3/bin/Activate.ps1"\n'
        f'  {shlex.quote(sys.executable)} -c '
        f'"import pathlib; pathlib.Path(\'$3/bin/elf-tool\').write_bytes({elf_literal})" '
        '|| exit $?\n'
        '  chmod 755 "$3/bin/elf-tool"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    target = {"host": "h", "user": "u", "port": 22, "key": None, "python": str(fake_py)}
    plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        python_executable=".ftflow/venv/bin/python",
        needs_venv_bootstrap=True,
    )
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(home))
    seen_argvs: list[list[str]] = []

    def run_local(argv, timeout=None):
        seen_argvs.append(list(argv))
        cp = subprocess.run(
            ["sh", "-c", argv[-1]],
            env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_local)
    py_path = remote.ensure_remote_managed_venv(target, plan, disk_free_gb=20)
    target_dir = home / ".ftflow" / "venv"
    assert py_path == f"{target_dir}/bin/python"
    assert len(seen_argvs) == 1
    boot_argv = seen_argvs[0]
    assert boot_argv[0] == "ssh"
    opts = _options(boot_argv)
    assert "ControlMaster=no" in opts and "ControlPath=none" in opts
    assert opts.index("ControlMaster=no") < opts.index("ControlMaster=auto")
    assert opts.index("ControlPath=none") < opts.index(f"ControlPath={remote.SSH_CONTROL_PATH}")
    from ftflow.deploy._remote_venv import _disable_control_master

    abs_ssh = _disable_control_master(["/usr/bin/ssh", "-o", "ControlMaster=auto"])
    assert abs_ssh[:5] == ["/usr/bin/ssh", "-o", "ControlMaster=no", "-o", "ControlPath=none"]
    assert _disable_control_master(["scp", "a", "b"]) == ["scp", "a", "b"]

    for name, expected_out in (
        ("console-ok", "RELOC_OK"),
        ("space-bang-ok", "SPACE_BANG_OK"),
        ("priv-ok", "PRIV_OK"),
        ("long-ok", "LONG_OK"),
        ("flag-wrapper-ok", "FLAG_WRAPPER_OK"),
    ):
        cp = subprocess.run(
            [str(target_dir / "bin" / name)], capture_output=True, text=True, check=False
        )
        assert cp.returncode == 0 and cp.stdout.strip() == expected_out, (name, cp.stderr)
    assert ((target_dir / "bin" / "priv-ok").stat().st_mode & 0o777) == 0o700
    assert (target_dir / "bin" / "link-ok").is_symlink()
    assert (target_dir / "bin" / "empty-file").read_bytes() == b""
    nonexec = target_dir / "bin" / "nonexec-ok"
    assert (nonexec.stat().st_mode & 0o777) == 0o644
    assert f"#!{target_dir}/bin/python" in nonexec.read_text(encoding="utf-8")
    for act_name in ("activate", "activate.csh", "activate.fish", "Activate.ps1"):
        content = (target_dir / "bin" / act_name).read_text(encoding="utf-8")
        assert str(target_dir) in content
        assert "venv.staging" not in content
        if act_name != "Activate.ps1":
            assert "(venv)" in content
    assert (target_dir / "bin" / "elf-tool").read_bytes() == elf_bytes

    # 含空格、正则元字符与单引号的 $HOME（o'brien (a+b)）。
    special_home = tmp_path / "o'brien (a+b)"
    special_home.mkdir()
    special_py = tmp_path / "special_py"
    special_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        '  mkdir -p "$3/bin"\n'
        '  stage_name="${3##*/}"\n'
        "  stage_q=$(printf '%s' \"$3\" | sed \"s/'/'\\\\\\\\''/g\")\n"
        '  printf "#!/bin/sh\\necho QUOTE_PY_OK\\n" > "$3/bin/python"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/pip"\n'
        '  printf "#!/bin/sh -e\\n\'\'\'exec\' \'%s/bin/python\' \\"\\$0\\" \\"\\$@\\"\\n'
        '\' \'\'\'\\n" "$stage_q" > "$3/bin/quote-wrap"\n'
        '  printf "VIRTUAL_ENV=\'%s\'\\nVIRTUAL_ENV_PROMPT=\'(%s) \'\\n" '
        '"$stage_q" "$stage_name" > "$3/bin/activate"\n'
        '  printf "set -gx VIRTUAL_ENV \\"%s\\"\\nprintf \\"(%s) \\"\\n" '
        '"$3" "$stage_name" > "$3/bin/activate.fish"\n'
        '  chmod 755 "$3/bin/python" "$3/bin/pip" "$3/bin/quote-wrap"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    special_py.chmod(0o755)
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(special_home))

    def run_special(argv, timeout=None):
        cp = subprocess.run(
            ["sh", "-c", argv[-1]],
            env={"HOME": str(special_home), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_special)
    special_target = {"host": "h", "user": "u", "port": 22, "key": None, "python": str(special_py)}
    remote.ensure_remote_managed_venv(special_target, plan, disk_free_gb=20)
    special_venv = special_home / ".ftflow" / "venv"
    q_cp = subprocess.run(
        [str(special_venv / "bin" / "quote-wrap")], capture_output=True, text=True, check=False
    )
    assert q_cp.returncode == 0 and q_cp.stdout.strip() == "QUOTE_PY_OK", q_cp.stderr
    act_q = (special_venv / "bin" / "activate").read_text(encoding="utf-8")
    assert str(special_venv).replace("'", "'\\''") in act_q
    assert "(venv)" in act_q and "venv.staging" not in act_q
    fish_q = (special_venv / "bin" / "activate.fish").read_text(encoding="utf-8")
    assert str(special_venv) in fish_q and "(venv)" in fish_q and "venv.staging" not in fish_q

    # 缺少 od 时必须 fail-closed（不得放过重定位与校验）。
    import shutil

    no_od_bin = tmp_path / "no_od_bin"
    no_od_bin.mkdir()
    for tool in ("mkdir", "rm", "mv", "cp", "chmod", "dd", "awk", "sed", "tail", "tr", "touch"):
        found = shutil.which(tool)
        if found:
            (no_od_bin / tool).symlink_to(found)
    no_od_home = tmp_path / "no_od_home"
    no_od_home.mkdir()
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(no_od_home))

    def run_no_od(argv, timeout=None):
        cp = subprocess.run(
            ["/bin/sh", "-c", argv[-1]],
            env={"HOME": str(no_od_home), "PATH": str(no_od_bin)},
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_no_od)
    with pytest.raises(FtwError) as missing_od:
        remote.ensure_remote_managed_venv(special_target, plan, disk_free_gb=20)
    assert missing_od.value.code == remote.EXIT_ENV_PRECHECK
    assert "missing dd/od" in missing_od.value.message
    assert not (no_od_home / ".ftflow" / "venv").exists()
    assert not list((no_od_home / ".ftflow").glob("venv.staging.*"))

    # Fail-closed：未改写的 #!/bin/sh line 2 引用 $stage/ 时必须失败并清理 staging。
    bad_home = tmp_path / "bad_home"
    bad_home.mkdir()
    bad_py = tmp_path / "bad_py"
    bad_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        '  mkdir -p "$3/bin"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/pip"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/python"\n'
        '  printf "#!/bin/sh\\necho %s/bin/python\\n" "$3" > "$3/bin/broken"\n'
        '  chmod 755 "$3/bin/pip" "$3/bin/python" "$3/bin/broken"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    bad_py.chmod(0o755)
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(bad_home))

    def run_bad(argv, timeout=None):
        cp = subprocess.run(
            ["sh", "-c", argv[-1]],
            env={"HOME": str(bad_home), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)

    monkeypatch.setattr("ftflow.deploy.remote._run", run_bad)
    bad_target = {"host": "h", "user": "u", "port": 22, "key": None, "python": str(bad_py)}
    with pytest.raises(FtwError) as caught:
        remote.ensure_remote_managed_venv(bad_target, plan, disk_free_gb=20)
    assert caught.value.code == remote.EXIT_ENV_PRECHECK
    assert "unrelocated sh wrapper" in caught.value.message
    assert not (bad_home / ".ftflow" / "venv").exists()
    assert not list((bad_home / ".ftflow").glob("venv.staging.*"))


def test_python_detect_and_env_probe_discover_conda_python(tmp_path: Path) -> None:
    """Fix 3：PATH 的 python3 为 3.10 时，探测脚本发现 $HOME/miniconda3/envs/py312/bin/python。"""
    import shutil

    shell = shutil.which("dash") or "/bin/sh"
    home = tmp_path / "home"
    home.mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sys_py = fake_bin / "python3"
    sys_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-V" ]; then echo "Python 3.10.12"; exit 0; fi\n'
        'if [ "$1" = "-c" ]; then\n'
        '  case "$2" in *version_info*) echo "3.10"; exit 0;; *) exit 1;; esac\n'
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    sys_py.chmod(0o755)
    # 屏蔽宿主 PATH 上的 python3.11–3.13，确保探测一路回落到 conda 环境候选。
    for shadowed in ("python3.13", "python3.12", "python3.11"):
        stub = fake_bin / shadowed
        stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        stub.chmod(0o755)
    conda_py = home / "miniconda3" / "envs" / "py312" / "bin" / "python"
    conda_py.parent.mkdir(parents=True)
    conda_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-V" ]; then echo "Python 3.12.7"; exit 0; fi\n'
        'if [ "$1" = "-c" ]; then\n'
        '  case "$2" in *version_info*) echo "3.12"; exit 0;; *) exit 1;; esac\n'
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    conda_py.chmod(0o755)
    env = {"HOME": str(home), "PATH": f"{fake_bin}:/usr/bin:/bin"}
    absent = str(tmp_path / "absent")

    def isolate_host_candidates(script: str) -> str:
        for prefix in (
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
            "/opt/conda",
            "/usr/local/miniconda3",
            "/usr/local/anaconda3",
        ):
            script = script.replace(prefix, f"{absent}{prefix}")
        return script

    detect_script = isolate_host_candidates(remote.PYTHON_DETECT_SCRIPT)
    probe_script = isolate_host_candidates(remote.ENV_PROBE_SCRIPT)

    detect_cp = subprocess.run(
        [shell, "-c", detect_script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert detect_cp.returncode == 0
    assert detect_cp.stdout.strip() == f"{conda_py}|3.12"

    probe_cp = subprocess.run(
        [shell, "-c", probe_script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe_cp.returncode == 0
    parsed = remote._parse_env_probe(probe_cp.stdout)
    assert parsed.python_executable == str(conda_py)
    assert parsed.python_version == "Python 3.12.7"

    # 无 >=3.11 候选时，PYTHON_DETECT_SCRIPT 报 none，ENV_PROBE_SCRIPT 回退到 3.10 python3。
    conda_py.unlink()
    detect_none = subprocess.run(
        [shell, "-c", detect_script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert detect_none.returncode == 0 and detect_none.stdout.strip() == "none"
    probe_fb = subprocess.run(
        [shell, "-c", probe_script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe_fb.returncode == 0
    parsed_fb = remote._parse_env_probe(probe_fb.stdout)
    assert parsed_fb.python_executable == str(sys_py)
    assert parsed_fb.python_version == "Python 3.10.12"


@pytest.mark.parametrize(
    ("os_s", "dockerenv", "cgroup", "comm", "mounts", "expected"),
    [
        ("Linux", False, "", "tini\n", "ext4 / ext4 rw 0 0\n", "yes"),
        ("Linux", False, "", "tini", "ext4 / ext4 rw 0 0\n", "yes"),
        ("Linux", False, "", "dumb-init\n", "ext4 / ext4 rw 0 0\n", "yes"),
        ("Linux", False, "", "docker-init\n", "ext4 / ext4 rw 0 0\n", "yes"),
        ("Linux", False, "", "catatonit\n", "ext4 / ext4 rw 0 0\n", "yes"),
        ("Linux", False, "", "supervisord\n", "overlay / overlay rw 0 0\n", "yes"),
        ("Linux", False, "", "systemd\n", "overlay / overlay rw 0 0\n", "no"),
        ("Linux", False, "", "init\n", "overlay / overlay rw 0 0\n", "no"),
        (
            "Linux",
            False,
            "",
            "supervisord\n",
            "ext4 / ext4 rw 0 0\noverlay /var/lib/docker overlay rw 0 0\n",
            "no",
        ),
        ("Linux", False, "", "supervisord\n", "ext4 / ext4 rw 0 0\n", "no"),
        ("Linux", False, "0::/system.slice/containerd-abc123.scope\n", "systemd\n", "", "yes"),
        ("Linux", True, "", "systemd\n", "ext4 / ext4 rw 0 0\n", "yes"),
        ("Darwin", False, "", "supervisord\n", "overlay / overlay rw 0 0\n", "no"),
    ],
)
def test_env_probe_container_detection_cases(
    tmp_path: Path,
    os_s: str,
    dockerenv: bool,
    cgroup: str,
    comm: str,
    mounts: str,
    expected: str,
) -> None:
    """Fix 4：容器实例探测覆盖 cgroup、tini 族 PID 1 与 Linux overlay 根挂载组合。"""
    import shutil

    from ftflow.deploy._remote_probe import _CONTAINER_DETECT_SCRIPT

    shell = shutil.which("dash") or "/bin/sh"
    dockerenv_p = tmp_path / ".dockerenv"
    containerenv_p = tmp_path / ".containerenv"
    cgroup_p = tmp_path / "cgroup"
    comm_p = tmp_path / "comm"
    mounts_p = tmp_path / "mounts"
    if dockerenv:
        dockerenv_p.write_text("", encoding="utf-8")
    cgroup_p.write_text(cgroup, encoding="utf-8")
    comm_p.write_text(comm, encoding="utf-8")
    mounts_p.write_text(mounts, encoding="utf-8")
    script = (
        _CONTAINER_DETECT_SCRIPT.replace("/.dockerenv", str(dockerenv_p))
        .replace("/run/.containerenv", str(containerenv_p))
        .replace("/proc/1/cgroup", str(cgroup_p))
        .replace("/proc/1/comm", str(comm_p))
        .replace("/proc/mounts", str(mounts_p))
    )
    cp = subprocess.run(
        [shell, "-c", f'os_s={shlex.quote(os_s)}; {script}printf "%s" "$inc"'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, cp.stderr
    assert cp.stdout == expected


def test_status_sanitizes_systemctl_stderr_for_nohup_and_systemd(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 5：nohup 状态报 running/stopped；systemd 非活跃清洗 setlocale 噪声。"""
    remote.add_remote(workspace, "cloud", "10.0.0.9", "root")
    _pin_remote(workspace, tmp_path, monkeypatch, "cloud", host="10.0.0.9")
    noisy_stderr = (
        "bash: warning: setlocale: LC_ALL: cannot change locale (en_US.UTF-8)\n"
        "Failed to connect to bus: No such file or directory\n"
    )
    data = remote._read(workspace)
    data["cloud"]["unit"] = "nohup"
    remote._write(workspace, data)

    def fake_nohup(is_running: bool):
        def _fake(argv, timeout=None):
            if "is-active" in argv[-1]:
                return SimpleNamespace(returncode=1, stdout="", stderr=noisy_stderr)
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "running": is_running,
                        "pid": 42 if is_running else 0,
                        "port": 41234,
                        "version": ftflow.__version__,
                        "build": remote.local_build(),
                    }
                ),
                stderr="",
            )

        return _fake

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_nohup(True))
    running_payload = remote.status(workspace, "cloud")
    assert running_payload["unit"] == "nohup"
    assert running_payload["state"] == "running"

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_nohup(False))
    stopped_payload = remote.status(workspace, "cloud")
    assert stopped_payload["unit"] == "nohup"
    assert stopped_payload["state"] == "stopped"

    data["cloud"]["unit"] = "systemd"
    remote._write(workspace, data)
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda _argv, timeout=None: SimpleNamespace(returncode=1, stdout="", stderr=noisy_stderr),
    )
    sysd_err = remote.status(workspace, "cloud")
    assert sysd_err["unit"] == "systemd"
    assert sysd_err["state"] == "Failed to connect to bus: No such file or directory"
    assert "setlocale" not in sysd_err["state"]

    locale_only = "bash: warning: setlocale: LC_ALL: cannot change locale (en_US.UTF-8)\n"
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda _argv, timeout=None: SimpleNamespace(returncode=1, stdout="", stderr=locale_only),
    )
    sysd_locale = remote.status(workspace, "cloud")
    assert sysd_locale["state"] == "inactive"

    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda _argv, timeout=None: SimpleNamespace(
            returncode=3, stdout="inactive\n", stderr=locale_only
        ),
    )
    assert remote.status(workspace, "cloud")["state"] == "inactive"

    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda _argv, timeout=None: SimpleNamespace(
            returncode=3, stdout="failed\n", stderr=locale_only
        ),
    )
    assert remote.status(workspace, "cloud")["state"] == "failed"

    def fake_sysd_active(argv, timeout=None):
        if "is-active" in argv[-1]:
            return SimpleNamespace(returncode=0, stdout="active\n", stderr=locale_only)
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "running": True,
                    "pid": 7,
                    "port": 41234,
                    "version": ftflow.__version__,
                    "build": remote.local_build(),
                }
            ),
            stderr="",
        )

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_sysd_active)
    sysd_ok = remote.status(workspace, "cloud")
    assert sysd_ok["unit"] == "systemd" and sysd_ok["state"] == "active"


def test_sync_paths_includes_runtime_helper_for_eval_and_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eval.py 与 serve/app.py 启动时加载 ROOT/_runtime.py，远端同步必须包含它。"""
    assert "_runtime.py" in remote.SYNC_PATHS
    repo_root = Path(ftflow.__file__).resolve().parents[2]
    for rel in ("templates/project/eval.py.tpl", "templates/project/serve/app.py.tpl"):
        assert 'ROOT / "_runtime.py"' in (repo_root / rel).read_text(encoding="utf-8")

    project = tmp_path / "proj"
    project.mkdir()
    (project / "project.yaml").write_text("x", encoding="utf-8")
    (project / "eval.py").write_text("# eval\n", encoding="utf-8")
    (project / "_runtime.py").write_text("# runtime helper\n", encoding="utf-8")
    calls: list[list[str]] = []
    monkeypatch.setattr("ftflow.deploy.remote._run", _fake_scp(calls))

    synced = remote.sync_project(
        {"host": "h", "user": "u", "port": 22, "key": None},
        project,
        "job-rt",
    )

    assert "_runtime.py" in synced
    scp_sources = [Path(argv[-2]).name for argv in calls if argv[0] == "scp"]
    assert "_runtime.py" in scp_sources


def test_probe_script_discovers_conda_python_preserving_7_fields(tmp_path: Path) -> None:
    """PROBE_SCRIPT 发现 conda Python >= 3.11，同时保持 7 字段 `|` 输出格式。"""
    home = tmp_path / "home"
    home.mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sys_py = fake_bin / "python3"
    sys_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-V" ]; then echo "Python 3.10.12"; exit 0; fi\n'
        'if [ "$1" = "-c" ]; then echo "3.10"; exit 0; fi\n'
        "exit 1\n",
        encoding="utf-8",
    )
    sys_py.chmod(0o755)
    for shadowed in ("python3.13", "python3.12", "python3.11"):
        stub = fake_bin / shadowed
        stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        stub.chmod(0o755)
    conda_py = home / "miniconda3" / "envs" / "py312" / "bin" / "python"
    conda_py.parent.mkdir(parents=True)
    conda_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-V" ]; then echo "Python 3.12.7"; exit 0; fi\n'
        'if [ "$1" = "-c" ]; then echo "3.12"; exit 0; fi\n'
        "exit 1\n",
        encoding="utf-8",
    )
    conda_py.chmod(0o755)
    script = remote.PROBE_SCRIPT
    absent = str(tmp_path / "absent")
    for prefix in (
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
        "/opt/conda",
        "/usr/local/miniconda3",
        "/usr/local/anaconda3",
    ):
        script = script.replace(prefix, f"{absent}{prefix}")
    env = {"HOME": str(home), "PATH": f"{fake_bin}:/usr/bin:/bin"}
    cp = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert cp.returncode == 0, cp.stderr
    assert len(cp.stdout.strip().split("|")) == 7
    assert remote._parse_probe_output(cp.stdout)["python"] == "Python 3.12.7"
    conda_py.unlink()
    fb = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert fb.returncode == 0 and len(fb.stdout.strip().split("|")) == 7
    assert remote._parse_probe_output(fb.stdout)["python"] == "Python 3.10.12"


def test_managed_venv_relocates_readonly_0555_script_and_restores_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非 root 下只读 0555 脚本与 0444 activate 重定位后内容正确且精确恢复权限。"""
    import shutil

    from ftflow.core import runtime_plan

    bash = shutil.which("bash") or "/bin/sh"
    home = tmp_path / "home"
    home.mkdir()
    fake_py = tmp_path / "ro_py"
    fake_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        '  mkdir -p "$3/bin"\n'
        '  stage_name="${3##*/}"\n'
        '  printf "#!/bin/sh\\necho RO_PY_OK\\n" > "$3/bin/python"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/pip"\n'
        '  printf "#!%s/bin/python\\necho RO_SCRIPT_OK\\n" "$3" > "$3/bin/ro-tool"\n'
        '  printf "#!/bin/sh\\n\'\'\'exec\' \'%s/bin/python\' \\"\\$0\\" \\"\\$@\\"\\n'
        '\' \'\'\'\\n" "$3" > "$3/bin/ro-wrap"\n'
        '  printf "VIRTUAL_ENV=\\"%s\\"\\nVIRTUAL_ENV_PROMPT=\'(%s) \'\\n" '
        '"$3" "$stage_name" > "$3/bin/activate"\n'
        '  chmod 755 "$3/bin/python" "$3/bin/pip"\n'
        '  chmod 555 "$3/bin/ro-tool" "$3/bin/ro-wrap"\n'
        '  chmod 444 "$3/bin/activate"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    target = {"host": "h", "user": "u", "port": 22, "key": None, "python": str(fake_py)}
    plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        python_executable=".ftflow/venv/bin/python",
        needs_venv_bootstrap=True,
    )
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(home))
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            **(
                lambda cp: {"returncode": cp.returncode, "stdout": cp.stdout, "stderr": cp.stderr}
            )(
                subprocess.run(
                    [bash, "-c", argv[-1]],
                    env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
                    capture_output=True,
                    text=True,
                    check=False,
                )
            )
        ),
    )
    remote.ensure_remote_managed_venv(target, plan, disk_free_gb=20)
    venv_bin = home / ".ftflow" / "venv" / "bin"
    ro_tool = venv_bin / "ro-tool"
    ro_wrap = venv_bin / "ro-wrap"
    act = venv_bin / "activate"
    assert (ro_tool.stat().st_mode & 0o777) == 0o555
    assert (ro_wrap.stat().st_mode & 0o777) == 0o555
    assert (act.stat().st_mode & 0o777) == 0o444
    assert f"#!{venv_bin}/python" in ro_tool.read_text(encoding="utf-8")
    assert f"'{venv_bin}/python'" in ro_wrap.read_text(encoding="utf-8")
    assert str(home / ".ftflow" / "venv") in act.read_text(encoding="utf-8")
    assert "venv.staging" not in act.read_text(encoding="utf-8")


def test_managed_venv_mid_relocation_failure_cleans_staging_and_reloc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """重定位中途失败（如 chmod u-w 报错留下 .reloc）时 EXIT trap 清理 staging 与 .reloc。"""
    import shutil

    from ftflow.core import runtime_plan
    from ftflow.deploy import _remote_venv

    assert 'mv -f "$f.reloc" "$f"' in _remote_venv._RELOC_FINISH_MOVE
    bash = shutil.which("bash") or "/bin/sh"
    home = tmp_path / "home"
    home.mkdir()
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_py = tmp_path / "mid_py"
    fake_py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        '  mkdir -p "$3/bin"\n'
        '  printf "#!/bin/sh\\necho PY\\n" > "$3/bin/python"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$3/bin/pip"\n'
        '  printf "#!%s/bin/python\\necho OK\\n" "$3" > "$3/bin/ro-tool"\n'
        '  chmod 755 "$3/bin/python" "$3/bin/pip"\n'
        '  chmod 555 "$3/bin/ro-tool"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    # 放行 chmod u+w，但在写毕还原 chmod u-w 时失败，确保当时磁盘已存在 $f.reloc。
    fake_chmod = fake_bin / "chmod"
    fake_chmod.write_text(
        '#!/bin/sh\nif [ "$1" = "u-w" ]; then echo chmod-boom >&2; exit 1; fi\n'
        'exec /bin/chmod "$@"\n',
        encoding="utf-8",
    )
    fake_chmod.chmod(0o755)
    target = {"host": "h", "user": "u", "port": 22, "key": None, "python": str(fake_py)}
    plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        python_executable=".ftflow/venv/bin/python",
        needs_venv_bootstrap=True,
    )
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(home))
    monkeypatch.setattr(
        "ftflow.deploy.remote._run",
        lambda argv, timeout=None: SimpleNamespace(
            **(
                lambda cp: {"returncode": cp.returncode, "stdout": cp.stdout, "stderr": cp.stderr}
            )(
                subprocess.run(
                    [bash, "-c", argv[-1]],
                    env={"HOME": str(home), "PATH": f"{fake_bin}:/usr/bin:/bin"},
                    capture_output=True,
                    text=True,
                    check=False,
                )
            )
        ),
    )
    with pytest.raises(FtwError) as caught:
        remote.ensure_remote_managed_venv(target, plan, disk_free_gb=20)
    assert "chmod-boom" in caught.value.message
    ftflow_dir = home / ".ftflow"
    assert not list(ftflow_dir.glob("venv.staging.*"))
    assert not list(ftflow_dir.rglob("*.reloc"))


def test_remote_venv_keepalive_reuse_system_torch_and_pip_mirror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ftflow.deploy import _remote_venv

    argv = _remote_venv._disable_control_master(["/usr/bin/ssh", "-o", "ControlMaster=auto"])
    assert argv[:5] == ["/usr/bin/ssh", "-o", "ControlMaster=no", "-o", "ControlPath=none"]
    assert "ServerAliveInterval=30" in argv
    assert "ServerAliveCountMax=10" in argv
    assert "TCPKeepAlive=yes" in argv

    # Valid https mirror URL injects -i on pkgs_cmd, not overriding torch_args --index-url.
    mirror = "https://pypi.tuna.tsinghua.edu.cn/simple"
    monkeypatch.setenv(_remote_venv.REMOTE_PIP_INDEX_ENV_VAR, mirror)
    assert _remote_venv._validated_pip_index_url() == mirror
    cmd_iso = _remote_venv._build_bootstrap_cmd(
        "python3",
        ["--index-url", "https://download.pytorch.org/whl/cu124", "torch==2.6.0"],
        ("torch==2.6.0", *_remote_venv.MANAGED_VENV_PACKAGES),
        pip_index_url=mirror,
    )
    assert "--progress-bar off" in cmd_iso
    assert "--index-url https://download.pytorch.org/whl/cu124" in cmd_iso
    assert cmd_iso.count(f"-i {mirror}") == 1

    # When torch_args has no --index-url, mirror applies to both torch_cmd and pkgs_cmd.
    cmd_both = _remote_venv._build_bootstrap_cmd(
        "python3", ["torch==2.15.0"], _remote_venv.MANAGED_VENV_PACKAGES, pip_index_url=mirror
    )
    assert cmd_both.count(f"-i {mirror}") == 2

    # reuse_system_torch skips torch install, uses --system-site-packages, verifies CUDA torch.
    cmd_reuse = _remote_venv._build_bootstrap_cmd(
        "python3",
        ["torch==2.6.0"],
        _remote_venv.MANAGED_VENV_PACKAGES,
        reuse_system_torch=True,
        pip_index_url=mirror,
    )
    assert "venv --system-site-packages" in cmd_reuse
    assert "torch==2.6.0" not in cmd_reuse
    assert "missing cuda torch" in cmd_reuse
    assert "incompatible torch version" in cmd_reuse
    assert cmd_reuse.count(f"-i {mirror}") == 1

    secret_token = "super-secret-tok-99"
    for bad in (
        f"https://user:{secret_token}@pypi.example.com/simple",
        f"http://pypi.example.com/{secret_token}",
        "http://pypi.tuna.tsinghua.edu.cn/simple",
        "https://pypi.example.com/simple;id",
        "https://pypi.example.com/simple $(id)",
        "https://pypi.example.com/simple\n",
        "https://",
    ):
        monkeypatch.setenv(_remote_venv.REMOTE_PIP_INDEX_ENV_VAR, bad)
        with pytest.raises(FtwError) as caught:
            _remote_venv._validated_pip_index_url()
        assert caught.value.code == EXIT_CONFIG
        assert secret_token not in caught.value.message
        assert secret_token not in (caught.value.hint or "")


def test_ensure_remote_managed_venv_reuse_system_torch_skips_torch_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.deploy import _remote_venv

    home = tmp_path / "home"
    home.mkdir()
    seen: list[str] = []
    target = {"host": "h", "user": "u", "port": 22, "key": None, "python": "python3"}
    plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        python_executable=".ftflow/venv/bin/python",
        needs_venv_bootstrap=True,
        reuse_system_torch=True,
        cuda_wheel=runtime_plan.select_cuda_wheel("12.8", 8.6),
    )
    monkeypatch.delenv(_remote_venv.REMOTE_PIP_INDEX_ENV_VAR, raising=False)
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(home))

    def fake_run(argv: list[str], timeout: int | None = None) -> SimpleNamespace:
        seen.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    py_path = remote.ensure_remote_managed_venv(target, plan, disk_free_gb=20)
    assert py_path == f"{home}/.ftflow/venv/bin/python"
    assert len(seen) == 1
    assert "--system-site-packages" in seen[0]
    assert "torch==2.6.0" not in seen[0]
    assert "llamafactory==0.9.5" in seen[0]


def test_record_managed_venv_python_atomic_idempotent_and_symlink_guard(tmp_path: Path) -> None:
    from ftflow.deploy import _remote_venv

    ws = tmp_path / "ws"
    ws.mkdir()
    # Missing file is a silent no-op.
    _remote_venv.record_managed_venv_python(ws, "gpu", "/root/.ftflow/venv/bin/python")
    assert not (ws / "state" / "remotes.json").exists()

    state_dir = ws / "state"
    state_dir.mkdir()
    remotes_path = state_dir / "remotes.json"
    remotes_path.write_text(
        json.dumps({"gpu": {"host": "1.2.3.4", "user": "root", "port": 22}}), encoding="utf-8"
    )
    remotes_path.chmod(0o600)

    # Missing alias is a silent no-op.
    _remote_venv.record_managed_venv_python(ws, "unknown", "/root/.ftflow/venv/bin/python")
    assert "managed_venv_python" not in json.loads(remotes_path.read_text(encoding="utf-8"))["gpu"]

    py_path = "/root/.ftflow/venv/bin/python"
    # Blank python_path is a silent no-op.
    _remote_venv.record_managed_venv_python(ws, "gpu", "   ")
    assert "managed_venv_python" not in json.loads(remotes_path.read_text(encoding="utf-8"))["gpu"]

    _remote_venv.record_managed_venv_python(ws, "gpu", f"  {py_path}  ")
    data = json.loads(remotes_path.read_text(encoding="utf-8"))
    assert data["gpu"]["managed_venv_python"] == py_path
    assert (remotes_path.stat().st_mode & 0o777) == 0o600

    # Idempotent rewrite preserves mtime (no unnecessary write).
    mtime_before = remotes_path.stat().st_mtime_ns
    _remote_venv.record_managed_venv_python(ws, "gpu", py_path)
    assert remotes_path.stat().st_mtime_ns == mtime_before

    # Non-UTF-8 remotes.json is ignored gracefully without crashing.
    remotes_path.write_bytes(b"\xff\xfe\x00invalid")
    _remote_venv.record_managed_venv_python(ws, "gpu", py_path)
    assert remotes_path.read_bytes() == b"\xff\xfe\x00invalid"

    # Symlinked remotes.json fails closed with EXIT_CONFIG.
    outside = tmp_path / "outside.json"
    outside.write_text("KEEP", encoding="utf-8")
    remotes_path.unlink()
    remotes_path.symlink_to(outside)
    with pytest.raises(FtwError) as err:
        _remote_venv.record_managed_venv_python(ws, "gpu", py_path)
    assert err.value.code == EXIT_CONFIG
    assert outside.read_text(encoding="utf-8") == "KEEP"


def test_record_managed_venv_python_uses_blocking_lock_and_prevents_lost_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from ftflow.core import platform_ops
    from ftflow.deploy import _remote_venv

    ws = tmp_path / "ws"
    state_dir = ws / "state"
    state_dir.mkdir(parents=True)
    remotes_path = state_dir / "remotes.json"
    remotes_path.write_text(
        json.dumps(
            {
                "gpu1": {"host": "10.0.0.1", "user": "root", "port": 22},
                "gpu2": {"host": "10.0.0.2", "user": "root", "port": 22},
            }
        ),
        encoding="utf-8",
    )
    remotes_path.chmod(0o600)

    calls: list[tuple[bool, bool, bool]] = []
    real_lock_fd = platform_ops.lock_fd

    def spy_lock_fd(fd: int, *, shared: bool = False, blocking: bool = False) -> None:
        calls.append((isinstance(fd, int), shared, blocking))
        real_lock_fd(fd, shared=shared, blocking=blocking)

    monkeypatch.setattr(platform_ops, "lock_fd", spy_lock_fd)
    _remote_venv.record_managed_venv_python(ws, "gpu1", "/py1")
    assert calls == [(True, False, True)]
    assert (state_dir / "locks" / "remotes.lock").is_file()

    # Concurrent updates to two distinct aliases must both persist without lost updates.
    monkeypatch.setattr(platform_ops, "lock_fd", real_lock_fd)
    for idx in range(5):
        remotes_path.write_text(
            json.dumps(
                {
                    "gpu1": {"host": "10.0.0.1", "user": "root", "port": 22},
                    "gpu2": {"host": "10.0.0.2", "user": "root", "port": 22},
                }
            ),
            encoding="utf-8",
        )
        barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def worker(
            alias: str,
            py: str,
            sync_barrier: threading.Barrier,
            err_list: list[BaseException],
        ) -> None:
            try:
                sync_barrier.wait()
                _remote_venv.record_managed_venv_python(ws, alias, py)
            except BaseException as exc:  # noqa: BLE001 - 捕获线程异常供主线程断言
                err_list.append(exc)

        t1 = threading.Thread(target=worker, args=("gpu1", f"/opt/v{idx}/py1", barrier, errors))
        t2 = threading.Thread(target=worker, args=("gpu2", f"/opt/v{idx}/py2", barrier, errors))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors
        data = json.loads(remotes_path.read_text(encoding="utf-8"))
        assert data["gpu1"]["managed_venv_python"] == f"/opt/v{idx}/py1"
        assert data["gpu2"]["managed_venv_python"] == f"/opt/v{idx}/py2"

    # Symlinked state/locks/remotes.lock fails closed with EXIT_CONFIG.
    outside_lock = tmp_path / "outside.lock"
    outside_lock.write_text("KEEP", encoding="utf-8")
    lock_file = state_dir / "locks" / "remotes.lock"
    lock_file.unlink()
    lock_file.symlink_to(outside_lock)
    with pytest.raises(FtwError) as err:
        _remote_venv.record_managed_venv_python(ws, "gpu1", "/py-new")
    assert err.value.code == EXIT_CONFIG
    assert outside_lock.read_text(encoding="utf-8") == "KEEP"


def test_unsloth_trl_managed_venv_pins_probe_bootstrap_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.adapters import unsloth_trl
    from ftflow.deploy import _remote_venv

    # Strictly align pins with unsloth_trl.TRAIN_REQUIREMENTS
    # (minus torch, plus modelscope and serve pins fastapi/uvicorn).
    expected = {
        req.split(";", 1)[0].strip()
        for req in unsloth_trl.TRAIN_REQUIREMENTS
        if not req.startswith("torch==")
    } | {"modelscope==1.40.2", "fastapi==0.162.0", "uvicorn==0.54.0"}
    assert set(_remote_venv.UNSLOTH_TRL_MANAGED_VENV_PACKAGES) == expected
    assert "graders" in remote.SYNC_PATHS

    # mlx and unknown engines fail closed.
    mlx_plan = runtime_plan.ExecutionPlan(
        mode="managed_venv", needs_venv_bootstrap=True, training_backend="mlx"
    )
    target = {"host": "h", "user": "u", "port": 22, "key": None, "python": "python3"}
    with pytest.raises(FtwError) as mlx_err:
        remote.ensure_remote_managed_venv(target, mlx_plan, disk_free_gb=20)
    assert mlx_err.value.code == remote.EXIT_ENV_PRECHECK

    unknown_plan = runtime_plan.ExecutionPlan(
        mode="managed_venv", needs_venv_bootstrap=True, training_backend="bogus_engine"
    )
    with pytest.raises(FtwError) as unk_err:
        remote.ensure_remote_managed_venv(target, unknown_plan, disk_free_gb=20)
    assert unk_err.value.code == EXIT_CONFIG

    for bad_name in ("../venv", "VENV", "a/b", "", "a" * 33):
        with pytest.raises(FtwError) as name_err:
            _remote_venv._validate_venv_name(bad_name)
        assert name_err.value.code == EXIT_CONFIG

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(remote, "remote_home", lambda _t: str(home))
    monkeypatch.delenv(_remote_venv.REMOTE_PIP_INDEX_ENV_VAR, raising=False)

    # Probe hit reuses ready venv-unsloth_trl without bootstrapping.
    seen_reuse: list[str] = []

    def fake_ready(argv: list[str], timeout: int | None = None) -> SimpleNamespace:
        seen_reuse.append(argv[-1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_ready)
    plan_iso = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        needs_venv_bootstrap=False,
        reuse_system_torch=False,
        training_backend="unsloth_trl",
        cuda_wheel=runtime_plan.select_cuda_wheel("12.8", 8.6),
    )
    reused = remote.ensure_remote_managed_venv(target, plan_iso, disk_free_gb=20)
    assert reused == f"{home}/.ftflow/venv-unsloth_trl/bin/python"
    assert len(seen_reuse) == 1
    assert ".ftflow-venv-ready" in seen_reuse[0]

    # Probe miss bootstraps isolated venv-unsloth_trl (both reuse_system_torch=False and True).
    for reuse_torch in (False, True):
        calls: list[str] = []

        def fake_miss_then_ok(
            argv: list[str], timeout: int | None = None, _calls: list[str] = calls
        ) -> SimpleNamespace:
            _calls.append(argv[-1])
            return SimpleNamespace(returncode=1 if len(_calls) == 1 else 0, stdout="", stderr="")

        monkeypatch.setattr("ftflow.deploy.remote._run", fake_miss_then_ok)
        plan_boot = plan_iso.model_copy(
            update={"needs_venv_bootstrap": True, "reuse_system_torch": reuse_torch}
        )
        out_py = remote.ensure_remote_managed_venv(target, plan_boot, disk_free_gb=20)
        assert out_py == f"{home}/.ftflow/venv-unsloth_trl/bin/python"
        assert len(calls) == 2
        boot_cmd = calls[1]
        assert "$HOME/.ftflow/venv-unsloth_trl.staging.$$" in boot_cmd
        assert "$HOME/.ftflow/venv-unsloth_trl.backup.$$" in boot_cmd
        assert "trl==1.20.0" in boot_cmd
        assert "unsloth==2026.12.18" in boot_cmd
        if reuse_torch:
            assert "--system-site-packages" in boot_cmd
            assert "torch==2.6.0" not in boot_cmd
        else:
            assert "--system-site-packages" not in boot_cmd
            assert "torch==2.6.0" in boot_cmd


def test_record_managed_venv_python_engine_scoped_and_nofollow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os as _os

    from ftflow.deploy import _remote_venv

    ws = tmp_path / "ws"
    state_dir = ws / "state"
    state_dir.mkdir(parents=True)
    remotes_path = state_dir / "remotes.json"
    remotes_path.write_text(
        json.dumps(
            {
                "gpu": {
                    "host": "10.0.0.1",
                    "user": "root",
                    "port": 22,
                    "managed_venv_python": "/root/.ftflow/venv/bin/python",
                }
            }
        ),
        encoding="utf-8",
    )
    remotes_path.chmod(0o600)

    seen_flags: list[int] = []
    real_open = _os.open

    def spy_open(path: object, flags: int, mode: int = 0o777) -> int:
        seen_flags.append(flags)
        return real_open(path, flags, mode)  # type: ignore[arg-type]

    monkeypatch.setattr(_remote_venv.os, "open", spy_open)
    py_unsloth = "/root/.ftflow/venv-unsloth_trl/bin/python"
    _remote_venv.record_managed_venv_python(ws, "gpu", py_unsloth, engine="unsloth_trl")
    expected_nofollow = getattr(_os, "O_NOFOLLOW", 0)
    assert seen_flags and (seen_flags[0] & expected_nofollow) == expected_nofollow

    data = json.loads(remotes_path.read_text(encoding="utf-8"))
    assert data["gpu"]["managed_venv_python"] == "/root/.ftflow/venv/bin/python"
    assert data["gpu"]["managed_venv_pythons"] == {"unsloth_trl": py_unsloth}
    assert (remotes_path.stat().st_mode & 0o777) == 0o600

    # Preserves existing dict entries and stays idempotent.
    mtime_before = remotes_path.stat().st_mtime_ns
    _remote_venv.record_managed_venv_python(ws, "gpu", py_unsloth, engine="unsloth_trl")
    assert remotes_path.stat().st_mtime_ns == mtime_before


def test_record_validation_corrupted_pythons_and_resolve_precedence(tmp_path: Path) -> None:
    from ftflow.deploy import _remote_venv

    ws = tmp_path / "ws"
    state_dir = ws / "state"
    state_dir.mkdir(parents=True)
    remotes_path = state_dir / "remotes.json"
    remotes_path.write_text(
        json.dumps(
            {
                "gpu": {
                    "host": "10.0.0.1",
                    "user": "root",
                    "port": 22,
                    "managed_venv_python": "/root/.ftflow/venv/bin/python",
                    "managed_venv_pythons": "bad",
                }
            }
        ),
        encoding="utf-8",
    )
    remotes_path.chmod(0o600)

    # Invalid engines fail closed BEFORE touching remotes.json.
    with pytest.raises(FtwError) as mlx_err:
        _remote_venv.record_managed_venv_python(ws, "gpu", "/py", engine="mlx")
    assert mlx_err.value.code == remote.EXIT_ENV_PRECHECK
    with pytest.raises(FtwError) as unk_err:
        _remote_venv.record_managed_venv_python(ws, "gpu", "/py", engine="bogus")
    assert unk_err.value.code == EXIT_CONFIG

    # Missing remotes.json still fails closed on invalid engine.
    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    with pytest.raises(FtwError) as empty_err:
        _remote_venv.record_managed_venv_python(empty_ws, "gpu", "/py", engine="bogus")
    assert empty_err.value.code == EXIT_CONFIG

    # Corrupted non-dict managed_venv_pythons ("bad" and []) is cleanly replaced.
    py_unsloth = "/root/.ftflow/venv-unsloth_trl/bin/python"
    for corrupted in ("bad", []):
        raw = json.loads(remotes_path.read_text(encoding="utf-8"))
        raw["gpu"]["managed_venv_pythons"] = corrupted
        remotes_path.write_text(json.dumps(raw), encoding="utf-8")
        _remote_venv.record_managed_venv_python(ws, "gpu", py_unsloth, engine="unsloth_trl")
        updated = json.loads(remotes_path.read_text(encoding="utf-8"))
        assert updated["gpu"]["managed_venv_python"] == "/root/.ftflow/venv/bin/python"
        assert updated["gpu"]["managed_venv_pythons"] == {"unsloth_trl": py_unsloth}

    # Precedence for resolve_recorded_venv_python.
    full = {
        "managed_venv_python": "/default/py",
        "managed_venv_pythons": {"unsloth_trl": f"  {py_unsloth}  "},
        "python": "/sys/py",
    }
    assert _remote_venv.resolve_recorded_venv_python(full, engine="unsloth_trl") == py_unsloth
    assert _remote_venv.resolve_recorded_venv_python(full, engine="llamafactory") == "/default/py"
    assert _remote_venv.resolve_recorded_venv_python(full, engine="other") == "/default/py"
    assert _remote_venv.resolve_recorded_venv_python(full, engine=None) == "/default/py"

    corrupted_target = {
        "managed_venv_python": "  ",
        "managed_venv_pythons": "not-a-dict",
        "python": " /sys/py ",
    }
    assert (
        _remote_venv.resolve_recorded_venv_python(corrupted_target, engine="unsloth_trl")
        == "/sys/py"
    )
    assert _remote_venv.resolve_recorded_venv_python({}, engine="unsloth_trl") == "python3"


def test_sync_project_filters_adapter_checkpoints_timeouts_and_rejects_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """extra adapter 目录同步应剔除 checkpoint-*、使用 600s/覆写超时并拒软链。"""
    import subprocess
    from typing import Any

    from ftflow.deploy import _remote_probe as probe

    project = tmp_path / "demo"
    adapter = project / "artifacts" / "adapters" / "exp-001"
    ckpt = adapter / "checkpoint-4"
    ckpt.mkdir(parents=True)
    (ckpt / "optimizer.pt").write_bytes(b"huge")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (project / "project.yaml").write_text("schema_version: 1\n", encoding="utf-8")

    captured: list[tuple[list[str], int | None, list[str]]] = []

    def _fake_run(argv: list[str], *, timeout: int | None = None, **_kw: Any) -> Any:
        snapshot_names: list[str] = []
        if argv[0] == "scp":
            src = Path(argv[-2])
            if src.is_dir():
                snapshot_names = sorted(p.name for p in src.iterdir())
        captured.append((argv, timeout, snapshot_names))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    hooks = probe.ProbeHooks(
        run=_fake_run, known_hosts_path=lambda: tmp_path / "known_hosts"
    )
    target = {"host": "10.0.0.5", "user": "root", "port": 22, "key": None}
    monkeypatch.delenv("FTFLOW_REMOTE_SYNC_TIMEOUT_S", raising=False)
    synced = probe.sync_project(
        target, project, "job-sync-1", extra=("artifacts/adapters/exp-001",), hooks=hooks
    )
    assert "artifacts/adapters/exp-001" in synced
    scp_calls = [row for row in captured if row[0][0] == "scp"]
    assert len(scp_calls) == 2
    assert scp_calls[0][1] == probe.INSTALL_TIMEOUT
    assert scp_calls[1][1] == probe.SYNC_EXTRA_TIMEOUT == 600
    assert scp_calls[1][2] == ["adapter_config.json", "adapter_model.safetensors"]

    # 合法 env 覆写与非法 env 退 EXIT_CONFIG。
    monkeypatch.setenv("FTFLOW_REMOTE_SYNC_TIMEOUT_S", "900")
    captured.clear()
    probe.sync_project(
        target, project, "job-sync-2", extra=("artifacts/adapters/exp-001",), hooks=hooks
    )
    assert all(row[1] == 900 for row in captured if row[0][0] == "scp")

    for bad_val in ("abc", "5", "9999"):
        monkeypatch.setenv("FTFLOW_REMOTE_SYNC_TIMEOUT_S", bad_val)
        with pytest.raises(FtwError) as bad_err:
            probe.sync_project(
                target, project, "job-sync-bad", extra=("artifacts/adapters/exp-001",), hooks=hooks
            )
        assert bad_err.value.code == EXIT_CONFIG

    # adapter 内出现符号链接文件时 fail-closed（EXIT_CONFIG）。
    monkeypatch.delenv("FTFLOW_REMOTE_SYNC_TIMEOUT_S", raising=False)
    outside = tmp_path / "secret.bin"
    outside.write_bytes(b"secret")
    (adapter / "evil.bin").symlink_to(outside)
    with pytest.raises(FtwError) as sym_err:
        probe.sync_project(
            target, project, "job-sync-sym", extra=("artifacts/adapters/exp-001",), hooks=hooks
        )
    assert sym_err.value.code == EXIT_CONFIG





