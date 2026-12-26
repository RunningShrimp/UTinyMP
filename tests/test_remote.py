"""远程目标：SSH 参数、探测解析与 CLI。不发真实网络请求（subprocess 被替换）。"""

from __future__ import annotations

import base64
import hashlib
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

import ftflow
from ftflow.adapters import container
from ftflow.cli.main import main
from ftflow.core.errors import FtwError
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
    # 远端建目录走 shell，那里可以用 $HOME。
    assert "$HOME/.ftflow/agent/src" in commands[0]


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
        self.image_digest = "sha256:1111111111111111"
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
    assert "exec /usr/bin/python3.12 -m ftflow.agent.service" in script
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
    assert "scp" in joined and "~/.ftflow/agent/src/" in joined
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
    assert "ExecStart=/usr/bin/python3.12 -m ftflow.agent.service" in unit
    assert "--port 43210" in unit
    assert "Environment=PYTHONPATH=%h/.ftflow/agent/src" in unit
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
    fake.image_digest = "sha256:2222222222222222"
    monkeypatch.setattr("ftflow.deploy.remote._run", fake)

    with pytest.raises(FtwError) as caught:
        remote.ensure_remote_image(remote.get_remote(workspace, "gpu"),
                                   "ftflow-runtime:0.1", "sha256:1111111111111111")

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
            fake.image_digest = "sha256:3333333333333333"
        return original(argv, timeout=timeout)

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    digest = remote.ensure_remote_image(remote.get_remote(workspace, "gpu"),
                                        "ftflow-runtime:0.1")

    assert digest == "sha256:3333333333333333"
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
    # 远端建目录走 shell：$HOME 要展开，不能被单引号钉住。
    mkdirs = [argv[-1] for argv in calls if argv[-1].startswith("mkdir -p")]
    assert any('"$HOME/.ftflow/runs/job-1/datasets"' in command for command in mkdirs)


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
    assert "ExecStart='/opt/my tools/python3.12' -m ftflow.agent.service" in unit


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
