"""跨平台 supervisor/monitor/SSH/生成工程入口与 3-OS CI 矩阵测试（REQ-XPLAT-001）。"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from ftflow.core import locks, platform_ops
from ftflow.core.errors import EXIT_CONFIG, EXIT_REMOTE_UNREACHABLE, EXIT_REMOTE_VERIFY, FtwError
from ftflow.core.verify import verify_project
from ftflow.core.workspace import init_workspace, new_project
from ftflow.deploy import _remote_ssh
from ftflow.supervisor import daemon, service, worker
from ftflow.supervisor.monitor import evaluator

REPO_ROOT = Path(__file__).resolve().parent.parent
SUPERVISOR_DIR = REPO_ROOT / "src" / "ftflow" / "supervisor"
DEPLOY_DIR = REPO_ROOT / "src" / "ftflow" / "deploy"
CI_FILE = REPO_ROOT / ".github" / "workflows" / "ci.yml"
LOCAL_CI_FILE = REPO_ROOT / "scripts" / "local_ci.sh"
TEST_PUBKEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyForUnitTestOnly1234567890 tester@host"


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_no_top_level_posix_imports_in_supervisor_and_ssh() -> None:
    forbidden = {"fcntl", "pty", "termios"}
    targets = sorted(SUPERVISOR_DIR.rglob("*.py")) + sorted(DEPLOY_DIR.glob("_remote_ssh*.py"))
    assert DEPLOY_DIR / "_remote_ssh.py" in targets
    assert DEPLOY_DIR / "_remote_ssh_bootstrap.py" in targets
    for path in targets:
        bad = _top_level_imports(path) & forbidden
        assert not bad, f"{path.relative_to(REPO_ROOT)} 顶层导入了 POSIX 专属模块：{sorted(bad)}"


def test_evaluator_signal_lock_uses_platform_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, bool, bool]] = []

    def fake_lock_fd(fd: int, *, shared: bool = False, blocking: bool = False) -> None:
        calls.append((fd, shared, blocking))

    monkeypatch.setattr(platform_ops, "lock_fd", fake_lock_fd)
    with evaluator._signal_lock(tmp_path / "ws", "job-1"):
        pass
    assert len(calls) == 1
    assert isinstance(calls[0][0], int)
    assert calls[0][1:] == (False, True)


def test_service_spawn_worker_win32_omits_pass_fds_and_sets_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def fake_popen(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return SimpleNamespace(pid=4321)

    monkeypatch.setattr(service.sys, "platform", "win32")
    monkeypatch.setattr(platform_ops.sys, "platform", "win32")
    monkeypatch.setattr(service.subprocess, "Popen", fake_popen)

    proc = service._spawn_worker(
        tmp_path / "ws",
        "job-win",
        (3, 4),
        resources=("project-demo", "gpu-all"),
    )
    assert proc.pid == 4321
    kwargs = captured["kwargs"]
    assert "pass_fds" not in kwargs
    assert "start_new_session" not in kwargs
    assert "creationflags" in kwargs
    assert json.loads(kwargs["env"]["FTFLOW_LOCK_RESOURCES"]) == ["project-demo", "gpu-all"]


def test_worker_acquire_windows_locks_retries_and_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ws"
    if sys.platform != "win32":
        monkeypatch.setattr(
            locks,
            "lock_fd",
            lambda fd, *, shared=False, blocking=False: platform_ops._lock_fd_posix(
                fd, shared=shared, blocking=blocking
            ),
        )
    monkeypatch.setattr(worker.sys, "platform", "win32")
    monkeypatch.setenv(worker.LOCK_RESOURCES_ENV, json.dumps(["project-demo"]))

    real_acquire = locks.acquire
    attempts = 0

    def flaky_acquire(ws_root: Path, resources: tuple[str, ...]) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise FtwError("资源被占用：project-demo", code=locks.CONCURRENT_EXIT)
        return real_acquire(ws_root, resources)

    monkeypatch.setattr(worker.locks, "acquire", flaky_acquire)
    monkeypatch.setattr(worker.time, "sleep", lambda _s: None)

    with worker._acquire_windows_locks(root):
        assert attempts == 2
        with pytest.raises(FtwError) as caught:
            with real_acquire(root, ("project-demo",)):
                pass
        assert caught.value.code == locks.CONCURRENT_EXIT

    with real_acquire(root, ("project-demo",)):
        pass


@pytest.mark.parametrize(
    "bad_raw",
    [
        "{not-json",
        '{"project": "demo"}',
        '["project-demo", 123]',
        '["project-demo", ""]',
    ],
)
def test_worker_parse_windows_lock_resources_fails_closed(
    monkeypatch: pytest.MonkeyPatch, bad_raw: str
) -> None:
    monkeypatch.setenv(worker.LOCK_RESOURCES_ENV, bad_raw)
    with pytest.raises(FtwError) as caught:
        worker._parse_windows_lock_resources()
    assert caught.value.code == EXIT_CONFIG

    monkeypatch.setenv(worker.LOCK_RESOURCES_ENV, "   ")
    assert worker._parse_windows_lock_resources() == ()

    monkeypatch.setenv(worker.LOCK_RESOURCES_ENV, json.dumps(["project-demo", "gpu-0"]))
    assert worker._parse_windows_lock_resources() == ("project-demo", "gpu-0")


def test_daemon_reap_child_noop_without_wnohang(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(daemon.os, "WNOHANG", raising=False)
    monkeypatch.setattr(
        daemon.os,
        "waitpid",
        lambda *_a: (_ for _ in ()).throw(AssertionError("缺失 WNOHANG 时不应调用 waitpid")),
    )
    daemon._reap_child(12345)


def test_remote_ssh_options_win32_vs_posix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kh_fn = lambda: tmp_path / "known_hosts"  # noqa: E731

    monkeypatch.setattr(_remote_ssh.sys, "platform", "win32")
    win_opts = _remote_ssh._ssh_options(known_hosts_fn=kh_fn)
    assert "ControlMaster=no" in win_opts
    assert "ControlPath=none" in win_opts
    assert "ControlMaster=auto" not in win_opts

    monkeypatch.setattr(_remote_ssh.sys, "platform", "linux")
    posix_opts = _remote_ssh._ssh_options(known_hosts_fn=kh_fn)
    assert "ControlMaster=auto" in posix_opts
    assert f"ControlPath={_remote_ssh.SSH_CONTROL_PATH}" in posix_opts


def test_inject_pubkey_via_askpass_success_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "s3cr3t-P@ss%w0rd!"
    seen: dict[str, Any] = {}

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        env = kwargs["env"]
        script = Path(env["SSH_ASKPASS"])
        seen["argv"] = argv
        seen["kwargs"] = kwargs
        seen["script"] = script
        seen["body"] = script.read_text(encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(_remote_ssh.sys, "platform", "win32")
    monkeypatch.setattr(platform_ops.shutil, "which", lambda _cmd: None)
    monkeypatch.setattr(_remote_ssh.subprocess, "run", fake_run)
    target = {"host": "10.0.0.9", "user": "root", "port": 22}
    _remote_ssh._inject_pubkey_via_pty(
        target, TEST_PUBKEY, secret, known_hosts_fn=lambda: tmp_path / "known_hosts"
    )

    assert secret not in seen["body"]
    assert secret not in " ".join(seen["argv"])
    assert "chcp 65001 >nul" in seen["body"]
    assert "setlocal DisableDelayedExpansion" in seen["body"]
    assert seen["kwargs"]["stdin"] is subprocess.DEVNULL
    assert seen["kwargs"]["encoding"] == "utf-8"
    assert seen["kwargs"]["errors"] == "replace"
    assert seen["kwargs"]["env"][_remote_ssh._ASKPASS_ENV_VAR] == secret
    assert seen["kwargs"]["env"]["SSH_ASKPASS_REQUIRE"] == "force"
    assert seen["kwargs"]["env"]["DISPLAY"] == "ftflow:0"
    assert "BatchMode=no" in seen["argv"]
    assert seen["script"].suffix == ".cmd"
    assert not seen["script"].exists()


def test_inject_pubkey_via_askpass_scrubs_errors_and_cleans_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "TopSecret#99"
    script_paths: list[Path] = []

    def fake_fail(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        script_paths.append(Path(kwargs["env"]["SSH_ASKPASS"]))
        return subprocess.CompletedProcess(
            argv, 255, stdout="", stderr=f"Permission denied for {secret}"
        )

    monkeypatch.setattr(_remote_ssh.subprocess, "run", fake_fail)
    target = {"host": "10.0.0.9", "user": "root", "port": 22}
    with pytest.raises(FtwError) as caught:
        _remote_ssh._inject_pubkey_via_askpass(
            target, TEST_PUBKEY, secret, known_hosts_fn=lambda: tmp_path / "known_hosts"
        )
    assert secret not in caught.value.message
    assert secret not in (caught.value.hint or "")
    assert "***" in caught.value.message
    assert script_paths and not script_paths[0].exists()

    def fake_otp(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        script_paths.append(Path(kwargs["env"]["SSH_ASKPASS"]))
        return subprocess.CompletedProcess(
            argv, 255, stdout="", stderr="Verification code required"
        )

    monkeypatch.setattr(_remote_ssh.subprocess, "run", fake_otp)
    with pytest.raises(FtwError) as otp_err:
        _remote_ssh._inject_pubkey_via_askpass(
            target, TEST_PUBKEY, secret, known_hosts_fn=lambda: tmp_path / "known_hosts"
        )
    assert otp_err.value.code == EXIT_REMOTE_VERIFY
    assert not script_paths[1].exists()

    def fake_oserror(_argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        script_paths.append(Path(kwargs["env"]["SSH_ASKPASS"]))
        raise OSError(f"boom {secret}")

    monkeypatch.setattr(_remote_ssh.subprocess, "run", fake_oserror)
    with pytest.raises(FtwError) as os_err:
        _remote_ssh._inject_pubkey_via_askpass(
            target, TEST_PUBKEY, secret, known_hosts_fn=lambda: tmp_path / "known_hosts"
        )
    assert secret not in os_err.value.message
    assert "***" in os_err.value.message
    assert not script_paths[2].exists()

    def fake_decode_err(_argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        script_paths.append(Path(kwargs["env"]["SSH_ASKPASS"]))
        raise UnicodeDecodeError("gbk", b"\xff", 0, 1, f"bad bytes {secret}")

    monkeypatch.setattr(_remote_ssh.subprocess, "run", fake_decode_err)
    with pytest.raises(FtwError) as dec_err:
        _remote_ssh._inject_pubkey_via_askpass(
            target, TEST_PUBKEY, secret, known_hosts_fn=lambda: tmp_path / "known_hosts"
        )
    assert dec_err.value.code == EXIT_REMOTE_UNREACHABLE
    assert secret not in dec_err.value.message
    assert "***" in dec_err.value.message
    assert not script_paths[3].exists()


def test_generated_launch_py_dry_run_and_g2_check(tmp_path: Path) -> None:
    init_workspace(tmp_path, "ws")
    project = new_project(tmp_path, "demo", "客服售后", None)
    assert (project / "launch.py").is_file()
    assert (project / "launch.sh").is_file()

    raw = project / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"question": f"订单 {1000 + i} 什么时候到？", "answer": f"订单 {1000 + i} 已发货。"}
        for i in range(20)
    ]
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [sys.executable, "launch.py", "--dry-run"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "train/train.py --dry-run" in completed.stdout
    assert verify_project(project) == []

    readme = project / "README.md"
    updated = readme.read_text(encoding="utf-8").replace(
        "python launch.py --dry-run", "python launch.py"
    )
    readme.write_text(updated, encoding="utf-8")
    issues = verify_project(project)
    assert any(
        issue.check == "G2" and "python launch.py --dry-run" in issue.message
        for issue in issues
    )


def test_ci_workflow_has_cross_platform_matrix() -> None:
    workflow = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    jobs = workflow["jobs"]
    assert "backend-static" in jobs
    assert "backend-test" in jobs
    assert "desktop-core" in jobs
    assert "web" in jobs
    xplat = jobs["cross-platform"]
    os_matrix = xplat["strategy"]["matrix"]["os"]
    assert "macos-latest" in os_matrix
    assert "windows-latest" in os_matrix
    assert xplat["runs-on"] == "${{ matrix.os }}"


def _bash_fn_body(script: str, func_name: str) -> str:
    pattern = rf"^{re.escape(func_name)}\(\) \{{\n(.*?)\n\}}$"
    match = re.search(pattern, script, flags=re.MULTILINE | re.DOTALL)
    assert match is not None, f"scripts/local_ci.sh 缺少函数 {func_name}"
    return match.group(1)


def _ci_job_run_text(job: dict[str, Any]) -> str:
    return "\n".join(str(step.get("run", "")) for step in job.get("steps", []))


def _assert_desktop_core_parity(jobs: dict[str, Any], local_ci: str) -> None:
    desktop = jobs["desktop-core"]
    os_matrix = desktop["strategy"]["matrix"]["os"]
    for runner_os in ("ubuntu-latest", "macos-latest", "windows-latest"):
        assert runner_os in os_matrix
    cargo_cmd = "cargo test --locked --manifest-path desktop/crates/ftflow-desktop-core/Cargo.toml"
    test_step = next(step for step in desktop["steps"] if cargo_cmd in str(step.get("run", "")))
    assert test_step["env"]["RUSTFLAGS"] == "-D warnings"
    local_body = _bash_fn_body(local_ci, "run_host_desktop_core")
    expected_local = (
        'RUSTFLAGS="-D warnings" cargo test --locked '
        '--manifest-path "$ROOT/desktop/crates/ftflow-desktop-core/Cargo.toml"'
    )
    assert expected_local in local_body


def _assert_web_parity(jobs: dict[str, Any], local_ci: str) -> None:
    ci_text = _ci_job_run_text(jobs["web"])
    local_body = _bash_fn_body(local_ci, "run_host_web")
    ci_cmds = (
        "pnpm -C web install --frozen-lockfile",
        "pnpm -C web build",
        "pnpm -C web exec tsc -p tsconfig.test.json --noEmit",
        "pnpm -C web test",
        "node web/scripts/check_hygiene.mjs",
        "node --test web/scripts/check_hygiene.test.mjs",
    )
    local_cmds = (
        'pnpm -C "$ROOT/web" install --frozen-lockfile',
        'pnpm -C "$ROOT/web" build',
        'pnpm -C "$ROOT/web" exec tsc -p tsconfig.test.json --noEmit',
        'pnpm -C "$ROOT/web" test',
        'node "$ROOT/web/scripts/check_hygiene.mjs"',
        'node --test "$ROOT/web/scripts/check_hygiene.test.mjs"',
    )
    for cmd in ci_cmds:
        assert cmd in ci_text
    for cmd in local_cmds:
        assert cmd in local_body


def _assert_backend_static_parity(jobs: dict[str, Any], local_ci: str) -> None:
    ci_text = _ci_job_run_text(jobs["backend-static"])
    static_body = _bash_fn_body(local_ci, "run_host_backend_static")
    wheel_body = _bash_fn_body(local_ci, "run_wheel_check")
    shared_cmds = (
        "uv sync --frozen",
        "uv lock --check",
        "uv run ruff check .",
        "uv run mypy",
        (
            "uv run mypy scripts/export_openapi.py "
            "scripts/acceptance_preflight.py desktop/scripts/prepare_python_runtime.py"
        ),
    )
    wheel_assets = (
        "ftflow/assets/templates/project/project.yaml",
        "ftflow/assets/templates/project/_runtime.py.tpl",
        "ftflow/assets/docker/ftflow-runtime.Dockerfile",
    )
    for cmd in shared_cmds:
        assert cmd in ci_text
        assert cmd in static_body
    assert "bash scripts/fitness_check.sh" in ci_text
    assert 'bash "$ROOT/scripts/fitness_check.sh"' in static_body
    for asset in wheel_assets:
        assert asset in ci_text
        assert asset in wheel_body


def _assert_backend_test_parity(jobs: dict[str, Any], local_ci: str) -> None:
    backend_test = jobs["backend-test"]
    assert backend_test["strategy"]["matrix"]["shard"] == [0, 1, 2]
    shard_step = next(
        step for step in backend_test["steps"] if "PYTEST_SHARDS" in (step.get("env") or {})
    )
    assert shard_step["env"]["PYTEST_SHARDS"] == "3"
    local_body = _bash_fn_body(local_ci, "run_host_backend_test")
    assert "for shard in 0 1 2; do" in local_body
    assert 'run_pytest_shard "$shard" 3' in local_body


def test_ci_workflow_parity_with_local_ci() -> None:
    workflow = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    jobs = workflow["jobs"]
    local_ci = LOCAL_CI_FILE.read_text(encoding="utf-8")
    _assert_desktop_core_parity(jobs, local_ci)
    _assert_web_parity(jobs, local_ci)
    _assert_backend_static_parity(jobs, local_ci)
    _assert_backend_test_parity(jobs, local_ci)
