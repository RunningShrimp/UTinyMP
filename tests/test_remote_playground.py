"""Track W2-2：远端 GPU Playground SSH 隧道代理与 API 集成测试（REQ-EVAL-103）。"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api import routes_playground
from ftflow.api.app import create_app
from ftflow.core import fs, jobs, runner
from ftflow.core.errors import EXIT_CONCURRENT, EXIT_CONFIG, EXIT_REMOTE_UNREACHABLE, FtwError
from ftflow.core.workspace import init_workspace, new_project
from ftflow.deploy import remote, remote_playground

FAKE_TARGET: dict[str, Any] = {
    "host": "gpu.example.com",
    "user": "trainer",
    "port": 2222,
    "key": "/tmp/id_ed25519",
    "python": "/opt/venv/bin/python",
    "agent_port": 18080,
}


class _FakeStderr:
    def __init__(self, content: bytes = b"") -> None:
        self._content = content
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        return self._content if size < 0 else self._content[:size]

    def close(self) -> None:
        self.closed = True


class _FakeProc:
    def __init__(
        self,
        *,
        pid: int = 43210,
        poll_code: int | None = None,
        stderr: bytes = b"",
        hang_on_terminate: bool = False,
    ) -> None:
        self.pid = pid
        self.poll_code = poll_code
        self.stderr = _FakeStderr(stderr)
        self.hang_on_terminate = hang_on_terminate
        self.terminated = False
        self.killed = False
        self.waited = 0

    def poll(self) -> int | None:
        return self.poll_code

    def terminate(self) -> None:
        self.terminated = True
        if not self.hang_on_terminate:
            self.poll_code = -15

    def kill(self) -> None:
        self.killed = True
        self.poll_code = -9

    def wait(self, timeout: float | None = None) -> int:
        self.waited += 1
        if self.poll_code is None and self.hang_on_terminate:
            raise subprocess.TimeoutExpired(cmd="ssh", timeout=timeout or 0)
        return 0 if self.poll_code is None else self.poll_code


@pytest.fixture(autouse=True)
def _clear_tunnels() -> Iterator[None]:
    with remote_playground._TUNNEL_LOCK:
        remote_playground._TUNNELS.clear()
    yield
    with remote_playground._TUNNEL_LOCK:
        remote_playground._TUNNELS.clear()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return tmp_path


def _make_adapter(proj_dir: Path, exp_id: str) -> Path:
    adapter_dir = proj_dir / "artifacts" / "adapters" / exp_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    return adapter_dir


def _fake_local_start(
    root: Path,
    project: str,
    kind: str,
    command: str,
    *,
    argv: list[str] | None = None,
    port: int | None = None,
) -> jobs.Job:
    job_id = jobs.next_id()
    jobs.create_job(
        root, job_id, project, kind, command, f"state/logs/{job_id}.log", argv=argv, port=port
    )
    jobs.mark_running(root, job_id)
    return jobs.get_job(root, job_id)


def _make_hooks(
    tmp_path: Path,
    *,
    target: dict[str, Any] | None = None,
    proc: _FakeProc | None = None,
    agent_calls: list[tuple[str, str, dict[str, Any] | None]] | None = None,
    popen_calls: list[tuple[list[str], dict[str, Any]]] | None = None,
    sync_calls: list[tuple[Path, str, tuple[str, ...]]] | None = None,
    host_key_calls: list[bool] | None = None,
    remote_job_response: dict[str, Any] | None = None,
    popen_exc: Exception | None = None,
    agent_error: Exception | None = None,
    remote_port: int = 19123,
    kill_calls: list[int] | None = None,
    pid_alive: bool = True,
) -> remote_playground.TunnelHooks:
    resolved_target = dict(FAKE_TARGET if target is None else target)
    kh_file = tmp_path / "known_hosts"
    fake_proc = proc if proc is not None else _FakeProc()

    def _get_remote(root: Path, alias: str) -> dict[str, Any]:
        return resolved_target

    def _ensure_host_key(t: dict[str, Any], accept_new: bool = False) -> str:
        if host_key_calls is not None:
            host_key_calls.append(accept_new)
        return "SHA256:fake"

    def _free_port(t: dict[str, Any], python_path: str) -> int:
        return remote_port

    def _sync(
        t: dict[str, Any], proj_dir: Path, job_id: str, extra: tuple[str, ...] = ()
    ) -> list[str]:
        if sync_calls is not None:
            sync_calls.append((proj_dir, job_id, extra))
        return list(extra)

    def _agent_call(
        t: dict[str, Any],
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if agent_calls is not None:
            agent_calls.append((method, path, payload))
        if agent_error is not None:
            raise agent_error
        if method == "POST" and path == "/jobs":
            return remote_job_response or {"id": (payload or {}).get("id"), "status": "running"}
        if method == "GET" and path.startswith("/jobs/"):
            return {"status": "running"}
        return {"ok": True}

    def _popen(argv: list[str], **kwargs: Any) -> Any:
        if popen_calls is not None:
            popen_calls.append((list(argv), dict(kwargs)))
        if popen_exc is not None:
            raise popen_exc
        return fake_proc

    def _kill(pid: int) -> None:
        if kill_calls is not None:
            kill_calls.append(pid)

    return remote_playground.TunnelHooks(
        popen_fn=_popen,
        agent_call_fn=_agent_call,
        free_port_fn=_free_port,
        sync_fn=_sync,
        ensure_host_key_fn=_ensure_host_key,
        get_remote_fn=_get_remote,
        known_hosts_fn=lambda: kh_file,
        pid_alive_fn=lambda _pid: pid_alive,
        kill_pid_fn=_kill,
        sleep_fn=lambda _s: None,
    )


def test_build_tunnel_argv_options_and_validation(tmp_path: Path) -> None:
    kh = tmp_path / "kh"
    argv = remote_playground.build_tunnel_argv(
        FAKE_TARGET, 18111, 19123, known_hosts_fn=lambda: kh
    )
    assert argv == [
        "ssh",
        "-N",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=8",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", f"UserKnownHostsFile={kh}",
        "-o", "ControlMaster=no",
        "-o", "ControlPath=none",
        "-L", "127.0.0.1:18111:127.0.0.1:19123",
        "-p", "2222",
        "-i", "/tmp/id_ed25519",
        "--", "trainer@gpu.example.com",
    ]
    joined = " ".join(argv)
    assert "ControlMaster=auto" not in joined
    assert "ControlPersist" not in joined

    no_key = {**FAKE_TARGET, "key": None, "port": 22}
    argv_no_key = remote_playground.build_tunnel_argv(
        no_key, 18111, 19123, known_hosts_fn=lambda: kh
    )
    assert "-i" not in argv_no_key
    assert argv_no_key[-2:] == ["--", "trainer@gpu.example.com"]

    for bad_port in (0, -1, 65536, True, False, "22"):
        with pytest.raises(FtwError) as exc_info:
            remote_playground.build_tunnel_argv(
                FAKE_TARGET, bad_port, 19123, known_hosts_fn=lambda: kh  # type: ignore[arg-type]
            )
        assert exc_info.value.code == EXIT_CONFIG
        with pytest.raises(FtwError) as exc_info:
            remote_playground.build_tunnel_argv(
                FAKE_TARGET, 18111, bad_port, known_hosts_fn=lambda: kh  # type: ignore[arg-type]
            )
        assert exc_info.value.code == EXIT_CONFIG

    for bad_target in (
        {**FAKE_TARGET, "host": "evil;rm -rf /"},
        {**FAKE_TARGET, "user": "-oProxyCommand=id"},
        {**FAKE_TARGET, "key": "/tmp/../etc/passwd"},
        {**FAKE_TARGET, "key": "-i/bad"},
        {**FAKE_TARGET, "port": 0},
    ):
        with pytest.raises(FtwError) as exc_info:
            remote_playground.build_tunnel_argv(
                bad_target, 18111, 19123, known_hosts_fn=lambda: kh
            )
        assert exc_info.value.code == EXIT_CONFIG

    with pytest.raises(FtwError) as exc_info:
        remote_playground.build_tunnel_argv(
            FAKE_TARGET, 18111, 19123, known_hosts_fn=lambda: Path("/tmp/bad\nkh")
        )
    assert exc_info.value.code == EXIT_CONFIG


def test_start_remote_playground_happy_path_and_distinct_remote_id(workspace: Path) -> None:
    proj_dir = new_project(workspace, "demo", "客服", None)
    _make_adapter(proj_dir, "exp-001")
    agent_calls: list[tuple[str, str, dict[str, Any] | None]] = []
    popen_calls: list[tuple[list[str], dict[str, Any]]] = []
    sync_calls: list[tuple[Path, str, tuple[str, ...]]] = []
    host_key_calls: list[bool] = []
    proc = _FakeProc(pid=54321)
    hooks = _make_hooks(
        workspace,
        proc=proc,
        agent_calls=agent_calls,
        popen_calls=popen_calls,
        sync_calls=sync_calls,
        host_key_calls=host_key_calls,
        remote_job_response={"id": "rjob-custom-1", "status": "running"},
        remote_port=19555,
    )
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias="gpu-a",
        adapter_path="artifacts/adapters/exp-001",
        idle_timeout_s=600,
        local_port=18555,
        remote_port=0,
    )
    job, meta = remote_playground.start_remote_playground(
        workspace, "demo", proj_dir, opts, hooks=hooks
    )

    assert host_key_calls == [False]
    assert sync_calls == [(proj_dir, job.id, ("artifacts/adapters/exp-001",))]
    assert len(agent_calls) == 1
    method, path, spec = agent_calls[0]
    assert (method, path) == ("POST", "/jobs")
    assert spec is not None
    assert spec["id"] == job.id
    assert spec["kind"] == "serve"
    assert spec["exclusive_gpu"] is True
    assert spec["workdir"] == remote.remote_run_dir_sftp(job.id)
    assert spec["command"] == [
        "/opt/venv/bin/python",
        "serve/app.py",
        "--host", "127.0.0.1",
        "--port", "19555",
        "--idle-timeout", "600",
        "--adapter", "artifacts/adapters/exp-001",
    ]
    assert len(popen_calls) == 1
    tunnel_argv, popen_kw = popen_calls[0]
    assert "127.0.0.1:18555:127.0.0.1:19555" in tunnel_argv
    assert popen_kw["stdin"] == subprocess.DEVNULL
    assert popen_kw["stdout"] == subprocess.DEVNULL
    assert popen_kw["stderr"] == subprocess.PIPE

    assert job.kind == runner.KIND_SERVE
    assert job.status == "running"
    assert job.port == 18555
    assert job.id != "rjob-custom-1"
    assert meta["target"] == "gpu-a"
    assert meta["remote_job_id"] == "rjob-custom-1"
    assert meta["remote_port"] == 19555
    assert meta["local_port"] == 18555
    assert meta["tunnel_pid"] == 54321
    assert meta["adapter_path"] == "artifacts/adapters/exp-001"
    assert meta["idle_timeout_s"] == 600

    meta_file = workspace / remote_playground.PLAYGROUND_REMOTE_DIR / f"{job.id}.json"
    assert meta_file.is_file()
    assert (meta_file.stat().st_mode & 0o777) == 0o600
    assert remote_playground.read_remote_meta(workspace, job.id) == meta
    assert job.id in remote_playground._TUNNELS


def test_start_remote_playground_orphan_cleanup_on_tunnel_exit_and_spawn_error(
    workspace: Path,
) -> None:
    proj_dir = new_project(workspace, "demo", "客服", None)
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias="gpu-a",
        adapter_path=None,
        idle_timeout_s=900,
        local_port=18666,
        remote_port=19666,
    )

    # 1. 隧道启动后立即退出 -> 必须调用 /jobs/{id}/stop 并关闭 stderr，不遗留本地记录
    agent_calls: list[tuple[str, str, dict[str, Any] | None]] = []
    dead_proc = _FakeProc(poll_code=255, stderr=b"bind: address already in use")
    hooks = _make_hooks(workspace, proc=dead_proc, agent_calls=agent_calls)
    with pytest.raises(FtwError) as exc_info:
        remote_playground.start_remote_playground(workspace, "demo", proj_dir, opts, hooks=hooks)
    assert exc_info.value.code == EXIT_REMOTE_UNREACHABLE
    assert "address already in use" in exc_info.value.message
    assert dead_proc.stderr.closed is True
    assert [call[:2] for call in agent_calls] == [
        ("POST", "/jobs"),
        ("POST", f"/jobs/{agent_calls[0][2]['id']}/stop"),  # type: ignore[index]
    ]
    assert jobs.list_project_jobs(workspace, "demo") == []
    assert remote_playground._TUNNELS == {}

    # 2. popen 抛 OSError 且回滚 stop 也失败 -> 仍保留 EXIT_REMOTE_UNREACHABLE 原始错误
    stop_attempts: list[str] = []

    def _agent_with_stop_fail(
        t: dict[str, Any], method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if path.endswith("/stop"):
            stop_attempts.append(path)
            raise FtwError("ssh down", code=EXIT_REMOTE_UNREACHABLE)
        return {"id": (payload or {}).get("id"), "status": "running"}

    err_hooks = remote_playground.TunnelHooks(
        popen_fn=lambda *a, **kw: (_ for _ in ()).throw(OSError("ssh not found")),
        agent_call_fn=_agent_with_stop_fail,
        free_port_fn=lambda *a: 19666,
        sync_fn=lambda *a, **kw: [],
        ensure_host_key_fn=lambda *a, **kw: "SHA256:ok",
        get_remote_fn=lambda *a: FAKE_TARGET,
        known_hosts_fn=lambda: workspace / "kh",
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(FtwError) as os_exc:
        remote_playground.start_remote_playground(
            workspace, "demo", proj_dir, opts, hooks=err_hooks
        )
    assert os_exc.value.code == EXIT_REMOTE_UNREACHABLE
    assert len(stop_attempts) == 1


def test_start_remote_playground_rolls_back_on_meta_write_failure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = new_project(workspace, "demo", "客服", None)
    agent_calls: list[tuple[str, str, dict[str, Any] | None]] = []
    proc = _FakeProc(pid=11111)
    hooks = _make_hooks(workspace, proc=proc, agent_calls=agent_calls)
    monkeypatch.setattr(
        fs, "atomic_write_json", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full"))
    )
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias="gpu-a",
        adapter_path=None,
        idle_timeout_s=900,
        local_port=18777,
        remote_port=19777,
    )
    with pytest.raises(OSError, match="disk full"):
        remote_playground.start_remote_playground(workspace, "demo", proj_dir, opts, hooks=hooks)
    assert proc.terminated is True
    assert proc.stderr.closed is True
    assert remote_playground._TUNNELS == {}
    created_id = agent_calls[0][2]["id"]  # type: ignore[index]
    assert agent_calls[1][:2] == ("POST", f"/jobs/{created_id}/stop")
    assert jobs.get_job(workspace, created_id).status == "cancelled"


def test_reconcile_remote_playground_states_and_soft_blip(workspace: Path) -> None:
    proj_dir = new_project(workspace, "demo", "客服", None)
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias="gpu-a",
        adapter_path=None,
        idle_timeout_s=300,
        local_port=18881,
        remote_port=19881,
    )

    # 1. 运行中 + 单次 SSH 抖动 -> 软失败保留会话
    proc1 = _FakeProc(pid=20001)
    job1, meta1 = remote_playground.start_remote_playground(
        workspace, "demo", proj_dir, opts, hooks=_make_hooks(workspace, proc=proc1)
    )
    blip_hooks = _make_hooks(
        workspace, proc=proc1, agent_error=FtwError("timeout", code=EXIT_REMOTE_UNREACHABLE)
    )
    assert remote_playground.reconcile_remote_playground(workspace, job1.id, hooks=blip_hooks) == (
        meta1
    )
    assert proc1.terminated is False
    assert jobs.get_job(workspace, job1.id).status == "running"

    # 2. 远端 idle timeout 进入终态 succeeded -> 停隧道、mark_finished(0)、清 meta
    def _term_call(
        t: dict[str, Any], method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return {"status": "succeeded", "exit_code": 0}

    done_hooks = remote_playground.TunnelHooks(
        agent_call_fn=_term_call,
        get_remote_fn=lambda *a: FAKE_TARGET,
    )
    assert remote_playground.reconcile_remote_playground(workspace, job1.id, hooks=done_hooks) is (
        None
    )
    assert proc1.terminated is True
    assert job1.id not in remote_playground._TUNNELS
    finished1 = jobs.get_job(workspace, job1.id)
    assert finished1.status == "succeeded"
    assert finished1.exit_code == 0
    assert remote_playground.read_remote_meta(workspace, job1.id) is None

    # 3. 本地隧道已死（即使远端仍 running）-> 尽力 stop 远端任务、标 failed 并清理
    proc2 = _FakeProc(pid=20002)
    job2, _ = remote_playground.start_remote_playground(
        workspace, "demo", proj_dir, opts, hooks=_make_hooks(workspace, proc=proc2)
    )
    proc2.poll_code = 255
    dead_tunnel_calls: list[tuple[str, str, dict[str, Any] | None]] = []
    assert (
        remote_playground.reconcile_remote_playground(
            workspace,
            job2.id,
            hooks=_make_hooks(workspace, proc=proc2, agent_calls=dead_tunnel_calls),
        )
        is None
    )
    assert [call[:2] for call in dead_tunnel_calls] == [
        ("GET", f"/jobs/{job2.id}"),
        ("POST", f"/jobs/{job2.id}/stop"),
    ]
    finished2 = jobs.get_job(workspace, job2.id)
    assert finished2.status == "failed"
    assert finished2.exit_code == 1
    assert remote_playground.read_remote_meta(workspace, job2.id) is None

    # 4. API 重启后无内存句柄 -> 用 kill_pid_fn 清理残留隧道进程
    job3 = jobs.create_job(
        workspace, "job-restart-1", "demo", runner.KIND_SERVE, "ssh-tunnel", "state/logs/r.log"
    )
    jobs.mark_running(workspace, job3.id)
    fs.atomic_write_json(
        workspace / remote_playground.PLAYGROUND_REMOTE_DIR / f"{job3.id}.json",
        {
            "target": "gpu-a",
            "remote_job_id": job3.id,
            "remote_port": 19882,
            "local_port": 18882,
            "tunnel_pid": 99999,
            "adapter_path": None,
            "idle_timeout_s": 300,
            "created_at": "2026-12-29T00:00:00+00:00",
        },
        mode=0o600,
    )
    killed_pids: list[int] = []
    restart_hooks = remote_playground.TunnelHooks(
        agent_call_fn=lambda *a, **kw: {"status": "failed", "exit_code": 137},
        get_remote_fn=lambda *a: FAKE_TARGET,
        pid_alive_fn=lambda _pid: True,
        kill_pid_fn=killed_pids.append,
    )
    assert (
        remote_playground.reconcile_remote_playground(workspace, job3.id, hooks=restart_hooks)
        is None
    )
    assert killed_pids == [99999]
    assert jobs.get_job(workspace, job3.id).status == "failed"
    assert jobs.get_job(workspace, job3.id).exit_code == 137


def test_stop_remote_playground_kills_hung_tunnel_and_tolerates_unreachable(
    workspace: Path,
) -> None:
    proj_dir = new_project(workspace, "demo", "客服", None)
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias="gpu-a",
        adapter_path=None,
        idle_timeout_s=300,
        local_port=18900,
        remote_port=19900,
    )
    hung = _FakeProc(pid=30001, hang_on_terminate=True)
    job, _ = remote_playground.start_remote_playground(
        workspace, "demo", proj_dir, opts, hooks=_make_hooks(workspace, proc=hung)
    )
    stop_hooks = _make_hooks(
        workspace,
        proc=hung,
        agent_error=FtwError("ssh unreachable", code=EXIT_REMOTE_UNREACHABLE),
    )
    assert remote_playground.stop_remote_playground(workspace, job.id, hooks=stop_hooks) is True
    assert hung.terminated is True
    assert hung.killed is True
    assert hung.stderr.closed is True
    assert jobs.get_job(workspace, job.id).status == "cancelled"
    assert remote_playground.read_remote_meta(workspace, job.id) is None
    assert remote_playground.stop_remote_playground(workspace, job.id, hooks=stop_hooks) is False


def test_read_remote_meta_rejects_symlink(workspace: Path) -> None:
    outside = workspace / "outside.json"
    outside.write_text('{"target":"gpu-a","remote_job_id":"job-1"}', encoding="utf-8")
    meta_dir = workspace / remote_playground.PLAYGROUND_REMOTE_DIR
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "job-sym.json").symlink_to(outside)
    with pytest.raises(FtwError) as exc_info:
        remote_playground.read_remote_meta(workspace, "job-sym")
    assert exc_info.value.code == EXIT_CONFIG


def _patch_remote_backend(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    targets: dict[str, dict[str, Any]] | None = None,
    proc: _FakeProc | None = None,
    remote_state: dict[str, Any] | None = None,
    post_job_error: Exception | None = None,
) -> dict[str, Any]:
    recorded: dict[str, Any] = {"agent_calls": [], "popen_calls": [], "sync_calls": []}
    target_map = dict(targets if targets is not None else {"gpu-a": dict(FAKE_TARGET)})
    state_holder = remote_state if remote_state is not None else {"status": "running"}
    fake_proc = proc if proc is not None else _FakeProc(pid=61234)

    def _get_remote(root: Path, alias: str) -> dict[str, Any]:
        if alias not in target_map:
            raise remote.RemoteNotFound(alias)
        return target_map[alias]

    def _agent_call(
        target: dict[str, Any],
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        recorded["agent_calls"].append((method, path, payload))
        if method == "POST" and path == "/jobs":
            if post_job_error is not None:
                raise post_job_error
            return {"id": (payload or {}).get("id"), "status": "running"}
        if method == "GET" and path.startswith("/jobs/"):
            return dict(state_holder)
        if method == "POST" and path.endswith("/stop"):
            state_holder["status"] = "cancelled"
            return {"status": "cancelled"}
        return {"ok": True}

    def _popen(argv: list[str], **kwargs: Any) -> Any:
        recorded["popen_calls"].append((list(argv), dict(kwargs)))
        return fake_proc

    def _sync(
        target: dict[str, Any], proj_dir: Path, job_id: str, extra: tuple[str, ...] = ()
    ) -> list[str]:
        recorded["sync_calls"].append((proj_dir, job_id, extra))
        return list(extra)

    monkeypatch.setattr(remote, "get_remote", _get_remote)
    monkeypatch.setattr(remote, "ensure_host_key", lambda root, alias, accept_new=False: "SHA256:x")
    monkeypatch.setattr(remote, "_free_port", lambda target, py: 19333)
    monkeypatch.setattr(remote, "sync_project", _sync)
    monkeypatch.setattr(remote, "agent_call", _agent_call)
    monkeypatch.setattr(remote, "_known_hosts_path", lambda: workspace / "known_hosts")
    monkeypatch.setattr(subprocess, "Popen", _popen)
    monkeypatch.setattr(remote_playground, "TUNNEL_STARTUP_WAIT_S", 0.0)
    return recorded


def test_routes_playground_remote_lifecycle_compare_conflicts_and_reconcile(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = new_project(workspace, "demo", "客服", None)
    _make_adapter(proj_dir, "exp-001")
    _make_adapter(proj_dir, "exp-002")
    proc = _FakeProc(pid=61234)
    remote_state: dict[str, Any] = {"status": "running"}
    recorded = _patch_remote_backend(
        workspace,
        monkeypatch,
        targets={"gpu-a": dict(FAKE_TARGET), "gpu-b": dict(FAKE_TARGET)},
        proc=proc,
        remote_state=remote_state,
    )
    client = TestClient(create_app(workspace))

    # 1. 启动远端试聊 -> 202 含 target/remote_job_id
    started = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "gpu-a", "adapter": "artifacts/adapters/exp-001", "idle_timeout_s": 600},
        headers={"Idempotency-Key": "rm-start"},
    )
    assert started.status_code == 202
    s_body = started.json()
    job_id = s_body["job_id"]
    local_port = s_body["port"]
    assert s_body["target"] == "gpu-a"
    assert s_body["remote_job_id"] == job_id
    assert s_body["adapter_path"] == "artifacts/adapters/exp-001"
    assert recorded["agent_calls"][0][2]["exclusive_gpu"] is True

    # 2. status 探活经隧道 local_port 返回 ready + target/remote_job_id
    seen_urls: list[str] = []

    def _health_get(url: str, timeout: float = 2.0, **kwargs: Any) -> httpx.Response:
        seen_urls.append(url)
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "adapter": True,
                "adapter_path": "artifacts/adapters/exp-001",
                "device": "cuda:0",
                "idle_timeout_s": 600,
            },
        )

    monkeypatch.setattr(routes_playground.httpx, "get", _health_get)
    st = client.get("/api/projects/demo/playground/status").json()
    assert st["running"] is True and st["ready"] is True
    assert st["target"] == "gpu-a" and st["remote_job_id"] == job_id
    assert st["port"] == local_port
    assert st["device"] == "cuda:0"
    assert seen_urls == [f"http://127.0.0.1:{local_port}/health"]

    # 3. 同一 target + 空/同 adapter -> 200 复用
    reused = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "gpu-a", "adapter": ""},
        headers={"Idempotency-Key": "rm-reuse"},
    )
    assert reused.status_code == 200
    assert reused.json()["job_id"] == job_id
    assert reused.json()["target"] == "gpu-a"
    assert reused.json()["remote_job_id"] == job_id

    # 4. 切换目标（gpu-b / local）或切换 adapter -> 409 且绝不终止在跑任务
    for idx, body in enumerate((
        {"target": "gpu-b"},
        {"target": ""},
        {"target": "gpu-a", "adapter": "artifacts/adapters/exp-002"},
    )):
        conflict = client.post(
            "/api/projects/demo/playground/start",
            json=body,
            headers={"Idempotency-Key": f"rm-conf-{idx}"},
        )
        assert conflict.status_code == 409
        assert conflict.json()["code"] == EXIT_CONCURRENT
    assert proc.terminated is False

    # 5. compare 与 compare/stream 自动代理至 127.0.0.1:{local_port}
    proxy_urls: list[str] = []

    class _ProxyClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _ProxyClient:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def get(self, url: str, timeout: float | None = None) -> httpx.Response:
            proxy_urls.append(url)
            return httpx.Response(200, json={"status": "ok", "adapter": True, "device": "cuda:0"})

        def post(self, url: str, json: dict[str, Any]) -> httpx.Response:
            proxy_urls.append(url)
            ans = "微调远端" if json["use_adapter"] else "基座远端"
            return httpx.Response(
                200, json={"choices": [{"message": {"role": "assistant", "content": ans}}]}
            )

        def stream(self, method: str, url: str, json: dict[str, Any]) -> Any:
            proxy_urls.append(url)
            chunk = "F" if json["use_adapter"] else "B"

            class _Resp:
                status_code = 200
                headers = {"content-type": "text/event-stream"}

                def __enter__(self) -> _Resp:
                    return self

                def __exit__(self, *args: object) -> bool:
                    return False

                def iter_lines(self) -> Iterator[str]:
                    yield f'data: {{"choices":[{{"delta":{{"content":"{chunk}"}}}}]}}'
                    yield "data: [DONE]"

            return _Resp()

    monkeypatch.setattr(routes_playground.httpx, "Client", _ProxyClient)
    cmp_resp = client.post("/api/projects/demo/playground/compare", json={"prompt": "你好"})
    assert cmp_resp.status_code == 200
    assert cmp_resp.json()["base"]["answer"] == "基座远端"
    assert cmp_resp.json()["finetuned"]["answer"] == "微调远端"
    assert cmp_resp.json()["device"] == "cuda:0"

    stream_resp = client.post(
        "/api/projects/demo/playground/compare/stream", json={"prompt": "你好"}
    )
    assert stream_resp.status_code == 200
    assert all(url.startswith(f"http://127.0.0.1:{local_port}/") for url in proxy_urls)

    # 6. stop 停远端任务 + 终止本地隧道
    stopped = client.post("/api/projects/demo/playground/stop")
    assert stopped.status_code == 200
    assert stopped.json() == {
        "stopped": True,
        "job_id": job_id,
        "cli": f"ftflow stop {job_id}",
    }
    assert proc.terminated is True
    assert any(c[:2] == ("POST", f"/jobs/{job_id}/stop") for c in recorded["agent_calls"])
    after = client.get("/api/projects/demo/playground/status").json()
    assert after["running"] is False
    assert after["target"] is None
    assert after["remote_job_id"] is None

    # 7. 重新启动后远端 idle-timeout -> GET /status 触发对账并清理
    proc2 = _FakeProc(pid=61235)
    remote_state["status"] = "running"
    _patch_remote_backend(
        workspace,
        monkeypatch,
        targets={"gpu-a": dict(FAKE_TARGET)},
        proc=proc2,
        remote_state=remote_state,
    )
    started2 = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "gpu-a"},
        headers={"Idempotency-Key": "rm-start-2"},
    )
    assert started2.status_code == 202
    remote_state["status"] = "succeeded"
    remote_state["exit_code"] = 0
    idle_st = client.get("/api/projects/demo/playground/status").json()
    assert idle_st["running"] is False
    assert idle_st["target"] is None
    assert idle_st["remote_job_id"] is None
    assert proc2.terminated is True


def test_routes_playground_remote_errors_and_local_regression(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    new_project(workspace, "demo", "客服", None)
    client = TestClient(create_app(workspace))

    # 1. 非法别名 -> 422
    _patch_remote_backend(workspace, monkeypatch)
    bad = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "../evil"},
        headers={"Idempotency-Key": "err-alias"},
    )
    assert bad.status_code == 422

    # 2. 未登记目标 -> 404
    missing = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "no-such-gpu"},
        headers={"Idempotency-Key": "err-404"},
    )
    assert missing.status_code == 404

    # 3. 远端 GPU 锁冲突（EXIT_CONCURRENT=17）-> 409
    _patch_remote_backend(
        workspace,
        monkeypatch,
        post_job_error=FtwError("GPU 正被任务占用：job-busy", code=EXIT_CONCURRENT, hint="忙"),
    )
    busy = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "gpu-a"},
        headers={"Idempotency-Key": "err-r6"},
    )
    assert busy.status_code == 409
    assert busy.json()["code"] == EXIT_CONCURRENT
    assert "job-busy" in busy.json()["detail"]

    # 4. 本地模式零回归：target/remote_job_id 均为 None，stop 走 service.stop_job
    monkeypatch.setattr(app_module.service, "start_detached", _fake_local_start)
    stopped_local: list[str] = []
    monkeypatch.setattr(
        app_module.service,
        "stop_job",
        lambda root, job_id, grace_s=10: stopped_local.append(job_id) or {"job_id": job_id},
    )
    local_start = client.post(
        "/api/projects/demo/playground/start",
        json={},
        headers={"Idempotency-Key": "local-ok"},
    )
    assert local_start.status_code == 202
    assert local_start.json()["target"] is None
    assert local_start.json()["remote_job_id"] is None
    local_id = local_start.json()["job_id"]

    # 本地运行中请求切远端 -> 409 且不杀本地任务
    local_to_remote = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "gpu-a"},
        headers={"Idempotency-Key": "local-to-remote"},
    )
    assert local_to_remote.status_code == 409
    assert local_to_remote.json()["current_target"] is None
    assert local_to_remote.json()["requested_target"] == "gpu-a"
    assert stopped_local == []

    monkeypatch.setattr(
        routes_playground.httpx,
        "get",
        lambda url, timeout=2.0, **kw: httpx.Response(
            200, json={"status": "ok", "adapter": False, "device": "cpu"}
        ),
    )
    local_status = client.get("/api/projects/demo/playground/status").json()
    assert local_status["target"] is None
    assert local_status["remote_job_id"] is None

    local_stop = client.post("/api/projects/demo/playground/stop")
    assert local_stop.status_code == 200
    assert stopped_local == [local_id]


def test_start_remote_playground_validates_tunnel_before_dispatch_and_rolls_back_bad_id(
    workspace: Path,
) -> None:
    proj_dir = new_project(workspace, "demo", "客服", None)
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias="gpu-a",
        adapter_path=None,
        idle_timeout_s=300,
        local_port=18911,
        remote_port=19911,
    )

    # 1. 非法目标字段导致 build_tunnel_argv 失败 -> 绝不 sync 或 POST /jobs
    bad_calls: list[tuple[str, str, dict[str, Any] | None]] = []
    bad_syncs: list[tuple[Path, str, tuple[str, ...]]] = []
    bad_hooks = _make_hooks(
        workspace,
        target={**FAKE_TARGET, "host": "evil;id"},
        agent_calls=bad_calls,
        sync_calls=bad_syncs,
    )
    with pytest.raises(FtwError) as cfg_exc:
        remote_playground.start_remote_playground(
            workspace, "demo", proj_dir, opts, hooks=bad_hooks
        )
    assert cfg_exc.value.code == EXIT_CONFIG
    assert bad_syncs == []
    assert bad_calls == []

    # 2. 远端 POST /jobs 返回非法 job id -> 回滚停止 draft job_id
    id_calls: list[tuple[str, str, dict[str, Any] | None]] = []
    id_hooks = _make_hooks(
        workspace,
        agent_calls=id_calls,
        remote_job_response={"id": "../evil", "status": "running"},
    )
    with pytest.raises(FtwError) as id_exc:
        remote_playground.start_remote_playground(
            workspace, "demo", proj_dir, opts, hooks=id_hooks
        )
    assert id_exc.value.code == EXIT_CONFIG
    dispatched_id = id_calls[0][2]["id"]  # type: ignore[index]
    assert [call[:2] for call in id_calls] == [
        ("POST", "/jobs"),
        ("POST", f"/jobs/{dispatched_id}/stop"),
    ]
    assert jobs.list_project_jobs(workspace, "demo") == []
    assert remote_playground._TUNNELS == {}


def test_supervisor_reap_skips_remote_playground_after_grace(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.supervisor import service

    proj_dir = new_project(workspace, "demo", "客服", None)
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias="gpu-a",
        adapter_path=None,
        idle_timeout_s=300,
        local_port=18922,
        remote_port=19922,
    )
    remote_job, _ = remote_playground.start_remote_playground(
        workspace, "demo", proj_dir, opts, hooks=_make_hooks(workspace)
    )
    local_orphan = jobs.create_job(
        workspace, "job-local-orphan", "demo", runner.KIND_SERVE, "serve", "state/logs/l.log"
    )
    jobs.mark_running(workspace, local_orphan.id)
    # 模拟超过 NO_PID_GRACE_S（60s）
    with jobs.transaction(workspace) as conn:
        conn.execute(
            "UPDATE jobs SET started_at = ? WHERE id IN (?, ?)",
            ("2020-01-01T00:00:00+00:00", remote_job.id, local_orphan.id),
        )
    reaped = service.reap(workspace)
    assert [j.id for j in reaped] == [local_orphan.id]
    assert jobs.get_job(workspace, remote_job.id).status == "running"
    assert jobs.get_job(workspace, local_orphan.id).status == "failed"

    # 软链元数据异常时 reap 保守跳过，不阻断全局回收
    sym_job = jobs.create_job(
        workspace, "job-sym-reap", "demo", runner.KIND_SERVE, "serve", "state/logs/s.log"
    )
    jobs.mark_running(workspace, sym_job.id)
    outside = workspace / "evil.json"
    outside.write_text('{"target":"gpu-a","remote_job_id":"x"}', encoding="utf-8")
    (workspace / remote_playground.PLAYGROUND_REMOTE_DIR / f"{sym_job.id}.json").symlink_to(
        outside
    )
    assert service.reap(workspace) == []
    assert jobs.get_job(workspace, sym_job.id).status == "running"


def test_lifespan_shutdown_stops_remote_playground(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    new_project(workspace, "demo", "客服", None)
    proc = _FakeProc(pid=71234)
    recorded = _patch_remote_backend(workspace, monkeypatch, proc=proc)
    local_stops: list[str] = []
    monkeypatch.setattr(
        app_module.service,
        "stop_job",
        lambda root, job_id, grace_s=10: local_stops.append(job_id) or {"job_id": job_id},
    )
    app = create_app(workspace)
    app.state.pipeline_worker_enabled = False
    with TestClient(app) as client:
        started = client.post(
            "/api/projects/demo/playground/start",
            json={"target": "gpu-a"},
            headers={"Idempotency-Key": "life-start"},
        )
        assert started.status_code == 202
        job_id = started.json()["job_id"]
    assert local_stops == []
    assert proc.terminated is True
    assert any(c[:2] == ("POST", f"/jobs/{job_id}/stop") for c in recorded["agent_calls"])
    assert jobs.get_job(workspace, job_id).status == "cancelled"
    assert remote_playground.read_remote_meta(workspace, job_id) is None


def test_routes_remote_reject_concurrent_and_compare_reconciles_dead_session(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    new_project(workspace, "demo", "客服", None)
    remote_state: dict[str, Any] = {"status": "running"}
    recorded = _patch_remote_backend(workspace, monkeypatch, remote_state=remote_state)
    client = TestClient(create_app(workspace))

    # 1. 同工程本地 train 在跑 -> 启动远端 playground 返回 409 且不派发远端任务
    train_id = jobs.next_id()
    jobs.create_job(workspace, train_id, "demo", "train.llamafactory", "train", "state/logs/t.log")
    jobs.mark_running(workspace, train_id)
    blocked = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "gpu-a"},
        headers={"Idempotency-Key": "rm-proj-busy"},
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == EXIT_CONCURRENT
    assert blocked.json()["blocking_job"]["id"] == train_id
    assert recorded["agent_calls"] == []
    jobs.mark_finished(workspace, train_id, 0)

    # 2. 启动后远端进入终态 -> compare 与 compare/stream 先对账并返回 409（非陈旧 503）
    started = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "gpu-a"},
        headers={"Idempotency-Key": "rm-cmp-rec"},
    )
    assert started.status_code == 202
    job_id = started.json()["job_id"]
    remote_state["status"] = "succeeded"
    remote_state["exit_code"] = 0

    cmp_resp = client.post("/api/projects/demo/playground/compare", json={"prompt": "你好"})
    assert cmp_resp.status_code == 409
    assert jobs.get_job(workspace, job_id).status == "succeeded"

    remote_state["status"] = "running"
    _patch_remote_backend(
        workspace, monkeypatch, proc=_FakeProc(pid=61240), remote_state=remote_state
    )
    started2 = client.post(
        "/api/projects/demo/playground/start",
        json={"target": "gpu-a"},
        headers={"Idempotency-Key": "rm-cmp-rec-2"},
    )
    assert started2.status_code == 202
    job_id2 = started2.json()["job_id"]
    remote_state["status"] = "failed"
    remote_state["exit_code"] = 1
    stream_resp = client.post(
        "/api/projects/demo/playground/compare/stream", json={"prompt": "你好"}
    )
    assert stream_resp.status_code == 409
    assert jobs.get_job(workspace, job_id2).status == "failed"


def test_find_lock_blocker_matches_serve_and_shared_project_locks(workspace: Path) -> None:
    """对齐 W2-3 KIND_SERVE 锁名：serve-<name>、shared:project-<name> 与 project-<name> 均命中。"""
    new_project(workspace, "demo", "客服", None)
    active = jobs.create_job(
        workspace, "job-srv-lock", "demo", runner.KIND_SERVE, "serve", "state/logs/s.log"
    )
    jobs.mark_running(workspace, active.id)
    for msg in (
        "资源被占用：serve-demo",
        "资源被占用：shared:project-demo",
        "资源被占用：project-demo",
    ):
        found = routes_playground._find_lock_blocker(workspace, "demo", msg)
        assert found is not None and found.id == active.id
    assert (
        routes_playground._find_lock_blocker(workspace, "demo", "资源被占用：serve-other") is None
    )


def test_start_remote_playground_prefers_managed_venv_and_modelscope_env(
    workspace: Path,
) -> None:
    proj_dir = new_project(workspace, "demo", "客服", None)
    _make_adapter(proj_dir, "exp-001")
    spec_path = proj_dir / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["model"]["source"] = "modelscope"
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    venv_py = "/root/.ftflow/venv/bin/python"
    agent_calls: list[tuple[str, str, dict[str, Any] | None]] = []
    popen_calls: list[tuple[list[str], dict[str, Any]]] = []
    sync_calls: list[tuple[Path, str, tuple[str, ...]]] = []
    host_key_calls: list[bool] = []
    base_hooks = _make_hooks(
        workspace,
        proc=_FakeProc(pid=54399),
        agent_calls=agent_calls,
        popen_calls=popen_calls,
        sync_calls=sync_calls,
        host_key_calls=host_key_calls,
        remote_port=19560,
    )
    hooks = remote_playground.TunnelHooks(
        popen_fn=base_hooks.popen_fn,
        agent_call_fn=base_hooks.agent_call_fn,
        free_port_fn=base_hooks.free_port_fn,
        sync_fn=base_hooks.sync_fn,
        ensure_host_key_fn=base_hooks.ensure_host_key_fn,
        get_remote_fn=lambda _r, _a: {
            "host": "198.51.100.10",
            "user": "root",
            "port": 22,
            "python": "/opt/system/bin/python3",
            "managed_venv_python": venv_py,
        },
        known_hosts_fn=base_hooks.known_hosts_fn,
        pid_alive_fn=base_hooks.pid_alive_fn,
        kill_pid_fn=base_hooks.kill_pid_fn,
        sleep_fn=base_hooks.sleep_fn,
    )
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias="gpu-a",
        adapter_path="artifacts/adapters/exp-001",
        idle_timeout_s=300,
        local_port=18560,
        remote_port=0,
    )
    remote_playground.start_remote_playground(workspace, "demo", proj_dir, opts, hooks=hooks)
    assert len(agent_calls) == 1
    _method, _path, spec = agent_calls[0]
    assert spec is not None
    assert spec["command"][0] == venv_py
    assert spec["env"] == {
        "PYTHONUNBUFFERED": "1",
        "PATH_PREFIX": "/root/.ftflow/venv/bin",
        "USE_MODELSCOPE_HUB": "1",
    }

    # 省略 model.source 应按 Spec 默认 modelscope 注入 USE_MODELSCOPE_HUB=1
    spec_data["model"].pop("source", None)
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    agent_calls.clear()
    remote_playground.start_remote_playground(workspace, "demo", proj_dir, opts, hooks=hooks)
    assert agent_calls[0][2] is not None
    assert agent_calls[0][2]["env"]["USE_MODELSCOPE_HUB"] == "1"

    # 显式 model.source=hf 不注入 USE_MODELSCOPE_HUB，空白 managed_venv_python 回退 python
    spec_data["model"]["source"] = "hf"
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    hf_hooks = remote_playground.TunnelHooks(
        popen_fn=base_hooks.popen_fn,
        agent_call_fn=base_hooks.agent_call_fn,
        free_port_fn=base_hooks.free_port_fn,
        sync_fn=base_hooks.sync_fn,
        ensure_host_key_fn=base_hooks.ensure_host_key_fn,
        get_remote_fn=lambda _r, _a: {
            "host": "198.51.100.10",
            "user": "root",
            "port": 22,
            "python": "/opt/system/bin/python3",
            "managed_venv_python": "   ",
        },
        known_hosts_fn=base_hooks.known_hosts_fn,
        pid_alive_fn=base_hooks.pid_alive_fn,
        kill_pid_fn=base_hooks.kill_pid_fn,
        sleep_fn=base_hooks.sleep_fn,
    )
    agent_calls.clear()
    remote_playground.start_remote_playground(workspace, "demo", proj_dir, opts, hooks=hf_hooks)
    hf_spec = agent_calls[0][2]
    assert hf_spec is not None
    assert hf_spec["command"][0] == "/opt/system/bin/python3"
    assert hf_spec["env"] == {"PYTHONUNBUFFERED": "1", "PATH_PREFIX": "/opt/system/bin"}


def test_start_remote_playground_selects_engine_specific_venv_python(workspace: Path) -> None:
    proj_dir = new_project(workspace, "demo", "客服", None)
    _make_adapter(proj_dir, "exp-001")
    spec_path = proj_dir / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "unsloth_trl"
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    unsloth_py = "/root/.ftflow/venv-unsloth_trl/bin/python"
    agent_calls: list[tuple[str, str, dict[str, Any] | None]] = []
    base_hooks = _make_hooks(
        workspace,
        proc=_FakeProc(pid=54400),
        agent_calls=agent_calls,
        popen_calls=[],
        sync_calls=[],
        host_key_calls=[],
        remote_port=19561,
    )
    hooks = remote_playground.TunnelHooks(
        popen_fn=base_hooks.popen_fn,
        agent_call_fn=base_hooks.agent_call_fn,
        free_port_fn=base_hooks.free_port_fn,
        sync_fn=base_hooks.sync_fn,
        ensure_host_key_fn=base_hooks.ensure_host_key_fn,
        get_remote_fn=lambda _r, _a: {
            "host": "198.51.100.10",
            "user": "root",
            "port": 22,
            "python": "/opt/system/bin/python3",
            "managed_venv_python": "/root/.ftflow/venv/bin/python",
            "managed_venv_pythons": {"unsloth_trl": unsloth_py},
        },
        known_hosts_fn=base_hooks.known_hosts_fn,
        pid_alive_fn=base_hooks.pid_alive_fn,
        kill_pid_fn=base_hooks.kill_pid_fn,
        sleep_fn=base_hooks.sleep_fn,
    )
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias="gpu-a",
        adapter_path="artifacts/adapters/exp-001",
        idle_timeout_s=300,
        local_port=18561,
        remote_port=0,
    )
    remote_playground.start_remote_playground(workspace, "demo", proj_dir, opts, hooks=hooks)
    spec = agent_calls[0][2]
    assert spec is not None
    assert spec["command"][0] == unsloth_py
    assert spec["env"]["PATH_PREFIX"] == "/root/.ftflow/venv-unsloth_trl/bin"

