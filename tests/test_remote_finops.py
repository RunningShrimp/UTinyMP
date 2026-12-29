"""远端 FinOps 守卫单测：缓存盘探测、环境叠加、并发原子更新、TOCTOU 保护与派发字段。"""

from __future__ import annotations

import http.client
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import ftflow
from ftflow.core import runner
from ftflow.deploy import dispatch
from ftflow.deploy import remote_agent as agent


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _FakeProc:
    def __init__(self, exit_after_polls: int | None = None, code: int = 0) -> None:
        self.exit_after_polls = exit_after_polls
        self.code = code
        self.polls = 0
        self.stopped = False

    def poll(self) -> int | None:
        self.polls += 1
        if self.stopped:
            return -15
        if self.exit_after_polls is not None and self.polls >= self.exit_after_polls:
            return self.code
        return None


def _make_run_context(project_dir: Path) -> runner.RunContext:
    run_dir = project_dir / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    return runner.RunContext(
        run_dir=run_dir,
        exp_id="exp-001",
        kind=dispatch.REMOTE_KIND,
        argv=["python3", "train/train.py"],
        recipe=None,
        adapter_dir="artifacts/adapters/exp-001",
    )


@contextmanager
def _temp_agent_server(state_dir: Path) -> Iterator[tuple[int, str]]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ftflow.__file__).resolve().parents[1])
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "ftflow.deploy.remote_agent",
            "--state", str(state_dir), "--serve", "--port", "0",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    )
    state_file = state_dir / "agent.json"
    token_file = state_dir / "agent.token"
    try:
        deadline = time.time() + 10.0
        while time.time() < deadline and not (state_file.is_file() and token_file.is_file()):
            time.sleep(0.05)
        port = int(json.loads(state_file.read_text(encoding="utf-8"))["port"])
        token = token_file.read_text(encoding="utf-8").strip()
        yield port, token
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_detect_cache_root_priority_and_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """跳过空串/空白、缺失、非目录、软链与不可写目录，按顺序返回首个合法目录。"""
    missing = tmp_path / "missing"
    regular_file = tmp_path / "file"
    regular_file.write_text("x", encoding="utf-8")
    real_first = tmp_path / "autodl-tmp"
    real_first.mkdir()
    real_second = tmp_path / "workspace"
    real_second.mkdir()
    link = tmp_path / "link-cache"
    link.symlink_to(real_first)

    assert agent.detect_cache_root(("", "   ")) is None
    found = agent.detect_cache_root(
        ("", "  ", str(missing), str(regular_file), str(link), str(real_first), str(real_second))
    )
    assert found == real_first

    real_access = os.access
    monkeypatch.setattr(
        agent.os,
        "access",
        lambda path, mode: False if Path(path) == real_first else real_access(path, mode),
    )
    assert agent.detect_cache_root((str(real_first), str(real_second))) == real_second
    monkeypatch.setattr(agent.os, "access", lambda _path, _mode: False)
    assert agent.detect_cache_root((str(missing), str(link), str(real_first))) is None


def test_build_finops_env_defaults_and_overrides(tmp_path: Path) -> None:
    """默认注入 HF_HUB_DISABLE_XET=1 与四项缓存目录，同时保护宿主与显式覆盖值。"""
    cache_root = tmp_path / "data"
    cache_root.mkdir()
    symlink_root = tmp_path / "data-link"
    symlink_root.symlink_to(cache_root)

    overlay = agent.build_finops_env({}, {}, cache_root=cache_root)
    assert overlay["HF_HUB_DISABLE_XET"] == "1"
    for key, subdir in agent.CACHE_SUBDIRS.items():
        assert overlay[key] == str(cache_root / "ftflow-cache" / subdir)

    # spec_env 空串在 base_env 已有非空值时必须弹出，避免抹除宿主缓存路径（含 cache_root=None）。
    base_env = {"HF_HUB_DISABLE_XET": "0", "MODELSCOPE_CACHE": "/host/ms"}
    spec_env = {
        "HF_HOME": "/custom/hf",
        "MODELSCOPE_CACHE": "",
        "PIP_CACHE_DIR": "",
    }
    overlay_merged = agent.build_finops_env(spec_env, base_env, cache_root=cache_root)
    assert "HF_HUB_DISABLE_XET" not in overlay_merged
    assert "MODELSCOPE_CACHE" not in overlay_merged
    final = {**base_env, **overlay_merged}
    assert final["HF_HUB_DISABLE_XET"] == "0"
    assert final["MODELSCOPE_CACHE"] == "/host/ms"
    assert final["HF_HOME"] == "/custom/hf"
    assert final["PIP_CACHE_DIR"] == str(cache_root / "ftflow-cache" / "pip")

    no_cache = agent.build_finops_env({"MODELSCOPE_CACHE": ""}, base_env, cache_root=None)
    assert "MODELSCOPE_CACHE" not in no_cache
    assert agent.build_finops_env({}, {}, cache_root=symlink_root) == {"HF_HUB_DISABLE_XET": "1"}
    assert agent.build_finops_env({"HF_HUB_DISABLE_XET": "0"}, {}) == {"HF_HUB_DISABLE_XET": "0"}


def test_parse_finops_policy_defaults_and_valid_bounds() -> None:
    """校验默认策略与上下界合法输入。"""
    assert agent.parse_finops_policy({}) == {
        "post_job_action": "none",
        "idle_grace_minutes": 15.0,
        "max_runtime_minutes": None,
    }
    assert agent.parse_finops_policy(
        {
            "post_job_action": "shutdown_after_idle",
            "idle_grace_minutes": 0,
            "max_runtime_minutes": agent.MIN_RUNTIME_MINUTES,
        }
    ) == {
        "post_job_action": "shutdown_after_idle",
        "idle_grace_minutes": 0.0,
        "max_runtime_minutes": agent.MIN_RUNTIME_MINUTES,
    }
    assert agent.parse_finops_policy(
        {
            "post_job_action": None,
            "idle_grace_minutes": agent.MAX_IDLE_GRACE_MINUTES,
            "max_runtime_minutes": agent.MAX_RUNTIME_MINUTES,
        }
    ) == {
        "post_job_action": "none",
        "idle_grace_minutes": agent.MAX_IDLE_GRACE_MINUTES,
        "max_runtime_minutes": agent.MAX_RUNTIME_MINUTES,
    }


def test_parse_finops_policy_rejections() -> None:
    """拒绝非法动作、bool、非数值、NaN/inf、超大整数与越界时长。"""
    bad_specs: list[dict[str, Any]] = [
        {"post_job_action": "reboot"},
        {"post_job_action": ""},
        {"post_job_action": True},
        {"idle_grace_minutes": True},
        {"idle_grace_minutes": False},
        {"idle_grace_minutes": "15"},
        {"idle_grace_minutes": math.nan},
        {"idle_grace_minutes": math.inf},
        {"idle_grace_minutes": -0.1},
        {"idle_grace_minutes": agent.MAX_IDLE_GRACE_MINUTES + 1},
        {"max_runtime_minutes": True},
        {"max_runtime_minutes": False},
        {"max_runtime_minutes": "10"},
        {"max_runtime_minutes": math.nan},
        {"max_runtime_minutes": -math.inf},
        {"max_runtime_minutes": 0},
        {"max_runtime_minutes": -5},
        {"max_runtime_minutes": agent.MAX_RUNTIME_MINUTES + 0.1},
        {"max_runtime_minutes": 10**400},
    ]
    for bad in bad_specs:
        with pytest.raises(ValueError):
            agent.parse_finops_policy(bad)


def test_start_job_rejects_invalid_policy_before_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非法 FinOps 策略必须在抢占 GPU 锁、建工作目录与截断日志前 fail-fast。"""
    existing_log = tmp_path / "jobs" / "job-bad-finops.log"
    existing_log.parent.mkdir(parents=True, exist_ok=True)
    existing_log.write_bytes(b"KEEP_LOG")
    workdir = tmp_path / "work-should-not-exist"
    monkeypatch.setattr(
        agent,
        "_acquire_gpu_lock",
        lambda *_a, **_k: pytest.fail("非法 finops 策略不得尝试抢占 GPU 锁"),
    )
    with pytest.raises(ValueError, match="post_job_action"):
        agent.start_job(
            tmp_path,
            {
                "id": "job-bad-finops",
                "command": [sys.executable, "-c", "pass"],
                "workdir": str(workdir),
                "post_job_action": "poweroff_now",
            },
        )
    assert existing_log.read_bytes() == b"KEEP_LOG"
    assert not workdir.exists()


def test_start_job_persists_finops_and_skips_default_watcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """默认策略落盘 finops、注入 HF_HUB_DISABLE_XET=1 且不起 FinOps 监控线程。"""
    started_threads: list[str] = []
    real_thread = threading.Thread

    class _RecordingThread(real_thread):
        def start(self) -> None:
            started_threads.append(self.name)
            super().start()

    monkeypatch.setattr(agent.threading, "Thread", _RecordingThread)
    monkeypatch.setattr(agent, "_PROCS", {})
    payload = agent.start_job(
        tmp_path,
        {
            "id": "job-finops-ok",
            "command": [sys.executable, "-c", "import os; print(os.environ['HF_HUB_DISABLE_XET'])"],
            "workdir": str(tmp_path),
            "exclusive_gpu": False,
        },
    )
    expected = {"post_job_action": "none", "idle_grace_minutes": 15.0, "max_runtime_minutes": None}
    assert payload["finops"] == expected
    assert agent.read_job(tmp_path, "job-finops-ok")["finops"] == expected
    assert "finops-job-finops-ok" not in started_threads

    deadline = time.time() + 5.0
    while time.time() < deadline:
        if agent.job_status(tmp_path, "job-finops-ok").get("status") == "succeeded":
            break
        time.sleep(0.05)
    assert agent.job_status(tmp_path, "job-finops-ok")["status"] == "succeeded"
    assert agent.read_log(tmp_path, "job-finops-ok").strip() == "1"


def test_http_rejects_invalid_finops_policy_with_400(tmp_path: Path) -> None:
    """POST /jobs 遇到非法 FinOps 策略返回 HTTP 400。"""
    with _temp_agent_server(tmp_path) as (port, token):
        body = json.dumps(
            {
                "id": "job-http-bad-finops",
                "command": [sys.executable, "-c", "pass"],
                "workdir": str(tmp_path),
                "max_runtime_minutes": -1,
            }
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST",
                "/jobs",
                body=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
        finally:
            conn.close()
        assert resp.status == 400
        assert "max_runtime_minutes" in json.loads(raw)["error"]


def test_watch_finops_max_runtime_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """运行超时触发 stop_job 并记 max_runtime_exceeded 与 finops_events 历史。"""
    agent._write_job(tmp_path, "job-timeout", {"id": "job-timeout", "status": "running"})
    proc = _FakeProc()
    clock = _FakeClock()
    stopped: list[tuple[Path, str]] = []
    shutdown_calls: list[bool] = []

    def fake_stop(sdir: Path, jid: str) -> dict[str, Any]:
        stopped.append((sdir, jid))
        proc.stopped = True
        return {"id": jid, "status": "failed"}

    monkeypatch.setattr(agent, "stop_job", fake_stop)
    deps = agent._FinopsDeps(
        shutdown_fn=lambda: shutdown_calls.append(True) or True,
        sleep_fn=clock.sleep,
        clock_fn=clock.clock,
        poll_interval_s=30.0,
    )
    policy = {"post_job_action": "none", "idle_grace_minutes": 1.0, "max_runtime_minutes": 1.0}
    agent._watch_finops(tmp_path, "job-timeout", proc, policy, deps=deps)
    assert stopped == [(tmp_path, "job-timeout")]
    assert shutdown_calls == []
    saved = agent.read_job(tmp_path, "job-timeout")
    assert saved["finops_event"] == "max_runtime_exceeded"
    assert saved["elapsed_s"] == 60.0
    assert saved["finops_event_at"]
    assert [row["event"] for row in saved["finops_events"]] == ["max_runtime_exceeded"]


def test_watch_finops_timeout_then_idle_shutdown_preserves_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超时止损后若配置 shutdown_after_idle，继续进入 Phase 2 且保留完整事件历史。"""
    agent._write_job(tmp_path, "job-timeout-sd", {"id": "job-timeout-sd", "status": "running"})
    proc = _FakeProc()
    clock = _FakeClock()
    shutdown_calls: list[bool] = []

    def fake_stop(_sdir: Path, jid: str) -> dict[str, Any]:
        proc.stopped = True
        return {"id": jid, "status": "failed"}

    monkeypatch.setattr(agent, "stop_job", fake_stop)
    monkeypatch.setattr(agent, "_running_jobs_count", lambda _sdir: 0)
    deps = agent._FinopsDeps(
        shutdown_fn=lambda: shutdown_calls.append(True) or True,
        sleep_fn=clock.sleep,
        clock_fn=clock.clock,
        poll_interval_s=45.0,
    )
    policy = {
        "post_job_action": "shutdown_after_idle",
        "idle_grace_minutes": 2.0,
        "max_runtime_minutes": 1.0,
    }
    agent._watch_finops(tmp_path, "job-timeout-sd", proc, policy, deps=deps)
    assert clock.sleeps == [45.0, 15.0, 120.0]
    assert shutdown_calls == [True]
    saved = agent.read_job(tmp_path, "job-timeout-sd")
    assert saved["finops_event"] == "idle_shutdown_triggered"
    assert saved["elapsed_s"] == 60.0
    assert saved["shutdown_ok"] is True
    assert [row["event"] for row in saved["finops_events"]] == [
        "max_runtime_exceeded",
        "idle_shutdown_triggered",
    ]


def test_watch_finops_shutdown_after_idle_and_zero_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """空闲宽限后无任务则调用 shutdown_fn；idle_grace_minutes=0 跳过宽限 sleep。"""
    agent._write_job(tmp_path, "job-idle", {"id": "job-idle", "status": "succeeded"})
    clock = _FakeClock()
    calls: list[int] = []
    monkeypatch.setattr(agent, "_running_jobs_count", lambda _sdir: 0)
    deps = agent._FinopsDeps(
        shutdown_fn=lambda: calls.append(1) or True,
        sleep_fn=clock.sleep,
        clock_fn=clock.clock,
        poll_interval_s=0.1,
    )
    policy = {
        "post_job_action": "shutdown_after_idle",
        "idle_grace_minutes": 0.5,
        "max_runtime_minutes": None,
    }
    agent._watch_finops(tmp_path, "job-idle", _FakeProc(exit_after_polls=2), policy, deps=deps)
    assert calls == [1] and clock.sleeps == [0.1, 30.0]
    assert agent.read_job(tmp_path, "job-idle")["finops_event"] == "idle_shutdown_triggered"

    clock.sleeps.clear()
    policy_zero = {**policy, "idle_grace_minutes": 0.0}
    agent._watch_finops(tmp_path, "job-idle", _FakeProc(exit_after_polls=1), policy_zero, deps=deps)
    assert calls == [1, 1] and clock.sleeps == []


def test_watch_finops_aborts_when_busy_persisted_or_inflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1：宽限后若 _PROCS、持久化 running 任务或 _JOB_LOCK_FDS 有在途任务均中止关机。"""
    clock = _FakeClock()
    calls: list[int] = []
    deps = agent._FinopsDeps(
        shutdown_fn=lambda: calls.append(1) or True,
        sleep_fn=clock.sleep,
        clock_fn=clock.clock,
        poll_interval_s=0.1,
    )
    policy = {
        "post_job_action": "shutdown_after_idle",
        "idle_grace_minutes": 0.5,
        "max_runtime_minutes": None,
    }
    # (a) _PROCS 中有存活任务
    monkeypatch.setattr(agent, "_PROCS", {"job-proc": _FakeProc()})
    monkeypatch.setattr(agent, "_JOB_LOCK_FDS", {})
    agent._write_job(tmp_path, "j1", {"id": "j1", "status": "succeeded"})
    agent._watch_finops(tmp_path, "j1", _FakeProc(exit_after_polls=1), policy, deps=deps)
    assert calls == []
    assert agent.read_job(tmp_path, "j1")["finops_event"] == "idle_shutdown_aborted_busy"

    # (b) 脱离 _PROCS 的持久化 running 任务（pid 存活）
    monkeypatch.setattr(agent, "_PROCS", {})
    agent._write_job(
        tmp_path, "job-persisted", {"id": "job-persisted", "status": "running", "pid": os.getpid()}
    )
    agent._write_job(tmp_path, "j2", {"id": "j2", "status": "succeeded"})
    agent._watch_finops(tmp_path, "j2", _FakeProc(exit_after_polls=1), policy, deps=deps)
    assert calls == [] and agent.read_job(tmp_path, "j2")["running_jobs"] == 1

    # (c) 尚未完成 _spawn_job_process / owner 登记的在途 _JOB_LOCK_FDS 任务
    agent._write_job(
        tmp_path,
        "job-persisted",
        {"id": "job-persisted", "status": "succeeded", "pid": os.getpid()},
    )
    monkeypatch.setattr(agent, "_JOB_LOCK_FDS", {"job-inflight": 99})
    agent._write_job(tmp_path, "j3", {"id": "j3", "status": "succeeded"})
    agent._watch_finops(tmp_path, "j3", _FakeProc(exit_after_polls=1), policy, deps=deps)
    assert calls == []
    assert agent.read_job(tmp_path, "j3")["finops_event"] == "idle_shutdown_aborted_busy"


def test_spawn_registers_proc_before_lock_release_and_cleans_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_spawn_with_gpu_lock 在释放 _JOB_LOCK_FDS 前登记 _PROCS；登记 owner 失败时清理 _PROCS。"""
    monkeypatch.setattr(agent, "_PROCS", {})
    monkeypatch.setattr(agent, "_JOB_LOCK_FDS", {})
    observed: list[tuple[bool, bool]] = []

    def check_owner(_sdir: Path, jid: str, _pid: int) -> None:
        observed.append((jid in agent._PROCS, jid in agent._JOB_LOCK_FDS))

    monkeypatch.setattr(agent, "_write_gpu_owner_atomic", check_owner)
    spec = {"id": "job-toctou", "command": [sys.executable, "-c", "pass"], "workdir": str(tmp_path)}
    proc = agent._spawn_with_gpu_lock(tmp_path, "job-toctou", spec, exclusive_gpu=True)
    proc.wait(timeout=5)
    assert observed == [(True, True)]
    assert "job-toctou" in agent._PROCS and "job-toctou" not in agent._JOB_LOCK_FDS

    def fail_owner(_sdir: Path, _jid: str, _pid: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(agent, "_write_gpu_owner_atomic", fail_owner)
    spec_err = {
        "id": "job-err",
        "command": [sys.executable, "-c", "import time; time.sleep(30)"],
        "workdir": str(tmp_path),
    }
    with pytest.raises(OSError, match="disk full"):
        agent._spawn_with_gpu_lock(tmp_path, "job-err", spec_err, exclusive_gpu=True)
    assert "job-err" not in agent._PROCS and "job-err" not in agent._JOB_LOCK_FDS


def test_job_status_and_stop_preserve_concurrent_finops_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """job_status 与 stop_job 均通过 _update_job_fields 合并字段，不覆盖并发 FinOps 留痕。"""
    agent._write_job(tmp_path, "j-race", {"id": "j-race", "status": "running", "pid": 0})
    real_read = agent.read_job
    injected = False

    def interleave_read(sdir: Path, jid: str) -> dict[str, Any]:
        nonlocal injected
        snap = real_read(sdir, jid)
        if not injected:
            injected = True
            agent._record_finops_event(sdir, jid, "max_runtime_exceeded", elapsed_s=60.0)
        return snap

    monkeypatch.setattr(agent, "_PROCS", {"j-race": SimpleNamespace(poll=lambda: 0)})
    monkeypatch.setattr(agent, "read_job", interleave_read)
    res = agent.job_status(tmp_path, "j-race")
    assert res["status"] == "succeeded" and res["exit_code"] == 0
    assert res["finops_event"] == "max_runtime_exceeded"
    assert res["elapsed_s"] == 60.0
    assert [row["event"] for row in res["finops_events"]] == ["max_runtime_exceeded"]

    # stop_job（重启后无 _PROCS 分支）同样保留 FinOps 字段与既有 finished_at。
    monkeypatch.setattr(agent, "read_job", real_read)
    monkeypatch.setattr(agent, "_PROCS", {})
    agent._write_job(
        tmp_path,
        "j-stop",
        {"id": "j-stop", "status": "running", "pid": 12345, "command": ["sleep", "60"]},
    )
    agent._record_finops_event(tmp_path, "j-stop", "idle_shutdown_aborted_busy", running_jobs=2)
    monkeypatch.setattr(agent, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(agent, "_signal_group", lambda _pid, _sig: None)
    monkeypatch.setattr(agent, "_wait_pid_exit", lambda _pid, _t: (True, -15))
    stopped = agent.stop_job(tmp_path, "j-stop")
    assert stopped["status"] == "failed" and stopped["exit_code"] == -15
    assert stopped["finops_event"] == "idle_shutdown_aborted_busy"
    assert stopped["running_jobs"] == 2
    saved = agent.read_job(tmp_path, "j-stop")
    assert saved["finops_event"] == "idle_shutdown_aborted_busy"
    assert [row["event"] for row in saved["finops_events"]] == ["idle_shutdown_aborted_busy"]


def test_default_shutdown_lookup_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """_default_shutdown 优先 /usr/bin/shutdown，缺失/非零/超时/OSError 均安全返回 False。"""
    seen: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(
        agent.subprocess,
        "run",
        lambda argv, **kw: seen.append((argv, kw)) or SimpleNamespace(returncode=0),
    )
    real_is_file = Path.is_file
    monkeypatch.setattr(
        Path, "is_file", lambda p: False if str(p) == "/usr/bin/shutdown" else real_is_file(p)
    )
    monkeypatch.setattr(agent.shutil, "which", lambda _name: "/sbin/shutdown")
    assert agent._default_shutdown() is True
    assert seen[0][0] == ["/sbin/shutdown", "-h", "now"]
    assert seen[0][1]["shell"] is False and seen[0][1]["check"] is False

    monkeypatch.setattr(agent.shutil, "which", lambda _name: None)
    assert agent._default_shutdown() is False

    monkeypatch.setattr(agent.shutil, "which", lambda _name: "/sbin/shutdown")
    monkeypatch.setattr(agent.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=1))
    assert agent._default_shutdown() is False

    def raise_timeout(*_a: Any, **_k: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["shutdown"], timeout=1)

    monkeypatch.setattr(agent.subprocess, "run", raise_timeout)
    assert agent._default_shutdown() is False

    def raise_oserror(*_a: Any, **_k: Any) -> Any:
        raise OSError("permission denied")

    monkeypatch.setattr(agent.subprocess, "run", raise_oserror)
    assert agent._default_shutdown() is False


def test_dispatch_build_job_spec_finops_and_disable_xet(tmp_path: Path) -> None:
    """disable_xet=None 时省略 HF_HUB_DISABLE_XET，显式 True/False 才写入；保留 5 参兼容。"""
    run = _make_run_context(tmp_path)
    target = {
        "host": "10.0.0.5", "user": "rs", "port": 22, "key": None,
        "agent_port": 41000, "python": "/opt/venv/bin/python",
    }
    compat = dispatch._job_spec("job-compat", run.argv, run, "experiments/exp-001", target)
    assert "HF_HUB_DISABLE_XET" not in compat["env"]
    assert compat["env"]["PATH_PREFIX"] == "/opt/venv/bin"
    assert "post_job_action" not in compat and "max_runtime_minutes" not in compat

    enabled = dispatch._build_job_spec(
        dispatch._JobSpecInput(
            "j-on", run.argv, run, "experiments/exp-001", "/opt/venv/bin",
            post_job_action="shutdown_after_idle", idle_grace_minutes=10.0,
            max_runtime_minutes=90.0, disable_xet=True,
        )
    )
    assert enabled["env"]["HF_HUB_DISABLE_XET"] == "1"
    assert enabled["post_job_action"] == "shutdown_after_idle"
    assert enabled["idle_grace_minutes"] == 10.0
    assert enabled["max_runtime_minutes"] == 90.0

    disabled = dispatch._build_job_spec(
        dispatch._JobSpecInput("j-off", run.argv, run, "experiments/exp-001", "", disable_xet=False)
    )
    assert disabled["env"]["HF_HUB_DISABLE_XET"] == "0"
