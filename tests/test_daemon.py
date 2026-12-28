"""常驻 supervisor：起停、状态与接管（PRD US-MGR-002）。

要点：
- `daemon status` 给 PID、托管任务数、各任务容器 ID 与心跳年龄；
- supervisor 被误杀后重新 start：已在跑的任务被接管，**不重启**（AGENTS R1）；
- `daemon stop` 只停 supervisor，在跑的任务照旧（它们是独立会话）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ftflow.cli.main import main
from ftflow.core import jobs, runner
from ftflow.core.workspace import init_workspace, new_project
from ftflow.supervisor import daemon, service

EXIT_OK = 0
EXIT_CONFIG = 2


def prepare(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    new_project(root, "demo", "客服售后", None)
    return root


def wait_for(predicate, timeout: float = 10.0) -> bool:  # type: ignore[no-untyped-def]
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def running_job(root: Path, job_id: str, child: subprocess.Popen[bytes]) -> None:
    """造一个「还在跑」的任务：任务记录 + pid 文件 + 心跳。"""
    jobs.create_job(root, job_id, "demo", "data.build", "x", f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)
    service.write_pid_file(root, job_id, pid=child.pid, pgid=child.pid)
    beat = service.heartbeat_path(root, job_id)
    beat.parent.mkdir(parents=True, exist_ok=True)
    beat.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "pid": child.pid,
                "pgid": child.pid,
                "phase": "running",
                "at": runner.timestamp(),
            }
        ),
        encoding="utf-8",
    )


def test_daemon_start_status_stop(tmp_path: Path) -> None:
    """起得来、看得见、停得掉：状态给出 PID 与托管任务数。"""
    root = prepare(tmp_path)

    started = daemon.start(root)
    assert started["status"] == "started"
    assert started["pid"] > 0
    assert started["managed_count"] == 0

    payload = daemon.status(root)
    assert payload["running"] is True
    assert payload["pid"] == started["pid"]
    assert payload["managed_count"] == 0

    stopped = daemon.stop(root)
    assert stopped["status"] == "stopped"
    assert wait_for(lambda: not service.alive(started["pid"]))
    assert daemon.status(root)["running"] is False


def test_daemon_start_is_idempotent(tmp_path: Path) -> None:
    """已经在跑时再 start：报「已在跑」，不拉第二个 supervisor。"""
    root = prepare(tmp_path)
    first = daemon.start(root)
    try:
        again = daemon.start(root)
        assert again["status"] == "already_running"
        assert again["pid"] == first["pid"]
    finally:
        daemon.stop(root)


def test_reap_child_collects_exited_child_without_zombie() -> None:
    """stop 收尾必须真收尸：WNOHANG 扑空要轮询，不留僵尸让 alive() 永远报活。"""
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(0)"])
    daemon._reap_child(child.pid)  # 内部轮询到 waitpid 收走为止
    with pytest.raises(ProcessLookupError):
        os.kill(child.pid, 0)  # 不是僵尸：pid 已彻底消失


def test_daemon_adopts_running_job_without_restart(tmp_path: Path) -> None:
    """supervisor 被误杀后重新接管：在跑的任务不重启，只重新挂心跳。"""
    root = prepare(tmp_path)
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        job_id = jobs.next_id()
        running_job(root, job_id, child)

        started = daemon.start(root)
        try:
            assert started["managed_count"] == 1
            row = started["managed"][0]
            assert row["job_id"] == job_id
            assert row["pid"] == child.pid

            payload = daemon.status(root)
            row = payload["managed"][0]
            assert row["heartbeat_age_s"] is not None
            assert row["container"] is None  # 非容器任务没有容器名
            # 接管没有重启任务：原进程还在，pid 没变。
            assert child.poll() is None
            assert jobs.get_job(root, job_id).status == "running"
        finally:
            daemon.stop(root)
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_daemon_stop_leaves_running_job_alive(tmp_path: Path) -> None:
    """停 supervisor 不动在跑的任务：它们是独立会话（AGENTS R1）。"""
    root = prepare(tmp_path)
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        job_id = jobs.next_id()
        running_job(root, job_id, child)
        daemon.start(root)
        daemon.stop(root)

        assert child.poll() is None
        assert jobs.get_job(root, job_id).status == "running"
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_daemon_cli_start_status_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI 三个动作都通；--json 给出结构化字段。"""
    root = prepare(tmp_path)
    monkeypatch.chdir(root)

    assert main(["daemon", "start"]) == EXIT_OK
    assert main(["daemon", "status"]) == EXIT_OK
    assert main(["daemon", "stop"]) == EXIT_OK
    assert main(["daemon", "status", "--json"]) == EXIT_OK


def test_daemon_stop_without_daemon_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """没有 supervisor 时 stop 退 2：别假装停过。"""
    root = prepare(tmp_path)
    monkeypatch.chdir(root)

    assert main(["daemon", "stop"]) == EXIT_CONFIG


def test_container_run_gets_deterministic_name() -> None:
    """容器命令带确定性容器名：daemon status 靠它对容器 ID。"""
    argv = ["podman", "run", "--rm", "ftflow-runtime:0.1", "python", "build_data.py"]
    named = service.name_container(argv, "exp-001")
    assert named[2:4] == ["--name", "ftflow-exp-001"]
    assert runner.container_name("exp-001") == "ftflow-exp-001"
    # 非容器命令不动。
    assert service.name_container(["python", "build_data.py"], "exp-001") == [
        "python",
        "build_data.py",
    ]


def test_docker_run_gets_deterministic_name() -> None:
    """docker run 同样插入确定性容器名，已有 --name 时不重复插入。"""
    argv = ["/usr/bin/docker", "run", "--rm", "ftflow-runtime:0.1", "python", "build_data.py"]
    named = service.name_container(argv, "exp-002")
    assert named[2:4] == ["--name", "ftflow-exp-002"]
    already = ["/usr/bin/docker", "run", "--name", "existing", "--rm", "ftflow-runtime:0.1"]
    assert service.name_container(already, "exp-002") == already


def test_daemon_main_invokes_sync_remote_jobs_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """daemon.main 在 reap 与 monitor.poll 间调用 sync_remote_jobs，异常不拖垮主循环。"""
    from ftflow.core import pipelines
    from ftflow.deploy import dispatch
    from ftflow.supervisor import monitor

    root = prepare(tmp_path)
    calls: list[tuple[str, object]] = []

    monkeypatch.setattr(daemon.signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(daemon, "_STOP", False)
    monkeypatch.setattr(daemon, "refresh", lambda r: None)
    monkeypatch.setattr(service, "reap", lambda r: calls.append(("reap", None)))

    def _fake_sync(r: Path, *, on_terminal: object = None) -> dict[str, int]:
        calls.append(("sync", on_terminal))
        raise RuntimeError("remote boom")

    monkeypatch.setattr(dispatch, "sync_remote_jobs", _fake_sync)
    monkeypatch.setattr(monitor, "poll", lambda r: calls.append(("poll", None)))
    monkeypatch.setattr(
        pipelines,
        "advance_pipelines",
        lambda *a, **k: calls.append(("advance", None)),
    )

    def _stop_after_one(seconds: float) -> None:
        daemon._STOP = True

    monkeypatch.setattr(daemon, "_wait_or_stop", _stop_after_one)

    code = daemon.main([str(root)])
    assert code == 0
    assert calls == [
        ("reap", None),
        ("sync", service.notify_job_terminal),
        ("poll", None),
        ("advance", None),
    ]
    assert "remote boom" in capsys.readouterr().err
