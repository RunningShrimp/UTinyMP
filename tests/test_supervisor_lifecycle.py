"""后台托管的生命周期：心跳、有限重启、进程组存活与孤儿训练。"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from ftflow.core import jobs
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project
from ftflow.supervisor import service


def prepare(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    return root, project


def set_restart_policy(project: Path, maximum: int, backoff: list[int]) -> None:
    """在工程 Spec 里写重启策略（runtime 段是唯一的声明处）。"""
    path = project / "project.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "host", "restart": {"max": maximum, "backoff_s": backoff}}
    path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")


def wait_for(predicate, timeout: float = 20.0) -> bool:  # type: ignore[no-untyped-def]
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def wait_finished(root: Path, job_id: str, timeout: float = 20.0) -> jobs.Job:
    wait_for(lambda: jobs.get_job(root, job_id).status != "running", timeout)
    return jobs.get_job(root, job_id)


def test_heartbeat_is_written_while_job_runs(tmp_path: Path) -> None:
    """后台任务运行期间心跳每几秒刷新一次（NFR-13）。"""
    root, project = prepare(tmp_path)
    (project / "build_data.py").write_text(
        "import time\ntime.sleep(3)\nprint('slow build done')\n", encoding="utf-8"
    )
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")

    assert wait_for(lambda: service.heartbeat_path(root, job.id).is_file())
    beat = service.read_heartbeat(root, job.id)
    assert beat is not None
    assert beat["job_id"] == job.id
    assert beat["pgid"] > 0
    assert beat["phase"] in {"starting", "running"}
    assert service.list_heartbeats(root)

    finished = wait_finished(root, job.id)
    assert finished.status == "succeeded"
    assert not service.heartbeat_path(root, job.id).exists()


def test_restart_policy_retries_with_backoff(tmp_path: Path) -> None:
    """非零退出按 runtime.restart 上限重启，退避后仍失败才终态（NFR-14）。"""
    root, project = prepare(tmp_path)
    set_restart_policy(project, maximum=1, backoff=[0])
    counter = project / "runs.txt"
    (project / "build_data.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(counter)!r}).open('a').write('run\\n')\n"
        "raise SystemExit(3)\n",
        encoding="utf-8",
    )
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")

    finished = wait_finished(root, job.id)
    assert finished.status == "failed"
    assert counter.read_text(encoding="utf-8").count("run") == 2  # 首次 + 1 次重启

    events = jobs.list_events(root, job.id)
    restarts = [event for event in events if event["actor"] == jobs.ACTOR_SUPERVISOR]
    assert any("重启" in (event["reason"] or "") for event in restarts)
    assert any(event["detail"].get("backoff_s") == 0 for event in restarts if event["detail"])


def test_orphan_training_keeps_job_running(tmp_path: Path) -> None:
    """worker 没了但训练进程组还活着：任务保持 running，不标失败也不杀进程（AGENTS R1）。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.llamafactory", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)

    orphan = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        service.write_pid_file(root, job_id, pid=999999, pgid=orphan.pid)
        reaped = service.reap(root)
        assert reaped == []
        assert jobs.get_job(root, job_id).status == "running"
        events = jobs.list_events(root, job_id)
        assert any("进程组" in (event["reason"] or "") for event in events)
    finally:
        orphan.terminate()
        orphan.wait(timeout=10)

    assert wait_for(lambda: not service.group_alive(orphan.pid))
    reaped = service.reap(root)
    assert [job.id for job in reaped] == [job_id]
    assert jobs.get_job(root, job_id).status == "failed"


def test_stop_job_terminates_group_and_records_cancellation(tmp_path: Path) -> None:
    """人工停止：SIGTERM 进程组，进程退出，任务记 cancelled 并留审计（US-MGR-002）。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.llamafactory", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    service.write_pid_file(root, job_id, pid=child.pid, pgid=child.pid)
    result = service.stop_job(root, job_id, grace_s=10)

    assert result["status"] == "cancelled"
    assert result["pgid"] == child.pid
    child.wait(timeout=10)
    assert not service.group_alive(child.pid)
    assert jobs.get_job(root, job_id).status == "cancelled"
    events = jobs.list_events(root, job_id)
    assert any(event["actor"] == "human" and "停止" in (event["reason"] or "") for event in events)


def test_stop_refuses_job_that_is_not_running(tmp_path: Path) -> None:
    """不在跑的任务不假装停：报状态错，退出码 2。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "data.build", "x", "state/logs/x.log")
    with pytest.raises(FtwError) as exc:
        service.stop_job(root, job_id)
    assert exc.value.code == 2


def test_pid_file_roundtrip_and_corruption(tmp_path: Path) -> None:
    """pid 文件原子写；半截文件读不出来时不动任务（避免误判活着的任务失败）。"""
    root, _ = prepare(tmp_path)
    service.write_pid_file(root, "job-x", pid=123, pgid=123)
    info = service.read_pid_file(root, "job-x")
    assert info is not None
    assert info.pid == 123
    assert info.pgid == 123
    payload = json.loads(service.pid_path(root, "job-x").read_text(encoding="utf-8"))
    assert payload["job_id"] == "job-x"

    service.pid_path(root, "job-y").write_text("{半截", encoding="utf-8")
    assert service.read_pid_file(root, "job-y") is None


def test_group_members_lists_same_group(tmp_path: Path) -> None:
    """进程组探针能列出同组进程：重启前的安全检查靠它（AGENTS R1）。"""
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(5)"], start_new_session=True
    )
    try:
        members = service.group_members(child.pid)
        assert child.pid in members
    finally:
        child.terminate()
        child.wait(timeout=10)
