"""后台托管：detached 执行能收尾，失联任务能被回收。"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ftflow.core import jobs, runner
from ftflow.core.workspace import init_workspace, new_project
from ftflow.supervisor.service import pid_path, reap, start_detached


def prepare(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    raw = project / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"question": f"订单 {1000 + index} 到哪了？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(20)
    ]
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    return root, project


def wait_finished(root: Path, job_id: str, timeout: float = 15.0) -> jobs.Job:
    deadline = time.time() + timeout
    job = jobs.get_job(root, job_id)
    while job.status == "running" and time.time() < deadline:
        time.sleep(0.1)
        job = jobs.get_job(root, job_id)
    return job


def test_detached_job_finishes(tmp_path: Path) -> None:
    root, project = prepare(tmp_path)
    kind, command, _ = runner.describe_build(project, False)
    job = start_detached(root, "demo", kind, command)
    assert job.status in {"running", "succeeded"}
    job = wait_finished(root, job.id)
    assert job.status == "succeeded"
    assert job.exit_code == 0
    assert "数据构建完成" in (root / job.log_path).read_text(encoding="utf-8")
    assert not pid_path(root, job.id).exists()


def test_reap_marks_lost_job_failed(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "data.build", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)
    pid_file = pid_path(root, job_id)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text("999999", encoding="utf-8")

    reaped = reap(root)
    assert [job.id for job in reaped] == [job_id]
    assert jobs.get_job(root, job_id).status == "failed"
    assert reap(root) == []
