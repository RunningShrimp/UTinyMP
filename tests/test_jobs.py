"""JobStore 状态机与一次同步执行：状态、日志、退出码。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ftflow.core import jobs, runner
from ftflow.core.errors import FtwError
from ftflow.core.runner import run_build
from ftflow.core.workspace import init_workspace, new_project


def make_job(root: Path) -> str:
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "data.build", "python build_data.py", "state/logs/x.log")
    return job_id


def test_happy_path(tmp_path: Path) -> None:
    job_id = make_job(tmp_path)
    assert jobs.get_job(tmp_path, job_id).status == "queued"
    jobs.mark_running(tmp_path, job_id)
    jobs.mark_finished(tmp_path, job_id, 0)
    job = jobs.get_job(tmp_path, job_id)
    assert job.status == "succeeded"
    assert job.exit_code == 0
    assert job.started_at and job.finished_at


def test_failure_then_manual_retry(tmp_path: Path) -> None:
    job_id = make_job(tmp_path)
    jobs.mark_running(tmp_path, job_id)
    jobs.mark_finished(tmp_path, job_id, 5)
    assert jobs.get_job(tmp_path, job_id).status == "failed"
    jobs.retry(tmp_path, job_id)
    assert jobs.get_job(tmp_path, job_id).status == "queued"


def test_illegal_transitions_rejected(tmp_path: Path) -> None:
    job_id = make_job(tmp_path)
    with pytest.raises(FtwError):
        jobs.mark_finished(tmp_path, job_id, 0)  # queued 不能直接 finished
    jobs.mark_running(tmp_path, job_id)
    with pytest.raises(FtwError):
        jobs.retry(tmp_path, job_id)  # 只有 failed 能 retry


def write_rows(project: Path, count: int) -> None:
    target = project / "datasets" / "source" / "raw.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"question": f"订单 {1000 + index} 什么时候到？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(count)
    ]
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def test_run_build_records_log(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    write_rows(project, 20)
    job = run_build(root, project, "demo")
    assert job.status == "succeeded"
    log = (root / job.log_path).read_text(encoding="utf-8")
    assert "数据构建完成" in log
    assert jobs.list_jobs(root)[0].id == job.id


def test_run_build_reports_child_exit_code(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    write_rows(project, 10)
    (project / "datasets" / "source" / "raw.jsonl").write_text("{not json}\n", encoding="utf-8")
    job = run_build(root, project, "demo")
    assert job.status == "failed"
    assert job.exit_code == 3


def test_resume_job_retries_in_place(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    raw = project / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("{bad json}\n", encoding="utf-8")

    first = run_build(root, project, "demo")
    assert first.status == "failed"
    assert first.exit_code == 3

    write_rows(project, 20)
    second = runner.resume_job(root, project, first.id)
    assert second.id == first.id
    assert second.status == "succeeded"
    assert "[retry]" in (root / second.log_path).read_text(encoding="utf-8")
