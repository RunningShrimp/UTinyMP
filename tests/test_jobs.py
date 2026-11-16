"""JobStore 状态机：并发守卫、审计轨迹、失败证据与老库迁移。"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ftflow.core import jobs, runner
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.runner import run_build
from ftflow.core.workspace import init_workspace, new_project

LEGACY_SCHEMA = """
CREATE TABLE jobs (
    id          TEXT PRIMARY KEY,
    project     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL,
    command     TEXT NOT NULL,
    log_path    TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT,
    exit_code   INTEGER
)
"""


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


def test_concurrent_mark_running_has_single_winner(tmp_path: Path) -> None:
    """并发抢同一个任务时只能有一个执行者改到状态（否则一次重试起两个训练）。"""
    job_id = make_job(tmp_path)
    results: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(4)

    def attempt() -> None:
        barrier.wait()
        try:
            jobs.mark_running(tmp_path, job_id)
            outcome = "ok"
        except FtwError:
            outcome = "rejected"
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=attempt) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert results.count("ok") == 1
    assert results.count("rejected") == 3
    assert jobs.get_job(tmp_path, job_id).status == "running"


def test_concurrent_retry_runs_once(tmp_path: Path) -> None:
    """并发重试只能有一次成功回到 queued。"""
    job_id = make_job(tmp_path)
    jobs.mark_running(tmp_path, job_id)
    jobs.mark_finished(tmp_path, job_id, 7)
    results: list[str] = []
    barrier = threading.Barrier(3)

    def attempt() -> None:
        barrier.wait()
        try:
            jobs.retry(tmp_path, job_id)
            outcome = "ok"
        except FtwError:
            outcome = "rejected"
        results.append(outcome)

    threads = [threading.Thread(target=attempt) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert results.count("ok") == 1
    assert jobs.get_job(tmp_path, job_id).attempts == 1


def test_every_transition_is_audited(tmp_path: Path) -> None:
    job_id = make_job(tmp_path)
    jobs.mark_running(tmp_path, job_id)
    jobs.mark_finished(tmp_path, job_id, 5)
    events = jobs.list_events(tmp_path, job_id)
    assert [(event["from_status"], event["to_status"]) for event in events] == [
        ("none", "queued"),
        ("queued", "running"),
        ("running", "failed"),
    ]
    assert [event["actor"] for event in events] == ["system", "system", "system"]


def test_retry_keeps_audit_and_failure_evidence(tmp_path: Path) -> None:
    """重试要留审计行，且不能擦掉上一轮的失败证据（AGENTS §3.4 #2）。"""
    job_id = make_job(tmp_path)
    jobs.mark_running(tmp_path, job_id)
    jobs.mark_finished(tmp_path, job_id, 5)
    failed = jobs.get_job(tmp_path, job_id)
    assert failed.exit_code == 5 and failed.finished_at

    jobs.retry(tmp_path, job_id, reason="人工重试：换个解释器")
    event = jobs.list_events(tmp_path, job_id)[-1]
    assert event["from_status"] == "failed"
    assert event["to_status"] == "queued"
    assert event["actor"] == "human"
    assert event["reason"] == "人工重试：换个解释器"
    assert event["detail"]["previous"]["exit_code"] == 5

    job = jobs.get_job(tmp_path, job_id)
    assert job.status == "queued"
    assert job.exit_code == 5  # 证据没被清空
    assert job.attempts == 1


def test_legacy_database_is_migrated(tmp_path: Path) -> None:
    """老库没有新列时原地补列，历史任务仍可读。"""
    db = tmp_path / "state" / "jobs.db"
    db.parent.mkdir(parents=True)
    connection = sqlite3.connect(db)
    connection.executescript(LEGACY_SCHEMA)
    connection.execute(
        "INSERT INTO jobs (id, project, kind, status, command, log_path, created_at)"
        " VALUES ('job-old', 'demo', 'data.build', 'queued', 'x', 'state/logs/x.log', '2026-01-01')"
    )
    connection.commit()
    connection.close()

    job = jobs.get_job(tmp_path, "job-old")
    assert job.status == "queued"
    assert job.attempts == 0
    assert job.argv is None
    assert job.port is None
    assert job.run_dir is None

    jobs.mark_running(tmp_path, "job-old")
    assert jobs.get_job(tmp_path, "job-old").status == "running"
    assert jobs.list_events(tmp_path, "job-old")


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


def test_lost_is_recoverable_to_a_terminal_state(tmp_path: Path) -> None:
    """lost 是「联系不上远端」：重连后拿到真实退出码还能落终态。"""
    job_id = make_job(tmp_path)
    jobs.mark_running(tmp_path, job_id)
    job = jobs.mark_lost(tmp_path, job_id, "远端失联 60s 无心跳")
    assert job.status == "lost"
    assert job.exit_code is None

    jobs.mark_finished(tmp_path, job_id, 0)
    assert jobs.get_job(tmp_path, job_id).status == "succeeded"


def test_lost_keeps_blocking_the_same_project(tmp_path: Path) -> None:
    """远端任务可能还在跑：同工程不该再起一个（不重复启动）。"""
    job_id = make_job(tmp_path)
    jobs.mark_running(tmp_path, job_id)
    jobs.mark_lost(tmp_path, job_id, "远端失联")
    assert jobs.running_job(tmp_path, "demo") is not None

    jobs.cancel(tmp_path, job_id, "人工放弃")
    assert jobs.running_job(tmp_path, "demo") is None


def test_mark_lost_is_idempotent(tmp_path: Path) -> None:
    job_id = make_job(tmp_path)
    jobs.mark_running(tmp_path, job_id)
    jobs.mark_lost(tmp_path, job_id, "远端失联")
    assert jobs.mark_lost(tmp_path, job_id, "远端失联").status == "lost"


def test_cannot_mark_lost_from_a_terminal_state(tmp_path: Path) -> None:
    job_id = make_job(tmp_path)
    jobs.mark_running(tmp_path, job_id)
    jobs.mark_finished(tmp_path, job_id, 0)
    with pytest.raises(FtwError):
        jobs.mark_lost(tmp_path, job_id, "远端失联")


def test_idempotency_same_key_rejects_different_payload(tmp_path: Path) -> None:
    """同键不同载荷不能静默回放旧任务（review-core P1）。"""
    scope = "deploy:demo:local"
    assert jobs.idempotency_claim(tmp_path, scope, "key-1", fingerprint="hash-a") is True
    assert jobs.idempotency_lookup(tmp_path, scope, "key-1", fingerprint="hash-a") == (True, None)
    with pytest.raises(FtwError) as excinfo:
        jobs.idempotency_lookup(tmp_path, scope, "key-1", fingerprint="hash-b")
    assert "不同的请求内容" in excinfo.value.message


# 老库：0898a4e 之前的 idempotency 表没有 request_hash 列。
LEGACY_IDEMPOTENCY_SCHEMA = """
CREATE TABLE idempotency (
    scope      TEXT NOT NULL,
    key        TEXT NOT NULL,
    job_id     TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (scope, key)
)
"""


def test_legacy_idempotency_table_backfills_hash_then_enforces_conflict(
    tmp_path: Path,
) -> None:
    """老库无 request_hash 列：补列 + 老行补记当前指纹后，重放与异体冲突都成立。

    回退 0898a4e 的 request_hash 迁移/指纹比对后，这里第一次 lookup 就没有
    fingerprint 语义、同键异体也不会抛错 —— 整条测试会红。
    """
    db = tmp_path / "state" / "jobs.db"
    db.parent.mkdir(parents=True)
    scope, key = "run:demo:data.build", "k-old"
    connection = sqlite3.connect(db)
    connection.executescript(LEGACY_IDEMPOTENCY_SCHEMA)
    connection.execute(
        "INSERT INTO idempotency (scope, key, job_id, created_at) VALUES (?, ?, ?, ?)",
        (scope, key, "job-old", datetime.now(UTC).isoformat(timespec="seconds")),
    )
    connection.commit()
    connection.close()

    # 第一次查触发原地补列；老行 request_hash 为 NULL，补记成首次请求的指纹。
    assert jobs.idempotency_lookup(tmp_path, scope, key, fingerprint="hash-a") == (
        True,
        "job-old",
    )
    connection = sqlite3.connect(db)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(idempotency)")}
    stored = connection.execute(
        "SELECT request_hash FROM idempotency WHERE scope = ? AND key = ?", (scope, key)
    ).fetchone()[0]
    connection.close()
    assert "request_hash" in columns
    assert stored == "hash-a"

    # 同键同体：照常重放同一个 job。
    assert jobs.idempotency_lookup(tmp_path, scope, key, fingerprint="hash-a") == (
        True,
        "job-old",
    )
    # 同键异体：明确冲突，不静默回放。
    with pytest.raises(FtwError) as caught:
        jobs.idempotency_lookup(tmp_path, scope, key, fingerprint="hash-b")
    assert caught.value.code == EXIT_CONFIG
    assert "不同的请求内容" in caught.value.message
    # 冲突不改写已绑定的 job 与指纹。
    connection = sqlite3.connect(db)
    row = connection.execute(
        "SELECT job_id, request_hash FROM idempotency WHERE scope = ? AND key = ?",
        (scope, key),
    ).fetchone()
    connection.close()
    assert row == ("job-old", "hash-a")
