"""JobStore 状态机：并发守卫、审计轨迹、失败证据与老库迁移。"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ftflow.core import jobs, logs, runner
from ftflow.core.errors import EXIT_CONFIG, FtwError, IdempotencyConflictError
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


def test_legacy_idempotency_table_backfills_column_but_rejects_null_hash(
    tmp_path: Path,
) -> None:
    """老库无 request_hash 列：补列照旧，但 NULL 老行必须 fail-closed。

    NULL 老行无法证明当初落键的请求体与本次相同，静默补记就是同键异体放行。
    回退 0898a4e 的补列或回退本轮 fail-closed，这里都会红。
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

    # 第一次带指纹查触发原地补列；老行 request_hash 为 NULL → fail-closed。
    with pytest.raises(IdempotencyConflictError) as caught:
        jobs.idempotency_lookup(tmp_path, scope, key, fingerprint="hash-a")
    assert caught.value.code == EXIT_CONFIG
    assert "不同的请求内容" in caught.value.message

    connection = sqlite3.connect(db)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(idempotency)")}
    stored = connection.execute(
        "SELECT request_hash FROM idempotency WHERE scope = ? AND key = ?", (scope, key)
    ).fetchone()[0]
    connection.close()
    assert "request_hash" in columns
    assert stored is None  # 冲突不能静默补记

    # 历史不带指纹的调用路径行为不变：照旧重放老行。
    assert jobs.idempotency_lookup(tmp_path, scope, key) == (True, "job-old")
    # 新行正常比对：抢键写入指纹后，同体重放、异体冲突。
    assert jobs.idempotency_claim(tmp_path, scope, "k-new", fingerprint="hash-a") is True
    assert jobs.idempotency_lookup(tmp_path, scope, "k-new", fingerprint="hash-a") == (
        True,
        None,
    )
    with pytest.raises(IdempotencyConflictError):
        jobs.idempotency_lookup(tmp_path, scope, "k-new", fingerprint="hash-b")


def test_list_and_get_project_jobs_and_indexes(tmp_path: Path) -> None:
    """ARCH-02 + PERF-07：项目级只读查询、4 条索引与删库后自动重建。"""
    assert jobs.list_project_jobs(tmp_path, "demo") == []
    assert jobs.get_project_job(tmp_path, "demo", "missing") is None
    assert not jobs.store_path(tmp_path).exists()

    jobs.create_job(tmp_path, "job-a1", "alpha", "data.build", "c1", "state/logs/a1.log")
    jobs.create_job(tmp_path, "job-b1", "beta", "data.build", "c2", "state/logs/b1.log")
    jobs.create_job(tmp_path, "job-a2", "alpha", "train.llamafactory", "c3", "state/logs/a2.log")

    alpha_jobs = jobs.list_project_jobs(tmp_path, "alpha")
    assert {job.id for job in alpha_jobs} == {"job-a1", "job-a2"}
    assert len(jobs.list_project_jobs(tmp_path, "alpha", limit=1)) == 1
    assert jobs.get_project_job(tmp_path, "alpha", "job-a1") is not None
    assert jobs.get_project_job(tmp_path, "beta", "job-a1") is None

    connection = sqlite3.connect(jobs.store_path(tmp_path))
    try:
        indexes = {
            name
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
            )
        }
    finally:
        connection.close()
    assert {
        "idx_jobs_project_created",
        "idx_jobs_project_status",
        "idx_job_events_job_id",
        "idx_idempotency_created",
    } <= indexes

    # 删库后 _INITIALIZED_DBS 自动感知并重建表结构
    jobs.store_path(tmp_path).unlink()
    jobs.create_job(tmp_path, "job-rebuilt", "alpha", "data.build", "c4", "state/logs/r.log")
    assert jobs.get_project_job(tmp_path, "alpha", "job-rebuilt") is not None


def test_logs_tail_lines_reverse_seek_and_read_new_max_bytes(tmp_path: Path) -> None:
    """PERF-11：tail_lines 反向分块 seek 与 read_new 的 max_bytes 上限及 UTF-8 边界保护。"""
    log_path = tmp_path / "big.log"
    lines = [f"第{i:04d}行-" + ("中文数据" * 20) for i in range(400)]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert logs.tail_lines(log_path, 5) == lines[-5:]
    assert logs.tail_lines(log_path, 0) == []

    chunk, pos = logs.read_new(log_path, 0, max_bytes=128)
    assert "\ufffd" not in chunk
    assert 0 < pos <= 128
    next_chunk, pos2 = logs.read_new(log_path, pos, max_bytes=128)
    assert "\ufffd" not in next_chunk
    assert pos2 > pos


def test_runner_eval_python_discovers_workspace_train_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UX-04：未设 FTFLOW_PYTHON 时自动探测工作区 .cache/train-venv/bin/python。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    venv_py = root / ".cache" / "train-venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    venv_py.chmod(0o755)
    monkeypatch.delenv("FTFLOW_PYTHON", raising=False)
    _, _, argv = runner.describe_eval(project)
    assert argv[0] == str(venv_py)


def test_jobs_indexes_cursor_archived_guards_human_retry_and_scope(tmp_path: Path) -> None:
    from ftflow.core import sqlite_store

    jobs.create_job(tmp_path, "job-c1", "alpha", "data.build", "c1", "state/logs/c1.log")
    jobs.create_job(tmp_path, "job-c2", "alpha", "data.build", "c2", "state/logs/c2.log")
    jobs.create_job(tmp_path, "job-c3", "alpha", "data.build", "c3", "state/logs/c3.log")
    conn = jobs.connect(tmp_path)
    try:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        indexes = {
            name
            for (name,) in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
            )
        }
        for idx, jid in enumerate(("job-c1", "job-c2", "job-c3")):
            conn.execute(
                "UPDATE jobs SET created_at = ? WHERE id = ?",
                (f"2026-12-28T00:00:0{idx}+00:00", jid),
            )
    finally:
        conn.close()
    assert {"idx_jobs_archived_created", "idx_jobs_status_archived"} <= indexes

    page1 = jobs.list_jobs(tmp_path, limit=2)
    assert [j.id for j in page1] == ["job-c3", "job-c2"]
    cur = sqlite_store.encode_cursor({"created_at": page1[-1].created_at, "id": page1[-1].id})
    page2 = jobs.list_jobs(tmp_path, limit=2, cursor=cur)
    assert [j.id for j in page2] == ["job-c1"]
    proj_page2 = jobs.list_project_jobs(tmp_path, "alpha", limit=2, cursor=cur)
    assert [j.id for j in proj_page2] == ["job-c1"]

    jobs.mark_running(tmp_path, "job-c1")
    jobs.mark_finished(tmp_path, "job-c1", 5)
    assert jobs.last_event(tmp_path, "job-c1")["to_status"] == "failed"
    with pytest.raises(FtwError):
        jobs.retry(tmp_path, "job-c1", actor=jobs.ACTOR_SYSTEM)
    assert jobs.retry(tmp_path, "job-c1", actor=jobs.ACTOR_HUMAN).status == "queued"

    # Archived jobs cannot be mutated by state transitions
    jobs.archive_project_jobs(tmp_path, "alpha", "trash-1", "2026-12-28T01:00:00+00:00")
    for fn in (
        lambda: jobs.mark_running(tmp_path, "job-c1"),
        lambda: jobs.mark_finished(tmp_path, "job-c1", 0),
        lambda: jobs.mark_lost(tmp_path, "job-c1", "lost"),
        lambda: jobs.retry(tmp_path, "job-c1", actor=jobs.ACTOR_HUMAN),
        lambda: jobs.cancel(tmp_path, "job-c1", "stop"),
    ):
        with pytest.raises(FtwError):
            fn()

    # recommend:apply: scope is cleared for matching slug only
    jobs.idempotency_claim(tmp_path, "recommend:apply:alpha", "k1")
    jobs.idempotency_claim(tmp_path, "recommend:apply:beta", "k2")
    assert jobs.clear_project_idempotency(tmp_path, "alpha") == 1
    assert jobs.idempotency_lookup(tmp_path, "recommend:apply:alpha", "k1") == (False, None)
    assert jobs.idempotency_lookup(tmp_path, "recommend:apply:beta", "k2") == (True, None)

