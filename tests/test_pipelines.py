"""持久化流水线核心测试（ADR-0027 / REQ-RUN-101）。"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from ftflow.core import jobs, lifecycle, pipelines, workspace
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_INVALID_STATE,
    EXIT_LEAK,
    FtwError,
)
from ftflow.supervisor import daemon

LEGACY_PIPELINES_SCHEMA = """
CREATE TABLE pipelines (
    id             TEXT PRIMARY KEY,
    project        TEXT NOT NULL,
    target         TEXT NOT NULL DEFAULT 'local',
    mode           TEXT NOT NULL,
    status         TEXT NOT NULL,
    current_step   TEXT,
    steps_json     TEXT NOT NULL,
    build_job_id   TEXT,
    train_job_id   TEXT,
    status_message TEXT,
    error_code     INTEGER,
    error_detail   TEXT,
    error_hint     TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    finished_at    TEXT
)
"""


def _ws(tmp_path: Path, project: str = "demo") -> Path:
    root = tmp_path / "ws"
    workspace.init_workspace(root, "ws")
    workspace.new_project(root, project, "客服", None)
    return root


def _fake_job(root: Path, project: str, kind: str, *, running: bool = True) -> jobs.Job:
    job_id = jobs.next_id()
    job = jobs.create_job(root, job_id, project, kind, "stub", f"state/logs/{job_id}.log")
    if running:
        jobs.mark_running(root, job_id)
        return jobs.get_job(root, job_id)
    return job


def _make_executors(
    *,
    apply_recommend: Any = None,
    start_build: Any = None,
    run_audit: Any = None,
    start_train: Any = None,
    dispatch_train: Any = None,
) -> pipelines.PipelineExecutors:
    return pipelines.PipelineExecutors(
        apply_recommend=apply_recommend or (lambda root, name: {"applied": True}),
        start_build=start_build or (lambda root, name: _fake_job(root, name, "data.build")),
        run_audit=run_audit or (lambda root, name: {"ok": True, "exit_code": 0}),
        start_train=start_train or (lambda root, name: _fake_job(root, name, "train")),
        dispatch_train=dispatch_train,
    )


def _set_stale_claim(
    root: Path,
    pipeline_id: str,
    *,
    step_state: str = "idle",
    status: str = "running",
    current_step: str = "build",
) -> None:
    past = (datetime.now(UTC) - timedelta(seconds=300)).isoformat(timespec="seconds")
    conn = jobs._connect(root)
    try:
        conn.execute(
            "UPDATE pipelines SET status = ?, current_step = ?, step_state = ?,"
            " claim_owner = 'crashed-worker', claim_until = ? WHERE id = ?",
            (status, current_step, step_state, past, pipeline_id),
        )
    finally:
        conn.close()


def test_pipelines_table_migration_before_index(tmp_path: Path) -> None:
    root_no_table = tmp_path / "ws_no_table"
    db_path = jobs.store_path(root_no_table)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(jobs.JOBS_SCHEMA)
    conn.execute(jobs.EVENTS_SCHEMA)
    conn.execute(jobs.IDEMPOTENCY_SCHEMA)
    conn.commit()
    conn.close()

    assert pipelines.list_pipelines(root_no_table, "demo") == []
    conn = sqlite3.connect(db_path)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    conn.close()
    assert "pipelines" in tables
    assert "idx_pipelines_status_claim" in indexes
    assert "idx_pipelines_trash_id" in indexes

    root_legacy = tmp_path / "ws_legacy"
    legacy_db = jobs.store_path(root_legacy)
    legacy_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(legacy_db)
    conn.execute(jobs.JOBS_SCHEMA)
    conn.execute(jobs.EVENTS_SCHEMA)
    conn.execute(jobs.IDEMPOTENCY_SCHEMA)
    conn.execute(LEGACY_PIPELINES_SCHEMA)
    conn.execute(
        "INSERT INTO pipelines (id, project, target, mode, status, current_step, steps_json,"
        " created_at, updated_at) VALUES (?, ?, 'local', 'build', 'queued', 'build', '{}',"
        " '2026-12-26T00:00:00+00:00', '2026-12-26T00:00:00+00:00')",
        ("pipe-legacy-1", "demo"),
    )
    conn.commit()
    conn.close()

    migrated = pipelines.get_pipeline(root_legacy, "demo", "pipe-legacy-1")
    assert migrated is not None
    assert migrated.step_state == "idle"
    assert migrated.deploy_checks_json is None
    assert migrated.claim_owner is None
    assert migrated.claim_until is None
    assert migrated.archived_at is None
    assert migrated.trash_id is None


def test_create_pipeline_modes_and_concurrent_uniqueness(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    rec = pipelines.create_pipeline(root, "demo", mode="build")
    assert rec.current_step == "build"
    assert rec.to_dict()["steps"]["recommend"] == "skipped"
    assert rec.step_state == "idle"

    pipelines.cancel_pipeline(root, "demo", rec.id)
    rec2 = pipelines.create_pipeline(root, "demo", mode="recommend")
    assert rec2.current_step == "recommend"
    assert rec2.to_dict()["steps"]["recommend"] == "idle"
    pipelines.cancel_pipeline(root, "demo", rec2.id)

    barrier = threading.Barrier(4)
    outcomes: list[str | int] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        try:
            pipelines.create_pipeline(root, "demo", mode="build")
            result: str | int = "ok"
        except FtwError as exc:
            result = exc.code
        with lock:
            outcomes.append(result)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert outcomes.count("ok") == 1
    assert outcomes.count(EXIT_CONCURRENT) == 3


def test_advance_pipelines_atomic_claim_and_no_double_submit(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    pipe = pipelines.create_pipeline(root, "demo", mode="build")
    entered = threading.Event()
    release = threading.Event()
    build_calls = 0
    train_calls = 0
    counter_lock = threading.Lock()

    def start_build(ws: Path, name: str) -> jobs.Job:
        nonlocal build_calls
        with counter_lock:
            build_calls += 1
        entered.set()
        release.wait(timeout=5)
        return _fake_job(ws, name, "data.build")

    def start_train(ws: Path, name: str) -> jobs.Job:
        nonlocal train_calls
        with counter_lock:
            train_calls += 1
        return _fake_job(ws, name, "train")

    executors = _make_executors(start_build=start_build, start_train=start_train)
    results: list[int] = []
    def run_tick() -> None:
        results.append(pipelines.advance_pipelines(root, executors))

    t1 = threading.Thread(target=run_tick)
    t2 = threading.Thread(target=run_tick)
    t1.start()
    assert entered.wait(timeout=5)
    t2.start()
    t2.join(timeout=5)
    release.set()
    t1.join(timeout=5)

    assert build_calls == 1
    assert sorted(results) == [0, 1]
    after_build = pipelines.get_pipeline(root, "demo", pipe.id)
    assert after_build is not None
    assert after_build.build_job_id is not None
    assert after_build.step_state == "idle"
    assert after_build.claim_owner is None

    # Simulated restart while build job succeeded -> polls without second start_build
    jobs.mark_finished(root, after_build.build_job_id, 0)
    pipelines.advance_pipelines(root, executors, owner="restarted-web")
    assert build_calls == 1
    after_poll = pipelines.get_pipeline(root, "demo", pipe.id)
    assert after_poll is not None
    assert after_poll.current_step == "audit"

    pipelines.advance_pipelines(root, executors, owner="restarted-web")
    pipelines.advance_pipelines(root, executors, owner="restarted-web")
    assert train_calls == 1
    done = pipelines.get_pipeline(root, "demo", pipe.id)
    assert done is not None
    assert done.status == "succeeded"
    assert done.train_job_id is not None


def test_cancel_mid_step_is_never_overwritten(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    pipe = pipelines.create_pipeline(root, "demo", mode="recommend")
    entered = threading.Event()
    release = threading.Event()

    def slow_recommend(ws: Path, name: str) -> dict[str, Any]:
        entered.set()
        release.wait(timeout=5)
        return {"applied": True}

    executors = _make_executors(apply_recommend=slow_recommend)
    thread = threading.Thread(target=pipelines.advance_pipelines, args=(root, executors))
    thread.start()
    assert entered.wait(timeout=5)

    cancelled = pipelines.cancel_pipeline(root, "demo", pipe.id)
    assert cancelled.status == "cancelled"
    assert cancelled.claim_owner is None
    assert cancelled.step_state == "idle"

    release.set()
    thread.join(timeout=5)

    final = pipelines.get_pipeline(root, "demo", pipe.id)
    assert final is not None
    assert final.status == "cancelled"
    assert final.claim_owner is None
    assert final.step_state == "idle"
    assert final.to_dict()["steps"]["recommend"] != "done"


def test_stale_dispatching_lease_fails_safely_without_resubmit(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    active = _fake_job(root, "demo", "data.build", running=True)
    pipe = pipelines.create_pipeline(root, "demo", mode="build")
    _set_stale_claim(root, pipe.id, step_state="dispatching", current_step="build")
    called = False

    def start_build(ws: Path, name: str) -> jobs.Job:
        nonlocal called
        called = True
        return _fake_job(ws, name, "data.build")

    pipelines.advance_pipelines(root, _make_executors(start_build=start_build))
    assert called is False
    failed = pipelines.get_pipeline(root, "demo", pipe.id)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.step_state == "idle"
    assert failed.error_detail is not None
    assert active.id in failed.error_detail


def test_lease_heartbeat_renews_during_long_step(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    pipe = pipelines.create_pipeline(root, "demo", mode="recommend")
    claimed = pipelines._claim_next(root, pipe.id, "slow-owner")
    assert claimed is not None
    initial_until = claimed.claim_until

    conn = jobs._connect(root)
    try:
        conn.execute(
            "UPDATE pipelines SET claim_until = ? WHERE id = ?",
            ("2026-12-26T00:00:00+00:00", pipe.id),
        )
    finally:
        conn.close()

    with pipelines._LeaseHeartbeat(root, pipe.id, "slow-owner", interval_s=0.05):
        time.sleep(0.15)

    renewed = pipelines.get_pipeline(root, "demo", pipe.id)
    assert renewed is not None
    assert renewed.claim_until is not None
    assert renewed.claim_until != "2026-12-26T00:00:00+00:00"
    assert initial_until is not None


def test_advance_pipelines_r2_r4_r6_duck_typed_checks_and_remote_skip(tmp_path: Path) -> None:
    root = _ws(tmp_path)

    # R2: audit overlap -> failed code 11
    pipe_r2 = pipelines.create_pipeline(root, "demo", mode="build")
    build_ok = _fake_job(root, "demo", "data.build")
    jobs.mark_finished(root, build_ok.id, 0)
    conn = jobs._connect(root)
    conn.execute(
        "UPDATE pipelines SET current_step='audit', build_job_id=? WHERE id=?",
        (build_ok.id, pipe_r2.id),
    )
    conn.close()
    def fail_audit(ws: Path, name: str) -> dict[str, Any]:
        return {"ok": False, "exit_code": EXIT_LEAK, "message": "发现重叠"}

    pipelines.advance_pipelines(root, _make_executors(run_audit=fail_audit))
    r2_done = pipelines.get_pipeline(root, "demo", pipe_r2.id)
    assert r2_done is not None
    assert r2_done.status == "failed"
    assert r2_done.error_code == EXIT_LEAK

    # R4: EXIT_APPROVAL -> paused
    pipe_r4 = pipelines.create_pipeline(root, "demo", mode="build")
    conn = jobs._connect(root)
    conn.execute("UPDATE pipelines SET current_step='train' WHERE id=?", (pipe_r4.id,))
    conn.close()

    def raise_approval(ws: Path, name: str) -> jobs.Job:
        raise FtwError("需审批", code=EXIT_APPROVAL, hint="确认后重试")

    pipelines.advance_pipelines(root, _make_executors(start_train=raise_approval))
    r4_done = pipelines.get_pipeline(root, "demo", pipe_r4.id)
    assert r4_done is not None
    assert r4_done.status == "paused"
    assert r4_done.error_code == EXIT_APPROVAL
    assert r4_done.to_dict()["steps"]["train"] == "paused"

    # R6 + duck-typed .checks -> failed with deploy_checks_json
    pipelines.cancel_pipeline(root, "demo", pipe_r4.id)
    pipe_r6 = pipelines.create_pipeline(root, "demo", mode="build")
    conn = jobs._connect(root)
    conn.execute("UPDATE pipelines SET current_step='train' WHERE id=?", (pipe_r6.id,))
    conn.close()

    class DuckChecksError(FtwError):
        def __init__(self) -> None:
            super().__init__("并发冲突", code=EXIT_CONCURRENT, hint="等待旧任务")
            self.checks = [{"code": "gpu", "ok": False, "message": "busy"}]

    def raise_duck(ws: Path, name: str) -> jobs.Job:
        raise DuckChecksError()

    pipelines.advance_pipelines(root, _make_executors(start_train=raise_duck))
    r6_done = pipelines.get_pipeline(root, "demo", pipe_r6.id)
    assert r6_done is not None
    assert r6_done.status == "failed"
    assert r6_done.error_code == EXIT_CONCURRENT
    assert json.loads(r6_done.deploy_checks_json or "[]") == [
        {"code": "gpu", "ok": False, "message": "busy"}
    ]

    # Remote skip when dispatch_train is None (daemon local-only executors)
    pipe_remote = pipelines.create_pipeline(root, "demo", mode="build", target="gpu1")
    local_exec = daemon._local_pipeline_executors()
    assert local_exec.dispatch_train is None
    assert pipelines.advance_pipelines(root, local_exec, owner="daemon") == 0
    still_queued = pipelines.get_pipeline(root, "demo", pipe_remote.id)
    assert still_queued is not None
    assert still_queued.status == "queued"
    assert still_queued.claim_owner is None
    pipelines.cancel_pipeline(root, "demo", pipe_remote.id)

    # Vanished project.yaml -> fails cleanly without invoking executor
    pipe_gone = pipelines.create_pipeline(root, "demo", mode="recommend")
    (root / "projects" / "demo" / "project.yaml").unlink()
    rec_called = False

    def fail_if_called(ws: Path, name: str) -> dict[str, Any]:
        nonlocal rec_called
        rec_called = True
        return {}

    pipelines.advance_pipelines(root, _make_executors(apply_recommend=fail_if_called))
    assert rec_called is False
    gone_done = pipelines.get_pipeline(root, "demo", pipe_gone.id)
    assert gone_done is not None
    assert gone_done.status == "failed"
    assert gone_done.error_code == EXIT_CONFIG


def test_cancel_pipeline_rejects_terminal_state(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    pipe = pipelines.create_pipeline(root, "demo", mode="build")
    conn = jobs._connect(root)
    conn.execute(
        "UPDATE pipelines SET status='succeeded', finished_at=? WHERE id=?",
        ("2026-12-26T00:00:00+00:00", pipe.id),
    )
    conn.close()
    with pytest.raises(FtwError) as exc_info:
        pipelines.cancel_pipeline(root, "demo", pipe.id)
    assert exc_info.value.code == EXIT_INVALID_STATE


def test_pipeline_lifecycle_archive_restore_purge_and_slug_start(tmp_path: Path) -> None:
    root = _ws(tmp_path, project="start")
    workspace.new_project(root, "demo", "示例", None)

    active = pipelines.create_pipeline(root, "start", mode="build")
    with pytest.raises(FtwError) as exc_info:
        lifecycle.trash_project(root, "start", confirm=True)
    assert exc_info.value.code == EXIT_CONCURRENT

    pipelines.cancel_pipeline(root, "start", active.id)
    other = pipelines.create_pipeline(root, "demo", mode="build")
    pipelines.cancel_pipeline(root, "demo", other.id)

    # Seed idempotency keys verifying slug "start" does not collide with demo
    jobs.idempotency_claim(root, "pipeline:start:start", "k1")
    jobs.idempotency_claim(root, "pipeline:start:demo", "k2")
    jobs.idempotency_claim(root, f"pipeline_cancel:{active.id}", "k3")
    jobs.idempotency_claim(root, f"pipeline_cancel:{other.id}", "k4")

    trashed = lifecycle.trash_project(root, "start", confirm=True)
    trash_id = trashed["trash_id"]
    assert trashed["archived_pipelines"] == 1
    assert pipelines.get_pipeline(root, "start", active.id) is None

    # Restore brings pipeline back
    lifecycle.restore_project(root, trash_id)
    restored = pipelines.get_pipeline(root, "start", active.id)
    assert restored is not None
    assert restored.archived_at is None

    # Trash again and purge -> clears only start's scopes
    trashed2 = lifecycle.trash_project(root, "start", confirm=True)
    lifecycle.purge_trash(root, trashed2["trash_id"], confirm=True)
    assert jobs.idempotency_lookup(root, "pipeline:start:start", "k1") == (False, None)
    assert jobs.idempotency_lookup(root, f"pipeline_cancel:{active.id}", "k3") == (False, None)
    assert jobs.idempotency_lookup(root, "pipeline:start:demo", "k2") == (True, None)
    assert jobs.idempotency_lookup(root, f"pipeline_cancel:{other.id}", "k4") == (True, None)


def test_pipeline_lifecycle_rollback_parity(tmp_path: Path, monkeypatch: Any) -> None:
    root = _ws(tmp_path, project="demo")
    pipe = pipelines.create_pipeline(root, "demo", mode="build")
    pipelines.cancel_pipeline(root, "demo", pipe.id)

    orig_write_meta = lifecycle._write_trash_meta

    def boom_on_full_meta(trash_dir: Path, payload: dict[str, Any]) -> None:
        if "archived_pipeline_ids" in payload:
            raise OSError("disk full")
        orig_write_meta(trash_dir, payload)

    monkeypatch.setattr(lifecycle, "_write_trash_meta", boom_on_full_meta)
    with pytest.raises(OSError, match="disk full"):
        lifecycle.trash_project(root, "demo", confirm=True)
    monkeypatch.setattr(lifecycle, "_write_trash_meta", orig_write_meta)
    restored = pipelines.get_pipeline(root, "demo", pipe.id)
    assert restored is not None
    assert restored.archived_at is None

    trashed = lifecycle.trash_project(root, "demo", confirm=True)
    trash_id = trashed["trash_id"]
    assert pipelines.get_pipeline(root, "demo", pipe.id) is None

    def boom_rmtree(path: Path, boundary: Path) -> None:
        raise OSError("rm failed")

    monkeypatch.setattr(lifecycle, "_safe_rmtree", boom_rmtree)
    with pytest.raises(OSError, match="rm failed"):
        lifecycle.restore_project(root, trash_id)
    assert pipelines.get_pipeline(root, "demo", pipe.id) is None

