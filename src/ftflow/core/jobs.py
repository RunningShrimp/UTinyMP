"""JobStore：SQLite 单写入口。状态迁移只在这里发生（AGENTS §3.4）。

queued → running → succeeded / failed / cancelled；failed 只能人工 retry 回 queued。
M2 第一段只记录同步执行；后台托管与 supervisor 在后续提交接入。
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ftflow.core.errors import FtwError

STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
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


@dataclass(frozen=True)
class Job:
    id: str
    project: str
    kind: str
    status: str
    command: str
    log_path: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    exit_code: int | None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "project": self.project,
            "kind": self.kind,
            "status": self.status,
            "command": self.command,
            "log_path": self.log_path,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
        }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def store_path(root: Path) -> Path:
    return root / "state" / "jobs.db"


def next_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"job-{stamp}-{uuid.uuid4().hex[:4]}"


def _connect(root: Path) -> sqlite3.Connection:
    path = store_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute(SCHEMA)
    return connection


def _to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        project=row["project"],
        kind=row["kind"],
        status=row["status"],
        command=row["command"],
        log_path=row["log_path"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        exit_code=row["exit_code"],
    )


def _write(root: Path, sql: str, params: tuple[object, ...]) -> None:
    connection = _connect(root)
    try:
        with connection:
            connection.execute(sql, params)
    finally:
        connection.close()


def create_job(
    root: Path, job_id: str, project: str, kind: str, command: str, log_path: str
) -> Job:
    _write(
        root,
        "INSERT INTO jobs (id, project, kind, status, command, log_path, created_at)"
        " VALUES (?, ?, ?, 'queued', ?, ?, ?)",
        (job_id, project, kind, command, log_path, _now()),
    )
    return get_job(root, job_id)


def get_job(root: Path, job_id: str) -> Job:
    connection = _connect(root)
    try:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    finally:
        connection.close()
    if row is None:
        raise FtwError(f"任务不存在：{job_id}", hint="用 ftflow status 查看最近任务")
    return _to_job(row)


def list_jobs(root: Path, limit: int = 20) -> list[Job]:
    connection = _connect(root)
    try:
        rows = connection.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
        ).fetchall()
    finally:
        connection.close()
    return [_to_job(row) for row in rows]


def mark_running(root: Path, job_id: str) -> None:
    job = get_job(root, job_id)
    if job.status != "queued":
        raise FtwError(f"任务状态不是 queued：{job.status}", hint="状态迁移只走 JobStore")
    _write(
        root,
        "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?",
        (_now(), job_id),
    )


def mark_finished(root: Path, job_id: str, exit_code: int) -> None:
    job = get_job(root, job_id)
    if job.status != "running":
        raise FtwError(f"任务状态不是 running：{job.status}", hint="状态迁移只走 JobStore")
    status = "succeeded" if exit_code == 0 else "failed"
    _write(
        root,
        "UPDATE jobs SET status = ?, finished_at = ?, exit_code = ? WHERE id = ?",
        (status, _now(), exit_code, job_id),
    )


def retry(root: Path, job_id: str) -> Job:
    """failed 只能人工 retry 回 queued；succeeded/cancelled 不允许。"""
    job = get_job(root, job_id)
    if job.status != "failed":
        raise FtwError(f"只有 failed 可以重试：当前 {job.status}", hint="看 ftflow status")
    _write(
        root,
        "UPDATE jobs SET status = 'queued', started_at = NULL, finished_at = NULL,"
        " exit_code = NULL WHERE id = ?",
        (job_id,),
    )
    return get_job(root, job_id)
