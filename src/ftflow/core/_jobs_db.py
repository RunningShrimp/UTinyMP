"""JobStore SQLite 表结构 DDL、连接/事务与行/事件映射叶模块（由 `jobs.py` 拆出）。

约束：
- 严格无环：本模块不得反向 import `jobs.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ftflow.core import sqlite_store
from ftflow.core.errors import EXIT_CONFIG, FtwError

JOBS_SCHEMA = """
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
    exit_code   INTEGER,
    attempts    INTEGER NOT NULL DEFAULT 0,
    argv        TEXT,
    port        INTEGER,
    run_dir     TEXT,
    archived_at TEXT,
    trash_id    TEXT
)
"""

EVENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS job_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT NOT NULL,
    from_status TEXT NOT NULL,
    to_status   TEXT NOT NULL,
    actor       TEXT NOT NULL,
    reason      TEXT,
    detail      TEXT,
    at          TEXT NOT NULL
)
"""

# 幂等键：写操作带 Idempotency-Key，同一个键只落一个任务（AGENTS §3.4 #4）。
# job_id 先留空再回填：抢到行才算这个请求负责起任务，避免并发重复启动。
IDEMPOTENCY_SCHEMA = """
CREATE TABLE IF NOT EXISTS idempotency (
    scope      TEXT NOT NULL,
    key        TEXT NOT NULL,
    job_id        TEXT,
    request_hash  TEXT,
    created_at    TEXT NOT NULL,
    PRIMARY KEY (scope, key)
)
"""

PIPELINES_SCHEMA = """
CREATE TABLE IF NOT EXISTS pipelines (
    id                 TEXT PRIMARY KEY,
    project            TEXT NOT NULL,
    target             TEXT NOT NULL DEFAULT 'local',
    mode               TEXT NOT NULL,
    status             TEXT NOT NULL,
    current_step       TEXT,
    step_state         TEXT NOT NULL DEFAULT 'idle',
    steps_json         TEXT NOT NULL,
    build_job_id       TEXT,
    train_job_id       TEXT,
    status_message     TEXT,
    error_code         INTEGER,
    error_detail       TEXT,
    error_hint         TEXT,
    deploy_checks_json TEXT,
    claim_owner        TEXT,
    claim_until        TEXT,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    finished_at        TEXT,
    archived_at        TEXT,
    trash_id           TEXT
)
"""

JOBS_INDEX_STATEMENTS = (
    "CREATE INDEX IF NOT EXISTS idx_jobs_project_created ON jobs (project, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_project_status ON jobs (project, status)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_project_archived ON jobs (project, archived_at)",
    (
        "CREATE INDEX IF NOT EXISTS idx_jobs_archived_created"
        " ON jobs (archived_at, created_at DESC, id DESC)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_jobs_status_archived ON jobs (status, archived_at)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_trash_id ON jobs (trash_id)",
    "CREATE INDEX IF NOT EXISTS idx_job_events_job_id ON job_events (job_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_idempotency_created ON idempotency (created_at)",
)

PIPELINES_INDEX_STATEMENTS = (
    "CREATE INDEX IF NOT EXISTS idx_pipelines_project_created ON pipelines (project, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_pipelines_status_claim ON pipelines (status, claim_until)",
    "CREATE INDEX IF NOT EXISTS idx_pipelines_trash_id ON pipelines (trash_id)",
)

# 老库缺的列用 ALTER 补齐：SQLite 的 ADD COLUMN 要求带默认值，否则老行填不出值。
MIGRATIONS: dict[str, dict[str, str]] = {
    "jobs": {
        "attempts": "INTEGER NOT NULL DEFAULT 0",
        "argv": "TEXT",
        "port": "INTEGER",
        "run_dir": "TEXT",
        "archived_at": "TEXT",
        "trash_id": "TEXT",
    },
    "job_events": {"detail": "TEXT"},
    "idempotency": {"request_hash": "TEXT"},
    "pipelines": {
        "step_state": "TEXT NOT NULL DEFAULT 'idle'",
        "deploy_checks_json": "TEXT",
        "claim_owner": "TEXT",
        "claim_until": "TEXT",
        "archived_at": "TEXT",
        "trash_id": "TEXT",
    },
}


@dataclass(frozen=True)
class Event:
    """一条状态迁移的审计行。"""

    job_id: str
    from_status: str
    to_status: str
    actor: str
    reason: str | None = None
    detail: dict[str, Any] | None = None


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
    attempts: int = 0
    argv: list[str] | None = None
    port: int | None = None
    run_dir: str | None = None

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
            "attempts": self.attempts,
            "argv": self.argv,
            "port": self.port,
            "run_dir": self.run_dir,
        }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def store_path(root: Path) -> Path:
    return root / "state" / "jobs.db"


def next_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"job-{stamp}-{uuid.uuid4().hex[:4]}"


def _ensure_pipeline_columns(connection: sqlite3.Connection) -> None:
    existing = {row["name"] for row in connection.execute("PRAGMA table_info(pipelines)")}
    if "step_state" not in existing:
        connection.execute(
            "ALTER TABLE pipelines ADD COLUMN step_state TEXT NOT NULL DEFAULT 'idle'"
        )
    if "deploy_checks_json" not in existing:
        connection.execute("ALTER TABLE pipelines ADD COLUMN deploy_checks_json TEXT")
    if "claim_owner" not in existing:
        connection.execute("ALTER TABLE pipelines ADD COLUMN claim_owner TEXT")
    if "claim_until" not in existing:
        connection.execute("ALTER TABLE pipelines ADD COLUMN claim_until TEXT")
    if "archived_at" not in existing:
        connection.execute("ALTER TABLE pipelines ADD COLUMN archived_at TEXT")
    if "trash_id" not in existing:
        connection.execute("ALTER TABLE pipelines ADD COLUMN trash_id TEXT")


def _ensure_columns(connection: sqlite3.Connection) -> None:
    """按 PRAGMA table_info 补列；已有列不动，老库可以原地升级。

    表/列全部是模块常量；PRAGMA/ALTER 不支持绑定参数，语句以字面量内联。
    """
    for table in MIGRATIONS:
        if table == "jobs":
            existing = {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}
            if "attempts" not in existing:
                connection.execute(
                    "ALTER TABLE jobs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0"
                )
            if "argv" not in existing:
                connection.execute("ALTER TABLE jobs ADD COLUMN argv TEXT")
            if "port" not in existing:
                connection.execute("ALTER TABLE jobs ADD COLUMN port INTEGER")
            if "run_dir" not in existing:
                connection.execute("ALTER TABLE jobs ADD COLUMN run_dir TEXT")
            if "archived_at" not in existing:
                connection.execute("ALTER TABLE jobs ADD COLUMN archived_at TEXT")
            if "trash_id" not in existing:
                connection.execute("ALTER TABLE jobs ADD COLUMN trash_id TEXT")
        elif table == "job_events":
            existing = {row["name"] for row in connection.execute("PRAGMA table_info(job_events)")}
            if "detail" not in existing:
                connection.execute("ALTER TABLE job_events ADD COLUMN detail TEXT")
        elif table == "idempotency":
            existing = {
                row["name"] for row in connection.execute("PRAGMA table_info(idempotency)")
            }
            if "request_hash" not in existing:
                connection.execute("ALTER TABLE idempotency ADD COLUMN request_hash TEXT")
        elif table == "pipelines":
            _ensure_pipeline_columns(connection)


def _init_schema(connection: sqlite3.Connection) -> None:
    connection.execute(JOBS_SCHEMA)
    connection.execute(EVENTS_SCHEMA)
    connection.execute(IDEMPOTENCY_SCHEMA)
    connection.execute(PIPELINES_SCHEMA)
    _ensure_columns(connection)
    for statement in (*JOBS_INDEX_STATEMENTS, *PIPELINES_INDEX_STATEMENTS):
        connection.execute(statement)


def connect(root: Path) -> sqlite3.Connection:
    """打开并配置 state/jobs.db 连接（启用外键、WAL 与 inode 感知幂等初始化）。"""
    return sqlite_store.connect(store_path(root), init_fn=_init_schema)


@contextmanager
def transaction(root: Path) -> Iterator[sqlite3.Connection]:
    """写事务：BEGIN IMMEDIATE 先拿写锁，读到的证据与写下的状态不会被打断。"""
    with sqlite_store.transaction(store_path(root), init_fn=_init_schema) as connection:
        yield connection


def _to_job(row: sqlite3.Row) -> Job:
    argv: list[str] | None = None
    if row["argv"]:
        try:
            parsed = json.loads(row["argv"])
        except json.JSONDecodeError:
            parsed = None
        argv = [str(item) for item in parsed] if isinstance(parsed, list) else None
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
        attempts=row["attempts"],
        argv=argv,
        port=row["port"],
        run_dir=row["run_dir"],
    )


def _status_in(connection: sqlite3.Connection, job_id: str) -> str | None:
    row = connection.execute(
        "SELECT status FROM jobs WHERE id = ? AND archived_at IS NULL", (job_id,)
    ).fetchone()
    return None if row is None else str(row["status"])


def _decode_keyset_cursor(cursor: str) -> tuple[str, str]:
    payload = sqlite_store.decode_cursor(cursor)
    created_at = payload.get("created_at")
    entity_id = payload.get("id")
    if (
        not isinstance(created_at, str)
        or not created_at
        or not isinstance(entity_id, str)
        or not entity_id
    ):
        raise FtwError("无效的分页游标", code=EXIT_CONFIG)
    return created_at, entity_id


def _insert_event(connection: sqlite3.Connection, event: Event) -> None:
    connection.execute(
        "INSERT INTO job_events (job_id, from_status, to_status, actor, reason, detail, at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            event.job_id,
            event.from_status,
            event.to_status,
            event.actor,
            event.reason,
            json.dumps(event.detail, ensure_ascii=False) if event.detail else None,
            _now(),
        ),
    )


def _write(root: Path, sql: str, params: tuple[object, ...]) -> int:
    """执行一条写语句，返回受影响行数（0 表示守卫拦下了）。"""
    connection = connect(root)
    try:
        cursor = connection.execute(sql, params)
        return cursor.rowcount
    finally:
        connection.close()


def _event_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    detail: Any = None
    if row["detail"]:
        try:
            detail = json.loads(row["detail"])
        except json.JSONDecodeError:
            detail = row["detail"]
    return {
        "id": row["id"],
        "job_id": row["job_id"],
        "from_status": row["from_status"],
        "to_status": row["to_status"],
        "actor": row["actor"],
        "reason": row["reason"],
        "detail": detail,
        "at": row["at"],
    }
