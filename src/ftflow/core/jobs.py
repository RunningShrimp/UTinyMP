"""JobStore：SQLite 单写入口。状态迁移只在这里发生（AGENTS §3.4）。

queued → running → succeeded / failed / cancelled / lost；failed 只能人工 retry 回 queued。
lost 是「联系不上远端」：远端任务可能还在跑，所以不重复启动，重连后还能落终态。
每次迁移都追加一条 job_events 审计行：retry 之前的失败证据（退出码、结束时间）
留在事件里，不被新一轮覆盖（AGENTS §3.4 #2 要求 retry 记审计）。

状态迁移用「单条带条件的 UPDATE + rowcount 判定」实现，不做「先读后写」：
先读后写在并发下会被两个执行者同时通过，一次重试就会起两个训练（AGENTS R6 的前提）。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ftflow.core import sqlite_store
from ftflow.core.errors import EXIT_CONFIG, FtwError, IdempotencyConflictError

STATUSES = ("queued", "running", "succeeded", "failed", "cancelled", "lost")
# 终态：任务不会再变。跟随日志与状态监视都以它为准（AGENTS §3.4 #2）。
# lost 也算终态：联系不上远端时日志不会再长；重连后由 collect 落最终状态。
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "lost"})

# actor 区分谁发起的迁移：系统自动迁移 vs 人工重试 vs supervisor 重启。
ACTOR_SYSTEM = "system"
ACTOR_HUMAN = "human"
ACTOR_SUPERVISOR = "supervisor"

# 建任务时没有「来自哪个状态」，用 FROM_NONE 占位（列是 NOT NULL）。
FROM_NONE = "none"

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

IDEMPOTENCY_TTL_HOURS = 24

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


def create_job(
    root: Path,
    job_id: str,
    project: str,
    kind: str,
    command: str,
    log_path: str,
    *,
    argv: list[str] | None = None,
    port: int | None = None,
    run_dir: str | None = None,
) -> Job:
    with transaction(root) as connection:
        connection.execute(
            "INSERT INTO jobs (id, project, kind, status, command, log_path, created_at,"
            " argv, port, run_dir) VALUES (?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?)",
            (
                job_id,
                project,
                kind,
                command,
                log_path,
                _now(),
                json.dumps(argv, ensure_ascii=False) if argv else None,
                port,
                run_dir,
            ),
        )
        _insert_event(connection, Event(job_id, FROM_NONE, "queued", ACTOR_SYSTEM, "创建任务"))
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _to_job(row)


def get_job(root: Path, job_id: str) -> Job:
    connection = connect(root)
    try:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    finally:
        connection.close()
    if row is None:
        raise FtwError(f"任务不存在：{job_id}", hint="用 ftflow status 查看最近任务")
    return _to_job(row)


def list_jobs(
    root: Path,
    limit: int = 20,
    *,
    include_archived: bool = False,
    cursor: str | None = None,
) -> list[Job]:
    clauses: list[str] = []
    params: list[object] = []
    if not include_archived:
        clauses.append("archived_at IS NULL")
    if cursor is not None:
        cursor_created, cursor_id = _decode_keyset_cursor(cursor)
        clauses.append("(created_at < ? OR (created_at = ? AND id < ?))")
        params.extend((cursor_created, cursor_created, cursor_id))
    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    connection = connect(root)
    try:
        rows = connection.execute(
            f"SELECT * FROM jobs{where_sql} ORDER BY created_at DESC, id DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    finally:
        connection.close()
    return [_to_job(row) for row in rows]


def list_project_jobs(
    root: Path, project: str, *, limit: int = 200, cursor: str | None = None
) -> list[Job]:
    """按工程列出未归档任务（SQL 下推过滤与 keyset 游标，最新在前）；库不存在时返回空表。"""
    clauses = ["project = ?", "archived_at IS NULL"]
    params: list[object] = [project]
    if cursor is not None:
        cursor_created, cursor_id = _decode_keyset_cursor(cursor)
        clauses.append("(created_at < ? OR (created_at = ? AND id < ?))")
        params.extend((cursor_created, cursor_created, cursor_id))
    if not store_path(root).is_file():
        return []
    params.append(limit)
    connection = connect(root)
    try:
        rows = connection.execute(
            f"SELECT * FROM jobs WHERE {' AND '.join(clauses)}"
            " ORDER BY created_at DESC, id DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    finally:
        connection.close()
    return [_to_job(row) for row in rows]


def get_project_job(root: Path, project: str, job_id: str) -> Job | None:
    """按工程与 id 查单条未归档任务；库不存在或不属于该工程时返回 None。"""
    if not store_path(root).is_file():
        return None
    connection = connect(root)
    try:
        row = connection.execute(
            "SELECT * FROM jobs WHERE project = ? AND id = ? AND archived_at IS NULL",
            (project, job_id),
        ).fetchone()
    finally:
        connection.close()
    return _to_job(row) if row is not None else None


def running_job(root: Path, project: str) -> Job | None:
    """该工程当前还在跑的未归档任务；没有则 None（PRD 退出码 17 的判定依据）。

    lost 也算「还在跑」：远端任务可能还活着，同工程不该再起一个（不重复启动）。
    """
    connection = connect(root)
    try:
        row = connection.execute(
            "SELECT * FROM jobs WHERE project = ? AND status IN ('running', 'lost')"
            " AND archived_at IS NULL ORDER BY created_at DESC LIMIT 1",
            (project,),
        ).fetchone()
    finally:
        connection.close()
    return _to_job(row) if row is not None else None


def active_jobs(root: Path) -> list[Job]:
    """查询全部未归档在跑任务（含 lost），无 LIMIT 截断；库不存在时直返空表且零副作用。"""
    if not store_path(root).is_file():
        return []
    connection = connect(root)
    try:
        rows = connection.execute(
            "SELECT * FROM jobs WHERE status IN ('running', 'lost') AND archived_at IS NULL"
            " ORDER BY created_at DESC, id DESC"
        ).fetchall()
    finally:
        connection.close()
    return [_to_job(row) for row in rows]


def active_project_jobs(root: Path, project: str) -> list[Job]:
    """查询指定工程全部未归档活跃任务（queued/running/lost）；库不存在时直返空表。"""
    if not store_path(root).is_file():
        return []
    connection = connect(root)
    try:
        rows = connection.execute(
            "SELECT * FROM jobs WHERE project = ? AND status IN ('queued', 'running', 'lost')"
            " AND archived_at IS NULL ORDER BY created_at DESC, id DESC",
            (project,),
        ).fetchall()
    finally:
        connection.close()
    return [_to_job(row) for row in rows]


def archive_project_jobs(
    root: Path, project: str, trash_id: str, archived_at: str
) -> list[str]:
    """将指定工程尚未归档的任务标为已归档，返回被归档的 job_id 列表。"""
    if not store_path(root).is_file():
        return []
    with transaction(root) as connection:
        rows = connection.execute(
            "SELECT id FROM jobs WHERE project = ? AND archived_at IS NULL",
            (project,),
        ).fetchall()
        ids = [str(row["id"]) for row in rows]
        if ids:
            connection.execute(
                "UPDATE jobs SET archived_at = ?, trash_id = ?"
                " WHERE project = ? AND archived_at IS NULL",
                (archived_at, trash_id, project),
            )
    return ids


def restore_project_jobs(root: Path, trash_id: str) -> int:
    """按 trash_id 恢复归档任务。"""
    if not store_path(root).is_file():
        return 0
    return _write(
        root,
        "UPDATE jobs SET archived_at = NULL, trash_id = NULL WHERE trash_id = ?",
        (trash_id,),
    )


def mark_project_jobs_purged(root: Path, trash_id: str) -> list[str]:
    """彻底删除回收站时清空 trash_id，保留 archived_at 防止同 slug 复活历史任务。"""
    if not store_path(root).is_file():
        return []
    with transaction(root) as connection:
        rows = connection.execute(
            "SELECT id FROM jobs WHERE trash_id = ?",
            (trash_id,),
        ).fetchall()
        ids = [str(row["id"]) for row in rows]
        if ids:
            connection.execute(
                "UPDATE jobs SET trash_id = NULL WHERE trash_id = ?",
                (trash_id,),
            )
    return ids


_EXACT_PROJECT_SCOPE_PREFIXES = (
    "project:create:",
    "project:rename:",
    "project:clone:",
    "project:checkpoints:",
    "project:delete:",
    "eval:",
    "eval_judge:",
    "distill:",
    "distill_seeds:",
    "distill_seeds_gen:",
    "distill_package:",
    "codegen:",
    "collect:",
    "plan:create:",
    "data:search:",
    "data:append:",
    "data:delete:",
    "data:dedupe:",
    "data:tutorial:",
    "data:hub_import:",
    "playground:start:",
    "model_export:",
    "model_pull:",
    "pipeline:start:",
    "config:update:",
    "recommend:apply:",
    "autoresearch:create:",
    "upgrade_regression:",
    "data:traces_import:",
)
_PREFIX_PROJECT_SCOPES = (
    "run:",
    "deploy:",
    "apply_code:",
    "apply:",
    "data:import:",
    "data:edit:",
    "distill_sample:",
    "autoresearch:round:",
    "autoresearch:rollback:",
)


def _matches_project_idempotency(
    scope: str,
    job_id: str | None,
    slug: str,
    job_scopes: frozenset[str],
) -> bool:
    """按仓库真实 scope 清单精确匹配工程幂等键，避免保留词 slug 误伤其他工程或设置。"""
    if scope in job_scopes:
        return True
    # project:create:auto 与 slug="auto" 同名：必须按 job_id 归属判定，不能走精确前缀。
    if scope == "project:create:auto":
        return job_id == slug
    if any(scope == f"{prefix}{slug}" for prefix in _EXACT_PROJECT_SCOPE_PREFIXES):
        return True
    if any(scope.startswith(f"{prefix}{slug}:") for prefix in _PREFIX_PROJECT_SCOPES):
        return True
    # plan:create:{other} 与 plan:{slug}:{plan_id} 共享前缀：slug 为 "create" 时只匹配精确键。
    return slug != "create" and scope.startswith(f"plan:{slug}:")


def clear_project_idempotency(
    root: Path,
    slug: str,
    *,
    archived_job_ids: Sequence[str] = (),
    archived_pipeline_ids: Sequence[str] = (),
    exclude_key: tuple[str, str] | None = None,
) -> int:
    """精确清理属于指定工程及归档 job/pipeline 的幂等键，跳过活跃删除/purge 请求自身。"""
    if not store_path(root).is_file():
        return 0
    entity_scopes = frozenset(
        [
            *(name for jid in archived_job_ids for name in (f"stop:{jid}", f"heal:{jid}")),
            *(f"pipeline_cancel:{pid}" for pid in archived_pipeline_ids),
        ]
    )
    with transaction(root) as connection:
        rows = connection.execute("SELECT scope, key, job_id FROM idempotency").fetchall()
        targets = [
            (str(row["scope"]), str(row["key"]))
            for row in rows
            if (str(row["scope"]), str(row["key"])) != exclude_key
            and _matches_project_idempotency(
                str(row["scope"]),
                None if row["job_id"] is None else str(row["job_id"]),
                slug,
                entity_scopes,
            )
        ]
        if targets:
            connection.executemany(
                "DELETE FROM idempotency WHERE scope = ? AND key = ?", targets
            )
    return len(targets)


def mark_running(
    root: Path, job_id: str, *, actor: str = ACTOR_SYSTEM, reason: str | None = None
) -> None:
    """queued → running。单条条件 UPDATE 保证只有一个执行者能抢到。"""
    with transaction(root) as connection:
        changed = connection.execute(
            "UPDATE jobs SET status = 'running', started_at = ?"
            " WHERE id = ? AND status = 'queued' AND archived_at IS NULL",
            (_now(), job_id),
        ).rowcount
        if not changed:
            current = _status_in(connection, job_id)
            if current is None:
                raise FtwError(f"任务不存在：{job_id}", hint="用 ftflow status 查看最近任务")
            raise FtwError(f"任务状态不是 queued：{current}", hint="状态迁移只走 JobStore")
        _insert_event(connection, Event(job_id, "queued", "running", actor, reason))


def mark_finished(
    root: Path,
    job_id: str,
    exit_code: int,
    *,
    actor: str = ACTOR_SYSTEM,
    reason: str | None = None,
) -> None:
    """running / lost → succeeded / failed。同样用条件 UPDATE 做守卫。

    lost 也能落终态：远端断连后重连，拿到真实退出码才算数（US-REMOTE-002）。
    """
    status = "succeeded" if exit_code == 0 else "failed"
    with transaction(root) as connection:
        previous = _status_in(connection, job_id)
        changed = connection.execute(
            "UPDATE jobs SET status = ?, finished_at = ?, exit_code = ?"
            " WHERE id = ? AND status IN ('running', 'lost') AND archived_at IS NULL",
            (status, _now(), exit_code, job_id),
        ).rowcount
        if not changed:
            current = _status_in(connection, job_id)
            if current is None:
                raise FtwError(f"任务不存在：{job_id}", hint="用 ftflow status 查看最近任务")
            raise FtwError(f"任务状态不是 running：{current}", hint="状态迁移只走 JobStore")
        _insert_event(
            connection, Event(job_id, previous or "running", status, actor, reason)
        )


def mark_lost(
    root: Path, job_id: str, reason: str, *, actor: str = ACTOR_SYSTEM
) -> Job:
    """running → lost：联系不上远端，任务可能还在跑，不能当成功也不能当失败。

    lost 仍算在跑：同工程不该再起一个远端任务（PRD「不重复启动」）。
    """
    with transaction(root) as connection:
        changed = connection.execute(
            "UPDATE jobs SET status = 'lost'"
            " WHERE id = ? AND status = 'running' AND archived_at IS NULL",
            (job_id,),
        ).rowcount
        if not changed:
            current = _status_in(connection, job_id)
            if current is None:
                raise FtwError(f"任务不存在：{job_id}", hint="用 ftflow status 查看最近任务")
            if current == "lost":
                row = connection.execute(
                    "SELECT * FROM jobs WHERE id = ? AND archived_at IS NULL", (job_id,)
                ).fetchone()
                return _to_job(row)
            raise FtwError(f"任务状态不是 running：{current}", hint="状态迁移只走 JobStore")
        _insert_event(connection, Event(job_id, "running", "lost", actor, reason))
        row = connection.execute(
            "SELECT * FROM jobs WHERE id = ? AND archived_at IS NULL", (job_id,)
        ).fetchone()
    return _to_job(row)


def retry(
    root: Path,
    job_id: str,
    *,
    actor: str = ACTOR_HUMAN,
    reason: str | None = None,
    detail: dict[str, Any] | None = None,
) -> Job:
    """failed → queued；只允许人工重试。

    失败证据（退出码、结束时间）不擦除：留在 jobs 行与 job_events 里，
    新一轮的 started_at 由 mark_running 覆盖，但旧值在事件里可查。
    """
    if actor != ACTOR_HUMAN:
        raise FtwError(
            f"只有人工（{ACTOR_HUMAN}）可以重试任务：收到 actor={actor!r}",
            code=EXIT_CONFIG,
            hint="failed 任务禁止自动重试（AGENTS §3.4 #2）",
        )
    with transaction(root) as connection:
        row = connection.execute(
            "SELECT * FROM jobs WHERE id = ? AND archived_at IS NULL", (job_id,)
        ).fetchone()
        if row is None:
            raise FtwError(f"任务不存在：{job_id}", hint="用 ftflow status 查看最近任务")
        if row["status"] != "failed":
            raise FtwError(f"只有 failed 可以重试：当前 {row['status']}", hint="看 ftflow status")
        previous = {
            "exit_code": row["exit_code"],
            "finished_at": row["finished_at"],
            "started_at": row["started_at"],
        }
        connection.execute(
            "UPDATE jobs SET status = 'queued', attempts = attempts + 1 WHERE id = ?"
            " AND status = 'failed' AND archived_at IS NULL",
            (job_id,),
        )
        _insert_event(
            connection,
            Event(
                job_id,
                "failed",
                "queued",
                actor,
                reason or "人工重试",
                {"previous": previous, **(detail or {})},
            ),
        )
        updated = connection.execute(
            "SELECT * FROM jobs WHERE id = ? AND archived_at IS NULL", (job_id,)
        ).fetchone()
    return _to_job(updated)


def cancel(root: Path, job_id: str, reason: str, *, actor: str = ACTOR_HUMAN) -> Job:
    """queued / running / lost → cancelled。

    只改任务状态，不动进程：AGENTS R1 禁止平台杀训练，调用方需先确认进程已停。
    lost 也能取消：那是人工放弃一个联系不上的远端任务的出口。
    """
    with transaction(root) as connection:
        row = connection.execute(
            "SELECT status FROM jobs WHERE id = ? AND archived_at IS NULL", (job_id,)
        ).fetchone()
        if row is None:
            raise FtwError(f"任务不存在：{job_id}", hint="用 ftflow status 查看最近任务")
        previous = str(row["status"])
        if previous not in ("queued", "running", "lost"):
            raise FtwError(f"任务状态不能取消：{previous}",
                           hint="只取消 queued / running / lost 的任务")
        connection.execute(
            "UPDATE jobs SET status = 'cancelled', finished_at = ? WHERE id = ?"
            " AND status IN ('queued', 'running', 'lost') AND archived_at IS NULL",
            (_now(), job_id),
        )
        _insert_event(connection, Event(job_id, previous, "cancelled", actor, reason))
        updated = connection.execute(
            "SELECT * FROM jobs WHERE id = ? AND archived_at IS NULL", (job_id,)
        ).fetchone()
    return _to_job(updated)


def request_fingerprint(payload: Any) -> str:
    """同键请求的载荷指纹：同键不同体不能静默回放旧结果。"""
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def idempotency_lookup(
    root: Path,
    scope: str,
    key: str,
    *,
    ttl_hours: int = IDEMPOTENCY_TTL_HOURS,
    fingerprint: str | None = None,
) -> tuple[bool, str | None]:
    """查一个幂等键：返回 (是否存在, 已绑定的 job_id)。job_id 为 None 表示还在处理中。

    fingerprint 给了就比对载荷指纹：同键不同体抛 IdempotencyConflictError（EXIT_CONFIG），
    绝不回放旧任务。已绑定 job 的 NULL 老行没有指纹可证同体，按 fail-closed 拒绝；
    NULL 且未绑定的是处理中的请求，照旧回 (True, None) 让调用方走并发拒绝（退 17），
    两条路都不补记放行。fingerprint=None 的历史调用路径行为不变。
    """
    cutoff = (datetime.now(UTC) - timedelta(hours=ttl_hours)).isoformat(timespec="seconds")
    connection = connect(root)
    try:
        row = connection.execute(
            "SELECT job_id, request_hash FROM idempotency"
            " WHERE scope = ? AND key = ? AND created_at >= ?",
            (scope, key, cutoff),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        return False, None
    if fingerprint is not None:
        stored = row["request_hash"]
        if stored is None and row["job_id"] is not None:
            # 已绑定的 NULL 老行无法证明当初落键的请求体与本次相同：补记就是同键异体放行。
            # job_id 仍为 NULL 的行是正在处理的请求，不是「老行」：交由后续 claim 退 17。
            raise IdempotencyConflictError(
                "同一个 Idempotency-Key 被用于不同的请求内容",
                code=EXIT_CONFIG,
                hint=(
                    "这个键是旧版留下的、没有请求指纹；"
                    "换一个 Idempotency-Key，或人工核对原请求后重置"
                ),
            )
        if stored is not None and str(stored) != fingerprint:
            raise IdempotencyConflictError(
                "同一个 Idempotency-Key 被用于不同的请求内容",
                code=EXIT_CONFIG,
                hint="换一个 Idempotency-Key；同键只能重放同一个请求",
            )
    return True, None if row["job_id"] is None else str(row["job_id"])


def idempotency_claim(
    root: Path,
    scope: str,
    key: str,
    *,
    ttl_hours: int = IDEMPOTENCY_TTL_HOURS,
    fingerprint: str | None = None,
) -> bool:
    """抢占一个幂等键：抢到返回 True，已有（含处理中）返回 False。"""
    cutoff = (datetime.now(UTC) - timedelta(hours=ttl_hours)).isoformat(timespec="seconds")
    with transaction(root) as connection:
        connection.execute("DELETE FROM idempotency WHERE created_at < ?", (cutoff,))
        existing = connection.execute(
            "SELECT 1 FROM idempotency WHERE scope = ? AND key = ?", (scope, key)
        ).fetchone()
        if existing is not None:
            return False
        connection.execute(
            "INSERT INTO idempotency (scope, key, job_id, request_hash, created_at)"
            " VALUES (?, ?, NULL, ?, ?)",
            (scope, key, fingerprint, _now()),
        )
    return True


def idempotency_bind(root: Path, scope: str, key: str, job_id: str) -> None:
    """把抢到的幂等键绑到实际任务上；之后同键请求直接回放这个任务。"""
    _write(
        root,
        "UPDATE idempotency SET job_id = ? WHERE scope = ? AND key = ?",
        (job_id, scope, key),
    )


def idempotency_release(root: Path, scope: str, key: str) -> None:
    """启动失败时释放幂等键，允许客户端修正后重试。"""
    _write(root, "DELETE FROM idempotency WHERE scope = ? AND key = ?", (scope, key))


def append_event(root: Path, event: Event) -> None:
    """追加一条审计行；迁移与事件在同一事务里由调用方保证先后。"""
    with transaction(root) as connection:
        _insert_event(connection, event)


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


def list_events(root: Path, job_id: str) -> list[dict[str, Any]]:
    """任务的审计轨迹：谁在什么时候把状态从哪挪到哪。"""
    connection = connect(root)
    try:
        rows = connection.execute(
            "SELECT * FROM job_events WHERE job_id = ? ORDER BY id ASC", (job_id,)
        ).fetchall()
    finally:
        connection.close()
    return [_event_to_dict(row) for row in rows]


def last_event(root: Path, job_id: str) -> dict[str, Any] | None:
    connection = connect(root)
    try:
        row = connection.execute(
            "SELECT * FROM job_events WHERE job_id = ? ORDER BY id DESC LIMIT 1", (job_id,)
        ).fetchone()
    finally:
        connection.close()
    return _event_to_dict(row) if row is not None else None


def count_events(
    root: Path, job_id: str, *, actor: str | None = None, to_status: str | None = None
) -> int:
    """统计审计行数量；supervisor 用它数已经重启过几次。"""
    clauses = ["job_id = ?"]
    params: list[object] = [job_id]
    if actor is not None:
        clauses.append("actor = ?")
        params.append(actor)
    if to_status is not None:
        clauses.append("to_status = ?")
        params.append(to_status)
    connection = connect(root)
    try:
        row = connection.execute(
            f"SELECT COUNT(*) AS total FROM job_events WHERE {' AND '.join(clauses)}", params
        ).fetchone()
    finally:
        connection.close()
    return int(row["total"]) if row is not None else 0
