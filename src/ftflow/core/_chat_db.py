"""ChatManager SQLite 底层 schema、连接/事务、行转换与协议查询原语。

位于严格无环 DAG：chat.py -> _chat_store.py -> _chat_db.py -> _chat_models.py。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ftflow.core import sqlite_store
from ftflow.core._chat_models import Conversation, MessageView
from ftflow.core.errors import EXIT_CONVERSATION_NOT_FOUND, FtwError

# 09 §1 建表语句逐字落地；DDL 的唯一出处是 09-contracts.md，改表先改 09 再同步这里。
# ADR-0025：新增可空归档列 archived_at / trash_id，老库通过 _ensure_columns 原地迁移。
CONVERSATIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,            -- conv-<yyyymmdd-HHMMSS>-<hex4>，生成式同 jobs.next_id
    title       TEXT NOT NULL DEFAULT '',    -- 首条输入截 40 字
    state       TEXT NOT NULL DEFAULT 'drafting' CHECK (state IN
                ('drafting','clarifying','briefing','approved','staging','running','done','failed','cancelled')),
    stage       TEXT NOT NULL DEFAULT 'clarify' CHECK (stage IN
                ('clarify','data','select','codegen','ops')),
    project     TEXT,                        -- 产出/接管的工程名，至多一个
    job_id      TEXT,                        -- 训练主 Job；会话不拥有进程（§3.5 #1）
    brief_json  TEXT,                        -- 简报草稿（task.brief 形状），确认前可变
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    archived_at TEXT,
    trash_id    TEXT
)
"""

MESSAGES_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,        -- 会话内自增；消息序号（非 SSE 游标，见修订 #2）
    role            TEXT NOT NULL CHECK (role IN
                    ('user','assistant','tool_call','tool_result','system','approval')),
    type            TEXT NOT NULL CHECK (type IN
                    ('text','tool_call','tool_result','approval','stage','error','train_report')),
    content_json    TEXT NOT NULL,           -- 只存 content，schema 见 §2
    refs_json       TEXT,                    -- ["reports/profile.json", ...] 相对工作区路径
    created_at      TEXT NOT NULL,
    UNIQUE (conversation_id, seq)
)
"""
MESSAGES_INDEX_SCHEMA = (
    "CREATE INDEX IF NOT EXISTS idx_messages_conv_seq ON messages (conversation_id, seq);"
)

APPROVALS_SCHEMA = """
CREATE TABLE IF NOT EXISTS approvals (
    id              TEXT PRIMARY KEY,        -- apr-<hex8>
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    kind            TEXT NOT NULL CHECK
                    (kind IN ('brief','collect','split','deploy','code','heal')),
    payload_json    TEXT NOT NULL,           -- §3
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending','approved','rejected','expired')),
    expires_at      TEXT,                    -- ChatManager 扫描置 expired；不改会话状态
    created_at      TEXT NOT NULL,
    decided_at      TEXT,
    decided_by      TEXT NOT NULL DEFAULT 'human' CHECK (decided_by IN ('human','cli','gui'))
)
"""
APPROVALS_INDEX_SCHEMA = (
    "CREATE INDEX IF NOT EXISTS idx_approvals_conv_status ON approvals (conversation_id, status);"
)
APPROVALS_EXPIRES_INDEX_SCHEMA = (
    "CREATE INDEX IF NOT EXISTS idx_approvals_status_expires ON approvals (status, expires_at);"
)

CHAT_EVENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_events (     -- 审计行即 SSE 事件日志，一处两用（修订 #2）
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,        -- 会话内自增；SSE 帧 id = 此 seq
    event           TEXT NOT NULL CHECK (event IN
                    ('chat.state.changed','chat.message.appended',
                     'chat.approval.requested','chat.stage.entered')),
    from_state      TEXT NOT NULL,
    to_state        TEXT NOT NULL,
    actor           TEXT NOT NULL CHECK (actor IN ('system','planner','human')),
    reason          TEXT,
    detail          TEXT,                    -- JSON，形状见 §6
    at              TEXT NOT NULL,
    UNIQUE (conversation_id, seq)            -- SSE 游标唯一性，与 messages 同规
)
"""
CHAT_EVENTS_INDEX_SCHEMA = (
    "CREATE INDEX IF NOT EXISTS idx_chat_events_conv_seq ON chat_events (conversation_id, seq);"
)
CONVERSATIONS_JOB_INDEX_SCHEMA = (
    "CREATE INDEX IF NOT EXISTS idx_conversations_job_id ON conversations (job_id);"
)
CONVERSATIONS_UPDATED_INDEX_SCHEMA = (
    "CREATE INDEX IF NOT EXISTS idx_conversations_updated_at ON conversations (updated_at);"
)
CONVERSATIONS_PROJECT_INDEX_SCHEMA = (
    "CREATE INDEX IF NOT EXISTS idx_conversations_project ON conversations (project, archived_at);"
)

CHAT_SCHEMA_STATEMENTS = (
    CONVERSATIONS_JOB_INDEX_SCHEMA,
    CONVERSATIONS_UPDATED_INDEX_SCHEMA,
    CONVERSATIONS_PROJECT_INDEX_SCHEMA,
    MESSAGES_SCHEMA,
    MESSAGES_INDEX_SCHEMA,
    APPROVALS_SCHEMA,
    APPROVALS_INDEX_SCHEMA,
    APPROVALS_EXPIRES_INDEX_SCHEMA,
    CHAT_EVENTS_SCHEMA,
    CHAT_EVENTS_INDEX_SCHEMA,
)


def store_path(root: Path) -> Path:
    return root / "state" / "chat.db"


def init_store(root: Path) -> None:
    """建 chat.db 与全部表/索引（幂等，已有库不重建）；workspace init 与每次连接都会走到。"""
    connection = _connect(root)
    connection.close()


def _ensure_columns(connection: sqlite3.Connection) -> None:
    """按 PRAGMA table_info 补齐老库缺失的归档列（须在建索引之前执行）。"""
    existing = {row["name"] for row in connection.execute("PRAGMA table_info(conversations)")}
    if "archived_at" not in existing:
        connection.execute("ALTER TABLE conversations ADD COLUMN archived_at TEXT")
    if "trash_id" not in existing:
        connection.execute("ALTER TABLE conversations ADD COLUMN trash_id TEXT")


def _init_schema(connection: sqlite3.Connection) -> None:
    connection.execute(CONVERSATIONS_SCHEMA)
    _ensure_columns(connection)
    for statement in CHAT_SCHEMA_STATEMENTS:
        connection.execute(statement)


def connect(root: Path) -> sqlite3.Connection:
    """打开并配置 state/chat.db 连接（启用外键、WAL 与 inode 感知幂等初始化）。"""
    return sqlite_store.connect(store_path(root), init_fn=_init_schema)


@contextmanager
def transaction(root: Path) -> Iterator[sqlite3.Connection]:
    """写事务：BEGIN IMMEDIATE 先拿写锁，seq 分配与状态写入不会被并发插入打断。"""
    with sqlite_store.transaction(store_path(root), init_fn=_init_schema) as connection:
        yield connection


# 向后兼容私有别名：保留既有外部测试调用（如 tests/test_chat_job_report.py）。
_connect = connect
_transaction = transaction


def _write(root: Path, sql: str, params: tuple[object, ...]) -> int:
    """执行一条独立写语句并提交，返回受影响行数（jobs 同款：异常路径的落库走这里，
    不混进会回滚的事务）。"""
    connection = _connect(root)
    try:
        cursor = connection.execute(sql, params)
        return cursor.rowcount
    finally:
        connection.close()


def _load_json(text: str, what: str) -> Any:
    """库内 JSON 载荷解析；坏了 fail-closed 报错，不静默重建（08-m1-scope 第 2 条）。"""
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise FtwError(
            f"chat.db 载荷损坏（{what}）：{exc}",
            hint="删 chat.db 只重置会话域，阶段产物是文件不受影响（09 §1 迁移策略）",
        ) from exc


def _conversation_row(connection: sqlite3.Connection, cid: str) -> sqlite3.Row:
    row = connection.execute(
        "SELECT * FROM conversations WHERE id = ? AND archived_at IS NULL", (cid,)
    ).fetchone()
    if row is None:
        raise FtwError(
            f"会话不存在：{cid}",
            code=EXIT_CONVERSATION_NOT_FOUND,
            hint="用 ftflow chat list 查看现有会话",
        )
    return row


def _to_conversation(row: sqlite3.Row) -> Conversation:
    brief = None
    if row["brief_json"]:
        brief = _load_json(row["brief_json"], f"会话 {row['id']} 的 brief")
    return Conversation(
        id=row["id"],
        title=row["title"],
        state=row["state"],
        stage=row["stage"],
        project=row["project"],
        job_id=row["job_id"],
        brief=brief,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )



def _allocate_seq(connection: sqlite3.Connection, table: str, cid: str) -> int:
    """会话内下一个 seq；只在 BEGIN IMMEDIATE 写事务里调用（table 取本模块两张表字面量）。"""
    row = connection.execute(
        f"SELECT COALESCE(MAX(seq), 0) + 1 AS next FROM {table} WHERE conversation_id = ?",
        (cid,),
    ).fetchone()
    return int(row["next"])


def _insert_event(
    connection: sqlite3.Connection,
    cid: str,
    event: str,
    from_state: str,
    to_state: str,
    actor: str,
    reason: str | None,
    detail: dict[str, Any] | None,
    now: str,
) -> int:
    """追加一行 chat_events（审计即 SSE 事件日志）；seq 同事务分配。"""
    seq = _allocate_seq(connection, "chat_events", cid)
    connection.execute(
        "INSERT INTO chat_events (conversation_id, seq, event, from_state, to_state, actor,"
        " reason, detail, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            cid,
            seq,
            event,
            from_state,
            to_state,
            actor,
            reason,
            json.dumps(detail, ensure_ascii=False) if detail is not None else None,
            now,
        ),
    )
    return seq


def _insert_message(
    connection: sqlite3.Connection,
    cid: str,
    role: str,
    msg_type: str,
    content_json: str,
    refs_json: str | None,
    now: str,
) -> int:
    seq = _allocate_seq(connection, "messages", cid)
    connection.execute(
        "INSERT INTO messages (conversation_id, seq, role, type, content_json, refs_json,"
        " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (cid, seq, role, msg_type, content_json, refs_json, now),
    )
    return seq



def _conversation_by_job(connection: sqlite3.Connection, job_id: str) -> sqlite3.Row | None:
    """按 job_id 反查未归档会话（09 §1 job_id=训练主 Job）；多行时取最近更新的一个。"""
    return connection.execute(
        "SELECT * FROM conversations WHERE job_id = ? AND archived_at IS NULL"
        " ORDER BY updated_at DESC, id DESC LIMIT 1",
        (job_id,),
    ).fetchone()



def _message_protocol(row: sqlite3.Row) -> dict[str, Any]:
    """messages 行 → 协议视图（09 修订 #5：seq/role/type/content/refs/ts 由库拼装）。"""
    seq = int(row["seq"])
    content = _load_json(row["content_json"], f"消息 seq={seq} 的 content")
    refs: list[str] = []
    if row["refs_json"]:
        loaded = _load_json(row["refs_json"], f"消息 seq={seq} 的 refs")
        refs = [str(item) for item in loaded] if isinstance(loaded, list) else []
    return {
        "seq": seq,
        "role": str(row["role"]),
        "type": str(row["type"]),
        "content": content,
        "refs": refs,
        "ts": str(row["created_at"]),
    }


def _event_protocol(row: sqlite3.Row) -> dict[str, Any]:
    """chat_events 行 → SSE 事件视图（09 §6：行字段 + detail 合成）。"""
    seq = int(row["seq"])
    detail = None
    if row["detail"]:
        detail = _load_json(row["detail"], f"事件 seq={seq} 的 detail")
    return {
        "conversation_id": str(row["conversation_id"]),
        "seq": seq,
        "event": str(row["event"]),
        "from_state": str(row["from_state"]),
        "to_state": str(row["to_state"]),
        "actor": str(row["actor"]),
        "reason": row["reason"],
        "detail": detail,
        "at": str(row["at"]),
    }


def _rows_after(
    root: Path, cid: str, table: str, since_seq: int
) -> list[sqlite3.Row]:
    connection = _connect(root)
    try:
        _conversation_row(connection, cid)
        return connection.execute(
            f"SELECT * FROM {table} WHERE conversation_id = ? AND seq > ? ORDER BY seq ASC",
            (cid, since_seq),
        ).fetchall()
    finally:
        connection.close()


def messages_after(root: Path, cid: str, since_seq: int) -> list[dict[str, Any]]:
    """seq > since_seq 的消息协议视图，升序（会话不存在抛码 30）。"""
    rows = _rows_after(root, cid, "messages", since_seq)
    views = [MessageView.model_validate(_message_protocol(row)) for row in rows]
    return [view.model_dump(mode="json") for view in views]


def events_after(root: Path, cid: str, since_seq: int) -> list[dict[str, Any]]:
    """seq > since_seq 的事件行（SSE Last-Event-ID 补发查询），升序；会话不存在抛码 30。

    state.changed 帧所需的 stage 取自 conversations 行，由 API 层合成（09 §6）。
    """
    return [_event_protocol(row) for row in _rows_after(root, cid, "chat_events", since_seq)]


def latest_event_seq(root: Path, cid: str) -> int:
    """返回会话当前最大事件 seq（无事件返回 0）；会话不存在抛码 30。"""
    connection = _connect(root)
    try:
        _conversation_row(connection, cid)
        row = connection.execute(
            "SELECT COALESCE(MAX(seq), 0) AS latest FROM chat_events WHERE conversation_id = ?",
            (cid,),
        ).fetchone()
    finally:
        connection.close()
    return int(row["latest"]) if row is not None else 0

