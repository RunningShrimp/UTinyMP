"""ChatManager SQLite 存储层：DDL、sqlite_store 连接/事务、CRUD、审批原子决策与快照查询。

仅依赖 _chat_models 与 core 基础设施（sqlite_store/errors），不反向引用 chat 或 runner。
范式照抄 core/jobs.py：isolation_level=None + BEGIN IMMEDIATE 写事务、条件 UPDATE
看 rowcount、每操作短连接、busy_timeout=5000、WAL。DDL 唯一出处是
docs/design/agent-workflow/09-contracts.md §1。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from ftflow.core import sqlite_store
from ftflow.core._chat_models import (
    EVENT_APPROVAL_REQUESTED,
    EVENT_MESSAGE_APPENDED,
    EVENT_STAGE_ENTERED,
    EVENT_STATE_CHANGED,
    FROM_NONE,
    STAGE_NOTE_MAX,
    TITLE_FROM_INPUT,
    ApprovalKind,
    ApprovalRecord,
    ApprovalStatus,
    Conversation,
    ConversationStage,
    ConversationState,
    MessageRole,
    MessageType,
    MessageView,
    StageContent,
    TextContent,
    _is_expired,
    _now,
    _prepare_approval_content,
    _resolve_actor,
    _validate_content,
    _validate_decision_inputs,
    _validate_refs,
    _validate_role,
    next_conversation_id,
    validate_transition,
)
from ftflow.core.errors import (
    EXIT_APPROVAL_DECIDED,
    EXIT_CONFIG,
    EXIT_CONVERSATION_NOT_FOUND,
    FtwError,
)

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


def get_conversation(root: Path, cid: str) -> Conversation:
    connection = _connect(root)
    try:
        row = connection.execute(
            "SELECT * FROM conversations WHERE id = ? AND archived_at IS NULL", (cid,)
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise FtwError(
            f"会话不存在：{cid}",
            code=EXIT_CONVERSATION_NOT_FOUND,
            hint="用 ftflow chat list 查看现有会话",
        )
    return _to_conversation(row)


def _decode_conversation_cursor(cursor: str) -> tuple[str, str]:
    payload = sqlite_store.decode_cursor(cursor)
    updated_at = payload.get("updated_at")
    conv_id = payload.get("id")
    if (
        not isinstance(updated_at, str)
        or not updated_at
        or not isinstance(conv_id, str)
        or not conv_id
    ):
        raise FtwError("无效的分页游标", code=EXIT_CONFIG)
    return updated_at, conv_id


def count_conversations(root: Path, *, include_archived: bool = False) -> int:
    """只读统计会话总数（默认不含已归档）；库不存在时返回 0。"""
    if not store_path(root).is_file():
        return 0
    where_sql = "" if include_archived else " WHERE archived_at IS NULL"
    connection = _connect(root)
    try:
        row = connection.execute(
            f"SELECT COUNT(*) AS total FROM conversations{where_sql}"
        ).fetchone()
    finally:
        connection.close()
    return int(row["total"]) if row is not None else 0


def list_conversations(
    root: Path,
    *,
    limit: int = 50,
    ascending: bool = False,
    include_archived: bool = False,
    cursor: str | None = None,
) -> list[Conversation]:
    """只读列出会话摘要（默认按 updated_at 倒序并隐藏已归档，支持 keyset 游标）。"""
    clauses: list[str] = []
    params: list[object] = []
    if not include_archived:
        clauses.append("archived_at IS NULL")
    if cursor is not None:
        cursor_updated, cursor_id = _decode_conversation_cursor(cursor)
        op = ">" if ascending else "<"
        clauses.append(f"(updated_at {op} ? OR (updated_at = ? AND id {op} ?))")
        params.extend((cursor_updated, cursor_updated, cursor_id))
    if not store_path(root).is_file():
        return []
    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    direction = "ASC" if ascending else "DESC"
    params.append(limit)
    connection = _connect(root)
    try:
        rows = connection.execute(
            f"SELECT * FROM conversations{where_sql}"
            f" ORDER BY updated_at {direction}, id {direction} LIMIT ?",
            tuple(params),
        ).fetchall()
    finally:
        connection.close()
    return [_to_conversation(row) for row in rows]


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


def create(
    root: Path, title: str, user_input: str, *, actor: str = "human"
) -> tuple[Conversation, dict[str, Any]]:
    """∅ → drafting（09 §8 #1）：conversations + 首条 user 消息 + chat_events(seq=1) 同事务落。

    输入不合法时抛错，不建任何行；title 留空取首条输入前 40 字。
    """
    try:
        TextContent(text=user_input)
    except ValidationError as exc:
        raise FtwError(
            f"首条输入不合法：{exc.errors()[0]['msg']}", hint="text 长度 1..8000（09 §2）"
        ) from exc
    conversation_id = next_conversation_id()
    now = _now()
    with _transaction(root) as connection:
        connection.execute(
            "INSERT INTO conversations (id, title, state, stage, created_at, updated_at)"
            " VALUES (?, ?, 'drafting', 'clarify', ?, ?)",
            (conversation_id, title or user_input[:TITLE_FROM_INPUT], now, now),
        )
        _insert_message(
            connection,
            conversation_id,
            MessageRole.USER.value,
            MessageType.TEXT.value,
            json.dumps({"text": user_input}, ensure_ascii=False),
            None,
            now,
        )
        _insert_event(
            connection,
            conversation_id,
            EVENT_STATE_CHANGED,
            FROM_NONE,
            ConversationState.DRAFTING.value,
            actor,
            "创建会话",
            None,
            now,
        )
    conversation = get_conversation(root, conversation_id)
    message = {
        "seq": 1,
        "role": MessageRole.USER.value,
        "type": MessageType.TEXT.value,
        "content": {"text": user_input},
        "refs": [],
        "ts": now,
    }
    return conversation, message


def append_message(
    root: Path,
    cid: str,
    role: str,
    msg_type: str,
    content: dict[str, Any],
    refs: list[str] | None = None,
    *,
    actor: str | None = None,
) -> dict[str, Any]:
    """追加一条消息并同步落 chat.message.appended 事件（审计即 SSE 事件日志，09 §6）。

    seq 会话内同事务分配；content_json 只存 content（09 修订 #5），refs_json 存列表。
    非迁移事件的 from/to 填当前态（09 §6）。actor 缺省按角色推导，可显式覆盖。
    """
    role_value = _validate_role(role)
    type_value, content_dict = _validate_content(msg_type, content)
    refs_list = _validate_refs(refs)
    actor_value = _resolve_actor(role_value, actor)
    now = _now()
    with _transaction(root) as connection:
        row = _conversation_row(connection, cid)
        state = str(row["state"])
        seq = _insert_message(
            connection,
            cid,
            role_value,
            type_value,
            json.dumps(content_dict, ensure_ascii=False),
            json.dumps(refs_list, ensure_ascii=False) if refs_list else None,
            now,
        )
        message: dict[str, Any] = {
            "seq": seq,
            "role": role_value,
            "type": type_value,
            "content": content_dict,
            "refs": refs_list,
            "ts": now,
        }
        _insert_event(
            connection, cid, EVENT_MESSAGE_APPENDED, state, state, actor_value, None, message, now
        )
        connection.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, cid))
    return message


def transition(
    root: Path,
    cid: str,
    to_state: str,
    *,
    actor: str = "system",
    reason: str | None = None,
    detail: dict[str, Any] | None = None,
    project: str | None = None,
    job_id: str | None = None,
    stage: str | None = None,
) -> Conversation:
    """迁移会话状态（09 §8：只有 ChatManager 能迁移）：条件 UPDATE 看 rowcount。

    合法迁移写一行 chat.state.changed 审计事件（from/to/actor/reason/detail）；
    非法迁移抛码 31，库无变化。project/job_id/stage 伴随迁移写入（如 #6 填 project、
    #8 绑 job_id 并进 ops 阶段），参数为 None 时保留原值（只增不改）。
    """
    stage_value: str | None = None
    if stage is not None:
        try:
            stage_value = ConversationStage(stage).value
        except ValueError:
            raise FtwError(
                f"阶段不合法：{stage!r}", hint="stage 枚举见 09 §1 conversations.stage CHECK"
            ) from None
    now = _now()
    with _transaction(root) as connection:
        row = _conversation_row(connection, cid)
        current = str(row["state"])
        previous_stage = str(row["stage"])
        validate_transition(current, to_state)
        changed = connection.execute(
            "UPDATE conversations SET state = ?, updated_at = ?,"
            " project = COALESCE(?, project), job_id = COALESCE(?, job_id),"
            " stage = COALESCE(?, stage)"
            " WHERE id = ? AND state = ?",
            (to_state, now, project, job_id, stage_value, cid, current),
        ).rowcount
        if not changed:  # BEGIN IMMEDIATE 下不该发生；守卫同 jobs 范式保留
            raise FtwError(
                f"会话状态被并发改动：{current}", hint="状态迁移只走 ChatManager"
            )
        _insert_event(
            connection, cid, EVENT_STATE_CHANGED, current, to_state, actor, reason, detail, now
        )
        if stage_value is not None and stage_value != previous_stage:
            _insert_event(
                connection,
                cid,
                EVENT_STAGE_ENTERED,
                current,
                to_state,
                actor,
                reason,
                {"from_stage": previous_stage, "stage": stage_value},
                now,
            )
        updated = _conversation_row(connection, cid)
        return _to_conversation(updated)


def _to_approval(row: sqlite3.Row) -> ApprovalRecord:
    return ApprovalRecord(
        approval_id=row["id"],
        conversation_id=row["conversation_id"],
        kind=ApprovalKind(row["kind"]),
        payload=_load_json(row["payload_json"], f"审批 {row['id']} 的 payload"),
        status=row["status"],
        expires_at=row["expires_at"],
        created_at=row["created_at"],
        decided_at=row["decided_at"],
        decided_by=row["decided_by"],
    )


def get_approval(root: Path, cid: str, approval_id: str) -> ApprovalRecord | None:
    connection = _connect(root)
    try:
        row = connection.execute(
            "SELECT * FROM approvals WHERE id = ? AND conversation_id = ?",
            (approval_id, cid),
        ).fetchone()
    finally:
        connection.close()
    return None if row is None else _to_approval(row)


def _insert_approval_in_tx(
    connection: sqlite3.Connection,
    cid: str,
    prepared: tuple[str, ApprovalKind, dict[str, Any], list[str]],
    payload: dict[str, Any],
    *,
    expires_at: str,
    actor: str,
    now: str,
) -> ApprovalRecord:
    approval_id, approval_kind, content_dict, refs = prepared
    row = _conversation_row(connection, cid)
    state = str(row["state"])
    connection.execute(
        "INSERT INTO approvals (id, conversation_id, kind, payload_json, status,"
        " expires_at, created_at, decided_by) VALUES (?, ?, ?, ?, 'pending', ?, ?, 'human')",
        (
            approval_id,
            cid,
            approval_kind.value,
            json.dumps(payload, ensure_ascii=False),
            expires_at,
            now,
        ),
    )
    seq = _insert_message(
        connection,
        cid,
        MessageRole.APPROVAL.value,
        MessageType.APPROVAL.value,
        json.dumps(content_dict, ensure_ascii=False),
        json.dumps(refs, ensure_ascii=False) if refs else None,
        now,
    )
    message: dict[str, Any] = {
        "seq": seq,
        "role": MessageRole.APPROVAL.value,
        "type": MessageType.APPROVAL.value,
        "content": content_dict,
        "refs": refs,
        "ts": now,
    }
    _insert_event(
        connection, cid, EVENT_APPROVAL_REQUESTED, state, state, actor, None, message, now
    )
    connection.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, cid))
    return ApprovalRecord(
        approval_id=approval_id,
        conversation_id=cid,
        kind=approval_kind,
        payload=payload,
        status="pending",
        expires_at=expires_at,
        created_at=now,
        decided_at=None,
        decided_by="human",
    )


def create_approval(
    root: Path,
    cid: str,
    kind: str,
    payload: dict[str, Any],
    *,
    summary: str,
    expires_at: str,
    diff_ref: str | None = None,
    actor: str = "planner",
) -> ApprovalRecord:
    """建一张待审批卡片（09 §8 #3 副作用）：approvals 行 + approval 消息 + 事件，同事务。

    payload 形状按 09 §3 各 kind 字段表；卡片内容同步落一条 role=approval 的消息，
    chat.approval.requested 事件的 detail 即该消息协议对象（SSE 帧数据见 09 §6）。
    """
    prepared = _prepare_approval_content(kind, payload, summary, expires_at, diff_ref)
    now = _now()
    with _transaction(root) as connection:
        return _insert_approval_in_tx(
            connection, cid, prepared, payload, expires_at=expires_at, actor=actor, now=now
        )


def _merge_approval_payload(
    raw_json: str,
    approval_id: str,
    note: str | None,
    payload_updates: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    """在写事务内合并 payload_updates，保护保留键 decision_note 并校验 JSON 序列化。"""
    payload: dict[str, Any] = _load_json(raw_json, f"审批 {approval_id} 的 payload")
    if payload_updates is not None:
        if any(not isinstance(key, str) for key in payload_updates):
            raise FtwError(
                "payload_updates 的键必须是字符串",
                code=EXIT_CONFIG,
                hint="检查 payload_updates 字段键类型",
            )
        has_note = "decision_note" in payload
        existing_note = payload.get("decision_note")
        payload.update(payload_updates)
        if "decision_note" in payload_updates:
            if has_note:
                payload["decision_note"] = existing_note
            else:
                payload.pop("decision_note", None)
    if note:
        payload["decision_note"] = note
    try:
        payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise FtwError(
            f"审批 payload 无法序列化为 JSON：{exc}", hint="检查 payload_updates 字段类型"
        ) from exc
    return payload, payload_json


def _check_pending_approval(row: sqlite3.Row | None, approval_id: str) -> sqlite3.Row:
    if row is None:
        raise FtwError(
            f"审批不存在：{approval_id}",
            code=EXIT_CONVERSATION_NOT_FOUND,
            hint="核对卡片 id，或用 ftflow chat list 找会话",
        )
    status = str(row["status"])
    if status == "expired":
        raise FtwError(
            f"审批已过期：{approval_id}",
            code=EXIT_APPROVAL_DECIDED,
            hint="过期卡片可重新发起（09 §8 配套规则）",
        )
    if status != "pending":
        raise FtwError(
            f"审批已 {status}，不能再决策：{approval_id}",
            code=EXIT_APPROVAL_DECIDED,
            hint="不可重复决策",
        )
    return row


def _decide_tx(
    connection: sqlite3.Connection,
    cid: str,
    approval_id: str,
    target: tuple[ApprovalStatus, Literal["human", "cli", "gui"], str],
    options: tuple[str | None, Mapping[str, Any] | None],
) -> ApprovalRecord | None:
    """在 BEGIN IMMEDIATE 写事务内完成过期判定与条件决策；过期返回 None 并由外层提交后抛 32。"""
    new_status, decided, now = target
    note, payload_updates = options
    row = _check_pending_approval(
        connection.execute(
            "SELECT * FROM approvals WHERE id = ? AND conversation_id = ?",
            (approval_id, cid),
        ).fetchone(),
        approval_id,
    )
    if _is_expired(row["expires_at"], datetime.now(UTC)):
        connection.execute(
            "UPDATE approvals SET status = 'expired' WHERE id = ? AND status = 'pending'",
            (approval_id,),
        )
        connection.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, cid))
        return None
    payload, payload_json = _merge_approval_payload(
        row["payload_json"], approval_id, note, payload_updates
    )
    changed = connection.execute(
        "UPDATE approvals SET status = ?, decided_at = ?, decided_by = ?, payload_json = ?"
        " WHERE id = ? AND status = 'pending'",
        (new_status, now, decided, payload_json, approval_id),
    ).rowcount
    if not changed:  # BEGIN IMMEDIATE 下不该发生；守卫同 jobs 范式保留
        raise FtwError(
            f"审批已被并发决策：{approval_id}", code=EXIT_APPROVAL_DECIDED, hint="不可重复决策"
        )
    connection.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, cid))
    return ApprovalRecord(
        approval_id=approval_id,
        conversation_id=cid,
        kind=ApprovalKind(row["kind"]),
        payload=payload,
        status=new_status,
        expires_at=row["expires_at"],
        created_at=row["created_at"],
        decided_at=now,
        decided_by=decided,
    )


def decide_approval(
    root: Path,
    cid: str,
    approval_id: str,
    decision: str,
    *,
    note: str | None = None,
    decided_by: str = "human",
    payload_updates: Mapping[str, Any] | None = None,
) -> ApprovalRecord:
    """pending → approved/rejected 单事务原子条件 UPDATE（09 §3 / ADR-0031）。

    过期判定、存在性/状态校验与 payload_updates 合并都在同一 BEGIN IMMEDIATE 事务内完成，
    防止过期与并发批准竞态；保留键 decision_note 在显式传 note 时优先。历史签名豁免见 ADR-0031。
    """
    new_status, decided = _validate_decision_inputs(decision, decided_by, payload_updates)
    now = _now()
    with _transaction(root) as connection:
        record = _decide_tx(
            connection, cid, approval_id, (new_status, decided, now), (note, payload_updates)
        )
    if record is None:
        raise FtwError(
            f"审批已过期：{approval_id}",
            code=EXIT_APPROVAL_DECIDED,
            hint="过期卡片可重新发起（09 §8 配套规则）",
        )
    return record


def expire_approvals(root: Path) -> int:
    """扫描 pending 且过期的审批置 expired；不改会话状态（09 §8 配套规则）。"""
    now = datetime.now(UTC)
    with _transaction(root) as connection:
        rows = connection.execute(
            "SELECT id, conversation_id, expires_at FROM approvals WHERE status = 'pending'"
        ).fetchall()
        expired = [
            (str(row["id"]), str(row["conversation_id"]))
            for row in rows
            if _is_expired(row["expires_at"], now)
        ]
        affected_cids = sorted({cid for _, cid in expired})
        for approval_id, _ in expired:
            connection.execute(
                "UPDATE approvals SET status = 'expired' WHERE id = ?", (approval_id,)
            )
        if affected_cids:
            now_iso = _now()
            for cid in affected_cids:
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?", (now_iso, cid)
                )
    return len(expired)


def set_brief(root: Path, cid: str, brief: Mapping[str, Any]) -> Conversation:
    """写 conversations.brief_json（09 §1：简报草稿，task.brief 形状）的唯一入口。

    收编 planner 侧的直写（T-M1-13）：会话域单列 UPDATE 只在 ChatManager 发生，
    与 jobs「单写入口」同一纪律。brief 不是映射时显式失败，不静默落坏数据。
    """
    if not isinstance(brief, Mapping):
        raise FtwError("brief 必须是对象（task.brief 形状）", hint="形状见 09 §1 brief_json 列")
    _write(
        root,
        "UPDATE conversations SET brief_json = ?, updated_at = ?"
        " WHERE id = ? AND archived_at IS NULL",
        (json.dumps(dict(brief), ensure_ascii=False), _now(), cid),
    )
    return get_conversation(root, cid)


def set_job(root: Path, cid: str, job_id: str) -> Conversation:
    """绑定会话的主 Job（09 §1 conversations.job_id：训练主 Job，至多一个）。

    staging 链在 approved→staging 之后、start_detached 返回构建 Job 时调用；
    deploy（staging→running）的迁移用 transition(job_id=…) 覆盖为训练 Job。
    """
    if not isinstance(job_id, str) or not job_id.strip():
        raise FtwError("job_id 不能为空", hint="绑定会话主 Job 需要 jobs.create_job 产出的 id")
    _write(
        root,
        "UPDATE conversations SET job_id = ?, updated_at = ? WHERE id = ? AND archived_at IS NULL",
        (job_id.strip(), _now(), cid),
    )
    return get_conversation(root, cid)


def list_approvals(
    root: Path, cid: str, *, kind: str | None = None, status: str | None = None
) -> list[ApprovalRecord]:
    """列会话的审批行（只读，按插入序 = 创建顺序）；kind/status 给了就过滤。

    排序用 rowid 不用 id：审批 id 是随机 hex，同一秒创建的两张卡按 id 排序
    顺序不定；rowid 才是确定的创建顺序。
    """
    sql = "SELECT * FROM approvals WHERE conversation_id = ?"
    params: list[str] = [cid]
    if kind is not None:
        sql += " AND kind = ?"
        params.append(kind)
    if status is not None:
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY created_at ASC, rowid ASC"
    connection = _connect(root)
    try:
        rows = connection.execute(sql, tuple(params)).fetchall()
    finally:
        connection.close()
    return [_to_approval(row) for row in rows]


def _conversation_by_job(connection: sqlite3.Connection, job_id: str) -> sqlite3.Row | None:
    """按 job_id 反查未归档会话（09 §1 job_id=训练主 Job）；多行时取最近更新的一个。"""
    return connection.execute(
        "SELECT * FROM conversations WHERE job_id = ? AND archived_at IS NULL"
        " ORDER BY updated_at DESC, id DESC LIMIT 1",
        (job_id,),
    ).fetchone()


def archive_project_conversations(
    root: Path, project: str, trash_id: str, archived_at: str
) -> int:
    """把指定工程尚未归档的会话标为已归档，绑定 trash_id。"""
    if not store_path(root).is_file():
        return 0
    return _write(
        root,
        "UPDATE conversations SET archived_at = ?, trash_id = ?"
        " WHERE project = ? AND archived_at IS NULL",
        (archived_at, trash_id, project),
    )


def restore_project_conversations(root: Path, trash_id: str) -> int:
    """按 trash_id 恢复归档会话。"""
    if not store_path(root).is_file():
        return 0
    return _write(
        root,
        "UPDATE conversations SET archived_at = NULL, trash_id = NULL WHERE trash_id = ?",
        (trash_id,),
    )


def mark_project_conversations_purged(root: Path, trash_id: str) -> int:
    """彻底删除回收站时解除 trash_id 绑定，保留 archived_at 防止同 slug 复活。"""
    if not store_path(root).is_file():
        return 0
    return _write(
        root,
        "UPDATE conversations SET trash_id = NULL WHERE trash_id = ?",
        (trash_id,),
    )


def _job_stage_reported(connection: sqlite3.Connection, cid: str, job_id: str, status: str) -> bool:
    """(job_id, status) 去重（08 §7 #1：终态回填幂等）——stage 消息的 note 以该前缀开头。"""
    row = connection.execute(
        "SELECT 1 FROM messages WHERE conversation_id = ? AND type = 'stage'"
        " AND content_json LIKE ? LIMIT 1",
        (cid, f'%{job_id} {status}:%'),
    ).fetchone()
    return row is not None


def _find_deploy_card_in_tx(
    connection: sqlite3.Connection, cid: str, scope_key: str
) -> ApprovalRecord | None:
    rows = connection.execute(
        "SELECT * FROM approvals WHERE conversation_id = ? AND kind = ?"
        " AND status IN ('pending', 'approved') ORDER BY created_at ASC, rowid ASC",
        (cid, ApprovalKind.DEPLOY.value),
    ).fetchall()
    for row in rows:
        record = _to_approval(row)
        if record.payload.get("scope_key") == scope_key:
            return record
    return None


def _find_deploy_card(root: Path, cid: str, scope_key: str) -> ApprovalRecord | None:
    """事务外只读查重，避免存在卡片时仍执行慢预检。"""
    connection = _connect(root)
    try:
        return _find_deploy_card_in_tx(connection, cid, scope_key)
    finally:
        connection.close()


def _insert_deploy_card_locked(
    root: Path,
    cid: str,
    scope_key: str,
    prepared: tuple[str, ApprovalKind, dict[str, Any], list[str]],
    payload: dict[str, Any],
    *,
    expires_at: str,
) -> ApprovalRecord:
    """在 BEGIN IMMEDIATE 写事务内再次查重并插入 deploy 审批卡，防并发重复插卡。"""
    now = _now()
    with _transaction(root) as tx_conn:
        existing = _find_deploy_card_in_tx(tx_conn, cid, scope_key)
        if existing is not None:
            return existing
        return _insert_approval_in_tx(
            tx_conn, cid, prepared, payload, expires_at=expires_at, actor="planner", now=now
        )


def _record_job_terminal_stage(
    root: Path,
    job_id: str,
    status: str,
    summary: str,
    refs: list[str] | None,
) -> tuple[str, str, str | None, bool, dict[str, Any] | None] | None:
    """在 BEGIN IMMEDIATE 写事务内幂等写入 Job 终态 stage 消息与事件。"""
    message: dict[str, Any] | None = None
    with _transaction(root) as connection:
        row = _conversation_by_job(connection, job_id)
        if row is None:
            return None
        cid = str(row["id"])
        state = str(row["state"])
        project_raw = row["project"]
        project = None if project_raw is None else str(project_raw)
        reported = _job_stage_reported(connection, cid, job_id, status)
        if not reported:
            note = f"{job_id} {status}: {summary}".strip()
            if status == "failed" and state == ConversationState.RUNNING.value:
                note += "（needs_diagnose：等待只读诊断回话后再迁移）"
            content = StageContent(
                stage=ConversationStage(str(row["stage"])),
                from_state=ConversationState(state),
                to_state=ConversationState(state),
                note=note[:STAGE_NOTE_MAX],
            )
            refs_list = _validate_refs(refs)
            now = _now()
            content_dict: dict[str, Any] = content.model_dump(mode="json")
            seq = _insert_message(
                connection,
                cid,
                MessageRole.SYSTEM.value,
                MessageType.STAGE.value,
                json.dumps(content_dict, ensure_ascii=False),
                json.dumps(refs_list, ensure_ascii=False) if refs_list else None,
                now,
            )
            message = {
                "seq": seq,
                "role": MessageRole.SYSTEM.value,
                "type": MessageType.STAGE.value,
                "content": content_dict,
                "refs": refs_list,
                "ts": now,
            }
            _insert_event(
                connection, cid, EVENT_MESSAGE_APPENDED, state, state, "system", None, message, now
            )
            connection.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, cid))
    return cid, state, project, reported, message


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


def conversation_snapshot(
    root: Path, cid: str, since_seq: int = 0
) -> tuple[Conversation, list[dict[str, Any]], list[ApprovalRecord], int]:
    """单事务只读快照：原子读取会话行、增量消息、审批列表与最新事件游标。"""
    connection = _connect(root)
    try:
        connection.execute("BEGIN")
        conv_row = _conversation_row(connection, cid)
        msg_rows = connection.execute(
            "SELECT * FROM messages WHERE conversation_id = ? AND seq > ? ORDER BY seq ASC",
            (cid, since_seq),
        ).fetchall()
        apr_rows = connection.execute(
            "SELECT * FROM approvals WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
            (cid,),
        ).fetchall()
        seq_row = connection.execute(
            "SELECT COALESCE(MAX(seq), 0) AS latest FROM chat_events WHERE conversation_id = ?",
            (cid,),
        ).fetchone()
    finally:
        if connection.in_transaction:
            with suppress(sqlite3.Error):
                connection.execute("ROLLBACK")
        connection.close()
    conversation = _to_conversation(conv_row)
    views = [MessageView.model_validate(_message_protocol(row)) for row in msg_rows]
    messages = [view.model_dump(mode="json") for view in views]
    approvals = [_to_approval(row) for row in apr_rows]
    latest_seq = int(seq_row["latest"]) if seq_row is not None else 0
    return conversation, messages, approvals, latest_seq
