"""会话域：契约骨架（枚举/SSE 事件名/状态迁移表/协议模型）+ ChatManager（chat.db 单写入口）。

契约部分只定义枚举与纯校验；ChatManager（本模块后半的函数集合，root 首参同 jobs.py）
是 chat.db 的唯一读写入口（T-M1-08 / ADR-0014），范式照抄 core/jobs.py：
isolation_level=None + BEGIN IMMEDIATE 写事务、条件 UPDATE 看 rowcount、
每操作短连接、busy_timeout=5000、WAL。各集合、形状与 DDL 的唯一出处是
docs/design/agent-workflow/09-contracts.md：§1 DDL（逐字落地）、§2 content 形状、
§7 错误码 30/31/32、§8 迁移表；findings 形状引用 05-ops.md §4。
改契约先改 09，再同步这里与 tests/test_chat_contract.py。
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from ftflow.core import runner, sqlite_store
from ftflow.core.errors import (
    EXIT_APPROVAL_DECIDED,
    EXIT_CONFIG,
    EXIT_CONVERSATION_NOT_FOUND,
    EXIT_INVALID_STATE,
    FtwError,
)
from ftflow.core.paths import PROJECT_NAME_PATTERN, assert_no_symlink_chain
from ftflow.core.spec import Strict

# 会话 ID 规范（与 agent/tools.py 同式，叶定义放 core 避免反向依赖）。
CID_PATTERN = r"^conv-\d{8}-\d{6}-[0-9a-f]{4}$"
JOB_ID_PATTERN = r"^[A-Za-z0-9._-]{1,64}$"
_REPORT_REF_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")
TARGET_ALIAS_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_TARGET_ALIAS_RE = TARGET_ALIAS_RE
CARD_PAYLOAD_MAX_KEYS = 32
CARD_PAYLOAD_MAX_DEPTH = 4
CARD_PAYLOAD_MAX_BYTES = 16_384
CARD_PAYLOAD_MAX_NODES = 256


class ConversationState(StrEnum):
    """会话状态（09 §1 conversations.state CHECK，逐字一致）。"""

    DRAFTING = "drafting"
    CLARIFYING = "clarifying"
    BRIEFING = "briefing"
    APPROVED = "approved"
    STAGING = "staging"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


# 消息只读守卫：仅 cancelled 拒绝新消息；done/failed 放行以便 #14/#13 续迭代或补输入。
MESSAGE_CLOSED_STATES = frozenset({ConversationState.CANCELLED})
# SSE 终态收流集（done/failed/cancelled 发出终态帧即关闭流）。
STREAM_TERMINAL_STATES = frozenset(
    {ConversationState.DONE, ConversationState.FAILED, ConversationState.CANCELLED}
)
# 向后兼容别名：保持既有引用（如 SSE 终态判断）不变。
TERMINAL_STATES = STREAM_TERMINAL_STATES


class ConversationStage(StrEnum):
    """会话所处工作阶段（09 §1 conversations.stage CHECK）。"""

    CLARIFY = "clarify"
    DATA = "data"
    SELECT = "select"
    CODEGEN = "codegen"
    OPS = "ops"


class MessageRole(StrEnum):
    """消息角色（09 §1 messages.role CHECK）。"""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    SYSTEM = "system"
    APPROVAL = "approval"


class MessageType(StrEnum):
    """消息内容类型，决定 content 的形状（09 §1 messages.type CHECK、§2 表）。"""

    TEXT = "text"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    APPROVAL = "approval"
    STAGE = "stage"
    ERROR = "error"
    TRAIN_REPORT = "train_report"


class ApprovalKind(StrEnum):
    """审批卡片种类（09 §1 approvals.kind CHECK）。"""

    BRIEF = "brief"
    COLLECT = "collect"
    SPLIT = "split"
    DEPLOY = "deploy"
    CODE = "code"
    HEAL = "heal"


# SSE 事件名（09 §1 chat_events.event CHECK；帧格式见 09 §6）。
EVENT_STATE_CHANGED = "chat.state.changed"
EVENT_MESSAGE_APPENDED = "chat.message.appended"
EVENT_APPROVAL_REQUESTED = "chat.approval.requested"
EVENT_STAGE_ENTERED = "chat.stage.entered"

# 合法状态迁移（09 §8 #2~#13 + ADR-0031 #14，共 14 条非创建迁移——含 #2b 一次给全五项直达 briefing；
# ∅ → drafting 属创建，归 ChatManager）。
# 只有 ChatManager 能迁移状态（REQ-M1-001）；非法迁移抛码 31，见 validate_transition。
LEGAL_TRANSITIONS: frozenset[tuple[str, str]] = frozenset({
    (ConversationState.DRAFTING, ConversationState.CLARIFYING),   # #2 task.analyze 出缺口
    (ConversationState.DRAFTING, ConversationState.BRIEFING),     # #2b 一次给全五项直达 briefing
    (ConversationState.CLARIFYING, ConversationState.BRIEFING),   # #3 必填五项齐
    (ConversationState.BRIEFING, ConversationState.CLARIFYING),   # #4 审批 reject / 改需求
    (ConversationState.BRIEFING, ConversationState.APPROVED),     # #5 审批 approve
    (ConversationState.APPROVED, ConversationState.STAGING),      # #6 简报审批通过并落工程
    (ConversationState.STAGING, ConversationState.BRIEFING),      # #7 阶段产物被拒
    (ConversationState.STAGING, ConversationState.RUNNING),       # #8 train.deploy 起 Job 成功
    (ConversationState.RUNNING, ConversationState.DONE),          # #9 Job succeeded
    (ConversationState.RUNNING, ConversationState.FAILED),        # #10 Job failed 且诊断已回话
    (ConversationState.RUNNING, ConversationState.CANCELLED),     # #11 train.stop（R1 唯一出口）
    (ConversationState.CLARIFYING, ConversationState.CANCELLED),  # #12 用户显式放弃
    (ConversationState.FAILED, ConversationState.CLARIFYING),     # #13 用户补充输入
    (ConversationState.DONE, ConversationState.CLARIFYING),       # #14 显式重开新迭代
})


def validate_transition(from_state: str, to_state: str) -> None:
    """非法迁移抛码 31（EXIT_INVALID_STATE），message 带起止状态。

    接受 StrEnum 成员或裸字符串（DB 读出的就是字符串，两者可混用）。
    """
    if (from_state, to_state) not in LEGAL_TRANSITIONS:
        raise FtwError(
            f"会话状态不允许该迁移：{from_state} → {to_state}",
            code=EXIT_INVALID_STATE,
            hint="按状态机推进",
        )


class FindingEvidence(Strict):
    """一条证据定位：日志/状态文件路径 + 行号 + 原文摘录（05-ops §4）。"""

    path: str
    line: int
    text: str


class ActionTaken(Strict):
    """一次白名单内自愈的参数改动（batch_size/grad_accum/cutoff_len）。"""

    field: str
    before: int | float | str
    after: int | float | str


class Finding(Strict):
    """诊断结论条目，形状照 05-ops §4 findings.json（train_report 与 heal 复用）。

    §3.5 #5：结论必须带证据，无证据不出 finding，evidence 必填。
    """

    id: str
    signal: str
    severity: str
    evidence: list[FindingEvidence]
    conclusion: str
    action_taken: list[ActionTaken] = Field(default_factory=list)
    suggestion: str | None = None
    at: str  # ISO 时间文本，与 DDL「时间一律 ISO 秒级文本」同口径


DeepLinkView = Literal["home", "workspace", "playground", "chat", "doctor"]
DeepLinkStep = Literal["step-1", "step-2", "step-3", "step-4", "step-5"]
DeepLinkSubview = Literal[
    "data_lab",
    "synth",
    "public_hub",
    "model_config",
    "recommend",
    "eval",
    "export",
    "code",
    "logs",
    "series",
]
CardActionKind = Literal["send_message", "deep_link", "open_upload", "reopen"]
ChatCardKind = Literal[
    "upload_data",
    "data_branch",
    "selector_summary",
    "target_picker",
    "post_train",
    "export_summary",
    "eval_summary",
    "playground_status",
    "logs_excerpt",
    "diagnose_summary",
]


def _validate_payload_node(value: Any, depth: int, counter: list[int]) -> None:
    counter[0] += 1
    if counter[0] > CARD_PAYLOAD_MAX_NODES:
        raise ValueError(f"payload 节点总数超过上限 {CARD_PAYLOAD_MAX_NODES}")
    if isinstance(value, dict):
        if depth > CARD_PAYLOAD_MAX_DEPTH:
            raise ValueError(f"payload 嵌套深度超过上限 {CARD_PAYLOAD_MAX_DEPTH}")
        if len(value) > CARD_PAYLOAD_MAX_KEYS:
            raise ValueError(f"payload 键数量超过上限 {CARD_PAYLOAD_MAX_KEYS}")
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("卡片 payload 字典键必须是字符串")
            _validate_payload_node(child, depth + 1, counter)
    elif isinstance(value, (list, tuple)):
        if depth > CARD_PAYLOAD_MAX_DEPTH:
            raise ValueError(f"payload 嵌套深度超过上限 {CARD_PAYLOAD_MAX_DEPTH}")
        for child in value:
            _validate_payload_node(child, depth + 1, counter)


def _validate_card_payload(payload: dict[str, Any]) -> dict[str, Any]:
    _validate_payload_node(payload, 1, [0])
    try:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"payload 必须是合法 JSON 对象：{exc}") from exc
    if len(encoded) > CARD_PAYLOAD_MAX_BYTES:
        raise ValueError(f"payload 序列化体积超过上限 {CARD_PAYLOAD_MAX_BYTES} 字节")
    return payload


class DeepLink(Strict):
    """站内延迟深链（ADR-0031）：严控枚举与相对路径，杜绝外链与路径穿越。"""

    view: DeepLinkView
    project: str | None = None
    step: DeepLinkStep | None = None
    subview: DeepLinkSubview | None = None
    job_id: str | None = Field(default=None, max_length=64, pattern=JOB_ID_PATTERN)
    report_ref: str | None = Field(default=None, max_length=256)
    label: str | None = Field(default=None, max_length=40)

    @field_validator("project")
    @classmethod
    def _validate_project(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not PROJECT_NAME_PATTERN.fullmatch(value):
            raise ValueError(f"project 名不合法：{value!r}")
        return value

    @field_validator("report_ref")
    @classmethod
    def _validate_report_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _REPORT_REF_RE.fullmatch(value) or any(
            seg in (".", "..") for seg in value.split("/")
        ):
            raise ValueError(f"report_ref 必须是安全的相对路径：{value!r}")
        return value


class CardAction(Strict):
    """嵌入卡片动作按钮（ADR-0031）：cross-field 校验必填载荷。"""

    id: str = Field(min_length=1, max_length=48)
    label: str = Field(min_length=1, max_length=24)
    kind: CardActionKind
    text: str | None = Field(default=None, max_length=500)
    link: DeepLink | None = None

    @model_validator(mode="after")
    def _validate_action_target(self) -> CardAction:
        if self.kind == "send_message" and (self.text is None or not self.text.strip()):
            raise ValueError("kind=send_message 时必须提供非空 text")
        if self.kind == "deep_link" and self.link is None:
            raise ValueError("kind=deep_link 时必须提供 link")
        return self


class ChatCard(Strict):
    """结构化嵌入卡片（ADR-0031）：零 DDL 挂载在 TextContent.cards 上。"""

    kind: ChatCardKind
    title: str = Field(min_length=1, max_length=80)
    summary: str = Field(default="", max_length=300)
    payload: dict[str, Any] = Field(default_factory=dict)
    actions: list[CardAction] = Field(default_factory=list, max_length=8)
    links: list[DeepLink] = Field(default_factory=list, max_length=8)

    @field_validator("payload")
    @classmethod
    def _check_payload(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_card_payload(value)


class TextContent(Strict):
    """text：纯文本消息体（09 §2），可选挂载 M2-C 嵌入卡片与深链（ADR-0031）。"""

    text: str = Field(min_length=1, max_length=8000)
    cards: list[ChatCard] | None = Field(default=None, max_length=8)
    links: list[DeepLink] | None = Field(default=None, max_length=12)

    @model_serializer(mode="wrap")
    def _omit_none_extensions(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        for key in ("cards", "links"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ToolCallContent(Strict):
    """tool_call：planner 发起的结构化工具调用，与 tool_result 成对出现（01 §3.2）。"""

    call_id: str = Field(min_length=1, max_length=64)
    name: str  # 09 §4 注册表里的工具名
    params: dict[str, Any]


class ToolResultContent(Strict):
    """tool_result：工具回执；完整载荷落盘，消息只带摘要 + refs 证据路径（01 §3.2）。"""

    call_id: str = Field(min_length=1, max_length=64)
    ok: bool
    summary: str = Field(max_length=500)
    job_id: str | None = None
    exit_code: int | None = None


class ApprovalContent(Strict):
    """approval：审批卡片消息体；payload 字段表见 09 §3。"""

    approval_id: str
    kind: ApprovalKind
    summary: str = Field(max_length=200)
    diff_ref: str | None = None
    expires_at: str  # ISO 时间文本


class StageContent(Strict):
    """stage：阶段进入 / Job 事件回填的消息体（supervisor → core，T-M1-13）。"""

    stage: ConversationStage
    from_state: ConversationState | None = None
    to_state: ConversationState
    note: str | None = Field(default=None, max_length=200)


class ErrorContent(Strict):
    """error：工具失败 / 异常路径落的消息体，code 取 09 §7 错误码。"""

    code: int
    message: str = Field(max_length=500)
    retryable: bool
    hint: str | None = None


ButtonLabel = Annotated[str, StringConstraints(max_length=20)]


class TrainReportContent(Strict):
    """train_report：Job 终态回填（05-ops §5：关键数字 + 证据路径 + 建议按钮）。"""

    status: Literal["succeeded", "failed"]
    elapsed_s: float | None = None
    epochs: int | None = None
    final_loss: float | None = None
    eval_loss: float | None = None
    vram_peak_mib: int | None = None
    tokens_per_s: float | None = None
    findings: list[Finding] = Field(default_factory=list)
    evidence: list[str]  # 相对工作区路径（reports/summary.json 等）
    buttons: list[ButtonLabel]
    links: list[DeepLink] | None = Field(default=None, max_length=12)

    @model_serializer(mode="wrap")
    def _omit_none_links(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if data.get("links") is None:
            data.pop("links", None)
        return data


Content = (
    TextContent
    | ToolCallContent
    | ToolResultContent
    | ApprovalContent
    | StageContent
    | ErrorContent
    | TrainReportContent
)

# type → content 形状（09 §2 表在代码里的唯一实现处，MessageView 用它做跨字段校验）。
CONTENT_MODELS: dict[MessageType, type[Content]] = {
    MessageType.TEXT: TextContent,
    MessageType.TOOL_CALL: ToolCallContent,
    MessageType.TOOL_RESULT: ToolResultContent,
    MessageType.APPROVAL: ApprovalContent,
    MessageType.STAGE: StageContent,
    MessageType.ERROR: ErrorContent,
    MessageType.TRAIN_REPORT: TrainReportContent,
}


class MessageView(Strict):
    """消息协议视图（09 §2）：Repository 按 messages 行拼装，非存储视图。"""

    seq: int
    role: MessageRole
    type: MessageType
    content: Content
    refs: list[str] = Field(default_factory=list)
    ts: str  # ISO 时间文本

    @model_validator(mode="after")
    def _content_matches_type(self) -> MessageView:
        expected = CONTENT_MODELS[self.type]
        if type(self.content) is not expected:
            raise ValueError(
                f"type={self.type.value} 的 content 应为 {expected.__name__}，"
                f"得到 {type(self.content).__name__}"
            )
        return self


class ApprovalRecord(Strict):
    """审批行协议视图（09 §1 approvals 表；payload 字段表见 09 §3）。"""

    approval_id: str
    conversation_id: str
    kind: ApprovalKind
    payload: dict[str, Any]
    status: Literal["pending", "approved", "rejected", "expired"] = "pending"
    expires_at: str | None = None
    created_at: str
    decided_at: str | None = None
    decided_by: Literal["human", "cli", "gui"] = "human"


# ---------------------------------------------------------------------------
# ChatManager：chat.db 单写入口（T-M1-08 / ADR-0014）。
#
# 范式照抄 core/jobs.py：isolation_level=None + BEGIN IMMEDIATE 写事务、条件 UPDATE
# 看 rowcount（并发下只有一个执行者能改到状态）、每操作短连接、busy_timeout=5000、
# WAL。messages.seq 与 chat_events.seq 是两个独立计数器（09 §6），都在同一写事务内
# COALESCE(MAX(seq),0)+1 分配——BEGIN IMMEDIATE 把写串行化，并发下不出重复与空洞。
# ---------------------------------------------------------------------------

# Job 终态回填（T-M1-13）：core 不 import agent——组合根经 register_job_listener
# 注册回调（如 agent.planner.on_job_terminal），on_job_terminal 落库后逐个调用。
# 监听器异常一律吞掉并记日志，不得影响已落库的 stage 行与策略（§3.4 #3）。
JobListener = Callable[[Path, str, str, str], None]
_JOB_LISTENERS: list[JobListener] = []

# on_job_terminal 的确定性策略常量（09 §3 deploy payload / 09 §8 #6 的 M1 口径）。
DEPLOY_EXPIRES_MINUTES = 30
STAGE_NOTE_MAX = 200
# approval 消息 summary 上限（09 §2 ApprovalContent）。
APPROVAL_SUMMARY_MAX_CHARS = 200

logger = logging.getLogger(__name__)


RemoteDeployPreflight = Callable[[Path, str, str], list[dict[str, Any]]]
_REMOTE_DEPLOY_PREFLIGHT: RemoteDeployPreflight | None = None


def register_job_listener(fn: JobListener) -> None:
    """注册 Job 终态回调：fn(root, cid, job_id, status)；组合根装配，核心不反向依赖。"""
    if fn not in _JOB_LISTENERS:
        _JOB_LISTENERS.append(fn)


def register_remote_deploy_preflight(fn: RemoteDeployPreflight | None) -> None:
    """注册远端部署预检器（单槽位，组合根幂等覆写；核心不反向依赖 deploy）。"""
    global _REMOTE_DEPLOY_PREFLIGHT
    _REMOTE_DEPLOY_PREFLIGHT = fn


def _notify_job_listeners(root: Path, cid: str, job_id: str, status: str) -> None:
    for fn in _JOB_LISTENERS:
        try:
            fn(root, cid, job_id, status)
        except Exception:  # 监听器故障只记日志：终态回填的主流程不能被拖垮
            logger.warning("job 终态监听器执行失败：%s %s %s", cid, job_id, status, exc_info=True)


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

# 建会话没有「来自哪个状态」，用 FROM_NONE 占位（from_state 列 NOT NULL），同 jobs.FROM_NONE。
FROM_NONE = "none"

# 标题缺省取首条输入前 40 字（09 §1 conversations.title 列注释）。
TITLE_FROM_INPUT = 40

# 审批状态与决策方（09 §1 approvals CHECK 的值；dict 形状同时给 mypy 收窄到 Literal）。
ApprovalStatus = Literal["pending", "approved", "rejected", "expired"]
DECIDED_BY_VALUES: dict[str, Literal["human", "cli", "gui"]] = {
    "human": "human",
    "cli": "cli",
    "gui": "gui",
}
# 审批决策 → approvals.status（09 §3 决策请求体）。
DECISION_STATUS: dict[str, ApprovalStatus] = {"approve": "approved", "reject": "rejected"}


@dataclass(frozen=True)
class Conversation:
    """conversations 行的只读视图（09 §1）。"""

    id: str
    title: str
    state: str
    stage: str
    project: str | None
    job_id: str | None
    brief: dict[str, Any] | None
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "state": self.state,
            "stage": self.stage,
            "project": self.project,
            "job_id": self.job_id,
            "brief": self.brief,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def store_path(root: Path) -> Path:
    return root / "state" / "chat.db"


def next_conversation_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"conv-{stamp}-{uuid.uuid4().hex[:4]}"


def next_approval_id() -> str:
    return f"apr-{uuid.uuid4().hex[:8]}"


def ensure_message_open(conversation: Conversation) -> None:
    """消息写入守卫：cancelled 拒绝新消息（码 31）；done/failed 允许继续输入（09 §8 #14/#13）。"""
    if conversation.state in MESSAGE_CLOSED_STATES:
        raise FtwError(
            f"会话已进入终态（{conversation.state}），不再接受新消息",
            code=EXIT_INVALID_STATE,
            hint="新建会话继续，或查看本会话的历史记录",
        )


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


def _validate_role(role: str) -> str:
    try:
        return MessageRole(role).value
    except ValueError:
        raise FtwError(
            f"消息角色不合法：{role!r}", hint="role 枚举见 09 §1 messages.role CHECK"
        ) from None


def _validate_content(msg_type: str, content: Any) -> tuple[str, dict[str, Any]]:
    """content 必须匹配 type 的形状（09 §2 表在 CONTENT_MODELS 里的唯一实现处）。

    返回 (规范化的 type 值, 规范化后的 content 字典)。
    """
    try:
        type_value = MessageType(msg_type).value
    except ValueError:
        raise FtwError(
            f"消息类型不合法：{msg_type!r}", hint="type 枚举见 09 §1 messages.type CHECK"
        ) from None
    try:
        validated = CONTENT_MODELS[MessageType(msg_type)].model_validate(content)
    except ValidationError as exc:
        raise FtwError(
            f"content 与 type={type_value} 不匹配：{exc.errors()[0]['msg']}",
            hint="content 形状表见 09 §2",
        ) from exc
    dumped: dict[str, Any] = validated.model_dump(mode="json")
    return type_value, dumped


def _validate_refs(refs: list[str] | None) -> list[str]:
    if refs is None:
        return []
    if isinstance(refs, list) and all(isinstance(item, str) for item in refs):
        return refs
    raise FtwError("refs 必须是字符串列表", hint="refs_json 存相对工作区路径列表（09 §1）")


def _resolve_actor(role: str, actor: str | None) -> str:
    """actor 缺省按角色推导：用户消息是人，其余（assistant/tool_*）归 planner。"""
    if actor is not None:
        return actor
    return "human" if role == MessageRole.USER.value else "planner"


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


def _is_expired(expires_at: str | None, now: datetime) -> bool:
    if not expires_at:
        return False
    try:
        deadline = datetime.fromisoformat(expires_at)
    except ValueError:
        # 失败关闭：坏时间戳不能变成永不过期，否则审批门可被篡改的库行绕过。
        return True
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC)  # 无时区的按 UTC（库内时间一律 ISO 文本）
    return deadline <= now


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


def _prepare_approval_content(
    kind: str,
    payload: dict[str, Any],
    summary: str,
    expires_at: str,
    diff_ref: str | None,
) -> tuple[str, ApprovalKind, dict[str, Any], list[str]]:
    try:
        approval_kind = ApprovalKind(kind)
    except ValueError:
        raise FtwError(
            f"审批种类不合法：{kind!r}", hint="kind 枚举见 09 §1 approvals.kind CHECK"
        ) from None
    if not isinstance(payload, dict):
        raise FtwError("审批 payload 必须是对象", hint="payload 字段表见 09 §3")
    approval_id = next_approval_id()
    try:
        content = ApprovalContent(
            approval_id=approval_id,
            kind=approval_kind,
            summary=summary,
            diff_ref=diff_ref,
            expires_at=expires_at,
        )
    except ValidationError as exc:
        raise FtwError(
            f"审批卡片字段不合法：{exc.errors()[0]['msg']}", hint="卡片 content 形状见 09 §2"
        ) from exc
    refs = [diff_ref] if diff_ref else []
    return approval_id, approval_kind, content.model_dump(mode="json"), refs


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


def _validate_decision_inputs(
    decision: str, decided_by: str, payload_updates: Mapping[str, Any] | None
) -> tuple[ApprovalStatus, Literal["human", "cli", "gui"]]:
    if decision not in DECISION_STATUS:
        raise FtwError(f"决策不合法：{decision!r}", hint="decision 只接受 approve / reject")
    decided = DECIDED_BY_VALUES.get(decided_by)
    if decided is None:
        raise FtwError(f"决策方不合法：{decided_by!r}", hint="decided_by 枚举见 09 §1 CHECK")
    if payload_updates is not None and not isinstance(payload_updates, Mapping):
        raise FtwError("payload_updates 必须是映射对象", hint="传入键值字典")
    return DECISION_STATUS[decision], decided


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
            "SELECT id, expires_at FROM approvals WHERE status = 'pending'"
        ).fetchall()
        expired = [str(row["id"]) for row in rows if _is_expired(row["expires_at"], now)]
        for approval_id in expired:
            connection.execute(
                "UPDATE approvals SET status = 'expired' WHERE id = ?", (approval_id,)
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


def deploy_preflight_payload(root: Path, project: str) -> list[dict[str, Any]]:
    """deploy 卡片的预检六项（09 §3；M1 口径：METHOD/ENGINE/GPU 真查，其余标 n/a）。

    n/a 项 ok=None：既不是过也不是不过，发布门禁仍由 ftflow audit/verify 把关
    （08 §5 #1/#2 的占位策略）。
    """
    na = {
        "SPEC": "Spec 校验由生成器与 ftflow verify 把关",
        "DATA": "数据版本由 run_import 登记口径保证",
        "IMAGE": "host 模式不校验镜像（runtime.mode=container 时由 start_detached 校验）",
    }
    entries: list[dict[str, Any]] = [
        {"code": code, "ok": None, "message": f"n/a：M1 未检查（{why}）", "hint": ""}
        for code, why in na.items()
    ]
    try:
        checks = runner.preflight(root / "projects" / project)
    except FtwError:
        checks = []
    by_code: dict[str, runner.Check] = {}
    for check in checks:
        by_code.setdefault(check.code, check)
    for code in ("METHOD", "ENGINE", "ENGINE_MISMATCH", "NO_ENGINE", "NO_GPU"):
        found = by_code.get(code)
        if found is None:
            continue
        entries.append(
            {"code": found.code, "ok": found.ok, "message": found.message, "hint": found.hint}
        )
    return entries


_deploy_preflight_payload = deploy_preflight_payload


def read_project_target(root: Path, project: str) -> str:
    """安全读取 projects/<project>/project.yaml 的 training.target；异常/非法一律回退 local。"""
    if not PROJECT_NAME_PATTERN.fullmatch(project):
        return "local"
    manifest = root / "projects" / project / "project.yaml"
    try:
        assert_no_symlink_chain(manifest, root)
        if not manifest.is_file():
            return "local"
        loaded = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError, FtwError):
        return "local"
    if not isinstance(loaded, dict):
        return "local"
    training = loaded.get("training")
    if not isinstance(training, dict):
        return "local"
    raw = training.get("target")
    if not isinstance(raw, str):
        return "local"
    target = raw.strip()
    if (
        not target
        or target in {".", ".."}
        or ".." in target
        or not TARGET_ALIAS_RE.fullmatch(target)
    ):
        return "local"
    return target


_read_project_target = read_project_target


def _remote_deploy_preflight_payload(
    root: Path, project: str, target: str
) -> list[dict[str, Any]]:
    """远端 deploy 卡片预检：经单槽位回调执行；未注册或 FtwError 均不中断终态回填。"""
    hook = _REMOTE_DEPLOY_PREFLIGHT
    if hook is None:
        return [
            {
                "code": "REMOTE_PREFLIGHT",
                "ok": None,
                "message": f"n/a：未注册远端预检器（target={target}）",
                "hint": "由组合根注入 register_remote_deploy_preflight 后再校验远端环境",
            }
        ]
    try:
        return hook(root, project, target)
    except FtwError as exc:
        return [
            {
                "code": "REMOTE_PREFLIGHT",
                "ok": False,
                "message": exc.message,
                "hint": exc.hint or "",
            }
        ]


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


def _create_deploy_card(root: Path, cid: str, project: str) -> ApprovalRecord:
    """构建 Job 成功后自动出 kind=deploy 起训卡片（T-M1-13 / ADR-0031）。

    幂等：同一工程与目标已有 pending/approved 的 deploy 卡时直接复用。慢预检在事务外
    计算，写事务内再次查重防并发重复插卡。
    """
    target = read_project_target(root, project)
    scope_key = f"deploy:{project}:{target}"
    connection = connect(root)
    try:
        existing = _find_deploy_card_in_tx(connection, cid, scope_key)
    finally:
        connection.close()
    if existing is not None:
        return existing
    expires_at = (
        datetime.now(UTC) + timedelta(minutes=DEPLOY_EXPIRES_MINUTES)
    ).isoformat(timespec="seconds")
    preflight = (
        deploy_preflight_payload(root, project)
        if target == "local"
        else _remote_deploy_preflight_payload(root, project, target)
    )
    payload = {
        "project": project,
        "target": target,
        "preflight": preflight,
        "scope_key": scope_key,
    }
    where = "本机" if target == "local" else f"远端 {target} "
    summary = f"构建成功：工程 {project} 就绪，批准后在{where}起训（target={target}）"
    prepared = _prepare_approval_content(
        ApprovalKind.DEPLOY.value,
        payload,
        summary[:APPROVAL_SUMMARY_MAX_CHARS],
        expires_at,
        f"projects/{project}/project.yaml",
    )
    now = _now()
    with _transaction(root) as tx_conn:
        existing = _find_deploy_card_in_tx(tx_conn, cid, scope_key)
        if existing is not None:
            return existing
        return _insert_approval_in_tx(
            tx_conn, cid, prepared, payload, expires_at=expires_at, actor="planner", now=now
        )


def on_job_terminal(
    root: Path,
    job_id: str,
    status: str,
    summary: str = "",
    refs: list[str] | None = None,
) -> dict[str, Any] | None:
    """Job 终态回填入口（T-M1-13）：写 stage 终态消息 + 确定性策略 + 监听器。

    策略（core 内的 M1 确定性规则，注释即裁决记录）：
    - state=staging 且 succeeded：构建 Job 完成 → 自动创建 kind=deploy 起训卡片；
    - state=running 且 failed：stage 消息 note 落 needs_diagnose 标记，**不迁移**——
      09 §8 #10 要求诊断结论先回话，迁移由 planner 监听器做完诊断后执行。
    迁移类副作用（running→done/failed/cancelled）不在这里做：组合根经
    register_job_listener 注册 planner 回调，core 不 import agent。
    """
    message: dict[str, Any] | None = None
    reported = False
    with _transaction(root) as connection:
        row = _conversation_by_job(connection, job_id)
        if row is None:
            return None
        cid = str(row["id"])
        state = str(row["state"])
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
    project = row["project"]
    if state == ConversationState.STAGING.value and status == "succeeded" and project:
        # 幂等补建：崩溃窗口内 stage 消息已提交但卡片未建时，重试在这里修复。
        _create_deploy_card(root, cid, str(project))
    if reported:
        # 消息已落库，不能重复追加；监听器也不重放，避免重复诊断/部署。
        return None
    _notify_job_listeners(root, cid, job_id, status)
    return message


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
