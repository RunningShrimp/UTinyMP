"""会话域契约骨架：枚举、SSE 事件名、状态迁移表、协议模型与纯校验辅助。

本模块零 IO、零数据库依赖、不反向引用 _chat_store 或 chat，是会话域 DAG 的叶节点。
各集合、形状的唯一出处是 docs/design/agent-workflow/09-contracts.md：
§2 content 形状、§7 错误码 30/31/32、§8 迁移表；findings 形状引用 05-ops.md §4。
改契约先改 09，再同步这里与 tests/test_chat_contract.py。
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from ftflow.core.errors import EXIT_INVALID_STATE, FtwError
from ftflow.core.paths import PROJECT_NAME_PATTERN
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

# 建会话没有「来自哪个状态」，用 FROM_NONE 占位（from_state 列 NOT NULL），同 jobs.FROM_NONE。
FROM_NONE = "none"
# 标题缺省取首条输入前 40 字（09 §1 conversations.title 列注释）。
TITLE_FROM_INPUT = 40
# stage 消息 note 上限（09 §2 StageContent）。
STAGE_NOTE_MAX = 200
# approval 消息 summary 上限（09 §2 ApprovalContent）。
APPROVAL_SUMMARY_MAX_CHARS = 200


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


# 审批状态与决策方（09 §1 approvals CHECK 的值；dict 形状同时给 mypy 收窄到 Literal）。
ApprovalStatus = Literal["pending", "approved", "rejected", "expired"]
DECIDED_BY_VALUES: dict[str, Literal["human", "cli", "gui"]] = {
    "human": "human",
    "cli": "cli",
    "gui": "gui",
}
# 审批决策 → approvals.status（09 §3 决策请求体）。
DECISION_STATUS: dict[str, ApprovalStatus] = {"approve": "approved", "reject": "rejected"}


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
