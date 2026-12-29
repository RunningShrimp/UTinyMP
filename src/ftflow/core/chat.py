"""会话域门面：契约与存储重导出 + Job 终态监听器/远端预检注册表与编排入口。

已按内聚职责拆分为两个无环子模块（对外公共 API 与兼容私有符号 100% 保留）：
- `_chat_models.py`：枚举、SSE 事件名、状态迁移表、Pydantic 模型与纯校验辅助。
- `_chat_store.py`：chat.db DDL、sqlite_store 连接/事务、CRUD、审批原子决策与快照查询。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import runner
from ftflow.core._chat_models import (
    _REPORT_REF_RE as _REPORT_REF_RE,
)
from ftflow.core._chat_models import (
    _TARGET_ALIAS_RE as _TARGET_ALIAS_RE,
)
from ftflow.core._chat_models import (
    APPROVAL_SUMMARY_MAX_CHARS as APPROVAL_SUMMARY_MAX_CHARS,
)
from ftflow.core._chat_models import CARD_PAYLOAD_MAX_BYTES as CARD_PAYLOAD_MAX_BYTES
from ftflow.core._chat_models import CARD_PAYLOAD_MAX_DEPTH as CARD_PAYLOAD_MAX_DEPTH
from ftflow.core._chat_models import CARD_PAYLOAD_MAX_KEYS as CARD_PAYLOAD_MAX_KEYS
from ftflow.core._chat_models import CARD_PAYLOAD_MAX_NODES as CARD_PAYLOAD_MAX_NODES
from ftflow.core._chat_models import CID_PATTERN as CID_PATTERN
from ftflow.core._chat_models import CONTENT_MODELS as CONTENT_MODELS
from ftflow.core._chat_models import DECIDED_BY_VALUES as DECIDED_BY_VALUES
from ftflow.core._chat_models import DECISION_STATUS as DECISION_STATUS
from ftflow.core._chat_models import EVENT_APPROVAL_REQUESTED as EVENT_APPROVAL_REQUESTED
from ftflow.core._chat_models import EVENT_MESSAGE_APPENDED as EVENT_MESSAGE_APPENDED
from ftflow.core._chat_models import EVENT_STAGE_ENTERED as EVENT_STAGE_ENTERED
from ftflow.core._chat_models import EVENT_STATE_CHANGED as EVENT_STATE_CHANGED
from ftflow.core._chat_models import FROM_NONE as FROM_NONE
from ftflow.core._chat_models import JOB_ID_PATTERN as JOB_ID_PATTERN
from ftflow.core._chat_models import LEGAL_TRANSITIONS as LEGAL_TRANSITIONS
from ftflow.core._chat_models import MESSAGE_CLOSED_STATES as MESSAGE_CLOSED_STATES
from ftflow.core._chat_models import STAGE_NOTE_MAX as STAGE_NOTE_MAX
from ftflow.core._chat_models import STREAM_TERMINAL_STATES as STREAM_TERMINAL_STATES
from ftflow.core._chat_models import TARGET_ALIAS_RE as TARGET_ALIAS_RE
from ftflow.core._chat_models import TERMINAL_STATES as TERMINAL_STATES
from ftflow.core._chat_models import TITLE_FROM_INPUT as TITLE_FROM_INPUT
from ftflow.core._chat_models import ActionTaken as ActionTaken
from ftflow.core._chat_models import ApprovalContent as ApprovalContent
from ftflow.core._chat_models import ApprovalKind as ApprovalKind
from ftflow.core._chat_models import ApprovalRecord as ApprovalRecord
from ftflow.core._chat_models import ApprovalStatus as ApprovalStatus
from ftflow.core._chat_models import ButtonLabel as ButtonLabel
from ftflow.core._chat_models import CardAction as CardAction
from ftflow.core._chat_models import CardActionKind as CardActionKind
from ftflow.core._chat_models import ChatCard as ChatCard
from ftflow.core._chat_models import ChatCardKind as ChatCardKind
from ftflow.core._chat_models import Content as Content
from ftflow.core._chat_models import Conversation as Conversation
from ftflow.core._chat_models import ConversationStage as ConversationStage
from ftflow.core._chat_models import ConversationState as ConversationState
from ftflow.core._chat_models import DeepLink as DeepLink
from ftflow.core._chat_models import DeepLinkStep as DeepLinkStep
from ftflow.core._chat_models import DeepLinkSubview as DeepLinkSubview
from ftflow.core._chat_models import DeepLinkView as DeepLinkView
from ftflow.core._chat_models import ErrorContent as ErrorContent
from ftflow.core._chat_models import Finding as Finding
from ftflow.core._chat_models import FindingEvidence as FindingEvidence
from ftflow.core._chat_models import MessageRole as MessageRole
from ftflow.core._chat_models import MessageType as MessageType
from ftflow.core._chat_models import MessageView as MessageView
from ftflow.core._chat_models import StageContent as StageContent
from ftflow.core._chat_models import TextContent as TextContent
from ftflow.core._chat_models import ToolCallContent as ToolCallContent
from ftflow.core._chat_models import ToolResultContent as ToolResultContent
from ftflow.core._chat_models import TrainReportContent as TrainReportContent
from ftflow.core._chat_models import _is_expired as _is_expired
from ftflow.core._chat_models import _now as _now
from ftflow.core._chat_models import _prepare_approval_content as _prepare_approval_content
from ftflow.core._chat_models import _resolve_actor as _resolve_actor
from ftflow.core._chat_models import _validate_card_payload as _validate_card_payload
from ftflow.core._chat_models import _validate_content as _validate_content
from ftflow.core._chat_models import _validate_decision_inputs as _validate_decision_inputs
from ftflow.core._chat_models import _validate_payload_node as _validate_payload_node
from ftflow.core._chat_models import _validate_refs as _validate_refs
from ftflow.core._chat_models import _validate_role as _validate_role
from ftflow.core._chat_models import ensure_message_open as ensure_message_open
from ftflow.core._chat_models import next_approval_id as next_approval_id
from ftflow.core._chat_models import next_conversation_id as next_conversation_id
from ftflow.core._chat_models import validate_transition as validate_transition
from ftflow.core._chat_store import APPROVALS_EXPIRES_INDEX_SCHEMA as APPROVALS_EXPIRES_INDEX_SCHEMA
from ftflow.core._chat_store import APPROVALS_INDEX_SCHEMA as APPROVALS_INDEX_SCHEMA
from ftflow.core._chat_store import APPROVALS_SCHEMA as APPROVALS_SCHEMA
from ftflow.core._chat_store import CHAT_EVENTS_INDEX_SCHEMA as CHAT_EVENTS_INDEX_SCHEMA
from ftflow.core._chat_store import CHAT_EVENTS_SCHEMA as CHAT_EVENTS_SCHEMA
from ftflow.core._chat_store import CHAT_SCHEMA_STATEMENTS as CHAT_SCHEMA_STATEMENTS
from ftflow.core._chat_store import CONVERSATIONS_JOB_INDEX_SCHEMA as CONVERSATIONS_JOB_INDEX_SCHEMA
from ftflow.core._chat_store import (
    CONVERSATIONS_PROJECT_INDEX_SCHEMA as CONVERSATIONS_PROJECT_INDEX_SCHEMA,
)
from ftflow.core._chat_store import CONVERSATIONS_SCHEMA as CONVERSATIONS_SCHEMA
from ftflow.core._chat_store import (
    CONVERSATIONS_UPDATED_INDEX_SCHEMA as CONVERSATIONS_UPDATED_INDEX_SCHEMA,
)
from ftflow.core._chat_store import MESSAGES_INDEX_SCHEMA as MESSAGES_INDEX_SCHEMA
from ftflow.core._chat_store import MESSAGES_SCHEMA as MESSAGES_SCHEMA
from ftflow.core._chat_store import _allocate_seq as _allocate_seq
from ftflow.core._chat_store import _check_pending_approval as _check_pending_approval
from ftflow.core._chat_store import _connect as _connect
from ftflow.core._chat_store import _conversation_by_job as _conversation_by_job
from ftflow.core._chat_store import _conversation_row as _conversation_row
from ftflow.core._chat_store import _decide_tx as _decide_tx
from ftflow.core._chat_store import _decode_conversation_cursor as _decode_conversation_cursor
from ftflow.core._chat_store import _ensure_columns as _ensure_columns
from ftflow.core._chat_store import _event_protocol as _event_protocol
from ftflow.core._chat_store import (
    _find_deploy_card,
    _insert_deploy_card_locked,
    _record_job_terminal_stage,
)
from ftflow.core._chat_store import _find_deploy_card_in_tx as _find_deploy_card_in_tx
from ftflow.core._chat_store import _init_schema as _init_schema
from ftflow.core._chat_store import _insert_approval_in_tx as _insert_approval_in_tx
from ftflow.core._chat_store import _insert_event as _insert_event
from ftflow.core._chat_store import _insert_message as _insert_message
from ftflow.core._chat_store import _job_stage_reported as _job_stage_reported
from ftflow.core._chat_store import _load_json as _load_json
from ftflow.core._chat_store import _merge_approval_payload as _merge_approval_payload
from ftflow.core._chat_store import _message_protocol as _message_protocol
from ftflow.core._chat_store import _rows_after as _rows_after
from ftflow.core._chat_store import _to_approval as _to_approval
from ftflow.core._chat_store import _to_conversation as _to_conversation
from ftflow.core._chat_store import _transaction as _transaction
from ftflow.core._chat_store import _write as _write
from ftflow.core._chat_store import append_message as append_message
from ftflow.core._chat_store import archive_project_conversations as archive_project_conversations
from ftflow.core._chat_store import connect as connect
from ftflow.core._chat_store import conversation_snapshot as conversation_snapshot
from ftflow.core._chat_store import count_conversations as count_conversations
from ftflow.core._chat_store import create as create
from ftflow.core._chat_store import create_approval as create_approval
from ftflow.core._chat_store import decide_approval as decide_approval
from ftflow.core._chat_store import events_after as events_after
from ftflow.core._chat_store import expire_approvals as expire_approvals
from ftflow.core._chat_store import get_approval as get_approval
from ftflow.core._chat_store import get_conversation as get_conversation
from ftflow.core._chat_store import init_store as init_store
from ftflow.core._chat_store import latest_event_seq as latest_event_seq
from ftflow.core._chat_store import list_approvals as list_approvals
from ftflow.core._chat_store import list_conversations as list_conversations
from ftflow.core._chat_store import (
    mark_project_conversations_purged as mark_project_conversations_purged,
)
from ftflow.core._chat_store import messages_after as messages_after
from ftflow.core._chat_store import restore_project_conversations as restore_project_conversations
from ftflow.core._chat_store import set_brief as set_brief
from ftflow.core._chat_store import set_job as set_job
from ftflow.core._chat_store import store_path as store_path
from ftflow.core._chat_store import transaction as transaction
from ftflow.core._chat_store import transition as transition
from ftflow.core.errors import FtwError
from ftflow.core.paths import PROJECT_NAME_PATTERN, assert_no_symlink_chain

# Job 终态回填（T-M1-13）：core 不 import agent——组合根经 register_job_listener
# 注册回调（如 agent.planner.on_job_terminal），on_job_terminal 落库后逐个调用。
# 监听器异常一律吞掉并记日志，不得影响已落库的 stage 行与策略（§3.4 #3）。
JobListener = Callable[[Path, str, str, str], None]
_JOB_LISTENERS: list[JobListener] = []

# on_job_terminal 的确定性策略常量（09 §3 deploy payload / 09 §8 #6 的 M1 口径）。
DEPLOY_EXPIRES_MINUTES = 30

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
    for code in (
        "METHOD",
        "ENGINE",
        "ENGINE_MISMATCH",
        "NO_ENGINE",
        "NO_GPU",
        "TEMPLATE_PREFLIGHT",
    ):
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


def _create_deploy_card(root: Path, cid: str, project: str) -> ApprovalRecord:
    """构建 Job 成功后自动出 kind=deploy 起训卡片（T-M1-13 / ADR-0031）。

    幂等：同一工程与目标已有 pending/approved 的 deploy 卡时直接复用。慢预检在事务外
    计算，写事务内再次查重防并发重复插卡。
    """
    target = read_project_target(root, project)
    scope_key = f"deploy:{project}:{target}"
    existing = _find_deploy_card(root, cid, scope_key)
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
    return _insert_deploy_card_locked(
        root, cid, scope_key, prepared, payload, expires_at=expires_at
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
    recorded = _record_job_terminal_stage(root, job_id, status, summary, refs)
    if recorded is None:
        return None
    cid, state, project, reported, message = recorded
    if state == ConversationState.STAGING.value and status == "succeeded" and project:
        # 幂等补建：崩溃窗口内 stage 消息已提交但卡片未建时，重试在这里修复。
        _create_deploy_card(root, cid, project)
    if reported:
        # 消息已落库，不能重复追加；监听器也不重放，避免重复诊断/部署。
        return None
    _notify_job_listeners(root, cid, job_id, status)
    return message


__all__ = [
    "APPROVALS_EXPIRES_INDEX_SCHEMA",
    "APPROVALS_INDEX_SCHEMA",
    "APPROVALS_SCHEMA",
    "APPROVAL_SUMMARY_MAX_CHARS",
    "ActionTaken",
    "ApprovalContent",
    "ApprovalKind",
    "ApprovalRecord",
    "ApprovalStatus",
    "ButtonLabel",
    "CARD_PAYLOAD_MAX_BYTES",
    "CARD_PAYLOAD_MAX_DEPTH",
    "CARD_PAYLOAD_MAX_KEYS",
    "CARD_PAYLOAD_MAX_NODES",
    "CHAT_EVENTS_INDEX_SCHEMA",
    "CHAT_EVENTS_SCHEMA",
    "CHAT_SCHEMA_STATEMENTS",
    "CID_PATTERN",
    "CONTENT_MODELS",
    "CONVERSATIONS_JOB_INDEX_SCHEMA",
    "CONVERSATIONS_PROJECT_INDEX_SCHEMA",
    "CONVERSATIONS_SCHEMA",
    "CONVERSATIONS_UPDATED_INDEX_SCHEMA",
    "CardAction",
    "CardActionKind",
    "ChatCard",
    "ChatCardKind",
    "Content",
    "Conversation",
    "ConversationStage",
    "ConversationState",
    "DECIDED_BY_VALUES",
    "DECISION_STATUS",
    "DEPLOY_EXPIRES_MINUTES",
    "DeepLink",
    "DeepLinkStep",
    "DeepLinkSubview",
    "DeepLinkView",
    "EVENT_APPROVAL_REQUESTED",
    "EVENT_MESSAGE_APPENDED",
    "EVENT_STAGE_ENTERED",
    "EVENT_STATE_CHANGED",
    "ErrorContent",
    "FROM_NONE",
    "Finding",
    "FindingEvidence",
    "JOB_ID_PATTERN",
    "JobListener",
    "LEGAL_TRANSITIONS",
    "MESSAGES_INDEX_SCHEMA",
    "MESSAGES_SCHEMA",
    "MESSAGE_CLOSED_STATES",
    "MessageRole",
    "MessageType",
    "MessageView",
    "RemoteDeployPreflight",
    "STAGE_NOTE_MAX",
    "STREAM_TERMINAL_STATES",
    "StageContent",
    "TARGET_ALIAS_RE",
    "TERMINAL_STATES",
    "TITLE_FROM_INPUT",
    "TextContent",
    "ToolCallContent",
    "ToolResultContent",
    "TrainReportContent",
    "append_message",
    "archive_project_conversations",
    "connect",
    "conversation_snapshot",
    "count_conversations",
    "create",
    "create_approval",
    "decide_approval",
    "deploy_preflight_payload",
    "ensure_message_open",
    "events_after",
    "expire_approvals",
    "get_approval",
    "get_conversation",
    "init_store",
    "latest_event_seq",
    "list_approvals",
    "list_conversations",
    "logger",
    "mark_project_conversations_purged",
    "messages_after",
    "next_approval_id",
    "next_conversation_id",
    "on_job_terminal",
    "read_project_target",
    "register_job_listener",
    "register_remote_deploy_preflight",
    "restore_project_conversations",
    "set_brief",
    "set_job",
    "store_path",
    "transaction",
    "transition",
    "validate_transition",
]
