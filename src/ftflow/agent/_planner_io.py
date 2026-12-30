"""planner 会话工作态 I/O、历史构建、工具对/链与错误落库原语（从 _planner_state.py 拆分）。

位于严格无环线性 DAG：
planner.py / _planner_actions.py / _planner_post_actions.py
  -> _planner_state.py -> _planner_io.py -> _planner_types。
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ftflow.agent._planner_types import (
    BRIEF_YAML_NAME,
    CHAIN_AUDIT,
    CHAIN_BUILD,
    CHAIN_IMPORT,
    CHAIN_PROFILE,
    PLANNER_STATE_NAME,
    SLOT_DATA_STRATEGY,
    SLOT_TARGET,
    SLUG_FALLBACK,
    SLUG_MAX,
)
from ftflow.agent.tools import (
    TOOL_CODE_APPLY,
    TOOL_CODE_GENERATE,
    TOOL_CODE_PROPOSE,
    TOOL_EVAL_RUN,
    TOOL_JOB_LOGS,
    TOOL_MODEL_EXPORT,
    TOOL_PLAYGROUND_STATUS,
    TOOL_SELECTOR_RECOMMEND,
    TOOL_TARGET_LIST,
    TOOL_TASK_ANALYZE,
    TOOL_TRAIN_DEPLOY,
    TOOL_TRAIN_DIAGNOSE,
    TOOL_TRAIN_STOP,
    run_tool,
)
from ftflow.core import chat, fs, locks, workspace
from ftflow.core.chat import (
    ChatCard,
    DeepLink,
    MessageRole,
    MessageType,
    TextContent,
)
from ftflow.core.errors import EXIT_INVALID_STATE, FtwError


def _chat_dir(root: Path, cid: str) -> Path:
    return root / "agent" / "chat" / cid


def _brief_ref(cid: str) -> str:
    return f"agent/chat/{cid}/{BRIEF_YAML_NAME}"


def _load_planner_state(root: Path, cid: str) -> dict[str, Any]:
    """读会话工作态；坏了 fail-closed（与 chat.db 同口径，不静默重建）。"""
    path = _chat_dir(root, cid) / PLANNER_STATE_NAME
    if not path.is_file():
        return {
            "slots": {},
            "assistant_intents": [],
            "approval_id": None,
            "code_applied": [],
            "deploy_failed": [],
            "retired_approvals": [],
            "stop_approval_id": None,
            "scaffold_project": None,
            SLOT_DATA_STRATEGY: None,
            SLOT_TARGET: None,
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FtwError(
            f"planner 工作态损坏：{path}",
            hint="删除该文件可由消息与工具记录重建槽位（草稿文件非事实源）",
        ) from exc
    if not isinstance(payload, dict):
        raise FtwError(f"planner 工作态必须是对象：{path}", hint="删除后重试")
    return {
        "slots": payload.get("slots") or {},
        "assistant_intents": payload.get("assistant_intents") or [],
        "approval_id": payload.get("approval_id"),
        # 已消费的 kind=code 审批 id 列表（11c）：防止旧卡在后续每条消息重复触发落盘。
        "code_applied": payload.get("code_applied") or [],
        "deploy_failed": payload.get("deploy_failed") or [],
        "retired_approvals": list(payload.get("retired_approvals") or []),
        "stop_approval_id": payload.get("stop_approval_id"),
        "scaffold_project": payload.get("scaffold_project"),
        SLOT_DATA_STRATEGY: payload.get(SLOT_DATA_STRATEGY),
        SLOT_TARGET: payload.get(SLOT_TARGET),
    }


def _save_planner_state(root: Path, cid: str, state: Mapping[str, Any]) -> None:
    path = _chat_dir(root, cid) / PLANNER_STATE_NAME
    with locks.acquire(root, (f"planner-{cid}",)):
        fs.atomic_write_json(path, dict(state))


def _build_history(
    messages: list[dict[str, Any]], intents: list[str]
) -> list[dict[str, Any]]:
    """消息协议视图 → backend history：assistant 条目带 intent 键（批次 2 契约）。

    intents 与 assistant 消息按顺序对齐（_append_assistant 保证同增）；多余意图
    忽略，缺失意图不带键（老会话兼容，escalate 判数只依赖尾部）。
    """
    history: list[dict[str, Any]] = []
    intent_index = 0
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        text = content.get("text") if isinstance(content, dict) else None
        if not isinstance(text, str) or not text:
            continue
        if role == MessageRole.USER.value:
            history.append({"role": "user", "content": text})
        elif role == MessageRole.ASSISTANT.value:
            entry: dict[str, Any] = {"role": "assistant", "content": text}
            if intent_index < len(intents):
                entry["intent"] = intents[intent_index]
                intent_index += 1
            history.append(entry)
    return history


def _ensure_user_message(
    root: Path, cid: str, messages: list[dict[str, Any]], user_input: str
) -> bool:
    """user 消息补齐（调用方 create/API 路由已写则跳过）：尾条同文本 user 即视为已落。"""
    if messages:
        last = messages[-1]
        content = last.get("content")
        if (
            last.get("role") == MessageRole.USER.value
            and isinstance(content, dict)
            and content.get("text") == user_input
        ):
            return False
    chat.append_message(
        root, cid, MessageRole.USER.value, MessageType.TEXT.value, {"text": user_input}
    )
    return True


def _run_task_analyze(
    root: Path,
    cid: str,
    conversation: chat.Conversation,
    user_input: str,
    executors: Mapping[str, Any] | None,
) -> list[str]:
    """task.analyze 工具对落库（09 §2 成对出现）；返回证据路径供回复消息 refs。"""
    params: dict[str, Any] = {
        "conversation_id": cid,
        "user_input": user_input,
        "project": conversation.project,
        "include_jobs": True,
    }
    call_id = f"call-{uuid.uuid4().hex[:8]}"
    chat.append_message(
        root,
        cid,
        MessageRole.TOOL_CALL.value,
        MessageType.TOOL_CALL.value,
        {"call_id": call_id, "name": TOOL_TASK_ANALYZE, "params": params},
    )
    try:
        result = run_tool(
            TOOL_TASK_ANALYZE, params, executors={**dict(executors or {}), "root": root}
        )
    except FtwError as exc:
        chat.append_message(
            root,
            cid,
            MessageRole.TOOL_RESULT.value,
            MessageType.TOOL_RESULT.value,
            {"call_id": call_id, "ok": False, "summary": str(exc)[:500]},
        )
        return []
    gaps = result.get("gaps") or []
    evidence_refs = result.get("evidence_refs") or []
    summary = f"缺口 {len(gaps)} 项；证据 {len(evidence_refs)} 条"
    chat.append_message(
        root,
        cid,
        MessageRole.TOOL_RESULT.value,
        MessageType.TOOL_RESULT.value,
        {"call_id": call_id, "ok": True, "summary": summary},
    )
    return [str(item) for item in evidence_refs]


@dataclass(frozen=True)
class _AssistantReply:
    intent: str
    text: str
    refs: list[str] = field(default_factory=list)
    cards: list[ChatCard] | None = None
    links: list[DeepLink] | None = None


def _save_assistant(
    root: Path, cid: str, reply: _AssistantReply, state: dict[str, Any]
) -> None:
    """assistant 回复落库（校验 cards/links 且 None 省略）+ 意图序列同增 + 工作态落盘。"""
    content = TextContent(text=reply.text, cards=reply.cards, links=reply.links).model_dump(
        mode="json"
    )
    chat.append_message(
        root, cid, MessageRole.ASSISTANT.value, MessageType.TEXT.value, content, reply.refs
    )
    state["assistant_intents"] = [*(state.get("assistant_intents") or []), reply.intent]
    _save_planner_state(root, cid, state)


def _append_assistant(
    root: Path, cid: str, intent: str, reply: str, refs: list[str], state: dict[str, Any]
) -> None:
    """assistant 回复落库（带证据 refs）+ 意图序列同增 + 工作态一次落盘。"""
    _save_assistant(root, cid, _AssistantReply(intent=intent, text=reply, refs=refs), state)


def slug_project_name(title: str) -> str:
    """标题 → 合法工程名：非 [a-z0-9] 折成连字符；不以字母开头或过短时补前缀。"""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if not slug or not slug[0].isalpha():
        slug = f"{SLUG_FALLBACK}-{slug}" if slug else SLUG_FALLBACK
    return slug[:SLUG_MAX].strip("-") or SLUG_FALLBACK


def next_project_name(root: Path, title: str) -> str:
    """slug + 冲突递增序号（-2、-3…）：符合 PROJECT_NAME_PATTERN 且不撞已有工程。"""
    base = slug_project_name(title)
    if not workspace.PROJECT_NAME_PATTERN.fullmatch(base):
        base = SLUG_FALLBACK
    name = base
    number = 1
    while (root / "projects" / name).exists():
        number += 1
        name = f"{base}-{number}"
    return name


def _tool_pair(
    root: Path,
    cid: str,
    name: str,
    params: dict[str, Any],
    action: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """工具对落库（09 §2 成对出现）：call/result 各一条；失败落 ok=False 后原样抛出。"""
    call_id = f"call-{uuid.uuid4().hex[:8]}"
    chat.append_message(
        root,
        cid,
        MessageRole.TOOL_CALL.value,
        MessageType.TOOL_CALL.value,
        {"call_id": call_id, "name": name, "params": params},
    )
    try:
        result = action()
    except FtwError as exc:
        chat.append_message(
            root,
            cid,
            MessageRole.TOOL_RESULT.value,
            MessageType.TOOL_RESULT.value,
            {"call_id": call_id, "ok": False, "summary": str(exc.message)[:500]},
        )
        raise
    payload: dict[str, Any] = {
        "call_id": call_id,
        "ok": True,
        "summary": _tool_summary(name, result),
    }
    job_id = result.get("job_id")
    if isinstance(job_id, str) and job_id:
        payload["job_id"] = job_id  # 09 §2 tool_result：起训/停止回执带 job_id
    chat.append_message(
        root,
        cid,
        MessageRole.TOOL_RESULT.value,
        MessageType.TOOL_RESULT.value,
        payload,
    )
    return result


def _tool_summary(name: str, result: Mapping[str, Any]) -> str:
    """tool_result 的 ≤500 字摘要（09 §2）。"""
    if name == TOOL_CODE_GENERATE:
        added = len(result.get("added") or [])
        return f"工程生成 created={result.get('created')}，新增 {added} 个文件"
    if name == CHAIN_IMPORT:
        return f"导入 {result.get('rows', 0)} 行（拒 {result.get('rejected', 0)} 行）"
    if name == CHAIN_PROFILE:
        return f"画像 {result.get('rows', 0)} 行、{len(result.get('fields') or [])} 个字段"
    if name == CHAIN_AUDIT:
        return str(result.get("message") or "重叠审计完成")
    if name == CHAIN_BUILD:
        return f"构建 Job {result.get('job_id', '')} 已起（detached，不等待）"
    if name == TOOL_TRAIN_DEPLOY:
        return f"已起训 {result.get('job_id')}（target={result.get('target')}）"
    if name == TOOL_TRAIN_STOP:
        return f"停止完成：status={result.get('status')}，signalled={result.get('signalled')}"
    if name == TOOL_TRAIN_DIAGNOSE:
        return f"只读诊断 findings {len(result.get('findings') or [])} 条"
    if name == TOOL_CODE_PROPOSE:
        preflight = result.get("preflight") or {}
        verdict = "通过" if preflight.get("verify_ok") else "未过"
        return f"提案 {result.get('proposal_id')} 预检{verdict}"
    if name == TOOL_CODE_APPLY:
        if result.get("rolled_back"):
            return "落盘失败，已整体回滚（verify 未过）"
        return f"已落盘 {len(result.get('applied') or [])} 个文件，verify 通过"
    if name == TOOL_JOB_LOGS:
        lines = len(str(result.get("text") or "").splitlines())
        return f"读取日志 {lines} 行（status={result.get('status')}）"
    if name == TOOL_SELECTOR_RECOMMEND:
        return f"选型 feasible={result.get('feasible')}，applied={result.get('applied')}"
    if name == TOOL_TARGET_LIST:
        return f"枚举可用目标 {result.get('count', 0)} 个"
    if name == TOOL_EVAL_RUN:
        return f"已起评测 {result.get('job_id', '')}"
    if name == TOOL_MODEL_EXPORT:
        if result.get("dry_run"):
            return "导出预览就绪"
        return f"已起导出 {result.get('job_id', '')}"
    if name == TOOL_PLAYGROUND_STATUS:
        return f"试聊就绪={result.get('ready')}（adapter {len(result.get('adapters') or [])} 个）"
    return "完成"


class _ChainStepError(Exception):
    """staging 链某步失败：携带错误码与提示，由链收口转 error 消息 + 回 briefing。"""

    def __init__(self, code: int, message: str, hint: str | None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


def _run_chain_step(
    root: Path,
    cid: str,
    name: str,
    params: dict[str, Any],
    action: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """链的一步：工具对落库 + FtwError 收口为 _ChainStepError（失败不中断落库）。"""
    try:
        return _tool_pair(root, cid, name, params, action)
    except FtwError as exc:
        raise _ChainStepError(exc.code, exc.message, exc.hint) from exc


def _append_error(root: Path, cid: str, exc: FtwError, *, retryable: bool) -> None:
    """error 消息（09 §2 error 形状）：code/message/retryable/hint。"""
    chat.append_message(
        root,
        cid,
        MessageRole.SYSTEM.value,
        MessageType.ERROR.value,
        {
            "code": exc.code,
            "message": exc.message[:500],
            "retryable": retryable,
            "hint": exc.hint,
        },
    )


def _transition_tolerant(root: Path, cid: str, to_state: str, *, reason: str) -> None:
    """迁移失败（31）按「已被抢先迁移」处理：真实链路里 supervisor 钩子可能已落终态。"""
    try:
        chat.transition(root, cid, to_state, actor="planner", reason=reason)
    except FtwError as exc:
        if exc.code != EXIT_INVALID_STATE:
            raise
