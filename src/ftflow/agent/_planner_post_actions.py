"""planner 后训练与交互式对话动作 handler（从 _planner_actions.py 拆分）。

位于严格无环 DAG：
planner.py -> _planner_actions.py -> _planner_post_actions.py -> _planner_state / _planner_types。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ftflow.agent._planner_backends import _valid_target_alias
from ftflow.agent._planner_state import (
    _append_assistant,
    _append_error,
    _AssistantReply,
    _build_export_preview_card,
    _ensure_pending_deploy_card,
    _load_approved_deploy_card,
    _no_project_reply,
    _parse_eval_max_new_tokens,
    _parse_export_options,
    _parse_target_alias_choice,
    _reply_eval_started,
    _reply_export_started,
    _retire_approval_id,
    _sanitize_target_row,
    _save_assistant,
    _tool_pair,
    _TurnExecCtx,
)
from ftflow.agent._planner_types import (
    ACTION_EVAL,
    ACTION_EXPORT,
    DEFAULT_EVAL_MAX_NEW_TOKENS,
    DEFAULT_EXPORT_FMT,
    DEFAULT_EXPORT_QUANT,
    INTENT_ACTION,
    SLOT_DATA_STRATEGY,
    SLOT_TARGET,
    ChatState,
)
from ftflow.agent.tools import (
    TOOL_EVAL_RUN,
    TOOL_JOB_LOGS,
    TOOL_MODEL_EXPORT,
    TOOL_PLAYGROUND_STATUS,
    TOOL_TARGET_LIST,
    TOOL_TRAIN_DIAGNOSE,
    run_tool,
    scrub_workspace_text,
)
from ftflow.core import chat
from ftflow.core.chat import ApprovalKind, CardAction, ChatCard, DeepLink
from ftflow.core.errors import EXIT_INVALID_STATE, FtwError


def _action_reopen(ctx: _TurnExecCtx, state: dict[str, Any]) -> None:
    if ctx.current != ChatState.DONE:
        raise FtwError(
            f"仅 done 态会话可重开新回合，当前状态为 {ctx.current.value}",
            code=EXIT_INVALID_STATE,
            hint="failed 态请直接补充信息继续澄清；其余状态请先完成或取消",
        )
    chat.transition(
        ctx.root, ctx.cid, ChatState.CLARIFYING.value,
        actor="planner", reason="用户重开新回合（ADR-0031 #14）",
    )
    for failed_id in list(state.get("deploy_failed") or []):
        _retire_approval_id(state, str(failed_id))
    for record in chat.list_approvals(
        ctx.root, ctx.cid, kind=ApprovalKind.DEPLOY.value, status="approved"
    ):
        _retire_approval_id(state, record.approval_id)
    state["slots"] = {}
    state[SLOT_DATA_STRATEGY] = None
    state["approval_id"] = None
    state["deploy_failed"] = []
    state.pop("stop_approval_id", None)
    state.pop("scaffold_project", None)
    links: list[DeepLink] | None = None
    if ctx.conversation.job_id and ctx.conversation.project:
        links = [DeepLink(
            view="workspace", project=ctx.conversation.project, step="step-3",
            subview="logs", job_id=ctx.conversation.job_id, label="查看上轮日志",
        )]
    _save_assistant(
        ctx.root, ctx.cid,
        _AssistantReply(
            intent=INTENT_ACTION,
            text="已重开新回合，回到澄清阶段。请描述新的数据、基座或验收目标；原任务记录已保留。",
            refs=list(ctx.tool_refs),
            links=links,
        ),
        state,
    )


def _action_logs(ctx: _TurnExecCtx, state: dict[str, Any]) -> None:
    job_id = ctx.conversation.job_id
    if not job_id:
        _append_assistant(
            ctx.root, ctx.cid, INTENT_ACTION, "当前会话还没有关联任务，暂无日志可看。",
            ctx.tool_refs, state,
        )
        return
    params: dict[str, Any] = {"job_id": job_id, "tail_lines": 50}
    try:
        result = _tool_pair(
            ctx.root, ctx.cid, TOOL_JOB_LOGS, params,
            lambda: run_tool(TOOL_JOB_LOGS, params, executors=ctx.tool_exec()),
        )
    except FtwError as exc:
        _append_assistant(
            ctx.root, ctx.cid, INTENT_ACTION, f"读取日志失败：{exc}", ctx.tool_refs, state
        )
        return
    excerpt = scrub_workspace_text(ctx.root, str(result.get("text") or ""))[-2000:]
    link = DeepLink(
        view="workspace", project=ctx.conversation.project, step="step-3",
        subview="logs", job_id=job_id, label="打开完整日志",
    )
    card = ChatCard(
        kind="logs_excerpt",
        title=f"任务日志摘要（{job_id}）",
        summary=f"状态：{result.get('status')}",
        payload={"job_id": job_id, "status": str(result.get("status") or ""), "text": excerpt},
        actions=[CardAction(id="open-logs", label="打开完整日志", kind="deep_link", link=link)],
        links=[link],
    )
    _save_assistant(
        ctx.root, ctx.cid,
        _AssistantReply(
            intent=INTENT_ACTION, text=f"已读取 {job_id} 日志末尾。",
            refs=list(ctx.tool_refs), cards=[card], links=[link],
        ),
        state,
    )


def _action_diagnose(ctx: _TurnExecCtx, state: dict[str, Any]) -> None:
    job_id = ctx.conversation.job_id
    if not job_id:
        _append_assistant(
            ctx.root, ctx.cid, INTENT_ACTION, "当前会话还没有关联任务，暂无可诊断记录。",
            ctx.tool_refs, state,
        )
        return
    params: dict[str, Any] = {"job_id": job_id, "attempt": 0, "auto_heal": False}
    try:
        result = _tool_pair(
            ctx.root, ctx.cid, TOOL_TRAIN_DIAGNOSE, params,
            lambda: run_tool(TOOL_TRAIN_DIAGNOSE, params, executors=ctx.tool_exec()),
        )
    except FtwError as exc:
        _append_assistant(
            ctx.root, ctx.cid, INTENT_ACTION, f"诊断失败：{exc}", ctx.tool_refs, state
        )
        return
    findings = list(result.get("findings") or [])
    conclusions = [str(item.get("conclusion") or "")[:200] for item in findings[:5]]
    needs_human = bool(result.get("requires_approval"))
    link = DeepLink(
        view="workspace", project=ctx.conversation.project, step="step-3",
        subview="logs", job_id=job_id, label="查看日志定位",
    )
    card = ChatCard(
        kind="diagnose_summary",
        title=f"只读诊断（{job_id}）",
        summary=f"共发现 {len(findings)} 条结论，需人工介入={needs_human}。",
        payload={
            "job_id": job_id,
            "finding_count": len(findings),
            "requires_approval": needs_human,
            "conclusions": conclusions,
        },
        actions=[CardAction(id="diag-logs", label="查看日志定位", kind="deep_link", link=link)],
        links=[link],
    )
    _save_assistant(
        ctx.root, ctx.cid,
        _AssistantReply(
            intent=INTENT_ACTION, text=f"已完成 {job_id} 只读诊断（{len(findings)} 条结论）。",
            refs=list(ctx.tool_refs), cards=[card], links=[link],
        ),
        state,
    )


def _action_targets(ctx: _TurnExecCtx, state: dict[str, Any]) -> None:
    params: dict[str, Any] = {"include_local": True}
    try:
        result = _tool_pair(
            ctx.root, ctx.cid, TOOL_TARGET_LIST, params,
            lambda: run_tool(TOOL_TARGET_LIST, params, executors=ctx.tool_exec()),
        )
    except FtwError as exc:
        _append_assistant(
            ctx.root, ctx.cid, INTENT_ACTION, f"枚举目标失败：{exc}", ctx.tool_refs, state
        )
        return
    raw_rows = result.get("targets") or []
    targets = [_sanitize_target_row(row) for row in raw_rows if isinstance(row, Mapping)]
    if not targets or targets[0].get("alias") != "local":
        others = [row for row in targets if row.get("alias") != "local"]
        targets = [{"alias": "local", "label": "本机", "kind": "local"}, *others]
    chosen = _valid_target_alias(_parse_target_alias_choice(ctx.user_input, targets))
    if chosen:
        state[SLOT_TARGET] = chosen
    selected = str(state.get(SLOT_TARGET) or "local")
    buttons = [
        CardAction(
            id=f"pick-{idx}-{str(row['alias'])[:36]}",
            label=f"选 {str(row.get('label') or row['alias'])}"[:24],
            kind="send_message",
            text=f"切换目标 {row['alias']}",
        )
        for idx, row in enumerate(targets[:8])
        if row.get("alias")
    ]
    card = ChatCard(
        kind="target_picker",
        title="选择训练目标",
        summary=f"可用目标 {len(targets)} 个；当前已选：{selected}。",
        payload={"targets": targets[:16], "selected": selected},
        actions=buttons,
    )
    text = f"可用目标 {len(targets)} 个，当前目标：{selected}。"
    if chosen:
        text = f"已绑定训练目标为 {chosen}（共 {len(targets)} 个可用目标）。"
    _save_assistant(
        ctx.root, ctx.cid,
        _AssistantReply(intent=INTENT_ACTION, text=text, refs=list(ctx.tool_refs), cards=[card]),
        state,
    )


def _action_eval(ctx: _TurnExecCtx, state: dict[str, Any]) -> None:
    project = ctx.conversation.project
    if not project:
        _no_project_reply(ctx.root, ctx.cid, INTENT_ACTION, state)
        return
    payload = {
        "action": ACTION_EVAL,
        "project": project,
        "adapter": "",
        "max_new_tokens": DEFAULT_EVAL_MAX_NEW_TOKENS,
    }
    summary = (
        f"评测工程 {project}（max_new_tokens={DEFAULT_EVAL_MAX_NEW_TOKENS}）："
        "批准后执行 eval.run"
    )
    created = _ensure_pending_deploy_card(ctx.root, ctx.cid, payload, summary)
    link = DeepLink(
        view="workspace", project=project, step="step-4", subview="eval", label="打开评测页"
    )
    card = ChatCard(
        kind="eval_summary",
        title=f"待批准：评测 {project}",
        summary="评测属 L3 动作，批准卡片后后台启动 eval.run（不覆盖主训练 job_id）。",
        payload=payload,
        actions=[CardAction(id="open-eval", label="打开评测页", kind="deep_link", link=link)],
        links=[link],
    )
    msg = (
        "已出评测审批卡片，批准后即执行 eval.run。"
        if created
        else "已有待批准的评测卡片，批准后即执行 eval.run。"
    )
    _save_assistant(
        ctx.root, ctx.cid,
        _AssistantReply(
            intent=INTENT_ACTION, text=msg, refs=list(ctx.tool_refs), cards=[card], links=[link]
        ),
        state,
    )


def _action_export(ctx: _TurnExecCtx, state: dict[str, Any]) -> None:
    project = ctx.conversation.project
    if not project:
        _no_project_reply(ctx.root, ctx.cid, INTENT_ACTION, state)
        return
    fmt, quant = _parse_export_options(ctx.user_input)
    preview_params: dict[str, Any] = {
        "project": project, "fmt": fmt, "quant": quant, "adapter": "", "dry_run": True,
    }
    try:
        preview = _tool_pair(
            ctx.root, ctx.cid, TOOL_MODEL_EXPORT, preview_params,
            lambda: run_tool(TOOL_MODEL_EXPORT, preview_params, executors=ctx.tool_exec()),
        )
    except FtwError as exc:
        _append_error(ctx.root, ctx.cid, exc, retryable=True)
        return
    payload = {
        "action": ACTION_EXPORT, "project": project, "fmt": fmt, "quant": quant, "adapter": "",
    }
    summary = f"导出工程 {project}（{fmt}/{quant}）：批准后执行 model.export"
    created = _ensure_pending_deploy_card(ctx.root, ctx.cid, payload, summary)
    card, link = _build_export_preview_card(project, fmt, quant, preview)
    msg = (
        "已生成导出预览并发出审批卡片，批准后执行 model.export。"
        if created
        else "已生成导出预览并保留待批卡片，批准后执行 model.export。"
    )
    _save_assistant(
        ctx.root, ctx.cid,
        _AssistantReply(
            intent=INTENT_ACTION, text=msg, refs=list(ctx.tool_refs), cards=[card], links=[link]
        ),
        state,
    )


def _action_playground(ctx: _TurnExecCtx, state: dict[str, Any]) -> None:
    project = ctx.conversation.project
    if not project:
        _no_project_reply(ctx.root, ctx.cid, INTENT_ACTION, state)
        return
    params: dict[str, Any] = {"project": project}
    try:
        result = _tool_pair(
            ctx.root, ctx.cid, TOOL_PLAYGROUND_STATUS, params,
            lambda: run_tool(TOOL_PLAYGROUND_STATUS, params, executors=ctx.tool_exec()),
        )
    except FtwError as exc:
        _append_assistant(
            ctx.root, ctx.cid, INTENT_ACTION, f"查询试聊状态失败：{exc}", ctx.tool_refs, state
        )
        return
    adapters = [str(item) for item in (result.get("adapters") or [])]
    ready = bool(result.get("ready"))
    status_note = "可立即试聊对比" if ready else "尚无可用 adapter"
    link = DeepLink(view="playground", project=project, label="打开试聊对比")
    card = ChatCard(
        kind="playground_status",
        title=f"试聊状态：{project}",
        summary=f"可用 adapter {len(adapters)} 个；{status_note}。",
        payload={
            "project": project,
            "ready": ready,
            "adapter_count": len(adapters),
            "adapters": adapters[:8],
        },
        actions=[
            CardAction(id="open-playground", label="打开试聊对比", kind="deep_link", link=link)
        ],
        links=[link],
    )
    _save_assistant(
        ctx.root, ctx.cid,
        _AssistantReply(
            intent=INTENT_ACTION,
            text=f"试聊{'已就绪' if ready else '暂未就绪'}（adapter {len(adapters)} 个）。",
            refs=list(ctx.tool_refs), cards=[card], links=[link],
        ),
        state,
    )



def _run_approved_eval(
    root: Path,
    cid: str,
    approval: chat.ApprovalRecord,
    state: dict[str, Any],
    exec_map: Mapping[str, Any],
) -> None:
    fresh = _load_approved_deploy_card(root, cid, approval, ACTION_EVAL)
    if fresh is None:
        return
    payload = fresh.payload
    params: dict[str, Any] = {
        "project": str(payload.get("project") or ""),
        "adapter": str(payload.get("adapter") or ""),
        "max_new_tokens": _parse_eval_max_new_tokens(payload.get("max_new_tokens")),
        "idempotency_key": f"chat-{ACTION_EVAL}-{fresh.approval_id}",
    }
    try:
        result = _tool_pair(
            root, cid, TOOL_EVAL_RUN, params,
            lambda: run_tool(TOOL_EVAL_RUN, params, approval=fresh, executors=exec_map),
        )
    except FtwError as exc:
        _append_error(root, cid, exc, retryable=True)
        return
    _reply_eval_started(root, cid, result, params, state)


def _run_approved_export(
    root: Path,
    cid: str,
    approval: chat.ApprovalRecord,
    state: dict[str, Any],
    exec_map: Mapping[str, Any],
) -> None:
    fresh = _load_approved_deploy_card(root, cid, approval, ACTION_EXPORT)
    if fresh is None:
        return
    payload = fresh.payload
    params: dict[str, Any] = {
        "project": str(payload.get("project") or ""),
        "fmt": str(payload.get("fmt") or DEFAULT_EXPORT_FMT),
        "quant": str(payload.get("quant") or DEFAULT_EXPORT_QUANT),
        "adapter": str(payload.get("adapter") or ""),
        "dry_run": False,
        "idempotency_key": f"chat-{ACTION_EXPORT}-{fresh.approval_id}",
    }
    try:
        result = _tool_pair(
            root, cid, TOOL_MODEL_EXPORT, params,
            lambda: run_tool(TOOL_MODEL_EXPORT, params, approval=fresh, executors=exec_map),
        )
    except FtwError as exc:
        _append_error(root, cid, exc, retryable=True)
        return
    _reply_export_started(root, cid, result, params, state)

