"""planner 动作 handler：staging 链、起停部署与改码（后训练见 _planner_post_actions.py）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ftflow.agent import code_proposals
from ftflow.agent._planner_backends import _valid_target_alias, draft_spec_mapping
from ftflow.agent._planner_post_actions import _action_diagnose as _action_diagnose
from ftflow.agent._planner_post_actions import _action_eval as _action_eval
from ftflow.agent._planner_post_actions import _action_export as _action_export
from ftflow.agent._planner_post_actions import _action_logs as _action_logs
from ftflow.agent._planner_post_actions import _action_playground as _action_playground
from ftflow.agent._planner_post_actions import _action_reopen as _action_reopen
from ftflow.agent._planner_post_actions import _action_targets as _action_targets
from ftflow.agent._planner_post_actions import _run_approved_eval as _run_approved_eval
from ftflow.agent._planner_post_actions import _run_approved_export as _run_approved_export
from ftflow.agent._planner_state import (
    _append_assistant,
    _append_error,
    _approved_card,
    _approved_code_card,
    _AssistantReply,
    _brief_ref,
    _ChainStepError,
    _data_strategy_card_and_link,
    _existing_refs,
    _load_brief_yaml,
    _no_project_reply,
    _recover_chain_failure,
    _resolve_source,
    _retire_approval_id,
    _run_audit_step,
    _run_chain_step,
    _save_assistant,
    _save_planner_state,
    _start_build_job,
    _tool_pair,
    _transition_tolerant,
    _TurnExecCtx,
    next_project_name,
)
from ftflow.agent._planner_types import (
    ACTION_DIAGNOSE,
    ACTION_EVAL,
    ACTION_EXPORT,
    ACTION_LOGS,
    ACTION_PLAYGROUND,
    ACTION_REOPEN,
    ACTION_STATUS,
    ACTION_STOP,
    ACTION_TARGETS,
    APPROVAL_SUMMARY_MAX,
    BRIEF_EXPIRES_MINUTES,
    CHAIN_AUDIT,
    CHAIN_BUILD,
    CHAIN_IMPORT,
    CHAIN_KEY_PREFIX,
    CHAIN_PROFILE,
    DATA_STRATEGY_SEARCH,
    DATA_STRATEGY_SYNTH,
    INTENT_ACTION,
    INTENT_EDIT,
    SLOT_BASE_MODEL,
    SLOT_DATA_PATH,
    SLOT_DATA_STRATEGY,
    SLOT_TARGET,
    SPEC_PATCH_KEY,
    ChatState,
    Turn,
)
from ftflow.agent.tools import (
    EXEC_START_DETACHED,
    TOOL_CODE_APPLY,
    TOOL_CODE_GENERATE,
    TOOL_CODE_PROPOSE,
    TOOL_JOB_STATUS,
    TOOL_SELECTOR_RECOMMEND,
    TOOL_TRAIN_DEPLOY,
    TOOL_TRAIN_STOP,
    run_tool,
)
from ftflow.core import chat, edits, importer, jobs, paths, profile, runner, workspace
from ftflow.core.chat import (
    ApprovalKind,
    ConversationStage,
    ConversationState,
)
from ftflow.core.errors import FtwError
from ftflow.core.spec import validate_mapping


@dataclass(frozen=True)
class _StagingCtx:
    root: Path
    cid: str
    project: str
    target: str
    model_slot: str
    data_strategy: str
    data_path: str
    exec_map: dict[str, Any]


def _run_selector_step(ctx: _StagingCtx) -> dict[str, Any]:
    """staging 选型步（CPU/远端安全）：警告或无解只记录提示，不阻断 staging。"""
    params: dict[str, Any] = {
        "project": ctx.project,
        "target": ctx.target,
        "apply": True,
        "allow_model_override": ctx.model_slot == "auto",
    }
    try:
        return _tool_pair(
            ctx.root, ctx.cid, TOOL_SELECTOR_RECOMMEND, params,
            lambda: run_tool(TOOL_SELECTOR_RECOMMEND, params, executors=ctx.exec_map),
        )
    except FtwError as exc:
        return {"applied": False, "choices": [], "warning": str(exc.message)}


def _selector_note(result: Mapping[str, Any]) -> str:
    if result.get("applied"):
        return "选型推荐已应用到 project.yaml。"
    warning = str(result.get("warning") or "").strip()
    if warning:
        return f"选型提示：{warning}。"
    return "当前环境未自动改写选型配置。"


def _finish_no_data_scaffold(
    ctx: _StagingCtx, generated: Mapping[str, Any], state: dict[str, Any]
) -> None:
    selector_res = _run_selector_step(ctx)
    _transition_tolerant(
        ctx.root, ctx.cid, ChatState.BRIEFING.value,
        reason="无数据脚手架已生成，退回简报中转（09 §8 #7）",
    )
    _transition_tolerant(
        ctx.root, ctx.cid, ChatState.CLARIFYING.value,
        reason="无数据待准备，回到澄清阶段（09 §8 #4）",
    )
    state["scaffold_project"] = ctx.project
    state["approval_id"] = None
    refs = _existing_refs(ctx.root, [_brief_ref(ctx.cid)])
    card, link = _data_strategy_card_and_link(ctx.data_strategy, ctx.project)
    added = len(generated.get("added") or [])
    head = (
        f"脚手架工程 {ctx.project} 已生成（新增 {added} 个文件）"
        if generated.get("created", True)
        else f"已复用脚手架工程 {ctx.project}"
    )
    summary = (
        f"{head}；{_selector_note(selector_res)}"
        f"当前策略为 {ctx.data_strategy}，已跳过导入/画像/审计/构建，会话已回到澄清阶段。"
        "请先通过下方入口准备数据，准备好后回复数据文件路径再确认继续。"
    )
    _save_assistant(
        ctx.root, ctx.cid,
        _AssistantReply(intent=INTENT_ACTION, text=summary, refs=refs, cards=[card], links=[link]),
        state,
    )


def _run_standard_staging(
    ctx: _StagingCtx, generated: Mapping[str, Any], state: dict[str, Any]
) -> None:
    project_dir = ctx.root / "projects" / ctx.project
    try:
        imported = _run_chain_step(
            ctx.root, ctx.cid, CHAIN_IMPORT, {"project": ctx.project, "source": ctx.data_path},
            lambda: importer.run_import(project_dir, _resolve_source(ctx.root, ctx.data_path)),
        )
        profiled = _run_chain_step(
            ctx.root, ctx.cid, CHAIN_PROFILE, {"project": ctx.project},
            lambda: profile.generate_profile(project_dir),
        )
        selector_res = _run_selector_step(ctx)
        leaked = _run_chain_step(
            ctx.root, ctx.cid, CHAIN_AUDIT, {"project": ctx.project, "require_splits": False},
            lambda: _run_audit_step(project_dir),
        )
        build = _run_chain_step(
            ctx.root, ctx.cid, CHAIN_BUILD, {"project": ctx.project, "kind": runner.KIND_BUILD},
            lambda: _start_build_job(ctx.root, ctx.project, ctx.exec_map),
        )
    except _ChainStepError as failure:
        _recover_chain_failure(ctx.root, ctx.cid, failure, state)
        return
    job_id = str(build.get("job_id") or "")
    chat.set_job(ctx.root, ctx.cid, job_id)
    state["scaffold_project"] = None
    refs = [
        f"projects/{ctx.project}/{profile.PROFILE_PATH}",
        f"projects/{ctx.project}/reports/leakage.json",
    ]
    added_count = len(generated.get("added") or [])
    summary = (
        f"staging 完成：工程 {ctx.project} 已生成（新增 {added_count} 个文件）；"
        f"数据导入 {imported.get('rows', 0)} 行（拒 {imported.get('rejected', 0)} 行）；"
        f"画像 {profiled.get('rows', 0)} 行数据就绪；{_selector_note(selector_res)}"
        f"重叠审计：{leaked.get('message') or '完成'}。"
        f"构建 Job {job_id} 已起，成功后会出起训卡片。"
    )
    _append_assistant(ctx.root, ctx.cid, INTENT_ACTION, summary, refs, state)


def _reusable_scaffold_project(root: Path, state: Mapping[str, Any]) -> str | None:
    """复用脚手架记录且 project.yaml 存在且无软链越界的工程，保留失败重试递增命名。"""
    candidate = str(state.get("scaffold_project") or "").strip()
    if not candidate or not workspace.PROJECT_NAME_PATTERN.fullmatch(candidate):
        return None
    manifest = root / "projects" / candidate / "project.yaml"
    try:
        paths.assert_no_symlink_chain(manifest, root)
    except FtwError:
        return None
    if not manifest.is_file():
        return None
    return candidate


def _generate_or_reuse_scaffold(
    ctx: _StagingCtx,
    spec_mapping: dict[str, Any],
    brief_card: chat.ApprovalRecord | None,
    reused: bool,
) -> Mapping[str, Any]:
    if reused:
        return {"created": False, "added": [], "changed": [], "unchanged": []}
    gen_params: dict[str, Any] = {
        "project": ctx.project, "spec": spec_mapping,
        "idempotency_key": f"{CHAIN_KEY_PREFIX}-{ctx.cid}", "force": False,
    }
    return _run_chain_step(
        ctx.root, ctx.cid, TOOL_CODE_GENERATE, gen_params,
        lambda: run_tool(
            TOOL_CODE_GENERATE, gen_params, approval=brief_card, executors=ctx.exec_map
        ),
    )


def _run_staging_chain(
    root: Path, cid: str, state: dict[str, Any], executors: Mapping[str, Any] | None
) -> None:
    """approved 之后的自动链：支持标准导入构建链与 synth/search 无数据脚手架分支。"""
    exec_map: dict[str, Any] = {**dict(executors or {}), "root": root}
    conversation = chat.get_conversation(root, cid)
    slots = dict(state["slots"])
    data_strategy = str(state.get(SLOT_DATA_STRATEGY) or slots.get(SLOT_DATA_STRATEGY) or "")
    data_path = str(slots.get(SLOT_DATA_PATH) or "").strip()
    source_exists = bool(data_path) and _resolve_source(root, data_path).is_file()
    no_data_branch = (
        data_strategy in (DATA_STRATEGY_SYNTH, DATA_STRATEGY_SEARCH) and not source_exists
    )
    if not no_data_branch and exec_map.get(EXEC_START_DETACHED) is None:
        return
    brief = conversation.brief or _load_brief_yaml(root, cid) or {}
    reused_name = _reusable_scaffold_project(root, state)
    name = reused_name or next_project_name(root, conversation.title)
    brief_cards = chat.list_approvals(root, cid, kind=ApprovalKind.BRIEF.value, status="approved")
    brief_card = brief_cards[-1] if brief_cards else None
    target = _valid_target_alias(state.get(SLOT_TARGET) or slots.get(SLOT_TARGET)) or "local"
    spec_mapping = draft_spec_mapping(brief, slots)
    spec_mapping["metadata"]["name"] = name
    spec_mapping["training"]["target"] = target
    ctx = _StagingCtx(
        root=root, cid=cid, project=name, target=target,
        model_slot=str(slots.get(SLOT_BASE_MODEL) or "").strip(),
        data_strategy=data_strategy, data_path=data_path, exec_map=exec_map,
    )
    chat.transition(
        root, cid, ChatState.STAGING.value, actor="planner",
        reason="简报批准，进入工程生成（09 §8 #6）",
        project=name, stage=ConversationStage.CODEGEN.value,
    )
    try:
        generated = _generate_or_reuse_scaffold(
            ctx, spec_mapping, brief_card, reused_name is not None
        )
    except _ChainStepError as failure:
        _recover_chain_failure(root, cid, failure, state)
        return
    if no_data_branch:
        _finish_no_data_scaffold(ctx, generated, state)
        return
    _run_standard_staging(ctx, generated, state)


def _reply_job_status(
    root: Path,
    cid: str,
    state: dict[str, Any],
    tool_refs: list[str],
    executors: Mapping[str, Any] | None,
) -> None:
    """状态询问的实质回话（chat-e2e UX 缺口 1）：job.status 工具对 + 单行摘要。

    「训练完了吗/结果如何」这类问句在 running/done 态最高频；查不到（任务
    已清理等 FtwError）就如实回话，状态机不动。
    """
    conversation = chat.get_conversation(root, cid)
    job_id = conversation.job_id or ""
    exec_map: dict[str, Any] = {**dict(executors or {}), "root": root}
    params: dict[str, Any] = {"job_id": job_id}
    try:
        result = _tool_pair(
            root, cid, TOOL_JOB_STATUS, params,
            lambda: run_tool(TOOL_JOB_STATUS, params, executors=exec_map),
        )
    except FtwError as exc:
        _append_assistant(
            root, cid, INTENT_ACTION, f"查不到任务状态：{exc}", tool_refs, state
        )
        return
    reply = f"任务 {job_id}：{result.get('status')}"
    exit_code = result.get("exit_code")
    if exit_code is not None:
        reply += f"（exit={exit_code}）"
    metrics = result.get("metrics") or {}
    loss = metrics.get("loss")
    if isinstance(loss, (int, float)):
        reply += f"，loss {loss}"
    _append_assistant(root, cid, INTENT_ACTION, reply, tool_refs, state)


def _run_deploy(
    root: Path,
    cid: str,
    state: dict[str, Any],
    executors: Mapping[str, Any] | None,
    *,
    card: chat.ApprovalRecord | None = None,
) -> None:
    """部署审批通过后起训（09 §8 #8）：train.deploy 工具对 → staging→running。

    失败（预检 10 / 并发 17）：error 消息，停留 staging——卡片仍 approved，
    修好后任意一条消息会再次触发。
    """
    active_card = card if card is not None else _approved_card(root, cid, action=None)
    if active_card is None:
        return
    payload = active_card.payload
    params = {
        "project": str(payload.get("project") or ""),
        "target": str(payload.get("target") or "local"),
        "container": True,
        "idempotency_key": f"deploy-{active_card.approval_id}",
    }
    exec_map: dict[str, Any] = {**dict(executors or {}), "root": root}
    try:
        result = _tool_pair(
            root, cid, TOOL_TRAIN_DEPLOY, params,
            lambda: run_tool(TOOL_TRAIN_DEPLOY, params, approval=active_card, executors=exec_map),
        )
    except FtwError as exc:
        # 这张卡已尝试且失败：记下来，下一轮不再自动重试（否则用户说「先别部署」
        # 也会被无视）。要再部署就重新确认、生成新卡。
        failed = list(state.get("deploy_failed") or [])
        if active_card.approval_id not in failed:
            failed.append(active_card.approval_id)
        state["deploy_failed"] = failed
        _save_planner_state(root, cid, state)
        _append_error(root, cid, exc, retryable=True)
        return
    job_id = str(result.get("job_id") or "")
    chat.transition(
        root, cid, ChatState.RUNNING.value, actor="planner",
        reason="部署审批通过，起训（09 §8 #8）", job_id=job_id or None,
        stage=ConversationStage.OPS.value,
    )
    _retire_approval_id(state, active_card.approval_id)
    _append_assistant(
        root, cid, INTENT_ACTION,
        f"已起训 {job_id}，日志见 GUI 日志流（job.status / job.logs 可随时查）。", [], state,
    )


def _request_stop(
    root: Path, cid: str, conversation: chat.Conversation, state: dict[str, Any]
) -> None:
    """运行中请求停止（08 §1 第 7 轮）：出停止卡片，批准后下一回合执行 train.stop。"""
    job_id = conversation.job_id
    if not job_id:
        _append_assistant(
            root, cid, INTENT_ACTION, "当前会话没有在跑的训练 Job，无需停止。", [], state,
        )
        return
    pending = chat.list_approvals(root, cid, kind=ApprovalKind.DEPLOY.value, status="pending")
    if any(record.payload.get("action") == ACTION_STOP for record in pending):
        _append_assistant(
            root, cid, INTENT_ACTION, "已有待批准的停止卡片，批准后即执行。", [], state,
        )
        return
    expires_at = (
        datetime.now(UTC) + timedelta(minutes=BRIEF_EXPIRES_MINUTES)
    ).isoformat(timespec="seconds")
    project = conversation.project
    if not project:
        try:
            project = jobs.get_job(root, job_id).project
        except FtwError:
            project = None
    if not project:
        _append_assistant(
            root,
            cid,
            INTENT_ACTION,
            f"无法确定任务 {job_id} 所属工程，暂不能签发停止审批卡。",
            [],
            state,
        )
        return
    stop_payload: dict[str, Any] = {
        "action": ACTION_STOP,
        "job_id": job_id,
        "project": project,
        "reason": "用户请求停止（R1 人工显式）",
    }
    record = chat.create_approval(
        root, cid, ApprovalKind.DEPLOY.value,
        stop_payload,
        summary=f"停止训练 {job_id}：批准后执行 train.stop（R1 唯一杀进程出口）"
        [:APPROVAL_SUMMARY_MAX],
        expires_at=expires_at,
    )
    state["stop_approval_id"] = record.approval_id
    _append_assistant(
        root, cid, INTENT_ACTION, "已出停止卡片：批准后执行 train.stop（人工显式停）。", [], state,
    )


def _run_stop(
    root: Path,
    cid: str,
    state: dict[str, Any],
    executors: Mapping[str, Any] | None,
    *,
    card: chat.ApprovalRecord | None = None,
) -> None:
    """停止卡已批准（09 §8 #11）：train.stop 工具对 → running→cancelled。"""
    active_card = card if card is not None else _approved_card(root, cid, action=ACTION_STOP)
    if active_card is None:
        return
    params = {
        "job_id": str(active_card.payload.get("job_id") or ""),
        "grace_s": 5,
        "idempotency_key": f"stop-{active_card.approval_id}",
    }
    exec_map: dict[str, Any] = {**dict(executors or {}), "root": root}
    try:
        result = _tool_pair(
            root, cid, TOOL_TRAIN_STOP, params,
            lambda: run_tool(TOOL_TRAIN_STOP, params, approval=active_card, executors=exec_map),
        )
    except FtwError as exc:
        _append_error(root, cid, exc, retryable=True)
        return
    # 真实链路里 supervisor 钩子可能已抢先迁移（cancelled），容忍 31
    _transition_tolerant(root, cid, ChatState.CANCELLED.value, reason="人工停止（09 §8 #11）")
    _retire_approval_id(state, active_card.approval_id)
    _append_assistant(
        root, cid, INTENT_ACTION,
        f"已停止 {result.get('job_id')}（状态 {result.get('status')}）。", [], state,
    )


def _run_spec_field(
    root: Path,
    cid: str,
    conversation: chat.Conversation,
    turn: Turn,
    state: dict[str, Any],
    tool_refs: list[str],
    user_input: str,
) -> None:
    """改参数诉求（L2）：apply_spec_field 全链，回填 diff 摘要消息（REQ-EDIT-006）。"""
    del user_input  # patch 已由 backend 塞进 slot_updates，无需重算
    project = conversation.project
    if not project:
        _no_project_reply(root, cid, turn.intent, state)
        return
    patch = turn.slot_updates.get(SPEC_PATCH_KEY)
    if not isinstance(patch, dict) or not patch:
        _append_assistant(
            root, cid, turn.intent,
            "没识别出要改的参数值。试一下：「把 epochs 改成 5」「lr 调 2e-5」。",
            list(tool_refs), state,
        )
        return
    try:
        result = code_proposals.apply_spec_field(
            root, project, patch, actor="planner", source=edits.EditSource.AGENT
        )
    except FtwError as exc:
        _append_error(root, cid, exc, retryable=False)
        return
    reply = (
        f"已按 Spec 改完并再生成：写入 {len(result['written'])} 个文件，"
        f"verify {'通过' if result['verify_passed'] else '未过'}，"
        f"提交 {result['commit'] or '（无内容变化）'}。"
    )
    if result["pending"]:
        reply += (
            "有手改保护的文件未覆盖（.ftflow-new 已就位，待人工合并）："
            + "、".join(result["pending"])
            + "。"
        )
    if conversation.state == ChatState.RUNNING.value:
        reply += "训练进行中：改动对下一轮启动生效（R7）。"
    report = str(result.get("verify_report") or "")
    refs = [ref for ref in [report, *tool_refs] if ref and (root / ref).exists()]
    _append_assistant(root, cid, turn.intent, reply, refs, state)


def _run_code_edit(
    root: Path,
    cid: str,
    conversation: chat.Conversation,
    turn: Turn,
    state: dict[str, Any],
    tool_refs: list[str],
    user_input: str,
) -> None:
    """代码类诉求：code.propose（L2）→ 预检过才出 kind=code 卡片（REQ-EDIT-002）。"""
    project = conversation.project
    if not project:
        _no_project_reply(root, cid, turn.intent, state)
        return
    route = code_proposals.route_intent(user_input)
    params: dict[str, Any] = {
        "project": project,
        "instruction": user_input,
        "files": [route.file] if route.file else None,
        "base_rev": None,
    }
    try:
        result = _tool_pair(
            root, cid, TOOL_CODE_PROPOSE, params,
            lambda: run_tool(TOOL_CODE_PROPOSE, params, executors={"root": root}),
        )
    except FtwError as exc:
        _append_error(root, cid, exc, retryable=False)
        return
    preflight = result.get("preflight") or {}
    if not preflight.get("verify_ok"):
        problems = "；".join(
            f"{issue.get('check')}: {issue.get('message')}"
            for issue in (preflight.get("issues") or [])[:5]
        )
        _append_assistant(
            root, cid, turn.intent,
            f"提案预检未过，不入确认队列：{problems}",
            list(tool_refs), state,
        )
        return
    if result.get("awaiting_edit"):
        target_list = "、".join(row["path"] for row in result.get("files") or [])
        _append_assistant(
            root,
            cid,
            turn.intent,
            f"当前为规则模式，未自动生成 {target_list or '目标文件'} 的代码改动，"
            "不发放空内容审批卡片。请在 GUI 文件编辑器中直接编辑保存，"
            "或通过外部 Agent 提交具体 diff 后再审批落盘。",
            [ref for ref in [result["diff_ref"], *tool_refs] if ref],
            state,
        )
        return
    payload = {
        "proposal_id": result["proposal_id"],
        "project": project,
        "files": result["files"],
        "diff_ref": result["diff_ref"],
        "verify_before": True,
    }
    summary = f"代码修改提案 {result['proposal_id']}："
    summary += "、".join(f"{row['path']}({row['action']})" for row in result["files"])
    summary += "；预检通过，批准后落盘"
    expires_at = (
        datetime.now(UTC) + timedelta(minutes=BRIEF_EXPIRES_MINUTES)
    ).isoformat(timespec="seconds")
    # 卡片经 list_approvals(kind=code) 消费，不占 state.approval_id（那是简报卡的位置）。
    chat.create_approval(
        root, cid, ApprovalKind.CODE.value, payload,
        summary=summary[:APPROVAL_SUMMARY_MAX],
        expires_at=expires_at, diff_ref=result["diff_ref"],
    )
    _append_assistant(
        root, cid, turn.intent,
        "提案已就绪，待批准落盘。",
        [ref for ref in [result["diff_ref"], *tool_refs] if ref], state,
    )


def _run_code_apply(root: Path, cid: str, state: dict[str, Any]) -> None:
    """code 卡已批准（L3，R4）：code.apply 工具对 → 回填落盘/回滚结论。"""
    card = _approved_code_card(root, cid)
    if card is None:
        return
    consumed = list(state.get("code_applied") or [])
    if card.approval_id in consumed:
        return  # 已消费的卡不再重复执行（状态文件记 id，消息不刷屏）
    payload = card.payload
    project = str(payload.get("project") or "")
    proposal_id = (
        str(payload.get("proposal_id") or "")
        or Path(str(payload.get("diff_ref") or "")).stem
    )
    params = {
        "proposal_id": proposal_id,
        "project": project,
        "yes": True,
        "idempotency_key": f"apply-code-{card.approval_id}",
    }
    try:
        result = _tool_pair(
            root, cid, TOOL_CODE_APPLY, params,
            lambda: run_tool(
                TOOL_CODE_APPLY, params, approval=card, executors={"root": root}
            ),
        )
    except FtwError as exc:
        # 失败也消费这张卡：否则每轮消息都会重试同一次落盘。
        consumed = list(state.get("code_applied") or [])
        if card.approval_id not in consumed:
            consumed.append(card.approval_id)
        state["code_applied"] = consumed
        _save_planner_state(root, cid, state)
        _append_error(root, cid, exc, retryable=True)
        return
    consumed.append(card.approval_id)
    state["code_applied"] = consumed
    _save_planner_state(root, cid, state)
    files = "、".join(
        f"{row.get('path')}({row.get('action')})" for row in result.get("applied") or []
    )
    if result.get("rolled_back"):
        reply = (
            f"提案 {proposal_id} 落盘后 verify 未过，已整体回滚（REQ-EDIT-003）。"
            f"涉及文件：{files or '（无）'}；"
            f"原因见 agent/edits/{project}.jsonl 审计与 verify 报告。"
        )
    else:
        applied = result.get("applied") or []
        reply = f"提案 {proposal_id} 已落盘 {len(applied)} 个文件（{files}），verify 通过。"
    _append_assistant(root, cid, INTENT_EDIT, reply, [], state)


def _confirm_brief(
    root: Path,
    cid: str,
    conversation: chat.Conversation,
    turn: Turn,
    state: dict[str, Any],
    tool_refs: list[str],
    executors: Mapping[str, Any] | None = None,
) -> None:
    """briefing 态收到 confirm（09 §8 #5）：先编译校验，再落审批与状态。

    编译对象是「即将创建工程的 Spec 草稿映射」（工程此刻尚不存在，工程级写入
    归 T-M1-12 staging 链）；validate_mapping 0 错 → decide_approval(approve)
    → briefing→approved → 同步触发 staging 自动链（08 §0 R4：请求内执行）。
    失败 → 422 语义错误消息，approvals 不落 approved、状态仍 briefing（G-CHAT-002）。
    """
    approval_id = state.get("approval_id")
    record = chat.get_approval(root, cid, str(approval_id)) if approval_id else None
    brief_ref = _brief_ref(cid)
    if record is None or record.kind != ApprovalKind.BRIEF or record.status != "pending":
        _append_assistant(
            root,
            cid,
            turn.intent,
            "没有待确认的简报卡片（可能已决策或过期）。请改需求重新生成简报。",
            list(tool_refs),
            state,
        )
        return
    brief = conversation.brief or _load_brief_yaml(root, cid) or {}
    draft = draft_spec_mapping(brief, state["slots"])
    errors = validate_mapping(draft)
    if errors:
        detail = "；".join(f"{error.loc}: {error.message}" for error in errors)
        _append_assistant(
            root,
            cid,
            turn.intent,
            f"简报编译未过（422 语义），审批不落 approved、状态不变：{detail}",
            [brief_ref],
            state,
        )
        return
    chat.decide_approval(root, cid, record.approval_id, "approve")
    chat.transition(
        root, cid, ChatState.APPROVED.value, actor="planner", reason="简报审批通过（09 §8 #5）"
    )
    reply = (
        "简报已批准：/task/brief 编译 0 错误，goal 同步 metadata.goal、基座同步 model.id。"
        "工程生成与部署审批在下一阶段（staging）继续。"
    )
    _append_assistant(root, cid, turn.intent, reply, [brief_ref], state)
    _run_staging_chain(root, cid, state, executors)



def _dispatch_chat_action(
    ctx: _TurnExecCtx, actions: tuple[str, ...], state: dict[str, Any]
) -> bool:
    if ACTION_REOPEN in actions:
        _action_reopen(ctx, state)
        return True
    if ACTION_EVAL in actions:
        _action_eval(ctx, state)
        return True
    if ACTION_EXPORT in actions:
        _action_export(ctx, state)
        return True
    if ACTION_PLAYGROUND in actions:
        _action_playground(ctx, state)
        return True
    if ACTION_TARGETS in actions:
        _action_targets(ctx, state)
        return True
    if ACTION_DIAGNOSE in actions:
        _action_diagnose(ctx, state)
        return True
    if ACTION_LOGS in actions:
        _action_logs(ctx, state)
        return True
    if ACTION_STATUS in actions and ctx.conversation.job_id:
        _reply_job_status(ctx.root, ctx.cid, state, ctx.tool_refs, ctx.exec_map)
        return True
    if ctx.current == ChatState.RUNNING and ACTION_STOP in actions:
        _request_stop(ctx.root, ctx.cid, ctx.conversation, state)
        return True
    return False



def _handle_brief_decision(
    root: Path,
    cid: str,
    decision: str,
    state: dict[str, Any],
    exec_map: Mapping[str, Any],
) -> None:
    conversation = chat.get_conversation(root, cid)
    if decision == "approve":
        if conversation.state == ConversationState.BRIEFING.value:
            chat.transition(
                root, cid, ConversationState.APPROVED.value,
                actor="human", reason="简报审批通过（09 §8 #5）",
            )
        _run_staging_chain(root, cid, state, exec_map)
    elif conversation.state == ConversationState.BRIEFING.value:
        chat.transition(
            root, cid, ConversationState.CLARIFYING.value,
            actor="human", reason="简报卡片被拒（09 §8 #4）",
        )
