"""对话 planner 的 ChatBackend：Protocol + rule/llm 双实现（T-M1-09，REQ-M1-003）。

依据：docs/design/agent-workflow/08-m1-scope.md §2/§3 与 docs/adr/0016-planner-llm-provider.md。
边界（AGENTS §3.5、§2.6 R3）：backend 只产出 Turn（意图、槽位增量、回复文案、
状态建议、动作建议），不执行工具、不做文件 IO、不持有训练进程；工具执行由
planner 胶水（确定性代码）负责，backend 不 import supervisor/api。

模块约定（供 T-M1-08 会话域与批次 4 胶水对齐）：
- ChatState 复用 core.chat.ConversationState，本模块不重定义；
- history 每条是消息 dict，至少含 role/content（content 为纯文本）；assistant
  条目可带 intent 键，rule 后端据此判「连续 2 轮 off_topic → escalate」；
- slot_updates 的保留键 ``brief``：进入 briefing 时由后端确定性合成简报，
  胶水读它写 agent/chat/<cid>/brief-v1.yaml 与 conversations.brief_json；
- next_state 只在「与当前状态不同、且落在 08 §2 允许的推进」时给非 None；
  drafting 直达 briefing 是 08 §2 边界情况要求（09 §8 迁移表尚无该边，
  胶水若按表拦截需先补表，见交付报告遗留问题）；
- 槽位值类型：data_path/acceptance/base_model/constraint 为 str，
  non_goal 为 list[str]；「跳过」只对 constraint/non_goal 生效，落显式默认值。

T-M1-11 编排（本文件后半）：``handle_user_message`` 同步驱动一回合——
user 消息补齐 → history → backend.turn → task.analyze 工具对落库（经
agent.tools 注册表，无 shell 拼串）→ 槽位合并持久化 → 状态迁移 / 简报卡片 /
确认编译（validate_mapping 0 错 → approved，G-CHAT-002）。会话工作态（槽位、
assistant 意图序列、当前审批 id）落 ``agent/chat/<cid>/planner-state.json``：
conversations 表没有槽位列（09 §1 DDL 不动），brief_json 只放简报
（task.brief 形状），草稿文件可删可重建。

T-M1-12/13（执行链与终态回填）：approved 之后触发 staging 自动链
（工程生成 → run_import → 画像 → 只读重叠审计 → KIND_BUILD 构建 Job）；
构建 Job 终态成功由 core.chat.on_job_terminal 出 kind=deploy 起训卡片，
planner 在下一回合经 train.deploy 起训（staging→running）；训练 Job 终态
由本模块 ``on_job_terminal``（供组合根注册的监听器）回填 train_report：
succeeded → running→done，failed → 只读诊断回话后 running→failed（09 §8
#10），cancelled → running→cancelled。执行体（supervisor/deploy 函数）经
``Executors`` dataclass 注入，本模块不 import supervisor/api 两个执行层
（分层 grep 门禁）；批次 4/5 在组合根装配。

11c 对话改码（ADR-0017）：RuleChatBackend 意图表加 ``edit_code``——命中
SPEC_PARAM_MAP 字段词的改参数诉求出 actions=("spec_field", patch)（slot_updates
保留键 spec_field_patch），代码类诉求出 actions=("code_edit",)；胶水
``_run_spec_field`` / ``_run_code_edit`` / ``_run_code_apply`` 负责执行，落盘
全经 core（edits/code_proposals，R3），route 与 patch 由
code_proposals.route_intent 确定性给出（与漂移检测共用一张表）。
模块拆分（零循环依赖）：
- ``_planner_types.py``：常量、正则词表、提示词、Protocol、Executors 与 LLM 配置类型；
- ``_planner_backends.py``：槽位、简报、RuleChatBackend 与 LLM 解析/请求（含 SSRF 校验）；
- ``_planner_state.py``：工作态持久化、工具对/链辅助、审批卡生命周期、简报与终态报告/卡片；
- ``_planner_actions.py``：staging 链、起停部署、对话改码与后训练对话动作；
- ``_planner_plans.py``：11b 任务计划 CRUD（plan-vNNN.yaml）。
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from ftflow.agent import tools
from ftflow.agent._planner_actions import (
    _action_diagnose,
    _action_eval,
    _action_export,
    _action_logs,
    _action_playground,
    _action_reopen,
    _action_targets,
    _confirm_brief,
    _dispatch_chat_action,
    _finish_no_data_scaffold,
    _generate_or_reuse_scaffold,
    _handle_brief_decision,
    _reply_job_status,
    _request_stop,
    _reusable_scaffold_project,
    _run_approved_eval,
    _run_approved_export,
    _run_code_apply,
    _run_code_edit,
    _run_deploy,
    _run_selector_step,
    _run_spec_field,
    _run_staging_chain,
    _run_standard_staging,
    _run_stop,
    _selector_note,
    _StagingCtx,
)
from ftflow.agent._planner_backends import (
    RuleChatBackend,
    _build_llm_prompt,
    _detect_actions,
    _edit_intent_turn,
    _first_path,
    _http_complete,
    _LlmTurnCtx,
    _merge_slots,
    _optional_str,
    _parse_llm_actions,
    _parse_llm_response,
    _resolve_endpoint_key,
    _resolve_llm_turn,
    compose_brief,
    detect_data_strategy,
    draft_spec_mapping,
    extract_slots,
    slot_gaps,
)
from ftflow.agent._planner_plans import (
    PLAN_API_VERSION,
    PLAN_KIND,
    PLAN_MODE,
    PLAN_NAME_PATTERN,
    PLAN_STAGES,
    PLAN_STATUS_CONFIRMED,
    PLAN_STATUS_DRAFT,
    PLAN_STATUS_SUPERSEDED,
    active_plan,
    confirm_plan,
    create_plan,
    plans_dir,
    revise_plan,
)
from ftflow.agent._planner_state import (
    _append_error,
    _approved_card,
    _approved_code_card,
    _AssistantReply,
    _build_history,
    _CardScope,
    _data_strategy_card_and_link,
    _ensure_user_message,
    _enter_briefing,
    _load_approved_deploy_card,
    _load_brief_yaml,
    _load_planner_state,
    _parse_eval_max_new_tokens,
    _reject_pending_brief,
    _resolve_source,
    _run_task_analyze,
    _sanitize_target_row,
    _save_assistant,
    _save_planner_state,
    _TurnExecCtx,
    backfill_job_terminal,
    next_project_name,
    on_job_terminal,
    slug_project_name,
)
from ftflow.agent._planner_types import (
    _BRIEF_EMIT_STATES,
    _CODE_EDIT_BLOCKED_STATES,
    _NON_EDITABLE_STATES,
    ACTION_CODE_EDIT,
    ACTION_CONFIRM_BRIEF,
    ACTION_DEPLOY,
    ACTION_DIAGNOSE,
    ACTION_ESCALATE,
    ACTION_EVAL,
    ACTION_EXPORT,
    ACTION_LOGS,
    ACTION_PLAYGROUND,
    ACTION_REOPEN,
    ACTION_SPEC_FIELD,
    ACTION_STATUS,
    ACTION_STOP,
    ACTION_TARGETS,
    ANTHROPIC_MAX_TOKENS,
    ANTHROPIC_PROVIDER,
    ANTHROPIC_VERSION,
    APPROVAL_SUMMARY_MAX,
    BRIEF_EXPIRES_MINUTES,
    BRIEF_KEY,
    BRIEF_YAML_NAME,
    CARD_SUMMARY_MAX,
    CHAIN_AUDIT,
    CHAIN_BUILD,
    CHAIN_IMPORT,
    CHAIN_KEY_PREFIX,
    CHAIN_PROFILE,
    DATA_STRATEGY_SEARCH,
    DATA_STRATEGY_SYNTH,
    DATA_STRATEGY_UPLOAD,
    DEFAULT_CONSTRAINT,
    DEFAULT_EVAL_MAX_NEW_TOKENS,
    DEFAULT_EXPORT_FMT,
    DEFAULT_EXPORT_QUANT,
    DEFAULT_NON_GOAL,
    DEFAULT_NOVICE_ACCEPTANCE,
    DRAFT_PROJECT_NAME,
    INTENT_ACTION,
    INTENT_CONFIRM,
    INTENT_EDIT,
    INTENT_OFF_TOPIC,
    INTENT_PROVIDE_INFO,
    INTENT_REVISE,
    LLM_ACTIONS_ALLOWLIST,
    LLM_INTENTS,
    LLM_SYSTEM_PROMPT,
    LLM_TIMEOUT_S,
    MAX_QUESTIONS_PER_TURN,
    OFF_TOPIC_ESCALATE_AFTER,
    PLANNER_STATE_NAME,
    REQUIRED_SLOTS,
    SLOT_ACCEPTANCE,
    SLOT_BASE_MODEL,
    SLOT_CONSTRAINT,
    SLOT_DATA_PATH,
    SLOT_DATA_STRATEGY,
    SLOT_KEYS,
    SLOT_NON_GOAL,
    SLOT_QUESTIONS,
    SLOT_TARGET,
    SLUG_FALLBACK,
    SLUG_MAX,
    SPEC_PATCH_KEY,
    ChatBackend,
    ChatBackendError,
    ChatState,
    DispatchStop,
    DispatchTrain,
    Executors,
    LlmBackendConfig,
    LlmEndpoint,
    StartDetached,
    StopJob,
    Turn,
)
from ftflow.core import chat, settings
from ftflow.core.chat import ApprovalKind, ChatCard, DeepLink, MessageRole, MessageType
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_INTERNAL, FtwError
from ftflow.core.spec import validate_mapping

__all__ = [
    "ACTION_CODE_EDIT",
    "ACTION_CONFIRM_BRIEF",
    "ACTION_DEPLOY",
    "ACTION_DIAGNOSE",
    "ACTION_ESCALATE",
    "ACTION_EVAL",
    "ACTION_EXPORT",
    "ACTION_LOGS",
    "ACTION_PLAYGROUND",
    "ACTION_REOPEN",
    "ACTION_SPEC_FIELD",
    "ACTION_STATUS",
    "ACTION_STOP",
    "ACTION_TARGETS",
    "ANTHROPIC_MAX_TOKENS",
    "ANTHROPIC_PROVIDER",
    "ANTHROPIC_VERSION",
    "APPROVAL_SUMMARY_MAX",
    "BRIEF_EXPIRES_MINUTES",
    "BRIEF_KEY",
    "BRIEF_YAML_NAME",
    "CARD_SUMMARY_MAX",
    "CHAIN_AUDIT",
    "CHAIN_BUILD",
    "CHAIN_IMPORT",
    "CHAIN_KEY_PREFIX",
    "CHAIN_PROFILE",
    "ChatBackend",
    "ChatBackendError",
    "ChatState",
    "DATA_STRATEGY_SEARCH",
    "DATA_STRATEGY_SYNTH",
    "DATA_STRATEGY_UPLOAD",
    "DEFAULT_CONSTRAINT",
    "DEFAULT_EVAL_MAX_NEW_TOKENS",
    "DEFAULT_EXPORT_FMT",
    "DEFAULT_EXPORT_QUANT",
    "DEFAULT_NON_GOAL",
    "DEFAULT_NOVICE_ACCEPTANCE",
    "DRAFT_PROJECT_NAME",
    "DispatchStop",
    "DispatchTrain",
    "Executors",
    "INTENT_ACTION",
    "INTENT_CONFIRM",
    "INTENT_EDIT",
    "INTENT_OFF_TOPIC",
    "INTENT_PROVIDE_INFO",
    "INTENT_REVISE",
    "LLM_ACTIONS_ALLOWLIST",
    "LLM_INTENTS",
    "LLM_SYSTEM_PROMPT",
    "LLM_TIMEOUT_S",
    "LlmBackendConfig",
    "LlmChatBackend",
    "LlmEndpoint",
    "MAX_QUESTIONS_PER_TURN",
    "OFF_TOPIC_ESCALATE_AFTER",
    "PLANNER_STATE_NAME",
    "PLAN_API_VERSION",
    "PLAN_KIND",
    "PLAN_MODE",
    "PLAN_NAME_PATTERN",
    "PLAN_STAGES",
    "PLAN_STATUS_CONFIRMED",
    "PLAN_STATUS_DRAFT",
    "PLAN_STATUS_SUPERSEDED",
    "REQUIRED_SLOTS",
    "RuleChatBackend",
    "SLOT_ACCEPTANCE",
    "SLOT_BASE_MODEL",
    "SLOT_CONSTRAINT",
    "SLOT_DATA_PATH",
    "SLOT_DATA_STRATEGY",
    "SLOT_KEYS",
    "SLOT_NON_GOAL",
    "SLOT_QUESTIONS",
    "SLOT_TARGET",
    "SLUG_FALLBACK",
    "SLUG_MAX",
    "SPEC_PATCH_KEY",
    "StartDetached",
    "StopJob",
    "Turn",
    "active_plan",
    "backfill_job_terminal",
    "brief_compile_errors",
    "build_backend",
    "build_backend_for_workspace",
    "build_backend_from_env",
    "compose_brief",
    "confirm_plan",
    "create_plan",
    "detect_data_strategy",
    "draft_spec_mapping",
    "extract_slots",
    "handle_user_message",
    "next_project_name",
    "on_job_terminal",
    "plans_dir",
    "revise_plan",
    "run_decision_consequences",
    "run_planner_turn",
    "slot_gaps",
    "slug_project_name",
    "tools",
    "user_message_seq",
    "_approved_card",
    "_approved_code_card",
    "_detect_actions",
    "_enter_briefing",
    "_first_path",
    "_handle_brief_decision",
    "_handle_deploy_decision",
    "_http_complete",
    "_load_brief_yaml",
    "_load_planner_state",
    "_optional_str",
    "_parse_eval_max_new_tokens",
    "_parse_llm_actions",
    "_parse_llm_response",
    "_request_stop",
    "_resolve_endpoint_key",
    "_resolve_source",
    "_reusable_scaffold_project",
    "_run_approved_eval",
    "_run_approved_export",
    "_run_code_apply",
    "_run_code_edit",
    "_run_deploy",
    "_run_spec_field",
    "_run_staging_chain",
    "_run_stop",
    "_sanitize_target_row",
    "_save_planner_state",
    "_action_diagnose",
    "_action_eval",
    "_action_export",
    "_action_logs",
    "_action_playground",
    "_action_reopen",
    "_action_targets",
    "_confirm_brief",
    "_dispatch_chat_action",
    "_finish_no_data_scaffold",
    "_generate_or_reuse_scaffold",
    "_reply_job_status",
    "_run_selector_step",
    "_run_standard_staging",
    "_selector_note",
    "_StagingCtx",
]

# ---------------------------------------------------------------------------
# LlmChatBackend 与 backend 工厂（留在本门面以便 monkeypatch 拦截
# planner._http_complete / planner.build_backend_from_env）。
# ---------------------------------------------------------------------------


class LlmChatBackend:
    """LLM 后端（ADR-0016）：LLM 只做理解，状态机/简报仍走 rule 的确定性逻辑。

    降级口径（ADR-0016 条件 2）：调用失败/超时/返回不合 schema → 整回合退回
    fallback 并在 reply 标注「已降级 rule」；不做自动重试（确定性降级优先）。
    caller 是测试注入点：传入则不打网络（M1 全部测试走 stub）。
    """

    name = "llm"

    def __init__(
        self,
        provider: str,
        model: str,
        api_key_env: str | None = None,
        timeout_s: int = LLM_TIMEOUT_S,
        fallback: ChatBackend | None = None,
        base_url: str | None = None,
        caller: Callable[[str], str] | None = None,
    ) -> None:
        if not provider or not model:
            raise ChatBackendError(
                "LlmChatBackend 需要 provider 与 model（复用 DistillSpec.teacher 口径）",
                code=EXIT_CONFIG,
                hint="在 project.yaml 的 distill.teacher 配 provider/model/base_url/api_key_env",
            )
        self._endpoint = LlmEndpoint(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
        )
        self._timeout_s = timeout_s
        self._fallback: ChatBackend = fallback if fallback is not None else RuleChatBackend()
        self._caller = caller

    @classmethod
    def from_config(cls, cfg: LlmBackendConfig) -> LlmChatBackend:
        """从结构化配置对象装配后端（支持闭包 secret_getter 与 <= 5 参数规则）。"""
        instance = cls(
            provider=cfg.endpoint.provider,
            model=cfg.endpoint.model,
            api_key_env=cfg.endpoint.api_key_env,
            timeout_s=cfg.timeout_s,
            fallback=cfg.fallback,
            base_url=cfg.endpoint.base_url,
            caller=cfg.caller,
        )
        instance._endpoint = cfg.endpoint
        return instance

    def turn(
        self,
        state: ChatState,
        slots: dict[str, Any],
        history: list[dict[str, Any]],
        user_input: str,
    ) -> Turn:
        if state not in _CODE_EDIT_BLOCKED_STATES:
            edit_turn = _edit_intent_turn(user_input)
            if edit_turn is not None:
                return edit_turn
        prompt = self._build_prompt(state, slots, history, user_input)
        try:
            intent, updates, reply, llm_actions = _parse_llm_response(self._complete(prompt))
        except Exception as exc:  # ADR-0016 条件 2：任何失败一律降级，不外泄
            base = self._fallback.turn(state, slots, history, user_input)
            try:
                key = _resolve_endpoint_key(self._endpoint)
            except (FtwError, OSError):
                key = ""
            extra = (key,) if key else ()
            reason = settings.scrub_secrets(str(exc) or "未知错误", extra)
            return replace(base, reply=f"{base.reply}\n（已降级 rule：{reason}）")
        return self._resolve_llm(_LlmTurnCtx(
            state=state, intent=intent, updates=updates, reply=reply,
            slots=slots, history=history, user_input=user_input, llm_actions=llm_actions,
        ))

    def _complete(self, prompt: str) -> str:
        if self._caller is not None:
            return self._caller(prompt)
        return _http_complete(self._endpoint, prompt, self._timeout_s)


    def _build_prompt(
        self,
        state: ChatState,
        slots: dict[str, Any],
        history: list[dict[str, Any]],
        user_input: str,
    ) -> str:
        return _build_llm_prompt(state, slots, history, user_input)

    def _resolve_llm(self, ctx: _LlmTurnCtx) -> Turn:
        return _resolve_llm_turn(ctx)


def build_backend(config: Mapping[str, Any] | None, explicit: str | None = None) -> ChatBackend:
    """组合根入口（ADR-0016 三条件分界，provider 复用 DistillSpec.teacher 口径）。

    1. config 缺 provider/model（或整体为 None）→ RuleChatBackend，不报错；
    2. config 齐全 → LlmChatBackend（内部自带 rule 降级）；
    3. explicit == "llm" 而 provider 缺失 → ChatBackendError；explicit == "rule" 强制 rule。
    """
    provider = str((config or {}).get("provider") or "").strip()
    model = str((config or {}).get("model") or "").strip()
    configured = bool(provider) and bool(model)
    rule = RuleChatBackend()
    if explicit == "llm" and not configured:
        raise ChatBackendError(
            "显式指定 backend=llm，但未配置 LLM provider（provider/model 缺失）",
            code=EXIT_CONFIG,
            hint="在 project.yaml 写 distill.teacher"
            "（provider/model/base_url/api_key_env），或改用 rule",
        )
    if explicit == "rule" or not configured:
        return rule
    return LlmChatBackend(
        provider=provider,
        model=model,
        api_key_env=_optional_str(config, "api_key_env"),
        base_url=_optional_str(config, "base_url"),
        timeout_s=int((config or {}).get("timeout_s") or LLM_TIMEOUT_S),
        fallback=rule,
    )


def build_backend_from_env() -> ChatBackend:
    """按环境变量构造对话后端：显式配了 FTFLOW_LLM_MODEL 与 base_url 时启用 LLM，否则回退 rule。

    OPENAI_BASE_URL 仅在显式配置了 FTFLOW_LLM_MODEL 时作为兜底 base_url，
    避免宿主环境已有 OPENAI_* 环境变量意外劫持无配置路径与普通测试。
    """
    model = os.environ.get("FTFLOW_LLM_MODEL", "").strip()
    if not model:
        return RuleChatBackend()
    base_url = (
        os.environ.get("FTFLOW_LLM_BASE_URL", "").strip()
        or os.environ.get("OPENAI_BASE_URL", "").strip()
    )
    if not base_url:
        return RuleChatBackend()
    provider = os.environ.get("FTFLOW_LLM_PROVIDER", "").strip() or "openai"
    api_key_env: str | None = None
    if os.environ.get("FTFLOW_LLM_API_KEY", "").strip():
        api_key_env = "FTFLOW_LLM_API_KEY"
    elif os.environ.get("OPENAI_API_KEY", "").strip():
        api_key_env = "OPENAI_API_KEY"
    return build_backend(
        {
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "api_key_env": api_key_env,
        }
    )


def build_backend_for_workspace(root: Path) -> ChatBackend:
    """优先使用工作区 chat_llm 设置（闭包读密钥，不写 os.environ）；否则回退 env。"""
    slot = settings.load_settings(root).chat_llm
    provider = slot.provider.strip()
    model = slot.model.strip()
    base_url = slot.base_url.strip()
    if provider and model and base_url:
        endpoint = LlmEndpoint(
            provider=provider,
            model=model,
            base_url=base_url,
            secret_getter=settings.secret_getter_for_slot(root, "chat_llm"),
        )
        return LlmChatBackend.from_config(
            LlmBackendConfig(endpoint=endpoint, fallback=RuleChatBackend())
        )
    return build_backend_from_env()


# ---------------------------------------------------------------------------
# 回合编排与审批决策门面（留在本门面以便 monkeypatch 拦截
# planner._run_deploy / planner.run_decision_consequences）。
# ---------------------------------------------------------------------------


def _run_approved_prechecks(
    root: Path,
    cid: str,
    conversation: chat.Conversation,
    state: dict[str, Any],
    exec_map: Mapping[str, Any] | None,
) -> bool:
    current = ChatState(conversation.state)
    skip_ids = set(state.get("deploy_failed") or []) | set(state.get("retired_approvals") or [])
    if current == ChatState.STAGING:
        deploy_card = _approved_card(
            root,
            cid,
            action=None,
            scope=_CardScope(project=conversation.project, exclude_ids=frozenset(skip_ids)),
        )
        if deploy_card is not None:
            _run_deploy(root, cid, state, exec_map, card=deploy_card)
            return True
    if current == ChatState.RUNNING:
        stop_card = _approved_card(
            root,
            cid,
            action=ACTION_STOP,
            scope=_CardScope(job_id=conversation.job_id, exclude_ids=frozenset(skip_ids)),
        )
        if stop_card is not None:
            _run_stop(root, cid, state, exec_map, card=stop_card)
            return True
    consumed_cards = set(state.get("code_applied") or [])
    code_card = _approved_code_card(root, cid)
    if code_card is not None and code_card.approval_id not in consumed_cards:
        _run_code_apply(root, cid, state)
        return True
    return False


def _finalize_turn_reply(ctx: _TurnExecCtx, turn: Turn, state: dict[str, Any]) -> None:
    if ctx.current == ChatState.BRIEFING and turn.next_state == ChatState.CLARIFYING:
        _reject_pending_brief(ctx.root, ctx.cid, state, "用户改需求，撤销当前简报卡片")
    next_state = turn.next_state
    if next_state == ChatState.BRIEFING and (
        BRIEF_KEY not in turn.slot_updates or ctx.current not in _BRIEF_EMIT_STATES
    ):
        next_state = None
    if next_state is not None and next_state != ctx.current:
        chat.transition(
            ctx.root, ctx.cid, next_state.value,
            actor="planner", reason=f"planner 推进（intent={turn.intent}）",
        )
    message_refs = list(ctx.tool_refs)
    if BRIEF_KEY in turn.slot_updates and ctx.current in _BRIEF_EMIT_STATES:
        message_refs = _enter_briefing(ctx.root, ctx.cid, turn.slot_updates[BRIEF_KEY], state)
    cards: list[ChatCard] | None = None
    links: list[DeepLink] | None = None
    detected_strategy = (
        detect_data_strategy(ctx.user_input) if ctx.current not in _NON_EDITABLE_STATES else None
    )
    if detected_strategy:
        state[SLOT_DATA_STRATEGY] = detected_strategy
        skip_upload_card = (
            detected_strategy == DATA_STRATEGY_UPLOAD and SLOT_DATA_PATH in turn.slot_updates
        )
        if not skip_upload_card:
            card, link = _data_strategy_card_and_link(detected_strategy, ctx.conversation.project)
            cards, links = [card], [link]
    _save_assistant(
        ctx.root, ctx.cid,
        _AssistantReply(
            intent=turn.intent, text=turn.reply, refs=message_refs, cards=cards, links=links
        ),
        state,
    )


def handle_user_message(
    root: Path,
    cid: str,
    user_input: str,
    *,
    backend: ChatBackend,
    executors: Mapping[str, Any] | None = None,
) -> None:
    """一回合编排入口（同步）：user 补齐 → history → backend.turn → 工具/状态/卡片落库。"""
    conversation = chat.get_conversation(root, cid)
    state = _load_planner_state(root, cid)
    exec_map = executors.as_mapping() if isinstance(executors, Executors) else executors
    messages = chat.messages_after(root, cid, 0)
    if _ensure_user_message(root, cid, messages, user_input):
        messages = chat.messages_after(root, cid, 0)
    history = _build_history(messages, state["assistant_intents"])
    current = ChatState(conversation.state)
    if _run_approved_prechecks(root, cid, conversation, state, exec_map):
        return
    slots_for_turn = dict(state["slots"])
    if state.get(SLOT_DATA_STRATEGY):
        slots_for_turn[SLOT_DATA_STRATEGY] = state[SLOT_DATA_STRATEGY]
    turn = backend.turn(current, slots_for_turn, history, user_input)
    tool_refs = _run_task_analyze(root, cid, conversation, user_input, exec_map)
    if current not in _NON_EDITABLE_STATES:
        merged_slots, _, _ = _merge_slots(state["slots"], turn.slot_updates)
        state["slots"] = merged_slots
    ctx = _TurnExecCtx(
        root=root, cid=cid, conversation=conversation, current=current,
        user_input=user_input, tool_refs=tool_refs, exec_map=exec_map,
    )
    if ACTION_SPEC_FIELD in turn.actions:
        _run_spec_field(root, cid, conversation, turn, state, tool_refs, user_input)
        return
    if ACTION_CODE_EDIT in turn.actions:
        _run_code_edit(root, cid, conversation, turn, state, tool_refs, user_input)
        return
    if _dispatch_chat_action(ctx, turn.actions, state):
        return
    is_brief_confirm = (
        current == ChatState.BRIEFING
        and ACTION_CONFIRM_BRIEF in turn.actions
        and BRIEF_KEY not in turn.slot_updates
    )
    if is_brief_confirm:
        _confirm_brief(root, cid, conversation, turn, state, tool_refs, exec_map)
        return
    _finalize_turn_reply(ctx, turn, state)


def user_message_seq(root: Path, cid: str, text: str) -> int:
    """本回合 user 消息 seq：planner 会幂等补齐，重复文本复用已有消息（09 §5 seq 不变）。"""
    messages = chat.messages_after(root, cid, 0)
    for message in reversed(messages):
        content = message.get("content")
        if (
            message.get("role") == MessageRole.USER.value
            and isinstance(content, dict)
            and content.get("text") == text
        ):
            return int(message["seq"])
    return int(messages[-1]["seq"]) if messages else 0


def brief_compile_errors(
    root: Path, cid: str, approval: chat.ApprovalRecord
) -> list[dict[str, Any]]:
    """09 §8 #5 前置：brief 卡 approve 先编译校验（G-CHAT-002：失败不落 approved）。"""
    conversation = chat.get_conversation(root, cid)
    brief = (
        approval.payload.get("brief")
        or conversation.brief
        or _load_brief_yaml(root, cid)
        or {}
    )
    state = _load_planner_state(root, cid)
    return [
        error.model_dump()
        for error in validate_mapping(draft_spec_mapping(brief, state["slots"]))
    ]


def _handle_deploy_decision(
    root: Path,
    cid: str,
    approval: chat.ApprovalRecord,
    state: dict[str, Any],
    exec_map: Mapping[str, Any],
) -> None:
    payload_action = approval.payload.get("action")
    if payload_action == ACTION_STOP:
        fresh = _load_approved_deploy_card(root, cid, approval, ACTION_STOP)
        if fresh is not None:
            _run_stop(root, cid, state, exec_map, card=fresh)
    elif payload_action == ACTION_EVAL:
        _run_approved_eval(root, cid, approval, state, exec_map)
    elif payload_action == ACTION_EXPORT:
        _run_approved_export(root, cid, approval, state, exec_map)
    elif payload_action in (None, "", "train"):
        fresh = chat.get_approval(root, cid, approval.approval_id)
        if (
            fresh is None
            or fresh.kind != ApprovalKind.DEPLOY
            or fresh.status != "approved"
            or fresh.payload.get("action") not in (None, "", "train")
        ):
            _append_error(
                root,
                cid,
                FtwError(
                    f"审批卡 {approval.approval_id} 未处于已批准的 deploy/train 状态，拒绝执行",
                    code=EXIT_APPROVAL,
                    hint="请先批准起训审批卡片后重试",
                ),
                retryable=False,
            )
            return
        _run_deploy(root, cid, state, exec_map, card=fresh)
    else:
        _append_error(
            root,
            cid,
            FtwError(
                f"不支持的部署审批动作：{payload_action!r}",
                code=EXIT_APPROVAL,
                hint="仅支持 train/eval/export/stop",
            ),
            retryable=False,
        )


def run_decision_consequences(
    root: Path,
    cid: str,
    approval: chat.ApprovalRecord,
    decision: str,
    *,
    executors: Mapping[str, Any] | Executors,
    scrub_fn: Callable[[str], str] | None = None,
) -> None:
    """已批卡片的同回合执行（09 §8 #4/#5/#6 + 11c kind=code + M2-C eval/export）：失败落 error。"""
    exec_map = executors.as_mapping() if isinstance(executors, Executors) else dict(executors)
    state = _load_planner_state(root, cid)
    try:
        if approval.kind == ApprovalKind.BRIEF:
            _handle_brief_decision(root, cid, decision, state, exec_map)
        elif approval.kind == ApprovalKind.DEPLOY and decision == "approve":
            _handle_deploy_decision(root, cid, approval, state, exec_map)
        elif approval.kind == ApprovalKind.CODE and decision == "approve":
            _run_code_apply(root, cid, state)
    except FtwError as exc:
        message = scrub_fn(exc.message) if scrub_fn is not None else exc.message
        try:
            chat.append_message(
                root,
                cid,
                MessageRole.SYSTEM.value,
                MessageType.ERROR.value,
                {
                    "code": exc.code,
                    "message": message[:500],
                    "retryable": True,
                    "hint": exc.hint,
                },
            )
        except FtwError:
            pass  # 会话库不可写：决策已提交，执行失败不覆盖审批落库


def run_planner_turn(
    root: Path,
    cid: str,
    content: str,
    *,
    backend: ChatBackend,
    executors: Mapping[str, Any] | Executors,
    scrub_fn: Callable[[str], str] | None = None,
    reraise_ftw: bool = False,
) -> None:
    """请求内同步执行一回合（08 §0 R4）：API 与 CLI 共用的回合执行与异常兜底。"""
    exec_map = executors.as_mapping() if isinstance(executors, Executors) else dict(executors)
    try:
        handle_user_message(root, cid, content, backend=backend, executors=exec_map)
    except FtwError as exc:
        if reraise_ftw:
            raise
        raw = str(exc) or type(exc).__name__
        message = scrub_fn(raw) if scrub_fn is not None else raw
        chat.append_message(
            root,
            cid,
            MessageRole.SYSTEM.value,
            MessageType.ERROR.value,
            {
                "code": exc.code,
                "message": message[:500],
                "retryable": False,
                "hint": exc.hint,
            },
        )
    except Exception as exc:  # 兜底外异常：落库给用户看见
        raw = str(exc) or type(exc).__name__
        message = scrub_fn(raw) if scrub_fn is not None else raw
        chat.append_message(
            root,
            cid,
            MessageRole.SYSTEM.value,
            MessageType.ERROR.value,
            {
                "code": EXIT_INTERNAL,
                "message": message[:500],
                "retryable": False,
            },
        )
