"""planner 后端逻辑：槽位抽取/合并、简报合成、RuleChatBackend 与 LLM 解析/请求。

保留 SSRF validate_endpoint_url 校验于 ``_http_complete``；不暴露 ``_parse_llm_payload``。
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ftflow.agent import code_proposals
from ftflow.agent._planner_types import (
    _ACCEPTANCE_KEYWORD,
    _ACCEPTANCE_TOKEN,
    _ACTION_WORDS,
    _AUTO_MODEL_WORDS,
    _BRIEF_EMIT_STATES,
    _CLAUSE_SPLIT,
    _CODE_EDIT_BLOCKED_STATES,
    _CONFIRM_WORDS,
    _CONSTRAINT_WORDS,
    _DATA_STRATEGY_PATTERNS,
    _EXPLICIT_STAGING_RE,
    _MODEL_TOKEN,
    _NON_CONFIRM_MARKERS,
    _NON_EDITABLE_STATES,
    _NON_GOAL_PREFIX,
    _NON_GOAL_WORDS,
    _PATH_TOKEN,
    _REVISE_WORDS,
    _SKIP_GENERIC,
    _SKIP_TARGETED,
    _SLOT_LABELS,
    _SPECIFIC_ACTIONS,
    _TARGET_ACTION_RE,
    _TO_BRIEFING,
    _TO_CLARIFYING,
    _TRIM_CHARS,
    ACTION_CODE_EDIT,
    ACTION_CONFIRM_BRIEF,
    ACTION_DEPLOY,
    ACTION_ESCALATE,
    ACTION_SPEC_FIELD,
    ANTHROPIC_MAX_TOKENS,
    ANTHROPIC_PROVIDER,
    ANTHROPIC_VERSION,
    BRIEF_KEY,
    DATA_STRATEGY_SEARCH,
    DATA_STRATEGY_SYNTH,
    DATA_STRATEGY_UPLOAD,
    DEFAULT_CONSTRAINT,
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
    SPEC_PATCH_KEY,
    ChatState,
    LlmEndpoint,
    Turn,
    _is_explicit_confirm,
)
from ftflow.core import chat, llm_client, selector
from ftflow.core.workspace import DEFAULT_MODEL

# --- 槽位抽取（08 §2 规则表 provide_info 行） ---------------------------------


def _is_valid_path_token(token: str) -> bool:
    return "~" in token or any(ch.isascii() and ch.isalpha() for ch in token)


def _first_path(user_input: str) -> str | None:
    """优先取显式暂存路径，其次优先 agent/chat/ 路径，最后取首个合法路径片段。"""
    explicit = _EXPLICIT_STAGING_RE.search(user_input)
    if explicit:
        candidate = explicit.group(1).rstrip(".,;:!?，。；：！？)")
        if _PATH_TOKEN.fullmatch(candidate) and _is_valid_path_token(candidate):
            return candidate
    matches = [
        match.group(0)
        for match in _PATH_TOKEN.finditer(user_input)
        if _is_valid_path_token(match.group(0))
    ]
    for token in matches:
        if token.startswith("agent/chat/"):
            return token
    return matches[0] if matches else None


def _normalize_op(op: str) -> str:
    return op.replace("＜", "<").replace("＞", ">").replace("＝", "=")


def _extract_acceptance(user_input: str) -> str | None:
    """指标词+阈值归一为「metric op value」；否则退回验收关键词短语原文。"""
    matched = _ACCEPTANCE_TOKEN.search(user_input)
    if matched:
        metric = matched.group(1).lower()
        op = _normalize_op(matched.group(2))
        return f"{metric} {op} {matched.group(3)}"
    keyword = _ACCEPTANCE_KEYWORD.search(user_input)
    if keyword:
        phrase = keyword.group(1).strip()
        return phrase or None
    return None


_CONSTRAINT_SELF_PREFIX = re.compile(r"^约束\s*[：:]\s*")


def _extract_constraint(user_input: str) -> str:
    """取含约束词的子句，按原顺序拼接；无命中返回空串。

    剥子句自身的「约束：」前缀——用户会照澄清问题的字段名回答
    （「约束：本机冒烟」），简报行还要再加一次「约束：」，不剥就重复
    （chat-e2e UX 缺口 2）。
    """
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(user_input) if c.strip()]
    hits = [c for c in clauses if any(word in c for word in _CONSTRAINT_WORDS)]
    stripped = [_CONSTRAINT_SELF_PREFIX.sub("", hit).strip(_TRIM_CHARS) for hit in hits]
    return "；".join(text or hit for text, hit in zip(stripped, hits, strict=True))


def _extract_non_goals(user_input: str) -> list[str]:
    """取含否定词的子句并剥前缀（08 §1 剧本口径），保持顺序去重。

    「非目标：跳过」这类输入归 skip 语义管（落显式默认值），提取器不收
    「跳过」类词——否则提取先于 skip 判定执行，会把「跳过」当成条目收进
    非目标表，跳过默认值就再也落不下去了。
    """
    items: list[str] = []
    for clause in _CLAUSE_SPLIT.split(user_input):
        for word, prefix in _NON_GOAL_WORDS.items():
            index = clause.find(word)
            if index < 0:
                continue
            item = _NON_GOAL_PREFIX.sub("", clause[index + len(prefix):]).strip(_TRIM_CHARS)
            if item and item not in items and not _SKIP_GENERIC.fullmatch(item):
                items.append(item)
            break
    return items


def _valid_target_alias(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    alias = raw.strip()
    if (
        not alias
        or alias in {".", ".."}
        or ".." in alias
        or "/" in alias
        or "\\" in alias
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in alias)
        or not chat.TARGET_ALIAS_RE.fullmatch(alias)
    ):
        return None
    return alias


def _catalog_model_names() -> tuple[str, ...]:
    names: set[str] = set()
    for item in selector.MODEL_CATALOG:
        names.add(item.id)
        if item.hf_id:
            names.add(item.hf_id)
        names.add(item.id.rsplit("/", 1)[-1])
    for cand in selector.DEFAULT_CANDIDATES:
        names.add(cand.id)
        names.add(cand.id.rsplit("/", 1)[-1])
    return tuple(sorted(names, key=len, reverse=True))


_CATALOG_NAMES: tuple[str, ...] = _catalog_model_names()


def _extract_base_model(user_input: str) -> str | None:
    """识别模型名：先走正则词表（保留组织前缀），再查目录表，最后匹配 auto/自动选型。"""
    matched = _MODEL_TOKEN.search(user_input)
    if matched:
        return matched.group(0)
    lower = user_input.lower()
    for candidate in _CATALOG_NAMES:
        idx = lower.find(candidate.lower())
        if idx < 0:
            continue
        before = user_input[idx - 1] if idx > 0 else ""
        end = idx + len(candidate)
        after = user_input[end] if end < len(user_input) else ""
        if (before and (before.isascii() and (before.isalnum() or before == "_"))) or (
            after and (after.isascii() and (after.isalnum() or after == "_"))
        ):
            continue
        return user_input[idx:end]
    if _AUTO_MODEL_WORDS.search(user_input):
        return "auto"
    return None


def detect_data_strategy(user_input: str) -> str | None:
    """显式无数据分流词 → synth/search/upload；不匹配则返回 None。"""
    for phrase, strategy in _DATA_STRATEGY_PATTERNS:
        if phrase in user_input:
            return strategy
    return None


def _extract_slots(user_input: str) -> dict[str, Any]:
    """按规则表抽五槽位；命中任意一项即视为 provide_info。"""
    extracted: dict[str, Any] = {}
    path = _first_path(user_input)
    if path:
        extracted[SLOT_DATA_PATH] = path
    model = _extract_base_model(user_input)
    if model:
        extracted[SLOT_BASE_MODEL] = model
    acceptance = _extract_acceptance(user_input)
    if acceptance:
        extracted[SLOT_ACCEPTANCE] = acceptance
    constraint = _extract_constraint(user_input)
    if constraint:
        extracted[SLOT_CONSTRAINT] = constraint
    non_goals = _extract_non_goals(user_input)
    if non_goals:
        extracted[SLOT_NON_GOAL] = non_goals
    return extracted


# --- 槽位合并 / 缺口判定 / 跳过语义 --------------------------------------------


def _merge_slots(
    slots: dict[str, Any], updates: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """合并增量：同槽位冲突以新值为准并留痕旧值；non_goal 按列表合并去重。"""
    merged = dict(slots)
    changed: dict[str, Any] = {}
    conflicts: list[str] = []
    for key in SLOT_KEYS:
        if key not in updates:
            continue
        new_value = updates[key]
        old_value = merged.get(key)
        if key == SLOT_NON_GOAL and isinstance(new_value, list):
            old_items = list(old_value) if isinstance(old_value, list) else []
            base = [] if old_items == DEFAULT_NON_GOAL else old_items
            fresh = list(dict.fromkeys(str(item) for item in new_value if str(item).strip()))
            combined = base + [item for item in fresh if item not in base]
            if combined != old_items:
                merged[key] = combined
                changed[key] = combined
            continue
        if old_value is not None and old_value != new_value:
            conflicts.append(f"{_SLOT_LABELS[key]}：旧值「{old_value}」→ 新值「{new_value}」")
        if old_value != new_value:
            merged[key] = new_value
            changed[key] = new_value
    return merged, changed, conflicts


def _gaps(merged: Mapping[str, Any]) -> list[str]:
    """缺的槽位，按 数据位置→验收→基座→约束→非目标 优先级排列。"""
    return [key for key in SLOT_KEYS if not merged.get(key)]


def _backend_gaps(merged: Mapping[str, Any], data_strategy: str | None) -> list[str]:
    """后端澄清缺口：synth/search 策略下可先建脚手架，不再重复追问 data_path。"""
    gaps = _gaps(merged)
    if data_strategy in (DATA_STRATEGY_SYNTH, DATA_STRATEGY_SEARCH):
        return [key for key in gaps if key != SLOT_DATA_PATH]
    return gaps


def _apply_novice_acceptance(
    merged: dict[str, Any],
    changed: dict[str, Any],
    *,
    data_strategy: str | None,
    has_goal: bool,
    user_input: str,
) -> bool:
    """目标+数据/策略+基座齐且无显式验收词时，自动补新手默认验收判据。"""
    if not has_goal or merged.get(SLOT_ACCEPTANCE) or _extract_acceptance(user_input) is not None:
        return False
    has_data = bool(merged.get(SLOT_DATA_PATH) or data_strategy)
    has_model = bool(merged.get(SLOT_BASE_MODEL))
    if not (has_data and has_model):
        return False
    merged[SLOT_ACCEPTANCE] = DEFAULT_NOVICE_ACCEPTANCE
    changed[SLOT_ACCEPTANCE] = DEFAULT_NOVICE_ACCEPTANCE
    return True


def extract_slots(user_input: str) -> dict[str, Any]:
    """槽位抽取公共门面：agent/tools.py 的 task.analyze 与测试从这里进。"""
    return _extract_slots(user_input)


def slot_gaps(slots: Mapping[str, Any]) -> list[str]:
    """缺口判定公共门面：键序即优先级（数据位置→验收→基座→约束→非目标）。"""
    return _gaps(slots)


def _skip_requested(user_input: str) -> bool:
    return bool(_SKIP_TARGETED.search(user_input) or _SKIP_GENERIC.fullmatch(user_input))


def _skip_update(user_input: str, gaps: list[str]) -> tuple[str, Any] | None:
    """「跳过」语义（08 §0 R6）：只允许约束/非目标，落显式默认值；必答槽位拒绝。"""
    slot_name: str | None = None
    targeted = _SKIP_TARGETED.search(user_input)
    if targeted:
        name = targeted.group(1) or targeted.group(2) or targeted.group(3)
        slot_name = SLOT_CONSTRAINT if name == "约束" else SLOT_NON_GOAL
    elif _SKIP_GENERIC.fullmatch(user_input) and gaps:
        slot_name = gaps[0]
    skippable = slot_name in (SLOT_CONSTRAINT, SLOT_NON_GOAL)
    if slot_name is None or slot_name not in gaps or not skippable:
        return None  # 必答槽位不接受跳过，由 _resolve_without_slots 给拒绝话术
    if slot_name == SLOT_CONSTRAINT:
        return slot_name, DEFAULT_CONSTRAINT
    return slot_name, list(DEFAULT_NON_GOAL)


def _skip_note(slot_name: str) -> str:
    """跳过落默认后的复述确认（08 §0 R6：问过 + 复述，仍算澄清闭合）。"""
    if slot_name == SLOT_CONSTRAINT:
        return f"约束按默认「{DEFAULT_CONSTRAINT}」记录（可随时改）。"
    return f"非目标按默认「{DEFAULT_NON_GOAL[0]}」记录（可随时改）。"


# --- 简报合成（08 §2） ---------------------------------------------------------


def _acceptance_item(acceptance_raw: str) -> dict[str, str]:
    """阈值解析成功给固定模板；失败降级「训练成功完成」并显式标注原文。

    证据位置与产物对齐（2026-11-16 实测修正）：loss/f1 等指标值在
    `reports/evaluation.json`（ftflow eval 产出），summary.json 只有任务级
    字段（exit_code/duration），不含指标——阈值判据不许指错文件。
    """
    matched = _ACCEPTANCE_TOKEN.search(acceptance_raw)
    if matched:
        metric = matched.group(1).lower()
        op = _normalize_op(matched.group(2))
        value = matched.group(3)
        return {
            "criterion": f"eval {metric} {op} {value}",
            "how_to_verify": (
                f"评测 {metric} 末值 {op} {value}（ftflow eval 后看 reports/evaluation.json）"
            ),
        }
    return {
        "criterion": "训练成功完成",
        "how_to_verify": f"阈值未解析，需人工确认（原文：{acceptance_raw}）；"
        "训练成功与否看 experiments/exp-NNN/summary.json 的 exit_code",
    }


def compose_brief(merged_slots: Mapping[str, Any], background: str) -> dict[str, Any]:
    """slots → 简报（08 §2 简报合成的唯一定义处，rule 与 llm 后端共用）。"""
    acceptance_raw = str(merged_slots.get(SLOT_ACCEPTANCE, ""))
    strategy = merged_slots.get(SLOT_DATA_STRATEGY)
    data_label = str(
        merged_slots.get(SLOT_DATA_PATH)
        or (f"待准备（策略：{strategy}）" if strategy else "")
    )
    goal = f"用 {data_label} 微调 {merged_slots.get(SLOT_BASE_MODEL, '')}，验收：{acceptance_raw}"
    non_goals = merged_slots.get(SLOT_NON_GOAL)
    return {
        "background": background,
        "goal": goal,
        "non_goals": [str(item) for item in non_goals] if isinstance(non_goals, list) else [],
        "acceptance": [_acceptance_item(acceptance_raw)],
    }


# --- 回复文案与状态推进 --------------------------------------------------------


def _slot_value_text(value: Any) -> str:
    if isinstance(value, list):
        return "、".join(str(item) for item in value)
    return str(value)


def _first_user_text(history: list[dict[str, Any]], user_input: str) -> str:
    """简报背景 = 首条用户原文（08 §1 第 3 轮）；history 缺失时退当前输入。"""
    for entry in history:
        if entry.get("role") != "user" or not isinstance(entry.get("content"), str):
            continue
        if entry["content"]:
            return str(entry["content"])
    return user_input


def _consecutive_offtopic(history: list[dict[str, Any]]) -> int:
    """结尾连续 off_topic 的 assistant 回合数（依赖 history 条目的 intent 键）。"""
    count = 0
    for entry in reversed(history):
        if entry.get("role") != "assistant":
            continue
        if entry.get("intent") == INTENT_OFF_TOPIC:
            count += 1
        else:
            break
    return count


def _suppress_generic_deploy(user_input: str, actions: tuple[str, ...]) -> tuple[str, ...]:
    """命中任一具体动作且用户未显式说「部署」时，抑制泛化的「开始→deploy」。"""
    has_specific = any(action in _SPECIFIC_ACTIONS for action in actions)
    if has_specific and "部署" not in user_input:
        return tuple(action for action in actions if action != ACTION_DEPLOY)
    return actions


def _detect_actions(user_input: str) -> tuple[str, ...]:
    """动作词表（08 §2 + M2-C）：忽略「非目标」，具体动作抑制泛化「开始→deploy」。"""
    lower = user_input.lower()
    actions: list[str] = []
    for word, action in _ACTION_WORDS:
        if word == "目标":
            matched = bool(_TARGET_ACTION_RE.search(user_input))
        else:
            matched = word in lower
        if matched and action not in actions:
            actions.append(action)
    return _suppress_generic_deploy(user_input, tuple(actions))


def _non_editable_turn(state: ChatState, intent: str) -> Turn:
    """非可编辑态守卫：绝不出 BRIEF_KEY、不改槽位、不谎称「简报已就绪」。"""
    if state == ChatState.DONE:
        reply = (
            "当前训练已完成。可执行后训练动作（评测/试聊/导出/查看日志/诊断/查看目标），"
            "或说「开始新回合」重开一轮。"
        )
        return Turn(intent=intent, reply=reply, next_state=None)
    if state == ChatState.FAILED:
        reply = "当前会话处于失败态，已回到澄清阶段。请补充数据、基座或验收信息后重新确认。"
        return Turn(
            intent=intent,
            reply=reply,
            next_state=_propose_state(ChatState.FAILED, ChatState.CLARIFYING),
        )
    messages = {
        ChatState.STAGING: (
            "当前会话正在准备工程或等待部署审批，暂不修改需求槽位；可查询状态或日志。"
        ),
        ChatState.RUNNING: (
            "当前训练正在进行中，暂不修改需求槽位；可查询状态、查看日志、诊断或请求停止。"
        ),
        ChatState.APPROVED: "当前简报已批准，等待进入工程生成阶段，暂不修改需求槽位。",
        ChatState.CANCELLED: "当前会话已取消，不再接收槽位修改。",
    }
    return Turn(intent=intent, reply=messages.get(state, "当前状态暂不支持修改需求槽位。"))


def _strategy_note(strategy: str) -> str:
    notes = {
        DATA_STRATEGY_SYNTH: (
            "已按「合成数据」准备：可点下方卡片打开合成向导，或随时上传本地样例。"
        ),
        DATA_STRATEGY_SEARCH: (
            "已按「公开数据集」准备：可点下方卡片搜索公开数据集，或随时上传本地样例。"
        ),
        DATA_STRATEGY_UPLOAD: "已按「上传数据」准备：请通过下方卡片上传或拖拽数据文件。",
    }
    return notes.get(strategy, "")


def _propose_state(current: ChatState, target: ChatState) -> ChatState | None:
    """状态建议：同状态给 None；不在白名单内的推进也给 None，不越状态机。"""
    if current == target:
        return None
    if target == ChatState.CLARIFYING and current in _TO_CLARIFYING:
        return ChatState.CLARIFYING
    if target == ChatState.BRIEFING and current in _TO_BRIEFING:
        # drafting 直达 briefing 是 08 §2 边界情况；09 §8 迁移表尚无该边（见模块注）。
        return ChatState.BRIEFING
    return None


def _clarify_reply(
    merged: dict[str, Any], gaps: list[str], conflicts: list[str], note: str | None
) -> str:
    """复述已填项 + 问缺口（一次 ≤3 问，优先级即 gaps 顺序）。"""
    parts: list[str] = []
    if conflicts:
        parts.append("以新值为准。" + "；".join(conflicts))
    known = [
        f"{_SLOT_LABELS[key]}：{_slot_value_text(merged[key])}"
        for key in SLOT_KEYS
        if merged.get(key)
    ]
    if known:
        parts.append("已识别：" + "；".join(known))
    if note:
        parts.append(note)
    if gaps:
        questions = " ".join(SLOT_QUESTIONS[gap] for gap in gaps[:MAX_QUESTIONS_PER_TURN])
        parts.append("还差：" + questions)
    return "\n".join(parts)


def _briefing_reply(
    brief: dict[str, Any], constraint: Any, note: str | None, conflicts: list[str]
) -> str:
    """简报复述（08 §1 第 3 轮）：背景/目标/非目标/验收/约束 + 请确认。"""
    lines = ["简报已就绪，请确认："]
    if conflicts:
        lines.append("- 修订留痕：" + "；".join(conflicts))
    if note:
        lines.append("- " + note)
    lines.append(f"- 背景：{brief['background']}")
    lines.append(f"- 目标：{brief['goal']}")
    non_goals = brief["non_goals"]
    lines.append("- 非目标：" + ("、".join(non_goals) if non_goals else "无"))
    for item in brief["acceptance"]:
        lines.append(f"- 验收：{item['criterion']}（{item['how_to_verify']}）")
    if constraint:
        lines.append(f"- 约束：{_slot_value_text(constraint)}")
    lines.append("确认后生成工程并进入部署审批。")
    return "\n".join(lines)


# --- RuleChatBackend 的回合解析（无状态纯函数） --------------------------------


@dataclass(frozen=True)
class _CompleteCtx:
    state: ChatState
    merged: dict[str, Any]
    changed: dict[str, Any]
    conflicts: list[str]
    history: list[dict[str, Any]]
    user_input: str
    note: str | None = None
    data_strategy: str | None = None


def _resolve_complete(ctx: _CompleteCtx) -> Turn:
    """五项齐 → briefing：非可编辑态守卫拦截，绝不出 BRIEF_KEY。"""
    if ctx.state not in _BRIEF_EMIT_STATES:
        return _non_editable_turn(ctx.state, INTENT_PROVIDE_INFO)
    brief_slots = dict(ctx.merged)
    if ctx.data_strategy:
        brief_slots[SLOT_DATA_STRATEGY] = ctx.data_strategy
    brief = compose_brief(brief_slots, _first_user_text(ctx.history, ctx.user_input))
    reply = _briefing_reply(brief, ctx.merged.get(SLOT_CONSTRAINT), ctx.note, ctx.conflicts)
    updates = dict(ctx.changed)
    detected_strategy = detect_data_strategy(ctx.user_input)
    if detected_strategy:
        updates[SLOT_DATA_STRATEGY] = detected_strategy
    updates[BRIEF_KEY] = brief
    return Turn(
        intent=INTENT_PROVIDE_INFO,
        slot_updates=updates,
        reply=reply,
        next_state=_propose_state(ctx.state, ChatState.BRIEFING),
        actions=(ACTION_CONFIRM_BRIEF,),
    )


def _resolve_without_slots(
    state: ChatState, gaps: list[str], history: list[dict[str, Any]], user_input: str
) -> Turn:
    """无槽位增量时：跳过被拒 / revise / confirm / 动作词 / off_topic。"""
    if _skip_requested(user_input) and gaps:
        required_note = (
            "数据位置、验收判据、基座模型是必填，不能跳过。"
            if any(gap in REQUIRED_SLOTS for gap in gaps)
            else ""
        )
        reply = required_note + SLOT_QUESTIONS[gaps[0]]
        return Turn(
            intent=INTENT_PROVIDE_INFO, reply=reply,
            next_state=_propose_state(state, ChatState.CLARIFYING),
        )
    if _REVISE_WORDS.search(user_input):
        questions = " ".join(SLOT_QUESTIONS[g] for g in gaps[:MAX_QUESTIONS_PER_TURN])
        reply = "好，要改哪一项？" + (f"还差：{questions}" if gaps else "")
        return Turn(
            intent=INTENT_REVISE, reply=reply,
            next_state=_propose_state(state, ChatState.CLARIFYING),
        )
    if _is_explicit_confirm(user_input):
        if not gaps:
            return Turn(
                intent=INTENT_CONFIRM, reply="已收到确认，进入审批。",
                actions=(ACTION_CONFIRM_BRIEF,),
            )
        questions = " ".join(SLOT_QUESTIONS[g] for g in gaps[:MAX_QUESTIONS_PER_TURN])
        return Turn(intent=INTENT_CONFIRM, reply=f"收到。还差：{questions}")
    actions = _detect_actions(user_input)
    if actions:
        reply = f"已记录动作：{'、'.join(actions)}。"
        if gaps:
            reply += f"注意还差：{SLOT_QUESTIONS[gaps[0]]}"
        return Turn(intent=INTENT_ACTION, actions=actions, reply=reply)
    if _CONFIRM_WORDS.search(user_input):
        questions = " ".join(SLOT_QUESTIONS[g] for g in gaps[:MAX_QUESTIONS_PER_TURN])
        suffix = (
            f"还差：{questions}" if gaps else "请明确回复「确认」批准简报，或说明要修改哪一项。"
        )
        return Turn(
            intent=INTENT_OFF_TOPIC,
            reply=f"未执行确认：{suffix}",
            next_state=(
                None
                if state == ChatState.BRIEFING
                else _propose_state(state, ChatState.CLARIFYING)
            ),
        )
    return _off_topic_turn(state, gaps, history)


def _off_topic_turn(state: ChatState, gaps: list[str], history: list[dict[str, Any]]) -> Turn:
    """复述当前缺口；连续第 2 轮起加 escalate（08 §2、AGENTS §6.6 #3）。"""
    actions: tuple[str, ...] = ()
    suffix = ""
    if _consecutive_offtopic(history) + 1 >= OFF_TOPIC_ESCALATE_AFTER:
        actions = (ACTION_ESCALATE,)
        suffix = "（连续未识别，建议转人工确认需求）"
    questions = " ".join(SLOT_QUESTIONS[g] for g in gaps[:MAX_QUESTIONS_PER_TURN])
    return Turn(
        intent=INTENT_OFF_TOPIC,
        reply="这句我没看懂，先回到主线：" + questions + suffix,
        next_state=_propose_state(state, ChatState.CLARIFYING),
        actions=actions,
    )


def _edit_intent_turn(user_input: str) -> Turn | None:
    """11c 对话改码意图（ADR-0017）：命中改参数/改代码规则表才给 Turn。

    路由与 patch 由 code_proposals.route_intent 确定性算出（与漂移检测同一张
    SPEC_PARAM_MAP 表）；宁缺毋滥，未命中返回 None 走既有意图链。混合句（改参数
    + 给槽位）只处理改码，槽位留待下一轮——规则表不猜。
    """
    route = code_proposals.route_intent(user_input)
    if not route.matched:
        return None
    if route.route == "spec_field":
        return Turn(
            intent=INTENT_EDIT,
            slot_updates={SPEC_PATCH_KEY: route.patch},
            reply=f"识别到改参数诉求：{route.pointer} → {route.value}，正在应用到当前工程。",
            actions=(ACTION_SPEC_FIELD,),
        )
    target = route.file or "（待定文件：请点名白名单文件，如 eval.py）"
    return Turn(
        intent=INTENT_EDIT,
        reply=f"识别到代码修改诉求（目标：{target}）。先出提案与预检，批准后才落盘。",
        actions=(ACTION_CODE_EDIT,),
    )


def _merge_notes(*notes: str | None) -> str | None:
    parts = [text for text in notes if text]
    return "\n".join(parts) if parts else None


def _apply_rule_skip(
    merged: dict[str, Any],
    changed: dict[str, Any],
    user_input: str,
    strategy: str | None,
) -> tuple[list[str], str | None]:
    gaps = _backend_gaps(merged, strategy)
    skip = _skip_update(user_input, gaps)
    if skip is None:
        return gaps, None
    slot_name, default_value = skip
    merged_next, skip_changed, _ = _merge_slots(merged, {slot_name: default_value})
    merged.clear()
    merged.update(merged_next)
    changed.update(skip_changed)
    return _backend_gaps(merged, strategy), _skip_note(slot_name)


class RuleChatBackend:
    """规则后端：确定性规则表，无 IO 无 LLM（风格照 agent/proposals.py 的 rule 模式）。

    实例不持有可变状态：turn 是纯函数，全部上下文来自参数（08 §3）。
    """

    name = "rule"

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
        if state in _NON_EDITABLE_STATES:
            actions = _detect_actions(user_input)
            if actions:
                return Turn(
                    intent=INTENT_ACTION,
                    actions=actions,
                    reply=f"已记录动作：{'、'.join(actions)}。",
                )
            return _non_editable_turn(state, INTENT_PROVIDE_INFO)
        detected = detect_data_strategy(user_input)
        strategy = detected or (
            str(slots[SLOT_DATA_STRATEGY]) if slots.get(SLOT_DATA_STRATEGY) else None
        )
        extracted = _extract_slots(user_input)
        merged, changed, conflicts = _merge_slots(slots, extracted)
        _apply_novice_acceptance(
            merged, changed, data_strategy=strategy,
            has_goal=bool(_first_user_text(history, user_input).strip()), user_input=user_input,
        )
        gaps, skip_note = _apply_rule_skip(merged, changed, user_input, strategy)
        note = _merge_notes(_strategy_note(detected) if detected else None, skip_note)
        updates = {**changed, SLOT_DATA_STRATEGY: detected} if detected else dict(changed)
        if not gaps:
            if changed or note or conflicts or extracted or detected:
                return _resolve_complete(_CompleteCtx(
                    state=state, merged=merged, changed=changed, conflicts=conflicts,
                    history=history, user_input=user_input, note=note, data_strategy=strategy,
                ))
            return _resolve_without_slots(state, gaps, history, user_input)
        if extracted or skip_note is not None or detected:
            return Turn(
                intent=INTENT_PROVIDE_INFO,
                slot_updates=updates,
                reply=_clarify_reply(merged, gaps, conflicts, note),
                next_state=_propose_state(state, ChatState.CLARIFYING),
            )
        return _resolve_without_slots(state, gaps, history, user_input)


def draft_spec_mapping(brief: Mapping[str, Any], slots: Mapping[str, Any]) -> dict[str, Any]:
    """即将创建工程的 Spec 草稿映射（09 §8 #5 编译对象；不硬编码 method，交选型器决定）。"""
    data_path = str(slots.get(SLOT_DATA_PATH) or "datasets/source/raw.jsonl")
    raw_model = str(slots.get(SLOT_BASE_MODEL) or "").strip()
    model_id = DEFAULT_MODEL if (not raw_model or raw_model == "auto") else raw_model
    training: dict[str, Any] = {"steps": [{"task": "sft", "backend": "llamafactory"}]}
    target = _valid_target_alias(slots.get(SLOT_TARGET))
    if target:
        training["target"] = target
    return {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": DRAFT_PROJECT_NAME, "goal": str(brief.get("goal") or "")},
        "task": {
            "brief": {
                "background": brief.get("background"),
                "goal": brief.get("goal"),
                "non_goals": [str(item) for item in brief.get("non_goals") or []],
                "acceptance": [
                    {
                        "criterion": str(item.get("criterion") or ""),
                        "how_to_verify": str(item.get("how_to_verify") or ""),
                    }
                    for item in brief.get("acceptance") or []
                    if isinstance(item, Mapping)
                ],
            }
        },
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": data_path}],
            "pipeline": [{"id": "inspect"}, {"id": "split", "with": {"train": 0.9}}],
        },
        "model": {"id": model_id, "source": "modelscope"},
        "training": training,
    }


# --- LlmChatBackend（ADR-0016 + M2-C 全意图） ---------------------------------


def _parse_llm_actions(payload: Mapping[str, Any]) -> tuple[str, ...]:
    raw_actions = payload.get("actions", [])
    if raw_actions is None:
        return ()
    if not isinstance(raw_actions, list) or not all(isinstance(a, str) for a in raw_actions):
        raise ValueError("actions 必须是字符串列表")
    cleaned: list[str] = []
    for item in raw_actions:
        action = item.strip()
        if action in LLM_ACTIONS_ALLOWLIST and action not in cleaned:
            cleaned.append(action)
    return tuple(cleaned)


def _parse_llm_response(raw: str) -> tuple[str, dict[str, Any], str, tuple[str, ...]]:
    """校验 LLM 输出 schema（intent/slot_updates/actions/reply）；不合 schema 抛 ValueError。"""
    text = raw.strip()
    if text.startswith("```"):
        text = text.lstrip("`")
        if text[:4].lower() == "json":
            text = text[4:]
        text = text.strip().rstrip("`").strip()
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("LLM 返回顶层不是 JSON 对象")
    intent = payload.get("intent")
    if intent not in LLM_INTENTS:
        raise ValueError(f"intent 非法：{intent!r}")
    updates = payload.get("slot_updates", {})
    if not isinstance(updates, dict):
        raise ValueError("slot_updates 不是对象")
    clean: dict[str, Any] = {}
    for key, value in updates.items():
        if key not in SLOT_KEYS:
            raise ValueError(f"未知槽位：{key!r}")
        if key == SLOT_NON_GOAL:
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ValueError("non_goal 必须是字符串列表")
            clean[key] = [item.strip() for item in value if item.strip()]
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"槽位 {key} 必须是非空字符串")
        else:
            clean[key] = value.strip()
    reply = payload.get("reply")
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError("reply 必须是非空字符串")
    return str(intent), clean, reply.strip(), _parse_llm_actions(payload)


def _resolve_endpoint_key(endpoint: LlmEndpoint) -> str:
    if endpoint.secret_getter is not None:
        return endpoint.secret_getter()
    if endpoint.api_key_env:
        return os.environ.get(endpoint.api_key_env, "")
    return ""


def _http_complete(
    endpoint: LlmEndpoint, prompt: str, timeout_s: int = LLM_TIMEOUT_S
) -> str:
    """OpenAI /chat/completions 与 Anthropic /v1/messages；失败抛异常由 turn 降级。"""
    if not endpoint.base_url:
        raise ValueError("未配置 base_url（应来自工作区设置或 distill.teacher）")
    llm_client.validate_endpoint_url(
        endpoint.base_url,
        provider=endpoint.provider,
        label="base_url",
        allow_dns_resolve=True,
    )
    api_key = _resolve_endpoint_key(endpoint)
    is_anthropic = endpoint.provider.strip().lower() == ANTHROPIC_PROVIDER
    url, headers, body = llm_client.build_chat_request(
        llm_client.ChatRequestSpec(
            provider=endpoint.provider,
            base_url=endpoint.base_url,
            model=endpoint.model,
            api_key=api_key,
            prompt=prompt,
            system=LLM_SYSTEM_PROMPT,
            max_tokens=ANTHROPIC_MAX_TOKENS if is_anthropic else None,
            temperature=0,
            anthropic_version=ANTHROPIC_VERSION,
        )
    )
    status, payload = llm_client.post_json(
        url,
        body,
        headers=headers,
        timeout_s=float(timeout_s),
        trust_env=llm_client.should_trust_env(endpoint.provider, endpoint.base_url),
    )
    if status >= 400:
        raise RuntimeError(f"LLM 请求失败：HTTP {status}")
    return llm_client.extract_chat_text(endpoint.provider, payload)


@dataclass(frozen=True)
class _LlmTurnCtx:
    state: ChatState
    intent: str
    updates: dict[str, Any]
    reply: str
    slots: dict[str, Any]
    history: list[dict[str, Any]]
    user_input: str
    llm_actions: tuple[str, ...] = ()


def _merge_llm_actions(user_input: str, llm_actions: tuple[str, ...]) -> tuple[str, ...]:
    merged = list(_detect_actions(user_input))
    for action in llm_actions:
        if action in LLM_ACTIONS_ALLOWLIST and action not in merged:
            merged.append(action)
    return _suppress_generic_deploy(user_input, tuple(merged))


def _llm_off_topic_turn(
    state: ChatState, reply: str, history: list[dict[str, Any]], *, next_state: ChatState | None
) -> Turn:
    actions: tuple[str, ...] = ()
    text = reply
    if _consecutive_offtopic(history) + 1 >= OFF_TOPIC_ESCALATE_AFTER:
        actions = (ACTION_ESCALATE,)
        text = f"{reply}\n（连续未识别，建议转人工确认需求）"
    return Turn(intent=INTENT_OFF_TOPIC, reply=text, next_state=next_state, actions=actions)


def _resolve_llm_complete(
    ctx: _LlmTurnCtx,
    merged: dict[str, Any],
    changed: dict[str, Any],
    extra: dict[str, Any],
    parts: list[str],
) -> Turn:
    if ctx.state == ChatState.BRIEFING and not changed:
        if ctx.intent == INTENT_CONFIRM and _NON_CONFIRM_MARKERS.search(ctx.user_input) is None:
            return Turn(intent=INTENT_CONFIRM, reply=ctx.reply, actions=(ACTION_CONFIRM_BRIEF,))
        if ctx.intent == INTENT_REVISE:
            return Turn(
                intent=INTENT_REVISE,
                reply=ctx.reply,
                next_state=_propose_state(ctx.state, ChatState.CLARIFYING),
            )
        if ctx.intent == INTENT_OFF_TOPIC:
            return _llm_off_topic_turn(ctx.state, ctx.reply, ctx.history, next_state=None)
        return Turn(intent=ctx.intent, reply=ctx.reply)
    if ctx.intent == INTENT_OFF_TOPIC and not changed:
        return _llm_off_topic_turn(ctx.state, ctx.reply, ctx.history, next_state=None)
    if ctx.state in _BRIEF_EMIT_STATES and (changed or ctx.state != ChatState.BRIEFING):
        brief_slots = {**merged, **extra}
        brief = compose_brief(brief_slots, _first_user_text(ctx.history, ctx.user_input))
        parts.append("简报已就绪，请确认。")
        return Turn(
            intent=ctx.intent,
            slot_updates={**changed, **extra, BRIEF_KEY: brief},
            reply="\n".join(parts),
            next_state=_propose_state(ctx.state, ChatState.BRIEFING),
            actions=(ACTION_CONFIRM_BRIEF,),
        )
    return Turn(intent=ctx.intent, reply="\n".join(parts))


def _optional_str(config: Mapping[str, Any] | None, key: str) -> str | None:
    value = (config or {}).get(key)
    if value is None:
        return None
    return str(value).strip() or None


def _build_llm_prompt(
    state: ChatState,
    slots: dict[str, Any],
    history: list[dict[str, Any]],
    user_input: str,
) -> str:
    lines = [f"当前会话状态：{state.value}"]
    known = {key: value for key, value in slots.items() if value}
    lines.append("已填槽位：" + json.dumps(known, ensure_ascii=False, default=str))
    lines.append("最近对话：")
    for entry in history[-6:]:
        role = str(entry.get("role", "user"))
        content = str(entry.get("content", ""))
        lines.append(f"{role}: {content}")
    lines.append(f"用户新输入：{user_input}")
    return "\n".join(lines)


def _resolve_llm_turn(ctx: _LlmTurnCtx) -> Turn:
    """LLM 出理解，确定性代码负责全意图路由、状态推进与简报守卫。"""
    if ctx.intent == INTENT_ACTION:
        actions = _merge_llm_actions(ctx.user_input, ctx.llm_actions)
        return Turn(intent=INTENT_ACTION, reply=ctx.reply, actions=actions)
    if ctx.intent == INTENT_EDIT and ctx.state not in _CODE_EDIT_BLOCKED_STATES:
        return Turn(intent=INTENT_EDIT, reply=ctx.reply)
    if ctx.state in _NON_EDITABLE_STATES:
        actions = _detect_actions(ctx.user_input)
        if actions:
            return Turn(intent=INTENT_ACTION, reply=ctx.reply, actions=actions)
        return _non_editable_turn(ctx.state, ctx.intent)
    detected = detect_data_strategy(ctx.user_input)
    strategy = detected or (
        str(ctx.slots[SLOT_DATA_STRATEGY]) if ctx.slots.get(SLOT_DATA_STRATEGY) else None
    )
    extra = {SLOT_DATA_STRATEGY: detected} if detected else {}
    merged, changed, conflicts = _merge_slots(ctx.slots, ctx.updates)
    _apply_novice_acceptance(
        merged, changed, data_strategy=strategy,
        has_goal=bool(_first_user_text(ctx.history, ctx.user_input).strip()),
        user_input=ctx.user_input,
    )
    gaps = _backend_gaps(merged, strategy)
    parts = [ctx.reply]
    if conflicts:
        parts.append("以新值为准；" + "；".join(conflicts))
    if gaps:
        questions = " ".join(SLOT_QUESTIONS[g] for g in gaps[:MAX_QUESTIONS_PER_TURN])
        parts.append("还差：" + questions)
        if ctx.intent == INTENT_OFF_TOPIC:
            return _llm_off_topic_turn(
                ctx.state, "\n".join(parts), ctx.history,
                next_state=_propose_state(ctx.state, ChatState.CLARIFYING),
            )
        return Turn(
            intent=ctx.intent, slot_updates={**changed, **extra}, reply="\n".join(parts),
            next_state=_propose_state(ctx.state, ChatState.CLARIFYING),
        )
    return _resolve_llm_complete(ctx, merged, changed, extra, parts)
