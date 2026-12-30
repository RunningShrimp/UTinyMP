"""planner 纯槽位抽取、合并、跳过语义与简报合成（从 _planner_backends.py 拆出）。

严格禁止反向 import `ftflow.agent._planner_backends` 或任何 I/O/后端执行模块。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ftflow.agent._planner_types import (
    _ACCEPTANCE_KEYWORD,
    _ACCEPTANCE_TOKEN,
    _AUTO_MODEL_WORDS,
    _CLAUSE_SPLIT,
    _CONSTRAINT_WORDS,
    _DATA_STRATEGY_PATTERNS,
    _EXPLICIT_STAGING_RE,
    _MODEL_TOKEN,
    _NON_GOAL_PREFIX,
    _NON_GOAL_WORDS,
    _PATH_TOKEN,
    _SKIP_GENERIC,
    _SKIP_TARGETED,
    _SLOT_LABELS,
    _TRIM_CHARS,
    DATA_STRATEGY_SEARCH,
    DATA_STRATEGY_SYNTH,
    DEFAULT_CONSTRAINT,
    DEFAULT_NON_GOAL,
    DEFAULT_NOVICE_ACCEPTANCE,
    SLOT_ACCEPTANCE,
    SLOT_BASE_MODEL,
    SLOT_CONSTRAINT,
    SLOT_DATA_PATH,
    SLOT_DATA_STRATEGY,
    SLOT_KEYS,
    SLOT_NON_GOAL,
)
from ftflow.core import chat, selector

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
            item = _NON_GOAL_PREFIX.sub("", clause[index + len(prefix) :]).strip(_TRIM_CHARS)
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


def _slot_value_text(value: Any) -> str:
    if isinstance(value, list):
        return "、".join(str(item) for item in value)
    return str(value)
