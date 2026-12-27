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
"""

from __future__ import annotations

import difflib
import json
import os
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml

from ftflow.agent import code_proposals, tools
from ftflow.agent.tools import (
    EXEC_DISPATCH_STOP,
    EXEC_DISPATCH_TRAIN,
    EXEC_START_DETACHED,
    EXEC_STOP_JOB,
    TOOL_CODE_APPLY,
    TOOL_CODE_GENERATE,
    TOOL_CODE_PROPOSE,
    TOOL_JOB_STATUS,
    TOOL_TASK_ANALYZE,
    TOOL_TRAIN_DEPLOY,
    TOOL_TRAIN_DIAGNOSE,
    TOOL_TRAIN_STOP,
    run_tool,
)
from ftflow.core import (
    audit,
    chat,
    edits,
    importer,
    jobs,
    locks,
    profile,
    runner,
    settings,
    vram,
    workspace,
)
from ftflow.core.chat import (
    ApprovalKind,
    ConversationStage,
    ConversationState,
    MessageRole,
    MessageType,
    TrainReportContent,
)
from ftflow.core.errors import EXIT_CONFIG, EXIT_INTERNAL, EXIT_INVALID_STATE, FtwError
from ftflow.core.spec import validate_mapping
from ftflow.core.workspace import DEFAULT_MODEL

# 会话状态别名：core 是唯一定义处（§3.2 公共契约只在一处）。
ChatState = ConversationState

# --- 槽位表（五项；键名全文一致） ---------------------------------------------
SLOT_DATA_PATH = "data_path"
SLOT_ACCEPTANCE = "acceptance"
SLOT_BASE_MODEL = "base_model"
SLOT_CONSTRAINT = "constraint"
SLOT_NON_GOAL = "non_goal"
SLOT_KEYS: tuple[str, ...] = (
    SLOT_DATA_PATH,
    SLOT_ACCEPTANCE,
    SLOT_BASE_MODEL,
    SLOT_CONSTRAINT,
    SLOT_NON_GOAL,
)
# 08 §0 R6：数据位置/验收判据/基座必答；约束/非目标可「跳过」落显式默认值。
REQUIRED_SLOTS: tuple[str, ...] = (SLOT_DATA_PATH, SLOT_ACCEPTANCE, SLOT_BASE_MODEL)
DEFAULT_CONSTRAINT = "本机 MPS + Spec 默认超参"
DEFAULT_NON_GOAL: list[str] = ["无（由用户确认）"]
# slot_updates 的保留键：简报合成产物（非槽位），进入 briefing 时写入。
BRIEF_KEY = "brief"

# --- 意图与动作字符串约定 ------------------------------------------------------
INTENT_PROVIDE_INFO = "provide_info"
INTENT_CONFIRM = "confirm"
INTENT_REVISE = "revise"
INTENT_ACTION = "action"
INTENT_OFF_TOPIC = "off_topic"
LLM_INTENTS: frozenset[str] = frozenset({
    INTENT_PROVIDE_INFO,
    INTENT_CONFIRM,
    INTENT_REVISE,
    INTENT_ACTION,
    INTENT_OFF_TOPIC,
})

# 无动作用空元组表示，不写字符串 "none"。
ACTION_CONFIRM_BRIEF = "confirm_brief"
ACTION_DEPLOY = "deploy"
ACTION_STOP = "stop"
ACTION_STATUS = "status"
ACTION_LOGS = "logs"
ACTION_DIAGNOSE = "diagnose"
ACTION_ESCALATE = "escalate"

# 11c 对话改码（ADR-0017 / 04-codegen §3）：意图只有 rule 后端会出（LLM 提示词
# 未扩，LLM 模式遇改码诉求经 fallback 走 rule 同表），执行归 handle_user_message
# 胶水——backend 只建议，不落盘（R3）。
INTENT_EDIT = "edit_code"
ACTION_SPEC_FIELD = "spec_field"
ACTION_CODE_EDIT = "code_edit"
# slot_updates 的保留键：spec_field 命中的 Spec patch（由路由规则确定性算出），
# 与 BRIEF_KEY 同款「保留键绕过槽位合并」。
SPEC_PATCH_KEY = "spec_field_patch"

# 一次澄清最多问三个缺口（08 §2 澄清剧本）；优先级即 SLOT_KEYS 顺序。
MAX_QUESTIONS_PER_TURN = 3
# 连续 2 轮 off_topic 转人工提示（08 §2、AGENTS §6.6 #3）。
OFF_TOPIC_ESCALATE_AFTER = 2
LLM_TIMEOUT_S = 20

_SLOT_LABELS: dict[str, str] = {
    SLOT_DATA_PATH: "数据位置",
    SLOT_ACCEPTANCE: "验收判据",
    SLOT_BASE_MODEL: "基座模型",
    SLOT_CONSTRAINT: "约束",
    SLOT_NON_GOAL: "非目标",
}
SLOT_QUESTIONS: dict[str, str] = {
    SLOT_DATA_PATH: "数据文件在哪？（jsonl/json/csv/xlsx 的路径）",
    SLOT_ACCEPTANCE: "验收判据是什么？（指标+阈值，如 loss<2.0、exact-match>=0.6）",
    SLOT_BASE_MODEL: "基座模型用哪个？（如 Qwen2.5-0.5B）",
    SLOT_CONSTRAINT: "有约束吗？（目标机/时限/显存/预算；可答：跳过）",
    SLOT_NON_GOAL: "非目标有什么？（不做/不要/不涉及…；可答：跳过）",
}

# --- 08 §2 规则表：关键词与模式（确定性，全部在此一处定义） -------------------
# 路径：含 / 或 ~ 或数据扩展名；再要求含字母或 ~，滤掉「1/2」这类纯数字片段。
_PATH_TOKEN = re.compile(
    r"~/?[A-Za-z0-9.\-_]+(?:/[A-Za-z0-9.\-_]+)*"
    r"|/?[A-Za-z0-9.\-_]+(?:/[A-Za-z0-9.\-_]+)+"
    r"|/?[A-Za-z0-9.\-_]+\.(?:jsonl|json|csv|xlsx)"
)
# 模型名：qwen|llama|mistral + 规格号（须含数字）；否定的前后缀排除 CJK 粘连。
_MODEL_TOKEN = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:[A-Za-z0-9.\-_]+/)?(?:qwen|llama|mistral)[A-Za-z0-9.\-_]*\d[A-Za-z0-9.\-_]*"
)
# 组织前缀（Qwen/Qwen2.5-…）必须一起收：截成裸 id 后本地快照解析不到、
# 引擎按裸 id 去 HF 拉会 401——2026-11-17 真机对话实测抓出。
# 验收：指标词 + 数字阈值；全角比较符一并归一。
_ACCEPTANCE_TOKEN = re.compile(
    r"(?i)(loss|accuracy|exact[\-_ ]?match|acc|em|f1|bleu|rouge)"
    r"\s*(<=|>=|<|>|=|＜|＞|＝)\s*(\d+(?:\.\d+)?)"
)
# 验收兜底：无阈值的关键词短语（如「验收：效果要好」），briefing 时降级标注。
_ACCEPTANCE_KEYWORD = re.compile(r"验收(?:判据|标准|指标)?\s*[：:是]?\s*([^，。；;！？\n]{2,})")
_CLAUSE_SPLIT = re.compile(r"[，,。；;！!？\n]+")
_CONSTRAINT_WORDS: tuple[str, ...] = (
    "显存", "内存", "小时", "分钟", "目标机", "预算", "本机", "远端", "GPU", "时限",
)
# 非目标否定词 → 要剥掉的前缀：08 §1 剧本第 3 轮「不改基座」进非目标表为
# 「改基座」，故「不改」只剥「不」保留动词；其余三词整词剥掉。
# 「非目标」排最后：同一子句里更具体的否定词优先（如「非目标：不做翻译」
# 剥「不做」得「翻译」，而不是整句「不做翻译」）。「非目标：X」这种说法
# 是澄清问题自己引导出来的（问题文案带「非目标有什么？」），必须能识别——
# 2026-11-17 真机对话实测抓出：bare「非目标：多语言」两轮都不被识别。
_NON_GOAL_WORDS: dict[str, str] = {
    "不做": "不做", "不要": "不要", "不涉及": "不涉及", "不改": "不", "非目标": "非目标",
}
_NON_GOAL_PREFIX = re.compile(r"^(?:也|还|以及|和)+")
# 子句边缘要去的标点与空白（strip 用的字符集，提常量避免多字符字面量误导）。
_TRIM_CHARS = " ：:、，。 "
_SKIP_GENERIC = re.compile(
    r"\s*(?:跳过|略过|不填|不知道|没有|无|skip|n/?a)\s*[。！!～~]*\s*", re.IGNORECASE
)
_SKIP_TARGETED = re.compile(
    r"(?:跳过|略过|不填)\s*(?:了)?\s*(约束|非目标)"
    r"|(约束|非目标)\s*[：:，,]?\s*(?:跳过|略过|不填|不知道|无|没有)"
    r"|(?:没有|无需)\s*(约束|非目标)"
)
_CONFIRM_WORDS = re.compile(r"确认|可以|批准|同意|(?<![a-z])ok(?![a-z])", re.IGNORECASE)
_REVISE_WORDS = re.compile(r"不对|换|改")
_ACTION_WORDS: tuple[tuple[str, str], ...] = (
    ("开始", ACTION_DEPLOY),
    ("部署", ACTION_DEPLOY),
    ("停止", ACTION_STOP),
    ("停", ACTION_STOP),
    ("取消", ACTION_STOP),
    ("状态", ACTION_STATUS),
    ("结果", ACTION_STATUS),
    ("完了吗", ACTION_STATUS),
    ("好了吗", ACTION_STATUS),
    ("日志", ACTION_LOGS),
    ("诊断", ACTION_DIAGNOSE),
)
# 结果类问句（「训练完了吗/结果如何/好了吗」）归 status——用户在 running/done
# 态最常问的就是这个，当 off-topic 会把人推向转人工（chat-e2e UX 缺口 1）。
# 「怎么样」这类泛化词不收：会吞掉合法的 off-topic（「今天天气怎么样」）。
# 08 §2 边界：这些状态允许被建议推进（其余一律 next_state=None，不越状态机）。
_TO_CLARIFYING = frozenset({
    ChatState.DRAFTING, ChatState.CLARIFYING, ChatState.BRIEFING, ChatState.FAILED,
})
_TO_BRIEFING = frozenset({ChatState.DRAFTING, ChatState.CLARIFYING})

# ADR-0016 提示词四要点：①只理解不承诺执行；②严格 JSON；③槽位表与跳过语义；
# ④结论引用原文不编造。
LLM_SYSTEM_PROMPT = (
    "你是 ftflow 对话规划器的理解模块，只做理解与规划：抽槽位、判意图、写回复。"
    "禁止承诺执行任何操作：训练/部署/删除都由确定性代码与审批负责。\n"
    "输出严格的 JSON 对象，不要输出 JSON 之外的任何文字。schema：\n"
    '{"intent": "provide_info|confirm|revise|action|off_topic", '
    '"slot_updates": {"data_path": "str", "acceptance": "str", "base_model": "str", '
    '"constraint": "str", "non_goal": ["str"]}, "reply": "str"}\n'
    "槽位定义：data_path=数据文件路径；acceptance=验收判据（指标+阈值原文）；"
    "base_model=基座模型；constraint=目标机/时限/显存/预算约束；non_goal=非目标列表。\n"
    "跳过语义：用户对约束/非目标回答跳过时写对应键，值分别用"
    f"「{DEFAULT_CONSTRAINT}」和「{DEFAULT_NON_GOAL[0]}」；"
    "data_path/acceptance/base_model 三项必填，不可跳过。\n"
    "结论必须引用用户输入原文：路径、模型名、阈值都照抄原文，抽不到就留空，不要编造。"
)


class ChatBackendError(FtwError):
    """backend 选择/构造失败（ADR-0016 条件 3）：显式指定 llm 而 provider 缺失。"""


@dataclass(frozen=True)
class Turn:
    """一次对话回合的产出（08 §3）：backend 只建议，胶水决定执行。"""

    intent: str
    slot_updates: dict[str, Any] = field(default_factory=dict)
    reply: str = ""
    next_state: ChatState | None = None
    actions: tuple[str, ...] = ()


@runtime_checkable
class ChatBackend(Protocol):
    """对话后端协议（08 §3）；实现：RuleChatBackend / LlmChatBackend。"""

    name: str

    def turn(
        self,
        state: ChatState,
        slots: dict[str, Any],
        history: list[dict[str, Any]],
        user_input: str,
    ) -> Turn: ...


# --- 槽位抽取（08 §2 规则表 provide_info 行） ---------------------------------


def _first_path(user_input: str) -> str | None:
    """取第一个像路径的片段：须含字母或 ~，滤掉「1/2」这类纯数字片段。"""
    for match in _PATH_TOKEN.finditer(user_input):
        token = match.group(0)
        if "~" in token or any(ch.isascii() and ch.isalpha() for ch in token):
            return token
    return None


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


def _extract_slots(user_input: str) -> dict[str, Any]:
    """按规则表抽五槽位；命中任意一项即视为 provide_info。"""
    extracted: dict[str, Any] = {}
    path = _first_path(user_input)
    if path:
        extracted[SLOT_DATA_PATH] = path
    model = _MODEL_TOKEN.search(user_input)
    if model:
        extracted[SLOT_BASE_MODEL] = model.group(0)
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
    goal = (
        f"用 {merged_slots.get(SLOT_DATA_PATH, '')} 微调 "
        f"{merged_slots.get(SLOT_BASE_MODEL, '')}，验收：{acceptance_raw}"
    )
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


def _detect_actions(user_input: str) -> tuple[str, ...]:
    """动作词表（08 §2）：开始/部署→deploy，停→stop，状态/日志/诊断→同名。"""
    actions: list[str] = []
    for word, action in _ACTION_WORDS:
        if word in user_input and action not in actions:
            actions.append(action)
    return tuple(actions)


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


def _resolve_complete(
    state: ChatState,
    merged: dict[str, Any],
    changed: dict[str, Any],
    conflicts: list[str],
    history: list[dict[str, Any]],
    user_input: str,
    note: str | None,
) -> Turn:
    """五项齐 → briefing：附确认动作与合成简报（08 §2 边界：一次给全直达）。"""
    brief = compose_brief(merged, _first_user_text(history, user_input))
    reply = _briefing_reply(brief, merged.get(SLOT_CONSTRAINT), note, conflicts)
    return Turn(
        intent=INTENT_PROVIDE_INFO,
        slot_updates={**changed, BRIEF_KEY: brief},
        reply=reply,
        next_state=_propose_state(state, ChatState.BRIEFING),
        actions=(ACTION_CONFIRM_BRIEF,),
    )


def _resolve_clarify(
    state: ChatState,
    merged: dict[str, Any],
    changed: dict[str, Any],
    conflicts: list[str],
    gaps: list[str],
    note: str | None,
) -> Turn:
    return Turn(
        intent=INTENT_PROVIDE_INFO,
        slot_updates=dict(changed),
        reply=_clarify_reply(merged, gaps, conflicts, note),
        next_state=_propose_state(state, ChatState.CLARIFYING),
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
    if _CONFIRM_WORDS.search(user_input):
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
        # 11c 改码意图最先判（"把 epochs 改成 5" 若走到槽位链会被 revise 词误收）。
        edit_turn = _edit_intent_turn(user_input)
        if edit_turn is not None:
            return edit_turn
        extracted = _extract_slots(user_input)
        merged, changed, conflicts = _merge_slots(slots, extracted)
        gaps = _gaps(merged)
        skip = _skip_update(user_input, gaps)
        note: str | None = None
        if skip is not None:
            slot_name, default_value = skip
            merged, skip_changed, _ = _merge_slots(merged, {slot_name: default_value})
            changed.update(skip_changed)
            gaps = _gaps(merged)
            note = _skip_note(slot_name)
        if not gaps:
            if changed or note or conflicts or extracted:
                return _resolve_complete(
                    state, merged, changed, conflicts, history, user_input, note
                )
            return _resolve_without_slots(state, gaps, history, user_input)
        if extracted or skip is not None:
            return _resolve_clarify(state, merged, changed, conflicts, gaps, note)
        return _resolve_without_slots(state, gaps, history, user_input)


# --- LlmChatBackend（ADR-0016 占位实现） ---------------------------------------


def _parse_llm_payload(raw: str) -> tuple[str, dict[str, Any], str]:
    """校验 LLM 输出 schema（intent/slot_updates/reply）；不合 schema 抛 ValueError。"""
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
    return str(intent), clean, reply.strip()


ANTHROPIC_PROVIDER = settings.ANTHROPIC_PROVIDER
ANTHROPIC_VERSION = settings.ANTHROPIC_VERSION
ANTHROPIC_MAX_TOKENS = 1024


@dataclass(frozen=True)
class LlmEndpoint:
    """LLM 端点描述：secret_getter 按需读取机密库，禁止把密钥写入 os.environ。"""

    provider: str
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    secret_getter: Callable[[], str] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class LlmBackendConfig:
    """LlmChatBackend 的装配参数（收口 <= 5 参数）。"""

    endpoint: LlmEndpoint
    timeout_s: int = LLM_TIMEOUT_S
    fallback: ChatBackend | None = None
    caller: Callable[[str], str] | None = None


def _resolve_endpoint_key(endpoint: LlmEndpoint) -> str:
    if endpoint.secret_getter is not None:
        return endpoint.secret_getter()
    if endpoint.api_key_env:
        return os.environ.get(endpoint.api_key_env, "")
    return ""


def _extract_anthropic_text(payload: Any) -> str:
    blocks = payload.get("content") if isinstance(payload, dict) else None
    if isinstance(blocks, list):
        if blocks and isinstance(blocks[0], dict) and isinstance(blocks[0].get("text"), str):
            return str(blocks[0]["text"])
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    return text
    raise ValueError("响应缺 content[0].text 字符串")


def _http_complete(
    endpoint: LlmEndpoint, prompt: str, timeout_s: int = LLM_TIMEOUT_S
) -> str:
    """OpenAI /chat/completions 与 Anthropic /v1/messages；失败抛异常由 turn 降级。"""
    import httpx

    if not endpoint.base_url:
        raise ValueError("未配置 base_url（应来自工作区设置或 distill.teacher）")
    base = endpoint.base_url.rstrip("/")
    api_key = _resolve_endpoint_key(endpoint)
    if endpoint.provider.strip().lower() == ANTHROPIC_PROVIDER:
        headers: dict[str, str] = {
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        if api_key:
            headers["x-api-key"] = api_key
        body: dict[str, Any] = {
            "model": endpoint.model,
            "max_tokens": ANTHROPIC_MAX_TOKENS,
            "system": LLM_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        response = httpx.post(
            f"{base}/v1/messages", headers=headers, json=body, timeout=timeout_s
        )
        response.raise_for_status()
        return _extract_anthropic_text(response.json())
    headers = {}
    if api_key or (endpoint.secret_getter is None and endpoint.api_key_env):
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": endpoint.model,
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
    }
    response = httpx.post(
        f"{base}/chat/completions", headers=headers, json=body, timeout=timeout_s
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("响应缺 choices[0].message.content 字符串")
    return content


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
        prompt = self._build_prompt(state, slots, history, user_input)
        try:
            intent, updates, reply = _parse_llm_payload(self._complete(prompt))
        except Exception as exc:  # ADR-0016 条件 2：任何失败一律降级，不外泄
            base = self._fallback.turn(state, slots, history, user_input)
            try:
                key = _resolve_endpoint_key(self._endpoint)
            except (FtwError, OSError):
                key = ""
            extra = (key,) if key else ()
            reason = settings.scrub_secrets(str(exc) or "未知错误", extra)
            return replace(base, reply=f"{base.reply}\n（已降级 rule：{reason}）")
        return self._resolve_llm(state, intent, updates, reply, slots, history, user_input)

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

    def _resolve_llm(
        self,
        state: ChatState,
        intent: str,
        updates: dict[str, Any],
        reply: str,
        slots: dict[str, Any],
        history: list[dict[str, Any]],
        user_input: str,
    ) -> Turn:
        """LLM 出理解（intent/槽位/回复文案），确定性代码出状态推进与简报。"""
        merged, changed, conflicts = _merge_slots(slots, updates)
        gaps = _gaps(merged)
        parts = [reply]
        if conflicts:
            parts.append("以新值为准；" + "；".join(conflicts))
        if gaps:
            questions = " ".join(SLOT_QUESTIONS[g] for g in gaps[:MAX_QUESTIONS_PER_TURN])
            parts.append("还差：" + questions)
            return Turn(
                intent=intent, slot_updates=dict(changed), reply="\n".join(parts),
                next_state=_propose_state(state, ChatState.CLARIFYING),
            )
        brief = compose_brief(merged, _first_user_text(history, user_input))
        parts.append("简报已就绪，请确认。")
        return Turn(
            intent=intent, slot_updates={**changed, BRIEF_KEY: brief}, reply="\n".join(parts),
            next_state=_propose_state(state, ChatState.BRIEFING), actions=(ACTION_CONFIRM_BRIEF,),
        )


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


def _optional_str(config: Mapping[str, Any] | None, key: str) -> str | None:
    value = (config or {}).get(key)
    if value is None:
        return None
    return str(value).strip() or None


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
# T-M1-11：planner 编排（同步，M1 口径 08 §0 R4）。
#
# 工具执行一律经 agent.tools 注册表（R3：无 shell 拼串、planner 不 import
# supervisor/api）；L3 执行链与 staging 链归 T-M1-12，本节只到 approved。
# ---------------------------------------------------------------------------

# 会话工作态文件名（agent/chat/<cid>/ 下）：槽位、assistant 意图序列、当前审批 id。
PLANNER_STATE_NAME = "planner-state.json"
# 简报草稿文件名（09 §3 spec_ref / 08 §1 第 3 轮：agent/chat/<cid>/brief-v1.yaml）。
BRIEF_YAML_NAME = "brief-v1.yaml"
# 审批卡片 30 分钟过期（09 §8 配套规则：过期不改会话状态，卡片可重新发起）。
BRIEF_EXPIRES_MINUTES = 30
# 简报编译草稿的占位工程名（09 §8 #5 的编译对象是「即将创建工程的 Spec 草稿映射」；
# 真实工程名由 T-M1-12 staging 链生成，approved 只落会话态）。
DRAFT_PROJECT_NAME = "pending-project"
# approval 卡片 summary 上限（09 §2）。
APPROVAL_SUMMARY_MAX = 200


def _chat_dir(root: Path, cid: str) -> Path:
    return root / "agent" / "chat" / cid


def _brief_ref(cid: str) -> str:
    return f"agent/chat/{cid}/{BRIEF_YAML_NAME}"


def _load_planner_state(root: Path, cid: str) -> dict[str, Any]:
    """读会话工作态；坏了 fail-closed（与 chat.db 同口径，不静默重建）。"""
    path = _chat_dir(root, cid) / PLANNER_STATE_NAME
    if not path.is_file():
        return {"slots": {}, "assistant_intents": [], "approval_id": None}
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
    }


def _save_planner_state(root: Path, cid: str, state: Mapping[str, Any]) -> None:
    path = _chat_dir(root, cid) / PLANNER_STATE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(state), ensure_ascii=False, indent=2), encoding="utf-8")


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


def _append_assistant(
    root: Path, cid: str, intent: str, reply: str, refs: list[str], state: dict[str, Any]
) -> None:
    """assistant 回复落库（带证据 refs）+ 意图序列同增 + 工作态一次落盘。"""
    chat.append_message(
        root, cid, MessageRole.ASSISTANT.value, MessageType.TEXT.value, {"text": reply}, refs
    )
    state["assistant_intents"] = [*(state.get("assistant_intents") or []), intent]
    _save_planner_state(root, cid, state)


# ---------------------------------------------------------------------------
# T-M1-12：Executors 注入执行体（REQ-M1-008）。
#
# planner/tools 不 import supervisor/deploy（分层 grep 门禁）：四个执行体由
# api/cli 组合根构造为 Executors 并传入；未接线（None）时工具 handler 以
# EXIT_CONFIG 显式失败——这就是批次 4/5 装配前的默认桩，绝不静默跳过。
# ---------------------------------------------------------------------------


@runtime_checkable
class StartDetached(Protocol):
    """supervisor.service.start_detached 的形状（本机起 detached Job）。"""

    def __call__(
        self,
        root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
        port: int | None = None,
        options: Any | None = None,
    ) -> Any: ...


@runtime_checkable
class StopJob(Protocol):
    """supervisor.service.stop_job 的形状（人工显式停，R1 唯一出口）。"""

    def __call__(self, root: Path, job_id: str, grace_s: int = ...) -> dict[str, Any]: ...


@runtime_checkable
class DispatchTrain(Protocol):
    """deploy.dispatch.dispatch_train 的形状（远端派发）。"""

    def __call__(
        self,
        root: Path,
        project_dir: Path,
        name: str,
        alias: str,
        *,
        method: str | None = None,
        detach: bool = False,
    ) -> Any: ...


@runtime_checkable
class DispatchStop(Protocol):
    """deploy.dispatch.stop_remote 的形状（停远端任务）。"""

    def __call__(self, root: Path, alias: str, job_id: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class Executors:
    """组合根注入的执行体（T-M1-12）；字段 None 表示未接线（handler 显式失败）。"""

    root: Path
    start_detached: StartDetached | None = None
    stop_job: StopJob | None = None
    dispatch_train: DispatchTrain | None = None
    dispatch_stop: DispatchStop | None = None

    def as_mapping(self) -> dict[str, Any]:
        """run_tool 的 executors 映射形状（tools.py 的 EXEC_* 键 + root）。"""
        return {
            "root": self.root,
            EXEC_START_DETACHED: self.start_detached,
            EXEC_STOP_JOB: self.stop_job,
            EXEC_DISPATCH_TRAIN: self.dispatch_train,
            EXEC_DISPATCH_STOP: self.dispatch_stop,
        }


# ---------------------------------------------------------------------------
# T-M1-12：staging 自动链（approved 之后触发，08 §1 第 4 轮）。
# ---------------------------------------------------------------------------

# 工程名 slug 上限：给 -NN 冲突后缀留余量（PROJECT_NAME_PATTERN ≤39 字符）。
SLUG_MAX = 30
SLUG_FALLBACK = "sft"
# 链步骤的消息名：code.generate/audit.run/data.profile 与 09 §4 注册名一致；
# data.import 是 run_import 的落库名、job.start 是构建 Job 起跑的落库名——
# 两者不在 22 工具注册表内（链编排不是工具调用），交付说明已记录该裁决。
CHAIN_IMPORT = "data.import"
CHAIN_PROFILE = "data.profile"
CHAIN_AUDIT = "audit.run"
CHAIN_BUILD = "job.start"
# staging 链幂等键前缀：一个会话一条链，重放（确认重试）生成新工程名后仍是新键。
CHAIN_KEY_PREFIX = "codegen"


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


def _resolve_source(root: Path, data_path: str) -> Path:
    """数据槽位 → 实际路径：~ 展开，相对路径按 workspace 根解释。"""
    candidate = Path(data_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate


def _start_build_job(root: Path, name: str, exec_map: Mapping[str, Any]) -> dict[str, Any]:
    """链第⑤步：KIND_BUILD 构建 Job（detached，不等待）；执行体必须已注入。"""
    start = exec_map.get(EXEC_START_DETACHED)
    if start is None:
        raise FtwError(
            "执行器未注入：start_detached（构建 Job 起跑；Executors 装配归批次 4/5）",
            code=EXIT_CONFIG,
        )
    kind, command, argv = runner.describe_build(root / "projects" / name, use_container=False)
    job = start(root, name, kind, command, argv=argv)
    return {"job_id": str(getattr(job, "id", "")), "status": str(getattr(job, "status", ""))}


def _run_audit_step(project_dir: Path) -> dict[str, Any]:
    """链第④步：只读重叠审计（08 §5 #2：M1 不过不阻断），报告落 reports/leakage.json。"""
    result = audit.audit_overlaps(project_dir, require_splits=False)
    report = project_dir / "reports" / "leakage.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _recover_chain_failure(
    root: Path, cid: str, failure: _ChainStepError, state: dict[str, Any]
) -> None:
    """链失败收口（09 §8 #7，阶段产物被拒）：error 消息 + 回 briefing + 重出简报卡。"""
    _append_error(
        root,
        cid,
        FtwError(failure.message, code=failure.code, hint=failure.hint),
        retryable=True,
    )
    chat.transition(
        root, cid, ChatState.BRIEFING.value, actor="planner",
        reason="staging 链失败，阶段产物被拒（09 §8 #7）",
    )
    brief = chat.get_conversation(root, cid).brief or _load_brief_yaml(root, cid) or {}
    _enter_briefing(root, cid, brief, state)  # 新 pending 卡：确认后重走链（新工程名）
    _save_planner_state(root, cid, state)  # approval_id 已换新卡，立即落盘（下次回合要读）


def _run_staging_chain(
    root: Path,
    cid: str,
    state: dict[str, Any],
    executors: Mapping[str, Any] | None,
) -> None:
    """approved 之后的自动链：生成 → 导入 → 画像 → 只读审计 → KIND_BUILD 构建 Job。

    先 transition(approved→staging, project=工程名)——失败要走 09 §8 #7 回
    briefing，必须先在 staging；构建 Job 起跑成功后 set_job 绑 conversations.job_id
    （on_job_terminal 靠它反查会话）。每步 tool_call/tool_result 成对落库。

    组合根未注入 start_detached（批次 4/5 装配点）时链不起跑：会话停 approved，
    不做「半条链」——工程建了却起不了构建 Job，回 briefing 只会让用户空确认一次。
    """
    exec_map: dict[str, Any] = {**dict(executors or {}), "root": root}
    if exec_map.get(EXEC_START_DETACHED) is None:
        return
    conversation = chat.get_conversation(root, cid)
    brief = conversation.brief or _load_brief_yaml(root, cid) or {}
    slots = dict(state["slots"])
    name = next_project_name(root, conversation.title)
    project_dir = root / "projects" / name
    # code.generate 的 L3 门禁在 M1 认 approved 的 kind=brief 卡（09 §4 例外）：
    # 链持这张卡执行工程生成，审批留痕同一张卡。
    brief_cards = chat.list_approvals(root, cid, kind=ApprovalKind.BRIEF.value, status="approved")
    brief_card = brief_cards[-1] if brief_cards else None
    spec_mapping = draft_spec_mapping(brief, slots)
    spec_mapping["metadata"]["name"] = name
    data_path = str(slots.get(SLOT_DATA_PATH) or "")
    chat.transition(
        root, cid, ChatState.STAGING.value, actor="planner",
        reason="简报批准，进入工程生成（09 §8 #6）",
        project=name, stage=ConversationStage.CODEGEN.value,
    )
    try:
        generated = _run_chain_step(
            root, cid, TOOL_CODE_GENERATE,
            {
                "project": name,
                "spec": spec_mapping,
                "idempotency_key": f"{CHAIN_KEY_PREFIX}-{cid}",
                "force": False,
            },
            lambda: run_tool(
                TOOL_CODE_GENERATE,
                {
                    "project": name,
                    "spec": spec_mapping,
                    "idempotency_key": f"{CHAIN_KEY_PREFIX}-{cid}",
                    "force": False,
                },
                approval=brief_card,
                executors=exec_map,
            ),
        )
        imported = _run_chain_step(
            root, cid, CHAIN_IMPORT, {"project": name, "source": data_path},
            lambda: importer.run_import(project_dir, _resolve_source(root, data_path)),
        )
        profiled = _run_chain_step(
            root, cid, CHAIN_PROFILE, {"project": name},
            lambda: profile.generate_profile(project_dir),
        )
        leaked = _run_chain_step(
            root, cid, CHAIN_AUDIT, {"project": name, "require_splits": False},
            lambda: _run_audit_step(project_dir),
        )
        build = _run_chain_step(
            root, cid, CHAIN_BUILD, {"project": name, "kind": runner.KIND_BUILD},
            lambda: _start_build_job(root, name, exec_map),
        )
    except _ChainStepError as failure:
        _recover_chain_failure(root, cid, failure, state)
        return
    job_id = str(build.get("job_id") or "")
    chat.set_job(root, cid, job_id)
    refs = [
        f"projects/{name}/{profile.PROFILE_PATH}",
        f"projects/{name}/reports/leakage.json",
    ]
    summary = (
        f"staging 完成：工程 {name} 已生成（新增 {len(generated.get('added') or [])} 个文件）；"
        f"数据导入 {imported.get('rows', 0)} 行（拒 {imported.get('rejected', 0)} 行）；"
        f"画像 {profiled.get('rows', 0)} 行数据就绪；"
        f"重叠审计：{leaked.get('message') or '完成'}。"
        f"构建 Job {job_id} 已起，成功后会出起训卡片。"
    )
    _append_assistant(root, cid, INTENT_ACTION, summary, refs, state)


# ---------------------------------------------------------------------------
# T-M1-12：部署与停止的已批准动作；T-M1-13：Job 终态回话。
# ---------------------------------------------------------------------------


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


def _approved_card(root: Path, cid: str, *, action: str | None) -> chat.ApprovalRecord | None:
    """最新一张 approved 的 kind=deploy 卡。

    M1 裁决：09 §1 的 kind 枚举没有 stop——停止卡与起训卡共用 kind=deploy，
    以 payload 的保留键 ``action`` 区分（stop 工具侧 approval_kind=None 不校验 kind）。
    """
    for record in reversed(
        chat.list_approvals(root, cid, kind=ApprovalKind.DEPLOY.value, status="approved")
    ):
        payload_action = record.payload.get("action")
        if (payload_action == ACTION_STOP) == (action == ACTION_STOP):
            return record
    return None


def _run_deploy(
    root: Path, cid: str, state: dict[str, Any], executors: Mapping[str, Any] | None
) -> None:
    """部署审批通过后起训（09 §8 #8）：train.deploy 工具对 → staging→running。

    失败（预检 10 / 并发 17）：error 消息，停留 staging——卡片仍 approved，
    修好后任意一条消息会再次触发。
    """
    card = _approved_card(root, cid, action=None)
    if card is None:
        return
    payload = card.payload
    params = {
        "project": str(payload.get("project") or ""),
        "target": str(payload.get("target") or "local"),
        "container": True,
        "idempotency_key": f"deploy-{card.approval_id}",
    }
    exec_map: dict[str, Any] = {**dict(executors or {}), "root": root}
    try:
        result = _tool_pair(
            root, cid, TOOL_TRAIN_DEPLOY, params,
            lambda: run_tool(TOOL_TRAIN_DEPLOY, params, approval=card, executors=exec_map),
        )
    except FtwError as exc:
        # 这张卡已尝试且失败：记下来，下一轮不再自动重试（否则用户说「先别部署」
        # 也会被无视）。要再部署就重新确认、生成新卡。
        failed = list(state.get("deploy_failed") or [])
        if card.approval_id not in failed:
            failed.append(card.approval_id)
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
    record = chat.create_approval(
        root, cid, ApprovalKind.DEPLOY.value,
        {"action": ACTION_STOP, "job_id": job_id, "reason": "用户请求停止（R1 人工显式）"},
        summary=f"停止训练 {job_id}：批准后执行 train.stop（R1 唯一杀进程出口）"
        [:APPROVAL_SUMMARY_MAX],
        expires_at=expires_at,
    )
    state["stop_approval_id"] = record.approval_id
    _append_assistant(
        root, cid, INTENT_ACTION, "已出停止卡片：批准后执行 train.stop（人工显式停）。", [], state,
    )


def _run_stop(
    root: Path, cid: str, state: dict[str, Any], executors: Mapping[str, Any] | None
) -> None:
    """停止卡已批准（09 §8 #11）：train.stop 工具对 → running→cancelled。"""
    card = _approved_card(root, cid, action=ACTION_STOP)
    if card is None:
        return
    params = {
        "job_id": str(card.payload.get("job_id") or ""),
        "grace_s": 5,
        "idempotency_key": f"stop-{card.approval_id}",
    }
    exec_map: dict[str, Any] = {**dict(executors or {}), "root": root}
    try:
        result = _tool_pair(
            root, cid, TOOL_TRAIN_STOP, params,
            lambda: run_tool(TOOL_TRAIN_STOP, params, approval=card, executors=exec_map),
        )
    except FtwError as exc:
        _append_error(root, cid, exc, retryable=True)
        return
    # 真实链路里 supervisor 钩子可能已抢先迁移（cancelled），容忍 31
    _transition_tolerant(root, cid, ChatState.CANCELLED.value, reason="人工停止（09 §8 #11）")
    _append_assistant(
        root, cid, INTENT_ACTION,
        f"已停止 {result.get('job_id')}（状态 {result.get('status')}）。", [], state,
    )


# ---------------------------------------------------------------------------
# 11c：对话改码的执行胶水（ADR-0017 / 04-codegen §3、§7）。
#
# spec_field → apply_spec_field（改 project.yaml + 再生成 + verify + 审计，L2
# 可逆写自动）；code_edit → code.propose（L2）→ kind=code 审批卡片 → approved
# 后 code.apply（L3，R4）。落盘一律经 core（R3），planner 只做消息编排。
# ---------------------------------------------------------------------------


def _no_project_reply(root: Path, cid: str, intent: str, state: dict[str, Any]) -> None:
    _append_assistant(
        root,
        cid,
        intent,
        "当前会话还没有关联工程：先确认简报并完成工程生成，再改配置或代码。",
        [],
        state,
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


def _approved_code_card(root: Path, cid: str) -> chat.ApprovalRecord | None:
    """最新一张 approved 的 kind=code 卡（卡片批准发生在 api/cli 侧）。"""
    cards = chat.list_approvals(root, cid, kind=ApprovalKind.CODE.value, status="approved")
    return cards[-1] if cards else None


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


def _existing_refs(root: Path, candidates: list[str]) -> list[str]:
    """候选证据路径里真实存在的（去重保序）：refs 不放不存在的路径。"""
    seen: list[str] = []
    for item in candidates:
        if item and item not in seen and (root / item).exists():
            seen.append(item)
    return seen


def _read_json(path: Path) -> dict[str, Any] | None:
    """只读解析 JSON 文件；坏文件按无材料处理（tools 同款口径，只读不写）。"""
    return tools.read_json_file(path)


def _report_success(root: Path, cid: str, job_id: str) -> None:
    """running→done 的回话（09 §8 #9）：05 §5 成功格式——关键数字 + 证据 + 按钮。"""
    job = jobs.get_job(root, job_id)
    run_rel = f"projects/{job.project}/{job.run_dir}" if job.run_dir else ""
    run_dir = root / run_rel if run_rel else None
    metrics = runner.job_metrics(root, runner.MetricSource.of(job))
    summary = _read_json(run_dir / "summary.json") if run_dir else None
    peak = vram.read_peak(run_dir / vram.FILE_NAME) if run_dir else None
    duration = summary.get("duration_s") if isinstance(summary, Mapping) else None
    loss = metrics.get("loss")
    epoch = metrics.get("epoch")
    report = TrainReportContent(
        status="succeeded",
        elapsed_s=round(float(duration), 1) if isinstance(duration, (int, float)) else None,
        epochs=int(epoch) if isinstance(epoch, (int, float)) else None,
        final_loss=float(loss) if isinstance(loss, (int, float)) else None,
        eval_loss=(
            float(value)
            if isinstance(value := metrics.get("eval_loss"), (int, float))
            else None
        ),
        vram_peak_mib=peak,
        evidence=_existing_refs(root, [
            f"{run_rel}/summary.json" if run_rel else "",
            f"{run_rel}/{vram.FILE_NAME}" if run_rel else "",
            job.log_path,
        ]),
        buttons=["查看日志", "查看状态"],
    )
    chat.append_message(
        root, cid, MessageRole.ASSISTANT.value, MessageType.TRAIN_REPORT.value,
        report.model_dump(mode="json"),
        report.evidence,
    )
    _transition_tolerant(
        root, cid, ChatState.DONE.value, reason="Job succeeded，报告已回话（09 §8 #9）"
    )


def _diagnose_and_report(root: Path, cid: str, job_id: str) -> None:
    """running+failed 的回话（09 §8 #10）：只读诊断 → train_report(失败) → failed。

    M1 单次 attempt，无真实退避（08 §0 R3：150s 时限随重试回路延后）。
    """
    params = {"job_id": job_id, "attempt": 0, "auto_heal": False}
    try:
        result = _tool_pair(
            root, cid, TOOL_TRAIN_DIAGNOSE, params,
            lambda: run_tool(TOOL_TRAIN_DIAGNOSE, params, executors={"root": root}),
        )
    except FtwError as exc:
        _append_error(root, cid, exc, retryable=False)
        _transition_tolerant(root, cid, ChatState.FAILED.value, reason="诊断失败仍按 #10 落 failed")
        return
    job = jobs.get_job(root, job_id)
    run_rel = f"projects/{job.project}/{job.run_dir}" if job.run_dir else ""
    evidence = _existing_refs(root, [
        f"{run_rel}/error.json" if run_rel else "",
        f"{run_rel}/recovery.json" if run_rel else "",
        job.log_path,
    ])
    buttons = ["需要人工评估", "查看日志"] if result.get("requires_approval") else ["查看日志"]
    report = TrainReportContent(
        status="failed",
        findings=list(result.get("findings") or []),
        evidence=evidence,
        buttons=buttons,
    )
    chat.append_message(
        root, cid, MessageRole.ASSISTANT.value, MessageType.TRAIN_REPORT.value,
        report.model_dump(mode="json"), evidence,
    )
    _transition_tolerant(root, cid, ChatState.FAILED.value, reason="诊断结论已回话（09 §8 #10）")


def on_job_terminal(root: Path, cid: str, job_id: str, status: str) -> None:
    """组合根注册的 Job 终态回调（chat.register_job_listener 的实现，T-M1-13）。

    策略：staging+succeeded → assistant 摘要（deploy 卡片已由 core 策略创建）；
    running+succeeded → train_report 成功 → running→done；running+failed →
    只读诊断回话后 running→failed（09 §8 #10：诊断结论先回话）；running+cancelled
    → running→cancelled。非会话当前主 Job 的事件不回话（旧构建 Job 的迟到事件）。
    """
    conversation = chat.get_conversation(root, cid)
    if conversation.job_id != job_id:
        return
    if status == "succeeded" and conversation.state == ChatState.STAGING.value:
        _append_assistant(
            root, cid, INTENT_ACTION,
            f"构建 Job {job_id} 成功，起训卡片已就绪：批准后在本机起训。",
            [], _load_planner_state(root, cid),
        )
        return
    if status == "succeeded" and conversation.state == ChatState.RUNNING.value:
        _report_success(root, cid, job_id)
        return
    if status == "failed" and conversation.state == ChatState.RUNNING.value:
        _diagnose_and_report(root, cid, job_id)
        return
    if status == "cancelled" and conversation.state == ChatState.RUNNING.value:
        _transition_tolerant(
            root, cid, ChatState.CANCELLED.value, reason="Job cancelled（09 §8 #11）"
        )


def _load_brief_yaml(root: Path, cid: str) -> dict[str, Any] | None:
    """brief yaml 是简报的文件事实源（08 §7 #2）：崩溃恢复时兜底回读。"""
    path = root / _brief_ref(cid)
    if not path.is_file():
        return None
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _reject_pending_brief(root: Path, cid: str, state: dict[str, Any], reason: str) -> None:
    """撤销 pending 简报卡片（09 §8 #4：改需求/重出简报时旧卡 rejected，可重新发起）。"""
    approval_id = state.get("approval_id")
    if not approval_id:
        return
    record = chat.get_approval(root, cid, str(approval_id))
    if record is not None and record.kind == ApprovalKind.BRIEF and record.status == "pending":
        chat.decide_approval(root, cid, str(approval_id), "reject", note=reason)
    state["approval_id"] = None


def _enter_briefing(
    root: Path, cid: str, brief: Mapping[str, Any], state: dict[str, Any]
) -> list[str]:
    """进 briefing 三件套（09 §8 #2b/#3 副作用）：brief yaml 落盘 + brief_json
    同步 + pending kind=brief 卡片；返回消息 refs（简报路径）。"""
    _reject_pending_brief(root, cid, state, "生成新简报，撤销旧卡片")
    ref = _brief_ref(cid)
    path = root / ref
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(dict(brief), allow_unicode=True, sort_keys=False)
    path.write_text(payload, encoding="utf-8")
    chat.set_brief(root, cid, brief)
    summary = f"简报已就绪：{brief.get('goal') or ''}；确认后写入 /task/brief"
    expires_at = (datetime.now(UTC) + timedelta(minutes=BRIEF_EXPIRES_MINUTES)).isoformat(
        timespec="seconds"
    )
    record = chat.create_approval(
        root,
        cid,
        ApprovalKind.BRIEF.value,
        {"brief": dict(brief), "project_name": None, "spec_ref": ref},
        summary=summary[:APPROVAL_SUMMARY_MAX],
        expires_at=expires_at,
        diff_ref=ref,
    )
    state["approval_id"] = record.approval_id
    return [ref]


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


def draft_spec_mapping(brief: Mapping[str, Any], slots: Mapping[str, Any]) -> dict[str, Any]:
    """即将创建工程的 Spec 草稿映射（09 §8 #5 编译对象；唯一实现，测试同源）。

    R2'（08 §0）：goal → metadata.goal、基座 → model.id 同步写入；/task/brief
    校验 0 错是 approved 的前置（G-CHAT-002）。工程名用占位常量，数据路径与
    基座缺省时落 Spec 默认值（只影响编译草稿，不落工程）。
    """
    data_path = str(slots.get(SLOT_DATA_PATH) or "datasets/source/raw.jsonl")
    model_id = str(slots.get(SLOT_BASE_MODEL) or DEFAULT_MODEL)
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
        "training": {"steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}]},
    }


def handle_user_message(
    root: Path,
    cid: str,
    user_input: str,
    *,
    backend: ChatBackend,
    executors: Mapping[str, Any] | None = None,
) -> None:
    """一回合编排入口（同步）：user 补齐 → history → backend.turn → task.analyze
    工具对 → 槽位合并持久化 → 状态迁移 / 简报卡片 / 确认编译。

    失败路径：task.analyze 失败落 tool_result(ok=False) 不阻断回复；简报编译
    失败落 422 语义错误消息（G-CHAT-002）；escalate（连续两轮 off_topic）落
    转人工消息且状态停留（REQ-M1-004）。

    executors 接受两种形状：``Executors`` dataclass（组合根构造，T-M1-12）
    或 run_tool 同款 Mapping（``"root"`` + EXEC_* 键）；None = 执行体未接线，
    staging 链不起跑（见 _run_staging_chain 的守卫）。
    """
    conversation = chat.get_conversation(root, cid)
    state = _load_planner_state(root, cid)
    exec_map = executors.as_mapping() if isinstance(executors, Executors) else executors
    messages = chat.messages_after(root, cid, 0)
    if _ensure_user_message(root, cid, messages, user_input):
        messages = chat.messages_after(root, cid, 0)
    history = _build_history(messages, state["assistant_intents"])
    current = ChatState(conversation.state)
    # 已批准的动作先行（T-M1-12：staging 有 approved 起训卡 / running 有 approved
    # 停止卡时，任意一条消息都会触发执行——卡片批准发生在 api/cli 侧，planner
    # 在下一回合消费它）。
    failed_deploys = set(state.get("deploy_failed") or [])
    deploy_card = _approved_card(root, cid, action=None)
    if (
        current == ChatState.STAGING
        and deploy_card is not None
        and deploy_card.approval_id not in failed_deploys
    ):
        _run_deploy(root, cid, state, exec_map)
        return
    if current == ChatState.RUNNING and _approved_card(root, cid, action=ACTION_STOP) is not None:
        _run_stop(root, cid, state, exec_map)
        return
    # 11c：已批准的 kind=code 卡先行（任意状态；卡片批准发生在 api/cli 侧，
    # planner 在下一回合消费它）。已消费/已失败的卡不再抢先吞掉本轮输入。
    consumed_cards = set(state.get("code_applied") or [])
    code_card = _approved_code_card(root, cid)
    if code_card is not None and code_card.approval_id not in consumed_cards:
        _run_code_apply(root, cid, state)
        return
    turn = backend.turn(current, dict(state["slots"]), history, user_input)
    tool_refs = _run_task_analyze(root, cid, conversation, user_input, exec_map)
    merged_slots, _, _ = _merge_slots(state["slots"], turn.slot_updates)
    state["slots"] = merged_slots
    # 11c：改参数（L2 直做）与改代码（出卡片）两条对话改码回路（ADR-0017）。
    if ACTION_SPEC_FIELD in turn.actions:
        _run_spec_field(root, cid, conversation, turn, state, tool_refs, user_input)
        return
    if ACTION_CODE_EDIT in turn.actions:
        _run_code_edit(root, cid, conversation, turn, state, tool_refs, user_input)
        return
    if ACTION_STATUS in turn.actions and conversation.job_id:
        # 状态询问给实质回话（chat-e2e UX 缺口 1）：job.status 工具对 + 摘要，
        # 不再只「已记录动作」。无任务绑定时走原回复路径，状态机不动。
        _reply_job_status(root, cid, state, tool_refs, exec_map)
        return
    # briefing 态的 confirm 有两种（rule 后端约定）：带 BRIEF_KEY 是「重出简报」回合
    # （走下方 _enter_briefing 重发卡片），不带才是「确认这张卡」→ 走确认编译。
    is_brief_confirm = (
        current == ChatState.BRIEFING
        and ACTION_CONFIRM_BRIEF in turn.actions
        and BRIEF_KEY not in turn.slot_updates
    )
    if is_brief_confirm:
        _confirm_brief(root, cid, conversation, turn, state, tool_refs, exec_map)
        return
    if current == ChatState.RUNNING and ACTION_STOP in turn.actions:
        # 08 §1 第 7 轮：停止是 L3——先出停止卡片，批准后下一回合执行
        _request_stop(root, cid, conversation, state)
        return
    if current == ChatState.BRIEFING and turn.next_state == ChatState.CLARIFYING:
        _reject_pending_brief(root, cid, state, "用户改需求，撤销当前简报卡片")
    next_state = turn.next_state
    if next_state == ChatState.BRIEFING and BRIEF_KEY not in turn.slot_updates:
        next_state = None  # 防御：没有合成简报就不进 briefing（rule 后端不会走到）
    if next_state is not None and next_state != current:
        reason = f"planner 推进（intent={turn.intent}）"
        chat.transition(root, cid, next_state.value, actor="planner", reason=reason)
    message_refs = list(tool_refs)
    if BRIEF_KEY in turn.slot_updates:
        message_refs = _enter_briefing(root, cid, turn.slot_updates[BRIEF_KEY], state)
    _append_assistant(root, cid, turn.intent, turn.reply, message_refs, state)


# ---------------------------------------------------------------------------
# 对话编排公共入口（ARCH-03 / EXT-09）：API 与 CLI 共享同一套实现，消除重复胶水。
# ---------------------------------------------------------------------------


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


def _default_terminal_refs(root: Path, job: jobs.Job) -> list[str]:
    """未注入 supervisor.service.terminal_refs 时的轻量兜底，不破坏 agent 分层。"""
    candidates: list[str] = []
    if job.run_dir:
        base = f"projects/{job.project}/{job.run_dir}"
        candidates.append(f"{base}/summary.json")
        if job.status == "failed":
            candidates.append(f"{base}/error.json")
    if job.log_path:
        candidates.append(job.log_path)
    return _existing_refs(root, candidates)


def backfill_job_terminal(
    root: Path,
    conversation: chat.Conversation,
    *,
    terminal_refs_fn: Callable[[Path, jobs.Job], list[str]] | None = None,
) -> None:
    """跨进程 Job 终态兜底（09 §8 #9/#10/#11）：读取/回合路径上按 (job_id, status) 幂等补发。"""
    job_id = conversation.job_id
    if not job_id:
        return
    try:
        job = jobs.get_job(root, job_id)
    except FtwError:
        return
    if job.status not in jobs.TERMINAL_STATUSES:
        return
    refs = (
        terminal_refs_fn(root, job)
        if terminal_refs_fn is not None
        else _default_terminal_refs(root, job)
    )
    try:
        chat.on_job_terminal(
            root, job_id=job_id, status=job.status, summary="", refs=refs
        )
    except FtwError:
        return  # 会话域故障不阻塞读取路径


def run_decision_consequences(
    root: Path,
    cid: str,
    approval: chat.ApprovalRecord,
    decision: str,
    *,
    executors: Mapping[str, Any] | Executors,
    scrub_fn: Callable[[str], str] | None = None,
) -> None:
    """已批卡片的同回合执行（09 §8 #4/#5/#6 + 11c kind=code 落盘）：失败落 error 消息。"""
    exec_map = executors.as_mapping() if isinstance(executors, Executors) else dict(executors)
    state = _load_planner_state(root, cid)
    try:
        if approval.kind == ApprovalKind.BRIEF:
            conversation = chat.get_conversation(root, cid)
            if decision == "approve":
                if conversation.state == ConversationState.BRIEFING.value:
                    chat.transition(
                        root,
                        cid,
                        ConversationState.APPROVED.value,
                        actor="human",
                        reason="简报审批通过（09 §8 #5）",
                    )
                _run_staging_chain(root, cid, state, exec_map)
            elif conversation.state == ConversationState.BRIEFING.value:
                chat.transition(
                    root,
                    cid,
                    ConversationState.CLARIFYING.value,
                    actor="human",
                    reason="简报卡片被拒（09 §8 #4）",
                )
        elif approval.kind == ApprovalKind.DEPLOY and decision == "approve":
            if approval.payload.get("action") == ACTION_STOP:
                _run_stop(root, cid, state, exec_map)
            else:
                _run_deploy(root, cid, state, exec_map)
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


# ---------------------------------------------------------------------------
# 11b：任务计划产物（agent/<name>/plans/plan-vNNN.yaml，02-data §2 / REQ-TASK-001）。
#
# 与 proposals 同风格：只写 workspace，不进生成工程（ADR-0004），rule 模式确定性
# 产出（无 LLM key 也出五阶段骨架）。生命周期：create（draft）→ revise（新版
# draft + 相对旧版 unified diff）→ confirm（新版 confirmed 生效为 active）。
# 未经确认的新计划不替换 active：revise 不动已确认的旧版，confirm 时才交接。
# 每次写 plan 都落 agent/audit/<name>.jsonl（沿用 apply.py 审计格式骨架）。
# ---------------------------------------------------------------------------

PLAN_API_VERSION = "ftflow.dev/v1"
PLAN_KIND = "TaskPlan"
PLAN_MODE = "rule"
PLAN_NAME_PATTERN = re.compile(r"^plan-v(\d{3})$")
PLAN_STATUS_DRAFT = "draft"
PLAN_STATUS_CONFIRMED = "confirmed"
PLAN_STATUS_SUPERSEDED = "superseded"

# 固定五阶段骨架：任务澄清 → 数据获取 → 画像与提案 → 划分与审计 → 数据就绪。
# acceptance 用 GWT 句式（§6.2），req_id 与 02-data §8 的验收编号一一对应。
PLAN_STAGES: tuple[dict[str, Any], ...] = (
    {
        "id": "clarify",
        "title": "任务澄清",
        "req_id": "REQ-TASK-001",
        "depends_on": [],
        "actions": ["task.analyze", "spec.validate"],
        "acceptance": (
            "Given 用户给出目标 When task.analyze Then 槽位缺口清单与简报草稿"
            "落会话，每条结论引用输入原文"
        ),
    },
    {
        "id": "data",
        "title": "数据获取",
        "req_id": "REQ-DATA-101",
        "depends_on": ["clarify"],
        "actions": ["data.search", "data.select", "data.collect"],
        "acceptance": (
            "Given 搜索选中超阈值候选 When data.collect 未带审批 Then 退出码 6，"
            "datasets/source/ 无新目录"
        ),
    },
    {
        "id": "profile",
        "title": "画像与提案",
        "req_id": "REQ-DATA-102",
        "depends_on": ["data"],
        "actions": ["data.profile", "data.split.propose"],
        "acceptance": (
            "Given 源数据在位 When data.profile Then reports/profile.json 落盘，"
            "划分提案只写 proposals/ 并带证据路径"
        ),
    },
    {
        "id": "split-audit",
        "title": "划分与审计",
        "req_id": "REQ-DATA-103",
        "depends_on": ["profile"],
        "actions": ["data.apply", "audit.run"],
        "acceptance": (
            "Given 划分提案被确认 When data.apply 构建退出码 0 Then 自动重叠审计，"
            "leakage 结果入审计行；重叠或缺分片退 11"
        ),
    },
    {
        "id": "ready",
        "title": "数据就绪",
        "req_id": "REQ-DATA-105",
        "depends_on": ["split-audit"],
        "actions": [],
        "acceptance": (
            "Given 同一源文件与同一 split 参数 When 重跑 build_data Then "
            "命中构建键缓存，版本号与产物哈希不变"
        ),
    },
)


def plans_dir(root: Path, project: str | None) -> Path:
    """计划落点：agent/<project>/plans/；工程未定（project=None）落 agent/plans/。"""
    base = root / "agent"
    if project:
        base = base / project
    return base / "plans"


def _plan_audit_path(root: Path, project: str | None) -> Path:
    """计划审计行：agent/audit/<project>.jsonl；工程未定落 workspace.jsonl。"""
    return root / "agent" / "audit" / f"{project or 'workspace'}.jsonl"


def _append_plan_audit(root: Path, project: str | None, record: Mapping[str, Any]) -> None:
    """追加一条计划审计行：只增不删，历史可回溯（apply._append_audit 同款骨架）。"""
    path = _plan_audit_path(root, project)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")


def _plan_versions(root: Path, project: str | None) -> list[int]:
    directory = plans_dir(root, project)
    if not directory.is_dir():
        return []
    out: list[int] = []
    for path in directory.glob("plan-v*.yaml"):
        matched = PLAN_NAME_PATTERN.match(path.stem)
        if matched:
            out.append(int(matched.group(1)))
    return sorted(out)


def _plan_path(root: Path, project: str | None, plan_id: str) -> Path:
    if not PLAN_NAME_PATTERN.fullmatch(plan_id):
        raise FtwError(
            f"plan_id 不合法：{plan_id}",
            code=EXIT_CONFIG,
            hint="plan_id 形如 plan-v001（文件名 plan-vNNN.yaml）",
        )
    return plans_dir(root, project) / f"{plan_id}.yaml"


def _dump_plan(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(dict(payload), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def _load_plan(root: Path, project: str | None, plan_id: str) -> tuple[Path, dict[str, Any]]:
    path = _plan_path(root, project, plan_id)
    if not path.is_file():
        raise FtwError(
            f"计划不存在：{plan_id}",
            code=EXIT_CONFIG,
            hint=f"先 plan.create（计划落 {plans_dir(root, project)}）",
        )
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"计划无法解析：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict) or payload.get("kind") != PLAN_KIND:
        raise FtwError(f"不是任务计划（kind 应为 {PLAN_KIND}）：{path.name}", code=EXIT_CONFIG)
    return path, payload


def _resolve_plan_project(root: Path, plan_id: str) -> str | None:
    """跨工程解析 plan_id（09 §4 plan.revise/confirm 没有 project 参数）。

    在 agent/plans/ 与各 agent/<project>/plans/ 里找同名计划；找不到报不存在，
    多处同名报歧义——不猜。
    """
    hits: list[str | None] = []
    names = [row["name"] for row in workspace.list_projects(root)]
    for project in [None, *names]:
        if (plans_dir(root, project) / f"{plan_id}.yaml").is_file():
            hits.append(project)
    if not hits:
        raise FtwError(
            f"计划不存在：{plan_id}",
            code=EXIT_CONFIG,
            hint="先 plan.create；带 project 参数可加速定位",
        )
    if len(hits) > 1:
        raise FtwError(
            f"plan_id 在多个工程下重名：{plan_id}",
            code=EXIT_CONFIG,
            hint="plan.revise/confirm 补 project 参数消歧",
        )
    return hits[0]


def _stage_ids() -> list[str]:
    return [str(stage["id"]) for stage in PLAN_STAGES]


def create_plan(
    root: Path,
    *,
    project: str | None = None,
    brief: Mapping[str, Any] | None = None,
    constraints: Mapping[str, Any] | None = None,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """产出新计划 plan-vNNN.yaml（status=draft）：五阶段骨架 + 简报 goal 填槽。

    02-data §2 / REQ-TASK-001：五阶段齐全、每阶段有 REQ-ID 与 GWT 判据；
    rule 模式无 LLM key 也出（骨架是固定的，goal 只填 metadata）。
    """
    goal = str((brief or {}).get("goal") or "").strip()
    if not goal:
        raise FtwError(
            "简报缺 goal：计划的三/四/五阶段都要围着目标验收转",
            code=EXIT_CONFIG,
            hint="先走澄清拿全五项，brief.goal 非空再 plan.create",
        )
    number = (_plan_versions(root, project)[-1:] or [0])[0] + 1
    plan_id = f"plan-v{number:03d}"
    payload = {
        "apiVersion": PLAN_API_VERSION,
        "kind": PLAN_KIND,
        "mode": PLAN_MODE,
        "plan_id": plan_id,
        "status": PLAN_STATUS_DRAFT,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": {
            "goal": goal,
            "constraints": dict(constraints or {}),
            "revise_of": None,
            "instruction": None,
            "scope": [],
        },
        "stages": [dict(stage) for stage in PLAN_STAGES],
    }
    path = _plan_path(root, project, plan_id)
    _dump_plan(path, payload)
    relative = path.relative_to(root).as_posix()
    _append_plan_audit(
        root,
        project,
        {
            "ts": payload["generated_at"],
            "action": "plan.create",
            "actor": "planner",
            "conversation_id": conversation_id,
            "plan_id": plan_id,
            "path": relative,
            "status": PLAN_STATUS_DRAFT,
            "stages": _stage_ids(),
        },
    )
    return {
        "plan_id": plan_id,
        "path": relative,
        "steps": _stage_ids(),
        "diff": None,
    }


def revise_plan(
    root: Path,
    *,
    project: str | None = None,
    plan_id: str,
    instruction: str,
    scope: list[str] | None = None,
) -> dict[str, Any]:
    """产出 plan-vNNN+1（draft）与相对旧版的 unified diff（02-data §2）。

    旧版若还是 draft 则标 superseded；旧版已 confirmed（active）则保持生效
    ——未经确认的新计划不替换 active，confirm 新版那一刻才交接。
    """
    if not instruction.strip():
        raise FtwError("revise 需要非空 instruction", code=EXIT_CONFIG)
    if project is None:
        project = _resolve_plan_project(root, plan_id)
    old_path, old = _load_plan(root, project, plan_id)
    status = str(old.get("status"))
    if status == PLAN_STATUS_SUPERSEDED:
        raise FtwError(
            f"计划 {plan_id} 已被更新版本取代，不能再改它",
            code=EXIT_CONFIG,
            hint="revise 最新的 draft 或 confirmed 计划",
        )
    number = (_plan_versions(root, project)[-1:] or [0])[0] + 1
    new_id = f"plan-v{number:03d}"
    new: dict[str, Any] = {
        "apiVersion": PLAN_API_VERSION,
        "kind": PLAN_KIND,
        "mode": PLAN_MODE,
        "plan_id": new_id,
        "status": PLAN_STATUS_DRAFT,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": {
            "goal": (old.get("metadata") or {}).get("goal"),
            "constraints": dict((old.get("metadata") or {}).get("constraints") or {}),
            "revise_of": plan_id,
            "instruction": instruction.strip(),
            "scope": [str(item) for item in scope or []],
        },
        "stages": [dict(stage) for stage in old.get("stages") or PLAN_STAGES],
    }
    old_text = old_path.read_text(encoding="utf-8")
    new_text = yaml.safe_dump(new, allow_unicode=True, sort_keys=False)
    diff_lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=plan_id,
        tofile=new_id,
    )
    diff_body = "".join(diff_lines) or f"# {plan_id} 与 {new_id} 内容一致\n"
    new_path = _plan_path(root, project, new_id)
    _dump_plan(new_path, new)
    (plans_dir(root, project) / f"{new_id}.diff").write_text(diff_body, encoding="utf-8")
    superseded: str | None = None
    if status == PLAN_STATUS_DRAFT:
        # draft 被改：直接标 superseded（没有 active 身份要保）
        old["status"] = PLAN_STATUS_SUPERSEDED
        _dump_plan(old_path, old)
        superseded = plan_id
    relative = new_path.relative_to(root).as_posix()
    _append_plan_audit(
        root,
        project,
        {
            "ts": new["generated_at"],
            "action": "plan.revise",
            "actor": "planner",
            "plan_id": new_id,
            "path": relative,
            "status": PLAN_STATUS_DRAFT,
            "revise_of": plan_id,
            "superseded": superseded,
            "instruction": instruction.strip()[:500],
            "stages": [str(stage.get("id")) for stage in new["stages"]],
        },
    )
    return {"new_plan_id": new_id, "diff": diff_body, "path": relative}


def confirm_plan(
    root: Path,
    *,
    project: str | None = None,
    plan_id: str,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """确认计划（可逆写 + 审计）：新版 confirmed 生效，其余 confirmed 版让位。

    幂等（09 §4）：scope=plan:{project}:{plan_id}（防多工程 plan-v001 碰撞），
    仅已绑定（bound is not None）重放返回 replayed=True；在途未绑定按并发 17 拒绝；
    失败路径自动释放键，成功后绑定 plan_id。
    """
    if project is None:
        project = _resolve_plan_project(root, plan_id)
    path, payload = _load_plan(root, project, plan_id)
    status = str(payload.get("status"))
    resolved_project = project or "workspace"
    scope_key = f"plan:{resolved_project}:{plan_id}"
    # 与 api/tools 同口径：同键异体（换 project/plan_id）不能静默回放旧确认。
    fingerprint = jobs.request_fingerprint({"plan_id": plan_id, "project": project})
    if idempotency_key:
        found, bound = jobs.idempotency_lookup(
            root, scope_key, idempotency_key, fingerprint=fingerprint
        )
        if found and bound is not None:
            return {"plan_id": plan_id, "active": True, "replayed": True}
        if found:
            raise FtwError(
                "同一幂等键的确认正在处理",
                code=locks.CONCURRENT_EXIT,
                hint="稍后重试，或换一个 Idempotency-Key",
            )
    if status == PLAN_STATUS_SUPERSEDED:
        raise FtwError(
            f"计划 {plan_id} 已被更新版本取代，不能确认",
            code=EXIT_CONFIG,
            hint="确认最新的 draft 计划",
        )
    if idempotency_key and not jobs.idempotency_claim(
        root, scope_key, idempotency_key, fingerprint=fingerprint
    ):
        raise FtwError(
            "同一幂等键的确认正在处理",
            code=locks.CONCURRENT_EXIT,
            hint="稍后重试，或换一个 Idempotency-Key",
        )
    try:
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        if status != PLAN_STATUS_CONFIRMED:
            payload["status"] = PLAN_STATUS_CONFIRMED
            _dump_plan(path, payload)
        # active 交接：同目录其余 confirmed 版标 superseded（只可能有一份 active）
        for other_path in plans_dir(root, project).glob("plan-v*.yaml"):
            if other_path == path or not PLAN_NAME_PATTERN.match(other_path.stem):
                continue
            try:
                other = yaml.safe_load(other_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                continue
            if isinstance(other, dict) and other.get("status") == PLAN_STATUS_CONFIRMED:
                other["status"] = PLAN_STATUS_SUPERSEDED
                _dump_plan(other_path, other)
        relative = path.relative_to(root).as_posix()
        _append_plan_audit(
            root,
            project,
            {
                "ts": stamp,
                "approved_at": stamp,
                "action": "plan.confirm",
                "actor": "human",
                "plan_id": plan_id,
                "path": relative,
                "status": PLAN_STATUS_CONFIRMED,
            },
        )
    except BaseException:
        if idempotency_key:
            jobs.idempotency_release(root, scope_key, idempotency_key)
        raise
    if idempotency_key:
        jobs.idempotency_bind(root, scope_key, idempotency_key, plan_id)
    return {"plan_id": plan_id, "active": True, "replayed": False}


def active_plan(root: Path, project: str | None) -> dict[str, Any] | None:
    """当前生效（confirmed）的计划；没有就 None——不猜、不拿 draft 顶替。"""
    for number in reversed(_plan_versions(root, project)):
        path = plans_dir(root, project) / f"plan-v{number:03d}.yaml"
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(payload, dict) and payload.get("status") == PLAN_STATUS_CONFIRMED:
            return payload
    return None
