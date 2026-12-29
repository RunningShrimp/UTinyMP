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
    EXEC_LIST_TARGETS,
    EXEC_PREFLIGHT_REMOTE,
    EXEC_RUNTIME_PLAN,
    EXEC_START_DETACHED,
    EXEC_STOP_JOB,
    TOOL_CODE_APPLY,
    TOOL_CODE_GENERATE,
    TOOL_CODE_PROPOSE,
    TOOL_EVAL_RUN,
    TOOL_JOB_LOGS,
    TOOL_JOB_STATUS,
    TOOL_MODEL_EXPORT,
    TOOL_PLAYGROUND_STATUS,
    TOOL_SELECTOR_RECOMMEND,
    TOOL_TARGET_LIST,
    TOOL_TASK_ANALYZE,
    TOOL_TRAIN_DEPLOY,
    TOOL_TRAIN_DIAGNOSE,
    TOOL_TRAIN_STOP,
    run_tool,
    scrub_workspace_text,
)
from ftflow.core import (
    audit,
    chat,
    edits,
    importer,
    jobs,
    locks,
    paths,
    profile,
    runner,
    selector,
    settings,
    vram,
    workspace,
)
from ftflow.core.chat import (
    ApprovalKind,
    CardAction,
    ChatCard,
    ConversationStage,
    ConversationState,
    DeepLink,
    MessageRole,
    MessageType,
    TextContent,
    TrainReportContent,
)
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_INTERNAL,
    EXIT_INVALID_STATE,
    FtwError,
)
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
# M2-C：存在 planner-state.json 顶层的扩展键（刻意放在 SLOT_KEYS 外，保住 task.analyze 缺口契约）。
SLOT_DATA_STRATEGY = "data_strategy"
SLOT_TARGET = "target"
DATA_STRATEGY_SYNTH = "synth"
DATA_STRATEGY_SEARCH = "search"
DATA_STRATEGY_UPLOAD = "upload"
# 08 §0 R6：数据位置/验收判据/基座必答；约束/非目标可「跳过」落显式默认值。
REQUIRED_SLOTS: tuple[str, ...] = (SLOT_DATA_PATH, SLOT_ACCEPTANCE, SLOT_BASE_MODEL)
DEFAULT_CONSTRAINT = "本机 MPS + Spec 默认超参"
DEFAULT_NON_GOAL: list[str] = ["无（由用户确认）"]
DEFAULT_NOVICE_ACCEPTANCE = "测试集基座对比指标优于基座 + 试聊对比人工体验通过"
DEFAULT_EXPORT_FMT = "merged"
DEFAULT_EXPORT_QUANT = "q4_k_m"
DEFAULT_EVAL_MAX_NEW_TOKENS = 256
# slot_updates 的保留键：简报合成产物（非槽位），进入 briefing 时写入。
BRIEF_KEY = "brief"

# --- 意图与动作字符串约定 ------------------------------------------------------
INTENT_PROVIDE_INFO = "provide_info"
INTENT_CONFIRM = "confirm"
INTENT_REVISE = "revise"
INTENT_ACTION = "action"
INTENT_OFF_TOPIC = "off_topic"
INTENT_EDIT = "edit_code"
LLM_INTENTS: frozenset[str] = frozenset({
    INTENT_PROVIDE_INFO,
    INTENT_CONFIRM,
    INTENT_REVISE,
    INTENT_ACTION,
    INTENT_EDIT,
    INTENT_OFF_TOPIC,
})

# 无动作用空元组表示，不写字符串 "none"。
ACTION_CONFIRM_BRIEF = "confirm_brief"
ACTION_DEPLOY = "deploy"
ACTION_STOP = "stop"
ACTION_STATUS = "status"
ACTION_LOGS = "logs"
ACTION_DIAGNOSE = "diagnose"
ACTION_TARGETS = "targets"
ACTION_EVAL = "eval"
ACTION_EXPORT = "export"
ACTION_PLAYGROUND = "playground"
ACTION_REOPEN = "reopen"
ACTION_ESCALATE = "escalate"

# 11c 对话改码（ADR-0017 / 04-codegen §3）：执行归 handle_user_message 胶水，backend 不落盘（R3）。
ACTION_SPEC_FIELD = "spec_field"
ACTION_CODE_EDIT = "code_edit"
# slot_updates 的保留键：spec_field 命中的 Spec patch（由路由规则确定性算出），
# 与 BRIEF_KEY 同款「保留键绕过槽位合并」。
SPEC_PATCH_KEY = "spec_field_patch"

_SPECIFIC_ACTIONS: frozenset[str] = frozenset({
    ACTION_EVAL,
    ACTION_EXPORT,
    ACTION_PLAYGROUND,
    ACTION_REOPEN,
    ACTION_TARGETS,
    ACTION_LOGS,
    ACTION_DIAGNOSE,
    ACTION_STATUS,
    ACTION_STOP,
})
LLM_ACTIONS_ALLOWLIST: frozenset[str] = _SPECIFIC_ACTIONS | {ACTION_DEPLOY}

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
# 无数据分流短语：具体策略（search/upload）优先于宽泛的「没有数据」。
_DATA_STRATEGY_PATTERNS: tuple[tuple[str, str], ...] = (
    ("搜公开数据集", DATA_STRATEGY_SEARCH),
    ("找公开数据", DATA_STRATEGY_SEARCH),
    ("公开数据集", DATA_STRATEGY_SEARCH),
    ("上传数据", DATA_STRATEGY_UPLOAD),
    ("拖拽上传", DATA_STRATEGY_UPLOAD),
    ("造数据", DATA_STRATEGY_SYNTH),
    ("合成数据", DATA_STRATEGY_SYNTH),
    ("蒸馏数据", DATA_STRATEGY_SYNTH),
    ("没有数据", DATA_STRATEGY_SYNTH),
    ("没数据", DATA_STRATEGY_SYNTH),
    ("暂无数据", DATA_STRATEGY_SYNTH),
)
# 路径：含 / 或 ~ 或数据扩展名；再要求含字母或 ~，滤掉「1/2」这类纯数字片段。
_PATH_TOKEN = re.compile(
    r"~/?[A-Za-z0-9.\-_]+(?:/[A-Za-z0-9.\-_]+)*"
    r"|/?[A-Za-z0-9.\-_]+(?:/[A-Za-z0-9.\-_]+)+"
    r"|/?[A-Za-z0-9.\-_]+\.(?:jsonl|json|csv|xlsx)"
)
_EXPLICIT_STAGING_RE = re.compile(r"暂存路径为\s*[：:]\s*([^\s，,。；;！!？?]+)")
_TARGET_ACTION_RE = re.compile(
    r"(?<!非)目标(?:机|主机|列表|环境|机器)|(?:查看|列出|切换|选择|绑定|有哪些|可用)\s*目标"
)
CARD_SUMMARY_MAX = 300
# 模型名：覆盖主流开源系（chatglm 排 glm 前避免截断）；保留组织前缀以防 HF 401。
_MODEL_TOKEN = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:[A-Za-z0-9.\-_]+/)?"
    r"(?:qwen|deepseek|llama|mistral|gemma|chatglm|glm|yi|phi|baichuan|internlm|minicpm)"
    r"[A-Za-z0-9.\-_]*\d[A-Za-z0-9.\-_]*"
)
_AUTO_MODEL_WORDS = re.compile(r"(?i)(?<![A-Za-z0-9_\-])auto(?![A-Za-z0-9_\-])|自动选型|自动推荐")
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
_NON_CONFIRM_MARKERS = re.compile(
    r"[?？]|吗|么|呢|什么|怎么|能否|是否|对不对|好不好|不确定"
    r"|(?:不|别|先别|暂不|不要|没|未)\s*(?:确认|可以|批准|同意|(?<![a-z])ok(?![a-z]))",
    re.IGNORECASE,
)


def _is_explicit_confirm(user_input: str) -> bool:
    text = user_input.strip()
    if not text or not _CONFIRM_WORDS.search(text):
        return False
    return _NON_CONFIRM_MARKERS.search(text) is None
_REVISE_WORDS = re.compile(r"不对|换|改")
_ACTION_WORDS: tuple[tuple[str, str], ...] = (
    ("开始新回合", ACTION_REOPEN),
    ("重新训练", ACTION_REOPEN),
    ("新一轮", ACTION_REOPEN),
    ("重开会话", ACTION_REOPEN),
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
    ("目标", ACTION_TARGETS),
    ("云卡", ACTION_TARGETS),
    ("远端", ACTION_TARGETS),
    ("算力", ACTION_TARGETS),
    ("gpu", ACTION_TARGETS),
    ("评测", ACTION_EVAL),
    ("评估", ACTION_EVAL),
    ("导出", ACTION_EXPORT),
    ("gguf", ACTION_EXPORT),
    ("ollama", ACTION_EXPORT),
    ("合并权重", ACTION_EXPORT),
    ("试聊", ACTION_PLAYGROUND),
    ("对比", ACTION_PLAYGROUND),
    ("对话测试", ACTION_PLAYGROUND),
)
# 结果类问句（「训练完了吗/结果如何/好了吗」）归 status——用户在 running/done
# 态最常问的就是这个，当 off-topic 会把人推向转人工（chat-e2e UX 缺口 1）。
# 「怎么样」这类泛化词不收：会吞掉合法的 off-topic（「今天天气怎么样」）。
# 08 §2 边界：这些状态允许被建议推进（其余一律 next_state=None，不越状态机）。
_TO_CLARIFYING = frozenset({
    ChatState.DRAFTING, ChatState.CLARIFYING, ChatState.BRIEFING, ChatState.FAILED,
})
_TO_BRIEFING = frozenset({ChatState.DRAFTING, ChatState.CLARIFYING})
_BRIEF_EMIT_STATES = frozenset({ChatState.DRAFTING, ChatState.CLARIFYING, ChatState.BRIEFING})
_NON_EDITABLE_STATES = frozenset({
    ChatState.STAGING,
    ChatState.RUNNING,
    ChatState.APPROVED,
    ChatState.FAILED,
    ChatState.CANCELLED,
    ChatState.DONE,
})
# STAGING 态工程已生成且尚未起训，仍允许提议改参数/改码（经审批落盘）；
# RUNNING 与终态等继续阻断改码意图。
_CODE_EDIT_BLOCKED_STATES = _NON_EDITABLE_STATES - frozenset({ChatState.STAGING})

# ADR-0016 提示词四要点：①只理解不承诺执行；②严格 JSON；③槽位表与跳过语义；
# ④结论引用原文不编造。
LLM_SYSTEM_PROMPT = (
    "你是 ftflow 对话规划器的理解模块，只做理解与规划：抽槽位、判意图、写回复。"
    "禁止承诺执行任何操作：训练/部署/删除都由确定性代码与审批负责。\n"
    "输出严格的 JSON 对象，不要输出 JSON 之外的任何文字。schema：\n"
    '{"intent": "provide_info|confirm|revise|action|edit_code|off_topic", '
    '"slot_updates": {"data_path": "str", "acceptance": "str", "base_model": "str", '
    '"constraint": "str", "non_goal": ["str"]}, "actions": ["str"], "reply": "str"}\n'
    "intent 说明：edit_code=改参数或改代码；actions 为可选动作词表"
    "（deploy/stop/status/logs/diagnose/targets/eval/export/playground/reopen）。\n"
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
    if api_key:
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

    def _resolve_llm(self, ctx: _LlmTurnCtx) -> Turn:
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
    payload = json.dumps(dict(state), ensure_ascii=False, indent=2)
    with locks.acquire(root, (f"planner-{cid}",)):
        tools._atomic_write_text(path, payload)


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
    """组合根注入的执行体（T-M1-12 + M2-C）；字段 None 表示未接线。"""

    root: Path
    start_detached: StartDetached | None = None
    stop_job: StopJob | None = None
    dispatch_train: DispatchTrain | None = None
    dispatch_stop: DispatchStop | None = None
    list_targets: Any = None
    preflight_remote: Any = None
    runtime_plan: Any = None

    def as_mapping(self) -> dict[str, Any]:
        """run_tool 的 executors 映射形状；未设的可选键不写入以保组合根 setdefault 兼容。"""
        mapping: dict[str, Any] = {
            "root": self.root,
            EXEC_START_DETACHED: self.start_detached,
            EXEC_STOP_JOB: self.stop_job,
            EXEC_DISPATCH_TRAIN: self.dispatch_train,
            EXEC_DISPATCH_STOP: self.dispatch_stop,
        }
        if self.list_targets is not None:
            mapping[EXEC_LIST_TARGETS] = self.list_targets
        if self.preflight_remote is not None:
            mapping[EXEC_PREFLIGHT_REMOTE] = self.preflight_remote
        if self.runtime_plan is not None:
            mapping[EXEC_RUNTIME_PLAN] = self.runtime_plan
        return mapping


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


def _resolve_source(root: Path, data_path: str) -> Path:
    """数据槽位 → 实际路径：~ 展开，相对路径按 workspace 根解释并拒软链/穿越。"""
    if "\x00" in data_path:
        raise FtwError(f"非法的数据路径：{data_path}", code=EXIT_CONFIG)
    raw = Path(data_path).expanduser()
    if raw.is_absolute():
        if raw.is_symlink() or ".." in raw.parts:
            raise FtwError(f"拒绝不安全的数据路径：{data_path}", code=EXIT_CONFIG)
        if raw.is_relative_to(root):
            return paths.assert_no_symlink_chain(raw, root)
        return raw.resolve()
    return paths.assert_no_symlink_chain(root / raw, root)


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


_DATA_STRATEGY_CARDS: dict[str, tuple[str, str, str, str, str]] = {
    DATA_STRATEGY_UPLOAD: (
        "data_lab", "upload_data", "上传训练数据",
        "支持拖拽或选择 jsonl/json/csv/xlsx 文件，上传后自动预览并回填 data_path。",
        "去数据工坊上传",
    ),
    DATA_STRATEGY_SEARCH: (
        "public_hub", "data_branch", "搜索公开数据集",
        "已记录数据策略为公开数据集检索（search），可前往公开数据集面板选择并拉取。",
        "搜索公开数据集",
    ),
    DATA_STRATEGY_SYNTH: (
        "synth", "data_branch", "没有数据？可先合成/蒸馏数据",
        "已记录数据策略为合成数据（synth），可前往合成数据向导，或先上传本地样例。",
        "打开合成数据向导",
    ),
}


def _data_strategy_card_and_link(
    strategy: str, project: str | None = None
) -> tuple[ChatCard, DeepLink]:
    key = strategy if strategy in _DATA_STRATEGY_CARDS else DATA_STRATEGY_SYNTH
    subview, kind, title, summary, link_label = _DATA_STRATEGY_CARDS[key]
    link = DeepLink(
        view="workspace", project=project, step="step-1",
        subview=subview, label=link_label,  # type: ignore[arg-type]
    )
    if key == DATA_STRATEGY_UPLOAD:
        actions = [
            CardAction(id="open-upload", label="上传数据文件", kind="open_upload"),
            CardAction(id="open-data-lab", label="打开数据工坊", kind="deep_link", link=link),
        ]
    else:
        btn_id = "open-hub" if key == DATA_STRATEGY_SEARCH else "open-synth"
        btn_label = "去搜公开数据" if key == DATA_STRATEGY_SEARCH else "去合成数据"
        actions = [
            CardAction(id=btn_id, label=btn_label, kind="deep_link", link=link),
            CardAction(id="open-upload", label="改为上传数据", kind="open_upload"),
        ]
    card = ChatCard(
        kind=kind, title=title, summary=summary,  # type: ignore[arg-type]
        payload={"strategy": key}, actions=actions, links=[link],
    )
    return card, link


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


def _retire_approval_id(state: dict[str, Any], approval_id: str) -> None:
    """将已消费或跨轮次隔离的审批 ID 记入 retired_approvals（去重，重开不清）。"""
    retired = list(state.get("retired_approvals") or [])
    if approval_id and approval_id not in retired:
        retired.append(approval_id)
    state["retired_approvals"] = retired


@dataclass(frozen=True)
class _CardScope:
    """审批卡筛选边界：按工程、任务与排除集隔离跨轮次卡片。"""

    project: str | None = None
    job_id: str | None = None
    exclude_ids: frozenset[str] = frozenset()


def _approved_card(
    root: Path,
    cid: str,
    *,
    action: str | None,
    scope: _CardScope | None = None,
) -> chat.ApprovalRecord | None:
    """最新一张 approved 的 kind=deploy 卡，严格按 payload.action、绑定与排除集匹配。"""
    bound = scope or _CardScope()
    for record in reversed(
        chat.list_approvals(root, cid, kind=ApprovalKind.DEPLOY.value, status="approved")
    ):
        if record.approval_id in bound.exclude_ids:
            continue
        payload_action = record.payload.get("action")
        if action is None:
            if payload_action not in (None, "", "train"):
                continue
            if bound.project is not None and record.payload.get("project") != bound.project:
                continue
            return record
        if payload_action == action:
            if (
                action == ACTION_STOP
                and bound.job_id is not None
                and record.payload.get("job_id") != bound.job_id
            ):
                continue
            return record
    return None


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
    stop_payload: dict[str, Any] = {
        "action": ACTION_STOP,
        "job_id": job_id,
        "reason": "用户请求停止（R1 人工显式）",
    }
    if conversation.project:
        stop_payload["project"] = conversation.project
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


def _success_report_links(job: jobs.Job) -> list[DeepLink]:
    if not job.project:
        return []
    return [
        DeepLink(
            view="workspace", project=job.project, step="step-3",
            subview="logs", job_id=job.id, label="查看日志",
        ),
        DeepLink(
            view="workspace", project=job.project, step="step-3",
            subview="series", job_id=job.id, label="查看曲线",
        ),
        DeepLink(
            view="workspace", project=job.project, step="step-4",
            subview="eval", job_id=job.id, label="查看评测",
        ),
        DeepLink(view="playground", project=job.project, label="打开试聊"),
        DeepLink(
            view="workspace", project=job.project, step="step-5",
            subview="export", label="导出模型",
        ),
    ]


def _report_success(root: Path, cid: str, job_id: str) -> None:
    """running→done 的回话（09 §8 #9）：关键数字 + 证据 + 深链 + 按钮。"""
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
        buttons=["查看评测", "打开试聊", "导出模型", "查看日志"],
        links=_success_report_links(job) or None,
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
        target = (
            chat.read_project_target(root, conversation.project)
            if conversation.project
            else "local"
        )
        where = "本机" if target == "local" else f"远端 {target} "
        _append_assistant(
            root, cid, INTENT_ACTION,
            f"构建 Job {job_id} 成功，起训卡片已就绪：批准后在{where}起训。",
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


@dataclass(frozen=True)
class _TurnExecCtx:
    root: Path
    cid: str
    conversation: chat.Conversation
    current: ChatState
    user_input: str
    tool_refs: list[str]
    exec_map: Mapping[str, Any] | None

    def tool_exec(self) -> dict[str, Any]:
        return {**dict(self.exec_map or {}), "root": self.root}


def _expiry_iso() -> str:
    return (datetime.now(UTC) + timedelta(minutes=BRIEF_EXPIRES_MINUTES)).isoformat(
        timespec="seconds"
    )


def _parse_export_options(user_input: str) -> tuple[str, str]:
    lower = user_input.lower()
    fmt = "ollama" if "ollama" in lower else ("gguf" if "gguf" in lower else DEFAULT_EXPORT_FMT)
    quant = "q8_0" if "q8_0" in lower else ("f16" if "f16" in lower else DEFAULT_EXPORT_QUANT)
    return fmt, quant


def _parse_target_alias_choice(user_input: str, targets: list[dict[str, Any]]) -> str | None:
    remote_aliases = sorted(
        (str(row["alias"]) for row in targets if row.get("alias") and row["alias"] != "local"),
        key=len,
        reverse=True,
    )
    lower = user_input.lower()
    for alias in remote_aliases:
        pattern = rf"(?<![A-Za-z0-9._-]){re.escape(alias.lower())}(?![A-Za-z0-9._-])"
        if re.search(pattern, lower):
            return alias
    if "本机" in user_input or re.search(r"(?<![A-Za-z0-9_])local(?![A-Za-z0-9_])", lower):
        return "local"
    return None


def _sanitize_target_row(row: Mapping[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in row.items():
        if key == "key":
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            clean[key] = value
        elif key == "hardware" and isinstance(value, Mapping):
            clean[key] = {
                hk: hv for hk, hv in value.items()
                if hk != "key" and (isinstance(hv, (str, int, float, bool)) or hv is None)
            }
    return clean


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


def _ensure_pending_deploy_card(
    root: Path, cid: str, payload: dict[str, Any], summary: str
) -> bool:
    """幂等创建 pending kind=deploy 卡；已存在完全一致载荷时返回 False。"""
    pending = chat.list_approvals(root, cid, kind=ApprovalKind.DEPLOY.value, status="pending")
    if any(r.payload == payload for r in pending):
        return False
    chat.create_approval(
        root, cid, ApprovalKind.DEPLOY.value, payload,
        summary=summary[:APPROVAL_SUMMARY_MAX],
        expires_at=_expiry_iso(),
    )
    return True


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


def _build_export_preview_card(
    project: str, fmt: str, quant: str, preview: Mapping[str, Any]
) -> tuple[ChatCard, DeepLink]:
    link = DeepLink(
        view="workspace", project=project, step="step-5", subview="export", label="打开导出页"
    )
    card = ChatCard(
        kind="export_summary",
        title=f"导出预览：{project}（{fmt}/{quant}）",
        summary=(
            f"输出目录：{preview.get('output_dir') or '待生成'}；批准后后台执行 model.export。"
        )[:CARD_SUMMARY_MAX],
        payload={
            "project": project, "fmt": fmt, "quant": quant, "dry_run": True,
            "export_id": str(preview.get("export_id") or ""),
            "output_dir": str(preview.get("output_dir") or ""),
        },
        actions=[CardAction(id="open-export", label="打开导出页", kind="deep_link", link=link)],
        links=[link],
    )
    return card, link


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


def _load_approved_deploy_card(
    root: Path, cid: str, approval: chat.ApprovalRecord, action: str
) -> chat.ApprovalRecord | None:
    """重读 DB 终态审批卡（API/CLI 可能传入决策前 pending 卡），拒绝未批或动作不符的卡片。"""
    fresh = chat.get_approval(root, cid, approval.approval_id)
    if (
        fresh is not None
        and fresh.kind == ApprovalKind.DEPLOY
        and fresh.status == "approved"
        and fresh.payload.get("action") == action
    ):
        return fresh
    _append_error(
        root,
        cid,
        FtwError(
            f"审批卡 {approval.approval_id} 未处于已批准的 deploy/{action} 状态，拒绝执行",
            code=EXIT_APPROVAL,
            hint="请先批准对应审批卡片后重试",
        ),
        retryable=False,
    )
    return None


def _parse_eval_max_new_tokens(raw: Any) -> int:
    """校验审批卡 max_new_tokens：仅接受 None（默认）或正整数，拒绝 bool/非整数。"""
    if raw is None:
        return DEFAULT_EVAL_MAX_NEW_TOKENS
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise FtwError(
            f"审批卡 max_new_tokens 不合法：{raw!r}",
            code=EXIT_APPROVAL,
            hint="max_new_tokens 必须为正整数",
        )
    return raw


def _reply_eval_started(
    root: Path,
    cid: str,
    result: Mapping[str, Any],
    params: Mapping[str, Any],
    state: dict[str, Any],
) -> None:
    project = str(params["project"])
    job_id = str(result.get("job_id") or "")
    report_ref = str(result.get("report_ref") or "")
    link = DeepLink(
        view="workspace", project=project or None, step="step-4", subview="eval",
        job_id=job_id or None, report_ref=report_ref or None, label="打开评测结果",
    )
    card = ChatCard(
        kind="eval_summary",
        title=f"评测已启动：{project}",
        summary=f"任务 {job_id} 正在后台执行（不覆盖主训练 job_id）。",
        payload={
            "project": project, "job_id": job_id, "status": "running",
            "max_new_tokens": params["max_new_tokens"], "report_ref": report_ref,
        },
        actions=[CardAction(id="open-eval-run", label="查看评测页", kind="deep_link", link=link)],
        links=[link],
    )
    _save_assistant(
        root, cid,
        _AssistantReply(
            intent=INTENT_ACTION, text=f"已启动评测 {job_id}。", cards=[card], links=[link]
        ),
        state,
    )


def _reply_export_started(
    root: Path,
    cid: str,
    result: Mapping[str, Any],
    params: Mapping[str, Any],
    state: dict[str, Any],
) -> None:
    project = str(params["project"])
    job_id = str(result.get("job_id") or "")
    link = DeepLink(
        view="workspace", project=project or None, step="step-5", subview="export",
        job_id=job_id or None, label="打开导出页",
    )
    card = ChatCard(
        kind="export_summary",
        title=f"导出已启动：{project}（{params['fmt']}/{params['quant']}）",
        summary=f"任务 {job_id} 正在后台执行（不覆盖主训练 job_id）。",
        payload={
            "project": project, "fmt": params["fmt"], "quant": params["quant"],
            "job_id": job_id, "dry_run": False,
            "export_id": str(result.get("export_id") or ""),
            "output_dir": str(result.get("output_dir") or ""),
        },
        actions=[CardAction(id="open-export-run", label="查看导出页", kind="deep_link", link=link)],
        links=[link],
    )
    _save_assistant(
        root, cid,
        _AssistantReply(
            intent=INTENT_ACTION, text=f"已启动导出 {job_id}。", cards=[card], links=[link]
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
        if not workspace.PROJECT_NAME_PATTERN.fullmatch(project):
            raise FtwError(
                f"工程名不合法：{project}",
                code=EXIT_CONFIG,
                hint="工程名只能用小写字母、数字和连字符（2-39 位，字母开头）",
            )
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
