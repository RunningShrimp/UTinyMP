"""planner 共享常量、正则词表、提示词、协议与数据结构（自 planner.py 拆分）。

零 IO、零内部子模块回引（仅依赖 core 基础定义与 tools 执行器键名常量）。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ftflow.agent.tools import (
    EXEC_DISPATCH_STOP,
    EXEC_DISPATCH_TRAIN,
    EXEC_LIST_TARGETS,
    EXEC_PREFLIGHT_REMOTE,
    EXEC_RUNTIME_PLAN,
    EXEC_START_DETACHED,
    EXEC_STOP_JOB,
)
from ftflow.core import settings
from ftflow.core.chat import ConversationState
from ftflow.core.errors import FtwError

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
