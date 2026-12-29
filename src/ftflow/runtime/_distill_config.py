"""蒸馏配置、常量、数据模型与教师配置加载。

从 `ftflow.runtime.distill` 拆出的叶子模块：不依赖其他 `_distill_*` 兄弟模块。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import llm_client
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.paths import workspace_root
from ftflow.core.spec import Project, load_project

# 退出码（PRD §10.4 / 模块 08）：重复的收敛进 core.errors，蒸馏独有的留在这里。
EXIT_QUALITY = 5
EXIT_BUDGET = 14
EXIT_TEACHER = 15

# 工程内相对路径（AGENTS §6.7）。
TEACHER_FILE = "distill/teacher.yaml"
PROMPT_FILE = "distill/prompts/default.yaml"
TASKS_FILE = "distill/tasks/seeds.jsonl"
CACHE_DIR = "distill/cache"
TRACES_DIR = "distill/traces"
REPORT_FILE = "reports/distill.json"
PROCESSED_DIR = "datasets/processed"
TRAINING_DIR = "datasets/validated"

# 调用参数。
REQUEST_TIMEOUT_S = 60
RETRY_BACKOFF_S: tuple[float, ...] = (1.0, 4.0, 16.0)
MAX_RETRIES = 3
RETRY_AFTER_MAX_S = 300
DEFAULT_CONCURRENCY = 4
DEFAULT_TOKENS_PER_SAMPLE = 1200
TOKENS_PER_MILLION = 1_000_000
CHARS_PER_TOKEN = 1.6
INPUT_OVERHEAD_FACTOR = 1.3
JUDGE_OUTPUT_TOKENS_ESTIMATE = 64
FAILURE_RATE_ABORT = 0.10
EVIDENCE_TAIL_CHARS = 500
BODY_TAIL_CHARS = 200
DUPLICATE_THRESHOLD = 0.8
DUPLICATE_MAX_COMPARE = 50_000
LOCAL_PROVIDERS = llm_client.LOCAL_PROVIDERS
ANTHROPIC_PROVIDER = llm_client.ANTHROPIC_PROVIDER
ANTHROPIC_VERSION = llm_client.ANTHROPIC_VERSION
MIXED_CURRENCY = "MIXED"
UNPRICED_CURRENCY = "UNPRICED"
SUPPORTED_CURRENCIES = frozenset({"USD", "CNY"})
COST_Q6 = Decimal("0.000001")
COST_Q8 = Decimal("0.00000001")
REASONING_MODEL_RE = re.compile(
    r"(?:^|[^a-z0-9])(reasoner|r1|qwq|o1|o3|o4-mini|thinking)(?:$|[^a-z0-9])"
)
PROMPT_VERSION_FALLBACK = "builtin-v1"
FIXTURE_ENV = "FTFLOW_TEACHER_FIXTURE"
# 种子可执行校验的最小环境变量白名单：绝不透传教师密钥或其它 *_KEY/*_TOKEN/*_SECRET。
EXECUTABLE_ENV_WHITELIST = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
    "SYSTEMROOT",
    "WINDIR",
    "PATHEXT",
)
VALIDATED_SPLIT_FILES = ("train.jsonl", "valid.jsonl", "test.jsonl")
VALIDATED_TRACKED_FILES = (*VALIDATED_SPLIT_FILES, "dataset_info.json", "dataset.yaml")

# PRD 要求每条 trace 必须带的字段（G6 可追溯）。
TRACE_REQUIRED_FIELDS = (
    "input",
    "reasoning_content",
    "content",
    "tokens_in",
    "tokens_out",
    "cost",
    "teacher_model",
    "params_hash",
    "prompt_version",
    "trace_source",
    "duration_ms",
)

TRACE_FIELDS = (
    "id",
    "input",
    "status",
    "trace_source",
    "tokens_in",
    "tokens_out",
    "cost",
    "truncated",
    "cache_hit",
    "teacher_model",
    "elapsed_ms",
)

BUILTIN_SYSTEM = (
    "你是数据合成教师：先给出可核查的推理过程，再给出最终答案。"
    "只回答用户的问题，不要输出与问题无关的内容。"
)
BUILTIN_TEMPLATE = "{input}"

JUDGE_SYSTEM = (
    "你是独立评委。按评分标准 {rubric} 判断候选答案是否正确、完整、格式合规。"
    '只输出一个 JSON 对象：{{"score": 0 到 1 的小数, "reason": "一句话理由"}}。'
)


@dataclass(frozen=True)
class PriceEntry:
    """一个供应商的单价。source 与 verified_on 必填：用户要能判断价格是否过期。"""

    input_per_million: float
    output_per_million: float
    currency: str | None
    source: str
    verified_on: str
    thinking_output_per_million: float | None = None
    note: str = ""


# 内置价格表：单位是「每 100 万 token」。来源与核验日期随计划一起输出，
# 用户能判断价格是否过期；换供应商或价格变动时用 teacher.yaml 的 pricing: 覆盖。
PRICE_TABLE: dict[str, PriceEntry] = {
    "deepseek": PriceEntry(
        input_per_million=0.14,
        output_per_million=0.28,
        currency="USD",
        source="https://api-docs.deepseek.com/quick_start/pricing",
        verified_on="2026-11-04",
        note="deepseek-chat / deepseek-reasoner 已于 2026-07-24 退役并映射到 "
        "deepseek-v4-flash；模型名与 base_url 可在 teacher.yaml 覆盖",
    ),
    "qwen": PriceEntry(
        input_per_million=0.8,
        output_per_million=2.0,
        currency="CNY",
        source="https://help.aliyun.com/zh/model-studio/qwen-plus",
        verified_on="2026-11-04",
        thinking_output_per_million=8.0,
        note="开启思考模式时输出按 8 CNY/1M 计价（Input<=128k 档）",
    ),
    "openai": PriceEntry(
        input_per_million=2.50,
        output_per_million=10.00,
        currency="USD",
        source="https://platform.openai.com/docs/pricing",
        verified_on="2026-11-04",
        note="数字来自第三方比价页（非官方页），务必与官方定价页复核；可用 pricing: 覆盖",
    ),
    "vllm": PriceEntry(
        input_per_million=0.0,
        output_per_million=0.0,
        currency="USD",
        source="local",
        verified_on="2026-11-04",
        note="本地自托管，不产生教师账单",
    ),
    "ollama": PriceEntry(
        input_per_million=0.0,
        output_per_million=0.0,
        currency="USD",
        source="local",
        verified_on="2026-11-04",
        note="本地自托管，不产生教师账单",
    ),
}

DEFAULT_BASE_URLS = {
    "deepseek": "https://api.deepseek.com",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "openai": "https://api.openai.com/v1",
    "vllm": "http://127.0.0.1:8000/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}


@dataclass(frozen=True)
class BudgetConfig:
    """预算闸门。on_exceed=ask 时不硬停，改为要人工审批（退出码 6）。"""

    usd: float | None = None
    tokens: int | None = None
    on_exceed: str = "stop"
    limit: float | None = None
    currency: str | None = None
    token_only: bool = False
    pricing: dict[str, Any] | None = None


@dataclass(frozen=True)
class VerifyConfig:
    """质量闸门：可执行校验 + 独立评委（评委密钥 repr=False 防误打印）。"""

    executable_enabled: bool = False
    executable_timeout_s: int = 10
    judge_enabled: bool = False
    judge_model: str | None = None
    judge_base_url: str | None = None
    judge_rubric: str = "correctness_then_format"
    judge_threshold: float = 0.8
    min_pass_rate: float = 0.7
    judge_provider: str | None = None
    judge_api_key_env: str | None = None
    judge_secret_key: str | None = field(default=None, repr=False)
    judge_currency: str | None = None
    judge_price_in: float = 0.0
    judge_price_out: float = 0.0
    judge_price_source: str = ""
    judge_price_verified_on: str = ""
    judge_price_unverified: bool = False


@dataclass(frozen=True)
class TeacherConfig:
    """教师配置快照：teacher.yaml 优先，其次 Spec 的 distill.teacher（密钥 repr=False）。"""

    provider: str
    model: str
    base_url: str
    api_key_env: str | None
    params: dict[str, Any]
    currency: str | None
    price_in: float
    price_out: float
    price_source: str
    price_verified_on: str
    timeout_s: int
    thinking_mode: str
    thinking_capture: bool
    tasks_path: str
    tasks_limit: int
    budget: BudgetConfig
    concurrency: int
    verify: VerifyConfig
    output: dict[str, Any]
    prompt_version: str
    unpriced: bool = False
    secret_key: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class DistillPlan:
    """一次批量合成的开销预估。不发任何请求（US-DISTILL-001）。"""

    samples: int
    tokens_in_per_sample: int
    tokens_out_per_sample: int
    price_in: float
    price_out: float
    total_cost: float | None
    currency: str
    assumptions: tuple[str, ...]
    price_source: str = ""
    price_verified_on: str = ""
    costs_by_currency: dict[str, float] = field(default_factory=dict)
    teacher_costs_by_currency: dict[str, float] = field(default_factory=dict)
    judge_costs_by_currency: dict[str, float] = field(default_factory=dict)
    judge_tokens_in_per_sample: int = 0
    judge_tokens_out_per_sample: int = 0
    unpriced: bool = False
    judge_price_unverified: bool = False
    unpriced_currencies: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    has_budget: bool = True


@dataclass(frozen=True)
class RunOptions:
    """run_with_progress 参数对象（保持公共入口 <= 5 参数，AGENTS §4 #2）。"""

    limit: int | None = None
    concurrency: int | None = None
    approve: bool = False
    client: Any = None
    on_progress: Callable[[dict[str, Any]], None] | None = None


@dataclass(frozen=True)
class PromptTemplate:
    """提示词模板：version 进 prompt_version 与缓存键。"""

    version: str
    system: str
    template: str


@dataclass(frozen=True)
class TeacherResponse:
    """一次教师响应（已归一化）。"""

    content: str
    reasoning_content: str
    trace_source: str
    finish_reason: str
    tokens_in: int
    tokens_out: int
    truncated: bool
    duration_ms: int


@dataclass(frozen=True)
class TeacherOutcome:
    """一次教师调用的结果：失败时 response 为空，错误写 error。"""

    response: TeacherResponse | None
    error: str | None
    correlation_id: str


@dataclass(frozen=True)
class HttpOutcome:
    """一次 HTTP 调用的结果。"""

    body: dict[str, Any] | None
    error: str | None


@dataclass
class RunContext:
    """一次 run 的共享上下文。lock 保护 trace 追加与缓存写入。

    abort 是限流闸：教师报 429 且 Retry-After 超限时置位，其余 worker
    在发请求前先看这个闸，避免暂停之后还继续发请求空转烧钱（PRD §12）。
    """

    project_dir: Path
    cfg: TeacherConfig
    prompt: PromptTemplate
    trace_path: Path
    fixture: FixtureReplayer | None
    client: Any
    client_injected: bool = False
    on_progress: Callable[[dict[str, Any]], None] | None = None
    approved: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    abort: threading.Event = field(default_factory=threading.Event)
    spent_by_currency: dict[str, Decimal] = field(default_factory=dict)
    spent_tokens: int = 0
    budget_exceeded: str | None = None


class FixtureReplayer:
    """录制响应回放：无 key 时的离线替身（PRD §3.1 #7）。

    带 model 的条目只回放给同名模型（教师与评委各取各的），不带 model 的
    条目按顺序给任何模型用。
    """

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._by_model: dict[str, list[dict[str, Any]]] = {}
        self._any: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        for payload in payloads:
            model = payload.get("model")
            if isinstance(model, str) and model:
                self._by_model.setdefault(model, []).append(payload)
            else:
                self._any.append(payload)

    def next_response(self, model: str) -> dict[str, Any] | None:
        with self._lock:
            queue = self._by_model.get(model)
            if queue:
                return queue.pop(0)
            if self._any:
                return self._any.pop(0)
            return None


def _optional_ws_settings(
    project_dir: Path,
) -> tuple[Path | None, ws_settings.WorkspaceSettings, ws_settings.WorkspaceSecrets]:
    try:
        ws_root = workspace_root(project_dir)
    except FtwError:
        return None, ws_settings.WorkspaceSettings(), ws_settings.WorkspaceSecrets()
    return ws_root, ws_settings.load_settings(ws_root), ws_settings.load_secrets(ws_root)


def _secret_allowed(
    target_base: str,
    ws_base: str,
    ws_key: str,
    *,
    blocked: bool = False,
) -> str | None:
    if blocked or not ws_key:
        return None
    norm_ws = ws_settings.normalize_base_url(ws_base)
    norm_target = ws_settings.normalize_base_url(target_base)
    if not norm_ws or not norm_target or norm_target != norm_ws:
        return None
    return ws_key


def _build_verify_config(
    project: Project,
    override: dict[str, Any],
    ws_judge: ws_settings.LlmSlotSettings,
    ws_judge_key: str,
    *,
    teacher_price: PriceEntry | None = None,
) -> VerifyConfig:
    judge = project.distill.verify.judge
    raw_override = override.get("judge")
    override_judge = raw_override if isinstance(raw_override, dict) else {}
    explicit_prov = str(override_judge.get("provider") or "").strip().lower()
    ws_prov = ws_judge.provider.strip().lower()
    provider = explicit_prov or ws_prov or None
    explicit_base = _judge_base_url(override) or ""
    ws_base = ws_judge.base_url.strip()
    judge_base = explicit_base or ws_base or DEFAULT_BASE_URLS.get(provider or "", "") or None
    if judge_base:
        judge_base = llm_client.validate_endpoint_url(
            judge_base, provider=provider, label="评委 base_url"
        )
    raw_env = override_judge.get("api_key_env")
    judge_key_env = str(raw_env).strip() if isinstance(raw_env, str) and raw_env.strip() else None
    no_key = "api_key_env" in override_judge and override_judge["api_key_env"] is None
    blocked = no_key or bool(judge_key_env) or bool(explicit_prov and explicit_prov != ws_prov)
    secret_key = _secret_allowed(judge_base or "", ws_base, ws_judge_key, blocked=blocked)
    j_price, j_unverified = _resolve_judge_price(
        override_judge, provider, judge_base, teacher_price
    )
    return VerifyConfig(
        executable_enabled=project.distill.verify.executable.enabled,
        executable_timeout_s=project.distill.verify.executable.timeout_s,
        judge_enabled=judge.enabled,
        judge_model=judge.model or (ws_judge.model.strip() or None),
        judge_base_url=judge_base,
        judge_rubric=judge.rubric,
        judge_threshold=judge.threshold,
        min_pass_rate=judge.min_pass_rate,
        judge_provider=provider,
        judge_api_key_env=judge_key_env,
        judge_secret_key=secret_key,
        judge_currency=j_price.currency,
        judge_price_in=j_price.input_per_million,
        judge_price_out=j_price.output_per_million,
        judge_price_source=j_price.source,
        judge_price_verified_on=j_price.verified_on,
        judge_price_unverified=j_unverified,
    )


def _resolve_teacher_fields(
    override: dict[str, Any],
    spec_teacher: dict[str, Any],
    ws_teacher: ws_settings.LlmSlotSettings,
) -> tuple[str, str, str, str]:
    provider = str(
        override.get("provider") or spec_teacher.get("provider") or ws_teacher.provider or ""
    ).strip()
    if not provider:
        raise FtwError(
            "没有配置教师：Spec 的 distill.teacher 为空，distill/teacher.yaml 也没有 provider",
            code=EXIT_CONFIG,
            hint="在 project.yaml 写 distill.teacher，或直接编辑 distill/teacher.yaml",
        )
    model = str(
        override.get("model") or spec_teacher.get("model") or ws_teacher.model or ""
    ).strip()
    if not model:
        raise FtwError("教师缺少 model", code=EXIT_CONFIG, hint="在 teacher.yaml 写 model")
    explicit_base = str(override.get("base_url") or spec_teacher.get("base_url") or "").strip()
    raw_base = explicit_base or ws_teacher.base_url or DEFAULT_BASE_URLS.get(provider, "")
    base_url = _expand_env(raw_base).strip()
    if not base_url:
        raise FtwError(
            f"教师 {provider} 缺少 base_url",
            code=EXIT_CONFIG,
            hint="在 teacher.yaml 写 base_url（OpenAI 兼容端点）",
        )
    return provider, model, base_url, explicit_base


def _teacher_secret_key(
    override: dict[str, Any],
    spec_teacher: dict[str, Any],
    ws_teacher: ws_settings.LlmSlotSettings,
    ws_key: str,
    *,
    base_url: str,
) -> str | None:
    api_key_env = _first_present(override, spec_teacher, "api_key_env")
    no_key = "api_key_env" in override and override["api_key_env"] is None
    explicit_prov = str(override.get("provider") or spec_teacher.get("provider") or "").strip()
    ws_prov = ws_teacher.provider.strip().lower()
    blocked = (
        no_key
        or bool(api_key_env)
        or bool(explicit_prov and explicit_prov.lower() != ws_prov)
    )
    return _secret_allowed(base_url, ws_teacher.base_url, ws_key, blocked=blocked)


def _build_budget_config(project: Project, spec_pricing: dict[str, Any] | None) -> BudgetConfig:
    b = project.distill.budget
    return BudgetConfig(
        usd=b.usd,
        tokens=b.tokens,
        on_exceed=b.on_exceed,
        limit=b.limit,
        currency=b.currency,
        token_only=b.token_only,
        pricing=spec_pricing,
    )


def load_teacher(project_dir: Path) -> TeacherConfig:
    """读教师配置：distill/teacher.yaml 优先，其次 Spec，再回退工作区设置中心。"""
    project = _load_spec(project_dir)
    spec_teacher = _teacher_from_spec(project)
    override = _read_yaml(project_dir / TEACHER_FILE)
    _, ws_cfg, ws_secrets = _optional_ws_settings(project_dir)
    provider, model, base_url, _ = _resolve_teacher_fields(
        override, spec_teacher, ws_cfg.distill_teacher
    )
    base_url = llm_client.validate_endpoint_url(
        base_url, provider=provider, label="教师 base_url"
    )
    params = {**spec_teacher.get("params", {}), **(override.get("params") or {})}
    thinking = project.distill.thinking
    raw_pricing = project.distill.budget.pricing
    spec_pricing = raw_pricing.model_dump() if raw_pricing is not None else None
    price = _resolve_price(
        provider, override.get("pricing"), thinking.mode != "answer_only",
        spec_pricing=spec_pricing, token_only=project.distill.budget.token_only,
    )
    tasks = project.distill.tasks
    api_key_env = _first_present(override, spec_teacher, "api_key_env")
    secret_key = _teacher_secret_key(
        override, spec_teacher, ws_cfg.distill_teacher,
        ws_secrets.distill_teacher_api_key, base_url=base_url,
    )
    verify = _build_verify_config(
        project, override, ws_cfg.eval_judge,
        ws_secrets.eval_judge_api_key, teacher_price=price,
    )
    return TeacherConfig(
        provider=provider, model=model, base_url=base_url, api_key_env=api_key_env,
        params=params, currency=price.currency, price_in=price.input_per_million,
        price_out=price.output_per_million, price_source=price.source,
        price_verified_on=price.verified_on,
        timeout_s=int(override.get("timeout_s") or REQUEST_TIMEOUT_S),
        thinking_mode=thinking.mode, thinking_capture=thinking.capture,
        tasks_path=tasks.path if tasks else TASKS_FILE,
        tasks_limit=tasks.limit if tasks else 0,
        budget=_build_budget_config(project, spec_pricing),
        concurrency=project.distill.concurrency, verify=verify,
        output=dict(project.distill.output),
        prompt_version=_load_prompt(project_dir).version,
        unpriced=price.currency is None, secret_key=secret_key,
    )


def _load_spec(project_dir: Path) -> Project:
    path = project_dir / "project.yaml"
    if not path.is_file():
        raise FtwError(
            f"工程缺少 project.yaml：{path}",
            code=EXIT_CONFIG,
            hint="先用 ftflow new 生成工程",
        )
    project, errors = load_project(path)
    if errors:
        raise FtwError(
            f"Spec 校验失败：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先跑 ftflow validate 修好 Spec",
        )
    return project


def _read_yaml(path: Path) -> dict[str, Any]:
    """读 YAML 映射；文件不存在返回空映射，解析失败报错。"""
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(
            f"读取 {path.name} 失败：{exc}",
            code=EXIT_CONFIG,
            hint="修好 YAML 语法后重试",
        ) from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise FtwError(
            f"{path.name} 顶层必须是映射",
            code=EXIT_CONFIG,
        )
    return data


def _teacher_from_spec(project: Project) -> dict[str, Any]:
    teacher = project.distill.teacher
    if teacher is None:
        return {}
    return {
        "provider": teacher.provider,
        "model": teacher.model,
        "base_url": teacher.base_url,
        "api_key_env": teacher.api_key_env,
        "params": dict(teacher.params),
    }


def _first_present(override: dict[str, Any], spec: dict[str, Any], key: str) -> Any:
    """teacher.yaml 显式写了就听它的（写 null 表示不用 key）。"""
    if key in override:
        return override[key]
    return spec.get(key)


def _expand_env(value: str) -> str:
    """把 ${NAME} 展开成环境变量值；展开不了就原样返回。"""
    text = value.strip()
    if text.startswith("${") and text.endswith("}"):
        name = text[2:-1]
        found = os.environ.get(name)
        if found:
            return found
        raise FtwError(
            f"环境变量 {name} 未设置：base_url 引用了它",
            code=EXIT_CONFIG,
            hint=f"export {name}=https://...（不要把凭据写进工程文件）",
        )
    return text


def _judge_base_url(override: dict[str, Any]) -> str | None:
    judge = override.get("judge")
    if isinstance(judge, dict):
        base = judge.get("base_url")
        if isinstance(base, str) and base.strip():
            return base.strip()
    return None


def _parse_price_number(data: dict[str, Any], field_name: str, label: str) -> float:
    raw = data.get(field_name)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise FtwError(
            f"{label} 的 {field_name} 必须是合法非负数字（当前为 {type(raw).__name__}）",
            code=EXIT_CONFIG,
            hint="填写 >= 0 的有限数值，例如 0.5",
        )
    try:
        value = float(raw)
    except OverflowError as exc:
        raise FtwError(
            f"{label} 的 {field_name} 超出浮点数范围",
            code=EXIT_CONFIG,
            hint="填写 >= 0 且非 NaN/Inf 的有限数值",
        ) from exc
    if not math.isfinite(value) or value < 0:
        raise FtwError(
            f"{label} 的 {field_name} 必须是有限非负数（当前为 {value}）",
            code=EXIT_CONFIG,
            hint="填写 >= 0 且非 NaN/Inf 的数值",
        )
    return value


def _price_from_mapping(data: dict[str, Any], default_source: str) -> PriceEntry:
    label = str(data.get("source") or default_source)
    price_in = _parse_price_number(data, "input_per_million", label)
    price_out = _parse_price_number(data, "output_per_million", label)
    if "currency" not in data:
        currency = "USD"
    else:
        raw_cur = data["currency"]
        if not isinstance(raw_cur, str):
            raise FtwError(
                f"{label} 的 currency 必须是字符串（USD 或 CNY）",
                code=EXIT_CONFIG,
                hint="支持 USD 或 CNY；缺省表示 USD",
            )
        currency = raw_cur.strip().upper()
        if currency not in SUPPORTED_CURRENCIES:
            raise FtwError(
                f"{label} 的 currency 非法：{raw_cur!r}",
                code=EXIT_CONFIG,
                hint="仅支持 USD 或 CNY",
            )
    return PriceEntry(
        input_per_million=price_in,
        output_per_million=price_out,
        currency=currency,
        source=label,
        verified_on=str(data.get("verified_on") or "未标注"),
    )


def _resolve_price(
    provider: str,
    override: Any,
    thinking_enabled: bool,
    *,
    spec_pricing: dict[str, Any] | None = None,
    token_only: bool = False,
) -> PriceEntry:
    """单价：teacher.yaml > spec.budget.pricing > 内置表 > token_only(None)；绝不猜价。"""
    if isinstance(override, dict) and override:
        return _price_from_mapping(override, "teacher.yaml:pricing（用户覆盖，未标注来源）")
    if isinstance(spec_pricing, dict) and spec_pricing:
        return _price_from_mapping(spec_pricing, "project.yaml:distill.budget.pricing（用户覆盖）")
    entry = PRICE_TABLE.get(provider)
    if entry is not None:
        if thinking_enabled and entry.thinking_output_per_million is not None:
            return replace(entry, output_per_million=entry.thinking_output_per_million)
        return entry
    if token_only:
        return PriceEntry(
            input_per_million=0.0,
            output_per_million=0.0,
            currency=None,
            source="token_only（未配置单价，仅按 token 限额）",
            verified_on="",
        )
    raise FtwError(
        f"没有 {provider} 的内置价格：不猜价",
        code=EXIT_CONFIG,
        hint="在 distill/teacher.yaml 写 pricing: {input_per_million, output_per_million, "
        "currency, source, verified_on}",
    )


def _resolve_judge_price(
    override_judge: dict[str, Any],
    provider: str | None,
    judge_base: str | None,
    teacher_price: PriceEntry | None,
) -> tuple[PriceEntry, bool]:
    """评委单价：judge.pricing > PRICE_TABLE > 回环免费 > 沿用教师 > 诚实未核价(None)。"""
    raw_pricing = override_judge.get("pricing")
    if isinstance(raw_pricing, dict) and raw_pricing:
        return _price_from_mapping(raw_pricing, "teacher.yaml:judge.pricing（用户覆盖）"), False
    if provider and provider in PRICE_TABLE:
        return PRICE_TABLE[provider], False
    if not provider and judge_base and llm_client.is_loopback_url(judge_base):
        return (
            PriceEntry(0.0, 0.0, currency="USD", source="local", verified_on=""),
            False,
        )
    if not provider and not judge_base and teacher_price is not None:
        return teacher_price, teacher_price.currency is None
    return (
        PriceEntry(
            0.0,
            0.0,
            currency=None,
            source="未核价（未配置 judge.pricing）",
            verified_on="",
        ),
        True,
    )


def _load_prompt(project_dir: Path) -> PromptTemplate:
    """读提示词模板；没有就用内置的，version 决定 prompt_version。"""
    data = _read_yaml(project_dir / PROMPT_FILE)
    return PromptTemplate(
        version=str(data.get("version") or PROMPT_VERSION_FALLBACK),
        system=str(data.get("system") or BUILTIN_SYSTEM),
        template=str(data.get("template") or BUILTIN_TEMPLATE),
    )


def _params_hash(cfg: TeacherConfig) -> str:
    """参数指纹：模型 + 采样参数 + prompt 版本，换配置即换指纹。"""
    params = json.dumps(cfg.params, sort_keys=True, ensure_ascii=False)
    blob = f"{cfg.model}\n{params}\n{cfg.prompt_version}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _tail(text: str, size: int = BODY_TAIL_CHARS) -> str:
    return text.strip()[-size:]


def _now() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def _fixture_configured() -> bool:
    """是否配了录制回放：有 fixture 就不需要 API key。"""
    return bool(os.environ.get(FIXTURE_ENV))


def _load_fixture() -> FixtureReplayer | None:
    """读录制响应（无 key 时的离线替身）。"""
    raw = os.environ.get(FIXTURE_ENV)
    if not raw:
        return None
    path = Path(raw)
    if not path.is_file():
        raise FtwError(
            f"fixture 文件不存在：{path}",
            code=EXIT_CONFIG,
            hint="--fixture 指向录制好的教师响应 JSONL",
        )
    payloads: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise FtwError(
                f"fixture 第 {number} 行不是合法 JSON：{exc.msg}",
                code=EXIT_CONFIG,
            ) from exc
        if not isinstance(payload, dict):
            raise FtwError(f"fixture 第 {number} 行必须是 JSON 对象", code=EXIT_CONFIG)
        payloads.append(payload)
    return FixtureReplayer(payloads)
