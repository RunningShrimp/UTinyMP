"""离线教师蒸馏（M6）：配置与预算、批量合成、缓存续跑、质量闸门、入训打包。

设计取舍（AGENTS §5.1）：
- 单模块而不是子包：蒸馏只有一条链路（读配置 → 调教师 → 落 trace → 打包），
  拆成 runtime/distill/ 只会多一层转发。
- 教师只走 OpenAI 兼容的 /chat/completions：一套协议覆盖 DeepSeek / Qwen /
  OpenAI / 本地 vLLM（PRD §15「教师接入」）。
- 缓存键 = sha256(输入 + prompt 版本 + 教师模型 + 采样参数)：中断重跑不重复
  计费（NFR-11），教师换版本自然换键。

安全：API key 只从环境变量读，日志与报告里只出现变量名，绝不出现值
（AGENTS §2.1 #1）；种子自带的校验命令用 argv 列表执行，不走 shell。
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from ftflow.core import audit, paths
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, FtwError
from ftflow.core.paths import workspace_root
from ftflow.core.spec import Project, load_project

logger = logging.getLogger("ftflow.distill")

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
LOCAL_PROVIDERS = ("vllm", "ollama")
ANTHROPIC_PROVIDER = "anthropic"
ANTHROPIC_VERSION = "2023-06-01"
MIXED_CURRENCY = "MIXED"
UNPRICED_CURRENCY = "UNPRICED"
SUPPORTED_CURRENCIES = frozenset({"USD", "CNY"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_COST_Q6 = Decimal("0.000001")
_COST_Q8 = Decimal("0.00000001")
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

# 测试与离线回放用的传输层注入点：测试把它换成 httpx.MockTransport。
HTTP_TRANSPORT: Any = None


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
        judge_base = _validate_endpoint_url(judge_base, "评委 base_url", provider=provider)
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
    base_url = _validate_endpoint_url(base_url, "教师 base_url", provider=provider)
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


def estimate(project_dir: Path, tokens_per_sample: int) -> DistillPlan:
    """离线估算这批数据要花多少钱：不发起任何请求（US-DISTILL-001）。"""
    cfg = load_teacher(project_dir)
    _check_api_key(cfg)
    seeds = _load_seeds(project_dir, cfg)
    samples = _sample_count(cfg, seeds)
    if samples <= 0:
        raise FtwError(
            "没有可估算的种子任务",
            code=EXIT_CONFIG,
            hint="在 distill/tasks/seeds.jsonl 放种子，或配置 distill.tasks.path",
        )
    tokens_in = _estimate_input_tokens(seeds)
    tokens_out = max(1, int(tokens_per_sample))
    plan = _build_plan(cfg, samples, tokens_in, tokens_out)
    _check_budget(plan, cfg.budget)
    return plan


def run_with_progress(project_dir: Path, opts: RunOptions) -> dict[str, Any]:
    """合成一批教师样本（带可选逐条进度回调）。"""
    return _run_impl(project_dir, opts)


def run(
    project_dir: Path,
    *,
    limit: int | None = None,
    concurrency: int | None = None,
    approve: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """合成一批教师样本：缓存续跑、单条失败不中断、结束写报告。"""
    opts = RunOptions(limit=limit, concurrency=concurrency, approve=approve, client=client)
    return _run_impl(project_dir, opts)


def _prepare_run(
    project_dir: Path, opts: RunOptions
) -> tuple[TeacherConfig, FixtureReplayer | None, list[dict[str, Any]], PromptTemplate]:
    cfg = load_teacher(project_dir)
    _check_api_key(cfg)
    fixture = _load_fixture()
    _check_credentials(cfg, fixture)
    _check_judge(cfg)
    seeds = _load_seeds(project_dir, cfg)
    selected = _select_seeds(seeds, opts.limit, cfg)
    if not selected:
        raise FtwError(
            "没有种子任务可合成",
            code=EXIT_CONFIG,
            hint="在 distill/tasks/seeds.jsonl 放种子",
        )
    _check_paid_approval(cfg, fixture, approve=opts.approve)
    _check_budget(_plan_for(cfg, selected), cfg.budget, approve=opts.approve)
    return cfg, fixture, selected, _load_prompt(project_dir)


def _run_impl(project_dir: Path, opts: RunOptions) -> dict[str, Any]:
    cfg, fixture, selected, prompt = _prepare_run(project_dir, opts)
    owned_client = opts.client is None
    http_client = _build_client(cfg) if owned_client else opts.client
    ctx = RunContext(
        project_dir=project_dir,
        cfg=cfg,
        prompt=prompt,
        trace_path=_next_trace_path(project_dir),
        fixture=fixture,
        client=http_client,
        client_injected=not owned_client,
        on_progress=opts.on_progress,
        approved=opts.approve,
    )
    started_at = _now()
    started = time.monotonic()
    try:
        records = _execute(ctx, selected, opts.concurrency or cfg.concurrency)
    finally:
        if owned_client and hasattr(http_client, "close"):
            http_client.close()
    elapsed_ms = int((time.monotonic() - started) * 1000)
    summary = _summarize(ctx, records, elapsed_ms)
    summary["started_at"] = started_at
    _write_report(project_dir, summary)
    cost_text = format_cost_display(
        summary["cost"], summary["currency"], summary["costs_by_currency"]
    )
    logger.info(
        "distill run done: samples=%d done=%d failed=%d cached=%d tokens_in=%d tokens_out=%d "
        "cost=%s elapsed_ms=%d",
        summary["samples"], summary["done"], summary["failed"], summary["cached"],
        summary["tokens_in"], summary["tokens_out"], cost_text, elapsed_ms,
    )
    if ctx.budget_exceeded:
        _raise_runtime_budget(ctx)
    _enforce_failure_rate(records)
    _enforce_quality(records, cfg)
    return summary


def status(project_dir: Path) -> dict[str, Any]:
    """看已完成的合成进度：只读 trace 与缓存，不发网络请求。

    跨多个 trace 文件按样本 id 去重，只留最新一条：重跑会把缓存命中的
    样本再写进新文件，累加会把同一样本数两次。
    """
    latest: dict[str, dict[str, Any]] = {}
    for path in _trace_files(project_dir):
        for row in _read_trace(path):
            key = str(row.get("id") or f"{path.name}:{len(latest)}")
            latest[key] = row
    records = list(latest.values())
    cache_entries = len(list((project_dir / CACHE_DIR).glob("*.json")))
    done = sum(1 for row in records if row.get("status") == "ok")
    failed = sum(1 for row in records if row.get("status") == "failed")
    cached = sum(1 for row in records if row.get("cache_hit"))
    agg = _aggregate_costs(records)
    return {
        "samples": len(records),
        "done": done,
        "failed": failed,
        "cached": cached,
        "cache_entries": cache_entries,
        "spend": agg["total"],
        "currency": agg["currency"],
        "costs_by_currency": agg["costs_by_currency"],
        "teacher_costs_by_currency": agg["teacher_costs_by_currency"],
        "judge_costs_by_currency": agg["judge_costs_by_currency"],
        "judge_tokens_in": agg["judge_tokens_in"],
        "judge_tokens_out": agg["judge_tokens_out"],
        "has_unpriced": agg["has_unpriced"],
        "judge_price_unverified": agg["judge_price_unverified"],
        "unpriced_currencies": agg["unpriced_currencies"],
        "tokens_in": sum(int(row.get("tokens_in") or 0) for row in records),
        "tokens_out": sum(int(row.get("tokens_out") or 0) for row in records),
        "degraded": sum(1 for row in records if row.get("status") == "ok"
                        and row.get("trace_source") == "none"),
        "truncated": sum(1 for row in records if row.get("truncated")),
        "trace_file": _latest_trace_name(project_dir),
        "trace_files": [path.name for path in _trace_files(project_dir)],
    }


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


def traces(project_dir: Path, *, source: str = "", limit: int = 50) -> list[dict[str, Any]]:
    """最新 trace 的行，按 trace_source 过滤（US-UI-003 蒸馏台）。"""
    path = _latest_trace_path(project_dir)
    if path is None or limit <= 0:
        return []
    rows: list[dict[str, Any]] = []
    for row in _read_trace(path):
        kind = str(row.get("trace_source") or "none")
        if source and kind != source:
            continue
        item = {name: row.get(name) for name in TRACE_FIELDS}
        text = str(item.get("input") or "")
        item["input"] = text[:200] + ("…" if len(text) > 200 else "")
        rows.append(item)
    return rows[-limit:]


def _bucket_cost_text(buckets: Any, *, unpriced: bool) -> str:
    if isinstance(buckets, dict) and buckets:
        return format_cost_display(None, None, buckets)
    return "未核价" if unpriced else "0.0000"


def _cost_breakdown_line(data: dict[str, Any], unpriced_list: list[Any]) -> str:
    teacher_unpriced = any(str(item).startswith("teacher:") for item in unpriced_list)
    judge_unpriced = bool(data.get("judge_price_unverified")) or any(
        str(item).startswith("judge:") for item in unpriced_list
    )
    teacher_cost = _bucket_cost_text(
        data.get("teacher_costs_by_currency"), unpriced=teacher_unpriced
    )
    judge_cost = _bucket_cost_text(
        data.get("judge_costs_by_currency"), unpriced=judge_unpriced
    )
    j_in = int(data.get("judge_tokens_in") or 0)
    j_out = int(data.get("judge_tokens_out") or 0)
    return (
        f"- 费用明细：教师 {teacher_cost}；评委 {judge_cost}"
        f"（评委 token 入 {j_in} / 出 {j_out}）"
    )


def render_report(project_dir: Path) -> str:
    """把 reports/distill.json 渲染成一页 markdown。"""
    path = project_dir / REPORT_FILE
    if not path.is_file():
        raise FtwError(
            "还没有蒸馏报告",
            code=EXIT_CONFIG,
            hint="先跑 ftflow distill run",
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    rejected = data.get("rejected") or {}
    cost_text = format_cost_display(
        data.get("cost"), data.get("currency"), data.get("costs_by_currency")
    )
    unpriced_list = data.get("unpriced_currencies") or []
    unpriced_note = f"；未核价：{', '.join(unpriced_list)}" if unpriced_list else ""
    lines = [
        "# 蒸馏报告",
        "",
        f"- 教师：{data.get('provider')} / {data.get('teacher_model')}",
        f"- 样本：{data.get('samples')}（成功 {data.get('done')}、失败 {data.get('failed')}、"
        f"缓存命中 {data.get('cached')}）",
        f"- 花费：{cost_text}{unpriced_note}"
        f"（token 入 {data.get('tokens_in')} / 出 {data.get('tokens_out')}）",
        _cost_breakdown_line(data, unpriced_list),
        f"- 通过率：{data.get('pass_rate')}",
        f"- 降级（无思考链）：{data.get('degraded')}；截断：{data.get('truncated')}；"
        f"重复率：{data.get('duplicate_rate')}",
        f"- params_hash：{data.get('params_hash')}；prompt_version：{data.get('prompt_version')}",
        f"- 单价来源：{data.get('price_source')}"
        f"（核对于 {data.get('price_verified_on') or '未标注'}）",
        "",
        "## 拒绝原因",
    ]
    if rejected:
        lines.extend(f"- {reason}：{count}" for reason, count in sorted(rejected.items()))
    else:
        lines.append("- 无")
    return "\n".join(lines)


def _write_processed_files(out_dir: Path, body: str, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset.jsonl").write_text(body, encoding="utf-8")
    (out_dir / "dataset.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    _write_dataset_info(out_dir)


def package_dataset(
    project_dir: Path, dataset_version: str, *, to_training: bool = False
) -> dict[str, Any]:
    """把通过的 traces 打成可入训的数据集版本（US-DISTILL-006）。"""
    cfg = load_teacher(project_dir)
    trace_path = _latest_trace_path(project_dir)
    if trace_path is None:
        raise FtwError("没有可打包的 trace", code=EXIT_CONFIG, hint="先跑 ftflow distill run")
    paths.assert_no_symlink_chain(trace_path, project_dir)
    kept, excluded = _filter_records(_read_trace(trace_path), cfg)
    version = _normalize_version(dataset_version)
    out_dir = project_dir / PROCESSED_DIR / version
    paths.assert_no_symlink_chain(out_dir, project_dir)
    if out_dir.exists():
        raise FtwError(
            f"数据版本 {version} 已存在",
            code=EXIT_CONFIG,
            hint="换个版本号（版本不可变，不原地覆盖）",
        )
    body = "".join(json.dumps(_to_chat_row(row), ensure_ascii=False) + "\n" for row in kept)
    input_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    source = {"trace_file": str(trace_path.relative_to(project_dir)), "rows": len(kept)}
    _write_processed_files(out_dir, body, _dataset_meta(cfg, version, source, excluded, input_hash))
    _update_report(project_dir, excluded, len(kept), version)
    result = {
        "version": version,
        "path": str((out_dir / "dataset.jsonl").relative_to(project_dir)),
        "rows": len(kept),
        "excluded": excluded,
        "input_hash": input_hash,
    }
    if to_training:
        result["training"] = _write_training_split(project_dir, kept)
    return result


def _backup_validated(validated: Path) -> Path | None:
    """覆盖已有非空分片前备份到 .backup-<timestamp>/，不原地静默销毁旧数据（§2.3 #1）。"""
    has_non_empty = any(
        (validated / name).is_file() and (validated / name).stat().st_size > 0
        for name in VALIDATED_SPLIT_FILES
    )
    if not has_non_empty:
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = validated / f".backup-{stamp}"
    suffix = 1
    while backup_dir.exists():
        backup_dir = validated / f".backup-{stamp}-{suffix}"
        suffix += 1
    backup_dir.mkdir(parents=True, exist_ok=True)
    for name in VALIDATED_TRACKED_FILES:
        src = validated / name
        if src.is_file():
            shutil.copy2(src, backup_dir / name)
    return backup_dir


def _restore_validated(validated: Path, backup_dir: Path | None) -> None:
    """发现重叠时回滚 datasets/validated：有备份恢复旧文件，无备份清理新写入。"""
    for name in VALIDATED_TRACKED_FILES:
        target = validated / name
        if backup_dir is not None and (backup_dir / name).is_file():
            shutil.copy2(backup_dir / name, target)
        else:
            target.unlink(missing_ok=True)


def _split_sharegpt_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    total = len(rows)
    if total >= 3:
        valid_count = max(1, total // 10)
        test_count = max(1, total // 10)
    elif total == 2:
        valid_count, test_count = 1, 0
    else:
        valid_count, test_count = 0, 0
    train_end = total - valid_count - test_count
    return {
        "train": rows[:train_end],
        "valid": rows[train_end : train_end + valid_count],
        "test": rows[train_end + valid_count :],
    }


def _write_training_split(project_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """把蒸馏通过的行写成 LLaMA-Factory 可直读的 datasets/validated（US-DISTILL-006）。"""
    validated = project_dir / TRAINING_DIR
    paths.assert_no_symlink_chain(validated, project_dir)
    for name in VALIDATED_TRACKED_FILES:
        paths.assert_no_symlink_chain(validated / name, project_dir)
    validated.mkdir(parents=True, exist_ok=True)
    backup_dir = _backup_validated(validated)
    splits = _split_sharegpt_rows(rows)
    written: dict[str, int] = {}
    hashes: dict[str, str] = {}
    for name, items in splits.items():
        body = "".join(
            json.dumps(_to_sharegpt_row(row), ensure_ascii=False) + "\n" for row in items
        )
        (validated / f"{name}.jsonl").write_text(body, encoding="utf-8")
        written[name] = len(items)
        hashes[name] = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    _write_training_dataset_info(validated)
    meta = {"source": "distill", "created_at": _now(), "rows": dict(written), "hashes": hashes}
    (validated / "dataset.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    if all(written[name] > 0 for name in ("train", "valid", "test")):
        leakage = audit.audit_overlaps(project_dir, require_splits=False)
        if leakage["overlaps"]:
            _restore_validated(validated, backup_dir)
            raise FtwError(
                f"蒸馏入训分片存在重叠（{len(leakage['overlaps'])} 处），已回滚",
                code=int(leakage.get("exit_code") or 11),
                hint="去重或清洗蒸馏种子后重新打包",
            )
    result: dict[str, Any] = {
        "dir": str(validated.relative_to(project_dir)),
        "splits": written,
        "hashes": hashes,
        "dataset_yaml": str((validated / "dataset.yaml").relative_to(project_dir)),
    }
    if backup_dir is not None:
        result["backup"] = str(backup_dir.relative_to(project_dir))
    return result


def _to_sharegpt_row(record: dict[str, Any]) -> dict[str, Any]:
    """trace → sharegpt：思考链放进 assistant 内容，避免训练器丢字段。"""
    reasoning = str(record.get("reasoning_content") or "").strip()
    answer = str(record.get("content") or "").strip()
    combined = f"<think>{reasoning}</think>\n{answer}" if reasoning else answer
    return {
        "messages": [
            {"role": "user", "content": str(record.get("input") or "")},
            {"role": "assistant", "content": combined},
        ]
    }


def _write_training_dataset_info(validated: Path) -> None:
    """sharegpt 转换器默认找 from/value；声明 tags 才认 role/content。"""
    tags = {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
        "system_tag": "system",
    }
    info = {
        name: {
            "file_name": f"{name}.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": tags,
        }
        for name in ("train", "valid", "test")
    }
    (validated / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# --- 配置读取 -----------------------------------------------------------------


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
    if not provider and judge_base and _is_loopback_url(judge_base):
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
        system=str(data.get("system") or _BUILTIN_SYSTEM),
        template=str(data.get("template") or _BUILTIN_TEMPLATE),
    )


# --- 预算与凭据 ---------------------------------------------------------------


def _teacher_api_key(cfg: TeacherConfig) -> str:
    if cfg.api_key_env:
        return os.environ.get(cfg.api_key_env, "")
    return cfg.secret_key or ""


def _judge_api_key(verify: VerifyConfig) -> str:
    if verify.judge_api_key_env:
        return os.environ.get(verify.judge_api_key_env, "")
    return verify.judge_secret_key or ""


def _scrub_error(ctx: RunContext, text: str) -> str:
    extra: list[str] = []
    for candidate in (_teacher_api_key(ctx.cfg), _judge_api_key(ctx.cfg.verify)):
        if candidate:
            extra.append(candidate)
    try:
        extra.extend(ws_settings.secret_values_for_scrub(workspace_root(ctx.project_dir)))
    except FtwError:
        pass
    return ws_settings.scrub_secrets(text, extra)


def _check_api_key(cfg: TeacherConfig) -> None:
    """只报变量名，绝不打印变量值或密钥本身（AGENTS §2.1 #1）。

    显式声明 api_key_env 时严格查环境变量（不回退工作区机密）；配 fixture 除外。
    """
    if not cfg.api_key_env or _fixture_configured():
        return
    if os.environ.get(cfg.api_key_env):
        return
    raise FtwError(
        f"环境变量 {cfg.api_key_env} 未设置：教师凭据缺失",
        code=EXIT_CONFIG,
        hint=f"export {cfg.api_key_env}=...（密钥只放环境变量，别写进工程文件）",
    )


def _check_credentials(cfg: TeacherConfig, fixture: FixtureReplayer | None) -> None:
    """没有 key 又没有 fixture 就早失败：别让命令空跑（退出码 2）。"""
    if cfg.api_key_env or cfg.secret_key or fixture or cfg.provider in LOCAL_PROVIDERS:
        return
    raise FtwError(
        "没有教师凭据：teacher.yaml 未设 api_key_env，也没有可回放的 fixture",
        code=EXIT_CONFIG,
        hint="设置 api_key_env 指向的环境变量，或用 --fixture 回放录制的教师响应",
    )


def _check_judge(cfg: TeacherConfig) -> None:
    """评委必须与教师不同模型：同模型自评不成立（PRD §12）。"""
    if not cfg.verify.judge_enabled:
        return
    model = cfg.verify.judge_model
    if not model:
        raise FtwError(
            "启用了 judge 但没有指定评委模型",
            code=EXIT_CONFIG,
            hint="在 Spec 的 distill.verify.judge.model 写另一个模型",
        )
    if model == cfg.model:
        raise FtwError(
            f"judge 与 teacher 是同一个模型（{model}）：拒绝启用",
            code=EXIT_CONFIG,
            hint="换一个不同的评委模型；自评没有意义",
        )


def _effective_budget_cap(budget: BudgetConfig) -> tuple[float | None, str | None]:
    if budget.usd is not None:
        return budget.usd, "USD"
    if budget.limit is not None:
        return budget.limit, budget.currency or "USD"
    return None, budget.currency


def format_cost_display(
    cost: float | None,
    currency: str | None,
    costs_by_currency: dict[str, float] | None = None,
) -> str:
    """安全格式化单币种/MIXED/UNPRICED 金额，避免 TypeError 与 `None MIXED`。"""
    buckets = costs_by_currency or {}
    if len(buckets) > 1 or currency == MIXED_CURRENCY:
        if buckets:
            return " + ".join(f"{amount:.4f} {cur}" for cur, amount in sorted(buckets.items()))
        return "多币种（未知明细）"
    if len(buckets) == 1:
        cur, amount = next(iter(buckets.items()))
        return f"{amount:.4f} {cur}"
    if cost is None or currency == UNPRICED_CURRENCY:
        return "未核价"
    return f"{cost:.4f} {currency or ''}".strip()


def _check_paid_approval(
    cfg: TeacherConfig, fixture: FixtureReplayer | None, *, approve: bool
) -> None:
    """付费云端教师未配置预算上限或未核价（token_only）时须显式审批（AGENTS §2.6 R4）。"""
    if fixture is not None or cfg.provider in LOCAL_PROVIDERS or approve:
        return
    if cfg.unpriced:
        raise FtwError(
            f"付费云端教师 {cfg.provider}/{cfg.model} 未配置单价（token_only），"
            "法币成本未知，需要人工审批",
            code=EXIT_APPROVAL,
            hint="配置 pricing 单价，或显式审批（approve=True）后继续",
        )
    cap, _ = _effective_budget_cap(cfg.budget)
    if cap is None and cfg.budget.tokens is None:
        raise FtwError(
            f"付费云端教师 {cfg.provider}/{cfg.model} 未设预算上限"
            "（distill.budget.usd / limit / tokens 均为空），需要人工审批",
            code=EXIT_APPROVAL,
            hint="在 project.yaml 配置 distill.budget.usd / limit / tokens，"
            "或显式审批（approve=True）后继续",
        )


def _to_decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if value is None or value == "" or isinstance(value, bool):
        return Decimal("0")
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return Decimal("0")
    return parsed if parsed.is_finite() else Decimal("0")


def _format_decimal_cost(amount: Decimal) -> str:
    text = format(amount.quantize(_COST_Q8), "f").rstrip("0").rstrip(".")
    return text or "0"


def _budget_exceeded_reason(ctx: RunContext) -> str | None:
    if ctx.budget_exceeded is not None:
        return ctx.budget_exceeded
    if ctx.approved and ctx.cfg.budget.on_exceed == "ask":
        return None
    cap, cap_currency = _effective_budget_cap(ctx.cfg.budget)
    if cap is not None and cap_currency is not None:
        spent = ctx.spent_by_currency.get(cap_currency, Decimal("0"))
        cap_d = _to_decimal(cap)
        if spent > cap_d:
            return (
                f"实际花费 {_format_decimal_cost(spent)} {cap_currency} "
                f"超过预算 {_format_decimal_cost(cap_d)} {cap_currency}"
            )
    if ctx.cfg.budget.tokens is not None and ctx.spent_tokens > ctx.cfg.budget.tokens:
        return f"实际 token {ctx.spent_tokens} 超过预算 {ctx.cfg.budget.tokens}"
    return None


def _check_runtime_budget(ctx: RunContext) -> bool:
    """检查实时预算；超限时置位 abort 并记录原因，返回 True 表示可继续。"""
    with ctx.lock:
        reason = _budget_exceeded_reason(ctx)
        if reason is not None:
            ctx.budget_exceeded = reason
            ctx.abort.set()
            return False
        return True


def _charge_usage(
    ctx: RunContext,
    tokens: int,
    currency: str | None,
    cost: Decimal,
) -> bool:
    """累加真实已计费 token 与分币种法币花费，并立即触发硬预算闸门。"""
    with ctx.lock:
        ctx.spent_tokens += max(0, tokens)
        if isinstance(currency, str) and currency.strip():
            cur = currency.strip().upper()
            ctx.spent_by_currency[cur] = ctx.spent_by_currency.get(cur, Decimal("0")) + cost
        reason = _budget_exceeded_reason(ctx)
        if reason is not None:
            ctx.budget_exceeded = reason
            ctx.abort.set()
            return False
        return True


def _raise_runtime_budget(ctx: RunContext) -> None:
    suggestions = (
        "建议：1) 减样本（调小 distill.tasks.limit）；"
        "2) 换便宜教师（比较 distill plan 的单价）；"
        "3) 降 max_tokens（teacher.yaml 的 params.max_tokens）"
    )
    raise FtwError(
        f"{ctx.budget_exceeded}，已中止后续请求并保留已完成样本。{suggestions}",
        code=EXIT_BUDGET,
        hint="已完成的样本已缓存并写入 trace/report；放宽 distill.budget 后重跑可续跑",
    )


def _check_budget(
    plan: DistillPlan, budget: BudgetConfig, *, approve: bool = False
) -> None:
    """预算闸门：严禁跨币种比较/混算；超预算停（14）或转人工审批（6）。"""
    cap, cap_currency = _effective_budget_cap(budget)
    override_allowed = approve and budget.on_exceed == "ask"
    if cap is not None and cap_currency is not None:
        mismatched = sorted(cur for cur in plan.costs_by_currency if cur != cap_currency)
        if mismatched:
            raise FtwError(
                f"币种不一致：预估包含 {'/'.join(mismatched)}，"
                f"但预算币种为 {cap_currency}（禁止自动折算汇率）",
                code=EXIT_CONFIG,
                hint="改用 distill.budget.limit + currency 对齐预算币种，或调整教师/评委定价币种",
            )
        spent = _to_decimal(plan.costs_by_currency.get(cap_currency, 0.0))
        if spent > _to_decimal(cap) and not override_allowed:
            cost_text = format_cost_display(
                plan.total_cost, plan.currency, plan.costs_by_currency
            )
            _raise_budget(f"预估花费 {cost_text} 超过预算 {cap} {cap_currency}", plan, budget)
    if budget.tokens is not None:
        total_tokens = plan.samples * (
            plan.tokens_in_per_sample
            + plan.tokens_out_per_sample
            + plan.judge_tokens_in_per_sample
            + plan.judge_tokens_out_per_sample
        )
        if total_tokens > budget.tokens and not override_allowed:
            _raise_budget(f"预估 token {total_tokens} 超过预算 {budget.tokens}", plan, budget)


def _raise_budget(message: str, plan: DistillPlan, budget: BudgetConfig) -> None:
    """预算超限：给三条可执行的建议；on_exceed=ask 时改为要审批。"""
    suggestions = (
        "建议：1) 减样本（调小 distill.tasks.limit）；"
        "2) 换便宜教师（比较 distill plan 的单价）；"
        "3) 降 max_tokens（teacher.yaml 的 params.max_tokens）"
    )
    if budget.on_exceed == "ask":
        cost_text = format_cost_display(plan.total_cost, plan.currency, plan.costs_by_currency)
        raise FtwError(
            f"{message}；预算 on_exceed=ask，需要人工审批",
            code=EXIT_APPROVAL,
            hint=f"{suggestions}；确认要花 {cost_text} 再放行",
        )
    raise FtwError(
        f"{message}。{suggestions}",
        code=EXIT_BUDGET,
        hint="放宽 distill.budget 或按建议缩小规模",
    )


def _assumptions(cfg: TeacherConfig, tokens_in: int, tokens_out: int) -> tuple[str, ...]:
    """预估口径写清楚：用户要能判断这个数字靠不靠谱。"""
    items = [
        f"输入 token 按种子平均长度 ÷ {CHARS_PER_TOKEN} 字符每 token，再乘 "
        f"{INPUT_OVERHEAD_FACTOR} 的指令开销系数估算（本次 {tokens_in} token/条）",
        f"输出按 --tokens-per-sample 给定值 {tokens_out} token/条（教师侧 max_tokens）",
        "未计缓存命中、教师折扣与失败重试",
        f"单价来源：{cfg.price_source}（核对于 {cfg.price_verified_on or '未标注'}），可能已过期，"
        "可用 teacher.yaml 的 pricing: 覆盖",
    ]
    if cfg.verify.judge_enabled:
        items.append(
            f"评委来源：{cfg.verify.judge_price_source}"
            f"（核对于 {cfg.verify.judge_price_verified_on or '未标注'}），"
            f"输出按 {JUDGE_OUTPUT_TOKENS_ESTIMATE} token/条估算"
        )
    return tuple(items)


# --- 种子与样本 ----------------------------------------------------------------


def _load_seeds(project_dir: Path, cfg: TeacherConfig) -> list[dict[str, Any]]:
    """读种子任务：每行一个 JSON 对象，坏行直接报错（退出码 2）。"""
    path = project_dir / cfg.tasks_path
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            raise FtwError(
                f"{cfg.tasks_path} 第 {number} 行不是合法 JSON：{exc.msg}",
                code=EXIT_CONFIG,
                hint="种子文件是 JSONL：每行一个 JSON 对象，不支持注释行",
            ) from exc
        if not isinstance(row, dict):
            raise FtwError(
                f"{cfg.tasks_path} 第 {number} 行必须是 JSON 对象",
                code=EXIT_CONFIG,
            )
        rows.append(row)
    return rows


def _seed_input(row: dict[str, Any]) -> str:
    """种子里的问题文本：兼容 input / prompt / question / messages。"""
    for key in ("input", "prompt", "question"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    messages = row.get("messages")
    if isinstance(messages, list):
        parts = [
            str(item.get("content") or "")
            for item in messages
            if isinstance(item, dict) and item.get("role") == "user"
        ]
        text = "\n".join(part for part in parts if part.strip())
        if text.strip():
            return text.strip()
    return ""


def _seed_id(row: dict[str, Any], input_text: str) -> str:
    """样本 id：种子自带就用它，否则按输入哈希，保证同一条稳定。"""
    seed_id = row.get("id")
    if isinstance(seed_id, str) and seed_id.strip():
        return seed_id.strip()
    return "seed-" + hashlib.sha256(input_text.encode("utf-8")).hexdigest()[:12]


def _sample_count(cfg: TeacherConfig, seeds: list[dict[str, Any]]) -> int:
    """样本数：取 limit 与实际种子数的较小值（估算的是真要跑的量）。"""
    if not seeds:
        return max(0, cfg.tasks_limit)
    if cfg.tasks_limit > 0:
        return min(cfg.tasks_limit, len(seeds))
    return len(seeds)


def _select_seeds(
    seeds: list[dict[str, Any]], limit: int | None, cfg: TeacherConfig
) -> list[dict[str, Any]]:
    """选中要合成的种子：limit 覆盖 Spec 的 limit。"""
    usable = [row for row in seeds if _seed_input(row)]
    cap = limit if limit is not None else cfg.tasks_limit
    if cap > 0:
        return usable[:cap]
    return usable


def _estimate_input_tokens(seeds: list[dict[str, Any]]) -> int:
    """按种子平均长度估输入 token。"""
    lengths = [len(_seed_input(row)) for row in seeds]
    usable = [size for size in lengths if size > 0] or [0]
    average = sum(usable) / len(usable)
    return max(1, int(round(average / CHARS_PER_TOKEN * INPUT_OVERHEAD_FACTOR)))


def _estimate_judge_plan(
    cfg: TeacherConfig, samples: int, tokens_in: int, tokens_out: int
) -> tuple[int, int, dict[str, float], list[str]]:
    if not cfg.verify.judge_enabled:
        return 0, 0, {}, []
    sys_len = len(_JUDGE_SYSTEM.replace("{rubric}", cfg.verify.judge_rubric))
    j_in = tokens_in + tokens_out + max(1, int(round(sys_len / CHARS_PER_TOKEN)))
    j_out = JUDGE_OUTPUT_TOKENS_ESTIMATE
    if cfg.verify.judge_price_unverified or cfg.verify.judge_currency is None:
        label = f"judge:{cfg.verify.judge_provider or 'default'}"
        return j_in, j_out, {}, [label]
    raw_cost = (
        Decimal(samples)
        * (
            Decimal(j_in) * _to_decimal(cfg.verify.judge_price_in)
            + Decimal(j_out) * _to_decimal(cfg.verify.judge_price_out)
        )
        / Decimal(TOKENS_PER_MILLION)
    )
    cost = float(raw_cost.quantize(_COST_Q6))
    return j_in, j_out, {cfg.verify.judge_currency: cost}, []


def _plan_currency_summary(
    cfg: TeacherConfig, total_costs: dict[str, float]
) -> tuple[str, float | None, list[str]]:
    warnings: list[str] = []
    if cfg.unpriced:
        warnings.append("教师未配置单价（token_only 模式），法币总价未知，运行前须审批")
    if cfg.verify.judge_enabled and cfg.verify.judge_price_unverified:
        warnings.append("评委未核价（未配置 judge.pricing），评委费用未计入法币总额")
    if len(total_costs) > 1:
        warnings.append("教师与评委币种不同，已分币种统计，不自动折算汇率")
        return MIXED_CURRENCY, None, warnings
    if len(total_costs) == 1:
        cur, amount = next(iter(total_costs.items()))
        return cur, amount, warnings
    if cfg.unpriced or (cfg.verify.judge_enabled and cfg.verify.judge_price_unverified):
        return UNPRICED_CURRENCY, None, warnings
    return cfg.currency or "USD", 0.0, warnings


def _build_plan(
    cfg: TeacherConfig, samples: int, tokens_in: int, tokens_out: int
) -> DistillPlan:
    teacher_cost_d = (
        Decimal(samples)
        * (
            Decimal(tokens_in) * _to_decimal(cfg.price_in)
            + Decimal(tokens_out) * _to_decimal(cfg.price_out)
        )
        / Decimal(TOKENS_PER_MILLION)
    ).quantize(_COST_Q6)
    teacher_cost = float(teacher_cost_d)
    t_costs: dict[str, float] = {}
    unpriced: list[str] = []
    if cfg.unpriced or cfg.currency is None:
        unpriced.append(f"teacher:{cfg.provider}")
    else:
        t_costs[cfg.currency] = teacher_cost
    j_in, j_out, j_costs, j_unpriced = _estimate_judge_plan(cfg, samples, tokens_in, tokens_out)
    unpriced.extend(j_unpriced)
    total_dec: dict[str, Decimal] = {}
    for bucket in (t_costs, j_costs):
        for cur, amount in bucket.items():
            total_dec[cur] = (total_dec.get(cur, Decimal("0")) + _to_decimal(amount)).quantize(
                _COST_Q6
            )
    total_costs = {cur: float(val) for cur, val in total_dec.items()}
    currency, total_cost, warnings = _plan_currency_summary(cfg, total_costs)
    cap, _ = _effective_budget_cap(cfg.budget)
    has_budget = cfg.provider in LOCAL_PROVIDERS or cap is not None or cfg.budget.tokens is not None
    return DistillPlan(
        samples=samples,
        tokens_in_per_sample=tokens_in,
        tokens_out_per_sample=tokens_out,
        price_in=cfg.price_in,
        price_out=cfg.price_out,
        total_cost=total_cost,
        currency=currency,
        assumptions=_assumptions(cfg, tokens_in, tokens_out),
        price_source=cfg.price_source,
        price_verified_on=cfg.price_verified_on,
        costs_by_currency=total_costs,
        teacher_costs_by_currency=t_costs,
        judge_costs_by_currency=j_costs,
        judge_tokens_in_per_sample=j_in,
        judge_tokens_out_per_sample=j_out,
        unpriced=cfg.unpriced,
        judge_price_unverified=cfg.verify.judge_enabled and cfg.verify.judge_price_unverified,
        unpriced_currencies=tuple(sorted(set(unpriced))),
        warnings=tuple(warnings),
        has_budget=has_budget,
    )


def _plan_for(cfg: TeacherConfig, seeds: list[dict[str, Any]]) -> DistillPlan:
    """run 之前按将要跑的样本做一次预估（预算闸门用）。"""
    tokens_in = _estimate_input_tokens(seeds)
    tokens_out = int(cfg.params.get("max_tokens") or DEFAULT_TOKENS_PER_SAMPLE)
    return _build_plan(cfg, len(seeds), tokens_in, tokens_out)


# --- 教师调用 ------------------------------------------------------------------


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in LOOPBACK_HOSTS


def _should_trust_env(provider: str | None, base_url: str) -> bool:
    """仅回环且本地/未指定 provider 时关闭 trust_env，避免代理拦本机流量。"""
    norm_provider = (provider or "").strip().lower()
    if _is_loopback_url(base_url) and (not norm_provider or norm_provider in LOCAL_PROVIDERS):
        return False
    return True


def _check_endpoint_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
    label: str,
    target: str,
    *,
    allow_loopback: bool,
) -> None:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if address.is_loopback:
        if allow_loopback:
            return
        raise FtwError(
            f"{label} 拒绝回环地址（仅 ollama/vllm 允许）：{target}",
            code=EXIT_CONFIG,
            hint="仅本地 provider（ollama/vllm）允许访问回环地址",
        )
    if (
        address.is_link_local
        or address.is_multicast
        or address.is_unspecified
        or address.is_private
        or address.is_reserved
    ):
        raise FtwError(
            f"{label} 拒绝私网/链路本地/组播/未指定/保留地址：{target}",
            code=EXIT_CONFIG,
            hint="请配置公开可访问的 http/https 端点，或使用 ollama/vllm 本地回环端点",
        )


def _validate_endpoint_url(url: str, label: str, *, provider: str | None) -> str:
    """校验教师/评委端点 URL 与 SSRF 边界；仅 ollama/vllm 允许回环地址。"""
    validated = ws_settings.validate_url(url, label)
    if not validated:
        return ""
    host = (urlparse(validated).hostname or "").strip().lower().rstrip(".")
    if not host:
        raise FtwError(f"{label} 缺少主机名", code=EXIT_CONFIG)
    allow_loopback = (provider or "").strip().lower() in LOCAL_PROVIDERS
    if host == "localhost" or host.endswith(".localhost"):
        if allow_loopback:
            return validated
        raise FtwError(
            f"{label} 拒绝回环地址（仅 ollama/vllm 允许）：{host}",
            code=EXIT_CONFIG,
            hint="仅本地 provider（ollama/vllm）允许访问回环地址",
        )
    if host.endswith(".local"):
        raise FtwError(f"{label} 拒绝链路本地/mDNS 地址：{host}", code=EXIT_CONFIG)
    bare_host = host.split("%", 1)[0]
    try:
        address = ipaddress.ip_address(bare_host)
    except ValueError:
        pass
    else:
        _check_endpoint_ip(address, label, host, allow_loopback=allow_loopback)
        return validated
    try:
        infos = socket.getaddrinfo(bare_host, None, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise FtwError(f"{label} 无法解析目标主机：{host}", code=EXIT_CONFIG) from exc
    if not infos:
        raise FtwError(f"{label} 无法解析目标主机：{host}", code=EXIT_CONFIG)
    for info in infos:
        raw_ip = str(info[4][0]).split("%", 1)[0]
        try:
            resolved = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise FtwError(f"{label} DNS 解析结果非法：{raw_ip}", code=EXIT_CONFIG) from exc
        _check_endpoint_ip(resolved, label, host, allow_loopback=allow_loopback)
    return validated


def _build_client(cfg: TeacherConfig) -> Any:
    """建 HTTP 客户端；校验 URL、禁重定向、隔离代理环境。"""
    if cfg.base_url:
        _validate_endpoint_url(cfg.base_url, "教师 base_url", provider=cfg.provider)
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - 环境缺依赖才走
        raise FtwError(
            "缺少 httpx：教师调用需要它",
            code=EXIT_CONFIG,
            hint="运行 uv sync 安装依赖",
        ) from exc
    return httpx.Client(
        timeout=cfg.timeout_s,
        follow_redirects=False,
        trust_env=_should_trust_env(cfg.provider, cfg.base_url),
        transport=HTTP_TRANSPORT,
    )


def _request_headers(
    ctx: RunContext, headers_extra: dict[str, str] | None, *, use_teacher_auth: bool
) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if headers_extra:
        headers.update(headers_extra)
    has_auth = any(key.lower() in {"authorization", "x-api-key"} for key in headers)
    if use_teacher_auth and not has_auth:
        teacher_key = _teacher_api_key(ctx.cfg).strip()
        if teacher_key:
            headers["Authorization"] = f"Bearer {teacher_key}"
    return headers


def _classify_http_response(
    ctx: RunContext, response: Any, attempt: int
) -> tuple[HttpOutcome | None, float | None]:
    """返回 (终态结果, 需重试时的等待秒数)；两者均为 None 表示 2xx 未解析。"""
    status = response.status_code
    if 300 <= status < 400:
        return HttpOutcome(None, f"禁止重定向：HTTP {status}"), None
    if status == 429:
        wait = _retry_after(response)
        if wait > RETRY_AFTER_MAX_S:
            ctx.abort.set()
            raise FtwError(
                f"教师限流：Retry-After {wait:.0f}s 超过 {RETRY_AFTER_MAX_S}s，暂停不空转",
                code=EXIT_TEACHER,
                hint="换个时段再跑；已完成的样本已缓存，不会重复计费",
            )
        if attempt < MAX_RETRIES:
            return None, wait or RETRY_BACKOFF_S[attempt]
        return HttpOutcome(None, "教师持续限流（429），重试耗尽"), None
    if status >= 500:
        if attempt < MAX_RETRIES:
            return None, RETRY_BACKOFF_S[attempt]
        return HttpOutcome(None, f"教师服务错误：HTTP {status}"), None
    if status >= 400:
        safe_tail = _tail(_scrub_error(ctx, response.text))
        return HttpOutcome(None, f"教师请求被拒：HTTP {status} {safe_tail}"), None
    try:
        body = response.json()
    except ValueError:
        return HttpOutcome(None, "教师返回的不是 JSON"), None
    if not isinstance(body, dict):
        return HttpOutcome(None, "教师返回的 JSON 不是对象"), None
    return HttpOutcome(body, None), None


def _abort_error(ctx: RunContext) -> str:
    if ctx.budget_exceeded:
        return f"预算超限已中止：{ctx.budget_exceeded}"
    return "教师限流已暂停，本次不再发请求"


def _post_json(
    ctx: RunContext,
    payload: dict[str, Any],
    url: str | None = None,
    headers_extra: dict[str, str] | None = None,
    *,
    use_teacher_auth: bool = True,
) -> HttpOutcome:
    """POST 教师/评委端点：超时/5xx 退避重试，429 遵守 Retry-After，错误强制脱敏。"""
    import httpx

    target = url or (ctx.cfg.base_url.rstrip("/") + "/chat/completions")
    headers = _request_headers(ctx, headers_extra, use_teacher_auth=use_teacher_auth)
    attempt = 0
    while True:
        if ctx.abort.is_set():
            return HttpOutcome(None, _abort_error(ctx))
        try:
            response = ctx.client.post(target, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            if attempt < MAX_RETRIES:
                _wait_backoff(RETRY_BACKOFF_S[attempt], ctx.abort)
                attempt += 1
                continue
            return HttpOutcome(None, f"请求超时：{_scrub_error(ctx, str(exc))}")
        except httpx.HTTPError as exc:
            if attempt < MAX_RETRIES:
                _wait_backoff(RETRY_BACKOFF_S[attempt], ctx.abort)
                attempt += 1
                continue
            return HttpOutcome(None, f"网络错误：{_scrub_error(ctx, str(exc))}")
        outcome, retry_wait = _classify_http_response(ctx, response, attempt)
        if outcome is not None:
            return outcome
        _wait_backoff(retry_wait or 0.0, ctx.abort)
        attempt += 1


def _retry_after(response: Any) -> float:
    """解析 Retry-After：支持秒数与 HTTP 日期（兼容无时区日期）。"""
    raw = response.headers.get("Retry-After")
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        return max(0.0, (when - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _sleep(seconds: float, abort: threading.Event | None = None) -> None:
    """退避等待；传入 abort 时可被中止事件立即唤醒（保留单参签名兼容测试替换）。"""
    delay = max(0.0, seconds)
    if abort is not None:
        abort.wait(delay)
        return
    time.sleep(delay)


_DEFAULT_SLEEP = _sleep


def _wait_backoff(seconds: float, abort: threading.Event) -> None:
    if _sleep is _DEFAULT_SLEEP:
        _sleep(seconds, abort)
        return
    _sleep(seconds)


def _anthropic_headers(cfg: TeacherConfig) -> dict[str, str]:
    """Anthropic Messages 协议：x-api-key + 固定版本头，不走 Bearer。"""
    headers = {"anthropic-version": ANTHROPIC_VERSION}
    key = _teacher_api_key(cfg)
    if key or cfg.api_key_env:
        headers["x-api-key"] = key
    return headers


def _anthropic_payload(ctx: RunContext, input_text: str) -> dict[str, Any]:
    """把统一的教师请求翻译成 Anthropic Messages 请求体。"""
    params = dict(ctx.cfg.params)
    max_tokens = int(params.pop("max_tokens", 1024) or 1024)
    thinking = params.pop("thinking", None)
    if thinking is None and ctx.cfg.thinking_mode != "answer_only":
        thinking = {"type": "enabled"}
    body: dict[str, Any] = {
        "model": ctx.cfg.model,
        "max_tokens": max_tokens,
        "system": ctx.prompt.system,
        "messages": [
            {"role": "user", "content": ctx.prompt.template.replace("{input}", input_text)}
        ],
    }
    if thinking:
        body["thinking"] = thinking
    body.update(params)
    return body


def _anthropic_response(
    payload: dict[str, Any], cfg: TeacherConfig, input_text: str
) -> TeacherResponse:
    """Anthropic 响应归一化：thinking 块与 text 块分开取，token 用量同源。"""
    texts: list[str] = []
    thoughts: list[str] = []
    blocks = payload.get("content")
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                texts.append(str(block.get("text") or ""))
            elif block.get("type") == "thinking":
                thoughts.append(str(block.get("thinking") or ""))
    content = "\n".join(t for t in texts if t)
    reasoning = "\n".join(t for t in thoughts if t)
    usage = payload.get("usage")
    raw_usage: dict[str, Any] = usage if isinstance(usage, dict) else {}
    tokens_in = int(raw_usage.get("input_tokens") or 0)
    tokens_out = int(raw_usage.get("output_tokens") or 0)
    if tokens_in <= 0:
        tokens_in = int(len(input_text) / CHARS_PER_TOKEN)
    if tokens_out <= 0:
        tokens_out = int(len(content) / CHARS_PER_TOKEN)
    stop_reason = str(payload.get("stop_reason") or "stop")
    return TeacherResponse(
        content=content,
        reasoning_content=reasoning,
        trace_source=_trace_source(reasoning, "", cfg),
        finish_reason=stop_reason,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        truncated=stop_reason == "max_tokens",
        duration_ms=0,
    )


def _response_from_payload(
    payload: dict[str, Any], cfg: TeacherConfig, input_text: str
) -> TeacherResponse:
    """把教师响应归一化：兼容 OpenAI 结构与简化的 fixture 结构。"""
    choices = payload.get("choices")
    message: dict[str, Any] = {}
    finish_reason = "stop"
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        first = choices[0]
        raw_message = first.get("message")
        message = raw_message if isinstance(raw_message, dict) else {}
        finish_reason = str(first.get("finish_reason") or "stop")
    else:
        message = payload
    content = str(message.get("content") or "")
    reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
    summary = str(message.get("reasoning_summary") or message.get("summary") or "")
    raw_usage = payload.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    tokens_in = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    tokens_out = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    if tokens_in <= 0:
        tokens_in = int(len(input_text) / CHARS_PER_TOKEN)
    if tokens_out <= 0:
        tokens_out = int(len(content) / CHARS_PER_TOKEN)
    return TeacherResponse(
        content=content,
        reasoning_content=reasoning,
        trace_source=_trace_source(reasoning, summary, cfg),
        finish_reason=finish_reason,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        truncated=finish_reason == "length",
        duration_ms=0,
    )


def _trace_source(reasoning: str, summary: str, cfg: TeacherConfig) -> str:
    """思考链三态：raw（原始）/ summary（只有摘要）/ none（没有）。"""
    if cfg.thinking_mode == "answer_only":
        return "none"
    if reasoning.strip():
        return "raw"
    if summary.strip():
        return "summary"
    return "none"


def _fetch_teacher(ctx: RunContext, input_text: str) -> TeacherOutcome:
    """调一次教师：先看缓存，再发请求（fixture 模式直接回放）。"""
    correlation_id = uuid.uuid4().hex[:12]
    messages = [
        {"role": "system", "content": ctx.prompt.system},
        {"role": "user", "content": ctx.prompt.template.replace("{input}", input_text)},
    ]
    anthropic = ctx.cfg.provider == ANTHROPIC_PROVIDER
    if anthropic:
        payload = _anthropic_payload(ctx, input_text)
    else:
        payload = {"model": ctx.cfg.model, "messages": messages, **ctx.cfg.params}
    started = time.monotonic()
    if ctx.fixture is not None:
        recorded = ctx.fixture.next_response(ctx.cfg.model)
        if recorded is None:
            return TeacherOutcome(None, "fixture 已用完：没有可回放的教师响应", correlation_id)
        response = (
            _anthropic_response(recorded, ctx.cfg, input_text)
            if anthropic
            else _response_from_payload(recorded, ctx.cfg, input_text)
        )
    else:
        if anthropic:
            outcome = _post_json(
                ctx,
                payload,
                url=ctx.cfg.base_url.rstrip("/") + "/v1/messages",
                headers_extra=_anthropic_headers(ctx.cfg),
            )
        else:
            outcome = _post_json(ctx, payload)
        if outcome.body is None:
            return TeacherOutcome(None, outcome.error or "教师调用失败", correlation_id)
        response = (
            _anthropic_response(outcome.body, ctx.cfg, input_text)
            if anthropic
            else _response_from_payload(outcome.body, ctx.cfg, input_text)
        )
    elapsed_ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "teacher call cid=%s model=%s tokens_in=%d tokens_out=%d elapsed_ms=%d",
        correlation_id, ctx.cfg.model, response.tokens_in, response.tokens_out, elapsed_ms,
    )
    return TeacherOutcome(
        replace(response, duration_ms=elapsed_ms), None, correlation_id
    )


# --- 缓存 ----------------------------------------------------------------------


def _cache_key(input_text: str, cfg: TeacherConfig, prompt: PromptTemplate) -> str:
    """缓存键：输入 + prompt 版本与正文 + 供应商 + 思考模式 + 教师模型 + 采样参数。"""
    params = json.dumps(cfg.params, sort_keys=True, ensure_ascii=False)
    blob = json.dumps(
        {
            "input": input_text,
            "provider": cfg.provider,
            "model": cfg.model,
            "thinking_mode": cfg.thinking_mode,
            "params": params,
            "prompt_version": prompt.version,
            "prompt_system": prompt.system,
            "prompt_template": prompt.template,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _params_hash(cfg: TeacherConfig) -> str:
    """参数指纹：模型 + 采样参数 + prompt 版本，换配置即换指纹。"""
    params = json.dumps(cfg.params, sort_keys=True, ensure_ascii=False)
    blob = f"{cfg.model}\n{params}\n{cfg.prompt_version}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _read_cache(ctx: RunContext, key: str) -> dict[str, Any] | None:
    path = ctx.project_dir / CACHE_DIR / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_cache(ctx: RunContext, key: str, payload: dict[str, Any]) -> None:
    path = ctx.project_dir / CACHE_DIR / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    with ctx.lock:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{key[:8]}.", suffix=".tmp", dir=path.parent)
        tmp_path = Path(tmp_name)
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            tmp_path.unlink(missing_ok=True)
            raise
        try:
            with handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


# --- 执行 ----------------------------------------------------------------------


def _record_progress(
    state: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any]:
    state["completed"] += 1
    if record.get("status") == "ok":
        state["done"] += 1
    else:
        state["failed"] += 1
    if record.get("cache_hit"):
        state["cached"] += 1
    state["tokens_in"] += int(record.get("tokens_in") or 0)
    state["tokens_out"] += int(record.get("tokens_out") or 0)
    _add_decimal_bucket(state["costs_by_currency"], record.get("currency"), record.get("cost"))
    judge = record.get("judge")
    if isinstance(judge, dict):
        _add_decimal_bucket(state["costs_by_currency"], judge.get("currency"), judge.get("cost"))
    costs_out = {
        cur: float(val.quantize(_COST_Q8))
        for cur, val in state["costs_by_currency"].items()
    }
    return {
        "done": state["done"],
        "failed": state["failed"],
        "cached": state["cached"],
        "completed": state["completed"],
        "total": state["total"],
        "tokens_in": state["tokens_in"],
        "tokens_out": state["tokens_out"],
        "costs_by_currency": costs_out,
        "last_id": record.get("id"),
        "last_status": record.get("status"),
    }


def _notify_progress(ctx: RunContext, snapshot: dict[str, Any]) -> bool:
    """安全发送进度事件；返回 True 表示回调出错、后续应停用。"""
    if ctx.on_progress is None:
        return True
    try:
        ctx.on_progress(snapshot)
    except Exception as exc:  # noqa: BLE001 - 观测回调异常不得中断已派发的付费蒸馏
        safe = _scrub_error(ctx, f"{type(exc).__name__}: {exc}")
        logger.warning("distill progress callback failed, disabling further emission: %s", safe)
        return True
    return False


def _execute(ctx: RunContext, seeds: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    """并发跑样本：按完成顺序追加写 trace，退出前等待在途线程安全收敛。"""
    records: list[dict[str, Any]] = []
    state: dict[str, Any] = {
        "done": 0,
        "failed": 0,
        "cached": 0,
        "completed": 0,
        "total": len(seeds),
        "tokens_in": 0,
        "tokens_out": 0,
        "costs_by_currency": {},
    }
    progress_disabled = ctx.on_progress is None
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        futures = [pool.submit(_process_seed, ctx, seed) for seed in seeds]
        for future in as_completed(futures):
            try:
                record = future.result()
            except CancelledError:
                continue
            with ctx.lock:
                _append_trace(ctx.trace_path, record)
                snapshot = _record_progress(state, record)
            records.append(record)
            if ctx.abort.is_set():
                for pending in futures:
                    pending.cancel()
            if not progress_disabled:
                progress_disabled = _notify_progress(ctx, snapshot)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return records


def _process_seed(ctx: RunContext, seed: dict[str, Any]) -> dict[str, Any]:
    """处理一条种子：命中缓存就不调教师，否则先过预算闸门再调教师并落缓存。"""
    input_text = _seed_input(seed)
    if not input_text:
        return _failed_record(ctx, seed, "种子没有可用的输入字段")
    key = _cache_key(input_text, ctx.cfg, ctx.prompt)
    cached = _read_cache(ctx, key)
    if cached is not None:
        return _record_from_cache(ctx, seed, cached, input_text, key)
    if not _check_runtime_budget(ctx) or ctx.abort.is_set():
        return _failed_record(ctx, seed, _abort_error(ctx))
    outcome = _fetch_teacher(ctx, input_text)
    if outcome.response is None:
        return _failed_record(ctx, seed, outcome.error or "教师调用失败")
    record = _base_record(ctx, seed, input_text, outcome)
    teacher_cost_d = _cost_decimal(ctx.cfg, outcome.response.tokens_in, outcome.response.tokens_out)
    _charge_usage(
        ctx,
        outcome.response.tokens_in + outcome.response.tokens_out,
        record["currency"],
        teacher_cost_d,
    )
    _write_cache(ctx, key, _cache_payload(ctx, key, input_text, record, with_eval=False))
    if _apply_verification(ctx, record, seed):
        _write_cache(ctx, key, _cache_payload(ctx, key, input_text, record, with_eval=True))
    return record


def _cache_payload(
    ctx: RunContext, key: str, input_text: str, record: dict[str, Any], with_eval: bool
) -> dict[str, Any]:
    """缓存内容：教师响应 + 判定结果（续跑时不必重复付费调用评委）。

    with_eval=False 用于「刚拿到响应、还没判定」的中间态：此时不写 eval，
    免得中断后拿一个空判定当结论。
    """
    return {
        "key": key,
        "created_at": _now(),
        "input_hash": hashlib.sha256(input_text.encode("utf-8")).hexdigest()[:16],
        "teacher_model": ctx.cfg.model,
        "params_hash": _params_hash(ctx.cfg),
        "prompt_version": ctx.prompt.version,
        "response": {
            "content": record["content"],
            "reasoning_content": record["reasoning_content"],
            "trace_source": record["trace_source"],
            "finish_reason": "length" if record["truncated"] else "stop",
            "tokens_in": record["tokens_in"],
            "tokens_out": record["tokens_out"],
        },
        "cost": record["cost"],
        "eval": (
            {
                "fingerprint": _eval_fingerprint(ctx.cfg),
                "verdict": record["verdict"],
                "evidence": record.get("evidence", ""),
                "judge": record.get("judge"),
            }
            if with_eval
            else None
        ),
    }


def _eval_fingerprint(cfg: TeacherConfig) -> str:
    """判定配置的指纹：改了评委、端点或阈值就重新判定，别用旧结论。"""
    blob = json.dumps(
        {
            "executable": cfg.verify.executable_enabled,
            "timeout": cfg.verify.executable_timeout_s,
            "judge": cfg.verify.judge_enabled,
            "judge_provider": cfg.verify.judge_provider,
            "judge_base_url": ws_settings.normalize_base_url(cfg.verify.judge_base_url or ""),
            "judge_model": cfg.verify.judge_model,
            "rubric": cfg.verify.judge_rubric,
            "threshold": cfg.verify.judge_threshold,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _base_record(
    ctx: RunContext, seed: dict[str, Any], input_text: str, outcome: TeacherOutcome
) -> dict[str, Any]:
    """一条 trace 的骨架：PRD G6 要求的字段一个不少。"""
    response = outcome.response
    assert response is not None  # 调用方只在有响应时构造记录
    currency = None if ctx.cfg.unpriced else ctx.cfg.currency
    return {
        "id": _seed_id(seed, input_text),
        "input": input_text,
        "reasoning_content": response.reasoning_content,
        "content": response.content,
        "tokens_in": response.tokens_in,
        "tokens_out": response.tokens_out,
        "cost": _cost(ctx.cfg, response.tokens_in, response.tokens_out),
        "currency": currency,
        "unpriced": ctx.cfg.unpriced,
        "provider": ctx.cfg.provider,
        "teacher_model": ctx.cfg.model,
        "params_hash": _params_hash(ctx.cfg),
        "prompt_version": ctx.prompt.version,
        "trace_source": response.trace_source,
        "duration_ms": response.duration_ms,
        "cache_hit": False,
        "truncated": response.truncated,
        "verdict": "skip",
        "status": "ok",
        "error": None,
        "evidence": "",
        "judge": None,
        "correlation_id": outcome.correlation_id,
        "timestamp": _now(),
    }


def _restore_cached_eval(
    ctx: RunContext,
    seed: dict[str, Any],
    cached: dict[str, Any],
    record: dict[str, Any],
    cache_key: str,
) -> None:
    raw_evaluation = cached.get("eval")
    evaluation: dict[str, Any] = raw_evaluation if isinstance(raw_evaluation, dict) else {}
    if evaluation.get("fingerprint") == _eval_fingerprint(ctx.cfg):
        record["verdict"] = str(evaluation.get("verdict") or "skip")
        record["evidence"] = str(evaluation.get("evidence") or "")
        orig_judge = evaluation.get("judge")
        if isinstance(orig_judge, dict):
            judge_copy = dict(orig_judge)
            judge_copy["historical_cost"] = orig_judge.get("cost")
            judge_copy["cost"] = 0.0
            judge_copy["cache_hit"] = True
            record["judge"] = judge_copy
        else:
            record["judge"] = orig_judge
        return
    if not _apply_verification(ctx, record, seed):
        return
    payload = _cache_payload(ctx, cache_key, str(record["input"]), record, True)
    if "cost" in cached:
        payload["cost"] = cached["cost"]
    if cached.get("created_at"):
        payload["created_at"] = cached["created_at"]
    _write_cache(ctx, cache_key, payload)


def _record_from_cache(
    ctx: RunContext,
    seed: dict[str, Any],
    cached: dict[str, Any],
    input_text: str,
    cache_key: str,
) -> dict[str, Any]:
    """缓存命中：不再调教师、不再计费；评委缓存归零增量防双计，指纹变更回写缓存。"""
    raw_response = cached.get("response")
    response: dict[str, Any] = raw_response if isinstance(raw_response, dict) else {}
    currency = None if ctx.cfg.unpriced else ctx.cfg.currency
    record: dict[str, Any] = {
        "id": _seed_id(seed, input_text),
        "input": input_text,
        "reasoning_content": str(response.get("reasoning_content") or ""),
        "content": str(response.get("content") or ""),
        "tokens_in": int(response.get("tokens_in") or 0),
        "tokens_out": int(response.get("tokens_out") or 0),
        "cost": 0.0,
        "currency": currency,
        "unpriced": ctx.cfg.unpriced,
        "provider": ctx.cfg.provider,
        "teacher_model": ctx.cfg.model,
        "params_hash": _params_hash(ctx.cfg),
        "prompt_version": ctx.prompt.version,
        "trace_source": str(response.get("trace_source") or "none"),
        "duration_ms": 0,
        "cache_hit": True,
        "truncated": response.get("finish_reason") == "length",
        "verdict": "skip",
        "status": "ok",
        "error": None,
        "correlation_id": uuid.uuid4().hex[:12],
        "timestamp": _now(),
    }
    _restore_cached_eval(ctx, seed, cached, record, cache_key)
    return record


def _failed_record(ctx: RunContext, seed: dict[str, Any], error: str) -> dict[str, Any]:
    """失败记录：标 failed 并带原因，整批继续往下跑。"""
    return {
        "id": _seed_id(seed, _seed_input(seed)),
        "input": _seed_input(seed),
        "reasoning_content": "",
        "content": "",
        "tokens_in": 0,
        "tokens_out": 0,
        "cost": 0.0,
        "currency": None if ctx.cfg.unpriced else ctx.cfg.currency,
        "unpriced": ctx.cfg.unpriced,
        "provider": ctx.cfg.provider,
        "teacher_model": ctx.cfg.model,
        "params_hash": _params_hash(ctx.cfg),
        "prompt_version": ctx.prompt.version,
        "trace_source": "none",
        "duration_ms": 0,
        "cache_hit": False,
        "truncated": False,
        "verdict": "skip",
        "status": "failed",
        "error": error,
        "evidence": "",
        "judge": None,
        "correlation_id": uuid.uuid4().hex[:12],
        "timestamp": _now(),
    }


def _cost_decimal(cfg: TeacherConfig, tokens_in: int, tokens_out: int) -> Decimal:
    raw = (
        Decimal(tokens_in) * _to_decimal(cfg.price_in)
        + Decimal(tokens_out) * _to_decimal(cfg.price_out)
    ) / Decimal(TOKENS_PER_MILLION)
    return raw.quantize(_COST_Q8)


def _cost(cfg: TeacherConfig, tokens_in: int, tokens_out: int) -> float:
    """按单价表算钱；本地教师单价为 0。"""
    return float(_cost_decimal(cfg, tokens_in, tokens_out))


# --- 质量闸门 ------------------------------------------------------------------


def _apply_verification(ctx: RunContext, record: dict[str, Any], seed: dict[str, Any]) -> bool:
    """跑质量闸门：可执行校验 + 独立评委；若因预算/限流中止跳过评委则返回 False。"""
    verdict = "skip"
    evidence = ""
    judge: dict[str, Any] | None = None
    if ctx.cfg.verify.executable_enabled:
        verdict, evidence = _run_executable(ctx, seed, record)
    if ctx.cfg.verify.judge_enabled:
        if not _check_runtime_budget(ctx) or ctx.abort.is_set():
            record["verdict"] = verdict
            record["evidence"] = evidence
            record["judge"] = None
            return False
        judge = _judge_trace(ctx, record)
        j_in = int(judge.get("tokens_in") or 0)
        j_out = int(judge.get("tokens_out") or 0)
        _charge_usage(
            ctx,
            j_in + j_out,
            judge.get("currency"),
            _judge_cost_decimal(ctx.cfg.verify, j_in, j_out),
        )
        score = float(judge.get("score") or 0.0)
        judged = "pass" if score >= ctx.cfg.verify.judge_threshold else "fail"
        if verdict != "fail":
            verdict = judged
    record["verdict"] = verdict
    record["evidence"] = evidence
    record["judge"] = judge
    return True


def _run_executable(
    ctx: RunContext, seed: dict[str, Any], record: dict[str, Any]
) -> tuple[str, str]:
    """跑种子自带的校验命令：argv 列表执行，不走 shell。"""
    block = seed.get("verify")
    if not isinstance(block, dict):
        return ("skip", "")
    argv = _verify_argv(block.get("command"))
    if not argv:
        return ("skip", "")
    cwd = _verify_cwd(ctx, block.get("cwd"))
    if cwd is None:
        return ("skip", "校验命令的 cwd 越界，跳过")
    env = {
        key: os.environ[key]
        for key in EXECUTABLE_ENV_WHITELIST
        if key in os.environ
    }
    env["FTFLOW_DISTILL_OUTPUT"] = str(record.get("content") or "")
    env["FTFLOW_DISTILL_INPUT"] = str(record.get("input") or "")
    try:
        proc = subprocess.run(  # noqa: S603 - argv 列表执行，不经过 shell
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=ctx.cfg.verify.executable_timeout_s,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ("fail", f"校验命令超时（{ctx.cfg.verify.executable_timeout_s}s）：{argv[0]}")
    except OSError as exc:
        return ("fail", f"校验命令无法启动：{_scrub_error(ctx, str(exc))}")
    evidence = _scrub_error(ctx, (proc.stdout + proc.stderr).strip())[-EVIDENCE_TAIL_CHARS:]
    return ("pass" if proc.returncode == 0 else "fail", evidence)


def _verify_argv(command: Any) -> list[str]:
    """校验命令：字符串按 shell 词法切分（不执行），列表原样用。"""
    if isinstance(command, str) and command.strip():
        return shlex.split(command)
    if isinstance(command, list) and command:
        return [str(item) for item in command]
    return []


def _verify_cwd(ctx: RunContext, raw: Any) -> Path | None:
    """校验命令的工作目录必须在工程内，越界就拒绝。"""
    if not isinstance(raw, str) or not raw.strip():
        return ctx.project_dir
    candidate = (ctx.project_dir / raw).resolve()
    if not candidate.is_relative_to(ctx.project_dir.resolve()):
        return None
    return candidate


def _judge_http_client(
    ctx: RunContext, judge_provider: str | None, judge_base_url: str
) -> tuple[Any, bool]:
    """校验评委端点 SSRF；trust_env 与教师不同且非注入 client 时建独立 Client。"""
    effective_provider = judge_provider or (
        ctx.cfg.provider if judge_base_url == ctx.cfg.base_url else None
    )
    if judge_base_url:
        _validate_endpoint_url(judge_base_url, "评委 base_url", provider=effective_provider)
    teacher_trust = _should_trust_env(ctx.cfg.provider, ctx.cfg.base_url)
    judge_trust = _should_trust_env(effective_provider, judge_base_url)
    if ctx.client_injected or teacher_trust == judge_trust:
        return ctx.client, False
    import httpx

    return (
        httpx.Client(
            timeout=ctx.cfg.timeout_s,
            follow_redirects=False,
            trust_env=judge_trust,
            transport=HTTP_TRANSPORT,
        ),
        True,
    )


def _judge_cost_decimal(verify: VerifyConfig, tokens_in: int, tokens_out: int) -> Decimal:
    if verify.judge_price_unverified or verify.judge_currency is None:
        return Decimal("0")
    raw = (
        Decimal(tokens_in) * _to_decimal(verify.judge_price_in)
        + Decimal(tokens_out) * _to_decimal(verify.judge_price_out)
    ) / Decimal(TOKENS_PER_MILLION)
    return raw.quantize(_COST_Q8)


def _judge_cost(verify: VerifyConfig, tokens_in: int, tokens_out: int) -> float:
    return float(_judge_cost_decimal(verify, tokens_in, tokens_out))


def _judge_result(
    ctx: RunContext,
    base_result: dict[str, Any],
    tokens_in: int,
    tokens_out: int,
) -> dict[str, Any]:
    verify = ctx.cfg.verify
    provider = verify.judge_provider or (
        None if verify.judge_base_url or ctx.cfg.unpriced else ctx.cfg.provider
    )
    return {
        **base_result,
        "provider": provider,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost": _judge_cost(verify, tokens_in, tokens_out),
        "currency": verify.judge_currency,
        "price_unverified": verify.judge_price_unverified,
    }


def _build_judge_cfg(ctx: RunContext, provider: str, base_url: str) -> TeacherConfig:
    verify = ctx.cfg.verify
    return replace(
        ctx.cfg,
        provider=provider,
        model=verify.judge_model or "",
        base_url=base_url,
        params={},
        thinking_mode="answer_only",
        currency=verify.judge_currency,
        price_in=verify.judge_price_in,
        price_out=verify.judge_price_out,
        unpriced=verify.judge_price_unverified,
        api_key_env=verify.judge_api_key_env,
        secret_key=verify.judge_secret_key,
    )


def _judge_anthropic(
    ctx: RunContext, system_prompt: str, user_prompt: str
) -> dict[str, Any]:
    verify = ctx.cfg.verify
    base = verify.judge_base_url or ""
    if not base:
        return _judge_result(
            ctx, {"score": 0.0, "reason": "评委调用失败：未配置 Anthropic 评委 base_url"}, 0, 0
        )
    base = _validate_endpoint_url(base, "评委 base_url", provider=ANTHROPIC_PROVIDER)
    judge_cfg = _build_judge_cfg(ctx, ANTHROPIC_PROVIDER, base)
    judge_ctx = replace(
        ctx,
        cfg=judge_cfg,
        prompt=PromptTemplate(version=ctx.prompt.version, system=system_prompt, template="{input}"),
    )
    payload = _anthropic_payload(judge_ctx, user_prompt)
    headers = {"anthropic-version": ANTHROPIC_VERSION}
    judge_key = _judge_api_key(verify).strip()
    if judge_key:
        headers["x-api-key"] = judge_key
    client, owned = _judge_http_client(ctx, ANTHROPIC_PROVIDER, base)
    try:
        outcome = _post_json(
            replace(ctx, client=client),
            payload,
            f"{base.rstrip('/')}/v1/messages",
            headers_extra=headers,
            use_teacher_auth=False,
        )
    finally:
        if owned and hasattr(client, "close"):
            client.close()
    if outcome.body is None:
        return _judge_result(ctx, {"score": 0.0, "reason": f"评委调用失败：{outcome.error}"}, 0, 0)
    parsed = _anthropic_response(outcome.body, judge_cfg, user_prompt)
    verdict = _parse_judge(parsed.content, scrub_fn=lambda text: _scrub_error(ctx, text))
    return _judge_result(ctx, verdict, parsed.tokens_in, parsed.tokens_out)


def _judge_trace(ctx: RunContext, record: dict[str, Any]) -> dict[str, Any]:
    """独立评委打分：隔离教师鉴权与 client，支持 OpenAI 与 Anthropic 协议并记账。"""
    verify = ctx.cfg.verify
    system_prompt = _JUDGE_SYSTEM.replace("{rubric}", verify.judge_rubric)
    user_prompt = (
        f"问题：\n{record.get('input') or ''}\n\n"
        f"候选答案：\n{record.get('content') or ''}"
    )
    if (verify.judge_provider or "").strip().lower() == ANTHROPIC_PROVIDER:
        return _judge_anthropic(ctx, system_prompt, user_prompt)
    effective_base = verify.judge_base_url or ctx.cfg.base_url
    if verify.judge_base_url:
        effective_base = _validate_endpoint_url(
            verify.judge_base_url, "评委 base_url", provider=verify.judge_provider
        )
    payload = {
        "model": verify.judge_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    judge_key = _judge_api_key(verify).strip()
    headers_extra = {"Authorization": f"Bearer {judge_key}"} if judge_key else None
    url = f"{effective_base.rstrip('/')}/chat/completions" if effective_base else None
    client, owned = _judge_http_client(ctx, verify.judge_provider, effective_base)
    try:
        outcome = _post_json(
            replace(ctx, client=client),
            payload,
            url,
            headers_extra=headers_extra,
            use_teacher_auth=False,
        )
    finally:
        if owned and hasattr(client, "close"):
            client.close()
    if outcome.body is None:
        return _judge_result(ctx, {"score": 0.0, "reason": f"评委调用失败：{outcome.error}"}, 0, 0)
    judge_cfg = _build_judge_cfg(ctx, verify.judge_provider or ctx.cfg.provider, effective_base)
    parsed = _response_from_payload(outcome.body, judge_cfg, user_prompt)
    verdict = _parse_judge(parsed.content, scrub_fn=lambda text: _scrub_error(ctx, text))
    return _judge_result(ctx, verdict, parsed.tokens_in, parsed.tokens_out)


def _parse_judge(
    content: str, *, scrub_fn: Callable[[str], str] | None = None
) -> dict[str, Any]:
    """评委输出是 JSON；解析失败或分数非有限/越界 [0, 1] 时 fail-closed 记 0 分并脱敏。"""
    cleaner = scrub_fn or ws_settings.scrub_secrets
    text = content.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            raw_score = data.get("score", 0.0)
            if isinstance(raw_score, bool):
                return {"score": 0.0, "reason": cleaner(f"评委分数非法：{raw_score!r}")}
            try:
                score = float(raw_score)
            except (TypeError, ValueError, OverflowError):
                return {"score": 0.0, "reason": cleaner(f"评委分数无法解析：{raw_score!r}")}
            if not math.isfinite(score) or not (0.0 <= score <= 1.0):
                return {
                    "score": 0.0,
                    "reason": cleaner(f"评委分数超出合法范围 [0, 1]：{raw_score!r}"),
                }
            reason = str(data.get("reason") or "")
            return {"score": score, "reason": cleaner(reason)}
    return {"score": 0.0, "reason": f"评委输出无法解析：{_tail(cleaner(content))}"}


# --- 报告与打包 ----------------------------------------------------------------


def _is_reasoning_teacher(cfg: TeacherConfig) -> bool:
    """识别推理型教师模型或显式开启 thinking 的配置。"""
    if REASONING_MODEL_RE.search(cfg.model.lower()):
        return True
    thinking = cfg.params.get("thinking")
    return isinstance(thinking, dict) and thinking.get("type") == "enabled"


def _effective_include_reasoning(cfg: TeacherConfig) -> tuple[bool, str]:
    """返回 (是否要求思考链, 来源模式 'explicit'|'auto')（ADR-0029 A4）。"""
    if "include_reasoning" in cfg.output:
        return bool(cfg.output["include_reasoning"]), "explicit"
    if cfg.thinking_mode == "answer_only":
        return False, "auto"
    return _is_reasoning_teacher(cfg), "auto"


def _add_decimal_bucket(target: dict[str, Decimal], currency: Any, amount: Any) -> None:
    cur = currency.strip().upper() if isinstance(currency, str) else ""
    if not cur:
        return
    target[cur] = target.get(cur, Decimal("0")) + _to_decimal(amount)


def _add_cost_bucket(target: dict[str, float], currency: Any, amount: Any) -> None:
    cur = currency.strip().upper() if isinstance(currency, str) else ""
    if not cur:
        return
    total = _to_decimal(target.get(cur, 0.0)) + _to_decimal(amount)
    target[cur] = float(total.quantize(_COST_Q8))


def _accumulate_record_costs(
    row: dict[str, Any],
    teacher_costs: dict[str, Decimal],
    judge_costs: dict[str, Decimal],
    total_costs: dict[str, Decimal],
    unpriced: set[str],
) -> tuple[int, int, bool, bool]:
    has_unpriced = False
    judge_unverified = False
    row_cur = row.get("currency")
    if isinstance(row_cur, str) and row_cur.strip():
        _add_decimal_bucket(teacher_costs, row_cur, row.get("cost"))
        _add_decimal_bucket(total_costs, row_cur, row.get("cost"))
    elif row.get("unpriced") is True or (
        "currency" in row and row_cur is None and row.get("status") == "ok"
    ):
        has_unpriced = True
        unpriced.add(f"teacher:{row.get('provider') or row.get('teacher_model') or 'unknown'}")
    judge = row.get("judge")
    j_in, j_out = 0, 0
    if isinstance(judge, dict):
        j_in = int(judge.get("tokens_in") or 0)
        j_out = int(judge.get("tokens_out") or 0)
        if judge.get("price_unverified"):
            judge_unverified = True
            has_unpriced = True
            unpriced.add(f"judge:{judge.get('provider') or 'default'}")
        j_cur = judge.get("currency")
        if isinstance(j_cur, str) and j_cur.strip():
            _add_decimal_bucket(judge_costs, j_cur, judge.get("cost"))
            _add_decimal_bucket(total_costs, j_cur, judge.get("cost"))
    return j_in, j_out, has_unpriced, judge_unverified


def _aggregate_costs(
    records: list[dict[str, Any]], *, cfg: TeacherConfig | None = None
) -> dict[str, Any]:
    """按币种用 Decimal 分桶汇总教师与评委真实开销；currency=None 不造假桶。"""
    teacher_dec: dict[str, Decimal] = {}
    judge_dec: dict[str, Decimal] = {}
    total_dec: dict[str, Decimal] = {}
    unpriced: set[str] = set()
    j_in_total = j_out_total = 0
    has_unpriced = bool(cfg and cfg.unpriced)
    judge_unverified = bool(cfg and cfg.verify.judge_enabled and cfg.verify.judge_price_unverified)
    if cfg and cfg.unpriced:
        unpriced.add(f"teacher:{cfg.provider}")
    if judge_unverified and cfg is not None:
        has_unpriced = True
        unpriced.add(f"judge:{cfg.verify.judge_provider or 'default'}")
    for row in records:
        ji, jo, hu, ju = _accumulate_record_costs(
            row, teacher_dec, judge_dec, total_dec, unpriced
        )
        j_in_total += ji
        j_out_total += jo
        has_unpriced = has_unpriced or hu
        judge_unverified = judge_unverified or ju
    teacher_costs = {cur: float(val.quantize(_COST_Q8)) for cur, val in teacher_dec.items()}
    judge_costs = {cur: float(val.quantize(_COST_Q8)) for cur, val in judge_dec.items()}
    total_costs = {cur: float(val.quantize(_COST_Q8)) for cur, val in total_dec.items()}
    if len(total_costs) > 1:
        total, currency = None, MIXED_CURRENCY
    elif len(total_costs) == 1:
        currency, total = next(iter(total_costs.items()))
    elif has_unpriced:
        total, currency = None, UNPRICED_CURRENCY
    else:
        total, currency = 0.0, (cfg.currency if cfg and cfg.currency else "USD")
    return {
        "total": total,
        "currency": currency,
        "costs_by_currency": total_costs,
        "teacher_costs_by_currency": teacher_costs,
        "judge_costs_by_currency": judge_costs,
        "judge_tokens_in": j_in_total,
        "judge_tokens_out": j_out_total,
        "has_unpriced": has_unpriced,
        "judge_price_unverified": judge_unverified,
        "unpriced_currencies": sorted(unpriced),
    }


def _rejection_reason(record: dict[str, Any], *, require_reasoning: bool = True) -> str:
    """一条记录为什么被拒：分组统计用。"""
    if record.get("status") != "ok":
        return "teacher_failed"
    if record.get("truncated"):
        return "truncated"
    if require_reasoning and record.get("trace_source") == "none":
        return "no_reasoning"
    if record.get("verdict") == "fail":
        return "judge_low_score" if record.get("judge") else "verify_failed"
    return ""


def _cost_fields(agg: dict[str, Any]) -> dict[str, Any]:
    return {
        "currency": agg["currency"],
        "costs_by_currency": agg["costs_by_currency"],
        "teacher_costs_by_currency": agg["teacher_costs_by_currency"],
        "judge_costs_by_currency": agg["judge_costs_by_currency"],
        "judge_tokens_in": agg["judge_tokens_in"],
        "judge_tokens_out": agg["judge_tokens_out"],
        "has_unpriced": agg["has_unpriced"],
        "judge_price_unverified": agg["judge_price_unverified"],
        "unpriced_currencies": agg["unpriced_currencies"],
    }


def _summarize(ctx: RunContext, records: list[dict[str, Any]], elapsed_ms: int) -> dict[str, Any]:
    """汇总一轮：分币种花费、Judge 用量、token、命中、降级与拒绝原因。"""
    require_reasoning, _ = _effective_include_reasoning(ctx.cfg)
    rejected: dict[str, int] = {}
    for record in records:
        reason = _rejection_reason(record, require_reasoning=require_reasoning)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
    decided = [row for row in records if row.get("verdict") in ("pass", "fail")]
    passed = sum(1 for row in decided if row.get("verdict") == "pass")
    cached = sum(1 for row in records if row.get("cache_hit"))
    ok_records = [row for row in records if row.get("status") == "ok"]
    duplicate_rate, duplicates = _duplicate_rate(
        [str(row.get("input") or "") for row in ok_records]
    )
    agg = _aggregate_costs(records, cfg=ctx.cfg)
    return {
        "provider": ctx.cfg.provider,
        "teacher_model": ctx.cfg.model,
        "params_hash": _params_hash(ctx.cfg),
        "prompt_version": ctx.prompt.version,
        "trace_file": str(ctx.trace_path.relative_to(ctx.project_dir)),
        "samples": len(records),
        "done": len(ok_records),
        "failed": sum(1 for row in records if row.get("status") == "failed"),
        "cached": cached,
        "cache_hit_rate": round(cached / len(records), 4) if records else 0.0,
        "degraded": sum(1 for row in ok_records if row.get("trace_source") == "none"),
        "truncated": sum(1 for row in records if row.get("truncated")),
        "duplicate_rate": round(duplicate_rate, 4),
        "duplicates": duplicates,
        "cost": agg["total"],
        **_cost_fields(agg),
        "tokens_in": sum(int(row.get("tokens_in") or 0) for row in records),
        "tokens_out": sum(int(row.get("tokens_out") or 0) for row in records),
        "pass_rate": round(passed / len(decided), 4) if decided else 1.0,
        "decided": len(decided),
        "rejected": rejected,
        "price_source": ctx.cfg.price_source,
        "price_verified_on": ctx.cfg.price_verified_on,
        "elapsed_ms": elapsed_ms,
        "finished_at": _now(),
    }


def _enforce_failure_rate(records: list[dict[str, Any]]) -> None:
    """失败率超过 10% 就中止：不让半残数据流进数据集（PRD §12）。"""
    total = len(records)
    failed = sum(1 for row in records if row.get("status") == "failed")
    if total and failed * 10 > total:
        raise FtwError(
            f"教师失败率 {failed}/{total} 超过 {FAILURE_RATE_ABORT:.0%}，中止",
            code=EXIT_TEACHER,
            hint="看 trace 里的 error 字段；已完成的样本已缓存，重跑不重复计费",
        )


def _enforce_quality(records: list[dict[str, Any]], cfg: TeacherConfig) -> None:
    """通过率低于门槛就中止：报告里按拒绝原因分组。"""
    decided = [row for row in records if row.get("verdict") in ("pass", "fail")]
    if not decided:
        return
    passed = sum(1 for row in decided if row.get("verdict") == "pass")
    rate = passed / len(decided)
    if rate < cfg.verify.min_pass_rate:
        raise FtwError(
            f"质量门未过：通过率 {rate:.1%} 低于 {cfg.verify.min_pass_rate:.1%}",
            code=EXIT_QUALITY,
            hint="ftflow distill report 看拒绝原因分组；调整判定口径或换教师",
        )


def _write_report(project_dir: Path, summary: dict[str, Any]) -> None:
    """写蒸馏报告：成本、通过率、拒绝原因分布。"""
    path = project_dir / REPORT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _update_report(
    project_dir: Path, excluded: dict[str, int], rows: int, version: str
) -> None:
    """打包后补计数：剔除了多少条要能查到。"""
    path = project_dir / REPORT_FILE
    data: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            data = loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            data = {}
    data["excluded"] = excluded
    data["excluded_total"] = sum(excluded.values())
    data["dataset_version"] = version
    data["dataset_rows"] = rows
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _filter_records(
    records: list[dict[str, Any]], cfg: TeacherConfig
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """按过滤条件筛样本：失败、截断、无思考链（按 A4 规则）、判定不通过、近重复都剔掉。"""
    include_reasoning, _ = _effective_include_reasoning(cfg)
    excluded = {
        "teacher_failed": 0,
        "truncated": 0,
        "no_reasoning": 0,
        "verdict_fail": 0,
        "duplicate": 0,
    }
    kept: list[dict[str, Any]] = []
    accepted: list[frozenset[str]] = []
    for record in records:
        if record.get("status") != "ok":
            excluded["teacher_failed"] += 1
            continue
        if record.get("truncated"):
            excluded["truncated"] += 1
            continue
        if include_reasoning and record.get("trace_source") == "none":
            excluded["no_reasoning"] += 1
            continue
        if record.get("verdict") == "fail":
            excluded["verdict_fail"] += 1
            continue
        text = str(record.get("input") or "")
        shingles = _shingles(text)
        if _is_duplicate_shingles(shingles, accepted):
            excluded["duplicate"] += 1
            continue
        if shingles:
            accepted.append(shingles)
        kept.append(record)
    return kept, excluded


def _to_chat_row(record: dict[str, Any]) -> dict[str, Any]:
    """trace → chat 行：assistant 带 reasoning_content 字段。"""
    return {
        "messages": [
            {"role": "user", "content": str(record.get("input") or "")},
            {
                "role": "assistant",
                "content": str(record.get("content") or ""),
                "reasoning_content": str(record.get("reasoning_content") or ""),
            },
        ]
    }


def _dataset_meta(
    cfg: TeacherConfig,
    version: str,
    source: dict[str, Any],
    excluded: dict[str, int],
    input_hash: str,
) -> dict[str, Any]:
    """dataset.yaml：来源版本、筛选条件、行数与输入哈希。"""
    include_reasoning, mode = _effective_include_reasoning(cfg)
    return {
        "version": version,
        "schema": "chat",
        "created_at": _now(),
        "rows": source.get("rows", 0),
        "input_hash": input_hash,
        "source": {
            "kind": "distill",
            "trace_file": source.get("trace_file", ""),
            "teacher_model": cfg.model,
            "provider": cfg.provider,
            "params_hash": _params_hash(cfg),
            "prompt_version": cfg.prompt_version,
            "parent_version": None,
        },
        "filters": {
            "require_status_ok": True,
            "exclude_truncated": True,
            "include_reasoning": include_reasoning,
            "include_reasoning_mode": mode,
            "require_verdict_pass": True,
            "removed_duplicates": excluded.get("duplicate", 0),
        },
        "excluded": excluded,
    }


def _write_dataset_info(out_dir: Path) -> None:
    """dataset_info.json：让 LLaMA-Factory 的 sharegpt 转换器认角色标签。"""
    tags = {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
        "system_tag": "system",
    }
    payload = {
        "distill": {
            "file_name": "dataset.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": tags,
        }
    }
    (out_dir / "dataset_info.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# --- trace 与目录 --------------------------------------------------------------


def _next_trace_path(project_dir: Path) -> Path:
    """新 trace 文件名：v001、v002…… 绝不覆盖已有文件。"""
    traces_dir = project_dir / TRACES_DIR
    traces_dir.mkdir(parents=True, exist_ok=True)
    index = 1
    while (traces_dir / f"v{index:03d}.jsonl").exists():
        index += 1
    return traces_dir / f"v{index:03d}.jsonl"


def _trace_files(project_dir: Path) -> list[Path]:
    traces_dir = project_dir / TRACES_DIR
    if not traces_dir.is_dir():
        return []
    return sorted(traces_dir.glob("v*.jsonl"))


def _latest_trace_path(project_dir: Path) -> Path | None:
    files = _trace_files(project_dir)
    return files[-1] if files else None


def _latest_trace_name(project_dir: Path) -> str | None:
    path = _latest_trace_path(project_dir)
    return path.name if path else None


def _append_trace(path: Path, record: dict[str, Any]) -> None:
    """追加一条 trace：按完成顺序，一行一个 JSON 对象。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_trace(path: Path) -> list[dict[str, Any]]:
    """读 trace 文件：坏行跳过并计数，不让一行坏行毁掉整个统计。"""
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def normalize_version(raw: str) -> str:
    """公开的数据集版本号归一化入口（供控制面复用）。"""
    return _normalize_version(raw)


def _normalize_version(dataset_version: str) -> str:
    """版本号统一成 vNNN：001 与 v001 都认。"""
    text = dataset_version.strip().lower()
    if not text:
        raise FtwError("数据集版本不能为空", code=EXIT_CONFIG, hint="用 --version v001")
    digits = "".join(char for char in text if char.isdigit())
    if not digits:
        raise FtwError(
            f"数据集版本不合法：{dataset_version}",
            code=EXIT_CONFIG,
            hint="用 --version v001 这样的格式",
        )
    return f"v{int(digits):03d}"


# --- 近重复 --------------------------------------------------------------------


def _shingles(text: str) -> frozenset[str]:
    """字符 shingle：复用 core/audit.py 公开的 8-gram 口径。"""
    return frozenset(audit.shingles(text))


def _is_duplicate_shingles(
    target: frozenset[str], accepted: list[frozenset[str]]
) -> bool:
    """基于已缓存 frozenset shingles 判近重复：长度比剪枝 + 复用 audit.jaccard。"""
    if not target:
        return False
    target_len = len(target)
    for other in accepted:
        other_len = len(other)
        if not other_len:
            continue
        if min(target_len, other_len) / max(target_len, other_len) < DUPLICATE_THRESHOLD:
            continue
        if audit.jaccard(target, other) >= DUPLICATE_THRESHOLD:
            return True
    return False


def _duplicate_rate(texts: list[str]) -> tuple[float, int]:
    """重复率与重复条数：缓存已收 frozenset shingles，避免内层重复切分。"""
    accepted: list[frozenset[str]] = []
    duplicates = 0
    compares = 0
    for text in texts:
        if not text:
            continue
        if compares > DUPLICATE_MAX_COMPARE:
            break
        shingles = _shingles(text)
        if _is_duplicate_shingles(shingles, accepted):
            duplicates += 1
            continue
        if shingles:
            accepted.append(shingles)
        compares += len(accepted)
    rate = duplicates / len(texts) if texts else 0.0
    return rate, duplicates


# --- 杂项 ----------------------------------------------------------------------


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


_BUILTIN_SYSTEM = (
    "你是数据合成教师：先给出可核查的推理过程，再给出最终答案。"
    "只回答用户的问题，不要输出与问题无关的内容。"
)
_BUILTIN_TEMPLATE = "{input}"

_JUDGE_SYSTEM = (
    "你是独立评委。按评分标准 {rubric} 判断候选答案是否正确、完整、格式合规。"
    '只输出一个 JSON 对象：{{"score": 0 到 1 的小数, "reason": "一句话理由"}}。'
)
