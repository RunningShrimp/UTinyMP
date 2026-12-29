"""离线教师蒸馏（M6）：执行编排与公开门面。

拆分为职责内聚、严格无环的兄弟模块：
- `_distill_config.py`：常量、数据模型、价格表、配置读取与 fixture 回放；
- `_distill_budget.py`：凭据校验、脱敏、Decimal 分币种计费与预算闸门；
- `_distill_seeds.py`：种子读取、开销计划、trace I/O 与近重复检测；
- `_distill_teacher.py`：教师 HTTP 客户端、流式限长 POST、退避重试、协议归一化与缓存；
- `_distill_gate.py`：可执行校验、独立评委、报告汇总与数据集打包。

本模块保留所有公开入口与既有 monkeypatch 注入点（`HTTP_TRANSPORT`、
`MAX_RESPONSE_BYTES`、`_sleep`、`_build_client`、`_response_from_payload` 等），
通过显式钩子透传到兄弟模块，避免循环依赖与行为漂移。
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ftflow.core import llm_client
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_LEAK, FtwError
from ftflow.runtime import _distill_gate, _distill_teacher
from ftflow.runtime._distill_budget import (
    _add_decimal_bucket,
    _charge_usage,
    _check_credentials,
    _check_judge,
    _check_paid_approval,
    _check_runtime_budget,
    _cost,
    _cost_decimal,
    _raise_runtime_budget,
    format_cost_display,
)
from ftflow.runtime._distill_budget import (
    _aggregate_costs as _aggregate_costs,
)
from ftflow.runtime._distill_budget import (
    _check_api_key as _check_api_key,
)
from ftflow.runtime._distill_budget import (
    _check_budget as _check_budget,
)
from ftflow.runtime._distill_budget import (
    _scrub_error as _scrub_error,
)
from ftflow.runtime._distill_config import (
    ANTHROPIC_PROVIDER,
    ANTHROPIC_VERSION,
    BODY_TAIL_CHARS,
    CACHE_DIR,
    CHARS_PER_TOKEN,
    COST_Q8,
    DEFAULT_BASE_URLS,
    DEFAULT_CONCURRENCY,
    DEFAULT_TOKENS_PER_SAMPLE,
    DUPLICATE_MAX_COMPARE,
    DUPLICATE_THRESHOLD,
    EVIDENCE_TAIL_CHARS,
    EXECUTABLE_ENV_WHITELIST,
    EXIT_BUDGET,
    EXIT_QUALITY,
    EXIT_TEACHER,
    FAILURE_RATE_ABORT,
    FIXTURE_ENV,
    INPUT_OVERHEAD_FACTOR,
    JUDGE_OUTPUT_TOKENS_ESTIMATE,
    LOCAL_PROVIDERS,
    MAX_RETRIES,
    MIXED_CURRENCY,
    PRICE_TABLE,
    PROCESSED_DIR,
    PROMPT_FILE,
    PROMPT_VERSION_FALLBACK,
    REASONING_MODEL_RE,
    REPORT_FILE,
    REQUEST_TIMEOUT_S,
    RETRY_AFTER_MAX_S,
    RETRY_BACKOFF_S,
    SUPPORTED_CURRENCIES,
    TASKS_FILE,
    TEACHER_FILE,
    TOKENS_PER_MILLION,
    TRACE_FIELDS,
    TRACE_REQUIRED_FIELDS,
    TRACES_DIR,
    TRAINING_DIR,
    UNPRICED_CURRENCY,
    VALIDATED_SPLIT_FILES,
    VALIDATED_TRACKED_FILES,
    BudgetConfig,
    DistillPlan,
    FixtureReplayer,
    HttpOutcome,
    PriceEntry,
    PromptTemplate,
    RunContext,
    RunOptions,
    TeacherConfig,
    TeacherOutcome,
    TeacherResponse,
    VerifyConfig,
    _load_fixture,
    _now,
    _params_hash,
    load_teacher,
)
from ftflow.runtime._distill_config import (
    _load_prompt as _load_prompt,
)
from ftflow.runtime._distill_config import (
    _parse_price_number as _parse_price_number,
)
from ftflow.runtime._distill_config import (
    _price_from_mapping as _price_from_mapping,
)
from ftflow.runtime._distill_gate import (
    _enforce_failure_rate,
    _enforce_quality,
    _summarize,
    _write_report,
    package_dataset,
    render_report,
)
from ftflow.runtime._distill_gate import (
    _parse_judge as _parse_judge,
)
from ftflow.runtime._distill_gate import (
    _run_executable as _run_executable,
)
from ftflow.runtime._distill_gate import (
    _write_training_split as _write_training_split,
)
from ftflow.runtime._distill_seeds import (
    _append_trace,
    _build_plan,
    _estimate_input_tokens,
    _latest_trace_name,
    _latest_trace_path,
    _load_seeds,
    _next_trace_path,
    _plan_for,
    _read_trace,
    _sample_count,
    _seed_id,
    _seed_input,
    _select_seeds,
    _trace_files,
    normalize_version,
)
from ftflow.runtime._distill_teacher import (
    _abort_error,
    _read_cache,
)
from ftflow.runtime._distill_teacher import (
    _cache_key as _cache_key,
)
from ftflow.runtime._distill_teacher import (
    _classify_http_response as _classify_http_response,
)
from ftflow.runtime._distill_teacher import (
    _request_headers as _request_headers,
)
from ftflow.runtime._distill_teacher import (
    _retry_after as _retry_after,
)
from ftflow.runtime._distill_teacher import (
    _write_cache as _write_cache,
)

__all__ = [
    "ANTHROPIC_PROVIDER",
    "ANTHROPIC_VERSION",
    "BODY_TAIL_CHARS",
    "CACHE_DIR",
    "CHARS_PER_TOKEN",
    "DEFAULT_BASE_URLS",
    "DEFAULT_CONCURRENCY",
    "DEFAULT_TOKENS_PER_SAMPLE",
    "DUPLICATE_MAX_COMPARE",
    "DUPLICATE_THRESHOLD",
    "EVIDENCE_TAIL_CHARS",
    "EXECUTABLE_ENV_WHITELIST",
    "EXIT_APPROVAL",
    "EXIT_BUDGET",
    "EXIT_CONFIG",
    "EXIT_LEAK",
    "EXIT_QUALITY",
    "EXIT_TEACHER",
    "FAILURE_RATE_ABORT",
    "FIXTURE_ENV",
    "HTTP_TRANSPORT",
    "INPUT_OVERHEAD_FACTOR",
    "JUDGE_OUTPUT_TOKENS_ESTIMATE",
    "LOCAL_PROVIDERS",
    "MAX_RESPONSE_BYTES",
    "MAX_RETRIES",
    "MIXED_CURRENCY",
    "PRICE_TABLE",
    "PROCESSED_DIR",
    "PROMPT_FILE",
    "PROMPT_VERSION_FALLBACK",
    "REASONING_MODEL_RE",
    "REPORT_FILE",
    "REQUEST_TIMEOUT_S",
    "RETRY_AFTER_MAX_S",
    "RETRY_BACKOFF_S",
    "SUPPORTED_CURRENCIES",
    "TASKS_FILE",
    "TEACHER_FILE",
    "TOKENS_PER_MILLION",
    "TRACE_FIELDS",
    "TRACE_REQUIRED_FIELDS",
    "TRACES_DIR",
    "TRAINING_DIR",
    "UNPRICED_CURRENCY",
    "VALIDATED_SPLIT_FILES",
    "VALIDATED_TRACKED_FILES",
    "BudgetConfig",
    "DistillPlan",
    "FixtureReplayer",
    "HttpOutcome",
    "PriceEntry",
    "PromptTemplate",
    "RunContext",
    "RunOptions",
    "TeacherConfig",
    "TeacherOutcome",
    "TeacherResponse",
    "VerifyConfig",
    "estimate",
    "format_cost_display",
    "load_teacher",
    "normalize_version",
    "package_dataset",
    "render_report",
    "run",
    "run_with_progress",
    "status",
    "traces",
]

logger = logging.getLogger("ftflow.distill")

# 测试与离线回放的模块级注入点：facade 实时读取并透传给兄弟模块。
MAX_RESPONSE_BYTES = llm_client.DEFAULT_MAX_RESPONSE_BYTES
HTTP_TRANSPORT: Any = None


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


def _build_client(cfg: TeacherConfig) -> Any:
    """建 HTTP 客户端；实时读取 `HTTP_TRANSPORT`。"""
    return _distill_teacher._build_client(cfg, transport=HTTP_TRANSPORT)


def _post_json(
    ctx: RunContext,
    payload: dict[str, Any],
    url: str | None = None,
    headers_extra: dict[str, str] | None = None,
    *,
    use_teacher_auth: bool = True,
) -> HttpOutcome:
    """POST 教师/评委端点；实时读取 `MAX_RESPONSE_BYTES` 与 `_sleep`。"""
    opts = _distill_teacher.PostOptions(
        url=url,
        headers_extra=headers_extra,
        use_teacher_auth=use_teacher_auth,
        max_response_bytes=MAX_RESPONSE_BYTES,
        wait_fn=_wait_backoff,
    )
    return _distill_teacher._post_json(ctx, payload, opts)


def _response_from_payload(
    payload: dict[str, Any], cfg: TeacherConfig, input_text: str
) -> TeacherResponse:
    """把教师响应归一化：兼容 OpenAI 结构与简化的 fixture 结构。"""
    return _distill_teacher._response_from_payload(payload, cfg, input_text)


def _fetch_teacher(ctx: RunContext, input_text: str) -> TeacherOutcome:
    """调一次教师；透传 facade 上的 `_post_json` 与 `_response_from_payload`。"""
    hooks = _distill_teacher.TeacherHooks(
        post_fn=_post_json,
        response_fn=_response_from_payload,
    )
    return _distill_teacher._fetch_teacher(ctx, input_text, hooks=hooks)


def _judge_http_client(
    ctx: RunContext, judge_provider: str | None, judge_base_url: str
) -> tuple[Any, bool]:
    """校验评委端点 SSRF；实时读取 `HTTP_TRANSPORT`。"""
    return _distill_gate._judge_http_client(
        ctx, judge_provider, judge_base_url, transport=HTTP_TRANSPORT
    )


def _judge_trace(ctx: RunContext, record: dict[str, Any]) -> dict[str, Any]:
    """独立评委打分；透传 facade 上的 HTTP/解析钩子。"""
    hooks = _distill_gate.GateHooks(
        post_fn=_post_json,
        client_fn=_judge_http_client,
        response_fn=_response_from_payload,
    )
    return _distill_gate._judge_trace(ctx, record, hooks=hooks)


def _apply_verification(ctx: RunContext, record: dict[str, Any], seed: dict[str, Any]) -> bool:
    """跑质量闸门；透传 facade 上的 `_judge_trace`。"""
    return _distill_gate._apply_verification(ctx, record, seed, judge_fn=_judge_trace)


# --- 公开入口 ------------------------------------------------------------------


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
        cur: float(val.quantize(COST_Q8))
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
