"""蒸馏教师 HTTP 调用（流式限长、禁重定向、退避重试）、协议归一化与缓存读写。"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from ftflow.core import fs, llm_client
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.runtime._distill_budget import _scrub_error, _teacher_api_key
from ftflow.runtime._distill_config import (
    ANTHROPIC_PROVIDER,
    ANTHROPIC_VERSION,
    CACHE_DIR,
    CHARS_PER_TOKEN,
    EXIT_TEACHER,
    MAX_RETRIES,
    RETRY_AFTER_MAX_S,
    RETRY_BACKOFF_S,
    HttpOutcome,
    PromptTemplate,
    RunContext,
    TeacherConfig,
    TeacherOutcome,
    TeacherResponse,
    _tail,
)

logger = logging.getLogger("ftflow.distill")


@dataclass(frozen=True)
class PostOptions:
    """`_post_json` 可选参数与测试注入钩子（控制参数 <= 5，AGENTS §4 #2）。"""

    url: str | None = None
    headers_extra: dict[str, str] | None = None
    use_teacher_auth: bool = True
    max_response_bytes: int = llm_client.DEFAULT_MAX_RESPONSE_BYTES
    wait_fn: Callable[[float, threading.Event], None] | None = None


@dataclass(frozen=True)
class TeacherHooks:
    """教师调用的运行时钩子：供 facade 把 live monkeypatch 透传进本模块。"""

    post_fn: Callable[..., HttpOutcome] | None = None
    response_fn: Callable[[dict[str, Any], TeacherConfig, str], TeacherResponse] | None = None


def _build_client(cfg: TeacherConfig, *, transport: Any = None) -> Any:
    """建 HTTP 客户端；校验 URL、禁重定向、隔离代理环境。"""
    if cfg.base_url:
        llm_client.validate_endpoint_url(
            cfg.base_url, provider=cfg.provider, label="教师 base_url"
        )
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
        trust_env=llm_client.should_trust_env(cfg.provider, cfg.base_url),
        transport=transport,
    )


def _request_headers(
    ctx: RunContext, headers_extra: dict[str, str] | None, *, use_teacher_auth: bool
) -> dict[str, str]:
    if headers_extra:
        headers = {"Content-Type": "application/json", **headers_extra}
        has_auth = any(key.lower() in {"authorization", "x-api-key"} for key in headers)
        if use_teacher_auth and not has_auth:
            return {
                **headers,
                **llm_client.build_auth_headers(
                    provider="openai", api_key=_teacher_api_key(ctx.cfg)
                ),
            }
        return headers
    if use_teacher_auth:
        return llm_client.build_auth_headers(
            provider="openai", api_key=_teacher_api_key(ctx.cfg)
        )
    return {"Content-Type": "application/json"}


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
    opts: PostOptions | None = None,
) -> HttpOutcome:
    """POST 教师/评委端点：超时/5xx 退避重试，429 遵守 Retry-After，错误强制脱敏。"""
    import httpx

    resolved = opts or PostOptions()
    wait_fn = resolved.wait_fn or _wait_backoff
    target = resolved.url or (ctx.cfg.base_url.rstrip("/") + "/chat/completions")
    headers = _request_headers(
        ctx, resolved.headers_extra, use_teacher_auth=resolved.use_teacher_auth
    )
    spec = llm_client.StreamPostSpec(
        url=target,
        payload=payload,
        headers=headers,
        timeout_s=float(ctx.cfg.timeout_s),
        max_response_bytes=resolved.max_response_bytes,
    )
    attempt = 0
    while True:
        if ctx.abort.is_set():
            return HttpOutcome(None, _abort_error(ctx))
        try:
            status, resp_headers, raw = llm_client.stream_post_response(ctx.client, spec)
        except FtwError as exc:
            if exc.code == EXIT_TEACHER:
                return HttpOutcome(None, _scrub_error(ctx, exc.message))
            raise
        except httpx.TimeoutException as exc:
            if attempt < MAX_RETRIES:
                wait_fn(RETRY_BACKOFF_S[attempt], ctx.abort)
                attempt += 1
                continue
            return HttpOutcome(None, f"请求超时：{_scrub_error(ctx, str(exc))}")
        except httpx.HTTPError as exc:
            if attempt < MAX_RETRIES:
                wait_fn(RETRY_BACKOFF_S[attempt], ctx.abort)
                attempt += 1
                continue
            return HttpOutcome(None, f"网络错误：{_scrub_error(ctx, str(exc))}")
        response = httpx.Response(status_code=status, headers=resp_headers, content=raw)
        outcome, retry_wait = _classify_http_response(ctx, response, attempt)
        if outcome is not None:
            return outcome
        wait_fn(retry_wait or 0.0, ctx.abort)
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
    return llm_client.build_auth_headers(
        provider=ANTHROPIC_PROVIDER,
        api_key=_teacher_api_key(cfg),
        anthropic_version=ANTHROPIC_VERSION,
    )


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


def _fetch_teacher(
    ctx: RunContext, input_text: str, *, hooks: TeacherHooks | None = None
) -> TeacherOutcome:
    """调一次教师：先看缓存，再发请求（fixture 模式直接回放）。"""
    active = hooks or TeacherHooks()
    response_fn = active.response_fn or _response_from_payload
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
            else response_fn(recorded, ctx.cfg, input_text)
        )
    else:
        outcome = _dispatch_teacher_post(ctx, payload, anthropic=anthropic, post_fn=active.post_fn)
        if outcome.body is None:
            return TeacherOutcome(None, outcome.error or "教师调用失败", correlation_id)
        response = (
            _anthropic_response(outcome.body, ctx.cfg, input_text)
            if anthropic
            else response_fn(outcome.body, ctx.cfg, input_text)
        )
    elapsed_ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "teacher call cid=%s model=%s tokens_in=%d tokens_out=%d elapsed_ms=%d",
        correlation_id, ctx.cfg.model, response.tokens_in, response.tokens_out, elapsed_ms,
    )
    return TeacherOutcome(
        replace(response, duration_ms=elapsed_ms), None, correlation_id
    )


def _dispatch_teacher_post(
    ctx: RunContext,
    payload: dict[str, Any],
    *,
    anthropic: bool,
    post_fn: Callable[..., HttpOutcome] | None,
) -> HttpOutcome:
    url = ctx.cfg.base_url.rstrip("/") + "/v1/messages" if anthropic else None
    headers = _anthropic_headers(ctx.cfg) if anthropic else None
    if post_fn is not None:
        if anthropic:
            return post_fn(ctx, payload, url=url, headers_extra=headers)
        return post_fn(ctx, payload)
    return _post_json(ctx, payload, PostOptions(url=url, headers_extra=headers))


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
    with ctx.lock:
        fs.atomic_write_json(path, payload)
