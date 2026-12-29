"""蒸馏质量闸门（可执行校验 + 独立评委）、报告汇总与数据集打包。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import audit, fs, llm_client, paths
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_LEAK, FtwError
from ftflow.runtime._distill_budget import (
    _aggregate_costs,
    _charge_usage,
    _check_runtime_budget,
    _cost_fields,
    _judge_api_key,
    _judge_cost,
    _judge_cost_decimal,
    _scrub_error,
    format_cost_display,
)
from ftflow.runtime._distill_config import (
    ANTHROPIC_PROVIDER,
    ANTHROPIC_VERSION,
    EVIDENCE_TAIL_CHARS,
    EXECUTABLE_ENV_WHITELIST,
    EXIT_QUALITY,
    EXIT_TEACHER,
    FAILURE_RATE_ABORT,
    JUDGE_SYSTEM,
    PROCESSED_DIR,
    REASONING_MODEL_RE,
    REPORT_FILE,
    TRAINING_DIR,
    VALIDATED_SPLIT_FILES,
    VALIDATED_TRACKED_FILES,
    HttpOutcome,
    PromptTemplate,
    RunContext,
    TeacherConfig,
    TeacherResponse,
    _now,
    _params_hash,
    _tail,
    load_teacher,
)
from ftflow.runtime._distill_seeds import (
    _duplicate_rate,
    _is_duplicate_shingles,
    _latest_trace_path,
    _normalize_version,
    _read_trace,
    _shingles,
)
from ftflow.runtime._distill_teacher import (
    PostOptions,
    _anthropic_payload,
    _anthropic_response,
    _post_json,
    _response_from_payload,
)


@dataclass(frozen=True)
class GateHooks:
    """质量闸门的运行时钩子：供 facade 把 live monkeypatch 透传进评委调用。"""

    post_fn: Callable[..., HttpOutcome] | None = None
    client_fn: Callable[[RunContext, str | None, str], tuple[Any, bool]] | None = None
    response_fn: Callable[[dict[str, Any], TeacherConfig, str], TeacherResponse] | None = None


# --- 质量闸门 ------------------------------------------------------------------


def _apply_verification(
    ctx: RunContext,
    record: dict[str, Any],
    seed: dict[str, Any],
    *,
    judge_fn: Callable[[RunContext, dict[str, Any]], dict[str, Any]] | None = None,
) -> bool:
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
        active_judge = judge_fn or _judge_trace
        judge = active_judge(ctx, record)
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
    ctx: RunContext,
    judge_provider: str | None,
    judge_base_url: str,
    *,
    transport: Any = None,
) -> tuple[Any, bool]:
    """校验评委端点 SSRF；trust_env 与教师不同且非注入 client 时建独立 Client。"""
    effective_provider = judge_provider or (
        ctx.cfg.provider if judge_base_url == ctx.cfg.base_url else None
    )
    if judge_base_url:
        llm_client.validate_endpoint_url(
            judge_base_url, provider=effective_provider, label="评委 base_url"
        )
    teacher_trust = llm_client.should_trust_env(ctx.cfg.provider, ctx.cfg.base_url)
    judge_trust = llm_client.should_trust_env(effective_provider, judge_base_url)
    if ctx.client_injected or teacher_trust == judge_trust:
        return ctx.client, False
    import httpx

    return (
        httpx.Client(
            timeout=ctx.cfg.timeout_s,
            follow_redirects=False,
            trust_env=judge_trust,
            transport=transport,
        ),
        True,
    )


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


def _dispatch_judge_post(
    ctx: RunContext,
    payload: dict[str, Any],
    url: str | None,
    headers_extra: dict[str, str],
    *,
    post_fn: Callable[..., HttpOutcome] | None,
) -> HttpOutcome:
    if post_fn is not None:
        return post_fn(ctx, payload, url, headers_extra=headers_extra, use_teacher_auth=False)
    return _post_json(
        ctx,
        payload,
        PostOptions(url=url, headers_extra=headers_extra, use_teacher_auth=False),
    )


def _judge_anthropic(
    ctx: RunContext,
    system_prompt: str,
    user_prompt: str,
    *,
    hooks: GateHooks | None = None,
) -> dict[str, Any]:
    active = hooks or GateHooks()
    client_fn = active.client_fn or _judge_http_client
    verify = ctx.cfg.verify
    base = verify.judge_base_url or ""
    if not base:
        return _judge_result(
            ctx, {"score": 0.0, "reason": "评委调用失败：未配置 Anthropic 评委 base_url"}, 0, 0
        )
    base = llm_client.validate_endpoint_url(
        base, provider=ANTHROPIC_PROVIDER, label="评委 base_url"
    )
    judge_cfg = _build_judge_cfg(ctx, ANTHROPIC_PROVIDER, base)
    judge_ctx = replace(
        ctx,
        cfg=judge_cfg,
        prompt=PromptTemplate(version=ctx.prompt.version, system=system_prompt, template="{input}"),
    )
    payload = _anthropic_payload(judge_ctx, user_prompt)
    headers = llm_client.build_auth_headers(
        provider=ANTHROPIC_PROVIDER,
        api_key=_judge_api_key(verify),
        anthropic_version=ANTHROPIC_VERSION,
    )
    client, owned = client_fn(ctx, ANTHROPIC_PROVIDER, base)
    try:
        outcome = _dispatch_judge_post(
            replace(ctx, client=client),
            payload,
            f"{base.rstrip('/')}/v1/messages",
            headers,
            post_fn=active.post_fn,
        )
    finally:
        if owned and hasattr(client, "close"):
            client.close()
    if outcome.body is None:
        return _judge_result(ctx, {"score": 0.0, "reason": f"评委调用失败：{outcome.error}"}, 0, 0)
    parsed = _anthropic_response(outcome.body, judge_cfg, user_prompt)
    verdict = _parse_judge(parsed.content, scrub_fn=lambda text: _scrub_error(ctx, text))
    return _judge_result(ctx, verdict, parsed.tokens_in, parsed.tokens_out)


def _judge_trace(
    ctx: RunContext,
    record: dict[str, Any],
    *,
    hooks: GateHooks | None = None,
) -> dict[str, Any]:
    """独立评委打分：隔离教师鉴权与 client，支持 OpenAI 与 Anthropic 协议并记账。"""
    active = hooks or GateHooks()
    client_fn = active.client_fn or _judge_http_client
    response_fn = active.response_fn or _response_from_payload
    verify = ctx.cfg.verify
    system_prompt = JUDGE_SYSTEM.replace("{rubric}", verify.judge_rubric)
    user_prompt = (
        f"问题：\n{record.get('input') or ''}\n\n"
        f"候选答案：\n{record.get('content') or ''}"
    )
    if (verify.judge_provider or "").strip().lower() == ANTHROPIC_PROVIDER:
        return _judge_anthropic(ctx, system_prompt, user_prompt, hooks=active)
    effective_base = verify.judge_base_url or ctx.cfg.base_url
    if verify.judge_base_url:
        effective_base = llm_client.validate_endpoint_url(
            verify.judge_base_url, provider=verify.judge_provider, label="评委 base_url"
        )
    payload = {
        "model": verify.judge_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers_extra = llm_client.build_auth_headers(
        provider="openai", api_key=_judge_api_key(verify)
    )
    url = f"{effective_base.rstrip('/')}/chat/completions" if effective_base else None
    client, owned = client_fn(ctx, verify.judge_provider, effective_base)
    try:
        outcome = _dispatch_judge_post(
            replace(ctx, client=client),
            payload,
            url,
            headers_extra,
            post_fn=active.post_fn,
        )
    finally:
        if owned and hasattr(client, "close"):
            client.close()
    if outcome.body is None:
        return _judge_result(ctx, {"score": 0.0, "reason": f"评委调用失败：{outcome.error}"}, 0, 0)
    judge_cfg = _build_judge_cfg(ctx, verify.judge_provider or ctx.cfg.provider, effective_base)
    parsed = response_fn(outcome.body, judge_cfg, user_prompt)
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
    fs.atomic_write_json(path, summary)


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
    fs.atomic_write_json(path, data)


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
                code=int(leakage.get("exit_code") or EXIT_LEAK),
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
