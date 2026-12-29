"""工程、任务、日志流、选型推荐、运行控制与蒸馏子路由。"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ftflow import __version__
from ftflow.adapters import llamafactory
from ftflow.agent import tools
from ftflow.api.common import (
    API_PREFIX,
    DEFAULT_PAGE_SIZE,
    LOG_PING_SECONDS,
    LOG_POLL_SECONDS,
    MAX_JOBS,
    MAX_PAGE_SIZE,
    PROBLEM_MEDIA_TYPE,
    RUN_KINDS,
    SORT_FIELDS,
    AppContext,
    _scrub_with_secrets,
    cap_bytes,
    decode_cursor,
    encode_cursor,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    job_payload,
    job_vram_total_mib,
    metric_source,
    problem_body,
    problem_response,
    project_dir,
    project_names,
    project_summary,
    read_job,
    read_jobs,
    run_cli,
    scrub,
    scrub_obj,
    spec_payload,
    sse_frame,
    target_failure,
)
from ftflow.core import (
    audit,
    drift,
    eval_report,
    generator,
    hardware,
    importer,
    jobs,
    lifecycle,
    logs,
    models,
    paths,
    runner,
    selector,
    settings,
    vram,
    workspace,
)
from ftflow.core.errors import (
    ERROR_APPROVAL_REQUIRED,
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_LEAK,
    EXIT_QUALITY_GATE,
    FtwError,
)
from ftflow.deploy import dispatch
from ftflow.runtime import distill
from ftflow.supervisor import recovery, service
from ftflow.supervisor.monitor import rules


class CreateProjectRequest(BaseModel):
    """Web 零代码新建工程（ADR-0022 §1 / ADR-0025）。"""

    name: str | None = None
    display_name: str | None = Field(default=None, max_length=80)
    goal: str | None = Field(default=None, max_length=500)
    base_model: str | None = Field(default=None, max_length=256)
    task: Literal["sft"] = "sft"
    method: Literal["lora", "qlora", "full"] | None = None


class EvalRequest(BaseModel):
    """触发基座 vs adapter 对比评测（ADR-0022 §4 / ADR-0028）。"""

    adapter: str = ""
    max_new_tokens: int = Field(default=256, ge=16, le=2048)


class EvalJudgeRequest(BaseModel):
    """平台侧 LLM Judge 请求（dry_run 免幂等键，执行需 confirm=true）。"""

    dry_run: bool = False
    confirm: bool = False
    max_samples: int = Field(
        default=eval_report.DEFAULT_JUDGE_SAMPLES,
        ge=1,
        le=eval_report.MAX_JUDGE_SAMPLES,
    )
    blind: bool = True
    dual_order: bool = False


class RunRequest(BaseModel):
    """起一次运行：kind 只开数据构建与训练，其余动作仍走 CLI。"""

    kind: str = "data.build"
    container: bool = False


class DistillPlanRequest(BaseModel):
    """成本预估：只读种子与单价，不发教师请求（US-UI-003）。"""

    tokens_per_sample: int = Field(default=1200, ge=64, le=8192)


class DistillRunRequest(BaseModel):
    """起一批合成：limit/concurrency 为空时用 Spec 的值。"""

    limit: int | None = Field(default=None, ge=1)
    concurrency: int | None = Field(default=None, ge=1, le=64)
    approve: bool = False


class EfficiencyPatch(BaseModel):
    """可视化配置效率开关补丁（仅允许 4 个布尔可选键）。"""

    model_config = ConfigDict(extra="forbid")

    liger: bool | None = None
    flash_attn: bool | None = None
    packing: bool | None = None
    offload_optimizer: bool | None = None


class ConfigUpdateRequest(BaseModel):
    """PUT /api/projects/{name}/config 请求体（extra=forbid，严格边界校验）。"""

    model_config = ConfigDict(extra="forbid")

    epochs: int | None = Field(default=None, ge=1, le=20)
    lr: float | None = Field(default=None, ge=1.0e-7, le=1.0e-2)
    batch_size: int | None = Field(default=None, ge=1, le=64)
    grad_accum: int | None = Field(default=None, ge=1, le=128)
    cutoff_len: int | None = Field(default=None, ge=128, le=32768)
    lora_rank: int | None = Field(default=None, ge=1, le=256)
    lora_alpha: int | None = Field(default=None, ge=1, le=512)
    warmup_ratio: float | None = Field(default=None, ge=0.0, le=0.5)
    scheduler: Literal[
        "linear",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "constant",
        "constant_with_warmup",
    ] | None = None
    efficiency: EfficiencyPatch | None = None
    method: Literal["full", "lora", "qlora"] | None = None
    precision: Literal["bf16", "fp16"] | None = None
    model_id: str | None = Field(default=None, min_length=1, max_length=256)
    model_source: Literal["modelscope", "hf", "local", "http"] | None = None
    force_overwrite: bool = False

    @field_validator(
        "epochs", "lr", "batch_size", "grad_accum", "cutoff_len",
        "lora_rank", "lora_alpha", "warmup_ratio", mode="before",
    )
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("数值字段不接受布尔值")
        return value

    @field_validator("cutoff_len")
    @classmethod
    def _cutoff_multiple_of_64(cls, value: int | None) -> int | None:
        if value is not None and value % 64 != 0:
            raise ValueError("cutoff_len 必须是 64 的倍数")
        return value

    @field_validator("lr", "warmup_ratio")
    @classmethod
    def _finite_float(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("数值必须为有限浮点数")
        return value


def _drift_entries_for(proj_dir: Path) -> list[dict[str, Any]]:
    return [entry.to_dict() for entry in drift.detect_drift(proj_dir).drifts]


def _catalog_item_payload(
    root: Path,
    item: selector.CatalogModel,
    profile: hardware.HardwareProfile,
    budget: float | None,
) -> dict[str, Any]:
    vram_lora = round(selector.vram_est_gb(item.params_b, "lora"), 2)
    vram_qlora = round(selector.vram_est_gb(item.params_b, "qlora"), 2)
    vram_full = round(selector.vram_est_gb(item.params_b, "full"), 2)
    rec_method: str | None = None
    if budget is not None:
        if vram_lora <= budget:
            rec_method = "lora"
        elif profile.accelerator != "mps" and vram_qlora <= budget:
            rec_method = "qlora"
    return {
        **item.model_dump(mode="json"),
        "vram_lora_gb": vram_lora,
        "vram_qlora_gb": vram_qlora,
        "vram_full_gb": vram_full,
        "feasible": rec_method is not None,
        "recommended_method": rec_method,
        "liger_supported": item.family in selector.LIGER_FAMILIES,
        "cached": models.is_model_cached(root, item.id, hf_id=item.hf_id),
    }


def _enrich_recommend_payload(
    root: Path,
    proj_dir: Path,
    profile: hardware.HardwareProfile,
    recommendation: selector.Recommendation,
) -> dict[str, Any]:
    budget = selector.budget_gb(profile)
    sample_count = generator.project_sample_count(proj_dir)
    if recommendation.choices:
        choice = recommendation.choices[0]
        params_b = selector.params_b_of(choice.model)
        estimated_minutes: float | None = selector.estimate_duration_minutes(
            params_b,
            choice.method,
            sample_count,
            choice.hyperparams.epochs,
            profile.accelerator,
        )
        explanation: str | None = selector.plain_explanation(choice, profile, sample_count)
        presets: list[dict[str, Any]] = selector.preset_configs(choice, profile, sample_count)
    else:
        estimated_minutes = None
        explanation = None
        presets = []
    candidate_ids: list[str] = []
    for mid in [c.model for c in recommendation.choices] + [
        n.model for n in recommendation.alternatives if n.model
    ]:
        if mid not in candidate_ids:
            candidate_ids.append(mid)
    cached_models = [
        mid
        for mid in candidate_ids
        if models.is_model_cached(
            root,
            mid,
            hf_id=(
                cat.hf_id if (cat := selector.lookup_catalog_model(mid)) is not None else None
            ),
        )
    ]
    return {
        "hardware": profile.model_dump(mode="json"),
        "budget_gb": round(budget, 1) if budget is not None else None,
        "sample_count": sample_count,
        "explanation": explanation,
        "estimated_minutes": estimated_minutes,
        "presets": presets,
        "cached_models": cached_models,
    }


def _build_visual_patch(payload: ConfigUpdateRequest) -> generator.VisualConfigPatch:
    efficiency = (
        payload.efficiency.model_dump(exclude_none=True)
        if payload.efficiency is not None
        else None
    )
    return generator.VisualConfigPatch(
        epochs=payload.epochs,
        lr=payload.lr,
        batch_size=payload.batch_size,
        grad_accum=payload.grad_accum,
        cutoff_len=payload.cutoff_len,
        lora_rank=payload.lora_rank,
        lora_alpha=payload.lora_alpha,
        warmup_ratio=payload.warmup_ratio,
        scheduler=payload.scheduler,
        efficiency=efficiency,
        method=payload.method,
        precision=payload.precision,
        model_id=payload.model_id,
        model_source=payload.model_source,
    )


def _drift_conflict_response(
    root: Path, request: Request, exc: generator.ConfigDriftConflictError
) -> JSONResponse:
    body = problem_body(
        409,
        scrub(root, exc.message),
        request.url.path,
        type_uri=ERROR_APPROVAL_REQUIRED,
        code=EXIT_APPROVAL,
    )
    if exc.hint:
        body["hint"] = scrub(root, exc.hint)
    body["hand_edited_files"] = list(exc.hand_edited_files)
    body["adopted_files"] = list(exc.adopted_files)
    body["drifts"] = scrub_obj(root, exc.drifts)
    return JSONResponse(status_code=409, content=body, media_type=PROBLEM_MEDIA_TYPE)


def _replay_or_claim_config(
    root: Path, request: Request, scope: str, payload_obj: dict[str, Any]
) -> tuple[str, JSONResponse | None]:
    key = idempotency_key(request)
    fingerprint = jobs.request_fingerprint(payload_obj)
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
    if found and bound is not None:
        try:
            cached = json.loads(bound)
        except ValueError:
            cached = None
        if isinstance(cached, dict):
            cached["replayed"] = True
            return key, JSONResponse(status_code=200, content=cached)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
        return key, problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    return key, None


def _update_project_config_response(
    root: Path,
    name: str,
    payload: ConfigUpdateRequest,
    request: Request,
    target: str | None,
) -> JSONResponse:
    proj_dir = project_dir(root, name)
    scope = f"config:update:{name}"
    fp_payload = {**payload.model_dump(), "_target": target}
    key, replay = _replay_or_claim_config(root, request, scope, fp_payload)
    if replay is not None:
        return replay
    try:
        chosen = generator.recommend_target(proj_dir, target)
        profile = hardware.profile(chosen, root)
        opts = generator.ApplyConfigOptions(
            force_overwrite=payload.force_overwrite,
            actor="web",
            target_profile=profile,
            drift_checker=_drift_entries_for,
        )
        body = generator.apply_visual_config(
            root, name, _build_visual_patch(payload), options=opts
        )
    except generator.ConfigDriftConflictError as exc:
        jobs.idempotency_release(root, scope, key)
        return _drift_conflict_response(root, request, exc)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return target_failure(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    if isinstance(body.get("drift_after"), dict) and "drifts" in body["drift_after"]:
        body["drift_after"]["drifts"] = scrub_obj(root, body["drift_after"]["drifts"])
    try:
        jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    return JSONResponse(status_code=200, content=body)


MAX_LOG_LINE_CHARS = 1024 * 1024
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ENDED_JOB_STATUSES = frozenset({"succeeded", "failed", "cancelled"})


_SWEEP_LOG_RE = re.compile(
    r"^projects/([a-z][a-z0-9-]{1,38})/experiments/sweeps/[0-9a-f]{8}/exp-[0-9]{3,}/train\.log\Z"
)


def _resolve_allowed_log(root: Path, raw_text: str, project: str | None) -> Path:
    if "\\" in raw_text or ".." in Path(raw_text).parts:
        raise HTTPException(status_code=404, detail="日志路径非法")
    sweep_match = _SWEEP_LOG_RE.fullmatch(raw_text)
    if sweep_match is not None:
        if project is not None and sweep_match.group(1) != project:
            raise HTTPException(status_code=404, detail="日志路径非法")
        boundary = root / "projects"
    else:
        boundary = root / "state" / "logs"
    try:
        lifecycle.assert_no_symlink_chain(boundary, root)
        resolved = lifecycle.assert_no_symlink_chain(root / raw_text, boundary)
    except FtwError as exc:
        raise HTTPException(status_code=404, detail="日志路径非法") from exc
    if not resolved.is_relative_to(boundary.resolve()):
        raise HTTPException(status_code=404, detail="日志不存在")
    return resolved


def _validate_log_path(
    root: Path,
    raw: object,
    *,
    require_file: bool,
    project: str | None = None,
) -> Path:
    """校验日志路径：仅允许 state/logs/* 或本工程合规 sweep train.log，全程禁软链。"""
    raw_text = str(raw or "")
    if not raw_text or Path(raw_text).is_absolute():
        raise HTTPException(status_code=404, detail="任务还没有日志")
    resolved = _resolve_allowed_log(root, raw_text, project)
    if require_file and not resolved.is_file():
        raise HTTPException(status_code=404, detail="日志不存在")
    if not require_file and resolved.exists() and not resolved.is_file():
        raise HTTPException(status_code=404, detail="日志不存在")
    return resolved


def _safe_log_path(root: Path, raw: object, *, project: str | None = None) -> Path:
    """SSE 日志路径校验：允许 state/logs/* 或本工程 sweep train.log（可尚未创建）。"""
    return _validate_log_path(root, raw, require_file=False, project=project)


def _validated_download_log_path(
    root: Path, raw: object, *, project: str | None = None
) -> Path:
    """下载前校验：仅允许 state/logs/* 或本工程 sweep train.log 且必须是普通文件。"""
    return _validate_log_path(root, raw, require_file=True, project=project)


def _safe_download_filename(job_id: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", job_id).strip("._-")
    if not cleaned:
        return "job.log"
    return cleaned if cleaned.endswith(".log") else f"{cleaned}.log"


def _iter_scrubbed_log(root: Path, log_path: Path) -> Iterator[bytes]:
    """流式脱敏日志输出：循环外只取一次密钥，句柄在生成器内关闭。

    注意：单行无换行且超过 MAX_LOG_LINE_CHARS 时会被分段读取，
    跨分段边界的密钥脱敏属尽力而为。
    """
    extra = settings.secret_values_for_scrub(root)
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        while True:
            line = handle.readline(MAX_LOG_LINE_CHARS)
            if not line:
                break
            yield _scrub_with_secrets(root, line, extra).encode("utf-8")


def _safe_run_dir(root: Path, name: str, raw_run_dir: object) -> Path | None:
    rel_text = str(raw_run_dir or "")
    if not rel_text or Path(rel_text).is_absolute():
        return None
    project_root = root / "projects" / name
    candidate = project_root / rel_text
    try:
        resolved = lifecycle.assert_no_symlink_chain(candidate, root)
    except FtwError:
        return None
    if not resolved.is_relative_to(project_root.resolve()):
        return None
    return candidate


def _safe_run_file(
    run_dir: Path, filename: str, root: Path, project_root: Path
) -> Path | None:
    candidate = run_dir / filename
    try:
        resolved = lifecycle.assert_no_symlink_chain(candidate, root)
    except FtwError:
        return None
    if not resolved.is_relative_to(project_root.resolve()):
        return None
    return candidate


def _sanitize_json_value(value: Any) -> Any:
    """将非有限浮点（NaN/Infinity）替换为 None，避免 FastAPI JSON 序列化 500。"""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(item) for item in value]
    return value


def _health_status_summary(
    points: list[dict[str, Any]],
    alerts: list[rules.RuleAlert],
    job_status: str = "",
) -> tuple[str, str]:
    if alerts:
        errors = [item for item in alerts if item.severity == "error"]
        if errors:
            return "error", errors[0].message
        return "warn", alerts[0].message
    finite_losses = [
        float(item["loss"])
        for item in points
        if not isinstance(item.get("loss"), bool)
        and isinstance(item.get("loss"), (int, float))
        and math.isfinite(float(item["loss"]))
    ]
    if finite_losses or points:
        if job_status in _ENDED_JOB_STATUSES:
            return "ok", "任务已结束，未发现指标异常"
        if len(finite_losses) >= 2 and finite_losses[-1] < finite_losses[0]:
            return "ok", "损失稳步下降，训练正常"
        return "ok", "训练正常运行中"
    return "unknown", "暂无指标采样"


def compute_job_health(root: Path, name: str, job_row: Mapping[str, Any]) -> dict[str, Any]:
    """基于 64 KiB 日志尾、显存峰值与目标硬件总量运行 rules.evaluate 生成健康解读。"""
    raw_log = str(job_row.get("log_path") or "")
    tail_text = ""
    if raw_log and not Path(raw_log).is_absolute():
        try:
            lifecycle.assert_no_symlink_chain(root / raw_log, root)
            tail_text, _ = logs.read_tail_text(root / raw_log)
        except FtwError:
            tail_text = ""
    points = llamafactory.parse_metric_rows_text(tail_text) if tail_text else []
    project_root = root / "projects" / name
    run_dir = _safe_run_dir(root, name, job_row.get("run_dir"))
    vram_path = (
        _safe_run_file(run_dir, vram.FILE_NAME, root, project_root)
        if run_dir is not None
        else None
    )
    peak = vram.read_peak(vram_path) if vram_path is not None else None
    job_obj = jobs.get_project_job(root, name, str(job_row.get("id") or ""))
    total = job_vram_total_mib(project_root, job_obj) if job_obj is not None else None
    alerts = rules.evaluate(points, vram_peak_mib=peak, vram_total_mib=total)
    status, summary = _health_status_summary(points, alerts, str(job_row.get("status") or ""))
    alert_dicts = [
        {
            "rule_id": item.rule_id,
            "signal": item.signal,
            "severity": item.severity,
            "message": item.message,
            "suggestion": item.suggestion,
        }
        for item in alerts
    ]
    return {"status": status, "summary": summary, "alerts": alert_dicts}


def _read_job_error_report(root: Path, name: str, job_row: Mapping[str, Any]) -> Any:
    project_root = root / "projects" / name
    run_dir = _safe_run_dir(root, name, job_row.get("run_dir"))
    if run_dir is None:
        return None
    report_path = _safe_run_file(run_dir, "error.json", root, project_root)
    if report_path is None:
        return None
    report = tools.read_json_file(report_path)
    return scrub_obj(root, _sanitize_json_value(report)) if isinstance(report, dict) else None


def _read_job_pending_approval(root: Path, name: str, job_row: Mapping[str, Any]) -> Any:
    project_root = root / "projects" / name
    run_dir = _safe_run_dir(root, name, job_row.get("run_dir"))
    if run_dir is None:
        return None
    if _safe_run_file(run_dir, recovery.RECOVERY_FILE, root, project_root) is None:
        return None
    pending = recovery.pending_approval(run_dir)
    return scrub_obj(root, _sanitize_json_value(pending)) if pending is not None else None


def _job_status(root: Path, job_id: str) -> str | None:
    """取任务状态；任务行不见了返回 None，流据此收尾而不是一直挂着。"""
    try:
        return jobs.get_job(root, job_id).status
    except FtwError:
        return None


async def stream_log(
    root: Path,
    job_id: str,
    log_path: Path,
    request: Request | None = None,
) -> AsyncIterator[str]:
    """SSE 日志流：文件 IO 移入线程池，先补历史尾巴再按增量跟到任务终态，全程脱敏。"""
    extra_secrets = await asyncio.to_thread(settings.secret_values_for_scrub, root)
    position = await asyncio.to_thread(logs.tail_start, log_path)
    last_ping = time.monotonic()
    while True:
        if request is not None and await request.is_disconnected():
            return
        try:
            previous = position
            chunk, position = await asyncio.to_thread(logs.read_new, log_path, position)
        except OSError as exc:
            msg = _scrub_with_secrets(root, f"读取日志失败：{exc}", extra_secrets)
            yield sse_frame({"type": "error", "message": msg})
            return
        if previous > 0 and position == 0:
            yield sse_frame({"type": "note", "message": "日志被截断，从头跟随"})
            continue
        if chunk:
            scrubbed = _scrub_with_secrets(root, chunk, extra_secrets)
            yield sse_frame({"type": "log", "text": scrubbed})
            last_ping = time.monotonic()
            continue
        try:
            status = await asyncio.to_thread(_job_status, root, job_id)
        except Exception as exc:  # noqa: BLE001 - 状态查询失败也要让前端看见，不能无声断流
            msg = _scrub_with_secrets(root, f"查询任务状态失败：{exc}", extra_secrets)
            yield sse_frame({"type": "error", "message": msg})
            return
        if status is None or status in jobs.TERMINAL_STATUSES:
            yield sse_frame({"type": "done", "status": status or "gone"})
            return
        if time.monotonic() - last_ping >= LOG_PING_SECONDS:
            yield ": ping\n\n"
            last_ping = time.monotonic()
        await asyncio.sleep(LOG_POLL_SECONDS)


def _parse_create_request(
    payload: CreateProjectRequest, request: Request
) -> tuple[str | None, str | None, str] | JSONResponse:
    """校验新建参数，返回 (explicit_slug, clean_display_name, idempotency_scope)。"""
    clean_display: str | None = None
    if payload.display_name is not None:
        if not payload.display_name.strip():
            return problem_response(request, 422, "display_name 不能为空白", code=EXIT_CONFIG)
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in payload.display_name):
            return problem_response(request, 422, "display_name 不能包含控制字符", code=EXIT_CONFIG)
        clean_display = payload.display_name.strip()
    if payload.name is None:
        if clean_display is None:
            return problem_response(
                request, 422, "name 与 display_name 至少填写一项", code=EXIT_CONFIG
            )
        return None, clean_display, "project:create:auto"
    if not workspace.PROJECT_NAME_PATTERN.fullmatch(payload.name):
        return problem_response(
            request,
            422,
            f"工程名不合法：{payload.name!r}（小写字母开头，仅含小写字母/数字/连字符）",
            code=EXIT_CONFIG,
        )
    return payload.name, clean_display, f"project:create:{payload.name}"


def _prebuild_readiness_error(proj_dir: Path, request: Request) -> JSONResponse | None:
    """raw.jsonl 存在且有效样本不足 3 条时拦在构建前（422 + code=5 + readiness）。"""
    raw_path = proj_dir / importer.SOURCE_DIR / importer.TARGET
    if not raw_path.is_file():
        return None
    row_count = importer.count_effective_rows(raw_path, stop_at=importer.READINESS_MIN_ROWS)
    if row_count >= importer.READINESS_MIN_ROWS:
        return None
    readiness = importer.assess_readiness(row_count)
    body = problem_body(422, readiness["message"], request.url.path, code=EXIT_QUALITY_GATE)
    body["hint"] = readiness["advice"]
    body["readiness"] = readiness
    return JSONResponse(status_code=422, content=body, media_type=PROBLEM_MEDIA_TYPE)


def _existing_project_dirs(root: Path) -> set[str]:
    base = root / "projects"
    return {entry.name for entry in base.iterdir()} if base.is_dir() else set()


def _execute_create_project(
    ctx: AppContext,
    request: Request,
    payload: CreateProjectRequest,
    parsed: tuple[str | None, str | None, str],
) -> JSONResponse:
    root = ctx.root
    explicit_slug, display_name, scope = parsed
    key = idempotency_key(request)
    slug = (
        explicit_slug
        if explicit_slug is not None
        else lifecycle.derive_slug(display_name or "", _existing_project_dirs(root))
    )
    goal = payload.goal.strip() or None if payload.goal is not None else None
    base_model = payload.base_model.strip() or None if payload.base_model is not None else None
    try:
        if (root / "projects" / slug).exists():
            raise FtwError(
                f"工程已存在：{slug}", code=EXIT_CONCURRENT, hint="换一个工程名，或先归档旧工程"
            )
        workspace.new_project(
            root,
            slug,
            goal,
            base_model,
            options=workspace.NewProjectOptions(
                method=payload.method,
                auto_method=(payload.method is None),
                display_name=display_name,
            ),
        )
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, slug)
    return JSONResponse(
        status_code=201,
        content={
            "project": spec_payload(root, slug),
            "replayed": False,
            "cli": f"ftflow new {slug}",
        },
    )


def _create_project_response(
    ctx: AppContext, request: Request, payload: CreateProjectRequest
) -> JSONResponse:
    """创建工程并处理自动 slug 派生与幂等键绑定。"""
    root = ctx.root
    parsed = _parse_create_request(payload, request)
    if isinstance(parsed, JSONResponse):
        return parsed
    _, _, scope = parsed
    key = idempotency_key(request)
    fingerprint = jobs.request_fingerprint(payload.model_dump())
    found, bound_name = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
    if found and bound_name is not None:
        resolved = str(bound_name)
        return JSONResponse(
            status_code=201,
            content={
                "project": spec_payload(root, resolved),
                "replayed": True,
                "cli": f"ftflow new {resolved}",
            },
        )
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    return _execute_create_project(ctx, request, payload, parsed)


def _checked_eval_project_path(root: Path, name: str) -> Path:
    project_dir(root, name)
    proj_path = root / "projects" / name
    paths.assert_no_symlink_chain(proj_path, root)
    return proj_path


def _validate_eval_adapter(proj_path: Path, adapter_arg: str) -> None:
    if not adapter_arg:
        return
    if "\x00" in adapter_arg:
        raise FtwError(
            "adapter 路径包含非法空字节",
            code=EXIT_CONFIG,
            hint="adapter 必须是当前工程内的相对路径",
        )
    adapter_rel = Path(adapter_arg)
    if adapter_rel.is_absolute() or ".." in adapter_rel.parts:
        raise FtwError(
            f"adapter 路径越出工程目录：{adapter_arg}",
            code=EXIT_CONFIG,
            hint="adapter 必须是当前工程内的相对路径",
        )
    target = proj_path / adapter_rel
    resolved = paths.assert_no_symlink_chain(target, proj_path)
    cfg = target / "adapter_config.json"
    paths.assert_no_symlink_chain(cfg, proj_path)
    if not resolved.is_dir() or not cfg.is_file():
        raise FtwError(
            f"adapter 目录缺少有效 adapter_config.json：{adapter_arg}",
            code=EXIT_CONFIG,
            hint="请选择包含 adapter_config.json 的实验目录",
        )


def _start_eval_job(
    root: Path, name: str, proj_path: Path, req: EvalRequest
) -> jobs.Job:
    report = audit.audit_overlaps(proj_path, require_splits=True)
    leakage_path = proj_path / "reports" / "leakage.json"
    paths.assert_no_symlink_chain(leakage_path.parent, root)
    paths.assert_no_symlink_chain(leakage_path, root)
    leakage_path.parent.mkdir(parents=True, exist_ok=True)
    leakage_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not report["ok"]:
        raise FtwError(
            str(report["message"]),
            code=int(report.get("exit_code", EXIT_LEAK)),
            hint="先修复数据分片重叠或缺失再运行评测",
        )
    adapter_arg = req.adapter.strip()
    _validate_eval_adapter(proj_path, adapter_arg)
    kind, command, argv = runner.describe_eval(
        proj_path, adapter=adapter_arg, max_new_tokens=req.max_new_tokens
    )
    return service.start_detached(root, name, kind, command, argv=argv)


def _judge_compact_ref(report: dict[str, Any], audit_ref: str) -> dict[str, Any]:
    return {
        "ref": eval_report.EVAL_JUDGE_REL_PATH,
        "status": report["status"],
        "provider": report["provider"],
        "model": report["model"],
        "blind": report["blind"],
        "dual_order": report.get("dual_order", False),
        "seed": report["seed"],
        "judged_count": report["judged_count"],
        "failed_count": report["failed_count"],
        "wins": report["wins"],
        "position_consistency_rate": report.get("position_consistency_rate"),
        "inconsistent_count": report.get("inconsistent_count", 0),
        "self_preference_warning": report.get("self_preference_warning"),
        "stopped_reason": report["stopped_reason"],
        "audit_ref": audit_ref,
    }


def _judge_response(
    root: Path,
    request: Request,
    compact: dict[str, Any],
    *,
    replayed: bool,
    report: dict[str, Any] | None = None,
) -> JSONResponse:
    if int(compact.get("judged_count", 0)) > 0:
        content: dict[str, Any] = {**compact, "replayed": replayed}
        if report is not None:
            content["report"] = report
        return JSONResponse(status_code=200, content=scrub_obj(root, content))
    body = problem_body(
        502,
        f"LLM Judge 全部样本评测失败（{compact.get('failed_count', 0)} 条）",
        request.url.path,
    )
    body.update({**compact, "replayed": replayed})
    return JSONResponse(
        status_code=502, content=scrub_obj(root, body), media_type=PROBLEM_MEDIA_TYPE
    )


def _replay_or_claim_judge(
    root: Path, request: Request, scope: str, req: EvalJudgeRequest
) -> tuple[str, JSONResponse | None]:
    key = idempotency_key(request)
    fingerprint = jobs.request_fingerprint(req.model_dump())
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
    if found and bound is not None:
        try:
            cached = json.loads(bound)
        except ValueError:
            cached = {"ref": eval_report.EVAL_JUDGE_REL_PATH, "status": "failed", "judged_count": 0}
        if not isinstance(cached, dict):
            cached = {"ref": eval_report.EVAL_JUDGE_REL_PATH, "status": "failed", "judged_count": 0}
        return key, _judge_response(root, request, cached, replayed=True)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
        return key, problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    return key, None


def _execute_eval_judge(
    root: Path, name: str, proj_path: Path, req: EvalJudgeRequest
) -> tuple[dict[str, Any], dict[str, Any]]:
    audit_path = root / "agent" / "audit" / f"{name}.jsonl"
    paths.assert_no_symlink_chain(audit_path.parent, root)
    paths.assert_no_symlink_chain(audit_path, root)
    opts = eval_report.JudgeRunOptions(
        confirm=req.confirm,
        max_samples=req.max_samples,
        blind=req.blind,
        dual_order=req.dual_order,
    )
    report = eval_report.run_eval_judge(root, proj_path, opts=opts)
    audit_record = scrub_obj(
        root,
        {
            "action": "eval.judge",
            "actor": "web",
            "max_samples": req.max_samples,
            "blind": req.blind,
            "dual_order": req.dual_order,
            "provider": report["provider"],
            "model": report["model"],
            "status": report["status"],
            "judged_count": report["judged_count"],
            "failed_count": report["failed_count"],
            "stopped_reason": report["stopped_reason"],
            "report_ref": eval_report.EVAL_JUDGE_REL_PATH,
        },
    )
    audit_ref = lifecycle.append_project_audit(root, name, audit_record)
    compact = scrub_obj(root, _judge_compact_ref(report, audit_ref))
    return compact, scrub_obj(root, report)


def build_router(ctx: AppContext) -> APIRouter:
    """装配健康检查、工程、任务、选型、启停与蒸馏路由。"""
    root = ctx.root
    router = APIRouter()

    @router.get(f"{API_PREFIX}/health")
    def health() -> dict[str, Any]:
        """探活。配了 token 时只给工作区名，不给绝对路径。"""
        return {
            "ok": True,
            "version": __version__,
            "root": root.name if ctx.guarded else str(root),
            "auth_required": ctx.guarded,
        }

    @router.get(f"{API_PREFIX}/projects")
    def list_projects(
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
        cursor: str | None = None,
        sort: str = "name",
        valid: bool | None = None,
    ) -> dict[str, Any]:
        """工程摘要列表：cursor 分页，排序字段走白名单，只回摘要不回完整 Spec。"""
        if sort not in SORT_FIELDS:
            raise HTTPException(status_code=400, detail=f"不支持的排序字段：{sort}")
        names = project_names(root)
        names = sorted(names, reverse=True) if sort == "-name" else names
        if valid is not None:
            names = [name for name in names if project_summary(root, name)["valid"] is valid]
        start = 0
        if cursor:
            anchor = decode_cursor(cursor)
            if anchor not in names:
                raise HTTPException(status_code=400, detail="cursor 无效或已过期")
            start = names.index(anchor) + 1
        window = names[start : start + limit]
        summaries = cap_bytes([project_summary(root, name) for name in window])
        more = len(summaries) < len(window) or start + len(window) < len(names)
        next_cursor = encode_cursor(window[len(summaries) - 1]) if summaries and more else None
        return {
            "projects": summaries,
            "count": len(summaries),
            "total": len(names),
            "next_cursor": next_cursor,
        }

    @router.post(f"{API_PREFIX}/projects", status_code=201)
    def create_project(payload: CreateProjectRequest, request: Request) -> JSONResponse:
        """Web 零代码新建工程（ADR-0022 §1 / ADR-0025）：与 `ftflow new` 同源。"""
        return _create_project_response(ctx, request, payload)

    @router.get(f"{API_PREFIX}/projects/{{name}}")
    def project(name: str) -> dict[str, Any]:
        """单个工程详情：完整 Spec + 校验错误。"""
        return spec_payload(root, name)

    @router.get(f"{API_PREFIX}/projects/{{name}}/jobs")
    def project_jobs(
        name: str,
        limit: Annotated[int, Query(ge=1, le=MAX_JOBS)] = MAX_JOBS,
    ) -> dict[str, Any]:
        """该工程的任务：过滤下推到 core.jobs，老任务不会被别的工程挤掉。"""
        project_dir(root, name)
        rows = read_jobs(root, name, limit)
        return {"jobs": rows, "count": len(rows)}

    @router.get(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}")
    def project_job(name: str, job_id: str) -> dict[str, Any]:
        """单个任务详情：进度指标、扩展曲线、健康解读、报错与待审批记录。"""
        project_dir(root, name)
        row = read_job(root, name, job_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"job 不存在：{job_id}")
        row["series"] = runner.job_series(root, metric_source(name, row))
        row["health"] = compute_job_health(root, name, row)
        row["error_report"] = _read_job_error_report(root, name, row)
        row["pending_approval"] = _read_job_pending_approval(root, name, row)
        return row

    @router.get(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}/logs")
    def project_job_logs(name: str, job_id: str, request: Request) -> StreamingResponse:
        """SSE 实时日志（US-UI-004）：增量追加，任务终态后收流。"""
        project_dir(root, name)
        row = job_payload(root, name, job_id)
        log_path = _safe_log_path(root, row.get("log_path"), project=name)
        return StreamingResponse(
            stream_log(root, job_id, log_path, request=request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}/logs/download")
    def project_job_logs_download(name: str, job_id: str) -> StreamingResponse:
        """鉴权流式下载脱敏日志：先拒绝对路径与软链逃逸，再逐行擦除路径与密钥。"""
        project_dir(root, name)
        row = job_payload(root, name, job_id)
        log_path = _validated_download_log_path(root, row.get("log_path"), project=name)
        filename = _safe_download_filename(job_id)
        return StreamingResponse(
            _iter_scrubbed_log(root, log_path),
            media_type="text/plain; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    @router.get(f"{API_PREFIX}/models/catalog")
    def models_catalog(
        request: Request,
        series: str | None = None,
        tier: str | None = None,
        q: Annotated[str, Query(max_length=128)] = "",
        target: str = "local",
    ) -> JSONResponse:
        """五系列模型目录：按硬件预算与本地缓存状态实时装配。"""
        try:
            profile = hardware.profile(target, root)
        except FtwError as exc:
            return target_failure(root, request, exc)
        budget = selector.budget_gb(profile)
        needle = q.strip().casefold()
        series_key = series.strip().casefold() if series else ""
        tier_key = tier.strip().casefold() if tier else ""
        items: list[dict[str, Any]] = []
        for entry in selector.MODEL_CATALOG:
            if series_key and entry.series.casefold() != series_key:
                continue
            if tier_key and entry.tier.casefold() != tier_key:
                continue
            if needle and needle not in (
                f"{entry.id} {entry.hf_id or ''} {entry.family} {entry.summary}".casefold()
            ):
                continue
            items.append(_catalog_item_payload(root, entry, profile, budget))
        return JSONResponse(
            status_code=200,
            content={
                "models": items,
                "series": list(selector.CATALOG_SERIES),
                "budget_gb": round(budget, 1) if budget is not None else None,
                "accelerator": profile.accelerator,
                "target": target,
            },
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/recommend")
    def project_recommend(
        name: str, request: Request, target: str | None = None
    ) -> JSONResponse:
        """硬件感知选型（00-overview §4.3、03-selector §4/§5）：只读 dry-run。"""
        if "apply" in request.query_params:
            raise HTTPException(
                status_code=422,
                detail="GET 不再应用推荐；改用 POST /api/projects/{name}/recommend/apply",
            )
        proj_dir = project_dir(root, name)
        try:
            chosen = generator.recommend_target(proj_dir, target)
            profile = hardware.profile(chosen, root)
            recommendation = generator.project_recommendation(proj_dir, profile)
        except FtwError as exc:
            return target_failure(root, request, exc)
        payload: dict[str, Any] = {
            "project": name,
            "target": chosen,
            "applied": False,
            **recommendation.model_dump(mode="json"),
            "spec_diff": None,
            **_enrich_recommend_payload(root, proj_dir, profile, recommendation),
        }
        generator.save_recommend_card(root, name, payload)
        return JSONResponse(status_code=200, content=payload)

    @router.put(f"{API_PREFIX}/projects/{{name}}/config")
    def update_project_config(
        name: str,
        payload: ConfigUpdateRequest,
        request: Request,
        target: str | None = None,
    ) -> JSONResponse:
        """漂移安全的可视化配置写回：双锁内检测漂移并原子重渲染双配方。"""
        return _update_project_config_response(root, name, payload, request, target)

    @router.post(f"{API_PREFIX}/projects/{{name}}/recommend/apply")
    def project_recommend_apply(
        name: str, request: Request, target: str | None = None
    ) -> JSONResponse:
        """把主推荐写进 Spec（L3 确认后的落盘半边，03-selector §5），带完整幂等生命周期。"""
        proj_dir = project_dir(root, name)
        scope = f"recommend:apply:{name}"
        key, replay = _replay_or_claim_config(
            root, request, scope, {"name": name, "target": target}
        )
        if replay is not None:
            return replay
        try:
            chosen = generator.recommend_target(proj_dir, target)
            profile = hardware.profile(chosen, root)
            recommendation = generator.project_recommendation(proj_dir, profile)
            if not recommendation.choices:
                raise FtwError(
                    "没有可写入的主推荐（task 不受支持或候选都放不下）",
                    code=EXIT_CONFIG,
                    hint="先换 target 或调整数据规模，再应用推荐",
                )
            diff = generator.apply_recommendation(proj_dir, recommendation.choices[0], chosen)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return target_failure(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        payload: dict[str, Any] = {
            "project": name,
            "target": chosen,
            "applied": True,
            **recommendation.model_dump(mode="json"),
            "spec_diff": diff,
        }
        try:
            generator.save_recommend_card(root, name, payload)
            jobs.idempotency_bind(root, scope, key, json.dumps(payload, ensure_ascii=False))
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        return JSONResponse(status_code=200, content=payload)

    @router.post(f"{API_PREFIX}/projects/{{name}}/runs", status_code=202)
    def start_run(name: str, payload: RunRequest, request: Request) -> JSONResponse:
        """一键启动（US-UI-004）：命令与 CLI 同源，同键重放返回同一个任务。"""
        proj_dir = project_dir(root, name)
        if payload.kind not in RUN_KINDS:
            raise HTTPException(
                status_code=422,
                detail=f"不支持的 kind：{payload.kind}（可选 {' / '.join(RUN_KINDS)}）",
            )
        key = idempotency_key(request)
        scope = f"run:{name}:{payload.kind}"
        fingerprint = jobs.request_fingerprint(payload.model_dump())
        found, job_id = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and job_id is not None:
            return JSONResponse(
                status_code=200,
                content={
                    "job": job_payload(root, name, job_id),
                    "replayed": True,
                    "cli": run_cli(name, payload.kind),
                },
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            if payload.kind == "train":
                kind, command, argv = runner.describe_train(proj_dir)
            else:
                blocked = _prebuild_readiness_error(proj_dir, request)
                if blocked is not None:
                    jobs.idempotency_release(root, scope, key)
                    return blocked
                kind, command, argv = runner.describe_build(proj_dir, payload.container)
            job = service.start_detached(root, name, kind, command, argv=argv)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, job.id)
        return JSONResponse(
            status_code=202,
            content={
                "job": job.to_dict(),
                "replayed": False,
                "command": command,
                "cli": run_cli(name, payload.kind),
            },
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/adapters")
    def list_adapters(name: str, request: Request) -> JSONResponse:
        """枚举工程下有效 adapter 目录（降序、校验 adapter_config.json 与无软链逃逸）。"""
        try:
            proj_path = _checked_eval_project_path(root, name)
            adapters = runner.list_adapters(proj_path)
            newest = adapters[0]["path"] if adapters else None
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return JSONResponse(status_code=200, content={"adapters": adapters, "newest": newest})

    @router.post(f"{API_PREFIX}/projects/{{name}}/eval", status_code=202)
    def start_eval(
        name: str,
        request: Request,
        payload: EvalRequest | None = None,
    ) -> JSONResponse:
        """触发基座 vs adapter 评测（ADR-0022 §4 / ADR-0028）：前置 R2 审计与 adapter 校验。"""
        try:
            proj_path = _checked_eval_project_path(root, name)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        req = payload or EvalRequest()
        key = idempotency_key(request)
        scope = f"eval:{name}"
        fingerprint = jobs.request_fingerprint(req.model_dump())
        found, job_id = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and job_id is not None:
            return JSONResponse(
                status_code=200,
                content={
                    "job": job_payload(root, name, job_id),
                    "replayed": True,
                    "cli": f"ftflow eval {name}",
                },
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            job = _start_eval_job(root, name, proj_path, req)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, job.id)
        return JSONResponse(
            status_code=202,
            content={"job": job.to_dict(), "replayed": False, "cli": f"ftflow eval {name}"},
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/eval/judge")
    def eval_judge(
        name: str,
        request: Request,
        payload: EvalJudgeRequest | None = None,
    ) -> JSONResponse:
        """平台侧 LLM Judge：dry_run 免幂等键预估；执行需 confirm=true 并记 R4 审计。"""
        try:
            proj_path = _checked_eval_project_path(root, name)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        req = payload or EvalJudgeRequest()
        if req.dry_run:
            try:
                plan = eval_report.plan_eval_judge(
                    root,
                    proj_path,
                    max_samples=req.max_samples,
                    blind=req.blind,
                    dual_order=req.dual_order,
                )
            except FtwError as exc:
                return ftw_problem_response(root, request, exc)
            return JSONResponse(status_code=200, content=scrub_obj(root, plan))
        scope = f"eval_judge:{name}"
        key, replay = _replay_or_claim_judge(root, request, scope, req)
        if replay is not None:
            return replay
        try:
            compact, report = _execute_eval_judge(root, name, proj_path, req)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, json.dumps(compact, ensure_ascii=False))
        return _judge_response(root, request, compact, replayed=False, report=report)

    @router.post(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}/stop")
    def stop_job(
        name: str, job_id: str, request: Request, grace: Annotated[int, Query(ge=0, le=30)] = 5
    ) -> JSONResponse:
        """停止任务（US-UI-004）：远端任务分流 dispatch.stop_remote，本机走 service.stop_job。"""
        proj_dir = project_dir(root, name)
        job = jobs.get_project_job(root, name, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"job 不存在：{job_id}")
        key = idempotency_key(request)
        scope = f"stop:{job_id}"
        fingerprint = jobs.request_fingerprint(
            {"name": name, "job_id": job_id, "grace": grace}
        )
        found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and bound is not None:
            current = jobs.get_project_job(root, name, job_id)
            return JSONResponse(
                status_code=200,
                content={
                    "ok": True,
                    "job_id": job_id,
                    "status": current.status if current else "cancelled",
                    "replayed": True,
                    "cli": f"ftflow stop {job_id}",
                },
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            if service.is_remote_job(job):
                alias = dispatch.alias_of(proj_dir, job)
                result = dict(dispatch.stop_remote(root, alias, job_id))
                result.setdefault("status", "cancelled")
            else:
                result = service.stop_job(root, job_id, grace_s=grace)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, job_id)
        body = {"ok": True, "replayed": False, "cli": f"ftflow stop {job_id}", **result}
        return JSONResponse(status_code=200, content=body)

    @router.get(f"{API_PREFIX}/projects/{{name}}/distill")
    def distill_status(name: str, request: Request) -> JSONResponse:
        """蒸馏进度：只读 trace 与缓存，不发网络请求。"""
        proj_dir = project_dir(root, name)
        try:
            payload = distill.status(proj_dir)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        payload["cli"] = f"ftflow distill status {name}"
        return JSONResponse(status_code=200, content=payload)

    @router.post(f"{API_PREFIX}/projects/{{name}}/distill/plan")
    def distill_plan(
        name: str, payload: DistillPlanRequest, request: Request
    ) -> JSONResponse:
        """成本预估：不调教师 API，预算超限也如实返回。"""
        proj_dir = project_dir(root, name)
        try:
            plan = distill.estimate(proj_dir, payload.tokens_per_sample)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        body = asdict(plan)
        body["assumptions"] = list(plan.assumptions)
        body["cli"] = (
            f"ftflow distill plan {name} --tokens-per-sample {payload.tokens_per_sample}"
        )
        return JSONResponse(status_code=200, content=body)

    @router.post(f"{API_PREFIX}/projects/{{name}}/distill/run", status_code=202)
    def distill_run(
        name: str, payload: DistillRunRequest, request: Request
    ) -> JSONResponse:
        """开始合成：与 `ftflow distill run` 同源，同键重放同一任务。"""
        proj_dir = project_dir(root, name)
        key = idempotency_key(request)
        scope = f"distill:{name}"
        fingerprint = jobs.request_fingerprint(payload.model_dump())
        found, job_id = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and job_id is not None:
            return JSONResponse(
                status_code=200,
                content={
                    "job": job_payload(root, name, job_id),
                    "replayed": True,
                    "cli": f"ftflow distill run {name}",
                },
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            kind, command, argv = runner.describe_distill(
                proj_dir,
                limit=payload.limit,
                concurrency=payload.concurrency,
                approve=payload.approve,
            )
            job = service.start_detached(root, name, kind, command, argv=argv)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, job.id)
        return JSONResponse(
            status_code=202,
            content={
                "job": job.to_dict(),
                "replayed": False,
                "command": command,
                "cli": f"ftflow distill run {name}",
            },
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/distill/traces")
    def distill_traces(
        name: str,
        source: Annotated[str, Query(pattern="^(raw|summary|none)?$")] = "",
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> dict[str, Any]:
        """trace 表：按 raw / summary / none 过滤（US-UI-003）。"""
        proj_dir = project_dir(root, name)
        rows = distill.traces(proj_dir, source=source, limit=limit)
        return {"traces": rows, "count": len(rows)}

    return router
