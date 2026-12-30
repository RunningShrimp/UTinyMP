"""工程、任务、日志流、选型推荐、运行控制与蒸馏子路由。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ftflow import __version__
from ftflow.api import _routes_projects_jobs as _jobs_helpers
from ftflow.api._routes_projects_eval import (
    ConfigUpdateRequest as ConfigUpdateRequest,
)
from ftflow.api._routes_projects_eval import (
    EfficiencyPatch as EfficiencyPatch,
)
from ftflow.api._routes_projects_eval import (
    EvalJudgeRequest as EvalJudgeRequest,
)
from ftflow.api._routes_projects_eval import (
    EvalRequest as EvalRequest,
)
from ftflow.api._routes_projects_eval import (
    _catalog_item_payload as _catalog_item_payload,
)
from ftflow.api._routes_projects_eval import (
    register_eval_routes,
)
from ftflow.api._routes_projects_jobs import (
    MAX_LOG_LINE_CHARS as MAX_LOG_LINE_CHARS,
)
from ftflow.api._routes_projects_jobs import (
    _health_status_summary as _health_status_summary,
)
from ftflow.api._routes_projects_jobs import (
    _iter_scrubbed_log as _iter_scrubbed_log,
)
from ftflow.api._routes_projects_jobs import (
    _job_status as _job_status,
)
from ftflow.api._routes_projects_jobs import (
    _read_job_error_report as _read_job_error_report,
)
from ftflow.api._routes_projects_jobs import (
    _read_job_pending_approval as _read_job_pending_approval,
)
from ftflow.api._routes_projects_jobs import (
    _resolve_allowed_log as _resolve_allowed_log,
)
from ftflow.api._routes_projects_jobs import (
    _safe_download_filename as _safe_download_filename,
)
from ftflow.api._routes_projects_jobs import (
    _safe_log_path as _safe_log_path,
)
from ftflow.api._routes_projects_jobs import (
    _safe_run_dir as _safe_run_dir,
)
from ftflow.api._routes_projects_jobs import (
    _safe_run_file as _safe_run_file,
)
from ftflow.api._routes_projects_jobs import (
    _sanitize_json_value as _sanitize_json_value,
)
from ftflow.api._routes_projects_jobs import (
    _validate_log_path as _validate_log_path,
)
from ftflow.api._routes_projects_jobs import (
    _validated_download_log_path as _validated_download_log_path,
)
from ftflow.api._routes_projects_jobs import (
    compute_job_health as compute_job_health,
)
from ftflow.api.common import (
    API_PREFIX,
    DEFAULT_PAGE_SIZE,
    MAX_JOBS,
    MAX_PAGE_SIZE,
    PROBLEM_MEDIA_TYPE,
    RUN_KINDS,
    SORT_FIELDS,
    AppContext,
    cap_bytes,
    decode_cursor,
    encode_cursor,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    job_payload,
    metric_source,
    problem_body,
    problem_response,
    project_dir,
    project_names,
    project_summary,
    read_job,
    read_jobs,
    run_cli,
    spec_payload,
    target_failure,
)
from ftflow.core import (
    hardware,
    importer,
    jobs,
    lifecycle,
    logs,
    runner,
    selector,
    workspace,
)
from ftflow.core.errors import (
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_QUALITY_GATE,
    FtwError,
)
from ftflow.deploy import dispatch
from ftflow.runtime import distill
from ftflow.supervisor import service


class CreateProjectRequest(BaseModel):
    """Web 零代码新建工程（ADR-0022 §1 / ADR-0025）。"""

    name: str | None = None
    display_name: str | None = Field(default=None, max_length=80)
    goal: str | None = Field(default=None, max_length=500)
    base_model: str | None = Field(default=None, max_length=256)
    task: Literal["sft"] = "sft"
    method: Literal["lora", "qlora", "full"] | None = None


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


async def stream_log(
    root: Path,
    job_id: str,
    log_path: Path,
    request: Request | None = None,
) -> AsyncIterator[str]:
    """SSE 日志流薄包装：实时读取本模块 logs.read_new 以保留 monkeypatch 目标。"""
    async for frame in _jobs_helpers.stream_log(
        root, job_id, log_path, request, read_new=logs.read_new
    ):
        yield frame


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

    register_eval_routes(router, root)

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
