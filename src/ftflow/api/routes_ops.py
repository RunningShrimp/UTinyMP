"""执行域子路由（11d）：Job 信号事件流、白名单外自愈审批决策与部署编排。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ftflow import __version__
from ftflow.api.common import (
    API_PREFIX,
    JOB_TERMINAL_EVENTS,
    LOG_PING_SECONDS,
    LOG_POLL_SECONDS,
    PROBLEM_MEDIA_TYPE,
    AppContext,
    data_problem,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    job_payload,
    problem_body,
    problem_response,
    project_dir,
    resolve_job_target_alias,
    scrub,
    scrub_obj,
    sse_frame,
    target_failure,
)
from ftflow.api.routes_projects import (
    _safe_run_dir,
    _safe_run_file,
    _sanitize_json_value,
)
from ftflow.core import autoresearch, hardware, jobs, locks, pipelines, runner
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_INTERNAL,
    EXIT_REMOTE_UNREACHABLE,
    EXIT_REMOTE_VERIFY,
    FtwError,
    IdempotencyConflictError,
)
from ftflow.deploy import dispatch, orchestrate
from ftflow.supervisor import monitor, recovery, service

DESKTOP_ACTIVE_JOBS_LIMIT = 20
DESKTOP_R1_NOTICE = (
    "退出桌面窗口仅关闭本地 Web 控制面，后台正在运行的训练/评测任务不受影响（R1）。"
)


class HealDecisionRequest(BaseModel):
    """白名单外自愈的审批决策体（05-ops §4 L3；REQ-OPS-002 / REQ-RUN-103）。"""

    approved: bool
    note: str | None = None
    option_id: str | None = None
    rerun: bool = False


class DeployRequest(BaseModel):
    """部署编排入口的请求体（05-ops §2；REQ-OPS-005）。"""

    target: str = "local"
    unit: str = Field(default="auto", pattern="^(auto|systemd|nohup)$")


class PipelineCreateRequest(BaseModel):
    """创建持久化流水线请求体（ADR-0027 / REQ-RUN-101）。"""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["build", "recommend"] = "build"
    target: str = Field(default="local", min_length=1, max_length=64)

    @field_validator("target")
    @classmethod
    def _strip_target(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("target 不能为空白")
        if cleaned.lower() == "local":
            return "local"
        return cleaned


def _job_frame(event: str, seq: int, data: dict[str, Any]) -> str:
    return f"event: {event}\nid: {seq}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _collect_job_signals(root: Path, job_id: str, last_id: int) -> tuple[str, bool, int]:
    rows = monitor.read_signals(root, job_id)
    rows = [row for row in rows if int(row.get("seq", 0)) > last_id]
    if not rows:
        return "", False, last_id
    text = "".join(_job_frame(str(row["event"]), int(row["seq"]), row) for row in rows)
    terminal = any(str(row["event"]) in JOB_TERMINAL_EVENTS for row in rows)
    return text, terminal, int(rows[-1]["seq"])


async def stream_job_signals(
    root: Path,
    name: str,
    job_id: str,
    last_id: int,
    request: Request | None = None,
) -> AsyncIterator[str]:
    """Job 信号流（05 §3.2）：线程池读状态 + 0.5s 轮询休眠 + 终态立即收流。"""
    last_ping = time.monotonic()
    while True:
        if request is not None and await request.is_disconnected():
            return
        try:
            text, terminal, last_id = await asyncio.to_thread(
                _collect_job_signals, root, job_id, last_id
            )
        except Exception as exc:  # 读取失败也要让前端看见，不能无声断流
            yield sse_frame({"type": "error", "message": scrub(root, str(exc))})
            return
        if text:
            yield text
            last_ping = time.monotonic()
            if terminal:
                return
            continue
        job = await asyncio.to_thread(jobs.get_project_job, root, name, job_id)
        if job is None or job.status in jobs.TERMINAL_STATUSES:
            return  # 任务不存在或已落终态且无新信号：立即收流，防止死循环
        if time.monotonic() - last_ping >= LOG_PING_SECONDS:
            yield ": ping\n\n"
            last_ping = time.monotonic()
        await asyncio.sleep(LOG_POLL_SECONDS)


def build_router(ctx: AppContext) -> APIRouter:
    """装配执行域（signals SSE、heal/decision、deploy）路由。"""
    root = ctx.root
    router = APIRouter()

    @router.get(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}/events")
    def job_events_gateway(
        name: str,
        job_id: str,
        request: Request,
        last_event_id: Annotated[str, Query(pattern=r"^\d*$")] = "",
    ) -> StreamingResponse:
        """Job 信号流：支持 Last-Event-ID 头与 last_event_id 查询参数（头优先）。"""
        project_dir(root, name)
        job_payload(root, name, job_id)
        header = request.headers.get("last-event-id", "").strip()
        raw = header or last_event_id.strip()
        try:
            cursor = int(raw) if raw else 0
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Last-Event-ID 必须是数字") from exc
        return StreamingResponse(
            stream_job_signals(root, name, job_id, max(0, cursor), request=request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}/recovery")
    def get_job_recovery(name: str, job_id: str, request: Request) -> JSONResponse:
        """只读自愈状态：待审批卡、历史尝试、OOM 自愈计数与目标硬件 accelerator。"""
        return _handle_get_recovery(root, name, job_id, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}/heal/decision")
    def heal_decision(
        name: str, job_id: str, payload: HealDecisionRequest, request: Request
    ) -> JSONResponse:
        """白名单外自愈审批决策（05-ops §4 L3）：边界校验 + 完整幂等生命周期 + 可选重跑。"""
        return _handle_heal_decision(ctx, name, job_id, payload, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/deploy", status_code=202)
    def deploy_project(name: str, payload: DeployRequest, request: Request) -> JSONResponse:
        """部署编排入口（05-ops §2）：复用 PreflightFailedError.checks，不重复跑预检。"""
        project_dir(root, name)
        key = idempotency_key(request)
        try:
            result = orchestrate.deploy(
                root,
                name,
                payload.target,
                executors=ctx.executors,
                idempotency_key=key or None,
            )
        except IdempotencyConflictError as exc:
            return data_problem(root, request, exc)
        except FtwError as exc:
            code = getattr(exc, "code", 2)
            if code == runner.PREFLIGHT_EXIT:
                checks = getattr(exc, "checks", None)
                if checks is None:
                    checks = [
                        asdict(check)
                        for check in orchestrate.preflight_deploy(root, name, payload.target)
                    ]
                body = problem_body(
                    422,
                    scrub(root, str(exc)),
                    str(request.url.path),
                    title="部署预检未过",
                    code=code,
                )
                body["checks"] = checks
                if exc.hint:
                    body["hint"] = exc.hint
                return JSONResponse(
                    status_code=422, content=scrub_obj(root, body), media_type=PROBLEM_MEDIA_TYPE
                )
            if code in (EXIT_REMOTE_UNREACHABLE, EXIT_REMOTE_VERIFY):
                return target_failure(root, request, exc)
            return data_problem(root, request, exc)
        result["cli"] = f"ftflow train {name} --target {payload.target}"
        return JSONResponse(status_code=202, content=scrub_obj(root, result))

    @router.post(f"{API_PREFIX}/projects/{{name}}/pipelines", status_code=202)
    def create_pipeline_route(
        name: str, payload: PipelineCreateRequest, request: Request
    ) -> JSONResponse:
        """创建持久化流水线（仅在 DB 校验/插入期间持 project_lock，零执行器调用）。"""
        return _handle_create_pipeline(root, name, payload, request)

    @router.get(f"{API_PREFIX}/projects/{{name}}/pipelines")
    def list_pipelines_route(
        name: str, limit: Annotated[int, Query(ge=1, le=100)] = 20
    ) -> JSONResponse:
        project_dir(root, name)
        items = pipelines.list_pipelines(root, name, limit=limit)
        rows = [scrub_obj(root, item.to_dict()) for item in items]
        return JSONResponse(status_code=200, content={"pipelines": rows, "count": len(rows)})

    @router.get(f"{API_PREFIX}/projects/{{name}}/pipelines/{{pipeline_id}}")
    def get_pipeline_route(name: str, pipeline_id: str, request: Request) -> JSONResponse:
        project_dir(root, name)
        record = pipelines.get_pipeline(root, name, pipeline_id)
        if record is None:
            return problem_response(request, 404, f"流水线不存在：{pipeline_id}")
        payload = {"pipeline": scrub_obj(root, record.to_dict())}
        return JSONResponse(status_code=200, content=payload)

    @router.post(f"{API_PREFIX}/projects/{{name}}/pipelines/{{pipeline_id}}/cancel")
    def cancel_pipeline_route(name: str, pipeline_id: str, request: Request) -> JSONResponse:
        """取消流水线（R1：只清租约与状态，绝不停止已在跑后台任务）。"""
        return _handle_cancel_pipeline(root, name, pipeline_id, request)

    @router.get(f"{API_PREFIX}/desktop/status")
    def desktop_status() -> JSONResponse:
        """桌面壳只读状态接口（受 Bearer 中间件保护）。"""
        return _handle_desktop_status(root)

    _register_autoresearch_routes(router, root)
    return router


def _handle_desktop_status(root: Path) -> JSONResponse:
    """返回桌面壳只读状态快照（在跑任务最多返回 20 条，含 R1 安全退出说明）。"""
    active = jobs.active_jobs(root)
    summary = [
        {
            "id": job.id,
            "project": job.project,
            "kind": job.kind,
            "status": job.status,
        }
        for job in active[:DESKTOP_ACTIVE_JOBS_LIMIT]
    ]
    return JSONResponse(
        status_code=200,
        content=scrub_obj(
            root,
            {
                "ok": True,
                "version": __version__,
                "active_jobs_count": len(active),
                "active_jobs": summary,
                "r1_safe_quit": True,
                "r1_notice": DESKTOP_R1_NOTICE,
            },
        ),
    )


def _replay_pipeline_response(
    root: Path, request: Request, name: str, bound: str
) -> JSONResponse:
    existing = pipelines.get_pipeline(root, name, bound)
    if existing is None:
        return problem_response(request, 404, f"流水线不存在：{bound}")
    return JSONResponse(
        status_code=200,
        content={"pipeline": scrub_obj(root, existing.to_dict()), "replayed": True},
    )


def _handle_create_pipeline(
    root: Path, name: str, payload: PipelineCreateRequest, request: Request
) -> JSONResponse:
    project_dir(root, name)
    key = idempotency_key(request)
    scope = f"pipeline:start:{name}"
    fp = jobs.request_fingerprint({"project": name, "mode": payload.mode, "target": payload.target})
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound is not None:
        return _replay_pipeline_response(root, request, name, bound)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        with locks.acquire(root, (runner.project_lock(name),)):
            if not (root / "projects" / name / "project.yaml").is_file():
                jobs.idempotency_release(root, scope, key)
                return problem_response(request, 404, f"工程不存在：{name}")
            record = pipelines.create_pipeline(
                root, name, mode=payload.mode, target=payload.target
            )
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return data_problem(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, record.id)
    return JSONResponse(
        status_code=202,
        content={"pipeline": scrub_obj(root, record.to_dict()), "replayed": False},
    )


def _handle_cancel_pipeline(
    root: Path, name: str, pipeline_id: str, request: Request
) -> JSONResponse:
    project_dir(root, name)
    key = idempotency_key(request)
    scope = f"pipeline_cancel:{pipeline_id}"
    fp = jobs.request_fingerprint({"project": name, "pipeline_id": pipeline_id, "action": "cancel"})
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound is not None:
        return _replay_pipeline_response(root, request, name, bound)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        record = pipelines.cancel_pipeline(root, name, pipeline_id)
    except pipelines.PipelineNotFoundError as exc:
        jobs.idempotency_release(root, scope, key)
        return problem_response(request, 404, scrub(root, exc.message), code=exc.code)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return data_problem(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, record.id)
    return JSONResponse(
        status_code=200,
        content={"pipeline": scrub_obj(root, record.to_dict()), "replayed": False},
    )


REMOTE_METADATA_FILE = "remote.json"


def _resolve_job_accelerator(proj_dir: Path, job: jobs.Job) -> str | None:
    """解析任务真实目标硬件 accelerator；远端解析失败返回 None（绝不回退 local）。"""
    alias = resolve_job_target_alias(proj_dir, job)
    if alias is None:
        return None
    try:
        profile = hardware.load_cached(alias)
    except (FtwError, OSError):
        return None
    return profile.accelerator if profile is not None else None


def _resolve_safe_job_accelerator(
    root: Path, proj_dir: Path, job: jobs.Job, safe_dir: Path | None
) -> str | None:
    """仅在 run_dir 与 remote.json 均通过工程边界/符号链接校验后解析目标 accelerator。"""
    if service.is_remote_job(job):
        if (
            safe_dir is None
            or _safe_run_file(safe_dir, REMOTE_METADATA_FILE, root, proj_dir) is None
        ):
            return None
    return _resolve_job_accelerator(proj_dir, job)


def _safe_recovery_paths(
    root: Path, name: str, proj_dir: Path, raw_run_dir: object
) -> tuple[Path | None, Path | None]:
    """校验 run_dir 与 recovery.json 均在工程边界内且无符号链接逃逸。"""
    safe_dir = _safe_run_dir(root, name, raw_run_dir)
    if safe_dir is None:
        return None, None
    safe_file = _safe_run_file(safe_dir, recovery.RECOVERY_FILE, root, proj_dir)
    return safe_dir, safe_file


def _handle_get_recovery(
    root: Path, name: str, job_id: str, request: Request
) -> JSONResponse:
    proj_dir = project_dir(root, name)
    job = jobs.get_project_job(root, name, job_id)
    if job is None:
        return problem_response(request, 404, f"任务不存在：{job_id}")
    safe_dir, safe_file = _safe_recovery_paths(root, name, proj_dir, job.run_dir)
    safe_job = job if (safe_dir is not None and safe_file is not None) else replace(job, run_dir="")
    accel = _resolve_safe_job_accelerator(root, proj_dir, safe_job, safe_dir)
    state = recovery.read_recovery_state(root, proj_dir, safe_job, accelerator=accel)
    return JSONResponse(status_code=200, content=scrub_obj(root, _sanitize_json_value(state)))


def _rerun_error(code: int, message: str, hint: str = "") -> dict[str, Any]:
    return {"code": code, "message": message, "hint": hint}


def _trigger_heal_rerun(
    ctx: AppContext,
    name: str,
    proj_dir: Path,
    job: jobs.Job,
    safe_remote_file: Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """按任务类型触发本地或远端新 run；缺失执行体或 FtwError 均降级返回 rerun_error。"""
    executors = getattr(ctx, "executors", None)
    try:
        if service.is_remote_job(job):
            if executors is None or executors.dispatch_train is None:
                return None, _rerun_error(
                    EXIT_INTERNAL,
                    "未接线远端派发执行体 dispatch_train",
                    "请重启完整 Web 服务或手动执行 ftflow train --target",
                )
            validated = (
                _safe_run_file(safe_remote_file.parent, REMOTE_METADATA_FILE, ctx.root, proj_dir)
                if safe_remote_file is not None
                else None
            )
            if validated is None:
                return None, _rerun_error(
                    EXIT_CONFIG,
                    "远端元数据路径不安全或缺失",
                    "请检查 run_dir/remote.json 是否为工程内普通文件",
                )
            safe_rel = validated.resolve().parent.relative_to(proj_dir.resolve()).as_posix()
            alias = dispatch.alias_of(proj_dir, replace(job, run_dir=safe_rel))
            new_job = executors.dispatch_train(ctx.root, proj_dir, name, alias, detach=True)
        else:
            if executors is None or executors.start_detached is None:
                return None, _rerun_error(
                    EXIT_INTERNAL,
                    "未接线本机启动执行体 start_detached",
                    "请重启完整 Web 服务或手动执行 ftflow train",
                )
            kind, command, argv = runner.describe_train(proj_dir)
            new_job = executors.start_detached(ctx.root, name, kind, command, argv=argv)
    except FtwError as exc:
        return None, _rerun_error(exc.code, exc.message, exc.hint or "")
    return dict(new_job.to_dict()), None


def _execute_heal_decision(
    ctx: AppContext, proj_dir: Path, job_id: str, payload: HealDecisionRequest, request: Request
) -> JSONResponse:
    root = ctx.root
    name = proj_dir.name
    key = idempotency_key(request)
    scope = f"heal:{job_id}"
    try:
        job = jobs.get_project_job(root, name, job_id)
        if job is None:
            jobs.idempotency_release(root, scope, key)
            return problem_response(request, 404, f"任务不存在：{job_id}")
        run_dir: Path | None = None
        safe_remote_file: Path | None = None
        if job.run_dir:
            safe_dir, safe_file = _safe_recovery_paths(root, name, proj_dir, job.run_dir)
            if safe_dir is None or safe_file is None:
                jobs.idempotency_release(root, scope, key)
                return problem_response(
                    request, 422, "运行目录或自愈记录路径不安全", code=EXIT_CONFIG
                )
            run_dir = safe_dir
            if service.is_remote_job(job):
                safe_remote_file = _safe_run_file(run_dir, REMOTE_METADATA_FILE, root, proj_dir)
                if safe_remote_file is None:
                    jobs.idempotency_release(root, scope, key)
                    return problem_response(
                        request, 422, "远端元数据路径不安全", code=EXIT_CONFIG
                    )
        accel = _resolve_safe_job_accelerator(root, proj_dir, job, run_dir)
        decision = recovery.ApprovalDecision(
            approved=payload.approved, actor="human", option_id=payload.option_id
        )
        result = recovery.decide_approval(
            run_dir, proj_dir, job_id, decision, accelerator=accel
        )
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return data_problem(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, job_id)
    if payload.approved and payload.rerun:
        rerun_job, rerun_err = _trigger_heal_rerun(ctx, name, proj_dir, job, safe_remote_file)
        result["rerun_job"] = rerun_job
        result["rerun_error"] = rerun_err
    result["cli"] = f"ftflow status {job_id}"
    return JSONResponse(status_code=200, content=scrub_obj(root, _sanitize_json_value(result)))


def _handle_heal_decision(
    ctx: AppContext, name: str, job_id: str, payload: HealDecisionRequest, request: Request
) -> JSONResponse:
    root = ctx.root
    proj_dir = project_dir(root, name)
    # 拒绝非法组合必须在幂等认领与任何磁盘副作用之前执行。
    if not payload.approved and payload.rerun:
        return problem_response(
            request, 422, "驳回自愈方案时不能同时设置 rerun=true", code=EXIT_CONFIG
        )
    key = idempotency_key(request)
    scope = f"heal:{job_id}"
    fp_payload: dict[str, Any] = {"job_id": job_id, "approved": payload.approved}
    if payload.option_id is not None:
        fp_payload["option_id"] = payload.option_id
    if payload.rerun:
        fp_payload["rerun"] = True
    fingerprint = jobs.request_fingerprint(fp_payload)
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
    if found and bound is not None:
        return JSONResponse(
            status_code=200,
            content={"replayed": True, "decision": payload.approved, "job_id": job_id},
        )
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    return _execute_heal_decision(ctx, proj_dir, job_id, payload, request)


def _ar_response(
    root: Path,
    session: autoresearch.AutoResearchSession,
    *,
    status_code: int = 200,
    replayed: bool | None = None,
) -> JSONResponse:
    content: dict[str, Any] = {"session": scrub_obj(root, session.model_dump(mode="json"))}
    if replayed is not None:
        content["replayed"] = replayed
    return JSONResponse(status_code=status_code, content=content)


def _ar_replay(root: Path, request: Request, name: str, bound: str) -> JSONResponse:
    try:
        existing = autoresearch.get_autoresearch_session(root, name, bound)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    if existing is None:
        return problem_response(request, 404, f"AutoResearch 会话不存在：{bound}")
    return _ar_response(root, existing, status_code=200, replayed=True)


def _handle_ar_plan(
    root: Path, name: str, payload: autoresearch.AutoResearchPlanRequest, request: Request
) -> JSONResponse:
    project_dir(root, name)
    try:
        result = autoresearch.plan_autoresearch(root, name, payload)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    return JSONResponse(status_code=200, content=scrub_obj(root, result))


def _handle_ar_list(root: Path, name: str, limit: int, request: Request) -> JSONResponse:
    project_dir(root, name)
    try:
        items = autoresearch.list_autoresearch_sessions(root, name, limit=limit)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    rows = [scrub_obj(root, item.model_dump(mode="json")) for item in items]
    return JSONResponse(status_code=200, content={"sessions": rows, "count": len(rows)})


def _handle_ar_get(root: Path, name: str, run_id: str, request: Request) -> JSONResponse:
    project_dir(root, name)
    try:
        session = autoresearch.get_autoresearch_session(root, name, run_id)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    if session is None:
        return problem_response(request, 404, f"AutoResearch 会话不存在：{run_id}")
    return _ar_response(root, session, status_code=200)


def _handle_ar_create(
    root: Path, name: str, payload: autoresearch.AutoResearchPlanRequest, request: Request
) -> JSONResponse:
    project_dir(root, name)
    key = idempotency_key(request)
    if not payload.confirm:
        return ftw_problem_response(
            root,
            request,
            FtwError(
                "启动 Safe-AutoResearch 预算循环命中 R4 审批红线，需要显式确认",
                code=EXIT_APPROVAL,
                hint="请先调用 plan 预览预算与失败聚类，确认后传入 confirm=true",
            ),
        )
    scope = f"autoresearch:create:{name}"
    fp = jobs.request_fingerprint({"project": name, "payload": payload.model_dump(mode="json")})
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound is not None:
        return _ar_replay(root, request, name, bound)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        session = autoresearch.create_autoresearch_session(root, name, payload, actor="web")
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, session.run_id)
    return _ar_response(root, session, status_code=201, replayed=False)


def _handle_ar_round(
    root: Path,
    name: str,
    run_id: str,
    payload: autoresearch.RoundOutcomeInput,
    request: Request,
) -> JSONResponse:
    project_dir(root, name)
    key = idempotency_key(request)
    if not autoresearch.RUN_ID_RE.fullmatch(run_id):
        return problem_response(
            request, 422, f"非法的 AutoResearch run_id：{run_id}", code=EXIT_CONFIG
        )
    scope = f"autoresearch:round:{name}:{run_id}"
    fp = jobs.request_fingerprint(
        {"project": name, "run_id": run_id, "payload": payload.model_dump(mode="json")}
    )
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound is not None:
        return _ar_replay(root, request, name, bound)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        session = autoresearch.record_round_outcome(root, name, run_id, payload)
    except autoresearch.AutoResearchNotFoundError as exc:
        jobs.idempotency_release(root, scope, key)
        return problem_response(request, 404, scrub(root, exc.message), code=exc.code)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, session.run_id)
    return _ar_response(root, session, status_code=200, replayed=False)


def _handle_ar_rollback(
    root: Path,
    name: str,
    run_id: str,
    payload: autoresearch.AutoResearchRollbackRequest,
    request: Request,
) -> JSONResponse:
    project_dir(root, name)
    key = idempotency_key(request)
    if not autoresearch.RUN_ID_RE.fullmatch(run_id):
        return problem_response(
            request, 422, f"非法的 AutoResearch run_id：{run_id}", code=EXIT_CONFIG
        )
    if not payload.confirm:
        return ftw_problem_response(
            root,
            request,
            FtwError(
                "回滚 AutoResearch 会话命中 R4 审批红线，需要显式确认",
                code=EXIT_APPROVAL,
                hint="请传入 confirm=true 后再执行",
            ),
        )
    scope = f"autoresearch:rollback:{name}:{run_id}"
    fp = jobs.request_fingerprint(
        {"project": name, "run_id": run_id, "payload": payload.model_dump(mode="json")}
    )
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound is not None:
        return _ar_replay(root, request, name, bound)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        session = autoresearch.rollback_autoresearch(root, name, run_id, payload, actor="web")
    except autoresearch.AutoResearchNotFoundError as exc:
        jobs.idempotency_release(root, scope, key)
        return problem_response(request, 404, scrub(root, exc.message), code=exc.code)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, session.run_id)
    return _ar_response(root, session, status_code=200, replayed=False)


def _register_autoresearch_routes(router: APIRouter, root: Path) -> None:
    """注册 Safe-AutoResearch 有限预算过夜循环 REST 子路由。"""

    @router.post(f"{API_PREFIX}/projects/{{name}}/autoresearch/plan")
    def plan_autoresearch_route(
        name: str, payload: autoresearch.AutoResearchPlanRequest, request: Request
    ) -> JSONResponse:
        return _handle_ar_plan(root, name, payload, request)

    @router.get(f"{API_PREFIX}/projects/{{name}}/autoresearch")
    def list_autoresearch_route(
        name: str,
        request: Request,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> JSONResponse:
        return _handle_ar_list(root, name, limit, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/autoresearch", status_code=201)
    def create_autoresearch_route(
        name: str, payload: autoresearch.AutoResearchPlanRequest, request: Request
    ) -> JSONResponse:
        return _handle_ar_create(root, name, payload, request)

    @router.get(f"{API_PREFIX}/projects/{{name}}/autoresearch/{{run_id}}")
    def get_autoresearch_route(name: str, run_id: str, request: Request) -> JSONResponse:
        return _handle_ar_get(root, name, run_id, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/autoresearch/{{run_id}}/rounds")
    def record_autoresearch_round_route(
        name: str,
        run_id: str,
        payload: autoresearch.RoundOutcomeInput,
        request: Request,
    ) -> JSONResponse:
        return _handle_ar_round(root, name, run_id, payload, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/autoresearch/{{run_id}}/rollback")
    def rollback_autoresearch_route(
        name: str,
        run_id: str,
        payload: autoresearch.AutoResearchRollbackRequest,
        request: Request,
    ) -> JSONResponse:
        return _handle_ar_rollback(root, name, run_id, payload, request)
