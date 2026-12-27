"""执行域子路由（11d）：Job 信号事件流、白名单外自愈审批决策与部署编排。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ftflow.api.common import (
    API_PREFIX,
    JOB_TERMINAL_EVENTS,
    LOG_PING_SECONDS,
    LOG_POLL_SECONDS,
    AppContext,
    data_problem,
    idempotency_key,
    idempotent_lookup,
    job_payload,
    problem_body,
    problem_response,
    project_dir,
    scrub,
    scrub_obj,
    sse_frame,
    target_failure,
)
from ftflow.core import jobs, locks, pipelines, runner
from ftflow.core.errors import (
    EXIT_REMOTE_UNREACHABLE,
    EXIT_REMOTE_VERIFY,
    FtwError,
    IdempotencyConflictError,
)
from ftflow.deploy import orchestrate
from ftflow.supervisor import monitor, recovery


class HealDecisionRequest(BaseModel):
    """白名单外自愈的审批决策体（05-ops §4 L3；REQ-OPS-002）。"""

    approved: bool
    note: str | None = None
    option_id: str | None = None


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
    root: Path, name: str, job_id: str, last_id: int
) -> AsyncIterator[str]:
    """Job 信号流（05 §3.2）：线程池读状态 + 0.5s 轮询休眠 + 终态立即收流。"""
    last_ping = time.monotonic()
    while True:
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
            stream_job_signals(root, name, job_id, max(0, cursor)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}/heal/decision")
    def heal_decision(
        name: str, job_id: str, payload: HealDecisionRequest, request: Request
    ) -> JSONResponse:
        """白名单外自愈审批决策（05-ops §4 L3）：边界校验 + 完整幂等生命周期。"""
        proj_dir = project_dir(root, name)
        key = idempotency_key(request)
        scope = f"heal:{job_id}"
        fp_payload: dict[str, Any] = {"job_id": job_id, "approved": payload.approved}
        if payload.option_id is not None:
            fp_payload["option_id"] = payload.option_id
        fingerprint = jobs.request_fingerprint(fp_payload)
        found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and bound is not None:
            return JSONResponse(
                status_code=200,
                content={"replayed": True, "decision": payload.approved, "job_id": job_id},
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            job = jobs.get_project_job(root, name, job_id)
            if job is None:
                jobs.idempotency_release(root, scope, key)
                return problem_response(request, 404, f"任务不存在：{job_id}")
            run_dir = proj_dir / job.run_dir if job.run_dir else None
            decision = recovery.ApprovalDecision(
                approved=payload.approved,
                actor="human",
                option_id=payload.option_id,
            )
            result = recovery.decide_approval(run_dir, proj_dir, job_id, decision)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return data_problem(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, job_id)
        result["cli"] = f"ftflow status {job_id}"
        return JSONResponse(status_code=200, content=scrub_obj(root, result))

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
                return JSONResponse(status_code=422, content=scrub_obj(root, body))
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

    return router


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
