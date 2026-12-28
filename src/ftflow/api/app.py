"""`ftflow web` 控制面 API 组合根（薄装配层）。

读/写/远程/会话/数据/代码/执行七组路由分别落于独立 APIRouter 子模块；
本文件只保留应用装配、鉴权/关联 ID 中间件、全局异常映射与向后兼容导出。
"""

from __future__ import annotations

import asyncio
import hmac
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from ftflow import __version__
from ftflow.agent import planner, tools
from ftflow.api import (
    routes_chat,
    routes_code,
    routes_data,
    routes_distill,
    routes_doctor,
    routes_export,
    routes_lifecycle,
    routes_models,
    routes_ops,
    routes_playground,
    routes_projects,
    routes_settings,
    routes_targets,
)
from ftflow.api.common import (
    API_PREFIX,
    CHAT_TERMINAL_STATES,
    CONVERSATION_SORT_FIELDS,
    CORRELATION_ID_MAX_CHARS,
    CORRELATION_ID_VAR,
    DATA_PROBLEM_MAP,
    DEFAULT_PAGE_SIZE,
    EXIT_CODE_PROBLEM_MAP,
    IDEMPOTENCY_MAX_CHARS,
    JOB_TERMINAL_EVENTS,
    LOG_PING_SECONDS,
    LOG_POLL_SECONDS,
    MAX_JOBS,
    MAX_LIST_BYTES,
    MAX_PAGE_SIZE,
    PROBLEM_TITLES,
    PROBLEM_TYPES,
    RUN_ACTIONS,
    RUN_KINDS,
    SESSION_PROBLEM_TYPES,
    SORT_FIELDS,
    AppContext,
    conflict_problem,
    data_problem,
    ftw_problem_response,
    idempotent_lookup,
    logger,
    problem_body,
    problem_response,
    project_dir,
    scrub,
    scrub_obj,
    target_failure,
)
from ftflow.api.routes_chat import (
    ApprovalDecisionRequest,
    ChatMessageRequest,
    ConversationCreateRequest,
    stream_chat_events,
)
from ftflow.api.routes_code import (
    DriftResolveRequest,
    FileSaveRequest,
    RegenerateResolveRequest,
)
from ftflow.api.routes_data import (
    AuditRunRequest,
    DataImportRequest,
    DatasetCollectRequest,
    DatasetSearchRequest,
    DatasetSelectionRequest,
    DatasetSplitRequest,
    PlanCreateRequest,
)
from ftflow.api.routes_ops import (
    DeployRequest,
    HealDecisionRequest,
    stream_job_signals,
)
from ftflow.api.routes_playground import (
    PlaygroundCompareRequest,
    PlaygroundStartRequest,
)
from ftflow.api.routes_projects import (
    CreateProjectRequest,
    DistillPlanRequest,
    DistillRunRequest,
    EvalRequest,
    RunRequest,
    stream_log,
)
from ftflow.api.routes_targets import (
    TargetAddRequest,
    TargetDeployRequest,
    TargetTestRequest,
)
from ftflow.core import chat, hardware, importer, jobs, logs, paths, pipelines, runner, runtime_plan
from ftflow.core.errors import EXIT_CONFIG, EXIT_INTERNAL, EXIT_QUALITY_GATE, FtwError
from ftflow.deploy import dispatch, orchestrate, remote
from ftflow.supervisor import daemon, service

# 向后兼容别名：保持既有测试对 ftflow.api.app 内部函数与模块对象的直接访问。
_idempotent_lookup = idempotent_lookup
_stream_log = stream_log
_stream_chat_events = stream_chat_events
_stream_job_signals = stream_job_signals
_data_problem = data_problem
_target_failure = target_failure
_scrub = scrub
_scrub_obj = scrub_obj
_project_dir = project_dir
_problem_body = problem_body
_conflict_problem = conflict_problem

__all__ = [
    "API_PREFIX",
    "ApprovalDecisionRequest",
    "AuditRunRequest",
    "CHAT_TERMINAL_STATES",
    "CONVERSATION_SORT_FIELDS",
    "ChatMessageRequest",
    "ConversationCreateRequest",
    "CreateProjectRequest",
    "DATA_PROBLEM_MAP",
    "DEFAULT_PAGE_SIZE",
    "DataImportRequest",
    "DatasetCollectRequest",
    "DatasetSearchRequest",
    "DatasetSelectionRequest",
    "DatasetSplitRequest",
    "DeployRequest",
    "DistillPlanRequest",
    "DistillRunRequest",
    "DriftResolveRequest",
    "EXIT_CODE_PROBLEM_MAP",
    "EvalRequest",
    "FileSaveRequest",
    "HealDecisionRequest",
    "IDEMPOTENCY_MAX_CHARS",
    "JOB_TERMINAL_EVENTS",
    "LOG_PING_SECONDS",
    "LOG_POLL_SECONDS",
    "MAX_JOBS",
    "MAX_LIST_BYTES",
    "MAX_PAGE_SIZE",
    "PROBLEM_TITLES",
    "PROBLEM_TYPES",
    "PlanCreateRequest",
    "PlaygroundCompareRequest",
    "PlaygroundStartRequest",
    "RUN_ACTIONS",
    "RUN_KINDS",
    "RegenerateResolveRequest",
    "RunRequest",
    "SESSION_PROBLEM_TYPES",
    "SORT_FIELDS",
    "TargetAddRequest",
    "TargetDeployRequest",
    "TargetTestRequest",
    "create_app",
    "ftw_problem_response",
    "logs",
    "remote",
    "runner",
    "service",
]

# Job 终态回调的全局注册位：create_app 可多次调用，监听器只挂一次。
_CHAT_JOB_LISTENER_REGISTERED = False


def _register_chat_job_listener() -> None:
    """组合根装配：把 planner.on_job_terminal 注册为 Job 终态回调。"""
    global _CHAT_JOB_LISTENER_REGISTERED
    if _CHAT_JOB_LISTENER_REGISTERED:
        return
    chat.register_job_listener(planner.on_job_terminal)
    _CHAT_JOB_LISTENER_REGISTERED = True


def _hardware_summary(alias: str) -> dict[str, Any] | None:
    try:
        cached = hardware.load_cached(alias)
    except Exception:
        return None
    if cached is None:
        return None
    return {
        "accelerator": cached.accelerator,
        "gpu_name": cached.gpu_name,
        "gpu_count": cached.gpu_count,
        "vram_total_mib": cached.vram_total_mib,
        "memory_gb": cached.memory_gb,
        "stale": cached.stale,
    }


def _list_targets_for_tools(ws_root: Path) -> list[dict[str, Any]]:
    """枚举远端目标（剥离私钥路径 key，并附带缓存硬件摘要）。"""
    rows: list[dict[str, Any]] = []
    for alias, record in sorted(remote.list_remotes(ws_root).items()):
        public = dict(record)
        public.pop("key", None)
        entry: dict[str, Any] = {"alias": alias, "kind": "remote", **public}
        hw = _hardware_summary(alias)
        if hw is not None:
            entry["hardware"] = hw
        rows.append(entry)
    return rows


def _remote_preflight_adapter(
    ws_root: Path, project: str, target: str
) -> list[dict[str, Any]]:
    """远端部署预检适配器：把 Check 对象序列化为字典列表。"""
    return [
        {"code": check.code, "ok": check.ok, "message": check.message, "hint": check.hint}
        for check in orchestrate.preflight_deploy(ws_root, project, target)
    ]


def _runtime_plan_adapter(
    ws_root: Path, target: str, project: str | None = None
) -> dict[str, Any]:
    """runtime.plan 只读适配器：复用 explicit_image 避免默认 GPU 镜像被遮蔽。"""
    opts = runtime_plan.PlanOptions(requested_mode="auto")
    if project is not None:
        proj_dir = ws_root / "projects" / project
        proj_yaml = proj_dir / "project.yaml"
        paths.assert_no_symlink_chain(proj_yaml, ws_root)
        if (
            not proj_dir.resolve().is_relative_to((ws_root / "projects").resolve())
            or not proj_dir.is_dir()
            or not proj_yaml.is_file()
        ):
            raise FtwError(
                f"工程不存在或没有 project.yaml：{project}",
                code=EXIT_CONFIG,
                hint="先完成工程生成（ftflow new 或会话 staging 链）",
            )
        rt_settings = runner.runtime_settings(proj_dir)
        opts = runtime_plan.PlanOptions(
            requested_mode=dispatch.requested_mode(rt_settings),
            preferred_engine=rt_settings.engine,
            image=dispatch.explicit_image(proj_dir),
            gpu=rt_settings.gpu,
        )
    if target == "local":
        env = runtime_plan.collect_local_environment()
    else:
        remote.ensure_host_key(ws_root, target, accept_new=False)
        env = remote.probe_environment(ws_root, target)
    plan = runtime_plan.decide_execution_plan(env, opts)
    return {"environment": env.model_dump(), "plan": plan.model_dump()}


def _resolve_correlation_id(request: Request) -> str:
    raw = request.headers.get("x-correlation-id", "").strip()
    if raw and len(raw) <= CORRELATION_ID_MAX_CHARS and raw.isascii():
        return raw
    return uuid.uuid4().hex[:16]


def _build_pipeline_executors(executors: planner.Executors) -> pipelines.PipelineExecutors:
    """装配完整流水线执行体（本机复用 daemon 逻辑，远端经 orchestrate.deploy 走预检）。"""

    def _require_starter() -> planner.StartDetached:
        if executors.start_detached is None:
            raise FtwError("未接线 start_detached 执行体", code=EXIT_INTERNAL)
        return executors.start_detached

    def _start_build(root: Path, project: str) -> jobs.Job:
        proj_dir = root / "projects" / project
        raw_path = proj_dir / importer.SOURCE_DIR / importer.TARGET
        if raw_path.is_file():
            count = importer.count_effective_rows(raw_path, stop_at=importer.READINESS_MIN_ROWS)
            if count < importer.READINESS_MIN_ROWS:
                readiness = importer.assess_readiness(count)
                raise FtwError(
                    str(readiness["message"]),
                    code=EXIT_QUALITY_GATE,
                    hint=str(readiness["advice"]),
                )
        kind, command, argv = runner.describe_build(proj_dir, False)
        return _require_starter()(root, project, kind, command, argv=argv)

    def _start_train(root: Path, project: str) -> jobs.Job:
        proj_dir = root / "projects" / project
        kind, command, argv = runner.describe_train(proj_dir)
        return _require_starter()(root, project, kind, command, argv=argv)

    def _dispatch_train(
        root: Path, project: str, target: str
    ) -> tuple[bool, jobs.Job | None, dict[str, Any]]:
        result = orchestrate.deploy(root, project, target, executors=executors)
        return True, jobs.get_job(root, str(result["job_id"])), result

    return pipelines.PipelineExecutors(
        apply_recommend=daemon.apply_recommend_for_pipeline,
        start_build=_start_build,
        run_audit=daemon.run_audit_for_pipeline,
        start_train=_start_train,
        dispatch_train=_dispatch_train if executors.dispatch_train is not None else None,
    )


async def _pipeline_loop(
    app: FastAPI, root: Path, pipe_exec: pipelines.PipelineExecutors
) -> None:
    while True:
        await asyncio.sleep(pipelines.POLL_INTERVAL_S)
        if not getattr(app.state, "pipeline_worker_enabled", True):
            continue
        if not jobs.store_path(root).is_file():
            continue
        try:
            await asyncio.to_thread(
                dispatch.sync_remote_jobs, root, on_terminal=service.notify_job_terminal
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # 远端遥测同步异常不得拖垮 web 进程
            logger.warning("remote sync tick failed: %s", scrub(root, str(exc)))
        try:
            await asyncio.to_thread(pipelines.advance_pipelines, root, pipe_exec, owner="web")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # 后台流水线异常不得拖垮 web 进程
            logger.warning("pipeline worker tick failed: %s", scrub(root, str(exc)))


def _pipeline_lifespan(root: Path, executors: planner.Executors) -> Any:
    pipe_exec = _build_pipeline_executors(executors)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        task: asyncio.Task[None] | None = None
        if getattr(app.state, "pipeline_worker_enabled", True):
            task = asyncio.create_task(_pipeline_loop(app, root, pipe_exec))
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    return lifespan


def _register_exception_handlers(app: FastAPI, root: Path) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        code = getattr(exc, "code", None)
        hint = getattr(exc, "hint", None)
        return problem_response(
            request,
            exc.status_code,
            detail,
            code=code if isinstance(code, int) else None,
            hint=hint if isinstance(hint, str) else None,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        parts = [
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        ]
        return problem_response(request, 422, "；".join(parts) or "请求参数不合法")

    @app.exception_handler(FtwError)
    async def ftw_error_handler(request: Request, exc: FtwError) -> JSONResponse:
        """统一经 EXIT_CODE_PROBLEM_MAP 转换全部 FtwError（ADR-0021 §1）。"""
        return ftw_problem_response(root, request, exc)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled API error on %s %s", request.method, request.url.path)
        detail = scrub(root, str(exc) or type(exc).__name__)
        return problem_response(request, 500, detail)


def create_app(
    root: Path,
    token: str | None = None,
    static_dir: Path | None = None,
    executors: planner.Executors | None = None,
    chat_backend: planner.ChatBackend | None = None,
) -> FastAPI:
    """装配控制面（鉴权、关联 ID 中间件、异常映射与九组子路由）。"""
    guarded = token is not None
    if executors is None:
        executors = planner.Executors(
            root=root,
            start_detached=service.start_detached,
            stop_job=service.stop_job,
            dispatch_train=dispatch.dispatch_train,
            dispatch_stop=dispatch.stop_remote,
        )
    app = FastAPI(
        title="ftflow web",
        version=__version__,
        docs_url=None if guarded else "/docs",
        redoc_url=None if guarded else "/redoc",
        openapi_url=None if guarded else "/openapi.json",
        lifespan=_pipeline_lifespan(root, executors),
    )

    @app.middleware("http")
    async def require_token(request: Request, call_next: Any) -> Any:
        if token and request.url.path.startswith(API_PREFIX):
            if request.url.path != f"{API_PREFIX}/health":
                header = request.headers.get("authorization", "")
                expected = f"Bearer {token}"
                if not hmac.compare_digest(header.encode("utf-8"), expected.encode("utf-8")):
                    return problem_response(request, 401, "未授权")
        return await call_next(request)

    @app.middleware("http")
    async def correlation_middleware(request: Request, call_next: Any) -> Any:
        cid = _resolve_correlation_id(request)
        ctx_token = CORRELATION_ID_VAR.set(cid)
        started = time.monotonic()
        try:
            response = await call_next(request)
        finally:
            CORRELATION_ID_VAR.reset(ctx_token)
        elapsed_ms = (time.monotonic() - started) * 1000.0
        response.headers["X-Correlation-ID"] = cid
        logger.info(
            "%s %s -> %s (%.1fms) cid=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            cid,
        )
        return response

    _register_exception_handlers(app, root)
    orchestrate.register_local_executor(service.start_detached)
    executors_map = dict(executors.as_mapping())
    executors_map.setdefault(tools.EXEC_LIST_TARGETS, _list_targets_for_tools)
    executors_map.setdefault(tools.EXEC_PREFLIGHT_REMOTE, _remote_preflight_adapter)
    executors_map.setdefault(tools.EXEC_RUNTIME_PLAN, _runtime_plan_adapter)
    chat.register_remote_deploy_preflight(_remote_preflight_adapter)
    explicit_backend = chat_backend is not None
    ctx = AppContext(
        root=root,
        guarded=guarded,
        executors=executors,
        executors_map=executors_map,
        chat_backend=(
            chat_backend
            if chat_backend is not None
            else planner.build_backend_for_workspace(root)
        ),
        chat_backend_explicit=explicit_backend,
    )
    app.state.ctx = ctx
    _register_chat_job_listener()

    for builder in (
        routes_lifecycle.build_router,
        routes_projects.build_router,
        routes_settings.build_router,
        routes_doctor.build_router,
        routes_targets.build_router,
        routes_chat.build_router,
        routes_data.build_router,
        routes_code.build_router,
        routes_ops.build_router,
        routes_playground.build_router,
        routes_export.build_router,
        routes_distill.build_router,
        routes_models.build_router,
    ):
        app.include_router(builder(ctx))

    if static_dir is not None:
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="web")
    return app
