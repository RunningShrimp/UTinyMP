"""`ftflow web` 控制面 API（M7 第一、二段）。

读：工程、Spec、Job、日志摘要与 SSE 实时日志。
写：起一次运行、停止任务（US-UI-004），必须带 Idempotency-Key；危险动作仍走 CLI。
默认只绑 127.0.0.1；带 token 时校验 Authorization: Bearer。

四条硬约束（AGENTS §2.4 信任边界校验、§3.4 接口与事件 #4）：
- 错误一律按 RFC 9457 Problem Details 返回：type/title/status/detail/instance；
- 列表走 cursor 分页并封顶；列表只给摘要，完整 Spec 走详情接口；
- 路径类参数必须落在工作区内，``..`` 这类名字直接 404；
- 错误信息里不出现本机绝对路径（工作区路径压成相对路径）。
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import sqlite3
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from ftflow import __version__
from ftflow.core import jobs, logs, runner
from ftflow.core.errors import FtwError
from ftflow.core.spec import load_project
from ftflow.deploy import remote
from ftflow.runtime import distill
from ftflow.supervisor import service

API_PREFIX = "/api"
MAX_JOBS = 200
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
MAX_LIST_BYTES = 256 * 1024
SORT_FIELDS = ("name", "-name")
RUN_KINDS = ("data.build", "train")
IDEMPOTENCY_MAX_CHARS = 64

# 页面上能点的动作与等价 CLI（US-UI-006 命令预览）：
# CLI 形态放在后端是唯一事实源，前端只渲染这里给出的字符串。
RUN_ACTIONS: tuple[tuple[str, str], ...] = (
    ("data.build", "ftflow run {name}"),
    ("train", "ftflow train {name}"),
)

# SSE 日志：先补最近一段历史，再增量跟到任务终态。
LOG_POLL_SECONDS = 0.5
LOG_PING_SECONDS = 15.0


def _run_cli(name: str, kind: str) -> str:
    """动作 → 等价 CLI 命令。命令预览与真实 CLI 同源，不在前端另写一套。"""
    for action, template in RUN_ACTIONS:
        if action == kind:
            return template.format(name=name)
    return f"ftflow run {name}"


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
    concurrency: int | None = Field(default=None, ge=1, le=16)


class TargetAddRequest(BaseModel):
    """登记一台远端主机；别名只允许字母数字与 ._-。"""

    alias: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$")
    host: str = Field(min_length=1, max_length=253)
    user: str = Field(default="rs", pattern=r"^[A-Za-z0-9._-]{1,32}$")
    port: int = Field(default=22, ge=1, le=65535)
    key: str | None = Field(default=None, max_length=4096)


class TargetTestRequest(BaseModel):
    """首次连一台机器要人确认指纹；确认后本次探测才接受新指纹。"""

    accept_new_host_key: bool = False


class TargetDeployRequest(BaseModel):
    """装/升级远端 agent；unit=auto 时由目标机 systemd 与 linger 决定。"""

    python: str | None = Field(default=None, max_length=4096)
    port: int = Field(default=0, ge=0, le=65535)
    force: bool = False
    unit: str = Field(default="auto", pattern="^(auto|systemd|nohup)$")

# Problem Details 的错误分类：type 用稳定 URN 指明错误类别（RFC 9457 §3.1）。
PROBLEM_TYPES: dict[int, str] = {
    400: "urn:ftflow:error:bad-request",
    401: "urn:ftflow:error:unauthorized",
    404: "urn:ftflow:error:not-found",
    409: "urn:ftflow:error:conflict",
    422: "urn:ftflow:error:validation",
    500: "urn:ftflow:error:internal",
    502: "urn:ftflow:error:upstream",
    507: "urn:ftflow:error:insufficient-storage",
}
PROBLEM_TITLES: dict[int, str] = {
    400: "请求不合法",
    401: "未授权",
    404: "资源不存在",
    409: "请求冲突",
    422: "参数校验失败",
    500: "服务内部错误",
    502: "远端主机不可达",
    507: "远端资源不足",
}


# ---------------------------------------------------------------- Problem Details


def _scrub_obj(root: Path, value: Any) -> Any:
    """递归脱敏：字符串里的工作区绝对路径压成相对路径。"""
    if isinstance(value, str):
        return _scrub(root, value)
    if isinstance(value, dict):
        return {key: _scrub_obj(root, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_obj(root, item) for item in value]
    return value


def _problem_body(
    status: int,
    detail: str,
    instance: str,
    *,
    title: str | None = None,
    type_uri: str | None = None,
) -> dict[str, Any]:
    """RFC 9457 Problem Details 响应体：前端只认这一种错误形状。"""
    return {
        "type": type_uri or PROBLEM_TYPES.get(status, "urn:ftflow:error:unknown"),
        "title": title or PROBLEM_TITLES.get(status, "请求失败"),
        "status": status,
        "detail": detail,
        "instance": instance,
    }


def _problem_response(
    request: Request,
    status: int,
    detail: str,
    *,
    title: str | None = None,
    type_uri: str | None = None,
) -> JSONResponse:
    body = _problem_body(status, detail, request.url.path, title=title, type_uri=type_uri)
    return JSONResponse(status_code=status, content=body)


# ---------------------------------------------------------------- 路径与脱敏


def _scrub(root: Path, text: str) -> str:
    """把工作区绝对路径从文本里抹掉：响应里不带本机目录结构。"""
    for candidate in (str(root.resolve()), str(root)):
        if len(candidate) > 1:
            text = text.replace(candidate, "")
    return text


def _relative_loc(root: Path, loc: str) -> str:
    """工作区内的绝对路径压成相对路径；JSON Pointer 这类定位串原样保留。"""
    try:
        return str(Path(loc).relative_to(root.resolve()))
    except ValueError:
        return _scrub(root, loc)


def _project_dir(root: Path, name: str) -> Path:
    """把工程名解析成目录。

    名字是外部输入，必须确认解析后仍落在 ``projects/`` 里：
    Starlette 的 ``{name}`` 会挡掉带 ``/`` 的名字，但 ``..`` 合法，
    不做包含性检查就能读到工作区里 projects/ 之外的文件。
    """
    base = (root / "projects").resolve()
    target = (base / name).resolve()
    if not target.is_relative_to(base) or not (target / "project.yaml").is_file():
        raise HTTPException(status_code=404, detail=f"工程不存在：{name}")
    return target


# ---------------------------------------------------------------- 工程摘要


def _project_names(root: Path) -> list[str]:
    base = root / "projects"
    if not base.is_dir():
        return []
    return sorted(path.parent.name for path in base.glob("*/project.yaml"))


def _raw_metadata(path: Path) -> tuple[str | None, str | None]:
    """从原始 YAML 取 version/goal：校验没过时元数据往往还在，丢掉可惜。"""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None, None
    if not isinstance(raw, dict):
        return None, None
    metadata = raw.get("metadata")
    if not isinstance(metadata, dict):
        return None, None
    version = metadata.get("version")
    goal = metadata.get("goal")
    return (
        version if isinstance(version, str) else None,
        goal if isinstance(goal, str) else None,
    )


def _project_summary(root: Path, name: str) -> dict[str, Any]:
    """列表用的摘要：不带完整 Spec，响应大小才不会随工程数线性膨胀。"""
    path = root / "projects" / name / "project.yaml"
    _, errors = load_project(path)
    version, goal = _raw_metadata(path)
    return {
        "name": name,
        "valid": not errors,
        "version": version,
        "goal": goal,
        "error_count": len(errors),
    }


def _spec_payload(root: Path, name: str) -> dict[str, Any]:
    """详情：完整 Spec + 校验错误（loc 相对工作区根，不泄露本机路径）。"""
    path = _project_dir(root, name)
    project, errors = load_project(path / "project.yaml")
    return {
        "name": name,
        "valid": not errors,
        "errors": [
            {"loc": _relative_loc(root, error.loc), "message": _scrub(root, error.message)}
            for error in errors
        ],
        "spec": project.model_dump(mode="json") if not errors else None,
        "actions": [
            {"id": action, "cli": _run_cli(name, action)} for action, _ in RUN_ACTIONS
        ],
    }


# ---------------------------------------------------------------- 分页


def _encode_cursor(name: str) -> str:
    """游标是最后一个条目的名字（base64 变体，调用方不应解析它）。"""
    return base64.urlsafe_b64encode(name.encode("utf-8")).decode("ascii").rstrip("=")


def _decode_cursor(cursor: str) -> str:
    padded = cursor + "=" * (-len(cursor) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="cursor 不合法") from exc


def _cap_bytes(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按累计字节数裁剪，保证单次响应不超上限（AGENTS §3.4 #4 响应大小有上限）。"""
    kept: list[dict[str, Any]] = []
    total = 0
    for item in items:
        size = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
        if kept and total + size > MAX_LIST_BYTES:
            break
        kept.append(item)
        total += size
    return kept


# ---------------------------------------------------------------- 任务查询


def _jobs_db_path(root: Path) -> Path:
    """任务库路径。core 若改了存放位置，这里跟着 core 走。"""
    getter = getattr(jobs, "store_path", None)
    if callable(getter):
        return Path(getter(root))
    return root / "state" / "jobs.db"


def _connect_readonly(path: Path) -> sqlite3.Connection:
    """只读打开任务库。

    WAL 库在没有 -shm 文件时无法只读打开（SQLite 要在只读模式里创建它），
    这时退回普通连接；下面只发 SELECT，不写库。
    """
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        connection.execute("SELECT 1 FROM sqlite_master LIMIT 1")
    except sqlite3.OperationalError:
        if connection is not None:
            connection.close()
        connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    """行 → JSON。列不固定（core 可能加列），按实际列名建字典。"""
    data: dict[str, Any] = {key: row[key] for key in row.keys()}
    raw_argv = data.get("argv")
    if isinstance(raw_argv, str):
        try:
            parsed = json.loads(raw_argv)
        except json.JSONDecodeError:
            parsed = None
        data["argv"] = [str(item) for item in parsed] if isinstance(parsed, list) else None
    return data


def _has_table(connection: sqlite3.Connection, table: str) -> bool:
    row = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    return row is not None


def _metric_source(project: str, data: dict[str, Any]) -> runner.MetricSource:
    """从任务行建一份指标来源：日志、状态与 run 目录。"""
    return runner.MetricSource(
        log_path=str(data.get("log_path") or ""),
        status=str(data.get("status") or ""),
        started_at=data.get("started_at"),
        project=project,
        run_dir=str(data.get("run_dir") or ""),
    )


def _with_metrics(root: Path, project: str, data: dict[str, Any]) -> dict[str, Any]:
    """给任务行补上进度指标（阶段、步数、loss、lr）。

    与 CLI 的 ftflow status 同一套口径：都从引擎日志读（PRD US-RUN-002）。
    """
    data["metrics"] = runner.job_metrics(root, _metric_source(project, data))
    return data


def _read_jobs(root: Path, project: str, limit: int) -> list[dict[str, Any]]:
    """按工程查任务。

    直接查 SQLite，不走「全局最近 N 条再按工程过滤」：
    那样老工程的任务会被别的工程挤出窗口，页面上看起来像任务丢了。
    """
    path = _jobs_db_path(root)
    if not path.is_file():
        return []
    connection = _connect_readonly(path)
    try:
        if not _has_table(connection, "jobs"):
            return []
        rows = connection.execute(
            "SELECT * FROM jobs WHERE project = ? ORDER BY created_at DESC, id DESC LIMIT ?",
            (project, limit),
        ).fetchall()
    finally:
        connection.close()
    return [_with_metrics(root, project, _row_to_job(row)) for row in rows]


def _read_job(root: Path, project: str, job_id: str) -> dict[str, Any] | None:
    path = _jobs_db_path(root)
    if not path.is_file():
        return None
    connection = _connect_readonly(path)
    try:
        if not _has_table(connection, "jobs"):
            return None
        row = connection.execute(
            "SELECT * FROM jobs WHERE project = ? AND id = ?", (project, job_id)
        ).fetchone()
    finally:
        connection.close()
    return _with_metrics(root, project, _row_to_job(row)) if row is not None else None


def _job_payload(root: Path, name: str, job_id: str) -> dict[str, Any]:
    """按工程取一条任务；不存在时 404，避免跨工程读别人的 job。"""
    row = _read_job(root, name, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"job 不存在：{job_id}")
    return row


def _idempotency_key(request: Request) -> str:
    """写操作必须带键：缺键直接 400，不让客户端用「重试即新建」的默认语义。"""
    raw = request.headers.get("idempotency-key", "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="写操作必须带 Idempotency-Key 头")
    if len(raw) > IDEMPOTENCY_MAX_CHARS:
        raise HTTPException(
            status_code=400, detail=f"Idempotency-Key 最长 {IDEMPOTENCY_MAX_CHARS} 字符"
        )
    return raw


# 同一别名的部署串行：双击不会起两个安装进程，也不会抢同一个端口。
_TARGET_LOCKS: dict[str, threading.Lock] = {}
_TARGET_LOCKS_GUARD = threading.Lock()


def _target_lock(alias: str) -> threading.Lock:
    with _TARGET_LOCKS_GUARD:
        return _TARGET_LOCKS.setdefault(alias, threading.Lock())


def _target_failure(request: Request, exc: FtwError) -> JSONResponse:
    """SSH/远端失败是上游问题（502），参数与状态类错误（422/404）分开。"""
    message = str(exc)
    code = getattr(exc, "code", 2)
    if "不存在" in message:
        status = 404
    elif code in (13, 18):
        status = 502
    elif code == getattr(remote, "EXIT_ENV_PRECHECK", 10):
        status = 507
    else:
        status = 422
    body = _problem_body(status, message, request.url.path)
    if getattr(exc, "hint", None):
        body["hint"] = exc.hint
    return JSONResponse(status_code=status, content=body)


# ---------------------------------------------------------------- 日志流


def _safe_log_path(root: Path, raw: object) -> Path:
    """日志路径来自任务库，是外部数据：确认落在工作区内才给读。"""
    text = str(raw or "")
    if not text:
        raise HTTPException(status_code=404, detail="任务还没有日志")
    resolved = (root / text).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise HTTPException(status_code=404, detail="日志不存在")
    return resolved


def _job_status(root: Path, job_id: str) -> str | None:
    """取任务状态；任务行不见了返回 None，流据此收尾而不是一直挂着。"""
    try:
        return jobs.get_job(root, job_id).status
    except FtwError:
        return None


def _sse(payload: dict[str, Any]) -> str:
    """一条 SSE 帧：data 行 + 空行分隔。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream_log(root: Path, job_id: str, log_path: Path) -> AsyncIterator[str]:
    """SSE 帧流：先补历史尾巴，再按增量跟到任务终态。

    轮询而不是 inotify：日志是本机普通文件，轮询 0.5 秒足够，也省一个依赖。
    """
    position = logs.tail_start(log_path)
    last_ping = time.monotonic()
    while True:
        chunk, position = logs.read_new(log_path, position)
        if chunk:
            yield _sse({"type": "log", "text": chunk})
            last_ping = time.monotonic()
            continue
        status = await asyncio.to_thread(_job_status, root, job_id)
        if status is None or status in jobs.TERMINAL_STATUSES:
            yield _sse({"type": "done", "status": status or "gone"})
            return
        if time.monotonic() - last_ping >= LOG_PING_SECONDS:
            yield ": ping\n\n"
            last_ping = time.monotonic()
        await asyncio.sleep(LOG_POLL_SECONDS)


# ---------------------------------------------------------------- 应用装配


def create_app(
    root: Path, token: str | None = None, static_dir: Path | None = None
) -> FastAPI:
    """装配只读控制面。

    带 token 时：关掉 /docs 与 /openapi.json（否则匿名可读接口清单），
    health 不再返回工作区绝对路径，且所有错误都按 Problem Details 返回。
    不带 token 时按 CLI 策略只绑本机，文档路由与绝对路径都保留，便于本地开发。
    """
    guarded = token is not None
    app = FastAPI(
        title="ftflow web",
        version=__version__,
        docs_url=None if guarded else "/docs",
        redoc_url=None if guarded else "/redoc",
        openapi_url=None if guarded else "/openapi.json",
    )

    @app.middleware("http")
    async def require_token(request: Request, call_next):  # type: ignore[no-untyped-def]
        if token and request.url.path.startswith(API_PREFIX):
            if request.url.path != f"{API_PREFIX}/health":
                header = request.headers.get("authorization", "")
                expected = f"Bearer {token}"
                # 常量时间比较，避免用响应时间猜 token。
                if not hmac.compare_digest(header.encode("utf-8"), expected.encode("utf-8")):
                    return _problem_response(request, 401, "未授权")
        return await call_next(request)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return _problem_response(request, exc.status_code, detail)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        parts = [
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        ]
        return _problem_response(request, 422, "；".join(parts) or "请求参数不合法")

    @app.get(f"{API_PREFIX}/health")
    def health() -> dict[str, Any]:
        """探活。配了 token 时只给工作区名，不给绝对路径。"""
        return {"ok": True, "version": __version__, "root": root.name if guarded else str(root)}

    @app.get(f"{API_PREFIX}/projects")
    def list_projects(
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
        cursor: str | None = None,
        sort: str = "name",
        valid: bool | None = None,
    ) -> dict[str, Any]:
        """工程摘要列表：cursor 分页，排序字段走白名单，只回摘要不回完整 Spec。"""
        if sort not in SORT_FIELDS:
            raise HTTPException(status_code=400, detail=f"不支持的排序字段：{sort}")
        names = _project_names(root)
        names = sorted(names, reverse=True) if sort == "-name" else names
        if valid is not None:
            names = [name for name in names if _project_summary(root, name)["valid"] is valid]
        start = 0
        if cursor:
            anchor = _decode_cursor(cursor)
            if anchor not in names:
                raise HTTPException(status_code=400, detail="cursor 无效或已过期")
            start = names.index(anchor) + 1
        window = names[start : start + limit]
        summaries = _cap_bytes([_project_summary(root, name) for name in window])
        more = len(summaries) < len(window) or start + len(window) < len(names)
        next_cursor = _encode_cursor(window[len(summaries) - 1]) if summaries and more else None
        return {
            "projects": summaries,
            "count": len(summaries),
            "total": len(names),
            "next_cursor": next_cursor,
        }

    @app.get(f"{API_PREFIX}/projects/{{name}}")
    def project(name: str) -> dict[str, Any]:
        """单个工程详情：完整 Spec + 校验错误。"""
        return _spec_payload(root, name)

    @app.get(f"{API_PREFIX}/projects/{{name}}/jobs")
    def project_jobs(
        name: str,
        limit: Annotated[int, Query(ge=1, le=MAX_JOBS)] = MAX_JOBS,
    ) -> dict[str, Any]:
        """该工程的任务：过滤下推到 SQL，老任务不会被别的工程挤掉。"""
        _project_dir(root, name)
        rows = _read_jobs(root, name, limit)
        return {"jobs": rows, "count": len(rows)}

    @app.get(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}")
    def project_job(name: str, job_id: str) -> dict[str, Any]:
        """单个任务详情：进度指标 + 折线序列（US-UI-004）。

        序列只在这里给：列表接口每次带 200 个点会撑爆响应。
        """
        _project_dir(root, name)
        row = _read_job(root, name, job_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"job 不存在：{job_id}")
        row["series"] = runner.job_series(root, _metric_source(name, row))
        return row

    @app.get(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}/logs")
    def project_job_logs(name: str, job_id: str) -> StreamingResponse:
        """SSE 实时日志（US-UI-004）：增量追加，任务终态后收流。"""
        _project_dir(root, name)
        row = _job_payload(root, name, job_id)
        log_path = _safe_log_path(root, row.get("log_path"))
        return StreamingResponse(
            _stream_log(root, job_id, log_path),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------ 写操作
    #
    # 写操作只开「起一次运行」和「停止」，且必须带 Idempotency-Key：
    # 请求体/查询参数都经 Pydantic 与 FastAPI 校验，错误统一成 Problem Details。

    @app.post(f"{API_PREFIX}/projects/{{name}}/runs", status_code=202)
    def start_run(name: str, payload: RunRequest, request: Request) -> JSONResponse:
        """一键启动（US-UI-004）：命令与 CLI 同源，同键重放返回同一个任务。"""
        project_dir = _project_dir(root, name)
        if payload.kind not in RUN_KINDS:
            raise HTTPException(
                status_code=422,
                detail=f"不支持的 kind：{payload.kind}（可选 {' / '.join(RUN_KINDS)}）",
            )
        key = _idempotency_key(request)
        # 作用域带 kind：同一个键换一种动作时不能回放成另一种任务。
        scope = f"run:{name}:{payload.kind}"
        found, job_id = jobs.idempotency_lookup(root, scope, key)
        if found and job_id is not None:
            return JSONResponse(
                status_code=200,
                content={
                    "job": _job_payload(root, name, job_id),
                    "replayed": True,
                    "cli": _run_cli(name, payload.kind),
                },
            )
        if found or not jobs.idempotency_claim(root, scope, key):
            return _problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            if payload.kind == "train":
                kind, command, argv = runner.describe_train(project_dir)
            else:
                kind, command, argv = runner.describe_build(project_dir, payload.container)
            job = service.start_detached(root, name, kind, command, argv=argv)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return _problem_response(request, 409, _scrub(root, str(exc)))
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
                "cli": _run_cli(name, payload.kind),
            },
        )

    @app.post(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}/stop")
    def stop_job(
        name: str, job_id: str, grace: Annotated[int, Query(ge=0, le=30)] = 5
    ) -> dict[str, Any]:
        """停止（US-UI-004）：SIGTERM 进程组，宽限期到了再 SIGKILL。"""
        _project_dir(root, name)
        _job_payload(root, name, job_id)
        try:
            result = service.stop_job(root, job_id, grace_s=grace)
        except FtwError as exc:
            raise HTTPException(status_code=409, detail=_scrub(root, str(exc))) from exc
        return {"ok": True, "cli": f"ftflow stop {job_id}", **result}

    @app.get(f"{API_PREFIX}/projects/{{name}}/distill")
    def distill_status(name: str, request: Request) -> JSONResponse:
        """蒸馏进度：只读 trace 与缓存，不发网络请求。"""
        project_dir = _project_dir(root, name)
        try:
            payload = distill.status(project_dir)
        except FtwError as exc:
            return _problem_response(request, 422, _scrub(root, str(exc)))
        payload["cli"] = f"ftflow distill status {name}"
        return JSONResponse(status_code=200, content=payload)

    @app.post(f"{API_PREFIX}/projects/{{name}}/distill/plan")
    def distill_plan(
        name: str, payload: DistillPlanRequest, request: Request
    ) -> JSONResponse:
        """成本预估：不调教师 API，预算超限也如实返回（由提示说明原因）。"""
        project_dir = _project_dir(root, name)
        try:
            plan = distill.estimate(project_dir, payload.tokens_per_sample)
        except FtwError as exc:
            return _problem_response(request, 422, _scrub(root, str(exc)))
        body = asdict(plan)
        body["assumptions"] = list(plan.assumptions)
        body["cli"] = (
            f"ftflow distill plan {name} --tokens-per-sample {payload.tokens_per_sample}"
        )
        return JSONResponse(status_code=200, content=body)

    @app.post(f"{API_PREFIX}/projects/{{name}}/distill/run", status_code=202)
    def distill_run(
        name: str, payload: DistillRunRequest, request: Request
    ) -> JSONResponse:
        """开始合成：与 `ftflow distill run` 同源，同键重放同一任务。"""
        project_dir = _project_dir(root, name)
        key = _idempotency_key(request)
        scope = f"distill:{name}"
        found, job_id = jobs.idempotency_lookup(root, scope, key)
        if found and job_id is not None:
            return JSONResponse(
                status_code=200,
                content={
                    "job": _job_payload(root, name, job_id),
                    "replayed": True,
                    "cli": f"ftflow distill run {name}",
                },
            )
        if found or not jobs.idempotency_claim(root, scope, key):
            return _problem_response(
                request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试"
            )
        try:
            kind, command, argv = runner.describe_distill(
                project_dir, limit=payload.limit, concurrency=payload.concurrency
            )
            job = service.start_detached(root, name, kind, command, argv=argv)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return _problem_response(request, 409, _scrub(root, str(exc)))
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

    @app.get(f"{API_PREFIX}/projects/{{name}}/distill/traces")
    def distill_traces(
        name: str,
        source: Annotated[str, Query(pattern="^(raw|summary|none)?$")] = "",
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> dict[str, Any]:
        """trace 表：按 raw / summary / none 过滤（US-UI-003）。"""
        project_dir = _project_dir(root, name)
        rows = distill.traces(project_dir, source=source, limit=limit)
        return {"traces": rows, "count": len(rows)}

    # ------------------------------------------------------------ 远程目标（M7 远程页）
    @app.get(f"{API_PREFIX}/targets")
    def targets_list() -> dict[str, Any]:
        rows = [{"alias": alias, **record}
                for alias, record in sorted(remote.list_remotes(root).items())]
        return {"targets": rows, "count": len(rows)}

    @app.post(f"{API_PREFIX}/targets", status_code=201)
    def targets_add(payload: TargetAddRequest, request: Request) -> JSONResponse:
        try:
            record = remote.add_remote(
                root, payload.alias, payload.host, payload.user, payload.port, payload.key
            )
        except FtwError as exc:
            status = 409 if "已存在" in str(exc) else 422
            return _problem_response(request, status, _scrub(root, str(exc)))
        return JSONResponse(status_code=201, content={"alias": payload.alias, **record})

    @app.delete(f"{API_PREFIX}/targets/{{alias}}")
    def targets_remove(alias: str, request: Request) -> JSONResponse:
        try:
            remote.remove_remote(root, alias)
        except FtwError as exc:
            return _problem_response(request, 404, _scrub(root, str(exc)))
        return JSONResponse(status_code=200, content={"alias": alias, "removed": True})

    @app.post(f"{API_PREFIX}/targets/{{alias}}/test")
    def targets_test(
        alias: str, request: Request, payload: TargetTestRequest | None = None
    ) -> JSONResponse:
        """一次 ssh 往返：内核、Python、GPU 工具、agent 目录是否存在。

        首次连接先要求人工确认指纹（AGENTS §2.4 #5）；确认动作只在本次请求显式传入。
        """
        accept_new = bool(payload.accept_new_host_key) if payload else False
        try:
            remote.ensure_host_key(root, alias, accept_new=accept_new)
            result = remote.probe(root, alias)
        except FtwError as exc:
            return _target_failure(request, exc)
        result["cli"] = f"ftflow target test {alias}"
        return JSONResponse(status_code=200, content=_scrub_obj(root, result))

    @app.get(f"{API_PREFIX}/targets/{{alias}}/status")
    def targets_status(alias: str, request: Request) -> JSONResponse:
        try:
            payload = remote.status(root, alias)
        except FtwError as exc:
            return _target_failure(request, exc)
        payload["cli"] = f"ftflow target status {alias}"
        return JSONResponse(status_code=200, content=_scrub_obj(root, payload))

    @app.post(f"{API_PREFIX}/targets/{{alias}}/deploy", status_code=202)
    def targets_deploy(
        alias: str, payload: TargetDeployRequest, request: Request
    ) -> JSONResponse:
        """装/升级 agent 并自启。部署本身幂等：版本一致且健康时回 unchanged。"""
        with _target_lock(alias):
            try:
                result = remote.deploy(
                    root, alias, python=payload.python, port=payload.port,
                    force=payload.force, unit=payload.unit,
                )
            except FtwError as exc:
                return _target_failure(request, exc)
        result["cli"] = f"ftflow target deploy {alias}"
        return JSONResponse(status_code=202, content=_scrub_obj(root, result))

    # 静态前端挂在最后：/api/* 先匹配，其余路径交给 SPA 的 index.html。
    if static_dir is not None:
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="web")

    return app
