"""`ftflow web` 的只读控制面 API（M7 第一段）。

只做查询：工程、Spec、Job、日志摘要。写操作走 CLI，等审批与幂等键定稿再开。
默认只绑 127.0.0.1；带 token 时校验 Authorization: Bearer。

四条硬约束（AGENTS §2.4 信任边界校验、§3.4 接口与事件 #4）：
- 错误一律按 RFC 9457 Problem Details 返回：type/title/status/detail/instance；
- 列表走 cursor 分页并封顶；列表只给摘要，完整 Spec 走详情接口；
- 路径类参数必须落在工作区内，``..`` 这类名字直接 404；
- 错误信息里不出现本机绝对路径（工作区路径压成相对路径）。
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import sqlite3
from pathlib import Path
from typing import Annotated, Any

import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from ftflow import __version__
from ftflow.core import jobs
from ftflow.core.spec import load_project

API_PREFIX = "/api"
MAX_JOBS = 200
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
MAX_LIST_BYTES = 256 * 1024
SORT_FIELDS = ("name", "-name")

# Problem Details 的错误分类：type 用稳定 URN 指明错误类别（RFC 9457 §3.1）。
PROBLEM_TYPES: dict[int, str] = {
    400: "urn:ftflow:error:bad-request",
    401: "urn:ftflow:error:unauthorized",
    404: "urn:ftflow:error:not-found",
    422: "urn:ftflow:error:validation",
    500: "urn:ftflow:error:internal",
}
PROBLEM_TITLES: dict[int, str] = {
    400: "请求不合法",
    401: "未授权",
    404: "资源不存在",
    422: "参数校验失败",
    500: "服务内部错误",
}


# ---------------------------------------------------------------- Problem Details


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
    return [_row_to_job(row) for row in rows]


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
    return _row_to_job(row) if row is not None else None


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
        _project_dir(root, name)
        row = _read_job(root, name, job_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"job 不存在：{job_id}")
        return row

    # 静态前端挂在最后：/api/* 先匹配，其余路径交给 SPA 的 index.html。
    if static_dir is not None:
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="web")

    return app
