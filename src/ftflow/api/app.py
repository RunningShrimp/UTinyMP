"""`ftflow web` 的只读控制面 API（M7 第一段）。

只做查询：工程、Spec、Job、日志摘要。写操作走 CLI，等审批与幂等键定稿再开。
默认只绑 127.0.0.1；带 token 时校验 Authorization: Bearer。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from ftflow import __version__
from ftflow.core import jobs
from ftflow.core.spec import load_project

API_PREFIX = "/api"
MAX_JOBS = 200


def _project_dir(root: Path, name: str) -> Path:
    path = root / "projects" / name
    if not (path / "project.yaml").is_file():
        raise HTTPException(status_code=404, detail=f"工程不存在：{name}")
    return path


def _spec_payload(root: Path, name: str) -> dict[str, Any]:
    path = _project_dir(root, name)
    project, errors = load_project(path / "project.yaml")
    return {
        "name": name,
        "valid": not errors,
        "errors": [{"loc": error.loc, "message": error.message} for error in errors],
        "spec": project.model_dump(mode="json") if not errors else None,
    }


def _jobs_payload(root: Path, name: str) -> list[dict[str, Any]]:
    return [
        job.to_dict()
        for job in jobs.list_jobs(root, limit=MAX_JOBS)
        if job.project == name
    ]


def create_app(
    root: Path, token: str | None = None, static_dir: Path | None = None
) -> FastAPI:
    app = FastAPI(title="ftflow web", version=__version__)

    @app.middleware("http")
    async def require_token(request: Request, call_next):  # type: ignore[no-untyped-def]
        guarded = request.url.path.startswith(API_PREFIX)
        if token and guarded and request.url.path != f"{API_PREFIX}/health":
            header = request.headers.get("authorization", "")
            if header != f"Bearer {token}":
                return JSONResponse(status_code=401, content={"detail": "未授权"})
        return await call_next(request)

    @app.get(f"{API_PREFIX}/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "root": str(root)}

    @app.get(f"{API_PREFIX}/projects")
    def projects() -> dict[str, Any]:
        entries = sorted(path.parent.name for path in (root / "projects").glob("*/project.yaml"))
        return {"projects": [_spec_payload(root, name) for name in entries]}

    @app.get(f"{API_PREFIX}/projects/{{name}}")
    def project(name: str) -> dict[str, Any]:
        return _spec_payload(root, name)

    @app.get(f"{API_PREFIX}/projects/{{name}}/jobs")
    def project_jobs(name: str) -> dict[str, Any]:
        _project_dir(root, name)
        rows = _jobs_payload(root, name)
        return {"jobs": rows, "count": len(rows)}

    @app.get(f"{API_PREFIX}/projects/{{name}}/jobs/{{job_id}}")
    def project_job(name: str, job_id: str) -> dict[str, Any]:
        _project_dir(root, name)
        for row in _jobs_payload(root, name):
            if row["id"] == job_id:
                return row
        raise HTTPException(status_code=404, detail=f"job 不存在：{job_id}")

    # 静态前端挂在最后：/api/* 先匹配，其余路径交给 SPA 的 index.html。
    if static_dir is not None:
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="web")

    return app
