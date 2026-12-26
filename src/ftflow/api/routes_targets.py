"""远程目标子路由（M7 远程页）：登记、删除、探测、状态与 agent 部署。"""

from __future__ import annotations

import threading
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ftflow.api.common import (
    API_PREFIX,
    TARGET_ALIAS_PATTERN,
    AppContext,
    problem_response,
    scrub,
    scrub_obj,
    target_failure,
)
from ftflow.core.errors import FtwError
from ftflow.deploy import remote

# 同一别名的部署串行：双击不会起两个安装进程，也不会抢同一个端口。
_TARGET_LOCKS: dict[str, threading.Lock] = {}
_TARGET_LOCKS_GUARD = threading.Lock()


def _target_lock(alias: str) -> threading.Lock:
    with _TARGET_LOCKS_GUARD:
        return _TARGET_LOCKS.setdefault(alias, threading.Lock())


class TargetAddRequest(BaseModel):
    """登记一台远端主机；别名只允许字母数字与 ._-。"""

    alias: str = Field(pattern=TARGET_ALIAS_PATTERN)
    host: str = Field(min_length=1, max_length=253)
    user: str = Field(default=remote.DEFAULT_USER, pattern=r"^[A-Za-z0-9._-]{1,32}$")
    port: int = Field(default=22, ge=1, le=65535)
    key: str | None = Field(default=None, max_length=4096)


class TargetTestRequest(BaseModel):
    """首次连一台机器要人确认指纹；确认后本次探测才接受新指纹。"""

    accept_new_host_key: bool = False


class TargetDeployRequest(BaseModel):
    """装/升级远端 agent；unit=auto 时由目标机 systemd 与 linger 决定。"""

    python: str | None = Field(default=None, max_length=4096, pattern=r"^[A-Za-z0-9/._~-]+$")
    port: int = Field(default=0, ge=0, le=65535)
    force: bool = False
    unit: str = Field(default="auto", pattern="^(auto|systemd|nohup)$")


def _public_target(alias: str, record: dict[str, Any]) -> dict[str, Any]:
    """登记记录 → 响应体：私钥路径只在存储里留，响应不回显（AGENTS §2.1 #1）。"""
    public = dict(record)
    public.pop("key", None)
    return {"alias": alias, **public}


def build_router(ctx: AppContext) -> APIRouter:
    """装配远程目标路由。"""
    root = ctx.root
    router = APIRouter()

    @router.get(f"{API_PREFIX}/targets")
    def targets_list() -> dict[str, Any]:
        rows = [
            _public_target(alias, record)
            for alias, record in sorted(remote.list_remotes(root).items())
        ]
        return {"targets": rows, "count": len(rows)}

    @router.post(f"{API_PREFIX}/targets", status_code=201)
    def targets_add(payload: TargetAddRequest, request: Request) -> JSONResponse:
        try:
            record = remote.add_remote(
                root, payload.alias, payload.host, payload.user, payload.port, payload.key
            )
        except FtwError as exc:
            status = 409 if "已存在" in str(exc) else 422
            return problem_response(request, status, scrub(root, str(exc)), code=exc.code)
        return JSONResponse(status_code=201, content=_public_target(payload.alias, record))

    @router.delete(f"{API_PREFIX}/targets/{{alias}}")
    def targets_remove(alias: str, request: Request) -> JSONResponse:
        try:
            remote.remove_remote(root, alias)
        except FtwError as exc:
            return problem_response(request, 404, scrub(root, str(exc)), code=exc.code)
        return JSONResponse(status_code=200, content={"alias": alias, "removed": True})

    @router.post(f"{API_PREFIX}/targets/{{alias}}/test")
    def targets_test(
        alias: str, request: Request, payload: TargetTestRequest | None = None
    ) -> JSONResponse:
        """一次 ssh 往返：内核、Python、GPU 工具、agent 目录是否存在。"""
        accept_new = bool(payload.accept_new_host_key) if payload else False
        try:
            remote.ensure_host_key(root, alias, accept_new=accept_new)
            result = remote.probe(root, alias)
        except FtwError as exc:
            return target_failure(root, request, exc)
        result["cli"] = f"ftflow target test {alias}"
        return JSONResponse(status_code=200, content=scrub_obj(root, result))

    @router.get(f"{API_PREFIX}/targets/{{alias}}/status")
    def targets_status(alias: str, request: Request) -> JSONResponse:
        try:
            payload = remote.status(root, alias)
        except FtwError as exc:
            return target_failure(root, request, exc)
        payload["cli"] = f"ftflow target status {alias}"
        return JSONResponse(status_code=200, content=scrub_obj(root, payload))

    @router.post(f"{API_PREFIX}/targets/{{alias}}/deploy", status_code=202)
    def targets_deploy(
        alias: str, payload: TargetDeployRequest, request: Request
    ) -> JSONResponse:
        """装/升级 agent 并自启；unit 透传给 remote.deploy。"""
        with _target_lock(alias):
            try:
                result = remote.deploy(
                    root,
                    alias,
                    python=payload.python,
                    port=payload.port,
                    force=payload.force,
                    unit=payload.unit,
                )
            except FtwError as exc:
                return target_failure(root, request, exc)
        result["cli"] = f"ftflow target deploy {alias}"
        return JSONResponse(status_code=202, content=scrub_obj(root, result))

    return router
