"""项目生命周期与一键教程子路由（REQ-ONB-001, REQ-ONB-005 / ADR-0025）。"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ftflow.api.common import (
    API_PREFIX,
    AppContext,
    FtwHTTPException,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    problem_response,
    project_dir,
    scrub_obj,
    spec_payload,
)
from ftflow.core import jobs, lifecycle, tutorial
from ftflow.core.errors import FtwError


class RenameRequest(BaseModel):
    """重命名工程中文显示名（slug 不变，零代码漂移）。"""

    model_config = ConfigDict(extra="forbid")

    display_name: str = Field(max_length=80)


class CloneRequest(BaseModel):
    """克隆工程配置骨架。"""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    display_name: str | None = Field(default=None, max_length=80)


class CheckpointCleanRequest(BaseModel):
    """受 R1/R4/R6/R8 保护的 checkpoint 清理请求。"""

    model_config = ConfigDict(extra="forbid")

    confirm: bool = False
    keep_latest_resumable: bool = True


class ConfirmRequest(BaseModel):
    """二阶段回收站与彻底删除确认体。"""

    model_config = ConfigDict(extra="forbid")

    confirm: bool | None = None


@dataclass(frozen=True)
class _IdemSpec:
    scope: str
    key: str
    payload: Any
    status_code: int = 200


def _effective_confirm(payload: ConfirmRequest | None, query_confirm: bool | None) -> bool:
    if payload is not None and payload.confirm is not None:
        return bool(payload.confirm)
    return bool(query_confirm)


def _decode_cached(bound: str) -> dict[str, Any]:
    try:
        parsed = json.loads(bound)
    except ValueError as exc:
        raise FtwHTTPException(500, "缓存的幂等响应不可读") from exc
    if not isinstance(parsed, dict):
        raise FtwHTTPException(500, "缓存的幂等响应格式异常")
    return parsed


def _persist_replay(root: Path, spec: _IdemSpec, content: dict[str, Any]) -> None:
    if not jobs.store_path(root).parent.is_dir():
        return
    fingerprint = jobs.request_fingerprint(spec.payload)
    if not jobs.idempotency_claim(root, spec.scope, spec.key, fingerprint=fingerprint):
        return
    try:
        jobs.idempotency_bind(
            root, spec.scope, spec.key, json.dumps(content, ensure_ascii=False)
        )
    except BaseException:
        jobs.idempotency_release(root, spec.scope, spec.key)
        raise


def _handle_trash_error(root: Path, request: Request, exc: FtwError) -> JSONResponse:
    if isinstance(exc, lifecycle.TrashNotFoundError):
        return problem_response(request, 404, str(exc.message), code=exc.code)
    return ftw_problem_response(root, request, exc)


def _run_idempotent(
    ctx: AppContext,
    request: Request,
    spec: _IdemSpec,
    action: Callable[[], dict[str, Any]],
) -> JSONResponse:
    """统一处理生命周期写接口的幂等查重、延迟建库（保护 R4 零副作用）与重放。"""
    root = ctx.root
    fingerprint = jobs.request_fingerprint(spec.payload)
    if not jobs.store_path(root).is_file():
        try:
            content = scrub_obj(root, action())
        except FtwError as exc:
            return _handle_trash_error(root, request, exc)
        _persist_replay(root, spec, content)
        return JSONResponse(status_code=spec.status_code, content={**content, "replayed": False})
    found, bound = idempotent_lookup(root, spec.scope, spec.key, fingerprint=fingerprint)
    if found and bound is not None:
        return JSONResponse(
            status_code=spec.status_code,
            content={**scrub_obj(root, _decode_cached(bound)), "replayed": True},
        )
    if found or not jobs.idempotency_claim(root, spec.scope, spec.key, fingerprint=fingerprint):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        content = scrub_obj(root, action())
    except FtwError as exc:
        jobs.idempotency_release(root, spec.scope, spec.key)
        return _handle_trash_error(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, spec.scope, spec.key)
        raise
    jobs.idempotency_bind(root, spec.scope, spec.key, json.dumps(content, ensure_ascii=False))
    return JSONResponse(status_code=spec.status_code, content={**content, "replayed": False})


def _register_project_routes(router: APIRouter, ctx: AppContext) -> None:
    root = ctx.root

    @router.post(f"{API_PREFIX}/projects/tutorial", status_code=201)
    def create_tutorial(request: Request) -> JSONResponse:
        spec = _IdemSpec("project:tutorial", idempotency_key(request), {}, status_code=201)

        def action() -> dict[str, Any]:
            result = tutorial.create_tutorial_project(root)
            return {
                "project": spec_payload(root, result["name"]),
                "tutorial": result,
                "origin": tutorial.TUTORIAL_ORIGIN,
            }

        return _run_idempotent(ctx, request, spec, action)

    @router.patch(f"{API_PREFIX}/projects/{{name}}")
    def rename_project(name: str, payload: RenameRequest, request: Request) -> JSONResponse:
        project_dir(root, name)
        spec = _IdemSpec(f"project:rename:{name}", idempotency_key(request), payload.model_dump())
        return _run_idempotent(
            ctx,
            request,
            spec,
            lambda: {
                **lifecycle.rename_display_name(root, name, payload.display_name),
                "project": spec_payload(root, name),
            },
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/clone", status_code=201)
    def clone_project(name: str, payload: CloneRequest, request: Request) -> JSONResponse:
        project_dir(root, name)
        spec = _IdemSpec(
            f"project:clone:{name}",
            idempotency_key(request),
            payload.model_dump(),
            status_code=201,
        )

        def action() -> dict[str, Any]:
            opts = lifecycle.CloneOptions(name=payload.name, display_name=payload.display_name)
            result = lifecycle.clone_project(root, name, opts)
            return {**result, "project": spec_payload(root, result["name"])}

        return _run_idempotent(ctx, request, spec, action)


def _register_cleanup_routes(router: APIRouter, ctx: AppContext) -> None:
    root = ctx.root

    @router.get(f"{API_PREFIX}/projects/{{name}}/disk")
    def project_disk(name: str, request: Request) -> JSONResponse:
        project_dir(root, name)
        try:
            body = scrub_obj(root, lifecycle.disk_usage(root, name))
            return JSONResponse(status_code=200, content=body)
        except FtwError as exc:
            return _handle_trash_error(root, request, exc)

    @router.post(f"{API_PREFIX}/projects/{{name}}/checkpoints/clean")
    def clean_checkpoints(
        name: str, payload: CheckpointCleanRequest, request: Request
    ) -> JSONResponse:
        project_dir(root, name)
        spec = _IdemSpec(
            f"project:checkpoints:{name}", idempotency_key(request), payload.model_dump()
        )
        return _run_idempotent(
            ctx,
            request,
            spec,
            lambda: lifecycle.clean_checkpoints(
                root,
                name,
                confirm=payload.confirm,
                keep_latest_resumable=payload.keep_latest_resumable,
            ),
        )

    @router.delete(f"{API_PREFIX}/projects/{{name}}")
    def delete_project(
        name: str,
        request: Request,
        payload: ConfirmRequest | None = None,
        confirm: bool | None = Query(default=None),
    ) -> JSONResponse:
        effective = _effective_confirm(payload, confirm)
        spec = _IdemSpec(f"project:delete:{name}", idempotency_key(request), {"confirm": effective})

        def action() -> dict[str, Any]:
            project_dir(root, name)
            return lifecycle.trash_project(root, name, confirm=effective)

        return _run_idempotent(ctx, request, spec, action)


def _register_trash_routes(router: APIRouter, ctx: AppContext) -> None:
    root = ctx.root

    @router.get(f"{API_PREFIX}/trash")
    def list_trash(request: Request) -> JSONResponse:
        try:
            items = scrub_obj(root, lifecycle.list_trash(root))
        except FtwError as exc:
            return _handle_trash_error(root, request, exc)
        return JSONResponse(status_code=200, content={"items": items, "count": len(items)})

    @router.post(f"{API_PREFIX}/trash/{{trash_id}}/restore")
    def restore_trash(trash_id: str, request: Request) -> JSONResponse:
        spec = _IdemSpec(f"trash:restore:{trash_id}", idempotency_key(request), {})
        return _run_idempotent(
            ctx, request, spec, lambda: lifecycle.restore_project(root, trash_id)
        )

    @router.delete(f"{API_PREFIX}/trash/{{trash_id}}")
    def purge_trash(
        trash_id: str,
        request: Request,
        payload: ConfirmRequest | None = None,
        confirm: bool | None = Query(default=None),
    ) -> JSONResponse:
        effective = _effective_confirm(payload, confirm)
        key = idempotency_key(request)
        scope = f"trash:purge:{trash_id}"
        spec = _IdemSpec(scope, key, {"confirm": effective})
        return _run_idempotent(
            ctx,
            request,
            spec,
            lambda: lifecycle.purge_trash(
                root, trash_id, confirm=effective, keep_idempotency_key=(scope, key)
            ),
        )


def build_router(ctx: AppContext) -> APIRouter:
    """装配一键教程、生命周期操作与二阶段回收站路由。"""
    router = APIRouter()
    _register_project_routes(router, ctx)
    _register_cleanup_routes(router, ctx)
    _register_trash_routes(router, ctx)
    return router
