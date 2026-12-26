"""环境体检与受审批保护的自举修复子路由（REQ-ONB-004）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ftflow.api.common import (
    API_PREFIX,
    TARGET_ALIAS_RE,
    AppContext,
    FtwHTTPException,
    idempotency_key,
    idempotent_lookup,
    problem_response,
    scrub_obj,
)
from ftflow.core import doctor, jobs
from ftflow.deploy import remote

FIX_IDEMPOTENCY_SCOPE = "doctor:fix"


class DoctorFixRequest(BaseModel):
    """环境修复请求体（强制 R4 显式 confirm）。"""

    model_config = ConfigDict(extra="forbid")

    confirm: bool = False
    target: str | None = Field(default=None, max_length=32)


def _normalize_target(raw: str | None) -> str:
    if raw is None or raw == "":
        return ""
    if not TARGET_ALIAS_RE.fullmatch(raw):
        raise FtwHTTPException(
            422,
            "target 别名不合法",
            hint="仅允许字母、数字、点、下划线与连字符，须以字母或数字开头，长度 1-32",
        )
    return raw


def _parse_cached_fix(bound: str) -> dict[str, Any]:
    try:
        cached = json.loads(bound)
    except ValueError as exc:
        raise FtwHTTPException(500, "缓存的体检修复结果不可读") from exc
    if not isinstance(cached, dict):
        raise FtwHTTPException(500, "缓存的体检修复结果格式异常")
    return cached


def _doctor_get_payload(ctx: AppContext, target: str) -> dict[str, Any]:
    root = ctx.root
    checks = doctor.run_checks(root, target=target, remote_check_fn=remote.doctor_remote_checker)
    plan = doctor.plan_fixes(root, checks)
    has_error = any(not item.ok and item.severity == "error" for item in checks)
    payload = {
        "ok": not has_error,
        "target": target or None,
        "checks": [item.to_dict() for item in checks],
        "plan": plan,
        "running_jobs_count": len(jobs.active_jobs(root)),
    }
    return dict(scrub_obj(root, payload))


def _doctor_fix_payload(ctx: AppContext, target: str, confirm: bool) -> dict[str, Any]:
    root = ctx.root
    checks = doctor.run_checks(root, target=target, remote_check_fn=remote.doctor_remote_checker)
    result = doctor.apply_fixes(
        root,
        checks,
        options=doctor.FixOptions(
            yes=confirm,
            actor="web",
            approved_by="web:confirmed",
            target=target,
            remote_check_fn=remote.doctor_remote_checker,
        ),
    )
    audit_path = Path(str(result["audit_path"]))
    audit_ref = (
        doctor.AUDIT_REL_PATH.as_posix() if (result["applied"] or audit_path.is_file()) else ""
    )
    payload = {
        "ok": bool(result["ok"]),
        "applied": result["applied"],
        "audit_ref": audit_ref,
        "before": result["before"],
        "after": result["after"],
    }
    return dict(scrub_obj(root, payload))


def _persist_replay(root: Path, key: str, fingerprint: str, content: dict[str, Any]) -> None:
    if not jobs.store_path(root).parent.is_dir():
        return
    if not jobs.idempotency_claim(root, FIX_IDEMPOTENCY_SCOPE, key, fingerprint=fingerprint):
        return
    try:
        jobs.idempotency_bind(
            root, FIX_IDEMPOTENCY_SCOPE, key, json.dumps(content, ensure_ascii=False)
        )
    except BaseException:
        jobs.idempotency_release(root, FIX_IDEMPOTENCY_SCOPE, key)
        raise


def _handle_fix_with_store(
    ctx: AppContext, request: Request, key: str, payload: DoctorFixRequest
) -> JSONResponse:
    root = ctx.root
    target = payload.target or ""
    fingerprint = jobs.request_fingerprint({"confirm": payload.confirm, "target": target})
    found, bound = idempotent_lookup(root, FIX_IDEMPOTENCY_SCOPE, key, fingerprint=fingerprint)
    if found and bound is not None:
        return JSONResponse(status_code=200, content=scrub_obj(root, _parse_cached_fix(bound)))
    if found or not jobs.idempotency_claim(
        root, FIX_IDEMPOTENCY_SCOPE, key, fingerprint=fingerprint
    ):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        content = _doctor_fix_payload(ctx, target, payload.confirm)
    except BaseException:
        jobs.idempotency_release(root, FIX_IDEMPOTENCY_SCOPE, key)
        raise
    jobs.idempotency_bind(
        root, FIX_IDEMPOTENCY_SCOPE, key, json.dumps(content, ensure_ascii=False)
    )
    return JSONResponse(status_code=200, content=content)


def build_router(ctx: AppContext) -> APIRouter:
    """装配环境体检两条路由：GET /api/doctor 与 POST /api/doctor/fix。"""
    root = ctx.root
    router = APIRouter()

    @router.get(f"{API_PREFIX}/doctor")
    def get_doctor(target: str | None = Query(default=None)) -> dict[str, Any]:
        """L1 只读环境体检（零副作用），不修改全局 remote checker。"""
        return _doctor_get_payload(ctx, _normalize_target(target))

    @router.post(f"{API_PREFIX}/doctor/fix")
    def post_doctor_fix(payload: DoctorFixRequest, request: Request) -> JSONResponse:
        """受 R1/R7 与 R4 守卫保护的白名单修复，延迟建库避免绕过 R4 确认门。"""
        key = idempotency_key(request)
        target = _normalize_target(payload.target)
        if jobs.store_path(root).is_file():
            normalized = DoctorFixRequest(confirm=payload.confirm, target=target or None)
            return _handle_fix_with_store(ctx, request, key, normalized)
        content = _doctor_fix_payload(ctx, target, payload.confirm)
        fingerprint = jobs.request_fingerprint({"confirm": payload.confirm, "target": target})
        _persist_replay(root, key, fingerprint, content)
        return JSONResponse(status_code=200, content=content)

    return router
