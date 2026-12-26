"""环境体检与受审批保护的自举修复子路由（REQ-ONB-004）。"""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ftflow.api.common import (
    API_PREFIX,
    AppContext,
    FtwHTTPException,
    idempotency_key,
    idempotent_lookup,
    problem_response,
    relative_loc,
    scrub_obj,
)
from ftflow.core import doctor, jobs
from ftflow.deploy import remote

TARGET_ALIAS_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$"
TARGET_ALIAS_RE = re.compile(TARGET_ALIAS_PATTERN)


class DoctorFixRequest(BaseModel):
    """环境修复请求体（强制 R4 显式 confirm）。"""

    model_config = ConfigDict(extra="forbid")

    confirm: bool = False
    target: str | None = Field(default=None, max_length=32)


def _normalize_target(raw: str | None) -> str:
    if raw is None:
        return ""
    value = raw.strip()
    if not value:
        return ""
    if not TARGET_ALIAS_RE.fullmatch(value):
        raise FtwHTTPException(
            422,
            "target 别名不合法",
            hint="仅允许字母、数字、点、下划线与连字符，须以字母或数字开头，长度 1-32",
        )
    return value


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
    payload = {
        "ok": bool(result["ok"]),
        "applied": result["applied"],
        "audit_ref": relative_loc(root, str(result["audit_path"])),
        "before": result["before"],
        "after": result["after"],
    }
    return dict(scrub_obj(root, payload))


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
        """受 R1/R7 与 R4 守卫保护的白名单修复，支持 Idempotency-Key 重放。"""
        key = idempotency_key(request)
        target = _normalize_target(payload.target)
        scope = "doctor:fix"
        fingerprint = jobs.request_fingerprint({"confirm": payload.confirm, "target": target})
        found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and bound is not None:
            try:
                cached = json.loads(bound)
            except ValueError:
                cached = {"ok": False, "applied": [], "audit_ref": "", "before": [], "after": []}
            return JSONResponse(status_code=200, content=scrub_obj(root, cached))
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            content = _doctor_fix_payload(ctx, target, payload.confirm)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, json.dumps(content, ensure_ascii=False))
        return JSONResponse(status_code=200, content=content)

    return router
