"""工作区设置中心子路由（REQ-ONB-003）：脱敏读取、三态更新与连通性探测。"""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from ftflow.api.common import (
    API_PREFIX,
    AppContext,
    idempotency_key,
    idempotent_lookup,
    problem_response,
    scrub_obj,
)
from ftflow.core import jobs, settings

SettingsUpdateRequest = settings.SettingsPatch


class SettingsTestRequest(BaseModel):
    """端点连通性探测请求体（可选临时覆盖项，不落盘）。"""

    model_config = ConfigDict(extra="forbid")

    slot: Literal["chat_llm", "distill_teacher", "eval_judge"]
    overrides: settings.LlmSlotPatch | None = None


def _resolve_probe(
    req: SettingsTestRequest,
    slot_cfg: settings.LlmSlotSettings,
    saved_key: str,
    *,
    extra_scrub: tuple[str, ...] = (),
) -> settings.EndpointProbe:
    eff_cfg, eff_key = settings.apply_slot_patch(slot_cfg, saved_key, req.overrides)
    if req.overrides is not None and req.overrides.api_key is None:
        saved_base = settings.normalize_base_url(slot_cfg.base_url)
        eff_base = settings.normalize_base_url(eff_cfg.base_url)
        saved_prov = slot_cfg.provider.strip().lower()
        eff_prov = eff_cfg.provider.strip().lower()
        if not saved_base or eff_base != saved_base or eff_prov != saved_prov:
            eff_key = ""
    return settings.EndpointProbe(
        slot=req.slot,
        provider=eff_cfg.provider,
        base_url=eff_cfg.base_url,
        model=eff_cfg.model,
        api_key=eff_key,
        extra_scrub=extra_scrub,
    )


def build_router(ctx: AppContext) -> APIRouter:
    """装配设置中心三条路由：GET/PUT /api/settings 与 POST /api/settings/test。"""
    root = ctx.root
    router = APIRouter()

    @router.get(f"{API_PREFIX}/settings")
    def get_settings() -> dict[str, Any]:
        """脱敏设置视图：绝不返回明文密钥，仅返回 has_* 与掩码预览。"""
        return dict(scrub_obj(root, settings.public_settings_view(root)))

    @router.put(f"{API_PREFIX}/settings")
    def put_settings(payload: SettingsUpdateRequest, request: Request) -> JSONResponse:
        """三态更新设置与 0600 机密库：省略/null 不变、""/clear 清空、非空更新。"""
        key = idempotency_key(request)
        scope = "settings:update"
        fingerprint = jobs.request_fingerprint(payload.model_dump())
        found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and bound is not None:
            view = scrub_obj(root, settings.public_settings_view(root))
            return JSONResponse(status_code=200, content=view)
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            view = settings.update_settings(root, payload)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, "ok")
        return JSONResponse(status_code=200, content=scrub_obj(root, view))

    @router.post(f"{API_PREFIX}/settings/test")
    def test_settings(payload: SettingsTestRequest, request: Request) -> JSONResponse:
        """探测指定 LLM 槽位连通性：错误细节按工作区与临时密钥双源脱敏。"""
        key = idempotency_key(request)
        scope = f"settings:test:{payload.slot}"
        fingerprint = jobs.request_fingerprint(payload.model_dump())
        found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and bound is not None:
            try:
                cached = json.loads(bound)
            except ValueError:
                cached = {"ok": False, "latency_ms": 0, "detail": "缓存探测结果不可读"}
            return JSONResponse(status_code=200, content=scrub_obj(root, cached))
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            slot_cfg, saved_key = settings.resolve_slot(root, payload.slot)
            extra = tuple(
                value for value in (saved_key, *settings.secret_values_for_scrub(root)) if value
            )
            probe = _resolve_probe(payload, slot_cfg, saved_key, extra_scrub=extra)
            raw_result = settings.probe_endpoint(probe)
            scrub_all = (*extra, probe.api_key) if probe.api_key else extra
            cleaned = {
                **raw_result,
                "detail": settings.scrub_secrets(str(raw_result.get("detail") or ""), scrub_all),
            }
            content = scrub_obj(root, cleaned)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, json.dumps(content, ensure_ascii=False))
        return JSONResponse(status_code=200, content=content)

    return router
