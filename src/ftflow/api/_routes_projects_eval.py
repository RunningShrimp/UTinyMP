"""工程评测、LLM-as-a-Judge 与可视化配置/推荐子路由（从 routes_projects.py 拆出）。

严禁反向 import `ftflow.api.routes_projects`；与主路由共享 `ftflow.supervisor.service`
模块对象，以确保测试 monkeypatch `routes_projects.service.start_detached` 正常生效。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ftflow.api.common import (
    API_PREFIX,
    PROBLEM_MEDIA_TYPE,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    job_payload,
    problem_body,
    problem_response,
    project_dir,
    scrub,
    scrub_obj,
    target_failure,
)
from ftflow.core import (
    audit,
    drift,
    eval_report,
    generator,
    hardware,
    jobs,
    lifecycle,
    models,
    paths,
    runner,
    selector,
)
from ftflow.core.errors import (
    ERROR_APPROVAL_REQUIRED,
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_LEAK,
    FtwError,
)
from ftflow.supervisor import service


class EvalRequest(BaseModel):
    """触发基座 vs adapter 对比评测（ADR-0022 §4 / ADR-0028）。"""

    adapter: str = ""
    max_new_tokens: int = Field(default=256, ge=16, le=2048)


class EvalJudgeRequest(BaseModel):
    """平台侧 LLM Judge 请求（dry_run 免幂等键，执行需 confirm=true）。"""

    dry_run: bool = False
    confirm: bool = False
    max_samples: int = Field(
        default=eval_report.DEFAULT_JUDGE_SAMPLES,
        ge=1,
        le=eval_report.MAX_JUDGE_SAMPLES,
    )
    blind: bool = True
    dual_order: bool = False


class EfficiencyPatch(BaseModel):
    """可视化配置效率开关补丁（仅允许 4 个布尔可选键）。"""

    model_config = ConfigDict(extra="forbid")

    liger: bool | None = None
    flash_attn: bool | None = None
    packing: bool | None = None
    offload_optimizer: bool | None = None


class ConfigUpdateRequest(BaseModel):
    """PUT /api/projects/{name}/config 请求体（extra=forbid，严格边界校验）。"""

    model_config = ConfigDict(extra="forbid")

    epochs: int | None = Field(default=None, ge=1, le=20)
    lr: float | None = Field(default=None, ge=1.0e-7, le=1.0e-2)
    batch_size: int | None = Field(default=None, ge=1, le=64)
    grad_accum: int | None = Field(default=None, ge=1, le=128)
    cutoff_len: int | None = Field(default=None, ge=128, le=32768)
    lora_rank: int | None = Field(default=None, ge=1, le=256)
    lora_alpha: int | None = Field(default=None, ge=1, le=512)
    warmup_ratio: float | None = Field(default=None, ge=0.0, le=0.5)
    scheduler: Literal[
        "linear",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "constant",
        "constant_with_warmup",
    ] | None = None
    efficiency: EfficiencyPatch | None = None
    method: Literal["full", "lora", "qlora"] | None = None
    precision: Literal["bf16", "fp16"] | None = None
    model_id: str | None = Field(default=None, min_length=1, max_length=256)
    model_source: Literal["modelscope", "hf", "local", "http"] | None = None
    force_overwrite: bool = False

    @field_validator(
        "epochs", "lr", "batch_size", "grad_accum", "cutoff_len",
        "lora_rank", "lora_alpha", "warmup_ratio", mode="before",
    )
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("数值字段不接受布尔值")
        return value

    @field_validator("cutoff_len")
    @classmethod
    def _cutoff_multiple_of_64(cls, value: int | None) -> int | None:
        if value is not None and value % 64 != 0:
            raise ValueError("cutoff_len 必须是 64 的倍数")
        return value

    @field_validator("lr", "warmup_ratio")
    @classmethod
    def _finite_float(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("数值必须为有限浮点数")
        return value


def _drift_entries_for(proj_dir: Path) -> list[dict[str, Any]]:
    return [entry.to_dict() for entry in drift.detect_drift(proj_dir).drifts]


def _catalog_item_payload(
    root: Path,
    item: selector.CatalogModel,
    profile: hardware.HardwareProfile,
    budget: float | None,
) -> dict[str, Any]:
    vram_lora = round(selector.vram_est_gb(item.params_b, "lora"), 2)
    vram_qlora = round(selector.vram_est_gb(item.params_b, "qlora"), 2)
    vram_full = round(selector.vram_est_gb(item.params_b, "full"), 2)
    rec_method: str | None = None
    if budget is not None:
        if vram_lora <= budget:
            rec_method = "lora"
        elif profile.accelerator != "mps" and vram_qlora <= budget:
            rec_method = "qlora"
    return {
        **item.model_dump(mode="json"),
        "vram_lora_gb": vram_lora,
        "vram_qlora_gb": vram_qlora,
        "vram_full_gb": vram_full,
        "feasible": rec_method is not None,
        "recommended_method": rec_method,
        "liger_supported": item.family in selector.LIGER_FAMILIES,
        "cached": models.is_model_cached(root, item.id, hf_id=item.hf_id),
    }


def _enrich_recommend_payload(
    root: Path,
    proj_dir: Path,
    profile: hardware.HardwareProfile,
    recommendation: selector.Recommendation,
) -> dict[str, Any]:
    budget = selector.budget_gb(profile)
    sample_count = generator.project_sample_count(proj_dir)
    if recommendation.choices:
        choice = recommendation.choices[0]
        params_b = selector.params_b_of(choice.model)
        estimated_minutes: float | None = selector.estimate_duration_minutes(
            params_b,
            choice.method,
            sample_count,
            choice.hyperparams.epochs,
            profile.accelerator,
        )
        explanation: str | None = selector.plain_explanation(choice, profile, sample_count)
        presets: list[dict[str, Any]] = selector.preset_configs(choice, profile, sample_count)
    else:
        estimated_minutes = None
        explanation = None
        presets = []
    candidate_ids: list[str] = []
    for mid in [c.model for c in recommendation.choices] + [
        n.model for n in recommendation.alternatives if n.model
    ]:
        if mid not in candidate_ids:
            candidate_ids.append(mid)
    cached_models = [
        mid
        for mid in candidate_ids
        if models.is_model_cached(
            root,
            mid,
            hf_id=(
                cat.hf_id if (cat := selector.lookup_catalog_model(mid)) is not None else None
            ),
        )
    ]
    return {
        "hardware": profile.model_dump(mode="json"),
        "budget_gb": round(budget, 1) if budget is not None else None,
        "sample_count": sample_count,
        "explanation": explanation,
        "estimated_minutes": estimated_minutes,
        "presets": presets,
        "cached_models": cached_models,
    }


def _build_visual_patch(payload: ConfigUpdateRequest) -> generator.VisualConfigPatch:
    efficiency = (
        payload.efficiency.model_dump(exclude_none=True)
        if payload.efficiency is not None
        else None
    )
    return generator.VisualConfigPatch(
        epochs=payload.epochs,
        lr=payload.lr,
        batch_size=payload.batch_size,
        grad_accum=payload.grad_accum,
        cutoff_len=payload.cutoff_len,
        lora_rank=payload.lora_rank,
        lora_alpha=payload.lora_alpha,
        warmup_ratio=payload.warmup_ratio,
        scheduler=payload.scheduler,
        efficiency=efficiency,
        method=payload.method,
        precision=payload.precision,
        model_id=payload.model_id,
        model_source=payload.model_source,
    )


def _drift_conflict_response(
    root: Path, request: Request, exc: generator.ConfigDriftConflictError
) -> JSONResponse:
    body = problem_body(
        409,
        scrub(root, exc.message),
        request.url.path,
        type_uri=ERROR_APPROVAL_REQUIRED,
        code=EXIT_APPROVAL,
    )
    if exc.hint:
        body["hint"] = scrub(root, exc.hint)
    body["hand_edited_files"] = list(exc.hand_edited_files)
    body["adopted_files"] = list(exc.adopted_files)
    body["drifts"] = scrub_obj(root, exc.drifts)
    return JSONResponse(status_code=409, content=body, media_type=PROBLEM_MEDIA_TYPE)


def _replay_or_claim_config(
    root: Path, request: Request, scope: str, payload_obj: dict[str, Any]
) -> tuple[str, JSONResponse | None]:
    key = idempotency_key(request)
    fingerprint = jobs.request_fingerprint(payload_obj)
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
    if found and bound is not None:
        try:
            cached = json.loads(bound)
        except ValueError:
            cached = None
        if isinstance(cached, dict):
            cached["replayed"] = True
            return key, JSONResponse(status_code=200, content=cached)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
        return key, problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    return key, None


def _update_project_config_response(
    root: Path,
    name: str,
    payload: ConfigUpdateRequest,
    request: Request,
    target: str | None,
) -> JSONResponse:
    proj_dir = project_dir(root, name)
    scope = f"config:update:{name}"
    fp_payload = {**payload.model_dump(), "_target": target}
    key, replay = _replay_or_claim_config(root, request, scope, fp_payload)
    if replay is not None:
        return replay
    try:
        chosen = generator.recommend_target(proj_dir, target)
        profile = hardware.profile(chosen, root)
        opts = generator.ApplyConfigOptions(
            force_overwrite=payload.force_overwrite,
            actor="web",
            target_profile=profile,
            drift_checker=_drift_entries_for,
        )
        body = generator.apply_visual_config(
            root, name, _build_visual_patch(payload), options=opts
        )
    except generator.ConfigDriftConflictError as exc:
        jobs.idempotency_release(root, scope, key)
        return _drift_conflict_response(root, request, exc)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return target_failure(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    if isinstance(body.get("drift_after"), dict) and "drifts" in body["drift_after"]:
        body["drift_after"]["drifts"] = scrub_obj(root, body["drift_after"]["drifts"])
    try:
        jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    return JSONResponse(status_code=200, content=body)


def _checked_eval_project_path(root: Path, name: str) -> Path:
    project_dir(root, name)
    proj_path = root / "projects" / name
    paths.assert_no_symlink_chain(proj_path, root)
    return proj_path


def _validate_eval_adapter(proj_path: Path, adapter_arg: str) -> None:
    if not adapter_arg:
        return
    if "\x00" in adapter_arg:
        raise FtwError(
            "adapter 路径包含非法空字节",
            code=EXIT_CONFIG,
            hint="adapter 必须是当前工程内的相对路径",
        )
    adapter_rel = Path(adapter_arg)
    if adapter_rel.is_absolute() or ".." in adapter_rel.parts:
        raise FtwError(
            f"adapter 路径越出工程目录：{adapter_arg}",
            code=EXIT_CONFIG,
            hint="adapter 必须是当前工程内的相对路径",
        )
    target = proj_path / adapter_rel
    resolved = paths.assert_no_symlink_chain(target, proj_path)
    cfg = target / "adapter_config.json"
    paths.assert_no_symlink_chain(cfg, proj_path)
    if not resolved.is_dir() or not cfg.is_file():
        raise FtwError(
            f"adapter 目录缺少有效 adapter_config.json：{adapter_arg}",
            code=EXIT_CONFIG,
            hint="请选择包含 adapter_config.json 的实验目录",
        )


def _start_eval_job(
    root: Path, name: str, proj_path: Path, req: EvalRequest
) -> jobs.Job:
    report = audit.audit_overlaps(proj_path, require_splits=True)
    leakage_path = proj_path / "reports" / "leakage.json"
    paths.assert_no_symlink_chain(leakage_path.parent, root)
    paths.assert_no_symlink_chain(leakage_path, root)
    leakage_path.parent.mkdir(parents=True, exist_ok=True)
    leakage_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not report["ok"]:
        raise FtwError(
            str(report["message"]),
            code=int(report.get("exit_code", EXIT_LEAK)),
            hint="先修复数据分片重叠或缺失再运行评测",
        )
    adapter_arg = req.adapter.strip()
    _validate_eval_adapter(proj_path, adapter_arg)
    kind, command, argv = runner.describe_eval(
        proj_path, adapter=adapter_arg, max_new_tokens=req.max_new_tokens
    )
    return service.start_detached(root, name, kind, command, argv=argv)


def _judge_compact_ref(report: dict[str, Any], audit_ref: str) -> dict[str, Any]:
    return {
        "ref": eval_report.EVAL_JUDGE_REL_PATH,
        "status": report["status"],
        "provider": report["provider"],
        "model": report["model"],
        "blind": report["blind"],
        "dual_order": report.get("dual_order", False),
        "seed": report["seed"],
        "judged_count": report["judged_count"],
        "failed_count": report["failed_count"],
        "wins": report["wins"],
        "position_consistency_rate": report.get("position_consistency_rate"),
        "inconsistent_count": report.get("inconsistent_count", 0),
        "self_preference_warning": report.get("self_preference_warning"),
        "stopped_reason": report["stopped_reason"],
        "audit_ref": audit_ref,
    }


def _judge_response(
    root: Path,
    request: Request,
    compact: dict[str, Any],
    *,
    replayed: bool,
    report: dict[str, Any] | None = None,
) -> JSONResponse:
    if int(compact.get("judged_count", 0)) > 0:
        content: dict[str, Any] = {**compact, "replayed": replayed}
        if report is not None:
            content["report"] = report
        return JSONResponse(status_code=200, content=scrub_obj(root, content))
    body = problem_body(
        502,
        f"LLM Judge 全部样本评测失败（{compact.get('failed_count', 0)} 条）",
        request.url.path,
    )
    body.update({**compact, "replayed": replayed})
    return JSONResponse(
        status_code=502, content=scrub_obj(root, body), media_type=PROBLEM_MEDIA_TYPE
    )


def _replay_or_claim_judge(
    root: Path, request: Request, scope: str, req: EvalJudgeRequest
) -> tuple[str, JSONResponse | None]:
    key = idempotency_key(request)
    fingerprint = jobs.request_fingerprint(req.model_dump())
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
    if found and bound is not None:
        try:
            cached = json.loads(bound)
        except ValueError:
            cached = {"ref": eval_report.EVAL_JUDGE_REL_PATH, "status": "failed", "judged_count": 0}
        if not isinstance(cached, dict):
            cached = {"ref": eval_report.EVAL_JUDGE_REL_PATH, "status": "failed", "judged_count": 0}
        return key, _judge_response(root, request, cached, replayed=True)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
        return key, problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    return key, None


def _execute_eval_judge(
    root: Path, name: str, proj_path: Path, req: EvalJudgeRequest
) -> tuple[dict[str, Any], dict[str, Any]]:
    audit_path = root / "agent" / "audit" / f"{name}.jsonl"
    paths.assert_no_symlink_chain(audit_path.parent, root)
    paths.assert_no_symlink_chain(audit_path, root)
    opts = eval_report.JudgeRunOptions(
        confirm=req.confirm,
        max_samples=req.max_samples,
        blind=req.blind,
        dual_order=req.dual_order,
    )
    report = eval_report.run_eval_judge(root, proj_path, opts=opts)
    audit_record = scrub_obj(
        root,
        {
            "action": "eval.judge",
            "actor": "web",
            "max_samples": req.max_samples,
            "blind": req.blind,
            "dual_order": req.dual_order,
            "provider": report["provider"],
            "model": report["model"],
            "status": report["status"],
            "judged_count": report["judged_count"],
            "failed_count": report["failed_count"],
            "stopped_reason": report["stopped_reason"],
            "report_ref": eval_report.EVAL_JUDGE_REL_PATH,
        },
    )
    audit_ref = lifecycle.append_project_audit(root, name, audit_record)
    compact = scrub_obj(root, _judge_compact_ref(report, audit_ref))
    return compact, scrub_obj(root, report)


def _register_recommend_and_config_routes(router: APIRouter, root: Path) -> None:
    @router.get(f"{API_PREFIX}/projects/{{name}}/recommend")
    def project_recommend(
        name: str, request: Request, target: str | None = None
    ) -> JSONResponse:
        """硬件感知选型（00-overview §4.3、03-selector §4/§5）：只读 dry-run。"""
        if "apply" in request.query_params:
            raise HTTPException(
                status_code=422,
                detail="GET 不再应用推荐；改用 POST /api/projects/{name}/recommend/apply",
            )
        proj_dir = project_dir(root, name)
        try:
            chosen = generator.recommend_target(proj_dir, target)
            profile = hardware.profile(chosen, root)
            recommendation = generator.project_recommendation(proj_dir, profile)
        except FtwError as exc:
            return target_failure(root, request, exc)
        payload: dict[str, Any] = {
            "project": name,
            "target": chosen,
            "applied": False,
            **recommendation.model_dump(mode="json"),
            "spec_diff": None,
            **_enrich_recommend_payload(root, proj_dir, profile, recommendation),
        }
        generator.save_recommend_card(root, name, payload)
        return JSONResponse(status_code=200, content=payload)

    @router.put(f"{API_PREFIX}/projects/{{name}}/config")
    def update_project_config(
        name: str,
        payload: ConfigUpdateRequest,
        request: Request,
        target: str | None = None,
    ) -> JSONResponse:
        """漂移安全的可视化配置写回：双锁内检测漂移并原子重渲染双配方。"""
        return _update_project_config_response(root, name, payload, request, target)

    @router.post(f"{API_PREFIX}/projects/{{name}}/recommend/apply")
    def project_recommend_apply(
        name: str, request: Request, target: str | None = None
    ) -> JSONResponse:
        """把主推荐写进 Spec（L3 确认后的落盘半边，03-selector §5），带完整幂等生命周期。"""
        proj_dir = project_dir(root, name)
        scope = f"recommend:apply:{name}"
        key, replay = _replay_or_claim_config(
            root, request, scope, {"name": name, "target": target}
        )
        if replay is not None:
            return replay
        try:
            chosen = generator.recommend_target(proj_dir, target)
            profile = hardware.profile(chosen, root)
            recommendation = generator.project_recommendation(proj_dir, profile)
            if not recommendation.choices:
                raise FtwError(
                    "没有可写入的主推荐（task 不受支持或候选都放不下）",
                    code=EXIT_CONFIG,
                    hint="先换 target 或调整数据规模，再应用推荐",
                )
            diff = generator.apply_recommendation(proj_dir, recommendation.choices[0], chosen)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return target_failure(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        payload: dict[str, Any] = {
            "project": name,
            "target": chosen,
            "applied": True,
            **recommendation.model_dump(mode="json"),
            "spec_diff": diff,
        }
        try:
            generator.save_recommend_card(root, name, payload)
            jobs.idempotency_bind(root, scope, key, json.dumps(payload, ensure_ascii=False))
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        return JSONResponse(status_code=200, content=payload)


def _register_eval_endpoints(router: APIRouter, root: Path) -> None:
    @router.get(f"{API_PREFIX}/projects/{{name}}/adapters")
    def list_adapters(name: str, request: Request) -> JSONResponse:
        """枚举工程下有效 adapter 目录（降序、校验 adapter_config.json 与无软链逃逸）。"""
        try:
            proj_path = _checked_eval_project_path(root, name)
            adapters = runner.list_adapters(proj_path)
            newest = adapters[0]["path"] if adapters else None
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return JSONResponse(status_code=200, content={"adapters": adapters, "newest": newest})

    @router.post(f"{API_PREFIX}/projects/{{name}}/eval", status_code=202)
    def start_eval(
        name: str,
        request: Request,
        payload: EvalRequest | None = None,
    ) -> JSONResponse:
        """触发基座 vs adapter 评测（ADR-0022 §4 / ADR-0028）：前置 R2 审计与 adapter 校验。"""
        try:
            proj_path = _checked_eval_project_path(root, name)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        req = payload or EvalRequest()
        key = idempotency_key(request)
        scope = f"eval:{name}"
        fingerprint = jobs.request_fingerprint(req.model_dump())
        found, job_id = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and job_id is not None:
            return JSONResponse(
                status_code=200,
                content={
                    "job": job_payload(root, name, job_id),
                    "replayed": True,
                    "cli": f"ftflow eval {name}",
                },
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            job = _start_eval_job(root, name, proj_path, req)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, job.id)
        return JSONResponse(
            status_code=202,
            content={"job": job.to_dict(), "replayed": False, "cli": f"ftflow eval {name}"},
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/eval/judge")
    def eval_judge(
        name: str,
        request: Request,
        payload: EvalJudgeRequest | None = None,
    ) -> JSONResponse:
        """平台侧 LLM Judge：dry_run 免幂等键预估；执行需 confirm=true 并记 R4 审计。"""
        try:
            proj_path = _checked_eval_project_path(root, name)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        req = payload or EvalJudgeRequest()
        if req.dry_run:
            try:
                plan = eval_report.plan_eval_judge(
                    root,
                    proj_path,
                    max_samples=req.max_samples,
                    blind=req.blind,
                    dual_order=req.dual_order,
                )
            except FtwError as exc:
                return ftw_problem_response(root, request, exc)
            return JSONResponse(status_code=200, content=scrub_obj(root, plan))
        scope = f"eval_judge:{name}"
        key, replay = _replay_or_claim_judge(root, request, scope, req)
        if replay is not None:
            return replay
        try:
            compact, report = _execute_eval_judge(root, name, proj_path, req)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        try:
            jobs.idempotency_bind(root, scope, key, json.dumps(compact, ensure_ascii=False))
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        return _judge_response(root, request, compact, replayed=False, report=report)


def register_eval_routes(router: APIRouter, root: Path) -> None:
    """向工程子路由注册推荐、可视化配置、adapter 枚举、评测与 Judge 端点。"""
    _register_recommend_and_config_routes(router, root)
    _register_eval_endpoints(router, root)
