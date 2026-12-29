"""双源模型缓存查询、后台流式拉取、ROI 测算与 RFT 评分器预览 API 子路由（REQ-ECO-002）。"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ftflow.api.common import (
    API_PREFIX,
    AppContext,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    job_payload,
    problem_response,
    project_dir,
    scrub_obj,
    valid_project,
)
from ftflow.core import jobs, models, paths, rft_graders, roi, runner, upgrade_regression
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.spec import Strict
from ftflow.supervisor import service

ALLOWED_PULL_SOURCES = frozenset({"modelscope", "hf"})


class ModelCacheQuery(BaseModel):
    """模型缓存只读查询参数（打包保持路由处理函数参数 <= 5）。"""

    model_config = ConfigDict(extra="forbid")

    model_id: str | None = Field(default=None, min_length=1, max_length=256)
    source: Literal["modelscope", "hf", "local", "http"] | None = None
    hf_id: str | None = Field(default=None, min_length=1, max_length=256)


class ModelPullRequest(BaseModel):
    """后台模型拉取请求体（禁 extra 字段）。"""

    model_config = ConfigDict(extra="forbid")

    model_id: str | None = Field(default=None, min_length=1, max_length=256)
    source: Literal["modelscope", "hf", "local", "http"] | None = None
    revision: str | None = Field(default=None, min_length=1, max_length=128)


class RftGraderTestRequest(Strict):
    """RFT 评分器批量试算请求体（禁 extra 字段，默认关闭 python_sandbox）。"""

    spec: rft_graders.GraderSpec
    samples: list[rft_graders.GraderSample] = Field(min_length=1, max_length=20)
    allow_python_sandbox: bool = False


def _safe_proj_dir(root: Path, name: str) -> Path:
    if "\x00" in name:
        raise FtwError("工程名不能包含空字节", code=EXIT_CONFIG)
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=404, detail=f"工程不存在：{name}")
    paths.assert_no_symlink_chain(root / "projects" / name, root)
    return project_dir(root, name)


def _resolve_target_model(
    root: Path,
    name: str,
    model_id: str | None,
    source: str | None,
    *,
    proj_dir: Path,
) -> tuple[Path, str, str]:
    if model_id is None or source is None:
        proj_dir, project = valid_project(root, name)
        eff_model_id = model_id if model_id is not None else project.model.id
        eff_source = source if source is not None else project.model.source
        return proj_dir, eff_model_id, eff_source
    return proj_dir, model_id, source


def _handle_model_cache(
    root: Path, name: str, query: ModelCacheQuery, request: Request
) -> JSONResponse:
    try:
        proj_dir = _safe_proj_dir(root, name)
        _proj_dir, eff_model_id, eff_source = _resolve_target_model(
            root, name, query.model_id, query.source, proj_dir=proj_dir
        )
        if query.model_id is not None:
            models.validate_strict_hub_id(query.model_id)
        if query.hf_id is not None:
            models.validate_strict_hub_id(query.hf_id)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    info = models.model_cache_info(root, eff_model_id, source=eff_source, hf_id=query.hf_id)
    return JSONResponse(
        status_code=200,
        content=scrub_obj(root, {"model_id": eff_model_id, **info}),
    )


def _validate_pull_inputs(
    root: Path, name: str, payload: ModelPullRequest, proj_dir: Path
) -> tuple[Path, str, str]:
    proj_dir, eff_model_id, eff_source = _resolve_target_model(
        root, name, payload.model_id, payload.source, proj_dir=proj_dir
    )
    if eff_source not in ALLOWED_PULL_SOURCES:
        raise FtwError(
            f"不支持从 {eff_source} 拉取模型",
            code=EXIT_CONFIG,
            hint="仅支持 modelscope 或 hf 来源",
        )
    models.validate_strict_hub_id(eff_model_id)
    if payload.revision is not None:
        models.validate_revision(payload.revision)
    return proj_dir, eff_model_id, eff_source


def _replay_pull_response(
    root: Path, name: str, bound_job_id: str, target: tuple[str, str]
) -> JSONResponse:
    eff_model_id, eff_source = target
    job_data = job_payload(root, name, bound_job_id)
    body: dict[str, Any] = {
        "job_id": bound_job_id,
        "status": job_data.get("status"),
        "kind": job_data.get("kind"),
        "model_id": eff_model_id,
        "source": eff_source,
        "sse_url": f"/api/projects/{name}/jobs/{bound_job_id}/events",
        "replayed": True,
    }
    return JSONResponse(status_code=200, content=scrub_obj(root, body))


def _dispatch_model_pull(
    root: Path, name: str, payload: ModelPullRequest, request: Request
) -> JSONResponse:
    try:
        proj_dir = _safe_proj_dir(root, name)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    key = idempotency_key(request)
    try:
        proj_dir, eff_model_id, eff_source = _validate_pull_inputs(root, name, payload, proj_dir)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    scope = f"model_pull:{name}"
    fp = jobs.request_fingerprint(
        {"model_id": eff_model_id, "source": eff_source, "revision": payload.revision}
    )
    found, bound_job_id = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound_job_id is not None:
        return _replay_pull_response(root, name, bound_job_id, (eff_model_id, eff_source))
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的拉取请求正在处理，稍后重试")
    try:
        opts = runner.ModelPullOptions(
            model_id=eff_model_id,
            source=eff_source,
            revision=payload.revision,
        )
        kind, command, argv = runner.describe_model_pull(root, proj_dir, opts)
        job = service.start_detached(root, name, kind, command, argv=argv)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    # Fail-safe：start_detached 已拉起 worker，bind 失败也绝不释放幂等键以防重复派发。
    jobs.idempotency_bind(root, scope, key, job.id)
    body = {
        "job_id": job.id,
        "status": job.status,
        "kind": job.kind,
        "model_id": eff_model_id,
        "source": eff_source,
        "sse_url": f"/api/projects/{name}/jobs/{job.id}/events",
        "replayed": False,
    }
    return JSONResponse(status_code=202, content=scrub_obj(root, body))


def _handle_rft_grader_test(
    root: Path, payload: RftGraderTestRequest, request: Request
) -> JSONResponse:
    """处理 RFT 评分器 HTTP 试算请求（严禁 HTTP 端自授 python_sandbox 权限）。"""
    if payload.allow_python_sandbox:
        return ftw_problem_response(
            root,
            request,
            FtwError(
                "HTTP 接口禁用 python_sandbox 执行，请改用受控本地 CLI/容器执行",
                code=EXIT_CONFIG,
            ),
        )
    try:
        report = rft_graders.evaluate_batch(
            payload.spec,
            payload.samples,
            allow_python_sandbox=False,
        )
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    return JSONResponse(
        status_code=200,
        content=scrub_obj(root, report.model_dump(mode="json")),
    )


def _handle_upgrade_plan(
    root: Path,
    name: str,
    payload: upgrade_regression.UpgradePlanRequest,
    request: Request,
) -> JSONResponse:
    try:
        _safe_proj_dir(root, name)
        plan = upgrade_regression.plan_model_upgrade(root, name, payload)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    return JSONResponse(status_code=200, content=scrub_obj(root, plan))


def _replay_upgrade_report(
    root: Path, name: str, bound_report_id: str, request: Request
) -> JSONResponse:
    try:
        saved = upgrade_regression.get_upgrade_report(root, name, bound_report_id)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    if saved is None:
        return problem_response(
            request, 409, f"幂等键对应的回归报告已不存在：{bound_report_id}"
        )
    return JSONResponse(status_code=200, content=scrub_obj(root, {**saved, "replayed": True}))


def _handle_upgrade_compare_saved(
    root: Path,
    name: str,
    payload: upgrade_regression.UpgradeCompareRequest,
    request: Request,
) -> JSONResponse:
    key = idempotency_key(request)
    scope = f"upgrade_regression:{name}"
    fp = jobs.request_fingerprint(payload.model_dump(mode="json"))
    found, bound_id = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound_id is not None:
        return _replay_upgrade_report(root, name, bound_id, request)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的对比请求正在处理，稍后重试")
    try:
        report = upgrade_regression.compare_three_way(root, name, payload, actor="web")
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    # 报告已落盘后再绑定幂等键，绑定失败也不释放，防止重复写报告。
    jobs.idempotency_bind(root, scope, key, str(report["report_id"]))
    return JSONResponse(status_code=201, content=scrub_obj(root, {**report, "replayed": False}))


def _handle_upgrade_compare(
    root: Path,
    name: str,
    payload: upgrade_regression.UpgradeCompareRequest,
    request: Request,
) -> JSONResponse:
    try:
        _safe_proj_dir(root, name)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    if not payload.save:
        try:
            report = upgrade_regression.compare_three_way(root, name, payload, actor="web")
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return JSONResponse(status_code=200, content=scrub_obj(root, report))
    return _handle_upgrade_compare_saved(root, name, payload, request)


def _handle_upgrade_list(
    root: Path, name: str, limit: int, request: Request
) -> JSONResponse:
    try:
        _safe_proj_dir(root, name)
        items = upgrade_regression.list_upgrade_reports(root, name, limit=limit)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    return JSONResponse(
        status_code=200,
        content=scrub_obj(root, {"items": items, "count": len(items)}),
    )


def _handle_upgrade_get(
    root: Path, name: str, report_id: str, request: Request
) -> JSONResponse:
    try:
        _safe_proj_dir(root, name)
        report = upgrade_regression.get_upgrade_report(root, name, report_id)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    if report is None:
        return problem_response(request, 404, f"回归报告不存在：{report_id}")
    return JSONResponse(status_code=200, content=scrub_obj(root, report))


def _register_upgrade_regression_routes(router: APIRouter, root: Path) -> None:
    """注册基座换代只读规划、三方回归对比与报告查询路由（W5-2）。"""

    @router.post(f"{API_PREFIX}/projects/{{name}}/upgrade-regression/plan")
    def plan_upgrade_regression(
        name: str,
        payload: upgrade_regression.UpgradePlanRequest,
        request: Request,
    ) -> JSONResponse:
        return _handle_upgrade_plan(root, name, payload, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/upgrade-regression/compare")
    def compare_upgrade_regression(
        name: str,
        payload: upgrade_regression.UpgradeCompareRequest,
        request: Request,
    ) -> JSONResponse:
        return _handle_upgrade_compare(root, name, payload, request)

    @router.get(f"{API_PREFIX}/projects/{{name}}/upgrade-regression")
    def list_upgrade_regression(
        name: str,
        request: Request,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> JSONResponse:
        return _handle_upgrade_list(root, name, limit, request)

    @router.get(f"{API_PREFIX}/projects/{{name}}/upgrade-regression/{{report_id}}")
    def get_upgrade_regression(
        name: str,
        report_id: str,
        request: Request,
    ) -> JSONResponse:
        return _handle_upgrade_get(root, name, report_id, request)


def build_router(ctx: AppContext) -> APIRouter:
    """装配双源模型缓存查询/拉取、ROI 测算、RFT 评分器预览与基座换代回归子路由。"""
    router = APIRouter()

    @router.get(f"{API_PREFIX}/projects/{{name}}/models/cache")
    def get_model_cache(
        name: str,
        request: Request,
        query: Annotated[ModelCacheQuery, Query()],
    ) -> JSONResponse:
        return _handle_model_cache(ctx.root, name, query, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/models/pull", status_code=202)
    def pull_project_model(
        name: str,
        payload: ModelPullRequest,
        request: Request,
    ) -> JSONResponse:
        return _dispatch_model_pull(ctx.root, name, payload, request)

    @router.post(f"{API_PREFIX}/roi/estimate")
    def estimate_roi(payload: roi.RoiInput) -> JSONResponse:
        """只读 ROI 测算：纯函数返回成本对比与决策建议，不写磁盘或调用外部服务。"""
        result = roi.estimate_roi(payload)
        return JSONResponse(status_code=200, content=result.model_dump(mode="json"))

    @router.get(f"{API_PREFIX}/rft/graders/presets")
    def get_rft_grader_presets() -> JSONResponse:
        """返回内置 RFT 评分器预设列表（只读）。"""
        return JSONResponse(status_code=200, content={"presets": rft_graders.list_presets()})

    @router.post(f"{API_PREFIX}/rft/graders/test")
    def test_rft_grader(payload: RftGraderTestRequest, request: Request) -> JSONResponse:
        """试算声明式 RFT 评分器（HTTP 禁用 python_sandbox，FtwError 映射 Problem Details）。"""
        return _handle_rft_grader_test(ctx.root, payload, request)

    _register_upgrade_regression_routes(router, ctx.root)
    return router
