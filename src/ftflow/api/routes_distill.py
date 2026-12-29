"""两阶段合成数据/蒸馏工作台路由（REQ-ECO-001 / ADR-0029）。

作为协议层同时编排 core/distill_workbench.py 与 runtime/distill.py：
报告 markdown 直接复用 distill.render_report，打包复用 distill.package_dataset。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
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
    problem_response,
    project_dir,
    scrub,
    scrub_obj,
)
from ftflow.core import distill_v2, distill_workbench, jobs, lifecycle, locks, paths, runner
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_PARSE, FtwError
from ftflow.runtime import distill


class SeedsSaveRequest(BaseModel):
    """阶段 1 保存种子列表请求体。"""

    model_config = ConfigDict(extra="forbid")

    seeds: list[dict[str, Any]]


class SeedGenerateRequest(BaseModel):
    """阶段 1 LLM 生成候选种子请求体。"""

    model_config = ConfigDict(extra="forbid")

    goal: str = Field(min_length=1, max_length=2000)
    count: int = Field(default=10, ge=1, le=100)
    style: str = Field(default="", max_length=1000)
    append: bool = False
    confirm: bool = False
    dry_run: bool = False
    timeout_s: int = Field(default=distill_workbench.SEED_GEN_TIMEOUT_S, ge=1, le=300)


class SampleQueryParams(BaseModel):
    """阶段 2 样本查询参数包（保持 handler 参数数 <= 5）。"""

    model_config = ConfigDict(extra="forbid")

    status: Literal["", "ok", "failed"] = ""
    source: Literal["", "raw", "summary", "none"] = ""
    verdict: Literal["", "pass", "fail", "skip"] = ""
    offset: int = Field(default=0, ge=0)
    limit: int = Field(
        default=distill_workbench.DEFAULT_SAMPLE_LIMIT,
        ge=1,
        le=distill_workbench.MAX_SAMPLE_LIMIT,
    )


class PackageDatasetRequest(BaseModel):
    """阶段 2 打包入训请求体。"""

    model_config = ConfigDict(extra="forbid")

    version: str | None = None
    to_training: bool = False
    confirm: bool = False


class DistillV2PlanRequest(BaseModel):
    """Distill 2.0 干跑规划请求体（mode 与对应子配置须严格一一匹配）。"""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["opd", "sdft"]
    opd: distill_v2.OpdPlanRequest | None = None
    sdft: distill_v2.SdftPlanRequest | None = None


class _VersionConflictError(Exception):
    def __init__(self, version: str) -> None:
        super().__init__(version)
        self.version = version


def _checked_project_dir(root: Path, name: str) -> Path:
    if "\x00" in name:
        raise FtwError("工程名不能包含空字节", code=EXIT_CONFIG)
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=404, detail=f"工程不存在：{name}")
    paths.assert_no_symlink_chain(root / "projects" / name, root)
    return project_dir(root, name)


def _replay_or_claim(
    root: Path, request: Request, scope: str, payload_obj: Mapping[str, Any]
) -> tuple[str, JSONResponse | None]:
    key = idempotency_key(request)
    fingerprint = jobs.request_fingerprint(dict(payload_obj))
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


def _run_idempotent_json(
    root: Path,
    request: Request,
    scope: str,
    payload_obj: Mapping[str, Any],
    action: Callable[[], dict[str, Any]],
) -> JSONResponse:
    key, replay = _replay_or_claim(root, request, scope, payload_obj)
    if replay is not None:
        return replay
    try:
        body = scrub_obj(root, action())
        jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
    except _VersionConflictError as exc:
        jobs.idempotency_release(root, scope, key)
        return problem_response(
            request,
            409,
            f"数据版本 {exc.version} 已存在",
            hint="换个版本号或留空自动递增（版本不可变）",
        )
    except distill_workbench.SampleNotFoundError as exc:
        jobs.idempotency_release(root, scope, key)
        return problem_response(
            request,
            404,
            scrub(root, exc.message),
            code=exc.code,
            hint=scrub(root, exc.hint) if exc.hint else None,
        )
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    return JSONResponse(status_code=200, content=body)


def _check_package_symlinks(root: Path, proj_dir: Path, name: str) -> None:
    for rel in (
        "project.yaml",
        "datasets",
        distill_workbench.PROCESSED_REL_DIR,
        "distill",
        "distill/prompts",
        "distill/prompts/default.yaml",
        "distill/teacher.yaml",
        "distill/traces",
        "reports",
        distill_workbench.REPORT_REL_PATH,
    ):
        paths.assert_no_symlink_chain(proj_dir / rel, root)
    paths.assert_no_symlink_chain(root / "agent" / "audit" / f"{name}.jsonl", root)


def _execute_package(
    root: Path, name: str, proj_dir: Path, payload: PackageDatasetRequest
) -> dict[str, Any]:
    if not payload.confirm:
        raise FtwError(
            "打包蒸馏数据命中 R4 审批红线，需要显式确认",
            code=EXIT_APPROVAL,
            hint="请传入 confirm=true 后再执行",
        )
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        distill_workbench.ensure_idle(root, name)
        _check_package_symlinks(root, proj_dir, name)
        raw_version = (payload.version or "").strip()
        if raw_version:
            if not distill_workbench.VERSION_PARAM_RE.fullmatch(raw_version):
                raise FtwError(
                    f"数据版本号不合法：{raw_version}",
                    code=EXIT_PARSE,
                    hint="格式须为 v001 或 1（匹配 ^(?:v)?[0-9]{1,6}$）",
                )
            target_version = distill.normalize_version(raw_version)
        else:
            target_version = distill_workbench.next_processed_version(root, proj_dir)
        out_dir = proj_dir / distill_workbench.PROCESSED_REL_DIR / target_version
        paths.assert_no_symlink_chain(out_dir, root)
        if out_dir.exists():
            raise _VersionConflictError(target_version)
        result = distill.package_dataset(proj_dir, target_version, to_training=payload.to_training)
        warnings: list[str] = []
        if (
            payload.to_training
            and int(result.get("rows", 0)) < distill_workbench.MIN_AUDIT_SPLIT_ROWS
        ):
            warnings.append(distill_workbench.SMALL_SPLIT_WARNING)
        audit_ref = lifecycle.append_project_audit(
            root,
            name,
            {
                "action": "distill.package_dataset",
                "actor": "web",
                "version": result.get("version", target_version),
                "to_training": payload.to_training,
                "rows": int(result.get("rows", 0)),
                "warnings": warnings,
                "confirmed": True,
            },
        )
    return {**result, "warnings": warnings, "audit_ref": audit_ref}


def _mount_seed_routes(router: APIRouter, root: Path) -> None:
    @router.get(f"{API_PREFIX}/projects/{{name}}/distill/seeds")
    def get_distill_seeds(name: str, request: Request) -> JSONResponse:
        try:
            _checked_project_dir(root, name)
            data = distill_workbench.load_seeds(root, name)
            return JSONResponse(status_code=200, content=scrub_obj(root, data))
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)

    @router.put(f"{API_PREFIX}/projects/{{name}}/distill/seeds")
    def put_distill_seeds(
        name: str, payload: SeedsSaveRequest, request: Request
    ) -> JSONResponse:
        try:
            _checked_project_dir(root, name)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return _run_idempotent_json(
            root,
            request,
            f"distill_seeds:{name}",
            payload.model_dump(),
            lambda: distill_workbench.save_seeds(root, name, payload.seeds),
        )


def _mount_seed_gen_route(router: APIRouter, root: Path) -> None:
    @router.post(f"{API_PREFIX}/projects/{{name}}/distill/seeds/generate")
    def generate_distill_seeds(
        name: str, payload: SeedGenerateRequest, request: Request
    ) -> JSONResponse:
        try:
            _checked_project_dir(root, name)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        opts = distill_workbench.SeedGenOptions(
            goal=payload.goal,
            count=payload.count,
            style=payload.style,
            append=payload.append,
            confirm=payload.confirm,
            timeout_s=payload.timeout_s,
        )
        if payload.dry_run:
            try:
                plan = distill_workbench.plan_seed_generation(root, name, opts)
                return JSONResponse(status_code=200, content=scrub_obj(root, plan))
            except FtwError as exc:
                return ftw_problem_response(root, request, exc)
        return _run_idempotent_json(
            root,
            request,
            f"distill_seeds_gen:{name}",
            payload.model_dump(),
            lambda: distill_workbench.generate_seeds(root, name, opts),
        )


def _mount_sample_read_route(router: APIRouter, root: Path) -> None:
    @router.get(f"{API_PREFIX}/projects/{{name}}/distill/samples")
    def get_distill_samples(
        name: str,
        query: Annotated[SampleQueryParams, Query()],
        request: Request,
    ) -> JSONResponse:
        try:
            _checked_project_dir(root, name)
            opts = distill_workbench.SampleQueryOptions(
                status=query.status,
                source=query.source,
                verdict=query.verdict,
                offset=query.offset,
                limit=query.limit,
            )
            data = distill_workbench.list_samples(root, name, opts)
            return JSONResponse(status_code=200, content=scrub_obj(root, data))
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)


def _mount_sample_write_routes(router: APIRouter, root: Path) -> None:
    @router.put(f"{API_PREFIX}/projects/{{name}}/distill/samples/{{sample_id}}")
    def put_distill_sample(
        name: str,
        sample_id: str,
        payload: distill_workbench.SampleEditPatch,
        request: Request,
    ) -> JSONResponse:
        try:
            _checked_project_dir(root, name)
            clean_id = distill_workbench.validate_sample_id(sample_id)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return _run_idempotent_json(
            root,
            request,
            f"distill_sample:{name}:{clean_id}",
            payload.model_dump(),
            lambda: distill_workbench.edit_sample(root, name, clean_id, payload),
        )

    @router.delete(f"{API_PREFIX}/projects/{{name}}/distill/samples/{{sample_id}}")
    def delete_distill_sample(
        name: str, sample_id: str, request: Request
    ) -> JSONResponse:
        try:
            _checked_project_dir(root, name)
            clean_id = distill_workbench.validate_sample_id(sample_id)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return _run_idempotent_json(
            root,
            request,
            f"distill_sample:{name}:{clean_id}",
            {"action": "delete_sample", "sample_id": clean_id},
            lambda: distill_workbench.delete_sample(root, name, clean_id),
        )


def _execute_distill_v2_plan(name: str, payload: DistillV2PlanRequest) -> dict[str, Any]:
    if payload.mode == "opd":
        if payload.opd is None or payload.sdft is not None:
            raise FtwError(
                "mode=opd 时必须仅提供 opd 配置且 sdft 须为空",
                code=EXIT_CONFIG,
            )
        return distill_v2.plan_opd_distillation(payload.opd, project_name=name)
    if payload.sdft is None or payload.opd is not None:
        raise FtwError(
            "mode=sdft 时必须仅提供 sdft 配置且 opd 须为空",
            code=EXIT_CONFIG,
        )
    return distill_v2.plan_sdft_distillation(payload.sdft, project_name=name)


def _register_distill_v2_routes(router: APIRouter, root: Path) -> None:
    @router.post(f"{API_PREFIX}/projects/{{name}}/distill/v2/plan")
    def post_distill_v2_plan(
        name: str, payload: DistillV2PlanRequest, request: Request
    ) -> JSONResponse:
        """Distill 2.0（OPD/SDFT）只读干跑规划：零副作用、零外部请求。"""
        try:
            _checked_project_dir(root, name)
            result = _execute_distill_v2_plan(name, payload)
            return JSONResponse(status_code=200, content=scrub_obj(root, result))
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)

    @router.post(f"{API_PREFIX}/distill/v2/ruler/score")
    def post_distill_v2_ruler_score(
        payload: distill_v2.RulerGroupRequest, request: Request
    ) -> JSONResponse:
        """RULER 组内相对评委打分（强制禁用 python_sandbox，FtwError 返 422）。"""
        try:
            result = distill_v2.score_ruler_group(payload)
            return JSONResponse(status_code=200, content=scrub_obj(root, result))
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)


def build_router(ctx: AppContext) -> APIRouter:
    """装配两阶段造数据工作台子路由。"""
    root = ctx.root
    router = APIRouter()
    _mount_seed_routes(router, root)
    _mount_seed_gen_route(router, root)
    _mount_sample_read_route(router, root)
    _mount_sample_write_routes(router, root)
    _register_distill_v2_routes(router, root)

    @router.get(f"{API_PREFIX}/projects/{{name}}/distill/report")
    def get_distill_report(name: str, request: Request) -> JSONResponse:
        try:
            proj_dir = _checked_project_dir(root, name)
            data = distill_workbench.read_distill_report(root, name)
            if data["present"]:
                markdown = distill.render_report(proj_dir)
                data["markdown"] = scrub(root, markdown)
            else:
                data["markdown"] = None
            return JSONResponse(status_code=200, content=scrub_obj(root, data))
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)

    @router.post(f"{API_PREFIX}/projects/{{name}}/distill/package")
    def post_distill_package(
        name: str, payload: PackageDatasetRequest, request: Request
    ) -> JSONResponse:
        try:
            proj_dir = _checked_project_dir(root, name)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return _run_idempotent_json(
            root,
            request,
            f"distill_package:{name}",
            payload.model_dump(),
            lambda: _execute_package(root, name, proj_dir, payload),
        )

    return router
