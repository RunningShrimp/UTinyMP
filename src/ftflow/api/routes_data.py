"""数据域子路由（11b）：计划、搜索、勾选、收集、划分、版本、报告与泄漏审计。"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote

import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from ftflow.agent import collect as agent_collect
from ftflow.agent import planner, proposals, search, tools
from ftflow.agent.tools import (
    TOOL_AUDIT_RUN,
    TOOL_DATA_COLLECT,
    TOOL_DATA_SEARCH,
    TOOL_DATA_SELECT,
    TOOL_PLAN_CREATE,
)
from ftflow.api._routes_data_hub import (
    ALLOWED_HUB_SOURCES as ALLOWED_HUB_SOURCES,
)
from ftflow.api._routes_data_hub import (
    DataHubDeps,
    register_hub_routes,
)
from ftflow.api._routes_data_hub import (
    DatasetHubImportRequest as DatasetHubImportRequest,
)
from ftflow.api._routes_data_hub import (
    DatasetHubPreviewQuery as DatasetHubPreviewQuery,
)
from ftflow.api._routes_data_ingest import (
    DataIngestDeps,
    register_doc_ingest_routes,
    register_trace_import_routes,
)
from ftflow.api._routes_data_ingest import (
    DocChunkInput as DocChunkInput,
)
from ftflow.api._routes_data_ingest import (
    DocToSeedsRequest as DocToSeedsRequest,
)
from ftflow.api._routes_data_ingest import (
    TraceImportRequest as TraceImportRequest,
)
from ftflow.api._routes_data_ingest import (
    TraceParseRequest as TraceParseRequest,
)
from ftflow.api.common import (
    API_PREFIX,
    PROBLEM_MEDIA_TYPE,
    AppContext,
    data_problem,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    logger,
    problem_body,
    problem_response,
    project_dir,
    scrub_obj,
)
from ftflow.core import (
    data_workbench,
    importer,
    jobs,
    lifecycle,
    locks,
    paths,
    profile,
    runner,
    tutorial,
    workspace,
)
from ftflow.core.errors import (
    ERROR_APPROVAL_REQUIRED,
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_PARSE,
    FtwError,
)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_UPLOAD_ENV = "FTFLOW_MAX_UPLOAD_BYTES"
MAX_UPLOAD_FILENAME_CHARS = 255
UPLOAD_TTL_SECONDS = 24 * 3600
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".jsonl", ".json", ".csv", ".xlsx"})
UPLOAD_ID_PATTERN = re.compile(r"^upl-[0-9a-f]{12}$")
UPLOAD_META_FILE = "meta.json"


class PlanCreateRequest(BaseModel):
    """新建任务计划（09 §4 plan.create 行）。"""

    conversation_id: str
    brief: dict[str, Any] = Field(default_factory=dict)
    constraints: dict[str, Any] | None = None


class DatasetSearchRequest(BaseModel):
    """数据集搜索（09 §4 data.search 行）。"""

    query: str
    source: str = "modelscope"
    limit: int = 20
    license_allow: list[str] | None = None


class DatasetSelectionRequest(BaseModel):
    """候选勾选（09 §4 data.select 行）。"""

    candidate_ids: list[str]


class DatasetCollectRequest(BaseModel):
    """收集（09 §4 data.collect 行；幂等键走 Idempotency-Key 头）。"""

    manifest_ref: str
    yes: bool = False
    max_bytes: int | None = None


class DatasetSplitRequest(BaseModel):
    """划分提案（02-data §4 / ADR-0018）。"""

    strategy: Literal["random", "stratified", "temporal", "by_source"]
    ratios: dict[str, float] | None = None
    key_field: str | None = None
    seed: int = proposals.DEFAULT_SEED


class AuditRunRequest(BaseModel):
    """泄漏审计（09 §4 audit.run 行）。"""

    require_splits: bool = True


class DataImportRequest(BaseModel):
    """确认导入已上传的暂存数据文件（ADR-0022 §2 / ADR-0026）。"""

    upload_id: str
    format: Literal["jsonl", "json", "csv", "xlsx"] | None = None
    mapping: dict[str, str | None] | None = None
    sheet: str | None = None


class SampleEditRequest(BaseModel):
    """在线编辑单条样本消息（由领域核心显式逐条校验，ADR-0026）。"""

    model_config = ConfigDict(extra="forbid")

    messages: Any
    rebuild: bool = True


class DataMessageInput(BaseModel):
    """单条对话消息输入（禁 extra 字段，角色限 system/user/assistant）。"""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=data_workbench.MAX_MESSAGE_CONTENT_CHARS)


class DataSampleAppendRequest(BaseModel):
    """追加单条对话样本请求体（Playground 反馈回流，禁 extra 字段）。"""

    model_config = ConfigDict(extra="forbid")

    messages: list[DataMessageInput] = Field(
        min_length=1, max_length=data_workbench.MAX_APPEND_MESSAGES
    )
    rebuild: bool = False
    source_tag: Literal["playground", "manual", "trace"] = "playground"


class SampleDeleteRequest(BaseModel):
    """批量删除样本（用 list[Any] 防止 Pydantic 把布尔值静默转成整数 1）。"""

    model_config = ConfigDict(extra="forbid")

    row_indices: list[Any]
    confirm: bool = False
    rebuild: bool = True


class DataDedupeRequest(BaseModel):
    """全局 R2 聚类自动去重请求（需 R4 confirm=true）。"""

    model_config = ConfigDict(extra="forbid")

    confirm: bool = False
    rebuild: bool = True


def _checked_project_dir(root: Path, name: str) -> Path:
    proj_dir = project_dir(root, name)
    lifecycle.assert_no_symlink_chain(root / "projects" / name, root)
    return proj_dir


def _run_workbench_mutation(
    root: Path,
    request: Request,
    scope: str,
    payload_obj: Mapping[str, Any],
    action: Callable[[], dict[str, Any]],
) -> JSONResponse:
    key, replay = _replay_or_claim_json(root, request, scope, payload_obj)
    if replay is not None:
        return replay
    try:
        body = scrub_obj(root, action())
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
    return JSONResponse(status_code=200, content=body)


def _effective_max_upload_bytes(request: Request) -> int:
    """上传字节硬上限：允许通过 app.state 或环境变量下调（便于单测），绝不允许放宽。"""
    limit = MAX_UPLOAD_BYTES
    state_limit = getattr(request.app.state, "max_upload_bytes", None)
    if isinstance(state_limit, int) and 0 < state_limit < limit:
        limit = state_limit
    raw_env = os.environ.get(MAX_UPLOAD_ENV, "").strip()
    if raw_env.isdigit():
        env_limit = int(raw_env)
        if 0 < env_limit < limit:
            limit = env_limit
    return limit


def _cleanup_stale_uploads(upload_root: Path) -> None:
    """清理超过 24 小时未确认的上传暂存目录（跳过符号链接与非 upl-* 目录）。"""
    if upload_root.is_symlink() or not upload_root.is_dir():
        return
    cutoff = time.time() - UPLOAD_TTL_SECONDS
    try:
        entries = list(upload_root.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.is_symlink() or not entry.is_dir() or not UPLOAD_ID_PATTERN.fullmatch(entry.name):
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def _validate_upload_filename(request: Request) -> tuple[str, str]:
    """校验 X-Filename 头：拦截路径穿越/控制字符/过长名（400）与非白名单扩展名（422）。"""
    raw_full = request.headers.get("x-filename", "")
    raw_header = raw_full.strip()
    if not raw_header:
        raise HTTPException(status_code=400, detail="上传文件必须提供 X-Filename 请求头")
    decoded_full = unquote(raw_full)
    for text in (raw_full, decoded_full):
        if (
            ".." in text
            or "/" in text
            or "\\" in text
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)
        ):
            raise HTTPException(status_code=400, detail="X-Filename 包含非法字符")
    safe_name = Path(decoded_full.strip()).name
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="X-Filename 不合法")
    if len(safe_name) > MAX_UPLOAD_FILENAME_CHARS:
        raise HTTPException(
            status_code=400, detail="X-Filename 文件名过长（最多 255 个字符）"
        )
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"不支持的文件扩展名：{ext or '无后缀'}（仅支持 .jsonl / .json / .csv / .xlsx）",
        )
    return safe_name, ext


def _rmtree_quiet(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _prepare_data_upload_root(root: Path, name: str) -> Path:
    """逐级校验工程上传目录无符号链接后清理过期暂存（禁止在校验前 resolve）。"""
    agent_dir = root / "agent"
    uploads_dir = agent_dir / "uploads"
    upload_root = uploads_dir / name
    for path in (agent_dir, uploads_dir, upload_root):
        paths.assert_no_symlink_chain(path, root)
    _cleanup_stale_uploads(upload_root)
    return upload_root


def _prepare_upload_staging_dir(root: Path, staging_dir: Path, dest_path: Path) -> None:
    """校验暂存目录与目标文件无软链后再建目录。"""
    paths.assert_no_symlink_chain(staging_dir, root)
    paths.assert_no_symlink_chain(dest_path, root)
    staging_dir.mkdir(parents=True, exist_ok=True)


def _write_upload_meta(staging_dir: Path, safe_name: str) -> None:
    (staging_dir / UPLOAD_META_FILE).write_text(
        json.dumps({"filename": safe_name}, ensure_ascii=False),
        encoding="utf-8",
    )


async def _stream_upload_async(
    request: Request,
    staging_dir: Path,
    dest_path: Path,
    max_bytes: int,
) -> tuple[int, JSONResponse | None]:
    """全异步线程池流式落盘：超限返 413、空体返 422，任何失败均关闭句柄并清理目录。"""
    total_bytes = 0
    handle: Any = await asyncio.to_thread(dest_path.open, "wb")
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                await asyncio.to_thread(handle.close)
                handle = None
                await asyncio.to_thread(_rmtree_quiet, staging_dir)
                return total_bytes, problem_response(
                    request, 413, f"上传文件超过上限（{max_bytes} 字节）"
                )
            await asyncio.to_thread(handle.write, chunk)
    except BaseException:
        if handle is not None:
            await asyncio.to_thread(handle.close)
            handle = None
        await asyncio.to_thread(_rmtree_quiet, staging_dir)
        raise
    finally:
        if handle is not None:
            await asyncio.to_thread(handle.close)
    if total_bytes == 0:
        await asyncio.to_thread(_rmtree_quiet, staging_dir)
        return 0, problem_response(request, 422, "上传文件不能为空", code=EXIT_PARSE)
    return total_bytes, None


async def _finalize_upload_async(
    root: Path,
    staging_dir: Path,
    dest_path: Path,
    safe_name: str,
    request: Request,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """线程池预览上传数据并写 meta.json；任何异常均清理暂存目录。"""
    try:
        preview = await asyncio.to_thread(importer.preview_upload, dest_path)
        await asyncio.to_thread(_write_upload_meta, staging_dir, safe_name)
    except FtwError as exc:
        await asyncio.to_thread(_rmtree_quiet, staging_dir)
        return None, await asyncio.to_thread(ftw_problem_response, root, request, exc)
    except BaseException:
        await asyncio.to_thread(_rmtree_quiet, staging_dir)
        raise
    return preview, None


def _find_staged_source(root: Path, staging_dir: Path) -> tuple[Path | None, str]:
    """定位上传暂存目录内的源文件与原始文件名（拒绝符号链接叶子文件）。"""
    source_file: Path | None = None
    for ext in (".jsonl", ".json", ".csv", ".xlsx"):
        candidate = staging_dir / f"source{ext}"
        lifecycle.assert_no_symlink_chain(candidate, root)
        if candidate.is_file():
            source_file = candidate
            break
    origin_name = source_file.name if source_file is not None else "<file>"
    meta_path = staging_dir / UPLOAD_META_FILE
    lifecycle.assert_no_symlink_chain(meta_path, root)
    if meta_path.is_file():
        meta = _read_optional_json(meta_path)
        if isinstance(meta, dict) and isinstance(meta.get("filename"), str) and meta["filename"]:
            origin_name = meta["filename"]
    return source_file, origin_name


def _resolve_staged_upload(
    root: Path, name: str, upload_id: str
) -> tuple[Path | None, Path | None, str, tuple[int, str] | None]:
    if not UPLOAD_ID_PATTERN.fullmatch(upload_id):
        return None, None, "", (400, f"非法的 upload_id：{upload_id}")
    upload_root = root / "agent" / "uploads" / name
    staging_path = upload_root / upload_id
    try:
        for target in (root / "agent", root / "agent" / "uploads", upload_root, staging_path):
            lifecycle.assert_no_symlink_chain(target, root)
        resolved_root = root.resolve()
        resolved_upload_root = upload_root.resolve()
        resolved_staging = staging_path.resolve()
        if (
            not resolved_staging.is_relative_to(resolved_root)
            or not resolved_staging.is_relative_to(resolved_upload_root)
            or not resolved_staging.is_dir()
        ):
            return None, None, "", (404, f"上传暂存不存在或已过期：{upload_id}")
        source_file, origin_name = _find_staged_source(root, staging_path)
    except FtwError as exc:
        return None, None, "", (422, exc.message)
    if source_file is None:
        return staging_path, None, origin_name, (404, f"上传暂存缺少源文件：{upload_id}")
    return staging_path, source_file, origin_name, None


def _ensure_project_idle(root: Path, name: str) -> None:
    if jobs.active_project_jobs(root, name):
        raise FtwError(
            f"工程 {name} 有正在运行的任务，暂不能修改数据",
            code=EXIT_CONCURRENT,
            hint="请等待当前任务完成或先停止后再试",
        )


def _clean_import_mapping(mapping: Mapping[str, str | None] | None) -> dict[str, str] | None:
    if mapping is None:
        return None
    unknown = sorted(key for key in mapping if key not in importer.MAPPING_KEYS)
    if unknown:
        raise FtwError(
            f"列映射包含不支持的目标字段：{', '.join(unknown)}",
            code=EXIT_PARSE,
            hint="只允许指定 prompt、response 与可选的 system",
        )
    filtered = {
        field: col for field, col in mapping.items() if isinstance(col, str) and col.strip()
    }
    if not filtered:
        return None
    for required in ("prompt", "response"):
        if required not in filtered:
            raise FtwError(
                f"列映射缺少必填字段：{required}",
                code=EXIT_PARSE,
                hint="请同时指定非空的 prompt 与 response 列名",
            )
    return filtered


def _import_under_dual_lock(
    root: Path,
    name: str,
    source_file: Path,
    payload: DataImportRequest,
) -> dict[str, Any]:
    clean_mapping = _clean_import_mapping(payload.mapping)
    proj_dir = root / "projects" / name
    options = importer.ImportOptions(mapping=clean_mapping, sheet=payload.sheet)
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        _ensure_project_idle(root, name)
        report = importer.run_import(proj_dir, source_file, fmt=payload.format, options=options)
        try:
            profile.generate_profile(proj_dir)
        except Exception as exc:  # noqa: BLE001 - 画像失败不阻断已成功的导入
            logger.warning("导入后生成数据画像失败（%s）：%s", name, exc)
        return report


def _replay_or_claim_json(
    root: Path,
    request: Request,
    scope: str,
    payload_obj: Mapping[str, Any],
    *,
    key: str | None = None,
) -> tuple[str, JSONResponse | None]:
    resolved_key = key if key is not None else idempotency_key(request)
    fingerprint = jobs.request_fingerprint(dict(payload_obj))
    found, bound = idempotent_lookup(root, scope, resolved_key, fingerprint=fingerprint)
    if found and bound is not None:
        try:
            cached = json.loads(bound)
        except ValueError:
            cached = None
        if isinstance(cached, dict):
            cached["replayed"] = True
            return resolved_key, JSONResponse(status_code=200, content=cached)
    if found or not jobs.idempotency_claim(root, scope, resolved_key, fingerprint=fingerprint):
        return resolved_key, problem_response(
            request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试"
        )
    return resolved_key, None


def _build_import_body(name: str, origin_name: str, report: Mapping[str, Any]) -> dict[str, Any]:
    rows = int(report.get("rows", 0))
    return {
        "ok": True,
        "rows": rows,
        "bad_rows": int(report.get("rejected", 0)),
        "rejected_samples": list(report.get("rejected_samples") or []),
        "format": str(report.get("format", "")),
        "sha256": str(report.get("sha256", "")),
        "snapshot": report.get("snapshot"),
        "sheet": report.get("sheet"),
        "status": str(report.get("status", "")),
        "readiness": report.get("readiness") or importer.assess_readiness(rows),
        "replayed": False,
        "cli": f"ftflow import {name} --source {origin_name}",
    }


def _plan_payload_at(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise HTTPException(status_code=422, detail=f"计划无法解析：{exc}") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="计划文件顶层必须是映射")
    return payload


def _plan_file(root: Path, name: str, plan_id: str) -> Path:
    if not planner.PLAN_NAME_PATTERN.fullmatch(plan_id):
        raise HTTPException(status_code=404, detail=f"计划不存在：{plan_id}")
    path = planner.plans_dir(root, name) / f"{plan_id}.yaml"
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"计划不存在：{plan_id}")
    return path


def _plan_view(
    root: Path, path: Path, payload: Mapping[str, Any], *, replayed: bool
) -> dict[str, Any]:
    stages = payload.get("stages")
    return {
        "plan_id": str(payload.get("plan_id") or path.stem),
        "path": path.relative_to(root).as_posix(),
        "stages": [
            str(stage.get("id")) for stage in stages or [] if isinstance(stage, Mapping)
        ],
        "diff": None,
        "replayed": replayed,
    }


def _search_payload(root: Path, search_id: str) -> dict[str, Any]:
    _path, payload = search.load_candidates(root, search_id)
    candidates = [card for card in payload.get("candidates") or [] if isinstance(card, Mapping)]
    return {
        "search_id": search_id,
        "query": payload.get("query"),
        "source": payload.get("source"),
        "candidates": [dict(card) for card in candidates],
        "excluded_deny": [str(item) for item in payload.get("excluded_deny") or []],
    }


def _search_file_or_404(root: Path, search_id: str) -> None:
    if not search.SEARCH_ID_PATTERN.fullmatch(search_id):
        raise HTTPException(status_code=404, detail=f"候选清单不存在：{search_id}")
    if not (search.candidate_dir(root) / f"{search_id}.yaml").is_file():
        raise HTTPException(status_code=404, detail=f"候选清单不存在：{search_id}")


def _split_section(path: Path) -> dict[str, Any] | None:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(payload, dict):
        return None
    split = payload.get("split")
    return dict(split) if isinstance(split, dict) else None


def _read_optional_json(file: Path) -> Any:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def build_router(ctx: AppContext) -> APIRouter:
    """装配数据域与计划路由。"""
    root = ctx.root
    router = APIRouter()

    @router.post(f"{API_PREFIX}/projects/{{name}}/plans", status_code=202)
    def create_plan(name: str, payload: PlanCreateRequest, request: Request) -> JSONResponse:
        project_dir(root, name)
        key = idempotency_key(request)
        scope = f"plan:create:{name}"
        fingerprint = jobs.request_fingerprint(payload.model_dump())
        found, plan_id = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and plan_id is not None:
            path = _plan_file(root, name, str(plan_id))
            view = _plan_view(root, path, _plan_payload_at(path), replayed=True)
            return JSONResponse(status_code=200, content=view)
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        params: dict[str, Any] = {
            "conversation_id": payload.conversation_id,
            "project": name,
            "brief": payload.brief,
            "constraints": payload.constraints or {},
        }
        try:
            result = tools.run_tool(TOOL_PLAN_CREATE, params, executors={"root": root})
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return data_problem(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, str(result["plan_id"]))
        path = root / str(result["path"])
        return JSONResponse(
            status_code=202,
            content=_plan_view(root, path, _plan_payload_at(path), replayed=False),
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/plans")
    def list_plans(name: str) -> dict[str, Any]:
        project_dir(root, name)
        directory = planner.plans_dir(root, name)
        rows: list[dict[str, Any]] = []
        if directory.is_dir():
            for path in sorted(directory.glob("plan-v*.yaml")):
                if not planner.PLAN_NAME_PATTERN.fullmatch(path.stem):
                    continue
                payload = _plan_payload_at(path)
                rows.append(
                    {
                        "plan_id": path.stem,
                        "status": str(payload.get("status") or ""),
                        "created_at": str(payload.get("generated_at") or ""),
                    }
                )
        return {"plans": rows, "count": len(rows)}

    @router.get(f"{API_PREFIX}/projects/{{name}}/plans/{{plan_id}}")
    def plan_detail(name: str, plan_id: str) -> dict[str, Any]:
        project_dir(root, name)
        path = _plan_file(root, name, plan_id)
        return _plan_payload_at(path)

    @router.post(f"{API_PREFIX}/projects/{{name}}/plans/{{plan_id}}/confirm")
    def confirm_plan(name: str, plan_id: str, request: Request) -> JSONResponse:
        project_dir(root, name)
        _plan_file(root, name, plan_id)
        current = _plan_payload_at(planner.plans_dir(root, name) / f"{plan_id}.yaml")
        if str(current.get("status")) == planner.PLAN_STATUS_SUPERSEDED:
            return problem_response(request, 409, f"计划 {plan_id} 已被更新版本取代，不能再确认")
        key = idempotency_key(request)
        try:
            result = planner.confirm_plan(
                root, project=name, plan_id=plan_id, idempotency_key=key
            )
        except FtwError as exc:
            return data_problem(root, request, exc)
        return JSONResponse(status_code=200, content=result)

    @router.post(f"{API_PREFIX}/projects/{{name}}/datasets/searches", status_code=202)
    def create_dataset_search(
        name: str, payload: DatasetSearchRequest, request: Request
    ) -> JSONResponse:
        project_dir(root, name)
        key = idempotency_key(request)
        scope = f"data:search:{name}"
        fingerprint = jobs.request_fingerprint(payload.model_dump())
        found, search_id = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and search_id is not None:
            _search_file_or_404(root, str(search_id))
            body = _search_payload(root, str(search_id))
            body["replayed"] = True
            return JSONResponse(status_code=200, content=body)
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        params: dict[str, Any] = {
            "query": payload.query,
            "source": payload.source,
            "limit": payload.limit,
            "license_allow": payload.license_allow,
        }
        try:
            result = tools.run_tool(TOOL_DATA_SEARCH, params, executors={"root": root})
            fresh_id = str(result["search_id"])
            body = _search_payload(root, fresh_id)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return data_problem(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, fresh_id)
        return JSONResponse(status_code=202, content=body)

    @router.get(f"{API_PREFIX}/projects/{{name}}/datasets/searches/{{search_id}}")
    def dataset_search_detail(name: str, search_id: str) -> dict[str, Any]:
        project_dir(root, name)
        _search_file_or_404(root, search_id)
        return _search_payload(root, search_id)

    @router.post(f"{API_PREFIX}/projects/{{name}}/datasets/searches/{{search_id}}/selections")
    def select_dataset_candidates(
        name: str, search_id: str, payload: DatasetSelectionRequest, request: Request
    ) -> JSONResponse:
        project_dir(root, name)
        _search_file_or_404(root, search_id)
        try:
            result = tools.run_tool(
                TOOL_DATA_SELECT,
                {
                    "search_id": search_id,
                    "candidate_ids": payload.candidate_ids,
                    "project": name,
                },
                executors={"root": root},
            )
        except FtwError as exc:
            return data_problem(root, request, exc)
        return JSONResponse(status_code=200, content=result)

    @router.post(f"{API_PREFIX}/projects/{{name}}/datasets/collect", status_code=202)
    def collect_datasets(
        name: str, payload: DatasetCollectRequest, request: Request
    ) -> JSONResponse:
        proj_dir = project_dir(root, name)
        key = idempotency_key(request)
        manifest = Path(payload.manifest_ref)
        if manifest.is_absolute():
            raise HTTPException(status_code=422, detail="manifest_ref 必须是工程内相对路径")
        manifest_path = (proj_dir / manifest).resolve()
        if not manifest_path.is_relative_to(proj_dir.resolve()):
            raise HTTPException(
                status_code=422, detail=f"manifest_ref 越出工程目录：{payload.manifest_ref}"
            )
        try:
            specs = agent_collect.load_manifest(manifest_path)
            limit = (
                min(payload.max_bytes, agent_collect.SIZE_LIMIT_BYTES)
                if payload.max_bytes is not None and payload.max_bytes > 0
                else agent_collect.SIZE_LIMIT_BYTES
            )
            plan = agent_collect.plan_collect(specs, proj_dir, limit=limit)
        except FtwError as exc:
            return data_problem(root, request, exc)
        if plan.approvals and not payload.yes:
            reason = "；".join(f"{source_id}：{reason}" for source_id, reason in plan.approvals)
            known_sizes = [size for size in plan.sizes.values() if size is not None]
            body = problem_body(
                409,
                f"以下来源需要审批：{reason}",
                request.url.path,
                type_uri=ERROR_APPROVAL_REQUIRED,
                code=EXIT_APPROVAL,
            )
            body["reason"] = reason
            body["total_est_bytes"] = (
                sum(known_sizes) if len(known_sizes) == len(plan.sizes) else None
            )
            body["hint"] = "确认成本后带 yes=true 重试"
            return JSONResponse(status_code=409, content=body, media_type=PROBLEM_MEDIA_TYPE)
        try:
            result = tools.run_tool(
                TOOL_DATA_COLLECT,
                {
                    "project": name,
                    "manifest_ref": payload.manifest_ref,
                    "idempotency_key": key,
                    "yes": payload.yes,
                    "max_bytes": payload.max_bytes,
                },
                executors={"root": root},
            )
        except FtwError as exc:
            return data_problem(root, request, exc)
        body = {**result, "audit_ref": f"agent/audit/{name}.jsonl"}
        return JSONResponse(status_code=202, content=body)

    @router.post(f"{API_PREFIX}/projects/{{name}}/datasets/splits")
    def propose_split(name: str, payload: DatasetSplitRequest, request: Request) -> JSONResponse:
        proj_dir = project_dir(root, name)
        ratios = payload.ratios
        try:
            proposal = proposals.split_proposal(
                proj_dir,
                strategy=payload.strategy,
                ratios=ratios,
                key_field=payload.key_field,
                seed=payload.seed,
            )
            preview = proposals.split_preview_counts(
                proj_dir, ratios if ratios else dict(proposals.DEFAULT_RATIOS)
            )
            diff = (proposals.proposal_dir(proj_dir) / proposals.SPLIT_DIFF).read_text(
                encoding="utf-8"
            )
        except FtwError as exc:
            return data_problem(root, request, exc)
        proposal_path = proposals.proposal_dir(proj_dir) / proposals.SPLIT_PROPOSAL
        return JSONResponse(
            status_code=200,
            content={
                "proposal_id": str(proposal.get("proposal_id") or ""),
                "path": proposal_path.relative_to(root).as_posix(),
                "diff": diff,
                "preview_counts": preview,
                "requires_approval": True,
            },
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/datasets/versions")
    def list_dataset_versions(name: str) -> dict[str, Any]:
        proj_dir = project_dir(root, name)
        base = proj_dir / "datasets" / "processed"
        rows: list[dict[str, Any]] = []
        if base.is_dir():
            for path in sorted(base.iterdir()):
                if not path.is_dir():
                    continue
                rows.append({"version": path.name, "split": _split_section(path / "dataset.yaml")})
        return {"versions": rows, "current": workspace.data_version(proj_dir) or None}

    @router.get(f"{API_PREFIX}/projects/{{name}}/reports")
    def project_reports(name: str, request: Request) -> JSONResponse:
        try:
            proj_dir = _checked_project_dir(root, name)
            body = data_workbench.read_workbench_reports(proj_dir)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return JSONResponse(status_code=200, content=scrub_obj(root, body))

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/upload")
    async def upload_data(name: str, request: Request) -> JSONResponse:
        """零新依赖原始流式上传并预览（ADR-0022 §2）：不碰 datasets/，超限即删并返 413。"""
        await asyncio.to_thread(project_dir, root, name)
        safe_name, ext = _validate_upload_filename(request)
        try:
            upload_root = await asyncio.to_thread(_prepare_data_upload_root, root, name)
        except FtwError as exc:
            return await asyncio.to_thread(ftw_problem_response, root, request, exc)
        max_bytes = _effective_max_upload_bytes(request)
        content_length = request.headers.get("content-length", "").strip()
        if (
            content_length.isascii()
            and content_length.isdigit()
            and int(content_length) > max_bytes
        ):
            return problem_response(
                request, 413, f"上传文件超过上限（{max_bytes} 字节）"
            )
        upload_id = f"upl-{uuid.uuid4().hex[:12]}"
        staging_dir = upload_root / upload_id
        dest_path = staging_dir / f"source{ext}"
        try:
            await asyncio.to_thread(_prepare_upload_staging_dir, root, staging_dir, dest_path)
        except FtwError as exc:
            return await asyncio.to_thread(ftw_problem_response, root, request, exc)
        _total_bytes, stream_err = await _stream_upload_async(
            request, staging_dir, dest_path, max_bytes
        )
        if stream_err is not None:
            return stream_err
        preview, fin_err = await _finalize_upload_async(
            root, staging_dir, dest_path, safe_name, request
        )
        if fin_err is not None or preview is None:
            return fin_err or problem_response(request, 500, "上传预览失败")
        body = {"upload_id": upload_id, "filename": safe_name, **preview}
        return JSONResponse(status_code=200, content=await asyncio.to_thread(scrub_obj, root, body))

    @router.get(f"{API_PREFIX}/data/templates/{{fmt}}")
    def download_data_template(fmt: str, request: Request) -> Response:
        """动态生成并下载数据模板（csv / jsonl / xlsx），走标准 Bearer 鉴权中间件。"""
        try:
            content, media_type, filename = importer.build_template_bytes(fmt)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/data/uploads/{{upload_id}}/preview")
    def preview_uploaded_sheet(
        name: str, upload_id: str, request: Request, sheet: str | None = None
    ) -> JSONResponse:
        """按指定 Sheet 重新采样已暂存的上传文件（ADR-0026 / OQ-02）。"""
        project_dir(root, name)
        _staging, source_file, origin_name, err = _resolve_staged_upload(root, name, upload_id)
        if err is not None or source_file is None:
            status, detail = err or (404, f"上传暂存缺少源文件：{upload_id}")
            return problem_response(request, status, detail)
        try:
            preview = importer.preview_upload(source_file, sheet=sheet)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return JSONResponse(
            status_code=200,
            content={"upload_id": upload_id, "filename": origin_name, **preview},
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/sample/tutorial")
    def load_tutorial_sample(name: str, request: Request) -> JSONResponse:
        """把内置客服问答样例加载到已有工程，持双锁并检查活跃任务。"""
        project_dir(root, name)
        scope = f"data:tutorial:{name}"
        key, replay = _replay_or_claim_json(
            root, request, scope, {"action": "tutorial", "project": name}
        )
        if replay is not None:
            return replay
        try:
            with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
                _ensure_project_idle(root, name)
                body = tutorial.import_tutorial_into_project(root, name)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
        return JSONResponse(status_code=200, content=body)

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/import")
    def import_uploaded_data(
        name: str, payload: DataImportRequest, request: Request
    ) -> JSONResponse:
        """确认导入上传暂存数据：持双锁落 raw.jsonl + 快照并刷新画像，随后清理暂存。"""
        project_dir(root, name)
        if not UPLOAD_ID_PATTERN.fullmatch(payload.upload_id):
            return problem_response(request, 400, f"非法的 upload_id：{payload.upload_id}")
        scope = f"data:import:{name}:{payload.upload_id}"
        key, replay = _replay_or_claim_json(root, request, scope, payload.model_dump())
        if replay is not None:
            return replay
        staging_dir, source_file, origin_name, err = _resolve_staged_upload(
            root, name, payload.upload_id
        )
        if err is not None or staging_dir is None or source_file is None:
            jobs.idempotency_release(root, scope, key)
            status, detail = err or (404, f"上传暂存不存在：{payload.upload_id}")
            return problem_response(request, status, detail)
        try:
            report = _import_under_dual_lock(root, name, source_file, payload)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        shutil.rmtree(staging_dir, ignore_errors=True)
        body = _build_import_body(name, origin_name, report)
        jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
        return JSONResponse(status_code=200, content=body)

    @router.post(f"{API_PREFIX}/projects/{{name}}/audits", status_code=202)
    def run_leakage_audit(name: str, payload: AuditRunRequest, request: Request) -> JSONResponse:
        project_dir(root, name)
        try:
            result = tools.run_tool(
                TOOL_AUDIT_RUN,
                {"project": name, "require_splits": payload.require_splits},
                executors={"root": root},
            )
        except FtwError as exc:
            return data_problem(root, request, exc)
        return JSONResponse(status_code=202, content=result)

    _register_workbench_routes(router, root)
    _register_hub_routes(router, root)
    _register_doc_ingest_routes(router, root)
    _register_trace_import_routes(router, root)
    return router


_DATA_HUB_DEPS = DataHubDeps(
    checked_project_dir=_checked_project_dir,
    ensure_project_idle=_ensure_project_idle,
    clean_import_mapping=_clean_import_mapping,
    replay_or_claim_json=_replay_or_claim_json,
)


def _register_hub_routes(router: APIRouter, root: Path) -> None:
    """挂载公开数据集平台目录、预览与一键导入路由（REQ-ECO-003）。"""
    register_hub_routes(router, root, _DATA_HUB_DEPS)


def _register_workbench_read_routes(router: APIRouter, root: Path) -> None:
    """挂载数据工作台只读路由。"""

    @router.get(f"{API_PREFIX}/projects/{{name}}/data/samples")
    def list_data_samples(
        name: str,
        offset: int = 0,
        limit: int = data_workbench.DEFAULT_SAMPLE_LIMIT,
        query: str = "",
        split: str = "raw",
    ) -> JSONResponse:
        proj_dir = _checked_project_dir(root, name)
        body = data_workbench.list_samples(
            proj_dir, offset=offset, limit=limit, query=query, split=split
        )
        return JSONResponse(status_code=200, content=scrub_obj(root, body))

    @router.get(f"{API_PREFIX}/projects/{{name}}/data/rejects")
    def list_data_rejects(
        name: str, request: Request, limit: int = data_workbench.DEFAULT_REJECT_LIMIT
    ) -> JSONResponse:
        try:
            proj_dir = _checked_project_dir(root, name)
            body = data_workbench.list_rejects(proj_dir, limit=limit)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return JSONResponse(status_code=200, content=scrub_obj(root, body))

    @router.get(f"{API_PREFIX}/projects/{{name}}/data/overlaps")
    def list_data_overlaps(
        name: str, request: Request, limit: int = data_workbench.DEFAULT_OVERLAP_LIMIT
    ) -> JSONResponse:
        try:
            proj_dir = _checked_project_dir(root, name)
            body = data_workbench.list_overlap_conflicts(proj_dir, limit=limit)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return JSONResponse(status_code=200, content=scrub_obj(root, body))


def _append_sample_response(
    root: Path, name: str, payload: DataSampleAppendRequest, request: Request
) -> JSONResponse:
    _checked_project_dir(root, name)
    scope = f"data:append:{name}"
    payload_dict = payload.model_dump()
    key, replay = _replay_or_claim_json(root, request, scope, payload_dict)
    if replay is not None:
        return replay
    sample = data_workbench.SampleAppend(
        messages=payload_dict["messages"],
        actor="web",
        rebuild=payload.rebuild,
        source_tag=payload.source_tag,
    )
    try:
        raw_body = scrub_obj(root, data_workbench.append_sample(root, name, sample))
        body = {**raw_body, "replayed": False}
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
    return JSONResponse(status_code=201, content=body)


def _register_workbench_write_routes(router: APIRouter, root: Path) -> None:
    """挂载数据工作台编辑/删除/去重写路由（全部持幂等键，异常释放认领并脱敏）。"""

    @router.patch(f"{API_PREFIX}/projects/{{name}}/data/samples/{{row_index}}")
    def edit_data_sample(
        name: str, row_index: int, payload: SampleEditRequest, request: Request
    ) -> JSONResponse:
        _checked_project_dir(root, name)
        edit = data_workbench.SampleEdit(
            row_index=row_index, messages=payload.messages, actor="web", rebuild=payload.rebuild
        )
        return _run_workbench_mutation(
            root,
            request,
            f"data:edit:{name}:{row_index}",
            payload.model_dump(),
            lambda: data_workbench.edit_sample_row(root, name, edit),
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/samples/delete")
    def delete_data_samples(
        name: str, payload: SampleDeleteRequest, request: Request
    ) -> JSONResponse:
        _checked_project_dir(root, name)
        idx, opts = payload.row_indices, data_workbench.MutationOptions(
            confirm=payload.confirm, rebuild=payload.rebuild
        )
        return _run_workbench_mutation(
            root,
            request,
            f"data:delete:{name}",
            payload.model_dump(),
            lambda: data_workbench.delete_sample_rows(root, name, idx, options=opts),
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/dedupe")
    def dedupe_project_data(
        name: str, payload: DataDedupeRequest, request: Request
    ) -> JSONResponse:
        _checked_project_dir(root, name)
        opts = data_workbench.MutationOptions(confirm=payload.confirm, rebuild=payload.rebuild)
        return _run_workbench_mutation(
            root,
            request,
            f"data:dedupe:{name}",
            payload.model_dump(),
            lambda: data_workbench.auto_dedupe_project(root, name, options=opts),
        )


def _register_workbench_routes(router: APIRouter, root: Path) -> None:
    """挂载数据工作台读写路由（REQ-DATA-202, REQ-DATA-203 / ADR-0026）。"""
    _register_workbench_read_routes(router, root)
    _register_workbench_write_routes(router, root)

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/samples", status_code=201)
    def append_data_sample(
        name: str, payload: DataSampleAppendRequest, request: Request
    ) -> JSONResponse:
        return _append_sample_response(root, name, payload, request)


_DATA_INGEST_DEPS = DataIngestDeps(
    checked_project_dir=_checked_project_dir,
    replay_or_claim_json=_replay_or_claim_json,
)


def _register_doc_ingest_routes(router: APIRouter, root: Path) -> None:
    """挂载非结构化文档摄取、解析预览与转蒸馏种子路由（Track W3-5）。"""
    register_doc_ingest_routes(router, root, _DATA_INGEST_DEPS)


def _register_trace_import_routes(router: APIRouter, root: Path) -> None:
    """挂载外部生产 trace 预览解析与导入路由（Track W5-3）。"""
    register_trace_import_routes(router, root, _DATA_INGEST_DEPS)
