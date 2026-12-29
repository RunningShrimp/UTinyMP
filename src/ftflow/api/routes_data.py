"""数据域子路由（11b）：计划、搜索、勾选、收集、划分、版本、报告与泄漏审计。"""

from __future__ import annotations

import asyncio
import email.parser
import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import unquote

import yaml
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from ftflow.agent import collect as agent_collect
from ftflow.agent import dataset_hub, planner, proposals, search, tools
from ftflow.agent.tools import (
    TOOL_AUDIT_RUN,
    TOOL_DATA_COLLECT,
    TOOL_DATA_SEARCH,
    TOOL_DATA_SELECT,
    TOOL_PLAN_CREATE,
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
    doc_ingest,
    importer,
    jobs,
    lifecycle,
    locks,
    model_pull,
    models,
    paths,
    profile,
    runner,
    trace_import,
    tutorial,
    workspace,
)
from ftflow.core.errors import (
    ERROR_APPROVAL_REQUIRED,
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_PARSE,
    EXIT_SOURCE,
    FtwError,
)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_UPLOAD_ENV = "FTFLOW_MAX_UPLOAD_BYTES"
MAX_UPLOAD_FILENAME_CHARS = 255
UPLOAD_TTL_SECONDS = 24 * 3600
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".jsonl", ".json", ".csv", ".xlsx"})
ALLOWED_HUB_SOURCES = frozenset({"modelscope", "hf"})
GZIP_SUFFIXES = (".jsonl.gz", ".ndjson.gz")
GZIP_RATIO_FLOOR_BYTES = 4096
GZIP_MAX_COMPRESSION_RATIO = 100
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


class DatasetHubPreviewQuery(BaseModel):
    """公开数据集前 20 行预览查询参数（打包保持路由处理函数参数 <= 5）。"""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, max_length=32)
    dataset_id: str = Field(min_length=1, max_length=256)
    limit: int = Field(
        default=dataset_hub.DEFAULT_PREVIEW_LIMIT,
        ge=1,
        le=dataset_hub.MAX_PREVIEW_LIMIT,
    )
    config: str | None = Field(default=None, min_length=1, max_length=128)
    split: str | None = Field(default=None, min_length=1, max_length=128)
    revision: str | None = Field(default=None, min_length=1, max_length=128)


class DatasetHubImportRequest(BaseModel):
    """公开数据集一键导入请求体（禁 extra 字段，R4 confirm 门）。"""

    model_config = ConfigDict(extra="forbid")

    source: Literal["modelscope", "hf"]
    dataset_id: str = Field(min_length=1, max_length=256)
    confirm: bool = False
    config: str | None = Field(default=None, min_length=1, max_length=128)
    split: str | None = Field(default=None, min_length=1, max_length=128)
    revision: str | None = Field(default=None, min_length=1, max_length=128)
    mapping: dict[str, str | None] | None = None


def _checked_project_dir(root: Path, name: str) -> Path:
    proj_dir = project_dir(root, name)
    lifecycle.assert_no_symlink_chain(root / "projects" / name, root)
    return proj_dir


def _safe_hub_project_dir(root: Path, name: str) -> Path:
    if "\x00" in name:
        raise FtwError("工程名不能包含空字节", code=EXIT_CONFIG)
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=404, detail=f"工程不存在：{name}")
    return _checked_project_dir(root, name)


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


def _hub_preview_response(
    root: Path, name: str, query: DatasetHubPreviewQuery, request: Request
) -> JSONResponse:
    try:
        _safe_hub_project_dir(root, name)
        if query.source not in ALLOWED_HUB_SOURCES:
            raise FtwError(
                f"不支持的数据集平台：{query.source}",
                code=EXIT_CONFIG,
                hint="仅支持 modelscope 或 hf",
            )
        models.validate_strict_hub_id(query.dataset_id)
        if query.revision is not None:
            models.validate_revision(query.revision)
        adapter = dataset_hub.get_adapter(query.source)
        if not adapter.available:
            raise FtwError(
                f"{adapter.display_name}（{adapter.id}）暂未接入：{adapter.note}",
                code=EXIT_CONFIG,
            )
        opts = dataset_hub.HubPreviewOptions(
            limit=query.limit,
            config=query.config,
            split=query.split,
            root=root,
            revision=query.revision,
        )
        raw = adapter.preview(query.dataset_id, opts)
        denied, denied_reasons = dataset_hub.is_denied_license(raw.get("license"))
        body = {**raw, "license_denied": denied, "denied_reasons": denied_reasons}
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    return JSONResponse(status_code=200, content=scrub_obj(root, body))


def _assert_hub_license_allowed(meta: Mapping[str, Any], stage: str) -> None:
    lic = meta.get("license")
    denied, reasons = dataset_hub.is_denied_license(lic)
    if denied:
        raise FtwError(
            f"{stage}检测到禁止许可证（{'、'.join(reasons)}）：{lic}",
            code=EXIT_CONFIG,
            hint="LICENSE_DENY 数据集禁止导入，请选择其他数据集",
        )


def _decompress_gzip_bounded(src: Path, dst: Path, max_bytes: int) -> None:
    compressed_size = max(src.stat().st_size, 1)
    total = 0
    try:
        with gzip.open(src, "rb") as reader, dst.open("wb") as writer:
            while True:
                chunk = reader.read(agent_collect.CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise FtwError(
                        f"解压后数据超过大小上限（{max_bytes} 字节）",
                        code=EXIT_SOURCE,
                        hint="请选择更小的数据集或指定 split",
                    )
                if (
                    total > GZIP_RATIO_FLOOR_BYTES
                    and total > compressed_size * GZIP_MAX_COMPRESSION_RATIO
                ):
                    raise FtwError(
                        f"gzip 压缩比异常（超过 {GZIP_MAX_COMPRESSION_RATIO}:1 上限）",
                        code=EXIT_SOURCE,
                        hint="疑似压缩炸弹或异常文件，已拒绝解压导入",
                    )
                writer.write(chunk)
    except (OSError, EOFError, zlib.error) as exc:
        dst.unlink(missing_ok=True)
        raise FtwError(f"gzip 数据解压失败：{exc}", code=EXIT_SOURCE) from exc
    except BaseException:
        dst.unlink(missing_ok=True)
        raise


def _stage_hub_import_file(
    dl_dir: Path, dl_meta: Mapping[str, Any], tmp_dir: Path
) -> tuple[Path, str]:
    raw_primary = dl_meta.get("primary_file")
    if not isinstance(raw_primary, str) or not raw_primary:
        raise FtwError("下载结果缺少 primary_file", code=EXIT_SOURCE)
    rel = model_pull.validate_rel_file_path(raw_primary)
    primary = dl_dir / rel
    paths.assert_no_symlink_chain(primary, dl_dir)
    if not primary.is_file():
        raise FtwError(f"下载主文件不存在：{rel.as_posix()}", code=EXIT_SOURCE)
    lower = primary.name.lower()
    if lower.endswith(GZIP_SUFFIXES):
        out = tmp_dir / "decompressed.jsonl"
        _decompress_gzip_bounded(primary, out, agent_collect.SIZE_LIMIT_BYTES)
        return out, "jsonl"
    if lower.endswith((".jsonl", ".ndjson")):
        return primary, "jsonl"
    if lower.endswith(".json"):
        return primary, "json"
    if lower.endswith(".csv"):
        return primary, "csv"
    if lower.endswith(".xlsx"):
        return primary, "xlsx"
    raise FtwError(
        f"不支持导入的文件格式：{primary.name}",
        code=EXIT_CONFIG,
        hint="仅支持 .jsonl / .jsonl.gz / .json / .csv / .xlsx",
    )


def _get_available_hub_adapter(source: str) -> dataset_hub.DatasetHubAdapter:
    adapter = dataset_hub.get_adapter(source)
    if not adapter.available:
        raise FtwError(
            f"{adapter.display_name}（{adapter.id}）暂未接入：{adapter.note}",
            code=EXIT_CONFIG,
        )
    return adapter


def _precheck_hub_phase1_paths(root: Path, proj_dir: Path, name: str) -> None:
    source_dir = proj_dir / importer.SOURCE_DIR
    targets = (
        proj_dir,
        proj_dir / "datasets",
        source_dir,
        source_dir / importer.TARGET,
        source_dir / f"{importer.TARGET}.tmp",
        source_dir / importer.LOCK_FILE,
        source_dir / importer.REPORT,
        proj_dir / importer.PROJECT_YAML,
        proj_dir / f"{importer.PROJECT_YAML}.tmp",
        proj_dir / "reports",
        proj_dir / profile.PROFILE_PATH,
        proj_dir / profile.GENERATION_PATH,
        root / "agent" / "audit" / f"{name}.jsonl",
    )
    for target in targets:
        lifecycle.assert_no_symlink_chain(target, root)


def _run_hub_phase1(
    root: Path,
    name: str,
    staged_file: Path,
    fmt: str,
    options: importer.ImportOptions,
) -> tuple[dict[str, Any], list[str]]:
    proj_dir = root / "projects" / name
    warnings: list[str] = []
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        _ensure_project_idle(root, name)
        _precheck_hub_phase1_paths(root, proj_dir, name)
        report = importer.run_import(proj_dir, staged_file, fmt=fmt, options=options)
        try:
            profile.generate_profile(proj_dir)
        except Exception as exc:  # noqa: BLE001 - 画像失败不阻断已成功的导入
            logger.warning("导入后生成数据画像失败（%s）：%s", name, exc)
            warnings.append(f"数据画像刷新失败：{exc}")
    return report, warnings


def _download_and_import_hub(
    root: Path,
    name: str,
    payload: DatasetHubImportRequest,
    clean_mapping: dict[str, str] | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    adapter = _get_available_hub_adapter(payload.source)
    preview_opts = dataset_hub.HubPreviewOptions(
        limit=1, config=payload.config, split=payload.split, root=root, revision=payload.revision
    )
    _assert_hub_license_allowed(adapter.preview(payload.dataset_id, preview_opts), "预览")
    options = importer.ImportOptions(
        mapping=clean_mapping,
        origin=f"{payload.source}:{payload.dataset_id}",
    )
    with tempfile.TemporaryDirectory(prefix="ftflow-hub-import-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        dl_dir = tmp_dir / "dl"
        dl_opts = dataset_hub.HubDownloadOptions(
            max_bytes=agent_collect.SIZE_LIMIT_BYTES,
            root=root,
            config=payload.config,
            split=payload.split,
            revision=payload.revision,
        )
        dl_meta = adapter.download(payload.dataset_id, dl_dir, dl_opts)
        _assert_hub_license_allowed(dl_meta, "下载清单")
        staged_file, fmt = _stage_hub_import_file(dl_dir, dl_meta, tmp_dir)
        report, warnings = _run_hub_phase1(root, name, staged_file, fmt, options)
    if dl_meta.get("truncated"):
        warnings.append("数据集已按行数上限截断，仅导入前段样本")
    files = dl_meta.get("files") or []
    if isinstance(files, list) and len(files) > 1:
        extra_count = len(files) - 1
        warnings.append(
            f"下载共含 {len(files)} 个文件，仅导入主文件 {dl_meta.get('primary_file')}，"
            f"其余 {extra_count} 个文件未导入"
        )
    return report, dl_meta, warnings


def _finalize_hub_import(
    root: Path,
    name: str,
    payload: DatasetHubImportRequest,
    outcome: tuple[dict[str, Any], dict[str, Any], list[str]],
) -> dict[str, Any]:
    report, dl_meta, warnings = outcome
    rows = int(report.get("rows", 0))
    proj_dir = root / "projects" / name
    # Phase 2 必须在退出双锁后运行，避免同进程重入 project_lock 死锁。
    phase2 = data_workbench._run_phase2_rebuild(root, proj_dir, name, rows)
    audit_ref = lifecycle.append_project_audit(
        root,
        name,
        {
            "action": "data.hub_import",
            "actor": "web",
            "source": payload.source,
            "dataset_id": payload.dataset_id,
            "revision": dl_meta.get("revision"),
            "license": dl_meta.get("license"),
            "imported_file": dl_meta.get("primary_file"),
            "rows": rows,
            "snapshot": report.get("snapshot"),
            "confirmed": True,
            "rebuilt": phase2["rebuilt"],
        },
    )
    return scrub_obj(
        root,
        {
            "ok": True,
            "source": payload.source,
            "dataset_id": payload.dataset_id,
            "revision": dl_meta.get("revision"),
            "license": dl_meta.get("license"),
            "imported_file": dl_meta.get("primary_file"),
            "rows": rows,
            "bad_rows": int(report.get("rejected", 0)),
            "snapshot": report.get("snapshot"),
            "status": str(report.get("status", "")),
            "readiness": report.get("readiness") or importer.assess_readiness(rows),
            "rebuilt": phase2["rebuilt"],
            "leakage": phase2["leakage"],
            "rebuild_error": phase2["rebuild_error"],
            "warnings": warnings,
            "audit_ref": audit_ref,
            "replayed": False,
        },
    )


def _handle_hub_import(
    root: Path, name: str, payload: DatasetHubImportRequest, request: Request
) -> JSONResponse:
    try:
        _safe_hub_project_dir(root, name)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    key = idempotency_key(request)
    if not payload.confirm:
        return ftw_problem_response(
            root,
            request,
            FtwError(
                "一键导入公开数据集命中 R4 审批红线，需要显式确认",
                code=EXIT_APPROVAL,
                hint="确认来源与许可证后传入 confirm=true 重试",
            ),
        )
    try:
        models.validate_strict_hub_id(payload.dataset_id)
        if payload.revision is not None:
            models.validate_revision(payload.revision)
        clean_mapping = _clean_import_mapping(payload.mapping)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    scope = f"data:hub_import:{name}"
    normalized_payload = {**payload.model_dump(), "mapping": clean_mapping}
    key, replay = _replay_or_claim_json(root, request, scope, normalized_payload, key=key)
    if replay is not None:
        return replay
    try:
        # 下载前快速失败：忙碌工程直接返 409，避免先拉取高达 2 GB 的暂存文件。
        _ensure_project_idle(root, name)
        outcome = _download_and_import_hub(root, name, payload, clean_mapping)
        body = _finalize_hub_import(root, name, payload, outcome)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
    return JSONResponse(status_code=200, content=body)


def _register_hub_routes(router: APIRouter, root: Path) -> None:
    """挂载公开数据集平台目录、预览与一键导入路由（REQ-ECO-003）。"""

    @router.get(f"{API_PREFIX}/datasets/hub/adapters")
    def list_dataset_hub_adapters() -> JSONResponse:
        return JSONResponse(status_code=200, content={"adapters": dataset_hub.list_adapters()})

    @router.get(f"{API_PREFIX}/projects/{{name}}/datasets/hub/preview")
    def preview_dataset_hub(
        name: str,
        request: Request,
        query: Annotated[DatasetHubPreviewQuery, Query()],
    ) -> JSONResponse:
        return _hub_preview_response(root, name, query, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/datasets/hub/import")
    def import_dataset_hub(
        name: str,
        payload: DatasetHubImportRequest,
        request: Request,
    ) -> JSONResponse:
        return _handle_hub_import(root, name, payload, request)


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


DOC_MULTIPART_OVERHEAD_BYTES = 64 * 1024
DOC_MAX_MULTIPART_PARTS = 20
DOC_PART_HEADER_MAX_BYTES = 8 * 1024
DOC_MAX_FORM_FIELD_BYTES = 1024
DOC_BOUNDARY_MAX_CHARS = 200
DOC_STREAM_CHUNK_BYTES = 64 * 1024


class DocChunkInput(BaseModel):
    """文档切块转蒸馏种子条目（禁 extra 字段）。"""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str | None = Field(default=None, max_length=128)
    group_id: str | None = Field(default=None, max_length=64)
    section_title: str = Field(default="", max_length=512)
    text: str = Field(min_length=1, max_length=16_000)
    char_count: int | None = Field(default=None, ge=0)
    estimated_tokens: int | None = Field(default=None, ge=0)


class DocToSeedsRequest(BaseModel):
    """将文档切块写入 distill/tasks/seeds.jsonl 的请求体（禁 extra 字段）。"""

    model_config = ConfigDict(extra="forbid")

    chunks: list[DocChunkInput] = Field(min_length=1, max_length=5000)
    instruction_prefix: str = Field(default="", max_length=2000)


@dataclass(frozen=True)
class _ParsedMultipartDoc:
    file_path: Path
    filename: str
    engine: str
    max_chars: int
    overlap_chars: int


def _extract_multipart_boundary(content_type: str) -> bytes:
    parts = [segment.strip() for segment in content_type.split(";")]
    if not parts or parts[0].lower() != "multipart/form-data":
        raise FtwError("Content-Type 必须是 multipart/form-data", code=EXIT_PARSE)
    for segment in parts[1:]:
        key, sep, value = segment.partition("=")
        if sep and key.strip().lower() == "boundary":
            cleaned = value.strip()
            if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
                cleaned = cleaned[1:-1]
            if (
                not cleaned
                or len(cleaned) > DOC_BOUNDARY_MAX_CHARS
                or any(ch in cleaned for ch in "\r\n\x00")
            ):
                raise FtwError("multipart boundary 非法", code=EXIT_PARSE)
            try:
                return cleaned.encode("ascii")
            except UnicodeEncodeError as exc:
                raise FtwError("multipart boundary 必须是 ASCII", code=EXIT_PARSE) from exc
    raise FtwError("multipart/form-data 缺少 boundary 参数", code=EXIT_PARSE)


async def _stream_doc_multipart_async(
    request: Request, raw_path: Path, max_total_bytes: int
) -> tuple[int, JSONResponse | None]:
    """流式落盘 multipart 原始请求体并严格限总字节，避免无界内存占用。"""
    content_length = request.headers.get("content-length", "").strip()
    if (
        content_length.isascii()
        and content_length.isdigit()
        and int(content_length) > max_total_bytes
    ):
        return 0, problem_response(
            request, 413, f"上传请求超过上限（{doc_ingest.MAX_DOC_BYTES} 字节）"
        )
    total = 0
    handle: Any = await asyncio.to_thread(raw_path.open, "wb")
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            total += len(chunk)
            if total > max_total_bytes:
                await asyncio.to_thread(handle.close)
                handle = None
                return total, problem_response(
                    request, 413, f"上传文档超过上限（{doc_ingest.MAX_DOC_BYTES} 字节）"
                )
            await asyncio.to_thread(handle.write, chunk)
    finally:
        if handle is not None:
            await asyncio.to_thread(handle.close)
    if total == 0:
        return 0, problem_response(request, 422, "上传文件不能为空", code=EXIT_PARSE)
    return total, None


@dataclass(frozen=True)
class _BoundaryHit:
    pos: int
    prev_nl_len: int
    post_nl_len: int
    is_closing: bool


def _boundary_newline_lengths(
    window: bytes, idx: int, abs_pos: int, needle_len: int
) -> tuple[int, int, bool] | None:
    if abs_pos == 0:
        prev_nl_len = 0
    elif idx >= 2 and window[idx - 2 : idx] == b"\r\n":
        prev_nl_len = 2
    elif idx >= 1 and window[idx - 1 : idx] == b"\n":
        prev_nl_len = 1
    else:
        return None
    after_pos = idx + needle_len
    tail = window[after_pos : after_pos + 2]
    if tail == b"\r\n":
        return prev_nl_len, 2, False
    if tail == b"--":
        return prev_nl_len, 0, True
    if tail.startswith(b"\n"):
        return prev_nl_len, 1, False
    return None


def _scan_window_boundaries(
    window: bytes,
    win_base: int,
    needle: bytes,
    seen_offsets: set[int],
) -> list[_BoundaryHit]:
    found: list[_BoundaryHit] = []
    start = 0
    needle_len = len(needle)
    while (idx := window.find(needle, start)) != -1:
        abs_pos = win_base + idx
        if abs_pos not in seen_offsets:
            meta = _boundary_newline_lengths(window, idx, abs_pos, needle_len)
            if meta is not None:
                seen_offsets.add(abs_pos)
                prev_nl, post_nl, is_closing = meta
                found.append(_BoundaryHit(abs_pos, prev_nl, post_nl, is_closing))
        start = idx + 1
    return found


def _find_boundary_positions(raw_path: Path, boundary: bytes) -> list[_BoundaryHit]:
    needle = b"--" + boundary
    overlap = len(needle) + 6
    positions: list[_BoundaryHit] = []
    seen_offsets: set[int] = set()
    with raw_path.open("rb") as handle:
        offset = 0
        carry = b""
        while chunk := handle.read(DOC_STREAM_CHUNK_BYTES):
            window = carry + chunk
            win_base = offset - len(carry)
            for item in _scan_window_boundaries(window, win_base, needle, seen_offsets):
                positions.append(item)
                if len(positions) > DOC_MAX_MULTIPART_PARTS + 1:
                    raise FtwError("multipart 分段数量超过上限", code=EXIT_PARSE)
                if item.is_closing:
                    return positions
            offset += len(chunk)
            carry = window[-overlap:] if len(window) >= overlap else window
    return positions


def _multipart_part_ranges(raw_path: Path, boundary: bytes) -> list[tuple[int, int]]:
    positions = _find_boundary_positions(raw_path, boundary)
    if len(positions) < 2 or not positions[-1].is_closing:
        raise FtwError("multipart/form-data 格式损坏：缺少完整闭合边界", code=EXIT_PARSE)
    needle_len = len(b"--" + boundary)
    ranges: list[tuple[int, int]] = []
    for idx in range(len(positions) - 1):
        cur = positions[idx]
        nxt = positions[idx + 1]
        if cur.is_closing:
            break
        part_start = cur.pos + needle_len + cur.post_nl_len
        part_end = nxt.pos - nxt.prev_nl_len
        if part_end < part_start:
            raise FtwError("multipart/form-data 分段偏移非法", code=EXIT_PARSE)
        ranges.append((part_start, part_end))
    return ranges


def _copy_file_range_bounded(
    raw_path: Path, span: tuple[int, int], dest_path: Path, max_bytes: int
) -> None:
    body_start, body_end = span
    body_len = body_end - body_start
    if body_len <= 0:
        raise FtwError("上传文件不能为空", code=EXIT_PARSE)
    if body_len > max_bytes:
        raise doc_ingest.DocTooLargeError(
            f"上传文档超过上限（{max_bytes} 字节）",
            code=EXIT_PARSE,
            hint="请拆分文档后重试",
        )
    remaining = body_len
    with raw_path.open("rb") as src, dest_path.open("wb") as dst:
        src.seek(body_start)
        while remaining > 0:
            chunk = src.read(min(DOC_STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                break
            dst.write(chunk)
            remaining -= len(chunk)


def _parse_int_form_field(raw: str, field_name: str) -> int:
    text = raw.strip()
    if not text.isascii() or not text.isdigit():
        raise FtwError(f"表单字段 {field_name} 必须是整数", code=EXIT_PARSE)
    return int(text)


def _extract_part_meta(
    raw_path: Path, part_start: int, part_end: int
) -> tuple[str, str | None, int]:
    head_len = min(part_end - part_start, DOC_PART_HEADER_MAX_BYTES)
    with raw_path.open("rb") as handle:
        handle.seek(part_start)
        head_bytes = handle.read(head_len)
    candidates = [
        (idx, len(sep))
        for sep in (b"\r\n\r\n", b"\n\n")
        if (idx := head_bytes.find(sep)) != -1
    ]
    if not candidates:
        raise FtwError("multipart 分段缺少头部结束符", code=EXIT_PARSE)
    sep_idx, sep_len = min(candidates, key=lambda pair: pair[0])
    try:
        header_text = head_bytes[:sep_idx].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FtwError("multipart 头部不是有效的 UTF-8", code=EXIT_PARSE) from exc
    msg = email.parser.HeaderParser().parsestr(header_text)
    try:
        raw_name = msg.get_param("name", header="content-disposition")
        raw_filename = msg.get_filename()
    except LookupError as exc:
        raise FtwError(f"multipart 头部编码不受支持：{exc}", code=EXIT_PARSE) from exc
    field_name = raw_name if isinstance(raw_name, str) else ""
    filename = raw_filename if isinstance(raw_filename, str) else None
    return field_name, filename, part_start + sep_idx + sep_len


def _read_small_form_field(raw_path: Path, body_start: int, part_end: int) -> str:
    length = part_end - body_start
    if length > DOC_MAX_FORM_FIELD_BYTES:
        raise FtwError("表单文本字段超过大小上限", code=EXIT_PARSE)
    with raw_path.open("rb") as handle:
        handle.seek(body_start)
        raw = handle.read(length)
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise FtwError("表单字段不是有效的 UTF-8", code=EXIT_PARSE) from exc


def _extract_multipart_doc(
    raw_path: Path, boundary: bytes, tmp_dir: Path
) -> _ParsedMultipartDoc:
    ranges = _multipart_part_ranges(raw_path, boundary)
    fields: dict[str, str] = {}
    saved_path: Path | None = None
    safe_name = ""
    for part_start, part_end in ranges:
        name, filename, body_start = _extract_part_meta(raw_path, part_start, part_end)
        if name == "file" or filename is not None:
            if saved_path is not None:
                raise FtwError("multipart 请求不能包含重复的 file 文件字段", code=EXIT_PARSE)
            safe_name, ext = doc_ingest.validate_doc_filename(filename or "")
            saved_path = tmp_dir / f"upload{ext}"
            _copy_file_range_bounded(
                raw_path, (body_start, part_end), saved_path, doc_ingest.MAX_DOC_BYTES
            )
        elif name in {"engine", "max_chars", "overlap_chars"}:
            fields[name] = _read_small_form_field(raw_path, body_start, part_end)
    if saved_path is None:
        raise FtwError("multipart 请求缺少 file 文件字段", code=EXIT_PARSE)
    engine = fields.get("engine") or "auto"
    max_chars = (
        _parse_int_form_field(fields["max_chars"], "max_chars")
        if fields.get("max_chars")
        else doc_ingest.DEFAULT_MAX_CHARS
    )
    overlap_chars = (
        _parse_int_form_field(fields["overlap_chars"], "overlap_chars")
        if fields.get("overlap_chars")
        else doc_ingest.DEFAULT_OVERLAP_CHARS
    )
    return _ParsedMultipartDoc(saved_path, safe_name, engine, max_chars, overlap_chars)


def _parse_doc_preview_sync(raw_path: Path, boundary: bytes, tmp_dir: Path) -> dict[str, Any]:
    doc_req = _extract_multipart_doc(raw_path, boundary, tmp_dir)
    chunk_opts = doc_ingest.ChunkOptions(
        max_chars=doc_req.max_chars, overlap_chars=doc_req.overlap_chars
    )
    parse_opts = doc_ingest.DocParseOptions(engine=doc_req.engine, chunk_options=chunk_opts)
    parsed = doc_ingest.parse_document(
        doc_req.file_path,
        doc_name=doc_req.filename,
        options=parse_opts,
        boundary=tmp_dir,
    )
    splits = doc_ingest.assign_leak_safe_splits(parsed.chunks)
    return {
        "filename": parsed.filename,
        "format": parsed.format,
        "engine_used": parsed.engine_used,
        "sections_count": len(parsed.sections),
        "chunks_count": len(parsed.chunks),
        "group_count": len({chunk.group_id for chunk in parsed.chunks}),
        "split_preview": {key: len(items) for key, items in splits.items()},
        "preview_chunks": [
            chunk.to_dict() for chunk in parsed.chunks[: doc_ingest.MAX_PREVIEW_CHUNKS]
        ],
        "warnings": parsed.warnings,
    }


async def _handle_doc_parse(root: Path, name: str, request: Request) -> JSONResponse:
    try:
        await asyncio.to_thread(_checked_project_dir, root, name)
        boundary = _extract_multipart_boundary(request.headers.get("content-type", ""))
    except FtwError as exc:
        return await asyncio.to_thread(ftw_problem_response, root, request, exc)
    max_total = doc_ingest.MAX_DOC_BYTES + DOC_MULTIPART_OVERHEAD_BYTES
    with tempfile.TemporaryDirectory(prefix="ftflow-doc-up-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        raw_path = tmp_dir / "body.multipart"
        _total, err_resp = await _stream_doc_multipart_async(request, raw_path, max_total)
        if err_resp is not None:
            return err_resp
        try:
            body = await asyncio.to_thread(_parse_doc_preview_sync, raw_path, boundary, tmp_dir)
        except doc_ingest.DocTooLargeError as exc:
            return problem_response(
                request, 413, exc.message, code=exc.code, hint=exc.hint
            )
        except FtwError as exc:
            return await asyncio.to_thread(ftw_problem_response, root, request, exc)
    return JSONResponse(status_code=200, content=await asyncio.to_thread(scrub_obj, root, body))


def _handle_doc_to_seeds(
    root: Path, name: str, payload: DocToSeedsRequest, request: Request
) -> JSONResponse:
    _checked_project_dir(root, name)
    scope = f"distill_seeds:{name}"
    payload_dump = payload.model_dump()
    fp_payload = {"action": "doc-to-seeds", **payload_dump}
    key, replay = _replay_or_claim_json(root, request, scope, fp_payload)
    if replay is not None:
        return replay
    try:
        result = doc_ingest.write_chunks_as_distill_seeds(
            root,
            name,
            payload_dump["chunks"],
            instruction_prefix=payload.instruction_prefix,
        )
        body = {**scrub_obj(root, result), "replayed": False}
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
    return JSONResponse(status_code=201, content=body)


def _register_doc_ingest_routes(router: APIRouter, root: Path) -> None:
    """挂载非结构化文档摄取、解析预览与转蒸馏种子路由（Track W3-5）。"""

    @router.get(f"{API_PREFIX}/data/doc-engines")
    def get_doc_engines() -> JSONResponse:
        return JSONResponse(status_code=200, content=doc_ingest.detect_doc_engines())

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/documents/parse")
    async def parse_project_document(name: str, request: Request) -> JSONResponse:
        return await _handle_doc_parse(root, name, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/documents/to-seeds", status_code=201)
    def save_document_chunks_as_seeds(
        name: str, payload: DocToSeedsRequest, request: Request
    ) -> JSONResponse:
        return _handle_doc_to_seeds(root, name, payload, request)


TRACE_BODY_OVERHEAD_BYTES = 2 * 1024 * 1024
TRACE_OUTER_JSON_DEPTH = 8


class TraceParseRequest(BaseModel):
    """外部生产 trace 预览解析请求体（禁 extra 字段）。"""

    model_config = ConfigDict(extra="forbid")

    content: str
    format: Literal["auto", "langfuse", "phoenix", "openai_jsonl", "litellm"] = "auto"
    strip_system_prompt: Literal["none", "repeated", "all"] = "repeated"
    pii_mode: Literal["detect", "redact", "reject"] = "redact"


class TraceImportRequest(BaseModel):
    """外部生产 trace 导入请求体（禁 extra 字段，rebuild 要求严格布尔值）。"""

    model_config = ConfigDict(extra="forbid")

    content: str
    format: Literal["auto", "langfuse", "phoenix", "openai_jsonl", "litellm"] = "auto"
    strip_system_prompt: Literal["none", "repeated", "all"] = "repeated"
    pii_mode: Literal["detect", "redact", "reject"] = "redact"
    rebuild: StrictBool = False


async def _read_bounded_json_dict(
    request: Request, max_total_bytes: int
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """流式有界读取 JSON 对象请求体，超限立即返 413 防止无界内存缓冲。"""
    content_length = request.headers.get("content-length", "").strip()
    if (
        content_length.isascii()
        and content_length.isdigit()
        and int(content_length) > max_total_bytes
    ):
        return None, problem_response(
            request, 413, f"Trace 请求超过上限（{trace_import.MAX_TRACE_BYTES} 字节）"
        )
    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_total_bytes:
            return None, problem_response(
                request, 413, f"Trace 请求超过上限（{trace_import.MAX_TRACE_BYTES} 字节）"
            )
        buf.extend(chunk)
    if not buf:
        return None, problem_response(request, 422, "请求体不能为空", code=EXIT_PARSE)
    try:
        raw_text = buf.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, problem_response(request, 422, f"请求体 JSON 解析失败：{exc}", code=EXIT_PARSE)
    try:
        trace_import.check_json_depth(raw_text, max_depth=TRACE_OUTER_JSON_DEPTH)
        parsed = json.loads(raw_text)
    except FtwError as exc:
        return None, problem_response(
            request, 422, exc.message, code=exc.code, hint=exc.hint
        )
    except RecursionError:
        return None, problem_response(
            request,
            422,
            f"请求体 JSON 嵌套深度超过上限（{TRACE_OUTER_JSON_DEPTH}）",
            code=EXIT_PARSE,
        )
    except json.JSONDecodeError as exc:
        return None, problem_response(request, 422, f"请求体 JSON 解析失败：{exc}", code=EXIT_PARSE)
    if not isinstance(parsed, dict):
        return None, problem_response(request, 422, "请求体顶层必须是 JSON 对象", code=EXIT_PARSE)
    return parsed, None


async def _validate_trace_request(
    request: Request, model_cls: type[TraceParseRequest] | type[TraceImportRequest]
) -> tuple[TraceParseRequest | TraceImportRequest | None, bytes, JSONResponse | None]:
    max_total = trace_import.MAX_TRACE_BYTES + TRACE_BODY_OVERHEAD_BYTES
    raw_obj, err_resp = await _read_bounded_json_dict(request, max_total)
    if err_resp is not None or raw_obj is None:
        return None, b"", err_resp
    try:
        payload = model_cls.model_validate(raw_obj)
    except ValidationError as exc:
        errs = exc.errors()
        detail = str(errs[0]["msg"]) if errs else "参数校验失败"
        return (
            None,
            b"",
            problem_response(request, 422, f"请求体校验失败：{detail}", code=EXIT_PARSE),
        )
    try:
        content_bytes = payload.content.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        return (
            None,
            b"",
            problem_response(request, 422, f"Trace 内容不是有效 UTF-8：{exc}", code=EXIT_PARSE),
        )
    if len(content_bytes) > trace_import.MAX_TRACE_BYTES:
        return (
            None,
            b"",
            problem_response(
                request, 413, f"Trace 内容超过上限（{trace_import.MAX_TRACE_BYTES} 字节）"
            ),
        )
    return payload, content_bytes, None


async def _handle_trace_parse(root: Path, name: str, request: Request) -> JSONResponse:
    try:
        await asyncio.to_thread(_checked_project_dir, root, name)
    except FtwError as exc:
        return await asyncio.to_thread(ftw_problem_response, root, request, exc)
    payload, content_bytes, err_resp = await _validate_trace_request(request, TraceParseRequest)
    if err_resp is not None or payload is None:
        return err_resp or problem_response(request, 422, "请求体无效", code=EXIT_PARSE)
    opts = trace_import.TraceImportOptions(
        format=payload.format,
        strip_system_prompt=payload.strip_system_prompt,
        pii_mode=payload.pii_mode,
    )
    try:
        body = await asyncio.to_thread(trace_import.parse_traces, content_bytes, options=opts)
    except trace_import.TraceTooLargeError as exc:
        return problem_response(request, 413, exc.message, code=exc.code, hint=exc.hint)
    except FtwError as exc:
        return await asyncio.to_thread(ftw_problem_response, root, request, exc)
    return JSONResponse(status_code=200, content=await asyncio.to_thread(scrub_obj, root, body))


def _execute_trace_import(
    root: Path,
    name: str,
    content_bytes: bytes,
    opts: trace_import.TraceImportOptions,
) -> dict[str, Any]:
    raw_body = trace_import.import_traces_to_project(root, name, content_bytes, options=opts)
    return {**scrub_obj(root, raw_body), "replayed": False}


async def _handle_trace_import(root: Path, name: str, request: Request) -> JSONResponse:
    try:
        await asyncio.to_thread(_checked_project_dir, root, name)
    except FtwError as exc:
        return await asyncio.to_thread(ftw_problem_response, root, request, exc)
    key = idempotency_key(request)
    payload, content_bytes, err_resp = await _validate_trace_request(request, TraceImportRequest)
    if err_resp is not None or not isinstance(payload, TraceImportRequest):
        return err_resp or problem_response(request, 422, "请求体无效", code=EXIT_PARSE)
    scope = f"data:traces_import:{name}"
    fp_payload = {
        "content_sha256": hashlib.sha256(content_bytes).hexdigest(),
        "format": payload.format,
        "strip_system_prompt": payload.strip_system_prompt,
        "pii_mode": payload.pii_mode,
        "rebuild": payload.rebuild,
    }
    key, replay = await asyncio.to_thread(
        _replay_or_claim_json, root, request, scope, fp_payload, key=key
    )
    if replay is not None:
        return replay
    opts = trace_import.TraceImportOptions(
        format=payload.format,
        strip_system_prompt=payload.strip_system_prompt,
        pii_mode=payload.pii_mode,
        rebuild=payload.rebuild,
        actor="web",
    )
    try:
        body = await asyncio.to_thread(_execute_trace_import, root, name, content_bytes, opts)
    except trace_import.TraceTooLargeError as exc:
        await asyncio.to_thread(jobs.idempotency_release, root, scope, key)
        return problem_response(request, 413, exc.message, code=exc.code, hint=exc.hint)
    except FtwError as exc:
        await asyncio.to_thread(jobs.idempotency_release, root, scope, key)
        return await asyncio.to_thread(ftw_problem_response, root, request, exc)
    except BaseException:
        await asyncio.to_thread(jobs.idempotency_release, root, scope, key)
        raise
    await asyncio.to_thread(
        jobs.idempotency_bind, root, scope, key, json.dumps(body, ensure_ascii=False)
    )
    return JSONResponse(status_code=201, content=body)


def _register_trace_import_routes(router: APIRouter, root: Path) -> None:
    """挂载外部生产 trace 预览解析与导入路由（Track W5-3）。"""

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/traces/parse")
    async def parse_project_traces(name: str, request: Request) -> JSONResponse:
        return await _handle_trace_parse(root, name, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/traces/import", status_code=201)
    async def import_project_traces(name: str, request: Request) -> JSONResponse:
        return await _handle_trace_import(root, name, request)
