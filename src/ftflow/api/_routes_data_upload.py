"""数据域子模块：上传暂存、流式落盘校验与双锁导入辅助函数。

从 routes_data.py 拆出以降低单模块体积；严禁反向 import routes_data
（AGENTS.md §5.2，零延迟 import）。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ftflow.api.common import ftw_problem_response, logger, problem_response
from ftflow.core import importer, jobs, lifecycle, locks, paths, profile, runner
from ftflow.core.errors import EXIT_CONCURRENT, EXIT_PARSE, FtwError

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_UPLOAD_ENV = "FTFLOW_MAX_UPLOAD_BYTES"
MAX_UPLOAD_FILENAME_CHARS = 255
UPLOAD_TTL_SECONDS = 24 * 3600
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".jsonl", ".json", ".csv", ".xlsx"})
UPLOAD_ID_PATTERN = re.compile(r"^upl-[0-9a-f]{12}$")
UPLOAD_META_FILE = "meta.json"


class DataImportRequest(BaseModel):
    """确认导入已上传的暂存数据文件（ADR-0022 §2 / ADR-0026）。"""

    upload_id: str
    format: Literal["jsonl", "json", "csv", "xlsx"] | None = None
    mapping: dict[str, str | None] | None = None
    sheet: str | None = None


def _read_optional_json(file: Path) -> Any:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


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
