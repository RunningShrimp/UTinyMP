"""数据域子模块：非结构化文档摄取与外部生产 Trace 导入路由。

从 routes_data.py 拆出以降低单模块体积；依赖通过 DataIngestDeps 注入，
严禁反向 import routes_data（AGENTS.md §5.2，零延迟 import）。
"""

from __future__ import annotations

import asyncio
import email.parser
import hashlib
import json
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from ftflow.api.common import (
    API_PREFIX,
    ftw_problem_response,
    idempotency_key,
    problem_response,
    scrub_obj,
)
from ftflow.core import doc_ingest, jobs, trace_import
from ftflow.core.errors import EXIT_PARSE, FtwError

DOC_MULTIPART_OVERHEAD_BYTES = 64 * 1024
DOC_MAX_MULTIPART_PARTS = 20
DOC_PART_HEADER_MAX_BYTES = 8 * 1024
DOC_MAX_FORM_FIELD_BYTES = 1024
DOC_BOUNDARY_MAX_CHARS = 200
DOC_STREAM_CHUNK_BYTES = 64 * 1024

TRACE_BODY_OVERHEAD_BYTES = 2 * 1024 * 1024
TRACE_OUTER_JSON_DEPTH = 8


class ReplayOrClaimFn(Protocol):
    """Idempotency-Key 回放或占位回调签名。"""

    def __call__(
        self,
        root: Path,
        request: Request,
        scope: str,
        payload_obj: Mapping[str, Any],
        *,
        key: str | None = None,
    ) -> tuple[str, JSONResponse | None]: ...


@dataclass(frozen=True)
class DataIngestDeps:
    """文档摄取与 Trace 导入路由注入依赖（避免反向 import routes_data）。"""

    checked_project_dir: Callable[[Path, str], Path]
    replay_or_claim_json: ReplayOrClaimFn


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


@dataclass(frozen=True)
class _ParsedMultipartDoc:
    file_path: Path
    filename: str
    engine: str
    max_chars: int
    overlap_chars: int


@dataclass(frozen=True)
class _BoundaryHit:
    pos: int
    prev_nl_len: int
    post_nl_len: int
    is_closing: bool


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


async def _handle_doc_parse(
    root: Path, name: str, request: Request, deps: DataIngestDeps
) -> JSONResponse:
    try:
        await asyncio.to_thread(deps.checked_project_dir, root, name)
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
    root: Path,
    name: str,
    payload: DocToSeedsRequest,
    request: Request,
    deps: DataIngestDeps,
) -> JSONResponse:
    try:
        deps.checked_project_dir(root, name)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    scope = f"distill_seeds:{name}"
    payload_dump = payload.model_dump()
    fp_payload = {"action": "doc-to-seeds", **payload_dump}
    key, replay = deps.replay_or_claim_json(root, request, scope, fp_payload)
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


def register_doc_ingest_routes(router: APIRouter, root: Path, deps: DataIngestDeps) -> None:
    """挂载非结构化文档摄取、解析预览与转蒸馏种子路由（Track W3-5）。"""

    @router.get(f"{API_PREFIX}/data/doc-engines")
    def get_doc_engines() -> JSONResponse:
        return JSONResponse(status_code=200, content=doc_ingest.detect_doc_engines())

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/documents/parse")
    async def parse_project_document(name: str, request: Request) -> JSONResponse:
        return await _handle_doc_parse(root, name, request, deps)

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/documents/to-seeds", status_code=201)
    def save_document_chunks_as_seeds(
        name: str, payload: DocToSeedsRequest, request: Request
    ) -> JSONResponse:
        return _handle_doc_to_seeds(root, name, payload, request, deps)


def _reject_non_standard_json_constant(token: str) -> Any:
    raise FtwError(f"请求体 JSON 含非法非标准常量：{token}", code=EXIT_PARSE)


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
        parsed = json.loads(raw_text, parse_constant=_reject_non_standard_json_constant)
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


async def _handle_trace_parse(
    root: Path, name: str, request: Request, deps: DataIngestDeps
) -> JSONResponse:
    try:
        await asyncio.to_thread(deps.checked_project_dir, root, name)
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


async def _handle_trace_import(
    root: Path, name: str, request: Request, deps: DataIngestDeps
) -> JSONResponse:
    try:
        await asyncio.to_thread(deps.checked_project_dir, root, name)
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
        deps.replay_or_claim_json, root, request, scope, fp_payload, key=key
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


def register_trace_import_routes(router: APIRouter, root: Path, deps: DataIngestDeps) -> None:
    """挂载外部生产 trace 预览解析与导入路由（Track W5-3）。"""

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/traces/parse")
    async def parse_project_traces(name: str, request: Request) -> JSONResponse:
        return await _handle_trace_parse(root, name, request, deps)

    @router.post(f"{API_PREFIX}/projects/{{name}}/data/traces/import", status_code=201)
    async def import_project_traces(name: str, request: Request) -> JSONResponse:
        return await _handle_trace_import(root, name, request, deps)
