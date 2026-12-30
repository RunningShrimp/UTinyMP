"""公开数据集 Hub 格式探测与有界流式预览解析子模块（无环叶子）。

从 dataset_hub.py 拆出以降低单模块体积；仅依赖标准库、httpx、openpyxl 与 ftflow.core/*，
严禁反向 import dataset_hub / search / collect（AGENTS.md §5.2，零延迟 import）。
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import httpx
import openpyxl
from openpyxl.utils.exceptions import InvalidFileException

from ftflow.core import model_pull
from ftflow.core.errors import EXIT_SOURCE, FtwError
from ftflow.core.xlsx_guard import (
    PREVIEW_XLSX_LIMITS,
    XlsxLimits,
    check_cell_bytes,
    validate_xlsx_bytes,
)

CHUNK_BYTES = model_pull.CHUNK_BYTES
MAX_PREVIEW_BYTES = 4 * 1024 * 1024
HTTP_RATE_LIMIT = 429
HUB_XLSX_LIMITS = replace(PREVIEW_XLSX_LIMITS, error_code=EXIT_SOURCE)
XLSX_PARSE_ERRORS = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    InvalidFileException,
    ET.ParseError,
    zlib.error,
    KeyError,
    ValueError,
    RuntimeError,
    EOFError,
    OSError,
)
SUPPORTED_RAW_SUFFIXES: tuple[str, ...] = (
    ".jsonl.gz",
    ".ndjson.gz",
    ".jsonl",
    ".ndjson",
    ".json",
    ".csv",
    ".xlsx",
)
_JSON_CONTAINER_KEYS: tuple[str, ...] = ("rows", "data", "items", "records")


@dataclass(frozen=True)
class _PreviewResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    truncated: bool


@dataclass
class _GzipStreamState:
    decomp: Any = field(default_factory=lambda: zlib.decompressobj(16 + zlib.MAX_WBITS))
    raw_total: int = 0


@dataclass(frozen=True)
class PreviewStreamDeps:
    """流式预览所需 HTTP/清洗回调与动态限额（避免反向 import dataset_hub）。"""

    headers: dict[str, str]
    allowed_origins: frozenset[tuple[str, str, int]]
    secret_values: tuple[str, ...]
    read_error_detail: Callable[[httpx.Response, tuple[str, ...]], str]
    read_bounded_bytes: Callable[[httpx.Response, int, tuple[str, ...], str], bytes]
    scrub: Callable[[str, tuple[str, ...]], str]
    max_preview_bytes: int = MAX_PREVIEW_BYTES
    xlsx_limits: XlsxLimits = HUB_XLSX_LIMITS


def _detect_format(rel_path: str) -> str:
    lower = rel_path.lower()
    if lower.endswith((".jsonl.gz", ".ndjson.gz")):
        return "jsonl.gz"
    if lower.endswith((".jsonl", ".ndjson")):
        return "jsonl"
    if lower.endswith(".json"):
        return "json"
    if lower.endswith(".csv"):
        return "csv"
    if lower.endswith(".xlsx"):
        return "xlsx"
    if lower.endswith(".parquet"):
        return "parquet"
    return "unknown"


def _is_supported_raw(rel_path: str) -> bool:
    return rel_path.lower().endswith(SUPPORTED_RAW_SUFFIXES)


def _sort_by_format(files: list[str]) -> list[str]:
    rank = {"jsonl": 0, "jsonl.gz": 1, "json": 2, "csv": 3, "xlsx": 4}
    return sorted(files, key=lambda rel: (rank.get(_detect_format(rel), 9), rel))


def _pick_raw_file(files: list[str], split: str | None) -> str | None:
    supported = [rel for rel in files if _is_supported_raw(rel)]
    if not supported:
        return None
    if split:
        token = split.lower()
        matching = [rel for rel in supported if token in Path(rel).name.lower()]
        if matching:
            return _sort_by_format(matching)[0]
    train = [rel for rel in supported if "train" in Path(rel).name.lower()]
    return _sort_by_format(train or supported)[0]


def _row_to_dict(item: Any) -> dict[str, Any]:
    return dict(item) if isinstance(item, dict) else {"value": item}


def _collect_columns(rows: list[dict[str, Any]]) -> list[str]:
    cols: list[str] = []
    for row in rows:
        for key in row:
            key_str = str(key)
            if key_str not in cols:
                cols.append(key_str)
    return cols


def _parse_jsonl_line(text: str) -> dict[str, Any]:
    try:
        return _row_to_dict(json.loads(text))
    except ValueError as exc:
        raise FtwError("预览数据含非法 JSONL 行", code=EXIT_SOURCE) from exc


def _consume_jsonl_buffer(
    buf: bytes, rows: list[dict[str, Any]], limit: int
) -> tuple[bytes, bool]:
    while b"\n" in buf:
        line, buf = buf.split(b"\n", 1)
        text = line.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        if len(rows) >= limit:
            return buf, True
        rows.append(_parse_jsonl_line(text))
    return buf, False


def _decompress_gzip_chunk(
    chunk: bytes, state: _GzipStreamState, *, max_bytes: int = MAX_PREVIEW_BYTES
) -> bytes:
    out: list[bytes] = []
    pending = chunk
    while pending:
        budget = max_bytes - state.raw_total + 1
        data = state.decomp.decompress(pending, budget)
        state.raw_total += len(data)
        if state.raw_total > max_bytes or state.decomp.unconsumed_tail:
            raise FtwError(f"预览数据超过大小上限（{max_bytes} 字节）", code=EXIT_SOURCE)
        if data:
            out.append(data)
        if not state.decomp.eof:
            break
        pending = state.decomp.unused_data
        state.decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    return b"".join(out)


def _stream_jsonl_preview(
    resp: httpx.Response,
    limit: int,
    deps: PreviewStreamDeps,
    *,
    gzipped: bool,
) -> _PreviewResult:
    rows: list[dict[str, Any]] = []
    buf = b""
    compressed_total = 0
    truncated = False
    max_bytes = deps.max_preview_bytes
    gz = _GzipStreamState() if gzipped else None
    try:
        for chunk in resp.iter_bytes(chunk_size=CHUNK_BYTES):
            if not chunk:
                continue
            compressed_total += len(chunk)
            if compressed_total > max_bytes:
                raise FtwError(
                    f"预览响应超过大小上限（{max_bytes} 字节）", code=EXIT_SOURCE
                )
            data = _decompress_gzip_chunk(chunk, gz, max_bytes=max_bytes) if gz else chunk
            buf, truncated = _consume_jsonl_buffer(buf + data, rows, limit)
            if truncated:
                break
        if not truncated and gz is not None:
            tail = gz.decomp.flush(max(1, max_bytes - gz.raw_total + 1))
            gz.raw_total += len(tail)
            if gz.raw_total > max_bytes:
                raise FtwError(
                    f"预览数据超过大小上限（{max_bytes} 字节）", code=EXIT_SOURCE
                )
            if tail:
                buf, truncated = _consume_jsonl_buffer(buf + tail, rows, limit)
    except (httpx.HTTPError, zlib.error) as exc:
        raise FtwError(
            "读取预览数据流失败", code=EXIT_SOURCE, hint=deps.scrub(str(exc), deps.secret_values)
        ) from exc
    if not truncated and buf.strip():
        if len(rows) >= limit:
            truncated = True
        else:
            rows.append(_parse_jsonl_line(buf.decode("utf-8", errors="replace").strip()))
    return _PreviewResult(columns=_collect_columns(rows), rows=rows, truncated=truncated)


def _parse_csv_preview(
    resp: httpx.Response, limit: int, deps: PreviewStreamDeps
) -> _PreviewResult:
    chunks: list[bytes] = []
    total = 0
    capped = False
    max_bytes = deps.max_preview_bytes
    try:
        for chunk in resp.iter_bytes(chunk_size=CHUNK_BYTES):
            if not chunk:
                continue
            if total + len(chunk) > max_bytes:
                chunks.append(chunk[: max_bytes - total])
                capped = True
                break
            chunks.append(chunk)
            total += len(chunk)
    except httpx.HTTPError as exc:
        raise FtwError(
            "读取 CSV 预览中断", code=EXIT_SOURCE, hint=deps.scrub(str(exc), deps.secret_values)
        ) from exc
    text = b"".join(chunks).decode("utf-8", errors="replace").lstrip("\ufeff")
    if capped and "\n" in text:
        text = text.rsplit("\n", 1)[0]
    reader = csv.DictReader(io.StringIO(text))
    rows: list[dict[str, Any]] = []
    truncated = capped
    try:
        for item in reader:
            if len(rows) >= limit:
                truncated = True
                break
            rows.append(dict(item))
        cols = [str(name) for name in (reader.fieldnames or [])] or _collect_columns(rows)
    except csv.Error as exc:
        raise FtwError(
            "预览 CSV 解析失败", code=EXIT_SOURCE, hint=deps.scrub(str(exc), deps.secret_values)
        ) from exc
    return _PreviewResult(columns=cols, rows=rows, truncated=truncated)


def _parse_json_preview(raw: bytes, limit: int) -> _PreviewResult:
    try:
        payload = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise FtwError("预览 JSON 解析失败", code=EXIT_SOURCE) from exc
    items: list[Any]
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = [payload]
        for key in _JSON_CONTAINER_KEYS:
            if isinstance(payload.get(key), list):
                items = payload[key]
                break
    else:
        raise FtwError("预览 JSON 顶层结构不支持", code=EXIT_SOURCE)
    rows = [_row_to_dict(item) for item in items[:limit]]
    return _PreviewResult(columns=_collect_columns(rows), rows=rows, truncated=len(items) > limit)


def _validate_xlsx_bytes(raw: bytes, *, limits: XlsxLimits = HUB_XLSX_LIMITS) -> None:
    validate_xlsx_bytes(raw, limits=limits, label="预览 XLSX")


def _guarded_cell(value: Any, *, limits: XlsxLimits = HUB_XLSX_LIMITS) -> Any:
    limit = limits.max_cell_bytes
    if isinstance(value, str):
        return check_cell_bytes(value, max_bytes=limit, error_code=EXIT_SOURCE)
    if isinstance(value, bytes):
        if len(value) > limit:
            raise FtwError(f"xlsx 单元格内容超过上限（{limit} 字节）", code=EXIT_SOURCE)
        return check_cell_bytes(
            value.decode("utf-8", errors="replace"),
            max_bytes=limit,
            error_code=EXIT_SOURCE,
        )
    return value


def _parse_xlsx_preview(
    raw: bytes, limit: int, *, limits: XlsxLimits = HUB_XLSX_LIMITS
) -> _PreviewResult:
    _validate_xlsx_bytes(raw, limits=limits)
    wb: Any = None
    try:
        wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
        ws = wb.active
        if ws is None:
            return _PreviewResult(columns=[], rows=[], truncated=False)
        iterator = ws.iter_rows(values_only=True)
        header_row = next(iterator, None)
        if header_row is None:
            return _PreviewResult(columns=[], rows=[], truncated=False)
        headers = [
            str(_guarded_cell(val, limits=limits)) if val is not None else f"col_{idx}"
            for idx, val in enumerate(header_row)
        ]
        rows: list[dict[str, Any]] = []
        truncated = False
        for vals in iterator:
            if len(rows) >= limit:
                truncated = True
                break
            rows.append(
                {
                    headers[i]: (_guarded_cell(vals[i], limits=limits) if i < len(vals) else None)
                    for i in range(len(headers))
                }
            )
        return _PreviewResult(columns=headers, rows=rows, truncated=truncated)
    except FtwError:
        raise
    except XLSX_PARSE_ERRORS as exc:
        raise FtwError(f"预览 XLSX 解析失败：{exc}", code=EXIT_SOURCE) from exc
    finally:
        if wb is not None:
            wb.close()


def _stream_preview_file(
    client: httpx.Client,
    url: str,
    rel_path: str,
    limit: int,
    deps: PreviewStreamDeps,
) -> tuple[str, _PreviewResult]:
    fmt = _detect_format(rel_path)
    req = model_pull.SafeRequest(
        client=client,
        url=url,
        headers=deps.headers,
        allowed_origins=deps.allowed_origins,
        secret_values=deps.secret_values,
    )
    with model_pull.open_safe_stream(req) as resp:
        if resp.status_code == HTTP_RATE_LIMIT:
            raise FtwError(
                "预览接口限流（HTTP 429），请稍后重试",
                code=EXIT_SOURCE,
                hint=deps.read_error_detail(resp, deps.secret_values)
                or "触发平台限流，未挂起重试",
            )
        if resp.status_code >= 400:
            raise FtwError(
                f"预览文件读取失败（HTTP {resp.status_code}）：{rel_path}",
                code=EXIT_SOURCE,
                hint=deps.read_error_detail(resp, deps.secret_values),
            )
        if fmt in ("jsonl", "jsonl.gz"):
            return fmt, _stream_jsonl_preview(
                resp, limit, deps, gzipped=(fmt == "jsonl.gz")
            )
        if fmt == "csv":
            return fmt, _parse_csv_preview(resp, limit, deps)
        raw = deps.read_bounded_bytes(resp, deps.max_preview_bytes, deps.secret_values, "预览文件")
    if fmt == "json":
        return fmt, _parse_json_preview(raw, limit)
    if fmt == "xlsx":
        return fmt, _parse_xlsx_preview(raw, limit, limits=deps.xlsx_limits)
    raise FtwError(f"暂不支持预览该格式：{rel_path}", code=EXIT_SOURCE)


def _build_preview_payload(
    meta: dict[str, Any],
    parsed: _PreviewResult,
    license_info: tuple[str, bool, list[str]],
) -> dict[str, Any]:
    license_label, denied, matched = license_info
    return {
        **meta,
        "columns": parsed.columns,
        "rows": parsed.rows,
        "row_count": len(parsed.rows),
        "truncated": parsed.truncated,
        "license": license_label,
        "license_denied": denied,
        "license_denied_matches": matched,
    }


def _select_split(
    splits: list[dict[str, Any]], config: str | None, split: str | None
) -> dict[str, Any] | None:
    candidates = [item for item in splits if isinstance(item, dict) and item.get("split")]
    if config is not None:
        candidates = [item for item in candidates if item.get("config") == config]
    if split is not None:
        candidates = [item for item in candidates if item.get("split") == split]
    if not candidates:
        return None
    train = [item for item in candidates if item.get("split") == "train"]
    return (train or candidates)[0]
