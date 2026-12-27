"""公开数据集 Hub 适配器协议、双源实现、占位槽与归一化许可证守卫（REQ-ECO-003）。

严格无环 DAG 叶子：仅依赖标准库、httpx、openpyxl 与 ftflow.core/*，
绝不导入 ftflow.agent.search 或 ftflow.agent.collect。
"""

from __future__ import annotations

import codecs
import csv
import io
import json
import logging
import posixpath
import re
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, Any, Protocol
from urllib.parse import quote, unquote, urlencode, urlsplit
from xml.etree import ElementTree as ET

import httpx
import openpyxl
from openpyxl.utils.exceptions import InvalidFileException

from ftflow.core import model_pull, models, paths, settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_SOURCE, FtwError

LOGGER = logging.getLogger(__name__)

HTTP_TRANSPORT: httpx.BaseTransport | None = None

DEFAULT_HF_ENDPOINT = model_pull.DEFAULT_HF_ENDPOINT
DEFAULT_HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
DEFAULT_MODELSCOPE_ENDPOINT = model_pull.DEFAULT_MODELSCOPE_ENDPOINT
DEFAULT_LIMIT = 20
MAX_SEARCH_LIMIT = 50
DEFAULT_PREVIEW_LIMIT = 20
MAX_PREVIEW_LIMIT = 20
DEFAULT_MAX_BYTES = 2 * 1024**3
DEFAULT_TIMEOUT_S = 30.0
CHUNK_BYTES = model_pull.CHUNK_BYTES
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_PREVIEW_BYTES = 4 * 1024 * 1024
MAX_ERROR_BYTES = 1024
MAX_ERROR_DETAIL = model_pull.MAX_ERROR_DETAIL
PARQUET_PAGE_LENGTH = 100
MAX_PARQUET_ROWS = 50_000
MAX_LABEL_CHARS = 80
HTTP_RATE_LIMIT = 429
XLSX_MAX_MEMBERS = 256
XLSX_MAX_UNCOMPRESSED_BYTES = 16 * 1024 * 1024
XLSX_MAX_MEMBER_BYTES = 16 * 1024 * 1024
XLSX_RATIO_FLOOR_BYTES = 4096
XLSX_MAX_COMPRESSION_RATIO = 100
XLSX_XML_OVERLAP_BYTES = 64
XLSX_XML_PREFIX_BYTES = 256
XLSX_FILE_TYPE_MASK = 0o170000
XLSX_SYMLINK_MODE = 0o120000
XLSX_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
XLSX_WIDE_ENCODING_RE = re.compile(
    rb"encoding\s*=\s*['\"]\s*(?:utf-?(?:16|32)|ucs-?[24])", re.IGNORECASE
)
XLSX_XML_EXTENSIONS = frozenset({".xml", ".rels"})
XLSX_EXTERNAL_REL_TYPES = frozenset({"hyperlink", "externallinkpath"})
XLSX_EXTERNAL_SCHEMES: tuple[str, ...] = ("http://", "https://", "mailto:")
ASCII_CTRL_LIMIT = 0x20
ASCII_DEL = 0x7F
XLSX_IMAGE_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico", ".tif", ".tiff",
})
XLSX_CONTENT_TYPES_KEY = "[content_types].xml"
XLSX_WIDE_BOMS: tuple[bytes, ...] = (
    b"\xff\xfe\x00\x00",
    b"\x00\x00\xfe\xff",
    b"\xff\xfe",
    b"\xfe\xff",
)
XLSX_EBCDIC_XML_PREFIX = b"\x4c\x6f\xa7\x94"
XLSX_SUSPICIOUS_BINARY_PREFIXES: tuple[bytes, ...] = (
    *XLSX_WIDE_BOMS,
    XLSX_EBCDIC_XML_PREFIX,
    b"\x00\x00\x00<",
    b"<\x00\x00\x00",
    b"\x00<",
    b"<\x00",
)
XLSX_ASCII_XML_PREFIXES: tuple[bytes, ...] = (b"<?xml", b"<!doctype", b"<!entity")
XLSX_DTD_TOKENS: tuple[bytes, ...] = (
    b"<!doctype",
    b"<!entity",
    b"<\x00!\x00d\x00o\x00c\x00t\x00y\x00p\x00e",
    b"\x00<\x00!\x00d\x00o\x00c\x00t\x00y\x00p\x00e",
    b"<\x00!\x00e\x00n\x00t\x00i\x00t\x00y",
    b"\x00<\x00!\x00e\x00n\x00t\x00i\x00t\x00y",
    b"<\x00\x00\x00!\x00\x00\x00d\x00\x00\x00o\x00\x00\x00c\x00\x00\x00t\x00\x00\x00y\x00\x00\x00p\x00\x00\x00e",
    b"\x00\x00\x00<\x00\x00\x00!\x00\x00\x00d\x00\x00\x00o\x00\x00\x00c\x00\x00\x00t\x00\x00\x00y\x00\x00\x00p\x00\x00\x00e",
    b"<\x00\x00\x00!\x00\x00\x00e\x00\x00\x00n\x00\x00\x00t\x00\x00\x00i\x00\x00\x00t\x00\x00\x00y",
    b"\x00\x00\x00<\x00\x00\x00!\x00\x00\x00e\x00\x00\x00n\x00\x00\x00t\x00\x00\x00i\x00\x00\x00t\x00\x00\x00y",
)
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

# 许可证权威集合（由 agent/search.py 重导出，由 agent/collect.py 直接导入）。
LICENSE_UNKNOWN = "unknown"
LICENSE_ALLOW = frozenset({
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0",
    "cc-by-sa-4.0", "cdla-permissive-1.0", "cc0-1.0", "wtfpl", "opl-1.0",
})
LICENSE_DENY = frozenset({
    "cc-by-nc",
    "cc-by-nc-1.0", "cc-by-nc-2.0", "cc-by-nc-3.0", "cc-by-nc-4.0",
    "cc-by-nc-sa-1.0", "cc-by-nc-sa-2.0", "cc-by-nc-sa-3.0", "cc-by-nc-sa-4.0",
    "cc-by-nc-nd-1.0", "cc-by-nc-nd-2.0", "cc-by-nc-nd-3.0", "cc-by-nc-nd-4.0",
    "research-only", "non-commercial",
    "gpl-3.0", "agpl-3.0", "lgpl-3.0", "proprietary",
})

_COMPOSITE_SPLIT_RE = re.compile(r"[,;/+|]|\s+(?:and|or)\s+", re.IGNORECASE)
_GPL3_RE = re.compile(r"^(?:gnu-)?(a|l)?gpl-?v?3(?:\.0)?(?:-(?:only|or-later)|\+)?$")
_CC_BY_NC_SHORT_RE = re.compile(r"^(cc-by-nc-(?:(?:sa|nd)-)?[1-4])$")
_LICENSE_ALIASES: dict[str, str] = {
    "noncommercial": "non-commercial",
    "researchonly": "research-only",
}
_SAFE_SLUG_RE = re.compile(r"[^a-z0-9_]+")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_JSON_CONTAINER_KEYS: tuple[str, ...] = ("rows", "data", "items", "records")


@dataclass(frozen=True)
class HubSearchOptions:
    """数据集检索选项。"""

    limit: int = DEFAULT_LIMIT
    root: Path | None = None


@dataclass(frozen=True)
class HubPreviewOptions:
    """数据集前 20 行预览选项。"""

    limit: int = DEFAULT_PREVIEW_LIMIT
    config: str | None = None
    split: str | None = None
    root: Path | None = None
    revision: str | None = None


@dataclass(frozen=True)
class HubDownloadOptions:
    """数据集下载选项。"""

    max_bytes: int = DEFAULT_MAX_BYTES
    root: Path | None = None
    config: str | None = None
    split: str | None = None
    revision: str | None = None


class DatasetHubAdapter(Protocol):
    """公开数据集平台适配器统一契约。"""

    @property
    def id(self) -> str: ...

    @property
    def display_name(self) -> str: ...

    @property
    def available(self) -> bool: ...

    @property
    def requires_token(self) -> bool: ...

    @property
    def note(self) -> str: ...

    def search(self, query: str, options: HubSearchOptions) -> list[dict[str, Any]]: ...

    def preview(self, dataset_id: str, options: HubPreviewOptions) -> dict[str, Any]: ...

    def download(
        self, dataset_id: str, dest_dir: Path, options: HubDownloadOptions
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class _HubContext:
    source: str
    endpoint: str
    token: str = field(repr=False)
    allowed_origins: frozenset[tuple[str, str, int]]
    secret_values: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True)
class _PreviewResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    truncated: bool


@dataclass(frozen=True)
class _DownloadSpec:
    rel_path: str
    url: str
    size: int | None = None


@dataclass(frozen=True)
class _ParquetTarget:
    dataset_id: str
    revision: str
    config: str
    split: str
    license_raw: Any


@dataclass(frozen=True)
class _HfRepoMeta:
    dataset_id: str
    revision: str
    license_raw: Any


# --- 归一化许可证守卫（字符串 / list / tuple / 复合 SPDX） ----------------------


def _normalize_token(part: str) -> str:
    token = part.strip().lower()
    if token.startswith("license:"):
        token = token[len("license:"):].strip()
    token = re.sub(r"[\s_]+", "-", token)
    token = re.sub(r"-{2,}", "-", token).strip("-")
    if not token:
        return ""
    if token in _LICENSE_ALIASES:
        return _LICENSE_ALIASES[token]
    gpl_match = _GPL3_RE.fullmatch(token)
    if gpl_match is not None:
        return f"{gpl_match.group(1) or ''}gpl-3.0"
    cc_match = _CC_BY_NC_SHORT_RE.fullmatch(token)
    if cc_match is not None:
        return f"{cc_match.group(1)}.0"
    return token


def _collect_license_tokens(raw: Any, out: list[str]) -> None:
    if raw is None or isinstance(raw, bool):
        return
    if isinstance(raw, (list, tuple, set)):
        for item in raw:
            _collect_license_tokens(item, out)
        return
    if not isinstance(raw, str):
        return
    cleaned = raw.replace("(", " ").replace(")", " ")
    for part in _COMPOSITE_SPLIT_RE.split(cleaned):
        norm = _normalize_token(part)
        if norm and norm not in out:
            out.append(norm)


def normalize_license(raw: Any) -> list[str]:
    """将字符串/列表/复合 SPDX 表达式归一化为去重小写令牌列表。"""
    tokens: list[str] = []
    _collect_license_tokens(raw, tokens)
    return tokens


def is_denied_license(raw: Any) -> tuple[bool, list[str]]:
    """检查许可证是否命中 LICENSE_DENY（任一分量命中即 fail-closed 拦截）。"""
    matched = [token for token in normalize_license(raw) if token in LICENSE_DENY]
    return bool(matched), matched


def format_license(raw: Any) -> str:
    """将字符串或 list/tuple 许可证格式化为 YAML 往返安全的字符串。"""
    if isinstance(raw, (list, tuple)):
        parts = [str(item).strip() for item in raw if str(item).strip()]
        return ", ".join(parts) if parts else LICENSE_UNKNOWN
    if raw is None or isinstance(raw, bool):
        return LICENSE_UNKNOWN
    text = str(raw).strip()
    return text if text else LICENSE_UNKNOWN


# --- 安全 HTTP、上下文与路径辅助（复用 core/model_pull.py 原语） ----------------


def _scrub(text: str, secret_values: tuple[str, ...]) -> str:
    return settings.scrub_secrets(text, secret_values)[:MAX_ERROR_DETAIL]


def _sanitize_collect_id(raw: str, prefix: str) -> str:
    slug = _SAFE_SLUG_RE.sub("_", raw.lower()).strip("_")
    if not slug or not slug[0].isalpha():
        slug = f"{prefix}{slug}"
    return slug[:40]


def _safe_split_filename(config: str, split: str) -> str:
    cfg = _SAFE_FILENAME_RE.sub("_", config).strip("._-") or "default"
    spl = _SAFE_FILENAME_RE.sub("_", split).strip("._-") or "train"
    return f"{cfg}_{spl}.jsonl"[:120]


def _valid_nonneg_int(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return None


def _require_revision(raw: Any) -> str:
    if not isinstance(raw, str):
        raise FtwError(f"非法 revision：{str(raw)[:MAX_LABEL_CHARS]}", code=EXIT_CONFIG)
    return models.validate_revision(raw)


def _validate_inputs(dataset_id: str, revision: str | None = None) -> str:
    models.validate_strict_hub_id(dataset_id)
    if revision is not None:
        models.validate_revision(revision)
    return dataset_id


def _explicit_mirror_origins(root: Path | None) -> frozenset[tuple[str, str, int]]:
    """仅读取 settings.json 显式镜像作为 SSRF 豁免（绝不含 env-only 镜像）。"""
    if root is None:
        return frozenset()
    try:
        ws_settings = settings.load_settings(root)
    except (FtwError, OSError):
        return frozenset()
    origins: set[tuple[str, str, int]] = set()
    for raw, label in (
        (ws_settings.hub.hf_mirror, "hf_mirror"),
        (ws_settings.hub.modelscope_domain, "modelscope_domain"),
    ):
        normalized = model_pull.normalize_mirror_url(raw, label)
        if normalized:
            origins.add(model_pull.normalize_origin(normalized))
    return frozenset(origins)


def _resolve_context(source: str, root: Path | None) -> _HubContext:
    allowed_origins = _explicit_mirror_origins(root)
    env, raw_secrets = settings.merged_hub_env(root)
    if source == "hf":
        endpoint = (
            model_pull.normalize_mirror_url(env.get(settings.HF_ENDPOINT_ENV, ""), "HF_ENDPOINT")
            or DEFAULT_HF_ENDPOINT
        )
        token = env.get(settings.HF_TOKEN_ENV, "").strip()
    else:
        endpoint = (
            model_pull.normalize_mirror_url(
                env.get(settings.MODELSCOPE_ENDPOINT_ENV, ""), "MODELSCOPE_ENDPOINT"
            )
            or DEFAULT_MODELSCOPE_ENDPOINT
        )
        token = env.get(settings.MODELSCOPE_TOKEN_ENV, "").strip()
    secrets = tuple(value for value in (*raw_secrets, token) if value)
    return _HubContext(
        source=source,
        endpoint=endpoint,
        token=token,
        allowed_origins=allowed_origins,
        secret_values=secrets,
    )


def _make_client(endpoint: str) -> httpx.Client:
    origin = model_pull.normalize_origin(endpoint)
    host = origin[1].split("%", 1)[0]
    kwargs: dict[str, Any] = {
        "timeout": DEFAULT_TIMEOUT_S,
        "follow_redirects": False,
        "trust_env": host not in model_pull.LOOPBACK_HOSTS,
    }
    if HTTP_TRANSPORT is not None:
        kwargs["transport"] = HTTP_TRANSPORT
    return httpx.Client(**kwargs)


def _auth_headers(ctx: _HubContext, *, send_auth: bool) -> dict[str, str]:
    if send_auth and ctx.token:
        return {"Authorization": f"Bearer {ctx.token}"}
    return {}


def _read_bounded_bytes(
    resp: httpx.Response, max_bytes: int, secret_values: tuple[str, ...], label: str
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        for chunk in resp.iter_bytes(chunk_size=CHUNK_BYTES):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise FtwError(f"{label}超过大小上限（{max_bytes} 字节）", code=EXIT_SOURCE)
            chunks.append(chunk)
    except httpx.HTTPError as exc:
        raise FtwError(
            f"读取{label}中断",
            code=EXIT_SOURCE,
            hint=_scrub(str(exc), secret_values),
        ) from exc
    return b"".join(chunks)


def _read_error_detail(resp: httpx.Response, secret_values: tuple[str, ...]) -> str:
    chunks: list[bytes] = []
    total = 0
    try:
        for chunk in resp.iter_bytes(chunk_size=MAX_ERROR_BYTES):
            if not chunk:
                continue
            remaining = MAX_ERROR_BYTES - total
            chunks.append(chunk[:remaining])
            total += min(len(chunk), remaining)
            if total >= MAX_ERROR_BYTES:
                break
    except httpx.HTTPError as exc:
        return _scrub(str(exc), secret_values)
    return _scrub(b"".join(chunks).decode("utf-8", errors="replace"), secret_values)


def _fetch_json_status(
    client: httpx.Client,
    ctx: _HubContext,
    url: str,
    *,
    send_auth: bool = True,
) -> tuple[int, Any, str]:
    req = model_pull.SafeRequest(
        client=client,
        url=url,
        headers=_auth_headers(ctx, send_auth=send_auth),
        allowed_origins=ctx.allowed_origins,
        secret_values=ctx.secret_values,
    )
    with model_pull.open_safe_stream(req) as resp:
        if resp.status_code >= 400:
            return resp.status_code, None, _read_error_detail(resp, ctx.secret_values)
        raw = _read_bounded_bytes(resp, MAX_JSON_BYTES, ctx.secret_values, "JSON 响应")
    try:
        return resp.status_code, json.loads(raw.decode("utf-8", errors="replace")), ""
    except ValueError as exc:
        raise FtwError("远端响应不是合法 JSON", code=EXIT_SOURCE) from exc


def _require_json(
    client: httpx.Client,
    ctx: _HubContext,
    url: str,
    *,
    send_auth: bool = True,
) -> Any:
    status, payload, detail = _fetch_json_status(client, ctx, url, send_auth=send_auth)
    if status == HTTP_RATE_LIMIT:
        raise FtwError(
            "上游接口限流（HTTP 429），请稍后重试",
            code=EXIT_SOURCE,
            hint=detail or "触发平台限流，未挂起重试",
        )
    if status >= 400:
        raise FtwError(
            f"远端请求失败（HTTP {status}）",
            code=EXIT_SOURCE,
            hint=detail or None,
        )
    return payload


def _prepare_dest_dir(dest_dir: Path, max_bytes: int) -> None:
    if max_bytes < 1:
        raise FtwError("max_bytes 必须大于 0", code=EXIT_CONFIG)
    if dest_dir.is_symlink():
        raise FtwError(f"拒绝符号链接目标目录：{dest_dir}", code=EXIT_CONFIG)
    dest_dir.mkdir(parents=True, exist_ok=True)


def _safe_dest_path(dest_dir: Path, rel_path: str) -> Path:
    rel = model_pull.validate_rel_file_path(rel_path)
    target = dest_dir / rel
    paths.assert_no_symlink_chain(target, dest_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    paths.assert_no_symlink_chain(target, dest_dir)
    return target


def _cleanup_files(created: list[Path], dest_dir: Path) -> None:
    for path in reversed(created):
        path.unlink(missing_ok=True)
        parent = path.parent
        while parent != dest_dir and parent.exists():
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent


@dataclass(frozen=True)
class _StreamBudget:
    running_total: int
    max_bytes: int


def _stream_download_files(
    client: httpx.Client,
    ctx: _HubContext,
    dest_dir: Path,
    specs: list[_DownloadSpec],
    max_bytes: int,
) -> int:
    known_total = sum(spec.size for spec in specs if spec.size is not None)
    if known_total > max_bytes:
        raise FtwError(f"数据集总大小超过上限（{max_bytes} 字节）", code=EXIT_SOURCE)
    written_total = 0
    created: list[Path] = []
    try:
        for spec in specs:
            target = _safe_dest_path(dest_dir, spec.rel_path)
            created.append(target)
            budget = _StreamBudget(running_total=written_total, max_bytes=max_bytes)
            written_total = _write_one_stream(client, ctx, spec, target, budget)
    except BaseException:
        _cleanup_files(created, dest_dir)
        raise
    return written_total


def _write_one_stream(
    client: httpx.Client,
    ctx: _HubContext,
    spec: _DownloadSpec,
    target: Path,
    budget: _StreamBudget,
) -> int:
    req = model_pull.SafeRequest(
        client=client,
        url=spec.url,
        headers=_auth_headers(ctx, send_auth=True),
        allowed_origins=ctx.allowed_origins,
        secret_values=ctx.secret_values,
    )
    written = budget.running_total
    with model_pull.open_safe_stream(req) as resp:
        if resp.status_code == HTTP_RATE_LIMIT:
            raise FtwError(
                f"下载限流（HTTP 429），请稍后重试：{spec.rel_path}",
                code=EXIT_SOURCE,
                hint=_read_error_detail(resp, ctx.secret_values),
            )
        if resp.status_code >= 400:
            raise FtwError(
                f"下载文件失败（HTTP {resp.status_code}）：{spec.rel_path}",
                code=EXIT_SOURCE,
                hint=_read_error_detail(resp, ctx.secret_values),
            )
        try:
            with target.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=CHUNK_BYTES):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > budget.max_bytes:
                        raise FtwError(
                            f"下载内容超过大小上限（{budget.max_bytes} 字节）：{spec.rel_path}",
                            code=EXIT_SOURCE,
                        )
                    handle.write(chunk)
        except httpx.HTTPError as exc:
            raise FtwError(
                f"下载文件中断：{spec.rel_path}",
                code=EXIT_SOURCE,
                hint=_scrub(str(exc), ctx.secret_values),
            ) from exc
    return written


# --- 格式探测与有界流式预览解析 ------------------------------------------------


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


def _sort_by_format(files: list[str]) -> list[str]:
    rank = {"jsonl": 0, "jsonl.gz": 1, "json": 2, "csv": 3, "xlsx": 4}
    return sorted(files, key=lambda rel: (rank.get(_detect_format(rel), 9), rel))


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


def _parse_jsonl_line(text: str) -> dict[str, Any]:
    try:
        return _row_to_dict(json.loads(text))
    except ValueError as exc:
        raise FtwError("预览数据含非法 JSONL 行", code=EXIT_SOURCE) from exc


@dataclass
class _GzipStreamState:
    decomp: Any = field(default_factory=lambda: zlib.decompressobj(16 + zlib.MAX_WBITS))
    raw_total: int = 0


def _decompress_gzip_chunk(chunk: bytes, state: _GzipStreamState) -> bytes:
    out: list[bytes] = []
    pending = chunk
    while pending:
        budget = MAX_PREVIEW_BYTES - state.raw_total + 1
        data = state.decomp.decompress(pending, budget)
        state.raw_total += len(data)
        if state.raw_total > MAX_PREVIEW_BYTES or state.decomp.unconsumed_tail:
            raise FtwError(f"预览数据超过大小上限（{MAX_PREVIEW_BYTES} 字节）", code=EXIT_SOURCE)
        if data:
            out.append(data)
        if not state.decomp.eof:
            break
        pending = state.decomp.unused_data
        state.decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    return b"".join(out)


def _stream_jsonl_preview(
    resp: httpx.Response, limit: int, secret_values: tuple[str, ...], *, gzipped: bool
) -> _PreviewResult:
    rows: list[dict[str, Any]] = []
    buf = b""
    compressed_total = 0
    truncated = False
    gz = _GzipStreamState() if gzipped else None
    try:
        for chunk in resp.iter_bytes(chunk_size=CHUNK_BYTES):
            if not chunk:
                continue
            compressed_total += len(chunk)
            if compressed_total > MAX_PREVIEW_BYTES:
                raise FtwError(
                    f"预览响应超过大小上限（{MAX_PREVIEW_BYTES} 字节）", code=EXIT_SOURCE
                )
            data = _decompress_gzip_chunk(chunk, gz) if gz is not None else chunk
            buf, truncated = _consume_jsonl_buffer(buf + data, rows, limit)
            if truncated:
                break
        if not truncated and gz is not None:
            tail = gz.decomp.flush(max(1, MAX_PREVIEW_BYTES - gz.raw_total + 1))
            gz.raw_total += len(tail)
            if gz.raw_total > MAX_PREVIEW_BYTES:
                raise FtwError(
                    f"预览数据超过大小上限（{MAX_PREVIEW_BYTES} 字节）", code=EXIT_SOURCE
                )
            if tail:
                buf, truncated = _consume_jsonl_buffer(buf + tail, rows, limit)
    except (httpx.HTTPError, zlib.error) as exc:
        raise FtwError(
            "读取预览数据流失败", code=EXIT_SOURCE, hint=_scrub(str(exc), secret_values)
        ) from exc
    if not truncated and buf.strip():
        if len(rows) >= limit:
            truncated = True
        else:
            rows.append(_parse_jsonl_line(buf.decode("utf-8", errors="replace").strip()))
    return _PreviewResult(columns=_collect_columns(rows), rows=rows, truncated=truncated)


def _parse_csv_preview(
    resp: httpx.Response, limit: int, secret_values: tuple[str, ...]
) -> _PreviewResult:
    chunks: list[bytes] = []
    total = 0
    capped = False
    try:
        for chunk in resp.iter_bytes(chunk_size=CHUNK_BYTES):
            if not chunk:
                continue
            if total + len(chunk) > MAX_PREVIEW_BYTES:
                chunks.append(chunk[: MAX_PREVIEW_BYTES - total])
                capped = True
                break
            chunks.append(chunk)
            total += len(chunk)
    except httpx.HTTPError as exc:
        raise FtwError(
            "读取 CSV 预览中断", code=EXIT_SOURCE, hint=_scrub(str(exc), secret_values)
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
            "预览 CSV 解析失败", code=EXIT_SOURCE, hint=_scrub(str(exc), secret_values)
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


@dataclass
class _XmlScanState:
    prefix: bytearray
    byte_tail: bytes
    text_tail: str
    decoder: codecs.IncrementalDecoder
    header_checked: bool = False


@dataclass
class _BinaryScanState:
    prefix: bytearray
    byte_tail: bytes
    header_checked: bool = False


@dataclass
class _XlsxScanState:
    archive_size: int
    total_bytes: int = 0
    content_types: bytes | None = None
    rels_blobs: dict[str, bytes] = field(default_factory=dict)


def _reject_wide_xml_prefix(name: str, prefix: bytes) -> None:
    if prefix.startswith(XLSX_WIDE_BOMS) or prefix.startswith(XLSX_EBCDIC_XML_PREFIX):
        raise FtwError(f"不支持宽字节或 EBCDIC 编码的 xlsx XML 成员：{name}", code=EXIT_SOURCE)
    if b"\x00" in prefix or XLSX_WIDE_ENCODING_RE.search(prefix):
        raise FtwError(f"不支持含空字节或宽字节声明的 xlsx XML 成员：{name}", code=EXIT_SOURCE)


def _reject_binary_xml_prefix(name: str, prefix: bytes) -> None:
    stripped = prefix[3:] if prefix.startswith(b"\xef\xbb\xbf") else prefix
    stripped = stripped.lstrip(b" \t\r\n")
    if stripped and (
        stripped.startswith(XLSX_SUSPICIOUS_BINARY_PREFIXES)
        or stripped.lower().startswith(XLSX_ASCII_XML_PREFIXES)
    ):
        raise FtwError(f"xlsx 非 XML 成员含疑似 XML/宽字节前缀：{name}", code=EXIT_SOURCE)
    if XLSX_WIDE_ENCODING_RE.search(prefix):
        raise FtwError(f"xlsx 非 XML 成员含宽字节编码声明：{name}", code=EXIT_SOURCE)


def _check_dtd_bytes(name: str, chunk: bytes, byte_tail: bytes) -> bytes:
    combined = (byte_tail + chunk).lower()
    if any(token in combined for token in XLSX_DTD_TOKENS):
        raise FtwError(f"xlsx 包含不安全 XML 声明（DTD/实体）：{name}", code=EXIT_SOURCE)
    return combined[-XLSX_XML_OVERLAP_BYTES:]


def _scan_xml_bytes(name: str, chunk: bytes, state: _XmlScanState) -> None:
    if not state.header_checked:
        need = XLSX_XML_PREFIX_BYTES - len(state.prefix)
        if need > 0:
            state.prefix.extend(chunk[:need])
        _reject_wide_xml_prefix(name, bytes(state.prefix))
        if len(state.prefix) >= XLSX_XML_PREFIX_BYTES:
            state.header_checked = True
    state.byte_tail = _check_dtd_bytes(name, chunk, state.byte_tail)
    try:
        decoded = state.decoder.decode(chunk, final=False)
    except UnicodeDecodeError as exc:
        raise FtwError(f"xlsx XML 成员不是合法 UTF-8：{name}", code=EXIT_SOURCE) from exc
    combined_text = (state.text_tail + decoded).casefold()
    if "<!doctype" in combined_text or "<!entity" in combined_text:
        raise FtwError(f"xlsx 包含不安全 XML 声明（DTD/实体）：{name}", code=EXIT_SOURCE)
    state.text_tail = combined_text[-XLSX_XML_OVERLAP_BYTES:]


def _flush_xml_scan(name: str, state: _XmlScanState) -> None:
    if not state.header_checked:
        _reject_wide_xml_prefix(name, bytes(state.prefix))
    try:
        decoded = state.decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise FtwError(f"xlsx XML 成员 UTF-8 结尾截断：{name}", code=EXIT_SOURCE) from exc
    combined_text = (state.text_tail + decoded).casefold()
    if "<!doctype" in combined_text or "<!entity" in combined_text:
        raise FtwError(f"xlsx 包含不安全 XML 声明（DTD/实体）：{name}", code=EXIT_SOURCE)


def _scan_binary_bytes(name: str, chunk: bytes, state: _BinaryScanState) -> None:
    if not state.header_checked:
        need = XLSX_XML_PREFIX_BYTES - len(state.prefix)
        if need > 0:
            state.prefix.extend(chunk[:need])
        _reject_binary_xml_prefix(name, bytes(state.prefix))
        if len(state.prefix) >= XLSX_XML_PREFIX_BYTES:
            state.header_checked = True
    state.byte_tail = _check_dtd_bytes(name, chunk, state.byte_tail)


def _flush_binary_scan(name: str, state: _BinaryScanState) -> None:
    if not state.header_checked:
        _reject_binary_xml_prefix(name, bytes(state.prefix))


def _check_xlsx_member_info(info: zipfile.ZipInfo, seen: set[str]) -> str:
    name = info.filename
    raw_parts = name.split("/")
    parts = raw_parts[:-1] if name.endswith("/") else raw_parts
    if (
        "\x00" in name
        or "\\" in name
        or name.startswith("/")
        or XLSX_DRIVE_PREFIX_RE.match(name)
        or any(part in ("..", ".", "") for part in parts)
    ):
        raise FtwError(f"xlsx 包含非法成员路径：{name}", code=EXIT_SOURCE)
    norm_key = posixpath.normpath(name).casefold()
    if norm_key in seen:
        raise FtwError(f"xlsx 包含重复成员名：{name}", code=EXIT_SOURCE)
    seen.add(norm_key)
    if info.flag_bits & 0x1:
        raise FtwError("不支持加密的 xlsx 文件", code=EXIT_SOURCE)
    if ((info.external_attr >> 16) & XLSX_FILE_TYPE_MASK) == XLSX_SYMLINK_MODE:
        raise FtwError(f"xlsx 包含符号链接成员：{name}", code=EXIT_SOURCE)
    base = norm_key.rsplit("/", 1)[-1]
    norm_parts = norm_key.split("/")
    if (
        ("vbaproject" in base and base.endswith(".bin"))
        or norm_parts[:2] == ["xl", "macrosheets"]
        or base.endswith(".xlm")
    ):
        raise FtwError(f"不支持包含宏的 xlsx 文件：{name}", code=EXIT_SOURCE)
    if info.file_size < 0 or info.file_size > XLSX_MAX_MEMBER_BYTES:
        raise FtwError(f"xlsx 成员声明体积超过上限：{name}", code=EXIT_SOURCE)
    return norm_key


def _check_xlsx_limits(
    name: str, member_bytes: int, total_bytes: int, ratio_denom: int
) -> None:
    if member_bytes > XLSX_MAX_MEMBER_BYTES or total_bytes > XLSX_MAX_UNCOMPRESSED_BYTES:
        raise FtwError(f"xlsx 解压体积超过上限：{name}", code=EXIT_SOURCE)
    if (
        member_bytes > XLSX_RATIO_FLOOR_BYTES
        and member_bytes > ratio_denom * XLSX_MAX_COMPRESSION_RATIO
    ):
        raise FtwError(f"xlsx 成员压缩比异常（疑似炸弹）：{name}", code=EXIT_SOURCE)


def _store_metadata_blob(norm_key: str, name: str, data: bytes, state: _XlsxScanState) -> None:
    if norm_key == XLSX_CONTENT_TYPES_KEY:
        state.content_types = data
    else:
        state.rels_blobs[name] = data


def _validate_content_types_xml(data: bytes) -> None:
    try:
        ct_root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise FtwError(f"xlsx [Content_Types].xml 解析失败：{exc}", code=EXIT_SOURCE) from exc
    for elem in ct_root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].casefold()
        content_type = (elem.attrib.get("ContentType") or "").casefold()
        if "xml" not in content_type:
            continue
        if tag == "override":
            part = (elem.attrib.get("PartName") or "").strip()
            part_clean = unquote(part.split("#", 1)[0].split("?", 1)[0]).strip().casefold()
            if (
                "#" in part_clean
                or "?" in part_clean
                or posixpath.splitext(part.casefold())[1] not in XLSX_XML_EXTENSIONS
                or posixpath.splitext(part_clean)[1] not in XLSX_XML_EXTENSIONS
            ):
                raise FtwError(
                    f"xlsx 不允许非 .xml/.rels 部件声明 XML 类型：{part}", code=EXIT_SOURCE
                )
        elif tag == "default":
            ext_raw = (elem.attrib.get("Extension") or "").strip().lstrip(".").casefold()
            ext = f".{ext_raw}" if ext_raw else ""
            if ext not in XLSX_XML_EXTENSIONS:
                raise FtwError(
                    f"xlsx 不允许非 .xml/.rels 扩展名声明 XML 类型：{ext_raw!r}", code=EXIT_SOURCE
                )


def _rels_base_dir(rels_path: str) -> str:
    rels_dir, _ = posixpath.split(rels_path)
    if rels_dir.casefold() == "_rels":
        return ""
    if rels_dir.casefold().endswith("/_rels"):
        return rels_dir[: -len("/_rels")]
    return rels_dir


def _resolve_rels_target(rels_path: str, raw_target: str) -> str:
    cleaned = unquote(raw_target.split("#", 1)[0].split("?", 1)[0]).strip()
    parts_url = urlsplit(cleaned)
    if (
        not cleaned
        or "\x00" in cleaned
        or "\\" in cleaned
        or "#" in cleaned
        or "?" in cleaned
        or parts_url.scheme
        or parts_url.netloc
        or cleaned.startswith("//")
    ):
        raise FtwError(f"xlsx 关系文件 {rels_path} 含非法目标：{raw_target!r}", code=EXIT_SOURCE)
    is_abs = cleaned.startswith("/")
    rel_part = cleaned[1:] if is_abs else cleaned
    if XLSX_DRIVE_PREFIX_RE.match(rel_part):
        raise FtwError(f"xlsx 关系文件 {rels_path} 含非法目标：{raw_target!r}", code=EXIT_SOURCE)
    resolved = [] if is_abs else [p for p in _rels_base_dir(rels_path).split("/") if p]
    for seg in rel_part.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if not resolved:
                raise FtwError(
                    f"xlsx 关系文件 {rels_path} 目标越界：{raw_target!r}", code=EXIT_SOURCE
                )
            resolved.pop()
            continue
        resolved.append(seg)
    if not resolved or cleaned.endswith("/"):
        raise FtwError(f"xlsx 关系文件 {rels_path} 含非法目标：{raw_target!r}", code=EXIT_SOURCE)
    return "/".join(resolved)


def _validate_rels_xml(rels_path: str, data: bytes) -> None:
    try:
        rels_root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise FtwError(f"xlsx 关系文件解析失败：{rels_path}（{exc}）", code=EXIT_SOURCE) from exc
    for elem in rels_root.iter():
        if elem.tag.rsplit("}", 1)[-1].casefold() != "relationship":
            continue
        raw_mode = elem.attrib.get("TargetMode")
        mode = raw_mode.casefold() if raw_mode is not None else "internal"
        if mode not in ("internal", "external"):
            raise FtwError(
                f"xlsx 关系文件 {rels_path} 含非法 TargetMode：{raw_mode!r}", code=EXIT_SOURCE
            )
        rel_type = (elem.attrib.get("Type") or "").strip().rstrip("/").rsplit("/", 1)[-1].casefold()
        raw_target = (elem.attrib.get("Target") or "").strip()
        if mode == "external":
            has_unsafe_char = any(
                ord(ch) < ASCII_CTRL_LIMIT or ord(ch) == ASCII_DEL or ch.isspace()
                for ch in raw_target
            )
            if (
                has_unsafe_char
                or rel_type not in XLSX_EXTERNAL_REL_TYPES
                or not raw_target.lower().startswith(XLSX_EXTERNAL_SCHEMES)
            ):
                raise FtwError(
                    f"xlsx 关系文件 {rels_path} 含非法外部关系：{rel_type!r} -> {raw_target!r}",
                    code=EXIT_SOURCE,
                )
            continue
        resolved = _resolve_rels_target(rels_path, raw_target).casefold()
        is_xml_target = posixpath.splitext(resolved)[1] in XLSX_XML_EXTENSIONS
        is_media_image = (
            rel_type == "image"
            and resolved.startswith("xl/media/")
            and PurePosixPath(resolved).suffix.lower() in XLSX_IMAGE_EXTENSIONS
        )
        if not is_xml_target and not is_media_image:
            raise FtwError(
                f"xlsx 关系文件 {rels_path} 指向非预期目标：{raw_target!r}", code=EXIT_SOURCE
            )


def _stream_validate_xlsx_member(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, state: _XlsxScanState
) -> None:
    name = info.filename
    norm_key = posixpath.normpath(name).casefold()
    ext = posixpath.splitext(norm_key)[1]
    is_dir = info.is_dir()
    is_xml = ext in XLSX_XML_EXTENSIONS
    capture = not is_dir and (norm_key == XLSX_CONTENT_TYPES_KEY or ext == ".rels")
    xml_state = (
        _XmlScanState(bytearray(), b"", "", codecs.getincrementaldecoder("utf-8")())
        if (not is_dir and is_xml)
        else None
    )
    bin_state = _BinaryScanState(bytearray(), b"") if (not is_dir and not is_xml) else None
    captured: bytearray | None = bytearray() if capture else None
    ratio_denom = max(min(info.compress_size, state.archive_size), 1)
    member_bytes = 0
    with zf.open(info, "r") as member:
        while chunk := member.read(CHUNK_BYTES):
            member_bytes += len(chunk)
            state.total_bytes += len(chunk)
            _check_xlsx_limits(name, member_bytes, state.total_bytes, ratio_denom)
            if xml_state is not None:
                _scan_xml_bytes(name, chunk, xml_state)
            elif bin_state is not None:
                _scan_binary_bytes(name, chunk, bin_state)
            if captured is not None:
                captured.extend(chunk)
    if xml_state is not None:
        _flush_xml_scan(name, xml_state)
    elif bin_state is not None:
        _flush_binary_scan(name, bin_state)
    if captured is not None:
        _store_metadata_blob(norm_key, name, bytes(captured), state)


def _validate_xlsx_bytes(raw: bytes) -> None:
    if not zipfile.is_zipfile(io.BytesIO(raw)):
        raise FtwError("预览 XLSX 不是合法的 ZIP 文件", code=EXIT_SOURCE)
    state = _XlsxScanState(archive_size=max(len(raw), 1))
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            infos = zf.infolist()
            if len(infos) > XLSX_MAX_MEMBERS:
                raise FtwError(f"xlsx 成员数超过上限（{XLSX_MAX_MEMBERS}）", code=EXIT_SOURCE)
            seen: set[str] = set()
            declared_total = 0
            for info in infos:
                _check_xlsx_member_info(info, seen)
                declared_total += max(info.file_size, 0)
                if declared_total > XLSX_MAX_UNCOMPRESSED_BYTES:
                    raise FtwError("xlsx 成员声明总体积超过上限", code=EXIT_SOURCE)
            for info in infos:
                _stream_validate_xlsx_member(zf, info, state)
        if state.content_types is None:
            raise FtwError("xlsx 缺少必需的 [Content_Types].xml", code=EXIT_SOURCE)
        _validate_content_types_xml(state.content_types)
        for rels_path, rels_data in state.rels_blobs.items():
            _validate_rels_xml(rels_path, rels_data)
    except FtwError:
        raise
    except XLSX_PARSE_ERRORS as exc:
        raise FtwError(f"预览 XLSX 容器损坏或不受支持：{exc}", code=EXIT_SOURCE) from exc


def _parse_xlsx_preview(raw: bytes, limit: int) -> _PreviewResult:
    _validate_xlsx_bytes(raw)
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
            str(val) if val is not None else f"col_{idx}" for idx, val in enumerate(header_row)
        ]
        rows: list[dict[str, Any]] = []
        truncated = False
        for vals in iterator:
            if len(rows) >= limit:
                truncated = True
                break
            rows.append(
                {headers[i]: (vals[i] if i < len(vals) else None) for i in range(len(headers))}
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
    ctx: _HubContext,
    url: str,
    rel_path: str,
    limit: int,
) -> tuple[str, _PreviewResult]:
    fmt = _detect_format(rel_path)
    req = model_pull.SafeRequest(
        client=client,
        url=url,
        headers=_auth_headers(ctx, send_auth=True),
        allowed_origins=ctx.allowed_origins,
        secret_values=ctx.secret_values,
    )
    with model_pull.open_safe_stream(req) as resp:
        if resp.status_code == HTTP_RATE_LIMIT:
            raise FtwError(
                "预览接口限流（HTTP 429），请稍后重试",
                code=EXIT_SOURCE,
                hint=_read_error_detail(resp, ctx.secret_values) or "触发平台限流，未挂起重试",
            )
        if resp.status_code >= 400:
            raise FtwError(
                f"预览文件读取失败（HTTP {resp.status_code}）：{rel_path}",
                code=EXIT_SOURCE,
                hint=_read_error_detail(resp, ctx.secret_values),
            )
        if fmt in ("jsonl", "jsonl.gz"):
            return fmt, _stream_jsonl_preview(
                resp, limit, ctx.secret_values, gzipped=(fmt == "jsonl.gz")
            )
        if fmt == "csv":
            return fmt, _parse_csv_preview(resp, limit, ctx.secret_values)
        raw = _read_bounded_bytes(resp, MAX_PREVIEW_BYTES, ctx.secret_values, "预览文件")
    if fmt == "json":
        return fmt, _parse_json_preview(raw, limit)
    if fmt == "xlsx":
        return fmt, _parse_xlsx_preview(raw, limit)
    raise FtwError(f"暂不支持预览该格式：{rel_path}", code=EXIT_SOURCE)


def _build_preview_payload(
    meta: dict[str, Any], parsed: _PreviewResult, raw_license: Any
) -> dict[str, Any]:
    denied, matched = is_denied_license(raw_license)
    return {
        **meta,
        "columns": parsed.columns,
        "rows": parsed.rows,
        "row_count": len(parsed.rows),
        "truncated": parsed.truncated,
        "license": format_license(raw_license),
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


# --- ModelScope 适配器 ----------------------------------------------------------


def _ms_extract_datasets(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise FtwError("ModelScope 检索响应格式非法", code=EXIT_SOURCE)
    code = payload.get("Code")
    if code not in (None, 0, 200):
        raise FtwError(f"ModelScope 检索返回错误码：{code}", code=EXIT_SOURCE)
    data = payload.get("Data")
    if isinstance(data, dict):
        for key in ("Datasets", "List"):
            if isinstance(data.get(key), list):
                return [item for item in data[key] if isinstance(item, dict)]
        return []
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(payload.get("datasets"), list):
        return [item for item in payload["datasets"] if isinstance(item, dict)]
    return []


def _ms_dataset_id(item: dict[str, Any]) -> str:
    ns = str(item.get("Path") or "").strip()
    name = str(item.get("Name") or "").strip()
    if ns and name and "/" not in ns:
        return f"{ns}/{name}"
    for key in ("DatasetId", "Id", "id", "Path", "Name"):
        value = str(item.get(key) or "").strip()
        if value:
            return value
    return ""


def _ms_card(item: dict[str, Any], endpoint: str) -> dict[str, Any] | None:
    ds_id = _ms_dataset_id(item)
    try:
        models.validate_strict_hub_id(ds_id)
    except FtwError:
        return None
    raw_license = item.get("License") or item.get("license") or LICENSE_UNKNOWN
    updated = item.get("LastUpdatedTime") or item.get("GmtModified") or item.get("updated_at")
    slug = _sanitize_collect_id(ds_id.replace("/", "_"), "ds")
    return {
        "id": f"ms-{slug}",
        "name": ds_id,
        "source": "modelscope",
        "collect_type": "modelscope",
        "collect_id": slug,
        "dataset_id": ds_id,
        "license": raw_license,
        "est_bytes": _valid_nonneg_int(
            item.get("FileSize") if item.get("FileSize") is not None else item.get("Size")
        ),
        "rows": _valid_nonneg_int(
            item.get("RowCount") if item.get("RowCount") is not None else item.get("rows")
        ),
        "downloads": _valid_nonneg_int(
            item.get("Downloads") if item.get("Downloads") is not None else item.get("downloads")
        ),
        "updated_at": str(updated) if updated is not None else None,
        "evidence": f"{endpoint}/datasets/{model_pull.quote_hub_id(ds_id)}",
        "description": str(item.get("ChineseName") or item.get("Description") or ""),
    }


def _ms_fetch_manifest(
    client: httpx.Client, ctx: _HubContext, dataset_id: str, revision: str | None
) -> tuple[str, list[tuple[str, int | None]], Any]:
    quoted_id = model_pull.quote_hub_id(dataset_id)
    url = f"{ctx.endpoint}/api/v1/datasets/{quoted_id}/repo/files?Recursive=True"
    if revision is not None:
        url = f"{url}&Revision={quote(revision, safe='')}"
    payload = _require_json(client, ctx, url)
    if not isinstance(payload, dict):
        raise FtwError("ModelScope 文件清单格式非法", code=EXIT_SOURCE)
    code = payload.get("Code")
    if code not in (None, 0, 200):
        raise FtwError(f"ModelScope 文件清单返回错误码：{code}", code=EXIT_SOURCE)
    raw_inner = payload.get("Data")
    inner: dict[str, Any] = raw_inner if isinstance(raw_inner, dict) else payload
    if "LatestRevision" in inner and inner["LatestRevision"] is not None:
        raw_rev: Any = inner["LatestRevision"]
    elif "Revision" in inner and inner["Revision"] is not None:
        raw_rev = inner["Revision"]
    else:
        raw_rev = revision if revision is not None else "master"
    rev = _require_revision(raw_rev)
    raw_files = inner.get("Files")
    if not isinstance(raw_files, list):
        raise FtwError("ModelScope 文件清单缺少 Files", code=EXIT_SOURCE)
    files: list[tuple[str, int | None]] = []
    seen: set[str] = set()
    for item in raw_files:
        if not isinstance(item, dict) or item.get("Type") == "tree":
            continue
        rel = model_pull.validate_rel_file_path(item.get("Path") or item.get("Name") or "")
        rel_str = rel.as_posix()
        if rel_str in seen:
            raise FtwError(f"ModelScope 文件清单存在重复文件路径：{rel_str}", code=EXIT_SOURCE)
        seen.add(rel_str)
        files.append((rel_str, _valid_nonneg_int(item.get("Size"))))
    return rev, files, inner.get("License") or inner.get("license")


def _ms_optional_license(
    client: httpx.Client, ctx: _HubContext, dataset_id: str, existing: Any
) -> Any:
    if existing:
        return existing
    quoted_id = model_pull.quote_hub_id(dataset_id)
    status, payload, _ = _fetch_json_status(
        client, ctx, f"{ctx.endpoint}/api/v1/datasets/{quoted_id}"
    )
    if status >= 400 or not isinstance(payload, dict):
        return LICENSE_UNKNOWN
    raw_inner = payload.get("Data")
    inner: dict[str, Any] = raw_inner if isinstance(raw_inner, dict) else payload
    return inner.get("License") or inner.get("license") or LICENSE_UNKNOWN


def _ms_file_url(ctx: _HubContext, dataset_id: str, revision: str, rel_path: str) -> str:
    quoted_id = model_pull.quote_hub_id(dataset_id)
    return (
        f"{ctx.endpoint}/api/v1/datasets/{quoted_id}/repo"
        f"?Revision={quote(revision, safe='')}&FilePath={quote(rel_path, safe='')}"
    )


class ModelScopeDatasetAdapter:
    """ModelScope 公开数据集 REST 适配器。"""

    id = "modelscope"
    display_name = "ModelScope"
    available = True
    requires_token = False
    note = "支持 ModelScope 公开数据集 REST 检索、前 20 行流式预览与安全下载。"

    def search(self, query: str, options: HubSearchOptions) -> list[dict[str, Any]]:
        limit = max(1, min(options.limit, MAX_SEARCH_LIMIT))
        ctx = _resolve_context(self.id, options.root)
        params = urlencode({"PageNumber": 1, "PageSize": limit, "Name": query})
        url = f"{ctx.endpoint}/api/v1/datasets?{params}"
        with _make_client(ctx.endpoint) as client:
            payload = _require_json(client, ctx, url)
        cards: list[dict[str, Any]] = []
        for item in _ms_extract_datasets(payload):
            card = _ms_card(item, ctx.endpoint)
            if card is not None:
                cards.append(card)
            if len(cards) >= limit:
                break
        return cards

    def preview(self, dataset_id: str, options: HubPreviewOptions) -> dict[str, Any]:
        _validate_inputs(dataset_id, options.revision)
        limit = max(1, min(options.limit, MAX_PREVIEW_LIMIT))
        ctx = _resolve_context(self.id, options.root)
        with _make_client(ctx.endpoint) as client:
            rev, files, raw_lic = _ms_fetch_manifest(client, ctx, dataset_id, options.revision)
            chosen = _pick_raw_file([rel for rel, _ in files], options.split)
            if chosen is None:
                raise FtwError(
                    "未找到可预览的数据文件（支持 JSONL/JSONL.GZ/JSON/CSV/XLSX）",
                    code=EXIT_SOURCE,
                )
            license_val = _ms_optional_license(client, ctx, dataset_id, raw_lic)
            fmt, parsed = _stream_preview_file(
                client, ctx, _ms_file_url(ctx, dataset_id, rev, chosen), chosen, limit
            )
        meta = {
            "source": self.id,
            "dataset_id": dataset_id,
            "revision": rev,
            "config": options.config,
            "split": options.split,
            "file": chosen,
            "format": fmt,
            "source_url": f"{ctx.endpoint}/datasets/{model_pull.quote_hub_id(dataset_id)}",
        }
        return _build_preview_payload(meta, parsed, license_val)

    def download(
        self, dataset_id: str, dest_dir: Path, options: HubDownloadOptions
    ) -> dict[str, Any]:
        _validate_inputs(dataset_id, options.revision)
        _prepare_dest_dir(dest_dir, options.max_bytes)
        ctx = _resolve_context(self.id, options.root)
        with _make_client(ctx.endpoint) as client:
            rev, files, raw_lic = _ms_fetch_manifest(client, ctx, dataset_id, options.revision)
            selected = _filter_download_files(files, options.split)
            if not selected:
                raise FtwError(
                    "未找到可下载的数据文件（支持 JSONL/JSONL.GZ/JSON/CSV/XLSX）",
                    code=EXIT_SOURCE,
                )
            specs = [
                _DownloadSpec(rel_path=rel, url=_ms_file_url(ctx, dataset_id, rev, rel), size=size)
                for rel, size in selected
            ]
            total = _stream_download_files(client, ctx, dest_dir, specs, options.max_bytes)
            license_val = _ms_optional_license(client, ctx, dataset_id, raw_lic)
        primary = _sort_by_format([spec.rel_path for spec in specs])[0]
        return {
            "source": self.id,
            "dataset_id": dataset_id,
            "revision": rev,
            "files": [spec.rel_path for spec in specs],
            "primary_file": primary,
            "bytes": total,
            "format": _detect_format(primary),
            "mode": "raw",
            "truncated": False,
            "license": format_license(license_val),
        }


def _filter_download_files(
    files: list[tuple[str, int | None]], split: str | None
) -> list[tuple[str, int | None]]:
    supported = [(rel, size) for rel, size in files if _is_supported_raw(rel)]
    if not supported:
        return []
    if split:
        token = split.lower()
        matching = [(rel, size) for rel, size in supported if token in Path(rel).name.lower()]
        if matching:
            return matching
    return supported


# --- HuggingFace 适配器（datasets-server 优先 + 原始文件流 + Parquet 分页） ------


def _hf_extract_license(item: dict[str, Any]) -> Any:
    card_data = item.get("cardData")
    if isinstance(card_data, dict):
        lic = card_data.get("license")
        if lic not in (None, "", []):
            return lic
    tags = item.get("tags")
    if isinstance(tags, list):
        found = [
            tag[len("license:"):].strip()
            for tag in tags
            if isinstance(tag, str) and tag.lower().startswith("license:")
        ]
        found = [tag for tag in found if tag]
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            return found
    return LICENSE_UNKNOWN


def _hf_card(item: dict[str, Any], endpoint: str) -> dict[str, Any] | None:
    ds_id = str(item.get("id") or "").strip()
    try:
        models.validate_strict_hub_id(ds_id)
    except FtwError:
        return None
    card_data = item.get("cardData")
    desc = item.get("description") or (
        card_data.get("pretty_name") if isinstance(card_data, dict) else ""
    )
    updated = item.get("lastModified") or item.get("updated_at")
    slug = _sanitize_collect_id(ds_id.replace("/", "_"), "ds")
    return {
        "id": f"hf-{slug}",
        "name": ds_id,
        "source": "hf",
        "collect_type": "hf",
        "collect_id": slug,
        "dataset_id": ds_id,
        "license": _hf_extract_license(item),
        "est_bytes": _valid_nonneg_int(item.get("usedStorage")),
        "rows": _valid_nonneg_int(item.get("rows")),
        "downloads": _valid_nonneg_int(item.get("downloads")),
        "updated_at": str(updated) if updated is not None else None,
        "evidence": f"{endpoint}/datasets/{model_pull.quote_hub_id(ds_id)}",
        "description": str(desc or ""),
    }


def _hf_fetch_meta(
    client: httpx.Client, ctx: _HubContext, dataset_id: str, revision: str | None
) -> tuple[str, list[tuple[str, int | None]], Any]:
    quoted_id = model_pull.quote_hub_id(dataset_id)
    url = f"{ctx.endpoint}/api/datasets/{quoted_id}"
    if revision is not None:
        url = f"{url}/revision/{quote(revision, safe='')}"
    url = f"{url}?blobs=true"
    payload = _require_json(client, ctx, url)
    if not isinstance(payload, dict):
        raise FtwError("HuggingFace 元数据响应格式非法", code=EXIT_SOURCE)
    raw_rev = payload["sha"] if payload.get("sha") is not None else (revision or "main")
    rev = _require_revision(raw_rev)
    siblings = payload.get("siblings") or []
    if not isinstance(siblings, list):
        raise FtwError("HuggingFace 元数据缺少 siblings 列表", code=EXIT_SOURCE)
    files: list[tuple[str, int | None]] = []
    seen: set[str] = set()
    for item in siblings:
        if not isinstance(item, dict):
            continue
        rel = model_pull.validate_rel_file_path(item.get("rfilename") or "")
        rel_str = rel.as_posix()
        if rel_str in seen:
            raise FtwError(f"HuggingFace 文件清单存在重复文件路径：{rel_str}", code=EXIT_SOURCE)
        seen.add(rel_str)
        raw_lfs = item.get("lfs")
        lfs: dict[str, Any] = raw_lfs if isinstance(raw_lfs, dict) else {}
        size = _valid_nonneg_int(item.get("size"))
        if size is None:
            size = _valid_nonneg_int(lfs.get("size"))
        files.append((rel_str, size))
    return rev, files, _hf_extract_license(payload)


def _hf_optional_meta(
    client: httpx.Client, ctx: _HubContext, dataset_id: str
) -> tuple[str, Any]:
    quoted_id = model_pull.quote_hub_id(dataset_id)
    status, payload, _ = _fetch_json_status(
        client, ctx, f"{ctx.endpoint}/api/datasets/{quoted_id}"
    )
    if status >= 400 or not isinstance(payload, dict):
        return "main", LICENSE_UNKNOWN
    rev = _require_revision(payload["sha"]) if payload.get("sha") is not None else "main"
    return rev, _hf_extract_license(payload)


def _hf_file_url(ctx: _HubContext, dataset_id: str, revision: str, rel_path: str) -> str:
    quoted_id = model_pull.quote_hub_id(dataset_id)
    quoted_file = "/".join(quote(seg, safe="") for seg in rel_path.split("/"))
    return f"{ctx.endpoint}/{quoted_id}/resolve/{quote(revision, safe='')}/{quoted_file}"


def _ds_server_get(client: httpx.Client, ctx: _HubContext, url: str) -> dict[str, Any] | None:
    status, payload, detail = _fetch_json_status(client, ctx, url, send_auth=False)
    if status == HTTP_RATE_LIMIT:
        raise FtwError(
            "HuggingFace datasets-server 限流（HTTP 429），请稍后重试",
            code=EXIT_SOURCE,
            hint=detail or "触发平台限流，未挂起重试",
        )
    if status >= 400 or not isinstance(payload, dict):
        return None
    return payload


def _hf_ds_server_preview(
    client: httpx.Client, ctx: _HubContext, dataset_id: str, options: HubPreviewOptions
) -> dict[str, Any] | None:
    if ctx.endpoint != DEFAULT_HF_ENDPOINT or options.revision is not None:
        return None
    splits_url = f"{DEFAULT_HF_DATASETS_SERVER}/splits?{urlencode({'dataset': dataset_id})}"
    splits_payload = _ds_server_get(client, ctx, splits_url)
    if splits_payload is None:
        return None
    splits_raw = splits_payload.get("splits")
    if not isinstance(splits_raw, list):
        raise FtwError("HuggingFace datasets-server /splits 响应缺少 splits 列表", code=EXIT_SOURCE)
    chosen = _select_split(splits_raw, options.config, options.split)
    if chosen is None:
        return None
    cfg, spl = str(chosen.get("config") or "default"), str(chosen["split"])
    params = urlencode({"dataset": dataset_id, "config": cfg, "split": spl})
    fr_payload = _ds_server_get(client, ctx, f"{DEFAULT_HF_DATASETS_SERVER}/first-rows?{params}")
    if fr_payload is None:
        return None
    limit = max(1, min(options.limit, MAX_PREVIEW_LIMIT))
    raw_rows = fr_payload.get("rows")
    if not isinstance(raw_rows, list):
        return None
    rows = [
        _row_to_dict(item["row"] if isinstance(item, dict) and "row" in item else item)
        for item in raw_rows[:limit]
    ]
    features = fr_payload.get("features") or []
    cols = [str(f["name"]) for f in features if isinstance(f, dict) and f.get("name")]
    parsed = _PreviewResult(
        columns=cols or _collect_columns(rows),
        rows=rows,
        truncated=bool(fr_payload.get("truncated")) or len(raw_rows) > limit,
    )
    rev, raw_lic = _hf_optional_meta(client, ctx, dataset_id)
    meta = {
        "source": "hf",
        "dataset_id": dataset_id,
        "revision": rev,
        "config": cfg,
        "split": spl,
        "file": None,
        "format": "datasets-server",
        "source_url": f"{ctx.endpoint}/datasets/{model_pull.quote_hub_id(dataset_id)}",
    }
    return _build_preview_payload(meta, parsed, raw_lic)


def _fetch_parquet_page(
    client: httpx.Client, ctx: _HubContext, target: _ParquetTarget, offset: int
) -> tuple[list[Any], int | None, bool]:
    params = urlencode({
        "dataset": target.dataset_id,
        "config": target.config,
        "split": target.split,
        "offset": offset,
        "length": PARQUET_PAGE_LENGTH,
    })
    url = f"{DEFAULT_HF_DATASETS_SERVER}/rows?{params}"
    payload = _require_json(client, ctx, url, send_auth=False)
    if not isinstance(payload, dict):
        raise FtwError("HuggingFace datasets-server /rows 响应格式非法", code=EXIT_SOURCE)
    batch = payload.get("rows")
    if not isinstance(batch, list):
        raise FtwError("HuggingFace datasets-server /rows 缺少 rows 列表", code=EXIT_SOURCE)
    total = _valid_nonneg_int(payload.get("num_rows_total"))
    return batch, total, bool(payload.get("truncated"))


@dataclass
class _ParquetWriteState:
    rows_written: int = 0
    bytes_written: int = 0
    truncated: bool = False


def _write_parquet_batch(
    handle: IO[bytes],
    batch: list[Any],
    target: _ParquetTarget,
    state: _ParquetWriteState,
    max_bytes: int,
) -> None:
    for item in batch:
        if state.rows_written >= MAX_PARQUET_ROWS:
            state.truncated = True
            LOGGER.warning(
                "hf parquet reached MAX_PARQUET_ROWS=%d for %s",
                MAX_PARQUET_ROWS,
                target.dataset_id,
            )
            return
        row = item["row"] if isinstance(item, dict) and "row" in item else item
        line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        if state.bytes_written + len(line) > max_bytes:
            raise FtwError(f"Parquet 分页导出超过大小上限（{max_bytes} 字节）", code=EXIT_SOURCE)
        handle.write(line)
        state.bytes_written += len(line)
        state.rows_written += 1


def _write_parquet_pages(
    client: httpx.Client,
    ctx: _HubContext,
    target: _ParquetTarget,
    out_path: Path,
    max_bytes: int,
) -> tuple[int, int, bool]:
    offset = 0
    state = _ParquetWriteState()
    with out_path.open("wb") as handle:
        while True:
            batch, total, page_truncated = _fetch_parquet_page(client, ctx, target, offset)
            if page_truncated:
                state.truncated = True
                LOGGER.warning(
                    "hf parquet /rows truncated for %s (%s/%s)",
                    target.dataset_id,
                    target.config,
                    target.split,
                )
            if not batch:
                break
            _write_parquet_batch(handle, batch, target, state, max_bytes)
            offset += len(batch)
            if state.rows_written >= MAX_PARQUET_ROWS:
                if not state.truncated and (total is None or offset < total):
                    state.truncated = True
                    LOGGER.warning(
                        "hf parquet reached MAX_PARQUET_ROWS=%d for %s",
                        MAX_PARQUET_ROWS,
                        target.dataset_id,
                    )
                break
            if (total is not None and offset >= total) or len(batch) < PARQUET_PAGE_LENGTH:
                break
    return state.rows_written, state.bytes_written, state.truncated


def _parquet_result_payload(
    target: _ParquetTarget, rel_out: str, stats: tuple[int, int, bool]
) -> dict[str, Any]:
    rows_written, bytes_written, truncated = stats
    return {
        "source": "hf",
        "dataset_id": target.dataset_id,
        "revision": target.revision,
        "config": target.config,
        "split": target.split,
        "files": [rel_out],
        "primary_file": rel_out,
        "rows": rows_written,
        "bytes": bytes_written,
        "format": "jsonl",
        "mode": "parquet_rows",
        "truncated": truncated,
        "license": format_license(target.license_raw),
    }


def _download_hf_parquet(
    client: httpx.Client,
    ctx: _HubContext,
    repo_meta: _HfRepoMeta,
    dest_dir: Path,
    options: HubDownloadOptions,
) -> dict[str, Any]:
    if ctx.endpoint != DEFAULT_HF_ENDPOINT:
        raise FtwError(
            "当前镜像不支持 datasets-server Parquet 分页回退，请使用默认 HuggingFace 源",
            code=EXIT_SOURCE,
        )
    if options.revision is not None:
        raise FtwError(
            "datasets-server Parquet 分页回退不支持指定 revision，"
            "请省略 revision 或选择含原始文件的版本",
            code=EXIT_SOURCE,
        )
    splits_url = (
        f"{DEFAULT_HF_DATASETS_SERVER}/splits?{urlencode({'dataset': repo_meta.dataset_id})}"
    )
    splits_payload = _require_json(client, ctx, splits_url, send_auth=False)
    splits_raw = splits_payload.get("splits") if isinstance(splits_payload, dict) else None
    if not isinstance(splits_raw, list):
        raise FtwError("HuggingFace datasets-server /splits 响应缺少 splits 列表", code=EXIT_SOURCE)
    chosen = _select_split(splits_raw, options.config, options.split)
    if chosen is None:
        raise FtwError("Parquet 数据集没有可用 split", code=EXIT_SOURCE)
    target = _ParquetTarget(
        dataset_id=repo_meta.dataset_id,
        revision=repo_meta.revision,
        config=str(chosen.get("config") or "default"),
        split=str(chosen["split"]),
        license_raw=repo_meta.license_raw,
    )
    rel_out = _safe_split_filename(target.config, target.split)
    out_path = _safe_dest_path(dest_dir, rel_out)
    try:
        stats = _write_parquet_pages(client, ctx, target, out_path, options.max_bytes)
        if stats[0] == 0:
            raise FtwError("Parquet 数据集 split 为空", code=EXIT_SOURCE)
    except BaseException:
        _cleanup_files([out_path], dest_dir)
        raise
    return _parquet_result_payload(target, rel_out, stats)


class HuggingFaceDatasetAdapter:
    """HuggingFace 公开数据集适配器（datasets-server 预览 + 原始流 + Parquet /rows 分页）。"""

    id = "hf"
    display_name = "HuggingFace"
    available = True
    requires_token = False
    note = (
        "支持 HuggingFace 公开数据集 REST 检索、前 20 行预览与安全下载"
        "（Parquet-only 经 /rows 分页转 JSONL）。"
    )

    def search(self, query: str, options: HubSearchOptions) -> list[dict[str, Any]]:
        limit = max(1, min(options.limit, MAX_SEARCH_LIMIT))
        ctx = _resolve_context(self.id, options.root)
        url = f"{ctx.endpoint}/api/datasets?{urlencode({'search': query, 'limit': limit})}"
        with _make_client(ctx.endpoint) as client:
            payload = _require_json(client, ctx, url)
        if not isinstance(payload, list):
            raise FtwError("HuggingFace 检索响应格式非法", code=EXIT_SOURCE)
        cards: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            card = _hf_card(item, ctx.endpoint)
            if card is not None:
                cards.append(card)
            if len(cards) >= limit:
                break
        return cards

    def preview(self, dataset_id: str, options: HubPreviewOptions) -> dict[str, Any]:
        _validate_inputs(dataset_id, options.revision)
        limit = max(1, min(options.limit, MAX_PREVIEW_LIMIT))
        ctx = _resolve_context(self.id, options.root)
        with _make_client(ctx.endpoint) as client:
            ds_preview = _hf_ds_server_preview(client, ctx, dataset_id, options)
            if ds_preview is not None:
                return ds_preview
            rev, files, raw_lic = _hf_fetch_meta(client, ctx, dataset_id, options.revision)
            chosen = _pick_raw_file([rel for rel, _ in files], options.split)
            if chosen is None:
                raise FtwError(
                    "未找到可预览的数据文件（datasets-server 不可用且无原始文件）",
                    code=EXIT_SOURCE,
                )
            fmt, parsed = _stream_preview_file(
                client, ctx, _hf_file_url(ctx, dataset_id, rev, chosen), chosen, limit
            )
        meta = {
            "source": self.id,
            "dataset_id": dataset_id,
            "revision": rev,
            "config": options.config,
            "split": options.split,
            "file": chosen,
            "format": fmt,
            "source_url": f"{ctx.endpoint}/datasets/{model_pull.quote_hub_id(dataset_id)}",
        }
        return _build_preview_payload(meta, parsed, raw_lic)

    def download(
        self, dataset_id: str, dest_dir: Path, options: HubDownloadOptions
    ) -> dict[str, Any]:
        _validate_inputs(dataset_id, options.revision)
        _prepare_dest_dir(dest_dir, options.max_bytes)
        ctx = _resolve_context(self.id, options.root)
        with _make_client(ctx.endpoint) as client:
            rev, files, raw_lic = _hf_fetch_meta(client, ctx, dataset_id, options.revision)
            selected = _filter_download_files(files, options.split)
            if not selected:
                has_parquet = any(rel.lower().endswith(".parquet") for rel, _ in files)
                if has_parquet:
                    repo_meta = _HfRepoMeta(
                        dataset_id=dataset_id, revision=rev, license_raw=raw_lic
                    )
                    return _download_hf_parquet(client, ctx, repo_meta, dest_dir, options)
                raise FtwError(
                    "仓库中未找到可下载的数据文件（支持 JSONL/JSONL.GZ/JSON/CSV/XLSX/Parquet）",
                    code=EXIT_SOURCE,
                )
            specs = [
                _DownloadSpec(rel_path=rel, url=_hf_file_url(ctx, dataset_id, rev, rel), size=size)
                for rel, size in selected
            ]
            total = _stream_download_files(client, ctx, dest_dir, specs, options.max_bytes)
        primary = _sort_by_format([spec.rel_path for spec in specs])[0]
        return {
            "source": self.id,
            "dataset_id": dataset_id,
            "revision": rev,
            "files": [spec.rel_path for spec in specs],
            "primary_file": primary,
            "bytes": total,
            "format": _detect_format(primary),
            "mode": "raw",
            "truncated": False,
            "license": format_license(raw_lic),
        }


# --- 规划中平台占位槽（严禁虚构接口或假数据） ------------------------------------


@dataclass(frozen=True)
class PlannedSlotAdapter:
    """尚未接入平台的诚实元数据占位适配器。"""

    id: str
    display_name: str
    note: str
    requires_token: bool = True
    available: bool = False

    def search(self, query: str, options: HubSearchOptions) -> list[dict[str, Any]]:
        del query, options
        raise FtwError(f"{self.display_name}（{self.id}）暂未接入：{self.note}", code=EXIT_CONFIG)

    def preview(self, dataset_id: str, options: HubPreviewOptions) -> dict[str, Any]:
        del dataset_id, options
        raise FtwError(f"{self.display_name}（{self.id}）暂未接入：{self.note}", code=EXIT_CONFIG)

    def download(
        self, dataset_id: str, dest_dir: Path, options: HubDownloadOptions
    ) -> dict[str, Any]:
        del dataset_id, dest_dir, options
        raise FtwError(f"{self.display_name}（{self.id}）暂未接入：{self.note}", code=EXIT_CONFIG)


_ADAPTERS: dict[str, DatasetHubAdapter] = {
    "modelscope": ModelScopeDatasetAdapter(),
    "hf": HuggingFaceDatasetAdapter(),
    "opendatalab": PlannedSlotAdapter(
        id="opendatalab",
        display_name="OpenDataLab",
        note="规划中，尚未接入 API；后续接入需配置 OpenDataLab Token。",
        requires_token=True,
    ),
    "kaggle": PlannedSlotAdapter(
        id="kaggle",
        display_name="Kaggle",
        note="规划中，尚未接入 API；后续接入需配置 Kaggle API Token。",
        requires_token=True,
    ),
}


def list_adapters() -> list[dict[str, Any]]:
    """返回全部已注册数据集平台适配器元数据（含规划中占位槽）。"""
    return [
        {
            "id": adapter.id,
            "display_name": adapter.display_name,
            "available": adapter.available,
            "requires_token": adapter.requires_token,
            "note": adapter.note,
        }
        for adapter in _ADAPTERS.values()
    ]


def get_adapter(source_id: str) -> DatasetHubAdapter:
    """按平台 ID 获取适配器；未知 ID 报 EXIT_CONFIG。"""
    adapter = _ADAPTERS.get(source_id)
    if adapter is None:
        raise FtwError(
            f"未知数据集平台：{source_id}",
            code=EXIT_CONFIG,
            hint=f"支持：{'、'.join(_ADAPTERS)}",
        )
    return adapter
