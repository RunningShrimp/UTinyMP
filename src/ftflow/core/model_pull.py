"""零依赖双源模型流式原子拉取与安全 HTTP 重定向辅助（REQ-ECO-002）。

叶级领域模块：仅依赖标准库、httpx 与 core/{errors,paths,settings}，
同时为 agent/dataset_hub.py 提供 origin 归一化、镜像规范化、相对路径校验与
逐跳 SSRF/跨源剥离鉴权流式请求原语。
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import logging
import os
import re
import shutil
import socket
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx

from ftflow.core import paths, settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_SOURCE, FtwError

LOGGER = logging.getLogger(__name__)

HTTP_TRANSPORT: httpx.BaseTransport | None = None
CHUNK_BYTES = 65536
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_REDIRECT_HOPS = 5
DISK_MARGIN_BYTES = 64 * 1024 * 1024
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_HF_ENDPOINT = "https://huggingface.co"
DEFAULT_MODELSCOPE_ENDPOINT = "https://modelscope.cn"
SUPPORTED_SOURCES = frozenset({"modelscope", "hf"})
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MIN_PORT = 1
MAX_PORT = 65535
STRICT_HUB_SEG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
REVISION_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
STAGING_PREFIX = ".staging-"
BACKUP_PREFIX = ".backup-"
MAX_ERROR_BYTES = 1024
MAX_ERROR_DETAIL = 200
MAX_LABEL_CHARS = 80


@dataclass(frozen=True)
class PullProgress:
    """流式下载进度快照（未知总大小/ETA 时为 None）。"""

    bytes_done: int
    bytes_total: int | None
    percent: float | None
    speed_bps: float
    eta_s: float | None
    files_done: int
    files_total: int
    current_file: str


@dataclass(frozen=True)
class PullRequest:
    """模型拉取请求参数对象。"""

    model_id: str
    source: str
    cache_root: Path
    root: Path | None = None
    revision: str | None = None
    on_progress: Callable[[PullProgress], None] | None = None


@dataclass(frozen=True)
class RemoteFile:
    """远端清单中的单个待拉取文件。"""

    rel_path: str
    size: int | None = None
    sha256: str = ""


@dataclass(frozen=True)
class SafeRequest:
    """受 SSRF 与跨源鉴权保护的 GET 流式请求。"""

    client: httpx.Client
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    allowed_origins: frozenset[tuple[str, str, int]] = frozenset()
    secret_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class _PullContext:
    req: PullRequest
    endpoint: str
    token: str = field(repr=False)
    allowed_origins: frozenset[tuple[str, str, int]]
    secret_values: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True)
class _FileTarget:
    url: str
    dest: Path
    item: RemoteFile


class _ProgressTracker:
    """累计字节与速率，并隔离回调异常以防观察者故障损坏有效下载。"""

    def __init__(
        self,
        callback: Callable[[PullProgress], None] | None,
        bytes_total: int | None,
        files_total: int,
        secret_values: tuple[str, ...] = (),
    ) -> None:
        self._callback = callback
        self.bytes_total = bytes_total
        self.files_total = files_total
        self._secret_values = secret_values
        self.bytes_done = 0
        self.files_done = 0
        self._started = time.monotonic()
        self._warned = False

    def emit(self, current_file: str, *, finished: bool = False) -> None:
        if self._callback is None:
            return
        elapsed = max(time.monotonic() - self._started, 1e-6)
        speed = self.bytes_done / elapsed
        if finished:
            percent: float | None = 100.0
            eta_s: float | None = 0.0
        elif self.bytes_total is not None and self.bytes_total > 0:
            percent = min(100.0, (self.bytes_done / self.bytes_total) * 100.0)
            remaining = max(self.bytes_total - self.bytes_done, 0)
            eta_s = (remaining / speed) if speed > 0 else None
        else:
            percent = None
            eta_s = None
        snapshot = PullProgress(
            bytes_done=self.bytes_done,
            bytes_total=self.bytes_total,
            percent=percent,
            speed_bps=speed,
            eta_s=eta_s,
            files_done=self.files_done,
            files_total=self.files_total,
            current_file=current_file,
        )
        try:
            self._callback(snapshot)
        except Exception as exc:
            if not self._warned:
                self._warned = True
                LOGGER.warning(
                    "model_pull progress callback failed: %s",
                    settings.scrub_secrets(str(exc), self._secret_values),
                )


def validate_strict_hub_id(hub_id: str) -> str:
    """严格校验 1–2 段 Hub ID（禁 . / .. / ? / # / % / @ / : / 空段 / 多余斜杠）。"""
    if not isinstance(hub_id, str) or not hub_id:
        raise FtwError(f"非法 Hub ID：{str(hub_id)[:MAX_LABEL_CHARS]}", code=EXIT_CONFIG)
    parts = hub_id.split("/")
    if len(parts) not in (1, 2):
        raise FtwError(f"非法 Hub ID：{hub_id[:MAX_LABEL_CHARS]}", code=EXIT_CONFIG)
    if not all(STRICT_HUB_SEG_RE.fullmatch(seg) for seg in parts):
        raise FtwError(f"非法 Hub ID：{hub_id[:MAX_LABEL_CHARS]}", code=EXIT_CONFIG)
    return hub_id


def quote_hub_id(hub_id: str) -> str:
    """逐段 URL 编码 Hub ID（保留 / 分隔符）。"""
    return "/".join(quote(seg, safe="") for seg in hub_id.split("/"))


def validate_revision(revision: str) -> str:
    """严格校验 revision（1–128 位安全字符，显式排除 . 与 ..）。"""
    if (
        not isinstance(revision, str)
        or revision in {".", ".."}
        or REVISION_RE.fullmatch(revision) is None
    ):
        raise FtwError(f"非法 revision：{str(revision)[:MAX_LABEL_CHARS]}", code=EXIT_CONFIG)
    return revision


def validate_rel_file_path(rel_path: str) -> Path:
    """校验远端清单中的相对文件路径，拒绝绝对路径、~、盘符前缀、反斜杠、控制字符与 .. 段。"""
    if not isinstance(rel_path, str) or not rel_path:
        raise FtwError(f"非法文件路径：{str(rel_path)[:MAX_LABEL_CHARS]}", code=EXIT_SOURCE)
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in rel_path):
        raise FtwError("非法文件路径：包含控制字符", code=EXIT_SOURCE)
    if (
        "\\" in rel_path
        or rel_path.startswith("/")
        or rel_path.startswith("~")
        or WINDOWS_DRIVE_RE.match(rel_path)
    ):
        raise FtwError(f"非法文件路径：{rel_path[:MAX_LABEL_CHARS]}", code=EXIT_SOURCE)
    parts = rel_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise FtwError(f"非法文件路径：{rel_path[:MAX_LABEL_CHARS]}", code=EXIT_SOURCE)
    return Path(*parts)


def normalize_origin(url: str) -> tuple[str, str, int]:
    """返回归一化 origin 元组 `(scheme.lower(), hostname.lower(), effective_port)`。"""
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in DEFAULT_PORTS or not host:
        raise FtwError(f"非法 URL origin：{url[:MAX_LABEL_CHARS]}", code=EXIT_CONFIG)
    try:
        port = parsed.port if parsed.port is not None else DEFAULT_PORTS[scheme]
    except ValueError as exc:
        raise FtwError(f"非法 URL 端口：{url[:MAX_LABEL_CHARS]}", code=EXIT_CONFIG) from exc
    if not MIN_PORT <= port <= MAX_PORT:
        raise FtwError(f"非法 URL 端口：{url[:MAX_LABEL_CHARS]}", code=EXIT_CONFIG)
    return (scheme, host, port)


def _is_loopback_host(host: str) -> bool:
    return host.lower().split("%", 1)[0] in LOOPBACK_HOSTS


def normalize_mirror_url(raw: str, label: str) -> str:
    """规范化镜像 URL：裸域名先补 https:// 再经 settings.validate_url 校验。"""
    text = raw.strip()
    if not text:
        return ""
    candidate = text if "://" in text else f"https://{text}"
    return settings.validate_url(candidate, label).rstrip("/")


def _scrub(text: str, secret_values: tuple[str, ...]) -> str:
    return settings.scrub_secrets(text, secret_values)[:MAX_ERROR_DETAIL]


def _is_blocked_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _check_dns_ips(host: str, port: int, secret_values: tuple[str, ...]) -> None:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise FtwError(
            f"无法解析目标主机：{_scrub(host, secret_values)}",
            code=EXIT_SOURCE,
            hint=_scrub(str(exc), secret_values),
        ) from exc
    for info in infos:
        raw_ip = str(info[4][0]).split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise FtwError(
                f"目标 IP 解析异常：{_scrub(host, secret_values)}", code=EXIT_SOURCE
            ) from exc
        if _is_blocked_ip(addr):
            raise FtwError(
                f"拒绝访问私网或回环地址：{_scrub(host, secret_values)}", code=EXIT_SOURCE
            )


def _validate_redirect_target(
    url: str,
    allowed_origins: frozenset[tuple[str, str, int]],
    secret_values: tuple[str, ...],
) -> tuple[str, str, int]:
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in url):
        raise FtwError("拒绝含空白或控制字符的重定向 URL", code=EXIT_SOURCE)
    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        raise FtwError("拒绝含 userinfo 的目标 URL", code=EXIT_SOURCE)
    origin = normalize_origin(url)
    if origin in allowed_origins:
        return origin
    _, host, port = origin
    try:
        addr = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        _check_dns_ips(host, port, secret_values)
        return origin
    if _is_blocked_ip(addr):
        raise FtwError(f"拒绝访问私网或回环地址：{_scrub(host, secret_values)}", code=EXIT_SOURCE)
    return origin


def _strip_auth_header(headers: dict[str, str]) -> dict[str, str]:
    return {key: val for key, val in headers.items() if key.lower() != "authorization"}


@contextlib.contextmanager
def open_safe_stream(req: SafeRequest) -> Iterator[httpx.Response]:
    """手动跟随最多 MAX_REDIRECT_HOPS 跳：逐跳校验 SSRF，跨源剥离 Authorization。"""
    current_url = req.url
    current_headers = dict(req.headers)
    prev_origin: tuple[str, str, int] | None = None
    for hop in range(MAX_REDIRECT_HOPS + 1):
        origin = _validate_redirect_target(current_url, req.allowed_origins, req.secret_values)
        if prev_origin is not None and origin != prev_origin:
            current_headers = _strip_auth_header(current_headers)
        cm = req.client.stream("GET", current_url, headers=current_headers, follow_redirects=False)
        try:
            resp = cm.__enter__()
        except httpx.HTTPError as exc:
            raise FtwError(
                f"远端请求失败：{_scrub(str(exc), req.secret_values)}", code=EXIT_SOURCE
            ) from exc
        if resp.status_code not in REDIRECT_STATUSES:
            try:
                yield resp
            except BaseException:
                if not cm.__exit__(*sys.exc_info()):
                    raise
            else:
                cm.__exit__(None, None, None)
            return
        location = resp.headers.get("location", "").strip()
        cm.__exit__(None, None, None)
        if not location:
            raise FtwError("重定向响应缺少 Location 头", code=EXIT_SOURCE)
        if hop >= MAX_REDIRECT_HOPS:
            raise FtwError(f"重定向次数超过上限（{MAX_REDIRECT_HOPS}）", code=EXIT_SOURCE)
        current_url = urljoin(current_url, location)
        prev_origin = origin
    raise FtwError(f"重定向次数超过上限（{MAX_REDIRECT_HOPS}）", code=EXIT_SOURCE)


def _explicit_mirror_origins(root: Path | None) -> frozenset[tuple[str, str, int]]:
    """仅读取 settings.json 显式配置的镜像 origin 作为 SSRF 豁免（绝不含 os.environ）。"""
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
        normalized = normalize_mirror_url(raw, label)
        if normalized:
            origins.add(normalize_origin(normalized))
    return frozenset(origins)


def _resolve_hub_context(req: PullRequest) -> _PullContext:
    allowed_origins = _explicit_mirror_origins(req.root)
    env, raw_secrets = settings.merged_hub_env(req.root)
    if req.source == "hf":
        endpoint = (
            normalize_mirror_url(env.get(settings.HF_ENDPOINT_ENV, ""), "HF_ENDPOINT")
            or DEFAULT_HF_ENDPOINT
        )
        token = env.get(settings.HF_TOKEN_ENV, "").strip()
    else:
        endpoint = (
            normalize_mirror_url(
                env.get(settings.MODELSCOPE_ENDPOINT_ENV, ""), "MODELSCOPE_ENDPOINT"
            )
            or DEFAULT_MODELSCOPE_ENDPOINT
        )
        token = env.get(settings.MODELSCOPE_TOKEN_ENV, "").strip()
    secrets = tuple(value for value in (*raw_secrets, token) if value)
    return _PullContext(
        req=req,
        endpoint=endpoint,
        token=token,
        allowed_origins=allowed_origins,
        secret_values=secrets,
    )


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _valid_size(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return None


def _valid_sha256(raw: Any) -> str:
    if isinstance(raw, str) and SHA256_RE.fullmatch(raw.strip()):
        return raw.strip().lower()
    return ""


def _require_revision(raw_rev: Any) -> str:
    if not isinstance(raw_rev, str):
        raise FtwError(f"非法 revision：{str(raw_rev)[:MAX_LABEL_CHARS]}", code=EXIT_CONFIG)
    return validate_revision(raw_rev)


def _parse_hf_manifest(data: Any, fallback_rev: str | None) -> tuple[str, list[RemoteFile]]:
    if not isinstance(data, dict):
        raise FtwError("HuggingFace 清单响应格式非法", code=EXIT_SOURCE)
    if "sha" in data and data["sha"] is not None:
        raw_rev: Any = data["sha"]
    else:
        raw_rev = fallback_rev if fallback_rev is not None else "main"
    revision = _require_revision(raw_rev)
    siblings = data.get("siblings")
    if not isinstance(siblings, list):
        raise FtwError("HuggingFace 清单缺少 siblings", code=EXIT_SOURCE)
    files: list[RemoteFile] = []
    seen: set[str] = set()
    for item in siblings:
        if not isinstance(item, dict):
            continue
        rel = validate_rel_file_path(item.get("rfilename", "")).as_posix()
        if rel in seen:
            raise FtwError(f"模型清单存在重复文件路径：{rel}", code=EXIT_SOURCE)
        seen.add(rel)
        raw_lfs = item.get("lfs")
        lfs: dict[str, Any] = raw_lfs if isinstance(raw_lfs, dict) else {}
        size = _valid_size(item.get("size"))
        if size is None:
            size = _valid_size(lfs.get("size"))
        sha = _valid_sha256(lfs.get("sha256") or lfs.get("oid"))
        files.append(RemoteFile(rel_path=rel, size=size, sha256=sha))
    return revision, files


def _parse_ms_manifest(data: Any, fallback_rev: str | None) -> tuple[str, list[RemoteFile]]:
    if not isinstance(data, dict):
        raise FtwError("ModelScope 清单响应格式非法", code=EXIT_SOURCE)
    code = data.get("Code")
    if code not in (None, 0, 200):
        raise FtwError(f"ModelScope 清单返回错误码：{code}", code=EXIT_SOURCE)
    raw_inner = data.get("Data")
    inner: dict[str, Any] = raw_inner if isinstance(raw_inner, dict) else data
    if "LatestRevision" in inner and inner["LatestRevision"] is not None:
        raw_rev: Any = inner["LatestRevision"]
    elif "Revision" in inner and inner["Revision"] is not None:
        raw_rev = inner["Revision"]
    else:
        raw_rev = fallback_rev if fallback_rev is not None else "master"
    revision = _require_revision(raw_rev)
    raw_files = inner.get("Files")
    if not isinstance(raw_files, list):
        raise FtwError("ModelScope 清单缺少 Files", code=EXIT_SOURCE)
    files: list[RemoteFile] = []
    seen: set[str] = set()
    for item in raw_files:
        if not isinstance(item, dict) or item.get("Type") == "tree":
            continue
        rel = validate_rel_file_path(item.get("Path") or item.get("Name") or "").as_posix()
        if rel in seen:
            raise FtwError(f"模型清单存在重复文件路径：{rel}", code=EXIT_SOURCE)
        seen.add(rel)
        size = _valid_size(item.get("Size"))
        sha = _valid_sha256(item.get("Sha256") or item.get("LfsOid") or item.get("sha256"))
        files.append(RemoteFile(rel_path=rel, size=size, sha256=sha))
    return revision, files


def _read_manifest_body(resp: httpx.Response, ctx: _PullContext) -> str:
    chunks: list[bytes] = []
    total = 0
    try:
        for chunk in resp.iter_bytes(chunk_size=CHUNK_BYTES):
            if not chunk:
                continue
            total += len(chunk)
            if total > MAX_MANIFEST_BYTES:
                raise FtwError(
                    f"模型清单超过大小上限（{MAX_MANIFEST_BYTES} 字节）：{ctx.req.model_id}",
                    code=EXIT_SOURCE,
                )
            chunks.append(chunk)
    except httpx.HTTPError as exc:
        raise FtwError(
            f"读取模型清单中断：{ctx.req.model_id}",
            code=EXIT_SOURCE,
            hint=_scrub(str(exc), ctx.secret_values),
        ) from exc
    return b"".join(chunks).decode("utf-8", errors="replace")


def _fetch_manifest(client: httpx.Client, ctx: _PullContext) -> tuple[str, list[RemoteFile]]:
    quoted_id = quote_hub_id(ctx.req.model_id)
    if ctx.req.source == "hf":
        url = f"{ctx.endpoint}/api/models/{quoted_id}"
        if ctx.req.revision is not None:
            url = f"{url}/revision/{quote(ctx.req.revision, safe='')}"
        url = f"{url}?blobs=true"
    else:
        url = f"{ctx.endpoint}/api/v1/models/{quoted_id}/repo/files?Recursive=True"
        if ctx.req.revision is not None:
            url = f"{url}&Revision={quote(ctx.req.revision, safe='')}"
    safe_req = SafeRequest(
        client=client,
        url=url,
        headers=_auth_headers(ctx.token),
        allowed_origins=ctx.allowed_origins,
        secret_values=ctx.secret_values,
    )
    with open_safe_stream(safe_req) as resp:
        raw_body = _read_manifest_body(resp, ctx)
        if resp.status_code >= 400:
            raise FtwError(
                f"获取模型清单失败（HTTP {resp.status_code}）：{ctx.req.model_id}",
                code=EXIT_SOURCE,
                hint=_scrub(raw_body, ctx.secret_values),
            )
    try:
        payload = json.loads(raw_body)
    except ValueError as exc:
        raise FtwError("模型清单响应不是合法 JSON", code=EXIT_SOURCE) from exc
    if ctx.req.source == "hf":
        return _parse_hf_manifest(payload, ctx.req.revision)
    return _parse_ms_manifest(payload, ctx.req.revision)


def _file_download_url(ctx: _PullContext, revision: str, rel_path: str) -> str:
    quoted_id = quote_hub_id(ctx.req.model_id)
    quoted_rev = quote(revision, safe="")
    if ctx.req.source == "hf":
        quoted_file = "/".join(quote(seg, safe="") for seg in rel_path.split("/"))
        return f"{ctx.endpoint}/{quoted_id}/resolve/{quoted_rev}/{quoted_file}"
    return (
        f"{ctx.endpoint}/api/v1/models/{quoted_id}/repo"
        f"?Revision={quoted_rev}&FilePath={quote(rel_path, safe='')}"
    )


def _check_disk_space(cache_root: Path, files: list[RemoteFile]) -> None:
    known_bytes = sum(item.size for item in files if item.size is not None)
    probe = cache_root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free_bytes = shutil.disk_usage(probe).free
    except OSError as exc:
        raise FtwError(f"无法检查磁盘空间：{exc}", code=EXIT_SOURCE) from exc
    if known_bytes + DISK_MARGIN_BYTES > free_bytes:
        raise FtwError(
            "磁盘空间不足，无法拉取模型",
            code=EXIT_SOURCE,
            hint=f"至少需要 {known_bytes + DISK_MARGIN_BYTES} 字节，当前可用 {free_bytes} 字节",
        )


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


def _download_one_file(
    client: httpx.Client,
    ctx: _PullContext,
    target: _FileTarget,
    tracker: _ProgressTracker,
) -> int:
    item = target.item
    safe_req = SafeRequest(
        client=client,
        url=target.url,
        headers=_auth_headers(ctx.token),
        allowed_origins=ctx.allowed_origins,
        secret_values=ctx.secret_values,
    )
    digest = hashlib.sha256()
    written = 0
    with open_safe_stream(safe_req) as resp:
        if resp.status_code >= 400:
            raise FtwError(
                f"下载文件失败（HTTP {resp.status_code}）：{item.rel_path}",
                code=EXIT_SOURCE,
                hint=_read_error_detail(resp, ctx.secret_values),
            )
        try:
            with target.dest.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=CHUNK_BYTES):
                    if not chunk:
                        continue
                    if item.size is not None and written + len(chunk) > item.size:
                        raise FtwError(
                            f"文件大小超过清单声明：{item.rel_path}", code=EXIT_SOURCE
                        )
                    handle.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                    tracker.bytes_done += len(chunk)
                    tracker.emit(item.rel_path)
        except httpx.HTTPError as exc:
            raise FtwError(
                f"下载文件中断：{item.rel_path}",
                code=EXIT_SOURCE,
                hint=_scrub(str(exc), ctx.secret_values),
            ) from exc
    if item.size is not None and written != item.size:
        raise FtwError(f"文件大小校验失败：{item.rel_path}", code=EXIT_SOURCE)
    if item.sha256 and digest.hexdigest().lower() != item.sha256.lower():
        raise FtwError(f"SHA-256 校验失败：{item.rel_path}", code=EXIT_SOURCE)
    return written


def _snapshot_target(cache_root: Path, model_id: str, source: str, revision: str) -> Path:
    slug = model_id.replace("/", "--")
    if source == "hf":
        return cache_root / "hf" / "hub" / f"models--{slug}" / "snapshots" / revision
    return cache_root / "models" / slug / "snapshots" / revision


def _atomic_swap(staging_dir: Path, target_dir: Path, cache_root: Path) -> None:
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    paths.assert_no_symlink_chain(target_dir, cache_root)
    if not target_dir.exists():
        os.replace(staging_dir, target_dir)
        return
    backup_dir = cache_root / f"{BACKUP_PREFIX}{uuid.uuid4().hex[:12]}"
    os.replace(target_dir, backup_dir)
    try:
        os.replace(staging_dir, target_dir)
    except BaseException:
        os.replace(backup_dir, target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def _download_and_swap(
    client: httpx.Client,
    ctx: _PullContext,
    revision: str,
    files: list[RemoteFile],
) -> tuple[Path, int]:
    cache_root = ctx.req.cache_root
    if cache_root.is_symlink():
        raise FtwError(f"拒绝符号链接缓存目录：{cache_root}", code=EXIT_CONFIG)
    cache_root.mkdir(parents=True, exist_ok=True)
    target_dir = _snapshot_target(cache_root, ctx.req.model_id, ctx.req.source, revision)
    paths.assert_no_symlink_chain(target_dir, cache_root)
    slug = ctx.req.model_id.replace("/", "--")
    staging_dir = cache_root / f"{STAGING_PREFIX}{slug}-{uuid.uuid4().hex[:8]}"
    paths.assert_no_symlink_chain(staging_dir, cache_root)
    staging_dir.mkdir(parents=True, exist_ok=False)
    all_sized = all(item.size is not None for item in files)
    bytes_total = sum(item.size or 0 for item in files) if all_sized else None
    tracker = _ProgressTracker(
        ctx.req.on_progress, bytes_total, len(files), ctx.secret_values
    )
    total_written = 0
    try:
        for item in files:
            rel = validate_rel_file_path(item.rel_path)
            dest = staging_dir / rel
            paths.assert_no_symlink_chain(dest, staging_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            paths.assert_no_symlink_chain(dest, staging_dir)
            url = _file_download_url(ctx, revision, item.rel_path)
            total_written += _download_one_file(
                client, ctx, _FileTarget(url=url, dest=dest, item=item), tracker
            )
            tracker.files_done += 1
            tracker.emit(item.rel_path)
        config_path = staging_dir / "config.json"
        if config_path.is_symlink() or not config_path.is_file():
            raise FtwError("拉取结果缺少有效 config.json", code=EXIT_SOURCE)
        _atomic_swap(staging_dir, target_dir, cache_root)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    tracker.emit("", finished=True)
    return target_dir, total_written


def pull_model(req: PullRequest) -> dict[str, Any]:
    """双源流式原子拉取模型并返回落点与统计。"""
    validate_strict_hub_id(req.model_id)
    if req.source not in SUPPORTED_SOURCES:
        raise FtwError(f"暂不支持从 {req.source} 拉模型", code=EXIT_SOURCE)
    if req.revision is not None:
        validate_revision(req.revision)
    if req.cache_root.is_symlink():
        raise FtwError(f"拒绝符号链接缓存目录：{req.cache_root}", code=EXIT_CONFIG)
    ctx = _resolve_hub_context(req)
    start_origin = normalize_origin(ctx.endpoint)
    client_kwargs: dict[str, Any] = {
        "timeout": DEFAULT_TIMEOUT_S,
        "follow_redirects": False,
        "trust_env": not _is_loopback_host(start_origin[1]),
    }
    if HTTP_TRANSPORT is not None:
        client_kwargs["transport"] = HTTP_TRANSPORT
    with httpx.Client(**client_kwargs) as client:
        revision, files = _fetch_manifest(client, ctx)
        if not any(item.rel_path == "config.json" for item in files):
            raise FtwError(
                f"远端模型清单缺少 config.json：{req.model_id}",
                code=EXIT_SOURCE,
            )
        _check_disk_space(req.cache_root, files)
        target_dir, total_bytes = _download_and_swap(client, ctx, revision, files)
    return {
        "id": req.model_id,
        "source": req.source,
        "revision": revision,
        "path": str(target_dir),
        "cache_dir": str(req.cache_root),
        "skipped": False,
        "files": len(files),
        "bytes": total_bytes,
    }
