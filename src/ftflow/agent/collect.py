"""数据收集：按清单把来源拉齐，登记来源清单与跨来源重复率。

对应 PRD US-AGENT-003：
- 三类来源（本地目录、HTTP URL、ModelScope id）都落进 `datasets/source/<id>/`。
- 收完写 `sources.lock` 与来源清单（带许可证字段），跨来源重叠只报不删。
- 单次拉取 > 2 GB 或涉及付费 API 时必须先 `--approve`（AGENTS §2.6 R4）。

边界：Agent 只负责「拉齐 + 登记 + 报重叠」，不改清洗逻辑，也不自动删重复行——
删哪部分是人的决定（PRD US-AGENT-003 明确要求不自动删除）。

清单在 `datasets/source/collect.yaml`（默认）或 `--sources` 指的地方，
只放来源元信息（路径/URL/许可证），不放数据本身。

下载缓存（ADR-0018 附带裁决 #8）：workspace 级 `<workspace>/cache/datasets/<key16>/`
只作下载加速——命中后整份**拷贝**进工程（工程内仍是完整拷贝，G3/G5 不破），
命中前按 cache.json 的 sha256 校验，损坏按未命中处理重新下载；审计行记 cache_hit。
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urljoin, urlparse

import yaml

from ftflow.agent import dataset_hub
from ftflow.agent.dataset_hub import HubDownloadOptions, is_denied_license
from ftflow.core import edits, models, paths, settings
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_SOURCE, FtwError
from ftflow.core.importer import write_sources_lock
from ftflow.core.paths import WORKSPACE_CACHE_DIR
from ftflow.core.workspace import agent_audit_path, workspace_root

logger = logging.getLogger(__name__)

SOURCE_DIR = "datasets/source"
INPUT_MANIFEST = "collect.yaml"
OUTPUT_MANIFEST = "manifest.yaml"
LOCK_PATH = f"{SOURCE_DIR}/sources.lock"
REPORT_PATH = "reports/collect.json"
# 单次拉取的体积上限：超过就是高成本动作，要先审批（PRD US-AGENT-003）。
SIZE_LIMIT_BYTES = 2 * 1024**3
# 审批通过后的默认有限上限（50 GiB）与显式 max_bytes 合法性上限（1 TiB）。
APPROVED_SIZE_LIMIT_BYTES = 50 * 1024 * 1024 * 1024
MAX_APPROVED_BYTES = 1024 * 1024 * 1024 * 1024
CHUNK_BYTES = 65536
# 重复率保留 4 位小数：够看趋势，又不假装精确。
RATE_DECIMALS = 4
HTTP_TIMEOUT_S = 60
MODELSCOPE_TIMEOUT_S = models.DOWNLOAD_TIMEOUT_S
SOURCE_TYPES = ("local", "http", "modelscope", "hf")
# 工程外本地来源的拒绝提示：明确拒绝，不静默拷进工程（AGENTS §2.4 #4）。
LOCAL_PATH_HINT = (
    f"把数据放进 {SOURCE_DIR}/ 后用工程内相对路径引用；"
    "工程外数据请先登记为已声明来源并经审批导入"
)
SOURCE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
# raw 是导入数据的保留 id，收集来源不能占用。
RESERVED_IDS = frozenset({"raw"})
# 下载缓存的落点与清单文件名（cache/ 已在 WORKSPACE_DIRS，ADR-0018）。
CACHE_SUBDIR = f"{WORKSPACE_CACHE_DIR}/datasets"
CACHE_INDEX = "cache.json"
CACHE_KEY_CHARS = 16


@dataclass(frozen=True)
class SourceSpec:
    """清单里的一个来源：字段与清单 YAML 一一对应。"""

    id: str
    type: str
    origin: str
    license: str = "unknown"
    paid: bool = False
    path: str = ""
    url: str = ""
    dataset_id: str = ""
    sha256: str = ""
    # 工程外本地来源必须显式声明：默认 False，未标记的工程外绝对路径照旧拒绝。
    external: bool = False


@dataclass(frozen=True)
class CollectPlan:
    """收集前预检：每个来源多大、哪些要先审批。"""

    specs: tuple[SourceSpec, ...]
    sizes: dict[str, int | None]
    approvals: tuple[tuple[str, str], ...]


def _now() -> str:
    """ISO8601 本地时间：来源清单与审计要能和日志对上。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    """文件摘要：登记与审计要能证明是哪一版内容。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _human_bytes(size: int) -> str:
    """字节数给人看：审批理由得让人一眼知道多大。"""
    if size < 1024:
        return f"{size} B"
    if size < 1024**2:
        return f"{size / 1024:.1f} KiB"
    if size < 1024**3:
        return f"{size / 1024**2:.1f} MiB"
    return f"{size / 1024**3:.2f} GiB"


def _validate_source_id(entry: dict[str, Any]) -> str:
    source_id = str(entry.get("id", ""))
    if not SOURCE_ID_PATTERN.match(source_id):
        raise FtwError(
            f"来源 id 不合法：{source_id!r}",
            code=EXIT_CONFIG,
            hint="id 用小写字母开头，可含数字与下划线",
        )
    if source_id in RESERVED_IDS:
        raise FtwError(
            f"来源 id 不能用 {source_id}",
            code=EXIT_CONFIG,
            hint="raw 是导入数据的保留 id",
        )
    return source_id


def _spec_from_entry(entry: dict[str, Any]) -> SourceSpec:
    """清单条目 → SourceSpec；字段缺失或类型不对直接报配置错误。"""
    source_id = _validate_source_id(entry)
    kind = str(entry.get("type", ""))
    if kind not in SOURCE_TYPES:
        raise FtwError(
            f"来源类型不支持：{kind}",
            code=EXIT_CONFIG,
            hint=f"支持：{'、'.join(SOURCE_TYPES)}",
        )
    path = str(entry.get("path", "") or "")
    url = str(entry.get("url", "") or "")
    raw_dataset_id = entry.get("dataset_id")
    if kind == "local" and not path:
        raise FtwError(f"来源 {source_id} 缺 path", code=EXIT_CONFIG)
    if kind == "http" and not url:
        raise FtwError(f"来源 {source_id} 缺 url", code=EXIT_CONFIG)
    if kind in ("modelscope", "hf"):
        if not isinstance(raw_dataset_id, str) or not raw_dataset_id:
            raise FtwError(f"来源 {source_id} 缺 dataset_id 或类型非字符串", code=EXIT_CONFIG)
        dataset_id = raw_dataset_id
        models.validate_strict_hub_id(dataset_id)
    else:
        dataset_id = str(raw_dataset_id or "")
    origin = {"local": path, "http": url, "modelscope": dataset_id, "hf": dataset_id}[kind]
    return SourceSpec(
        id=source_id,
        type=kind,
        origin=origin,
        license=dataset_hub.format_license(entry.get("license")),
        paid=bool(entry.get("paid", False)),
        path=path,
        url=url,
        dataset_id=dataset_id,
        sha256=str(entry.get("sha256", "") or ""),
        external=bool(entry.get("external", False)),
    )


def load_manifest(path: Path) -> list[SourceSpec]:
    """读收集清单。清单只放来源元信息，不放数据本身。"""
    if not path.is_file():
        raise FtwError(
            f"收集清单不存在：{path}",
            code=EXIT_CONFIG,
            hint=f"默认位置 {SOURCE_DIR}/{INPUT_MANIFEST}",
        )
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"收集清单无法解析：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        raise FtwError(
            "收集清单顶层要有 sources 列表",
            code=EXIT_CONFIG,
            hint="sources 每项含 id/type 与对应地址（path/url/dataset_id）",
        )
    specs = []
    for entry in payload["sources"]:
        if not isinstance(entry, dict):
            raise FtwError("sources 里每一项都要是映射", code=EXIT_CONFIG)
        specs.append(_spec_from_entry(entry))
    if not specs:
        raise FtwError("收集清单是空的", code=EXIT_CONFIG)
    return specs


def _resolve_external_absolute(candidate: Path) -> Path:
    """工程外绝对路径：逐段拒符号链接，只接受写死的真实路径（AGENTS §2.4 #4）。

    external 放开的是「工程外」这一条，不放开符号链接：清单里写解析后的真实路径
    （search 候选本来就是 str(path.resolve())），有人把该路径换成指向 ~/.ssh 的
    软链时，这里逐段查出来就拒，不给 TOCTOU 留口子。
    """
    current = Path(candidate.anchor)
    for part in candidate.relative_to(current).parts:
        current = current / part
        if current.is_symlink():
            raise FtwError(
                f"工程外来源路径含符号链接，拒绝读取：{candidate}",
                code=EXIT_CONFIG,
                hint="external 来源只接受解析后的真实绝对路径，不接受符号链接",
            )
    return candidate.resolve()


def _resolve(base: Path, value: str, *, external: bool = False) -> Path:
    """清单里的本地来源路径 → 可安全读取的绝对路径（AGENTS §2.4 #4）。

    默认（external=False）与 Fix-1 完全一致：绝对路径解析后必须仍归属工程根，
    工程外一律拒绝。external=True 只放开「已显式标记的、工程外的真实绝对路径」；
    `~`、相对路径穿越、符号链接逃逸一律照旧拒绝。存在性由 _local_source 判。
    """
    root = base.resolve()
    candidate = Path(value)
    if value.startswith("~"):
        raise FtwError(
            f"本地来源不接受家目录路径：{value}",
            code=EXIT_CONFIG,
            hint=LOCAL_PATH_HINT,
        )
    if not candidate.is_absolute():
        return edits.resolve_inside(root, value)
    if external:
        return _resolve_external_absolute(candidate)
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise FtwError(
            f"本地来源在工程目录外，拒绝读取：{value}",
            code=EXIT_CONFIG,
            hint=LOCAL_PATH_HINT,
        )
    return edits.resolve_inside(root, resolved.relative_to(root).as_posix())


def _local_source(base: Path, spec: SourceSpec) -> Path:
    """本地来源的唯一入口：先校验工程根归属，再判可达性。"""
    source = _resolve(base, spec.path, external=spec.external)
    if not source.exists():
        raise FtwError(f"来源不可达：{spec.path}", code=EXIT_SOURCE)
    return source


def _iter_local_files(source: Path) -> list[Path]:
    """显式遍历本地目录，拒绝任何符号链接（不跟随、防目录内软链逃逸）。"""
    if source.is_symlink():
        raise FtwError(
            f"本地来源含符号链接，拒绝读取：{source}",
            code=EXIT_CONFIG,
            hint="请移除来源中的符号链接后重试",
        )
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(source, followlinks=False):
        current = Path(dirpath)
        for name in sorted(dirnames):
            child = current / name
            if child.is_symlink():
                raise FtwError(
                    f"本地来源目录含符号链接，拒绝读取：{child}",
                    code=EXIT_CONFIG,
                    hint="请移除来源目录中的符号链接后重试",
                )
        for name in sorted(filenames):
            child = current / name
            if child.is_symlink():
                raise FtwError(
                    f"本地来源目录含符号链接，拒绝读取：{child}",
                    code=EXIT_CONFIG,
                    hint="请移除来源目录中的符号链接后重试",
                )
            if child.is_file():
                files.append(child)
    return files


def _local_size(path: Path) -> int:
    """本地来源体积：目录算所有真实文件之和，遇符号链接直接拒绝。"""
    if path.is_symlink():
        raise FtwError(
            f"本地来源含符号链接，拒绝读取：{path}",
            code=EXIT_CONFIG,
            hint="请移除来源中的符号链接后重试",
        )
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in _iter_local_files(path))


def _reject_private_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address, target: str
) -> None:
    """拒绝回环/私网/链路本地/保留/组播/未指定地址（含 IPv4-mapped IPv6）。"""
    ipv4_mapped = getattr(address, "ipv4_mapped", None)
    if ipv4_mapped is not None:
        _reject_private_ip(ipv4_mapped, target)
    if (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
    ):
        raise FtwError(
            f"HTTP 来源拒绝私网/保留地址：{target}",
            code=EXIT_CONFIG,
            hint="私网或本机文件请用 local 来源类型",
        )


def _check_host_not_private(host: str, url: str = "") -> None:
    """校验主机名与 DNS 解析结果均不指向回环/私网/保留地址。"""
    target = url or host
    normalized = host.strip().lower().rstrip(".")
    if not normalized:
        raise FtwError(
            f"HTTP 来源缺少主机名：{target}",
            code=EXIT_CONFIG,
            hint="提供完整的 http/https URL",
        )
    if (
        normalized == "localhost"
        or normalized.endswith(".local")
        or normalized.endswith(".localhost")
    ):
        raise FtwError(
            f"HTTP 来源拒绝本机地址：{target}",
            code=EXIT_CONFIG,
            hint="本地文件用 local 来源类型",
        )
    try:
        address = ipaddress.ip_address(normalized)
    except ValueError:
        pass
    else:
        _reject_private_ip(address, target)
        return
    try:
        infos = socket.getaddrinfo(normalized, None, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise FtwError(
            f"无法解析目标域名：{normalized}",
            code=EXIT_SOURCE,
            hint="检查网络与 DNS 设置后重试",
        ) from exc
    for info in infos:
        raw_ip = str(info[4][0]).split("%", 1)[0]
        try:
            resolved = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        _reject_private_ip(resolved, target)


def _validate_http_source(url: str) -> None:
    """SSRF 守卫：网络来源仅允许 http(s) 且拒绝回环/私网/链路本地/保留目标。"""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise FtwError(
            f"HTTP 来源只允许 http/https：{url}",
            code=EXIT_CONFIG,
            hint="改用 https 指向公开数据源，或换 local/modelscope 来源类型",
        )
    _check_host_not_private(parsed.hostname or "", url)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """每次 3xx 重定向前强制复用 SSRF 校验，阻断公开站跳转到私网/file://。"""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urljoin(req.full_url, newurl)
        _validate_http_source(resolved)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_url(
    request_or_url: str | urllib.request.Request, *, timeout: int = HTTP_TIMEOUT_S
) -> Any:
    """经带安全重定向校验的 opener 打开 URL，替代裸 urllib.request.urlopen。"""
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    return opener.open(request_or_url, timeout=timeout)


def _http_size(url: str) -> int | None:
    """HTTP 头里的 Content-Length；拿不到就是未知，不猜。"""
    _validate_http_source(url)
    request = urllib.request.Request(url, method="HEAD")
    try:
        with _open_url(request, timeout=HTTP_TIMEOUT_S) as response:
            length = response.headers.get("Content-Length")
    except (urllib.error.HTTPError, urllib.error.URLError, OSError):
        return None
    return int(length) if length and length.isdigit() else None


def estimate_size(spec: SourceSpec, base: Path) -> int | None:
    """预估单个来源的体积；None 表示无法预估。"""
    if spec.type == "local":
        return _local_size(_local_source(base, spec))
    if spec.type == "http":
        return _http_size(spec.url)
    return None


def _check_license_allowed(spec: SourceSpec) -> None:
    """命中 LICENSE_DENY 时 fail-closed 拦截（在估算/联网/落盘之前）。"""
    denied, reasons = is_denied_license(spec.license)
    if denied:
        joined = "、".join(reasons)
        raise FtwError(
            f"来源 {spec.id} 许可证命中禁止清单（{joined}）：{spec.license}",
            code=EXIT_CONFIG,
            hint="移除或替换该数据集来源（LICENSE_DENY 不可绕过）",
        )


def plan_collect(
    specs: list[SourceSpec], base: Path, *, limit: int = SIZE_LIMIT_BYTES
) -> CollectPlan:
    """预检：算出每个来源多大、哪些要先审批。

    体积未知也算要先审批：估不出成本的动作不擅自做（AGENTS §2.6 R4）。
    limit 只允许由 max_bytes 收紧（默认仍是 2 GB 红线）。
    """
    sizes: dict[str, int | None] = {}
    approvals: list[tuple[str, str]] = []
    for spec in specs:
        _check_license_allowed(spec)
        size = estimate_size(spec, base)
        sizes[spec.id] = size
        reasons: list[str] = []
        if spec.type == "local" and spec.external:
            # 工程外来源即使体积很小也要审批：读别人的数据是 §2.6 R4 的不可逆动作。
            reasons.append("工程外来源（清单已显式标记 external）")
        if spec.paid:
            reasons.append("涉及付费 API")
        if size is None:
            reasons.append("体积未知，无法预估成本")
        elif size > limit:
            reasons.append(
                f"单次拉取 {_human_bytes(size)}，超过 {_human_bytes(limit)}"
                if limit != SIZE_LIMIT_BYTES
                else f"单次拉取 {_human_bytes(size)}，超过 2 GB"
            )
        if reasons:
            approvals.append((spec.id, "；".join(reasons)))
    return CollectPlan(specs=tuple(specs), sizes=sizes, approvals=tuple(approvals))


def _collect_local(spec: SourceSpec, target: Path, base: Path) -> None:
    """本地来源：文件或目录显式遍历拷进 datasets/source/<id>/，拒绝任何符号链接。"""
    source = _local_source(base, spec)
    if source.is_symlink():
        raise FtwError(
            f"本地来源含符号链接，拒绝读取：{source}",
            code=EXIT_CONFIG,
            hint="请移除来源中的符号链接后重试",
        )
    if source.is_dir():
        files = _iter_local_files(source)
        target.mkdir(parents=True, exist_ok=True)
        for item in files:
            destination = target / item.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
    else:
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target / source.name)


def _collect_http(spec: SourceSpec, target: Path, limit: int) -> None:
    """HTTP 来源：流式下载，边下边卡上限，超了就中止并删半成品。"""
    _validate_http_source(spec.url)
    if target.is_symlink():
        raise FtwError(f"拒绝符号链接下载目录：{target}", code=EXIT_CONFIG)
    target.mkdir(parents=True, exist_ok=True)
    name = Path(urlparse(spec.url).path).name or "download.bin"
    if name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise FtwError(f"HTTP 来源文件名不合法：{spec.url}", code=EXIT_CONFIG)
    destination = target / name
    paths.assert_no_symlink_chain(destination, target)
    total = 0
    overflow = False
    try:
        with _open_url(spec.url, timeout=HTTP_TIMEOUT_S) as response:
            with destination.open("wb") as handle:
                while True:
                    chunk = response.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > limit:
                        overflow = True
                        break
                    handle.write(chunk)
    except urllib.error.HTTPError as exc:
        destination.unlink(missing_ok=True)
        raise FtwError(
            f"来源不可达（HTTP {exc.code}）：{spec.url}", code=EXIT_SOURCE
        ) from exc
    except urllib.error.URLError as exc:
        destination.unlink(missing_ok=True)
        raise FtwError(f"来源不可达：{spec.url}", code=EXIT_SOURCE) from exc
    except FtwError:
        destination.unlink(missing_ok=True)
        raise
    if overflow:
        destination.unlink(missing_ok=True)
        raise FtwError(
            f"下载超过 {_human_bytes(limit)}：{spec.url}",
            code=EXIT_APPROVAL,
            hint="加 --approve 继续",
        )
    if spec.sha256 and _sha256_file(destination) != spec.sha256:
        destination.unlink(missing_ok=True)
        raise FtwError(
            f"下载内容与清单里的 sha256 不一致：{spec.url}",
            code=EXIT_SOURCE,
            hint="清单里的 sha256 可能过期，或源站换了内容",
        )


def _remove_target(target: Path) -> None:
    if target.is_symlink() or target.is_file():
        target.unlink(missing_ok=True)
    elif target.exists():
        shutil.rmtree(target, ignore_errors=True)


def _check_downloaded_size(target: Path, limit: int, dataset_id: str) -> None:
    try:
        total = _local_size(target) if (target.exists() or target.is_symlink()) else 0
    except FtwError:
        _remove_target(target)
        raise
    if total > limit:
        _remove_target(target)
        raise FtwError(
            f"下载超过 {_human_bytes(limit)}：{dataset_id}",
            code=EXIT_APPROVAL,
            hint="加 --approve 继续",
        )


def _modelscope_error(message: str, detail: str, secret_values: tuple[str, ...]) -> FtwError:
    cleaned = settings.scrub_secrets(detail.strip(), secret_values)[-200:]
    return FtwError(
        message,
        code=EXIT_SOURCE,
        hint=cleaned or "看 modelscope download 的输出",
    )


def _collect_modelscope(
    spec: SourceSpec,
    target: Path,
    *,
    limit: int = SIZE_LIMIT_BYTES,
    root: Path | None = None,
) -> None:
    """ModelScope 来源：调官方 CLI 拉数据集（清理旧目录、超时、凭据脱敏、OSError 转 4、限体积）。"""
    binary = shutil.which("modelscope")
    if binary is None:
        raise FtwError(
            "本机没有 modelscope 命令，拉不了 ModelScope 数据集",
            code=EXIT_SOURCE,
            hint="pip install modelscope 后重试",
        )
    env, secret_values = settings.merged_hub_env(root)
    _remove_target(target)
    target.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "download", "--dataset", spec.dataset_id, "--local_dir", str(target)]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=MODELSCOPE_TIMEOUT_S, env=env
        )
    except subprocess.TimeoutExpired as exc:
        _remove_target(target)
        raise FtwError(
            f"ModelScope 拉取超时（{MODELSCOPE_TIMEOUT_S}s）：{spec.dataset_id}",
            code=EXIT_SOURCE,
            hint="检查网络或缩小数据集范围后重试",
        ) from exc
    except OSError as exc:
        _remove_target(target)
        raise _modelscope_error(
            f"ModelScope 拉取启动失败：{spec.dataset_id}", str(exc), secret_values
        ) from exc
    if result.returncode != 0:
        _remove_target(target)
        raise _modelscope_error(
            f"ModelScope 拉取失败：{spec.dataset_id}",
            result.stderr or result.stdout or "",
            secret_values,
        )
    _check_downloaded_size(target, limit, spec.dataset_id)


def _file_entries(target: Path, project_dir: Path) -> list[dict[str, Any]]:
    """收集到的文件清单：工程内相对路径 + 大小 + sha256（拒绝符号链接）。"""
    if target.is_symlink():
        raise FtwError(
            f"收集目录含符号链接，拒绝读取：{target}",
            code=EXIT_CONFIG,
            hint="请移除目录中的符号链接后重试",
        )
    if not target.exists():
        return []
    files = [target] if target.is_file() else _iter_local_files(target)
    return [
        {
            "path": path.relative_to(project_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in sorted(files)
    ]


def _digest(files: list[dict[str, Any]]) -> str:
    """收集物摘要：文件清单的指纹，用来判断「是不是同一份」。"""
    digest = hashlib.sha256()
    for item in files:
        digest.update(f"{item['path']}:{item['sha256']}\n".encode())
    return digest.hexdigest()


# --- 下载缓存（ADR-0018 附带裁决 #8）：只加速下载，不改变工程自包含 ------------


def _cache_dir(project_dir: Path, spec: SourceSpec) -> Path | None:
    """缓存落点：<workspace>/cache/datasets/<sha256(来源标识)[:16]>/；本地来源不缓存。"""
    if spec.type == "http":
        key = f"http:{spec.url}"
    elif spec.type == "modelscope":
        key = f"modelscope:{spec.dataset_id}"
    elif spec.type == "hf":
        key = f"hf:{spec.dataset_id}"
    else:
        return None
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:CACHE_KEY_CHARS]
    return workspace_root(project_dir) / CACHE_SUBDIR / digest


def _is_safe_cache_rel(relative: Any) -> bool:
    """在拼接 cache_dir / relative 前拒绝空串、绝对路径、盘符、..、反斜杠与 NUL。"""
    if not isinstance(relative, str) or not relative:
        return False
    if "\x00" in relative or "\\" in relative or relative.startswith("/"):
        return False
    if _DRIVE_PREFIX_RE.match(relative):
        return False
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts:
        return False
    return bool(posix.parts) and all(seg not in ("", ".", "..") for seg in relative.split("/"))


def _drop_corrupt_cache(cache_dir: Path) -> None:
    if not cache_dir.is_symlink():
        shutil.rmtree(cache_dir, ignore_errors=True)


def _check_cache_root(cache_dir: Path, boundary: Path | None) -> bool:
    """校验 cache_dir 到 boundary（或父目录）的路径链无符号链接且不越界。"""
    if cache_dir.is_symlink():
        return False
    root = cache_dir.parent if boundary is None else boundary
    if boundary is None and root.is_symlink():
        return False
    try:
        paths.assert_no_symlink_chain(cache_dir, root)
    except FtwError:
        return False
    return True


def _read_cache(cache_dir: Path | None, *, boundary: Path | None = None) -> list[str] | None:
    """读缓存清单：拒符号链接与穿越路径，摘要全过才命中；损坏则清缓存按未命中处理。"""
    if cache_dir is None or not _check_cache_root(cache_dir, boundary):
        return None
    index_path = cache_dir / CACHE_INDEX
    try:
        paths.assert_no_symlink_chain(index_path, cache_dir)
    except FtwError:
        _drop_corrupt_cache(cache_dir)
        return None
    if not index_path.is_file():
        return None
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        _drop_corrupt_cache(cache_dir)
        return None
    files = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(files, dict) or not files:
        _drop_corrupt_cache(cache_dir)
        return None
    for relative, digest in files.items():
        if not _is_safe_cache_rel(relative):
            _drop_corrupt_cache(cache_dir)
            return None
        path = cache_dir / relative
        try:
            paths.assert_no_symlink_chain(path, cache_dir)
        except FtwError:
            _drop_corrupt_cache(cache_dir)
            return None
        if not path.is_file() or _sha256_file(path) != str(digest):
            _drop_corrupt_cache(cache_dir)
            return None
    return [str(name) for name in files]


def _validate_cache_destinations(
    cache_dir: Path,
    target: Path,
    source_files: list[Path],
    *,
    boundary: Path | None = None,
) -> list[tuple[Path, str, Path]] | None:
    """校验 cache_dir、祖先链、index 与每个目标路径均无符号链接；失败则跳过写缓存。"""
    if not _check_cache_root(cache_dir, boundary):
        logger.warning("缓存目录含符号链接或越界，跳过回填：%s", cache_dir)
        return None
    try:
        paths.assert_no_symlink_chain(cache_dir / CACHE_INDEX, cache_dir)
        planned: list[tuple[Path, str, Path]] = []
        for path in sorted(source_files):
            relative = path.relative_to(target).as_posix()
            destination = cache_dir / relative
            paths.assert_no_symlink_chain(destination, cache_dir)
            planned.append((path, relative, destination))
    except FtwError as exc:
        logger.warning("缓存路径含符号链接或越界，跳过回填：%s", exc.message)
        return None
    return planned


def _write_cache(
    cache_dir: Path | None, target: Path, *, boundary: Path | None = None
) -> None:
    """回填缓存：target 含软链则清理并抛 EXIT_CONFIG；缓存侧含软链则记告警跳过且不跟随。"""
    if cache_dir is None:
        return
    try:
        source_files = _iter_local_files(target)
    except FtwError:
        _remove_target(target)
        raise
    if not source_files:
        return
    planned = _validate_cache_destinations(cache_dir, target, source_files, boundary=boundary)
    if planned is None:
        return
    files: dict[str, str] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    for path, relative, destination in planned:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        files[relative] = _sha256_file(path)
    (cache_dir / CACHE_INDEX).write_text(
        json.dumps({"files": files}, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _copy_from_cache(cache_dir: Path, target: Path, cached: list[str], spec: SourceSpec) -> None:
    """命中：整份拷进工程（不引用不软链，G3/G5 不破），按清单核对 sha256。"""
    for relative in cached:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cache_dir / relative, destination)
    if spec.sha256:
        for relative in cached:
            path = target / relative
            if path.is_file() and _sha256_file(path) != spec.sha256:
                raise FtwError(
                    f"缓存内容与清单里的 sha256 不一致：{spec.origin}",
                    code=EXIT_SOURCE,
                    hint="源站可能换了内容：清掉 workspace 缓存后重试",
                )


def _collect_hf(spec: SourceSpec, target: Path, limit: int, project_dir: Path) -> None:
    """HuggingFace 来源：下载前清旧目录，下载后复核上游许可证、符号链接与体积上限。"""
    adapter = dataset_hub.get_adapter("hf")
    _remove_target(target)
    dl_meta = adapter.download(
        spec.dataset_id,
        target,
        HubDownloadOptions(max_bytes=limit, root=workspace_root(project_dir)),
    )
    raw_license = dl_meta.get("license") if isinstance(dl_meta, dict) else None
    denied, reasons = is_denied_license(raw_license)
    if denied:
        _remove_target(target)
        joined = "、".join(reasons)
        raise FtwError(
            f"来源 {spec.id} 上游许可证命中禁止清单（{joined}）：{raw_license}",
            code=EXIT_CONFIG,
            hint="移除或替换该数据集来源（LICENSE_DENY 不可绕过）",
        )
    _check_downloaded_size(target, limit, spec.dataset_id)


def _collect_one(
    project_dir: Path, spec: SourceSpec, *, limit: int = SIZE_LIMIT_BYTES
) -> tuple[dict[str, Any], bool]:
    """收一个来源并登记：落到 datasets/source/<id>/，回 (锁表条目, cache_hit)。"""
    ws_root = workspace_root(project_dir)
    target = project_dir / SOURCE_DIR / spec.id
    cache_dir = _cache_dir(project_dir, spec)
    cached = _read_cache(cache_dir, boundary=ws_root)
    cache_hit = cached is not None
    if cached is not None and cache_dir is not None:
        _copy_from_cache(cache_dir, target, cached, spec)
    elif spec.type == "local":
        _collect_local(spec, target, project_dir)
    elif spec.type == "http":
        _collect_http(spec, target, limit)
    elif spec.type == "hf":
        _collect_hf(spec, target, limit, project_dir)
    elif spec.type == "modelscope":
        _collect_modelscope(spec, target, limit=limit, root=ws_root)
    else:
        raise FtwError(f"来源类型不支持：{spec.type}", code=EXIT_CONFIG)
    if not cache_hit and spec.type != "local":
        # 下载型来源成功后回填缓存；本地来源不缓存
        _write_cache(cache_dir, target, boundary=ws_root)
    files = _file_entries(target, project_dir)
    if not files:
        raise FtwError(f"来源 {spec.id} 没收集到任何文件", code=EXIT_SOURCE)
    entry = {
        "id": spec.id,
        "type": spec.type,
        # kind=collected：这是收集来的来源，不是导入目标，导入器别拿它当「已导入」。
        "kind": "collected",
        "path": f"{SOURCE_DIR}/{spec.id}",
        "origin": spec.origin,
        "license": spec.license,
        "paid": spec.paid,
        "bytes": sum(item["bytes"] for item in files),
        "sha256": _digest(files),
        "files": files,
        "registered_at": _now(),
    }
    return entry, cache_hit


def _row_hashes(target: Path) -> list[str]:
    """jsonl 行摘要：跨来源重复率按行算，行内空白先去掉。"""
    hashes: list[str] = []
    for path in sorted(target.rglob("*.jsonl")):
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    hashes.append(hashlib.sha256(text.encode("utf-8")).hexdigest())
    return hashes


def analyze_duplicates(project_dir: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """跨来源重复率：只报不删，删哪部分由人决定（US-AGENT-003）。"""
    owners: dict[str, set[str]] = {}
    per_source: dict[str, list[str]] = {}
    for entry in entries:
        hashes = _row_hashes(project_dir / entry["path"])
        per_source[entry["id"]] = hashes
        for digest in set(hashes):
            owners.setdefault(digest, set()).add(entry["id"])
    rows: list[dict[str, Any]] = []
    total_rows = 0
    total_duplicate = 0
    for entry in entries:
        hashes = per_source[entry["id"]]
        duplicated = sum(1 for digest in hashes if len(owners[digest]) > 1)
        total_rows += len(hashes)
        total_duplicate += duplicated
        rows.append(
            {
                "id": entry["id"],
                "rows": len(hashes),
                "duplicate_rows": duplicated,
                "duplicate_rate": round(duplicated / len(hashes), RATE_DECIMALS) if hashes else 0.0,
            }
        )
    file_owners: dict[str, set[str]] = {}
    for entry in entries:
        for item in entry["files"]:
            file_owners.setdefault(item["sha256"], set()).add(entry["id"])
    overlaps = [
        {"sha256": digest, "sources": sorted(ids)}
        for digest, ids in file_owners.items()
        if len(ids) > 1
    ]
    return {
        "method": "jsonl 行去空白后 sha256；文件级另按 sha256 比对",
        "total_rows": total_rows,
        "duplicate_rows": total_duplicate,
        "duplicate_rate": round(total_duplicate / total_rows, RATE_DECIMALS) if total_rows else 0.0,
        "per_source": rows,
        "file_overlaps": overlaps,
        "deleted": False,
    }


def _write_manifest(project_dir: Path, entries: list[dict[str, Any]]) -> Path:
    """来源清单：带许可证字段，写在 datasets/source/manifest.yaml。"""
    payload = {"version": 1, "updated_at": _now(), "sources": entries}
    path = project_dir / SOURCE_DIR / OUTPUT_MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _write_report(project_dir: Path, payload: dict[str, Any]) -> Path:
    """收集报告写 reports/collect.json：JSON 不参与 G3 路径检查。"""
    path = project_dir / REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _append_audit(project_dir: Path, payload: dict[str, Any]) -> None:
    """收集也要留审批痕迹：批没批、拉了什么、产物哈希、缓存命中（AGENTS §2.6 R4）。"""
    record = {
        "ts": payload["collected_at"],
        "action": "collect",
        "actor": "human",
        "approved_at": payload["collected_at"] if payload["approved"] else None,
        "approved": payload["approved"],
        "command": payload["command"],
        "cache_hit": list(payload.get("cache_hits") or []),
        "sources": [
            {
                "id": item["id"],
                "type": item["type"],
                "bytes": item["bytes"],
                "sha256": item["sha256"],
            }
            for item in payload["sources"]
        ],
        "artifacts": payload["artifacts"],
    }
    path = agent_audit_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _resolve_limit(max_bytes: int | None) -> int:
    if max_bytes is None:
        return SIZE_LIMIT_BYTES
    if int(max_bytes) <= 0:
        raise FtwError("max_bytes 必须是正整数", code=EXIT_CONFIG)
    # 只许收紧不许放宽：2 GB 是审批红线，不是可调参数（02-data §3）
    return min(int(max_bytes), SIZE_LIMIT_BYTES)


def _download_limit(approve: bool, max_bytes: int | None, approval_limit: int) -> int:
    """审批通过后放宽至有限上限（默认 50 GiB）；显式传入更高 max_bytes 时校验上限后采纳。"""
    if not approve:
        return approval_limit
    if max_bytes is not None and int(max_bytes) > SIZE_LIMIT_BYTES:
        explicit = int(max_bytes)
        if explicit > MAX_APPROVED_BYTES:
            raise FtwError(
                f"max_bytes 超过单次允许上限（{_human_bytes(MAX_APPROVED_BYTES)}）",
                code=EXIT_CONFIG,
                hint="缩小 max_bytes 或分批下载数据集",
            )
        return explicit
    return APPROVED_SIZE_LIMIT_BYTES


def collect_sources(
    project_dir: Path,
    manifest_path: Path,
    *,
    approve: bool = False,
    command: list[str] | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """按清单收集来源：许可证校验 → 预检 → 收集 → 登记 → 报重复率。"""
    approval_limit = _resolve_limit(max_bytes)
    download_limit = _download_limit(approve, max_bytes, approval_limit)
    specs = load_manifest(manifest_path)
    for spec in specs:
        _check_license_allowed(spec)
    plan = plan_collect(specs, project_dir, limit=approval_limit)
    if plan.approvals and not approve:
        reasons = "；".join(f"{source_id}：{reason}" for source_id, reason in plan.approvals)
        raise FtwError(
            f"以下来源需要审批：{reasons}",
            code=EXIT_APPROVAL,
            hint="确认成本后加 --approve 重跑",
        )
    entries: list[dict[str, Any]] = []
    cache_hits: list[str] = []
    for spec in plan.specs:
        entry, cache_hit = _collect_one(project_dir, spec, limit=download_limit)
        entries.append(entry)
        if cache_hit:
            cache_hits.append(spec.id)
    write_sources_lock(project_dir, entries)
    _write_manifest(project_dir, entries)
    payload = {
        "apiVersion": "ftflow.dev/v1",
        "kind": "CollectReport",
        "collected_at": _now(),
        "approved": approve,
        "approval_required": bool(plan.approvals),
        "approvals": [{"id": source_id, "reason": reason} for source_id, reason in plan.approvals],
        "sizes": plan.sizes,
        "cache_hits": cache_hits,
        "sources": entries,
        "duplicates": analyze_duplicates(project_dir, entries),
        "manifest": f"{SOURCE_DIR}/{OUTPUT_MANIFEST}",
        "sources_lock": LOCK_PATH,
        "command": list(command or []),
        "artifacts": [item for entry in entries for item in entry["files"]],
    }
    _write_report(project_dir, payload)
    _append_audit(project_dir, payload)
    return payload
