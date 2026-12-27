"""llama.cpp 固定清单、安全解包与 fail-closed 安装器（OQ-01 / REQ-EXP-102）。

严格安全约束：
- 2026-12-26 实测本 VM 访问 GitHub Releases API 返回 HTTP 403，无法核验官方 SHA-256；
  因此默认 RELEASE_MANIFEST 显式留空摘要并置 verified=False，fail-closed 退 EXIT_PREFLIGHT(10)。
- 严禁编造 SHA-256 哈希；支持离线 FTFLOW_LLAMA_CPP_DIR 回退。
- 压缩包与 convert_hf_to_gguf.py 均执行手工逐跳 HTTPS 白名单重定向（<=5 跳）、体积上限、
  流式 SHA-256 核验与不匹配立即 unlink。
- 使用 importlib.util.find_spec("gguf") 无副作用探测依赖，绝不直接 import gguf。
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import importlib.util
import json
import os
import platform
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from ftflow.core import locks, paths, settings
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_PREFLIGHT, FtwError

ENV_LLAMA_CPP_DIR = "FTFLOW_LLAMA_CPP_DIR"
CONVERT_SCRIPT = "convert_hf_to_gguf.py"
QUANTIZE_BINARY = "llama-quantize"
QUANTIZE_BINARY_WIN = "llama-quantize.exe"
EXECUTABLE_NAMES = frozenset({QUANTIZE_BINARY, QUANTIZE_BINARY_WIN})

CACHE_REL_ROOT = Path(paths.WORKSPACE_CACHE_DIR) / "tools" / "llama.cpp"
AUDIT_REL_PATH = Path("agent") / "audit" / "llama_cpp.jsonl"
PINNED_TAG = "unverified-2026-12-26"
INSTALL_LOCK_NAME = "llama-cpp-install"

ALLOWED_HOSTS = frozenset(
    {"github.com", "objects.githubusercontent.com", "raw.githubusercontent.com"}
)
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
MAX_REDIRECTS = 5
MAX_ENTRY_BYTES = 256 * 1024 * 1024
MAX_ARCHIVE_TOTAL_BYTES = 512 * 1024 * 1024
MAX_SCRIPT_BYTES = 16 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 1000
STREAM_CHUNK_BYTES = 64 * 1024
DOWNLOAD_TIMEOUT_S = 60.0
EXEC_MODE = 0o755
FILE_MODE = 0o644

SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

OFFLINE_HINT = (
    "请先安装 llama.cpp 并设置环境变量 FTFLOW_LLAMA_CPP_DIR，"
    "或在清单中填入经官方核验的 SHA-256 摘要"
)

Downloader = Callable[[str], Any]


@dataclass(frozen=True)
class ReleaseAsset:
    """固定版本的 llama.cpp 发布资产描述符（未核验时显式置空摘要与 verified=False）。"""

    tag: str
    platform_key: str
    url: str
    sha256: str
    archive_type: str
    convert_script_url: str
    convert_script_sha256: str
    verified: bool = False


@dataclass(frozen=True)
class InstallOptions:
    """按需安装参数对象（保持 install_llama_cpp 参数简洁）。"""

    confirm: bool = False
    downloader: Downloader | None = None
    manifest_override: ReleaseAsset | None = None


@dataclass
class _ExtractState:
    total_bytes: int = 0
    members: int = 0
    seen: set[str] = field(default_factory=set)
    seen_dirs: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _DownloadSpec:
    expected_sha256: str
    max_bytes: int
    downloader: Downloader | None


# 2026-12-26 实测本 VM 请求 api.github.com 返回 HTTP 403，无法核验官方发布包 SHA-256；
# 严禁编造哈希，此处显式留空摘要并 fail-closed。
RELEASE_MANIFEST: dict[str, ReleaseAsset] = {
    key: ReleaseAsset(
        tag=PINNED_TAG,
        platform_key=key,
        url="",
        sha256="",
        archive_type="tar.gz" if key.startswith("linux-") else "zip",
        convert_script_url="",
        convert_script_sha256="",
        verified=False,
    )
    for key in ("darwin-arm64", "linux-x86_64", "linux-arm64")
}


def detect_platform_key() -> str:
    """映射当前宿主 OS/架构为清单平台键。"""
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "darwin" and machine == "arm64":
        return "darwin-arm64"
    if system == "linux" and machine in ("x86_64", "amd64"):
        return "linux-x86_64"
    if system == "linux" and machine in ("aarch64", "arm64"):
        return "linux-arm64"
    return f"{system}-{machine}"


def _validate_segment(value: str, label: str) -> str:
    if not value or value in {".", ".."} or not SEGMENT_RE.fullmatch(value):
        raise FtwError(f"非法的 {label}：{value!r}", code=EXIT_CONFIG, hint=OFFLINE_HINT)
    return value


def _validate_https_url(url: str) -> str:
    if not url or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise FtwError("下载地址为空或含非法控制字符", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT)
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise FtwError(f"非法的下载地址：{url}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT) from exc
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https":
        raise FtwError(f"仅允许 HTTPS 下载地址：{url}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT)
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
        or "#" in url
    ):
        raise FtwError(
            "下载地址禁止包含 userinfo 或 fragment", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT
        )
    if port not in (None, 443):
        raise FtwError("下载地址仅允许默认 HTTPS 端口 443", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT)
    if host not in ALLOWED_HOSTS:
        raise FtwError(
            f"下载主机不在白名单内：{host or '(空)'}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    return url


def _is_asset_verified(asset: ReleaseAsset | None) -> bool:
    if asset is None or not asset.verified:
        return False
    return bool(
        asset.url
        and asset.convert_script_url
        and SHA256_RE.fullmatch(asset.sha256)
        and SHA256_RE.fullmatch(asset.convert_script_sha256)
    )


def _validate_manifest_asset(asset: ReleaseAsset) -> None:
    _validate_segment(asset.tag, "tag")
    _validate_segment(asset.platform_key, "platform_key")
    if not _is_asset_verified(asset):
        raise FtwError(
            "llama.cpp 发布清单未核验 SHA-256 摘要，已拒绝自动下载（fail-closed）",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    _validate_https_url(asset.url)
    _validate_https_url(asset.convert_script_url)


def _validate_member_path(raw_name: str) -> Path | None:
    if not raw_name or "\x00" in raw_name or "\\" in raw_name:
        raise FtwError(f"压缩包包含非法路径：{raw_name!r}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT)
    if raw_name.startswith("/") or DRIVE_PREFIX_RE.match(raw_name):
        raise FtwError(
            f"压缩包包含绝对或盘符路径：{raw_name!r}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT
        )
    posix = PurePosixPath(raw_name)
    if posix.is_absolute() or ".." in posix.parts or ".." in raw_name.split("/"):
        raise FtwError(f"压缩包包含路径穿越：{raw_name!r}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT)
    parts = tuple(part for part in posix.parts if part not in ("", "."))
    if not parts:
        return None
    return Path(*parts)


def _bump_member(state: _ExtractState) -> None:
    state.members += 1
    if state.members > MAX_ARCHIVE_MEMBERS:
        raise FtwError(
            f"压缩包成员数超过上限 {MAX_ARCHIVE_MEMBERS}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )


def _stream_to_file(src: Any, dest: Path, state: _ExtractState, mode: int) -> None:
    entry_bytes = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dest.open("wb") as out:
            while chunk := src.read(STREAM_CHUNK_BYTES):
                entry_bytes += len(chunk)
                state.total_bytes += len(chunk)
                if entry_bytes > MAX_ENTRY_BYTES:
                    raise FtwError(
                        f"压缩包单文件解压大小超过上限 {MAX_ENTRY_BYTES}",
                        code=EXIT_PREFLIGHT,
                        hint=OFFLINE_HINT,
                    )
                if state.total_bytes > MAX_ARCHIVE_TOTAL_BYTES:
                    raise FtwError(
                        f"压缩包累计解压大小超过上限 {MAX_ARCHIVE_TOTAL_BYTES}",
                        code=EXIT_PREFLIGHT,
                        hint=OFFLINE_HINT,
                    )
                out.write(chunk)
        os.chmod(dest, mode)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


def _register_entry(rel: Path, *, is_dir: bool, state: _ExtractState) -> None:
    key = rel.as_posix().casefold()
    if key in state.seen or (not is_dir and key in state.seen_dirs):
        raise FtwError(
            f"压缩包包含重复或大小写冲突路径：{rel.as_posix()}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    for parent in rel.parents:
        if parent == Path("."):
            continue
        parent_key = parent.as_posix().casefold()
        if parent_key in state.seen:
            raise FtwError(
                f"压缩包包含文件/目录冲突路径：{rel.as_posix()}",
                code=EXIT_PREFLIGHT,
                hint=OFFLINE_HINT,
            )
        state.seen_dirs.add(parent_key)
    (state.seen_dirs if is_dir else state.seen).add(key)


def _extract_zip_member(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest_dir: Path, state: _ExtractState
) -> Path | None:
    _bump_member(state)
    mode = info.external_attr >> 16
    file_type = stat.S_IFMT(mode)
    if stat.S_ISLNK(mode):
        raise FtwError(
            f"压缩包禁止符号链接：{info.filename}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT
        )
    if file_type != 0 and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
        raise FtwError(
            f"压缩包禁止特殊文件类型：{info.filename}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT
        )
    rel = _validate_member_path(info.filename)
    if rel is None:
        return None
    target = paths.assert_no_symlink_chain(dest_dir / rel, dest_dir)
    is_dir = info.is_dir() or stat.S_ISDIR(mode)
    _register_entry(rel, is_dir=is_dir, state=state)
    if is_dir:
        target.mkdir(parents=True, exist_ok=True)
        return None
    if info.file_size > MAX_ENTRY_BYTES:
        raise FtwError(
            f"压缩包单文件大小超过上限 {MAX_ENTRY_BYTES}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    target_mode = EXEC_MODE if target.name in EXECUTABLE_NAMES else FILE_MODE
    with zf.open(info, "r") as src:
        _stream_to_file(src, target, state, target_mode)
    return target


def _extract_tar_member(
    tf: tarfile.TarFile, member: tarfile.TarInfo, dest_dir: Path, state: _ExtractState
) -> Path | None:
    _bump_member(state)
    if (
        member.issym()
        or member.islnk()
        or member.isdev()
        or member.ischr()
        or member.isblk()
        or member.isfifo()
    ):
        raise FtwError(
            f"压缩包禁止链接或特殊文件：{member.name}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT
        )
    if not (member.isdir() or member.isreg()):
        raise FtwError(
            f"压缩包禁止未知成员类型：{member.name}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT
        )
    rel = _validate_member_path(member.name)
    if rel is None:
        return None
    target = paths.assert_no_symlink_chain(dest_dir / rel, dest_dir)
    is_dir = member.isdir()
    _register_entry(rel, is_dir=is_dir, state=state)
    if is_dir:
        target.mkdir(parents=True, exist_ok=True)
        return None
    if member.size > MAX_ENTRY_BYTES:
        raise FtwError(
            f"压缩包单文件大小超过上限 {MAX_ENTRY_BYTES}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    src = tf.extractfile(member)
    if src is None:
        raise FtwError(f"无法读取压缩包成员：{member.name}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT)
    target_mode = EXEC_MODE if target.name in EXECUTABLE_NAMES else FILE_MODE
    with src:
        _stream_to_file(src, target, state, target_mode)
    return target


def _extract_zip(archive_path: Path, dest_dir: Path, state: _ExtractState) -> list[Path]:
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            written = _extract_zip_member(zf, info, dest_dir, state)
            if written is not None:
                extracted.append(written)
    return extracted


def _extract_tar(archive_path: Path, dest_dir: Path, state: _ExtractState) -> list[Path]:
    extracted: list[Path] = []
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf:
            written = _extract_tar_member(tf, member, dest_dir, state)
            if written is not None:
                extracted.append(written)
    return extracted


def safe_extract_archive(archive_path: Path, dest_dir: Path) -> list[Path]:
    """安全解压 ZIP/Tar 压缩包，拦截穿越、软硬链、特殊位并强制实读体积与成员上限。"""
    if dest_dir.is_symlink():
        raise FtwError(f"拒绝符号链接解压目标：{dest_dir}", code=EXIT_CONFIG, hint=OFFLINE_HINT)
    dest_dir.mkdir(parents=True, exist_ok=True)
    state = _ExtractState()
    lower = archive_path.name.lower()
    if lower.endswith(".zip") or zipfile.is_zipfile(archive_path):
        return _extract_zip(archive_path, dest_dir, state)
    if lower.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        return _extract_tar(archive_path, dest_dir, state)
    raise FtwError(
        f"不支持的压缩包格式：{archive_path.name}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT
    )


@contextlib.contextmanager
def _open_download_stream(url: str, downloader: Downloader | None) -> Any:
    if downloader is not None:
        resp = downloader(url)
        if hasattr(resp, "__enter__") and hasattr(resp, "__exit__"):
            with resp as managed:
                yield managed
            return
        yield resp
        return
    with httpx.Client(
        follow_redirects=False, timeout=DOWNLOAD_TIMEOUT_S, trust_env=False
    ) as client:
        with client.stream("GET", url) as resp:
            yield resp


def _stream_verified_response(resp: Any, dest_path: Path, spec: _DownloadSpec) -> None:
    cl_raw = resp.headers.get("content-length") or resp.headers.get("Content-Length")
    if cl_raw is not None:
        try:
            if int(cl_raw) > spec.max_bytes:
                raise FtwError(
                    f"下载文件大小超过上限 {spec.max_bytes}",
                    code=EXIT_PREFLIGHT,
                    hint=OFFLINE_HINT,
                )
        except ValueError:
            pass
    digest = hashlib.sha256()
    received = 0
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dest_path.open("wb") as handle:
            for chunk in resp.iter_bytes(chunk_size=STREAM_CHUNK_BYTES):
                received += len(chunk)
                if received > spec.max_bytes:
                    raise FtwError(
                        f"下载流实际大小超过上限 {spec.max_bytes}",
                        code=EXIT_PREFLIGHT,
                        hint=OFFLINE_HINT,
                    )
                digest.update(chunk)
                handle.write(chunk)
        actual = digest.hexdigest()
        if not hmac.compare_digest(actual, spec.expected_sha256):
            raise FtwError(
                "下载文件 SHA-256 校验失败，已删除临时文件",
                code=EXIT_PREFLIGHT,
                hint=OFFLINE_HINT,
            )
    except BaseException:
        dest_path.unlink(missing_ok=True)
        raise


def _download_verified_file(url: str, dest_path: Path, spec: _DownloadSpec) -> None:
    current = url
    for hops in range(MAX_REDIRECTS + 1):
        _validate_https_url(current)
        with _open_download_stream(current, spec.downloader) as resp:
            status = int(resp.status_code)
            if status in REDIRECT_STATUSES:
                if hops >= MAX_REDIRECTS:
                    raise FtwError(
                        f"下载重定向超过上限 {MAX_REDIRECTS} 跳",
                        code=EXIT_PREFLIGHT,
                        hint=OFFLINE_HINT,
                    )
                location = str(
                    resp.headers.get("location") or resp.headers.get("Location") or ""
                ).strip()
                if not location:
                    raise FtwError(
                        "重定向响应缺少 Location 头", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT
                    )
                current = urljoin(current, location)
                continue
            if status != 200:
                raise FtwError(
                    f"下载失败（HTTP {status}）",
                    code=EXIT_PREFLIGHT,
                    hint=OFFLINE_HINT,
                )
            _stream_verified_response(resp, dest_path, spec)
            return


def _swap_directory(staging_final: Path, target_dir: Path) -> None:
    backup: Path | None = None
    if target_dir.exists() or target_dir.is_symlink():
        backup = target_dir.parent / f".backup-{os.getpid()}-{os.urandom(4).hex()}"
        os.replace(target_dir, backup)
    try:
        os.replace(staging_final, target_dir)
    except BaseException:
        if (
            backup is not None
            and (backup.exists() or backup.is_symlink())
            and not (target_dir.exists() or target_dir.is_symlink())
        ):
            os.replace(backup, target_dir)
        raise
    if backup is not None:
        if backup.is_symlink() or not backup.is_dir():
            backup.unlink(missing_ok=True)
        else:
            shutil.rmtree(backup, ignore_errors=True)


def _append_install_audit(root: Path, asset: ReleaseAsset) -> None:
    audit_path = root / AUDIT_REL_PATH
    paths.assert_no_symlink_chain(audit_path, root)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "action": "llama_cpp.install",
        "tag": asset.tag,
        "platform_key": asset.platform_key,
        "sha256": asset.sha256,
        "convert_script_sha256": asset.convert_script_sha256,
    }
    with audit_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _stage_and_commit(
    root: Path, asset: ReleaseAsset, target_dir: Path, downloader: Downloader | None
) -> None:
    tag_dir = target_dir.parent
    tag_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=tag_dir))
    try:
        suffix = ".zip" if asset.archive_type == "zip" else ".tar.gz"
        archive_path = staging / f"llama-cpp{suffix}"
        final_dir = staging / "final"
        _download_verified_file(
            asset.url,
            archive_path,
            _DownloadSpec(asset.sha256, MAX_ENTRY_BYTES, downloader),
        )
        safe_extract_archive(archive_path, final_dir)
        archive_path.unlink(missing_ok=True)
        script_path = final_dir / CONVERT_SCRIPT
        _download_verified_file(
            asset.convert_script_url,
            script_path,
            _DownloadSpec(asset.convert_script_sha256, MAX_SCRIPT_BYTES, downloader),
        )
        os.chmod(script_path, FILE_MODE)
        paths.assert_no_symlink_chain(target_dir, root)
        _swap_directory(final_dir, target_dir)
        _append_install_audit(root, asset)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def install_llama_cpp(
    root: Path, *, options: InstallOptions | None = None
) -> dict[str, Any]:
    """在显式确认与清单核验通过后，原子安装 llama.cpp 工具至工作区缓存。"""
    opts = options or InstallOptions()
    if not opts.confirm:
        raise FtwError(
            "下载 llama.cpp 需要显式确认",
            code=EXIT_APPROVAL,
            hint="请确认后传入 confirm=true 重试，或配置 FTFLOW_LLAMA_CPP_DIR",
        )
    platform_key = detect_platform_key()
    asset = opts.manifest_override or RELEASE_MANIFEST.get(platform_key)
    if asset is None:
        raise FtwError(
            f"当前平台 {platform_key} 暂无预编译清单",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    _validate_manifest_asset(asset)
    target_dir = root / CACHE_REL_ROOT / asset.tag / asset.platform_key
    paths.assert_no_symlink_chain(target_dir, root)
    secret_values = settings.secret_values_for_scrub(root)
    try:
        with locks.acquire(root, (INSTALL_LOCK_NAME,)):
            paths.assert_no_symlink_chain(target_dir, root)
            _stage_and_commit(root, asset, target_dir, opts.downloader)
    except FtwError:
        raise
    except (OSError, httpx.HTTPError) as exc:
        detail = settings.scrub_secrets(str(exc), secret_values)
        raise FtwError(
            f"安装 llama.cpp 失败：{detail}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        ) from exc
    return {
        "ok": True,
        "installed": True,
        "tag": asset.tag,
        "platform_key": asset.platform_key,
        "cache_dir": str(target_dir),
        "status": probe_status(root),
    }


def _tool_candidates(base: Path, tool_name: str) -> tuple[Path, Path, Path]:
    return (
        base / tool_name,
        base / "build" / "bin" / tool_name,
        base / "bin" / tool_name,
    )


def _find_in_env(tool_name: str) -> Path | None:
    base_env = os.environ.get(ENV_LLAMA_CPP_DIR)
    if not base_env:
        return None
    base = Path(base_env).expanduser()
    for candidate in _tool_candidates(base, tool_name):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _find_in_cache(root: Path, tool_name: str) -> Path | None:
    platform_key = detect_platform_key()
    cache_root = root / CACHE_REL_ROOT
    if not cache_root.is_dir() or cache_root.is_symlink():
        return None
    try:
        paths.assert_no_symlink_chain(cache_root, root)
    except FtwError:
        return None
    asset = RELEASE_MANIFEST.get(platform_key)
    tags: list[str] = []
    if asset is not None and SEGMENT_RE.fullmatch(asset.tag):
        tags.append(asset.tag)
    for child in sorted(cache_root.iterdir()):
        if (
            child.name not in tags
            and SEGMENT_RE.fullmatch(child.name)
            and child.name not in {".", ".."}
        ):
            tags.append(child.name)
    for tag in tags:
        base = cache_root / tag / platform_key
        for candidate in _tool_candidates(base, tool_name):
            try:
                resolved = paths.assert_no_symlink_chain(candidate, root)
            except FtwError:
                continue
            if resolved.is_file():
                return resolved
    return None


def find_tool(
    tool_name: str,
    *,
    root: Path | None = None,
    which: Callable[[str], str | None] | None = None,
) -> Path | None:
    """查找 llama.cpp 工具：FTFLOW_LLAMA_CPP_DIR > 已验证工作区缓存 > PATH。"""
    from_env = _find_in_env(tool_name)
    if from_env is not None:
        return from_env
    if root is not None:
        from_cache = _find_in_cache(root, tool_name)
        if from_cache is not None:
            return from_cache
    finder = which if which is not None else shutil.which
    found = finder(tool_name)
    return Path(found).resolve() if found else None


def probe_status(root: Path) -> dict[str, Any]:
    """无副作用探测 llama.cpp 安装与清单核验状态（gguf 用 find_spec 探测）。"""
    platform_key = detect_platform_key()
    asset = RELEASE_MANIFEST.get(platform_key)
    convert_path = find_tool(CONVERT_SCRIPT, root=root)
    quantize_path = find_tool(QUANTIZE_BINARY, root=root)
    tag = asset.tag if asset is not None else PINNED_TAG
    return {
        "installed": bool(convert_path and quantize_path),
        "convert_script": str(convert_path) if convert_path else None,
        "quantize_binary": str(quantize_path) if quantize_path else None,
        "gguf_python_available": importlib.util.find_spec("gguf") is not None,
        "platform_key": platform_key,
        "pinned_tag": tag,
        "manifest_verified": bool(asset and asset.verified),
        "download_available": _is_asset_verified(asset),
        "env_var": ENV_LLAMA_CPP_DIR,
        "offline_hint": OFFLINE_HINT,
        "cache_dir": str(root / CACHE_REL_ROOT / tag / platform_key),
    }
