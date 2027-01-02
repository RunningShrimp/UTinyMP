"""llama.cpp 本地探测与 fail-closed 验证下载安装（OQ-01 / REQ-EXP-102）。

严格安全约束：
- 2026-12-29 已对照官方 GitHub Release API 核验 `ggml-org/llama.cpp` tag `b13801`
  （commit `2342220a621866a309498e003a894d5083ec8909`）各平台归档与 `b13801.tar.gz` 转换包
  （`convert_hf_to_gguf.py` + `conversion/` + `gguf-py/`）的官方 SHA-256 摘要；
  注意 `darwin-arm64` 在 `b13801` 为 `.tar.gz` 归档。
- 在线下载仅使用标准库，强制 HTTPS + 主机白名单（含重定向逐跳校验）、流式体积上限、
  常时 SHA-256 校验、防软链缓存校验及防穿越/软链/解压炸弹的安全解包，任一失败均
  fail-closed 退 EXIT_PREFLIGHT(10)。
- 使用 importlib.util.find_spec("gguf") 无副作用探测依赖，绝不直接 import gguf。
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import importlib.util
import io
import os
import platform
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from ftflow.core import paths
from ftflow.core.errors import EXIT_APPROVAL, EXIT_PREFLIGHT, FtwError

ENV_LLAMA_CPP_DIR = "FTFLOW_LLAMA_CPP_DIR"
CONVERT_SCRIPT = "convert_hf_to_gguf.py"
QUANTIZE_BINARY = "llama-quantize"
IMATRIX_BINARY = "llama-imatrix"
MTMD_CLI_BINARY = "llama-mtmd-cli"
LLAMA_CLI_BINARY = "llama-cli"
CACHE_REL_ROOT = Path(paths.WORKSPACE_CACHE_DIR) / "tools" / "llama.cpp"
PINNED_TAG = "b13801"
PINNED_COMMIT = "2342220a621866a309498e003a894d5083ec8909"
CONVERT_SCRIPT_URL = (
    f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{PINNED_TAG}.tar.gz"
)
CONVERT_SCRIPT_SHA256 = "2c68ea8fad33737e4bb2a857bad4309f1ec072fd55b8a5137f2ae5bd3dbbcd57"
SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_PATH_SEP_RE = re.compile(r"[\\/]+")
_SONAME_LINK_RE = re.compile(r"^lib[A-Za-z0-9._-]+\.(?:so(?:\.[0-9]+)*|dylib)$")
_MAX_SONAME_LINK_DEPTH = 8
_CONVERSION_BUNDLE_ENTRIES = frozenset({CONVERT_SCRIPT, "conversion", "gguf-py"})

ALLOWED_INITIAL_URL_PREFIXES = (
    "https://github.com/ggml-org/llama.cpp/",
    "https://raw.githubusercontent.com/ggml-org/llama.cpp/",
)
ALLOWED_REDIRECT_HOSTS = frozenset(
    {
        "github.com",
        "codeload.github.com",
        "raw.githubusercontent.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
REQUEST_TIMEOUT_SEC = 60
MAX_REDIRECTS = 5
FETCH_CHUNK_BYTES = 64 * 1024
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_SCRIPT_BYTES = 96 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 4096
MAX_SOURCE_ARCHIVE_MEMBERS = 16384
MAX_EXTRACTED_BYTES = 1024 * 1024 * 1024
_EXEC_MODE = 0o755
_FILE_MODE = 0o644
_NON_EXEC_SUFFIXES = (".dll", ".so", ".dylib", ".txt", ".md", ".json", ".yaml", ".yml")

OFFLINE_HINT = (
    "请先离线安装 llama.cpp 并设置环境变量 FTFLOW_LLAMA_CPP_DIR，"
    "或将 convert_hf_to_gguf.py 与 llama-quantize 加入 PATH"
)


@dataclass(frozen=True)
class ReleaseAsset:
    """llama.cpp 平台发布清单项（官方摘要核验通过后置 verified=True）。"""

    tag: str
    platform_key: str
    url: str = ""
    sha256: str = ""
    archive_type: str = "zip"
    convert_script_url: str = ""
    convert_script_sha256: str = ""
    verified: bool = False


@dataclass(frozen=True)
class InstallOptions:
    """安装入口参数对象。"""

    confirm: bool = False
    fetcher: Callable[[str, int], bytes] | None = None


def _verified_asset(
    platform_key: str, filename: str, sha256: str, archive_type: str
) -> ReleaseAsset:
    return ReleaseAsset(
        tag=PINNED_TAG,
        platform_key=platform_key,
        url=f"https://github.com/ggml-org/llama.cpp/releases/download/{PINNED_TAG}/{filename}",
        sha256=sha256,
        archive_type=archive_type,
        convert_script_url=CONVERT_SCRIPT_URL,
        convert_script_sha256=CONVERT_SCRIPT_SHA256,
        verified=True,
    )


RELEASE_MANIFEST: dict[str, ReleaseAsset] = {
    "darwin-arm64": _verified_asset(
        "darwin-arm64",
        "llama-b13801-bin-macos-arm64.tar.gz",
        "b528a0c51f007101cc419bc9141da0a6e1149ad2e063e29138359c977c344183",
        "tar.gz",
    ),
    "linux-x86_64": _verified_asset(
        "linux-x86_64",
        "llama-b13801-bin-ubuntu-x64.tar.gz",
        "55a4deab44cd11f9543c1f081e48155137dcc11d4a887116a86aa85b0e85b48f",
        "tar.gz",
    ),
    "linux-arm64": _verified_asset(
        "linux-arm64",
        "llama-b13801-bin-ubuntu-arm64.tar.gz",
        "de787e8dc48bbc6d9b8028c11e8655ee61226196d49beff1e78ab97c3df8e2d6",
        "tar.gz",
    ),
    "windows-x86_64": _verified_asset(
        "windows-x86_64",
        "llama-b13801-bin-win-cpu-x64.zip",
        "2623467740c065b615f2632c3a93070618eb891d316ddfc3dd1ebd5fb372f2e2",
        "zip",
    ),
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
    if system == "windows" and machine in ("x86_64", "amd64"):
        return "windows-x86_64"
    return f"{system}-{machine}"


def _has_bad_url_chars(url: str) -> bool:
    if not url or "\\" in url:
        return True
    return any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in url)


def _is_https_url_safe(url: str) -> urllib.parse.SplitResult | None:
    if _has_bad_url_chars(url):
        return None
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.username is not None or parsed.password is not None:
        return None
    if "@" in parsed.netloc:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port not in (None, 443) or not parsed.hostname:
        return None
    return parsed


def _is_valid_initial_url(url: str) -> bool:
    parsed = _is_https_url_safe(url)
    return parsed is not None and url.startswith(ALLOWED_INITIAL_URL_PREFIXES)


def _is_valid_redirect_url(url: str) -> bool:
    parsed = _is_https_url_safe(url)
    return parsed is not None and (parsed.hostname or "").lower() in ALLOWED_REDIRECT_HOSTS


def _is_safe_segment(value: str) -> bool:
    return bool(value and SEGMENT_RE.fullmatch(value) and value not in {".", ".."})


def _asset_ready_for_download(asset: ReleaseAsset | None) -> bool:
    if asset is None or asset.verified is not True:
        return False
    if not (_is_safe_segment(asset.tag) and _is_safe_segment(asset.platform_key)):
        return False
    if asset.archive_type not in {"tar.gz", "zip"}:
        return False
    if not (
        SHA256_HEX_RE.fullmatch(asset.sha256)
        and SHA256_HEX_RE.fullmatch(asset.convert_script_sha256)
    ):
        return False
    return _is_valid_initial_url(asset.url) and _is_valid_initial_url(asset.convert_script_url)


def _require_verified_asset(platform_key: str) -> ReleaseAsset:
    asset = RELEASE_MANIFEST.get(platform_key)
    if asset is None:
        raise FtwError(
            f"不支持的 llama.cpp 平台：{platform_key}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    if not asset.verified:
        raise FtwError(
            "llama.cpp 发布清单尚未录入经核验的 SHA-256 摘要，已拒绝自动下载（fail-closed）",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    if not _asset_ready_for_download(asset):
        raise FtwError(
            f"llama.cpp 发布清单项不合法或未通过白名单校验：{platform_key}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    return asset


def _assert_safe_cache_path(path: Path, root: Path) -> None:
    try:
        paths.assert_no_symlink_chain(path, root)
    except FtwError as exc:
        raise FtwError(
            f"llama.cpp 缓存路径存在符号链接或越界：{exc.message}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        ) from exc


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """仅允许跳转至 HTTPS 官方发布域名且限制最大跳数。"""

    def __init__(self) -> None:
        super().__init__()
        self.redirect_count = 0

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        self.redirect_count += 1
        if self.redirect_count > MAX_REDIRECTS:
            raise FtwError(
                f"llama.cpp 下载重定向超过上限（{MAX_REDIRECTS} 次）",
                code=EXIT_PREFLIGHT,
                hint=OFFLINE_HINT,
            )
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        if not _is_valid_redirect_url(resolved_url):
            raise FtwError(
                f"拒绝重定向至非白名单地址：{resolved_url}",
                code=EXIT_PREFLIGHT,
                hint=OFFLINE_HINT,
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


def _check_content_length(headers: Any, max_bytes: int) -> None:
    raw_len = headers.get("Content-Length") if headers is not None else None
    if raw_len is None:
        return
    text = str(raw_len).strip()
    if not (text and text.isascii() and text.isdigit()):
        raise FtwError(
            f"llama.cpp 响应 Content-Length 非法：{text!r}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    if int(text) > max_bytes:
        raise FtwError(
            f"llama.cpp 下载体积超限（{text} > {max_bytes} 字节）",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )


def _fetch_url_bytes(url: str, max_bytes: int) -> bytes:
    """流式拉取受白名单与体积上限约束的官方 HTTPS 资源。"""
    if not _is_valid_initial_url(url):
        raise FtwError(
            f"拒绝访问非白名单 llama.cpp 下载地址：{url}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(url, headers={"User-Agent": "ftflow/0.1"})
    try:
        with opener.open(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
            _check_content_length(getattr(resp, "headers", None), max_bytes)
            buf = bytearray()
            while True:
                chunk = resp.read(FETCH_CHUNK_BYTES)
                if not chunk:
                    break
                if len(buf) + len(chunk) > max_bytes:
                    raise FtwError(
                        f"llama.cpp 下载流体积超过上限（{max_bytes} 字节）",
                        code=EXIT_PREFLIGHT,
                        hint=OFFLINE_HINT,
                    )
                buf.extend(chunk)
            return bytes(buf)
    except FtwError:
        raise
    except (OSError, urllib.error.URLError, http.client.HTTPException, ValueError) as exc:
        raise FtwError(
            f"下载 llama.cpp 资源失败：{exc}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        ) from exc


def _verify_sha256(data: bytes, expected_hex: str, label: str) -> None:
    actual = hashlib.sha256(data).hexdigest()
    if not hmac.compare_digest(actual, expected_hex):
        raise FtwError(
            f"{label} SHA-256 校验失败：期望 {expected_hex}，实际 {actual}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )


def _safe_member_relpath(raw_name: str) -> Path | None:
    if "\x00" in raw_name or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_name):
        raise FtwError(f"归档条目路径含控制字符：{raw_name!r}", code=EXIT_PREFLIGHT)
    if raw_name.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(raw_name):
        raise FtwError(f"归档条目禁止绝对路径或盘符前缀：{raw_name}", code=EXIT_PREFLIGHT)
    segments = _PATH_SEP_RE.split(raw_name)
    if ".." in segments:
        raise FtwError(f"归档条目禁止目录穿越：{raw_name}", code=EXIT_PREFLIGHT)
    parts = [part for part in segments if part and part != "."]
    return Path(*parts) if parts else None


def _checked_stage_dest(stage_dir: Path, rel_path: Path) -> Path:
    dest = stage_dir / rel_path
    _assert_safe_cache_path(dest, stage_dir)
    if not dest.resolve().is_relative_to(stage_dir.resolve()):
        raise FtwError(f"归档条目越出临时目录：{rel_path.as_posix()}", code=EXIT_PREFLIGHT)
    return dest


def _copy_bounded_stream(src: IO[bytes], dest: Path, total_bytes: int) -> int:
    with dest.open("wb") as handle:
        while True:
            chunk = src.read(FETCH_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_EXTRACTED_BYTES:
                raise FtwError(
                    f"归档解压总体积超限（>{MAX_EXTRACTED_BYTES} 字节）",
                    code=EXIT_PREFLIGHT,
                    hint=OFFLINE_HINT,
                )
            handle.write(chunk)
    return total_bytes


def _is_executable_tool(filename: str) -> bool:
    lower = filename.lower()
    if lower == CONVERT_SCRIPT:
        return True
    return lower.startswith("llama-") and not lower.endswith(_NON_EXEC_SUFFIXES)


def _apply_safe_mode(dest: Path, *, executable: bool) -> None:
    if os.name == "posix":
        os.chmod(dest, _EXEC_MODE if executable else _FILE_MODE)


def _queue_soname_link(rel: Path, linkname: str, pending: dict[Path, str]) -> None:
    if (
        not _SONAME_LINK_RE.fullmatch(rel.name)
        or not _SONAME_LINK_RE.fullmatch(linkname)
        or ".." in rel.name
        or ".." in linkname
        or rel in pending
    ):
        raise FtwError(
            f"tar.gz 归档包含非法链接或特殊文件：{rel.as_posix()} -> {linkname}",
            code=EXIT_PREFLIGHT,
        )
    pending[rel] = linkname


def _resolve_soname_target(rel: Path, pending: dict[Path, str], stage_dir: Path) -> Path:
    current = rel
    visited: set[Path] = {current}
    for _ in range(_MAX_SONAME_LINK_DEPTH):
        target_name = pending[current]
        candidate = rel.parent / target_name
        if candidate in visited:
            raise FtwError(f"tar.gz SONAME 链接存在环：{rel.as_posix()}", code=EXIT_PREFLIGHT)
        if candidate in pending:
            visited.add(candidate)
            current = candidate
            continue
        target_dest = _checked_stage_dest(stage_dir, candidate)
        if target_dest.is_symlink() or not target_dest.is_file():
            raise FtwError(
                f"tar.gz SONAME 链接目标不存在或非法：{rel.as_posix()} -> {target_name}",
                code=EXIT_PREFLIGHT,
            )
        return target_dest
    raise FtwError(f"tar.gz SONAME 链接深度超限：{rel.as_posix()}", code=EXIT_PREFLIGHT)


def _materialize_soname_links(
    pending: dict[Path, str], stage_dir: Path, total_bytes: int
) -> int:
    # 将同目录 SONAME 链接物化为普通文件副本，避免落盘符号链接破坏跨平台与软链链校验。
    for rel in pending:
        dest = _checked_stage_dest(stage_dir, rel)
        if dest.exists() or dest.is_symlink():
            raise FtwError(
                f"tar.gz SONAME 链接目标位置已存在：{rel.as_posix()}",
                code=EXIT_PREFLIGHT,
            )
        target_dest = _resolve_soname_target(rel, pending, stage_dir)
        target_size = target_dest.stat().st_size
        if target_size < 0 or total_bytes + target_size > MAX_EXTRACTED_BYTES:
            raise FtwError("tar.gz 解压总体积超限", code=EXIT_PREFLIGHT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with target_dest.open("rb") as src:
            total_bytes = _copy_bounded_stream(src, dest, total_bytes)
        _apply_safe_mode(dest, executable=False)
    return total_bytes


def _extract_tar_member(
    tf: tarfile.TarFile, member: tarfile.TarInfo, stage_dir: Path, total_bytes: int
) -> int:
    rel = _safe_member_relpath(member.name)
    if rel is None:
        if member.isdir():
            return total_bytes
        raise FtwError(f"tar.gz 文件路径非法：{member.name!r}", code=EXIT_PREFLIGHT)
    dest = _checked_stage_dest(stage_dir, rel)
    if member.isdir():
        dest.mkdir(parents=True, exist_ok=True)
        return total_bytes
    if member.size < 0 or total_bytes + member.size > MAX_EXTRACTED_BYTES:
        raise FtwError("tar.gz 解压总体积超限", code=EXIT_PREFLIGHT)
    stream = tf.extractfile(member)
    if stream is None:
        raise FtwError(f"无法读取 tar.gz 条目：{member.name}", code=EXIT_PREFLIGHT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with stream:
        total_bytes = _copy_bounded_stream(stream, dest, total_bytes)
    _apply_safe_mode(dest, executable=bool(member.mode & 0o111) or _is_executable_tool(dest.name))
    return total_bytes


def _extract_tar_gz(archive_bytes: bytes, stage_dir: Path) -> None:
    total_bytes = 0
    pending_links: dict[Path, str] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
            for count, member in enumerate(tf, 1):
                if count > MAX_ARCHIVE_MEMBERS:
                    raise FtwError("tar.gz 归档条目数超限", code=EXIT_PREFLIGHT)
                if member.islnk() or member.isdev() or member.isfifo():
                    raise FtwError(
                        f"tar.gz 归档包含非法链接或特殊文件：{member.name}",
                        code=EXIT_PREFLIGHT,
                    )
                if member.issym():
                    rel = _safe_member_relpath(member.name)
                    if rel is None:
                        raise FtwError(f"tar.gz 文件路径非法：{member.name!r}", code=EXIT_PREFLIGHT)
                    _queue_soname_link(rel, member.linkname, pending_links)
                    continue
                if not (member.isdir() or member.isfile()):
                    raise FtwError(f"tar.gz 条目类型不受支持：{member.name}", code=EXIT_PREFLIGHT)
                total_bytes = _extract_tar_member(tf, member, stage_dir, total_bytes)
        if pending_links:
            _materialize_soname_links(pending_links, stage_dir, total_bytes)
    except FtwError:
        raise
    except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:
        raise FtwError(f"解压 tar.gz 失败：{exc}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT) from exc


def _extract_zip(archive_bytes: bytes, stage_dir: Path) -> None:
    total_bytes = 0
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r") as zf:
            for count, info in enumerate(zf.infolist(), 1):
                if count > MAX_ARCHIVE_MEMBERS:
                    raise FtwError("zip 归档条目数超限", code=EXIT_PREFLIGHT)
                unix_mode = info.external_attr >> 16
                if stat.S_ISLNK(unix_mode):
                    raise FtwError(
                        f"zip 归档包含非法符号链接：{info.filename}",
                        code=EXIT_PREFLIGHT,
                    )
                mode_type = stat.S_IFMT(unix_mode)
                if mode_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise FtwError(f"zip 归档包含特殊文件：{info.filename}", code=EXIT_PREFLIGHT)
                rel = _safe_member_relpath(info.filename)
                if info.is_dir():
                    if rel is not None:
                        _checked_stage_dest(stage_dir, rel).mkdir(parents=True, exist_ok=True)
                    continue
                if rel is None:
                    raise FtwError(f"zip 文件路径非法：{info.filename!r}", code=EXIT_PREFLIGHT)
                if info.file_size < 0 or total_bytes + info.file_size > MAX_EXTRACTED_BYTES:
                    raise FtwError("zip 解压总体积超限", code=EXIT_PREFLIGHT)
                dest = _checked_stage_dest(stage_dir, rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as stream:
                    total_bytes = _copy_bounded_stream(stream, dest, total_bytes)
                _apply_safe_mode(
                    dest, executable=bool(unix_mode & 0o111) or _is_executable_tool(dest.name)
                )
    except FtwError:
        raise
    except (zipfile.BadZipFile, OSError, EOFError, RuntimeError, ValueError) as exc:
        raise FtwError(f"解压 zip 失败：{exc}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT) from exc


def _flatten_single_wrapper_dir(stage_dir: Path) -> None:
    entries = list(stage_dir.iterdir())
    if len(entries) != 1 or not entries[0].is_dir():
        return
    wrapper = entries[0]
    if wrapper.name in {"bin", "build"}:
        return
    for item in list(wrapper.iterdir()):
        item.rename(stage_dir / item.name)
    wrapper.rmdir()


def _swap_stage_into_target(stage_dir: Path, target_dir: Path, root: Path) -> None:
    _assert_safe_cache_path(target_dir, root)
    backup_dir: Path | None = None
    try:
        if target_dir.exists():
            backup_dir = target_dir.parent / f".backup-{target_dir.name}-{stage_dir.name}"
            target_dir.rename(backup_dir)
        stage_dir.rename(target_dir)
    except OSError as exc:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            backup_dir.rename(target_dir)
        raise FtwError(
            f"原子替换 llama.cpp 缓存目录失败：{exc}",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        ) from exc
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def _tool_candidates(base: Path, tool_name: str) -> tuple[Path, ...]:
    names = [tool_name]
    if sys.platform == "win32" and not tool_name.lower().endswith((".py", ".exe")):
        names.append(f"{tool_name}.exe")
    candidates: list[Path] = []
    for name in names:
        candidates.extend((base / name, base / "build" / "bin" / name, base / "bin" / name))
    return tuple(candidates)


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
    if asset is not None and _is_safe_segment(asset.tag):
        tags.append(asset.tag)
    for child in sorted(cache_root.iterdir()):
        if child.name not in tags and _is_safe_segment(child.name):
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
    """查找 llama.cpp 工具：FTFLOW_LLAMA_CPP_DIR > 工作区缓存（拒软链） > PATH。"""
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


def _extract_bundle_member(
    tf: tarfile.TarFile, member: tarfile.TarInfo, stage_dir: Path, total_bytes: int
) -> int:
    rel = _safe_member_relpath(member.name)
    if rel is None:
        if member.isdir():
            return total_bytes
        raise FtwError(f"convert_script 归档路径非法：{member.name!r}", code=EXIT_PREFLIGHT)
    if len(rel.parts) < 2 or rel.parts[1] not in _CONVERSION_BUNDLE_ENTRIES:
        return total_bytes
    if member.issym() or member.islnk() or member.isdev() or member.isfifo():
        raise FtwError(
            f"convert_script 归档包含非法链接或特殊文件：{member.name}",
            code=EXIT_PREFLIGHT,
        )
    if not (member.isdir() or member.isfile()):
        raise FtwError(f"convert_script 归档条目类型不受支持：{member.name}", code=EXIT_PREFLIGHT)
    sub_rel = Path(*rel.parts[1:])
    dest = _checked_stage_dest(stage_dir, sub_rel)
    if member.isdir():
        dest.mkdir(parents=True, exist_ok=True)
        return total_bytes
    if member.size < 0 or total_bytes + member.size > MAX_EXTRACTED_BYTES:
        raise FtwError("convert_script 归档解压总体积超限", code=EXIT_PREFLIGHT)
    stream = tf.extractfile(member)
    if stream is None:
        raise FtwError(f"无法读取 convert_script 归档条目：{member.name}", code=EXIT_PREFLIGHT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with stream:
        total_bytes = _copy_bounded_stream(stream, dest, total_bytes)
    _apply_safe_mode(dest, executable=(sub_rel.as_posix() == CONVERT_SCRIPT))
    return total_bytes


def _extract_conversion_bundle_tar_gz(archive_bytes: bytes, stage_dir: Path) -> None:
    total_bytes = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
            for count, member in enumerate(tf, 1):
                if count > MAX_SOURCE_ARCHIVE_MEMBERS:
                    raise FtwError("convert_script 归档条目数超限", code=EXIT_PREFLIGHT)
                total_bytes = _extract_bundle_member(tf, member, stage_dir, total_bytes)
    except FtwError:
        raise
    except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:
        raise FtwError(
            f"解压 convert_script 归档失败：{exc}", code=EXIT_PREFLIGHT, hint=OFFLINE_HINT
        ) from exc
    for rel_str in (CONVERT_SCRIPT, "conversion/__init__.py", "gguf-py/gguf/__init__.py"):
        req = stage_dir / rel_str
        if req.is_symlink() or not req.is_file():
            raise FtwError(f"convert_script 归档缺少必要文件：{rel_str}", code=EXIT_PREFLIGHT)


def _safe_sibling_file(base: Path, *parts: str) -> bool:
    if base.is_symlink() or not base.is_dir():
        return False
    cur = base
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            return False
    return cur.is_file()


def _bundle_status(convert_path: Path | None) -> tuple[bool, bool]:
    if convert_path is None:
        return False, False
    parent = convert_path.parent
    conv_ok = _safe_sibling_file(parent, "conversion", "__init__.py")
    gguf_ok = _safe_sibling_file(parent, "gguf-py", "gguf", "__init__.py")
    return conv_ok, gguf_ok


def probe_status(root: Path) -> dict[str, Any]:
    """无副作用探测 llama.cpp 安装与清单核验状态（gguf 用 find_spec 或随包 gguf-py 探测）。"""
    platform_key = detect_platform_key()
    asset = RELEASE_MANIFEST.get(platform_key)
    convert_path = find_tool(CONVERT_SCRIPT, root=root)
    quantize_path = find_tool(QUANTIZE_BINARY, root=root)
    tag = asset.tag if asset is not None else PINNED_TAG
    ready = _asset_ready_for_download(asset)
    bundled_conversion_ok, bundled_gguf_ok = _bundle_status(convert_path)
    return {
        "installed": bool(convert_path and quantize_path),
        "convert_script": str(convert_path) if convert_path else None,
        "quantize_binary": str(quantize_path) if quantize_path else None,
        "gguf_python_available": importlib.util.find_spec("gguf") is not None or bundled_gguf_ok,
        "conversion_bundle_available": bundled_conversion_ok,
        "platform_key": platform_key,
        "pinned_tag": tag,
        "manifest_verified": ready,
        "download_available": ready,
        "env_var": ENV_LLAMA_CPP_DIR,
        "offline_hint": OFFLINE_HINT,
        "cache_dir": str(root / CACHE_REL_ROOT / tag / platform_key),
    }


def _fetch_verified_bytes(
    fetcher: Callable[[str, int], bytes], url: str, max_bytes: int, expected_sha256: str
) -> bytes:
    payload = fetcher(url, max_bytes)
    if len(payload) > max_bytes:
        raise FtwError(
            f"llama.cpp 下载体积超限（{len(payload)} > {max_bytes} 字节）",
            code=EXIT_PREFLIGHT,
            hint=OFFLINE_HINT,
        )
    _verify_sha256(payload, expected_sha256, url.rsplit("/", 1)[-1])
    return payload


def install_llama_cpp(
    root: Path, *, options: InstallOptions | None = None
) -> dict[str, Any]:
    """校验确认门与官方清单摘要后，下载并安全解包 llama.cpp 至工作区缓存。"""
    opts = options or InstallOptions()
    if not opts.confirm:
        raise FtwError(
            "安装 llama.cpp 需要显式确认",
            code=EXIT_APPROVAL,
            hint=f"请确认后传入 confirm=true，或直接设置 {ENV_LLAMA_CPP_DIR}",
        )
    asset = _require_verified_asset(detect_platform_key())
    tag_dir = root / CACHE_REL_ROOT / asset.tag
    target_dir = tag_dir / asset.platform_key
    _assert_safe_cache_path(target_dir, root)

    fetcher = opts.fetcher if opts.fetcher is not None else _fetch_url_bytes
    archive_bytes = _fetch_verified_bytes(fetcher, asset.url, MAX_ARCHIVE_BYTES, asset.sha256)
    script_bytes = _fetch_verified_bytes(
        fetcher, asset.convert_script_url, MAX_SCRIPT_BYTES, asset.convert_script_sha256
    )

    tag_dir.mkdir(parents=True, exist_ok=True)
    _assert_safe_cache_path(tag_dir, root)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".staging-{asset.platform_key}-", dir=tag_dir))
    try:
        if asset.archive_type == "tar.gz":
            _extract_tar_gz(archive_bytes, stage_dir)
        else:
            _extract_zip(archive_bytes, stage_dir)
        _flatten_single_wrapper_dir(stage_dir)
        if script_bytes.startswith(b"\x1f\x8b"):
            _extract_conversion_bundle_tar_gz(script_bytes, stage_dir)
        elif not asset.convert_script_url.endswith(".tar.gz") or opts.fetcher is not None:
            script_path = stage_dir / CONVERT_SCRIPT
            script_path.write_bytes(script_bytes)
            _apply_safe_mode(script_path, executable=True)
        else:
            raise FtwError("convert_script 归档格式非法", code=EXIT_PREFLIGHT)
        _swap_stage_into_target(stage_dir, target_dir, root)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return probe_status(root)
