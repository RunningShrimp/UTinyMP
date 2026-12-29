"""llama.cpp 本地探测与 fail-closed 安装桩（OQ-01 / REQ-EXP-102）。

严格安全约束：
- 2026-12-26 实测访问 GitHub Releases API 返回 HTTP 403，无法核验官方 SHA-256；
  因此默认 RELEASE_MANIFEST 显式留空摘要并置 verified=False，fail-closed 退 EXIT_PREFLIGHT(10)。
- 已移除未经摘要核验的在线下载与解包实现，仅保留离线 FTFLOW_LLAMA_CPP_DIR / 缓存 / PATH 探测。
- 使用 importlib.util.find_spec("gguf") 无副作用探测依赖，绝不直接 import gguf。
"""

from __future__ import annotations

import importlib.util
import os
import platform
import re
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftflow.core import paths
from ftflow.core.errors import EXIT_APPROVAL, EXIT_PREFLIGHT, FtwError

ENV_LLAMA_CPP_DIR = "FTFLOW_LLAMA_CPP_DIR"
CONVERT_SCRIPT = "convert_hf_to_gguf.py"
QUANTIZE_BINARY = "llama-quantize"
IMATRIX_BINARY = "llama-imatrix"
MTMD_CLI_BINARY = "llama-mtmd-cli"
LLAMA_CLI_BINARY = "llama-cli"
CACHE_REL_ROOT = Path(paths.WORKSPACE_CACHE_DIR) / "tools" / "llama.cpp"
PINNED_TAG = "unverified-2026-12-26"
SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

OFFLINE_HINT = (
    "请先离线安装 llama.cpp 并设置环境变量 FTFLOW_LLAMA_CPP_DIR，"
    "或将 convert_hf_to_gguf.py 与 llama-quantize 加入 PATH"
)


@dataclass(frozen=True)
class ReleaseAsset:
    """llama.cpp 平台发布清单项（未核验时显式置空摘要与 verified=False）。"""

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


RELEASE_MANIFEST: dict[str, ReleaseAsset] = {
    key: ReleaseAsset(
        tag=PINNED_TAG,
        platform_key=key,
        archive_type="tar.gz" if key.startswith("linux-") else "zip",
    )
    for key in ("darwin-arm64", "linux-x86_64", "linux-arm64", "windows-x86_64")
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
        "download_available": False,
        "env_var": ENV_LLAMA_CPP_DIR,
        "offline_hint": OFFLINE_HINT,
        "cache_dir": str(root / CACHE_REL_ROOT / tag / platform_key),
    }


def install_llama_cpp(
    root: Path, *, options: InstallOptions | None = None
) -> dict[str, Any]:
    """在官方 SHA-256 清单录入核验前保持 fail-closed，指引离线安装。"""
    _ = root
    opts = options or InstallOptions()
    if not opts.confirm:
        raise FtwError(
            "安装 llama.cpp 需要显式确认",
            code=EXIT_APPROVAL,
            hint=f"请确认后传入 confirm=true，或直接设置 {ENV_LLAMA_CPP_DIR}",
        )
    raise FtwError(
        "llama.cpp 发布清单尚未录入经核验的 SHA-256 摘要，已拒绝自动下载（fail-closed）",
        code=EXIT_PREFLIGHT,
        hint=OFFLINE_HINT,
    )
