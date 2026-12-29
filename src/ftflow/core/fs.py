"""原子文件写入、校验和、无符号链接目录统计与打包资源定位（叶模块）。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from ftflow.core.errors import EXIT_CONFIG, FtwError

DEFAULT_HASH_CHUNK_BYTES = 65536
_FORBIDDEN_ASSET_CHARS = ("/", "\\", "\x00")


def atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = None) -> None:
    """原子写入字节内容（拒绝目标符号链接，mkstemp + fsync + 可选 chmod + replace）。"""
    if path.is_symlink():
        raise FtwError(f"{path.name} 不能是符号链接", code=EXIT_CONFIG)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, content: str, *, mode: int | None = None) -> None:
    """原子写入 UTF-8 文本内容。"""
    atomic_write_bytes(path, content.encode("utf-8"), mode=mode)


def atomic_write_json(
    path: Path, payload: Any, *, indent: int = 2, mode: int | None = None
) -> None:
    """原子写入 UTF-8 JSON 文件（保留非 ASCII 字符并附加尾换行）。"""
    encoded = json.dumps(payload, ensure_ascii=False, indent=indent) + "\n"
    atomic_write_text(path, encoded, mode=mode)


def sha256_file(path: Path, *, chunk_size: int = DEFAULT_HASH_CHUNK_BYTES) -> str:
    """流式计算文件的 SHA-256 十六进制摘要。"""
    if chunk_size <= 0:
        raise FtwError("chunk_size 必须为正整数", code=EXIT_CONFIG)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def dir_bytes(path: Path) -> int:
    """统计目录树普通文件字节总数；绝不跟随符号链接（目录自身是软链则返回 0）。"""
    if path.is_symlink() or not path.exists():
        return 0
    if not path.is_dir():
        try:
            st = path.lstat()
        except OSError:
            return 0
        return st.st_size
    total = 0
    stack: list[Path] = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def package_asset_dir(kind: str) -> Path:
    """定位随 wheel 打包的内置资源目录，开发态回退到仓库根目录。"""
    if (
        not kind
        or kind in (".", "..")
        or ".." in kind
        or any(ch in kind for ch in _FORBIDDEN_ASSET_CHARS)
    ):
        raise FtwError(f"非法的资源目录名：{kind!r}", code=EXIT_CONFIG)
    module_path = Path(__file__).resolve()
    packaged = module_path.parents[1] / "assets" / kind
    if packaged.is_dir() and not packaged.is_symlink():
        return packaged
    checkout = module_path.parents[3] / kind
    if checkout.is_dir() and not checkout.is_symlink():
        return checkout
    raise FtwError(
        f"找不到内置资源目录：{kind}",
        code=EXIT_CONFIG,
        hint="请确认 ftflow 已完整安装，或在源码仓库内运行",
    )
