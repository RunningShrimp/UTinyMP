"""Prepare and verify the bundled Python runtime for Tauri 2 desktop builds.

Pure Python stdlib CLI (zero third-party deps, zero shell=True, no PyInstaller).
Supports staging a `python-build-standalone` archive + wheel into a uv-managed
environment, copying `web/dist`, writing `runtime-manifest.json`, and verifying
staged layouts with `--verify`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

MANIFEST_NAME = "runtime-manifest.json"
SCHEMA_VERSION = "ftflow-desktop-runtime/1"
FORBIDDEN_MARKERS = ("pyinstaller", "--onefile", "_meipass")
HASH_CHUNK_BYTES = 65536
MIN_PY_EXTRACT_MEMBERS = 1
MAX_ARCHIVE_MEMBERS = 200_000
MAX_SINGLE_FILE_BYTES = 256 * 1024 * 1024
MAX_TOTAL_EXTRACTED_BYTES = 2 * 1024 * 1024 * 1024
WIN_DRIVE_PREFIX_LEN = 2


@dataclass(frozen=True)
class PrepareConfig:
    """Bundled runtime preparation options (keeps helpers <= 5 parameters)."""

    target_dir: Path
    web_dist: Path | None
    python_archive: Path | None
    wheel: Path | None
    sha256: str | None
    manifest_path: Path
    dry_run: bool


def _fail(message: str) -> None:
    raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest using bounded chunk reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_archive_sha256(archive_path: Path, expected_sha256: str | None) -> str:
    """Hash archive and enforce expected SHA-256 when provided."""
    actual = sha256_file(archive_path)
    if expected_sha256 is not None:
        normalized = expected_sha256.strip().lower()
        if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
            _fail(f"非法 SHA-256 摘要格式：{expected_sha256!r}")
        if actual != normalized:
            _fail(f"归档 SHA-256 不匹配：期望 {normalized}，实际 {actual}")
    return actual


def _is_safe_member_name(raw_name: str) -> bool:
    """Reject absolute paths, Windows drives, backslashes, null bytes, and `..`."""
    if not raw_name or "\x00" in raw_name or "\\" in raw_name:
        return False
    if raw_name.startswith("/"):
        return False
    if len(raw_name) >= WIN_DRIVE_PREFIX_LEN and raw_name[0].isalpha() and raw_name[1] == ":":
        return False
    parts = PurePosixPath(raw_name).parts
    return bool(parts) and all(part not in ("..", "") for part in parts)


def _check_resolved_inside(dest_root: Path, rel_name: str) -> Path:
    if not _is_safe_member_name(rel_name):
        _fail(f"拒绝不安全归档成员路径：{rel_name!r}")
    root_resolved = dest_root.resolve()
    target = (root_resolved / rel_name).resolve()
    if target != root_resolved and not target.is_relative_to(root_resolved):
        _fail(f"归档成员越出目标目录：{rel_name!r}")
    return target


def _check_declared_size(declared_size: int, total_bytes: int, member_name: str) -> None:
    if declared_size < 0 or declared_size > MAX_SINGLE_FILE_BYTES:
        raise ValueError(f"归档成员声明体积超限或非法：{member_name!r} ({declared_size})")
    if total_bytes + declared_size > MAX_TOTAL_EXTRACTED_BYTES:
        raise ValueError(f"归档累计解压体积超过上限 {MAX_TOTAL_EXTRACTED_BYTES} 字节")


def _copy_bounded(
    src: IO[bytes],
    out: IO[bytes],
    single_limit: int,
    total_remaining: int,
) -> int:
    written = 0
    limit = min(single_limit, total_remaining)
    while chunk := src.read(min(HASH_CHUNK_BYTES, max(1, limit - written + 1))):
        written += len(chunk)
        if written > single_limit:
            raise ValueError(f"归档单文件实际解压体积超过上限 {single_limit} 字节")
        if written > total_remaining:
            raise ValueError(f"归档累计实际解压体积超过上限 {MAX_TOTAL_EXTRACTED_BYTES} 字节")
        out.write(chunk)
    return written


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> int:
    """Safely extract tar archive (rejects links, devices, traversal, and zip bombs)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    total_bytes = 0
    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        if len(members) > MAX_ARCHIVE_MEMBERS:
            _fail(f"tar 归档条目超过上限 {MAX_ARCHIVE_MEMBERS}")
        for member in members:
            if member.issym() or member.islnk() or member.isdev():
                _fail(f"拒绝归档中的链接或设备文件：{member.name!r}")
            target = _check_resolved_inside(dest_dir, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            _check_declared_size(member.size, total_bytes, member.name)
            src = tf.extractfile(member)
            if src is None:
                continue
            if target.is_symlink():
                raise ValueError(f"拒绝写入符号链接目标：{target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with src, target.open("wb") as out:
                total_bytes += _copy_bounded(
                    src, out, MAX_SINGLE_FILE_BYTES, MAX_TOTAL_EXTRACTED_BYTES - total_bytes
                )
            if member.mode & 0o111:
                os.chmod(target, 0o755)
            count += 1
    return count


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> int:
    """Safely extract zip archive (rejects symlinks, traversal, and zip bombs)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    total_bytes = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ARCHIVE_MEMBERS:
            _fail(f"zip 归档条目超过上限 {MAX_ARCHIVE_MEMBERS}")
        for info in infos:
            mode = info.external_attr >> 16
            if (mode & 0o170000) == 0o120000:
                _fail(f"拒绝 zip 中的符号链接：{info.filename!r}")
            target = _check_resolved_inside(dest_dir, info.filename)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            _check_declared_size(info.file_size, total_bytes, info.filename)
            if target.is_symlink():
                raise ValueError(f"拒绝写入符号链接目标：{target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                total_bytes += _copy_bounded(
                    src, out, MAX_SINGLE_FILE_BYTES, MAX_TOTAL_EXTRACTED_BYTES - total_bytes
                )
            count += 1
    return count


def extract_python_archive(archive_path: Path, dest_dir: Path) -> int:
    """Dispatch safe extraction for `.zip` or stdlib-supported `.tar*` archives."""
    lower = archive_path.name.lower()
    if lower.endswith(".zip"):
        count = _safe_extract_zip(archive_path, dest_dir)
    elif lower.endswith((".tar", ".tar.gz", ".tgz", ".tar.xz", ".tar.bz2")):
        count = _safe_extract_tar(archive_path, dest_dir)
    else:
        _fail(f"不支持的 Python 归档格式：{archive_path.name}")
        return 0
    if count < MIN_PY_EXTRACT_MEMBERS:
        _fail(f"Python 归档为空：{archive_path.name}")
    return count


def _find_staged_python(runtime_dir: Path) -> Path | None:
    candidates = [
        runtime_dir / "python" / "bin" / "python3",
        runtime_dir / "python" / "python.exe",
        runtime_dir / "bin" / "python3",
        runtime_dir / "python.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _reject_pyinstaller_text(text: str, label: str) -> None:
    lowered = text.lower()
    for marker in FORBIDDEN_MARKERS:
        if marker in lowered:
            _fail(f"检测到禁止的 PyInstaller 痕迹（{marker}）：{label}")


def _install_wheel_with_uv(python_bin: Path, wheel_path: Path, venv_dir: Path) -> None:
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        _fail("未找到 uv 可执行文件，无法创建托管 Python 虚拟环境")
        return
    subprocess.run(
        [uv_bin, "venv", "--python", str(python_bin), str(venv_dir)],
        check=True,
    )
    venv_py = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run(
        [uv_bin, "pip", "install", "--python", str(venv_py), str(wheel_path)],
        check=True,
    )


def _copy_web_dist(web_dist: Path, dest_dir: Path) -> int:
    if not web_dist.is_dir():
        _fail(f"web_dist 目录不存在：{web_dist}")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(web_dist, dest_dir)
    return sum(1 for item in dest_dir.rglob("*") if item.is_file())


def build_manifest(cfg: PrepareConfig, archive_sha: str | None, file_count: int) -> dict[str, Any]:
    """Build deterministic runtime manifest metadata."""
    return {
        "schema_version": SCHEMA_VERSION,
        "bundler": "python-build-standalone+uv",
        "single_file_executable": False,
        "target_dir": str(cfg.target_dir),
        "python_archive": cfg.python_archive.name if cfg.python_archive else None,
        "python_archive_sha256": archive_sha,
        "wheel": cfg.wheel.name if cfg.wheel else None,
        "web_dist_files": file_count,
    }


def _scan_dir_for_pyinstaller(root: Path) -> None:
    if not root.is_dir():
        return
    for entry in root.rglob("*"):
        rel = entry.relative_to(root).as_posix()
        _reject_pyinstaller_text(rel, str(entry))


def verify_staged_runtime(cfg: PrepareConfig) -> dict[str, Any]:
    """Validate staged python-runtime + web-dist layout and manifest (forbids PyInstaller)."""
    runtime_dir = cfg.target_dir / "python-runtime"
    web_dir = cfg.target_dir / "web-dist"
    if not runtime_dir.is_dir():
        _fail(f"缺少 python-runtime 目录：{runtime_dir}")
    if not web_dir.is_dir():
        _fail(f"缺少 web-dist 目录：{web_dir}")
    if not cfg.manifest_path.is_file():
        _fail(f"缺少运行时清单：{cfg.manifest_path}")
    manifest_text = cfg.manifest_path.read_text(encoding="utf-8")
    _reject_pyinstaller_text(manifest_text, str(cfg.manifest_path))
    data = json.loads(manifest_text)
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        _fail("runtime-manifest.json schema_version 非法")
    if data.get("bundler") != "python-build-standalone+uv":
        _fail("runtime-manifest.json bundler 必须为 python-build-standalone+uv")
    if _find_staged_python(runtime_dir) is None:
        _fail(f"python-runtime 下未找到 python 可执行文件：{runtime_dir}")
    if data.get("wheel"):
        venv_unix = runtime_dir / "venv" / "bin" / "python"
        venv_win = runtime_dir / "venv" / "Scripts" / "python.exe"
        if not venv_unix.is_file() and not venv_win.is_file():
            _fail(f"manifest 指定了 wheel，但缺少 venv Python：{runtime_dir / 'venv'}")
    if not (web_dir / "index.html").is_file():
        _fail(f"web-dist 缺少 index.html：{web_dir}")
    _scan_dir_for_pyinstaller(runtime_dir)
    _scan_dir_for_pyinstaller(web_dir)
    return {"ok": True, "manifest": data}


def stage_runtime(cfg: PrepareConfig) -> dict[str, Any]:
    """Execute dry-run or real staging of python-build-standalone + uv + web-dist."""
    runtime_dir = cfg.target_dir / "python-runtime"
    web_dest = cfg.target_dir / "web-dist"
    archive_sha: str | None = None
    if cfg.dry_run:
        if cfg.python_archive is not None:
            archive_sha = verify_archive_sha256(cfg.python_archive, cfg.sha256)
        manifest = build_manifest(cfg, archive_sha, 0)
        return {"ok": True, "dry_run": True, "manifest": manifest}

    if cfg.python_archive is not None:
        archive_sha = verify_archive_sha256(cfg.python_archive, cfg.sha256)
        extract_python_archive(cfg.python_archive, runtime_dir)
    if cfg.wheel is not None:
        py_bin = _find_staged_python(runtime_dir)
        if py_bin is None:
            _fail(f"安装 wheel 前未找到已解包的 Python：{runtime_dir}")
            return {}
        _install_wheel_with_uv(py_bin, cfg.wheel, runtime_dir / "venv")
    file_count = _copy_web_dist(cfg.web_dist, web_dest) if cfg.web_dist is not None else 0
    manifest = build_manifest(cfg, archive_sha, file_count)
    cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"ok": True, "dry_run": False, "manifest": manifest}


def _parse_args(argv: list[str] | None) -> tuple[PrepareConfig, bool]:
    parser = argparse.ArgumentParser(
        description="Stage and verify python-build-standalone + uv runtime for Tauri 2",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without writing")
    parser.add_argument("--verify", action="store_true", help="Verify staged runtime directory")
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("desktop/src-tauri/resources"),
        help="Destination resources directory",
    )
    parser.add_argument("--web-dist", type=Path, default=None, help="Path to built web/dist")
    parser.add_argument("--python-archive", type=Path, default=None, help="python archive path")
    parser.add_argument("--wheel", type=Path, default=None, help="Built ftflow wheel path")
    parser.add_argument("--sha256", type=str, default=None, help="Expected archive SHA-256 hex")
    parser.add_argument("--manifest", type=Path, default=None, help="Manifest JSON output path")
    args = parser.parse_args(argv)
    for token in (argv if argv is not None else sys.argv[1:]):
        _reject_pyinstaller_text(token, "CLI 参数")
    manifest = args.manifest or (args.target_dir / MANIFEST_NAME)
    cfg = PrepareConfig(
        target_dir=args.target_dir,
        web_dist=args.web_dist,
        python_archive=args.python_archive,
        wheel=args.wheel,
        sha256=args.sha256,
        manifest_path=manifest,
        dry_run=bool(args.dry_run),
    )
    return cfg, bool(args.verify)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 2 on validation/staging errors."""
    try:
        cfg, do_verify = _parse_args(argv)
        result = verify_staged_runtime(cfg) if do_verify else stage_runtime(cfg)
    except (
        RuntimeError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
