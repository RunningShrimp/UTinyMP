"""远端工程同步（含 checkpoint 过滤与超时配置）及产物校验拉回叶模块。

从 `_remote_probe.py` 拆出：
- 严格无环：本模块不得反向 import `_remote_probe.py` 或 `remote.py`。
- 零 `shell=True`；`extra` 适配器目录过滤 `checkpoint-*` 子目录并拒任何软链逃逸。
"""

from __future__ import annotations

import hmac
import os
import shutil
import stat
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ftflow.core import fs, paths
from ftflow.core.errors import EXIT_CONFIG, EXIT_REMOTE_VERIFY, FtwError
from ftflow.deploy._remote_ssh import (
    SshHooks,
    _failure_code,
    _failure_hint,
    _quote_remote_path,
    _remote_call,
    scp_argv,
    scp_from_argv,
)

SYNC_EXTRA_TIMEOUT = 600
SYNC_TIMEOUT_ENV = "FTFLOW_REMOTE_SYNC_TIMEOUT_S"
MIN_SYNC_TIMEOUT_S = 10
MAX_SYNC_TIMEOUT_S = 7200


@dataclass(frozen=True)
class SyncDeps:
    """注入 `_remote_probe` 的回调与常量，保持 monkeypatch 兼容且零循环依赖。"""

    sync_paths: tuple[str, ...]
    install_timeout: int
    extra_timeout: int
    run_fn: Callable[..., Any]
    known_hosts_fn: Callable[[], Path]
    ssh_hooks: SshHooks
    remote_run_dir: Callable[[str], str]
    remote_run_dir_sftp: Callable[[str], str]


def resolve_sync_timeout(*, is_extra: bool, deps: SyncDeps) -> int:
    """解析单次同步超时：环境变量（10..7200 ASCII 整数）优先，否则按 extra/基础默认。"""
    raw = os.environ.get(SYNC_TIMEOUT_ENV, "").strip()
    if raw:
        if not (raw.isascii() and raw.isdigit()):
            raise FtwError(
                f"{SYNC_TIMEOUT_ENV} 必须是整数秒（{MIN_SYNC_TIMEOUT_S}..{MAX_SYNC_TIMEOUT_S}）："
                f"{raw!r}",
                code=EXIT_CONFIG,
            )
        value = int(raw)
        if not MIN_SYNC_TIMEOUT_S <= value <= MAX_SYNC_TIMEOUT_S:
            raise FtwError(
                f"{SYNC_TIMEOUT_ENV} 超出范围（{MIN_SYNC_TIMEOUT_S}..{MAX_SYNC_TIMEOUT_S}）："
                f"{value}",
                code=EXIT_CONFIG,
            )
        return value
    return deps.extra_timeout if is_extra else deps.install_timeout


def _is_adapter_dir_with_checkpoints(relative: str, source: Path) -> bool:
    if PurePosixPath(relative).parts[:2] != ("artifacts", "adapters"):
        return False
    if source.is_symlink() or not source.is_dir():
        return False
    return any(child.name.startswith("checkpoint-") for child in source.iterdir())


def _copy_adapter_without_checkpoints(source: Path, dest: Path) -> None:
    """复制 adapter 目录但剔除 checkpoint-* 子目录；途中遇到任何软链立即 fail-closed。"""
    dest.mkdir(parents=True, exist_ok=True)
    for cur_root, dirnames, filenames in os.walk(source, followlinks=False):
        root_path = Path(cur_root)
        rel_dir = root_path.relative_to(source)
        kept_dirs: list[str] = []
        for dirname in dirnames:
            if dirname.startswith("checkpoint-"):
                continue
            cand = root_path / dirname
            if cand.is_symlink():
                raise FtwError(
                    f"拒绝同步 adapter 内的符号链接目录：{rel_dir / dirname}",
                    code=EXIT_CONFIG,
                )
            (dest / rel_dir / dirname).mkdir(parents=True, exist_ok=True)
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs
        for filename in filenames:
            src_file = root_path / filename
            mode = os.lstat(src_file).st_mode
            if stat.S_ISLNK(mode):
                raise FtwError(
                    f"拒绝同步 adapter 内的符号链接文件：{rel_dir / filename}",
                    code=EXIT_CONFIG,
                )
            if not stat.S_ISREG(mode):
                raise FtwError(
                    f"拒绝同步 adapter 内的非常规文件：{rel_dir / filename}",
                    code=EXIT_CONFIG,
                )
            dst_file = dest / rel_dir / filename
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)


def _scp_entry(
    target: dict[str, Any],
    source: Path,
    sftp_parent: str,
    relative: str,
    *,
    timeout: int,
    deps: SyncDeps,
) -> None:
    completed = deps.run_fn(
        scp_argv(target, source, f"{sftp_parent}/", known_hosts_fn=deps.known_hosts_fn),
        timeout=timeout,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else "scp 失败"
        code = _failure_code(message)
        raise FtwError(f"同步 {relative} 失败：{message}", code=code, hint=_failure_hint(code))


def sync_project(
    target: dict[str, Any],
    project_dir: Path,
    job_id: str,
    extra: tuple[str, ...] = (),
    *,
    deps: SyncDeps,
) -> list[str]:
    """同步工程文件至远端；extra adapter 目录自动剔除 checkpoint-* 并使用更长超时。"""
    synced: list[str] = []
    extra_set = set(extra)
    for relative in (*deps.sync_paths, *extra):
        source = project_dir / relative
        if not source.exists():
            continue
        is_extra = relative in extra_set
        if is_extra and PurePosixPath(relative).parts[:2] == ("artifacts", "adapters"):
            paths.assert_no_symlink_chain(source, project_dir)
        timeout = resolve_sync_timeout(is_extra=is_extra, deps=deps)
        parent = PurePosixPath(relative).parent.as_posix()
        remote_parent = deps.remote_run_dir(job_id) + ("" if parent == "." else f"/{parent}")
        sftp_parent = deps.remote_run_dir_sftp(job_id) + ("" if parent == "." else f"/{parent}")
        _remote_call(target, f"mkdir -p {_quote_remote_path(remote_parent)}", hooks=deps.ssh_hooks)
        if is_extra and _is_adapter_dir_with_checkpoints(relative, source):
            tmp_dir = Path(tempfile.mkdtemp(prefix="ftflow-sync-adapter-"))
            try:
                staged = tmp_dir / source.name
                _copy_adapter_without_checkpoints(source, staged)
                _scp_entry(target, staged, sftp_parent, relative, timeout=timeout, deps=deps)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            _scp_entry(target, source, sftp_parent, relative, timeout=timeout, deps=deps)
        synced.append(relative)
    return synced


def _sha256(path: Path) -> str:
    return fs.sha256_file(path, chunk_size=1024 * 1024)


def remove_part(part: Path) -> None:
    if part.is_dir() and not part.is_symlink():
        shutil.rmtree(part, ignore_errors=True)
    else:
        part.unlink(missing_ok=True)


def _fetch_one_artifact(
    target: dict[str, Any],
    remote_src: str,
    local: Path,
    expected: str,
    *,
    deps: SyncDeps,
) -> tuple[str, str]:
    local.parent.mkdir(parents=True, exist_ok=True)
    fd, part_name = tempfile.mkstemp(dir=local.parent, prefix=f".{local.name}.", suffix=".part")
    os.close(fd)
    part = Path(part_name)
    try:
        completed = deps.run_fn(
            scp_from_argv(target, remote_src, part, known_hosts_fn=deps.known_hosts_fn),
            timeout=deps.install_timeout,
        )
        actual = _sha256(part) if part.is_file() and not part.is_symlink() else ""
        if completed.returncode == 0 and hmac.compare_digest(actual, expected):
            os.replace(part, local)
            return "ok", actual
        remove_part(part)
        return "mismatch", actual
    except BaseException:
        remove_part(part)
        raise


def fetch_artifacts(
    target: dict[str, Any],
    job_id: str,
    project_dir: Path,
    files: list[dict[str, Any]],
    *,
    deps: SyncDeps,
) -> list[dict[str, Any]]:
    """按 manifest 把产物拉回本地并校验 sha256。"""
    results: list[dict[str, Any]] = []
    base = project_dir.resolve()
    for row in files:
        relative = str(row.get("path") or "")
        raw_expected = row.get("sha256")
        parts = PurePosixPath(relative).parts
        if not relative or not raw_expected or (len(parts) >= 2 and parts[0] == "logs"):
            continue
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise FtwError(
                f"远端 manifest 路径非法：{relative}",
                code=EXIT_CONFIG,
                hint="拒绝绝对路径与 ..；排查远端 agent 产物清单",
            )
        local = paths.assert_no_symlink_chain(base / candidate, base)
        if (
            not isinstance(raw_expected, str)
            or not raw_expected.strip()
            or raw_expected.strip() != raw_expected
            or not raw_expected.isascii()
        ):
            raise FtwError(
                f"远端 manifest sha256 非法：{relative}",
                code=EXIT_REMOTE_VERIFY,
                hint="排查远端 agent 产物清单",
            )
        if local.is_file():
            actual = _sha256(local)
            status = "skipped" if hmac.compare_digest(actual, raw_expected) else "conflict"
            results.append({"path": relative, "status": status, "sha256": actual})
            continue
        remote_src = f"{deps.remote_run_dir_sftp(job_id)}/{relative}"
        status, actual = _fetch_one_artifact(target, remote_src, local, raw_expected, deps=deps)
        results.append({"path": relative, "status": status, "sha256": actual})
    return results
