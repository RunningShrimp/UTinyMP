"""远端 detached 任务增量遥测同步与实时产物刷新（从 deploy/dispatch.py 拆出）。

严格禁止反向 import `ftflow.deploy.dispatch`；不得 import `supervisor`/`agent`；
所有可被测试 monkeypatch 的常量与协作者均由 `TelemetryHooks` 每次调用动态注入。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ftflow.core import fs, jobs, locks, paths, runner
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.deploy import remote

TELEMETRY_CURSOR_FILE = "telemetry_cursor.json"
TELEMETRY_MAX_BYTES = 200_000
LIVE_TELEMETRY_FILES = frozenset({"vram.json", "vram_samples.jsonl"})
MAX_DRAIN_CHUNKS = 32
REMOTE_SYNC_FALLBACK_DIR = "state/remote_sync"
HASH_CHUNK_BYTES = 1024 * 1024

TerminalCallback = Callable[[Path, str], None]


@dataclass(frozen=True)
class TelemetryHooks:
    """由 `dispatch.py` 每次调用动态构建的协作钩子（保留 monkeypatch 语义）。"""

    remote_kind: str
    lost_after_s: float
    log_tail: int
    telemetry_max_bytes: int
    max_drain_chunks: int
    alias_of: Callable[[Path, jobs.Job], str]
    exit_code: Callable[[dict[str, Any]], int]
    collect_artifacts: Callable[
        [Path, Path, dict[str, Any], str, runner.RunContext, str, int, float],
        list[dict[str, Any]],
    ]
    write_collect_log: Callable[[Path, str, str], None]
    record_offline: Callable[[runner.RunContext], float]
    touch_contact: Callable[[runner.RunContext], None]
    mark_lost: Callable[[Path, runner.RunContext, str, float], None]
    sync_remote_job: Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class _FinalizeContext:
    """终态回收上下文（保持 `_finalize_remote_job` 参数 <= 5）。"""

    job: jobs.Job
    run: runner.RunContext | None
    remote_job: dict[str, Any]


def _validate_relative_path(raw: str, label: str) -> Path:
    if not raw or "\x00" in raw:
        raise FtwError(f"{label} 非法：{raw!r}", code=EXIT_CONFIG)
    rel = Path(raw)
    if rel.is_absolute() or ".." in rel.parts or rel == Path("."):
        raise FtwError(f"{label} 非法（拒绝绝对路径或 ..）：{raw}", code=EXIT_CONFIG)
    return rel


def _validate_job_paths(root: Path, job: jobs.Job) -> tuple[Path, Path | None]:
    """校验 job.log_path 与可选 job.run_dir 严格归属工作区且无越界 symlink。"""
    log_rel = _validate_relative_path(job.log_path, "log_path")
    log_path = paths.assert_no_symlink_chain(root / log_rel, root)
    if not job.run_dir:
        return log_path, None
    project_rel = _validate_relative_path(job.project, "project")
    if len(project_rel.parts) != 1:
        raise FtwError(f"project 非法：{job.project!r}", code=EXIT_CONFIG)
    run_rel = _validate_relative_path(job.run_dir, "run_dir")
    project_dir = paths.assert_no_symlink_chain(root / "projects" / project_rel, root)
    run_path = paths.assert_no_symlink_chain(project_dir / run_rel, project_dir)
    return log_path, run_path


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """原子写 JSON：复用 core.fs.atomic_write_json（拒软链 + mkstemp + fsync + replace）。"""
    fs.atomic_write_json(path, payload)


def _apply_delta_bytes(path: Path, text: str, *, truncated: bool) -> None:
    """按字节追加遥测增量（远端截断时改为重写）。

    崩溃重复窗口：此处 "ab" 追加与随后 telemetry_cursor.json 的 os.replace
    非跨文件事务；若两步间崩溃，下一轮按旧游标重拉最后一段（最多出现尾部重复，
    但零字节丢失；截断/轮转场景下 truncated=True 会以 "wb" 自愈）。
    """
    if not text and not truncated:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if truncated else "ab"
    with path.open(mode) as handle:
        handle.write(text.encode("utf-8"))


def _non_negative_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def _load_telemetry_cursor(run_dir: Path | None) -> dict[str, int]:
    """读取遥测字节游标；缺失、损坏或非法字段重置为 0。"""
    default = {"log_offset": 0, "vram_offset": 0}
    if run_dir is None:
        return default
    path = paths.assert_no_symlink_chain(run_dir / TELEMETRY_CURSOR_FILE, run_dir)
    if not path.is_file():
        return default
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default
    if not isinstance(payload, dict):
        return default
    return {
        "log_offset": _non_negative_int(payload.get("log_offset", 0)),
        "vram_offset": _non_negative_int(payload.get("vram_offset", 0)),
    }


def _file_sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _safe_manifest_local_path(project_dir: Path, relative: str) -> Path:
    candidate = _validate_relative_path(relative, "manifest 路径")
    return paths.assert_no_symlink_chain(project_dir / candidate, project_dir)


def _matches_manifest(path: Path, expected_sha: object, expected_size: int | None) -> bool:
    if not isinstance(expected_sha, str) or not expected_sha.isascii():
        return False
    if not path.is_file() or path.is_symlink():
        return False
    actual_sha, actual_size = _file_sha256_and_size(path)
    if expected_size is not None and actual_size != expected_size:
        return False
    return hmac.compare_digest(actual_sha, expected_sha)


def _refresh_one_live_artifact(
    target: dict[str, Any], job_id: str, local: Path, row: dict[str, Any]
) -> None:
    relative = str(row.get("path") or "")
    expected_sha = row.get("sha256")
    if not isinstance(expected_sha, str) or not expected_sha or not expected_sha.isascii():
        raise FtwError(
            f"实时遥测产物 sha256 非法：{relative}",
            code=remote.EXIT_REMOTE_VERIFY,
        )
    raw_size = row.get("size")
    expected_size: int | None = None
    if raw_size is not None:
        if not isinstance(raw_size, int) or isinstance(raw_size, bool) or raw_size < 0:
            raise FtwError(
                f"实时遥测产物 size 非法：{relative}",
                code=remote.EXIT_REMOTE_VERIFY,
            )
        expected_size = raw_size
    if _matches_manifest(local, expected_sha, expected_size):
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    fd, part_name = tempfile.mkstemp(dir=local.parent, prefix=f".{local.name}.", suffix=".part")
    os.close(fd)
    part = Path(part_name)
    try:
        completed = remote._run(
            remote.scp_from_argv(target, f"{remote.remote_run_dir_sftp(job_id)}/{relative}", part),
            timeout=remote.INSTALL_TIMEOUT,
        )
        if completed.returncode != 0 or not _matches_manifest(part, expected_sha, expected_size):
            raise FtwError(
                f"实时遥测产物校验失败：{relative}",
                code=remote.EXIT_REMOTE_VERIFY,
                hint="排查远端 vram 文件完整性后重新 ftflow target collect",
            )
        os.replace(part, local)
    except BaseException:
        remote.remove_part(part)
        raise


def _in_run_dir(local: Path, project_dir: Path, run_dir: Path | None) -> bool:
    if run_dir is None:
        return True
    expected_dir = (run_dir if run_dir.is_absolute() else project_dir / run_dir).resolve()
    return local.parent.resolve() == expected_dir


def _refresh_live_telemetry_artifacts(
    target: dict[str, Any],
    job_id: str,
    project_dir: Path,
    files: list[dict[str, Any]],
    run_dir: Path | None = None,
) -> None:
    """在 fetch_artifacts 前仅刷新实时缓存文件，保留其他产物的严格 conflict 拦截。"""
    for row in files:
        relative = str(row.get("path") or "")
        expected_sha = row.get("sha256")
        if not relative or not expected_sha:
            continue
        rel_posix = PurePosixPath(relative)
        if len(rel_posix.parts) >= 2 and rel_posix.parts[0] == "logs":
            continue
        if rel_posix.name not in LIVE_TELEMETRY_FILES:
            continue
        local = _safe_manifest_local_path(project_dir, relative)
        if not _in_run_dir(local, project_dir, run_dir):
            continue
        _refresh_one_live_artifact(target, job_id, local, row)


def _fallback_offline_path(root: Path, job_id: str) -> Path:
    return root / REMOTE_SYNC_FALLBACK_DIR / f"{job_id}.first_offline"


def _record_offline_safe(
    root: Path,
    job_id: str,
    run: runner.RunContext | None,
    *,
    record_offline: Callable[[runner.RunContext], float],
) -> float:
    if run is not None:
        return record_offline(run)
    path = _fallback_offline_path(root, job_id)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(runner.timestamp(), encoding="utf-8")
        return 0.0
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return 0.0


def _touch_contact_safe(
    root: Path,
    job_id: str,
    run: runner.RunContext | None,
    *,
    touch_contact: Callable[[runner.RunContext], None],
) -> None:
    if run is not None:
        touch_contact(run)
        return
    _fallback_offline_path(root, job_id).unlink(missing_ok=True)


def _mark_lost_safe(
    root: Path,
    job_id: str,
    run: runner.RunContext | None,
    offline_s: float,
    *,
    mark_lost: Callable[[Path, runner.RunContext, str, float], None],
) -> None:
    if run is not None:
        mark_lost(root, run, job_id, offline_s)
        return
    jobs.mark_lost(root, job_id, reason=f"远端失联 {offline_s:.0f}s 无心跳")


def _apply_telemetry_payload(
    log_path: Path, run_path: Path | None, payload: dict[str, Any], cursor: dict[str, int]
) -> tuple[dict[str, Any], bool]:
    raw_log = payload.get("log")
    log_chunk: dict[str, Any] = raw_log if isinstance(raw_log, dict) else {}
    log_text = str(log_chunk.get("text") or "")
    log_truncated = bool(log_chunk.get("truncated", False))
    _apply_delta_bytes(log_path, log_text, truncated=log_truncated)
    log_next = _non_negative_int(log_chunk.get("next_offset", cursor["log_offset"]))
    log_size = _non_negative_int(log_chunk.get("size", log_next))
    cursor["log_offset"] = log_next
    if run_path is not None:
        raw_samples = payload.get("vram_samples")
        samples: dict[str, Any] = raw_samples if isinstance(raw_samples, dict) else {}
        samples_path = paths.assert_no_symlink_chain(run_path / "vram_samples.jsonl", run_path)
        _apply_delta_bytes(
            samples_path,
            str(samples.get("text") or ""),
            truncated=bool(samples.get("truncated", False)),
        )
        cursor["vram_offset"] = _non_negative_int(samples.get("next_offset", cursor["vram_offset"]))
        vram_data = payload.get("vram")
        if isinstance(vram_data, dict):
            vram_path = paths.assert_no_symlink_chain(run_path / "vram.json", run_path)
            _write_json_atomic(vram_path, vram_data)
        cursor_path = paths.assert_no_symlink_chain(run_path / TELEMETRY_CURSOR_FILE, run_path)
        _write_json_atomic(cursor_path, cursor)
    raw_job = payload.get("job")
    remote_job: dict[str, Any] = raw_job if isinstance(raw_job, dict) else {}
    remote_state = str(remote_job.get("status") or "running")
    needs_drain = remote_state != "running" and log_next < log_size
    return remote_job, needs_drain


def _drain_trailing_log(
    root: Path,
    target: dict[str, Any],
    job: jobs.Job,
    cursor: dict[str, int],
    *,
    hooks: TelemetryHooks,
) -> None:
    """远端终态后排空剩余日志块，超时或停滞时回退 job_log(LOG_TAIL)。"""
    log_rel = _validate_relative_path(job.log_path, "日志路径")
    log_path = root / log_rel
    paths.assert_no_symlink_chain(log_path, root)
    last_size = cursor["log_offset"]
    for _ in range(hooks.max_drain_chunks):
        payload = remote.job_telemetry(
            target,
            job.id,
            log_offset=cursor["log_offset"],
            vram_offset=cursor["vram_offset"],
            max_bytes=hooks.telemetry_max_bytes,
        )
        chunk = payload.get("log")
        if not isinstance(chunk, dict):
            break
        truncated = bool(chunk.get("truncated", False))
        _apply_delta_bytes(log_path, str(chunk.get("text") or ""), truncated=truncated)
        next_offset = _non_negative_int(chunk.get("next_offset", cursor["log_offset"]))
        last_size = _non_negative_int(chunk.get("size", next_offset))
        stalled = not truncated and next_offset <= cursor["log_offset"]
        cursor["log_offset"] = next_offset
        if next_offset >= last_size:
            return
        if stalled:
            break
    tail_text = remote.job_log(target, job.id, hooks.log_tail)
    hooks.write_collect_log(root, job.log_path, tail_text)
    cursor["log_offset"] = max(cursor["log_offset"], last_size)


def _finalize_remote_job(
    root: Path,
    target: dict[str, Any],
    ctx: _FinalizeContext,
    *,
    hooks: TelemetryHooks,
) -> tuple[dict[str, Any], bool]:
    job = ctx.job
    exit_code = hooks.exit_code(ctx.remote_job)
    project_dir = root / "projects" / job.project
    was_active = jobs.get_job(root, job.id).status in ("running", "lost")
    if ctx.run is not None:
        hooks.collect_artifacts(
            root,
            project_dir,
            target,
            job.id,
            ctx.run,
            job.log_path,
            exit_code,
            runner.elapsed_seconds(job.started_at),
        )
    elif was_active:
        jobs.mark_finished(root, job.id, exit_code)
    now_terminal = jobs.get_job(root, job.id).status in jobs.TERMINAL_STATUSES
    return {"job_id": job.id, "status": "collected", "exit_code": exit_code}, (
        was_active and now_terminal
    )


def _sync_locked(
    root: Path, job: jobs.Job, *, hooks: TelemetryHooks
) -> tuple[dict[str, Any], bool]:
    current = jobs.get_job(root, job.id)
    if current.status not in ("running", "lost"):
        return {"job_id": job.id, "status": "skipped_terminal"}, False
    log_path, run_path = _validate_job_paths(root, current)
    project_dir = root / "projects" / current.project
    run = runner.run_context(project_dir, current) if run_path is not None else None
    alias = hooks.alias_of(project_dir, current)
    target = remote.get_remote(root, alias)
    cursor = _load_telemetry_cursor(run_path)
    try:
        payload = remote.job_telemetry(
            target,
            current.id,
            log_offset=cursor["log_offset"],
            vram_offset=cursor["vram_offset"],
            max_bytes=hooks.telemetry_max_bytes,
        )
    except FtwError as exc:
        if exc.code != remote.EXIT_REMOTE_UNREACHABLE:
            raise
        offline_s = _record_offline_safe(root, current.id, run, record_offline=hooks.record_offline)
        if offline_s >= hooks.lost_after_s:
            was_running = current.status == "running"
            _mark_lost_safe(root, current.id, run, offline_s, mark_lost=hooks.mark_lost)
            return {"job_id": current.id, "status": "lost"}, was_running
        return {"job_id": current.id, "status": "offline"}, False
    _touch_contact_safe(root, current.id, run, touch_contact=hooks.touch_contact)
    remote_job, needs_drain = _apply_telemetry_payload(log_path, run_path, payload, cursor)
    if str(remote_job.get("status") or "running") == "running":
        return {"job_id": current.id, "status": "synced"}, False
    if needs_drain:
        _drain_trailing_log(root, target, current, cursor, hooks=hooks)
        if run_path is not None:
            cursor_path = paths.assert_no_symlink_chain(run_path / TELEMETRY_CURSOR_FILE, run_path)
            _write_json_atomic(cursor_path, cursor)
    ctx = _FinalizeContext(job=current, run=run, remote_job=remote_job)
    return _finalize_remote_job(root, target, ctx, hooks=hooks)


def sync_remote_job_with_hooks(
    root: Path,
    job: jobs.Job,
    hooks: TelemetryHooks,
    *,
    on_terminal: TerminalCallback | None = None,
) -> dict[str, Any]:
    """非阻塞同步单个 detached 远端任务的日志、显存遥测与终态回收。"""
    lock = locks.ResourceLock(root=root, resources=(f"remote_sync-{job.id}",))
    try:
        lock.acquire()
    except FtwError as exc:
        if exc.code == locks.CONCURRENT_EXIT:
            return {"job_id": job.id, "status": "skipped_locked"}
        raise
    try:
        result, notify = _sync_locked(root, job, hooks=hooks)
    finally:
        lock.release()
    if notify and on_terminal is not None:
        on_terminal(root, job.id)
    return result


def sync_remote_jobs_with_hooks(
    root: Path,
    hooks: TelemetryHooks,
    *,
    on_terminal: TerminalCallback | None = None,
) -> dict[str, int]:
    """扫描所有 running/lost 远端任务并逐个增量同步；单任务异常不中断整轮。"""
    counts = {
        "synced": 0,
        "skipped_locked": 0,
        "offline": 0,
        "lost": 0,
        "collected": 0,
        "errors": 0,
    }
    if not jobs.store_path(root).is_file():
        return counts
    for job in jobs.active_jobs(root):
        if job.kind != hooks.remote_kind or job.status not in ("running", "lost"):
            continue
        try:
            result = hooks.sync_remote_job(root, job, on_terminal=on_terminal)
        except Exception:
            counts["errors"] += 1
            continue
        status = str(result.get("status") or "")
        if status in counts:
            counts[status] += 1
    return counts
