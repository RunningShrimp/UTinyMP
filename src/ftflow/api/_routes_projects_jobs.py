"""工程任务域子模块：日志路径校验、脱敏流式下载、SSE 日志流与健康/错误/审批读取。

从 routes_projects.py 拆出以降低单模块体积；严禁反向 import routes_projects
（AGENTS.md §5.2，零延迟 import）。
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from ftflow.adapters import llamafactory
from ftflow.agent import tools
from ftflow.api.common import (
    LOG_PING_SECONDS,
    LOG_POLL_SECONDS,
    _scrub_with_secrets,
    job_vram_total_mib,
    scrub_obj,
    sse_frame,
)
from ftflow.core import jobs, lifecycle, logs, settings, vram
from ftflow.core.errors import FtwError
from ftflow.supervisor import recovery
from ftflow.supervisor.monitor import rules

MAX_LOG_LINE_CHARS = 1024 * 1024
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ENDED_JOB_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
_SWEEP_LOG_RE = re.compile(
    r"^projects/([a-z][a-z0-9-]{1,38})/experiments/sweeps/[0-9a-f]{8}/exp-[0-9]{3,}/train\.log\Z"
)


def _resolve_allowed_log(root: Path, raw_text: str, project: str | None) -> Path:
    if "\\" in raw_text or ".." in Path(raw_text).parts:
        raise HTTPException(status_code=404, detail="日志路径非法")
    sweep_match = _SWEEP_LOG_RE.fullmatch(raw_text)
    if sweep_match is not None:
        if project is not None and sweep_match.group(1) != project:
            raise HTTPException(status_code=404, detail="日志路径非法")
        boundary = root / "projects"
    else:
        boundary = root / "state" / "logs"
    try:
        lifecycle.assert_no_symlink_chain(boundary, root)
        resolved = lifecycle.assert_no_symlink_chain(root / raw_text, boundary)
    except FtwError as exc:
        raise HTTPException(status_code=404, detail="日志路径非法") from exc
    if not resolved.is_relative_to(boundary.resolve()):
        raise HTTPException(status_code=404, detail="日志不存在")
    return resolved


def _validate_log_path(
    root: Path,
    raw: object,
    *,
    require_file: bool,
    project: str | None = None,
) -> Path:
    """校验日志路径：仅允许 state/logs/* 或本工程合规 sweep train.log，全程禁软链。"""
    raw_text = str(raw or "")
    if not raw_text or Path(raw_text).is_absolute():
        raise HTTPException(status_code=404, detail="任务还没有日志")
    resolved = _resolve_allowed_log(root, raw_text, project)
    if require_file and not resolved.is_file():
        raise HTTPException(status_code=404, detail="日志不存在")
    if not require_file and resolved.exists() and not resolved.is_file():
        raise HTTPException(status_code=404, detail="日志不存在")
    return resolved


def _safe_log_path(root: Path, raw: object, *, project: str | None = None) -> Path:
    """SSE 日志路径校验：允许 state/logs/* 或本工程 sweep train.log（可尚未创建）。"""
    return _validate_log_path(root, raw, require_file=False, project=project)


def _validated_download_log_path(
    root: Path, raw: object, *, project: str | None = None
) -> Path:
    """下载前校验：仅允许 state/logs/* 或本工程 sweep train.log 且必须是普通文件。"""
    return _validate_log_path(root, raw, require_file=True, project=project)


def _safe_download_filename(job_id: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", job_id).strip("._-")
    if not cleaned:
        return "job.log"
    return cleaned if cleaned.endswith(".log") else f"{cleaned}.log"


def _iter_scrubbed_log(root: Path, log_path: Path) -> Iterator[bytes]:
    """流式脱敏日志输出：循环外只取一次密钥，句柄在生成器内关闭。

    注意：单行无换行且超过 MAX_LOG_LINE_CHARS 时会被分段读取，
    跨分段边界的密钥脱敏属尽力而为。
    """
    extra = settings.secret_values_for_scrub(root)
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        while True:
            line = handle.readline(MAX_LOG_LINE_CHARS)
            if not line:
                break
            yield _scrub_with_secrets(root, line, extra).encode("utf-8")


def _safe_run_dir(root: Path, name: str, raw_run_dir: object) -> Path | None:
    rel_text = str(raw_run_dir or "")
    if not rel_text or Path(rel_text).is_absolute():
        return None
    project_root = root / "projects" / name
    candidate = project_root / rel_text
    try:
        resolved = lifecycle.assert_no_symlink_chain(candidate, root)
    except FtwError:
        return None
    if not resolved.is_relative_to(project_root.resolve()):
        return None
    return candidate


def _safe_run_file(
    run_dir: Path, filename: str, root: Path, project_root: Path
) -> Path | None:
    candidate = run_dir / filename
    try:
        resolved = lifecycle.assert_no_symlink_chain(candidate, root)
    except FtwError:
        return None
    if not resolved.is_relative_to(project_root.resolve()):
        return None
    return candidate


def _sanitize_json_value(value: Any) -> Any:
    """将非有限浮点（NaN/Infinity）替换为 None，避免 FastAPI JSON 序列化 500。"""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(item) for item in value]
    return value


def _health_status_summary(
    points: list[dict[str, Any]],
    alerts: list[rules.RuleAlert],
    job_status: str = "",
) -> tuple[str, str]:
    if alerts:
        errors = [item for item in alerts if item.severity == "error"]
        if errors:
            return "error", errors[0].message
        return "warn", alerts[0].message
    finite_losses = [
        float(item["loss"])
        for item in points
        if not isinstance(item.get("loss"), bool)
        and isinstance(item.get("loss"), (int, float))
        and math.isfinite(float(item["loss"]))
    ]
    if finite_losses or points:
        if job_status in _ENDED_JOB_STATUSES:
            return "ok", "任务已结束，未发现指标异常"
        if len(finite_losses) >= 2 and finite_losses[-1] < finite_losses[0]:
            return "ok", "损失稳步下降，训练正常"
        return "ok", "训练正常运行中"
    return "unknown", "暂无指标采样"


def compute_job_health(root: Path, name: str, job_row: Mapping[str, Any]) -> dict[str, Any]:
    """基于 64 KiB 日志尾、显存峰值与目标硬件总量运行 rules.evaluate 生成健康解读。"""
    raw_log = str(job_row.get("log_path") or "")
    tail_text = ""
    if raw_log and not Path(raw_log).is_absolute():
        try:
            log_path = _resolve_allowed_log(root, raw_log, name)
            tail_text, _ = logs.read_tail_text(log_path)
        except (HTTPException, FtwError, OSError):
            tail_text = ""
    points = llamafactory.parse_metric_rows_text(tail_text) if tail_text else []
    project_root = root / "projects" / name
    run_dir = _safe_run_dir(root, name, job_row.get("run_dir"))
    vram_path = (
        _safe_run_file(run_dir, vram.FILE_NAME, root, project_root)
        if run_dir is not None
        else None
    )
    peak = vram.read_peak(vram_path) if vram_path is not None else None
    job_obj = jobs.get_project_job(root, name, str(job_row.get("id") or ""))
    total = job_vram_total_mib(project_root, job_obj) if job_obj is not None else None
    alerts = rules.evaluate(points, vram_peak_mib=peak, vram_total_mib=total)
    status, summary = _health_status_summary(points, alerts, str(job_row.get("status") or ""))
    alert_dicts = [
        {
            "rule_id": item.rule_id,
            "signal": item.signal,
            "severity": item.severity,
            "message": item.message,
            "suggestion": item.suggestion,
        }
        for item in alerts
    ]
    return {"status": status, "summary": summary, "alerts": alert_dicts}


def _read_job_error_report(root: Path, name: str, job_row: Mapping[str, Any]) -> Any:
    project_root = root / "projects" / name
    run_dir = _safe_run_dir(root, name, job_row.get("run_dir"))
    if run_dir is None:
        return None
    report_path = _safe_run_file(run_dir, "error.json", root, project_root)
    if report_path is None:
        return None
    report = tools.read_json_file(report_path)
    return scrub_obj(root, _sanitize_json_value(report)) if isinstance(report, dict) else None


def _read_job_pending_approval(root: Path, name: str, job_row: Mapping[str, Any]) -> Any:
    project_root = root / "projects" / name
    run_dir = _safe_run_dir(root, name, job_row.get("run_dir"))
    if run_dir is None:
        return None
    if _safe_run_file(run_dir, recovery.RECOVERY_FILE, root, project_root) is None:
        return None
    pending = recovery.pending_approval(run_dir)
    return scrub_obj(root, _sanitize_json_value(pending)) if pending is not None else None


def _job_status(root: Path, job_id: str) -> str | None:
    """取任务状态；任务行不见了返回 None，流据此收尾而不是一直挂着。"""
    try:
        return jobs.get_job(root, job_id).status
    except FtwError:
        return None


async def stream_log(
    root: Path,
    job_id: str,
    log_path: Path,
    request: Request | None = None,
    *,
    read_new: Callable[[Path, int], tuple[str, int]] = logs.read_new,
) -> AsyncIterator[str]:
    """SSE 日志流：文件 IO 移入线程池，先补历史尾巴再按增量跟到任务终态，全程脱敏。"""
    extra_secrets = await asyncio.to_thread(settings.secret_values_for_scrub, root)
    position = await asyncio.to_thread(logs.tail_start, log_path)
    last_ping = time.monotonic()
    while True:
        if request is not None and await request.is_disconnected():
            return
        try:
            previous = position
            chunk, position = await asyncio.to_thread(read_new, log_path, position)
        except OSError as exc:
            msg = _scrub_with_secrets(root, f"读取日志失败：{exc}", extra_secrets)
            yield sse_frame({"type": "error", "message": msg})
            return
        if previous > 0 and position == 0:
            yield sse_frame({"type": "note", "message": "日志被截断，从头跟随"})
            continue
        if chunk:
            scrubbed = _scrub_with_secrets(root, chunk, extra_secrets)
            yield sse_frame({"type": "log", "text": scrubbed})
            last_ping = time.monotonic()
            continue
        try:
            status = await asyncio.to_thread(_job_status, root, job_id)
        except Exception as exc:  # noqa: BLE001 - 状态查询失败也要让前端看见，不能无声断流
            msg = _scrub_with_secrets(root, f"查询任务状态失败：{exc}", extra_secrets)
            yield sse_frame({"type": "error", "message": msg})
            return
        if status is None or status in jobs.TERMINAL_STATUSES:
            yield sse_frame({"type": "done", "status": status or "gone"})
            return
        if time.monotonic() - last_ping >= LOG_PING_SECONDS:
            yield ": ping\n\n"
            last_ping = time.monotonic()
        await asyncio.sleep(LOG_POLL_SECONDS)
