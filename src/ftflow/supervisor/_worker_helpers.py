"""supervisor worker 的心跳、日志证据构造与模型拉取进度日志叶模块。

从 `worker.py` 拆出以控制单模块体积（< 1,000 行）：
- 严格无环：本模块不得反向 import `worker.py`（零延迟导入）。
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ftflow.core import jobs, logs, runner
from ftflow.core import settings as ws_settings
from ftflow.core.errors import FtwError
from ftflow.supervisor import monitor, recovery, service

HEARTBEAT_INTERVAL_S = 5.0
MODEL_PULL_PROGRESS_PREFIX = "[model-pull-progress] "
MODEL_PULL_SIGNAL_FIELDS = frozenset(
    {
        "model_id",
        "source",
        "bytes_done",
        "bytes_total",
        "percent",
        "speed_bps",
        "eta_s",
        "files_done",
        "files_total",
        "current_file",
    }
)
MAX_CURRENT_FILE_CHARS = 256


class _Heartbeat:
    """后台线程刷新心跳文件：每 HEARTBEAT_INTERVAL_S 写一次（NFR-13：≤10 秒）。"""

    def __init__(self, root: Path, job_id: str, pid: int, pgid: int) -> None:
        self._path = service.heartbeat_path(root, job_id)
        self._job_id = job_id
        self._pid = pid
        self._pgid = pgid
        self._phase = "starting"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="ftflow-heartbeat", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def phase(self, phase: str) -> None:
        self._phase = phase

    def stop(self, *, unlink: bool = True) -> None:
        self._stop.set()
        self._thread.join(timeout=HEARTBEAT_INTERVAL_S)
        if self._thread.is_alive():
            # 线程正卡在一次写入里：unlink 后它再 replace 就会留下「新鲜」心跳，
            # 让 daemon 误以为任务还活着；再等一轮让它退出再删。
            self._thread.join(timeout=HEARTBEAT_INTERVAL_S)
        if unlink:
            self.unlink()

    def unlink(self) -> None:
        self._path.unlink(missing_ok=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._write()
            self._stop.wait(HEARTBEAT_INTERVAL_S)

    def _write(self) -> None:
        if self._stop.is_set():
            return
        payload = {
            "job_id": self._job_id,
            "pid": self._pid,
            "pgid": self._pgid,
            "phase": self._phase,
            "at": runner.timestamp(),
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp = self._path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, self._path)


def _child_env_and_secrets(
    project_dir: Path, root: Path | None
) -> tuple[dict[str, str], tuple[str, ...]]:
    ws_root = root
    if ws_root is None and project_dir.parent.name == "projects":
        ws_root = project_dir.parent.parent
    return ws_settings.merged_hub_env(ws_root)


class _PullLogState:
    def __init__(self, secret_values: tuple[str, ...]) -> None:
        self.secret_values = secret_values
        self.files_done: int | None = None
        self.logged_done = False
        self.warned_signal = False


def _extract_pull_payload(raw: dict[str, Any]) -> dict[str, Any]:
    payload = {key: raw[key] for key in MODEL_PULL_SIGNAL_FIELDS if key in raw}
    current_file = payload.get("current_file")
    if isinstance(current_file, str):
        payload["current_file"] = current_file[:MAX_CURRENT_FILE_CHARS]
    return payload


def _clean_pull_text(value: Any) -> str:
    """去除控制字符（含 CR/LF 与 DEL）并截断长度，防止日志注入。"""
    if not isinstance(value, str):
        return ""
    return "".join(ch for ch in value if ch >= " " and ch != "\x7f")[:MAX_CURRENT_FILE_CHARS]


def _reject_non_finite(token: str) -> Any:
    """拒绝非标准 JSON 的 NaN/Infinity/-Infinity 常量。"""
    raise ValueError(f"非有限 JSON 常量：{token}")


def _log_pull_summary(payload: dict[str, Any], log: Any, state: _PullLogState) -> None:
    files_done = payload.get("files_done")
    files_total = payload.get("files_total")
    pct = payload.get("percent")
    valid_fd = isinstance(files_done, int) and not isinstance(files_done, bool)
    pct_val = (
        float(pct)
        if not isinstance(pct, bool) and isinstance(pct, (int, float)) and math.isfinite(float(pct))
        else None
    )
    is_done = pct_val == 100.0
    file_advanced = valid_fd and state.files_done is not None and files_done != state.files_done
    if file_advanced or (is_done and not state.logged_done):
        if is_done:
            state.logged_done = True
        pct_text = f"{pct_val:.1f}%" if pct_val is not None else "-"
        model_id = _clean_pull_text(payload.get("model_id"))
        source = _clean_pull_text(payload.get("source"))
        current_file = _clean_pull_text(payload.get("current_file"))
        src_part = f" source={source}" if source else ""
        file_part = f" file={current_file}" if current_file else ""
        log.write(
            f"[model-pull] {model_id}{src_part} "
            f"files={files_done}/{files_total} progress={pct_text}{file_part}\n"
        )
        log.flush()
    if valid_fd:
        state.files_done = files_done


def handle_pull_progress_line(
    line: str,
    log: Any,
    signal_ctx: tuple[Path, jobs.Job] | None,
    state: _PullLogState,
    *,
    json_loads: Callable[..., Any] = json.loads,
) -> None:
    safe_line = ws_settings.scrub_secrets(line, state.secret_values)
    raw_body = safe_line[len(MODEL_PULL_PROGRESS_PREFIX) :].strip()
    try:
        parsed = json_loads(raw_body, parse_constant=_reject_non_finite)
    except ValueError:
        log.write(f"[model-pull-progress] 忽略非法进度行：{raw_body[:200]}\n")
        log.flush()
        return
    if not isinstance(parsed, dict):
        return
    payload = _extract_pull_payload(parsed)
    if signal_ctx is not None:
        ws_root, job = signal_ctx
        try:
            monitor.append_signal(
                ws_root,
                job.id,
                monitor.EVENT_MODEL_PULL_PROGRESS,
                payload,
                project=job.project,
            )
        except (ValueError, OSError, FtwError) as exc:
            if not state.warned_signal:
                state.warned_signal = True
                safe_err = ws_settings.scrub_secrets(str(exc), state.secret_values)[:200]
                log.write(f"[model-pull] 写入进度信号失败：{safe_err}\n")
                log.flush()
            if isinstance(exc, ValueError):
                return
    _log_pull_summary(payload, log, state)


def _log_tail(log_path: Path, count: int = recovery.LOG_TAIL_LINES) -> str:
    """任务日志尾部：自愈与失败诊断经 logs.tail_lines 反向读取，不全量加载大日志。"""
    return "\n".join(logs.tail_lines(log_path, count))


def _recovery_ref(job: jobs.Job) -> str:
    """运行目录内的 recovery.json 相对路径；无运行目录时为空串。"""
    return f"{job.run_dir}/{recovery.RECOVERY_FILE}" if job.run_dir else ""


def _evidence_line_numbers(log_path: Path, needles: tuple[str, ...]) -> dict[str, int]:
    """流式扫描日志找每条证据最后一次出现的 1-based 行号，不全量载入大日志。"""
    found: dict[str, int] = {}
    if not needles or not log_path.is_file():
        return found
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw in enumerate(handle, start=1):
            for needle in needles:
                if needle and needle in raw:
                    found[needle] = line_no
    return found


def _error_report_evidence(root: Path, job: jobs.Job) -> tuple[str, set[str], str]:
    """读取运行目录 error.json 的相对路径、OOM 证据集合与原文。"""
    if not job.run_dir:
        return "", set(), ""
    run_dir = root / "projects" / job.project / job.run_dir
    report_path = run_dir / recovery.ERROR_REPORT_FILE
    if not report_path.is_file():
        return "", set(), ""
    try:
        raw = report_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        raw = ""
    return (
        f"{job.run_dir}/{recovery.ERROR_REPORT_FILE}",
        set(recovery.detect_oom_from_error_report(run_dir)),
        raw,
    )


def _approval_findings(
    root: Path, job: jobs.Job, plan: recovery.Plan
) -> list[dict[str, Any]]:
    """按 05-ops §4 与 ADR-0021 §2 构造白名单用尽的 Finding 列表（必带日志或 error.json 证据）。"""
    line_map = _evidence_line_numbers(root / job.log_path, plan.evidence)
    error_path, error_hits, error_raw = _error_report_evidence(root, job)
    evidences: list[dict[str, Any]] = []
    for text in plan.evidence:
        if text in line_map:
            evidences.append({"path": job.log_path, "line": line_map[text], "text": text})
        elif error_path and (text in error_hits or (error_raw and text in error_raw)):
            evidences.append({"path": error_path, "line": 0, "text": text})
        else:
            evidences.append({"path": job.log_path, "line": 0, "text": text})
    if not evidences:
        evidences = [{"path": job.log_path, "line": 0, "text": plan.reason}]
    return [
        {
            "id": f"F-HEAL-{job.id}",
            "signal": "oom",
            "severity": "error",
            "evidence": evidences,
            "conclusion": plan.reason,
            "action_taken": [],
            "suggestion": "白名单已用尽：在审批卡片确认修改方法/精度/模型，或人工调整 Spec 后重试",
            "at": runner.timestamp(),
        }
    ]
