"""周期监控评估器（05-ops §3；ADR-0019；REQ-OPS-001/002）。

「日志即指标源」：daemon 主循环节奏下 `poll(root)` 对 running Job 解析指标
序列（含训练 loss 与 eval_loss 行），`rules.evaluate` 只产告警；信号先落
`state/signals/{job_id}.jsonl`（只增不删，§6.7 #6），SSE 只是文件的投影
（先落盘后推流）。绝不发信号、不改 pid、不杀进程——R1 的断言在
tests/test_monitor.py（REQ-OPS-001）。

事件名九个（00-overview §4.4）；同类告警 SIGNAL_SUPPRESS_S 内按 dedup_key
抑制（05 §3.2 第三档）。游标（已播报的 epoch/进度、跟踪中的 Job 清单）落
`{job_id}.state.json` 与 `_tracked.json`——daemon 重启不重复播报。
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ftflow.adapters import llamafactory
from ftflow.core import jobs, runner, vram
from ftflow.core.errors import FtwError
from ftflow.core.hardware import load_cached
from ftflow.core.spec import load_project
from ftflow.supervisor.monitor import rules

SIGNALS_DIR = "state/signals"
TRACKED_FILE = "_tracked.json"
STATE_SUFFIX = ".state.json"
# 同类告警抑制窗口（05 §3.2：对话内同类告警 10 分钟去重）。
SIGNAL_SUPPRESS_S = 600
# 进度里程碑只报这三档（05 §3.2：progress 仅 25/50/75）。
PROGRESS_PCTS = (25, 50, 75)

EVENT_MILESTONE_EPOCH = "train.milestone.epoch_done"
EVENT_MILESTONE_PROGRESS = "train.milestone.progress"
EVENT_ALERT = "train.alert.metric"
EVENT_HEAL_APPLIED = "train.heal.applied"
EVENT_HEAL_APPROVAL = "train.heal.approval_required"
EVENT_RETRY = "train.retry.scheduled"
EVENT_JOB_FINISHED = "job.finished"
EVENT_JOB_FAILED = "job.failed"
EVENT_JOB_LOST = "job.lost"
JOB_TERMINAL_EVENTS = (EVENT_JOB_FINISHED, EVENT_JOB_FAILED, EVENT_JOB_LOST)


def signals_path(root: Path, job_id: str) -> Path:
    return root / SIGNALS_DIR / f"{job_id}.jsonl"


def read_signals(root: Path, job_id: str) -> list[dict[str, Any]]:
    """读一张信号表（SSE 投影的数据源）；坏行跳过。"""
    return _read_rows(signals_path(root, job_id))


def _tracked_path(root: Path) -> Path:
    return root / SIGNALS_DIR / TRACKED_FILE


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """读信号表；坏行跳过不抛（监控不能被半截行弄死）。"""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _iso(moment: datetime | None) -> str:
    if moment is None:
        return runner.timestamp()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.isoformat()


def _parse_iso(value: str) -> datetime | None:
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment


def append_signal(
    root: Path,
    job_id: str,
    event: str,
    data: dict[str, Any],
    *,
    dedup_key: str | None = None,
    now: datetime | None = None,
) -> bool:
    """追加一条信号；同类告警在抑制窗口内直接跳过（返回 False）。"""
    path = signals_path(root, job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(path)
    moment = now or datetime.now(UTC)
    if dedup_key is not None:
        for row in rows:
            if row.get("event") != event or row.get("dedup_key") != dedup_key:
                continue
            previous = _parse_iso(str(row.get("at", "")))
            if previous is None:
                continue
            if abs((moment - previous).total_seconds()) < SIGNAL_SUPPRESS_S:
                return False
    seq = max((int(row.get("seq", 0)) for row in rows), default=0) + 1
    payload = {"job_id": job_id, "dedup_key": dedup_key} if dedup_key else {"job_id": job_id}
    payload.update(data)
    row = {"seq": seq, "event": event, "at": _iso(moment), **payload}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return True


def _load_tracked(root: Path) -> list[str]:
    path = _tracked_path(root)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [str(item) for item in payload.get("jobs", [])] if isinstance(payload, dict) else []


def _save_tracked(root: Path, job_ids: list[str]) -> None:
    path = _tracked_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"jobs": job_ids}, ensure_ascii=False), encoding="utf-8"
    )


def _load_job_state(root: Path, job_id: str) -> dict[str, Any]:
    path = signals_path(root, job_id).with_suffix(STATE_SUFFIX)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _save_job_state(root: Path, job_id: str, state: dict[str, Any]) -> None:
    path = signals_path(root, job_id).with_suffix(STATE_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


def _spec_epochs(root: Path, project: str) -> float | None:
    """从工程 Spec 读总 epochs（进度里程碑用）；优先读 epochs，兼容回退 num_train_epochs。"""
    spec_path = root / "projects" / project / "project.yaml"
    if not spec_path.is_file():
        return None
    try:
        project_spec, errors = load_project(spec_path)
        if errors:
            return None
        hyperparameters = project_spec.training.hyperparameters
    except (FtwError, OSError, KeyError, AttributeError):
        return None
    if not hyperparameters:
        return None
    value = hyperparameters.get("epochs")
    if value is None:
        value = hyperparameters.get("num_train_epochs")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


def _vram_pair(root: Path, job: jobs.Job) -> tuple[float | None, float | None]:
    """(峰值, 总量)：峰值读 run 目录采样文件，总量读本地硬件缓存（无则 None）。"""
    peak: float | None = None
    if job.run_dir:
        peak = vram.read_peak(
            root / "projects" / job.project / job.run_dir / vram.FILE_NAME
        )
    total: float | None = None
    try:
        profile = load_cached("local")
        if profile is not None and profile.accelerator == "cuda":
            total = profile.vram_total_mib
    except (FtwError, OSError):
        total = None
    return peak, total


def evaluate_job(
    root: Path,
    job: jobs.Job,
    *,
    now: datetime | None = None,
    vram_total_mib: float | None = None,
    epochs: float | None = None,
) -> list[dict[str, Any]]:
    """对一个 running Job 跑规则表并落盘信号；返回本次真正写下的行。"""
    written: list[dict[str, Any]] = []

    def _emit(event: str, data: dict[str, Any], *, dedup_key: str | None = None) -> None:
        if append_signal(root, job.id, event, data, dedup_key=dedup_key, now=now):
            row = {"event": event, **data}
            written.append(row)

    source = runner.MetricSource.of(job)
    points: list[dict[str, Any]] = []
    if source.log_path:
        log_path = root / source.log_path
        if log_path.is_file():
            points = llamafactory.parse_metric_rows(log_path)
    peak, cached_total = _vram_pair(root, job)
    alerts = rules.evaluate(
        points,
        vram_peak_mib=peak,
        vram_total_mib=vram_total_mib if vram_total_mib is not None else cached_total,
    )
    for alert in alerts:
        _emit(
            EVENT_ALERT,
            {
                "signal": alert.signal,
                "severity": alert.severity,
                "message": alert.message,
                "suggestion": alert.suggestion,
                "evidence": alert.evidence,
                "dedup_key": alert.dedup_key,
            },
            dedup_key=alert.dedup_key,
        )

    # 里程碑：epoch_done 按 int(epoch) 增量播报；progress 按 epoch/epochs
    # 跨过 25/50/75 档播报（epochs 从 Spec 拿不到就只有 epoch_done）。
    epoch_values: list[float] = []
    for point in points:
        epoch = point.get("epoch")
        if isinstance(epoch, (int, float)):
            epoch_values.append(float(epoch))
    state = _load_job_state(root, job.id)
    if epoch_values:
        epoch_now = float(epoch_values[-1])
        announced_epoch = int(state.get("announced_epoch", 0))
        whole = int(epoch_now)
        if whole > announced_epoch:
            _emit(
                EVENT_MILESTONE_EPOCH,
                {"epoch": whole, "epoch_float": epoch_now},
            )
            announced_epoch = whole
        announced_pcts: list[int] = [int(v) for v in state.get("announced_pcts", [])]
        total = epochs if epochs is not None else _spec_epochs(root, job.project)
        if total and total > 0:
            pct_now = int(epoch_now / total * 100)
            for threshold in PROGRESS_PCTS:
                if pct_now >= threshold and threshold not in announced_pcts:
                    _emit(EVENT_MILESTONE_PROGRESS, {"pct": threshold})
                    announced_pcts.append(threshold)
        _save_job_state(
            root,
            job.id,
            {"announced_epoch": announced_epoch, "announced_pcts": announced_pcts},
        )
    return written


def poll(root: Path, *, now: datetime | None = None) -> dict[str, Any]:
    """daemon 主循环节奏的一轮：评估全部 running Job + 终态事件补发。

    单个 Job 的评估异常不影响其他 Job，也不影响 daemon 循环（调用方还有
    try/except 兜底）。返回本轮统计（评估数/告警数/终态补发数）。
    """
    running = [job for job in jobs.list_jobs(root, limit=200) if job.status == "running"]
    tracked = _load_tracked(root)
    evaluated = 0
    alerts = 0
    terminals = 0
    for job in running:
        try:
            written = evaluate_job(root, job, now=now)
            evaluated += 1
            alerts += sum(1 for row in written if row.get("event") == EVENT_ALERT)
        except Exception as exc:  # noqa: BLE001 —— 单 Job 失败不拖垮整轮
            print(f"monitor 评估 {job.id} 失败：{exc}", file=sys.stderr)
        if job.id not in tracked:
            tracked.append(job.id)
    # 跟踪清单里已不在 running 的：按真实终态补发一次终态事件（幂等——
    # 发完即出清单，不会重复）。
    running_ids = {job.id for job in running}
    still: list[str] = []
    for job_id in tracked:
        if job_id in running_ids:
            still.append(job_id)
            continue
        try:
            job = jobs.get_job(root, job_id)
        except FtwError:
            continue  # 任务记录已不存在：无从补发，直接出清单
        refs = f"{job.run_dir}/summary.json" if job.run_dir else ""
        if job.status == "succeeded":
            append_signal(
                root, job_id, EVENT_JOB_FINISHED,
                {"status": "succeeded", "summary_ref": refs}, now=now,
            )
            terminals += 1
        elif job.status == "failed":
            append_signal(
                root, job_id, EVENT_JOB_FAILED,
                {"status": "failed", "error_ref": f"{job.run_dir}/error.json"},
                now=now,
            )
            terminals += 1
        elif job.status == "lost":
            append_signal(
                root, job_id, EVENT_JOB_LOST,
                {"status": "lost", "reason": "远端失联（60s 无心跳）"}, now=now,
            )
            terminals += 1
        # cancelled/queued：用户已知情（chat.state.changed），不补信号。
    _save_tracked(root, still)
    return {"evaluated": evaluated, "alerts": alerts, "terminals": terminals}
