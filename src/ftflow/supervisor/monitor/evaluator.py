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
import math
import os
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field

from ftflow.adapters import llamafactory
from ftflow.core import jobs, locks, logs, paths, platform_ops, runner, vram
from ftflow.core.chat import Finding, FindingEvidence
from ftflow.core.errors import FtwError
from ftflow.core.hardware import load_cached
from ftflow.core.spec import Strict, load_project
from ftflow.supervisor.monitor import rules

SIGNALS_DIR = "state/signals"
TRACKED_FILE = "_tracked.json"
STATE_SUFFIX = ".state.json"
# 同类告警抑制窗口（05 §3.2：对话内同类告警 10 分钟去重）。
SIGNAL_SUPPRESS_S = 600
# 进度里程碑只报这三档（05 §3.2：progress 仅 25/50/75）。
PROGRESS_PCTS = (25, 50, 75)

EVENT_MILESTONE_EPOCH: Final = "train.milestone.epoch_done"
EVENT_MILESTONE_PROGRESS: Final = "train.milestone.progress"
EVENT_ALERT: Final = "train.alert.metric"
EVENT_HEAL_APPLIED: Final = "train.heal.applied"
EVENT_HEAL_APPROVAL: Final = "train.heal.approval_required"
EVENT_RETRY: Final = "train.retry.scheduled"
EVENT_JOB_FINISHED: Final = "job.finished"
EVENT_JOB_FAILED: Final = "job.failed"
EVENT_JOB_LOST: Final = "job.lost"
EVENT_MODEL_PULL_PROGRESS: Final = "model.pull.progress"
JOB_TERMINAL_EVENTS = (EVENT_JOB_FINISHED, EVENT_JOB_FAILED, EVENT_JOB_LOST)

# 规则 ID → 用于日志行号反查的指标键。
_RULE_METRIC_KEYS: dict[str, tuple[str, ...]] = {
    "R-LOSS-SWING": ("loss",),
    "R-OVERFIT": ("eval_loss",),
    "R-NAN-LOSS": ("loss", "grad_norm"),
    "R-GRAD-NORM": ("grad_norm",),
    "R-EVAL-FLAT": ("eval_loss",),
    "R-TPS-DROP": ("tokens_per_s",),
}


class HealPlanItem(Strict):
    """自愈计划条目：白名单参数变更（ADR-0021 §2）。"""

    field: str = Field(min_length=1)
    before: int | float | str
    after: int | float | str
    reason: str = ""


class SignalEnvelope(Strict):
    """执行域事件通用扁平头（ADR-0021 §2）。"""

    seq: int = Field(ge=1)
    at: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    project: str = ""


class _DedupOptionalSignal(SignalEnvelope):
    dedup_key: str | None = None


class EpochDoneSignal(_DedupOptionalSignal):
    event: Literal["train.milestone.epoch_done"] = EVENT_MILESTONE_EPOCH
    epoch: int = Field(ge=0)
    epoch_float: float
    total_epochs: float | None = None
    loss: float | None = None
    eval_loss: float | None = None


class ProgressSignal(_DedupOptionalSignal):
    event: Literal["train.milestone.progress"] = EVENT_MILESTONE_PROGRESS
    pct: Literal[25, 50, 75]


class AlertMetricSignal(SignalEnvelope):
    event: Literal["train.alert.metric"] = EVENT_ALERT
    rule_id: str = ""
    signal: str = Field(min_length=1)
    severity: Literal["warn", "error"] = "warn"
    message: str = ""
    suggestion: str = ""
    dedup_key: str = ""
    evidence: list[FindingEvidence] = Field(default_factory=list)


class HealAppliedSignal(_DedupOptionalSignal):
    event: Literal["train.heal.applied"] = EVENT_HEAL_APPLIED
    plan: list[HealPlanItem]
    recovery_ref: str = ""


class HealApprovalSignal(_DedupOptionalSignal):
    event: Literal["train.heal.approval_required"] = EVENT_HEAL_APPROVAL
    reason: str = Field(min_length=1)
    plan: list[HealPlanItem] = Field(default_factory=list)
    options: list[dict[str, Any]] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    recovery_ref: str = ""
    approval_id: str | None = None


class RetryScheduledSignal(_DedupOptionalSignal):
    event: Literal["train.retry.scheduled"] = EVENT_RETRY
    attempt: int = Field(ge=1)
    delay_s: int = Field(ge=0)
    reason: str = Field(min_length=1)


class JobFinishedSignal(_DedupOptionalSignal):
    event: Literal["job.finished"] = EVENT_JOB_FINISHED
    status: Literal["succeeded"] = "succeeded"
    exit_code: Literal[0] = 0
    summary_ref: str = ""


class JobFailedSignal(_DedupOptionalSignal):
    event: Literal["job.failed"] = EVENT_JOB_FAILED
    status: Literal["failed"] = "failed"
    exit_code: int | None = None
    error_ref: str = ""


class JobLostSignal(_DedupOptionalSignal):
    event: Literal["job.lost"] = EVENT_JOB_LOST
    status: Literal["lost"] = "lost"
    reason: str = Field(min_length=1)


class ModelPullProgressSignal(_DedupOptionalSignal):
    event: Literal["model.pull.progress"] = EVENT_MODEL_PULL_PROGRESS
    model_id: str
    source: str
    bytes_done: int = Field(ge=0)
    bytes_total: int | None = Field(default=None, ge=0)
    percent: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    speed_bps: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    eta_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    files_done: int = Field(default=0, ge=0)
    files_total: int = Field(default=0, ge=0)
    current_file: str = Field(default="", max_length=256)


SIGNAL_MODELS: dict[str, type[SignalEnvelope]] = {
    EVENT_MILESTONE_EPOCH: EpochDoneSignal,
    EVENT_MILESTONE_PROGRESS: ProgressSignal,
    EVENT_ALERT: AlertMetricSignal,
    EVENT_HEAL_APPLIED: HealAppliedSignal,
    EVENT_HEAL_APPROVAL: HealApprovalSignal,
    EVENT_RETRY: RetryScheduledSignal,
    EVENT_JOB_FINISHED: JobFinishedSignal,
    EVENT_JOB_FAILED: JobFailedSignal,
    EVENT_JOB_LOST: JobLostSignal,
}
ALL_SIGNAL_EVENTS: tuple[str, ...] = tuple(SIGNAL_MODELS.keys())
AUX_SIGNAL_MODELS: dict[str, type[SignalEnvelope]] = {
    EVENT_MODEL_PULL_PROGRESS: ModelPullProgressSignal,
}
ALL_JOB_SIGNAL_MODELS: dict[str, type[SignalEnvelope]] = {
    **SIGNAL_MODELS,
    **AUX_SIGNAL_MODELS,
}


def validate_signal(row: Mapping[str, Any]) -> dict[str, Any]:
    """按 ADR-0021 §2 校验单条执行域扁平事件载荷并返回规范字典。"""
    event = row.get("event")
    if not isinstance(event, str) or event not in ALL_JOB_SIGNAL_MODELS:
        raise ValueError(f"未知执行域事件：{event!r}")
    model = ALL_JOB_SIGNAL_MODELS[event].model_validate(row)
    dumped = model.model_dump(mode="json")
    if event != EVENT_ALERT and dumped.get("dedup_key") is None:
        dumped.pop("dedup_key", None)
    ordered: dict[str, Any] = {
        "seq": dumped["seq"],
        "event": dumped["event"],
        "at": dumped["at"],
        "job_id": dumped["job_id"],
        "project": dumped["project"],
    }
    for key, value in dumped.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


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


def _is_suppressed(
    rows: list[dict[str, Any]], event: str, dedup_key: str, moment: datetime
) -> bool:
    for row in rows:
        if row.get("event") != event or row.get("dedup_key") != dedup_key:
            continue
        previous = _parse_iso(str(row.get("at", "")))
        if previous is None:
            continue
        if abs((moment - previous).total_seconds()) < SIGNAL_SUPPRESS_S:
            return True
    return False


@dataclass(frozen=True)
class SignalMeta:
    """信号元数据（保持公开函数参数 <= 5，AGENTS §4 #2）。"""

    project: str = ""
    dedup_key: str | None = None
    now: datetime | None = None


@contextmanager
def _signal_lock(root: Path, job_id: str) -> Iterator[None]:
    """阻塞式叶子 flock：仅串行化单任务信号文件读写，严禁锁内获取 DB 或 project_lock。"""
    lock_file = locks.lock_path(root, f"signal:{job_id}")
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        platform_ops.lock_fd(fd, shared=False, blocking=True)
        yield
    finally:
        os.close(fd)


@dataclass(frozen=True)
class _SignalEntry:
    job_id: str
    event: str
    data: dict[str, Any]
    meta: SignalMeta


def _append_signal_unlocked(
    root: Path,
    entry: _SignalEntry,
    *,
    terminal_once: bool = False,
) -> bool:
    """无锁内部追加逻辑：调用方必须已持有 _signal_lock(root, entry.job_id)。"""
    path = signals_path(root, entry.job_id)
    rows = _read_rows(path)
    if terminal_once and any(row.get("event") in JOB_TERMINAL_EVENTS for row in rows):
        return False
    moment = entry.meta.now or datetime.now(UTC)
    raw_project: Any = entry.meta.project if entry.meta.project else entry.data.get("project", "")
    if raw_project is None:
        raw_project = ""
    effective_dedup = (
        entry.meta.dedup_key
        if entry.meta.dedup_key is not None
        else entry.data.get("dedup_key")
    )
    payload: dict[str, Any] = {**entry.data, "job_id": entry.job_id, "project": raw_project}
    if effective_dedup is not None:
        payload["dedup_key"] = effective_dedup
    seq = max((int(row.get("seq", 0)) for row in rows), default=0) + 1
    validated = validate_signal({"seq": seq, "event": entry.event, "at": _iso(moment), **payload})
    if entry.meta.dedup_key is not None and _is_suppressed(
        rows, entry.event, entry.meta.dedup_key, moment
    ):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(validated, ensure_ascii=False, allow_nan=False) + "\n")
    return True


def append_signal(
    root: Path,
    job_id: str,
    event: str,
    data: dict[str, Any],
    *,
    project: str = "",
    dedup_key: str | None = None,
    now: datetime | None = None,
) -> bool:
    """追加一条信号；写盘前按 ADR-0021 §2 校验载荷，同类告警抑制窗口内返回 False。"""
    if event not in ALL_JOB_SIGNAL_MODELS:
        raise ValueError(f"未知执行域事件：{event!r}")
    meta = SignalMeta(project=project, dedup_key=dedup_key, now=now)
    entry = _SignalEntry(job_id, event, data, meta)
    with _signal_lock(root, job_id):
        return _append_signal_unlocked(root, entry)


def append_terminal_signal_once(
    root: Path,
    job_id: str,
    event: str,
    data: dict[str, Any],
    meta: SignalMeta | None = None,
) -> bool:
    """叶子锁内去重追加终态信号：信号表中已存在任一终态事件则跳过并返回 False。"""
    if event not in JOB_TERMINAL_EVENTS:
        raise ValueError(f"非终态执行域事件：{event!r}")
    entry = _SignalEntry(job_id, event, data, meta or SignalMeta())
    with _signal_lock(root, job_id):
        return _append_signal_unlocked(root, entry, terminal_once=True)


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


_ALIAS_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")


def _job_target_alias(root: Path, job: jobs.Job) -> str | None:
    """解析任务真实目标别名；远端缺失/损坏/非法时返回 None（绝不回退 local）。"""
    if not job.kind.endswith(".remote"):
        return "local"
    if not job.run_dir:
        return None
    try:
        project_rel = Path(job.project)
        run_rel = Path(job.run_dir)
        if (
            len(project_rel.parts) != 1
            or project_rel.is_absolute()
            or ".." in project_rel.parts
            or run_rel.is_absolute()
            or ".." in run_rel.parts
            or run_rel == Path(".")
        ):
            return None
        project_dir = paths.assert_no_symlink_chain(root / "projects" / project_rel, root)
        remote_file = paths.assert_no_symlink_chain(
            project_dir / run_rel / "remote.json", project_dir
        )
        payload = json.loads(remote_file.read_text(encoding="utf-8"))
    except (FtwError, OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    alias = payload.get("alias")
    if (
        not isinstance(alias, str)
        or not alias
        or alias in {".", ".."}
        or ".." in alias
        or not _ALIAS_RE.fullmatch(alias)
    ):
        return None
    return alias


def _vram_pair(root: Path, job: jobs.Job) -> tuple[float | None, float | None]:
    """(峰值, 总量)：峰值读采样文件，总量按目标别名读缓存（远端无效不回退 local）。"""
    peak: float | None = None
    if job.run_dir:
        peak = vram.read_peak(
            root / "projects" / job.project / job.run_dir / vram.FILE_NAME
        )
    alias = _job_target_alias(root, job)
    if alias is None:
        return peak, None
    total: float | None = None
    try:
        profile = load_cached(alias)
        if (
            profile is not None
            and profile.accelerator == "cuda"
            and profile.vram_total_mib is not None
            and profile.vram_total_mib > 0
        ):
            total = profile.vram_total_mib
    except (FtwError, OSError):
        total = None
    return peak, total


def _latest_metric(points: list[dict[str, Any]], key: str) -> float | None:
    """取最近一条有限数值指标（避免 NaN/Inf 进里程碑载荷）。"""
    for point in reversed(points):
        value = point.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric = float(value)
            if math.isfinite(numeric):
                return numeric
    return None


def _alert_source_location(
    job: jobs.Job,
    rel_log_path: str,
    log_lines: list[str],
    rule_id: str,
) -> tuple[str, int]:
    """告警证据定位：(相对工作区路径, 1-based 行号)。"""
    if rule_id == "R-VRAM-PRE":
        if job.run_dir:
            return f"projects/{job.project}/{job.run_dir}/{vram.FILE_NAME}", 1
        return "", 0
    keys = _RULE_METRIC_KEYS.get(rule_id, ("loss",))
    for idx in range(len(log_lines) - 1, -1, -1):
        line_text = log_lines[idx]
        if any(f"'{key}'" in line_text or f'"{key}"' in line_text for key in keys):
            return rel_log_path, idx + 1
    return rel_log_path, len(log_lines)


def _emit_milestones(
    root: Path,
    job: jobs.Job,
    points: list[dict[str, Any]],
    *,
    epochs: float | None,
    emit: Any,
) -> None:
    """里程碑：epoch_done 补齐 total_epochs/loss/eval_loss；progress 仅报 25/50/75。"""
    epoch_values: list[float] = []
    for point in points:
        epoch = point.get("epoch")
        if isinstance(epoch, (int, float)) and not isinstance(epoch, bool):
            numeric = float(epoch)
            if math.isfinite(numeric):
                epoch_values.append(numeric)
    if not epoch_values:
        return
    state = _load_job_state(root, job.id)
    epoch_now = epoch_values[-1]
    announced_epoch = int(state.get("announced_epoch", 0))
    total = epochs if epochs is not None else _spec_epochs(root, job.project)
    whole = int(epoch_now)
    if whole > announced_epoch:
        emit(
            EVENT_MILESTONE_EPOCH,
            {
                "epoch": whole,
                "epoch_float": epoch_now,
                "total_epochs": total,
                "loss": _latest_metric(points, "loss"),
                "eval_loss": _latest_metric(points, "eval_loss"),
            },
        )
        announced_epoch = whole
    announced_pcts: list[int] = [int(v) for v in state.get("announced_pcts", [])]
    if total and total > 0:
        pct_now = int(epoch_now / total * 100)
        for threshold in PROGRESS_PCTS:
            if pct_now >= threshold and threshold not in announced_pcts:
                emit(EVENT_MILESTONE_PROGRESS, {"pct": threshold})
                announced_pcts.append(threshold)
    _save_job_state(
        root,
        job.id,
        {"announced_epoch": announced_epoch, "announced_pcts": announced_pcts},
    )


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
        if append_signal(
            root, job.id, event, data, project=job.project, dedup_key=dedup_key, now=now
        ):
            written.append({"event": event, "project": job.project, **data})

    source = runner.MetricSource.of(job)
    log_path = root / source.log_path if source.log_path else None
    tail_text, truncated = logs.read_tail_text(log_path) if log_path is not None else ("", False)
    points = llamafactory.parse_metric_rows_text(tail_text) if tail_text else []
    log_lines = tail_text.splitlines() if tail_text else []
    peak, cached_total = _vram_pair(root, job)
    alerts = rules.evaluate(
        points,
        vram_peak_mib=peak,
        vram_total_mib=vram_total_mib if vram_total_mib is not None else cached_total,
    )
    for alert in alerts:
        ev_path, ev_line = _alert_source_location(job, source.log_path, log_lines, alert.rule_id)
        evidence = rules.format_evidence(alert, path=ev_path, line=ev_line)
        if truncated and ev_path == source.log_path and evidence:
            evidence[0]["text"] = f"{evidence[0]['text']}; window=tail_64kib_relative"
        _emit(
            EVENT_ALERT,
            {
                "rule_id": alert.rule_id,
                "signal": alert.signal,
                "severity": alert.severity,
                "message": alert.message,
                "suggestion": alert.suggestion,
                "dedup_key": alert.dedup_key,
                "evidence": evidence,
            },
            dedup_key=alert.dedup_key,
        )
    _emit_milestones(root, job, points, epochs=epochs, emit=_emit)
    return written


def _emit_terminal_signal(
    root: Path, job: jobs.Job, *, now: datetime | None = None
) -> bool:
    """按任务真实终态补发一次终态信号（叶子锁去重）；cancelled/queued 返回 False。"""
    meta = SignalMeta(project=job.project, now=now)
    summary_ref = f"{job.run_dir}/summary.json" if job.run_dir else ""
    error_ref = f"{job.run_dir}/error.json" if job.run_dir else ""
    if job.status == "succeeded":
        return append_terminal_signal_once(
            root,
            job.id,
            EVENT_JOB_FINISHED,
            {"status": "succeeded", "exit_code": 0, "summary_ref": summary_ref},
            meta,
        )
    if job.status == "failed":
        return append_terminal_signal_once(
            root,
            job.id,
            EVENT_JOB_FAILED,
            {"status": "failed", "exit_code": job.exit_code, "error_ref": error_ref},
            meta,
        )
    if job.status == "lost":
        return append_terminal_signal_once(
            root,
            job.id,
            EVENT_JOB_LOST,
            {"status": "lost", "reason": "远端失联（60s 无心跳）"},
            meta,
        )
    return False


def poll(root: Path, *, now: datetime | None = None) -> dict[str, Any]:
    """daemon 主循环节奏的一轮：评估全部 running Job + 终态事件补发。

    单个 Job 的评估异常不影响其他 Job，也不影响 daemon 循环（调用方还有
    try/except 兜底）。返回本轮统计（评估数/告警数/终态补发数）。
    """
    running = [job for job in jobs.active_jobs(root) if job.status == "running"]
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
        if _emit_terminal_signal(root, job, now=now):
            terminals += 1
    _save_tracked(root, still)
    return {"evaluated": evaluated, "alerts": alerts, "terminals": terminals}
