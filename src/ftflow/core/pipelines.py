"""持久化自动流水线状态机与双驱动幂等推进（ADR-0027 / REQ-RUN-101）。

分层契约（scripts/fitness_check.sh）：本模块位于 core 层，严禁 import
api/supervisor/runtime/agent/deploy/cli，也不出现训练引擎字面量；
外部动作通过 PipelineExecutors 注入，预检 checks 通过 duck typing 读取。
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ftflow.core import jobs, sqlite_store, workspace
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_INTERNAL,
    EXIT_INVALID_STATE,
    EXIT_LEAK,
    FtwError,
)

logger = logging.getLogger(__name__)

STATUSES = ("queued", "running", "paused", "succeeded", "failed", "cancelled")
ACTIVE_STATUSES = ("queued", "running")
CANCELLABLE_STATUSES = ("queued", "running", "paused")
STEPS = ("recommend", "build", "audit", "train")
MODES = ("build", "recommend")
CLAIM_LEASE_S = 180
LEASE_RENEW_INTERVAL_S = 30
POLL_INTERVAL_S = 2.0
MAX_TARGET_LEN = 64

_UPDATABLE_COLUMNS = frozenset(
    {
        "status",
        "current_step",
        "step_state",
        "steps_json",
        "build_job_id",
        "train_job_id",
        "status_message",
        "error_code",
        "error_detail",
        "error_hint",
        "deploy_checks_json",
        "claim_owner",
        "claim_until",
        "updated_at",
        "finished_at",
    }
)


class PipelineNotFoundError(FtwError):
    """流水线不存在（API 边界映射为 HTTP 404）。"""


DispatchTrainFn = Callable[[Path, str, str], tuple[bool, jobs.Job | None, dict[str, Any]]]


@dataclass(frozen=True)
class PipelineExecutors:
    """注入给推进器的执行体集合；dispatch_train 为 None 时跳过远端流水线。"""

    apply_recommend: Callable[[Path, str, str], dict[str, Any]]
    start_build: Callable[[Path, str], jobs.Job]
    run_audit: Callable[[Path, str], dict[str, Any]]
    start_train: Callable[[Path, str], jobs.Job]
    dispatch_train: DispatchTrainFn | None = None


@dataclass(frozen=True)
class PipelineRecord:
    """state/jobs.db 中 pipelines 表的一行只读快照。"""

    id: str
    project: str
    target: str
    mode: str
    status: str
    current_step: str | None
    step_state: str = "idle"
    steps_json: str = "{}"
    build_job_id: str | None = None
    train_job_id: str | None = None
    status_message: str | None = None
    error_code: int | None = None
    error_detail: str | None = None
    error_hint: str | None = None
    deploy_checks_json: str | None = None
    claim_owner: str | None = None
    claim_until: str | None = None
    created_at: str = ""
    updated_at: str = ""
    finished_at: str | None = None
    archived_at: str | None = None
    trash_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project": self.project,
            "target": self.target,
            "mode": self.mode,
            "status": self.status,
            "current_step": self.current_step,
            "step_state": self.step_state,
            "steps": _parse_steps(self.steps_json),
            "build_job_id": self.build_job_id,
            "train_job_id": self.train_job_id,
            "status_message": self.status_message,
            "error_code": self.error_code,
            "error_detail": self.error_detail,
            "error_hint": self.error_hint,
            "deploy_checks": _parse_json_or_none(self.deploy_checks_json),
            "claim_owner": self.claim_owner,
            "claim_until": self.claim_until,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
        }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _now_plus(seconds: int) -> str:
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def next_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"pipe-{stamp}-{uuid.uuid4().hex[:4]}"


def _parse_steps(raw: str | None) -> dict[str, str]:
    defaults = {step: "idle" for step in STEPS}
    if not raw:
        return defaults
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return defaults
    if not isinstance(parsed, dict):
        return defaults
    for key, value in parsed.items():
        if isinstance(key, str) and isinstance(value, str):
            defaults[key] = value
    return defaults


def _parse_json_or_none(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _to_record(row: Any) -> PipelineRecord:
    return PipelineRecord(
        id=str(row["id"]),
        project=str(row["project"]),
        target=str(row["target"]),
        mode=str(row["mode"]),
        status=str(row["status"]),
        current_step=None if row["current_step"] is None else str(row["current_step"]),
        step_state=str(row["step_state"] or "idle"),
        steps_json=str(row["steps_json"] or "{}"),
        build_job_id=None if row["build_job_id"] is None else str(row["build_job_id"]),
        train_job_id=None if row["train_job_id"] is None else str(row["train_job_id"]),
        status_message=None if row["status_message"] is None else str(row["status_message"]),
        error_code=None if row["error_code"] is None else int(row["error_code"]),
        error_detail=None if row["error_detail"] is None else str(row["error_detail"]),
        error_hint=None if row["error_hint"] is None else str(row["error_hint"]),
        deploy_checks_json=(
            None if row["deploy_checks_json"] is None else str(row["deploy_checks_json"])
        ),
        claim_owner=None if row["claim_owner"] is None else str(row["claim_owner"]),
        claim_until=None if row["claim_until"] is None else str(row["claim_until"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        finished_at=None if row["finished_at"] is None else str(row["finished_at"]),
        archived_at=None if row["archived_at"] is None else str(row["archived_at"]),
        trash_id=None if row["trash_id"] is None else str(row["trash_id"]),
    )


def _initial_steps(mode: str) -> tuple[str, dict[str, str]]:
    steps = {step: "idle" for step in STEPS}
    if mode == "build":
        steps["recommend"] = "skipped"
        return "build", steps
    return "recommend", steps


def create_pipeline(
    root: Path, project: str, *, mode: str = "build", target: str = "local"
) -> PipelineRecord:
    """在同一 BEGIN IMMEDIATE 事务内检查活跃流水线并插入新记录（防并发双建）。"""
    workspace.validate_project_name(project)
    if mode not in MODES:
        raise FtwError(f"不支持的流水线模式：{mode}", code=EXIT_CONFIG)
    clean_target = target.strip()
    if not clean_target or len(clean_target) > MAX_TARGET_LEN:
        raise FtwError(f"非法的目标名称：{target!r}", code=EXIT_CONFIG)
    if clean_target.lower() == "local":
        clean_target = "local"
    current_step, steps = _initial_steps(mode)
    pipeline_id = next_id()
    now = _now()
    with jobs.transaction(root) as connection:
        active = connection.execute(
            "SELECT id FROM pipelines WHERE project = ? AND status IN ('queued', 'running')"
            " AND archived_at IS NULL LIMIT 1",
            (project,),
        ).fetchone()
        if active is not None:
            raise FtwError(
                f"工程 {project} 已有活跃流水线（{active['id']}）",
                code=EXIT_CONCURRENT,
                hint="等待当前流水线结束或先取消后再发起",
            )
        connection.execute(
            "INSERT INTO pipelines (id, project, target, mode, status, current_step,"
            " step_state, steps_json, status_message, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, 'queued', ?, 'idle', ?, '已排队等待推进', ?, ?)",
            (
                pipeline_id,
                project,
                clean_target,
                mode,
                current_step,
                json.dumps(steps, ensure_ascii=False),
                now,
                now,
            ),
        )
        row = connection.execute("SELECT * FROM pipelines WHERE id = ?", (pipeline_id,)).fetchone()
    return _to_record(row)


def _decode_keyset_cursor(cursor: str) -> tuple[str, str]:
    payload = sqlite_store.decode_cursor(cursor)
    created_at = payload.get("created_at")
    entity_id = payload.get("id")
    if (
        not isinstance(created_at, str)
        or not created_at
        or not isinstance(entity_id, str)
        or not entity_id
    ):
        raise FtwError("无效的分页游标", code=EXIT_CONFIG)
    return created_at, entity_id


def get_pipeline(root: Path, project: str, pipeline_id: str) -> PipelineRecord | None:
    """读取单条未归档流水线；jobs.db 不存在时返回 None 且零建库副作用。"""
    if not jobs.store_path(root).is_file():
        return None
    connection = jobs.connect(root)
    try:
        row = connection.execute(
            "SELECT * FROM pipelines WHERE project = ? AND id = ? AND archived_at IS NULL",
            (project, pipeline_id),
        ).fetchone()
    finally:
        connection.close()
    return _to_record(row) if row is not None else None


def list_pipelines(
    root: Path, project: str, *, limit: int = 20, cursor: str | None = None
) -> list[PipelineRecord]:
    """按工程列出未归档流水线（最新在前，支持 keyset 游标）；库不存在时直返空表。"""
    clauses = ["project = ?", "archived_at IS NULL"]
    params: list[object] = [project]
    if cursor is not None:
        cursor_created, cursor_id = _decode_keyset_cursor(cursor)
        clauses.append("(created_at < ? OR (created_at = ? AND id < ?))")
        params.extend((cursor_created, cursor_created, cursor_id))
    if not jobs.store_path(root).is_file():
        return []
    params.append(limit)
    connection = jobs.connect(root)
    try:
        rows = connection.execute(
            f"SELECT * FROM pipelines WHERE {' AND '.join(clauses)}"
            " ORDER BY created_at DESC, id DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    finally:
        connection.close()
    return [_to_record(row) for row in rows]


def active_project_pipelines(root: Path, project: str) -> list[PipelineRecord]:
    """查询指定工程全部活跃流水线（queued/running）；库不存在时直返空表。"""
    if not jobs.store_path(root).is_file():
        return []
    connection = jobs.connect(root)
    try:
        rows = connection.execute(
            "SELECT * FROM pipelines WHERE project = ? AND status IN ('queued', 'running')"
            " AND archived_at IS NULL ORDER BY created_at DESC, rowid DESC",
            (project,),
        ).fetchall()
    finally:
        connection.close()
    return [_to_record(row) for row in rows]


def cancel_pipeline(root: Path, project: str, pipeline_id: str) -> PipelineRecord:
    """原子取消流水线并释放租约；遵守 R1 绝不停止后台已启动任务。"""
    if not jobs.store_path(root).is_file():
        raise PipelineNotFoundError(f"流水线不存在：{pipeline_id}", code=EXIT_CONFIG)
    now = _now()
    with jobs.transaction(root) as connection:
        row = connection.execute(
            "SELECT * FROM pipelines WHERE project = ? AND id = ? AND archived_at IS NULL",
            (project, pipeline_id),
        ).fetchone()
        if row is None:
            raise PipelineNotFoundError(f"流水线不存在：{pipeline_id}", code=EXIT_CONFIG)
        status = str(row["status"])
        if status not in CANCELLABLE_STATUSES:
            raise FtwError(
                f"流水线状态不能取消：{status}",
                code=EXIT_INVALID_STATE,
                hint="只能取消 queued / running / paused 状态的流水线",
            )
        steps = _parse_steps(row["steps_json"])
        step = row["current_step"]
        if isinstance(step, str) and step in steps and steps[step] not in ("done", "skipped"):
            steps[step] = "cancelled"
        connection.execute(
            "UPDATE pipelines SET status = 'cancelled', step_state = 'idle', steps_json = ?,"
            " status_message = '已取消（后台任务未停止）', claim_owner = NULL, claim_until = NULL,"
            " updated_at = ?, finished_at = ? WHERE id = ? AND project = ?"
            " AND archived_at IS NULL AND status IN ('queued', 'running', 'paused')",
            (json.dumps(steps, ensure_ascii=False), now, now, pipeline_id, project),
        )
        updated = connection.execute(
            "SELECT * FROM pipelines WHERE id = ?", (pipeline_id,)
        ).fetchone()
    return _to_record(updated)


def archive_project_pipelines(
    root: Path, project: str, trash_id: str, archived_at: str
) -> list[str]:
    """将指定工程未归档流水线标为已归档，返回被归档的 pipeline_id 列表。"""
    if not jobs.store_path(root).is_file():
        return []
    with jobs.transaction(root) as connection:
        rows = connection.execute(
            "SELECT id FROM pipelines WHERE project = ? AND archived_at IS NULL",
            (project,),
        ).fetchall()
        ids = [str(row["id"]) for row in rows]
        if ids:
            connection.execute(
                "UPDATE pipelines SET archived_at = ?, trash_id = ?"
                " WHERE project = ? AND archived_at IS NULL",
                (archived_at, trash_id, project),
            )
    return ids


def restore_project_pipelines(root: Path, trash_id: str) -> int:
    """按 trash_id 恢复归档流水线。"""
    if not jobs.store_path(root).is_file():
        return 0
    with jobs.transaction(root) as connection:
        return connection.execute(
            "UPDATE pipelines SET archived_at = NULL, trash_id = NULL WHERE trash_id = ?",
            (trash_id,),
        ).rowcount


def mark_project_pipelines_purged(root: Path, trash_id: str) -> list[str]:
    """彻底删除回收站时清空 trash_id，保留 archived_at 防止同 slug 复活旧记录。"""
    if not jobs.store_path(root).is_file():
        return []
    with jobs.transaction(root) as connection:
        rows = connection.execute(
            "SELECT id FROM pipelines WHERE trash_id = ?",
            (trash_id,),
        ).fetchall()
        ids = [str(row["id"]) for row in rows]
        if ids:
            connection.execute(
                "UPDATE pipelines SET trash_id = NULL WHERE trash_id = ?",
                (trash_id,),
            )
    return ids


def _claim_next(root: Path, candidate_id: str, owner: str) -> PipelineRecord | None:
    """短 BEGIN IMMEDIATE 事务原子抢占候选行；未抢到返回 None。"""
    now = _now()
    until = _now_plus(CLAIM_LEASE_S)
    with jobs.transaction(root) as connection:
        changed = connection.execute(
            "UPDATE pipelines SET status = 'running', claim_owner = ?, claim_until = ?,"
            " updated_at = ? WHERE id = ? AND archived_at IS NULL"
            " AND status IN ('queued', 'running')"
            " AND (claim_until IS NULL OR claim_until <= ?)",
            (owner, until, now, candidate_id, now),
        ).rowcount
        if changed != 1:
            return None
        row = connection.execute("SELECT * FROM pipelines WHERE id = ?", (candidate_id,)).fetchone()
    return _to_record(row) if row is not None else None


def _update_claimed(root: Path, pipeline_id: str, owner: str, fields: dict[str, Any]) -> bool:
    """条件写回：仅当行仍由当前 owner 持有且为 running 时才更新，防覆写 cancel。"""
    unknown = set(fields) - _UPDATABLE_COLUMNS
    if unknown:
        raise ValueError(f"非法流水线更新列：{sorted(unknown)}")
    payload = dict(fields)
    payload.setdefault("updated_at", _now())
    assignments = ", ".join(f"{column} = ?" for column in payload)
    params = (*payload.values(), pipeline_id, owner)
    with jobs.transaction(root) as connection:
        changed = connection.execute(
            f"UPDATE pipelines SET {assignments} WHERE id = ? AND status = 'running'"
            " AND claim_owner = ? AND archived_at IS NULL",
            params,
        ).rowcount
    return changed == 1


class _LeaseHeartbeat:
    """长耗时执行器调用期间定期条件续租；rowcount==0 或退出时立即停跳。"""

    def __init__(
        self,
        root: Path,
        pipeline_id: str,
        owner: str,
        interval_s: float = LEASE_RENEW_INTERVAL_S,
    ) -> None:
        self._root = root
        self._pipeline_id = pipeline_id
        self._owner = owner
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            try:
                ok = _update_claimed(
                    self._root,
                    self._pipeline_id,
                    self._owner,
                    {"claim_until": _now_plus(CLAIM_LEASE_S)},
                )
            except Exception:
                continue
            if not ok:
                return

    def __enter__(self) -> _LeaseHeartbeat:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def _list_candidates(root: Path, *, include_remote: bool) -> list[str]:
    now = _now()
    target_clause = "" if include_remote else " AND target = 'local'"
    connection = jobs.connect(root)
    try:
        rows = connection.execute(
            "SELECT id FROM pipelines WHERE archived_at IS NULL"
            " AND status IN ('queued', 'running')"
            " AND (claim_until IS NULL OR claim_until <= ?)"
            f"{target_clause} ORDER BY created_at ASC, rowid ASC",
            (now,),
        ).fetchall()
    finally:
        connection.close()
    return [str(row["id"]) for row in rows]


def _fail_claimed(
    root: Path,
    record: PipelineRecord,
    owner: str,
    error: tuple[int, str, str | None, str | None],
) -> bool:
    code, detail, hint, checks_json = error
    status = "paused" if code == EXIT_APPROVAL else "failed"
    steps = _parse_steps(record.steps_json)
    if record.current_step in steps:
        steps[record.current_step] = "paused" if status == "paused" else "error"
    fields: dict[str, Any] = {
        "status": status,
        "step_state": "idle",
        "steps_json": json.dumps(steps, ensure_ascii=False),
        "status_message": detail,
        "error_code": code,
        "error_detail": detail,
        "error_hint": hint,
        "deploy_checks_json": checks_json,
        "claim_owner": None,
        "claim_until": None,
    }
    if status == "failed":
        fields["finished_at"] = _now()
    return _update_claimed(root, record.id, owner, fields)


def _fail_from_exception(
    root: Path, record: PipelineRecord, owner: str, exc: BaseException
) -> bool:
    if isinstance(exc, FtwError):
        raw_checks = getattr(exc, "checks", None)
        checks_json = (
            json.dumps(raw_checks, ensure_ascii=False) if raw_checks is not None else None
        )
        return _fail_claimed(root, record, owner, (exc.code, exc.message, exc.hint, checks_json))
    detail = f"{type(exc).__name__}: {exc}"
    return _fail_claimed(root, record, owner, (EXIT_INTERNAL, detail, None, None))


def _handle_stale_dispatch(root: Path, record: PipelineRecord, owner: str) -> None:
    active = jobs.active_project_jobs(root, record.project)
    ids = ", ".join(job.id for job in active[:5])
    note = (
        f"（检测到活跃任务：{ids}）"
        if ids
        else "（当前未检测到活跃任务，请人工核对远端或日志）"
    )
    detail = (
        f"步骤 {record.current_step or 'unknown'} 上次派发中断，状态不明，已停止自动重试{note}"
    )
    _fail_claimed(
        root,
        record,
        owner,
        (EXIT_INTERNAL, detail, "确认没有重复任务后重新发起流水线", None),
    )


def _mark_step_dispatching(root: Path, record: PipelineRecord, owner: str, step: str) -> bool:
    steps = _parse_steps(record.steps_json)
    steps[step] = "running"
    return _update_claimed(
        root,
        record.id,
        owner,
        {
            "step_state": "dispatching",
            "steps_json": json.dumps(steps, ensure_ascii=False),
            "status_message": f"正在派发步骤：{step}",
        },
    )


def _step_recommend(
    root: Path, record: PipelineRecord, owner: str, executors: PipelineExecutors
) -> None:
    with _LeaseHeartbeat(root, record.id, owner):
        executors.apply_recommend(root, record.project, record.target)
    steps = _parse_steps(record.steps_json)
    steps["recommend"] = "done"
    if not _update_claimed(
        root,
        record.id,
        owner,
        {
            "steps_json": json.dumps(steps, ensure_ascii=False),
            "current_step": "build",
            "step_state": "idle",
            "status_message": "推荐配置已应用，待数据构建",
            "claim_owner": None,
            "claim_until": None,
        },
    ):
        logger.warning("pipeline %s lost lease after recommend", record.id)
        return


def _apply_build_outcome(
    root: Path, record: PipelineRecord, owner: str, job: jobs.Job
) -> None:
    steps = _parse_steps(record.steps_json)
    if job.status == "succeeded":
        steps["build"] = "done"
        fields: dict[str, Any] = {
            "steps_json": json.dumps(steps, ensure_ascii=False),
            "current_step": "audit",
            "step_state": "idle",
            "status_message": "数据构建完成，待泄漏审计",
            "claim_owner": None,
            "claim_until": None,
        }
        if not _update_claimed(root, record.id, owner, fields):
            logger.warning("pipeline %s lost lease after build succeeded", record.id)
            return
    elif job.status == "cancelled":
        steps["build"] = "cancelled"
        fields = {
            "status": "cancelled",
            "step_state": "idle",
            "steps_json": json.dumps(steps, ensure_ascii=False),
            "status_message": f"数据构建已取消（{job.id}）",
            "claim_owner": None,
            "claim_until": None,
            "finished_at": _now(),
        }
        if not _update_claimed(root, record.id, owner, fields):
            logger.warning("pipeline %s lost lease after build cancelled", record.id)
            return
    elif job.status in ("failed", "lost"):
        code = job.exit_code if job.exit_code else EXIT_INTERNAL
        detail = f"数据构建{job.status}（{job.id}）"
        if not _fail_claimed(root, record, owner, (code, detail, "查看构建任务日志", None)):
            logger.warning("pipeline %s lost lease after build %s", record.id, job.status)
            return
    else:
        if not _update_claimed(
            root, record.id, owner, {"step_state": "idle", "claim_owner": None, "claim_until": None}
        ):
            logger.warning("pipeline %s lost lease while releasing build poll", record.id)
            return


def _poll_build_job(root: Path, record: PipelineRecord, owner: str, job_id: str) -> None:
    try:
        job = jobs.get_job(root, job_id)
    except FtwError:
        _fail_claimed(
            root,
            record,
            owner,
            (EXIT_CONFIG, f"构建任务不存在：{job_id}", "请检查 state/jobs.db", None),
        )
        return
    _apply_build_outcome(root, record, owner, job)


def _step_build(
    root: Path, record: PipelineRecord, owner: str, executors: PipelineExecutors
) -> None:
    if record.build_job_id is not None:
        _poll_build_job(root, record, owner, record.build_job_id)
        return
    if not _mark_step_dispatching(root, record, owner, "build"):
        return
    with _LeaseHeartbeat(root, record.id, owner):
        job = executors.start_build(root, record.project)
    steps = _parse_steps(record.steps_json)
    steps["build"] = "running"
    if not _update_claimed(
        root,
        record.id,
        owner,
        {
            "build_job_id": job.id,
            "step_state": "idle",
            "steps_json": json.dumps(steps, ensure_ascii=False),
            "status_message": f"数据构建运行中（{job.id}）",
            "claim_owner": None,
            "claim_until": None,
        },
    ):
        logger.warning("pipeline %s lost lease after starting build job %s", record.id, job.id)
        return


def _step_audit(
    root: Path, record: PipelineRecord, owner: str, executors: PipelineExecutors
) -> None:
    with _LeaseHeartbeat(root, record.id, owner):
        report = executors.run_audit(root, record.project)
    if not report.get("ok", False):
        code = int(report.get("exit_code") or EXIT_LEAK)
        message = str(report.get("message") or "数据泄漏审计未通过")
        raise FtwError(message, code=code, hint="先修复数据分片重叠或缺失再运行训练")
    steps = _parse_steps(record.steps_json)
    steps["audit"] = "done"
    if not _update_claimed(
        root,
        record.id,
        owner,
        {
            "steps_json": json.dumps(steps, ensure_ascii=False),
            "current_step": "train",
            "step_state": "idle",
            "status_message": "泄漏审计通过，待启动训练",
            "claim_owner": None,
            "claim_until": None,
        },
    ):
        logger.warning("pipeline %s lost lease after audit", record.id)
        return


def _finish_train_succeeded(
    root: Path, record: PipelineRecord, owner: str, job_id: str
) -> None:
    steps = _parse_steps(record.steps_json)
    steps["train"] = "done"
    if not _update_claimed(
        root,
        record.id,
        owner,
        {
            "train_job_id": job_id,
            "step_state": "idle",
            "steps_json": json.dumps(steps, ensure_ascii=False),
            "status": "succeeded",
            "status_message": f"训练任务已派发（{job_id}）",
            "claim_owner": None,
            "claim_until": None,
            "finished_at": _now(),
        },
    ):
        logger.warning("pipeline %s lost lease after starting train job %s", record.id, job_id)
        return


def _handle_remote_rejection(
    root: Path, record: PipelineRecord, owner: str, meta: dict[str, Any]
) -> None:
    code = int(meta.get("code") or EXIT_INTERNAL)
    detail = str(meta.get("message") or meta.get("detail") or "远端派发被拒绝")
    hint = str(meta["hint"]) if meta.get("hint") else None
    checks = meta.get("checks")
    checks_json = json.dumps(checks, ensure_ascii=False) if checks is not None else None
    _fail_claimed(root, record, owner, (code, detail, hint, checks_json))


def _step_train(
    root: Path, record: PipelineRecord, owner: str, executors: PipelineExecutors
) -> None:
    if record.train_job_id is not None:
        _finish_train_succeeded(root, record, owner, record.train_job_id)
        return
    if record.target == "local":
        if not _mark_step_dispatching(root, record, owner, "train"):
            return
        with _LeaseHeartbeat(root, record.id, owner):
            job = executors.start_train(root, record.project)
        _finish_train_succeeded(root, record, owner, job.id)
        return
    dispatch_train = executors.dispatch_train
    if dispatch_train is None:
        if not _update_claimed(
            root,
            record.id,
            owner,
            {"step_state": "idle", "claim_owner": None, "claim_until": None},
        ):
            logger.warning("pipeline %s lost lease while deferring remote train", record.id)
        return
    if not _mark_step_dispatching(root, record, owner, "train"):
        return
    with _LeaseHeartbeat(root, record.id, owner):
        accepted, maybe_job, meta = dispatch_train(root, record.project, record.target)
        if not accepted:
            _handle_remote_rejection(root, record, owner, meta)
            return
        if maybe_job is None:
            raise FtwError("远端派发未返回任务 ID", code=EXIT_INTERNAL)
        job = maybe_job
    _finish_train_succeeded(root, record, owner, job.id)


def _run_claimed_step(
    root: Path, record: PipelineRecord, owner: str, executors: PipelineExecutors
) -> None:
    if record.step_state == "dispatching":
        _handle_stale_dispatch(root, record, owner)
        return
    manifest = root / "projects" / record.project / "project.yaml"
    if not manifest.is_file():
        _fail_claimed(
            root,
            record,
            owner,
            (EXIT_CONFIG, f"工程已不存在或已移入回收站：{record.project}", None, None),
        )
        return
    handlers = {
        "recommend": _step_recommend,
        "build": _step_build,
        "audit": _step_audit,
        "train": _step_train,
    }
    handler = handlers.get(record.current_step or "")
    if handler is None:
        _fail_claimed(
            root,
            record,
            owner,
            (EXIT_CONFIG, f"未知流水线步骤：{record.current_step!r}", None, None),
        )
        return
    try:
        handler(root, record, owner, executors)
    except Exception as exc:
        _fail_from_exception(root, record, owner, exc)


def advance_pipelines(
    root: Path, executors: PipelineExecutors, *, owner: str = "worker"
) -> int:
    """扫描未认领活跃流水线并单步幂等推进；返回本轮实际认领处理的条数。"""
    if not jobs.store_path(root).is_file():
        return 0
    include_remote = executors.dispatch_train is not None
    candidates = _list_candidates(root, include_remote=include_remote)
    processed = 0
    for candidate_id in candidates:
        try:
            lease_owner = f"{owner}:{uuid.uuid4().hex[:8]}"
            record = _claim_next(root, candidate_id, lease_owner)
            if record is None:
                continue
            processed += 1
            _run_claimed_step(root, record, lease_owner, executors)
        except Exception as exc:  # 单条候选故障不得阻塞后续流水线推进
            logger.warning("pipeline candidate %s advance failed: %s", candidate_id, exc)
    return processed
