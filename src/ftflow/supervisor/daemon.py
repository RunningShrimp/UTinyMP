"""常驻 supervisor：盯后台任务、收尾、报托管状态。

对应 PRD US-MGR-002 的三条：
- `ftflow daemon status`：supervisor PID、托管任务数、各任务容器 ID、最近心跳。
- `ftflow daemon start`：起常驻进程；supervisor 被误杀后重新接管——已在跑的容器不重启，只重新挂心跳。
- `ftflow daemon stop`：停 supervisor；后台任务是独立会话，不跟着停。

红线（AGENTS R1）：daemon 只读任务状态、只收尾「进程已经消失」的任务，
不杀也不重启在跑的训练；接管时同样不碰活着的容器。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ftflow.core import audit, generator, hardware, importer, jobs, pipelines, runner
from ftflow.core.errors import EXIT_CONFIG, EXIT_QUALITY_GATE, FtwError
from ftflow.deploy import dispatch
from ftflow.supervisor import monitor, service

STATE_PATH = "state/daemon.json"
LOG_PATH = "state/logs/daemon.log"
MODULE = "ftflow.supervisor.daemon"
# 心跳 5 秒刷新一次（NFR-13 要求 ≤10 秒），daemon 跟着这个节奏扫一遍。
POLL_INTERVAL_S = 5.0
STOP_GRACE_S = 5.0
PS_TIMEOUT = 5
STOP_POLL_S = 0.1
START_WAIT_S = 5.0
# stop 收尸的总超时：supervisor 死透但状态文件残留时最多等这么久。
REAP_TIMEOUT_S = 5.0
# 停止标记的检查间隔：信号来了最多等这么久就退出。
TICK_S = 0.2
# 收到 SIGTERM/SIGINT 后置位；信号处理器在主线程里跑，别碰锁。
_STOP = False
EXIT_INTERNAL = 9


def state_path(root: Path) -> Path:
    return root / STATE_PATH


def read_state(root: Path) -> dict[str, Any] | None:
    """读 supervisor 状态；没有或坏掉都当没有。"""
    path = state_path(root)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def write_state(root: Path, payload: dict[str, Any]) -> Path:
    """原子写状态文件：先写临时文件再 replace，避免半截文件被读成空状态。"""
    path = state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)
    return path


def managed_jobs(root: Path) -> list[dict[str, Any]]:
    """扫任务库与 pid 文件，列出还在跑的任务（只看，不碰它们）。"""
    managed: list[dict[str, Any]] = []
    for job in jobs.active_jobs(root):
        if job.status != "running":
            continue
        info = service.read_pid_file(root, job.id)
        beat = service.read_heartbeat(root, job.id) or {}
        managed.append(
            {
                "job_id": job.id,
                "project": job.project,
                "kind": job.kind,
                "pid": info.pid if info else None,
                "pgid": info.pgid if info else None,
                "container": (
                    runner.container_name(job.id) if job.kind.endswith(".container") else None
                ),
                "heartbeat_at": beat.get("at"),
                "phase": beat.get("phase"),
            }
        )
    return managed


def refresh(root: Path) -> dict[str, Any]:
    """刷新状态文件：PID、启动时间与托管任务清单。"""
    state = read_state(root) or {}
    payload = {
        "pid": state.get("pid", os.getpid()),
        "started_at": state.get("started_at", runner.timestamp()),
        "updated_at": runner.timestamp(),
        "root": str(root),
        "managed": managed_jobs(root),
    }
    write_state(root, payload)
    return payload


def _age(value: Any) -> int | None:
    """心跳距今多少秒；时间戳坏了就返回 None（不假装新鲜）。"""
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return max(0, int((datetime.now(UTC) - moment).total_seconds()))


def _spawn(root: Path) -> subprocess.Popen[bytes]:
    """起 supervisor 进程：独立会话，父进程退出不影响它。"""
    log_path = root / LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("ab")
    try:
        return subprocess.Popen(
            [sys.executable, "-m", MODULE, str(root)],
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as exc:
        raise FtwError(f"supervisor 启动失败：{exc}", code=EXIT_INTERNAL) from exc
    finally:
        handle.close()


def _is_zombie(pid: int) -> bool:
    """进程是不是僵尸：僵尸算已经退出，只是父进程还没回收。

    `os.kill(pid, 0)` 对僵尸仍然成功，不看状态会把死掉的 supervisor 报成活着。
    """
    try:
        completed = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=PS_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if completed.returncode != 0:
        return False
    return completed.stdout.strip().startswith("Z")


def _alive(pid: int) -> bool:
    """supervisor 进程还在吗：僵尸算死。"""
    return service.alive(pid) and not _is_zombie(pid)


def _reap_child(pid: int) -> None:
    """如果是本进程的子进程，收走它的僵尸状态；不是子进程就忽略。

    单发 WNOHANG 会扑空（supervisor 刚收到 SIGTERM 还没死透），之后没人再收，
    留下僵尸让 alive() 一直报活；轮询到 waitpid 返回 pid 或抛 ECHILD
    （不是本进程的子进程，或已收走）为止，总超时兜底，别让 stop 卡住。
    """
    deadline = time.monotonic() + REAP_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            done, _status = os.waitpid(pid, os.WNOHANG)
        except OSError:
            return  # ECHILD：不是子进程或已被收走
        if done == pid:
            return
        time.sleep(STOP_POLL_S)


def start(root: Path) -> dict[str, Any]:
    """起常驻 supervisor；已在跑就报「已在跑」，被误杀后重新接管在跑的任务。"""
    state = read_state(root)
    if state is not None and _alive(state.get("pid", -1)):
        rows = _rows(state.get("managed") or [])
        return {
            "status": "already_running",
            "pid": state.get("pid"),
            "managed_count": len(rows),
            "managed": rows,
        }
    # 残留状态先清掉：旧 pid 已经不在，不能当成活的。
    state_path(root).unlink(missing_ok=True)
    child = _spawn(root)
    deadline = time.monotonic() + START_WAIT_S
    while time.monotonic() < deadline:
        payload = read_state(root)
        if payload is not None and payload.get("pid") == child.pid:
            rows = _rows(payload.get("managed") or [])
            return {
                "status": "started",
                "pid": child.pid,
                "started_at": payload.get("started_at"),
                "managed_count": len(rows),
                "managed": rows,
            }
        time.sleep(STOP_POLL_S)
    raise FtwError(
        "supervisor 启动超时",
        code=EXIT_INTERNAL,
        hint=f"看 {LOG_PATH} 里的输出",
    )


def stop(root: Path) -> dict[str, Any]:
    """停 supervisor；后台任务是独立会话，不跟着停。"""
    state = read_state(root)
    if state is None:
        raise FtwError(
            "supervisor 没在跑",
            code=EXIT_CONFIG,
            hint="用 ftflow daemon status 确认",
        )
    pid = state.get("pid")
    managed = state.get("managed") or []
    if not isinstance(pid, int) or not _alive(pid):
        state_path(root).unlink(missing_ok=True)
        return {"status": "not_running", "pid": pid, "managed_count": len(managed)}
    os.kill(pid, signal.SIGTERM)
    # 等 supervisor 自己收尾（它会删掉状态文件）；超时也不动在跑的任务（R1）。
    deadline = time.monotonic() + STOP_GRACE_S
    while time.monotonic() < deadline and state_path(root).is_file():
        time.sleep(STOP_POLL_S)
    state_path(root).unlink(missing_ok=True)
    _reap_child(pid)
    return {"status": "stopped", "pid": pid, "managed_count": len(managed)}


def _rows(managed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """补上容器 ID 与心跳年龄：这两样得现查（podman / 当前时间）。"""
    ids = (
        runner.running_container_ids()
        if any(item.get("container") for item in managed)
        else {}
    )
    rows: list[dict[str, Any]] = []
    for item in managed:
        row = dict(item)
        name = row.get("container")
        row["container_id"] = ids.get(name) if isinstance(name, str) else None
        row["heartbeat_age_s"] = _age(row.get("heartbeat_at"))
        rows.append(row)
    return rows


def status(root: Path) -> dict[str, Any]:
    """supervisor 状态：PID、托管任务数、各任务容器 ID 与最近心跳。"""
    state = read_state(root)
    if state is None:
        return {
            "running": False,
            "pid": None,
            "managed_count": 0,
            "managed": [],
            "reason": "没在跑",
        }
    pid = state.get("pid")
    if not isinstance(pid, int) or not _alive(pid):
        return {
            "running": False,
            "pid": pid,
            "managed_count": len(state.get("managed") or []),
            "managed": [],
            "reason": "supervisor 已退出（状态文件是残留）",
        }
    rows = _rows(state.get("managed") or [])
    return {
        "running": True,
        "pid": pid,
        "started_at": state.get("started_at"),
        "updated_at": state.get("updated_at"),
        "managed_count": len(rows),
        "managed": rows,
    }


def _wait_or_stop(seconds: float) -> None:
    """等一会儿，但每 TICK_S 看一次停止标记：信号来了要尽快退出。

    用普通变量而不是 Event：信号处理器在主线程里跑，抢同一把锁会死锁。
    """
    deadline = time.monotonic() + seconds
    while not _STOP and time.monotonic() < deadline:
        time.sleep(TICK_S)


def apply_recommend_for_pipeline(root: Path, project: str, target: str) -> dict[str, Any]:
    proj_dir = root / "projects" / project
    chosen = generator.recommend_target(proj_dir, target)
    profile = hardware.profile(chosen, root)
    recommendation = generator.project_recommendation(proj_dir, profile)
    if not recommendation.choices:
        raise FtwError(
            "没有可写入的主推荐（task 不受支持或候选都放不下）",
            code=EXIT_CONFIG,
            hint="先换 target 或调整数据规模，再应用推荐",
        )
    diff = generator.apply_recommendation(proj_dir, recommendation.choices[0], chosen)
    payload: dict[str, Any] = {
        "project": project,
        "target": chosen,
        "applied": True,
        **recommendation.model_dump(mode="json"),
        "spec_diff": diff,
    }
    generator.save_recommend_card(root, project, payload)
    return payload


def _start_build_for_pipeline(root: Path, project: str) -> jobs.Job:
    proj_dir = root / "projects" / project
    raw_path = proj_dir / importer.SOURCE_DIR / importer.TARGET
    if raw_path.is_file():
        count = importer.count_effective_rows(raw_path, stop_at=importer.READINESS_MIN_ROWS)
        if count < importer.READINESS_MIN_ROWS:
            readiness = importer.assess_readiness(count)
            raise FtwError(
                str(readiness["message"]),
                code=EXIT_QUALITY_GATE,
                hint=str(readiness["advice"]),
            )
    kind, command, argv = runner.describe_build(proj_dir, False)
    return service.start_detached(root, project, kind, command, argv=argv)


def run_audit_for_pipeline(root: Path, project: str) -> dict[str, Any]:
    proj_dir = root / "projects" / project
    report = audit.audit_overlaps(proj_dir, require_splits=True)
    leakage_path = proj_dir / "reports" / "leakage.json"
    leakage_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = leakage_path.parent / f".leakage.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, leakage_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return report


def _start_train_for_pipeline(root: Path, project: str) -> jobs.Job:
    proj_dir = root / "projects" / project
    kind, command, argv = runner.describe_train(proj_dir)
    return service.start_detached(root, project, kind, command, argv=argv)


def _local_pipeline_executors() -> pipelines.PipelineExecutors:
    """daemon 仅注入本地执行体（dispatch_train=None），远端流水线留给 ftflow web。"""
    return pipelines.PipelineExecutors(
        apply_recommend=apply_recommend_for_pipeline,
        start_build=_start_build_for_pipeline,
        run_audit=run_audit_for_pipeline,
        start_train=_start_train_for_pipeline,
        dispatch_train=None,
    )


def main(args: list[str]) -> int:
    """supervisor 主循环：收尾消失的任务 + 刷新托管清单。"""
    if len(args) != 1:
        print(f"用法：python -m {MODULE} <workspace>", file=sys.stderr)
        return EXIT_INTERNAL
    root = Path(args[0]).expanduser().resolve()

    def _handle(signum: int, frame: Any) -> None:
        global _STOP
        _STOP = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    write_state(
        root,
        {
            "pid": os.getpid(),
            "pgid": os.getpgrp(),
            "started_at": runner.timestamp(),
            "updated_at": runner.timestamp(),
            "root": str(root),
            "managed": managed_jobs(root),
        },
    )
    local_executors = _local_pipeline_executors()
    try:
        while not _STOP:
            # reap 只把「进程已消失」的任务标失败，不碰活着的（R1）。
            service.reap(root)
            # 远端 detached 任务增量遥测同步与终态回收（ADR-0032 D3）。
            try:
                dispatch.sync_remote_jobs(root, on_terminal=service.notify_job_terminal)
            except Exception as exc:  # 远端同步故障不能拖垮 daemon 主循环
                print(f"remote sync 轮询失败：{exc}", file=sys.stderr)
            # 监控评估（05-ops §3）：只产 findings/告警信号，不碰进程（REQ-OPS-001）。
            try:
                monitor.poll(root)
            except Exception as exc:  # 监控故障不能拖垮 daemon 主循环
                print(f"monitor 轮询失败：{exc}", file=sys.stderr)
            try:
                pipelines.advance_pipelines(root, local_executors, owner="daemon")
            except Exception as exc:  # 流水线故障不能拖垮 daemon 主循环
                print(f"pipeline 推进失败：{exc}", file=sys.stderr)
            refresh(root)
            _wait_or_stop(POLL_INTERVAL_S)
    finally:
        state = read_state(root)
        if state is not None and state.get("pid") == os.getpid():
            state_path(root).unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
