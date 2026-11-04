"""detached 任务的执行体：`python -m ftflow.supervisor.worker <root> <job_id>`。

自己写日志、自己结束 Job 状态；进程被杀时由 `reap` 兜底。
心跳每 5 秒刷新一次（NFR-13 要求 ≤10 秒）；失败按 runtime.restart 上限重启（NFR-14）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from ftflow.core import jobs, runner
from ftflow.core.errors import FtwError
from ftflow.supervisor import service

INTERNAL_EXIT = 9
PYTHON_ENV = "FTFLOW_PYTHON"
SERVE_PORT = "8000"
HEARTBEAT_INTERVAL_S = 5.0
LOCK_FDS_ENV = "FTFLOW_LOCK_FDS"
DIAGNOSIS_LINES = 20


def _python() -> str:
    """评测/服务用 FTFLOW_PYTHON 指向装了推理依赖的解释器。"""
    return os.environ.get(PYTHON_ENV) or sys.executable


def _lock_fds() -> tuple[int, ...]:
    """控制面传下来的锁 fd；交给训练子进程继承，锁随训练存活而保持。"""
    raw = os.environ.get(LOCK_FDS_ENV, "")
    fds: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item.isdigit():
            continue
        fds.append(int(item))
    return tuple(fds)


def _argv(job: jobs.Job, project_dir: Path) -> list[str]:
    """优先用任务记录里的结构化 argv；没有再按 kind 兜底重建。

    端口从任务记录的 port 字段取，不再从展示字符串里正则抠（AGENTS §4 #8）。
    """
    if job.argv:
        return list(job.argv)
    if job.kind.startswith("train."):
        from ftflow.adapters import llamafactory

        return llamafactory.train_argv(project_dir)
    if job.kind.endswith(".container"):
        from ftflow.adapters import container

        return container.build_command(project_dir)
    if job.kind == "eval.compare":
        return [_python(), "eval.py"]
    if job.kind == "serve.http":
        return [_python(), "serve/app.py", "--port", str(job.port or SERVE_PORT)]
    return [sys.executable, "build_data.py"]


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

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=HEARTBEAT_INTERVAL_S)
        self._path.unlink(missing_ok=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._write()
            self._stop.wait(HEARTBEAT_INTERVAL_S)

    def _write(self) -> None:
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


def _others_in_group() -> list[int]:
    """本进程组里除自己以外还活着的 pid；拿不到就当没有（宁可少重启也不误杀）。"""
    return [pid for pid in service.group_members(os.getpgrp()) if pid != os.getpid()]


def _run_child(argv: list[str], project_dir: Path, log: Any) -> int:
    """跑一次子进程；锁 fd 传下去，训练进程活着就还占着锁。"""
    try:
        completed = subprocess.run(
            argv,
            cwd=project_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            pass_fds=_lock_fds(),
        )
        return completed.returncode
    except OSError:
        log.write(traceback.format_exc())
        return INTERNAL_EXIT


def _write_diagnosis(root: Path, job: jobs.Job, exit_code: int, restarts: int) -> Path:
    """重启用尽时的诊断说明：证据（退出码、重启次数、日志尾部）与建议。"""
    target = root / job.log_path
    tail: list[str] = []
    if target.is_file():
        tail = target.read_text(encoding="utf-8", errors="replace").splitlines()[-DIAGNOSIS_LINES:]
    lines = [
        f"# 任务诊断：{job.id}",
        "",
        f"- 工程：{job.project}",
        f"- 任务类型：{job.kind}",
        f"- 最终退出码：{exit_code}",
        f"- 已重启次数：{restarts}",
        f"- 日志：{job.log_path}",
        "",
        "## 结论",
        "",
        f"按 runtime.restart 的上限重启 {restarts} 次仍失败，任务终态 failed。",
        "先看下面的日志尾部定位原因；配置变了就改回原配置后 `ftflow retry`，",
        "否则按新超参起一次新训练（旧 adapter 先 merge，AGENTS R9）。",
        "",
        "## 日志尾部",
        "",
        "```",
        *tail,
        "```",
    ]
    path = _diagnosis_path(root, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _diagnosis_path(root: Path, job: jobs.Job) -> Path:
    """诊断说明放在工程的运行目录里；没有运行目录就放日志旁边。"""
    if job.run_dir:
        project_dir = root / "projects" / job.project
        candidate = project_dir / job.run_dir / "diagnosis.md"
        if candidate.parent.is_dir():
            return candidate
    return root / "state" / "logs" / f"{job.id}-diagnosis.md"


def _run_with_restart(
    root: Path,
    job: jobs.Job,
    argv: list[str],
    log: Any,
    heartbeat: _Heartbeat,
) -> tuple[int, int]:
    """跑子进程；非零退出按 runtime.restart 上限重启（退避 10/30/60）。

    重启前上一轮的子进程已经被 subprocess.run 回收，不可能还有训练在跑，
    所以不会打断活着的训练（AGENTS R1）。
    """
    project_dir = root / "projects" / job.project
    settings = runner.runtime_settings(project_dir)
    restarts = jobs.count_events(root, job.id, actor=jobs.ACTOR_SUPERVISOR, to_status="running")
    exit_code = _run_child(argv, project_dir, log)
    while exit_code != 0 and restarts < settings.restart_max:
        alive = _others_in_group()
        if alive:
            # 组里还有别的进程在跑：不能起第二次（AGENTS R1 不打断在跑的进程）
            log.write(f"\n[restart] 进程组里还有活进程 {alive}，不重启，等它们退出\n")
            log.flush()
            break
        backoff = settings.backoff_at(restarts)
        jobs.append_event(
            root,
            jobs.Event(
                job.id,
                "running",
                "running",
                jobs.ACTOR_SUPERVISOR,
                f"第 {restarts + 1}/{settings.restart_max} 次重启",
                {"exit_code": exit_code, "backoff_s": backoff},
            ),
        )
        log.write(f"\n[restart] 第 {restarts + 1} 次重启，退避 {backoff}s，退出码 {exit_code}\n")
        log.flush()
        heartbeat.phase("backoff")
        time.sleep(backoff)
        heartbeat.phase("running")
        exit_code = _run_child(argv, project_dir, log)
        restarts += 1
    if exit_code != 0 and restarts >= settings.restart_max:
        jobs.append_event(
            root,
            jobs.Event(
                job.id,
                "running",
                "failed",
                jobs.ACTOR_SUPERVISOR,
                f"重启 {restarts} 次仍失败，终态 failed",
                {"exit_code": exit_code},
            ),
        )
        _write_diagnosis(root, job, exit_code, restarts)
    return exit_code, restarts


def _write_run_artifacts(root: Path, job: jobs.Job, exit_code: int, started: float) -> None:
    """detached 收尾也落五件套里的摘要与状态（AGENTS §6.7 #5）。"""
    project_dir = root / "projects" / job.project
    run = runner.run_context(project_dir, job)
    if run is None:
        return
    runner.write_summary(run, job.id, job.log_path, exit_code, time.monotonic() - started)
    runner.write_run_state(run.run_dir, job.id, "done", "finished")


def main(args: list[str]) -> int:
    if len(args) != 2:
        print("用法：python -m ftflow.supervisor.worker <workspace> <job-id>", file=sys.stderr)
        return INTERNAL_EXIT
    root, job_id = Path(args[0]), args[1]
    job = jobs.get_job(root, job_id)
    log_path = root / job.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    project_dir = root / "projects" / job.project
    exit_code = INTERNAL_EXIT
    started = time.monotonic()
    heartbeat = _Heartbeat(root, job_id, os.getpid(), os.getpgrp())
    heartbeat.start()

    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"job {job.id} {job.kind} start\ncommand: {job.command}\n")
            log.flush()
            heartbeat.phase("running")
            try:
                exit_code, _ = _run_with_restart(
                    root, job, _argv(job, project_dir), log, heartbeat
                )
            except FtwError as exc:
                log.write(f"配置错误：{exc.message}\n{exc.hint or ''}\n")
                exit_code = exc.code
            except OSError:
                log.write(traceback.format_exc())
                exit_code = INTERNAL_EXIT
            log.write(f"\nexit={exit_code}\n")
    except OSError:
        exit_code = INTERNAL_EXIT
    finally:
        try:
            jobs.mark_finished(root, job_id, exit_code)
        except FtwError:
            pass  # 已被 reap 收尾，不再重复迁移状态
        finally:
            _write_run_artifacts(root, job, exit_code, started)
            heartbeat.stop()
            service.pid_path(root, job_id).unlink(missing_ok=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
