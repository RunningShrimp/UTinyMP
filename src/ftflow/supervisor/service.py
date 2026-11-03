"""后台任务启动与回收（host 模式）。

容器模式等 podman 可用后接入；这里先把「detached + pid 回收」跑通。
R1：不杀进程；回收只处理「进程已消失但状态仍是 running」的失联任务。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ftflow.core import jobs
from ftflow.core.errors import FtwError
from ftflow.core.runner import describe_command

PID_DIR = "state/jobs"
INTERNAL_EXIT = 9


def pid_path(root: Path, job_id: str) -> Path:
    return root / PID_DIR / f"{job_id}.pid"


def _alive(pid: int) -> bool:
    """os.kill(pid, 0)：进程在则 True；无权限也按存活算。"""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def start_detached(
    root: Path, project_dir: Path, name: str, use_container: bool = False
) -> jobs.Job:
    """起一个独立会话的后台 Worker；立即返回 running 的 Job。"""
    script = project_dir / "build_data.py"
    if not script.is_file():
        raise FtwError(f"工程缺少 build_data.py：{name}", hint="先 ftflow regenerate 或 ftflow new")

    kind, command, _ = describe_command(project_dir, use_container)
    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(root, job_id, name, kind, f"{command}（detached）", log_relative)
    jobs.mark_running(root, job_id)

    pid_dir = root / PID_DIR
    pid_dir.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "ftflow.supervisor.worker", str(root), job_id]
    try:
        child = subprocess.Popen(
            argv,
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as exc:
        jobs.mark_finished(root, job_id, INTERNAL_EXIT)
        raise FtwError(f"后台任务启动失败：{exc}", hint="检查 venv 里的 ftflow 是否可用") from exc

    pid_path(root, job_id).write_text(str(child.pid), encoding="utf-8")
    return jobs.get_job(root, job_id)


def reap(root: Path) -> list[jobs.Job]:
    """把「进程已消失但仍是 running」的任务标 failed；顺带清理已结束任务的 pid 文件。"""
    reaped: list[jobs.Job] = []
    for job in jobs.list_jobs(root, limit=100):
        path = pid_path(root, job.id)
        if job.status != "running":
            path.unlink(missing_ok=True)
            continue
        if not path.is_file():
            continue
        try:
            pid = int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pid = 0
        if pid and _alive(pid):
            continue
        log_path = root / job.log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n[reap] 进程已消失但任务未收尾，标记 failed\n")
        jobs.mark_finished(root, job.id, INTERNAL_EXIT)
        path.unlink(missing_ok=True)
        reaped.append(jobs.get_job(root, job.id))
    return reaped
