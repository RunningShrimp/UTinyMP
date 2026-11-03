"""detached 任务的执行体：`python -m ftflow.supervisor.worker <root> <job_id>`。

自己写日志、自己结束 Job 状态；进程被杀时由 `reap` 兜底。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

from ftflow.core import jobs
from ftflow.core.errors import FtwError

INTERNAL_EXIT = 9
PYTHON_ENV = "FTFLOW_PYTHON"
PORT_RE = re.compile(r"--port (\d+)")
SERVE_PORT = "8000"


def _python() -> str:
    """评测/服务用 FTFLOW_PYTHON 指向装了推理依赖的解释器。"""
    return os.environ.get(PYTHON_ENV) or sys.executable


def _argv(job: jobs.Job, project_dir: Path) -> list[str]:
    """容器任务走 podman；其余直接跑生成物里的脚本。"""
    if job.kind.startswith("train."):
        from ftflow.adapters import llamafactory

        return llamafactory.train_argv(project_dir)
    if job.kind.endswith(".container"):
        from ftflow.adapters import container

        return container.build_command(project_dir)
    if job.kind == "eval.compare":
        return [_python(), "eval.py"]
    if job.kind == "serve.http":
        match = PORT_RE.search(job.command)
        return [_python(), "serve/app.py", "--port", match.group(1) if match else SERVE_PORT]
    return [sys.executable, "build_data.py"]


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

    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"job {job.id} {job.kind} start\ncommand: {job.command}\n")
            log.flush()
            try:
                completed = subprocess.run(
                    _argv(job, project_dir),
                    cwd=project_dir,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                exit_code = completed.returncode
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
            (root / "state" / "jobs" / f"{job_id}.pid").unlink(missing_ok=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
