"""detached 任务的执行体：`python -m ftflow.supervisor.worker <root> <job_id>`。

自己写日志、自己结束 Job 状态；进程被杀时由 `reap` 兜底。
"""

from __future__ import annotations

import subprocess
import sys
import traceback
from pathlib import Path

from ftflow.core import jobs
from ftflow.core.errors import FtwError

INTERNAL_EXIT = 9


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
                    [sys.executable, "build_data.py"],
                    cwd=project_dir,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                exit_code = completed.returncode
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
