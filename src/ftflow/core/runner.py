"""同步执行生成工程的数据构建，并把结果记进 JobStore。

M2 第一段：控制面起子进程、收输出、落日志；后台托管由 supervisor 接管。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ftflow.core import jobs
from ftflow.core.errors import FtwError

TIMEOUT_SECONDS = 600
TIMEOUT_EXIT = 124
INTERNAL_EXIT = 9


def _as_text(chunk: str | bytes | None) -> str:
    if chunk is None:
        return ""
    return chunk if isinstance(chunk, str) else chunk.decode("utf-8", "replace")


def run_build(root: Path, project_dir: Path, name: str) -> jobs.Job:
    """执行 `build_data.py` 一次；退出码原样写回 Job 与调用方。"""
    script = project_dir / "build_data.py"
    if not script.is_file():
        raise FtwError(f"工程缺少 build_data.py：{name}", hint="先 ftflow regenerate 或 ftflow new")

    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    command = f"{sys.executable} build_data.py"
    jobs.create_job(root, job_id, name, "data.build", command, log_relative)
    jobs.mark_running(root, job_id)

    try:
        completed = subprocess.run(
            [sys.executable, "build_data.py"],
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
        output = completed.stdout + completed.stderr
        exit_code = completed.returncode
    except subprocess.TimeoutExpired as exc:
        partial = _as_text(exc.stdout) + _as_text(exc.stderr)
        output = f"{partial}\n超时 {TIMEOUT_SECONDS}s，任务被终止\n"
        exit_code = TIMEOUT_EXIT
    except OSError as exc:
        output = f"启动失败：{exc}\n"
        exit_code = INTERNAL_EXIT

    log_path = root / log_relative
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output, encoding="utf-8")
    jobs.mark_finished(root, job_id, exit_code)
    return jobs.get_job(root, job_id)
