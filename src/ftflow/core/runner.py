"""执行生成工程的数据构建或训练，并把结果记进 JobStore。

host 模式直接跑生成物；容器模式走 podman（ADR-0002）；训练只经引擎 CLI。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ftflow.adapters import container, llamafactory
from ftflow.core import jobs
from ftflow.core.errors import FtwError

TIMEOUT_SECONDS = 3600
TIMEOUT_EXIT = 124
INTERNAL_EXIT = 9


def _as_text(chunk: str | bytes | None) -> str:
    if chunk is None:
        return ""
    return chunk if isinstance(chunk, str) else chunk.decode("utf-8", "replace")


def describe_build(project_dir: Path, use_container: bool) -> tuple[str, str, list[str]]:
    """返回 (kind, 展示用命令, argv)。"""
    if not (project_dir / "build_data.py").is_file():
        raise FtwError(
            f"工程缺少 build_data.py：{project_dir.name}", hint="先 ftflow regenerate 或 ftflow new"
        )
    if not use_container:
        return "data.build", f"{sys.executable} build_data.py", [sys.executable, "build_data.py"]
    container.podman()
    if not container.image_exists():
        raise FtwError(f"运行镜像不存在：{container.IMAGE}", hint="先运行 ftflow image build")
    argv = container.build_command(project_dir)
    return "data.build.container", " ".join(argv), argv


def describe_train(project_dir: Path) -> tuple[str, str, list[str]]:
    argv = llamafactory.train_argv(project_dir)
    return "train.llamafactory", " ".join(argv), argv


def execute(
    root: Path, project_dir: Path, name: str, kind: str, command: str, argv: list[str]
) -> jobs.Job:
    """跑一次子进程，收输出、落日志、透传退出码。"""
    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(root, job_id, name, kind, command, log_relative)
    jobs.mark_running(root, job_id)

    try:
        completed = subprocess.run(
            argv,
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


def run_build(root: Path, project_dir: Path, name: str, use_container: bool = False) -> jobs.Job:
    kind, command, argv = describe_build(project_dir, use_container)
    return execute(root, project_dir, name, kind, command, argv)


def run_train(root: Path, project_dir: Path, name: str) -> jobs.Job:
    kind, command, argv = describe_train(project_dir)
    return execute(root, project_dir, name, kind, command, argv)
