"""执行生成工程的数据构建或训练，并把结果记进 JobStore。

host 模式直接跑生成物；容器模式走 podman（ADR-0002）；训练只经引擎 CLI。
失败任务只能人工 `ftflow retry` 回到 queued（AGENTS §3.4）。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ftflow.adapters import container, llamafactory
from ftflow.core import jobs
from ftflow.core.errors import FtwError

TIMEOUT_SECONDS = 3600
TIMEOUT_EXIT = 124
INTERNAL_EXIT = 9

KIND_BUILD = "data.build"
KIND_BUILD_CONTAINER = "data.build.container"
KIND_TRAIN = "train.llamafactory"
KIND_EVAL = "eval.compare"
KIND_SERVE = "serve.http"
SERVE_HOST = "127.0.0.1"
SERVE_PORT = 8000
EVAL_PYTHON_ENV = "FTFLOW_PYTHON"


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
        return KIND_BUILD, f"{sys.executable} build_data.py", [sys.executable, "build_data.py"]
    container.podman()
    if not container.image_exists():
        raise FtwError(f"运行镜像不存在：{container.IMAGE}", hint="先运行 ftflow image build")
    argv = container.build_command(project_dir)
    return KIND_BUILD_CONTAINER, " ".join(argv), argv


def describe_train(project_dir: Path) -> tuple[str, str, list[str]]:
    argv = llamafactory.train_argv(project_dir)
    return KIND_TRAIN, " ".join(argv), argv


def describe_eval(project_dir: Path) -> tuple[str, str, list[str]]:
    """评测脚本是生成物；用 FTFLOW_PYTHON 指定装了 torch/peft 的解释器。"""
    script = project_dir / "eval.py"
    if not script.is_file():
        raise FtwError(f"工程缺少 eval.py：{project_dir.name}", hint="先 ftflow regenerate")
    python = os.environ.get(EVAL_PYTHON_ENV) or sys.executable
    return KIND_EVAL, f"{python} eval.py", [python, "eval.py"]


def describe_serve(project_dir: Path, port: int = SERVE_PORT) -> tuple[str, str, list[str]]:
    """推理服务是生成物，前台常驻；端口由调用方给。"""
    script = project_dir / "serve" / "app.py"
    if not script.is_file():
        raise FtwError(f"工程缺少 serve/app.py：{project_dir.name}", hint="先 ftflow regenerate")
    if not 1 <= port <= 65535:
        raise FtwError(f"端口非法：{port}", hint="端口范围 1–65535")
    python = os.environ.get(EVAL_PYTHON_ENV) or sys.executable
    argv = [python, "serve/app.py", "--port", str(port)]
    return KIND_SERVE, " ".join(argv), argv


def describe_for_kind(project_dir: Path, kind: str) -> tuple[str, str, list[str]]:
    """重跑/重试时按 Job 里记录的 kind 重建命令，不信旧 argv。"""
    if kind == KIND_BUILD:
        return describe_build(project_dir, False)
    if kind == KIND_BUILD_CONTAINER:
        return describe_build(project_dir, True)
    if kind == KIND_TRAIN:
        return describe_train(project_dir)
    if kind == KIND_EVAL:
        return describe_eval(project_dir)
    if kind == KIND_SERVE:
        return describe_serve(project_dir)
    raise FtwError(f"未知任务类型：{kind}", hint="看 ftflow status 里该任务的 KIND")


def _capture(argv: list[str], cwd: Path) -> tuple[str, int]:
    try:
        completed = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False
        )
        return completed.stdout + completed.stderr, completed.returncode
    except subprocess.TimeoutExpired as exc:
        partial = _as_text(exc.stdout) + _as_text(exc.stderr)
        return f"{partial}\n超时 {TIMEOUT_SECONDS}s，任务被终止\n", TIMEOUT_EXIT
    except OSError as exc:
        return f"启动失败：{exc}\n", INTERNAL_EXIT


def execute(
    root: Path, project_dir: Path, name: str, kind: str, command: str, argv: list[str]
) -> jobs.Job:
    """跑一次子进程，收输出、落日志、透传退出码。"""
    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(root, job_id, name, kind, command, log_relative)
    jobs.mark_running(root, job_id)

    output, exit_code = _capture(argv, project_dir)
    log_path = root / log_relative
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output, encoding="utf-8")
    jobs.mark_finished(root, job_id, exit_code)
    return jobs.get_job(root, job_id)


def resume_job(root: Path, project_dir: Path, job_id: str) -> jobs.Job:
    """人工重试：failed → queued → running，日志追加，不新建任务。"""
    job = jobs.get_job(root, job_id)
    if job.status != "failed":
        raise FtwError(f"只有 failed 可以重试：当前 {job.status}", hint="用 ftflow status 查看")
    kind, command, argv = describe_for_kind(project_dir, job.kind)
    jobs.retry(root, job_id)
    jobs.mark_running(root, job_id)

    output, exit_code = _capture(argv, project_dir)
    log_path = root / job.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[retry] {command}\nexit={exit_code}\n{output}")
    jobs.mark_finished(root, job_id, exit_code)
    return jobs.get_job(root, job_id)


def run_build(root: Path, project_dir: Path, name: str, use_container: bool = False) -> jobs.Job:
    kind, command, argv = describe_build(project_dir, use_container)
    return execute(root, project_dir, name, kind, command, argv)


def run_train(root: Path, project_dir: Path, name: str) -> jobs.Job:
    kind, command, argv = describe_train(project_dir)
    return execute(root, project_dir, name, kind, command, argv)


def run_eval(root: Path, project_dir: Path, name: str) -> jobs.Job:
    kind, command, argv = describe_eval(project_dir)
    return execute(root, project_dir, name, kind, command, argv)
