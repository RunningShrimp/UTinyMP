"""远端派发与回收：同步 → 派发 → 轮询 → 拉产物 → 本地 JobStore（US-DEPLOY-003）。

平台不持有远端进程：进程由远端 agent 起，平台只发指令、轮询状态、拉回产物。
远端任务用工程自带薄封装 `<解释器> train/train.py --recipe <相对路径>`，
路径全相对工程根（契约 G3）；模型由远端自己解析，本机快照路径不写进配方。
解释器用目标登记的那个：引擎装在独立 venv 时，它的 bin 目录会进任务 PATH。

平台侧只拿同工程锁，不拿 GPU 锁：远端用的是目标机的显卡，
本机显卡空着不代表可以同时起本地训练。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import ftflow
from ftflow.core import jobs, locks, runner
from ftflow.core.errors import FtwError
from ftflow.deploy import remote

# 本地任务类型：与本地训练区分开，`ftflow retry` 不会误在本机重跑远端任务。
REMOTE_KIND = runner.KIND_TRAIN_REMOTE
# 轮询间隔：远端训练可能跑几小时，5 秒一次够看状态，又不压 ssh。
POLL_INTERVAL_S = 5.0
# 一次拉多少日志回来：够看最近一段就行。
LOG_TAIL = 200_000


def _require_ready(root: Path, alias: str) -> dict[str, Any]:
    """目标必须已部署且版本一致：协议不兼容就早失败，别派了再说。"""
    target = remote.get_remote(root, alias)
    state = remote.status(root, alias)
    if not state.get("running"):
        raise FtwError(
            f"远端 agent 没在跑：{alias}",
            code=remote.EXIT_REMOTE_UNREACHABLE,
            hint=f"先 ftflow target deploy {alias}",
        )
    version = state.get("version")
    if version != ftflow.__version__:
        raise FtwError(
            f"agent 版本不匹配：远端 {version}，控制面 {ftflow.__version__}",
            code=remote.EXIT_REMOTE_VERIFY,
            hint=f"ftflow target deploy {alias}（用同版本重新部署）",
        )
    # agent 自己报的端口最准：手工起的 agent 可能没进登记表。
    merged = dict(target)
    merged["agent_port"] = state.get("port") or target.get("agent_port")
    merged["python"] = target.get("python") or "python3"
    return merged


def _remote_python(target: dict[str, Any]) -> str:
    """远端任务用的解释器：用 agent 登记的那个，别另找一个系统 python。"""
    return str(target.get("python") or "python3")


def _path_prefix(target: dict[str, Any]) -> str:
    """引擎目录：解释器在独立 venv 里时，引擎就在同一个 bin 目录。"""
    python = _remote_python(target)
    if os.sep not in python:
        return ""
    return str(Path(python).parent)


def _remote_argv(project_dir: Path, run: runner.RunContext, target: dict[str, Any]) -> list[str]:
    """远端训练命令：工程自带薄封装，配方路径相对工程根（契约 G3）。"""
    if run.recipe is None:
        raise FtwError(
            "远端派发只支持训练任务（需要配方）",
            code=runner.PREFLIGHT_EXIT,
            hint="先 ftflow regenerate",
        )
    return [_remote_python(target), "train/train.py", "--recipe",
            runner.relative_path(run.recipe, project_dir)]


def _job_spec(
    job_id: str, argv: list[str], run: runner.RunContext, target: dict[str, Any]
) -> dict[str, Any]:
    """交给 agent 的任务说明：命令、工作目录、要回收的产物。"""
    return {
        "id": job_id,
        "kind": "train",
        "command": argv,
        "workdir": remote.remote_run_dir_sftp(job_id),
        "artifacts": [run.adapter_dir],
        "env": {"PYTHONUNBUFFERED": "1", "PATH_PREFIX": _path_prefix(target)},
    }


def _write_remote_note(
    run_dir: Path, alias: str, target: dict[str, Any], job_id: str, synced: list[str]
) -> None:
    """远端上下文：哪台机器、远端任务 id、同步了什么（命令凭证的补充）。"""
    payload = {
        "alias": alias,
        "host": target.get("host"),
        "remote_job_id": job_id,
        "remote_workdir": remote.remote_run_dir(job_id),
        "synced": synced,
        "created_at": runner.timestamp(),
    }
    (run_dir / "remote.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _write_log(root: Path, log_relative: str, text: str) -> None:
    path = root / log_relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _log_text(root: Path, log_relative: str) -> str:
    path = root / log_relative
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _exit_code(status: dict[str, Any]) -> int:
    """远端退出码：succeeded 是 0；failed 用远端报的码；lost 算远端失联（13）。"""
    state = str(status.get("status") or "")
    if state == "succeeded":
        return 0
    if state == "lost":
        return remote.EXIT_REMOTE_UNREACHABLE
    code = status.get("exit_code")
    return int(code) if isinstance(code, int) else runner.INTERNAL_EXIT


def _collect(
    root: Path,
    project_dir: Path,
    target: dict[str, Any],
    job_id: str,
    run: runner.RunContext,
    log_relative: str,
    exit_code: int,
    duration_s: float,
) -> list[dict[str, Any]]:
    """回收：按 manifest 拉产物并校验 sha256，落 summary 与状态。"""
    files = remote.job_manifest(target, job_id)
    fetched = remote.fetch_artifacts(target, job_id, project_dir, files)
    if jobs.get_job(root, job_id).status != "running":
        # 任务已经收过尾：只补缺失产物，不重写状态。
        return fetched
    runner.write_summary(run, job_id, log_relative, exit_code, duration_s)
    if exit_code != 0:
        runner.write_error_report(
            project_dir, run.run_dir, _log_text(root, log_relative), exit_code
        )
    runner.write_run_state(run.run_dir, job_id, "done", "finished")
    jobs.mark_finished(root, job_id, exit_code)
    return fetched


def _wait_and_collect(
    root: Path,
    project_dir: Path,
    target: dict[str, Any],
    job_id: str,
    run: runner.RunContext,
    log_relative: str,
) -> jobs.Job:
    """轮询远端状态；结束后把日志与产物收回来。"""
    started = time.monotonic()
    while True:
        status = remote.job_status(target, job_id)
        state = str(status.get("status") or "")
        _write_log(root, log_relative, remote.job_log(target, job_id, LOG_TAIL))
        if state != "running":
            break
        time.sleep(POLL_INTERVAL_S)
    _collect(
        root, project_dir, target, job_id, run, log_relative,
        _exit_code(status), time.monotonic() - started,
    )
    return jobs.get_job(root, job_id)


def dispatch_train(
    root: Path,
    project_dir: Path,
    name: str,
    alias: str,
    *,
    method: str | None = None,
    detach: bool = False,
) -> jobs.Job:
    """把训练派到远端：同步工程 → 派发 → 等远端跑完 → 回收产物。

    detach=True 时派完就返回：远端继续跑，回来用 collect 收产物。
    """
    target = _require_ready(root, alias)
    options = runner.RunOptions(method=method, remote=True)
    settings = runner.runtime_settings(project_dir)
    with locks.acquire(root, (runner.project_lock(name),)):
        runner.reject_concurrent(root, name)
        job_id = jobs.next_id()
        log_relative = f"state/logs/{job_id}.log"
        run = runner.prepare_run(project_dir, REMOTE_KIND, None, settings, options=options)
        argv = _remote_argv(project_dir, run, target)
        run = replace(run, argv=argv)
        run_relative = runner.relative_path(run.run_dir, project_dir)
        command = f"远端 {alias}：{' '.join(argv)}"
        jobs.create_job(
            root, job_id, name, REMOTE_KIND, command, log_relative,
            argv=argv, run_dir=run_relative,
        )
        runner.write_credentials(project_dir, run, job_id, log_relative, attempt=1)
        runner.write_run_state(run.run_dir, job_id, "running", "dispatching")
        jobs.mark_running(root, job_id)
        try:
            synced = remote.sync_project(target, project_dir, job_id, extra=(run_relative,))
            _write_remote_note(run.run_dir, alias, target, job_id, synced)
            remote.dispatch_job(target, _job_spec(job_id, argv, run, target))
        except FtwError:
            # 派不出去就别留一个永远 running 的任务：标失败，状态如实。
            jobs.mark_finished(root, job_id, runner.INTERNAL_EXIT)
            runner.write_run_state(run.run_dir, job_id, "done", "failed")
            raise
        if detach:
            return jobs.get_job(root, job_id)
    return _wait_and_collect(root, project_dir, target, job_id, run, log_relative)


def collect(root: Path, alias: str, job_id: str) -> dict[str, Any]:
    """重连远端任务：远端跑完了就把日志与产物收回来（detach 之后的补收）。"""
    target = _require_ready(root, alias)
    job = jobs.get_job(root, job_id)
    project_dir = root / "projects" / job.project
    run = runner.run_context(project_dir, job)
    if run is None:
        raise FtwError(
            f"任务 {job_id} 没有运行目录，收不了产物",
            hint="用 ftflow status 查看",
        )
    status = remote.job_status(target, job_id)
    state = str(status.get("status") or "")
    if state == "running":
        return {"job_id": job_id, "status": "running", "exit_code": None, "files": []}
    exit_code = _exit_code(status)
    # 日志先拉回来：本地指标与折线都从它算。
    _write_log(root, job.log_path, remote.job_log(target, job_id, LOG_TAIL))
    fetched = _collect(
        root, project_dir, target, job_id, run, job.log_path,
        exit_code, runner.elapsed_seconds(job.started_at),
    )
    return {
        "job_id": job_id,
        "status": "succeeded" if exit_code == 0 else "failed",
        "exit_code": exit_code,
        "files": fetched,
    }
