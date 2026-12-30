"""远端派发与回收：同步 → 派发 → 轮询 → 拉产物 → 本地 JobStore（US-DEPLOY-003）。

平台不持有远端进程：进程由远端 agent 起，平台只发指令、轮询状态、拉回产物。
远端任务用工程自带薄封装 `<解释器> train/train.py --recipe <相对路径>`，
路径全相对工程根（契约 G3）；模型由远端自己解析，本机快照路径不写进配方。
解释器用目标登记的那个：引擎装在独立 venv 时，它的 bin 目录会进任务 PATH。

平台侧拿「同工程锁 + remote:<alias> 锁」：远端用的是目标机的显卡，
不套本机的 gpu-<gpu> 锁（会误伤本地训练）；跨工程的同 alias 独占还要靠
运行期状态判定（_reject_busy_alias），因为 detach 后锁就放了。
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import ftflow
from ftflow.adapters import container
from ftflow.core import fs, jobs, locks, paths, runner, runtime_plan
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.spec import load_project
from ftflow.deploy import _dispatch_telemetry as _telemetry
from ftflow.deploy import _remote_venv, remote
from ftflow.deploy._dispatch_telemetry import (
    MAX_DRAIN_CHUNKS,
    TELEMETRY_MAX_BYTES,
    TelemetryHooks,
    TerminalCallback,
)
from ftflow.deploy._dispatch_telemetry import (
    TELEMETRY_CURSOR_FILE as TELEMETRY_CURSOR_FILE,
)
from ftflow.deploy._dispatch_telemetry import (
    _load_telemetry_cursor as _load_telemetry_cursor,
)
from ftflow.deploy._dispatch_telemetry import (
    _matches_manifest as _matches_manifest,
)
from ftflow.deploy._dispatch_telemetry import (
    _refresh_live_telemetry_artifacts as _refresh_live_telemetry_artifacts,
)

# 本地任务类型：与本地训练区分开，`ftflow retry` 不会误在本机重跑远端任务。
REMOTE_KIND = runner.KIND_TRAIN_REMOTE
# 轮询间隔：远端训练可能跑几小时，5 秒一次够看状态，又不压 ssh。
POLL_INTERVAL_S = 5.0
# PRD US-REMOTE-002：超过 60 秒联系不上远端就标 lost——不无限等，也不重复启动。
LOST_AFTER_S = 60.0
# 一次拉多少日志回来：够看最近一段就行。
LOG_TAIL = 200_000
# 查同 alias 在跑任务时扫多少条历史任务：只关心活着的任务，够覆盖即可；
# list_jobs 按创建时间倒序，最近的任务先被看到。
REMOTE_ALIAS_SCAN_LIMIT = 1000
DEFAULT_IDLE_GRACE_MINUTES = 15.0


@dataclass(frozen=True)
class _DispatchContext:
    """单次远端派发的运行上下文（保持 _remote_argv 参数 <= 5）。"""

    target: dict[str, Any]
    settings: runner.RuntimeSettings
    plan: runtime_plan.ExecutionPlan
    env: runtime_plan.TargetEnvironment
    job_id: str
    device_args: list[str]
    venv_python: str = ""


@dataclass(frozen=True)
class _JobSpecInput:
    """远端 agent 任务说明输入（保持 _job_spec 参数 <= 5）。"""

    job_id: str
    argv: list[str]
    run: runner.RunContext
    run_relative: str
    path_prefix: str
    post_job_action: str = "none"
    idle_grace_minutes: float = DEFAULT_IDLE_GRACE_MINUTES
    max_runtime_minutes: float | None = None
    disable_xet: bool | None = None
    extra_env: Mapping[str, str] | None = None


@dataclass(frozen=True)
class _RemoteNote:
    """远端派发留痕上下文（保持 _write_remote_note 参数 <= 5）。"""

    alias: str
    target: dict[str, Any]
    job_id: str
    synced: list[str]
    execution_plan: dict[str, Any]


def _resolve_requested_mode(
    mode_explicit: bool, mode: str
) -> Literal["auto", "container", "host"]:
    if not mode_explicit:
        return "auto"
    if mode == "container":
        return "container"
    if mode == "host":
        return "host"
    raise FtwError(f"不支持的 runtime.mode：{mode!r}", code=EXIT_CONFIG)


def requested_mode(settings: runner.RuntimeSettings) -> Literal["auto", "container", "host"]:
    """将工程 runtime.mode 映射为规划器请求模式；未显式声明时走 auto 动态选型。"""
    return _resolve_requested_mode(settings.mode_explicit, settings.mode)


def plan_options_for_project(project_dir: Path) -> runtime_plan.PlanOptions:
    """单次读取 project.yaml 构造运行规划选项；image 保留 Spec 原值以免遮蔽默认 GPU 镜像。"""
    spec, _ = load_project(project_dir / "project.yaml")
    runtime = spec.runtime
    req_mode = _resolve_requested_mode("mode" in runtime.model_fields_set, runtime.mode)
    return runtime_plan.PlanOptions(
        requested_mode=req_mode,
        preferred_engine=runtime.engine,
        image=runtime.image,
        gpu=runtime.gpu,
        training_backend=spec.training.steps[0].backend if spec.training.steps else None,
    )


def runtime_plan_for_target(
    ws_root: Path, target: str, project: str | None = None
) -> dict[str, Any]:
    """runtime.plan 只读适配器：统一供 api/cli 组合根接线，避免重复实现。"""
    opts = runtime_plan.PlanOptions(requested_mode="auto")
    if project is not None:
        proj_dir = ws_root / "projects" / project
        proj_yaml = proj_dir / "project.yaml"
        paths.assert_no_symlink_chain(proj_yaml, ws_root)
        if (
            not proj_dir.resolve().is_relative_to((ws_root / "projects").resolve())
            or not proj_dir.is_dir()
            or not proj_yaml.is_file()
        ):
            raise FtwError(
                f"工程不存在或没有 project.yaml：{project}",
                code=EXIT_CONFIG,
                hint="先完成工程生成（ftflow new 或会话 staging 链）",
            )
        opts = plan_options_for_project(proj_dir)
    if target == "local":
        env = runtime_plan.collect_local_environment()
    else:
        remote.ensure_host_key(ws_root, target, accept_new=False)
        env = remote.probe_environment(ws_root, target)
    plan = runtime_plan.decide_execution_plan(env, opts)
    return {"target": target, "environment": env.model_dump(), "plan": plan.model_dump()}


def _require_ready(root: Path, alias: str) -> dict[str, Any]:
    """目标必须已确认指纹、已部署且版本一致：协议不兼容就早失败，别派了再说。"""
    remote.ensure_host_key(root, alias, accept_new=False)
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
    # 版本号一样不代表代码一样：远端 agent 可能是上一轮部署留下的旧代码，
    # 协议会错配（比如老 agent 没有任务接口，POST 直接 501）。
    if state.get("build") != remote.local_build():
        raise FtwError(
            f"远端 agent 代码和本机不是一份：{alias}",
            code=remote.EXIT_REMOTE_VERIFY,
            hint=f"ftflow target deploy {alias}（按代码指纹升级远端 agent）",
        )
    # agent 自己报的端口最准：手工起的 agent 可能没进登记表。
    merged = dict(target)
    merged["agent_port"] = state.get("port") or target.get("agent_port")
    merged["python"] = target.get("python") or "python3"
    return merged


def _remote_python(target: dict[str, Any]) -> str:
    """远端任务用的解释器：用 agent 登记的那个，别另找一个系统 python。"""
    return str(target.get("python") or "python3")


def _path_prefix_for(python_path: str) -> str:
    """引擎目录：解释器在独立 venv 里时，引擎就在同一个 bin 目录（POSIX 口径）。"""
    if "/" not in python_path and os.sep not in python_path:
        return ""
    return PurePosixPath(python_path).parent.as_posix()


def _path_prefix(target: dict[str, Any]) -> str:
    """引擎目录：解释器在独立 venv 里时，引擎就在同一个 bin 目录。"""
    return _path_prefix_for(_remote_python(target))


def _remote_argv(
    project_dir: Path, run: runner.RunContext, ctx: _DispatchContext
) -> list[str]:
    """按 ExecutionPlan 生成远端训练命令（container / managed_venv / host）。"""
    if run.recipe is None:
        raise FtwError(
            "远端派发只支持训练任务（需要配方）",
            code=runner.PREFLIGHT_EXIT,
            hint="先 ftflow regenerate",
        )
    relative = runner.relative_path(run.recipe, project_dir)
    if ctx.plan.mode == "container":
        extra = [*ctx.device_args, *container.hub_env(ctx.settings.model_source)]
        opts = remote.RemoteContainerOptions(
            image=ctx.plan.image or ctx.settings.image,
            extra_args=extra,
            engine=ctx.plan.engine or "podman",
            user=ctx.env.uid_gid,
        )
        return remote.build_container_train_argv(ctx.target, ctx.job_id, relative, opts)
    if ctx.plan.mode == "managed_venv":
        python_bin = (
            ctx.venv_python
            or ctx.plan.python_executable
            or runtime_plan.MANAGED_VENV_RELATIVE_PYTHON
        )
        return [python_bin, "train/train.py", "--recipe", relative]
    return [_remote_python(ctx.target), "train/train.py", "--recipe", relative]


def _non_container_env(
    settings: runner.RuntimeSettings,
    plan: runtime_plan.ExecutionPlan,
    *,
    venv_python: str = "",
) -> dict[str, str]:
    """非容器模式（managed_venv / host）注入 hub 与非交互训练环境变量。"""
    if plan.mode == "container":
        return {}
    env = {
        "WANDB_DISABLED": "true",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if settings.model_source == "modelscope":
        env["USE_MODELSCOPE_HUB"] = "1"
    clean_py = venv_python.strip()
    if plan.mode == "managed_venv" and plan.training_backend == "unsloth_trl" and clean_py:
        env["FTFLOW_UNSLOTH_PYTHON"] = clean_py
    return env


def _build_job_spec(spec_in: _JobSpecInput) -> dict[str, Any]:
    """交给 agent 的任务说明：命令、工作目录、要回收的产物。

    run_dir 让 agent 知道往哪放 vram.json（远端显存采样落 run 目录）；
    vram.json 进产物清单，没采样出来时 manifest 自然不含它（文件级判断）。
    """
    env: dict[str, str] = {
        **(spec_in.extra_env or {}),
        "PYTHONUNBUFFERED": "1",
        "PATH_PREFIX": spec_in.path_prefix,
    }
    if spec_in.disable_xet is not None:
        env["HF_HUB_DISABLE_XET"] = "1" if spec_in.disable_xet else "0"
    spec: dict[str, Any] = {
        "id": spec_in.job_id,
        "kind": "train",
        "command": spec_in.argv,
        "workdir": remote.remote_run_dir_sftp(spec_in.job_id),
        "run_dir": spec_in.run_relative,
        "exclusive_gpu": True,
        "artifacts": [
            spec_in.run.adapter_dir,
            f"{spec_in.run_relative}/vram.json",
            f"{spec_in.run_relative}/vram_samples.jsonl",
        ],
        "env": env,
    }
    if spec_in.post_job_action != "none":
        spec["post_job_action"] = spec_in.post_job_action
        spec["idle_grace_minutes"] = spec_in.idle_grace_minutes
    if spec_in.max_runtime_minutes is not None:
        spec["max_runtime_minutes"] = spec_in.max_runtime_minutes
    return spec


def _job_spec(
    job_id: str,
    argv: list[str],
    run: runner.RunContext,
    run_relative: str,
    target: dict[str, Any],
) -> dict[str, Any]:
    """向后兼容的 5 参数任务说明封装（保留 test_remote_telemetry 调用契约）。"""
    return _build_job_spec(
        _JobSpecInput(job_id, argv, run, run_relative, _path_prefix(target))
    )


def _write_remote_note(run_dir: Path, note: _RemoteNote) -> None:
    """远端上下文：哪台机器、远端任务 id、同步了什么与执行规划（命令凭证补充）。"""
    payload = {
        "alias": note.alias,
        "host": note.target.get("host"),
        "remote_job_id": note.job_id,
        "remote_workdir": remote.remote_run_dir(note.job_id),
        "synced": note.synced,
        "execution_plan": note.execution_plan,
        "created_at": runner.timestamp(),
    }
    fs.atomic_write_json(run_dir / "remote.json", payload)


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
    _refresh_live_telemetry_artifacts(target, job_id, project_dir, files, run.run_dir)
    fetched = remote.fetch_artifacts(target, job_id, project_dir, files)
    bad = [row for row in fetched if row.get("status") in ("mismatch", "conflict")]
    if bad:
        names = ", ".join(str(row.get("path") or "") for row in bad)
        raise FtwError(
            f"产物校验失败或冲突（{len(bad)} 项）：{names}",
            code=remote.EXIT_REMOTE_VERIFY,
            hint="排查本地同名产物冲突或重新 ftflow target collect 拉取校验",
        )
    if jobs.get_job(root, job_id).status not in ("running", "lost"):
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


def _contact_path(run: runner.RunContext) -> Path:
    return run.run_dir / "last_contact"


def _first_offline_path(run: runner.RunContext) -> Path:
    return run.run_dir / "first_offline"


def _touch_contact(run: runner.RunContext) -> None:
    """记一次成功联系：更新 last_contact 并清除连续失联起点 first_offline。"""
    _first_offline_path(run).unlink(missing_ok=True)
    path = _contact_path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(runner.timestamp(), encoding="utf-8")


def _offline_seconds(run: runner.RunContext) -> float:
    """连续失联时长（秒）：按 first_offline 的 mtime 计算，未失联返回 0.0。"""
    path = _first_offline_path(run)
    if not path.is_file():
        return 0.0
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return 0.0


def _record_offline(run: runner.RunContext) -> float:
    """记录失联起点并返回连续失联时长：首次失联新建 first_offline（此时 0s）。"""
    path = _first_offline_path(run)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(runner.timestamp(), encoding="utf-8")
        return 0.0
    return _offline_seconds(run)


def _has_preserved_lost_phase(run_dir: Path) -> bool:
    try:
        data = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(data, dict)
        and data.get("status") == "lost"
        and data.get("phase") in {"stop_unconfirmed", "stop_unreachable"}
    )


def _mark_lost(root: Path, run: runner.RunContext, job_id: str, offline_s: float) -> None:
    """标 lost：联系不上远端。远端任务可能还在跑，既不算成功也不算失败。"""
    prev_status = jobs.get_job(root, job_id).status
    jobs.mark_lost(root, job_id, reason=f"远端失联 {offline_s:.0f}s 无心跳")
    if prev_status == "running" and not _has_preserved_lost_phase(run.run_dir):
        runner.write_run_state(run.run_dir, job_id, "lost", "no_heartbeat")


def alias_of(project_dir: Path, job: jobs.Job) -> str:
    """远端任务的目标别名：从运行目录的 remote.json 读（派发时记下的）。"""
    if not job.run_dir:
        raise FtwError(f"任务 {job.id} 没有运行目录", hint="用 ftflow status 查看")
    path = project_dir / job.run_dir / "remote.json"
    if not path.is_file():
        raise FtwError(
            f"任务 {job.id} 不是远端任务（没有 remote.json）",
            hint="用 ftflow status 看 KIND",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FtwError(f"读不了 {path.name}：{exc}") from exc
    alias = str(payload.get("alias") or "") if isinstance(payload, dict) else ""
    if not alias:
        raise FtwError(f"{path.name} 里没有目标别名")
    return alias


def _reject_busy_alias(root: Path, alias: str) -> None:
    """同一张远端 GPU（alias）同时只跑一个任务，跨工程也拦（AGENTS R6）。

    detach 派完就放锁，同步派发更是在锁外等远端跑完：flock 只覆盖派发那一刻，
    覆盖不了运行期。运行期独占靠这里的持久化状态判定——running/lost 的任务
    都算在跑（lost 时远端可能还活着）。只查有 remote.json 的远端任务，
    本地训练没有 remote.json，alias_of 抛错就跳过，不误伤。

    扫描窗口 REMOTE_ALIAS_SCAN_LIMIT（1000 条，按创建时间倒序）：近期的在跑任务
    先看到；1000 条以外的超老 running 任务属于数据异常态，超出独占判定的关注范围。
    """
    for job in jobs.list_jobs(root, limit=REMOTE_ALIAS_SCAN_LIMIT):
        if job.status not in ("running", "lost"):
            continue
        try:
            job_alias = alias_of(root / "projects" / job.project, job)
        except FtwError:
            continue
        if job_alias == alias:
            raise FtwError(
                f"远端 GPU {alias} 已有任务在跑（{job.id}，{job.status}）",
                code=locks.CONCURRENT_EXIT,
                hint="同一张远端 GPU 同时只跑一个训练；等它结束或先 ftflow stop",
            )


def _wait_and_collect(
    root: Path,
    project_dir: Path,
    target: dict[str, Any],
    job_id: str,
    run: runner.RunContext,
    log_relative: str,
) -> jobs.Job:
    """轮询远端状态；结束后把日志与产物收回来。

    联系不上远端时先给 60 秒的宽限：超过就标 lost（远端任务可能还在跑，
    不能当成功也不能当失败，更不能重复启动）。
    """
    started = time.monotonic()
    while True:
        try:
            status = remote.job_status(target, job_id)
            log = remote.job_log(target, job_id, LOG_TAIL)
        except FtwError as exc:
            offline = _record_offline(run)
            if offline < LOST_AFTER_S:
                time.sleep(POLL_INTERVAL_S)
                continue
            _mark_lost(root, run, job_id, offline)
            raise FtwError(
                f"远端失联 {offline:.0f}s（无心跳），已标 lost：远端任务可能还在跑",
                code=remote.EXIT_REMOTE_UNREACHABLE,
                hint="确认远端状态后用 ftflow target collect <alias> <job-id> 收产物",
            ) from exc
        _touch_contact(run)
        state = str(status.get("status") or "")
        _write_log(root, log_relative, log)
        if state != "running":
            break
        time.sleep(POLL_INTERVAL_S)
    _collect(
        root, project_dir, target, job_id, run, log_relative,
        _exit_code(status), time.monotonic() - started,
    )
    return jobs.get_job(root, job_id)


def _prepare_remote_runtime(
    target: dict[str, Any],
    settings: runner.RuntimeSettings,
    plan: runtime_plan.ExecutionPlan,
    env: runtime_plan.TargetEnvironment,
) -> tuple[list[str], str]:
    """按规划准备远端运行时（镜像/探卡/缓存 或 托管隔离 venv）。"""
    if plan.mode == "container":
        engine = plan.engine or "podman"
        image = plan.image or settings.image
        remote.ensure_remote_image(
            target, image, settings.image_digest or "", engine=engine, build_args=plan.build_args
        )
        device_args = remote.gpu_plan(target, image, settings.gpu, engine=engine)
        remote.ensure_remote_cache(target)
        return device_args, ""
    if plan.mode == "managed_venv":
        venv_python = remote.ensure_remote_managed_venv(
            target, plan, disk_free_gb=env.disk_free_gb
        )
        return [], venv_python
    return [], ""


def _record_dispatch_failure(
    root: Path,
    project_dir: Path,
    run: runner.RunContext,
    meta: tuple[str, str, float],
    exc: BaseException,
) -> None:
    job_id, log_relative, dispatch_started = meta
    exit_code = exc.code if isinstance(exc, FtwError) and exc.code != 0 else runner.INTERNAL_EXIT
    detail = exc.message if isinstance(exc, FtwError) else f"{type(exc).__name__}: {exc}"
    runner.write_summary(run, job_id, log_relative, exit_code, time.monotonic() - dispatch_started)
    runner.write_error_report(project_dir, run.run_dir, detail, exit_code)
    runner.write_run_state(run.run_dir, job_id, "done", "failed")
    jobs.mark_finished(root, job_id, exit_code)


def _plan_remote_dispatch(
    root: Path, project_dir: Path, alias: str
) -> tuple[runtime_plan.TargetEnvironment, runtime_plan.ExecutionPlan]:
    env = remote.probe_environment(root, alias)
    plan_opts = plan_options_for_project(project_dir)
    return env, runtime_plan.decide_execution_plan(env, plan_opts)


def _submit_remote_job(
    root: Path,
    project_dir: Path,
    alias: str,
    run: runner.RunContext,
    ctx: _DispatchContext,
) -> None:
    log_relative = f"state/logs/{ctx.job_id}.log"
    run_relative = runner.relative_path(run.run_dir, project_dir)
    started = time.monotonic()
    path_prefix = (
        _path_prefix_for(ctx.venv_python)
        if ctx.plan.mode == "managed_venv"
        else _path_prefix(ctx.target)
    )
    try:
        venv_python = ctx.venv_python.strip()
        if venv_python:
            _remote_venv.record_managed_venv_python(
                root, alias, venv_python, engine=ctx.plan.training_backend
            )
        synced = remote.sync_project(ctx.target, project_dir, ctx.job_id, extra=(run_relative,))
        note = _RemoteNote(alias, ctx.target, ctx.job_id, synced, ctx.plan.model_dump())
        _write_remote_note(run.run_dir, note)
        extra_env = _non_container_env(ctx.settings, ctx.plan, venv_python=ctx.venv_python)
        spec = _build_job_spec(
            _JobSpecInput(
                ctx.job_id,
                run.argv,
                run,
                run_relative,
                path_prefix,
                extra_env=extra_env,
            )
        )
        remote.dispatch_job(ctx.target, spec)
    except BaseException as exc:
        _record_dispatch_failure(root, project_dir, run, (ctx.job_id, log_relative, started), exc)
        raise


def dispatch_train(
    root: Path,
    project_dir: Path,
    name: str,
    alias: str,
    *,
    method: str | None = None,
    detach: bool = False,
) -> jobs.Job:
    """把训练派到远端：探测环境 → 规划 → 同步工程 → 派发 → 等远端跑完 → 回收产物。"""
    target = _require_ready(root, alias)
    options = runner.RunOptions(method=method, remote=True)
    settings = runner.runtime_settings(project_dir)
    # 环境探测、镜像/探卡/缓存与 venv 引导均在持锁与并发检查之后执行（AGENTS R6）。
    with locks.acquire(root, (runner.project_lock(name), f"remote:{alias}")):
        runner.reject_concurrent(root, name)
        _reject_busy_alias(root, alias)
        env, plan = _plan_remote_dispatch(root, project_dir, alias)
        device_args, venv_python = _prepare_remote_runtime(target, settings, plan, env)
        job_id = jobs.next_id()
        log_relative = f"state/logs/{job_id}.log"
        run = runner.prepare_run(project_dir, REMOTE_KIND, None, settings, options=options)
        ctx = _DispatchContext(target, settings, plan, env, job_id, device_args, venv_python)
        run = replace(run, argv=_remote_argv(project_dir, run, ctx))
        run_relative = runner.relative_path(run.run_dir, project_dir)
        jobs.create_job(
            root, job_id, name, REMOTE_KIND, f"远端 {alias}：{' '.join(run.argv)}",
            log_relative, argv=run.argv, run_dir=run_relative,
        )
        runner.write_credentials(project_dir, run, job_id, log_relative, attempt=1)
        runner.write_run_state(run.run_dir, job_id, "running", "dispatching")
        jobs.mark_running(root, job_id)
        _submit_remote_job(root, project_dir, alias, run, ctx)
        _touch_contact(run)
        if detach:
            return jobs.get_job(root, job_id)
    return _wait_and_collect(root, project_dir, target, job_id, run, log_relative)


def _write_collect_log(root: Path, log_relative: str, text: str) -> None:
    """回收尾部日志时不得用较短的 LOG_TAIL 快照截断本地已流式落盘的更长日志。"""
    path = root / log_relative
    incoming = text.encode("utf-8")
    if path.is_file():
        try:
            if path.stat().st_size > len(incoming):
                return
        except OSError:
            pass
    _write_log(root, log_relative, text)


def _collect_locked(root: Path, alias: str, job_id: str) -> dict[str, Any]:
    target = remote.get_remote(root, alias)
    job = jobs.get_job(root, job_id)
    project_dir = root / "projects" / job.project
    run = runner.run_context(project_dir, job)
    if run is None:
        raise FtwError(
            f"任务 {job_id} 没有运行目录，收不了产物",
            hint="用 ftflow status 查看",
        )
    try:
        status = remote.job_status(target, job_id)
    except FtwError as exc:
        offline = _record_offline(run)
        if offline < LOST_AFTER_S:
            raise FtwError(
                f"远端暂时联系不上（已断 {offline:.0f}s）",
                code=remote.EXIT_REMOTE_UNREACHABLE,
                hint="稍后再试；连续断超过 60 秒就标 lost",
            ) from exc
        _mark_lost(root, run, job_id, offline)
        return {
            "job_id": job_id,
            "status": "lost",
            "exit_code": remote.EXIT_REMOTE_UNREACHABLE,
            "files": [],
        }
    _touch_contact(run)
    state = str(status.get("status") or "")
    if state == "running":
        return {"job_id": job_id, "status": "running", "exit_code": None, "files": []}
    exit_code = _exit_code(status)
    # 日志先拉回来：本地指标与折线都从它算。
    _write_collect_log(root, job.log_path, remote.job_log(target, job_id, LOG_TAIL))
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


def collect(root: Path, alias: str, job_id: str) -> dict[str, Any]:
    """重连远端任务：远端跑完了就把日志与产物收回来（detach 之后的补收）。

    联系不上时按「上次联系」算断线时长：超过 60 秒就标 lost，保留最后日志。
    """
    job = jobs.get_job(root, job_id)
    with locks.acquire(root, (f"remote_sync-{job.id}",)):
        return _collect_locked(root, alias, job.id)


def _stop_remote_locked(root: Path, alias: str, job_id: str) -> dict[str, Any]:
    target = remote.get_remote(root, alias)
    job = jobs.get_job(root, job_id)
    project_dir = root / "projects" / job.project
    run = runner.run_context(project_dir, job)
    try:
        result = remote.stop_remote_job(target, job_id)
    except FtwError as exc:
        jobs.mark_lost(root, job_id, "人工停止失败（远端联系不上，远端任务可能还在跑）")
        if run is not None:
            runner.write_run_state(run.run_dir, job_id, "lost", "stop_unreachable")
        raise FtwError(
            "远端联系不上：本地任务已标 lost（保持 GPU 独占封锁），远端任务可能还在跑",
            code=remote.EXIT_REMOTE_UNREACHABLE,
            hint="恢复连通后用 ftflow stop 重试，或 ftflow target collect 确认远端已结束",
        ) from exc
    if str(result.get("status") or "") == "running":
        jobs.mark_lost(root, job_id, "人工停止未能确认远端退出（远端仍报 running）")
        if run is not None:
            runner.write_run_state(run.run_dir, job_id, "lost", "stop_unconfirmed")
        raise FtwError(
            "远端未能确认任务已停止（仍报 running）：本地任务已标 lost 以保持 GPU 独占封锁",
            code=remote.EXIT_REMOTE_UNREACHABLE,
            hint="登录远端确认进程/容器已退出后再用 ftflow target collect 回收终态",
        )
    files = remote.job_manifest(target, job_id)
    fetched = remote.fetch_artifacts(target, job_id, project_dir, files)
    jobs.cancel(root, job_id, "人工停止（ftflow stop）")
    return {"job_id": job_id, "remote": result, "files": fetched}


def stop_remote(root: Path, alias: str, job_id: str) -> dict[str, Any]:
    """停远端任务：agent 先 SIGTERM 进程组，宽限到了再强杀；产物尽量回收。

    远端联系不上或未能确认远端已停时：标 lost（保持 R6 同卡独占封锁，避免放行
    第二个任务撞同一 GPU），绝不标 cancelled；仅当确认远端已停才标 cancelled。
    """
    job = jobs.get_job(root, job_id)
    with locks.acquire(root, (f"remote_sync-{job.id}",)):
        return _stop_remote_locked(root, alias, job.id)


def _telemetry_hooks() -> TelemetryHooks:
    """每次调用时读取当前模块全局值，确保测试 monkeypatch 实时生效。"""
    return TelemetryHooks(
        remote_kind=REMOTE_KIND,
        lost_after_s=LOST_AFTER_S,
        log_tail=LOG_TAIL,
        telemetry_max_bytes=TELEMETRY_MAX_BYTES,
        max_drain_chunks=MAX_DRAIN_CHUNKS,
        alias_of=alias_of,
        exit_code=_exit_code,
        collect_artifacts=_collect,
        write_collect_log=_write_collect_log,
        record_offline=_record_offline,
        touch_contact=_touch_contact,
        mark_lost=_mark_lost,
        sync_remote_job=sync_remote_job,
    )


def _drain_trailing_log(
    root: Path, target: dict[str, Any], job: jobs.Job, cursor: dict[str, int]
) -> None:
    """兼容测试直接调用的 4 参数尾部日志排空门面。"""
    _telemetry._drain_trailing_log(root, target, job, cursor, hooks=_telemetry_hooks())


def _sync_locked(root: Path, job: jobs.Job) -> tuple[dict[str, Any], bool]:
    """兼容测试直接调用的 2 参数加锁同步门面。"""
    return _telemetry._sync_locked(root, job, hooks=_telemetry_hooks())


def sync_remote_job(
    root: Path, job: jobs.Job, *, on_terminal: TerminalCallback | None = None
) -> dict[str, Any]:
    """非阻塞同步单个 detached 远端任务的日志、显存遥测与终态回收。"""
    return _telemetry.sync_remote_job_with_hooks(
        root, job, _telemetry_hooks(), on_terminal=on_terminal
    )


def sync_remote_jobs(
    root: Path, *, on_terminal: TerminalCallback | None = None
) -> dict[str, int]:
    """扫描所有 running/lost 远端任务并逐个增量同步；单任务异常不中断整轮。"""
    return _telemetry.sync_remote_jobs_with_hooks(
        root, _telemetry_hooks(), on_terminal=on_terminal
    )
