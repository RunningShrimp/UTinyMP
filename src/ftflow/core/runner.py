"""执行生成工程的数据构建或训练，并把结果记进 JobStore。

host 模式直接跑生成物；容器模式走 Podman/Docker（ADR-0002/0033）；训练只经引擎 CLI。
每次运行落一个 experiments/exp-<NNN>/ 运行目录：命令凭证、运行摘要、状态（AGENTS §6.7 #5）。
失败任务只能人工 `ftflow retry` 回到 queued（AGENTS §3.4）。

并发口径（AGENTS R6、PRD 退出码 17）：同工程同一时刻只允许一个任务，
GPU 类任务还要独占 GPU 锁；锁用 flock，进程被 kill 由内核释放。

本模块是执行编排与兼容门面：运行时配置/锁/argv 位于 `_runner_runtime`，
指标/ETA/脱敏/凭证报告与流式日志位于 `_runner_metrics`。
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import generator, jobs, locks, template_guard, vram
from ftflow.core import settings as ws_settings
from ftflow.core._runner_metrics import (
    ERROR_LOG_TAIL_CHARS,
    PORT_COMMAND_RE,
    SERIES_MAX_POINTS,
    STREAM_TAIL_MAX_CHARS,
    MetricSource,
    StreamOptions,
    command_credentials,
    elapsed_seconds,
    error_summary,
    job_metrics,
    job_series,
    port_from_argv,
    port_from_command,
    write_credentials,
    write_error_report,
    write_run_state,
    write_summary,
)
from ftflow.core._runner_metrics import _model_reference as _model_reference
from ftflow.core._runner_metrics import (
    stream_to_log as _stream_to_log_with_timeout,
)
from ftflow.core._runner_runtime import (
    CONTAINER_PREFIX,
    CONTAINER_TIMEOUT_S,
    DEFAULT_TIMEOUT,
    EVAL_PYTHON_ENV,
    GIT_TIMEOUT,
    IGNORED_RECIPE_KEYS,
    INTERNAL_EXIT,
    KIND_BUILD,
    KIND_BUILD_CONTAINER,
    KIND_DISTILL,
    KIND_EVAL,
    KIND_MODEL_EXPORT,
    KIND_MODEL_PULL,
    KIND_SERVE,
    KIND_SWEEP,
    KIND_TRAIN,
    KIND_TRAIN_CONTAINER,
    KIND_TRAIN_REMOTE,
    MAX_EVAL_NEW_TOKENS,
    MIN_EVAL_NEW_TOKENS,
    PREFLIGHT_EXIT,
    RESUME_EXIT,
    SERVE_HOST,
    SERVE_PORT,
    TIMEOUT_BY_KIND,
    TRAIN_VENV_PYTHON,
    Check,
    ModelPullOptions,
    ResumePlan,
    RunContext,
    RunOptions,
    RuntimeSettings,
    _read_recipe,
    _train_argv,
    adapter_dir,
    allocate_run_dir,
    container_name,
    container_options,
    describe_build,
    describe_distill,
    describe_eval,
    describe_for_kind,
    describe_model_pull,
    describe_serve,
    describe_train,
    eval_python,
    is_gpu_kind,
    list_adapters,
    lock_resources,
    newest_adapter,
    project_lock,
    relative_path,
    runtime_settings,
    serve_argv,
    timeout_for_kind,
    timestamp,
    write_run_recipe,
)
from ftflow.core._runner_runtime import _container as _container
from ftflow.core._runner_runtime import _engine as _engine
from ftflow.core._runner_runtime import _engine_for_project as _engine_for_project
from ftflow.core._runner_runtime import _eval_python as _eval_python
from ftflow.core._runner_runtime import _exp_number as _exp_number
from ftflow.core._runner_runtime import _latest_checkpoint as _latest_checkpoint
from ftflow.core._runner_runtime import _runtime_hub_env as _runtime_hub_env
from ftflow.core.errors import FtwError

__all__ = [
    "CONTAINER_PREFIX",
    "CONTAINER_TIMEOUT_S",
    "Check",
    "DEFAULT_TIMEOUT",
    "ERROR_LOG_TAIL_CHARS",
    "EVAL_PYTHON_ENV",
    "GIT_TIMEOUT",
    "IGNORED_RECIPE_KEYS",
    "INTERNAL_EXIT",
    "KIND_BUILD",
    "KIND_BUILD_CONTAINER",
    "KIND_DISTILL",
    "KIND_EVAL",
    "KIND_MODEL_EXPORT",
    "KIND_MODEL_PULL",
    "KIND_SERVE",
    "KIND_SWEEP",
    "KIND_TRAIN",
    "KIND_TRAIN_CONTAINER",
    "KIND_TRAIN_REMOTE",
    "MAX_EVAL_NEW_TOKENS",
    "MIN_EVAL_NEW_TOKENS",
    "MetricSource",
    "ModelPullOptions",
    "PORT_COMMAND_RE",
    "PREFLIGHT_EXIT",
    "RESUME_EXIT",
    "ResumePlan",
    "RunContext",
    "RunOptions",
    "RuntimeSettings",
    "SERIES_MAX_POINTS",
    "SERVE_HOST",
    "SERVE_PORT",
    "STREAM_TAIL_MAX_CHARS",
    "StreamOptions",
    "TIMEOUT_BY_KIND",
    "TRAIN_VENV_PYTHON",
    "adapter_dir",
    "allocate_run_dir",
    "command_credentials",
    "container_name",
    "container_options",
    "describe_build",
    "describe_distill",
    "describe_eval",
    "describe_for_kind",
    "describe_model_pull",
    "describe_serve",
    "describe_train",
    "elapsed_seconds",
    "error_summary",
    "eval_python",
    "execute",
    "is_gpu_kind",
    "job_metrics",
    "job_series",
    "list_adapters",
    "lock_resources",
    "newest_adapter",
    "platform",
    "port_from_argv",
    "port_from_command",
    "preflight",
    "prepare_run",
    "project_lock",
    "reject_concurrent",
    "relative_path",
    "resume_job",
    "run_build",
    "run_context",
    "run_train",
    "running_container_ids",
    "runtime_settings",
    "serve_argv",
    "subprocess",
    "template_check",
    "timeout_for_kind",
    "timestamp",
    "write_credentials",
    "write_error_report",
    "write_run_recipe",
    "write_run_state",
    "write_summary",
]


def _ps_container_ids(binary: str) -> dict[str, str]:
    """查询单一容器引擎在跑的容器：容器名 → 容器 ID；失败或超时返回空表。"""
    try:
        completed = subprocess.run(
            [binary, "ps", "--format", "{{.ID}} {{.Names}}"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=CONTAINER_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if completed.returncode != 0:
        return {}
    table: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2:
            table[parts[1]] = parts[0]
    return table


def running_container_ids() -> dict[str, str]:
    """查询 podman 与 docker 在跑的容器：容器名 → 容器 ID；不可用就跳过（不猜）。"""
    table: dict[str, str] = {}
    runtime = _container()
    for engine in runtime.ENGINE_ORDER:
        try:
            binary = runtime.runtime_binary(engine)
        except FtwError:
            continue
        for name, cid in _ps_container_ids(binary).items():
            table.setdefault(name, cid)
    return table


def _effective_method(project_dir: Path, override: str | None) -> str | None:
    """这次运行真正用的微调方式：--method 覆盖优先，否则看工程配方本身。

    引擎读的是配方副本，不是 Spec——手改过配方时，Spec 里的方式已经不准了，
    拿它去预检会误拦（Spec 说 qlora、配方里已改成 lora）。
    """
    adapter = _engine_for_project(project_dir)
    if override:
        finetuning_type, quantization_bit = generator.recipe_method(override)
        recipe: dict[str, Any] = {"finetuning_type": finetuning_type}
        if quantization_bit is not None:
            recipe["quantization_bit"] = quantization_bit
        return adapter.method_of_recipe(recipe)
    return adapter.method_of_recipe(_read_recipe(adapter.recipe_path(project_dir)))


def _method_check(project_dir: Path, options: RunOptions) -> Check:
    """方法预检：这个微调方式在当前环境里跑不起来就提前说清楚。

    别等引擎跑到一半才炸——qlora 缺 bitsandbytes 这类问题，几分钟起步的
    训练跑到量化那步才报错，白等（PRD US-RUN-004 预检）。
    """
    adapter = _engine_for_project(project_dir)
    method = _effective_method(project_dir, options.method)
    if not method:
        return Check("METHOD", True, "认不出微调方式，跳过方法预检")
    problem = adapter.method_problem(method)
    if not problem:
        return Check("METHOD", True, f"微调方式 {method} 在当前环境里可用")
    return Check(
        "METHOD",
        False,
        problem,
        hint=(
            f"装 {adapter.QLORA_PACKAGE}（CUDA 轮子），"
            f"或改用 lora：ftflow train {project_dir.name} --method lora"
        ),
    )


def _engine_check(project_dir: Path) -> Check:
    """引擎检查：版本要与工程钉的一致，对不上就拒并给安装命令。"""
    adapter = _engine_for_project(project_dir)
    name, locked = generator.locked_engine(project_dir)
    status, message = adapter.version_status(name, locked)
    if status == "mismatch":
        return Check("ENGINE_MISMATCH", False, message, adapter.install_command(locked))
    if status == "missing":
        return Check(
            "NO_ENGINE",
            False,
            message,
            f"在训练环境安装 {adapter.KIND}，或设置 {adapter.ENV_BINARY} 指向可执行文件",
        )
    return Check("ENGINE", True, message)


def _gpu_check(options: RunOptions, project_dir: Path | None = None) -> Check:
    """没有加速器就别起跑：CPU 冒烟要显式 --allow-cpu（PRD §10.4 退出码 10）。"""
    adapter = _engine_for_project(project_dir) if project_dir is not None else _engine()
    available = adapter.has_gpu()
    if available is None:
        return Check("NO_GPU", True, "查不到加速器信息，跳过 GPU 检查")
    if available:
        return Check("NO_GPU", True, "有可用加速器")
    if options.allow_cpu:
        return Check("NO_GPU", True, "没有加速器，按 --allow-cpu 只做 CPU 冒烟")
    return Check(
        "NO_GPU",
        False,
        "没有可用 GPU（CUDA 与 Apple MPS 都不可用）",
        "换到有卡的机器，或加 --allow-cpu 只做 CPU 冒烟",
    )


def template_check(project_dir: Path) -> Check:
    """模板与特殊 token 体检：阻断 eos==pad 等致命问题，提醒级问题仅透出提示。"""
    audit = template_guard.audit_project_template(project_dir)
    if not audit.ok:
        first = next(item for item in audit.findings if item.severity == "error")
        return Check(code="TEMPLATE_PREFLIGHT", ok=False, message=first.message, hint=first.hint)
    if audit.findings:
        codes = ", ".join(item.code for item in audit.findings)
        return Check(
            code="TEMPLATE_PREFLIGHT",
            ok=True,
            message=f"模板检查通过（{len(audit.findings)} 条提醒：{codes}）",
            hint=audit.findings[0].hint,
        )
    return Check(code="TEMPLATE_PREFLIGHT", ok=True, message="模板与特殊 token 检查通过", hint="")


def preflight(project_dir: Path, options: RunOptions | None = None) -> list[Check]:
    """起跑前预检：方法、引擎、GPU、模板与特殊 token 四项（PRD US-RUN-004）。

    顺序按「便宜且致命」排：先看方法与引擎，再看硬件与模板。
    """
    opts = options or RunOptions()
    return [
        _method_check(project_dir, opts),
        _engine_check(project_dir),
        _gpu_check(opts, project_dir),
        template_check(project_dir),
    ]


def _require_preflight(project_dir: Path, options: RunOptions) -> None:
    """预检不过就别起跑：环境不够时早失败比跑一半炸好。"""
    failed = [check for check in preflight(project_dir, options) if not check.ok]
    if not failed:
        return
    first = failed[0]
    raise FtwError(f"{first.code}：{first.message}", code=PREFLIGHT_EXIT, hint=first.hint)


def prepare_run(
    project_dir: Path,
    kind: str,
    argv: list[str] | None,
    settings: RuntimeSettings,
    options: RunOptions | None = None,
) -> RunContext:
    """准备本次运行的目录、配方与命令（调用方须已持有工程锁）。"""
    opts = options or RunOptions()
    # 预检要在分配运行目录之前：拦下来就不留空目录。
    # 远端训练不在本机跑，本机预检（引擎/GPU）与它无关，跳过。
    if kind.startswith("train.") and not opts.remote:
        _require_preflight(project_dir, opts)
    run_dir = allocate_run_dir(project_dir)
    recipe: Path | None = None
    final_argv = list(argv or [])
    if kind.startswith("train."):
        recipe = write_run_recipe(
            project_dir, run_dir, opts, in_container=settings.mode == "container"
        )
        if not opts.remote:
            final_argv = _train_argv(project_dir, recipe, settings, opts)
    return RunContext(
        run_dir=run_dir,
        exp_id=run_dir.name,
        kind=kind,
        argv=final_argv,
        recipe=recipe,
        adapter_dir=adapter_dir(run_dir),
    )


def _stream_to_log(
    argv: list[str],
    cwd: Path,
    kind: str,
    log_path: Path,
    *,
    options: StreamOptions | None = None,
) -> tuple[str, int]:
    """Popen 实时把 stdout/stderr 脱敏流式写进 log_path，内存仅留尾部供诊断。"""
    # 在门面内解析 timeout_for_kind，保证 monkeypatch runner.timeout_for_kind 生效。
    return _stream_to_log_with_timeout(
        argv,
        cwd,
        log_path,
        timeout=timeout_for_kind(kind),
        options=options,
    )


def reject_concurrent(root: Path, project: str, *, exclude: str | None = None) -> None:
    """同工程已有 run 在跑就拒绝（PRD 退出码 17）。

    lost 也算在跑：远端任务可能还活着，不该再起一个（PRD「不重复启动」）。
    """
    running = jobs.running_job(root, project)
    if running is None or (exclude is not None and running.id == exclude):
        return
    note = "（远端失联，远端任务可能还在跑）" if running.status == "lost" else ""
    raise FtwError(
        f"同工程已有 run 在跑：{running.id}（{running.kind}）{note}",
        code=locks.CONCURRENT_EXIT,
        hint="先 stop 该任务或等它结束",
    )


def _abort_running_job(
    root: Path, job_id: str, run: RunContext | None, exc: BaseException
) -> None:
    """mark_running 后若遇异常/中断，收尾为 failed，绝不留下永久 running 僵尸任务。"""
    scrub_vals = ws_settings.secret_values_for_scrub(root)
    reason = ws_settings.scrub_secrets(f"执行异常中断：{type(exc).__name__}: {exc}", scrub_vals)
    if run is not None:
        try:
            write_run_state(run.run_dir, job_id, "failed", "aborted")
        except OSError:
            pass
    try:
        current = jobs.get_job(root, job_id)
        if current.status not in jobs.TERMINAL_STATUSES:
            jobs.mark_finished(root, job_id, INTERNAL_EXIT, reason=reason[:200])
    except (FtwError, OSError):
        pass


def execute(
    root: Path,
    project_dir: Path,
    name: str,
    kind: str,
    command: str,
    argv: list[str],
    options: RunOptions | None = None,
) -> jobs.Job:
    """跑一次子进程，收输出、落日志、透传退出码。

    顺序：先拿锁（拒绝同工程并发），再分配运行目录与命令凭证，最后执行。
    """
    settings = runtime_settings(project_dir)
    resources = lock_resources(kind, name, settings.gpu)
    with locks.acquire(root, resources) as held:
        reject_concurrent(root, name)
        job_id = jobs.next_id()
        log_relative = f"state/logs/{job_id}.log"
        run_opts = replace(options or RunOptions(), job_id=job_id)
        run = prepare_run(project_dir, kind, argv, settings, options=run_opts)
        scrub_vals = ws_settings.secret_values_for_scrub(root)
        safe_command = ws_settings.scrub_secrets(" ".join(run.argv) or command, scrub_vals)
        safe_argv = [ws_settings.scrub_secrets(item, scrub_vals) for item in run.argv]
        jobs.create_job(
            root,
            job_id,
            name,
            kind,
            safe_command,
            log_relative,
            argv=safe_argv,
            port=port_from_argv(run.argv),
            run_dir=relative_path(run.run_dir, project_dir),
        )
        write_credentials(
            project_dir, run, job_id, log_relative, attempt=1, secret_values=scrub_vals
        )
        write_run_state(run.run_dir, job_id, "running", "running")
        jobs.mark_running(root, job_id)
        try:
            started = time.monotonic()
            child_env, secret_values = _runtime_hub_env(project_dir)
            with vram.sampler(run.run_dir):
                output, exit_code = _stream_to_log(
                    run.argv,
                    project_dir,
                    kind,
                    root / log_relative,
                    options=StreamOptions(fds=held.fds(), env=child_env, secrets=secret_values),
                )
            write_summary(run, job_id, log_relative, exit_code, time.monotonic() - started)
            if exit_code != 0:
                write_error_report(
                    project_dir, run.run_dir, output, exit_code, secret_values=secret_values
                )
            write_run_state(run.run_dir, job_id, "done", "finished")
            jobs.mark_finished(root, job_id, exit_code)
        except BaseException as exc:
            _abort_running_job(root, job_id, run, exc)
            raise
    return jobs.get_job(root, job_id)


def _is_train(kind: str) -> bool:
    """是不是训练任务（只有训练有配方与 checkpoint）。"""
    return kind.startswith("train.")


def _hyperparameter_diff(previous: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """配方里变了哪些键（output_dir 与续训指针不算超参）。"""
    keys = set(previous) | set(current)
    return sorted(
        key
        for key in keys
        if key not in IGNORED_RECIPE_KEYS and previous.get(key) != current.get(key)
    )


def _apply_resume(project_dir: Path, run_dir: Path, checkpoint: Path) -> None:
    """把续训起点写进本次运行的配方：只加 resume_from_checkpoint，不改超参。"""
    recipe_path = run_dir / "recipe.yaml"
    recipe = _read_recipe(recipe_path) or _read_recipe(
        _engine_for_project(project_dir).recipe_path(project_dir)
    )
    recipe["resume_from_checkpoint"] = relative_path(checkpoint, project_dir)
    recipe_path.write_text(
        yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def _previous_credentials(run_dir: Path | None) -> dict[str, Any]:
    if run_dir is None:
        return {}
    path = run_dir / "cmd.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _model_unchanged(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    """当前配方里的模型，还是记录时那一份吗。

    配方副本里的 model_name_or_path 往往是解析出来的本地快照路径，工程配方里
    还是模型 id：id 没变就不算改了配置，否则 retry 永远被拒（模型解析上线后必现）。
    真换了模型 id 则仍算改配置，照旧拒绝续训。
    """
    recorded = previous.get("model")
    if not isinstance(recorded, dict):
        return False
    value = str(current.get("model_name_or_path") or "")
    return value in {str(recorded.get("id") or ""), str(recorded.get("path") or "")}


def _resume_plan(project_dir: Path, job: jobs.Job) -> ResumePlan:
    """决定重试怎么跑：配置是否兼容、从哪个 checkpoint 续。

    超参变了就拒绝（退出码 7）：断点与配置不兼容时继续跑会得到不可复现的结果，
    AGENTS R9 要求先 merge 旧 adapter 再新训。
    """
    run_dir = project_dir / job.run_dir if job.run_dir else None
    if job.kind == KIND_SWEEP:
        raise FtwError(
            "sweep 的组合不单独重试",
            code=RESUME_EXIT,
            hint="重跑同一条 sweep 命令即可：已成功的组合会跳过，只补没跑完的",
        )
    if job.kind == KIND_TRAIN_REMOTE:
        # 远端任务的进程在目标机上：在本机重跑等于偷偷把训练搬回本机。
        raise FtwError(
            "远端任务不能在本机重试",
            code=RESUME_EXIT,
            hint="重新派发：ftflow train <name> --target <alias>；"
            "或 ftflow target collect 收产物",
        )
    previous = _previous_credentials(run_dir)
    recorded = previous.get("recipe")
    recorded = recorded if isinstance(recorded, dict) else {}
    # 只有训练才有配方可比；数据构建/评测没有超参，不做配置兼容性判断。
    current: dict[str, Any] = {}
    if _is_train(job.kind):
        adapter = _engine_for_project(project_dir)
        current = _read_recipe(adapter.recipe_path(project_dir))
        prepare_fn = getattr(adapter, "prepare_run_recipe", None)
        if current and callable(prepare_fn):
            current_for_prepare = dict(current)
            current_for_prepare.setdefault("output_dir", recorded.get("output_dir", ""))
            current = prepare_fn(current_for_prepare, project_dir=project_dir, run_dir=run_dir)
    # 没有基线（老任务没有 cmd.json）就无从比对，不拿「没记录」当「配置变了」。
    differing = _hyperparameter_diff(recorded, current) if recorded else []
    if "model_name_or_path" in differing and _model_unchanged(previous, current):
        differing.remove("model_name_or_path")
    if differing:
        raise FtwError(
            f"断点与配置不兼容：{', '.join(differing)}",
            code=RESUME_EXIT,
            hint="先 merge 旧 adapter 再新训（AGENTS R9），不要在旧 checkpoint 上改超参",
        )
    argv = list(job.argv) if job.argv else list(describe_for_kind(project_dir, job.kind)[2])
    checkpoint = _latest_checkpoint(project_dir, run_dir)
    if checkpoint is not None and run_dir is not None:
        _apply_resume(project_dir, run_dir, checkpoint)
    detail = {
        "resumed_from": relative_path(checkpoint, project_dir) if checkpoint else None,
        "config_diff": differing,
    }
    reason = "人工重试"
    if checkpoint is not None:
        reason += f"：从 {checkpoint.name} 续训"
    else:
        reason += "：没有可恢复的 checkpoint，重新开始"
    return ResumePlan(argv=argv, reason=reason, detail=detail)


def resume_job(root: Path, project_dir: Path, job_id: str) -> jobs.Job:
    """人工重试：failed → queued → running，日志追加，不新建任务。

    先查配置是否兼容（AGENTS R8）：超参变了就拒绝，退出码 7；
    兼容则从最近可恢复 checkpoint 继续，不改超参、不手动加载权重。
    """
    job = jobs.get_job(root, job_id)
    if job.status != "failed":
        raise FtwError(f"只有 failed 可以重试：当前 {job.status}", hint="用 ftflow status 查看")
    settings = runtime_settings(project_dir)
    resources = lock_resources(job.kind, job.project, settings.gpu)
    with locks.acquire(root, resources) as held:
        reject_concurrent(root, job.project, exclude=job_id)
        plan = _resume_plan(project_dir, job)
        jobs.retry(root, job_id, reason=plan.reason, detail=plan.detail)
        retried = jobs.get_job(root, job_id)
        run = run_context(project_dir, retried)
        if run is not None:
            scrub_vals = ws_settings.secret_values_for_scrub(root)
            write_credentials(
                project_dir,
                run,
                job_id,
                job.log_path,
                attempt=retried.attempts + 1,
                secret_values=scrub_vals,
            )
            write_run_state(run.run_dir, job_id, "running", "running")
        jobs.mark_running(root, job_id)
        try:
            started = time.monotonic()
            child_env, secret_values = _runtime_hub_env(project_dir)
            sampler = vram.sampler(run.run_dir) if run is not None else nullcontext()
            with sampler:
                output, exit_code = _stream_to_log(
                    plan.argv,
                    project_dir,
                    job.kind,
                    root / job.log_path,
                    options=StreamOptions(
                        fds=held.fds(),
                        append=True,
                        header=f"\n[retry] {' '.join(plan.argv)}\n",
                        env=child_env,
                        secrets=secret_values,
                    ),
                )
            if run is not None:
                write_summary(run, job.id, job.log_path, exit_code, time.monotonic() - started)
                if exit_code != 0:
                    write_error_report(
                        project_dir, run.run_dir, output, exit_code, secret_values=secret_values
                    )
                write_run_state(run.run_dir, job.id, "done", "finished")
            jobs.mark_finished(root, job_id, exit_code)
        except BaseException as exc:
            _abort_running_job(root, job_id, run, exc)
            raise
    return jobs.get_job(root, job_id)


def run_context(project_dir: Path, job: jobs.Job) -> RunContext | None:
    """从任务记录还原运行目录（重试与 detached 收尾时用）。"""
    if not job.run_dir:
        return None
    run_dir = project_dir / job.run_dir
    if not run_dir.is_dir():
        return None
    recipe = run_dir / "recipe.yaml"
    return RunContext(
        run_dir=run_dir,
        exp_id=run_dir.name,
        kind=job.kind,
        argv=list(job.argv or []),
        recipe=recipe if recipe.is_file() else None,
        adapter_dir=adapter_dir(run_dir),
    )


def run_build(root: Path, project_dir: Path, name: str, use_container: bool = False) -> jobs.Job:
    kind, command, argv = describe_build(project_dir, use_container)
    return execute(root, project_dir, name, kind, command, argv)


def run_train(
    root: Path,
    project_dir: Path,
    name: str,
    options: RunOptions | None = None,
) -> jobs.Job:
    kind, command, argv = describe_train(project_dir)
    return execute(root, project_dir, name, kind, command, argv, options=options)
