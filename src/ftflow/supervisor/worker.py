"""detached 任务的执行体：`python -m ftflow.supervisor.worker <root> <job_id>`。

自己写日志、自己结束 Job 状态；进程被杀时由 `reap` 兜底。
心跳每 5 秒刷新一次（NFR-13 要求 ≤10 秒）；失败按 runtime.restart 上限重启（NFR-14）。
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftflow.adapters import container, llamafactory
from ftflow.core import hardware, jobs, locks, logs, platform_ops, runner, vram
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_INTERNAL, FtwError
from ftflow.deploy import dispatch
from ftflow.supervisor import monitor, recovery, service

INTERNAL_EXIT = EXIT_INTERNAL

# 平台自己构造的「可重试」退出码：9 内部错误、125 容器运行时瞬时错误（如镜像拉取失败）。
# 124（timeout）平台从不构造（runner 明确不自造 124），不收。
RETRYABLE_EXITS = frozenset({INTERNAL_EXIT, 125})
# SIGINT/SIGTERM 是蓄意停机（人工或编排器杀的），自动重启等于复活被杀的任务；
# 其余信号死亡（宿主负数、容器 128+N，如 SIGKILL/SIGSEGV）按瞬时故障重试。
DELIBERATE_SIGNALS = frozenset({2, 15})
PYTHON_ENV = "FTFLOW_PYTHON"
SERVE_PORT = "8000"
HEARTBEAT_INTERVAL_S = 5.0
LOCK_FDS_ENV = "FTFLOW_LOCK_FDS"
LOCK_RESOURCES_ENV = "FTFLOW_LOCK_RESOURCES"
_WIN_LOCK_RETRY_STEP_S = 0.05
_WIN_LOCK_TIMEOUT_S = 2.0
DIAGNOSIS_LINES = 20
ERROR_REPORT_TAIL_LINES = 200
# AGENTS §3.5 #5：OOM 自动自愈最多 2 次，默认退避 30s / 120s（spec.py 冻结）。
OOM_HEAL_MAX_RETRIES = recovery.MAX_OOM_HEALS
OOM_HEAL_BACKOFF_S: tuple[int, ...] = (30, 120)
OOM_HEAL_REASON_PREFIX = "白名单自愈"


def _python(project_dir: Path | None = None) -> str:
    """评测/服务优先 FTFLOW_PYTHON，其次探测工作区 .cache/train-venv/bin/python。"""
    override = os.environ.get(PYTHON_ENV)
    if override:
        return override
    if project_dir is not None:
        return runner.eval_python(project_dir)
    return sys.executable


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


def _parse_windows_lock_resources() -> tuple[str, ...]:
    """解析 Windows 下父进程透传的锁资源 JSON 列表；非空但损坏/非法时 fail-closed 抛错。"""
    raw = os.environ.get(LOCK_RESOURCES_ENV, "").strip()
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FtwError(
            f"{LOCK_RESOURCES_ENV} JSON 解析失败：{exc.msg}",
            code=EXIT_CONFIG,
            hint="检查控制面派发环境变量 FTFLOW_LOCK_RESOURCES 是否为合法字符串数组",
        ) from exc
    if not isinstance(parsed, list) or not all(
        isinstance(item, str) and bool(item) for item in parsed
    ):
        raise FtwError(
            f"{LOCK_RESOURCES_ENV} 格式非法：必须为非空字符串 JSON 数组",
            code=EXIT_CONFIG,
            hint="检查控制面派发环境变量 FTFLOW_LOCK_RESOURCES",
        )
    return tuple(parsed)


@contextlib.contextmanager
def _acquire_windows_locks(root: Path) -> Iterator[None]:
    """仅 Windows 下由 worker 自行持有资源锁，带短重试覆盖父锁释放交接窗口。"""
    if sys.platform != "win32":
        yield
        return
    resources = _parse_windows_lock_resources()
    if not resources:
        yield
        return
    deadline = time.monotonic() + _WIN_LOCK_TIMEOUT_S
    with contextlib.ExitStack() as stack:
        while True:
            try:
                stack.enter_context(locks.acquire(root, resources))
                break
            except FtwError as exc:
                if exc.code != locks.CONCURRENT_EXIT or time.monotonic() >= deadline:
                    raise
                time.sleep(_WIN_LOCK_RETRY_STEP_S)
        yield


def _argv(job: jobs.Job, project_dir: Path) -> list[str]:
    """优先用任务记录里的结构化 argv；没有再按 kind 兜底重建。

    端口从任务记录的 port 字段取，不再从展示字符串里正则抠（AGENTS §4 #8）。
    """
    if job.argv:
        return list(job.argv)
    if job.kind.endswith(".container"):
        settings = runner.runtime_settings(project_dir)
        engine = container.detect_engine(settings.engine)
        if job.kind == runner.KIND_TRAIN_CONTAINER:
            candidate = (project_dir / job.run_dir / "recipe.yaml") if job.run_dir else None
            recipe = (
                candidate
                if candidate is not None and candidate.is_file()
                else llamafactory.recipe_path(project_dir)
            )
            return container.train_command(
                project_dir,
                recipe,
                settings.image_ref(),
                settings.gpu,
                options=runner.container_options(project_dir, settings, job.id, engine=engine),
            )
        return container.build_command(
            project_dir, settings.image_ref(), settings.gpu, engine=engine
        )
    if job.kind.startswith("train."):
        return llamafactory.train_argv(project_dir)
    if job.kind == "eval.compare":
        return [_python(project_dir), "eval.py"]
    if job.kind == "serve.http":
        return [_python(project_dir), "serve/app.py", "--port", str(job.port or SERVE_PORT)]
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

    def stop(self, *, unlink: bool = True) -> None:
        self._stop.set()
        self._thread.join(timeout=HEARTBEAT_INTERVAL_S)
        if self._thread.is_alive():
            # 线程正卡在一次写入里：unlink 后它再 replace 就会留下「新鲜」心跳，
            # 让 daemon 误以为任务还活着；再等一轮让它退出再删。
            self._thread.join(timeout=HEARTBEAT_INTERVAL_S)
        if unlink:
            self.unlink()

    def unlink(self) -> None:
        self._path.unlink(missing_ok=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._write()
            self._stop.wait(HEARTBEAT_INTERVAL_S)

    def _write(self) -> None:
        if self._stop.is_set():
            return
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
    return [
        pid for pid in service.group_members(platform_ops.current_pgrp()) if pid != os.getpid()
    ]


def _child_env_and_secrets(
    project_dir: Path, root: Path | None
) -> tuple[dict[str, str], tuple[str, ...]]:
    ws_root = root
    if ws_root is None and project_dir.parent.name == "projects":
        ws_root = project_dir.parent.parent
    return ws_settings.merged_hub_env(ws_root)


MODEL_PULL_PROGRESS_PREFIX = "[model-pull-progress] "
MODEL_PULL_SIGNAL_FIELDS = frozenset(
    {
        "model_id",
        "source",
        "bytes_done",
        "bytes_total",
        "percent",
        "speed_bps",
        "eta_s",
        "files_done",
        "files_total",
        "current_file",
    }
)
MAX_CURRENT_FILE_CHARS = 256


class _PullLogState:
    def __init__(self, secret_values: tuple[str, ...]) -> None:
        self.secret_values = secret_values
        self.files_done: int | None = None
        self.logged_done = False
        self.warned_signal = False


def _extract_pull_payload(raw: dict[str, Any]) -> dict[str, Any]:
    payload = {key: raw[key] for key in MODEL_PULL_SIGNAL_FIELDS if key in raw}
    current_file = payload.get("current_file")
    if isinstance(current_file, str):
        payload["current_file"] = current_file[:MAX_CURRENT_FILE_CHARS]
    return payload


def _clean_pull_text(value: Any) -> str:
    """去除控制字符（含 CR/LF 与 DEL）并截断长度，防止日志注入。"""
    if not isinstance(value, str):
        return ""
    return "".join(ch for ch in value if ch >= " " and ch != "\x7f")[:MAX_CURRENT_FILE_CHARS]


def _reject_non_finite(token: str) -> Any:
    """拒绝非标准 JSON 的 NaN/Infinity/-Infinity 常量。"""
    raise ValueError(f"非有限 JSON 常量：{token}")


def _log_pull_summary(payload: dict[str, Any], log: Any, state: _PullLogState) -> None:
    files_done = payload.get("files_done")
    files_total = payload.get("files_total")
    pct = payload.get("percent")
    valid_fd = isinstance(files_done, int) and not isinstance(files_done, bool)
    pct_val = (
        float(pct)
        if not isinstance(pct, bool) and isinstance(pct, (int, float)) and math.isfinite(float(pct))
        else None
    )
    is_done = pct_val == 100.0
    file_advanced = valid_fd and state.files_done is not None and files_done != state.files_done
    if file_advanced or (is_done and not state.logged_done):
        if is_done:
            state.logged_done = True
        pct_text = f"{pct_val:.1f}%" if pct_val is not None else "-"
        model_id = _clean_pull_text(payload.get("model_id"))
        source = _clean_pull_text(payload.get("source"))
        current_file = _clean_pull_text(payload.get("current_file"))
        src_part = f" source={source}" if source else ""
        file_part = f" file={current_file}" if current_file else ""
        log.write(
            f"[model-pull] {model_id}{src_part} "
            f"files={files_done}/{files_total} progress={pct_text}{file_part}\n"
        )
        log.flush()
    if valid_fd:
        state.files_done = files_done


def _handle_pull_progress_line(
    line: str,
    log: Any,
    signal_ctx: tuple[Path, jobs.Job] | None,
    state: _PullLogState,
) -> None:
    safe_line = ws_settings.scrub_secrets(line, state.secret_values)
    raw_body = safe_line[len(MODEL_PULL_PROGRESS_PREFIX) :].strip()
    try:
        parsed = json.loads(raw_body, parse_constant=_reject_non_finite)
    except ValueError:
        log.write(f"[model-pull-progress] 忽略非法进度行：{raw_body[:200]}\n")
        log.flush()
        return
    if not isinstance(parsed, dict):
        return
    payload = _extract_pull_payload(parsed)
    if signal_ctx is not None:
        ws_root, job = signal_ctx
        try:
            monitor.append_signal(
                ws_root,
                job.id,
                monitor.EVENT_MODEL_PULL_PROGRESS,
                payload,
                project=job.project,
            )
        except (ValueError, OSError, FtwError) as exc:
            if not state.warned_signal:
                state.warned_signal = True
                safe_err = ws_settings.scrub_secrets(str(exc), state.secret_values)[:200]
                log.write(f"[model-pull] 写入进度信号失败：{safe_err}\n")
                log.flush()
            if isinstance(exc, ValueError):
                return
    _log_pull_summary(payload, log, state)


def _run_child(
    argv: list[str],
    project_dir: Path,
    log: Any,
    *,
    root: Path | None = None,
    signal_ctx: tuple[Path, jobs.Job] | None = None,
) -> int:
    """跑一次子进程：合并工作区 hub env，逐行脱敏后写日志，并透传锁 fd。"""
    merged_env, secret_values = _child_env_and_secrets(project_dir, root)
    pull_state = _PullLogState(secret_values)
    is_model_pull = signal_ctx is not None and signal_ctx[1].kind == runner.KIND_MODEL_PULL
    try:
        proc = subprocess.Popen(
            argv,
            cwd=project_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=merged_env,
            **platform_ops.popen_pass_fds_kwargs(_lock_fds()),
        )
    except OSError:
        log.write(ws_settings.scrub_secrets(traceback.format_exc(), secret_values))
        return INTERNAL_EXIT
    try:
        assert proc.stdout is not None
        with proc.stdout:
            for line in proc.stdout:
                if is_model_pull and line.startswith(MODEL_PULL_PROGRESS_PREFIX):
                    _handle_pull_progress_line(line, log, signal_ctx, pull_state)
                    continue
                log.write(ws_settings.scrub_secrets(line, secret_values))
                log.flush()
    finally:
        returncode = proc.wait()
    return returncode


def _write_diagnosis(
    root: Path,
    job: jobs.Job,
    exit_code: int,
    restarts: int,
    extra: list[str] | None = None,
    no_retry: bool = False,
) -> Path:
    """诊断说明：证据（退出码、重启次数、日志尾部）、结论与建议。

    extra 给了说明这次不是「重启用尽」，而是「白名单内没得救了，要人工审批」；
    no_retry 与 extra 互斥，当前调用方各用其一。
    """
    target = root / job.log_path
    tail = logs.tail_lines(target, DIAGNOSIS_LINES)
    if no_retry:
        conclusion = (
            f"退出码 {exit_code} 不在可重试白名单内，按策略不重启；"
            "任务终态 failed，没有重试。"
        )
    elif extra:
        conclusion = "白名单内的自愈手段已用尽，按 AGENTS §2.6 R4 停下等人工审批，不再自动重启。"
    else:
        conclusion = f"按 runtime.restart 的上限重启 {restarts} 次仍失败，任务终态 failed。"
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
        conclusion,
        "",
        "先看下面的日志尾部定位原因；配置变了就改回原配置后 `ftflow retry`，",
        "否则按新超参起一次新训练（旧 adapter 先 merge，AGENTS R9）。",
    ]
    if extra:
        lines += ["", "## 需要人工审批", "", *[f"- {item}" for item in extra]]
    lines += ["", "## 日志尾部", "", "```", *tail, "```"]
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


def _log_tail(log_path: Path, count: int = recovery.LOG_TAIL_LINES) -> str:
    """任务日志尾部：自愈与失败诊断经 logs.tail_lines 反向读取，不全量加载大日志。"""
    return "\n".join(logs.tail_lines(log_path, count))


def _resolve_target_profile(
    project_dir: Path, job: jobs.Job
) -> hardware.HardwareProfile | None:
    """按任务真实目标别名读取硬件画像缓存；远端解析失败绝不回退 local。"""
    alias: str | None = "local"
    if service.is_remote_job(job):
        try:
            alias = dispatch.alias_of(project_dir, job)
        except (FtwError, OSError):
            alias = None
    if alias is None:
        return None
    try:
        return hardware.load_cached(alias)
    except (FtwError, OSError):
        return None


def _build_plan_context(root: Path, job: jobs.Job, project_dir: Path) -> recovery.PlanContext:
    profile = _resolve_target_profile(project_dir, job)
    return recovery.read_plan_context(project_dir, root=root, profile=profile)


def _heal_plan(
    root: Path, job: jobs.Job, project_dir: Path
) -> tuple[recovery.Plan | None, list[str]]:
    """结合日志尾部、llamafactory.diagnose 与既有 error.json 识别 OOM 并生成修复计划。"""
    tail = _log_tail(root / job.log_path)
    run_dir = project_dir / job.run_dir if job.run_dir else None
    candidates = list(recovery.detect_oom(tail))
    # worker 仅在 _run_with_restart() 返回后才写 error.json，当次本地失败需先直接 diagnose 日志尾。
    diagnosed = llamafactory.diagnose(tail)
    if diagnosed.get("code") == "OOM":
        msg = str(diagnosed.get("message") or "").strip()[:recovery.MAX_EVIDENCE_CHARS]
        if msg:
            candidates.append(msg)
    candidates.extend(recovery.detect_oom_from_error_report(run_dir))
    evidence = list(dict.fromkeys(line for line in candidates if line))[:recovery.EVIDENCE_LINES]
    if not evidence:
        return None, []
    hyper, options, step_context = recovery.read_recovery_context(project_dir)
    ctx = _build_plan_context(root, job, project_dir)
    return (
        recovery.plan_fix(hyper, options, evidence, step_context=step_context, context=ctx),
        evidence,
    )


def _recovery_ref(job: jobs.Job) -> str:
    """运行目录内的 recovery.json 相对路径；无运行目录时为空串。"""
    return f"{job.run_dir}/{recovery.RECOVERY_FILE}" if job.run_dir else ""


def _evidence_line_numbers(log_path: Path, needles: tuple[str, ...]) -> dict[str, int]:
    """流式扫描日志找每条证据最后一次出现的 1-based 行号，不全量载入大日志。"""
    found: dict[str, int] = {}
    if not needles or not log_path.is_file():
        return found
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw in enumerate(handle, start=1):
            for needle in needles:
                if needle and needle in raw:
                    found[needle] = line_no
    return found


def _error_report_evidence(root: Path, job: jobs.Job) -> tuple[str, set[str], str]:
    """读取运行目录 error.json 的相对路径、OOM 证据集合与原文。"""
    if not job.run_dir:
        return "", set(), ""
    run_dir = root / "projects" / job.project / job.run_dir
    report_path = run_dir / recovery.ERROR_REPORT_FILE
    if not report_path.is_file():
        return "", set(), ""
    try:
        raw = report_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        raw = ""
    return (
        f"{job.run_dir}/{recovery.ERROR_REPORT_FILE}",
        set(recovery.detect_oom_from_error_report(run_dir)),
        raw,
    )


def _approval_findings(
    root: Path, job: jobs.Job, plan: recovery.Plan
) -> list[dict[str, Any]]:
    """按 05-ops §4 与 ADR-0021 §2 构造白名单用尽的 Finding 列表（必带日志或 error.json 证据）。"""
    line_map = _evidence_line_numbers(root / job.log_path, plan.evidence)
    error_path, error_hits, error_raw = _error_report_evidence(root, job)
    evidences: list[dict[str, Any]] = []
    for text in plan.evidence:
        if text in line_map:
            evidences.append({"path": job.log_path, "line": line_map[text], "text": text})
        elif error_path and (text in error_hits or (error_raw and text in error_raw)):
            evidences.append({"path": error_path, "line": 0, "text": text})
        else:
            evidences.append({"path": job.log_path, "line": 0, "text": text})
    if not evidences:
        evidences = [{"path": job.log_path, "line": 0, "text": plan.reason}]
    return [
        {
            "id": f"F-HEAL-{job.id}",
            "signal": "oom",
            "severity": "error",
            "evidence": evidences,
            "conclusion": plan.reason,
            "action_taken": [],
            "suggestion": "白名单已用尽：在审批卡片确认修改方法/精度/模型，或人工调整 Spec 后重试",
            "at": runner.timestamp(),
        }
    ]


def _note_heal(
    root: Path,
    job: jobs.Job,
    log: Any,
    run_dir: Path | None,
    plan: recovery.Plan,
    applied: list[dict[str, Any]],
    exit_code: int,
) -> None:
    """白名单自愈的留痕：recovery.json、任务事件、执行信号流与日志（AGENTS §3.5 #4）。"""
    recovery.record_attempt(
        run_dir,
        job.id,
        {
            "exit_code": exit_code,
            "action": "heal",
            "evidence": list(plan.evidence),
            "fixes": applied,
        },
    )
    summary = "，".join(
        f"{item['field']} {item['before']}→{item['after']}" for item in applied
    )
    for item in applied:
        log.write(
            f"\n[heal] {item['field']} {item['before']} → {item['after']}：{item['reason']}\n"
        )
    log.flush()
    jobs.append_event(
        root,
        jobs.Event(
            job.id,
            "running",
            "running",
            jobs.ACTOR_SUPERVISOR,
            f"白名单自愈：{summary}",
            {"fixes": applied, "evidence": list(plan.evidence)},
        ),
    )
    monitor.append_signal(
        root,
        job.id,
        monitor.EVENT_HEAL_APPLIED,
        {"plan": applied, "recovery_ref": _recovery_ref(job)},
        project=job.project,
    )


def _note_approval(
    root: Path,
    job: jobs.Job,
    log: Any,
    run_dir: Path | None,
    plan: recovery.Plan,
    exit_code: int,
) -> None:
    """停下等审批的留痕：recovery.json（含 plan/options 供 heal/decision 重建）、任务事件与信号。"""
    plan_items = [recovery.fix_to_dict(fix) for fix in plan.fixes]
    option_items = [recovery.option_to_dict(opt) for opt in plan.options]
    recovery.record_attempt(
        run_dir,
        job.id,
        {
            "exit_code": exit_code,
            "action": "requires_approval",
            "reason": plan.reason,
            "evidence": list(plan.evidence),
            "plan": plan_items,
            "options": option_items,
        },
    )
    jobs.append_event(
        root,
        jobs.Event(
            job.id, "running", "running", jobs.ACTOR_SUPERVISOR,
            f"自愈停下等审批：{plan.reason}",
            {"evidence": list(plan.evidence), "options": option_items},
        ),
    )
    log.flush()
    monitor.append_signal(
        root,
        job.id,
        monitor.EVENT_HEAL_APPROVAL,
        {
            "reason": plan.reason,
            "plan": plan_items,
            "options": option_items,
            "findings": _approval_findings(root, job, plan),
            "recovery_ref": _recovery_ref(job),
            "approval_id": None,
        },
        project=job.project,
    )
    log.write(f"\n[heal] 需要人工审批：{plan.reason}\n")
    log.flush()


def _recover(
    root: Path, job: jobs.Job, log: Any, exit_code: int, plan: recovery.Plan | None
) -> str | None:
    """失败后先问白名单能不能救：能就改并记录，不能就返回要审批的理由。

    plan 由调用方先算好：证据判定必须在 no-retry 门禁之前（OOM 靠日志证据，
    不靠退出码），这里不再重复算。
    返回 None 表示可以按原策略重启；返回理由表示要停下等人工审批。
    """
    project_dir = root / "projects" / job.project
    run_dir = project_dir / job.run_dir if job.run_dir else None
    if plan is None:
        recovery.record_attempt(
            run_dir, job.id, {"exit_code": exit_code, "action": "restart", "evidence": []}
        )
        return None
    if plan.requires_approval:
        _note_approval(root, job, log, run_dir, plan, exit_code)
        return plan.reason
    profile = _resolve_target_profile(project_dir, job)
    accel = profile.accelerator if profile is not None else None
    applied = recovery.apply_plan(project_dir, run_dir, plan, accelerator=accel)
    _note_heal(root, job, log, run_dir, plan, applied, exit_code)
    return None


def _mark_exhausted(
    root: Path, job: jobs.Job, project_dir: Path, exit_code: int, restarts: int
) -> None:
    """重启用尽：记一次尝试、写事件、出诊断。"""
    run_dir = project_dir / job.run_dir if job.run_dir else None
    recovery.record_attempt(
        run_dir, job.id, {"exit_code": exit_code, "action": "exhausted", "evidence": []}
    )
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


def _mark_no_retry(
    root: Path, job: jobs.Job, project_dir: Path, exit_code: int, restarts: int
) -> None:
    """不重启的终态：一次没重启不叫「用尽」，recovery.json 里单独记 no_retry。"""
    run_dir = project_dir / job.run_dir if job.run_dir else None
    recovery.record_attempt(
        run_dir, job.id, {"exit_code": exit_code, "action": "no_retry", "evidence": []}
    )
    jobs.append_event(
        root,
        jobs.Event(
            job.id,
            "running",
            "failed",
            jobs.ACTOR_SUPERVISOR,
            f"退出码 {exit_code} 不在可重试白名单内，不重启，终态 failed",
            {"exit_code": exit_code},
        ),
    )
    _write_diagnosis(root, job, exit_code, restarts, no_retry=True)


def _should_retry(exit_code: int) -> bool:
    """只有信号死亡（宿主负数、容器 128+N）与白名单瞬时码才重试；蓄意的 SIGINT/SIGTERM 不复活。"""
    if exit_code < 0:
        return -exit_code not in DELIBERATE_SIGNALS
    if exit_code in RETRYABLE_EXITS:
        return True
    return 128 < exit_code <= 128 + 31 and (exit_code - 128) not in DELIBERATE_SIGNALS


@dataclass(frozen=True)
class _RetryNote:
    restarts: int
    exit_code: int
    max_restarts: int
    backoff_s: int


def _oom_heal_count(root: Path, job_id: str, run_dir: Path | None) -> int:
    """仅统计白名单自愈次数，严禁混入计划内重启或审批事件。"""
    from_file = recovery.count_oom_heals(run_dir)
    from_events = sum(
        1
        for event in jobs.list_events(root, job_id)
        if str(event.get("reason") or "").startswith(OOM_HEAL_REASON_PREFIX)
    )
    return max(from_file, from_events)


def _oom_backoff_s(settings: runner.RuntimeSettings, oom_heals: int) -> int:
    """OOM 自愈默认退避 30s/120s；若工程显式配置全零退避则尊重 0（便于单测）。"""
    if settings.restart_backoff_s and all(val == 0 for val in settings.restart_backoff_s):
        return 0
    idx = min(max(oom_heals, 0), len(OOM_HEAL_BACKOFF_S) - 1)
    return OOM_HEAL_BACKOFF_S[idx]


def _escalate_oom_plan(
    root: Path, job: jobs.Job, project_dir: Path, evidence: list[str]
) -> recovery.Plan:
    hyper, options, step_context = recovery.read_recovery_context(project_dir)
    ctx = _build_plan_context(root, job, project_dir)
    return recovery.exhausted_plan(
        hyper, options, evidence, step_context=step_context, context=ctx
    )


def _note_retry_scheduled(root: Path, job: jobs.Job, note: _RetryNote) -> int:
    """重试退避调度留痕（任务事件 + 执行信号流），返回退避秒数。"""
    attempt = note.restarts + 1
    jobs.append_event(
        root,
        jobs.Event(
            job.id,
            "running",
            "running",
            jobs.ACTOR_SUPERVISOR,
            f"第 {attempt}/{note.max_restarts} 次重启",
            {"exit_code": note.exit_code, "backoff_s": note.backoff_s},
        ),
    )
    monitor.append_signal(
        root,
        job.id,
        monitor.EVENT_RETRY,
        {
            "attempt": attempt,
            "delay_s": int(note.backoff_s),
            "reason": f"第 {attempt}/{note.max_restarts} 次重启（退出码 {note.exit_code}）",
        },
        project=job.project,
    )
    return note.backoff_s


NO_AUTO_RESTART_KINDS = frozenset(
    {runner.KIND_MODEL_EXPORT, runner.KIND_DISTILL, runner.KIND_MODEL_PULL}
)


def _handle_post_loop_exit(
    root: Path,
    job: jobs.Job,
    log: Any,
    exit_code: int,
    state: tuple[int, bool, runner.RuntimeSettings],
) -> int:
    restarts, group_still_alive, settings = state
    if exit_code == 0 or group_still_alive or job.kind in NO_AUTO_RESTART_KINDS:
        return exit_code
    project_dir = root / "projects" / job.project
    run_dir = project_dir / job.run_dir if job.run_dir else None
    if (
        job.kind.startswith("train.")
        and settings.restart_max > 0
        and _oom_heal_count(root, job.id, run_dir) >= OOM_HEAL_MAX_RETRIES
    ):
        plan, _ = _heal_plan(root, job, project_dir)
        if plan is not None:
            escalated = _escalate_oom_plan(root, job, project_dir, list(plan.evidence))
            reason = _recover(root, job, log, exit_code, escalated)
            if reason is not None:
                _write_diagnosis(root, job, recovery.EXIT_APPROVAL, restarts, extra=[reason])
                return recovery.EXIT_APPROVAL
    if restarts >= settings.restart_max:
        _mark_exhausted(root, job, project_dir, exit_code, restarts)
    return exit_code


def _run_with_restart(
    root: Path, job: jobs.Job, argv: list[str], log: Any, heartbeat: _Heartbeat
) -> tuple[int, int]:
    """跑子进程；OOM 白名单自愈封顶 2 次（30s/120s），其余按 runtime.restart 策略重启。"""
    project_dir = root / "projects" / job.project
    run_dir = project_dir / job.run_dir if job.run_dir else None
    settings = runner.runtime_settings(project_dir)
    restarts = jobs.count_events(root, job.id, actor=jobs.ACTOR_SUPERVISOR, to_status="running")
    group_still_alive = False
    exit_code = _run_child(argv, project_dir, log, root=root, signal_ctx=(root, job))
    if job.kind in NO_AUTO_RESTART_KINDS:
        return exit_code, restarts
    while exit_code != 0 and restarts < settings.restart_max:
        alive = _others_in_group()
        if alive:
            # 组里还有别的进程在跑：不能起第二次（AGENTS R1 不打断在跑的进程）
            group_still_alive = True
            log.write(f"\n[restart] 进程组里还有活进程 {alive}，不重启，等它们退出\n")
            log.flush()
            break
        plan = _heal_plan(root, job, project_dir)[0] if job.kind.startswith("train.") else None
        if plan is None and not _should_retry(exit_code):
            log.write(f"\n[no-retry] 退出码 {exit_code} 不在可重试白名单内，按策略不重启\n")
            log.flush()
            _mark_no_retry(root, job, project_dir, exit_code, restarts)
            return exit_code, restarts
        oom_heals = _oom_heal_count(root, job.id, run_dir) if plan is not None else 0
        if plan is not None and not plan.requires_approval and oom_heals >= OOM_HEAL_MAX_RETRIES:
            plan = _escalate_oom_plan(root, job, project_dir, list(plan.evidence))
        reason = _recover(root, job, log, exit_code, plan)
        if reason is not None:
            _write_diagnosis(root, job, recovery.EXIT_APPROVAL, restarts, extra=[reason])
            return recovery.EXIT_APPROVAL, restarts
        delay = _oom_backoff_s(settings, oom_heals) if plan else settings.backoff_at(restarts)
        backoff = _note_retry_scheduled(
            root, job, _RetryNote(restarts, exit_code, settings.restart_max, delay)
        )
        log.write(f"\n[restart] 第 {restarts + 1} 次重启，退避 {backoff}s，退出码 {exit_code}\n")
        log.flush()
        heartbeat.phase("backoff")
        time.sleep(backoff)
        heartbeat.phase("running")
        exit_code = _run_child(argv, project_dir, log, root=root, signal_ctx=(root, job))
        restarts += 1
    exit_code = _handle_post_loop_exit(
        root, job, log, exit_code, (restarts, group_still_alive, settings)
    )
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
    run = runner.run_context(project_dir, job)
    exit_code = INTERNAL_EXIT
    started = time.monotonic()
    heartbeat = _Heartbeat(root, job_id, os.getpid(), platform_ops.current_pgrp())
    heartbeat.start()
    secret_values = ws_settings.secret_values_for_scrub(root)

    try:
        with log_path.open("w", encoding="utf-8") as log:
            safe_cmd = ws_settings.scrub_secrets(job.command, secret_values)
            log.write(f"job {job.id} {job.kind} start\ncommand: {safe_cmd}\n")
            log.flush()
            heartbeat.phase("running")
            sampler_ctx: contextlib.AbstractContextManager[Any] = (
                vram.sampler(run.run_dir) if run is not None else contextlib.nullcontext()
            )
            try:
                with _acquire_windows_locks(root), sampler_ctx:
                    exit_code, _ = _run_with_restart(
                        root, job, _argv(job, project_dir), log, heartbeat
                    )
            except FtwError as exc:
                prefix = "资源锁冲突" if exc.code == locks.CONCURRENT_EXIT else "配置错误"
                err_text = f"{prefix}：{exc.message}\n{exc.hint or ''}\n"
                log.write(ws_settings.scrub_secrets(err_text, secret_values))
                exit_code = exc.code
            except OSError:
                log.write(ws_settings.scrub_secrets(traceback.format_exc(), secret_values))
                exit_code = INTERNAL_EXIT
            log.write(f"\nexit={exit_code}\n")
    except OSError:
        exit_code = INTERNAL_EXIT
    finally:
        # 先停心跳线程但保留文件：避免 mark_finished 前删文件造成长任务被 reap 误判失联，
        # 也防止 unlink 后心跳线程补写残留文件。
        heartbeat.stop(unlink=False)
        finished = False
        try:
            jobs.mark_finished(root, job_id, exit_code)
            finished = True
        except FtwError:
            pass  # 已被 reap/cancel 收尾，不再重复迁移状态或覆盖已取消摘要
        finally:
            heartbeat.unlink()
            service.pid_path(root, job_id).unlink(missing_ok=True)
            if finished:
                _write_run_artifacts(root, job, exit_code, started)
                if exit_code != 0 and run is not None:
                    runner.write_error_report(
                        project_dir,
                        run.run_dir,
                        _log_tail(log_path, ERROR_REPORT_TAIL_LINES),
                        exit_code,
                    )
                _emit_worker_terminal_signal(root, job, exit_code)
            with contextlib.suppress(Exception):
                service.notify_job_terminal(root, job_id)
    return exit_code


def _emit_worker_terminal_signal(root: Path, job: jobs.Job, exit_code: int) -> None:
    """终态直写信号（叶子 flock 去重）：不依赖 daemon 轮询也能及时收流。"""
    meta = monitor.SignalMeta(project=job.project)
    with contextlib.suppress(Exception):
        if exit_code == 0:
            summary_ref = f"{job.run_dir}/summary.json" if job.run_dir else ""
            monitor.append_terminal_signal_once(
                root,
                job.id,
                monitor.EVENT_JOB_FINISHED,
                {"status": "succeeded", "exit_code": 0, "summary_ref": summary_ref},
                meta,
            )
        else:
            error_ref = f"{job.run_dir}/error.json" if job.run_dir else ""
            monitor.append_terminal_signal_once(
                root,
                job.id,
                monitor.EVENT_JOB_FAILED,
                {"status": "failed", "exit_code": exit_code, "error_ref": error_ref},
                meta,
            )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
