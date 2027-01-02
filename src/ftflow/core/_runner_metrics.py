"""runner 的指标解析、进度/ETA/序列计算、机密脱敏、运行凭证报告与流式日志采集。

单向依赖 `_runner_runtime`，不依赖 `runner`。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import subprocess
import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ftflow.core import jobs, models, platform_ops, vram
from ftflow.core import settings as ws_settings
from ftflow.core._runner_runtime import (
    GIT_TIMEOUT,
    INTERNAL_EXIT,
    RunContext,
    _container,
    _engine,
    _engine_for_project,
    _latest_checkpoint,
    _optional_workspace_root,
    _read_recipe,
    relative_path,
    timestamp,
)
from ftflow.core.errors import FtwError
from ftflow.core.paths import assert_no_symlink_chain
from ftflow.core.spec import load_project

# 前台流式执行时内存仅保留日志尾部用于失败诊断，防止大日志撑爆内存。
STREAM_TAIL_MAX_CHARS = 65536
# 折线的点数上限：前端画的是趋势，太密的点只是拖慢响应。
SERIES_MAX_POINTS = 200
# 只用于兼容还没传结构化 port 的老调用方（CLI 的 --detach 分支）。
PORT_COMMAND_RE = re.compile(r"--port\s+(\d+)")
# error.json 只留日志尾部堆栈，避免把整份训练日志塞进诊断文件（AGENTS §2.5 #4）。
ERROR_LOG_TAIL_CHARS = 4000


@dataclass(frozen=True)
class MetricSource:
    """算一个任务的进度要的几样东西（入参超过 5 个就用对象，AGENTS §4 #2）。"""

    log_path: str
    status: str
    started_at: str | None
    project: str
    run_dir: str = ""

    @classmethod
    def of(cls, job: jobs.Job) -> MetricSource:
        """从任务记录建一份。"""
        return cls(job.log_path, job.status, job.started_at, job.project, job.run_dir or "")


@dataclass(frozen=True)
class StreamOptions:
    """流式执行子进程选项：继承锁 fd、追加写、头信息、合并 env 与待脱敏机密值。"""

    fds: tuple[int, ...] = ()
    append: bool = False
    header: str = ""
    env: Mapping[str, str] | None = None
    secrets: tuple[str, ...] = ()


def _git_output(project_dir: Path, args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _git_state(project_dir: Path) -> dict[str, Any]:
    """工程的 git HEAD 与是否干净；不是 git 仓库就如实记 None。"""
    head = _git_output(project_dir, ["rev-parse", "HEAD"])
    status = _git_output(project_dir, ["status", "--porcelain"])
    return {"head": head, "dirty": None if status is None else bool(status.strip())}


def _engine_info(kind: str, project_dir: Path | None = None) -> dict[str, Any]:
    """引擎名与版本：训练用引擎适配器，其余是工程内的生成脚本。"""
    if kind.startswith("train."):
        adapter = _engine_for_project(project_dir) if project_dir is not None else _engine()
        return {"name": adapter.KIND, "version": adapter.version()}
    return {"name": "python", "version": platform.python_version()}


def _spec_hyperparameters(project_dir: Path) -> dict[str, Any]:
    """Spec 里的超参快照（续训时用它比对配置有没有被改过）。"""
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return {}
    return dict(project.training.hyperparameters)


def _dataset_reference(project_dir: Path) -> dict[str, Any]:
    """数据版本引用：源文件的路径/大小/时间戳，加上数据构建报告里的分片哈希。

    数据构建之前还没有报告，所以源文件信息是主要的版本凭据。
    """
    sources: dict[str, Any] = {}
    project, errors = load_project(project_dir / "project.yaml")
    if not errors:
        for source in project.data.sources:
            entry: dict[str, Any] = {"path": source.path}
            path = project_dir / source.path
            if path.is_file():
                stat = path.stat()
                entry["size"] = stat.st_size
                entry["mtime"] = datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(
                    timespec="seconds"
                )
            sources[source.id] = entry
    reference: dict[str, Any] = {"sources": sources}
    report = project_dir / "reports" / "data_quality.json"
    if report.is_file():
        try:
            payload = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        hashes = payload.get("hashes") if isinstance(payload, dict) else None
        version = payload.get("version") if isinstance(payload, dict) else None
        reference["report"] = "reports/data_quality.json"
        reference["hashes"] = hashes if isinstance(hashes, dict) else {}
        # 数据版本：这次实验指回确切的那一版数据（AGENTS §2.5 #3）。
        reference["version"] = version
    return reference


def _is_local_model_path(project_dir: Path, path: str) -> bool:
    """判定配方模型路径在本机是否存在；容器 /cache/... 按工作区缓存校验并防穿越。"""
    if not path:
        return False
    cache_prefix = f"{_container().CACHE_DIR}/"
    if path.startswith(cache_prefix):
        cache_dir = models.platform_cache(project_dir)
        if cache_dir is None:
            return False
        rel = path[len(cache_prefix) :]
        if not rel or Path(rel).is_absolute():
            return False
        cache_root = cache_dir.resolve()
        candidate = (cache_root / rel).resolve()
        return candidate.is_relative_to(cache_root) and candidate.is_dir()
    return Path(path).is_dir()


def _model_reference(project_dir: Path, recipe: dict[str, Any] | None) -> dict[str, Any]:
    """这次训练用的模型：Spec 写的 id 与来源，加上配方副本里实际用的路径。

    path 是引擎真拿到的那个（解析到快照就是快照路径，没解析到还是 id）；
    local 说明这份权重是不是已经在本机。
    """
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return {}
    path = str((recipe or {}).get("model_name_or_path") or "")
    return {
        "id": project.model.id,
        "source": project.model.source,
        "path": path,
        "local": _is_local_model_path(project_dir, path),
    }


def command_credentials(
    project_dir: Path, argv: list[str], kind: str, *, recipe: Path | None = None
) -> dict[str, Any]:
    """命令凭证：完整命令 + 引擎版本 + git hash + 超参快照 + 数据版本（AGENTS §2.5 #3）。

    有了它，事后能逐字复现这次运行。
    """
    recipe_data = _read_recipe(recipe) if recipe else {}
    return {
        "kind": kind,
        "argv": list(argv),
        "command": " ".join(argv),
        "engine": _engine_info(kind, project_dir=project_dir),
        "git": _git_state(project_dir),
        "hyperparameters": _spec_hyperparameters(project_dir),
        "recipe": recipe_data,
        "model": _model_reference(project_dir, recipe_data) if kind.startswith("train.") else {},
        "dataset": _dataset_reference(project_dir),
        "created_at": timestamp(),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_run_state(run_dir: Path, job_id: str, status: str, phase: str) -> None:
    _write_json(
        run_dir / "status.json",
        {"job_id": job_id, "status": status, "phase": phase, "updated_at": timestamp()},
    )


def _secret_values_for_project(project_dir: Path) -> tuple[str, ...]:
    ws_root = _optional_workspace_root(project_dir)
    return ws_settings.secret_values_for_scrub(ws_root) if ws_root is not None else ()


def _scrub_obj(value: Any, secret_values: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return ws_settings.scrub_secrets(value, secret_values)
    if isinstance(value, list):
        return [_scrub_obj(item, secret_values) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_obj(item, secret_values) for item in value)
    if isinstance(value, dict):
        return {key: _scrub_obj(item, secret_values) for key, item in value.items()}
    return value


def write_credentials(
    project_dir: Path,
    run: RunContext,
    job_id: str,
    log_relative: str,
    attempt: int,
    *,
    secret_values: tuple[str, ...] | None = None,
) -> None:
    """写命令凭证：cmd.json 是最新一次，cmd-attempt-N.json 是不可变快照。"""
    secrets = _secret_values_for_project(project_dir) if secret_values is None else secret_values
    payload = command_credentials(project_dir, run.argv, run.kind, recipe=run.recipe)
    payload["job_id"] = job_id
    payload["log_path"] = log_relative
    payload["run_dir"] = run.exp_id
    payload["adapter_dir"] = run.adapter_dir
    clean_payload: dict[str, Any] = _scrub_obj(payload, secrets)
    _write_json(run.run_dir / "cmd.json", clean_payload)
    _write_json(run.run_dir / f"cmd-attempt-{attempt}.json", clean_payload)


def write_summary(
    run: RunContext,
    job_id: str,
    log_relative: str,
    exit_code: int,
    duration_s: float,
) -> None:
    """运行摘要：状态、退出码、耗时与产物路径（AGENTS §6.7 #5 的五件套之一）。"""
    _write_json(
        run.run_dir / "summary.json",
        {
            "job_id": job_id,
            "kind": run.kind,
            "status": "succeeded" if exit_code == 0 else "failed",
            "exit_code": exit_code,
            "duration_s": round(duration_s, 3),
            "log_path": log_relative,
            "run_dir": run.exp_id,
            "adapter_dir": run.adapter_dir,
            "finished_at": timestamp(),
        },
    )


def _oom_suggestions(project_dir: Path) -> list[str]:
    """OOM 之后怎么调：按 Spec 的超参给具体数值（PRD US-RUN-004）。"""
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return []
    hyper = project.training.hyperparameters
    options = project.training.backend_options
    batch = _int_or(hyper.get("batch_size"), 1)
    cutoff = _int_or(options.get("cutoff_len"), 1024)
    suggestions = []
    if batch > 1:
        suggestions.append(f"batch_size {batch} → {batch // 2}")
    else:
        suggestions.append("batch_size 已是 1，改 cutoff_len 或换更小的基座")
    suggestions.append(f"cutoff_len {cutoff} → {max(256, cutoff // 2)}")
    return suggestions


def _int_or(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _error_input_summary(run_dir: Path) -> dict[str, Any]:
    """失败输入摘要：从命令凭证 cmd.json 取 argv/配方哈希/数据版本（§2.5 #4）。

    凭证由 write_credentials 落盘，这里只引用不重算：诊断时现场可能已被改动。
    """
    try:
        payload = json.loads((run_dir / "cmd.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    recipe_value = payload.get("recipe")
    recipe: dict[str, Any] = recipe_value if isinstance(recipe_value, dict) else {}
    dataset_value = payload.get("dataset")
    dataset: dict[str, Any] = dataset_value if isinstance(dataset_value, dict) else {}
    argv_value = payload.get("argv")
    argv: list[Any] = list(argv_value) if isinstance(argv_value, list) else []
    recipe_hash = (
        hashlib.sha256(
            json.dumps(recipe, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if recipe
        else None
    )
    return {
        "available": bool(payload),
        "kind": payload.get("kind"),
        "argv": argv,
        "command": payload.get("command"),
        "engine": payload.get("engine"),
        "git": payload.get("git"),
        "hyperparameters": payload.get("hyperparameters"),
        "model": payload.get("model"),
        "recipe_sha256": recipe_hash,
        "dataset_version": dataset.get("version"),
    }


def _error_log_tail(output: str, limit: int = ERROR_LOG_TAIL_CHARS) -> str:
    """截断后的日志尾部：堆栈通常在末尾，只留最后一段进 error.json。"""
    text = output.strip()
    if len(text) <= limit:
        return text
    return f"…（前 {len(text) - limit} 字符已截断）\n" + text[-limit:]


def write_error_report(
    project_dir: Path,
    run_dir: Path,
    output: str,
    exit_code: int,
    *,
    secret_values: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """失败诊断：写 run 目录的 error.json（code、输入摘要、日志尾部堆栈、
    峰值显存、调参建议、最近 checkpoint）。

    PRD US-RUN-004：OOM 失败要说得清为什么、峰值多少、怎么调；最近 checkpoint
    要留着，好从断点接着跑。input_summary/log_tail 是只增字段，旧报告仍可读。
    非工作区目录（单测/离线场景）安全回退仅正则脱敏。
    """
    secrets = _secret_values_for_project(project_dir) if secret_values is None else secret_values
    clean_output = ws_settings.scrub_secrets(output, secrets)
    reason = _engine_for_project(project_dir).diagnose(clean_output)
    peak = vram.read_peak(run_dir / vram.FILE_NAME)
    checkpoint = _latest_checkpoint(project_dir, run_dir)
    raw_suggestions = _oom_suggestions(project_dir) if reason["code"] == "OOM" else []
    payload: dict[str, Any] = _scrub_obj(
        {
            "code": reason["code"],
            "message": str(reason["message"]),
            "exit_code": exit_code,
            "peak_vram_mib": peak,
            "suggestions": [str(s) for s in raw_suggestions],
            "latest_checkpoint": relative_path(checkpoint, project_dir) if checkpoint else None,
            "input_summary": _error_input_summary(run_dir),
            "log_tail": _error_log_tail(clean_output),
            "created_at": timestamp(),
        },
        secrets,
    )
    _write_json(run_dir / "error.json", payload)
    return payload


def error_summary(project_dir: Path, job: jobs.Job) -> str | None:
    """失败任务的一句话诊断；没有 error.json 就返回 None。"""
    if not job.run_dir:
        return None
    path = project_dir / job.run_dir / "error.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    parts = [f"诊断：{payload.get('code') or 'UNKNOWN'}"]
    peak = payload.get("peak_vram_mib")
    if isinstance(peak, int):
        parts.append(f"峰值显存 {peak} MiB")
    suggestions = payload.get("suggestions") or []
    if suggestions:
        parts.append("建议 " + "、".join(str(item) for item in suggestions))
    checkpoint = payload.get("latest_checkpoint")
    if checkpoint:
        parts.append(f"最近 checkpoint {checkpoint}")
    return "；".join(parts)


def elapsed_seconds(started_at: str | None) -> float:
    """这个任务已跑多少秒；没开始或时间戳坏了按 0 算。"""
    if not started_at:
        return 0.0
    try:
        started = datetime.fromisoformat(started_at)
    except ValueError:
        return 0.0
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return max(0.0, (datetime.now(UTC) - started).total_seconds())


def _spec_epochs(project_dir: Path) -> int:
    """Spec 里的训练轮数：ETA 要它算总进度；读不到按 1 轮算。"""
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return 1
    try:
        return max(1, int(project.training.hyperparameters.get("epochs", 1)))
    except (TypeError, ValueError):
        return 1


def job_metrics(root: Path, source: MetricSource) -> dict[str, Any]:
    """一个任务的进度：阶段、步数、loss、lr、显存与 ETA（PRD US-RUN-002）。

    引擎日志给指标，任务状态给阶段，采样文件给显存；都没有就只给阶段，不猜。
    """
    metrics: dict[str, Any] = {"phase": source.status}
    path = root / source.log_path if source.log_path else None
    if path is not None and path.is_file():
        adapter = (
            _engine_for_project(root / "projects" / source.project)
            if source.project
            else _engine()
        )
        metrics.update(adapter.parse_metrics(path))
    peak = vram.read_peak(root / "projects" / source.project / source.run_dir / vram.FILE_NAME)
    if peak is not None:
        metrics["vram_mib"] = peak
    epoch = metrics.get("epoch")
    if not isinstance(epoch, (int, float)):
        return metrics
    elapsed = elapsed_seconds(source.started_at)
    total = _spec_epochs(root / "projects" / source.project)
    done = float(metrics.get("epoch_index") or 0) + float(epoch)
    progress = min(1.0, done / total)
    eta = elapsed * (1 - progress) / progress if progress > 0 else None
    metrics["elapsed_s"] = round(elapsed, 1)
    metrics["eta_s"] = round(eta, 1) if eta is not None else None
    return metrics


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _sample_points(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [point for _, point in _sample_indices(items, SERIES_MAX_POINTS)]


def _extract_metric_series(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """从 parse_metric_rows 抽出有限数值曲线；eval_loss 的 x 对齐已见训练步数。"""
    loss_pts: list[dict[str, Any]] = []
    eval_pts: list[dict[str, Any]] = []
    lr_pts: list[dict[str, Any]] = []
    grad_pts: list[dict[str, Any]] = []
    epoch_pts: list[dict[str, Any]] = []
    train_step = 0
    eval_index = 0
    for row in rows:
        if "loss" in row:
            train_step += 1
            if (loss_val := _finite_float(row.get("loss"))) is not None:
                loss_pts.append({"x": train_step, "y": loss_val})
            if (lr_val := _finite_float(row.get("learning_rate"))) is not None:
                lr_pts.append({"x": train_step, "y": lr_val})
            if (grad_val := _finite_float(row.get("grad_norm"))) is not None:
                grad_pts.append({"x": train_step, "y": grad_val})
            if (epoch_val := _finite_float(row.get("epoch"))) is not None:
                epoch_pts.append({"x": train_step, "y": epoch_val})
        if "eval_loss" in row:
            eval_index += 1
            if (eval_val := _finite_float(row.get("eval_loss"))) is not None:
                aligned_x = train_step if train_step > 0 else eval_index
                eval_pts.append(
                    {"x": aligned_x, "y": eval_val, "epoch": _finite_float(row.get("epoch"))}
                )
    return {
        "loss": _sample_points(loss_pts),
        "eval_loss": _sample_points(eval_pts),
        "lr": _sample_points(lr_pts),
        "grad_norm": _sample_points(grad_pts),
        "epoch": _sample_points(epoch_pts),
    }


def job_series(root: Path, source: MetricSource) -> dict[str, Any]:
    """任务的指标序列：loss/eval_loss/lr/grad_norm/epoch 与显存折线（PRD US-UI-004）。

    驱动源为 parse_metric_rows（parse_metric_series 保持纯训练点契约）；
    x 是步数（训练/评估）或秒（显存），非有限值剔除以防 JSON 序列化报错。
    """
    rows: list[dict[str, Any]] = []
    if source.log_path and not Path(source.log_path).is_absolute():
        try:
            safe_log = assert_no_symlink_chain(root / source.log_path, root)
        except FtwError:
            safe_log = None
        if safe_log is not None:
            adapter = (
                _engine_for_project(root / "projects" / source.project)
                if source.project
                else _engine()
            )
            rows = adapter.parse_metric_rows(safe_log)
    extracted = _extract_metric_series(rows)
    return {
        "loss": extracted["loss"],
        "vram": _vram_series(root, source),
        "eval_loss": extracted["eval_loss"],
        "lr": extracted["lr"],
        "grad_norm": extracted["grad_norm"],
        "epoch": extracted["epoch"],
    }


def _safe_vram_run_dir(root: Path, source: MetricSource) -> Path | None:
    if not source.project or not source.run_dir or Path(source.run_dir).is_absolute():
        return None
    projects_root = root / "projects"
    proj_dir = projects_root / source.project
    try:
        resolved_proj = assert_no_symlink_chain(proj_dir, root)
        if not resolved_proj.is_relative_to(projects_root.resolve()):
            return None
        resolved_run = assert_no_symlink_chain(proj_dir / source.run_dir, proj_dir)
        assert_no_symlink_chain(resolved_run / vram.SAMPLES_FILE, resolved_run)
    except FtwError:
        return None
    return resolved_run


def _vram_series(root: Path, source: MetricSource) -> list[dict[str, Any]]:
    """显存折线：采样文件里的每个有限数值点（拒绝对 bool/NaN/Inf 与软链越界）。"""
    run_dir = _safe_vram_run_dir(root, source)
    if run_dir is None:
        return []
    points = vram.read_series(run_dir)
    series: list[dict[str, Any]] = []
    for _, point in _sample_indices(points, SERIES_MAX_POINTS):
        seconds = _finite_float(point.get("t"))
        mib = _finite_float(point.get("mib"))
        if seconds is not None and mib is not None:
            series.append({"x": seconds, "y": mib})
    return series


def _sample_indices(items: list[Any], limit: int) -> list[tuple[int, Any]]:
    """等距抽样并保留原序号；点比上限少就全给。"""
    if not items:
        return []
    if len(items) <= limit:
        return list(enumerate(items))
    stride = len(items) / limit
    picked: list[tuple[int, Any]] = []
    for index in range(limit):
        position = int(index * stride)
        picked.append((position, items[position]))
    return picked


def port_from_argv(argv: list[str]) -> int | None:
    """从结构化 argv 里取服务端口；不再从展示字符串里正则抠（AGENTS §4 #8）。"""
    for index, item in enumerate(argv):
        if item == "--port" and index + 1 < len(argv):
            try:
                return int(argv[index + 1])
            except ValueError:
                return None
    return None


def port_from_command(command: str) -> int | None:
    """从展示用命令里兜底取端口：只给还没传结构化 port 的调用方用。

    正则只是兼容老调用方（CLI 的 --detach 分支只传了命令串）；
    落库与执行都用结构化的 job.port。
    """
    match = PORT_COMMAND_RE.search(command)
    return int(match.group(1)) if match else None


def _append_tail(buffer: deque[str], chars: int, chunk: str) -> int:
    """往内存环形尾部缓冲追加文本，总字符数控制在 STREAM_TAIL_MAX_CHARS 内。"""
    buffer.append(chunk)
    chars += len(chunk)
    while chars > STREAM_TAIL_MAX_CHARS and len(buffer) > 1:
        chars -= len(buffer.popleft())
    return chars


def _kill_process_group(proc: subprocess.Popen[str], *, force: bool = True) -> None:
    """向子进程所在的整个进程组发送终止信号，失败时回退 proc.kill()。"""
    try:
        platform_ops.kill_process_group(proc.pid, force=force)
        return
    except (ProcessLookupError, PermissionError, OSError, ValueError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


def _drain_stream(
    proc: subprocess.Popen[str],
    log_file: Any,
    timeout: int | None,
    secrets: tuple[str, ...],
) -> tuple[str, int]:
    tail_chunks: deque[str] = deque()
    tail_chars = 0
    timed_out = threading.Event()
    timer: threading.Timer | None = None
    if timeout is not None:

        def _kill_expired() -> None:
            timed_out.set()
            _kill_process_group(proc, force=True)

        timer = threading.Timer(timeout, _kill_expired)
        timer.daemon = True
        timer.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = ws_settings.scrub_secrets(line, secrets)
            log_file.write(clean)
            log_file.flush()
            tail_chars = _append_tail(tail_chunks, tail_chars, clean)
        returncode = proc.wait()
    except BaseException:
        _kill_process_group(proc, force=True)
        try:
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass
        raise
    finally:
        if timer is not None:
            timer.cancel()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
    if timed_out.is_set():
        note = f"\n超时 {timeout}s，任务被终止\n"
        log_file.write(note)
        log_file.flush()
        tail_chunks.append(note)
        return "".join(tail_chunks), INTERNAL_EXIT
    return "".join(tail_chunks), returncode


def stream_to_log(
    argv: list[str],
    cwd: Path,
    log_path: Path,
    *,
    timeout: int | None,
    options: StreamOptions | None = None,
) -> tuple[str, int]:
    """Popen 实时把 stdout/stderr 脱敏流式写进 log_path，内存仅留尾部供诊断。"""
    opts = options or StreamOptions()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if opts.append else "w"
    merged_env = os.environ.copy()
    if opts.env:
        merged_env.update(opts.env)
    with log_path.open(mode, encoding="utf-8") as log_file:
        if opts.header:
            log_file.write(ws_settings.scrub_secrets(opts.header, opts.secrets))
            log_file.flush()
        try:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **platform_ops.popen_pass_fds_kwargs(opts.fds),
                env=merged_env,
                **platform_ops.popen_group_kwargs(),
            )
        except OSError as exc:
            message = ws_settings.scrub_secrets(f"启动失败：{exc}\n", opts.secrets)
            log_file.write(message)
            log_file.flush()
            return message, INTERNAL_EXIT
        return _drain_stream(proc, log_file, timeout, opts.secrets)
