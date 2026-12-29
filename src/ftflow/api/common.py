"""控制面 API 公共基础设施：常量、Problem Details、脱敏、分页、幂等与任务只读视图。"""

from __future__ import annotations

import base64
import binascii
import contextvars
import json
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from ftflow.adapters import llamafactory
from ftflow.agent import planner, tools
from ftflow.core import chat, hardware, jobs, logs, runner, settings, vram
from ftflow.core.errors import (
    ERROR_APPROVAL_DECIDED,
    ERROR_APPROVAL_REQUIRED,
    ERROR_CONVERSATION_NOT_FOUND,
    ERROR_HOST_KEY_MISMATCH,
    ERROR_HOST_KEY_UNCONFIRMED,
    ERROR_INVALID_STATE,
    ERROR_SERVICE_UNAVAILABLE,
    EXIT_APPROVAL,
    EXIT_APPROVAL_DECIDED,
    EXIT_BUDGET,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_CONTAINER,
    EXIT_CONVERSATION_NOT_FOUND,
    EXIT_EXPORT,
    EXIT_FINGERPRINT,
    EXIT_INVALID_STATE,
    EXIT_LEAK,
    EXIT_PARSE,
    EXIT_PREFLIGHT,
    EXIT_QUALITY_GATE,
    EXIT_RECOVERY,
    EXIT_REMOTE_UNREACHABLE,
    EXIT_RUNTIME,
    EXIT_SOURCE,
    EXIT_TEACHER,
    EXIT_VERIFY,
    FtwError,
    IdempotencyConflictError,
)
from ftflow.core.paths import assert_no_symlink_chain
from ftflow.core.spec import load_project
from ftflow.deploy import dispatch, remote
from ftflow.supervisor import service

API_PREFIX = "/api"
MAX_JOBS = 200
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
MAX_LIST_BYTES = 256 * 1024
SORT_FIELDS = ("name", "-name")
RUN_KINDS = ("data.build", "train")
IDEMPOTENCY_MAX_CHARS = 64
CORRELATION_ID_MAX_CHARS = 64
TARGET_ALIAS_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$"
TARGET_ALIAS_RE = re.compile(TARGET_ALIAS_PATTERN)

# 页面上能点的动作与等价 CLI（US-UI-006 命令预览）：
# CLI 形态放在后端是唯一事实源，前端只渲染这里给出的字符串。
RUN_ACTIONS: tuple[tuple[str, str], ...] = (
    ("data.build", "ftflow run {name}"),
    ("train", "ftflow train {name}"),
)

# SSE 日志与事件流轮询/心跳节拍。
LOG_POLL_SECONDS = 0.5
LOG_PING_SECONDS = 15.0

# 会话终态与列表排序白名单（09 §6：终态事件发出即收流）。
CHAT_TERMINAL_STATES = frozenset(state.value for state in chat.STREAM_TERMINAL_STATES)
CONVERSATION_SORT_FIELDS = ("updated_at", "-updated_at")
JOB_TERMINAL_EVENTS = ("job.finished", "job.failed", "job.lost")

# Problem Details 的错误分类：type 用稳定 URN 指明错误类别（RFC 9457 §3.1）。
PROBLEM_MEDIA_TYPE = "application/problem+json"
PROBLEM_TYPES: dict[int, str] = {
    400: "urn:ftflow:error:bad-request",
    401: "urn:ftflow:error:unauthorized",
    404: "urn:ftflow:error:not-found",
    409: "urn:ftflow:error:conflict",
    413: "urn:ftflow:error:payload-too-large",
    422: "urn:ftflow:error:validation",
    500: "urn:ftflow:error:internal",
    502: "urn:ftflow:error:upstream",
    503: ERROR_SERVICE_UNAVAILABLE,
    507: "urn:ftflow:error:insufficient-storage",
}
PROBLEM_TITLES: dict[int, str] = {
    400: "请求不合法",
    401: "未授权",
    404: "资源不存在",
    409: "请求冲突",
    413: "请求体过大",
    422: "参数校验失败",
    500: "服务内部错误",
    502: "上游或远端失败",
    503: "服务暂不可用",
    507: "远端资源不足",
}

# 全局退出码 → (HTTP 状态, 专用 Problem type URN) 唯一事实源（ADR-0021 §1）。
# 覆盖 core/errors.py 中全部 20 个非零退出码；type_uri 为 None 时按状态码查 PROBLEM_TYPES。
EXIT_CODE_PROBLEM_MAP: dict[int, tuple[int, str | None]] = {
    EXIT_CONFIG: (422, None),
    EXIT_PARSE: (422, None),
    EXIT_SOURCE: (502, None),
    EXIT_QUALITY_GATE: (422, None),
    EXIT_APPROVAL: (409, ERROR_APPROVAL_REQUIRED),
    EXIT_RECOVERY: (409, None),
    EXIT_EXPORT: (409, None),
    EXIT_RUNTIME: (500, None),
    EXIT_PREFLIGHT: (422, None),
    EXIT_LEAK: (409, None),
    EXIT_VERIFY: (422, None),
    EXIT_REMOTE_UNREACHABLE: (502, None),
    EXIT_BUDGET: (422, None),
    EXIT_TEACHER: (502, None),
    EXIT_CONTAINER: (503, ERROR_SERVICE_UNAVAILABLE),
    EXIT_CONCURRENT: (409, None),
    EXIT_FINGERPRINT: (502, None),
    EXIT_CONVERSATION_NOT_FOUND: (404, ERROR_CONVERSATION_NOT_FOUND),
    EXIT_INVALID_STATE: (409, ERROR_INVALID_STATE),
    EXIT_APPROVAL_DECIDED: (409, ERROR_APPROVAL_DECIDED),
}

# 向后兼容视图：以 EXIT_CODE_PROBLEM_MAP 为唯一事实源，不再另写两套映射表。
SESSION_PROBLEM_TYPES: dict[int, tuple[int, str]] = {
    code: (status, type_uri)
    for code in (
        EXIT_CONVERSATION_NOT_FOUND,
        EXIT_INVALID_STATE,
        EXIT_APPROVAL_DECIDED,
    )
    for status, type_uri in (EXIT_CODE_PROBLEM_MAP[code],)
    if type_uri is not None
}
DATA_PROBLEM_MAP: dict[int, tuple[int, str | None]] = EXIT_CODE_PROBLEM_MAP

CORRELATION_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ftflow_correlation_id", default=""
)
logger = logging.getLogger("ftflow.api")


@dataclass(frozen=True)
class AppContext:
    """应用组合根共享状态：传给各子路由模块，避免闭包散落与全局状态污染。"""

    root: Path
    guarded: bool
    executors: planner.Executors
    executors_map: dict[str, Any]
    chat_backend: planner.ChatBackend
    chat_backend_explicit: bool = False


def run_cli(name: str, kind: str) -> str:
    """动作 → 等价 CLI 命令。命令预览与真实 CLI 同源，不在前端另写一套。"""
    for action, template in RUN_ACTIONS:
        if action == kind:
            return template.format(name=name)
    return f"ftflow run {name}"


# ---------------------------------------------------------------- 脱敏与 Problem Details


def _scrub_with_secrets(root: Path, text: str, extra: tuple[str, ...]) -> str:
    for candidate in (str(root.resolve()), str(root)):
        if len(candidate) > 1:
            text = text.replace(candidate, "")
    return settings.scrub_secrets(text, extra)


def _scrub_obj_with_secrets(root: Path, value: Any, extra: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return _scrub_with_secrets(root, value, extra)
    if isinstance(value, dict):
        return {key: _scrub_obj_with_secrets(root, item, extra) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_obj_with_secrets(root, item, extra) for item in value]
    return value


def scrub(root: Path, text: str) -> str:
    """把工作区绝对路径与已知机密从文本里抹掉：响应里不带本机目录结构与密钥。"""
    return _scrub_with_secrets(root, text, settings.secret_values_for_scrub(root))


def scrub_obj(root: Path, value: Any) -> Any:
    """递归脱敏：字符串里的工作区绝对路径压成相对路径并擦除已知机密。"""
    return _scrub_obj_with_secrets(root, value, settings.secret_values_for_scrub(root))


def relative_loc(root: Path, loc: str) -> str:
    """工作区内的绝对路径压成相对路径；JSON Pointer 这类定位串原样保留。"""
    try:
        return str(Path(loc).relative_to(root.resolve()))
    except ValueError:
        return scrub(root, loc)


def problem_body(
    status: int,
    detail: str,
    instance: str,
    *,
    title: str | None = None,
    type_uri: str | None = None,
    code: int | None = None,
) -> dict[str, Any]:
    """RFC 9457 Problem Details 响应体：前端只认这一种错误形状；FtwError 附带 code。"""
    body: dict[str, Any] = {
        "type": type_uri or PROBLEM_TYPES.get(status, "urn:ftflow:error:unknown"),
        "title": title or PROBLEM_TITLES.get(status, "请求失败"),
        "status": status,
        "detail": detail,
        "instance": instance,
    }
    if code is not None:
        body["code"] = code
    return body


def problem_response(
    request: Request,
    status: int,
    detail: str,
    *,
    title: str | None = None,
    type_uri: str | None = None,
    code: int | None = None,
    hint: str | None = None,
) -> JSONResponse:
    body = problem_body(
        status, detail, request.url.path, title=title, type_uri=type_uri, code=code
    )
    if hint:
        body["hint"] = hint
    return JSONResponse(status_code=status, content=body, media_type=PROBLEM_MEDIA_TYPE)


def conflict_problem(root: Path, request: Request, exc: IdempotencyConflictError) -> JSONResponse:
    """幂等冲突（同键异体）统一翻 HTTP 409 并透出原始退出码。"""
    body = problem_body(409, scrub(root, exc.message), request.url.path, code=exc.code)
    if exc.hint:
        body["hint"] = scrub(root, exc.hint)
    return JSONResponse(status_code=409, content=body, media_type=PROBLEM_MEDIA_TYPE)


def ftw_problem_response(root: Path, request: Request, exc: FtwError) -> JSONResponse:
    """统一 FtwError → Problem Details 映射（ADR-0021 §1 唯一出口）。"""
    if isinstance(exc, IdempotencyConflictError):
        return conflict_problem(root, request, exc)
    message = scrub(root, exc.message)
    status, type_uri = EXIT_CODE_PROBLEM_MAP.get(exc.code, (500, None))
    if exc.code == EXIT_FINGERPRINT:
        hk_type = host_key_type(message)
        if hk_type is not None:
            type_uri = hk_type
    body = problem_body(
        status, message, request.url.path, type_uri=type_uri, code=exc.code
    )
    if exc.hint:
        body["hint"] = scrub(root, exc.hint)
    errors = getattr(exc, "errors", None)
    if errors:
        body["errors"] = scrub_obj(root, errors)
    checks = getattr(exc, "checks", None)
    if checks is not None:
        body["checks"] = scrub_obj(root, checks)
    approval_id = getattr(exc, "approval_id", None)
    if approval_id:
        body["approval_id"] = approval_id
    return JSONResponse(status_code=status, content=body, media_type=PROBLEM_MEDIA_TYPE)


def data_problem(root: Path, request: Request, exc: FtwError) -> JSONResponse:
    """数据/代码/执行域 FtwError → Problem Details：统一收敛至 ftw_problem_response。"""
    return ftw_problem_response(root, request, exc)


def host_key_type(message: str) -> str | None:
    """三族指纹错误 → Problem type URN；其余失败返回 None（保持 upstream）。"""
    if message.startswith(remote.HOST_KEY_CONFIRM_PREFIX):
        return ERROR_HOST_KEY_UNCONFIRMED
    if message.startswith(remote.HOST_KEY_MISMATCH_PREFIX):
        return ERROR_HOST_KEY_MISMATCH
    if message.startswith(remote.HOST_KEY_VERIFY_FAIL_PREFIX):
        return ERROR_HOST_KEY_MISMATCH
    return None


def target_failure(root: Path, request: Request, exc: FtwError) -> JSONResponse:
    """SSH/远端失败映射：RemoteNotFound→404、远端磁盘/环境预检(10)→507、其余走统一表。"""
    if isinstance(exc, IdempotencyConflictError):
        return conflict_problem(root, request, exc)
    code = getattr(exc, "code", EXIT_CONFIG)
    if isinstance(exc, remote.RemoteNotFound):
        message = scrub(root, str(exc))
        body = problem_body(404, message, request.url.path, code=code)
        if exc.hint:
            body["hint"] = scrub(root, exc.hint)
        return JSONResponse(status_code=404, content=body, media_type=PROBLEM_MEDIA_TYPE)
    if code == getattr(remote, "EXIT_ENV_PRECHECK", EXIT_PREFLIGHT):
        message = scrub(root, str(exc))
        body = problem_body(
            507, message, request.url.path, type_uri=host_key_type(message), code=code
        )
        if exc.hint:
            body["hint"] = scrub(root, exc.hint)
        return JSONResponse(status_code=507, content=body, media_type=PROBLEM_MEDIA_TYPE)
    return ftw_problem_response(root, request, exc)


# ---------------------------------------------------------------- 路径与工程摘要


def project_dir(root: Path, name: str) -> Path:
    """解析工程目录并校验边界：拒绝路径穿越（404）、软链逃逸（404/422）与不存在工程（404）。"""
    if not name or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise HTTPException(status_code=404, detail=f"工程不存在：{name}")
    projects_root = root / "projects"
    assert_no_symlink_chain(projects_root, root)
    base = projects_root.resolve()
    candidate = projects_root / name
    target = (base / name).resolve()
    if not target.is_relative_to(base) or target == base:
        raise HTTPException(status_code=404, detail=f"工程不存在：{name}")
    assert_no_symlink_chain(candidate, projects_root)
    assert_no_symlink_chain(target / "project.yaml", target)
    if not (target / "project.yaml").is_file():
        raise HTTPException(status_code=404, detail=f"工程不存在：{name}")
    return target


def project_names(root: Path) -> list[str]:
    base = root / "projects"
    if not base.is_dir():
        return []
    return sorted(
        path.parent.name
        for path in base.glob("*/project.yaml")
        if not path.parent.name.startswith(".")
    )


def raw_metadata(path: Path) -> tuple[str | None, str | None, str | None]:
    """从原始 YAML 取 version/goal/display_name：校验没过时元数据往往还在，丢掉可惜。"""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None, None, None
    if not isinstance(raw, dict):
        return None, None, None
    metadata = raw.get("metadata")
    if not isinstance(metadata, dict):
        return None, None, None
    version = metadata.get("version")
    goal = metadata.get("goal")
    display_name = metadata.get("display_name")
    return (
        version if isinstance(version, str) else None,
        goal if isinstance(goal, str) else None,
        display_name if isinstance(display_name, str) else None,
    )


def project_summary(root: Path, name: str) -> dict[str, Any]:
    """列表用的摘要：不带完整 Spec，响应大小才不会随工程数线性膨胀。"""
    path = root / "projects" / name / "project.yaml"
    _, errors = load_project(path)
    version, goal, display_name = raw_metadata(path)
    return {
        "name": name,
        "display_name": display_name,
        "valid": not errors,
        "version": version,
        "goal": goal,
        "error_count": len(errors),
    }


def spec_payload(root: Path, name: str) -> dict[str, Any]:
    """详情：完整 Spec + 校验错误（loc 相对工作区根，不泄露本机路径）。"""
    path = project_dir(root, name)
    project, errors = load_project(path / "project.yaml")
    return {
        "name": name,
        "valid": not errors,
        "errors": [
            {"loc": relative_loc(root, error.loc), "message": scrub(root, error.message)}
            for error in errors
        ],
        "spec": project.model_dump(mode="json") if not errors else None,
        "actions": [{"id": action, "cli": run_cli(name, action)} for action, _ in RUN_ACTIONS],
    }


def valid_project(root: Path, name: str) -> tuple[Path, Any]:
    """工程目录 + 校验通过的 Spec（代码域前置）：Spec 不过 fail-closed 退 422。"""
    proj_dir = project_dir(root, name)
    project, errors = load_project(proj_dir / "project.yaml")
    if errors:
        detail = "；".join(f"{error.loc}: {error.message}" for error in errors[:3])
        raise HTTPException(
            status_code=422, detail=f"工程 Spec 校验不过：{scrub(root, detail)}"
        )
    return proj_dir, project


# ---------------------------------------------------------------- 分页与幂等


def encode_cursor(name: str) -> str:
    """游标是最后一个条目的名字（base64 变体，调用方不应解析它）。"""
    return base64.urlsafe_b64encode(name.encode("utf-8")).decode("ascii").rstrip("=")


def decode_cursor(cursor: str) -> str:
    padded = cursor + "=" * (-len(cursor) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="cursor 不合法") from exc


def cap_bytes(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按累计字节数裁剪，保证单次响应不超上限（AGENTS §3.4 #4）。"""
    kept: list[dict[str, Any]] = []
    total = 0
    for item in items:
        size = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
        if kept and total + size > MAX_LIST_BYTES:
            break
        kept.append(item)
        total += size
    return kept


def idempotency_key(request: Request) -> str:
    """写操作必须带键：缺键直接 400，不让客户端用「重试即新建」的默认语义。"""
    raw = request.headers.get("idempotency-key", "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="写操作必须带 Idempotency-Key 头")
    if len(raw) > IDEMPOTENCY_MAX_CHARS:
        raise HTTPException(
            status_code=400, detail=f"Idempotency-Key 最长 {IDEMPOTENCY_MAX_CHARS} 字符"
        )
    return raw


class FtwHTTPException(HTTPException):
    """兼容 HTTPException 断言的同时保留 FtwError 的退出码与提示（ADR-0021）。"""

    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        code: int | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=detail)
        self.code = code
        self.hint = hint


def idempotent_lookup(
    root: Path, scope: str, key: str, *, fingerprint: str
) -> tuple[bool, str | None]:
    """同键不同体：领域层抛 IdempotencyConflictError，HTTP 边界翻 409 并保留 code/hint。"""
    try:
        return jobs.idempotency_lookup(root, scope, key, fingerprint=fingerprint)
    except IdempotencyConflictError as exc:
        raise FtwHTTPException(
            409,
            scrub(root, exc.message),
            code=exc.code,
            hint=scrub(root, exc.hint) if exc.hint else None,
        ) from exc


# ---------------------------------------------------------------- 任务只读与 SSE 辅助


def sse_frame(payload: dict[str, Any]) -> str:
    """一条 SSE 帧：data 行 + 空行分隔。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def spec_epochs(proj_dir: Path) -> int:
    """单次解析 project.yaml 拿训练总轮数；读不到按 1 轮算。"""
    project, errors = load_project(proj_dir / "project.yaml")
    if errors:
        return 1
    try:
        return max(1, int(project.training.hyperparameters.get("epochs", 1)))
    except (TypeError, ValueError):
        return 1


def metric_source(project: str, data: Mapping[str, Any]) -> runner.MetricSource:
    """从任务字典建一份指标来源：日志、状态与 run 目录。"""
    return runner.MetricSource(
        log_path=str(data.get("log_path") or ""),
        status=str(data.get("status") or ""),
        started_at=str(data["started_at"]) if data.get("started_at") is not None else None,
        project=project,
        run_dir=str(data.get("run_dir") or ""),
    )


def resolve_job_target_alias(proj_dir: Path, job: jobs.Job) -> str | None:
    """解析任务真实目标别名；远端解析失败返回 None（绝不回退到 local）。"""
    if service.is_remote_job(job):
        try:
            return dispatch.alias_of(proj_dir, job)
        except (FtwError, OSError):
            return None
    return "local"


def job_vram_total_mib(proj_dir: Path, job: jobs.Job) -> float | None:
    """按任务目标别名读取缓存 CUDA 显存总量（MiB）；无缓存或失败返回 None。"""
    alias = resolve_job_target_alias(proj_dir, job)
    if alias is None:
        return None
    try:
        profile = hardware.load_cached(alias)
    except (FtwError, OSError):
        return None
    if (
        profile is not None
        and profile.accelerator == "cuda"
        and profile.vram_total_mib is not None
        and profile.vram_total_mib > 0
    ):
        return float(profile.vram_total_mib)
    return None


def _sanitize_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: (None if isinstance(value, float) and not math.isfinite(value) else value)
        for key, value in metrics.items()
    }


def _update_eta(
    metrics: dict[str, Any], job: jobs.Job, total_epochs: int, is_terminal: bool
) -> None:
    epoch = metrics.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, (int, float)) or not math.isfinite(epoch):
        return
    if is_terminal:
        metrics.setdefault("elapsed_s", round(runner.elapsed_seconds(job.started_at), 1))
        metrics["eta_s"] = 0.0
        return
    elapsed = runner.elapsed_seconds(job.started_at)
    done = float(metrics.get("epoch_index") or 0) + float(epoch)
    progress = min(1.0, done / max(1, total_epochs))
    eta = elapsed * (1 - progress) / progress if progress > 0 else None
    metrics["elapsed_s"] = round(elapsed, 1)
    metrics["eta_s"] = round(eta, 1) if eta is not None else None


def _safe_under(root: Path, base: Path, rel: str | None) -> Path | None:
    if not rel or Path(rel).is_absolute():
        return None
    try:
        assert_no_symlink_chain(base, root)
        return assert_no_symlink_chain(base / rel, base)
    except FtwError:
        return None


def _safe_entry(directory: Path, name: str) -> Path | None:
    try:
        return assert_no_symlink_chain(directory / name, directory)
    except FtwError:
        return None


def job_metrics_fast(
    root: Path, project: str, job: jobs.Job, *, total_epochs: int
) -> dict[str, Any]:
    """按预解析 total_epochs 与 64 KiB 尾窗组装任务指标，清洗 NaN/Inf、脱敏错误并防软链逃逸。"""
    proj_dir = root / "projects" / project
    safe_epochs = max(1, total_epochs)
    metrics: dict[str, Any] = {"phase": job.status, "total_epochs": safe_epochs}
    vram_total = job_vram_total_mib(proj_dir, job)
    if vram_total is not None:
        metrics["vram_total_mib"] = vram_total
    run_dir = _safe_under(root, proj_dir, job.run_dir)
    is_terminal = job.status in jobs.TERMINAL_STATUSES
    summary_path = _safe_entry(run_dir, "summary.json") if (is_terminal and run_dir) else None
    summary = tools.read_json_file(summary_path) if summary_path is not None else None
    if summary and isinstance(summary.get("duration_s"), (int, float)):
        dur = float(summary["duration_s"])
        if not isinstance(summary["duration_s"], bool) and math.isfinite(dur):
            metrics["elapsed_s"] = round(dur, 1)
    vram_path = _safe_entry(run_dir, vram.FILE_NAME) if run_dir is not None else None
    if vram_path is not None and (peak := vram.read_peak(vram_path)) is not None:
        metrics["vram_mib"] = peak
    if is_terminal and not job.kind.startswith("train"):
        return _sanitize_metrics(metrics)
    truncated = False
    log_path = _safe_under(root, root, job.log_path)
    if log_path is not None and log_path.is_file():
        tail_text, truncated = logs.read_tail_text(log_path)
        if tail_text:
            parsed = llamafactory.parse_metrics_text(tail_text)
            if truncated:
                parsed.pop("steps", None)
                parsed.pop("epoch_index", None)
            metrics.update(parsed)
    if truncated:
        metrics["metrics_truncated"] = True
    if isinstance(metrics.get("error"), str):
        metrics["error"] = scrub(root, metrics["error"])
    metrics = _sanitize_metrics(metrics)
    if not truncated or is_terminal:
        _update_eta(metrics, job, safe_epochs, is_terminal)
    else:
        metrics["elapsed_s"] = round(runner.elapsed_seconds(job.started_at), 1)
        metrics["eta_s"] = None
    return _sanitize_metrics(metrics)


def job_row_dict(
    root: Path, project: str, job: jobs.Job, *, total_epochs: int
) -> dict[str, Any]:
    data: dict[str, Any] = dict(job.to_dict())
    data["metrics"] = job_metrics_fast(root, project, job, total_epochs=total_epochs)
    return data


def read_jobs(root: Path, project: str, limit: int) -> list[dict[str, Any]]:
    """按工程查任务：走 core.jobs 公开只读接口，单次请求仅解析一次 project.yaml。"""
    rows = jobs.list_project_jobs(root, project, limit=limit)
    if not rows:
        return []
    total_epochs = spec_epochs(root / "projects" / project)
    return [job_row_dict(root, project, job, total_epochs=total_epochs) for job in rows]


def read_job(root: Path, project: str, job_id: str) -> dict[str, Any] | None:
    """按工程查单条任务：走 core.jobs 公开只读接口。"""
    job = jobs.get_project_job(root, project, job_id)
    if job is None:
        return None
    total_epochs = spec_epochs(root / "projects" / project)
    return job_row_dict(root, project, job, total_epochs=total_epochs)


def job_payload(root: Path, name: str, job_id: str) -> dict[str, Any]:
    """按工程取一条任务；不存在时 404，避免跨工程读别人的 job。"""
    row = read_job(root, name, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"job 不存在：{job_id}")
    return row


def terminal_refs_for_planner(_root: Path, job: jobs.Job) -> list[str]:
    """组合根传给 planner.backfill_job_terminal 的终态证据路径回调。"""
    return service.terminal_refs(job, job.status)
