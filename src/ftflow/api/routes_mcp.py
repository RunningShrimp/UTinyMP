"""精简 Streamable HTTP `/mcp` 控制面：9 个粗粒度安全工具与严格边界护栏。

核心约束：
- 仅暴露 9 个面向外部 Coding Agent 的粗粒度工具，绝不透出内部 26 工具注册表。
- 默认开启、仅限本机回环（client.host / Host / Origin 三重校验）、256 KiB 流式请求体上限。
- 响应经 scrub_obj 脱敏后确定性压缩至 <= 4096 UTF-8 字节。
- L3 工具受 FTFLOW_MCP_READ_ONLY 闸门与 chat.db 审批门（R1/R4）双约束，绝不绕过执行面。
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from pydantic import Field, TypeAdapter, ValidationError, field_validator

from ftflow import __version__
from ftflow.api.common import AppContext, problem_response, scrub_obj
from ftflow.core import (
    audit,
    chat,
    eval_report,
    generator,
    hardware,
    importer,
    jobs,
    logs,
    model_export,
    paths,
    rft_graders,
    roi,
    runner,
    selector,
    template_guard,
    verify,
    workspace,
)
from ftflow.core.errors import EXIT_APPROVAL, EXIT_APPROVAL_DECIDED, EXIT_CONFIG, FtwError
from ftflow.core.spec import Strict
from ftflow.deploy import remote
from ftflow.supervisor import service

MCP_PATH = "/mcp"
MCP_PROTOCOL_VERSION = "2025-03-26"
MAX_MCP_BODY_BYTES = 256 * 1024
MAX_MCP_RESULT_BYTES = 4096
MAX_JOBS_LIMIT = 20
DEFAULT_JOBS_LIMIT = 10
DEFAULT_TAIL_LINES = 40
MAX_TAIL_LINES = 100
_MIN_COMPACT_BYTES = 2
_MAX_CONTENT_LENGTH_DIGITS = 18
_ELLIPSIS = "…"
_DEFAULT_MAX_DEPTH = 64

ENV_MCP_ENABLED = "FTFLOW_MCP_ENABLED"
ENV_MCP_READ_ONLY = "FTFLOW_MCP_READ_ONLY"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_LOOPBACK_CLIENT_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})
_LOOPBACK_HOST_HEADER = frozenset({"127.0.0.1", "::1", "[::1]", "localhost", "testserver"})
_LOOPBACK_ORIGIN_HOSTS = frozenset({"127.0.0.1", "::1", "[::1]", "localhost"})
_ALLOWED_ORIGIN_SCHEMES = frozenset({"http", "https"})

# JSON-RPC 2.0 标准错误码。
JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

READ_ONLY_L3_TOOLS = frozenset({"ftflow_request_approval", "ftflow_job_stop"})
_READ_ONLY_SUFFIX = "（当前处于 FTFLOW_MCP_READ_ONLY=1 只读模式，已禁用）"
_PRESERVED_COMPACT_KEYS = frozenset(
    {"ok", "code", "status", "error", "truncated", "original_bytes"}
)
_DROP_COMPACT_ORDER = ("original_bytes", "truncated", "error", "code", "status", "ok")


class ToolParamError(FtwError):
    """MCP 工具参数校验错误（统一以 isError=True 结构化回执返回）。"""


@dataclass(frozen=True)
class _CompactPolicy:
    max_str: int
    max_items: int
    max_depth: int


_COMPACT_PASSES = (
    _CompactPolicy(max_str=240, max_items=12, max_depth=8),
    _CompactPolicy(max_str=96, max_items=5, max_depth=3),
    _CompactPolicy(max_str=48, max_items=2, max_depth=2),
)


# ---------------------------------------------------------------- 环境变量与安全护栏


def _mcp_enabled() -> bool:
    return os.environ.get(ENV_MCP_ENABLED, "1").strip().lower() not in _FALSE_VALUES


def _mcp_read_only() -> bool:
    return os.environ.get(ENV_MCP_READ_ONLY, "0").strip().lower() in _TRUE_VALUES


def _parse_host_hostname(raw_host: str) -> str | None:
    """解析 HTTP Host 头并剔除端口，支持 [::1]:8000；拒绝 userinfo/路径/非法字符。"""
    cleaned = raw_host.strip()
    if not cleaned or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return None
    if any(sep in cleaned for sep in ("/", "\\", "@", "?", "#")):
        return None
    try:
        parsed = urlsplit(f"http://{cleaned}")
        _ = parsed.port
    except ValueError:
        return None
    if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
        return None
    return parsed.hostname.lower() if parsed.hostname else None


def _parse_origin_allowed(request: Request) -> bool:
    """Origin 缺失时放行；存在时仅放行单一 http/https 本机回环来源（空/空白/null/多头一律拒绝）。"""
    origins = request.headers.getlist("origin")
    if not origins:
        return True
    if len(origins) > 1:
        return False
    raw = origins[0].strip()
    if not raw:
        return False
    try:
        parsed = urlsplit(raw)
        _ = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() not in _ALLOWED_ORIGIN_SCHEMES:
        return False
    if parsed.username is not None or parsed.password is not None or not parsed.hostname:
        return False
    if parsed.path or parsed.query or parsed.fragment:
        return False
    return parsed.hostname.lower() in _LOOPBACK_ORIGIN_HOSTS


def _check_request_guards(request: Request) -> JSONResponse | None:
    """依次执行启用开关、client.host、Host 头与 Origin 头回环护栏。"""
    if not _mcp_enabled():
        return problem_response(request, 404, "MCP 控制面已禁用（FTFLOW_MCP_ENABLED）")
    client_host = request.client.host.lower() if request.client and request.client.host else ""
    if client_host not in _LOOPBACK_CLIENT_HOSTS:
        return problem_response(request, 403, "MCP 端点仅允许本机回环连接")
    hosts = request.headers.getlist("host")
    if len(hosts) != 1:
        return problem_response(request, 403, "MCP 请求缺少唯一合法的 Host 头")
    hostname = _parse_host_hostname(hosts[0])
    if hostname is None or hostname not in _LOOPBACK_HOST_HEADER:
        return problem_response(request, 403, "MCP 端点拒绝非本机回环 Host 头")
    if not _parse_origin_allowed(request):
        return problem_response(request, 403, "MCP 端点拒绝非本机回环 Origin 头")
    return None


async def _read_bounded_body(request: Request) -> tuple[bytes | None, JSONResponse | None]:
    """流式分块读取请求体，严控不超过 MAX_MCP_BODY_BYTES（256 KiB）。"""
    raw_len = request.headers.get("content-length", "").strip()
    if raw_len.isascii() and raw_len.isdigit() and (
        len(raw_len) > _MAX_CONTENT_LENGTH_DIGITS or int(raw_len) > MAX_MCP_BODY_BYTES
    ):
        return None, problem_response(
            request, 413, f"MCP 请求体超过上限 {MAX_MCP_BODY_BYTES} 字节"
        )
    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buf) + len(chunk) > MAX_MCP_BODY_BYTES:
            return None, problem_response(
                request, 413, f"MCP 请求体超过上限 {MAX_MCP_BODY_BYTES} 字节"
            )
        buf.extend(chunk)
    return bytes(buf), None


# ---------------------------------------------------------------- 4 KB 确定性压缩


def _compact_dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _utf8_size(payload: dict[str, Any]) -> int:
    return len(_compact_dumps(payload).encode("utf-8"))


def _truncate_str(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return _ELLIPSIS if limit <= 1 else f"{value[: limit - 1]}{_ELLIPSIS}"


def _compact_value(value: Any, policy: _CompactPolicy, depth: int) -> Any:
    if isinstance(value, str):
        return _truncate_str(value, policy.max_str)
    if isinstance(value, (dict, list, tuple)):
        if value and depth >= max(1, min(policy.max_depth, _DEFAULT_MAX_DEPTH)):
            return {"_omitted_depth": True}
        if isinstance(value, dict):
            return {
                str(key): _compact_value(item, policy, depth + 1)
                for key, item in value.items()
            }
        kept = [_compact_value(item, policy, depth + 1) for item in value[: policy.max_items]]
        omitted = len(value) - policy.max_items
        if omitted > 0:
            kept.append({"_omitted": omitted})
        return kept
    return value


def _fit_str_field(payload: dict[str, Any], key: str, max_bytes: int) -> None:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        return
    if _utf8_size({**payload, key: ""}) > max_bytes:
        payload[key] = ""
        return
    lo, hi, best = 0, len(value), _ELLIPSIS
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = f"{value[:mid]}{_ELLIPSIS}" if mid < len(value) else value
        if _utf8_size({**payload, key: candidate}) <= max_bytes:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    payload[key] = best


def _enforce_hard_cap(payload: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    result = dict(payload)
    str_keys = [key for key, item in result.items() if isinstance(item, str)]
    for key in sorted(str_keys, key=lambda k: len(str(result[k])), reverse=True):
        _fit_str_field(result, key, max_bytes)
        if _utf8_size(result) <= max_bytes:
            return result
    for key in list(result.keys()):
        if key in _PRESERVED_COMPACT_KEYS:
            continue
        result.pop(key, None)
        if _utf8_size(result) <= max_bytes:
            return result
    minimal = {key: result[key] for key in result if key in _PRESERVED_COMPACT_KEYS}
    for key in _DROP_COMPACT_ORDER:
        if _utf8_size(minimal) <= max_bytes:
            return minimal
        minimal.pop(key, None)
    return minimal


def _compact_payload(
    payload: dict[str, Any], *, max_bytes: int = MAX_MCP_RESULT_BYTES
) -> dict[str, Any]:
    """将工具回执压缩至 max_bytes UTF-8 字节以内，超限时附加 truncated 与 original_bytes。"""
    if max_bytes < _MIN_COMPACT_BYTES:
        raise ValueError("max_bytes 必须 >= 2")
    raw_bytes = _utf8_size(payload)
    if raw_bytes <= max_bytes:
        return payload
    for policy in _COMPACT_PASSES:
        compacted = {
            str(key): _compact_value(item, policy, 1) for key, item in payload.items()
        }
        compacted["truncated"] = True
        compacted["original_bytes"] = raw_bytes
        if _utf8_size(compacted) <= max_bytes:
            return compacted
    summary: dict[str, Any] = {
        key: payload[key] for key in payload if key in _PRESERVED_COMPACT_KEYS
    }
    summary["truncated"] = True
    summary["original_bytes"] = raw_bytes
    summary["summary"] = f"dict({len(payload)} keys)"
    if _utf8_size(summary) <= max_bytes:
        return summary
    return _enforce_hard_cap(summary, max_bytes)


# ---------------------------------------------------------------- 严格参数模型


class ProjectOverviewParams(Strict):
    project: str | None = Field(default=None, min_length=1, max_length=64)


class DataAuditParams(Strict):
    project: str = Field(min_length=1, max_length=64)
    require_splits: bool = True
    include_template: bool = True


class HardwareRecommendParams(Strict):
    project: str | None = Field(default=None, min_length=1, max_length=64)
    target: str | None = Field(default=None, min_length=1, max_length=64)
    task: str = Field(default="sft", min_length=1, max_length=32)
    sample_count: int | None = Field(default=None, ge=0, le=100_000_000)
    p95_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    goal: str | None = Field(default=None, max_length=300)
    modality: Literal["text", "vision"] = "text"
    cutoff_len: int | None = Field(default=None, ge=64, le=131_072)
    num_generations: int = Field(default=selector.DEFAULT_GRPO_GENERATIONS, ge=1, le=64)


class JobInspectParams(Strict):
    project: str | None = Field(default=None, min_length=1, max_length=64)
    job_id: str | None = Field(default=None, max_length=64, pattern=chat.JOB_ID_PATTERN)
    limit: int = Field(default=DEFAULT_JOBS_LIMIT, ge=1, le=MAX_JOBS_LIMIT)
    tail_lines: int = Field(default=DEFAULT_TAIL_LINES, ge=0, le=MAX_TAIL_LINES)

    @field_validator("limit", "tail_lines", mode="before")
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("整数参数不接受布尔值")
        return value


class EvalReportParams(Strict):
    project: str = Field(min_length=1, max_length=64)
    include_verify: bool = False
    standalone: bool = False


class TargetStatusParams(Strict):
    alias: str | None = Field(default=None, min_length=1, max_length=64)


class TrainPreflightPlan(Strict):
    action: Literal["train_preflight"]
    project: str = Field(min_length=1, max_length=64)
    allow_cpu: bool = False


class ExportDryRunPlan(Strict):
    action: Literal["export_dry_run"]
    project: str = Field(min_length=1, max_length=64)
    fmt: Literal["merged", "gguf", "ollama"] = "merged"
    quant: Literal["q4_k_m", "q8_0", "f16"] = "q4_k_m"
    adapter: str = Field(default="", max_length=256)
    ollama_name: str = Field(default="", max_length=128)
    use_imatrix: bool = False
    export_mmproj: bool | None = None
    verify_smoke: bool = False


class RoiEstimatePlan(Strict):
    action: Literal["roi_estimate"]
    input: roi.RoiInput


class RftGraderTestPlan(Strict):
    action: Literal["rft_grader_test"]
    grader: rft_graders.GraderSpec | None = None
    preset: str | None = Field(default=None, min_length=1, max_length=64)
    samples: list[rft_graders.GraderSample] = Field(
        min_length=1, max_length=rft_graders.MAX_BATCH_SAMPLES
    )
    # 严禁经 MCP 启用 python_sandbox（R3/安全边界双重硬拦截）。
    allow_python_sandbox: Literal[False] = False


PlanActionParams = Annotated[
    TrainPreflightPlan | ExportDryRunPlan | RoiEstimatePlan | RftGraderTestPlan,
    Field(discriminator="action"),
]
_PLAN_ACTION_ADAPTER: TypeAdapter[Any] = TypeAdapter(PlanActionParams)


class RequestApprovalParams(Strict):
    action: Literal["train", "deploy", "export", "distill"]
    project: str = Field(min_length=1, max_length=64)
    target: str | None = Field(default=None, min_length=1, max_length=64)
    summary: str | None = Field(default=None, max_length=chat.APPROVAL_SUMMARY_MAX_CHARS)


class JobStopParams(Strict):
    job_id: str = Field(min_length=1, max_length=64, pattern=chat.JOB_ID_PATTERN)
    approval_id: str | None = Field(default=None, min_length=1, max_length=64)
    conversation_id: str | None = Field(default=None, pattern=chat.CID_PATTERN)
    reason: str | None = Field(default=None, max_length=chat.APPROVAL_SUMMARY_MAX_CHARS)


# ---------------------------------------------------------------- 公共校验与辅助


def _safe_project_dir(root: Path, name: str) -> Path:
    if not paths.PROJECT_NAME_PATTERN.fullmatch(name):
        raise ToolParamError(f"工程名不合法：{name!r}", code=EXIT_CONFIG)
    projects_root = root / "projects"
    paths.assert_no_symlink_chain(projects_root, root)
    candidate = projects_root / name
    paths.assert_no_symlink_chain(candidate, projects_root)
    spec_path = candidate / "project.yaml"
    paths.assert_no_symlink_chain(spec_path, candidate)
    if not spec_path.is_file():
        raise ToolParamError(f"工程不存在：{name}", code=EXIT_CONFIG)
    return candidate


def _validate_target_alias(alias: str) -> str:
    cleaned = alias.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or ".." in cleaned
        or not chat.TARGET_ALIAS_RE.fullmatch(cleaned)
    ):
        raise ToolParamError(f"目标别名不合法：{alias!r}", code=EXIT_CONFIG)
    return cleaned


def _require_writable(tool_name: str) -> None:
    if _mcp_read_only():
        raise FtwError(
            f"MCP 当前处于只读模式（{ENV_MCP_READ_ONLY}=1），已拦截 L3 工具 {tool_name}",
            code=EXIT_APPROVAL,
            hint=f"如需发起审批或停止任务，请关闭 {ENV_MCP_READ_ONLY}",
        )


def _hardware_dict(alias: str) -> dict[str, Any] | None:
    try:
        cached = hardware.load_cached(alias)
    except Exception:
        return None
    if cached is None:
        return None
    return {
        "accelerator": cached.accelerator,
        "gpu_name": cached.gpu_name,
        "gpu_count": cached.gpu_count,
        "vram_total_mib": cached.vram_total_mib,
        "memory_gb": cached.memory_gb,
        "stale": cached.stale,
    }


def _safe_job_log_tail(root: Path, log_rel: str, tail_count: int) -> list[str]:
    if tail_count <= 0 or not log_rel or Path(log_rel).is_absolute():
        return []
    try:
        safe_path = paths.assert_no_symlink_chain(root / log_rel, root)
    except FtwError:
        return []
    return logs.tail_lines(safe_path, tail_count)


def _load_approval_by_id(
    root: Path, approval_id: str, conversation_id: str | None
) -> chat.ApprovalRecord | None:
    if not chat.store_path(root).is_file():
        return None
    if conversation_id is not None:
        return chat.get_approval(root, conversation_id, approval_id)
    connection = chat.connect(root)
    try:
        row: sqlite3.Row | None = connection.execute(
            "SELECT * FROM approvals WHERE id = ?", (approval_id,)
        ).fetchone()
    finally:
        connection.close()
    return None if row is None else chat._to_approval(row)


def _create_mcp_approval(
    root: Path, title: str, summary: str, payload: dict[str, Any], diff_ref: str | None = None
) -> tuple[chat.Conversation, chat.ApprovalRecord]:
    capped_summary = summary[: chat.APPROVAL_SUMMARY_MAX_CHARS]
    conv, _msg = chat.create(root, title[:80], capped_summary, actor="planner")
    expires_at = (
        datetime.now(UTC) + timedelta(minutes=chat.DEPLOY_EXPIRES_MINUTES)
    ).isoformat(timespec="seconds")
    record = chat.create_approval(
        root,
        conv.id,
        chat.ApprovalKind.DEPLOY.value,
        payload,
        summary=capped_summary,
        expires_at=expires_at,
        diff_ref=diff_ref,
        actor="planner",
    )
    return conv, record


def _parse_iso_utc(raw: str | None) -> datetime | None:
    """将 ISO 时间文本解析为 UTC aware datetime；空值或非法格式返回 None。"""
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return (parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)).astimezone(UTC)


def _check_stop_approval_freshness(job: jobs.Job, record: chat.ApprovalRecord) -> None:
    bound_attempts = record.payload.get("attempts")
    if (
        isinstance(bound_attempts, bool)
        or not isinstance(bound_attempts, int)
        or bound_attempts != job.attempts
    ):
        raise FtwError(
            "审批单未绑定当前任务重试轮次（attempts），请重新审批",
            code=EXIT_APPROVAL_DECIDED,
            hint=f"请重新发起任务 {job.id}（attempts={job.attempts}）的停止审批请求",
        )
    decided_at = _parse_iso_utc(record.decided_at)
    if decided_at is None:
        raise FtwError(
            "审批单缺少合法的审批时间（decided_at），拒绝停止",
            code=EXIT_APPROVAL_DECIDED,
            hint=f"请重新发起任务 {job.id} 的停止审批请求",
        )
    if job.started_at is not None and str(job.started_at).strip():
        started_at = _parse_iso_utc(job.started_at)
        if started_at is None or started_at > decided_at:
            raise FtwError(
                "该审批单早于当前任务重试启动时间或启动时间无效，请重新审批",
                code=EXIT_APPROVAL_DECIDED,
                hint=f"请重新发起任务 {job.id} 的停止审批请求",
            )


def _check_stop_approval_binding(job: jobs.Job, record: chat.ApprovalRecord) -> None:
    if record.kind != chat.ApprovalKind.DEPLOY:
        raise FtwError(
            f"审批类型不匹配（{record.kind}）：{record.approval_id}",
            code=EXIT_APPROVAL,
            hint=f"停止任务审批必须为 kind={chat.ApprovalKind.DEPLOY.value}",
        )
    if (
        record.payload.get("action") != "job_stop"
        or record.payload.get("job_id") != job.id
        or record.payload.get("project") != job.project
    ):
        raise FtwError(
            f"审批载荷与任务 {job.id} 不匹配，拒绝停止",
            code=EXIT_CONFIG,
            hint="审批必须精确绑定 action=job_stop、job_id 与 project",
        )
    _check_stop_approval_freshness(job, record)


def _verify_stop_approval(root: Path, job: jobs.Job, params: JobStopParams) -> chat.ApprovalRecord:
    assert params.approval_id is not None
    record = _load_approval_by_id(root, params.approval_id, params.conversation_id)
    if record is None:
        raise FtwError(
            f"审批记录不存在：{params.approval_id}",
            code=EXIT_APPROVAL,
            hint="请先不带 approval_id 调用 ftflow_job_stop 生成待审批记录",
        )
    if record.status in ("rejected", "expired"):
        raise FtwError(
            f"审批已结束（{record.status}）：{params.approval_id}",
            code=EXIT_APPROVAL_DECIDED,
            hint="请重新发起停止审批请求",
        )
    if record.status != "approved":
        raise FtwError(
            f"审批尚未批准（{record.status}）：{params.approval_id}",
            code=EXIT_APPROVAL,
            hint="请由人工在 Web 或会话 REPL 中批准后重试",
        )
    if chat._is_expired(record.expires_at, datetime.now(UTC)):
        raise FtwError(
            f"审批已过期：{params.approval_id}",
            code=EXIT_APPROVAL_DECIDED,
            hint="请重新发起停止审批请求",
        )
    _check_stop_approval_binding(job, record)
    return record


# ---------------------------------------------------------------- 9 个粗粒度工具实现


def _tool_project_overview(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    params = ProjectOverviewParams.model_validate(args)
    if params.project is None:
        active_by_proj: dict[str, int] = {}
        for job in jobs.active_jobs(ctx.root):
            active_by_proj[job.project] = active_by_proj.get(job.project, 0) + 1
        rows = [
            {
                "name": item["name"],
                "version": item["version"],
                "status": item["status"],
                "active_jobs": active_by_proj.get(item["name"], 0),
            }
            for item in workspace.list_projects(ctx.root)
        ]
        return {"ok": True, "projects": rows, "count": len(rows)}
    proj_dir = _safe_project_dir(ctx.root, params.project)
    raw_path = proj_dir / importer.SOURCE_DIR / importer.TARGET
    safe_raw = paths.assert_no_symlink_chain(raw_path, proj_dir)
    overview = workspace.project_overview(ctx.root, params.project)
    row_count = (
        importer.count_effective_rows(safe_raw, stop_at=importer.READINESS_RECOMMENDED_ROWS)
        if safe_raw.is_file()
        else 0
    )
    lock_info = overview["lock"]
    active = [job.to_dict() for job in jobs.active_project_jobs(ctx.root, params.project)]
    return {
        "ok": True,
        "name": params.project,
        "spec": overview["spec"],
        "data": {
            **overview["data"],
            "version": workspace.data_version(proj_dir),
            "version_errors": workspace.dataset_version_errors(proj_dir),
            "readiness": importer.assess_readiness(row_count),
        },
        "lock": {
            "present": lock_info.get("present"),
            "drift": lock_info.get("drift", []),
            "note": lock_info.get("note", ""),
        },
        "active_jobs": active,
        "recent_runs": overview["runs"],
        "health": overview["health"],
    }


def _tool_data_audit(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    params = DataAuditParams.model_validate(args)
    proj_dir = _safe_project_dir(ctx.root, params.project)
    overlap_report = audit.audit_overlaps(proj_dir, require_splits=params.require_splits)
    template_payload: dict[str, Any] | None = None
    tpl_ok = True
    if params.include_template:
        tpl = template_guard.audit_project_template(proj_dir)
        tpl_ok = tpl.ok
        template_payload = {
            "ok": tpl.ok,
            "summary": tpl.summary,
            "findings": [
                {
                    "code": f.code,
                    "severity": f.severity,
                    "message": f.message,
                    "hint": f.hint,
                }
                for f in tpl.findings
            ],
        }
    return {
        "ok": bool(overlap_report["ok"] and tpl_ok),
        "project": params.project,
        "overlap_audit": overlap_report,
        "template_audit": template_payload,
    }


def _resolve_recommend_profile(
    root: Path, params: HardwareRecommendParams, proj_dir: Path | None
) -> tuple[str, hardware.HardwareProfile]:
    if params.target is not None:
        resolved = _validate_target_alias(params.target)
    elif proj_dir is not None:
        resolved = generator.recommend_target(proj_dir, None)
    else:
        resolved = "local"
    cached = hardware.load_cached(resolved)
    if cached is not None:
        return resolved, cached
    if resolved == "local":
        return resolved, hardware.collect_local()
    raise FtwError(
        f"远端目标 {resolved} 暂无缓存硬件画像",
        code=EXIT_CONFIG,
        hint="请先在 CLI 或 Web 中完成目标硬件探测后再查询推荐",
    )


def _tool_hardware_recommend(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    params = HardwareRecommendParams.model_validate(args)
    proj_dir = _safe_project_dir(ctx.root, params.project) if params.project else None
    resolved_target, hw = _resolve_recommend_profile(ctx.root, params, proj_dir)
    if proj_dir is not None:
        rec = generator.project_recommendation(proj_dir, hw)
    else:
        brief = selector.SelectorBrief(
            task=params.task,
            sample_count=params.sample_count,
            p95_tokens=params.p95_tokens,
            goal=params.goal,
            modality=params.modality,
            cutoff_len=params.cutoff_len,
            num_generations=params.num_generations,
        )
        rec = selector.recommend(brief, hw)
    return {
        "ok": True,
        "project": params.project,
        "target": resolved_target,
        "budget_gb": selector.budget_gb(hw),
        "hardware": {
            "accelerator": hw.accelerator,
            "gpu_name": hw.gpu_name,
            "gpu_count": hw.gpu_count,
            "vram_total_mib": hw.vram_total_mib,
            "memory_gb": hw.memory_gb,
            "stale": hw.stale,
        },
        "recommendation": rec.model_dump(mode="json"),
        "mutated": False,
    }


def _tool_job_inspect(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    params = JobInspectParams.model_validate(args)
    if params.project is not None:
        _safe_project_dir(ctx.root, params.project)
    if params.job_id is not None:
        if not jobs.store_path(ctx.root).is_file():
            raise FtwError(f"任务不存在：{params.job_id}", code=EXIT_CONFIG)
        if params.project is not None:
            found = jobs.get_project_job(ctx.root, params.project, params.job_id)
            if found is None:
                raise FtwError(f"任务不存在：{params.job_id}", code=EXIT_CONFIG)
            job = found
        else:
            job = jobs.get_job(ctx.root, params.job_id)
        tail = _safe_job_log_tail(ctx.root, job.log_path, params.tail_lines)
        return {"ok": True, "job": job.to_dict(), "log_tail": tail, "tail_count": len(tail)}
    if not jobs.store_path(ctx.root).is_file():
        return {"ok": True, "jobs": [], "count": 0}
    rows = (
        jobs.list_project_jobs(ctx.root, params.project, limit=params.limit)
        if params.project is not None
        else jobs.list_jobs(ctx.root, limit=params.limit)
    )
    return {"ok": True, "jobs": [job.to_dict() for job in rows], "count": len(rows)}


def _run_static_verify(proj_dir: Path) -> list[verify.Issue]:
    _, errors = verify.load_project(proj_dir / "project.yaml")
    issues = [verify.Issue("SPEC", str(error)) for error in errors]
    issues += verify.check_g1(proj_dir)
    issues += verify.check_g2(proj_dir)
    issues += verify.check_g3(proj_dir)
    issues += verify.check_g4(proj_dir)
    issues += verify.check_g6(proj_dir)
    return issues


def _tool_eval_report(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    params = EvalReportParams.model_validate(args)
    proj_dir = _safe_project_dir(ctx.root, params.project)
    eval_path = paths.assert_no_symlink_chain(
        proj_dir / eval_report.EVALUATION_REL_PATH, proj_dir
    )
    eval_summary: dict[str, Any] | None = None
    eval_present = False
    if eval_path.is_file():
        try:
            loaded = json.loads(eval_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FtwError(f"评测报告解析失败：{exc}", code=EXIT_CONFIG) from exc
        if isinstance(loaded, dict):
            eval_present = True
            eval_summary = eval_report.build_evaluation_summary(loaded)
    verify_payload: dict[str, Any] | None = None
    if params.include_verify:
        issues = (
            verify.verify_project(proj_dir) if params.standalone else _run_static_verify(proj_dir)
        )
        errors, _notes = verify.split_notes(issues)
        verify_payload = {
            "ok": not errors,
            "standalone": params.standalone,
            "error_count": len(errors),
            "summary": verify.summarize(issues),
        }
    return {
        "ok": True,
        "project": params.project,
        "evaluation_present": eval_present,
        "evaluation_summary": eval_summary,
        "verify": verify_payload,
    }


def _strip_private_target_fields(entry: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(entry)
    cleaned.pop("key", None)
    hw = cleaned.get("hardware")
    if isinstance(hw, dict):
        hw_copy = dict(hw)
        hw_copy.pop("key", None)
        cleaned["hardware"] = hw_copy
    return cleaned


def _tool_target_status(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    params = TargetStatusParams.model_validate(args)
    remotes = remote.list_remotes(ctx.root)
    if params.alias is not None:
        alias = _validate_target_alias(params.alias)
        if alias != "local" and alias not in remotes:
            raise FtwError(f"远端目标不存在：{alias}", code=EXIT_CONFIG)
        selected = [alias]
    else:
        selected = ["local", *sorted(name for name in remotes if name != "local")]
    rows: list[dict[str, Any]] = []
    for name in selected:
        if name == "local":
            entry: dict[str, Any] = {"alias": "local", "kind": "local"}
        else:
            entry = {"alias": name, "kind": "remote", **remotes[name]}
        hw = _hardware_dict(name)
        if hw is not None:
            entry["hardware"] = hw
        rows.append(_strip_private_target_fields(entry))
    return {"ok": True, "targets": rows, "count": len(rows)}


def _plan_train_preflight(root: Path, params: TrainPreflightPlan) -> dict[str, Any]:
    proj_dir = _safe_project_dir(root, params.project)
    checks = runner.preflight(proj_dir, runner.RunOptions(allow_cpu=params.allow_cpu))
    command_preview: str | None = None
    command_error: str | None = None
    try:
        kind, command_preview, _argv = runner.describe_train(proj_dir)
    except FtwError as exc:
        kind = None
        command_error = exc.message
    return {
        "ok": all(check.ok for check in checks),
        "action": params.action,
        "project": params.project,
        "kind": kind,
        "command": command_preview,
        "command_error": command_error,
        "checks": [
            {"code": c.code, "ok": c.ok, "message": c.message, "hint": c.hint} for c in checks
        ],
    }


def _plan_export_dry_run(root: Path, params: ExportDryRunPlan) -> dict[str, Any]:
    _safe_project_dir(root, params.project)
    opts = model_export.ExportOptions(
        fmt=params.fmt,
        adapter=params.adapter,
        quant=params.quant,
        ollama_name=params.ollama_name,
        register=False,
        dry_run=True,
        use_imatrix=params.use_imatrix,
        export_mmproj=params.export_mmproj,
        verify_smoke=params.verify_smoke,
    )
    kind, command, _argv, preview = model_export.describe_model_export(
        root, params.project, options=opts
    )
    return {
        "ok": True,
        "action": params.action,
        "project": params.project,
        "kind": kind,
        "command": command,
        "preview": preview,
    }


def _plan_rft_grader_test(params: RftGraderTestPlan) -> dict[str, Any]:
    if (params.grader is None) == (params.preset is None):
        raise ToolParamError("rft_grader_test 必须二选一提供 grader 或 preset", code=EXIT_CONFIG)
    spec = (
        rft_graders.get_preset(params.preset)
        if params.preset is not None
        else params.grader
    )
    assert spec is not None
    # 硬编码 allow_python_sandbox=False，绝不允许通过 MCP 在服务端执行自定义 Python。
    report = rft_graders.evaluate_batch(spec, params.samples, allow_python_sandbox=False)
    return {"ok": True, "action": params.action, "report": report.model_dump(mode="json")}


def _tool_plan_action(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    params = _PLAN_ACTION_ADAPTER.validate_python(args)
    if isinstance(params, TrainPreflightPlan):
        return _plan_train_preflight(ctx.root, params)
    if isinstance(params, ExportDryRunPlan):
        return _plan_export_dry_run(ctx.root, params)
    if isinstance(params, RoiEstimatePlan):
        report = roi.estimate_roi(params.input)
        return {"ok": True, "action": params.action, "report": report.model_dump(mode="json")}
    return _plan_rft_grader_test(params)


def _tool_request_approval(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    _require_writable("ftflow_request_approval")
    params = RequestApprovalParams.model_validate(args)
    _safe_project_dir(ctx.root, params.project)
    target = _validate_target_alias(params.target) if params.target is not None else None
    summary = (
        params.summary
        or f"MCP 请求执行 {params.action}（工程 {params.project}）"
    )[: chat.APPROVAL_SUMMARY_MAX_CHARS]
    payload: dict[str, Any] = {
        "action": params.action,
        "project": params.project,
        "target": target,
        "summary": summary,
        "source": "mcp",
    }
    conv, record = _create_mcp_approval(
        ctx.root,
        title=f"MCP 审批：{params.action} {params.project}",
        summary=summary,
        payload=payload,
        diff_ref=f"projects/{params.project}/project.yaml",
    )
    return {
        "ok": True,
        "status": "approval_required",
        "approval_id": record.approval_id,
        "conversation_id": conv.id,
        "project": params.project,
        "action": params.action,
        "target": target,
        "summary": summary,
        "web_url": f"/?view=chat&conversation={conv.id}",
        "cli_hint": f"在会话 REPL 执行 /approve {record.approval_id}（conversation={conv.id}）",
    }


def _tool_job_stop(ctx: AppContext, args: dict[str, Any]) -> dict[str, Any]:
    _require_writable("ftflow_job_stop")
    params = JobStopParams.model_validate(args)
    if not jobs.store_path(ctx.root).is_file():
        raise FtwError(f"任务不存在：{params.job_id}", code=EXIT_CONFIG)
    job = jobs.get_job(ctx.root, params.job_id)
    if params.approval_id is None:
        summary = (
            params.reason or f"MCP 请求停止任务 {job.id}（工程 {job.project}）"
        )[: chat.APPROVAL_SUMMARY_MAX_CHARS]
        conv, record = _create_mcp_approval(
            ctx.root,
            title=f"MCP 停止任务：{job.id}",
            summary=summary,
            payload={
                "action": "job_stop",
                "job_id": job.id,
                "project": job.project,
                "attempts": job.attempts,
                "source": "mcp",
            },
        )
        return {
            "ok": True,
            "status": "approval_required",
            "approval_id": record.approval_id,
            "conversation_id": conv.id,
            "job_id": job.id,
            "project": job.project,
            "web_url": f"/?view=chat&conversation={conv.id}",
            "cli_hint": (
                f"人工批准后再次调用 ftflow_job_stop(job_id={job.id}, "
                f"approval_id={record.approval_id})"
            ),
        }
    record = _verify_stop_approval(ctx.root, job, params)
    stopper = ctx.executors.stop_job or service.stop_job
    result = stopper(ctx.root, job.id)
    return {
        "ok": True,
        "status": "stopped",
        "job_id": job.id,
        "project": job.project,
        "approval_id": record.approval_id,
        "result": result,
    }


# ---------------------------------------------------------------- 9 工具清单与分派

ToolHandler = Callable[[AppContext, dict[str, Any]], dict[str, Any]]

MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "ftflow_project_overview",
        "description": "L1 只读：列出工作区工程或查看单个工程 Spec、数据就绪度、锁漂移与活跃任务。",
        "inputSchema": ProjectOverviewParams.model_json_schema(),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "ftflow_data_audit",
        "description": "L1 只读（R2）：执行数据分片重叠泄漏审计与可选模板/特殊 token 体检。",
        "inputSchema": DataAuditParams.model_json_schema(),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "ftflow_hardware_recommend",
        "description": (
            "L1 只读：基于缓存硬件画像或本机探测输出模型/超参推荐（绝不改写 project.yaml）。"
        ),
        "inputSchema": HardwareRecommendParams.model_json_schema(),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "ftflow_job_inspect",
        "description": (
            "L1 只读：列出最近任务（最多 20 条）或查看单个任务状态与受限日志尾部（最多 100 行）。"
        ),
        "inputSchema": JobInspectParams.model_json_schema(),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "ftflow_eval_report",
        "description": "L1 只读：读取并汇总评测报告，可选附带 G1–G6 验收检查。",
        "inputSchema": EvalReportParams.model_json_schema(),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "ftflow_target_status",
        "description": "L1 只读：列出本机与远端目标状态及缓存硬件摘要（自动剥离私钥路径）。",
        "inputSchema": TargetStatusParams.model_json_schema(),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "ftflow_plan_action",
        "description": (
            "L1 干跑：支持 train_preflight / export_dry_run / roi_estimate / rft_grader_test"
            "（强制禁用 python_sandbox）。"
        ),
        "inputSchema": _PLAN_ACTION_ADAPTER.json_schema(),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "ftflow_request_approval",
        "description": (
            "L3 审批门：为 train/deploy/export/distill 创建真实 chat.db 待审批单，"
            "绝不直跑高成本任务。"
        ),
        "inputSchema": RequestApprovalParams.model_json_schema(),
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "ftflow_job_stop",
        "description": (
            "L3 审批门（R1）：无 approval_id 时建待审批单；"
            "携带已批且精确绑定 job_id 的审批单才执行安全停止。"
        ),
        "inputSchema": JobStopParams.model_json_schema(),
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
)

_TOOL_HANDLERS: dict[str, ToolHandler] = {
    "ftflow_project_overview": _tool_project_overview,
    "ftflow_data_audit": _tool_data_audit,
    "ftflow_hardware_recommend": _tool_hardware_recommend,
    "ftflow_job_inspect": _tool_job_inspect,
    "ftflow_eval_report": _tool_eval_report,
    "ftflow_target_status": _tool_target_status,
    "ftflow_plan_action": _tool_plan_action,
    "ftflow_request_approval": _tool_request_approval,
    "ftflow_job_stop": _tool_job_stop,
}


def _build_tool_list() -> list[dict[str, Any]]:
    read_only = _mcp_read_only()
    items: list[dict[str, Any]] = []
    for tool in MCP_TOOLS:
        entry = dict(tool)
        annotations = dict(tool.get("annotations", {}))
        if tool["name"] in READ_ONLY_L3_TOOLS:
            annotations["readOnlyBlocked"] = read_only
            if read_only:
                entry["description"] = f"{entry['description']}{_READ_ONLY_SUFFIX}"
        entry["annotations"] = annotations
        items.append(entry)
    return items


# ---------------------------------------------------------------- JSON-RPC 2.0 协议层


def _jsonrpc_result(req_id: str | int | None, result: dict[str, Any]) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": result})


def _jsonrpc_error(
    req_id: str | int | None, code: int, message: str, *, data: Any = None
) -> JSONResponse:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return JSONResponse({"jsonrpc": "2.0", "id": req_id, "error": err})


def _tool_response(root: Path, payload: dict[str, Any], *, is_error: bool) -> dict[str, Any]:
    scrubbed = scrub_obj(root, payload)
    compacted = _compact_payload(scrubbed, max_bytes=MAX_MCP_RESULT_BYTES)
    return {
        "content": [{"type": "text", "text": _compact_dumps(compacted)}],
        "isError": is_error,
    }


def _handle_tools_call(
    ctx: AppContext, req_id: str | int | None, params: dict[str, Any]
) -> JSONResponse:
    name = params.get("name")
    raw_args = params.get("arguments", {})
    if not isinstance(name, str) or not name or not isinstance(raw_args, dict):
        return _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "tools/call 参数必须是对象且含 name")
    handler = _TOOL_HANDLERS.get(name)
    if handler is None:
        return _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, f"未知工具：{name}")
    try:
        payload = handler(ctx, raw_args)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first["loc"])
        err_body = {
            "ok": False,
            "code": EXIT_CONFIG,
            "error": "validation_error",
            "message": f"{loc}: {first['msg']}" if loc else first["msg"],
        }
        return _jsonrpc_result(req_id, _tool_response(ctx.root, err_body, is_error=True))
    except FtwError as exc:
        err_body = {
            "ok": False,
            "code": exc.code,
            "error": "ftflow_error",
            "message": exc.message,
            "hint": exc.hint or "",
        }
        return _jsonrpc_result(req_id, _tool_response(ctx.root, err_body, is_error=True))
    return _jsonrpc_result(req_id, _tool_response(ctx.root, payload, is_error=False))


def _parse_jsonrpc_body(raw: bytes) -> tuple[dict[str, Any] | None, int | None, str | None]:
    def _reject_const(token: str) -> Any:
        raise ValueError(f"非法 JSON 常量：{token}")

    try:
        text = raw.decode("utf-8")
        parsed = json.loads(text, parse_constant=_reject_const)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return None, JSONRPC_PARSE_ERROR, f"JSON 解析失败：{exc}"
    if not isinstance(parsed, dict):
        return None, JSONRPC_INVALID_REQUEST, "JSON-RPC 请求体必须是对象"
    if parsed.get("jsonrpc") != "2.0":
        return None, JSONRPC_INVALID_REQUEST, "jsonrpc 字段必须为 '2.0'"
    method = parsed.get("method")
    if not isinstance(method, str) or not method:
        return None, JSONRPC_INVALID_REQUEST, "method 必须是非空字符串"
    if "id" in parsed:
        req_id = parsed["id"]
        if req_id is not None and (isinstance(req_id, bool) or not isinstance(req_id, (str, int))):
            return None, JSONRPC_INVALID_REQUEST, "id 必须是字符串、整数或 null"
    return parsed, None, None


def _dispatch_rpc(ctx: AppContext, message: dict[str, Any]) -> Response:
    method: str = message["method"]
    has_id = "id" in message
    req_id: str | int | None = message.get("id")
    if method == "notifications/initialized" or not has_id:
        return Response(status_code=202)
    raw_params = message.get("params")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "params 必须是 JSON 对象")
    if method == "initialize":
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "ftflow-mcp", "version": __version__},
            },
        )
    if method == "ping":
        return _jsonrpc_result(req_id, {})
    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": _build_tool_list()})
    if method == "tools/call":
        return _handle_tools_call(ctx, req_id, params)
    return _jsonrpc_error(req_id, JSONRPC_METHOD_NOT_FOUND, f"未知方法：{method}")


def build_router(ctx: AppContext) -> APIRouter:
    """装配 Streamable HTTP `/mcp` 子路由（GET→405，POST→JSON-RPC 2.0）。"""
    router = APIRouter()

    @router.get(MCP_PATH)
    async def mcp_get(request: Request) -> Response:
        blocked = _check_request_guards(request)
        if blocked is not None:
            return blocked
        return JSONResponse(
            status_code=405,
            content={"detail": "MCP 端点仅支持 POST"},
            headers={"Allow": "POST"},
        )

    @router.post(MCP_PATH)
    async def mcp_post(request: Request) -> Response:
        blocked = _check_request_guards(request)
        if blocked is not None:
            return blocked
        raw_body, body_err = await _read_bounded_body(request)
        if body_err is not None or raw_body is None:
            return body_err or problem_response(request, 400, "请求体为空")
        message, err_code, err_msg = _parse_jsonrpc_body(raw_body)
        if err_code is not None or message is None:
            return _jsonrpc_error(None, err_code or JSONRPC_PARSE_ERROR, err_msg or "解析失败")
        return _dispatch_rpc(ctx, message)

    return router
