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
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from ftflow import __version__
from ftflow.api._mcp_tools import (
    _TOOL_HANDLERS as _TOOL_HANDLERS,
)
from ftflow.api._mcp_tools import (
    DEFAULT_JOBS_LIMIT as DEFAULT_JOBS_LIMIT,
)
from ftflow.api._mcp_tools import (
    DEFAULT_TAIL_LINES as DEFAULT_TAIL_LINES,
)
from ftflow.api._mcp_tools import (
    ENV_MCP_READ_ONLY as ENV_MCP_READ_ONLY,
)
from ftflow.api._mcp_tools import (
    MAX_JOBS_LIMIT as MAX_JOBS_LIMIT,
)
from ftflow.api._mcp_tools import (
    MAX_TAIL_LINES as MAX_TAIL_LINES,
)
from ftflow.api._mcp_tools import (
    MCP_TOOLS as MCP_TOOLS,
)
from ftflow.api._mcp_tools import (
    READ_ONLY_L3_TOOLS as READ_ONLY_L3_TOOLS,
)
from ftflow.api._mcp_tools import (
    DataAuditParams as DataAuditParams,
)
from ftflow.api._mcp_tools import (
    EvalReportParams as EvalReportParams,
)
from ftflow.api._mcp_tools import (
    ExportDryRunPlan as ExportDryRunPlan,
)
from ftflow.api._mcp_tools import (
    HardwareRecommendParams as HardwareRecommendParams,
)
from ftflow.api._mcp_tools import (
    JobInspectParams as JobInspectParams,
)
from ftflow.api._mcp_tools import (
    JobStopParams as JobStopParams,
)
from ftflow.api._mcp_tools import (
    PlanActionParams as PlanActionParams,
)
from ftflow.api._mcp_tools import (
    ProjectOverviewParams as ProjectOverviewParams,
)
from ftflow.api._mcp_tools import (
    RequestApprovalParams as RequestApprovalParams,
)
from ftflow.api._mcp_tools import (
    RftGraderTestPlan as RftGraderTestPlan,
)
from ftflow.api._mcp_tools import (
    RoiEstimatePlan as RoiEstimatePlan,
)
from ftflow.api._mcp_tools import (
    TargetStatusParams as TargetStatusParams,
)
from ftflow.api._mcp_tools import (
    ToolHandler as ToolHandler,
)
from ftflow.api._mcp_tools import (
    ToolParamError as ToolParamError,
)
from ftflow.api._mcp_tools import (
    TrainPreflightPlan as TrainPreflightPlan,
)
from ftflow.api._mcp_tools import (
    _mcp_read_only as _mcp_read_only,
)
from ftflow.api.common import AppContext, problem_response, scrub_obj
from ftflow.core.errors import EXIT_CONFIG, FtwError

MCP_PATH = "/mcp"
MCP_PROTOCOL_VERSION = "2025-03-26"
MAX_MCP_BODY_BYTES = 256 * 1024
MAX_MCP_RESULT_BYTES = 4096
_MIN_COMPACT_BYTES = 2
_MAX_CONTENT_LENGTH_DIGITS = 18
_ELLIPSIS = "…"
_DEFAULT_MAX_DEPTH = 64

ENV_MCP_ENABLED = "FTFLOW_MCP_ENABLED"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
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

_READ_ONLY_SUFFIX = "（当前处于 FTFLOW_MCP_READ_ONLY=1 只读模式，已禁用）"
_PRESERVED_COMPACT_KEYS = frozenset(
    {"ok", "code", "status", "error", "truncated", "original_bytes"}
)
_DROP_COMPACT_ORDER = ("original_bytes", "truncated", "error", "code", "status", "ok")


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
