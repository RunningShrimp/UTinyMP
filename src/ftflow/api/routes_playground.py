"""在线试聊 Playground 子路由（ADR-0022 §4、ADR-0028）：启停、版本冲突提示、流式对比与抽题。"""

from __future__ import annotations

import json
import random
import shlex
import socket
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ftflow.api.common import (
    API_PREFIX,
    MAX_JOBS,
    PROBLEM_MEDIA_TYPE,
    AppContext,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    problem_body,
    problem_response,
    project_dir,
    scrub,
    sse_frame,
    target_failure,
)
from ftflow.core import jobs, locks, paths, runner
from ftflow.core.errors import EXIT_CONCURRENT, EXIT_CONFIG, EXIT_RUNTIME, FtwError
from ftflow.deploy import remote_playground
from ftflow.supervisor import service

DEFAULT_IDLE_TIMEOUT_S = 900
MIN_IDLE_TIMEOUT_S = 60
MAX_IDLE_TIMEOUT_S = 7200
MAX_COMPARE_PROMPT_CHARS = 4000
MAX_COMPARE_SYSTEM_CHARS = 4000
MAX_COMPARE_MESSAGES = 64
MAX_COMPARE_CONTENT_CHARS = 8192
MAX_TEST_SAMPLE_BYTES = 16 * 1024 * 1024
HEALTH_TIMEOUT_S = 2.0
COMPARE_TIMEOUT_S = 60.0
TEST_SAMPLE_REL_PATH = Path("datasets/validated/test.jsonl")
VALID_MESSAGE_ROLES = frozenset({"system", "user", "assistant"})
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
_UNPROBED: Any = object()


class PlaygroundStartRequest(BaseModel):
    """启动在线试聊 Playground（ADR-0022 §4、REQ-EVAL-103）。"""

    adapter: str = ""
    target: str = Field(default="", max_length=64)
    idle_timeout_s: int = Field(
        default=DEFAULT_IDLE_TIMEOUT_S,
        ge=MIN_IDLE_TIMEOUT_S,
        le=MAX_IDLE_TIMEOUT_S,
    )


class PlaygroundMessage(BaseModel):
    """单条试聊对话消息（与 serve/app.py 的 Message 口径一致，禁额外字段防串路）。"""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_COMPARE_CONTENT_CHARS)


class PlaygroundCompareRequest(BaseModel):
    """同屏对比基座（use_adapter=false）与微调后（use_adapter=true）回答。"""

    prompt: str = Field(default="", max_length=MAX_COMPARE_PROMPT_CHARS)
    system: str = Field(default="", max_length=MAX_COMPARE_SYSTEM_CHARS)
    messages: list[PlaygroundMessage] | None = Field(default=None, max_length=MAX_COMPARE_MESSAGES)
    base_messages: list[PlaygroundMessage] | None = Field(
        default=None, max_length=MAX_COMPARE_MESSAGES
    )
    finetuned_messages: list[PlaygroundMessage] | None = Field(
        default=None, max_length=MAX_COMPARE_MESSAGES
    )
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


@dataclass(frozen=True)
class _ComparePlan:
    prompt: str
    base_messages: list[dict[str, str]]
    finetuned_messages: list[dict[str, str]]


@dataclass(frozen=True)
class _LaneRequest:
    base_url: str
    lane: str
    messages: list[dict[str, str]]
    use_adapter: bool
    max_tokens: int
    temperature: float


class _ConcurrentConflict(Exception):
    def __init__(self, error: FtwError, blocker: jobs.Job | None) -> None:
        super().__init__(error.message)
        self.error = error
        self.blocker = blocker


def _pick_free_port() -> int:
    """在本机回环地址上向内核申请一个临时空闲端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((runner.SERVE_HOST, 0))
        return int(sock.getsockname()[1])


def _safe_project_dir(root: Path, name: str) -> Path:
    proj_dir = project_dir(root, name)
    paths.assert_no_symlink_chain(root / "projects" / name, root)
    return proj_dir


def _active_serve_job(root: Path, name: str) -> jobs.Job | None:
    """查询该工程当前处于 running 状态的 serve 任务（最新一条优先）。"""
    for job in jobs.list_project_jobs(root, name, limit=MAX_JOBS):
        if job.kind == runner.KIND_SERVE and job.status == "running":
            return job
    return None


def _job_port(job: jobs.Job) -> int | None:
    if job.port is not None:
        return int(job.port)
    if job.argv:
        found = runner.port_from_argv(list(job.argv))
        if found is not None:
            return found
    return runner.port_from_command(job.command)


def _flag_from_job(job: jobs.Job, flag: str) -> str | None:
    if job.argv:
        argv = list(job.argv)
        for idx, item in enumerate(argv):
            if item == flag and idx + 1 < len(argv):
                return argv[idx + 1]
    parts = job.command.split()
    for idx, item in enumerate(parts):
        if item == flag and idx + 1 < len(parts):
            return parts[idx + 1].removesuffix("（detached）")
    return None


def _job_idle_timeout(job: jobs.Job) -> int:
    raw = _flag_from_job(job, "--idle-timeout")
    if raw is not None:
        try:
            return int(raw)
        except ValueError:
            return DEFAULT_IDLE_TIMEOUT_S
    return DEFAULT_IDLE_TIMEOUT_S


def _parse_health_response(resp: httpx.Response) -> dict[str, Any] | None:
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _probe_serve_health(port: int) -> dict[str, Any] | None:
    """探测本地回环试聊子进程 /health；禁重定向与环境代理，失败返回 None。"""
    url = f"http://{runner.SERVE_HOST}:{port}/health"
    try:
        resp = httpx.get(
            url, timeout=HEALTH_TIMEOUT_S, follow_redirects=False, trust_env=False
        )
    except httpx.HTTPError:
        return None
    return _parse_health_response(resp)


def _probe_stream_health(base_url: str) -> dict[str, Any] | None:
    """流式对比前置 /health 探测：禁重定向与环境代理，失败返回 None。"""
    try:
        with httpx.Client(
            timeout=HEALTH_TIMEOUT_S, follow_redirects=False, trust_env=False
        ) as client:
            resp = client.get(f"{base_url}/health", timeout=HEALTH_TIMEOUT_S)
    except httpx.HTTPError:
        return None
    return _parse_health_response(resp)


def _normalize_adapter_str(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    return Path(raw.strip()).as_posix().rstrip("/") or None


def _resolve_adapter_path(proj_dir: Path, requested: str) -> str | None:
    cleaned = requested.strip()
    if not cleaned:
        return runner.newest_adapter(proj_dir) or None
    if "\x00" in cleaned:
        raise FtwError(
            "adapter 路径包含非法空字节",
            code=EXIT_CONFIG,
            hint="adapter 必须是当前工程内的相对路径",
        )
    rel = Path(cleaned)
    if rel.is_absolute() or ".." in rel.parts:
        raise FtwError(
            f"adapter 路径越出工程目录：{cleaned}",
            code=EXIT_CONFIG,
            hint="adapter 必须是当前工程内的相对路径",
        )
    target = proj_dir / rel
    resolved = paths.assert_no_symlink_chain(target, proj_dir)
    cfg = target / "adapter_config.json"
    paths.assert_no_symlink_chain(cfg, proj_dir)
    if not resolved.is_dir() or not cfg.is_file():
        raise FtwError(
            f"adapter 目录不存在或缺少 adapter_config.json：{cleaned}",
            code=EXIT_CONFIG,
            hint="请确认训练已产出有效 adapter 目录",
        )
    return resolved.relative_to(proj_dir.resolve()).as_posix()


def _active_serve_adapter(
    proj_dir: Path, active: jobs.Job, health: dict[str, Any] | None
) -> str | None:
    if isinstance(health, dict) and "adapter_path" in health:
        loaded = health.get("adapter_path")
        if isinstance(loaded, str) and loaded.strip():
            return _normalize_adapter_str(loaded)
        if health.get("adapter") is False:
            return None
    from_job = _normalize_adapter_str(_flag_from_job(active, "--adapter"))
    if from_job is not None:
        return from_job
    return runner.newest_adapter(proj_dir) or None


def _playground_lock_names(proj_dir: Path, name: str) -> tuple[str, ...]:
    """R6 锁协调：复用 runner.lock_resources，对齐 gpu=all / shared:gpu-all 与各卡锁。"""
    settings = runner.runtime_settings(proj_dir)
    return runner.lock_resources(runner.KIND_SERVE, name, settings.gpu)


def _job_lock_resources(root: Path, job: jobs.Job) -> tuple[str, ...]:
    proj_dir = root / "projects" / job.project
    try:
        resolved = paths.assert_no_symlink_chain(proj_dir / "project.yaml", root)
        if not resolved.is_file():
            return ()
        gpu = runner.runtime_settings(proj_dir).gpu
    except (FtwError, OSError, ValueError):
        return ()
    return runner.lock_resources(job.kind, job.project, gpu)


def _locks_match(contended: str, job_locks: tuple[str, ...]) -> bool:
    base = contended.removeprefix("shared:")
    if contended.startswith("shared:"):
        return base in job_locks
    if contended in job_locks or f"shared:{base}" in job_locks:
        return True
    if base == "gpu-all":
        return any(item.startswith("gpu-") for item in job_locks)
    return "gpu-all" in job_locks


def _find_lock_blocker(root: Path, name: str, message: str) -> jobs.Job | None:
    contended = message.split("：", 1)[1].strip() if "：" in message else ""
    base = contended.removeprefix("shared:")
    if "同工程已有 run 在跑" in message or base in (runner.project_lock(name), f"serve-{name}"):
        return jobs.running_job(root, name)
    if not base.startswith("gpu-"):
        return None
    for job in jobs.active_jobs(root):
        if service.is_remote_job(job) or _active_remote_meta(root, job) is not None:
            continue
        if _locks_match(contended, _job_lock_resources(root, job)):
            return job
    return None


def _problem_with_extra(
    request: Request, status: int, detail: str, extra: dict[str, Any]
) -> JSONResponse:
    body = problem_body(status, detail, request.url.path, code=extra.get("code"))
    for key, value in extra.items():
        if key != "code":
            body[key] = value
    return JSONResponse(status_code=status, content=body, media_type=PROBLEM_MEDIA_TYPE)


def _concurrent_problem_response(
    root: Path, request: Request, exc: FtwError, blocker: jobs.Job | None
) -> JSONResponse:
    extra: dict[str, Any] = {
        "code": exc.code,
        "blocking_job": (
            {
                "id": blocker.id,
                "kind": blocker.kind,
                "status": blocker.status,
                "project": blocker.project,
            }
            if blocker is not None
            else None
        ),
    }
    if exc.hint:
        extra["hint"] = scrub(root, exc.hint)
    return _problem_with_extra(request, 409, scrub(root, exc.message), extra)


def _build_snippets(port: int) -> dict[str, str]:
    endpoint_url = f"http://{runner.SERVE_HOST}:{port}/v1/chat/completions"
    sample_payload = json.dumps(
        {"messages": [{"role": "user", "content": "你好"}], "stream": False},
        ensure_ascii=False,
    )
    curl_snippet = (
        f"curl -sS -X POST {shlex.quote(endpoint_url)}"
        " -H 'Content-Type: application/json'"
        f" -d {shlex.quote(sample_payload)}"
    )
    python_snippet = (
        "import httpx\n"
        f"resp = httpx.post({endpoint_url!r}, json="
        '{"messages": [{"role": "user", "content": "你好"}], "stream": False},'
        " timeout=60.0)\n"
        "print(resp.json()['choices'][0]['message']['content'])"
    )
    return {
        "endpoint_url": endpoint_url,
        "curl_snippet": curl_snippet,
        "python_snippet": python_snippet,
    }


def _active_remote_meta(root: Path, job: jobs.Job) -> dict[str, Any] | None:
    return remote_playground.read_remote_meta(root, job.id)


def _remote_fields(meta: dict[str, Any] | None) -> tuple[str | None, str | None]:
    if meta is None:
        return None, None
    return str(meta["target"]), str(meta["remote_job_id"])


def _active_start_payload(
    root: Path,
    name: str,
    job: jobs.Job,
    *,
    replayed: bool,
    health: Any = _UNPROBED,
) -> dict[str, Any]:
    proj_dir = root / "projects" / name
    port = _job_port(job)
    probed = (_probe_serve_health(port) if port else None) if health is _UNPROBED else health
    adapter_path = _active_serve_adapter(proj_dir, job, probed)
    idle_timeout = (
        int(probed["idle_timeout_s"])
        if isinstance(probed, dict) and isinstance(probed.get("idle_timeout_s"), int)
        else _job_idle_timeout(job)
    )
    target_alias, remote_job_id = _remote_fields(_active_remote_meta(root, job))
    return {
        "running": job.status == "running",
        "ready": job.status == "running" and probed is not None,
        "job_id": job.id,
        "port": port,
        "adapter_path": adapter_path,
        "idle_timeout_s": idle_timeout,
        "replayed": replayed,
        "cli": f"ftflow serve {name} --port {port} --detach" if port is not None else None,
        "target": target_alias,
        "remote_job_id": remote_job_id,
    }


def _check_active_start(
    root: Path,
    name: str,
    active: jobs.Job,
    req: PlaygroundStartRequest,
    request: Request,
) -> JSONResponse:
    """统一复用/冲突规则：目标不同或显式切换 adapter 均 409 且不杀进程（R1）。"""
    raw_target = req.target.strip()
    requested_target = remote_playground.validate_alias(raw_target) if raw_target else None
    current_target, _ = _remote_fields(_active_remote_meta(root, active))
    if requested_target != current_target:
        return _problem_with_extra(
            request,
            409,
            "当前已有不同目标的试聊服务在运行，请先停止后再切换目标",
            {
                "code": EXIT_CONCURRENT,
                "current_target": current_target,
                "requested_target": requested_target,
                "job_id": active.id,
                "hint": "请先调用 /playground/stop 停止当前试聊服务，再使用目标 target 重新启动",
            },
        )
    proj_dir = root / "projects" / name
    port = _job_port(active)
    health = _probe_serve_health(port) if port is not None else None
    requested = _resolve_adapter_path(proj_dir, req.adapter) if req.adapter.strip() else None
    current = _active_serve_adapter(proj_dir, active, health) if requested is not None else None
    if not req.adapter.strip() or requested == current:
        return JSONResponse(
            status_code=200,
            content=_active_start_payload(root, name, active, replayed=False, health=health),
        )
    return _problem_with_extra(
        request,
        409,
        "当前已有不同版本的试聊服务在运行，请先停止后再切换版本",
        {
            "code": EXIT_CONCURRENT,
            "current_adapter": current,
            "requested_adapter": requested,
            "job_id": active.id,
            "hint": "请先调用 /playground/stop 停止当前试聊服务，再使用目标 adapter 重新启动",
        },
    )


def _launch_remote_serve_job(
    root: Path, name: str, proj_dir: Path, req: PlaygroundStartRequest
) -> tuple[jobs.Job, int, str | None, dict[str, Any]]:
    target_alias = remote_playground.validate_alias(req.target.strip())
    try:
        runner.reject_concurrent(root, name)
    except FtwError as exc:
        if exc.code == EXIT_CONCURRENT:
            raise _ConcurrentConflict(exc, jobs.running_job(root, name)) from exc
        raise
    adapter_path = _resolve_adapter_path(proj_dir, req.adapter)
    local_port = _pick_free_port()
    opts = remote_playground.RemotePlaygroundOptions(
        target_alias=target_alias,
        adapter_path=adapter_path,
        idle_timeout_s=req.idle_timeout_s,
        local_port=local_port,
        remote_port=0,
    )
    try:
        job, meta = remote_playground.start_remote_playground(root, name, proj_dir, opts)
    except FtwError as exc:
        if exc.code == EXIT_CONCURRENT:
            raise _ConcurrentConflict(exc, None) from exc
        raise
    return job, local_port, adapter_path, meta


def _launch_serve_job(
    root: Path, name: str, proj_dir: Path, req: PlaygroundStartRequest
) -> tuple[jobs.Job, int, str | None]:
    try:
        runner.reject_concurrent(root, name)
    except FtwError as exc:
        if exc.code == EXIT_CONCURRENT:
            raise _ConcurrentConflict(exc, jobs.running_job(root, name)) from exc
        raise
    try:
        with locks.acquire(root, _playground_lock_names(proj_dir, name)):
            pass
    except FtwError as exc:
        if exc.code == EXIT_CONCURRENT:
            raise _ConcurrentConflict(exc, _find_lock_blocker(root, name, exc.message)) from exc
        raise
    adapter_path = _resolve_adapter_path(proj_dir, req.adapter)
    port = _pick_free_port()
    kind, base_command, base_argv = runner.describe_serve(proj_dir, port=port)
    argv = [*base_argv, "--idle-timeout", str(req.idle_timeout_s)]
    command = f"{base_command} --idle-timeout {req.idle_timeout_s}"
    if req.adapter.strip() and adapter_path:
        argv.extend(["--adapter", adapter_path])
        command += f" --adapter {adapter_path}"
    try:
        job = service.start_detached(root, name, kind, command, argv=argv, port=port)
    except FtwError as exc:
        if exc.code == EXIT_CONCURRENT:
            raise _ConcurrentConflict(exc, _find_lock_blocker(root, name, exc.message)) from exc
        raise
    return job, port, adapter_path


def _normalize_messages(
    items: list[PlaygroundMessage] | None, label: str
) -> list[dict[str, str]]:
    if not items:
        return []
    cleaned: list[dict[str, str]] = []
    has_user = False
    for item in items:
        text = item.content.strip()
        if not text:
            raise FtwError(f"{label} 中存在空白消息内容", code=EXIT_CONFIG)
        if item.role == "user":
            has_user = True
        cleaned.append({"role": item.role, "content": text})
    if not has_user:
        raise FtwError(f"{label} 至少需要包含一条 user 消息", code=EXIT_CONFIG)
    return cleaned


def _prepend_system(msgs: list[dict[str, str]], system_text: str) -> list[dict[str, str]]:
    if not msgs or not system_text or any(m["role"] == "system" for m in msgs):
        return msgs
    if len(msgs) >= MAX_COMPARE_MESSAGES:
        raise FtwError(
            f"拼接 system 消息后消息数超过上限 {MAX_COMPARE_MESSAGES}",
            code=EXIT_CONFIG,
        )
    return [{"role": "system", "content": system_text}, *msgs]


def _resolve_compare_plan(payload: PlaygroundCompareRequest) -> _ComparePlan:
    system_text = payload.system.strip()
    prompt_text = payload.prompt.strip()
    shared = _normalize_messages(payload.messages, "messages")
    if not shared and prompt_text:
        shared = [{"role": "user", "content": prompt_text}]
    shared = _prepend_system(shared, system_text)
    base_explicit = _normalize_messages(payload.base_messages, "base_messages")
    tuned_explicit = _normalize_messages(payload.finetuned_messages, "finetuned_messages")
    # 两路历史严格隔离：缺省时仅回退共享 messages/prompt，绝不引用另一路的助手回复。
    base_msgs = _prepend_system(base_explicit, system_text) if base_explicit else list(shared)
    tuned_msgs = _prepend_system(tuned_explicit, system_text) if tuned_explicit else list(shared)
    if not base_msgs and not tuned_msgs:
        raise FtwError(
            "prompt、messages、base_messages、finetuned_messages 不能全部为空",
            code=EXIT_CONFIG,
        )
    display_prompt = prompt_text
    if not display_prompt:
        source = base_msgs or tuned_msgs
        for msg in reversed(source):
            if msg["role"] == "user":
                display_prompt = msg["content"]
                break
    return _ComparePlan(display_prompt, base_msgs, tuned_msgs)


def _parse_completion_json(data: Any, default_mode: str) -> tuple[str, str]:
    answer = ""
    choices = data.get("choices") if isinstance(data, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict):
            answer = str(message.get("content") or "")
    mode = str(data.get("mode") or default_mode) if isinstance(data, dict) else default_mode
    return answer, mode


def _call_completion(client: httpx.Client, req: _LaneRequest) -> dict[str, Any]:
    started = time.monotonic()
    resp = client.post(
        f"{req.base_url}/v1/chat/completions",
        json={
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "use_adapter": req.use_adapter,
        },
    )
    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    if resp.status_code != 200:
        raise FtwError(
            f"本地推理服务返回错误（HTTP {resp.status_code}）",
            code=EXIT_RUNTIME,
            hint="查看 Playground 任务日志排查推理错误",
        )
    try:
        data = resp.json()
    except ValueError as exc:
        raise FtwError("本地推理服务返回了非法 JSON", code=EXIT_RUNTIME) from exc
    default_mode = "finetuned" if req.use_adapter else "base"
    answer, mode = _parse_completion_json(data, default_mode)
    return {"answer": answer, "mode": mode, "latency_ms": latency_ms}


def _lane_error(root: Path, lane: str, message: str) -> str:
    return sse_frame({"type": "lane_error", "lane": lane, "message": scrub(root, message)})


def _consume_upstream_sse(
    root: Path, resp: httpx.Response, req: _LaneRequest, started: float
) -> Iterator[str]:
    mode = "finetuned" if req.use_adapter else "base"
    saw_done = False
    for line in resp.iter_lines():
        text = line.strip()
        if not text.startswith("data:"):
            continue
        raw = text[5:].strip()
        if raw == "[DONE]":
            saw_done = True
            break
        try:
            data = json.loads(raw)
        except ValueError:
            yield _lane_error(root, req.lane, "本地推理服务返回了非法流式事件")
            return
        if not isinstance(data, dict):
            continue
        if "error" in data:
            err = data["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            yield _lane_error(root, req.lane, str(msg or "本地推理服务生成失败"))
            return
        if isinstance(data.get("mode"), str) and data["mode"]:
            mode = data["mode"]
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
            piece = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(piece, str) and piece:
                yield sse_frame({"type": "delta", "lane": req.lane, "text": piece})
    if not saw_done:
        yield _lane_error(root, req.lane, "上游流意外中断（未收到完成标记）")
        return
    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    yield sse_frame({"type": "lane_done", "lane": req.lane, "mode": mode, "latency_ms": latency_ms})


def _consume_upstream_json(
    root: Path, resp: httpx.Response, req: _LaneRequest, started: float
) -> Iterator[str]:
    resp.read()
    try:
        data = resp.json()
    except ValueError:
        yield _lane_error(root, req.lane, "本地推理服务返回了非法 JSON")
        return
    default_mode = "finetuned" if req.use_adapter else "base"
    answer, mode = _parse_completion_json(data, default_mode)
    if answer:
        yield sse_frame({"type": "delta", "lane": req.lane, "text": answer})
    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    yield sse_frame({"type": "lane_done", "lane": req.lane, "mode": mode, "latency_ms": latency_ms})


def _stream_lane(root: Path, client: httpx.Client, req: _LaneRequest) -> Iterator[str]:
    started = time.monotonic()
    yield sse_frame({"type": "lane_start", "lane": req.lane})
    try:
        with client.stream(
            "POST",
            f"{req.base_url}/v1/chat/completions",
            json={
                "messages": req.messages,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "use_adapter": req.use_adapter,
                "stream": True,
            },
        ) as resp:
            if 300 <= resp.status_code < 400:
                yield _lane_error(
                    root, req.lane, f"本地推理服务返回意外重定向（HTTP {resp.status_code}）"
                )
                return
            if resp.status_code != 200:
                yield _lane_error(
                    root, req.lane, f"本地推理服务返回错误（HTTP {resp.status_code}）"
                )
                return
            content_type = resp.headers.get("content-type", "").lower()
            if "text/event-stream" in content_type:
                yield from _consume_upstream_sse(root, resp, req, started)
            else:
                yield from _consume_upstream_json(root, resp, req, started)
    except (httpx.HTTPError, ValueError):
        yield _lane_error(root, req.lane, "调用本地试聊服务失败，请确认服务仍在运行并已就绪")


def _extract_test_sample(row: Any) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    last_assistant_idx = -1
    for idx, msg in enumerate(messages):
        if (
            isinstance(msg, dict)
            and msg.get("role") == "assistant"
            and isinstance(msg.get("content"), str)
            and msg["content"].strip()
        ):
            last_assistant_idx = idx
    if last_assistant_idx < 0:
        return None
    prompt_messages: list[dict[str, str]] = []
    last_user = ""
    turns = 0
    for msg in messages[:last_assistant_idx]:
        if not isinstance(msg, dict):
            continue
        role, content = msg.get("role"), msg.get("content")
        if role not in VALID_MESSAGE_ROLES or not isinstance(content, str) or not content.strip():
            continue
        cleaned = content.strip()
        prompt_messages.append({"role": role, "content": cleaned})
        if role == "user":
            last_user = cleaned
            turns += 1
    if not last_user:
        return None
    return {
        "prompt": last_user,
        "gold": str(messages[last_assistant_idx]["content"]).strip(),
        "messages": prompt_messages,
        "turns": turns,
    }


def _pick_test_sample(test_path: Path) -> dict[str, Any] | None:
    chosen: dict[str, Any] | None = None
    seen = 0
    bytes_read = 0
    with test_path.open("rb") as handle:
        while bytes_read < MAX_TEST_SAMPLE_BYTES:
            raw_line = handle.readline(MAX_TEST_SAMPLE_BYTES - bytes_read + 1)
            if not raw_line:
                break
            bytes_read += len(raw_line)
            if bytes_read > MAX_TEST_SAMPLE_BYTES:
                break
            stripped = raw_line.decode("utf-8", errors="replace").strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError:
                continue
            sample = _extract_test_sample(parsed)
            if sample is None:
                continue
            seen += 1
            if random.randrange(seen) == 0:
                chosen = sample
    return chosen


def _start_response_body(
    name: str, job: jobs.Job, port: int, adapter_path: str | None, idle_timeout_s: int
) -> dict[str, Any]:
    return {
        "running": True,
        "ready": False,
        "job_id": job.id,
        "port": port,
        "adapter_path": adapter_path,
        "idle_timeout_s": idle_timeout_s,
        "replayed": False,
        "cli": f"ftflow serve {name} --port {port} --detach",
        "target": None,
        "remote_job_id": None,
    }


def _reconcile_active_serve(root: Path, name: str) -> tuple[jobs.Job | None, dict[str, Any] | None]:
    active = _active_serve_job(root, name)
    if active is None:
        return None, None
    if _active_remote_meta(root, active) is None:
        return active, None
    meta = remote_playground.reconcile_remote_playground(root, active.id)
    return (active, meta) if meta is not None else (None, None)


def _handle_start(
    root: Path, name: str, request: Request, payload: PlaygroundStartRequest | None
) -> JSONResponse:
    try:
        proj_dir = _safe_project_dir(root, name)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    req = payload or PlaygroundStartRequest()
    key = idempotency_key(request)
    scope = f"playground:start:{name}"
    fingerprint = jobs.request_fingerprint(req.model_dump())
    found, bound_job_id = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
    if found and bound_job_id is not None:
        existing = jobs.get_project_job(root, name, bound_job_id)
        if existing is not None:
            content = _active_start_payload(root, name, existing, replayed=True)
            return JSONResponse(status_code=200, content=content)
    active, _ = _reconcile_active_serve(root, name)
    if active is not None:
        try:
            return _check_active_start(root, name, active, req, request)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    is_remote = bool(req.target.strip())
    try:
        if is_remote:
            job, port, adapter_path, meta = _launch_remote_serve_job(root, name, proj_dir, req)
        else:
            job, port, adapter_path = _launch_serve_job(root, name, proj_dir, req)
            meta = None
    except _ConcurrentConflict as conflict:
        jobs.idempotency_release(root, scope, key)
        return _concurrent_problem_response(root, request, conflict.error, conflict.blocker)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        mapper = target_failure if is_remote else ftw_problem_response
        return mapper(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, job.id)
    body = _start_response_body(name, job, port, adapter_path, req.idle_timeout_s)
    if meta is not None:
        body["target"], body["remote_job_id"] = _remote_fields(meta)
    return JSONResponse(status_code=202, content=body)


def _inactive_status_payload(default_adapter: str | None) -> dict[str, Any]:
    return {
        "running": False,
        "ready": False,
        "job_id": None,
        "port": None,
        "model": None,
        "adapter": False,
        "adapter_path": default_adapter,
        "device": None,
        "idle_timeout_s": DEFAULT_IDLE_TIMEOUT_S,
        "target": None,
        "remote_job_id": None,
    }


def _handle_status(root: Path, name: str) -> dict[str, Any]:
    proj_dir = project_dir(root, name)
    active, meta = _reconcile_active_serve(root, name)
    default_adapter = runner.newest_adapter(proj_dir) or None
    if active is None:
        return _inactive_status_payload(default_adapter)
    target_alias, remote_job_id = _remote_fields(meta)
    port = _job_port(active)
    health = _probe_serve_health(port) if port is not None else None
    if health is None:
        return {
            "running": True,
            "ready": False,
            "job_id": active.id,
            "port": port,
            "model": None,
            "adapter": bool(default_adapter),
            "adapter_path": default_adapter,
            "device": None,
            "idle_timeout_s": _job_idle_timeout(active),
            "target": target_alias,
            "remote_job_id": remote_job_id,
        }
    idle_val = health.get("idle_timeout_s")
    idle_s = (
        int(idle_val) if isinstance(idle_val, int) and idle_val > 0 else _job_idle_timeout(active)
    )
    payload: dict[str, Any] = {
        "running": True,
        "ready": True,
        "job_id": active.id,
        "port": port,
        "model": health.get("model"),
        "adapter": bool(health.get("adapter")),
        "adapter_path": health.get("adapter_path") or default_adapter,
        "device": health.get("device"),
        "idle_timeout_s": idle_s,
        "target": target_alias,
        "remote_job_id": remote_job_id,
    }
    if port is not None:
        payload.update(_build_snippets(port))
    return payload


def _build_compare_lanes(
    base_url: str, plan: _ComparePlan, payload: PlaygroundCompareRequest, has_adapter: bool
) -> list[_LaneRequest]:
    lanes: list[_LaneRequest] = []
    if plan.base_messages:
        lanes.append(
            _LaneRequest(
                base_url, "base", plan.base_messages, False,
                payload.max_tokens, payload.temperature,
            )
        )
    if has_adapter and plan.finetuned_messages:
        lanes.append(
            _LaneRequest(
                base_url, "finetuned", plan.finetuned_messages, True,
                payload.max_tokens, payload.temperature,
            )
        )
    return lanes


def _stream_compare_events(
    root: Path, meta: dict[str, Any], lanes: list[_LaneRequest]
) -> Iterator[str]:
    yield sse_frame(meta)
    with httpx.Client(
        timeout=COMPARE_TIMEOUT_S, follow_redirects=False, trust_env=False
    ) as client:
        for lane_req in lanes:
            yield from _stream_lane(root, client, lane_req)
    yield sse_frame({"type": "done"})


def _prepare_compare(
    root: Path, name: str, payload: PlaygroundCompareRequest, request: Request
) -> tuple[_ComparePlan, str] | JSONResponse:
    project_dir(root, name)
    try:
        plan = _resolve_compare_plan(payload)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    active, _ = _reconcile_active_serve(root, name)
    port = _job_port(active) if active is not None else None
    if active is None or port is None:
        return problem_response(
            request, 409, "试聊服务尚未启动，请先调用 /playground/start 启动试聊"
        )
    return plan, f"http://{runner.SERVE_HOST}:{port}"


def _handle_compare_stream(
    root: Path, name: str, payload: PlaygroundCompareRequest, request: Request
) -> Any:
    prepared = _prepare_compare(root, name, payload, request)
    if isinstance(prepared, JSONResponse):
        return prepared
    plan, base_url = prepared
    health = _probe_stream_health(base_url)
    if health is None:
        return problem_response(request, 503, "试聊服务尚未就绪，请稍后重试")
    has_adapter = bool(health.get("adapter"))
    lanes = _build_compare_lanes(base_url, plan, payload, has_adapter)
    if not lanes:
        return problem_response(
            request, 422, "当前服务未加载 adapter，无法仅对比 finetuned_messages"
        )
    meta = {
        "type": "meta",
        "prompt": plan.prompt,
        "has_adapter": has_adapter,
        "device": health.get("device"),
    }
    return StreamingResponse(
        _stream_compare_events(root, meta, lanes),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


def _handle_compare(
    root: Path, name: str, payload: PlaygroundCompareRequest, request: Request
) -> JSONResponse:
    prepared = _prepare_compare(root, name, payload, request)
    if isinstance(prepared, JSONResponse):
        return prepared
    plan, base_url = prepared
    try:
        with httpx.Client(
            timeout=COMPARE_TIMEOUT_S, follow_redirects=False, trust_env=False
        ) as client:
            health_resp = client.get(f"{base_url}/health", timeout=HEALTH_TIMEOUT_S)
            health_data = _parse_health_response(health_resp)
            if health_data is None:
                return problem_response(request, 503, "试聊服务尚未就绪，请稍后重试")
            has_adapter = bool(health_data.get("adapter"))
            device = health_data.get("device")
            lanes = _build_compare_lanes(base_url, plan, payload, has_adapter)
            if not lanes:
                return problem_response(
                    request, 422, "当前服务未加载 adapter，无法仅对比 finetuned_messages"
                )
            results: dict[str, dict[str, Any] | None] = {"base": None, "finetuned": None}
            for lane_req in lanes:
                ans = _call_completion(client, lane_req)
                ans["mode"] = lane_req.lane
                results[lane_req.lane] = ans
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    except (httpx.HTTPError, ValueError):
        return problem_response(
            request, 502, "调用本地试聊服务失败，请确认服务仍在运行并已就绪"
        )
    return JSONResponse(
        status_code=200,
        content={
            "prompt": plan.prompt,
            "base": results["base"],
            "finetuned": results["finetuned"],
            "has_adapter": has_adapter,
            "device": device,
        },
    )


def _handle_test_sample(root: Path, name: str, request: Request) -> JSONResponse:
    try:
        proj_dir = _safe_project_dir(root, name)
        test_path = paths.assert_no_symlink_chain(proj_dir / TEST_SAMPLE_REL_PATH, proj_dir)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    if not test_path.is_file():
        return problem_response(request, 404, "未找到已校验测试集（datasets/validated/test.jsonl）")
    sample = _pick_test_sample(test_path)
    if sample is None:
        return problem_response(request, 404, "测试集中没有可用的对话样本")
    return JSONResponse(status_code=200, content=sample)


def _handle_stop(root: Path, name: str, request: Request) -> JSONResponse:
    project_dir(root, name)
    active = _active_serve_job(root, name)
    if active is None:
        return JSONResponse(
            status_code=200,
            content={"stopped": False, "job_id": None, "cli": None},
        )
    meta = _active_remote_meta(root, active)
    try:
        if meta is not None:
            remote_playground.stop_remote_playground(root, active.id)
        else:
            service.stop_job(root, active.id)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    return JSONResponse(
        status_code=200,
        content={"stopped": True, "job_id": active.id, "cli": f"ftflow stop {active.id}"},
    )


def build_router(ctx: AppContext) -> APIRouter:
    """装配在线试聊 Playground 路由（start/status/compare/stream/test-sample/stop）。"""
    root = ctx.root
    router = APIRouter()

    @router.post(f"{API_PREFIX}/projects/{{name}}/playground/start", status_code=202)
    def playground_start(
        name: str, request: Request, payload: PlaygroundStartRequest | None = None
    ) -> JSONResponse:
        return _handle_start(root, name, request, payload)

    @router.get(f"{API_PREFIX}/projects/{{name}}/playground/status")
    def playground_status(name: str) -> dict[str, Any]:
        return _handle_status(root, name)

    @router.post(f"{API_PREFIX}/projects/{{name}}/playground/compare")
    def playground_compare(
        name: str, payload: PlaygroundCompareRequest, request: Request
    ) -> JSONResponse:
        return _handle_compare(root, name, payload, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/playground/compare/stream")
    def playground_compare_stream(
        name: str, payload: PlaygroundCompareRequest, request: Request
    ) -> Any:
        return _handle_compare_stream(root, name, payload, request)

    @router.get(f"{API_PREFIX}/projects/{{name}}/playground/test-sample")
    def playground_test_sample(name: str, request: Request) -> JSONResponse:
        return _handle_test_sample(root, name, request)

    @router.post(f"{API_PREFIX}/projects/{{name}}/playground/stop")
    def playground_stop(name: str, request: Request) -> JSONResponse:
        return _handle_stop(root, name, request)

    return router

