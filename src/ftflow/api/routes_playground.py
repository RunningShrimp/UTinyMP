"""在线试聊 Playground 子路由（ADR-0022 §4）：启停托管推理服务、状态探活与基座/微调对比。"""

from __future__ import annotations

import platform
import socket
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ftflow.adapters import llamafactory
from ftflow.api.common import (
    API_PREFIX,
    MAX_JOBS,
    AppContext,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    problem_response,
    project_dir,
)
from ftflow.core import jobs, locks, runner
from ftflow.core.errors import EXIT_CONFIG, EXIT_RUNTIME, FtwError
from ftflow.supervisor import service

DEFAULT_IDLE_TIMEOUT_S = 900
MIN_IDLE_TIMEOUT_S = 60
MAX_IDLE_TIMEOUT_S = 7200
MAX_COMPARE_PROMPT_CHARS = 4000
MAX_COMPARE_SYSTEM_CHARS = 4000
HEALTH_TIMEOUT_S = 2.0
COMPARE_TIMEOUT_S = 60.0


class PlaygroundStartRequest(BaseModel):
    """启动在线试聊 Playground（ADR-0022 §4）。"""

    adapter: str = ""
    idle_timeout_s: int = Field(
        default=DEFAULT_IDLE_TIMEOUT_S,
        ge=MIN_IDLE_TIMEOUT_S,
        le=MAX_IDLE_TIMEOUT_S,
    )


class PlaygroundCompareRequest(BaseModel):
    """同屏对比基座（use_adapter=false）与微调后（use_adapter=true）回答。"""

    prompt: str = Field(min_length=1, max_length=MAX_COMPARE_PROMPT_CHARS)
    system: str = Field(default="", max_length=MAX_COMPARE_SYSTEM_CHARS)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


def _pick_free_port() -> int:
    """在本机回环地址上向内核申请一个临时空闲端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((runner.SERVE_HOST, 0))
        return int(sock.getsockname()[1])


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


def _job_idle_timeout(job: jobs.Job) -> int:
    if job.argv:
        argv = list(job.argv)
        for idx, item in enumerate(argv):
            if item == "--idle-timeout" and idx + 1 < len(argv):
                try:
                    return int(argv[idx + 1])
                except ValueError:
                    break
    parts = job.command.split()
    for idx, item in enumerate(parts):
        if item == "--idle-timeout" and idx + 1 < len(parts):
            try:
                return int(parts[idx + 1].removesuffix("（detached）"))
            except ValueError:
                break
    return DEFAULT_IDLE_TIMEOUT_S


def _probe_serve_health(port: int) -> dict[str, Any] | None:
    """探测本地回环试聊子进程 /health；连接失败视为启动中，绝不抛 500。"""
    url = f"http://{runner.SERVE_HOST}:{port}/health"
    try:
        resp = httpx.get(url, timeout=HEALTH_TIMEOUT_S)
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _resolve_adapter_path(proj_dir: Path, requested: str) -> str | None:
    cleaned = requested.strip()
    if not cleaned:
        return runner.newest_adapter(proj_dir) or None
    resolved = (proj_dir / cleaned).resolve()
    if not resolved.is_relative_to(proj_dir.resolve()):
        raise FtwError(
            f"adapter 路径越出工程目录：{cleaned}",
            code=EXIT_CONFIG,
            hint="adapter 必须是当前工程内的相对路径",
        )
    if not (resolved / "adapter_config.json").is_file():
        raise FtwError(
            f"adapter 目录不存在或缺少 adapter_config.json：{cleaned}",
            code=EXIT_CONFIG,
            hint="请确认训练已产出有效 adapter 目录",
        )
    return resolved.relative_to(proj_dir.resolve()).as_posix()


def _playground_lock_names(proj_dir: Path, name: str) -> tuple[str, ...]:
    """R6 锁协调：macOS MPS 仅持工程锁，Linux CUDA 同时检查 GPU 锁。"""
    resources = [runner.project_lock(name)]
    settings = runner.runtime_settings(proj_dir)
    if (
        settings.gpu != "none"
        and platform.system() != "Darwin"
        and llamafactory.has_gpu() is True
    ):
        resources.append(f"gpu-{settings.gpu}")
    return tuple(resources)


def _call_completion(
    client: httpx.Client,
    base_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    use_adapter: bool,
) -> dict[str, Any]:
    started = time.monotonic()
    resp = client.post(
        f"{base_url}/v1/chat/completions",
        json={
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "use_adapter": use_adapter,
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
    answer = ""
    choices = data.get("choices") if isinstance(data, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict):
            answer = str(message.get("content") or "")
    default_mode = "finetuned" if use_adapter else "base"
    mode = str(data.get("mode") or default_mode) if isinstance(data, dict) else default_mode
    return {"answer": answer, "mode": mode, "latency_ms": latency_ms}


def _active_start_payload(
    proj_dir: Path,
    name: str,
    job: jobs.Job,
    *,
    replayed: bool,
) -> dict[str, Any]:
    port = _job_port(job)
    health = _probe_serve_health(port) if port is not None else None
    adapter_path = (
        health.get("adapter_path")
        if isinstance(health, dict) and health.get("adapter_path")
        else (runner.newest_adapter(proj_dir) or None)
    )
    idle_timeout = (
        int(health["idle_timeout_s"])
        if isinstance(health, dict) and isinstance(health.get("idle_timeout_s"), int)
        else _job_idle_timeout(job)
    )
    return {
        "running": job.status == "running",
        "ready": job.status == "running" and health is not None,
        "job_id": job.id,
        "port": port,
        "adapter_path": adapter_path,
        "idle_timeout_s": idle_timeout,
        "replayed": replayed,
        "cli": f"ftflow serve {name} --port {port} --detach" if port is not None else None,
    }


def build_router(ctx: AppContext) -> APIRouter:
    """装配在线试聊 Playground 路由（start / status / compare / stop）。"""
    root = ctx.root
    router = APIRouter()

    @router.post(f"{API_PREFIX}/projects/{{name}}/playground/start", status_code=202)
    def playground_start(
        name: str,
        request: Request,
        payload: PlaygroundStartRequest | None = None,
    ) -> JSONResponse:
        proj_dir = project_dir(root, name)
        req = payload or PlaygroundStartRequest()
        key = idempotency_key(request)
        scope = f"playground:start:{name}"
        fingerprint = jobs.request_fingerprint(req.model_dump())
        found, bound_job_id = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and bound_job_id is not None:
            existing = jobs.get_project_job(root, name, bound_job_id)
            if existing is not None:
                return JSONResponse(
                    status_code=200,
                    content=_active_start_payload(proj_dir, name, existing, replayed=True),
                )
        active = _active_serve_job(root, name)
        if active is not None:
            return JSONResponse(
                status_code=200,
                content=_active_start_payload(proj_dir, name, active, replayed=False),
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            runner.reject_concurrent(root, name)
            with locks.acquire(root, _playground_lock_names(proj_dir, name)):
                pass
            adapter_path = _resolve_adapter_path(proj_dir, req.adapter)
            port = _pick_free_port()
            kind, base_command, base_argv = runner.describe_serve(proj_dir, port=port)
            argv = [*base_argv, "--idle-timeout", str(req.idle_timeout_s)]
            command = f"{base_command} --idle-timeout {req.idle_timeout_s}"
            if req.adapter.strip() and adapter_path:
                argv.extend(["--adapter", adapter_path])
                command += f" --adapter {adapter_path}"
            job = service.start_detached(root, name, kind, command, argv=argv, port=port)
        except FtwError as exc:
            jobs.idempotency_release(root, scope, key)
            return ftw_problem_response(root, request, exc)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, job.id)
        return JSONResponse(
            status_code=202,
            content={
                "running": True,
                "ready": False,
                "job_id": job.id,
                "port": port,
                "adapter_path": adapter_path,
                "idle_timeout_s": req.idle_timeout_s,
                "replayed": False,
                "cli": f"ftflow serve {name} --port {port} --detach",
            },
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/playground/status")
    def playground_status(name: str) -> dict[str, Any]:
        proj_dir = project_dir(root, name)
        active = _active_serve_job(root, name)
        default_adapter = runner.newest_adapter(proj_dir) or None
        if active is None:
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
            }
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
            }
        idle_val = health.get("idle_timeout_s")
        idle_s = (
            int(idle_val)
            if isinstance(idle_val, int) and idle_val > 0
            else _job_idle_timeout(active)
        )
        return {
            "running": True,
            "ready": True,
            "job_id": active.id,
            "port": port,
            "model": health.get("model"),
            "adapter": bool(health.get("adapter")),
            "adapter_path": health.get("adapter_path") or default_adapter,
            "device": health.get("device"),
            "idle_timeout_s": idle_s,
        }

    @router.post(f"{API_PREFIX}/projects/{{name}}/playground/compare")
    def playground_compare(
        name: str, payload: PlaygroundCompareRequest, request: Request
    ) -> JSONResponse:
        project_dir(root, name)
        prompt_text = payload.prompt.strip()
        if not prompt_text:
            raise HTTPException(status_code=422, detail="prompt 不能为空")
        active = _active_serve_job(root, name)
        port = _job_port(active) if active is not None else None
        if active is None or port is None:
            return problem_response(
                request,
                409,
                "试聊服务尚未启动，请先调用 /playground/start 启动试聊",
            )
        messages: list[dict[str, str]] = []
        if payload.system.strip():
            messages.append({"role": "system", "content": payload.system.strip()})
        messages.append({"role": "user", "content": prompt_text})

        base_url = f"http://{runner.SERVE_HOST}:{port}"
        try:
            with httpx.Client(timeout=COMPARE_TIMEOUT_S) as client:
                health_resp = client.get(f"{base_url}/health", timeout=HEALTH_TIMEOUT_S)
                if health_resp.status_code != 200:
                    return problem_response(
                        request, 503, "试聊服务尚未就绪，请稍后重试"
                    )
                health_data = health_resp.json()
                has_adapter = bool(
                    isinstance(health_data, dict) and health_data.get("adapter")
                )
                device = (
                    health_data.get("device") if isinstance(health_data, dict) else None
                )
                base_answer = _call_completion(
                    client,
                    base_url,
                    messages,
                    max_tokens=payload.max_tokens,
                    temperature=payload.temperature,
                    use_adapter=False,
                )
                base_answer["mode"] = "base"
                finetuned_answer: dict[str, Any] | None = None
                if has_adapter:
                    finetuned_answer = _call_completion(
                        client,
                        base_url,
                        messages,
                        max_tokens=payload.max_tokens,
                        temperature=payload.temperature,
                        use_adapter=True,
                    )
                    finetuned_answer["mode"] = "finetuned"
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        except (httpx.HTTPError, ValueError):
            return problem_response(
                request, 502, "调用本地试聊服务失败，请确认服务仍在运行并已就绪"
            )
        return JSONResponse(
            status_code=200,
            content={
                "prompt": prompt_text,
                "base": base_answer,
                "finetuned": finetuned_answer,
                "has_adapter": has_adapter,
                "device": device,
            },
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/playground/stop")
    def playground_stop(name: str, request: Request) -> JSONResponse:
        project_dir(root, name)
        active = _active_serve_job(root, name)
        if active is None:
            return JSONResponse(
                status_code=200,
                content={"stopped": False, "job_id": None, "cli": None},
            )
        try:
            service.stop_job(root, active.id)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return JSONResponse(
            status_code=200,
            content={
                "stopped": True,
                "job_id": active.id,
                "cli": f"ftflow stop {active.id}",
            },
        )

    return router
