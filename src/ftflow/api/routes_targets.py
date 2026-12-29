"""远程目标子路由（M7 远程页 / M3-A 云卡向导）：登记、解析、公钥引导、探测与部署。"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, SecretStr, field_validator

from ftflow.api.common import (
    API_PREFIX,
    PROBLEM_MEDIA_TYPE,
    TARGET_ALIAS_PATTERN,
    TARGET_ALIAS_RE,
    AppContext,
    FtwHTTPException,
    conflict_problem,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    problem_body,
    problem_response,
    project_dir,
    scrub,
    scrub_obj,
    target_failure,
)
from ftflow.core import hardware, jobs, paths, runtime_plan
from ftflow.core.errors import (
    ERROR_APPROVAL_REQUIRED,
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_RUNTIME,
    FtwError,
    IdempotencyConflictError,
)
from ftflow.core.spec import Strict
from ftflow.deploy import cloud_providers, dispatch, remote

TARGET_USER_PATTERN = r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,31}$"
_TARGET_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.:-]{0,252}$")
MAX_HOST_CHARS = 253
MAX_KEY_CHARS = 4096
MAX_SSH_COMMAND_CHARS = 1024
MAX_PASSWORD_CHARS = 1024
DEFAULT_PORT = 22
MIN_PORT = 1
MAX_PORT = 65535
MAX_AGENT_PORT = 65535
_FORBIDDEN_SECRET_CHARS = ("\r", "\n", "\x00")
_HTTP_ERROR_THRESHOLD = 400

# 同一别名的部署与公钥引导串行：双击不会起两个安装/引导进程，也不会抢同一个端口。
_TARGET_LOCKS: dict[str, threading.Lock] = {}
_TARGET_LOCKS_GUARD = threading.Lock()


def _target_lock(alias: str) -> threading.Lock:
    with _TARGET_LOCKS_GUARD:
        return _TARGET_LOCKS.setdefault(alias, threading.Lock())


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


@dataclass(frozen=True)
class _TargetIdemSpec:
    scope: str
    payload: dict[str, Any]
    status_code: int


class TargetAddRequest(BaseModel):
    """登记一台远端主机；别名只允许字母数字与 ._-，字段口径与 deploy.remote 一致。"""

    alias: str = Field(pattern=TARGET_ALIAS_PATTERN)
    host: str = Field(min_length=1, max_length=MAX_HOST_CHARS)
    user: str = Field(default=remote.DEFAULT_USER, pattern=TARGET_USER_PATTERN)
    port: int = Field(default=DEFAULT_PORT, ge=MIN_PORT, le=MAX_PORT)
    key: str | None = Field(default=None, max_length=MAX_KEY_CHARS)

    @field_validator("host")
    @classmethod
    def _validate_host(cls, value: str) -> str:
        if not value or _has_control_chars(value) or not _TARGET_HOST_RE.fullmatch(value):
            raise ValueError("host 须以字母或数字开头（仅接受无方括号 IPv6），不含空白或控制字符")
        return value

    @field_validator("user")
    @classmethod
    def _validate_user(cls, value: str) -> str:
        if _has_control_chars(value):
            raise ValueError("user 不能含控制字符")
        return value

    @field_validator("key")
    @classmethod
    def _validate_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if (
            not value
            or not value.strip()
            or value.startswith("-")
            or _has_control_chars(value)
            or ".." in Path(value).parts
        ):
            raise ValueError("key 路径非法：不能以 - 开头，不能含控制字符或 .. 路径段")
        return value


class TargetParseRequest(BaseModel):
    """解析粘贴的标准 SSH 连接命令。"""

    command: str = Field(min_length=1, max_length=MAX_SSH_COMMAND_CHARS)


class TargetBootstrapKeyRequest(BaseModel):
    """一次性密码引导公钥；密码以 SecretStr 接收且校验错误绝不回显原值。"""

    password: SecretStr = Field(min_length=1, max_length=MAX_PASSWORD_CHARS)
    accept_new_host_key: bool = False

    @field_validator("password")
    @classmethod
    def _validate_password(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        try:
            if not raw or any(ch in raw for ch in _FORBIDDEN_SECRET_CHARS):
                raise ValueError("密码不能为空且不能包含换行或空字符")
        finally:
            del raw
        return value


class TargetTestRequest(BaseModel):
    """首次连一台机器要人确认指纹；确认后本次探测才接受新指纹。"""

    accept_new_host_key: bool = False


class TargetDeployRequest(BaseModel):
    """装/升级远端 agent；unit=auto 时由目标机 systemd 与 linger 决定。"""

    python: str | None = Field(
        default=None, max_length=MAX_KEY_CHARS, pattern=r"^[A-Za-z0-9/._~-]+$"
    )
    port: int = Field(default=0, ge=0, le=MAX_AGENT_PORT)
    force: bool = False
    unit: str = Field(default="auto", pattern="^(auto|systemd|nohup)$")
    confirm_with_running_jobs: bool = False


def _public_target(alias: str, record: dict[str, Any]) -> dict[str, Any]:
    """登记记录 → 响应体：私钥路径只在存储里留，响应仅透出 has_key 布尔位（AGENTS §2.1 #1）。"""
    public = dict(record)
    has_key = bool(public.pop("key", None))
    return {"alias": alias, **public, "has_key": has_key}


def _load_target_hardware(alias: str) -> dict[str, Any] | None:
    try:
        profile = hardware.load_cached(alias)
    except (FtwError, OSError):
        return None
    return profile.model_dump() if profile is not None else None


def _target_row(alias: str, record: dict[str, Any], local_build: str) -> dict[str, Any]:
    public = _public_target(alias, record)
    public["hardware"] = _load_target_hardware(alias)
    public["drift"] = bool(public.get("build") and public.get("build") != local_build)
    return public


def _decode_cached(bound: str) -> dict[str, Any]:
    try:
        parsed = json.loads(bound)
    except ValueError as exc:
        raise FtwHTTPException(500, "缓存的幂等响应不可读") from exc
    if not isinstance(parsed, dict):
        raise FtwHTTPException(500, "缓存的幂等响应格式异常")
    return parsed


def _run_optional_idempotent(
    root: Path,
    request: Request,
    spec: _TargetIdemSpec,
    action: Callable[[], JSONResponse],
) -> JSONResponse:
    """仅当请求携带 Idempotency-Key 时启用幂等查重与绑定；省略头保持既有行为。"""
    if "idempotency-key" not in request.headers:
        return action()
    key = idempotency_key(request)
    fingerprint = jobs.request_fingerprint(spec.payload)
    found, bound = idempotent_lookup(root, spec.scope, key, fingerprint=fingerprint)
    if found and bound is not None:
        cached = scrub_obj(root, _decode_cached(bound))
        return JSONResponse(status_code=spec.status_code, content=cached)
    if found or not jobs.idempotency_claim(root, spec.scope, key, fingerprint=fingerprint):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        response = action()
        if response.status_code >= _HTTP_ERROR_THRESHOLD:
            jobs.idempotency_release(root, spec.scope, key)
            return response
        jobs.idempotency_bind(root, spec.scope, key, bytes(response.body).decode("utf-8"))
        return response
    except BaseException:
        jobs.idempotency_release(root, spec.scope, key)
        raise


def _scrub_secret_text(text: str, secret: str) -> str:
    return remote._scrub_secret(text, secret) if secret else text


def _scrub_secret_obj(value: Any, secret: str) -> Any:
    if isinstance(value, str):
        return _scrub_secret_text(value, secret)
    if isinstance(value, dict):
        return {key: _scrub_secret_obj(item, secret) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_secret_obj(item, secret) for item in value]
    return value


def _scrub_ftw_error(exc: FtwError, secret: str) -> FtwError:
    message = _scrub_secret_text(exc.message, secret)
    hint = _scrub_secret_text(exc.hint, secret) if exc.hint else None
    if isinstance(exc, remote.RemoteNotFound):
        # 保留 RemoteNotFound 子类，让 target_failure 仍能按类型映射为 404。
        cleaned = remote.RemoteNotFound.__new__(remote.RemoteNotFound)
        FtwError.__init__(cleaned, message, code=exc.code, hint=hint)
        return cleaned
    return FtwError(message, code=exc.code, hint=hint)


def _running_jobs_response(
    root: Path, request: Request, exc: remote.RunningJobsError
) -> JSONResponse:
    body = problem_body(
        409,
        scrub(root, str(exc)),
        request.url.path,
        type_uri=ERROR_APPROVAL_REQUIRED,
        code=exc.code,
    )
    if exc.hint:
        body["hint"] = scrub(root, exc.hint)
    body["running_jobs"] = exc.running_jobs
    return JSONResponse(status_code=409, content=body, media_type=PROBLEM_MEDIA_TYPE)


def _register_registry_routes(router: APIRouter, root: Path) -> None:
    @router.get(f"{API_PREFIX}/targets")
    def targets_list() -> dict[str, Any]:
        remotes = remote.list_remotes(root)
        local_build = remote.local_build()
        rows = [
            _target_row(alias, record, local_build)
            for alias, record in sorted(remotes.items())
        ]
        return {"targets": rows, "count": len(rows), "local_build": local_build}

    @router.post(f"{API_PREFIX}/targets", status_code=201)
    def targets_add(payload: TargetAddRequest, request: Request) -> JSONResponse:
        spec = _TargetIdemSpec(f"target:add:{payload.alias}", payload.model_dump(), status_code=201)

        def action() -> JSONResponse:
            try:
                record = remote.add_remote(
                    root, payload.alias, payload.host, payload.user, payload.port, payload.key
                )
            except FtwError as exc:
                status = 409 if "已存在" in str(exc) else 422
                return problem_response(request, status, scrub(root, str(exc)), code=exc.code)
            content = scrub_obj(root, _public_target(payload.alias, record))
            return JSONResponse(status_code=201, content=content)

        return _run_optional_idempotent(root, request, spec, action)

    @router.post(f"{API_PREFIX}/targets/parse")
    def targets_parse(payload: TargetParseRequest, request: Request) -> JSONResponse:
        try:
            parsed = remote.parse_ssh_command(payload.command)
        except FtwError as exc:
            hint = scrub(root, exc.hint) if exc.hint else None
            return problem_response(request, 422, scrub(root, str(exc)), code=exc.code, hint=hint)
        return JSONResponse(status_code=200, content=parsed)

    @router.delete(f"{API_PREFIX}/targets/{{alias}}")
    def targets_remove(alias: str, request: Request) -> JSONResponse:
        spec = _TargetIdemSpec(f"target:remove:{alias}", {"alias": alias}, status_code=200)

        def action() -> JSONResponse:
            try:
                remote.remove_remote(root, alias)
            except FtwError as exc:
                return problem_response(request, 404, scrub(root, str(exc)), code=exc.code)
            return JSONResponse(status_code=200, content={"alias": alias, "removed": True})

        return _run_optional_idempotent(root, request, spec, action)


def _register_probe_routes(router: APIRouter, root: Path) -> None:
    @router.post(f"{API_PREFIX}/targets/{{alias}}/test")
    def targets_test(
        alias: str, request: Request, payload: TargetTestRequest | None = None
    ) -> JSONResponse:
        """一次 ssh 往返：内核、Python、GPU 工具、容器引擎、磁盘与可选硬件画像。"""
        accept_new = bool(payload.accept_new_host_key) if payload else False
        try:
            remote.ensure_host_key(root, alias, accept_new=accept_new)
            result = remote.probe(root, alias, with_hardware=True)
        except FtwError as exc:
            return target_failure(root, request, exc)
        result["cli"] = f"ftflow target test {alias}"
        return JSONResponse(status_code=200, content=scrub_obj(root, result))

    @router.post(f"{API_PREFIX}/targets/{{alias}}/bootstrap-key")
    def targets_bootstrap_key(
        alias: str, payload: TargetBootstrapKeyRequest, request: Request
    ) -> JSONResponse:
        """一次性密码引导公钥；串行加锁且密码绝不入日志、响应或 jobs.db。"""
        secret = payload.password.get_secret_value()
        try:
            with _target_lock(alias):
                raw = remote.bootstrap_public_key(
                    root,
                    alias,
                    secret,
                    accept_new_host_key=payload.accept_new_host_key,
                )
            result = dict(raw)
            result.pop("key", None)
            result["cli"] = f"ftflow target test {alias}"
            cleaned = scrub_obj(root, _scrub_secret_obj(result, secret))
            return JSONResponse(status_code=200, content=cleaned)
        except FtwError as exc:
            return target_failure(root, request, _scrub_ftw_error(exc, secret))
        except Exception:
            return problem_response(request, 500, "公钥引导失败")
        finally:
            del secret


def _register_agent_routes(router: APIRouter, root: Path) -> None:
    @router.get(f"{API_PREFIX}/targets/{{alias}}/status")
    def targets_status(alias: str, request: Request) -> JSONResponse:
        try:
            payload = remote.status(root, alias)
        except FtwError as exc:
            return target_failure(root, request, exc)
        payload["cli"] = f"ftflow target status {alias}"
        return JSONResponse(status_code=200, content=scrub_obj(root, payload))

    @router.post(f"{API_PREFIX}/targets/{{alias}}/deploy", status_code=202)
    def targets_deploy(
        alias: str, payload: TargetDeployRequest, request: Request
    ) -> JSONResponse:
        """装/升级 agent 并自启；running_jobs > 0 时未确认则退 409/code=6。"""
        spec = _TargetIdemSpec(
            f"target:deploy:{alias}", payload.model_dump(), status_code=202
        )

        def action() -> JSONResponse:
            deploy_kwargs: dict[str, Any] = {
                "python": payload.python,
                "port": payload.port,
                "force": payload.force,
                "unit": payload.unit,
            }
            if payload.confirm_with_running_jobs:
                deploy_kwargs["confirm_with_running_jobs"] = True
            with _target_lock(alias):
                try:
                    result = dict(remote.deploy(root, alias, **deploy_kwargs))
                except remote.RunningJobsError as exc:
                    return _running_jobs_response(root, request, exc)
                except FtwError as exc:
                    return target_failure(root, request, exc)
            result["cli"] = f"ftflow target deploy {alias}"
            return JSONResponse(status_code=202, content=scrub_obj(root, result))

        return _run_optional_idempotent(root, request, spec, action)


def _plan_options_for_project(root: Path, project: str | None) -> runtime_plan.PlanOptions:
    """解析可选工程的运行规划选项；image 保持 Spec 原值以免遮蔽默认 GPU 镜像。"""
    if project is None:
        return runtime_plan.PlanOptions(requested_mode="auto")
    try:
        paths.assert_no_symlink_chain(root / "projects" / project / "project.yaml", root)
    except FtwError as exc:
        raise HTTPException(status_code=404, detail=f"工程不存在：{project}") from exc
    proj_dir = project_dir(root, project)
    return dispatch.plan_options_for_project(proj_dir)


def _register_runtime_plan_routes(router: APIRouter, root: Path) -> None:
    @router.get(f"{API_PREFIX}/targets/{{alias}}/runtime-plan")
    def target_runtime_plan(
        alias: str, request: Request, project: str | None = None
    ) -> JSONResponse:
        if not TARGET_ALIAS_RE.fullmatch(alias) or ".." in alias:
            return problem_response(request, 422, scrub(root, f"目标别名不合法：{alias}"))
        opts = _plan_options_for_project(root, project)
        try:
            remote.ensure_host_key(root, alias, accept_new=False)
            env = remote.probe_environment(root, alias)
        except FtwError as exc:
            return target_failure(root, request, exc)
        # 规划期 FtwError（CUDA < 11.8 退 10 / 无容器退 16）走全局表 422/503，不误翻 507。
        try:
            plan = runtime_plan.decide_execution_plan(env, opts)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        payload = {"environment": env.model_dump(), "plan": plan.model_dump()}
        return JSONResponse(status_code=200, content=scrub_obj(root, payload))

    @router.get(f"{API_PREFIX}/runtime/plan")
    def local_runtime_plan(request: Request, project: str | None = None) -> JSONResponse:
        opts = _plan_options_for_project(root, project)
        env = runtime_plan.collect_local_environment()
        try:
            plan = runtime_plan.decide_execution_plan(env, opts)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        payload = {"environment": env.model_dump(), "plan": plan.model_dump()}
        return JSONResponse(status_code=200, content=scrub_obj(root, payload))


CLOUD_AUDIT_REL_PATH = "agent/audit/_cloud/events.jsonl"
CLOUD_ACTOR_API = "api"


@dataclass(frozen=True)
class _CloudIdemSpec:
    scope: str
    payload: dict[str, Any]
    initial_status: int


class CloudProvisionRequest(cloud_providers.ProvisionPlanRequest):
    """云 GPU 开机请求：在预估参数上叠加 R4 显式确认字段。"""

    confirm: bool = False


class CloudConfirmRequest(Strict):
    """云 GPU 关机动作的 R4 显式确认体。"""

    confirm: bool = False


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _cloud_failure(root: Path, request: Request, exc: FtwError) -> JSONResponse:
    """云 GPU 错误映射：未知供应商→404、R4 未确认→409/code=6、配置/SSRF→400。"""
    if isinstance(exc, IdempotencyConflictError):
        return conflict_problem(root, request, exc)
    hint = scrub(root, exc.hint) if exc.hint else None
    detail = scrub(root, exc.message)
    if isinstance(exc, cloud_providers.UnknownProviderError):
        return problem_response(request, 404, detail, code=exc.code, hint=hint)
    if exc.code == EXIT_APPROVAL:
        return problem_response(
            request, 409, detail, type_uri=ERROR_APPROVAL_REQUIRED, code=exc.code, hint=hint
        )
    if exc.code == EXIT_CONFIG:
        return problem_response(request, 400, detail, code=exc.code, hint=hint)
    return ftw_problem_response(root, request, exc)


def _append_cloud_audit(root: Path, record: dict[str, Any]) -> str:
    """向工作区 agent/audit/_cloud/events.jsonl 追加脱敏审计行，拒绝软链链。"""
    audit_path = root / CLOUD_AUDIT_REL_PATH
    paths.assert_no_symlink_chain(audit_path, root)
    line = (json.dumps(scrub_obj(root, record), ensure_ascii=False) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        paths.assert_no_symlink_chain(audit_path, root)
        fd = os.open(audit_path, flags, 0o600)
        with os.fdopen(fd, "ab") as handle:
            handle.write(line)
            handle.flush()
    except OSError as exc:
        detail = exc.strerror or type(exc).__name__
        raise FtwError(f"写入云 GPU 审计日志失败：{detail}", code=EXIT_RUNTIME) from None
    return CLOUD_AUDIT_REL_PATH


def _run_required_idempotent(
    root: Path,
    request: Request,
    spec: _CloudIdemSpec,
    action: Callable[[], tuple[JSONResponse, bool]],
) -> JSONResponse:
    """强制校验 Idempotency-Key；首次按 initial_status 返回，重放返回 200 且 replayed=True。"""
    key = idempotency_key(request)
    fingerprint = jobs.request_fingerprint(spec.payload)
    found, bound = idempotent_lookup(root, spec.scope, key, fingerprint=fingerprint)
    if found and bound is not None:
        cached = scrub_obj(root, _decode_cached(bound))
        cached["replayed"] = True
        return JSONResponse(status_code=200, content=cached)
    if found or not jobs.idempotency_claim(root, spec.scope, key, fingerprint=fingerprint):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        response, release_on_error = action()
    except BaseException:
        jobs.idempotency_release(root, spec.scope, key)
        raise
    if response.status_code >= _HTTP_ERROR_THRESHOLD:
        # 仅当远端变更尚未派发成功时才释放幂等键，避免审计写入失败后重试造成二次扣费。
        if release_on_error:
            jobs.idempotency_release(root, spec.scope, key)
        return response
    # Fail-safe：动作已完成，bind 失败也绝不释放幂等键，防止客户端重试导致重复开机或停机。
    jobs.idempotency_bind(root, spec.scope, key, bytes(response.body).decode("utf-8"))
    return response


def _execute_cloud_provision(
    root: Path, provider: str, payload: CloudProvisionRequest, request: Request
) -> tuple[JSONResponse, bool]:
    dispatched = False
    try:
        adapter = cloud_providers.get_adapter(provider)
        plan_req = cloud_providers.ProvisionPlanRequest.model_validate(
            payload.model_dump(exclude={"confirm"})
        )
        plan = adapter.plan_provision(plan_req)
        if payload.confirm:
            # 付费开机前先验审计路径无软链，避免开机成功后才发现审计不可落盘。
            paths.assert_no_symlink_chain(root / CLOUD_AUDIT_REL_PATH, root)
        instance = adapter.provision(plan_req, confirm=payload.confirm)
        dispatched = True
        audit_ref = _append_cloud_audit(
            root,
            {
                "at": _utc_now_iso(),
                "action": "cloud.provision",
                "provider": provider.lower().strip(),
                "offer_id": plan_req.offer_id,
                "instance_id": instance.instance_id,
                "estimated_cost": str(plan.estimated_cost),
                "currency": plan.currency,
                "actor": CLOUD_ACTOR_API,
            },
        )
    except FtwError as exc:
        return _cloud_failure(root, request, exc), not dispatched
    body = {
        "ok": True,
        "replayed": False,
        "instance": instance.model_dump(mode="json"),
        "audit_ref": audit_ref,
    }
    return JSONResponse(status_code=201, content=scrub_obj(root, body)), False


def _execute_cloud_stop(
    root: Path, provider: str, instance_id: str, request: Request, *, confirm: bool
) -> tuple[JSONResponse, bool]:
    dispatched = False
    try:
        adapter = cloud_providers.get_adapter(provider)
        if confirm:
            paths.assert_no_symlink_chain(root / CLOUD_AUDIT_REL_PATH, root)
        instance = adapter.stop_instance(instance_id, confirm=confirm)
        dispatched = True
        audit_ref = _append_cloud_audit(
            root,
            {
                "at": _utc_now_iso(),
                "action": "cloud.stop",
                "provider": provider.lower().strip(),
                "offer_id": None,
                "instance_id": instance.instance_id,
                "estimated_cost": None,
                "currency": instance.currency,
                "actor": CLOUD_ACTOR_API,
            },
        )
    except FtwError as exc:
        return _cloud_failure(root, request, exc), not dispatched
    body = {
        "ok": True,
        "replayed": False,
        "instance": instance.model_dump(mode="json"),
        "audit_ref": audit_ref,
    }
    return JSONResponse(status_code=200, content=scrub_obj(root, body)), False


def _register_cloud_read_routes(router: APIRouter, root: Path) -> None:
    @router.get(f"{API_PREFIX}/cloud/providers")
    def cloud_providers_list() -> dict[str, Any]:
        return {"providers": cloud_providers.list_providers()}

    @router.get(f"{API_PREFIX}/cloud/providers/{{provider}}/offers")
    def cloud_offers_list(
        provider: str,
        request: Request,
        min_vram_gb: Annotated[float | None, Query(gt=0)] = None,
        min_reliability: Annotated[float, Query(ge=0.0, le=1.0)] = (
            cloud_providers.DEFAULT_MIN_RELIABILITY
        ),
        max_price_per_hour: Annotated[Decimal | None, Query(ge=0)] = None,
    ) -> JSONResponse:
        try:
            adapter = cloud_providers.get_adapter(provider)
            offers = adapter.list_offers(
                min_vram_gb=min_vram_gb,
                min_reliability=min_reliability,
                max_price_per_hour=max_price_per_hour,
            )
        except FtwError as exc:
            return _cloud_failure(root, request, exc)
        body = {
            "provider": provider.lower().strip(),
            "offers": [offer.model_dump(mode="json") for offer in offers],
        }
        return JSONResponse(status_code=200, content=scrub_obj(root, body))

    @router.post(f"{API_PREFIX}/cloud/providers/{{provider}}/plan")
    def cloud_provision_plan(
        provider: str, payload: cloud_providers.ProvisionPlanRequest, request: Request
    ) -> JSONResponse:
        try:
            plan = cloud_providers.get_adapter(provider).plan_provision(payload)
        except FtwError as exc:
            return _cloud_failure(root, request, exc)
        return JSONResponse(status_code=200, content=scrub_obj(root, plan.model_dump(mode="json")))


def _register_cloud_write_routes(router: APIRouter, root: Path) -> None:
    @router.post(f"{API_PREFIX}/cloud/providers/{{provider}}/provision", status_code=201)
    def cloud_provision(
        provider: str, payload: CloudProvisionRequest, request: Request
    ) -> JSONResponse:
        spec = _CloudIdemSpec(
            scope="cloud:provision",
            payload={
                "provider": provider.lower().strip(),
                "body": payload.model_dump(mode="json"),
            },
            initial_status=201,
        )
        return _run_required_idempotent(
            root,
            request,
            spec,
            lambda: _execute_cloud_provision(root, provider, payload, request),
        )

    @router.post(f"{API_PREFIX}/cloud/providers/{{provider}}/instances/{{instance_id}}/stop")
    def cloud_stop(
        provider: str,
        instance_id: str,
        request: Request,
        payload: CloudConfirmRequest | None = None,
    ) -> JSONResponse:
        confirm = bool(payload.confirm) if payload is not None else False
        spec = _CloudIdemSpec(
            scope="cloud:stop",
            payload={
                "provider": provider.lower().strip(),
                "instance_id": instance_id,
                "confirm": confirm,
            },
            initial_status=200,
        )
        return _run_required_idempotent(
            root,
            request,
            spec,
            lambda: _execute_cloud_stop(root, provider, instance_id, request, confirm=confirm),
        )


def _register_cloud_provider_routes(router: APIRouter, root: Path) -> None:
    """注册云 GPU FinOps 供应商路由。"""
    _register_cloud_read_routes(router, root)
    _register_cloud_write_routes(router, root)


def build_router(ctx: AppContext) -> APIRouter:
    """装配远程目标与云 GPU FinOps 路由。"""
    router = APIRouter()
    _register_registry_routes(router, ctx.root)
    _register_probe_routes(router, ctx.root)
    _register_agent_routes(router, ctx.root)
    _register_runtime_plan_routes(router, ctx.root)
    _register_cloud_provider_routes(router, ctx.root)
    return router
