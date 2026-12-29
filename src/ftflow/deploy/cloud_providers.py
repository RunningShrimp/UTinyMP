"""云 GPU 供应商轻量 FinOps 适配器（Runpod REST v1 / AutoDL / Vast.ai）。

仅依赖 Python 标准库、Pydantic 与 ftflow.core，严禁依赖 supervisor 或 agent。
所有出站请求经过严格的 HTTPS SSRF 白名单校验、禁重定向、响应大小封顶与 API Key 脱敏；
所有变更型动作（provision / stop）在检查 API Key 与发起 HTTP 请求前先执行 R4 审批门校验。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal, Protocol

from pydantic import Field, field_validator

from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_REMOTE_UNREACHABLE, FtwError
from ftflow.core.spec import Strict

Currency = Literal["USD", "CNY"]

MAX_RESPONSE_BYTES = 2 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MIN_RELIABILITY = 0.98
ERROR_SNIPPET_MAX_CHARS = 400
INSTANCE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_BEARER_RE = re.compile(r"(?i)(Bearer\s+)\S+")
_HOURS_QUANT = Decimal("0.0001")
_COST_QUANT = Decimal("0.0001")
_STORAGE_QUANT = Decimal("0.01")
_MINUTES_PER_HOUR = Decimal(60)
RUNPOD_STORAGE_USD_PER_GB_MONTH = Decimal("0.09")
AUTODL_NO_AUTO_SHUTDOWN_WARNING = (
    "AutoDL start_command 退出不会自动关机，已附带 remote_agent 空闲/超时自动关机策略"
)
_SCRUB_MASK = "***"
_MIN_PARTIAL_SCRUB_LEN = 4


class UnknownProviderError(FtwError):
    """未知云 GPU 供应商：API 边界按类型映射 404，不靠消息子串判断。"""


@dataclass(frozen=True)
class ProviderSpec:
    """单个云供应商的静态元信息与 SSRF 白名单配置。"""

    provider: str
    label: str
    currency: Currency
    default_base_url: str
    allowed_hosts: frozenset[str]
    api_key_env: str


PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "runpod": ProviderSpec(
        provider="runpod",
        label="Runpod",
        currency="USD",
        default_base_url="https://rest.runpod.io/v1",
        allowed_hosts=frozenset({"rest.runpod.io", "api.runpod.io"}),
        api_key_env="RUNPOD_API_KEY",
    ),
    "autodl": ProviderSpec(
        provider="autodl",
        label="AutoDL",
        currency="CNY",
        default_base_url="https://www.autodl.art/api/v1",
        allowed_hosts=frozenset({"www.autodl.art", "autodl.art"}),
        api_key_env="AUTODL_API_TOKEN",
    ),
    "vastai": ProviderSpec(
        provider="vastai",
        label="Vast.ai",
        currency="USD",
        default_base_url="https://console.vast.ai/api/v0",
        allowed_hosts=frozenset({"console.vast.ai"}),
        api_key_env="VASTAI_API_KEY",
    ),
}

PROVIDER_ALLOWED_HOSTS: dict[str, frozenset[str]] = {
    name: spec.allowed_hosts for name, spec in PROVIDER_SPECS.items()
}


@dataclass(frozen=True)
class HttpRequest:
    """有界 HTTP 请求对象（便于离线测试注入 transport）。"""

    method: str
    url: str
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class HttpResponse:
    """有界 HTTP 响应对象。"""

    status: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)


class HttpTransport(Protocol):
    """可注入 HTTP 传输协议。"""

    def __call__(self, request: HttpRequest) -> HttpResponse: ...


@dataclass(frozen=True)
class AdapterConfig:
    """适配器可选覆写参数（环境变量、测试传输、基准地址与时钟）。"""

    base_url: str | None = None
    env: Mapping[str, str] | None = None
    transport: HttpTransport | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    now_fn: Callable[[], datetime] | None = None


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _normalize_decimal(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("金额字段不接受布尔值")
    if isinstance(value, float):
        # 经 str 转换避免二进制浮点尾数直接进入 Decimal 计算。
        return Decimal(str(value))
    return value


def _to_decimal(value: Any, default: Decimal = Decimal("0")) -> Decimal:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise FtwError("供应商返回的金额字段格式非法", code=EXIT_REMOTE_UNREACHABLE)
    try:
        dec = Decimal(str(value)) if isinstance(value, float) else Decimal(value)
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise FtwError("供应商返回的金额字段格式非法", code=EXIT_REMOTE_UNREACHABLE) from exc
    if not dec.is_finite():
        raise FtwError("供应商返回的金额字段不是有限数", code=EXIT_REMOTE_UNREACHABLE)
    return dec


def _to_optional_float(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return num


def _to_optional_int(value: Any) -> int | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _scrub_key(text: str, api_key: str) -> str:
    """脱敏异常与响应文本中的 API Key（含 URL 编码形式与 Bearer 令牌）。"""
    cleaned = _BEARER_RE.sub(rf"\1{_SCRUB_MASK}", text)
    if api_key:
        cleaned = cleaned.replace(api_key, _SCRUB_MASK)
        stripped = api_key.strip()
        if len(stripped) >= _MIN_PARTIAL_SCRUB_LEN:
            cleaned = cleaned.replace(stripped, _SCRUB_MASK)
            quoted = urllib.parse.quote(stripped, safe="")
            if quoted != stripped:
                cleaned = cleaned.replace(quoted, _SCRUB_MASK)
    return cleaned


def _validate_provider_url(provider: str, url: str) -> str:
    """严格 SSRF 校验：强制 https、主机在白名单、禁 userinfo/控制字符/非 443 端口。"""
    allowed = PROVIDER_ALLOWED_HOSTS.get(provider)
    if allowed is None:
        raise UnknownProviderError(f"未知的云 GPU 供应商：{provider}", code=EXIT_CONFIG)
    if not isinstance(url, str) or not url or _has_control_chars(url) or "\\" in url:
        raise FtwError("云供应商 URL 非法或包含控制字符", code=EXIT_CONFIG)
    if any(ch.isspace() for ch in url):
        raise FtwError("云供应商 URL 不能包含空白字符", code=EXIT_CONFIG)
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise FtwError("云供应商 URL 必须使用 https 协议", code=EXIT_CONFIG)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise FtwError("云供应商 URL 禁止携带 userinfo 凭据", code=EXIT_CONFIG)
    try:
        port = parsed.port
    except ValueError as exc:
        raise FtwError("云供应商 URL 端口非法", code=EXIT_CONFIG) from exc
    if port not in (None, 443):
        raise FtwError("云供应商 URL 仅允许标准 443 端口", code=EXIT_CONFIG)
    host = (parsed.hostname or "").lower()
    if not host or host not in allowed:
        raise FtwError(f"云供应商 URL 主机不在白名单：{host or '<empty>'}", code=EXIT_CONFIG)
    return url


def _validate_instance_id(instance_id: str) -> str:
    """校验实例或报价 ID 安全字符集，防止 URL 路径注入与穿越。"""
    if not isinstance(instance_id, str) or not INSTANCE_ID_RE.fullmatch(instance_id):
        raise FtwError(
            "instance_id 仅允许 1–128 位字母、数字、点、下划线或连字符",
            code=EXIT_CONFIG,
        )
    if instance_id in {".", ".."} or ".." in instance_id:
        raise FtwError("instance_id 不允许包含路径穿越片段", code=EXIT_CONFIG)
    return instance_id


def _utc_rfc3339(dt: datetime) -> str:
    utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return utc_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """禁用 30x 自动跳转，防止服务端重定向绕过 SSRF 主机白名单。"""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"拒绝重定向：{msg}", headers, fp)


def _read_bounded(stream: Any) -> bytes:
    data = bytes(stream.read(MAX_RESPONSE_BYTES + 1))
    if len(data) > MAX_RESPONSE_BYTES:
        raise FtwError("云供应商响应体超过 2 MiB 上限", code=EXIT_REMOTE_UNREACHABLE)
    return data


def _default_urllib_transport(request: HttpRequest) -> HttpResponse:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(
        request.url,
        data=request.body,
        headers=dict(request.headers),
        method=request.method,
    )
    try:
        with opener.open(req, timeout=request.timeout_seconds) as resp:
            return HttpResponse(
                status=int(getattr(resp, "status", 200)),
                body=_read_bounded(resp),
                headers=dict(resp.headers.items()),
            )
    except urllib.error.HTTPError as exc:
        try:
            body = _read_bounded(exc) if exc.fp is not None else b""
        except FtwError:
            body = b""
        finally:
            exc.close()
        return HttpResponse(
            status=int(exc.code),
            body=body,
            headers=dict(exc.headers.items()) if exc.headers is not None else {},
        )


class CloudOffer(Strict):
    """标准化后的云 GPU 市场报价。"""

    provider: str
    offer_id: str
    gpu_name: str
    gpu_count: int = Field(ge=1)
    vram_gb: float = Field(gt=0, allow_inf_nan=False)
    price_per_hour: Decimal = Field(ge=0, allow_inf_nan=False)
    currency: Currency
    region: str
    reliability: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    interruptible: bool = False
    disk_gb: int | None = Field(default=None, ge=0)

    @field_validator("price_per_hour", mode="before")
    @classmethod
    def _coerce_price(cls, value: Any) -> Any:
        return _normalize_decimal(value)


class ProvisionPlanRequest(Strict):
    """开机预估与执行请求（R4 确认字段在 API 层叠加，避免模型污染）。"""

    offer_id: str = Field(min_length=1, max_length=128)
    gpu_name: str = ""
    price_per_hour: Decimal = Field(ge=0, allow_inf_nan=False)
    currency: Currency
    max_runtime_minutes: int = Field(default=120, ge=15, le=1440)
    disk_gb: int = Field(default=50, ge=10, le=2000)
    network_volume_id: str | None = None
    network_volume_gb: int = Field(default=0, ge=0, le=2000)
    idle_grace_minutes: int = Field(default=15, ge=0, le=240)
    image: str = ""

    @field_validator("price_per_hour", mode="before")
    @classmethod
    def _coerce_price(cls, value: Any) -> Any:
        return _normalize_decimal(value)

    @field_validator("offer_id")
    @classmethod
    def _check_offer_id(cls, value: str) -> str:
        if not value.strip() or _has_control_chars(value):
            raise ValueError("offer_id 不能为空且不能包含控制字符")
        return value


class ProvisionPlan(Strict):
    """开机前的干跑预估单：含费用估算、自动停机时间与关机策略。"""

    provider: str
    offer_id: str
    gpu_name: str
    max_runtime_minutes: int = Field(ge=15, le=1440)
    estimated_hours: Decimal = Field(ge=0, allow_inf_nan=False)
    estimated_cost: Decimal = Field(ge=0, allow_inf_nan=False)
    estimated_storage_monthly_usd: Decimal | None = None
    currency: Currency
    stop_at_iso: str | None = None
    remote_shutdown_policy: dict[str, Any] = Field(default_factory=dict)
    network_volume_id: str | None = None
    requires_approval: bool = True
    warnings: list[str] = Field(default_factory=list)


class CloudInstance(Strict):
    """供应商实例生命周期响应摘要。"""

    provider: str
    instance_id: str
    status: str
    ssh_host: str | None = None
    ssh_port: int | None = None
    ssh_user: str = "root"
    stop_at: str | None = None
    currency: Currency
    price_per_hour: Decimal | None = None

    @field_validator("price_per_hour", mode="before")
    @classmethod
    def _coerce_price(cls, value: Any) -> Any:
        return None if value is None else _normalize_decimal(value)


def _extract_offer_list(payload: Any, keys: tuple[str, ...]) -> list[Mapping[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, Mapping)]
    if isinstance(payload, Mapping):
        for key in keys:
            nested = payload.get(key)
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, Mapping)]
            if isinstance(nested, Mapping) and isinstance(nested.get("list"), list):
                return [item for item in nested["list"] if isinstance(item, Mapping)]
    return []


def _default_shutdown_policy(request: ProvisionPlanRequest) -> dict[str, Any]:
    return {
        "post_job_action": "shutdown_after_idle",
        "idle_grace_minutes": request.idle_grace_minutes,
        "max_runtime_minutes": request.max_runtime_minutes,
    }


def _extract_instance_field(data: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if data.get(key) is not None:
            return data[key]
    nested = data.get("data")
    if isinstance(nested, Mapping):
        for key in keys:
            if nested.get(key) is not None:
                return nested[key]
    return None


class BaseCloudAdapter:
    """三家云 GPU 适配器的共享基类（HTTP、校验、脱敏、R4 审批门与计划计算）。"""

    provider: str = ""

    def __init__(self, config: AdapterConfig | None = None) -> None:
        cfg = config if config is not None else AdapterConfig()
        spec = PROVIDER_SPECS[self.provider]
        self._spec = spec
        self._env: Mapping[str, str] = os.environ if cfg.env is None else cfg.env
        raw_base = cfg.base_url if cfg.base_url is not None else spec.default_base_url
        self._base_url = _validate_provider_url(self.provider, raw_base).rstrip("/")
        self._transport: HttpTransport = (
            _default_urllib_transport if cfg.transport is None else cfg.transport
        )
        self._timeout_seconds = cfg.timeout_seconds
        self._now_fn: Callable[[], datetime] = (
            (lambda: datetime.now(UTC)) if cfg.now_fn is None else cfg.now_fn
        )

    def _api_key(self) -> str:
        key = self._env.get(self._spec.api_key_env, "").strip()
        if not key:
            raise FtwError(
                f"缺少环境变量 {self._spec.api_key_env}，无法调用 {self._spec.label} API",
                code=EXIT_CONFIG,
                hint=f"请先配置 {self._spec.api_key_env} 后重试",
            )
        return key

    def _auth_headers(self, api_key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {api_key}"}

    def _require_confirmation(self, action: str, confirm: bool) -> None:
        # R4 fail-closed：必须在读取 API Key 与发起任何网络请求之前拦下。
        if not confirm:
            raise FtwError(
                f"云 GPU 动作 {action} 命中 R4 审批红线，需显式 confirm=True 才能执行",
                code=EXIT_APPROVAL,
                hint="请先调用 plan_provision 预览费用与自动关机策略，确认后再传 confirm=True",
            )

    def _build_plan(self, request: ProvisionPlanRequest) -> ProvisionPlan:
        if request.currency != self._spec.currency:
            raise FtwError(
                f"{self._spec.label} 仅支持 {self._spec.currency} 计价，收到 {request.currency}",
                code=EXIT_CONFIG,
                hint=f"请将 currency 改为 {self._spec.currency} 后重试",
            )
        minutes = Decimal(request.max_runtime_minutes)
        estimated_hours = (minutes / _MINUTES_PER_HOUR).quantize(
            _HOURS_QUANT, rounding=ROUND_HALF_UP
        )
        estimated_cost = (request.price_per_hour * minutes / _MINUTES_PER_HOUR).quantize(
            _COST_QUANT, rounding=ROUND_HALF_UP
        )
        stop_at_iso = _utc_rfc3339(
            self._now_fn() + timedelta(minutes=request.max_runtime_minutes)
        )
        return ProvisionPlan(
            provider=self.provider,
            offer_id=request.offer_id,
            gpu_name=request.gpu_name,
            max_runtime_minutes=request.max_runtime_minutes,
            estimated_hours=estimated_hours,
            estimated_cost=estimated_cost,
            currency=self._spec.currency,
            stop_at_iso=stop_at_iso,
            remote_shutdown_policy=_default_shutdown_policy(request),
            network_volume_id=request.network_volume_id,
            requires_approval=True,
            warnings=[],
        )

    def _filter_offers(
        self,
        offers: list[CloudOffer],
        *,
        min_vram_gb: float | None = None,
        min_reliability: float | None = None,
        max_price_per_hour: Decimal | None = None,
    ) -> list[CloudOffer]:
        strict_reliability = self.provider == "vastai"
        kept: list[CloudOffer] = []
        for offer in offers:
            if min_vram_gb is not None and offer.vram_gb < min_vram_gb:
                continue
            if max_price_per_hour is not None and offer.price_per_hour > max_price_per_hour:
                continue
            if min_reliability is not None:
                if offer.reliability is None:
                    if strict_reliability:
                        continue
                elif offer.reliability < min_reliability:
                    continue
            kept.append(offer)
        return kept

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        api_key = self._api_key()
        url = _validate_provider_url(self.provider, f"{self._base_url}{path}")
        req_headers: dict[str, str] = {"Accept": "application/json", **self._auth_headers(api_key)}
        if headers:
            req_headers.update(headers)
        body: bytes | None = None
        if payload is not None:
            req_headers["Content-Type"] = "application/json"
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            resp = self._transport(
                HttpRequest(
                    method=method,
                    url=url,
                    headers=req_headers,
                    body=body,
                    timeout_seconds=self._timeout_seconds,
                )
            )
        except FtwError as exc:
            raise FtwError(
                _scrub_key(exc.message, api_key),
                code=exc.code,
                hint=_scrub_key(exc.hint, api_key) if exc.hint else None,
            ) from None
        except Exception as exc:
            detail = _scrub_key(str(exc), api_key)
            raise FtwError(
                f"{self._spec.label} 请求失败：{detail}", code=EXIT_REMOTE_UNREACHABLE
            ) from None
        return self._decode_response(resp, api_key)

    def _decode_response(self, resp: HttpResponse, api_key: str) -> Any:
        if len(resp.body) > MAX_RESPONSE_BYTES:
            raise FtwError("云供应商响应体超过 2 MiB 上限", code=EXIT_REMOTE_UNREACHABLE)
        text = resp.body.decode("utf-8", errors="replace")
        if not (200 <= resp.status < 300):
            snippet = _scrub_key(text, api_key)[:ERROR_SNIPPET_MAX_CHARS]
            if 300 <= resp.status < 400:
                raise FtwError(
                    f"{self._spec.label} API 返回 HTTP {resp.status}（拒绝重定向）：{snippet}",
                    code=EXIT_REMOTE_UNREACHABLE,
                )
            raise FtwError(
                f"{self._spec.label} API 返回 HTTP {resp.status}：{snippet}",
                code=EXIT_REMOTE_UNREACHABLE,
            )
        if not text.strip():
            return {}
        try:
            return json.loads(text)
        except ValueError:
            snippet = _scrub_key(text, api_key)[:ERROR_SNIPPET_MAX_CHARS]
            raise FtwError(
                f"{self._spec.label} API 返回非 JSON 响应：{snippet}",
                code=EXIT_REMOTE_UNREACHABLE,
            ) from None

    def list_offers(
        self,
        *,
        min_vram_gb: float | None = None,
        min_reliability: float | None = None,
        max_price_per_hour: Decimal | None = None,
    ) -> list[CloudOffer]:
        raise NotImplementedError

    def plan_provision(self, request: ProvisionPlanRequest) -> ProvisionPlan:
        return self._build_plan(request)

    def provision(self, request: ProvisionPlanRequest, *, confirm: bool = False) -> CloudInstance:
        raise NotImplementedError

    def stop_instance(self, instance_id: str, *, confirm: bool = False) -> CloudInstance:
        raise NotImplementedError


class RunpodAdapter(BaseCloudAdapter):
    """Runpod REST 适配器：强制 stopAt、restarts=False 并核算网络卷月费。"""

    provider = "runpod"

    def list_offers(
        self,
        *,
        min_vram_gb: float | None = None,
        min_reliability: float | None = None,
        max_price_per_hour: Decimal | None = None,
    ) -> list[CloudOffer]:
        raw = self._request_json("GET", "/gpus")
        items = _extract_offer_list(raw, ("data", "gpus", "items"))
        offers = [self._parse_offer(item) for item in items]
        return self._filter_offers(
            offers,
            min_vram_gb=min_vram_gb,
            min_reliability=min_reliability,
            max_price_per_hour=max_price_per_hour,
        )

    def _parse_offer(self, item: Mapping[str, Any]) -> CloudOffer:
        offer_id = str(item.get("id") or item.get("gpuTypeId") or item.get("offer_id") or "")
        vram = _to_optional_float(item.get("memoryInGb") or item.get("vram_gb")) or 0.0
        price = _to_decimal(
            item.get("securePrice")
            if item.get("securePrice") is not None
            else item.get("communityPrice")
            if item.get("communityPrice") is not None
            else item.get("costPerHr")
            if item.get("costPerHr") is not None
            else item.get("price_per_hour")
        )
        return CloudOffer(
            provider=self.provider,
            offer_id=offer_id or "unknown",
            gpu_name=str(item.get("displayName") or item.get("gpuName") or offer_id or "unknown"),
            gpu_count=max(1, _to_optional_int(item.get("gpuCount") or item.get("gpu_count")) or 1),
            vram_gb=max(0.1, vram),
            price_per_hour=price,
            currency="USD",
            region=str(item.get("region") or item.get("dataCenterId") or "global"),
            reliability=_to_optional_float(item.get("reliability")),
            interruptible=bool(item.get("interruptible", False)),
            disk_gb=_to_optional_int(item.get("disk_gb") or item.get("containerDiskInGb")),
        )

    def plan_provision(self, request: ProvisionPlanRequest) -> ProvisionPlan:
        plan = self._build_plan(request)
        storage_cost: Decimal | None = None
        if request.network_volume_gb > 0:
            storage_cost = (
                Decimal(request.network_volume_gb) * RUNPOD_STORAGE_USD_PER_GB_MONTH
            ).quantize(_STORAGE_QUANT, rounding=ROUND_HALF_UP)
        policy = {**plan.remote_shutdown_policy, "restarts": False, "stop_at": plan.stop_at_iso}
        return plan.model_copy(
            update={
                "estimated_storage_monthly_usd": storage_cost,
                "remote_shutdown_policy": policy,
            }
        )

    def provision(self, request: ProvisionPlanRequest, *, confirm: bool = False) -> CloudInstance:
        self._require_confirmation("runpod.provision", confirm)
        plan = self.plan_provision(request)
        payload: dict[str, Any] = {
            "name": f"ftflow-{request.offer_id[:24]}",
            "gpuTypeIds": [request.offer_id],
            "gpuCount": 1,
            "containerDiskInGb": request.disk_gb,
            "stopAt": plan.stop_at_iso,
            "restarts": False,
        }
        if request.image:
            payload["imageName"] = request.image
        if request.network_volume_id:
            payload["networkVolumeId"] = request.network_volume_id
        data = self._request_json("POST", "/pods", payload=payload)
        mapping = data if isinstance(data, Mapping) else {}
        return CloudInstance(
            provider=self.provider,
            instance_id=_require_instance_id(
                self._spec.label, _extract_instance_field(mapping, "id", "podId")
            ),
            status=str(_extract_instance_field(mapping, "desiredStatus", "status") or "created"),
            ssh_host=_str_or_none(_extract_instance_field(mapping, "publicIp", "sshHost")),
            ssh_port=_to_optional_int(_extract_instance_field(mapping, "sshPort")),
            ssh_user=str(_extract_instance_field(mapping, "sshUser") or "root"),
            stop_at=_str_or_none(_extract_instance_field(mapping, "stopAt")) or plan.stop_at_iso,
            currency="USD",
            price_per_hour=request.price_per_hour,
        )

    def stop_instance(self, instance_id: str, *, confirm: bool = False) -> CloudInstance:
        self._require_confirmation("runpod.stop", confirm)
        safe_id = _validate_instance_id(instance_id)
        data = self._request_json("POST", f"/pods/{safe_id}/stop")
        mapping = data if isinstance(data, Mapping) else {}
        return CloudInstance(
            provider=self.provider,
            instance_id=str(_extract_instance_field(mapping, "id") or safe_id),
            status=str(_extract_instance_field(mapping, "desiredStatus", "status") or "stopped"),
            currency="USD",
        )


class AutoDLAdapter(BaseCloudAdapter):
    """AutoDL 适配器：显式提示 start_command 退出不自动关机并附带空闲/超时策略。"""

    provider = "autodl"

    def _auth_headers(self, api_key: str) -> dict[str, str]:
        return {"Authorization": api_key}

    def list_offers(
        self,
        *,
        min_vram_gb: float | None = None,
        min_reliability: float | None = None,
        max_price_per_hour: Decimal | None = None,
    ) -> list[CloudOffer]:
        raw = self._request_json("GET", "/offers")
        items = _extract_offer_list(raw, ("data", "offers", "list", "items"))
        offers = [self._parse_offer(item) for item in items]
        return self._filter_offers(
            offers,
            min_vram_gb=min_vram_gb,
            min_reliability=min_reliability,
            max_price_per_hour=max_price_per_hour,
        )

    def _parse_offer(self, item: Mapping[str, Any]) -> CloudOffer:
        offer_id = str(item.get("uuid") or item.get("id") or item.get("offer_id") or "")
        vram = _to_optional_float(item.get("gpu_memory_gb") or item.get("vram_gb")) or 0.0
        price = _to_decimal(
            item.get("price_per_hour")
            if item.get("price_per_hour") is not None
            else item.get("price")
        )
        return CloudOffer(
            provider=self.provider,
            offer_id=offer_id or "unknown",
            gpu_name=str(item.get("gpu_name") or item.get("gpuName") or offer_id or "unknown"),
            gpu_count=max(1, _to_optional_int(item.get("gpu_num") or item.get("gpu_count")) or 1),
            vram_gb=max(0.1, vram),
            price_per_hour=price,
            currency="CNY",
            region=str(item.get("region_name") or item.get("region") or "cn"),
            reliability=_to_optional_float(item.get("reliability")),
            interruptible=bool(item.get("interruptible", False)),
            disk_gb=_to_optional_int(item.get("disk_gb")),
        )

    def plan_provision(self, request: ProvisionPlanRequest) -> ProvisionPlan:
        plan = self._build_plan(request)
        warnings = [*plan.warnings, AUTODL_NO_AUTO_SHUTDOWN_WARNING]
        return plan.model_copy(
            update={
                "warnings": warnings,
                "remote_shutdown_policy": _default_shutdown_policy(request),
            }
        )

    def provision(self, request: ProvisionPlanRequest, *, confirm: bool = False) -> CloudInstance:
        self._require_confirmation("autodl.provision", confirm)
        plan = self.plan_provision(request)
        payload: dict[str, Any] = {
            "offer_id": request.offer_id,
            "disk_gb": request.disk_gb,
            "max_runtime_minutes": request.max_runtime_minutes,
            "shutdown_policy": plan.remote_shutdown_policy,
        }
        if request.image:
            payload["image"] = request.image
        data = self._request_json("POST", "/instances", payload=payload)
        mapping = data if isinstance(data, Mapping) else {}
        return CloudInstance(
            provider=self.provider,
            instance_id=_require_instance_id(
                self._spec.label, _extract_instance_field(mapping, "instance_id", "uuid", "id")
            ),
            status=str(_extract_instance_field(mapping, "status") or "created"),
            ssh_host=_str_or_none(_extract_instance_field(mapping, "ssh_host", "host")),
            ssh_port=_to_optional_int(_extract_instance_field(mapping, "ssh_port", "port")),
            ssh_user=str(_extract_instance_field(mapping, "ssh_user") or "root"),
            stop_at=plan.stop_at_iso,
            currency="CNY",
            price_per_hour=request.price_per_hour,
        )

    def stop_instance(self, instance_id: str, *, confirm: bool = False) -> CloudInstance:
        self._require_confirmation("autodl.stop", confirm)
        safe_id = _validate_instance_id(instance_id)
        data = self._request_json("POST", f"/instances/{safe_id}/stop")
        mapping = data if isinstance(data, Mapping) else {}
        return CloudInstance(
            provider=self.provider,
            instance_id=str(_extract_instance_field(mapping, "instance_id", "id") or safe_id),
            status=str(_extract_instance_field(mapping, "status") or "stopped"),
            currency="CNY",
        )


class VastAIAdapter(BaseCloudAdapter):
    """Vast.ai 适配器：默认强制可靠性 >= 0.98，过滤缺失或低可靠性报价。"""

    provider = "vastai"

    def list_offers(
        self,
        *,
        min_vram_gb: float | None = None,
        min_reliability: float | None = DEFAULT_MIN_RELIABILITY,
        max_price_per_hour: Decimal | None = None,
    ) -> list[CloudOffer]:
        raw = self._request_json("GET", "/bundles/")
        items = _extract_offer_list(raw, ("offers", "data", "items"))
        offers = [self._parse_offer(item) for item in items]
        threshold = DEFAULT_MIN_RELIABILITY if min_reliability is None else min_reliability
        return self._filter_offers(
            offers,
            min_vram_gb=min_vram_gb,
            min_reliability=threshold,
            max_price_per_hour=max_price_per_hour,
        )

    def _parse_offer(self, item: Mapping[str, Any]) -> CloudOffer:
        offer_id = str(item.get("id") or item.get("offer_id") or "")
        vram_gb = _to_optional_float(item.get("vram_gb"))
        if vram_gb is None:
            gpu_ram_mb = _to_optional_float(item.get("gpu_ram"))
            vram_gb = (gpu_ram_mb / 1024.0) if gpu_ram_mb is not None else 0.0
        rel_raw = item.get("reliability2") if item.get("reliability2") is not None else item.get(
            "reliability"
        )
        price = _to_decimal(
            item.get("dph_total")
            if item.get("dph_total") is not None
            else item.get("price_per_hour")
        )
        return CloudOffer(
            provider=self.provider,
            offer_id=offer_id or "unknown",
            gpu_name=str(item.get("gpu_name") or item.get("gpuName") or "unknown"),
            gpu_count=max(1, _to_optional_int(item.get("num_gpus") or item.get("gpu_count")) or 1),
            vram_gb=max(0.1, vram_gb),
            price_per_hour=price,
            currency="USD",
            region=str(item.get("geolocation") or item.get("region") or "global"),
            reliability=_to_optional_float(rel_raw),
            interruptible=bool(item.get("interruptible", False)),
            disk_gb=_to_optional_int(item.get("disk_space") or item.get("disk_gb")),
        )

    def provision(self, request: ProvisionPlanRequest, *, confirm: bool = False) -> CloudInstance:
        self._require_confirmation("vastai.provision", confirm)
        safe_offer_id = _validate_instance_id(request.offer_id)
        plan = self.plan_provision(request)
        payload: dict[str, Any] = {
            "disk": request.disk_gb,
            "max_runtime_minutes": request.max_runtime_minutes,
        }
        if request.image:
            payload["image"] = request.image
        data = self._request_json("PUT", f"/asks/{safe_offer_id}/", payload=payload)
        mapping = data if isinstance(data, Mapping) else {}
        return CloudInstance(
            provider=self.provider,
            instance_id=_require_instance_id(
                self._spec.label, _extract_instance_field(mapping, "new_contract", "id")
            ),
            status=str(_extract_instance_field(mapping, "status") or "created"),
            ssh_host=_str_or_none(_extract_instance_field(mapping, "ssh_host")),
            ssh_port=_to_optional_int(_extract_instance_field(mapping, "ssh_port")),
            ssh_user=str(_extract_instance_field(mapping, "ssh_user") or "root"),
            stop_at=plan.stop_at_iso,
            currency="USD",
            price_per_hour=request.price_per_hour,
        )

    def stop_instance(self, instance_id: str, *, confirm: bool = False) -> CloudInstance:
        self._require_confirmation("vastai.stop", confirm)
        safe_id = _validate_instance_id(instance_id)
        data = self._request_json("PUT", f"/instances/{safe_id}/", payload={"state": "stopped"})
        mapping = data if isinstance(data, Mapping) else {}
        return CloudInstance(
            provider=self.provider,
            instance_id=str(_extract_instance_field(mapping, "id") or safe_id),
            status=str(_extract_instance_field(mapping, "status", "actual_status") or "stopped"),
            currency="USD",
        )


def _str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _require_instance_id(label: str, value: Any) -> str:
    instance_id = _str_or_none(value)
    if not instance_id:
        raise FtwError(
            f"{label} provision 响应缺少有效的 instance_id",
            code=EXIT_REMOTE_UNREACHABLE,
        )
    return instance_id


_ADAPTER_TYPES: dict[str, type[BaseCloudAdapter]] = {
    "runpod": RunpodAdapter,
    "autodl": AutoDLAdapter,
    "vastai": VastAIAdapter,
}


def list_providers(env: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """返回支持的云 GPU 供应商元信息及 configured 布尔状态（绝不泄漏密钥）。"""
    source = os.environ if env is None else env
    return [
        {
            "provider": spec.provider,
            "label": spec.label,
            "currency": spec.currency,
            "default_base_url": spec.default_base_url,
            "allowed_hosts": sorted(spec.allowed_hosts),
            "api_key_env": spec.api_key_env,
            "configured": bool(source.get(spec.api_key_env, "").strip()),
        }
        for spec in PROVIDER_SPECS.values()
    ]


def get_adapter(
    provider: str,
    *,
    env: Mapping[str, str] | None = None,
    transport: HttpTransport | None = None,
    base_url: str | None = None,
    config: AdapterConfig | None = None,
) -> BaseCloudAdapter:
    """按供应商名实例化适配器；未知供应商抛出 UnknownProviderError。"""
    key = provider.lower().strip()
    adapter_cls = _ADAPTER_TYPES.get(key)
    if adapter_cls is None:
        raise UnknownProviderError(f"未知的云 GPU 供应商：{provider}", code=EXIT_CONFIG)
    if config is not None:
        effective = AdapterConfig(
            base_url=base_url if base_url is not None else config.base_url,
            env=env if env is not None else config.env,
            transport=transport if transport is not None else config.transport,
            timeout_seconds=config.timeout_seconds,
            now_fn=config.now_fn,
        )
    else:
        effective = AdapterConfig(base_url=base_url, env=env, transport=transport)
    return adapter_cls(effective)


def plan_cloud_provision(
    provider: str,
    request: ProvisionPlanRequest,
    *,
    config: AdapterConfig | None = None,
) -> ProvisionPlan:
    """干跑生成云 GPU 开机预算与自动关机策略。"""
    return get_adapter(provider, config=config).plan_provision(request)


def provision_cloud_instance(
    provider: str,
    request: ProvisionPlanRequest,
    *,
    confirm: bool = False,
    config: AdapterConfig | None = None,
) -> CloudInstance:
    """受 R4 审批门保护的云 GPU 开机入口。"""
    return get_adapter(provider, config=config).provision(request, confirm=confirm)


def stop_cloud_instance(
    provider: str,
    instance_id: str,
    *,
    confirm: bool = False,
    config: AdapterConfig | None = None,
) -> CloudInstance:
    """受 R4 审批门保护的云 GPU 关机入口。"""
    return get_adapter(provider, config=config).stop_instance(instance_id, confirm=confirm)
