"""云 GPU 供应商轻量 FinOps 适配器与 API 路由离线测试。"""

from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ftflow.api.app import create_app
from ftflow.core import jobs
from ftflow.core.errors import (
    ERROR_APPROVAL_REQUIRED,
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_REMOTE_UNREACHABLE,
    EXIT_RUNTIME,
    FtwError,
)
from ftflow.core.workspace import init_workspace
from ftflow.deploy import cloud_providers
from ftflow.deploy.cloud_providers import (
    AUTODL_NO_AUTO_SHUTDOWN_WARNING,
    MAX_RESPONSE_BYTES,
    AdapterConfig,
    AutoDLAdapter,
    HttpRequest,
    HttpResponse,
    ProvisionPlanRequest,
    RunpodAdapter,
    UnknownProviderError,
    VastAIAdapter,
    _NoRedirectHandler,
    _validate_provider_url,
    get_adapter,
    list_providers,
    plan_cloud_provision,
    provision_cloud_instance,
    stop_cloud_instance,
)

FIXED_NOW = datetime(2026, 12, 29, 8, 0, 0, tzinfo=UTC)
RUNPOD_SECRET = "rp_live_super_secret_token_98765"
AUTODL_SECRET = "adl_live_super_secret_token_54321"
VASTAI_SECRET = "vast_live_super_secret_token_11223"


def _json_response(payload: Any, status: int = 200) -> HttpResponse:
    return HttpResponse(status=status, body=json.dumps(payload).encode("utf-8"))


class _RecordingTransport:
    def __init__(self, handler: Any) -> None:
        self.calls: list[HttpRequest] = []
        self._handler = handler

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.calls.append(request)
        return self._handler(request)


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return tmp_path


@pytest.mark.parametrize(
    ("provider", "url"),
    [
        ("runpod", "https://evil.example.com/v1/pods"),
        ("runpod", "http://rest.runpod.io/v1/pods"),
        ("runpod", "https://user:pass@rest.runpod.io/v1/pods"),
        ("runpod", "https://rest.runpod.io:8443/v1/pods"),
        ("runpod", "https://rest.runpod.io/v1/pods\nX-Injected: 1"),
        ("runpod", "https://rest.runpod.io\\@evil.example/v1"),
        ("autodl", "https://rest.runpod.io/api/v1/offers"),
        ("autodl", "http://www.autodl.art/api/v1/offers"),
        ("autodl", "https://token@www.autodl.art/api/v1/offers"),
        ("vastai", "https://api.vast.ai/api/v0/bundles/"),
        ("vastai", "https://console.vast.ai.evil.com/api/v0/bundles/"),
        ("vastai", "https://user@console.vast.ai/api/v0/bundles/"),
    ],
)
def test_ssrf_validation_rejects_disallowed_urls(provider: str, url: str) -> None:
    with pytest.raises(FtwError) as exc_info:
        _validate_provider_url(provider, url)
    assert exc_info.value.code == EXIT_CONFIG


def test_ssrf_validation_accepts_allowed_hosts_and_rejects_unknown_provider() -> None:
    assert _validate_provider_url("runpod", "https://rest.runpod.io/v1")
    assert _validate_provider_url("runpod", "https://api.runpod.io/v1/gpus")
    assert _validate_provider_url("autodl", "https://autodl.art/api/v1/offers")
    assert _validate_provider_url("vastai", "https://console.vast.ai/api/v0/bundles/")
    with pytest.raises(UnknownProviderError) as exc_info:
        _validate_provider_url("unknown", "https://console.vast.ai/api/v0")
    assert exc_info.value.code == EXIT_CONFIG


def test_redirect_handler_refuses_redirects() -> None:
    handler = _NoRedirectHandler()
    req = urllib.request.Request("https://rest.runpod.io/v1/gpus")
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example/")  # type: ignore[arg-type]
    assert exc_info.value.code == 302


def test_vastai_list_offers_enforces_reliability_threshold() -> None:
    tx = _RecordingTransport(
        lambda _req: _json_response(
            {
                "offers": [
                    {
                        "id": 101,
                        "gpu_name": "RTX 4090",
                        "num_gpus": 1,
                        "gpu_ram": 24576,
                        "dph_total": 0.45,
                        "geolocation": "US",
                        "reliability2": 0.991,
                    },
                    {
                        "id": 102,
                        "gpu_name": "RTX 4090",
                        "num_gpus": 1,
                        "gpu_ram": 24576,
                        "dph_total": 0.35,
                        "geolocation": "DE",
                        "reliability2": 0.979,
                    },
                    {
                        "id": 103,
                        "gpu_name": "A100",
                        "num_gpus": 1,
                        "gpu_ram": 81920,
                        "dph_total": 1.25,
                        "geolocation": "NL",
                    },
                    {
                        "id": 104,
                        "gpu_name": "L40S",
                        "num_gpus": 1,
                        "gpu_ram": 49152,
                        "dph_total": 0.80,
                        "geolocation": "FI",
                        "reliability": 0.98,
                    },
                ]
            }
        )
    )
    adapter = VastAIAdapter(AdapterConfig(env={"VASTAI_API_KEY": VASTAI_SECRET}, transport=tx))
    offers = adapter.list_offers()
    assert [o.offer_id for o in offers] == ["101", "104"]
    assert all(o.reliability is not None and o.reliability >= 0.98 for o in offers)
    assert offers[0].vram_gb == 24.0
    assert offers[0].price_per_hour == Decimal("0.45")

    filtered = adapter.list_offers(min_vram_gb=40, max_price_per_hour=Decimal("0.90"))
    assert [o.offer_id for o in filtered] == ["104"]

    # 传 None 也保持 fail-closed 默认 0.98
    strict_none = adapter.list_offers(min_reliability=None)
    assert [o.offer_id for o in strict_none] == ["101", "104"]


def test_runpod_plan_and_provision_decimal_stop_at_restarts_and_storage() -> None:
    tx = _RecordingTransport(
        lambda _req: _json_response(
            {
                "id": "pod-abc-123",
                "desiredStatus": "RUNNING",
                "publicIp": "203.0.113.10",
                "sshPort": 22022,
                "stopAt": "2026-12-29T10:00:00Z",
            }
        )
    )
    cfg = AdapterConfig(
        env={"RUNPOD_API_KEY": RUNPOD_SECRET},
        transport=tx,
        now_fn=lambda: FIXED_NOW,
    )
    req = ProvisionPlanRequest(
        offer_id="gpu-4090",
        gpu_name="RTX 4090",
        price_per_hour=Decimal("0.69"),
        currency="USD",
        max_runtime_minutes=120,
        disk_gb=80,
        network_volume_id="vol-001",
        network_volume_gb=100,
        image="runpod/pytorch:2.4",
    )
    plan = plan_cloud_provision("runpod", req, config=cfg)
    assert plan.estimated_hours == Decimal("2.0000")
    assert plan.estimated_cost == Decimal("1.3800")
    assert plan.estimated_storage_monthly_usd == Decimal("9.00")
    assert plan.stop_at_iso == "2026-12-29T10:00:00Z"
    assert plan.remote_shutdown_policy["restarts"] is False
    assert plan.requires_approval is True
    assert plan.model_dump(mode="json")["estimated_storage_monthly_usd"] == "9.00"
    assert tx.calls == []

    instance = provision_cloud_instance("runpod", req, confirm=True, config=cfg)
    assert instance.instance_id == "pod-abc-123"
    assert instance.ssh_port == 22022
    assert len(tx.calls) == 1
    sent = tx.calls[0]
    assert sent.method == "POST"
    assert sent.url == "https://rest.runpod.io/v1/pods"
    assert sent.body is not None
    sent_json = json.loads(sent.body.decode("utf-8"))
    assert sent_json["stopAt"] == "2026-12-29T10:00:00Z"
    assert sent_json["restarts"] is False
    assert sent_json["networkVolumeId"] == "vol-001"


def test_autodl_plan_includes_warning_and_shutdown_policy() -> None:
    tx = _RecordingTransport(
        lambda _req: _json_response({"instance_id": "adl-99", "status": "starting"})
    )
    cfg = AdapterConfig(
        env={"AUTODL_API_TOKEN": AUTODL_SECRET},
        transport=tx,
        now_fn=lambda: FIXED_NOW,
    )
    req = ProvisionPlanRequest(
        offer_id="autodl-4090-cn",
        gpu_name="RTX 4090",
        price_per_hour=Decimal("2.50"),
        currency="CNY",
        max_runtime_minutes=90,
        idle_grace_minutes=12,
    )
    adapter = AutoDLAdapter(cfg)
    plan = adapter.plan_provision(req)
    assert AUTODL_NO_AUTO_SHUTDOWN_WARNING in plan.warnings
    assert plan.remote_shutdown_policy == {
        "post_job_action": "shutdown_after_idle",
        "idle_grace_minutes": 12,
        "max_runtime_minutes": 90,
    }
    assert plan.estimated_hours == Decimal("1.5000")
    assert plan.estimated_cost == Decimal("3.7500")
    assert plan.currency == "CNY"

    inst = adapter.provision(req, confirm=True)
    assert inst.instance_id == "adl-99"
    sent = json.loads((tx.calls[0].body or b"{}").decode("utf-8"))
    assert sent["shutdown_policy"] == plan.remote_shutdown_policy
    assert tx.calls[0].headers["Authorization"] == AUTODL_SECRET


@pytest.mark.parametrize("provider", ["runpod", "autodl", "vastai"])
def test_r4_fail_closed_blocks_provision_and_stop_with_zero_http_and_no_key(
    provider: str,
) -> None:
    tx = _RecordingTransport(lambda _req: _json_response({"id": "should-not-happen"}))
    # 故意传入空 env：R4 门禁必须在读取 API Key 之前触发 EXIT_APPROVAL(6)。
    cfg = AdapterConfig(env={}, transport=tx)
    req = ProvisionPlanRequest(
        offer_id="12345",
        price_per_hour=Decimal("0.50"),
        currency="CNY" if provider == "autodl" else "USD",
    )
    with pytest.raises(FtwError) as prov_exc:
        provision_cloud_instance(provider, req, confirm=False, config=cfg)
    assert prov_exc.value.code == EXIT_APPROVAL

    with pytest.raises(FtwError) as stop_exc:
        stop_cloud_instance(provider, "inst-123", confirm=False, config=cfg)
    assert stop_exc.value.code == EXIT_APPROVAL
    assert tx.calls == []


def test_api_key_scrubbed_in_http_error_non_json_boundary_and_exception() -> None:
    # 1) HTTP 错误体含明文 Key 且跨越 400 字符截断边界
    padded_error = ("x" * 392) + RUNPOD_SECRET + " trailing"
    tx_http = _RecordingTransport(
        lambda _req: HttpResponse(status=401, body=padded_error.encode("utf-8"))
    )
    adapter = RunpodAdapter(AdapterConfig(env={"RUNPOD_API_KEY": RUNPOD_SECRET}, transport=tx_http))
    with pytest.raises(FtwError) as exc_info:
        adapter.list_offers()
    assert RUNPOD_SECRET not in exc_info.value.message
    assert RUNPOD_SECRET[:12] not in exc_info.value.message
    assert "***" in exc_info.value.message

    # 2) 非 JSON 响应含 Bearer 令牌
    tx_bad_json = _RecordingTransport(
        lambda _req: HttpResponse(status=200, body=f"bad Bearer {RUNPOD_SECRET}".encode())
    )
    with pytest.raises(FtwError) as exc_json:
        RunpodAdapter(
            AdapterConfig(env={"RUNPOD_API_KEY": RUNPOD_SECRET}, transport=tx_bad_json)
        ).list_offers()
    assert RUNPOD_SECRET not in exc_json.value.message
    assert "Bearer ***" in exc_json.value.message

    # 3) 传输异常含明文 Key
    def _boom(_req: HttpRequest) -> HttpResponse:
        raise RuntimeError(f"connect failed with key={RUNPOD_SECRET}")

    with pytest.raises(FtwError) as exc_boom:
        RunpodAdapter(
            AdapterConfig(env={"RUNPOD_API_KEY": RUNPOD_SECRET}, transport=_boom)
        ).list_offers()
    assert RUNPOD_SECRET not in exc_boom.value.message
    assert "***" in exc_boom.value.message


def test_oversized_response_and_unsafe_instance_id_rejected() -> None:
    tx_huge = _RecordingTransport(
        lambda _req: HttpResponse(status=200, body=b"a" * (MAX_RESPONSE_BYTES + 1))
    )
    adapter = RunpodAdapter(AdapterConfig(env={"RUNPOD_API_KEY": RUNPOD_SECRET}, transport=tx_huge))
    with pytest.raises(FtwError):
        adapter.list_offers()

    tx_ok = _RecordingTransport(lambda _req: _json_response({}))
    adapter_ok = RunpodAdapter(
        AdapterConfig(env={"RUNPOD_API_KEY": RUNPOD_SECRET}, transport=tx_ok)
    )
    for bad_id in ("../secret", "pod/1", "pod 1", ".", "..", "a" * 129):
        with pytest.raises(FtwError) as exc_info:
            adapter_ok.stop_instance(bad_id, confirm=True)
        assert exc_info.value.code == EXIT_CONFIG
    assert tx_ok.calls == []


def test_list_providers_and_strict_models() -> None:
    meta = list_providers(env={"RUNPOD_API_KEY": RUNPOD_SECRET, "AUTODL_API_TOKEN": "  "})
    by_name = {item["provider"]: item for item in meta}
    assert by_name["runpod"]["configured"] is True
    assert by_name["autodl"]["configured"] is False
    assert by_name["vastai"]["configured"] is False
    assert RUNPOD_SECRET not in json.dumps(meta)

    with pytest.raises(ValidationError):
        ProvisionPlanRequest.model_validate(
            {
                "offer_id": "x",
                "price_per_hour": "0.5",
                "currency": "USD",
                "extra_field": 1,
            }
        )
    with pytest.raises(UnknownProviderError):
        get_adapter("invalid")


def _install_fake_adapters(
    monkeypatch: pytest.MonkeyPatch,
    tx_map: dict[str, _RecordingTransport],
) -> None:
    envs = {
        "runpod": {"RUNPOD_API_KEY": RUNPOD_SECRET},
        "autodl": {"AUTODL_API_TOKEN": AUTODL_SECRET},
        "vastai": {"VASTAI_API_KEY": VASTAI_SECRET},
    }
    orig_get_adapter = cloud_providers.get_adapter

    def _patched_get_adapter(provider: str, **kwargs: Any) -> Any:
        key = provider.lower().strip()
        if key not in tx_map:
            return orig_get_adapter(provider, **kwargs)
        cfg = AdapterConfig(env=envs[key], transport=tx_map[key], now_fn=lambda: FIXED_NOW)
        return orig_get_adapter(provider, config=cfg)

    monkeypatch.setattr(cloud_providers, "get_adapter", _patched_get_adapter)


def test_api_cloud_providers_offers_and_plan(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", RUNPOD_SECRET)
    monkeypatch.delenv("AUTODL_API_TOKEN", raising=False)
    monkeypatch.setenv("VASTAI_API_KEY", VASTAI_SECRET)

    tx_map = {
        "runpod": _RecordingTransport(
            lambda _req: _json_response(
                {
                    "data": [
                        {
                            "id": "NVIDIA GeForce RTX 4090",
                            "displayName": "RTX 4090",
                            "memoryInGb": 24,
                            "securePrice": 0.69,
                            "region": "US-CA",
                        }
                    ]
                }
            )
        ),
        "vastai": _RecordingTransport(
            lambda _req: _json_response(
                {
                    "offers": [
                        {
                            "id": 1,
                            "gpu_name": "RTX 4090",
                            "gpu_ram": 24576,
                            "dph_total": 0.49,
                            "reliability2": 0.995,
                        },
                        {
                            "id": 2,
                            "gpu_name": "RTX 4090",
                            "gpu_ram": 24576,
                            "dph_total": 0.29,
                            "reliability2": 0.90,
                        },
                    ]
                }
            )
        ),
    }
    _install_fake_adapters(monkeypatch, tx_map)
    client = TestClient(create_app(workspace))

    prov_resp = client.get("/api/cloud/providers")
    assert prov_resp.status_code == 200
    assert RUNPOD_SECRET not in prov_resp.text
    by_name = {item["provider"]: item for item in prov_resp.json()["providers"]}
    assert by_name["runpod"]["configured"] is True
    assert by_name["autodl"]["configured"] is False
    assert by_name["vastai"]["configured"] is True

    # Runpod 报价无 reliability 字段，默认 min_reliability=0.98 不得误滤
    rp_offers = client.get("/api/cloud/providers/runpod/offers")
    assert rp_offers.status_code == 200
    assert len(rp_offers.json()["offers"]) == 1
    assert rp_offers.json()["offers"][0]["price_per_hour"] == "0.69"

    # Vast.ai 严格过滤 < 0.98
    va_offers = client.get("/api/cloud/providers/vastai/offers")
    assert va_offers.status_code == 200
    assert [o["offer_id"] for o in va_offers.json()["offers"]] == ["1"]

    # 未知供应商 404
    assert client.get("/api/cloud/providers/nope/offers").status_code == 404

    # 干跑 plan 无需密钥与 HTTP 调用
    tx_map["runpod"].calls.clear()
    plan_resp = client.post(
        "/api/cloud/providers/runpod/plan",
        json={
            "offer_id": "gpu-4090",
            "gpu_name": "RTX 4090",
            "price_per_hour": "0.69",
            "currency": "USD",
            "max_runtime_minutes": 120,
            "network_volume_gb": 50,
        },
    )
    assert plan_resp.status_code == 200
    assert plan_resp.json()["estimated_storage_monthly_usd"] == "4.50"
    assert plan_resp.json()["stop_at_iso"] == "2026-12-29T10:00:00Z"
    assert tx_map["runpod"].calls == []

    # 币种不匹配返 400 / EXIT_CONFIG
    bad_currency = client.post(
        "/api/cloud/providers/runpod/plan",
        json={
            "offer_id": "gpu-4090",
            "price_per_hour": "2.50",
            "currency": "CNY",
        },
    )
    assert bad_currency.status_code == 400
    assert bad_currency.json()["code"] == EXIT_CONFIG
    assert tx_map["runpod"].calls == []


def test_api_cloud_provision_and_stop_r4_idempotency_and_audit(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx_runpod = _RecordingTransport(
        lambda req: _json_response(
            {"id": "pod-777", "desiredStatus": "RUNNING"}
            if req.url.endswith("/pods")
            else {"id": "pod-777", "desiredStatus": "EXITED"}
        )
    )
    _install_fake_adapters(monkeypatch, {"runpod": tx_runpod})
    client = TestClient(create_app(workspace))
    prov_body = {
        "offer_id": "gpu-4090",
        "gpu_name": "RTX 4090",
        "price_per_hour": "0.50",
        "currency": "USD",
        "max_runtime_minutes": 120,
    }

    # 1) 缺 Idempotency-Key -> 400
    no_key = client.post(
        "/api/cloud/providers/runpod/provision",
        json={**prov_body, "confirm": True},
    )
    assert no_key.status_code == 400
    assert tx_runpod.calls == []

    # 2) confirm=False -> 409 / code=6 且 0 次 HTTP 调用
    unconfirmed = client.post(
        "/api/cloud/providers/runpod/provision",
        json={**prov_body, "confirm": False},
        headers={"Idempotency-Key": "cp-1"},
    )
    assert unconfirmed.status_code == 409
    assert unconfirmed.json()["code"] == EXIT_APPROVAL
    assert unconfirmed.json()["type"] == ERROR_APPROVAL_REQUIRED
    assert tx_runpod.calls == []

    # 3) 首次确认开机 -> 201 / replayed=False（复用刚释放的 cp-1）
    ok = client.post(
        "/api/cloud/providers/runpod/provision",
        json={**prov_body, "confirm": True},
        headers={"Idempotency-Key": "cp-1"},
    )
    assert ok.status_code == 201
    ok_json = ok.json()
    assert ok_json["ok"] is True
    assert ok_json["replayed"] is False
    assert ok_json["instance"]["instance_id"] == "pod-777"
    assert ok_json["audit_ref"] == "agent/audit/_cloud/events.jsonl"
    assert len(tx_runpod.calls) == 1

    # 4) 同键同体重放 -> 200 / replayed=True 且不新增 HTTP 或审计
    replay = client.post(
        "/api/cloud/providers/runpod/provision",
        json={**prov_body, "confirm": True},
        headers={"Idempotency-Key": "cp-1"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["instance"] == ok_json["instance"]
    assert len(tx_runpod.calls) == 1

    # 5) 同键异体 -> 409
    conflict = client.post(
        "/api/cloud/providers/runpod/provision",
        json={**prov_body, "disk_gb": 100, "confirm": True},
        headers={"Idempotency-Key": "cp-1"},
    )
    assert conflict.status_code == 409

    # 6) 关机：缺键 400、未确认 409/code=6、确认 200、重放 200+replayed=True
    assert (
        client.post("/api/cloud/providers/runpod/instances/pod-777/stop", json={"confirm": True})
        .status_code
        == 400
    )
    stop_denied = client.post(
        "/api/cloud/providers/runpod/instances/pod-777/stop",
        headers={"Idempotency-Key": "cs-1"},
    )
    assert stop_denied.status_code == 409
    assert stop_denied.json()["code"] == EXIT_APPROVAL
    assert len(tx_runpod.calls) == 1

    stop_ok = client.post(
        "/api/cloud/providers/runpod/instances/pod-777/stop",
        json={"confirm": True},
        headers={"Idempotency-Key": "cs-1"},
    )
    assert stop_ok.status_code == 200
    assert stop_ok.json()["replayed"] is False
    assert len(tx_runpod.calls) == 2

    stop_replay = client.post(
        "/api/cloud/providers/runpod/instances/pod-777/stop",
        json={"confirm": True},
        headers={"Idempotency-Key": "cs-1"},
    )
    assert stop_replay.status_code == 200
    assert stop_replay.json()["replayed"] is True
    assert len(tx_runpod.calls) == 2

    # 7) 非法 instance_id 映射 HTTP 400
    bad_stop = client.post(
        "/api/cloud/providers/runpod/instances/bad..id/stop",
        json={"confirm": True},
        headers={"Idempotency-Key": "cs-bad"},
    )
    assert bad_stop.status_code == 400
    assert bad_stop.json()["code"] == EXIT_CONFIG

    # 8) 审计 JSONL 校验（仅 2 条：provision + stop，且不含 API Key）
    audit_file = workspace / "agent" / "audit" / "_cloud" / "events.jsonl"
    raw_audit = audit_file.read_text(encoding="utf-8")
    assert RUNPOD_SECRET not in raw_audit
    lines = [json.loads(line) for line in raw_audit.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["action"] == "cloud.provision"
    assert lines[0]["provider"] == "runpod"
    assert lines[0]["offer_id"] == "gpu-4090"
    assert lines[0]["instance_id"] == "pod-777"
    assert lines[0]["estimated_cost"] == "1.0000"
    assert lines[0]["currency"] == "USD"
    assert lines[0]["actor"] == "api"
    assert lines[1]["action"] == "cloud.stop"
    assert lines[1]["instance_id"] == "pod-777"


def test_api_cloud_audit_rejects_symlink_before_provision(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    audit_dir = workspace / "agent" / "audit" / "_cloud"
    audit_dir.parent.mkdir(parents=True, exist_ok=True)
    audit_dir.symlink_to(outside)

    tx = _RecordingTransport(lambda _req: _json_response({"id": "pod-never"}))
    _install_fake_adapters(monkeypatch, {"runpod": tx})
    client = TestClient(create_app(workspace))

    resp = client.post(
        "/api/cloud/providers/runpod/provision",
        json={
            "offer_id": "gpu-4090",
            "price_per_hour": "0.50",
            "currency": "USD",
            "confirm": True,
        },
        headers={"Idempotency-Key": "cp-sym"},
    )
    assert resp.status_code == 400
    assert resp.json()["code"] == EXIT_CONFIG
    assert tx.calls == []


def test_default_transport_302_redirect_rejected_as_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _RedirectOpener:
        def __init__(self, handler: _NoRedirectHandler) -> None:
            self._handler = handler

        def open(self, req: urllib.request.Request, timeout: float = 15.0) -> Any:
            self._handler.redirect_request(
                req,
                io.BytesIO(b""),
                302,
                "Found",
                {},  # type: ignore[arg-type]
                "https://evil.example/steal",
            )

    monkeypatch.setattr(urllib.request, "build_opener", lambda handler: _RedirectOpener(handler))
    adapter = RunpodAdapter(AdapterConfig(env={"RUNPOD_API_KEY": RUNPOD_SECRET}))
    with pytest.raises(FtwError) as exc_info:
        adapter.list_offers()
    assert exc_info.value.code == EXIT_REMOTE_UNREACHABLE
    assert "拒绝重定向" in exc_info.value.message

    # 非 2xx（如空体 302）直接经 _decode_response 也必须拒退
    tx_302 = _RecordingTransport(lambda _req: HttpResponse(status=302, body=b""))
    adapter_302 = RunpodAdapter(
        AdapterConfig(env={"RUNPOD_API_KEY": RUNPOD_SECRET}, transport=tx_302)
    )
    with pytest.raises(FtwError) as exc_302:
        adapter_302.list_offers()
    assert exc_302.value.code == EXIT_REMOTE_UNREACHABLE
    assert "拒绝重定向" in exc_302.value.message


@pytest.mark.parametrize(
    ("provider", "wrong_currency"),
    [("runpod", "CNY"), ("autodl", "USD"), ("vastai", "CNY")],
)
def test_plan_rejects_mismatched_currency(provider: str, wrong_currency: str) -> None:
    req = ProvisionPlanRequest(
        offer_id="offer-1",
        price_per_hour=Decimal("1.00"),
        currency=wrong_currency,  # type: ignore[arg-type]
    )
    with pytest.raises(FtwError) as exc_info:
        plan_cloud_provision(provider, req, config=AdapterConfig(env={}))
    assert exc_info.value.code == EXIT_CONFIG


@pytest.mark.parametrize("provider", ["runpod", "autodl", "vastai"])
def test_provision_rejects_missing_or_blank_instance_id(provider: str) -> None:
    env_key = cloud_providers.PROVIDER_SPECS[provider].api_key_env
    currency = cloud_providers.PROVIDER_SPECS[provider].currency
    req = ProvisionPlanRequest(
        offer_id="offer-1",
        price_per_hour=Decimal("0.80"),
        currency=currency,
    )
    for bad_payload in ({}, {"id": "   "}):
        tx = _RecordingTransport(lambda _req, p=bad_payload: _json_response(p))
        with pytest.raises(FtwError) as exc_info:
            provision_cloud_instance(
                provider,
                req,
                confirm=True,
                config=AdapterConfig(env={env_key: "tok_test_12345"}, transport=tx),
            )
        assert exc_info.value.code == EXIT_REMOTE_UNREACHABLE


def test_url_encoded_api_key_is_scrubbed_from_error_message() -> None:
    raw_key = "rp+live/secret=key:99"
    encoded_key = urllib.parse.quote(raw_key, safe="")
    assert encoded_key != raw_key
    tx = _RecordingTransport(
        lambda _req: HttpResponse(status=403, body=f"denied token={encoded_key}".encode())
    )
    adapter = RunpodAdapter(AdapterConfig(env={"RUNPOD_API_KEY": raw_key}, transport=tx))
    with pytest.raises(FtwError) as exc_info:
        adapter.list_offers()
    assert encoded_key not in exc_info.value.message
    assert raw_key not in exc_info.value.message
    assert "***" in exc_info.value.message


def test_api_cloud_bind_failure_keeps_idempotency_key_claimed(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx = _RecordingTransport(lambda _req: _json_response({"id": "pod-bind-fail"}))
    _install_fake_adapters(monkeypatch, {"runpod": tx})
    released: list[tuple[str, str]] = []
    orig_release = jobs.idempotency_release

    def _spy_release(root: Path, scope: str, key: str) -> None:
        released.append((scope, key))
        orig_release(root, scope, key)

    def _fail_bind(root: Path, scope: str, key: str, job_id: str) -> None:
        raise RuntimeError("sqlite busy")

    monkeypatch.setattr(jobs, "idempotency_release", _spy_release)
    monkeypatch.setattr(jobs, "idempotency_bind", _fail_bind)
    client = TestClient(create_app(workspace), raise_server_exceptions=False)
    body = {
        "offer_id": "gpu-4090",
        "price_per_hour": "0.50",
        "currency": "USD",
        "confirm": True,
    }
    first = client.post(
        "/api/cloud/providers/runpod/provision",
        json=body,
        headers={"Idempotency-Key": "cp-bind"},
    )
    assert first.status_code == 500
    assert len(tx.calls) == 1
    assert released == []

    # 键仍处于已抢占状态，客户端重试应被 409 拦下，不会重复开机。
    retry = client.post(
        "/api/cloud/providers/runpod/provision",
        json=body,
        headers={"Idempotency-Key": "cp-bind"},
    )
    assert retry.status_code == 409
    assert len(tx.calls) == 1


def test_api_cloud_audit_oserror_returns_structured_problem(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx = _RecordingTransport(lambda _req: _json_response({"id": "pod-audit-err"}))
    _install_fake_adapters(monkeypatch, {"runpod": tx})
    released: list[tuple[str, str]] = []
    orig_release = jobs.idempotency_release
    orig_open = os.open

    def _spy_release(root: Path, scope: str, key: str) -> None:
        released.append((scope, key))
        orig_release(root, scope, key)

    def _deny_open(path: Any, flags: int, mode: int = 0o777, **kwargs: Any) -> int:
        if str(path).endswith("events.jsonl"):
            raise PermissionError(13, "Permission denied")
        return orig_open(path, flags, mode, **kwargs)

    monkeypatch.setattr(jobs, "idempotency_release", _spy_release)
    monkeypatch.setattr(os, "open", _deny_open)
    client = TestClient(create_app(workspace), raise_server_exceptions=False)
    body = {
        "offer_id": "gpu-4090",
        "price_per_hour": "0.50",
        "currency": "USD",
        "confirm": True,
    }
    resp = client.post(
        "/api/cloud/providers/runpod/provision",
        json=body,
        headers={"Idempotency-Key": "cp-oserr"},
    )
    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert resp.json()["code"] == EXIT_RUNTIME
    assert "Permission denied" in resp.json()["detail"]
    assert len(tx.calls) == 1
    assert released == []

    # 幂等键必须仍处于 claimed 状态，重试返回 409，绝不二次扣费开机。
    retry = client.post(
        "/api/cloud/providers/runpod/provision",
        json=body,
        headers={"Idempotency-Key": "cp-oserr"},
    )
    assert retry.status_code == 409
    assert len(tx.calls) == 1
