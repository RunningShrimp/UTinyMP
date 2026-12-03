"""ADR-0021 全局错误码与 HTTP Problem Details 契约测试（REQ-M1-009）。

遍历 `core/errors.py` 中全部 20 个非零退出码，通过真实 FastAPI `TestClient`
逐项校验 HTTP 状态码、RFC 9457 `type` URN 与扩展字段 `code` 与 ADR-0021 表一致，
并覆盖幂等冲突 409、主机指纹三族细分 URN、远端预检 507 与纯 HTTP 错不伪造 code。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api.app import EXIT_CODE_PROBLEM_MAP, create_app
from ftflow.core import errors
from ftflow.core.errors import (
    ALL_EXIT_CODES,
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
    EXIT_OK,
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
from ftflow.core.workspace import init_workspace
from ftflow.deploy import orchestrate, remote

# ADR-0021 §1 权威期望表：覆盖全部 20 个非零退出码 → (HTTP status, Problem type URN)。
EXPECTED_CONTRACT: dict[int, tuple[int, str]] = {
    EXIT_CONFIG: (422, "urn:ftflow:error:validation"),
    EXIT_PARSE: (422, "urn:ftflow:error:validation"),
    EXIT_SOURCE: (502, "urn:ftflow:error:upstream"),
    EXIT_QUALITY_GATE: (422, "urn:ftflow:error:validation"),
    EXIT_APPROVAL: (409, ERROR_APPROVAL_REQUIRED),
    EXIT_RECOVERY: (409, "urn:ftflow:error:conflict"),
    EXIT_EXPORT: (409, "urn:ftflow:error:conflict"),
    EXIT_RUNTIME: (500, "urn:ftflow:error:internal"),
    EXIT_PREFLIGHT: (422, "urn:ftflow:error:validation"),
    EXIT_LEAK: (409, "urn:ftflow:error:conflict"),
    EXIT_VERIFY: (422, "urn:ftflow:error:validation"),
    EXIT_REMOTE_UNREACHABLE: (502, "urn:ftflow:error:upstream"),
    EXIT_BUDGET: (422, "urn:ftflow:error:validation"),
    EXIT_TEACHER: (502, "urn:ftflow:error:upstream"),
    EXIT_CONTAINER: (503, ERROR_SERVICE_UNAVAILABLE),
    EXIT_CONCURRENT: (409, "urn:ftflow:error:conflict"),
    EXIT_FINGERPRINT: (502, "urn:ftflow:error:upstream"),
    EXIT_CONVERSATION_NOT_FOUND: (404, ERROR_CONVERSATION_NOT_FOUND),
    EXIT_INVALID_STATE: (409, ERROR_INVALID_STATE),
    EXIT_APPROVAL_DECIDED: (409, ERROR_APPROVAL_DECIDED),
}


def _app_with_error_probes(root: Path) -> FastAPI:
    app = create_app(root)

    @app.get("/api/_test/error/{code}")
    def raise_by_code(code: int) -> dict[str, object]:
        raise FtwError(
            f"测试退出码 {code}（路径 {root}/secret）",
            code=code,
            hint=f"修复建议 {code}：{root}/hint",
        )

    @app.get("/api/_test/idempotency-conflict")
    def raise_idem_conflict() -> dict[str, object]:
        raise IdempotencyConflictError("同键异体测试", code=EXIT_CONFIG, hint="换新键")

    @app.get("/api/_test/host-key/{variant}")
    def raise_host_key(variant: str) -> dict[str, object]:
        prefixes = {
            "confirm": remote.HOST_KEY_CONFIRM_PREFIX,
            "mismatch": remote.HOST_KEY_MISMATCH_PREFIX,
            "verify": remote.HOST_KEY_VERIFY_FAIL_PREFIX,
            "plain": "指纹校验异常",
        }
        raise FtwError(f"{prefixes[variant]}：lab = SHA256:test", code=EXIT_FINGERPRINT)

    @app.get("/api/_test/preflight")
    def raise_preflight() -> dict[str, object]:
        raise orchestrate.PreflightFailedError(
            "DATA_VERSION：缺失",
            code=EXIT_PREFLIGHT,
            hint="先运行 ftflow run",
            checks=[{"code": "DATA_VERSION", "ok": False, "message": f"{root}/missing"}],
        )

    return app


def test_req_m1_009_all_exit_codes_covered_in_map() -> None:
    """EXIT_CODE_PROBLEM_MAP 必须无遗漏地覆盖 ALL_EXIT_CODES 的全部 20 个非零退出码。"""
    non_zero = [code for code in ALL_EXIT_CODES if code != EXIT_OK]
    assert len(non_zero) == 20
    assert set(EXIT_CODE_PROBLEM_MAP.keys()) == set(non_zero)
    assert set(EXPECTED_CONTRACT.keys()) == set(non_zero)


@pytest.mark.parametrize("code", [c for c in errors.ALL_EXIT_CODES if c != EXIT_OK])
def test_req_m1_009_each_exit_code_maps_to_expected_problem_details(
    tmp_path: Path, code: int
) -> None:
    """REQ-M1-009：逐个验证全部 20 个非零退出码的 HTTP status、type URN、code 与脱敏。"""
    init_workspace(tmp_path, "ws")
    client = TestClient(_app_with_error_probes(tmp_path), raise_server_exceptions=False)

    resp = client.get(f"/api/_test/error/{code}")
    expected_status, expected_type = EXPECTED_CONTRACT[code]

    assert resp.status_code == expected_status
    body = resp.json()
    assert body["status"] == expected_status
    assert body["type"] == expected_type
    assert body["code"] == code
    assert body["title"]
    assert body["instance"] == f"/api/_test/error/{code}"
    assert body["hint"].startswith(f"修复建议 {code}：")
    assert str(tmp_path) not in resp.text


def test_req_m1_009_special_cases_idempotency_host_key_preflight_and_pure_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 ADR-0021 显式登记特例与纯 HTTP 错误不伪造 code 字段。"""
    init_workspace(tmp_path, "ws")
    app = _app_with_error_probes(tmp_path)
    client = TestClient(app, raise_server_exceptions=False)

    # 1) IdempotencyConflictError（code=2）特例翻 409 + code=2
    conflict = client.get("/api/_test/idempotency-conflict")
    assert conflict.status_code == 409
    assert conflict.json()["type"] == "urn:ftflow:error:conflict"
    assert conflict.json()["code"] == EXIT_CONFIG
    assert conflict.json()["hint"] == "换新键"

    # 2) 码 18 主机指纹前缀细分专用 URN
    for variant, expected_urn in (
        ("confirm", ERROR_HOST_KEY_UNCONFIRMED),
        ("mismatch", ERROR_HOST_KEY_MISMATCH),
        ("verify", ERROR_HOST_KEY_MISMATCH),
        ("plain", "urn:ftflow:error:upstream"),
    ):
        resp = client.get(f"/api/_test/host-key/{variant}")
        assert resp.status_code == 502
        assert resp.json()["type"] == expected_urn
        assert resp.json()["code"] == EXIT_FINGERPRINT

    # 3) PreflightFailedError 保留 checks[] 与 code=10 且脱敏
    pre = client.get("/api/_test/preflight")
    assert pre.status_code == 422
    pre_body = pre.json()
    assert pre_body["code"] == EXIT_PREFLIGHT
    assert isinstance(pre_body["checks"], list) and len(pre_body["checks"]) == 1
    assert str(tmp_path) not in pre.text

    # 4) 远端预检磁盘不足（target_failure 码 10）保持 507 + code=10
    client.post("/api/targets", json={"alias": "gpu1", "host": "10.0.0.9"})
    monkeypatch.setattr(app_module.remote, "ensure_host_key", lambda *a, **k: "SHA256:ok")
    monkeypatch.setattr(
        app_module.remote,
        "probe",
        lambda *a, **k: (_ for _ in ()).throw(
            FtwError("远端磁盘不足", code=remote.EXIT_ENV_PRECHECK, hint="清理空间")
        ),
    )
    disk_resp = client.post("/api/targets/gpu1/test")
    assert disk_resp.status_code == 507
    assert disk_resp.json()["type"] == "urn:ftflow:error:insufficient-storage"
    assert disk_resp.json()["code"] == EXIT_PREFLIGHT

    # 5) 纯 HTTP 错（404 未知路由 / Pydantic 422 / 401 未授权）不附 code 字段
    not_found = client.get("/api/nonexistent-route")
    assert not_found.status_code == 404
    assert "code" not in not_found.json()

    bad_query = client.get("/api/projects?limit=9999")
    assert bad_query.status_code == 422
    assert "code" not in bad_query.json()

    guarded = TestClient(create_app(tmp_path, token="tok"))
    unauth = guarded.get("/api/projects")
    assert unauth.status_code == 401
    assert "code" not in unauth.json()
