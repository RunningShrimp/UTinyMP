"""Web 远程页：目标登记、探测、部署与失败映射（US-UI-005）。"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ftflow.agent import tools
from ftflow.api import app as app_module
from ftflow.api import routes_targets
from ftflow.api.app import create_app
from ftflow.core import hardware, jobs, runtime_plan
from ftflow.core.errors import (
    ERROR_APPROVAL_REQUIRED,
    ERROR_HOST_KEY_MISMATCH,
    ERROR_HOST_KEY_UNCONFIRMED,
    EXIT_CONFIG,
    EXIT_NO_RUNTIME,
    EXIT_PREFLIGHT,
    FtwError,
)
from ftflow.core.workspace import init_workspace
from ftflow.deploy import remote


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return tmp_path


def test_target_add_list_remove(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    created = client.post(
        "/api/targets",
        json={"alias": "lab", "host": "10.0.0.5", "user": "rs", "port": 2222},
    )
    assert created.status_code == 201
    assert created.json()["host"] == "10.0.0.5"

    dup = client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    assert dup.status_code == 409

    listed = client.get("/api/targets")
    assert listed.status_code == 200
    assert listed.json()["count"] == 1
    assert listed.json()["targets"][0]["alias"] == "lab"

    removed = client.delete("/api/targets/lab")
    assert removed.status_code == 200
    assert client.get("/api/targets").json()["count"] == 0

    missing = client.delete("/api/targets/lab")
    assert missing.status_code == 404


def test_target_test_success_and_unreachable(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})

    monkeypatch.setattr(app_module.remote, "ensure_host_key", lambda *a, **k: "SHA256:x")
    monkeypatch.setattr(
        app_module.remote,
        "probe",
        lambda root, alias, *, with_hardware=False: {
            "alias": alias,
            "host": "10.0.0.5",
            "system": "Linux",
            "python": "3.12.4",
            "gpu": "nvidia-smi",
            "agent_dir_exists": False,
            "checked_at": "2026-11-09T00:00:00+0800",
        },
    )
    ok = client.post("/api/targets/lab/test")
    assert ok.status_code == 200
    assert ok.json()["system"] == "Linux"
    assert ok.json()["cli"] == "ftflow target test lab"

    def unreachable(
        root: Path, alias: str, *, with_hardware: bool = False
    ) -> dict[str, object]:
        raise FtwError("连不上 10.0.0.5", code=13, hint="确认 sshd 与端口")

    monkeypatch.setattr(app_module.remote, "probe", unreachable)
    failed = client.post("/api/targets/lab/test")
    assert failed.status_code == 502
    body = failed.json()
    assert body["type"] == "urn:ftflow:error:upstream"
    assert body["hint"] == "确认 sshd 与端口"
    assert str(workspace) not in failed.text


def test_target_test_failure_type_distinguishes_host_key_families(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """指纹错误的 Problem type 契约：待确认（可带 accept-new 重试）与已变更（绝不重试）分开。"""
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    monkeypatch.setattr(app_module.remote, "ensure_host_key", lambda *a, **k: "SHA256:x")

    cases = [
        (remote.HOST_KEY_CONFIRM_PREFIX, ERROR_HOST_KEY_UNCONFIRMED),
        (remote.HOST_KEY_MISMATCH_PREFIX, ERROR_HOST_KEY_MISMATCH),
        (remote.HOST_KEY_VERIFY_FAIL_PREFIX, ERROR_HOST_KEY_MISMATCH),
    ]
    for message, expected_type in cases:

        def unreachable(
            root: Path, alias: str, message: str = message, *, with_hardware: bool = False
        ) -> dict[str, object]:
            raise FtwError(f"{message}：lab = SHA256:aa", code=18, hint="先 target test 确认指纹")

        monkeypatch.setattr(app_module.remote, "probe", unreachable)
        body = client.post("/api/targets/lab/test").json()
        assert body["type"] == expected_type, message


def test_target_deploy_returns_result(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    seen: dict[str, object] = {}

    def fake_deploy(root: Path, alias: str, **kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return {
            "alias": alias, "status": "ready", "action": "started",
            "pid": 42, "port": 55051, "unit": str(kwargs.get("unit") or "systemd"),
        }

    monkeypatch.setattr(app_module.remote, "deploy", fake_deploy)
    response = client.post(
        "/api/targets/lab/deploy",
        json={"unit": "systemd", "force": False},
        headers={"Idempotency-Key": "t-1"},
    )
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "ready"
    assert body["unit"] == "systemd"
    assert body["cli"] == "ftflow target deploy lab"
    assert seen["unit"] == "systemd"


def test_target_status_when_agent_missing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    monkeypatch.setattr(
        app_module.remote,
        "status",
        lambda root, alias: {
            "alias": alias, "running": False, "installed": False,
            "pid": 0, "port": 0, "version": None,
        },
    )
    response = client.get("/api/targets/lab/status")
    assert response.status_code == 200
    assert response.json()["installed"] is False


def test_target_test_accepts_new_host_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    seen: dict[str, object] = {}

    def fake_ensure(root: Path, alias: str, accept_new: bool = False) -> str:
        seen["accept_new"] = accept_new
        return "SHA256:abc"

    monkeypatch.setattr(app_module.remote, "ensure_host_key", fake_ensure)
    monkeypatch.setattr(
        app_module.remote,
        "probe",
        lambda root, alias, *, with_hardware=False: {
            "alias": alias, "host": "10.0.0.5", "system": "Linux",
            "python": "3.12.4", "gpu": None, "agent_dir_exists": True,
            "checked_at": "",
        },
    )
    response = client.post("/api/targets/lab/test", json={"accept_new_host_key": True})
    assert response.status_code == 200
    assert seen["accept_new"] is True


def test_target_add_and_list_do_not_echo_key(workspace: Path) -> None:
    """私钥路径只在登记里存：add 与 list 的响应都不回显 key 字段。"""
    client = TestClient(create_app(workspace))
    created = client.post(
        "/api/targets",
        json={"alias": "lab", "host": "10.0.0.5", "key": "/Users/rs/.ssh/id_ed25519"},
    )
    assert created.status_code == 201
    assert "key" not in created.json()

    listed = client.get("/api/targets")
    assert listed.status_code == 200
    for row in listed.json()["targets"]:
        assert "key" not in row

    # 登记存储里仍保留 key：ssh -i 还要用它。
    stored = remote.list_remotes(workspace)["lab"]
    assert stored["key"].endswith("id_ed25519")


def test_unknown_alias_maps_to_404_problem(workspace: Path) -> None:
    """404 判据换成 RemoteNotFound 类型：不再靠消息里的「不存在」子串猜。"""
    client = TestClient(create_app(workspace))
    resp = client.post("/api/targets/nope/test")
    assert resp.status_code == 404
    assert resp.json()["type"] == "urn:ftflow:error:not-found"
    resp = client.get("/api/targets/nope/status")
    assert resp.status_code == 404
    assert resp.json()["type"] == "urn:ftflow:error:not-found"


def test_target_failure_scrubs_workspace_paths(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端失败消息里的本机绝对路径要压掉，不能原样回给浏览器。"""
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    monkeypatch.setattr(app_module.remote, "ensure_host_key", lambda *a, **k: "SHA256:x")

    def leaky(
        root: Path, alias: str, *, with_hardware: bool = False
    ) -> dict[str, object]:
        raise FtwError(f"配置坏了：{workspace}/state/remotes.json", code=2)

    monkeypatch.setattr(app_module.remote, "probe", leaky)
    resp = client.post("/api/targets/lab/test")
    assert resp.status_code == 422
    assert str(workspace) not in resp.text
    assert "remotes.json" in resp.json()["detail"]


def test_targets_list_returns_problem_on_corrupt_state(workspace: Path) -> None:
    """登记文件损坏：remote._read 抛 EXIT_CONFIG(2)，按 ADR-0021 统一返回 422 Problem + code=2。"""
    (workspace / "state" / "remotes.json").write_text("{broken", encoding="utf-8")
    client = TestClient(create_app(workspace), raise_server_exceptions=False)
    resp = client.get("/api/targets")
    assert resp.status_code == 422
    body = resp.json()
    assert body["status"] == 422
    assert body["type"] == "urn:ftflow:error:validation"
    assert body["code"] == 2
    assert body["title"]
    assert body["instance"] == "/api/targets"


def test_deploy_rejects_illegal_python_path(workspace: Path) -> None:
    """python 会拼进远端 shell 与 systemd unit：特殊字符在边界 422。"""
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    resp = client.post(
        "/api/targets/lab/deploy",
        json={"python": "/opt/x'; rm -rf /", "unit": "nohup"},
        headers={"Idempotency-Key": "d-1"},
    )
    assert resp.status_code == 422
    assert resp.json()["type"] == "urn:ftflow:error:validation"


def _idempotency_rows(workspace: Path) -> list[tuple[str, str, str | None]]:
    db_path = jobs.store_path(workspace)
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT scope, key, job_id FROM idempotency ORDER BY scope, key")
        return [(str(r[0]), str(r[1]), None if r[2] is None else str(r[2])) for r in rows]
    finally:
        conn.close()


def test_target_add_request_validation_parity(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    bad_payloads = [
        {"alias": "u1", "host": "10.0.0.5", "user": "-oProxyCommand=id"},
        {"alias": "u2", "host": "10.0.0.5", "user": "root\n"},
        {"alias": "h1", "host": "[::1]"},
        {"alias": "h2", "host": "10.0.0.5 bad"},
        {"alias": "h3", "host": "10.0.0.5\n"},
        {"alias": "h4", "host": "10.0.0.5\x00"},
        {"alias": "h5", "host": "-bad-host"},
        {"alias": "k1", "host": "10.0.0.5", "key": "-secret-key-flag"},
        {"alias": "k2", "host": "10.0.0.5", "key": "/home/rs/../private_key"},
        {"alias": "k3", "host": "10.0.0.5", "key": "/home/rs/.ssh/id\nsecret"},
        {"alias": "k4", "host": "10.0.0.5", "key": "/home/rs/.ssh/id\x00secret"},
        {"alias": "k5", "host": "10.0.0.5", "key": ""},
        {"alias": "k6", "host": "10.0.0.5", "key": "   "},
    ]
    for payload in bad_payloads:
        resp = client.post("/api/targets", json=payload)
        assert resp.status_code == 422, payload
        if "key" in payload and payload["key"].strip():
            assert payload["key"] not in resp.text

    valid = client.post(
        "/api/targets",
        json={
            "alias": "v6",
            "host": "2001:db8::1",
            "user": "_svc.1-a",
            "key": "/Users/rs/.ssh/id_ed25519",
        },
    )
    assert valid.status_code == 201
    assert valid.json()["host"] == "2001:db8::1"
    assert "key" not in valid.json()
    assert valid.json()["has_key"] is True


def test_target_parse_ssh_command(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    ok = client.post(
        "/api/targets/parse",
        json={"command": "ssh -p 2222 -i ~/.ssh/id_ed25519 root@2001:db8::1"},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["host"] == "2001:db8::1"
    assert body["user"] == "root"
    assert body["port"] == 2222
    assert body["key"] is not None and body["key"].endswith(".ssh/id_ed25519")

    rejected = [
        "ssh -o ProxyCommand=id root@10.0.0.5",
        "ssh -p 22 -p 2222 root@10.0.0.5",
        "ssh root@10.0.0.5; id",
        "ssh root@[::1]",
        "ssh root@10.0.0.5\n",
    ]
    for cmd in rejected:
        resp = client.post("/api/targets/parse", json={"command": cmd})
        assert resp.status_code == 422, cmd
        assert resp.json()["code"] == 2

    for bad in ("", "a" * 1025):
        resp = client.post("/api/targets/parse", json={"command": bad})
        assert resp.status_code == 422
        assert "code" not in resp.json()


def test_target_bootstrap_key_success_and_scrubs_secret(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    secret = "s3cr3t-passphrase-99"
    seen: dict[str, object] = {}

    def fake_bootstrap(
        root: Path, alias: str, password: str, *, accept_new_host_key: bool = False
    ) -> dict[str, object]:
        seen["alias"] = alias
        seen["password"] = password
        seen["accept_new_host_key"] = accept_new_host_key
        return {
            "alias": alias,
            "bootstrapped": True,
            "fingerprint": "SHA256:abc",
            "key": "/home/rs/.ftflow/id_ed25519",
            "note": f"{workspace} {password}",
        }

    monkeypatch.setattr(app_module.remote, "bootstrap_public_key", fake_bootstrap)
    resp = client.post(
        "/api/targets/lab/bootstrap-key",
        json={"password": secret, "accept_new_host_key": True},
        headers={"Idempotency-Key": "bk-1"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert seen == {"alias": "lab", "password": secret, "accept_new_host_key": True}
    assert body["bootstrapped"] is True
    assert body["fingerprint"] == "SHA256:abc"
    assert body["cli"] == "ftflow target test lab"
    assert "key" not in body
    assert secret not in resp.text
    assert str(workspace) not in resp.text
    assert _idempotency_rows(workspace) == []


def test_target_bootstrap_key_validation_never_echoes_secret(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    cases = [
        ("", ()),
        ("X" * 1025, ("X" * 20,)),
        ("pw-cr\r-end", ("pw-cr", "-end")),
        ("pw-lf\n-end", ("pw-lf", "-end")),
        ("pw-nul\x00-end", ("pw-nul", "-end")),
    ]
    for value, fragments in cases:
        resp = client.post("/api/targets/lab/bootstrap-key", json={"password": value})
        assert resp.status_code == 422
        for fragment in fragments:
            assert fragment not in resp.text


def test_target_bootstrap_key_serializes_with_target_lock(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lock-lab", "host": "10.0.0.5"})
    guard = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def fake_bootstrap(
        root: Path, alias: str, password: str, *, accept_new_host_key: bool = False
    ) -> dict[str, object]:
        with guard:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        time.sleep(0.05)
        with guard:
            state["active"] -= 1
        return {"alias": alias, "bootstrapped": True, "fingerprint": "SHA256:ok"}

    monkeypatch.setattr(app_module.remote, "bootstrap_public_key", fake_bootstrap)

    def invoke(_idx: int) -> int:
        resp = client.post("/api/targets/lock-lab/bootstrap-key", json={"password": "pw-ok"})
        return resp.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(invoke, range(2)))
    assert statuses == [200, 200]
    assert state["max_active"] == 1
    assert isinstance(routes_targets._target_lock("lock-lab"), type(threading.Lock()))


def test_target_bootstrap_key_error_scrubbing_and_mapping(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    secret = "top-secret-err-pw"
    not_found = remote.RemoteNotFound.__new__(remote.RemoteNotFound)
    FtwError.__init__(not_found, f"远程目标不存在：{secret}", code=2, hint=f"hint-{secret}")
    cases = [
        (not_found, 404, "urn:ftflow:error:not-found"),
        (
            FtwError(
                f"{remote.HOST_KEY_CONFIRM_PREFIX}：lab {secret}",
                code=18,
                hint=f"confirm {secret}",
            ),
            502,
            ERROR_HOST_KEY_UNCONFIRMED,
        ),
        (
            FtwError(f"{remote.HOST_KEY_MISMATCH_PREFIX}：lab {secret}", code=18),
            502,
            ERROR_HOST_KEY_MISMATCH,
        ),
        (
            FtwError(f"{remote.HOST_KEY_VERIFY_FAIL_PREFIX}：lab {secret}", code=18),
            502,
            ERROR_HOST_KEY_MISMATCH,
        ),
        (
            FtwError(f"连不上 10.0.0.5：{secret}", code=13, hint=f"check {secret}"),
            502,
            "urn:ftflow:error:upstream",
        ),
    ]
    for exc, expected_status, expected_type in cases:

        def fail(
            root: Path,
            alias: str,
            password: str,
            *,
            accept_new_host_key: bool = False,
            err: FtwError = exc,
        ) -> dict[str, object]:
            raise err

        monkeypatch.setattr(app_module.remote, "bootstrap_public_key", fail)
        resp = client.post("/api/targets/lab/bootstrap-key", json={"password": secret})
        assert resp.status_code == expected_status
        assert resp.json()["type"] == expected_type
        assert secret not in resp.text
        if exc.hint and secret in exc.hint:
            assert "***" in resp.json()["hint"]


def test_target_bootstrap_key_unexpected_exception_hides_secret_and_traceback(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client = TestClient(create_app(workspace), raise_server_exceptions=False)
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    secret = "ultra-secret-boom-42"

    def boom(
        root: Path, alias: str, password: str, *, accept_new_host_key: bool = False
    ) -> dict[str, object]:
        raise RuntimeError(f"boom-{password}")

    monkeypatch.setattr(app_module.remote, "bootstrap_public_key", boom)
    with caplog.at_level(logging.DEBUG):
        resp = client.post("/api/targets/lab/bootstrap-key", json={"password": secret})
    assert resp.status_code == 500
    body = resp.json()
    assert body["type"] == "urn:ftflow:error:internal"
    assert body["detail"] == "公钥引导失败"
    assert secret not in resp.text
    assert "boom" not in resp.text
    assert "Traceback" not in resp.text
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_target_list_returns_local_build_hardware_drift_and_strips_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    remote.add_remote(workspace, "alpha", "10.0.0.1", key="/Users/rs/.ssh/id_ed25519")
    remote.add_remote(workspace, "beta", "10.0.0.2")
    remote.add_remote(workspace, "gamma", "10.0.0.3")
    stored = remote._read(workspace)
    stored["alpha"]["build"] = "old-build"
    stored["gamma"]["build"] = "cur-build"
    remote._write(workspace, stored)
    cached_profile = hardware.HardwareProfile(
        target="alpha",
        accelerator="cuda",
        gpu_name="RTX 4090",
        vram_total_mib=24564,
        bf16_supported=True,
        arch="x86_64",
        collected_at="2026-12-27T00:00:00+00:00",
    )

    def fake_load_cached(alias: str) -> hardware.HardwareProfile | None:
        if alias == "alpha":
            return cached_profile
        if alias == "beta":
            raise FtwError("corrupt hardware cache")
        raise OSError("disk error")

    monkeypatch.setattr(app_module.remote, "local_build", lambda: "cur-build")
    monkeypatch.setattr(hardware, "load_cached", fake_load_cached)

    resp = client.get("/api/targets")
    assert resp.status_code == 200
    body = resp.json()
    assert body["local_build"] == "cur-build"
    assert body["count"] == 3
    by_alias = {row["alias"]: row for row in body["targets"]}
    assert "key" not in by_alias["alpha"]
    assert by_alias["alpha"]["has_key"] is True
    assert by_alias["alpha"]["drift"] is True
    assert by_alias["alpha"]["hardware"]["gpu_name"] == "RTX 4090"
    assert by_alias["beta"]["has_key"] is False
    assert by_alias["beta"]["drift"] is False
    assert by_alias["beta"]["hardware"] is None
    assert by_alias["gamma"]["has_key"] is False
    assert by_alias["gamma"]["drift"] is False
    assert by_alias["gamma"]["hardware"] is None


def test_target_test_passes_with_hardware_true(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    seen: dict[str, object] = {}

    def fake_probe(root: Path, alias: str, *, with_hardware: bool = False) -> dict[str, object]:
        seen["with_hardware"] = with_hardware
        return {
            "alias": alias, "host": "10.0.0.5", "system": "Linux",
            "python": "3.12.4", "gpu": "nvidia-smi", "agent_dir_exists": True,
            "checked_at": "",
        }

    monkeypatch.setattr(app_module.remote, "ensure_host_key", lambda *a, **k: "SHA256:x")
    monkeypatch.setattr(app_module.remote, "probe", fake_probe)
    resp = client.post("/api/targets/lab/test")
    assert resp.status_code == 200
    assert seen["with_hardware"] is True


def test_target_deploy_running_jobs_gate_and_confirm(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})

    def blocked(root: Path, alias: str, **kwargs: object) -> dict[str, object]:
        raise remote.RunningJobsError(alias, 1)

    monkeypatch.setattr(app_module.remote, "deploy", blocked)
    denied = client.post("/api/targets/lab/deploy", json={"unit": "auto"})
    assert denied.status_code == 409
    body = denied.json()
    assert body["code"] == 6
    assert body["type"] == ERROR_APPROVAL_REQUIRED
    assert body["running_jobs"] == 1
    assert body["hint"]

    seen: dict[str, object] = {}

    def allowed(root: Path, alias: str, **kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return {"alias": alias, "status": "ready", "action": "restarted"}

    monkeypatch.setattr(app_module.remote, "deploy", allowed)
    ok = client.post(
        "/api/targets/lab/deploy",
        json={"unit": "nohup", "confirm_with_running_jobs": True},
    )
    assert ok.status_code == 202
    assert seen["confirm_with_running_jobs"] is True


def test_target_deploy_status_error_fails_closed(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    monkeypatch.setattr(app_module.remote, "ensure_host_key", lambda *a, **k: "SHA256:ok")
    monkeypatch.setattr(
        app_module.remote,
        "_check_preflight_disk",
        lambda _target: {"system": "Linux", "disk_kb": 10 * 1024 * 1024},
    )
    monkeypatch.setattr(app_module.remote, "_resolve_python", lambda *_a: "python3.12")
    cases = [
        (FtwError("连不上 10.0.0.5", code=13), "urn:ftflow:error:upstream"),
        (
            FtwError(f"{remote.HOST_KEY_MISMATCH_PREFIX}：lab = SHA256:bad", code=18),
            ERROR_HOST_KEY_MISMATCH,
        ),
    ]
    for err, expected_type in cases:
        seen = {"called": False}

        def fail_status(
            root: Path,
            alias: str,
            exc: FtwError = err,
            seen: dict[str, bool] = seen,
        ) -> dict[str, object]:
            seen["called"] = True
            raise exc

        monkeypatch.setattr(app_module.remote, "status", fail_status)
        resp = client.post("/api/targets/lab/deploy", json={"unit": "auto"})
        assert seen["called"] is True
        assert resp.status_code == 502
        assert resp.json()["type"] == expected_type


def test_target_optional_idempotency_bad_headers_and_omission(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    created = client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    assert created.status_code == 201
    assert _idempotency_rows(workspace) == []

    for bad_key in ("", "   ", "k" * 65):
        headers = {"Idempotency-Key": bad_key}
        assert client.post(
            "/api/targets", json={"alias": "lab2", "host": "10.0.0.6"}, headers=headers
        ).status_code == 400
        assert client.delete("/api/targets/lab", headers=headers).status_code == 400
        assert client.post(
            "/api/targets/lab/deploy", json={"unit": "auto"}, headers=headers
        ).status_code == 400


def test_target_optional_idempotency_add_remove_deploy(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    add_body = {"alias": "lab", "host": "10.0.0.5", "key": "/Users/rs/.ssh/id_ed25519"}
    first = client.post("/api/targets", json=add_body, headers={"Idempotency-Key": "add-1"})
    assert first.status_code == 201
    rows = _idempotency_rows(workspace)
    assert [(s, k) for s, k, _ in rows] == [("target:add:lab", "add-1")]
    assert "id_ed25519" not in (rows[0][2] or "")

    replay = client.post("/api/targets", json=add_body, headers={"Idempotency-Key": "add-1"})
    assert replay.status_code == 201
    assert replay.json() == first.json()
    assert "job_id" not in replay.json()

    conflict = client.post(
        "/api/targets",
        json={"alias": "lab", "host": "10.0.0.6"},
        headers={"Idempotency-Key": "add-1"},
    )
    assert conflict.status_code == 409
    assert conflict.json()["code"] == 2

    dup = client.post("/api/targets", json=add_body, headers={"Idempotency-Key": "add-2"})
    assert dup.status_code == 409
    assert ("target:add:lab", "add-2") not in [(s, k) for s, k, _ in _idempotency_rows(workspace)]

    calls = {"n": 0}
    outcomes: list[object] = [
        remote.RunningJobsError("lab", 2),
        FtwError("连不上远端", code=13),
        {"alias": "lab", "status": "ready", "action": "restarted"},
    ]

    def fake_deploy(root: Path, alias: str, **kwargs: object) -> dict[str, object]:
        calls["n"] += 1
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, dict)
        return dict(outcome)

    monkeypatch.setattr(app_module.remote, "deploy", fake_deploy)
    assert client.post(
        "/api/targets/lab/deploy", json={"unit": "auto"}, headers={"Idempotency-Key": "dep-1"}
    ).status_code == 409
    assert client.post(
        "/api/targets/lab/deploy", json={"unit": "auto"}, headers={"Idempotency-Key": "dep-1"}
    ).status_code == 502
    dep_ok = client.post(
        "/api/targets/lab/deploy",
        json={"unit": "auto", "confirm_with_running_jobs": True},
        headers={"Idempotency-Key": "dep-1"},
    )
    assert dep_ok.status_code == 202
    dep_replay = client.post(
        "/api/targets/lab/deploy",
        json={"unit": "auto", "confirm_with_running_jobs": True},
        headers={"Idempotency-Key": "dep-1"},
    )
    assert dep_replay.status_code == 202
    assert dep_replay.json() == dep_ok.json()
    assert "job_id" not in dep_replay.json()
    assert calls["n"] == 3
    assert client.post(
        "/api/targets/lab/deploy",
        json={"unit": "auto", "force": True},
        headers={"Idempotency-Key": "dep-1"},
    ).status_code == 409
    assert ("target:deploy:lab", "dep-1") in [(s, k) for s, k, _ in _idempotency_rows(workspace)]

    rm_miss = client.delete("/api/targets/nope", headers={"Idempotency-Key": "rm-miss"})
    assert rm_miss.status_code == 404
    assert ("target:remove:nope", "rm-miss") not in [
        (s, k) for s, k, _ in _idempotency_rows(workspace)
    ]
    rm_ok = client.delete("/api/targets/lab", headers={"Idempotency-Key": "rm-1"})
    assert rm_ok.status_code == 200
    rm_replay = client.delete("/api/targets/lab", headers={"Idempotency-Key": "rm-1"})
    assert rm_replay.status_code == 200
    assert rm_replay.json() == rm_ok.json()
    assert "job_id" not in rm_replay.json()
    assert ("target:remove:lab", "rm-1") in [(s, k) for s, k, _ in _idempotency_rows(workspace)]


def _write_runtime_project(
    workspace: Path, name: str, runtime_cfg: dict[str, object] | None = None
) -> Path:
    proj_dir = workspace / "projects" / name
    proj_dir.mkdir(parents=True, exist_ok=True)
    spec_data: dict[str, object] = {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": name},
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": "datasets/source/raw.jsonl"}],
            "pipeline": [{"id": "inspect"}, {"id": "split", "with": {"train": 0.9}}],
        },
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct", "source": "modelscope"},
        "training": {"steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}]},
    }
    if runtime_cfg is not None:
        spec_data["runtime"] = runtime_cfg
    (proj_dir / "project.yaml").write_text(yaml.safe_dump(spec_data), encoding="utf-8")
    return proj_dir


def _cuda_env(
    workspace: Path,
    *,
    source: str = "remote",
    cuda: str = "13.0",
    podman: bool = True,
    docker: bool = False,
) -> runtime_plan.TargetEnvironment:
    return runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version=cuda,
        gpu_count=1,
        podman_available=podman,
        podman_working=podman,
        docker_available=docker,
        docker_working=docker,
        python_executable=f"{workspace}/venv/bin/python",
        managed_venv_python=f"{workspace}/.ftflow/venv/bin/python",
        source="remote" if source == "remote" else "local",
    )


def test_target_runtime_plan_order_default_gpu_image_and_explicit_image(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_runtime_project(workspace, "default-proj")
    _write_runtime_project(
        workspace,
        "custom-proj",
        {"mode": "container", "engine": "docker", "image": "custom/gpu:1.0"},
    )
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    order: list[str] = []

    def fake_ensure(root: Path, alias: str, accept_new: bool = False) -> str:
        order.append(f"ensure:{accept_new}")
        return "SHA256:x"

    def fake_probe(root: Path, alias: str) -> runtime_plan.TargetEnvironment:
        order.append("probe")
        return _cuda_env(workspace, docker=True)

    monkeypatch.setattr(app_module.remote, "ensure_host_key", fake_ensure)
    monkeypatch.setattr(app_module.remote, "probe_environment", fake_probe)

    plain = client.get("/api/targets/lab/runtime-plan")
    assert plain.status_code == 200
    assert order == ["ensure:False", "probe"]
    assert plain.json()["plan"]["mode"] == "container"
    assert plain.json()["plan"]["image"] == runtime_plan.DEFAULT_GPU_IMAGE
    assert str(workspace) not in plain.text

    default_resp = client.get("/api/targets/lab/runtime-plan?project=default-proj")
    assert default_resp.status_code == 200
    assert default_resp.json()["plan"]["image"] == "ftflow-train-gpu:0.1"

    custom_resp = client.get("/api/targets/lab/runtime-plan?project=custom-proj")
    assert custom_resp.status_code == 200
    assert custom_resp.json()["plan"]["image"] == "custom/gpu:1.0"
    assert custom_resp.json()["plan"]["engine"] == "docker"


def test_target_runtime_plan_error_mapping(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_runtime_project(workspace, "need-container", {"mode": "container"})
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})

    for bad_alias in ("_bad", "-bad", ".bad", "a..b", "a" * 33):
        resp = client.get(f"/api/targets/{bad_alias}/runtime-plan")
        assert resp.status_code == 422, bad_alias

    assert client.get("/api/targets/lab/runtime-plan?project=../escape").status_code == 404
    assert client.get("/api/targets/lab/runtime-plan?project=missing").status_code == 404

    monkeypatch.setattr(app_module.remote, "ensure_host_key", lambda *a, **k: "SHA256:x")
    monkeypatch.setattr(
        app_module.remote,
        "probe_environment",
        lambda _r, _a: (_ for _ in ()).throw(remote.RemoteNotFound("nope")),
    )
    assert client.get("/api/targets/lab/runtime-plan").status_code == 404

    monkeypatch.setattr(
        app_module.remote,
        "probe_environment",
        lambda _r, _a: (_ for _ in ()).throw(FtwError("ssh unreachable", code=13)),
    )
    assert client.get("/api/targets/lab/runtime-plan").status_code == 502

    # 规划期 CUDA < 11.8 (code=10) 必须翻 422，不得误经 target_failure 翻成 507。
    monkeypatch.setattr(
        app_module.remote, "probe_environment", lambda _r, _a: _cuda_env(workspace, cuda="11.4")
    )
    old_cuda = client.get("/api/targets/lab/runtime-plan")
    assert old_cuda.status_code == 422
    assert old_cuda.json()["code"] == EXIT_PREFLIGHT

    # 显式 mode=container 且无可用引擎 (EXIT_NO_RUNTIME=16) 翻 503。
    monkeypatch.setattr(
        app_module.remote,
        "probe_environment",
        lambda _r, _a: _cuda_env(workspace, podman=False, docker=False),
    )
    no_rt = client.get("/api/targets/lab/runtime-plan?project=need-container")
    assert no_rt.status_code == 503
    assert no_rt.json()["code"] == EXIT_NO_RUNTIME


def test_local_runtime_plan_and_app_adapter_wiring(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_runtime_project(workspace, "default-proj")
    _write_runtime_project(workspace, "custom-proj", {"image": "custom/local:2.0"})
    app = create_app(workspace)
    client = TestClient(app)
    monkeypatch.setattr(
        runtime_plan, "collect_local_environment", lambda: _cuda_env(workspace, source="local")
    )

    plain = client.get("/api/runtime/plan")
    assert plain.status_code == 200
    assert plain.json()["plan"]["image"] == "ftflow-train-gpu:0.1"
    assert str(workspace) not in plain.text

    proj_default = client.get("/api/runtime/plan?project=default-proj")
    assert proj_default.status_code == 200
    assert proj_default.json()["plan"]["image"] == "ftflow-train-gpu:0.1"

    proj_custom = client.get("/api/runtime/plan?project=custom-proj")
    assert proj_custom.status_code == 200
    assert proj_custom.json()["plan"]["image"] == "custom/local:2.0"

    assert client.get("/api/runtime/plan?project=missing").status_code == 404

    adapter = app.state.ctx.executors_map[tools.EXEC_RUNTIME_PLAN]
    assert adapter(workspace, "local", "default-proj")["plan"]["image"] == "ftflow-train-gpu:0.1"
    assert adapter(workspace, "local", "custom-proj")["plan"]["image"] == "custom/local:2.0"
    with pytest.raises(FtwError) as bad_proj:
        adapter(workspace, "local", "../escape")
    assert bad_proj.value.code == EXIT_CONFIG

    order: list[str] = []
    monkeypatch.setattr(
        app_module.remote,
        "ensure_host_key",
        lambda _r, _a, accept_new=False: order.append(f"ensure:{accept_new}") or "SHA256:x",
    )
    monkeypatch.setattr(
        app_module.remote,
        "probe_environment",
        lambda _r, _a: order.append("probe") or _cuda_env(workspace),
    )
    remote_res = adapter(workspace, "lab", "default-proj")
    assert order == ["ensure:False", "probe"]
    assert remote_res["plan"]["image"] == "ftflow-train-gpu:0.1"

    monkeypatch.setattr(
        runtime_plan,
        "collect_local_environment",
        lambda: _cuda_env(workspace, source="local", cuda="11.4"),
    )
    old_cuda = client.get("/api/runtime/plan")
    assert old_cuda.status_code == 422
    assert old_cuda.json()["code"] == EXIT_PREFLIGHT


def _assert_runtime_plan_project_rejected(
    client: TestClient, app: FastAPI, root: Path, bad_proj: str
) -> None:
    expected_detail = f"工程不存在：{bad_proj}"
    for url in (
        f"/api/targets/lab/runtime-plan?project={bad_proj}",
        f"/api/runtime/plan?project={bad_proj}",
    ):
        resp = client.get(url)
        assert resp.status_code == 404
        assert resp.json()["detail"] == expected_detail
    with pytest.raises(FtwError) as adapter_err:
        app.state.ctx.executors_map[tools.EXEC_RUNTIME_PLAN](root, "local", bad_proj)
    assert adapter_err.value.code == EXIT_CONFIG


def test_runtime_plan_rejects_symlink_chains_and_newline_alias(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_runtime_project(workspace, "other-proj")
    sym_yaml_dir = workspace / "projects" / "sym-yaml"
    sym_yaml_dir.mkdir(parents=True)
    outside_yaml = tmp_path / "outside.yaml"
    outside_yaml.write_text(
        (workspace / "projects" / "other-proj" / "project.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (sym_yaml_dir / "project.yaml").symlink_to(outside_yaml)
    dangling_yaml_dir = workspace / "projects" / "sym-dangling"
    dangling_yaml_dir.mkdir(parents=True)
    (dangling_yaml_dir / "project.yaml").symlink_to(
        tmp_path.parent / f"{workspace.name}-missing.yaml"
    )
    (workspace / "projects" / "sym-dir").symlink_to(workspace / "projects" / "other-proj")

    app = create_app(workspace)
    client = TestClient(app)
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    monkeypatch.setattr(
        runtime_plan, "collect_local_environment", lambda: _cuda_env(workspace, source="local")
    )

    assert client.get("/api/targets/lab%0A/runtime-plan").status_code == 422
    for bad_proj in ("sym-yaml", "sym-dangling", "sym-dir"):
        _assert_runtime_plan_project_rejected(client, app, workspace, bad_proj)

    sym_ws = tmp_path / "sym-ws"
    init_workspace(sym_ws, "sym-ws")
    outside_projects = tmp_path / "outside-projects"
    ext_proj = outside_projects / "ext-proj"
    ext_proj.mkdir(parents=True)
    (ext_proj / "project.yaml").write_text(
        outside_yaml.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (sym_ws / "projects").rmdir()
    (sym_ws / "projects").symlink_to(outside_projects)
    sym_app = create_app(sym_ws)
    sym_client = TestClient(sym_app)
    sym_client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    _assert_runtime_plan_project_rejected(sym_client, sym_app, sym_ws, "ext-proj")


def test_runtime_plan_tool_end_to_end_via_app_executors_map(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_runtime_project(workspace, "default-proj")
    app = create_app(workspace)
    monkeypatch.setattr(
        runtime_plan, "collect_local_environment", lambda: _cuda_env(workspace, source="local")
    )
    result = tools.run_tool(
        tools.TOOL_RUNTIME_PLAN,
        {"target": "local", "project": "default-proj"},
        executors={"root": workspace, **app.state.ctx.executors_map},
    )
    assert result["target"] == "local"
    assert result["plan"]["image"] == "ftflow-train-gpu:0.1"
    assert str(workspace) not in str(result)
