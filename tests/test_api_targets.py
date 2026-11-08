"""Web 远程页：目标登记、探测、部署与失败映射（US-UI-005）。"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api.app import create_app
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace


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
        lambda root, alias: {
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

    def unreachable(root: Path, alias: str) -> dict[str, object]:
        raise FtwError("连不上 10.0.0.5", code=13, hint="确认 sshd 与端口")

    monkeypatch.setattr(app_module.remote, "probe", unreachable)
    failed = client.post("/api/targets/lab/test")
    assert failed.status_code == 502
    body = failed.json()
    assert body["type"] == "urn:ftflow:error:upstream"
    assert body["hint"] == "确认 sshd 与端口"
    assert str(workspace) not in failed.text


def test_target_deploy_returns_result(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(workspace))
    client.post("/api/targets", json={"alias": "lab", "host": "10.0.0.5"})
    monkeypatch.setattr(
        app_module.remote,
        "deploy",
        lambda root, alias, **kwargs: {
            "alias": alias, "status": "ready", "action": "started",
            "pid": 42, "port": 55051, "unit": "systemd",
        },
    )
    response = client.post(
        "/api/targets/lab/deploy",
        json={"unit": "auto", "force": False},
        headers={"Idempotency-Key": "t-1"},
    )
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "ready"
    assert body["unit"] == "systemd"
    assert body["cli"] == "ftflow target deploy lab"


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
        lambda root, alias: {
            "alias": alias, "host": "10.0.0.5", "system": "Linux",
            "python": "3.12.4", "gpu": None, "agent_dir_exists": True,
            "checked_at": "",
        },
    )
    response = client.post("/api/targets/lab/test", json={"accept_new_host_key": True})
    assert response.status_code == 200
    assert seen["accept_new"] is True
