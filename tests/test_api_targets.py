"""Web 远程页：目标登记、探测、部署与失败映射（US-UI-005）。"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api.app import create_app
from ftflow.core.errors import ERROR_HOST_KEY_MISMATCH, ERROR_HOST_KEY_UNCONFIRMED, FtwError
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

        def unreachable(root: Path, alias: str, message: str = message) -> dict[str, object]:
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
        lambda root, alias: {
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

    def leaky(root: Path, alias: str) -> dict[str, object]:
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
