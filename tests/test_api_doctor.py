"""Web 环境体检 API 测试（REQ-ONB-004）：只读脱敏、别名校验、R1/R4/R7 守卫与幂等重放。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import doctor, jobs
from ftflow.core.errors import ERROR_APPROVAL_REQUIRED, EXIT_APPROVAL, EXIT_CONCURRENT
from ftflow.core.paths import WORKSPACE_CACHE_DIR
from ftflow.core.workspace import init_workspace
from ftflow.deploy import remote


def _snapshot_tree(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


def _mock_remote_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        remote, "ensure_host_key", lambda root, alias, accept_new=False: "SHA256:pin"
    )
    monkeypatch.setattr(
        remote,
        "probe",
        lambda root, alias: {
            "alias": alias,
            "host": "10.0.0.9",
            "system": "Linux",
            "python": "Python 3.12.4",
            "gpu": "/usr/bin/nvidia-smi",
        },
    )
    monkeypatch.setattr(
        remote,
        "status",
        lambda root, alias: {
            "alias": alias,
            "installed": True,
            "running": True,
            "pid": 456,
            "port": 55200,
            "version": "0.1.0",
        },
    )


def test_api_doctor_readonly_and_scrubbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /api/doctor 零副作用、不泄工作区绝对路径、校验 target 且不污染全局回调。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    shutil.rmtree(root / "state")
    shutil.rmtree(root / WORKSPACE_CACHE_DIR)
    doctor.register_remote_checker(None)

    client = TestClient(create_app(root))
    assert doctor._REMOTE_CHECKER is None

    before = _snapshot_tree(root)
    resp = client.get("/api/doctor")
    assert resp.status_code == 200
    assert _snapshot_tree(root) == before
    assert str(root) not in resp.text
    assert str(root.resolve()) not in resp.text

    body = resp.json()
    assert set(body) == {"ok", "target", "checks", "plan"}
    assert body["target"] is None
    assert any(item["id"] == "workspace_ready" and not item["ok"] for item in body["checks"])
    assert body["plan"]

    for bad in ("../etc", "-gpu1", ".hidden", "gpu 1", "a" * 33):
        bad_resp = client.get("/api/doctor", params={"target": bad})
        assert bad_resp.status_code == 422, bad
        bad_fix = client.post(
            "/api/doctor/fix",
            headers={"Idempotency-Key": f"bad-{len(bad)}-{abs(hash(bad))}"},
            json={"confirm": True, "target": bad},
        )
        assert bad_fix.status_code == 422, bad

    _mock_remote_ok(monkeypatch)
    rem_resp = client.get("/api/doctor", params={"target": "gpu1"})
    assert rem_resp.status_code == 200
    assert doctor._REMOTE_CHECKER is None
    rem_ids = {item["id"]: item["ok"] for item in rem_resp.json()["checks"]}
    assert rem_ids["remote_host_key"] is True
    assert rem_ids["remote_ssh"] is True
    assert rem_ids["remote_gpu"] is True
    assert rem_ids["remote_agent"] is True


def test_api_doctor_fix_guards_and_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/doctor/fix 守卫缺键 400、R4 码 6、R1/R7 码 17、审计落盘与幂等重放。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    shutil.rmtree(root / WORKSPACE_CACHE_DIR)
    doctor.register_remote_checker(None)
    client = TestClient(create_app(root))

    # 缺 Idempotency-Key → 400
    assert client.post("/api/doctor/fix", json={"confirm": True}).status_code == 400

    # confirm=False 且有待修项 → 409 (EXIT_APPROVAL=6)
    denied = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "doc-deny"},
        json={"confirm": False},
    )
    assert denied.status_code == 409
    assert denied.json()["code"] == EXIT_APPROVAL
    assert denied.json()["type"] == ERROR_APPROVAL_REQUIRED
    assert not (root / WORKSPACE_CACHE_DIR).exists()
    assert not (root / "agent" / "audit" / "doctor.jsonl").exists()

    # running/lost 任务 → 409 (EXIT_CONCURRENT=17)
    job_id = "job-doc-lost"
    jobs.create_job(root, job_id, "demo", "train.sft", "train", f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)
    jobs.mark_lost(root, job_id, "ssh disconnected")

    blocked = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "doc-block"},
        json={"confirm": True},
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == EXIT_CONCURRENT
    assert not (root / WORKSPACE_CACHE_DIR).exists()
    assert not (root / "agent" / "audit" / "doctor.jsonl").exists()

    # 结束任务后 confirm=True 修复并写入审计（approved_by=web:confirmed），且 after 透传远端检查
    jobs.mark_finished(root, job_id, 0)
    _mock_remote_ok(monkeypatch)
    fixed = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "doc-fix-1"},
        json={"confirm": True, "target": "gpu1"},
    )
    assert fixed.status_code == 200
    assert str(root) not in fixed.text
    assert str(root.resolve()) not in fixed.text
    assert doctor._REMOTE_CHECKER is None

    payload = fixed.json()
    assert set(payload) == {"ok", "applied", "audit_ref", "before", "after"}
    assert payload["ok"] is True
    assert payload["audit_ref"] == "agent/audit/doctor.jsonl"
    assert (root / WORKSPACE_CACHE_DIR).is_dir()
    assert (root / "agent" / "audit" / "doctor.jsonl").is_file()
    assert any(item["id"] == "remote_ssh" and item["ok"] for item in payload["after"])

    audit_lines = [
        json.loads(line)
        for line in (root / "agent" / "audit" / "doctor.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(audit_lines) >= 2
    for rec in audit_lines:
        assert rec["actor"] == "web"
        assert rec["approved_by"] == "web:confirmed"

    # 同键同体幂等重放：不重复执行、不追加新审计行
    replayed = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "doc-fix-1"},
        json={"confirm": True, "target": "gpu1"},
    )
    assert replayed.status_code == 200
    assert replayed.json() == payload
    after_lines = (root / "agent" / "audit" / "doctor.jsonl").read_text(encoding="utf-8")
    assert len([line for line in after_lines.splitlines() if line.strip()]) == len(audit_lines)
