"""Web 环境体检 API 测试（REQ-ONB-004）：只读脱敏、延迟建库、R1/R4/R7 守卫与幂等重放。"""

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


def _read_audit_lines(root: Path) -> list[dict[str, object]]:
    audit_file = root / doctor.AUDIT_REL_PATH
    return [
        json.loads(line)
        for line in audit_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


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
    assert set(body) == {"ok", "target", "checks", "plan", "running_jobs_count"}
    assert body["running_jobs_count"] == 0
    assert body["target"] is None
    assert any(item["id"] == "workspace_ready" and not item["ok"] for item in body["checks"])
    assert body["plan"]

    bad_targets = ("../etc", "-gpu1", ".hidden", "gpu 1", "gpu1\n", "  gpu1  ", "   ", "a" * 33)
    for idx, bad in enumerate(bad_targets):
        bad_resp = client.get("/api/doctor", params={"target": bad})
        assert bad_resp.status_code == 422, repr(bad)
        bad_fix = client.post(
            "/api/doctor/fix",
            headers={"Idempotency-Key": f"bad-{idx}"},
            json={"confirm": True, "target": bad},
        )
        assert bad_fix.status_code == 422, repr(bad)

    _mock_remote_ok(monkeypatch)
    rem_resp = client.get("/api/doctor", params={"target": "gpu1"})
    assert rem_resp.status_code == 200
    assert doctor._REMOTE_CHECKER is None
    rem_ids = {item["id"]: item["ok"] for item in rem_resp.json()["checks"]}
    assert rem_ids["remote_host_key"] is True
    assert rem_ids["remote_ssh"] is True
    assert rem_ids["remote_gpu"] is True
    assert rem_ids["remote_agent"] is True


def test_api_doctor_fix_missing_state_only_and_non_workspace(tmp_path: Path) -> None:
    """仅缺失 state/ 时 confirm=False 仍拦截 409(码 6) 且零落盘；非工作区不建库。"""
    root = tmp_path / "ws-state"
    init_workspace(root, "ws-state")
    (root / "agent" / "audit").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(root / "state")
    client = TestClient(create_app(root))

    denied = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "state-deny"},
        json={"confirm": False},
    )
    assert denied.status_code == 409
    assert denied.json()["code"] == EXIT_APPROVAL
    assert denied.json()["type"] == ERROR_APPROVAL_REQUIRED
    assert not (root / "state").exists()
    assert not jobs.store_path(root).exists()

    fixed = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "state-fix-1"},
        json={"confirm": True},
    )
    assert fixed.status_code == 200
    payload = fixed.json()
    assert payload["ok"] is True
    assert payload["audit_ref"] == "agent/audit/doctor.jsonl"
    assert any(
        entry["action"] == "mkdir" and entry["target"] == "/state"
        for entry in payload["applied"]
    )
    assert (root / "state").is_dir()
    assert jobs.store_path(root).is_file()
    audit_lines = _read_audit_lines(root)
    assert len(audit_lines) == 1
    assert audit_lines[0]["approved_by"] == "web:confirmed"

    replayed = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "state-fix-1"},
        json={"confirm": True},
    )
    assert replayed.status_code == 200
    assert replayed.json() == payload
    assert len(_read_audit_lines(root)) == 1

    # 非工作区空目录：不创建 state/ 或 jobs.db，且 audit_ref 为空串
    empty = tmp_path / "empty-dir"
    empty.mkdir()
    empty_client = TestClient(create_app(empty))
    empty_resp = empty_client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "empty-1"},
        json={"confirm": True},
    )
    assert empty_resp.status_code == 200
    assert empty_resp.json()["applied"] == []
    assert empty_resp.json()["audit_ref"] == ""
    assert not (empty / "state").exists()
    assert not jobs.store_path(empty).exists()


def test_api_doctor_fix_guards_release_conflict_and_corrupt_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/doctor/fix：缺键 400、R4/R1 拒绝后释键、同键异体 409 与坏缓存 500。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    shutil.rmtree(root / WORKSPACE_CACHE_DIR)
    doctor.register_remote_checker(None)
    client = TestClient(create_app(root))

    # 缺 Idempotency-Key → 400
    assert client.post("/api/doctor/fix", json={"confirm": True}).status_code == 400

    # confirm=False 且有待修项 → 409 (EXIT_APPROVAL=6)，键未占死
    denied = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "doc-deny"},
        json={"confirm": False},
    )
    assert denied.status_code == 409
    assert denied.json()["code"] == EXIT_APPROVAL
    assert denied.json()["type"] == ERROR_APPROVAL_REQUIRED
    assert not (root / WORKSPACE_CACHE_DIR).exists()
    assert not (root / doctor.AUDIT_REL_PATH).exists()

    # running/lost 任务 → 409 (EXIT_CONCURRENT=17)，键未占死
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
    assert not (root / doctor.AUDIT_REL_PATH).exists()

    # 仍可复用 doc-deny（R4 拒绝时未占死）；结束后用 doc-block 修复成功（R1/R7 拒绝时已释键）
    jobs.mark_finished(root, job_id, 0)
    _mock_remote_ok(monkeypatch)
    denied_retry = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "doc-deny"},
        json={"confirm": False},
    )
    assert denied_retry.status_code == 409
    assert denied_retry.json()["code"] == EXIT_APPROVAL

    fixed = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "doc-block"},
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
    assert (root / doctor.AUDIT_REL_PATH).is_file()
    assert any(item["id"] == "remote_ssh" and item["ok"] for item in payload["after"])

    audit_lines = _read_audit_lines(root)
    assert len(audit_lines) >= 2
    for rec in audit_lines:
        assert rec["actor"] == "web"
        assert rec["approved_by"] == "web:confirmed"

    # 同键同体幂等重放
    replayed = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "doc-block"},
        json={"confirm": True, "target": "gpu1"},
    )
    assert replayed.status_code == 200
    assert replayed.json() == payload
    assert len(_read_audit_lines(root)) == len(audit_lines)

    # 同键异体 → 409 冲突
    conflict = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "doc-block"},
        json={"confirm": False, "target": "gpu1"},
    )
    assert conflict.status_code == 409

    # 缓存的幂等结果 JSON 损坏 → 500（绝不回 200）
    bad_fp = jobs.request_fingerprint({"confirm": True, "target": ""})
    assert jobs.idempotency_claim(root, "doctor:fix", "corrupt-key", fingerprint=bad_fp)
    jobs.idempotency_bind(root, "doctor:fix", "corrupt-key", "{not-json")
    corrupt = client.post(
        "/api/doctor/fix",
        headers={"Idempotency-Key": "corrupt-key"},
        json={"confirm": True},
    )
    assert corrupt.status_code == 500


def test_api_doctor_running_jobs_count_workspace_wide(tmp_path: Path) -> None:
    """GET /api/doctor 的 running_jobs_count 覆盖全工作区未归档 running/lost 并排除已归档任务。"""
    root = tmp_path / "ws-count"
    init_workspace(root, "ws-count")
    client = TestClient(create_app(root))

    jobs.create_job(root, "job-live", "other-proj", "train.sft", "train", "state/logs/live.log")
    jobs.mark_running(root, "job-live")
    jobs.create_job(root, "job-arch", "gone-proj", "train.sft", "train", "state/logs/arch.log")
    jobs.mark_running(root, "job-arch")
    jobs.archive_project_jobs(root, "gone-proj", "trash-1", "2026-12-26T00:00:00Z")

    resp = client.get("/api/doctor")
    assert resp.status_code == 200
    assert resp.json()["running_jobs_count"] == 1

    jobs.mark_lost(root, "job-live", "ssh lost")
    resp_lost = client.get("/api/doctor")
    assert resp_lost.status_code == 200
    assert resp_lost.json()["running_jobs_count"] == 1

    jobs.mark_finished(root, "job-live", 0)
    resp_done = client.get("/api/doctor")
    assert resp_done.status_code == 200
    assert resp_done.json()["running_jobs_count"] == 0
