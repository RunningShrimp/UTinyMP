"""Web 写操作：一键启动、停止与 Idempotency-Key 语义。"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api.app import create_app
from ftflow.core import jobs
from ftflow.core.workspace import init_workspace, new_project


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服", None)
    return tmp_path


def _fake_start(root: Path, name: str, kind: str, command: str, **kwargs: object) -> jobs.Job:
    """不起真进程：只落一条 running 的 Job，避免测试拉起 build_data.py。"""
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, name, kind, command, f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)
    return jobs.get_job(root, job_id)


def test_run_requires_idempotency_key(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    resp = client.post("/api/projects/demo/runs", json={"kind": "data.build"})
    assert resp.status_code == 400
    assert resp.json()["type"] == "urn:ftflow:error:bad-request"


def test_run_replays_same_key(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "k-1"}
    body = {"kind": "data.build"}

    first = client.post("/api/projects/demo/runs", json=body, headers=headers)
    assert first.status_code == 202
    job_id = first.json()["job"]["id"]
    assert first.json()["replayed"] is False

    second = client.post("/api/projects/demo/runs", json=body, headers=headers)
    assert second.status_code == 200
    assert second.json()["replayed"] is True
    assert second.json()["job"]["id"] == job_id
    assert len(jobs.list_jobs(workspace)) == 1


def test_run_rejects_unknown_kind(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    resp = client.post(
        "/api/projects/demo/runs", json={"kind": "serve"}, headers={"Idempotency-Key": "k-2"}
    )
    assert resp.status_code == 422
    assert resp.json()["type"] == "urn:ftflow:error:validation"


def test_run_unknown_project_404(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    resp = client.post(
        "/api/projects/nope/runs", json={"kind": "data.build"}, headers={"Idempotency-Key": "k-3"}
    )
    assert resp.status_code == 404


def test_stop_unknown_job_404(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    resp = client.post("/api/projects/demo/jobs/job-nope/stop")
    assert resp.status_code == 404


def test_stop_without_process_conflicts(workspace: Path) -> None:
    jobs.create_job(
        workspace, "job-x", "demo", "data.build", "python build_data.py", "state/logs/x.log"
    )
    jobs.mark_running(workspace, "job-x")
    client = TestClient(create_app(workspace))
    resp = client.post("/api/projects/demo/jobs/job-x/stop", params={"grace": 0})
    assert resp.status_code == 409
    assert resp.json()["type"] == "urn:ftflow:error:conflict"


def _fake_describe_train(project_dir: Path) -> tuple[str, str, list[str]]:
    """打桩训练命令：裸工作区里没有引擎，真实 describe_train 会报错。"""
    return "train", "fake-train", ["fake-train"]


def test_detail_exposes_cli_previews(workspace: Path) -> None:
    """US-UI-006：命令预览由后端给，前端不自己拼 CLI 字符串。"""
    client = TestClient(create_app(workspace))
    resp = client.get("/api/projects/demo")
    assert resp.status_code == 200
    actions = {item["id"]: item["cli"] for item in resp.json()["actions"]}
    assert actions == {"data.build": "ftflow run demo", "train": "ftflow train demo"}


def test_run_response_includes_cli(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    monkeypatch.setattr(app_module.runner, "describe_train", _fake_describe_train)
    client = TestClient(create_app(workspace))
    resp = client.post(
        "/api/projects/demo/runs", json={"kind": "train"}, headers={"Idempotency-Key": "k-cli"}
    )
    assert resp.status_code == 202
    assert resp.json()["cli"] == "ftflow train demo"


def test_same_key_different_kind_is_not_replayed(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """幂等作用域带 kind：同一个键换一种动作不能回放成另一种任务。"""
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    monkeypatch.setattr(app_module.runner, "describe_train", _fake_describe_train)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "k-same"}
    first = client.post("/api/projects/demo/runs", json={"kind": "data.build"}, headers=headers)
    second = client.post("/api/projects/demo/runs", json={"kind": "train"}, headers=headers)
    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["job"]["id"] != second.json()["job"]["id"]
    assert len(jobs.list_jobs(workspace)) == 2


def test_stop_response_includes_cli(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_stop(root: Path, job_id: str, grace_s: int = 10) -> dict[str, object]:
        return {"job_id": job_id, "status": "cancelled"}

    jobs.create_job(
        workspace, "job-s", "demo", "data.build", "python build_data.py", "state/logs/s.log"
    )
    monkeypatch.setattr(app_module.service, "stop_job", fake_stop)
    client = TestClient(create_app(workspace))
    resp = client.post("/api/projects/demo/jobs/job-s/stop")
    assert resp.status_code == 200
    assert resp.json()["cli"] == "ftflow stop job-s"


def test_logs_stream_sends_tail_then_done(workspace: Path) -> None:
    """US-UI-004：SSE 先补历史尾巴，任务终态后收流。"""
    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(workspace, job_id, "demo", "data.build", "python build_data.py", log_relative)
    jobs.mark_running(workspace, job_id)
    log_path = workspace / log_relative
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("hello log\n", encoding="utf-8")
    jobs.mark_finished(workspace, job_id, 0)

    client = TestClient(create_app(workspace))
    with client.stream("GET", f"/api/projects/demo/jobs/{job_id}/logs") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())
    assert "hello log" in body
    assert '"type": "done"' in body


def test_logs_unknown_job_404(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    resp = client.get("/api/projects/demo/jobs/job-nope/logs")
    assert resp.status_code == 404
