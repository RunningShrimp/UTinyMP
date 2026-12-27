"""Web 蒸馏台：成本预估、起跑幂等与 trace 过滤（US-UI-003）。"""

from __future__ import annotations

import json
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
    project = tmp_path / "projects" / "demo"
    teacher = project / "distill" / "teacher.yaml"
    teacher.parent.mkdir(parents=True, exist_ok=True)
    teacher.write_text(
        "provider: ollama\nmodel: llama3\nbase_url: http://127.0.0.1:11434/v1\n"
        "api_key_env: ''\n",
        encoding="utf-8",
    )
    tasks = project / "distill" / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    (tasks / "seeds.jsonl").write_text(
        "".join(
            json.dumps({"id": f"seed-{i:03d}", "input": f"问题 {i}"}, ensure_ascii=False)
            + "\n"
            for i in range(1, 5)
        ),
        encoding="utf-8",
    )
    return tmp_path


def _fake_start(root: Path, name: str, kind: str, command: str, **kwargs: object) -> jobs.Job:
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, name, kind, command, f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)
    return jobs.get_job(root, job_id)


def test_distill_status_and_plan(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    status = client.get("/api/projects/demo/distill")
    assert status.status_code == 200
    assert status.json()["samples"] == 0

    plan = client.post("/api/projects/demo/distill/plan", json={"tokens_per_sample": 800})
    assert plan.status_code == 200
    body = plan.json()
    assert body["samples"] == 4
    assert body["tokens_out_per_sample"] == 800
    assert body["total_cost"] == 0.0
    assert body["has_budget"] is True
    assert "ftflow distill plan demo" in body["cli"]


def test_distill_run_replays_same_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "d-1"}

    first = client.post("/api/projects/demo/distill/run", json={"limit": 2}, headers=headers)
    assert first.status_code == 202
    job_id = first.json()["job"]["id"]

    second = client.post("/api/projects/demo/distill/run", json={"limit": 2}, headers=headers)
    assert second.status_code == 200
    assert second.json()["replayed"] is True
    assert second.json()["job"]["id"] == job_id


def test_distill_traces_filter(workspace: Path) -> None:
    traces = workspace / "projects" / "demo" / "distill" / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    rows = [
        {"id": "a", "input": "问一", "status": "ok", "trace_source": "raw"},
        {"id": "b", "input": "问二", "status": "ok", "trace_source": "summary"},
        {"id": "c", "input": "问三", "status": "failed", "trace_source": "none"},
    ]
    (traces / "v001.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    client = TestClient(create_app(workspace))

    listing = client.get("/api/projects/demo/distill/traces")
    assert listing.status_code == 200
    assert listing.json()["count"] == 3

    raw = client.get("/api/projects/demo/distill/traces", params={"source": "raw"})
    assert raw.json()["count"] == 1
    assert raw.json()["traces"][0]["id"] == "a"

    bad = client.get("/api/projects/demo/distill/traces", params={"source": "x"})
    assert bad.status_code == 422


def test_distill_run_accepts_concurrency_64_and_approve(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_argv: list[str] = []

    def _capture_start(
        root: Path, name: str, kind: str, command: str, **kwargs: object
    ) -> jobs.Job:
        argv = kwargs.get("argv")
        if isinstance(argv, list):
            captured_argv.extend(str(item) for item in argv)
        return _fake_start(root, name, kind, command, **kwargs)

    monkeypatch.setattr(app_module.service, "start_detached", _capture_start)
    client = TestClient(create_app(workspace))

    res = client.post(
        "/api/projects/demo/distill/run",
        json={"limit": 4, "concurrency": 64, "approve": True},
        headers={"Idempotency-Key": "d-approve-64"},
    )
    assert res.status_code == 202
    assert "--concurrency" in captured_argv
    assert "64" in captured_argv
    assert "--approve" in captured_argv

    too_high = client.post(
        "/api/projects/demo/distill/run",
        json={"concurrency": 65},
        headers={"Idempotency-Key": "d-bad-65"},
    )
    assert too_high.status_code == 422
