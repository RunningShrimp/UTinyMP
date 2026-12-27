"""持久化流水线 API 与 lifespan 测试（ADR-0027 / REQ-RUN-101）。"""

from __future__ import annotations

import inspect
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml
from fastapi.testclient import TestClient

from ftflow.agent import planner
from ftflow.api.app import _build_pipeline_executors, create_app
from ftflow.core import generator, hardware, jobs, locks, pipelines, runner, workspace
from ftflow.core.errors import EXIT_CONCURRENT
from ftflow.supervisor import daemon


def _ws(tmp_path: Path, project: str = "demo") -> Path:
    root = tmp_path / "ws"
    workspace.init_workspace(root, "ws")
    workspace.new_project(root, project, "客服", None)
    return root


def _make_client(root: Path, *, worker_enabled: bool = False) -> TestClient:
    app = create_app(root)
    app.state.pipeline_worker_enabled = worker_enabled
    return TestClient(app)


def test_create_app_keeps_strict_five_parameters() -> None:
    sig = inspect.signature(create_app)
    assert len(sig.parameters) == 5


def test_idle_workspace_creates_no_jobs_db_under_lifespan(
    tmp_path: Path, monkeypatch: object
) -> None:
    root = tmp_path / "empty_ws"
    root.mkdir()
    monkeypatch.setattr(pipelines, "POLL_INTERVAL_S", 0.05)  # type: ignore[attr-defined]
    app = create_app(root)
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        time.sleep(0.15)
    assert not jobs.store_path(root).exists()


def test_api_pipelines_crud_idempotency_scrub_and_cancel_r1(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    with _make_client(root) as client:
        # Missing Idempotency-Key -> 400
        assert (
            client.post("/api/projects/demo/pipelines", json={"mode": "build"}).status_code == 400
        )

        # Create build pipeline -> 202, recommend skipped
        created = client.post(
            "/api/projects/demo/pipelines",
            json={"mode": "build", "target": "local"},
            headers={"Idempotency-Key": "p-start-1"},
        )
        assert created.status_code == 202
        body = created.json()
        assert body["replayed"] is False
        pipe = body["pipeline"]
        pid = pipe["id"]
        assert pipe["steps"]["recommend"] == "skipped"
        assert pipe["current_step"] == "build"

        # Replay same key & body -> 200 replayed=True
        replay = client.post(
            "/api/projects/demo/pipelines",
            json={"mode": "build", "target": "local"},
            headers={"Idempotency-Key": "p-start-1"},
        )
        assert replay.status_code == 200
        assert replay.json()["replayed"] is True
        assert replay.json()["pipeline"]["id"] == pid

        # Same key different body -> 409
        conflict_fp = client.post(
            "/api/projects/demo/pipelines",
            json={"mode": "recommend", "target": "local"},
            headers={"Idempotency-Key": "p-start-1"},
        )
        assert conflict_fp.status_code == 409

        # Different key while active -> 409 code 17 (and releases key!)
        dup = client.post(
            "/api/projects/demo/pipelines",
            json={"mode": "build", "target": "local"},
            headers={"Idempotency-Key": "p-start-2"},
        )
        assert dup.status_code == 409
        assert dup.json()["code"] == EXIT_CONCURRENT
        assert jobs.idempotency_lookup(root, "pipeline:start:demo", "p-start-2") == (False, None)

        # Scrub sensitive path in error_detail / error_hint / deploy_checks
        conn = jobs._connect(root)
        conn.execute(
            "UPDATE pipelines SET error_detail = ?, error_hint = ?, deploy_checks_json = ?"
            " WHERE id = ?",
            (
                f"boom at {root}/secret.yaml",
                f"check {root}/hint",
                f'[{{"message": "bad {root}"}}]',
                pid,
            ),
        )
        conn.close()

        fetched = client.get(f"/api/projects/demo/pipelines/{pid}")
        assert fetched.status_code == 200
        assert str(root) not in fetched.text
        listed = client.get("/api/projects/demo/pipelines")
        assert listed.status_code == 200
        assert listed.json()["count"] == 1
        assert str(root) not in listed.text

        # Seed a running job and verify cancel does NOT kill/cancel it (R1)
        job_id = jobs.next_id()
        jobs.create_job(root, job_id, "demo", "data.build", "stub", f"state/logs/{job_id}.log")
        jobs.mark_running(root, job_id)
        conn = jobs._connect(root)
        conn.execute("UPDATE pipelines SET build_job_id = ? WHERE id = ?", (job_id, pid))
        conn.close()

        cancelled = client.post(
            f"/api/projects/demo/pipelines/{pid}/cancel",
            headers={"Idempotency-Key": "p-cancel-1"},
        )
        assert cancelled.status_code == 200
        assert cancelled.json()["replayed"] is False
        assert cancelled.json()["pipeline"]["status"] == "cancelled"
        assert jobs.get_job(root, job_id).status == "running"

        cancelled_replay = client.post(
            f"/api/projects/demo/pipelines/{pid}/cancel",
            headers={"Idempotency-Key": "p-cancel-1"},
        )
        assert cancelled_replay.status_code == 200
        assert cancelled_replay.json()["replayed"] is True

        # Retry with previously released key p-start-2 now succeeds
        retried = client.post(
            "/api/projects/demo/pipelines",
            json={"mode": "build", "target": "local"},
            headers={"Idempotency-Key": "p-start-2"},
        )
        assert retried.status_code == 202

        assert client.get("/api/projects/demo/pipelines/pipe-missing").status_code == 404


def test_api_concurrent_post_pipelines_single_winner(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    barrier = threading.Barrier(2)
    statuses: list[int] = []
    codes: list[int | None] = []
    lock = threading.Lock()

    with _make_client(root) as client:

        def post_one(key: str) -> None:
            barrier.wait()
            resp = client.post(
                "/api/projects/demo/pipelines",
                json={"mode": "build", "target": "local"},
                headers={"Idempotency-Key": key},
            )
            with lock:
                statuses.append(resp.status_code)
                codes.append(resp.json().get("code"))

        t1 = threading.Thread(target=post_one, args=("k-a",))
        t2 = threading.Thread(target=post_one, args=("k-b",))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

    assert sorted(statuses) == [202, 409]
    assert EXIT_CONCURRENT in codes


def test_api_post_pipelines_respects_project_lock_from_trash(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    with _make_client(root) as client:
        with locks.acquire(root, (runner.project_lock("demo"),)):
            resp = client.post(
                "/api/projects/demo/pipelines",
                json={"mode": "build", "target": "local"},
                headers={"Idempotency-Key": "k-locked"},
            )
        assert resp.status_code == 409
        assert resp.json()["code"] == EXIT_CONCURRENT
        assert jobs.idempotency_lookup(root, "pipeline:start:demo", "k-locked") == (False, None)


def test_lifespan_worker_polls_when_enabled_and_exits_cleanly_r1(
    tmp_path: Path, monkeypatch: object
) -> None:
    root = _ws(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "data.build", "stub", f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)
    calls: list[str] = []

    def fake_advance(
        ws: Path, executors: pipelines.PipelineExecutors, *, owner: str = "worker"
    ) -> int:
        calls.append(owner)
        return 0

    monkeypatch.setattr(pipelines, "POLL_INTERVAL_S", 0.05)  # type: ignore[attr-defined]
    monkeypatch.setattr(pipelines, "advance_pipelines", fake_advance)  # type: ignore[attr-defined]

    app_disabled = create_app(root)
    app_disabled.state.pipeline_worker_enabled = False
    with TestClient(app_disabled):
        time.sleep(0.15)
    assert calls == []

    app_enabled = create_app(root)
    with TestClient(app_enabled):
        deadline = time.monotonic() + 2.0
        while not calls and time.monotonic() < deadline:
            time.sleep(0.02)
    assert calls
    assert all(owner == "web" for owner in calls)
    assert jobs.get_job(root, job_id).status == "running"


def test_api_create_pipeline_canonicalizes_local_casing(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    with _make_client(root) as client:
        created = client.post(
            "/api/projects/demo/pipelines",
            json={"mode": "build", "target": "  Local  "},
            headers={"Idempotency-Key": "k-local-case"},
        )
        assert created.status_code == 202
        pipe = created.json()["pipeline"]
        assert pipe["target"] == "local"

        replay = client.post(
            "/api/projects/demo/pipelines",
            json={"mode": "build", "target": "LOCAL"},
            headers={"Idempotency-Key": "k-local-case"},
        )
        assert replay.status_code == 200
        assert replay.json()["replayed"] is True
        assert replay.json()["pipeline"]["id"] == pipe["id"]
        assert replay.json()["pipeline"]["target"] == "local"

        stored = pipelines.get_pipeline(root, "demo", pipe["id"])
        assert stored is not None
        assert stored.target == "local"


def test_api_pipeline_executors_use_public_daemon_helpers_and_target(
    tmp_path: Path, monkeypatch: Any
) -> None:
    root = _ws(tmp_path)
    manifest = root / "projects" / "demo" / "project.yaml"
    seen_targets: list[str] = []

    monkeypatch.setattr(hardware, "profile", lambda target, ws: {"target": target})
    monkeypatch.setattr(
        generator,
        "project_recommendation",
        lambda proj_dir, prof: SimpleNamespace(
            choices=["primary"], model_dump=lambda mode="json": {"choices": []}
        ),
    )

    def fake_apply(proj_dir: Path, choice: Any, target: str) -> dict[str, Any]:
        seen_targets.append(target)
        return {"changes": []}

    monkeypatch.setattr(generator, "apply_recommendation", fake_apply)
    monkeypatch.setattr(generator, "save_recommend_card", lambda ws, name, payload: None)

    pipe_exec = _build_pipeline_executors(planner.Executors(root=root))
    assert pipe_exec.apply_recommend is daemon.apply_recommend_for_pipeline
    assert pipe_exec.run_audit is daemon.run_audit_for_pipeline

    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    raw["training"]["target"] = "local"
    manifest.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    remote_res = pipe_exec.apply_recommend(root, "demo", "gpu1")
    assert remote_res["target"] == "gpu1"

    raw["training"]["target"] = "gpu1"
    manifest.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    local_res = pipe_exec.apply_recommend(root, "demo", "local")
    assert local_res["target"] == "local"
    assert seen_targets == ["gpu1", "local"]
