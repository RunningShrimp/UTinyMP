"""Web 控制面：只读 API 与 token 校验。"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import jobs
from ftflow.core.workspace import init_workspace, new_project


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服", None)
    return tmp_path


def test_health(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["root"] == str(workspace)


def test_projects_list(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    body = client.get("/api/projects").json()
    assert [item["name"] for item in body["projects"]] == ["demo"]
    assert body["projects"][0]["valid"] is True


def test_missing_project_404(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    assert client.get("/api/projects/nope").status_code == 404


def test_jobs_filtered_by_project(workspace: Path) -> None:
    jobs.create_job(
        workspace, "job-1", "demo", "data.build", "python build_data.py", "state/logs/j.log"
    )
    jobs.create_job(
        workspace, "job-2", "other", "data.build", "python build_data.py", "state/logs/j2.log"
    )
    client = TestClient(create_app(workspace))
    rows = client.get("/api/projects/demo/jobs").json()["jobs"]
    assert [row["id"] for row in rows] == ["job-1"]
    assert client.get("/api/projects/demo/jobs/job-1").json()["kind"] == "data.build"
    assert client.get("/api/projects/demo/jobs/job-9").status_code == 404


def test_token_required(workspace: Path) -> None:
    client = TestClient(create_app(workspace, token="s3cret"))
    assert client.get("/api/projects").status_code == 401
    ok = client.get("/api/projects", headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    assert client.get("/api/health").status_code == 200


def test_static_frontend_mounted(workspace: Path, tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>ftflow</html>", encoding="utf-8")
    client = TestClient(create_app(workspace, static_dir=dist))
    root = client.get("/")
    assert root.status_code == 200
    assert "ftflow" in root.text
    # API 仍优先于静态挂载。
    assert client.get("/api/health").json()["ok"] is True
