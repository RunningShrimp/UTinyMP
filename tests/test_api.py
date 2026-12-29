"""Web 控制面：读写 API、Problem Details、分页与路径边界。"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import jobs
from ftflow.core.workspace import init_workspace, new_project

# 造出「全局最近 N 条」窗口之外的工程任务，需要 N 以上的其它工程任务。
FILLER_JOB_COUNT = 205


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


def test_projects_list_is_summary_not_full_spec(workspace: Path) -> None:
    """列表只给摘要：完整 Spec 走详情接口，否则响应随工程数线性膨胀。"""
    client = TestClient(create_app(workspace))
    item = client.get("/api/projects").json()["projects"][0]
    assert set(item) == {"name", "display_name", "valid", "version", "goal", "error_count"}
    detail = client.get("/api/projects/demo").json()
    assert detail["spec"]["metadata"]["name"] == "demo"


def test_projects_list_paginates_with_cursor(workspace: Path) -> None:
    for index in range(3):
        new_project(workspace, f"demo{index}", "客服", None)
    client = TestClient(create_app(workspace))
    first = client.get("/api/projects?limit=2").json()
    assert [item["name"] for item in first["projects"]] == ["demo", "demo0"]
    assert first["total"] == 4
    assert first["next_cursor"]
    second = client.get(f"/api/projects?limit=2&cursor={first['next_cursor']}").json()
    assert [item["name"] for item in second["projects"]] == ["demo1", "demo2"]
    assert second["next_cursor"] is None


def test_projects_list_rejects_unknown_sort_field(workspace: Path) -> None:
    """排序字段走白名单：不能拿查询串里的任意字段名去排。"""
    client = TestClient(create_app(workspace))
    response = client.get("/api/projects?sort=goal")
    assert response.status_code == 400
    assert response.json()["type"] == "urn:ftflow:error:bad-request"


def test_projects_list_filters_by_valid(workspace: Path) -> None:
    path = workspace / "projects" / "demo" / "project.yaml"
    path.write_text("metadata: [broken\n", encoding="utf-8")
    client = TestClient(create_app(workspace))
    invalid = client.get("/api/projects?valid=false").json()
    assert [item["name"] for item in invalid["projects"]] == ["demo"]
    assert invalid["projects"][0]["error_count"] >= 1
    assert client.get("/api/projects?valid=true").json()["projects"] == []


def test_missing_project_404(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    assert client.get("/api/projects/nope").status_code == 404


def test_project_name_cannot_escape_projects_dir(workspace: Path) -> None:
    """``..`` 之类的名字必须被挡住，不能读到 projects/ 之外的文件。"""
    (workspace / "project.yaml").write_text("apiVersion: ftflow/v1\n", encoding="utf-8")
    client = TestClient(create_app(workspace))
    # 客户端会把裸 ``..`` 规范化掉，编码形式才会真正进到路由处理。
    encoded = client.get("/api/projects/%2e%2e")
    assert encoded.status_code == 404
    assert encoded.json()["detail"] == "工程不存在：.."
    assert client.get("/api/projects/..").status_code == 404
    assert client.get("/api/projects/%2e%2e/jobs").status_code == 404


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


def test_old_project_jobs_not_lost_behind_global_window(workspace: Path) -> None:
    """工程的旧任务不能被别的工程挤出「全局最近 200 条」窗口。"""
    jobs.create_job(
        workspace, "job-0000", "demo", "data.build", "python build_data.py", "state/logs/a.log"
    )
    for index in range(1, FILLER_JOB_COUNT + 1):
        jobs.create_job(
            workspace,
            f"job-{index:04d}",
            "other",
            "data.build",
            "python build_data.py",
            "state/logs/other.log",
        )
    client = TestClient(create_app(workspace))
    rows = client.get("/api/projects/demo/jobs").json()["jobs"]
    assert [row["id"] for row in rows] == ["job-0000"]


def test_token_required(workspace: Path) -> None:
    client = TestClient(create_app(workspace, token="s3cret"))
    assert client.get("/api/projects").status_code == 401
    ok = client.get("/api/projects", headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    assert client.get("/api/health").status_code == 200


def test_errors_are_problem_details(workspace: Path) -> None:
    """错误一律 Problem Details：type/title/status/detail/instance 齐全。"""
    client = TestClient(create_app(workspace, token="s3cret"))
    denied = client.get("/api/projects")
    assert denied.status_code == 401
    assert denied.json() == {
        "type": "urn:ftflow:error:unauthorized",
        "title": "未授权",
        "status": 401,
        "detail": "未授权",
        "instance": "/api/projects",
    }

    missing = client.get("/api/projects/nope", headers={"Authorization": "Bearer s3cret"})
    assert missing.status_code == 404
    body = missing.json()
    assert body["type"] == "urn:ftflow:error:not-found"
    assert body["title"] == "资源不存在"
    assert body["status"] == 404
    assert body["detail"] == "工程不存在：nope"
    assert body["instance"] == "/api/projects/nope"


def test_request_validation_error_is_problem_details(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    response = client.get("/api/projects?limit=9999")
    assert response.status_code == 422
    body = response.json()
    assert body["type"] == "urn:ftflow:error:validation"
    assert body["status"] == 422
    assert body["instance"] == "/api/projects"
    assert body["detail"]


def test_unknown_route_is_problem_details(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    body = client.get("/api/nope").json()
    assert body["type"] == "urn:ftflow:error:not-found"
    assert body["instance"] == "/api/nope"


def test_health_hides_absolute_path_when_token_configured(workspace: Path) -> None:
    """配了 token 就不能把本机工作区路径发给任何能连到端口的人。"""
    client = TestClient(create_app(workspace, token="s3cret"))
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["version"]
    assert body["root"] == workspace.name
    assert str(workspace) not in body["root"]


def test_openapi_docs_disabled_when_token_configured(workspace: Path) -> None:
    """带 token 时接口清单不能匿名可读。"""
    guarded = TestClient(create_app(workspace, token="s3cret"))
    assert guarded.get("/openapi.json").status_code == 404
    assert guarded.get("/docs").status_code == 404
    assert guarded.get("/redoc").status_code == 404
    local = TestClient(create_app(workspace))
    assert local.get("/openapi.json").status_code == 200


def test_spec_errors_use_relative_loc(workspace: Path) -> None:
    """校验错误里的 loc 是相对工作区的路径，不带本机绝对路径。"""
    path = workspace / "projects" / "demo" / "project.yaml"
    path.write_text("metadata: [broken\n", encoding="utf-8")
    client = TestClient(create_app(workspace))
    body = client.get("/api/projects/demo").json()
    assert body["valid"] is False
    assert body["errors"]
    for error in body["errors"]:
        assert str(workspace) not in error["loc"]
        assert str(workspace) not in error["message"]
    assert body["errors"][0]["loc"] == "projects/demo/project.yaml"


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


def test_correlation_id_header_generated_and_echoed(workspace: Path) -> None:
    """中间件自动注入 X-Correlation-ID，客户端传入时原样透传。"""
    client = TestClient(create_app(workspace))
    auto = client.get("/api/health")
    assert auto.status_code == 200
    assert auto.headers.get("x-correlation-id")
    echoed = client.get("/api/health", headers={"X-Correlation-ID": "trace-abc-123"})
    assert echoed.headers.get("x-correlation-id") == "trace-abc-123"


def test_health_reports_auth_required(workspace: Path) -> None:
    """GET /api/health 如实报告 auth_required，供前端决定是否提示输入控制面 Token。"""
    local = TestClient(create_app(workspace)).get("/api/health").json()
    assert local["auth_required"] is False
    guarded = TestClient(create_app(workspace, token="s3cret")).get("/api/health").json()
    assert guarded["auth_required"] is True


@pytest.mark.parametrize("bad_token", ["", "   ", "\t\n"])
def test_create_app_rejects_empty_or_whitespace_token(
    workspace: Path, bad_token: str
) -> None:
    """传空/空白 token 必须立刻抛 ValueError，避免 guarded=True 却无鉴权。"""
    with pytest.raises(ValueError, match="token"):
        create_app(workspace, token=bad_token)


def test_project_dir_rejects_symlinks_inside_projects(
    workspace: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """project_dir 拒绝外部软链(404)、内部兄弟软链(422)与软链 project.yaml(422)。"""
    client = TestClient(create_app(workspace))

    outside = tmp_path_factory.mktemp("outside-proj")
    (outside / "project.yaml").write_text("apiVersion: ftflow/v1\n", encoding="utf-8")
    (workspace / "projects" / "ext-link").symlink_to(outside)
    assert client.get("/api/projects/ext-link").status_code == 404

    (workspace / "projects" / "sib-link").symlink_to(workspace / "projects" / "demo")
    assert client.get("/api/projects/sib-link").status_code == 422

    sym_proj = workspace / "projects" / "yaml-link"
    sym_proj.mkdir()
    (sym_proj / "project.yaml").symlink_to(workspace / "projects" / "demo" / "project.yaml")
    assert client.get("/api/projects/yaml-link").status_code == 422

    from fastapi import HTTPException

    from ftflow.api.common import project_dir

    for bad_name in ("", ".", "..", "demo/sub", "demo\\sub", "demo\x00x"):
        with pytest.raises(HTTPException) as exc_info:
            project_dir(workspace, bad_name)
        assert exc_info.value.status_code == 404


def test_problem_media_type_aliases_removed_and_lifespan_stops_local_serve(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.api import app as app_module
    from ftflow.core import jobs, runner

    for legacy in (
        "_idempotent_lookup",
        "_stream_log",
        "_stream_chat_events",
        "_stream_job_signals",
        "_data_problem",
        "_target_failure",
        "_scrub",
        "_scrub_obj",
        "_project_dir",
        "_problem_body",
        "_conflict_problem",
    ):
        assert not hasattr(app_module, legacy), legacy

    jobs.create_job(workspace, "job-srv-local", "demo", runner.KIND_SERVE, "cmd", "l.log")
    jobs.mark_running(workspace, "job-srv-local")
    jobs.create_job(workspace, "job-srv-remote", "demo", runner.KIND_SERVE, "cmd", "r.log")
    jobs.mark_running(workspace, "job-srv-remote")
    jobs.create_job(workspace, "job-train-local", "demo", "train", "cmd", "t.log")
    jobs.mark_running(workspace, "job-train-local")

    stopped: list[str] = []
    monkeypatch.setattr(
        app_module.service, "is_remote_job", lambda job: job.id == "job-srv-remote"
    )

    def _record_stop(root: Path, job_id: str, grace_s: int = 10) -> dict[str, object]:
        stopped.append(job_id)
        if job_id == "job-srv-local":
            raise RuntimeError("already gone")
        return {"job_id": job_id}

    monkeypatch.setattr(app_module.service, "stop_job", _record_stop)
    app = create_app(workspace)
    app.state.pipeline_worker_enabled = False
    with TestClient(app) as client:
        missing = client.get("/api/projects/does-not-exist")
        assert missing.status_code == 404
        assert "application/problem+json" in missing.headers["content-type"]
    assert stopped == ["job-srv-local"]
