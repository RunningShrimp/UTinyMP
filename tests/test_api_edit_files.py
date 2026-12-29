"""代码域路由（11c）：文件树/FileState、只读、受控编辑、漂移处置、再生成
裁决（00-overview §4.3、04-codegen §4–§6）。

验收锚点：REQ-EDIT-005（手改 recipe → 字段级漂移 → code_wins 回写 Spec 后
文件回 generated_clean）、REQ-EDIT-001 的 API 面（再生成写 .ftflow-new 不
覆盖）、REQ-EDIT-004（禁改 422）、D5 v1（白名单受控编辑，verify 不过回滚）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core.spec import patch_spec
from ftflow.core.workspace import init_workspace, new_project

RECIPE = "train/recipe.yaml"
SWEEP_RECIPE = "recipes/llamafactory_sft.yaml"


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))  # 硬件画像缓存不落真实家目录
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服", None)  # 生成即记基线（generator 11c 接线）
    return tmp_path


def client_of(workspace: Path) -> TestClient:
    return TestClient(create_app(workspace))


def hand_edit_epochs(project: Path, value: int) -> None:
    """手改双 recipe 的 epochs（同源键两处都改，再生成/漂移口径才收敛）。"""
    for relative in (RECIPE, SWEEP_RECIPE):
        path = project / relative
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "num_train_epochs: 1", f"num_train_epochs: {value}"
            ),
            encoding="utf-8",
        )


def file_state(body: dict, path: str) -> str | None:
    for entry in body["files"]:
        if entry["path"] == path:
            return entry["state"]
    return None


def spec_epochs(workspace: Path) -> int:
    raw = yaml.safe_load(
        (workspace / "projects" / "demo" / "project.yaml").read_text(encoding="utf-8")
    )
    return int(raw["training"]["hyperparameters"]["epochs"])


# --- 文件树与只读 --------------------------------------------------------------


def test_files_tree_reports_states_and_markers(workspace: Path) -> None:
    project = workspace / "projects" / "demo"
    body = client_of(workspace).get("/api/projects/demo/files").json()
    assert body["project"] == "demo"
    paths = {entry["path"] for entry in body["files"]}
    assert {RECIPE, SWEEP_RECIPE, "eval.py", "build_data.py", "ftflow.lock"} <= paths
    assert file_state(body, RECIPE) == "generated_clean"
    # editable 按 04 §3 提议白名单给出（GUI 编辑按钮的单一事实源）
    editable = {entry["path"] for entry in body["files"] if entry["editable"]}
    assert "eval.py" in editable and RECIPE not in editable and "ftflow.lock" not in editable
    assert "project.yaml" in body["user_added"]  # Spec 源不在渲染集，按 user_added 列出
    assert body["ftflow_new"] == []
    assert body["adopted"] == []

    # 手改 → generated_modified；.ftflow-new 在场标记（暂存后）
    readme = project / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8") + "\n<!-- gui -->\n", encoding="utf-8")
    body = client_of(workspace).get("/api/projects/demo/files").json()
    assert file_state(body, "README.md") == "generated_modified"

    # Spec 改了未再生成 → spec_ahead；再生成暂存 → ftflow_new 点名
    patch_spec(project, {"training": {"hyperparameters": {"epochs": 6}}})
    body = client_of(workspace).get("/api/projects/demo/files").json()
    assert file_state(body, RECIPE) == "spec_ahead"


def test_read_file_returns_content_and_render(workspace: Path) -> None:
    client = client_of(workspace)
    body = client.get("/api/projects/demo/files/eval.py").json()
    assert body["path"] == "eval.py"
    assert body["state"] == "generated_clean"
    assert body["editable"] is True
    assert body["content"] == (workspace / "projects" / "demo" / "eval.py").read_text(
        encoding="utf-8"
    )
    assert body["rendered"] == body["content"]

    missing = client.get("/api/projects/demo/files/nope.py")
    assert missing.status_code == 404


def test_read_forbidden_file_is_rejected_422(workspace: Path) -> None:
    client = client_of(workspace)
    response = client.get("/api/projects/demo/files/ftflow.lock")
    assert response.status_code == 422
    assert "禁改" in response.json()["detail"]
    # 路径穿越在边界直接拒绝（AGENTS §2.4 #4）
    escape = client.get("/api/projects/demo/files/..%2F..%2Fftflow.yaml")
    assert escape.status_code == 422


# --- 受控编辑（D5 v1）----------------------------------------------------------


def test_save_file_applies_and_commits(workspace: Path) -> None:
    project = workspace / "projects" / "demo"
    original = (project / "README.md").read_text(encoding="utf-8")
    fresh = original + "\n<!-- gui edit -->\n"
    response = client_of(workspace).post(
        "/api/projects/demo/files/README.md", json={"content": fresh}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["applied"] is True
    assert body["verify_passed"] is True
    assert body["rolled_back"] is False
    assert body["commit"]
    assert (project / "README.md").read_text(encoding="utf-8") == fresh
    audit = json.loads(
        (workspace / "agent" / "edits" / "demo.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    )
    assert audit["source"] == "gui"
    assert audit["file"] == "README.md"
    assert audit["verify_passed"] is True


def test_save_file_verify_failure_rolls_back(workspace: Path) -> None:
    project = workspace / "projects" / "demo"
    original = (project / "requirements.txt").read_text(encoding="utf-8")
    response = client_of(workspace).post(
        "/api/projects/demo/files/requirements.txt", json={"content": "requests\n"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["applied"] is False
    assert body["verify_passed"] is False
    assert body["rolled_back"] is True
    assert body["verify_report"]
    assert (project / "requirements.txt").read_text(encoding="utf-8") == original


def test_save_rejects_forbidden_and_out_of_whitelist(workspace: Path) -> None:
    client = client_of(workspace)
    locked = client.post("/api/projects/demo/files/ftflow.lock", json={"content": "x: 1\n"})
    assert locked.status_code == 422
    assert "禁改" in locked.json()["detail"]
    # recipe 是 Spec 渲染物：不进直改白名单（改参数走对话 spec_field）
    recipe = client.post(f"/api/projects/demo/files/{RECIPE}", json={"content": "a: 1\n"})
    assert recipe.status_code == 422
    assert "白名单" in recipe.json()["detail"]


# --- 漂移（REQ-EDIT-005）-------------------------------------------------------


def test_drift_code_wins_roundtrip(workspace: Path) -> None:
    client = client_of(workspace)
    hand_edit_epochs(workspace / "projects" / "demo", 5)
    report = client.get("/api/projects/demo/drift").json()
    assert report["count"] >= 1
    entries = [
        entry
        for entry in report["drifts"]
        if entry["pointer"] == "/training/hyperparameters/epochs"
    ]
    assert {entry["file"] for entry in entries} == {RECIPE, SWEEP_RECIPE}
    for entry in entries:
        assert entry["spec_value"] == 1
        assert entry["code_value"] == 5

    resolved = client.post("/api/projects/demo/drift/resolve", json={"action": "code_wins"})
    assert resolved.status_code == 200
    assert "/training/hyperparameters/epochs" in resolved.json()["patched"]
    assert spec_epochs(workspace) == 5
    tree = client.get("/api/projects/demo/files").json()
    assert file_state(tree, RECIPE) == "generated_clean"
    assert file_state(tree, SWEEP_RECIPE) == "generated_clean"
    assert client.get("/api/projects/demo/drift").json()["count"] == 0


def test_drift_spec_wins_regenerates_from_spec(workspace: Path) -> None:
    client = client_of(workspace)
    patch_spec(workspace / "projects" / "demo", {"training": {"hyperparameters": {"epochs": 6}}})
    assert client.get("/api/projects/demo/drift").json()["count"] >= 1
    resolved = client.post("/api/projects/demo/drift/resolve", json={"action": "spec_wins"})
    assert resolved.status_code == 200
    assert resolved.json()["dropped_edits"] == []  # spec_ahead 不是手改，无需丢弃
    for relative in (RECIPE, SWEEP_RECIPE):
        recipe = yaml.safe_load(
            (workspace / "projects" / "demo" / relative).read_text(encoding="utf-8")
        )
        assert recipe["num_train_epochs"] == 6
    assert client.get("/api/projects/demo/drift").json()["count"] == 0


# --- 再生成（REQ-EDIT-001 的 API 面）-------------------------------------------


def test_regenerate_stages_sidecar_without_overwrite(workspace: Path) -> None:
    project = workspace / "projects" / "demo"
    hand_edit_epochs(project, 5)
    before = (project / RECIPE).read_text(encoding="utf-8")
    (project / "notes.md").write_text("# 手记\n", encoding="utf-8")  # user_added

    body = client_of(workspace).post("/api/projects/demo/regenerate").json()
    changed = {row["path"]: row for row in body["changed"]}
    assert set(changed) == {RECIPE, SWEEP_RECIPE}
    assert changed[RECIPE]["state"] == "generated_modified"
    assert changed[RECIPE]["new_ref"] == f"{RECIPE}.ftflow-new"
    assert (project / f"{RECIPE}.ftflow-new").is_file()
    assert (project / RECIPE).read_text(encoding="utf-8") == before  # 原文件不动
    assert "notes.md" not in body["added"] and "notes.md" not in changed


def test_regenerate_resolve_accept_new_requires_confirmation(workspace: Path) -> None:
    workspace.joinpath("projects/demo/notes.md").write_text("# 手记\n", encoding="utf-8")
    hand_edit_epochs(workspace / "projects" / "demo", 5)
    client = client_of(workspace)
    client.post("/api/projects/demo/regenerate")

    denied = client.post(
        "/api/projects/demo/regenerate/resolve",
        json={"resolutions": {RECIPE: "accept_new"}},
    )
    assert denied.status_code == 409
    assert denied.json()["type"] == "urn:ftflow:error:approval-required"
    # 未确认前原文件保持手改
    kept = workspace.joinpath("projects/demo", RECIPE).read_text(encoding="utf-8")
    assert kept.count("num_train_epochs: 5") >= 1


def test_regenerate_resolve_accept_new_overwrites_and_updates_baseline(workspace: Path) -> None:
    project = workspace / "projects" / "demo"
    hand_edit_epochs(project, 5)
    client = client_of(workspace)
    client.post("/api/projects/demo/regenerate")
    resolved = client.post(
        "/api/projects/demo/regenerate/resolve",
        json={"resolutions": {RECIPE: "accept_new"}, "confirmed": True},
    )
    assert resolved.status_code == 200
    recipe = yaml.safe_load((project / RECIPE).read_text(encoding="utf-8"))
    assert recipe["num_train_epochs"] == 1  # 按 Spec 覆盖，手改被丢弃
    assert not (project / f"{RECIPE}.ftflow-new").exists()  # 冗余暂存清掉
    tree = client.get("/api/projects/demo/files").json()
    assert file_state(tree, RECIPE) == "generated_clean"  # 基线已更新
    assert RECIPE not in [row["path"] for row in resolved.json()["changed"]]


def test_regenerate_resolve_keep_mine_adopts_and_exits_tracking(workspace: Path) -> None:
    project = workspace / "projects" / "demo"
    hand_edit_epochs(project, 5)
    client = client_of(workspace)
    client.post("/api/projects/demo/regenerate")
    resolved = client.post(
        "/api/projects/demo/regenerate/resolve",
        json={"resolutions": {RECIPE: "keep_mine"}},
    )
    assert resolved.status_code == 200
    assert resolved.json()["adopted"] == [RECIPE]
    assert "num_train_epochs: 5" in (project / RECIPE).read_text(encoding="utf-8")
    assert (project / f"{RECIPE}.ftflow-new").is_file()  # keep_mine 保留暂存，IDE 手工合并

    # adopted 退出模板追踪：再跑 regenerate 不再出现在 changed
    again = client.post("/api/projects/demo/regenerate").json()
    assert {row["path"] for row in again["changed"]} == {SWEEP_RECIPE}
    assert again["adopted"] == [RECIPE]
    tree = client.get("/api/projects/demo/files").json()
    entry = next(row for row in tree["files"] if row["path"] == RECIPE)
    assert entry["adopted"] is True


def test_regenerate_resolve_rejects_paths_outside_changed(workspace: Path) -> None:
    project = workspace / "projects" / "demo"
    (project / "notes.md").write_text("# 手记\n", encoding="utf-8")  # user_added 永不触碰
    response = client_of(workspace).post(
        "/api/projects/demo/regenerate/resolve",
        json={"resolutions": {"notes.md": "accept_new"}, "confirmed": True},
    )
    assert response.status_code == 422
    assert "不在本次再生成的改动清单" in response.json()["detail"]
    assert (project / "notes.md").read_text(encoding="utf-8") == "# 手记\n"


def test_get_file_refuses_symlink_outside_project(workspace: Path) -> None:
    """GET 文件接口不能跟随工程内符号链接读出工程外内容（审查 P0）。"""
    project = workspace / "projects" / "demo"
    secret = workspace / "secret.txt"
    secret.write_text("TOP-SECRET", encoding="utf-8")
    (project / "leak.txt").symlink_to(secret)

    response = client_of(workspace).get("/api/projects/demo/files/leak.txt")

    assert response.status_code == 422
    assert "TOP-SECRET" not in response.text
    assert "符号链接" in response.json()["detail"] or "符号链接" in response.json().get(
        "hint", ""
    )


def test_files_and_single_file_render_once_without_full_tree_scan(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PERF-06：GET /files 与 GET /files/{path} 单次请求各只调用 render_files 一次，
    且单文件读取不触发全树 classify_files 扫描。"""
    from ftflow.core import edits, generator

    real_render = generator.render_files
    render_calls = 0

    def counting_render(*args: object, **kwargs: object) -> dict[str, str]:
        nonlocal render_calls
        render_calls += 1
        return real_render(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(generator, "render_files", counting_render)
    client = client_of(workspace)

    resp_tree = client.get("/api/projects/demo/files")
    assert resp_tree.status_code == 200
    assert render_calls == 1

    render_calls = 0
    monkeypatch.setattr(
        edits,
        "classify_files",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("单文件读取不应触发全树扫描")),
    )
    resp_one = client.get("/api/projects/demo/files/eval.py")
    assert resp_one.status_code == 200
    assert resp_one.json()["state"] == "generated_clean"
    assert render_calls == 1


def test_code_routes_support_optional_idempotency_key(workspace: Path) -> None:
    """代码域写路由带 Idempotency-Key 时真正重放/判冲突，不带头仍保持原行为。"""
    project = workspace / "projects" / "demo"
    readme = project / "README.md"
    original = readme.read_text(encoding="utf-8")
    client = client_of(workspace)

    # 1) POST /files/{path}：同键重放、异体 409
    first = client.post(
        "/api/projects/demo/files/README.md",
        json={"content": original + "\n<!-- v1 -->\n"},
        headers={"Idempotency-Key": "save-1"},
    )
    assert first.status_code == 200
    replay = client.post(
        "/api/projects/demo/files/README.md",
        json={"content": original + "\n<!-- v1 -->\n"},
        headers={"Idempotency-Key": "save-1"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["commit"] == first.json()["commit"]
    conflict = client.post(
        "/api/projects/demo/files/README.md",
        json={"content": original + "\n<!-- v2 -->\n"},
        headers={"Idempotency-Key": "save-1"},
    )
    assert conflict.status_code == 409

    # 2) POST /drift/resolve：同键重放、异体 409
    hand_edit_epochs(project, 4)
    d1 = client.post(
        "/api/projects/demo/drift/resolve",
        json={"action": "code_wins"},
        headers={"Idempotency-Key": "drift-1"},
    )
    assert d1.status_code == 200
    d2 = client.post(
        "/api/projects/demo/drift/resolve",
        json={"action": "code_wins"},
        headers={"Idempotency-Key": "drift-1"},
    )
    assert d2.status_code == 200
    assert d2.json()["replayed"] is True
    d_bad = client.post(
        "/api/projects/demo/drift/resolve",
        json={"action": "spec_wins"},
        headers={"Idempotency-Key": "drift-1"},
    )
    assert d_bad.status_code == 409

    # 3) POST /regenerate 与 /regenerate/resolve：同键重放
    r1 = client.post(
        "/api/projects/demo/regenerate", headers={"Idempotency-Key": "regen-1"}
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/api/projects/demo/regenerate", headers={"Idempotency-Key": "regen-1"}
    )
    assert r2.status_code == 200
    assert r2.json()["replayed"] is True

    for relative in (RECIPE, SWEEP_RECIPE):
        path = project / relative
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "num_train_epochs: 4", "num_train_epochs: 7"
            ),
            encoding="utf-8",
        )
    client.post("/api/projects/demo/regenerate")
    rr1 = client.post(
        "/api/projects/demo/regenerate/resolve",
        json={"resolutions": {RECIPE: "keep_mine"}},
        headers={"Idempotency-Key": "regen-res-1"},
    )
    assert rr1.status_code == 200
    rr2 = client.post(
        "/api/projects/demo/regenerate/resolve",
        json={"resolutions": {RECIPE: "keep_mine"}},
        headers={"Idempotency-Key": "regen-res-1"},
    )
    assert rr2.status_code == 200
    assert rr2.json()["replayed"] is True

