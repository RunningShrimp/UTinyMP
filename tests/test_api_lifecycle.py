"""Task 3 Web API 测试：自动 slug、中文显示名、教程、生命周期与回收站路由。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import jobs, workspace
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONCURRENT


def _ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    workspace.init_workspace(root, "ws")
    return root


def test_project_names_skips_dot_dirs(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    workspace.new_project(root, "demo", "客服", None)
    hidden = root / "projects" / ".tmp-ghost"
    hidden.mkdir(parents=True)
    (hidden / "project.yaml").write_text("apiVersion: ftflow/v1\n", encoding="utf-8")

    client = TestClient(create_app(root))
    body = client.get("/api/projects").json()
    assert [item["name"] for item in body["projects"]] == ["demo"]


def test_post_projects_chinese_only_auto_slug_idempotent_replay(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    client = TestClient(create_app(root))

    bad_empty = client.post(
        "/api/projects", json={}, headers={"Idempotency-Key": "k-empty"}
    )
    assert bad_empty.status_code == 422
    bad_ctrl = client.post(
        "/api/projects",
        json={"display_name": "客服\n助手"},
        headers={"Idempotency-Key": "k-ctrl"},
    )
    assert bad_ctrl.status_code == 422

    first = client.post(
        "/api/projects",
        json={"name": None, "display_name": "客服机器人"},
        headers={"Idempotency-Key": "k-zh-1"},
    )
    assert first.status_code == 201
    data1 = first.json()
    slug = data1["project"]["name"]
    assert slug.startswith("proj-")
    assert data1["cli"] == f"ftflow new {slug}"
    assert "None" not in data1["cli"]
    assert data1["replayed"] is False
    assert data1["project"]["spec"]["metadata"]["display_name"] == "客服机器人"

    replay = client.post(
        "/api/projects",
        json={"name": None, "display_name": "客服机器人"},
        headers={"Idempotency-Key": "k-zh-1"},
    )
    assert replay.status_code == 201
    data2 = replay.json()
    assert data2["replayed"] is True
    assert data2["project"]["name"] == slug
    assert data2["cli"] == f"ftflow new {slug}"
    assert len(client.get("/api/projects").json()["projects"]) == 1


def test_api_tutorial_endpoint_and_replay(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    client = TestClient(create_app(root))

    first = client.post("/api/projects/tutorial", headers={"Idempotency-Key": "tut-1"})
    assert first.status_code == 201
    body = first.json()
    assert body["project"]["name"] == "tutorial-cs"
    assert body["origin"] == "builtin://tutorial/raw.jsonl"
    assert body["replayed"] is False

    replay = client.post("/api/projects/tutorial", headers={"Idempotency-Key": "tut-1"})
    assert replay.status_code == 201
    assert replay.json()["replayed"] is True
    assert replay.json()["project"]["name"] == "tutorial-cs"


def test_api_lifecycle_roundtrip_and_guards(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    proj = workspace.new_project(root, "demo", "客服", None)
    (proj / "artifacts" / "adapters" / "exp-001" / "checkpoint-10").mkdir(parents=True)
    (proj / "artifacts" / "adapters" / "exp-001" / "checkpoint-10" / "w.bin").write_bytes(b"123")
    client = TestClient(create_app(root))

    # Rename
    renamed = client.patch(
        "/api/projects/demo",
        json={"display_name": "中文名称"},
        headers={"Idempotency-Key": "ren-1"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["display_name"] == "中文名称"
    listing = client.get("/api/projects").json()["projects"]
    assert listing[0]["display_name"] == "中文名称"

    # Clone
    cloned = client.post(
        "/api/projects/demo/clone",
        json={"name": "demo-clone", "display_name": "克隆工程"},
        headers={"Idempotency-Key": "cln-1"},
    )
    assert cloned.status_code == 201
    assert cloned.json()["name"] == "demo-clone"

    # Disk
    disk = client.get("/api/projects/demo/disk")
    assert disk.status_code == 200
    assert disk.json()["cleanable_checkpoint_bytes"] == 3

    # Clean checkpoints guards & confirm
    no_confirm = client.post(
        "/api/projects/demo/checkpoints/clean",
        json={"confirm": False},
        headers={"Idempotency-Key": "cc-no"},
    )
    assert no_confirm.status_code == 409
    assert no_confirm.json()["code"] == EXIT_APPROVAL

    cleaned = client.post(
        "/api/projects/demo/checkpoints/clean",
        json={"confirm": True},
        headers={"Idempotency-Key": "cc-yes"},
    )
    assert cleaned.status_code == 200
    assert cleaned.json()["freed_bytes"] == 3

    # Delete guards (active job -> 409 code 17, no confirm -> 409 code 6)
    jobs.create_job(root, "job-live", "demo", "train.sft", "cmd", "state/logs/l.log")
    active_del = client.delete(
        "/api/projects/demo?confirm=true", headers={"Idempotency-Key": "del-act"}
    )
    assert active_del.status_code == 409
    assert active_del.json()["code"] == EXIT_CONCURRENT
    jobs.cancel(root, "job-live", "done")

    unconfirmed = client.request(
        "DELETE",
        "/api/projects/demo",
        json={"confirm": False},
        headers={"Idempotency-Key": "del-no"},
    )
    assert unconfirmed.status_code == 409
    assert unconfirmed.json()["code"] == EXIT_APPROVAL

    # Trash + replay
    trashed = client.request(
        "DELETE",
        "/api/projects/demo",
        json={"confirm": True},
        headers={"Idempotency-Key": "del-yes"},
    )
    assert trashed.status_code == 200
    trash_id = trashed.json()["trash_id"]
    trashed_replay = client.request(
        "DELETE",
        "/api/projects/demo",
        json={"confirm": True},
        headers={"Idempotency-Key": "del-yes"},
    )
    assert trashed_replay.status_code == 200
    assert trashed_replay.json()["replayed"] is True
    assert trashed_replay.json()["trash_id"] == trash_id

    trash_list = client.get("/api/trash").json()
    assert [item["trash_id"] for item in trash_list["items"]] == [trash_id]
    assert trash_list["items"][0]["archived_pipelines"] == 0

    # Restore: missing 404, slug collision 409, then success 200
    assert (
        client.post(
            "/api/trash/trash-20261226-000000-000000/restore",
            headers={"Idempotency-Key": "res-404"},
        ).status_code
        == 404
    )
    workspace.new_project(root, "demo", "占用", None)
    collision = client.post(
        f"/api/trash/{trash_id}/restore", headers={"Idempotency-Key": "res-col"}
    )
    assert collision.status_code == 409
    assert collision.json()["code"] == EXIT_CONCURRENT
    occ_trash = client.delete(
        "/api/projects/demo?confirm=true", headers={"Idempotency-Key": "del-occ"}
    ).json()["trash_id"]
    client.delete(f"/api/trash/{occ_trash}?confirm=true", headers={"Idempotency-Key": "prg-occ"})

    restored = client.post(
        f"/api/trash/{trash_id}/restore", headers={"Idempotency-Key": "res-1"}
    )
    assert restored.status_code == 200
    assert restored.json()["name"] == "demo"

    # Trash again + purge + replay
    trash_id_2 = client.delete(
        "/api/projects/demo?confirm=true", headers={"Idempotency-Key": "del-yes-2"}
    ).json()["trash_id"]
    purge_no = client.delete(
        f"/api/trash/{trash_id_2}", headers={"Idempotency-Key": "prg-no"}
    )
    assert purge_no.status_code == 409
    assert purge_no.json()["code"] == EXIT_APPROVAL

    purged = client.delete(
        f"/api/trash/{trash_id_2}?confirm=true", headers={"Idempotency-Key": "prg-yes"}
    )
    assert purged.status_code == 200
    assert purged.json()["purged"] is True
    assert str(root) not in purged.text

    purged_replay = client.delete(
        f"/api/trash/{trash_id_2}?confirm=true", headers={"Idempotency-Key": "prg-yes"}
    )
    assert purged_replay.status_code == 200
    assert purged_replay.json()["replayed"] is True
    assert client.get("/api/trash").json()["items"] == []
