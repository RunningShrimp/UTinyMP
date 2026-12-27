"""Task 3 单元测试：display_name、DB 归档迁移、lifecycle 克隆/清理/二阶段回收站。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
import yaml

from ftflow.core import (
    chat,
    export,
    jobs,
    lifecycle,
    locks,
    overview,
    paths,
    registry,
    runner,
    spec,
    workspace,
)
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_CONVERSATION_NOT_FOUND,
    FtwError,
)


def _init_ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    workspace.init_workspace(root, "ws")
    return root


def _seed_sidecars(root: Path, slug: str, job_id: str) -> dict[str, Path]:
    movable = {
        "recommend": root / "state" / "recommend" / f"{slug}.json",
        "edits": root / "agent" / "edits" / slug / "baseline.json",
        "proposals": root / "agent" / "proposals" / slug / "p1.yaml",
        "snapshots": root / "agent" / "snapshots" / slug / "s1" / "file.txt",
        "uploads": root / "agent" / "uploads" / slug / "raw.jsonl",
        "plans": root / "agent" / slug / "plans" / "plan-v001.yaml",
    }
    for path in movable.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ok", encoding="utf-8")
    registry.update_record(root, slug, status="active", note="keep")
    immutable = {
        "audit": root / "agent" / "audit" / f"{slug}.jsonl",
        "edits_log": root / "agent" / "edits" / f"{slug}.jsonl",
        "signals": root / "state" / "signals" / f"{job_id}.jsonl",
    }
    for path in immutable.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"keep": true}\n', encoding="utf-8")
    return {**movable, **immutable}


def test_display_name_validation_and_golden_schema(tmp_path: Path) -> None:
    root = _init_ws(tmp_path)
    proj = workspace.new_project(
        root,
        "demo",
        "客服",
        None,
        options=workspace.NewProjectOptions(display_name="客服机器人"),
    )
    loaded, errors = spec.load_project(proj / "project.yaml")
    assert errors == []
    assert loaded.metadata.display_name == "客服机器人"

    raw = yaml.safe_load((proj / "project.yaml").read_text(encoding="utf-8"))
    for bad in ("   ", "bad\nname", "bad\x7fname"):
        candidate = {**raw, "metadata": {**raw["metadata"], "display_name": bad}}
        errs = spec.validate_mapping(candidate)
        assert errs and errs[0].loc == "/metadata/display_name"

    golden = json.loads(Path("tests/golden/project_schema.json").read_text(encoding="utf-8"))
    assert spec.Project.model_json_schema() == golden
    # templates/project/* 冻结不变：hash 稳定且新建工程零模板漂移。
    assert overview.lock_drift(proj)["drift"] == []
    assert len(paths.template_hash()) == 16


def test_legacy_chat_db_migration_runs_ensure_columns_before_index(tmp_path: Path) -> None:
    root = _init_ws(tmp_path)
    db_path = chat.store_path(root)
    db_path.unlink(missing_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL DEFAULT 'drafting',
            stage TEXT NOT NULL DEFAULT 'clarify',
            project TEXT,
            job_id TEXT,
            brief_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO conversations VALUES"
        " ('conv-old-1', '旧会话', 'done', 'ops', 'demo', 'job-1',"
        " NULL, '2026-01-01', '2026-01-02')"
    )
    conn.commit()
    conn.close()

    chat._INITIALIZED_CHAT_DBS.discard(db_path.resolve())
    got = chat.get_conversation(root, "conv-old-1")
    assert got.project == "demo"
    assert [c.id for c in chat.list_conversations(root)] == ["conv-old-1"]

    chat.archive_project_conversations(root, "demo", "trash-20261226-120000-abcdef", "2026-12-26")
    assert chat.list_conversations(root) == []
    assert len(chat.list_conversations(root, include_archived=True)) == 1
    with pytest.raises(FtwError) as exc_info:
        chat.get_conversation(root, "conv-old-1")
    assert exc_info.value.code == EXIT_CONVERSATION_NOT_FOUND


def test_legacy_jobs_db_migration_and_filters(tmp_path: Path) -> None:
    root = _init_ws(tmp_path)
    db_path = jobs.store_path(root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY, project TEXT NOT NULL, kind TEXT NOT NULL,
            status TEXT NOT NULL, command TEXT NOT NULL, log_path TEXT NOT NULL,
            created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT, exit_code INTEGER
        )
        """
    )
    conn.execute(
        "INSERT INTO jobs VALUES"
        " ('job-old-1', 'demo', 'train', 'running', 'cmd', 'log', '2026-01-01', NULL, NULL, NULL)"
    )
    conn.commit()
    conn.close()

    jobs._INITIALIZED_DBS.discard(db_path.resolve())
    assert [j.id for j in jobs.active_project_jobs(root, "demo")] == ["job-old-1"]
    archived = jobs.archive_project_jobs(
        root, "demo", "trash-20261226-120000-abcdef", "2026-12-26"
    )
    assert archived == ["job-old-1"]
    assert jobs.active_project_jobs(root, "demo") == []
    assert jobs.active_jobs(root) == []
    assert jobs.list_project_jobs(root, "demo") == []
    assert jobs.get_project_job(root, "demo", "job-old-1") is None
    assert jobs.running_job(root, "demo") is None
    assert jobs.list_jobs(root) == []
    assert [j.id for j in jobs.list_jobs(root, include_archived=True)] == ["job-old-1"]
    # 直接按 id 查 jobs.get_job 保持不过滤（供审计追溯）。
    assert jobs.get_job(root, "job-old-1").id == "job-old-1"


def test_derive_slug_pure_chinese_and_collisions() -> None:
    expected = f"proj-{hashlib.sha256('客服机器人'.encode()).hexdigest()[:8]}"
    first = lifecycle.derive_slug("客服机器人", set())
    assert first == expected
    assert lifecycle.PROJECT_NAME_PATTERN.fullmatch(first)
    second = lifecycle.derive_slug("客服机器人", {first})
    third = lifecycle.derive_slug("客服机器人", {first, second})
    assert second == f"{expected}-2"
    assert third == f"{expected}-3"
    assert lifecycle.derive_slug("Customer Support Bot", set()) == "customer-support-bot"


def test_rename_no_self_deadlock_zero_drift_and_staged_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _init_ws(tmp_path)
    proj = workspace.new_project(root, "demo", "客服", None)
    (proj / "datasets" / "source" / "raw.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    (proj / "artifacts" / "adapters" / "exp-001").mkdir(parents=True, exist_ok=True)
    (proj / "artifacts" / "adapters" / "exp-001" / "adapter.bin").write_bytes(b"weights")
    (proj / ".env").write_text("SECRET=1\n", encoding="utf-8")

    # 若 rename 预持 edit:demo 锁，flock 非重入必触发 EXIT_CONCURRENT。
    renamed = lifecycle.rename_display_name(root, "demo", "新客服助手")
    assert renamed["display_name"] == "新客服助手"
    assert overview.lock_drift(proj)["drift"] == []
    assert spec.load_project(proj / "project.yaml")[0].metadata.display_name == "新客服助手"

    with locks.acquire(root, ("edit:demo",)):
        with pytest.raises(FtwError) as lock_exc:
            lifecycle.rename_display_name(root, "demo", "被锁住")
        assert lock_exc.value.code == EXIT_CONCURRENT

    assert export.is_excluded(Path("datasets/source/raw.jsonl")) is True
    assert export.is_excluded(Path("project.yaml")) is False

    # 注入失败：临时目录与未落盘 edits 目录必须清理干净。
    real_init = lifecycle.edits.baseline_init

    def boom(project_dir: Path) -> Path:
        raise RuntimeError("injected baseline failure")

    monkeypatch.setattr(lifecycle.edits, "baseline_init", boom)
    with pytest.raises(RuntimeError, match="injected"):
        lifecycle.clone_project(root, "demo", lifecycle.CloneOptions(name="demo-bad"))
    assert not (root / "projects" / "demo-bad").exists()
    assert not list((root / "projects").glob(".tmp-demo-bad-*"))
    assert not (root / "agent" / "edits" / "demo-bad").exists()
    monkeypatch.setattr(lifecycle.edits, "baseline_init", real_init)

    cloned = lifecycle.clone_project(
        root, "demo", lifecycle.CloneOptions(name="demo-copy", display_name="克隆副本")
    )
    clone_dir = root / "projects" / "demo-copy"
    assert cloned["name"] == "demo-copy"
    assert not (clone_dir / "datasets" / "source" / "raw.jsonl").exists()
    assert not (clone_dir / "artifacts" / "adapters" / "exp-001" / "adapter.bin").exists()
    assert not (clone_dir / ".env").exists()
    assert (clone_dir / ".git").is_dir()
    assert (root / "agent" / "edits" / "demo-copy" / "baseline.json").is_file()
    loaded, errs = spec.load_project(clone_dir / "project.yaml")
    assert errs == [] and loaded.metadata.display_name == "克隆副本"


def test_clean_checkpoints_protects_symlinks_resumable_and_final_adapter(tmp_path: Path) -> None:
    root = _init_ws(tmp_path)
    proj = workspace.new_project(root, "demo", "客服", None)
    run_dir = proj / "experiments" / "exp-001"
    adapter_dir = proj / "artifacts" / "adapters" / "exp-001"
    old_ckpt = adapter_dir / "checkpoint-10"
    latest_ckpt = adapter_dir / "checkpoint-20"
    old_ckpt.mkdir(parents=True)
    latest_ckpt.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    (old_ckpt / "w.bin").write_bytes(b"a" * 100)
    (latest_ckpt / "w.bin").write_bytes(b"b" * 200)
    final_weight = adapter_dir / "adapter_model.safetensors"
    final_weight.write_bytes(b"final")
    not_dir = adapter_dir / "checkpoint-30"
    not_dir.write_text("file", encoding="utf-8")

    # 登记一个 failed 任务指向 experiments/exp-001：runner._latest_checkpoint 保护 checkpoint-20。
    jobs.create_job(
        root,
        "job-f1",
        "demo",
        "train.sft",
        "cmd",
        "state/logs/f.log",
        run_dir="experiments/exp-001",
    )
    jobs.mark_running(root, "job-f1")
    jobs.mark_finished(root, "job-f1", 1)

    with pytest.raises(FtwError) as confirm_exc:
        lifecycle.clean_checkpoints(root, "demo", confirm=False)
    assert confirm_exc.value.code == EXIT_APPROVAL

    # 符号链接 checkpoint-999 必须拒绝。
    outside = tmp_path / "outside"
    outside.mkdir()
    sym_ckpt = adapter_dir / "checkpoint-999"
    sym_ckpt.symlink_to(outside)
    with pytest.raises(FtwError) as sym_exc:
        lifecycle.clean_checkpoints(root, "demo", confirm=True)
    assert sym_exc.value.code == EXIT_CONFIG
    sym_ckpt.unlink()

    # 祖先符号链接也必须拒绝。
    sym_parent = proj / "artifacts" / "adapters" / "exp-sym"
    sym_parent.symlink_to(outside)
    with pytest.raises(FtwError) as parent_exc:
        lifecycle.clean_checkpoints(root, "demo", confirm=True)
    assert parent_exc.value.code == EXIT_CONFIG
    sym_parent.unlink()

    # 活跃任务（queued）触发退出码 17。
    jobs.create_job(root, "job-q1", "demo", "train.sft", "cmd", "state/logs/q.log")
    with pytest.raises(FtwError) as active_exc:
        lifecycle.clean_checkpoints(root, "demo", confirm=True)
    assert active_exc.value.code == EXIT_CONCURRENT
    jobs.cancel(root, "job-q1", "test")

    result = lifecycle.clean_checkpoints(root, "demo", confirm=True, keep_latest_resumable=True)
    assert result["removed_count"] == 1
    assert result["freed_bytes"] == 100
    assert not old_ckpt.exists()
    assert latest_ckpt.is_dir()
    assert final_weight.is_file()
    assert not_dir.is_file()
    assert adapter_dir.is_dir()
    assert runner._latest_checkpoint(proj, run_dir) == latest_ckpt


def test_trash_restore_purge_rollback_and_exact_idempotency_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _init_ws(tmp_path)
    workspace.new_project(root, "demo", "客服", None)
    workspace.new_project(root, "demo-2", "二号", None)
    jobs.create_job(root, "job-d1", "demo", "train.sft", "cmd", "state/logs/d1.log")
    jobs.mark_running(root, "job-d1")
    jobs.mark_finished(root, "job-d1", 0)
    conv, _ = chat.create(root, "demo-chat", "hello")
    chat.transition(root, conv.id, "clarifying", project="demo", job_id="job-d1")
    paths_map = _seed_sidecars(root, "demo", "job-d1")

    # 非法 trash_id 直接拒绝。
    with pytest.raises(FtwError) as bad_id:
        lifecycle.restore_project(root, "../escape")
    assert bad_id.value.code == EXIT_CONFIG

    # 模拟 trash 部分失败，验证逆序回滚完整复原。
    real_archive = lifecycle.jobs.archive_project_jobs

    def fail_archive(*args: object, **kwargs: object) -> list[str]:
        raise RuntimeError("boom archive")

    monkeypatch.setattr(lifecycle.jobs, "archive_project_jobs", fail_archive)
    with pytest.raises(RuntimeError, match="boom archive"):
        lifecycle.trash_project(root, "demo", confirm=True)
    assert (root / "projects" / "demo" / "project.yaml").is_file()
    assert paths_map["recommend"].is_file()
    assert paths_map["proposals"].is_file()
    assert registry.get_record(root, "demo") is not None
    assert lifecycle.list_trash(root) == []
    monkeypatch.setattr(lifecycle.jobs, "archive_project_jobs", real_archive)

    trashed = lifecycle.trash_project(root, "demo", confirm=True)
    trash_id = str(trashed["trash_id"])
    assert not (root / "projects" / "demo").exists()
    assert not paths_map["recommend"].exists()
    assert not paths_map["edits"].exists()
    assert registry.get_record(root, "demo") is None
    assert paths_map["audit"].is_file()
    assert paths_map["edits_log"].is_file()
    assert paths_map["signals"].is_file()

    # 模拟 restore 部分失败（chat 恢复失败），验证逆序回滚回 trash 且 DB 保持归档。
    real_chat_restore = lifecycle.chat.restore_project_conversations

    def fail_chat_restore(*args: object, **kwargs: object) -> int:
        raise RuntimeError("boom chat restore")

    monkeypatch.setattr(lifecycle.chat, "restore_project_conversations", fail_chat_restore)
    with pytest.raises(RuntimeError, match="boom chat restore"):
        lifecycle.restore_project(root, trash_id)
    assert not (root / "projects" / "demo").exists()
    assert (root / "state" / "trash" / trash_id / "project").is_dir()
    assert jobs.list_project_jobs(root, "demo") == []
    assert chat.list_conversations(root) == []
    monkeypatch.setattr(lifecycle.chat, "restore_project_conversations", real_chat_restore)

    # slug 被占用时 restore 拒绝覆盖。
    workspace.new_project(root, "demo", "占用", None)
    with pytest.raises(FtwError) as coll_exc:
        lifecycle.restore_project(root, trash_id)
    assert coll_exc.value.code == EXIT_CONCURRENT
    # 移走占用者后正常恢复再重移回收站用于 purge。
    occ_trash = lifecycle.trash_project(root, "demo", confirm=True)["trash_id"]
    lifecycle.restore_project(root, trash_id)
    assert (root / "projects" / "demo" / "project.yaml").is_file()
    assert paths_map["plans"].is_file()
    assert [j.id for j in jobs.list_project_jobs(root, "demo")] == ["job-d1"]
    assert chat.get_conversation(root, conv.id).project == "demo"
    lifecycle.purge_trash(root, str(occ_trash), confirm=True)

    # 写入精准幂等键测试数据（demo vs demo-2 + active purge key）。
    idem_entries = [
        ("project:create:demo", "k1", "demo"),
        ("project:create:auto", "k2", "demo"),
        ("run:demo:train", "k3", "job-d1"),
        ("stop:job-d1", "k4", "job-d1"),
        ("heal:job-d1", "k5", "job-d1"),
        ("data:delete:demo", "k9", None),
        ("data:dedupe:demo", "k10", None),
        ("data:tutorial:demo", "k11", None),
        ("data:edit:demo:1", "k12", None),
        ("project:create:demo-2", "k6", "demo-2"),
        ("project:create:auto", "k7", "demo-2"),
        ("run:demo-2:train", "k8", "job-other"),
        ("data:delete:demo-2", "k13", None),
        ("data:dedupe:demo-2", "k14", None),
        ("data:tutorial:demo-2", "k15", None),
        ("data:edit:demo-2:1", "k16", None),
        ("trash:purge:active", "keep-me", None),
    ]
    for scope, key, jid in idem_entries:
        jobs.idempotency_claim(root, scope, key)
        if jid is not None:
            jobs.idempotency_bind(root, scope, key, jid)

    trash_id_2 = str(lifecycle.trash_project(root, "demo", confirm=True)["trash_id"])
    purge_res = lifecycle.purge_trash(
        root,
        trash_id_2,
        confirm=True,
        keep_idempotency_key=("trash:purge:active", "keep-me"),
    )
    assert purge_res["cleared_idempotency"] == 9
    conn = sqlite3.connect(jobs.store_path(root))
    remaining = {(r[0], r[1]) for r in conn.execute("SELECT scope, key FROM idempotency")}
    job_row = conn.execute(
        "SELECT archived_at, trash_id FROM jobs WHERE id = 'job-d1'"
    ).fetchone()
    conv_row = sqlite3.connect(chat.store_path(root)).execute(
        "SELECT archived_at, trash_id FROM conversations WHERE id = ?", (conv.id,)
    ).fetchone()
    conn.close()
    assert remaining == {
        ("project:create:demo-2", "k6"),
        ("project:create:auto", "k7"),
        ("run:demo-2:train", "k8"),
        ("data:delete:demo-2", "k13"),
        ("data:dedupe:demo-2", "k14"),
        ("data:tutorial:demo-2", "k15"),
        ("data:edit:demo-2:1", "k16"),
        ("trash:purge:active", "keep-me"),
    }
    assert job_row[0] is not None and job_row[1] is None
    assert conv_row[0] is not None and conv_row[1] is None
    # 只增审计与信号绝不删除。
    assert paths_map["audit"].is_file()
    assert paths_map["edits_log"].is_file()
    assert paths_map["signals"].is_file()

    # 同 slug 重建后看不到旧任务与旧会话。
    workspace.new_project(root, "demo", "重生", None)
    assert jobs.list_project_jobs(root, "demo") == []
    assert chat.list_conversations(root) == []
    assert jobs.get_job(root, "job-d1").id == "job-d1"


def test_disk_usage_rejects_symlink_and_reports_categories(tmp_path: Path) -> None:
    root = _init_ws(tmp_path)
    proj = workspace.new_project(root, "demo", "客服", None)
    (proj / "datasets" / "source" / "a.jsonl").write_bytes(b"x" * 120)
    usage = lifecycle.disk_usage(root, "demo")
    assert usage["categories"]["datasets"] == 120
    assert usage["total_bytes"] >= 120

    sym_dir = root / "projects" / "sym-proj"
    sym_dir.symlink_to(proj)
    with pytest.raises(FtwError) as exc:
        lifecycle.disk_usage(root, "sym-proj")
    assert exc.value.code == EXIT_CONFIG


def test_clone_rejects_symlinked_agent_ancestor(tmp_path: Path) -> None:
    root = _init_ws(tmp_path)
    workspace.new_project(root, "demo", "客服", None)
    external = tmp_path / "external-agent"
    external.mkdir()
    marker = external / "keep.txt"
    marker.write_text("safe", encoding="utf-8")

    # 替换 root/agent 为指向外部目录的符号链接。
    import shutil

    shutil.rmtree(root / "agent")
    (root / "agent").symlink_to(external)

    with pytest.raises(FtwError) as exc:
        lifecycle.clone_project(root, "demo", lifecycle.CloneOptions(name="demo-copy"))
    assert exc.value.code == EXIT_CONFIG
    assert marker.read_text(encoding="utf-8") == "safe"
    assert not (root / "projects" / "demo-copy").exists()


def test_purge_reserved_slugs_and_untrusted_meta_job_ids(tmp_path: Path) -> None:
    root = _init_ws(tmp_path)
    # 预先写入他工程与系统设置幂等键。
    protected_entries = [
        ("run:demo:train", "p1", "job-demo-1"),
        ("plan:create:demo", "p2", "plan-v001"),
        ("project:create:auto", "p3", "demo"),
        ("deploy:demo:local", "p4", "job-demo-2"),
        ("settings:test:chat_llm", "p5", "ok"),
        ("project:tutorial", "p6", "{}"),
        ("apply:demo:prop1", "p7", "v1"),
        ("data:import:demo:up1", "p8", "{}"),
        ("stop:job-victim", "p9", "job-victim"),
        ("heal:job-victim", "p10", "job-victim"),
    ]
    for scope, key, jid in protected_entries:
        jobs.idempotency_claim(root, scope, key)
        jobs.idempotency_bind(root, scope, key, jid)

    for slug in ("train", "create", "auto", "local", "test", "tutorial"):
        workspace.new_project(root, slug, "保留词测试", None)
        trash_id = str(lifecycle.trash_project(root, slug, confirm=True)["trash_id"])
        # 篡改 meta.json 试图诱骗 purge 误删他工程 job-victim 的幂等键。
        meta_path = root / "state" / "trash" / trash_id / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["archived_job_ids"] = ["job-victim"]
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        lifecycle.purge_trash(root, trash_id, confirm=True)

    conn = sqlite3.connect(jobs.store_path(root))
    remaining = {(r[0], r[1]) for r in conn.execute("SELECT scope, key FROM idempotency")}
    conn.close()
    assert remaining == {(scope, key) for scope, key, _ in protected_entries}


def test_restore_and_list_trash_validate_meta_json(tmp_path: Path) -> None:
    root = _init_ws(tmp_path)
    workspace.new_project(root, "demo", "客服", None)
    trash_id = str(lifecycle.trash_project(root, "demo", confirm=True)["trash_id"])
    meta_path = root / "state" / "trash" / trash_id / "meta.json"
    original_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # 篡改 registry_record.name 必须被拒绝且不移动工程。
    tampered_reg = {**original_meta, "registry_record": {"name": "victim", "status": "active"}}
    meta_path.write_text(json.dumps(tampered_reg, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(FtwError) as reg_exc:
        lifecycle.restore_project(root, trash_id)
    assert reg_exc.value.code == EXIT_CONFIG
    assert not (root / "projects" / "demo").exists()

    # 非列表 sidecars 必须被拒绝。
    bad_sidecars = {**original_meta, "sidecars": "recommend"}
    meta_path.write_text(json.dumps(bad_sidecars, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(FtwError) as sc_exc:
        lifecycle.restore_project(root, trash_id)
    assert sc_exc.value.code == EXIT_CONFIG

    # list_trash 跳过各种损坏条目，绝不抛异常。
    corrupt_specs = [
        ("trash-20261226-000001-aaaaaa", "{bad json"),
        ("trash-20261226-000002-bbbbbb", json.dumps({"slug": "x1", "sidecars": 123})),
        (
            "trash-20261226-000003-cccccc",
            json.dumps({"slug": "x2", "archived_conversations": "oops"}),
        ),
        (
            "trash-20261226-000004-dddddd",
            json.dumps({"slug": "x3", "archived_conversations": True}),
        ),
    ]
    for tid, body in corrupt_specs:
        d = root / "state" / "trash" / tid
        d.mkdir(parents=True)
        (d / "meta.json").write_text(body, encoding="utf-8")
    assert lifecycle.list_trash(root) == []

    # 恢复原元数据后正常恢复。
    meta_path.write_text(json.dumps(original_meta, ensure_ascii=False), encoding="utf-8")
    assert len(lifecycle.list_trash(root)) == 1
    assert lifecycle.restore_project(root, trash_id)["name"] == "demo"


def test_rollback_trash_keeps_trash_dir_on_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _init_ws(tmp_path)
    workspace.new_project(root, "demo", "客服", None)
    trash_dir = root / "state" / "trash" / "trash-20261226-120000-123456"
    (trash_dir / "project").mkdir(parents=True)
    (trash_dir / "project" / "project.yaml").write_text("keep: true\n", encoding="utf-8")

    real_replace = lifecycle.os.replace

    def fail_replace(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(lifecycle.os, "replace", fail_replace)
    state = lifecycle._init_trash_state(trash_dir.name, "2026-12-26", "客服")
    state["moved_project"] = True
    lifecycle._rollback_trash(root, trash_dir, "demo", state)
    monkeypatch.setattr(lifecycle.os, "replace", real_replace)

    assert (trash_dir / "project" / "project.yaml").is_file()


def test_purge_trash_keeps_trash_dir_on_db_failure_and_archived_setters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _init_ws(tmp_path)
    workspace.new_project(root, "demo", "客服", None)
    conv, _ = chat.create(root, "demo-chat", "hello")
    chat.transition(root, conv.id, "clarifying", project="demo")
    trash_id = str(lifecycle.trash_project(root, "demo", confirm=True)["trash_id"])
    trash_dir = root / "state" / "trash" / trash_id

    # set_brief / set_job 不得修改已归档会话。
    with pytest.raises(FtwError) as brief_exc:
        chat.set_brief(root, conv.id, {"goal": "mutated"})
    assert brief_exc.value.code == EXIT_CONVERSATION_NOT_FOUND
    with pytest.raises(FtwError) as job_exc:
        chat.set_job(root, conv.id, "job-mutated")
    assert job_exc.value.code == EXIT_CONVERSATION_NOT_FOUND
    conn = sqlite3.connect(chat.store_path(root))
    row = conn.execute(
        "SELECT brief_json, job_id FROM conversations WHERE id = ?", (conv.id,)
    ).fetchone()
    conn.close()
    assert row == (None, None)

    # DB 更新失败时 trash_dir 须保持完好，且可重试成功。
    real_mark = lifecycle.jobs.mark_project_jobs_purged

    def boom_db(ws: Path, tid: str) -> list[str]:
        raise RuntimeError("sqlite busy")

    monkeypatch.setattr(lifecycle.jobs, "mark_project_jobs_purged", boom_db)
    with pytest.raises(RuntimeError, match="sqlite busy"):
        lifecycle.purge_trash(root, trash_id, confirm=True)
    assert trash_dir.is_dir()
    monkeypatch.setattr(lifecycle.jobs, "mark_project_jobs_purged", real_mark)

    assert lifecycle.purge_trash(root, trash_id, confirm=True)["purged"] is True
    assert not trash_dir.exists()
