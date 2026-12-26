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
        ("project:create:demo-2", "k6", "demo-2"),
        ("project:create:auto", "k7", "demo-2"),
        ("run:demo-2:train", "k8", "job-other"),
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
    assert purge_res["cleared_idempotency"] == 5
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
