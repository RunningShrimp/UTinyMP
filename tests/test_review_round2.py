"""第二轮复审 6 个回炉项的回归测试。

每项一条主线：跨工程同 alias 独占、external 显式标记 + 审批门、CLI 异常脱敏、
confirm_plan 指纹、幂等冲突类型化、NULL 老行 fail-closed。
"""

from __future__ import annotations

import logging
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi import HTTPException

from ftflow.agent import collect, planner, search
from ftflow.api import app as api_app
from ftflow.cli import main as cli
from ftflow.core import jobs, locks
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, FtwError, IdempotencyConflictError
from ftflow.core.workspace import new_project
from ftflow.deploy import dispatch
from test_dispatch import FakeRemote, _patch

BRIEF = {
    "background": "客服工单",
    "goal": "exact-match >= 0.6",
    "non_goals": ["多语言"],
    "acceptance": [{"criterion": "exact-match >= 0.6", "how_to_verify": "看 summary.json"}],
}


# --- 回炉项 1：跨工程同 alias 的远端 GPU 独占 ------------------------------------


def test_same_alias_across_projects_is_blocked(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """工程 A 的 detach 任务还在跑时，工程 B 派到同一 alias 退 17；不同 alias 放行。"""
    _patch(monkeypatch, FakeRemote())
    first = new_project(workspace, "one", "客服售后", None)
    second = new_project(workspace, "two", "客服售后", None)

    running = dispatch.dispatch_train(workspace, first, "one", "gpu", detach=True)
    assert jobs.get_job(workspace, running.id).status == "running"

    with pytest.raises(FtwError) as caught:
        dispatch.dispatch_train(workspace, second, "two", "gpu", detach=True)
    assert caught.value.code == locks.CONCURRENT_EXIT
    assert "gpu" in caught.value.message

    other = dispatch.dispatch_train(workspace, second, "two", "gpu-b", detach=True)
    assert other.status == "running"


def test_lost_remote_job_still_holds_the_alias(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """lost 也算在跑：远端可能还活着，换工程派同一 alias 照样退 17。"""
    _patch(monkeypatch, FakeRemote())
    first = new_project(workspace, "one", "客服售后", None)
    second = new_project(workspace, "two", "客服售后", None)
    job = dispatch.dispatch_train(workspace, first, "one", "gpu", detach=True)
    jobs.mark_lost(workspace, job.id, "测试失联")

    with pytest.raises(FtwError) as caught:
        dispatch.dispatch_train(workspace, second, "two", "gpu", detach=True)
    assert caught.value.code == locks.CONCURRENT_EXIT


# --- 回炉项 2：external 显式标记 + 审批门 -----------------------------------------


def _write_collect_yaml(project: Path, sources: list[dict[str, Any]]) -> Path:
    path = project / collect.SOURCE_DIR / collect.INPUT_MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"sources": sources}, allow_unicode=True), encoding="utf-8")
    return path


def test_external_source_needs_explicit_mark_and_approval(demo: Path, tmp_path: Path) -> None:
    """未标记的工程外绝对路径仍拒；标记后先审批；符号链接与 ~ 仍拒。"""
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"a": 1}\n', encoding="utf-8")
    real = str(outside.resolve())

    unmarked = _write_collect_yaml(demo, [{"id": "bad", "type": "local", "path": real}])
    with pytest.raises(FtwError) as rejected:
        collect.collect_sources(demo, unmarked)
    assert rejected.value.code == EXIT_CONFIG

    marked = _write_collect_yaml(
        demo, [{"id": "ext", "type": "local", "path": real, "external": True}]
    )
    with pytest.raises(FtwError) as pending:
        collect.collect_sources(demo, marked)
    assert pending.value.code == EXIT_APPROVAL
    assert not (demo / collect.SOURCE_DIR / "ext").exists()

    payload = collect.collect_sources(demo, marked, approve=True)
    assert payload["approval_required"] is True
    assert (demo / collect.SOURCE_DIR / "ext" / "outside.jsonl").is_file()

    link = demo / "datasets" / "seed" / "escape"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)
    linked = _write_collect_yaml(
        demo, [{"id": "link", "type": "local", "path": str(link), "external": True}]
    )
    with pytest.raises(FtwError) as link_error:
        collect.collect_sources(demo, linked)
    assert link_error.value.code == EXIT_CONFIG
    with pytest.raises(FtwError):
        collect._resolve(demo, "~/secret.jsonl", external=True)


def test_search_select_collect_chain_marks_external(demo: Path) -> None:
    """workspace 内、工程外的来源：搜索→勾选打 external→收集强制审批→批后落地。"""
    root = demo.parent.parent
    source = root / "uploads" / "flow.jsonl"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text('{"question": "q"}\n', encoding="utf-8")

    found = search.search(root, query=str(source), source="local")
    card = found["candidates"][0]
    outcome = search.select_candidates(root, demo, found["search_id"], [card["id"]])
    assert outcome["requires_approval"] is True
    assert "工程外" in str(outcome["reason"])

    manifest = demo / collect.SOURCE_DIR / collect.INPUT_MANIFEST
    entry = yaml.safe_load(manifest.read_text(encoding="utf-8"))["sources"][0]
    assert entry["external"] is True

    with pytest.raises(FtwError) as pending:
        collect.collect_sources(demo, manifest)
    assert pending.value.code == EXIT_APPROVAL
    payload = collect.collect_sources(demo, manifest, approve=True)
    assert payload["sources"][0]["id"] == entry["id"]
    assert (demo / collect.SOURCE_DIR / entry["id"] / "flow.jsonl").is_file()


def test_search_local_marks_path_outside_workspace(workspace: Path) -> None:
    """真正落在 workspace 外的候选，search 自己就打 external=True。"""
    outside = workspace.parent / f"outside-{workspace.name}" / "data.jsonl"
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.write_text('{"a": 1}\n', encoding="utf-8")

    found = search.search(workspace, query=str(outside), source="local")
    assert found["candidates"][0]["external"] is True


# --- 回炉项 3：CLI 兜底异常日志脱敏 -----------------------------------------------


@pytest.mark.parametrize("root_has_stderr_handler", [False, True])
def test_cli_unexpected_error_never_leaks_exception_text(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    root_has_stderr_handler: bool,
) -> None:
    """敏感串与 traceback 既不走 lastResort，也不走 root 的 StreamHandler。"""
    secret = "SENTINEL-DO-NOT-LEAK-7f3a"
    original_handlers = logging.getLogger().handlers[:]
    extra: logging.StreamHandler[str] | None = None

    def boom(_args: Any) -> int:
        raise RuntimeError(f"{secret}：后端连接串")

    try:
        if root_has_stderr_handler:
            extra = logging.StreamHandler(sys.stderr)
            logging.getLogger().handlers = [extra]
        else:
            logging.getLogger().handlers = []
        monkeypatch.setattr(cli, "_cmd_list", boom)
        assert cli.main(["list"]) == 9
    finally:
        logging.getLogger().handlers = original_handlers
        if extra is not None:
            extra.close()

    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    assert "Traceback" not in captured.out + captured.err
    assert "内部错误" in captured.out
    # 详情仍在文件日志里，用户文案「详情已写入服务端日志」不是空话。
    details = (workspace / cli.CLI_ERROR_LOG).read_text(encoding="utf-8")
    assert secret in details


# --- 回炉项 4：confirm_plan 指纹 --------------------------------------------------


def test_confirm_plan_uses_request_fingerprint(demo: Path) -> None:
    """SEC-10：scope 含 project；同键异体冲突；在途未绑定退 17；已绑定重放 replayed=True。"""
    from ftflow.agent.tools import run_tool
    from ftflow.core import locks

    root = demo.parent.parent
    created = run_tool(
        "plan.create",
        {"conversation_id": "conv-20261118-100000-abcd", "project": "demo", "brief": BRIEF},
        executors={"root": root},
    )
    plan_id = str(created["plan_id"])
    scope = f"plan:demo:{plan_id}"
    key = "confirm-fingerprint-1"
    foreign = jobs.request_fingerprint({"plan_id": "plan-v999", "project": "demo"})
    assert jobs.idempotency_claim(root, scope, key, fingerprint=foreign)

    with pytest.raises(IdempotencyConflictError) as caught:
        planner.confirm_plan(root, project="demo", plan_id=plan_id, idempotency_key=key)
    assert "不同的请求内容" in caught.value.message

    # 在途未绑定（bound is None）→ 退并发码 17，不能误当 replayed=True
    inflight_key = "confirm-fingerprint-inflight"
    own = jobs.request_fingerprint({"plan_id": plan_id, "project": "demo"})
    assert jobs.idempotency_claim(root, scope, inflight_key, fingerprint=own)
    with pytest.raises(FtwError) as inflight:
        planner.confirm_plan(root, project="demo", plan_id=plan_id, idempotency_key=inflight_key)
    assert inflight.value.code == locks.CONCURRENT_EXIT

    # 正常确认自动 bind，同键重放返回 replayed=True
    other_key = "confirm-fingerprint-2"
    first = planner.confirm_plan(root, project="demo", plan_id=plan_id, idempotency_key=other_key)
    assert first == {"plan_id": plan_id, "active": True, "replayed": False}
    replay = planner.confirm_plan(root, project="demo", plan_id=plan_id, idempotency_key=other_key)
    assert replay == {"plan_id": plan_id, "active": True, "replayed": True}


# --- 回炉项 5：409 判定不依赖中文串 ------------------------------------------------


def test_idempotency_409_is_type_based(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """专用子类翻 409；同文案的普通 FtwError 不翻（其他 EXIT_CONFIG 不被误判）。"""
    real = jobs.idempotency_lookup

    def typed(*args: Any, **kwargs: Any) -> tuple[bool, str | None]:
        raise IdempotencyConflictError("措辞改过了", code=EXIT_CONFIG)

    def plain(*args: Any, **kwargs: Any) -> tuple[bool, str | None]:
        raise FtwError("同一个 Idempotency-Key 被用于不同的请求内容", code=EXIT_CONFIG)

    try:
        monkeypatch.setattr(jobs, "idempotency_lookup", typed)
        with pytest.raises(HTTPException) as conflict:
            api_app._idempotent_lookup(tmp_path, "scope", "key", fingerprint="f")
        assert conflict.value.status_code == 409

        monkeypatch.setattr(jobs, "idempotency_lookup", plain)
        with pytest.raises(FtwError) as passthrough:
            api_app._idempotent_lookup(tmp_path, "scope", "key", fingerprint="f")
        assert "不同的请求内容" in passthrough.value.message
    finally:
        monkeypatch.setattr(jobs, "idempotency_lookup", real)


# --- 回炉项 6：NULL 老行 fail-closed -----------------------------------------------


def test_null_legacy_row_is_rejected_with_fingerprint(tmp_path: Path) -> None:
    """NULL 老行带指纹请求被拒且不补记；无指纹调用照旧回放；新行比对不变。"""
    db = tmp_path / "state" / "jobs.db"
    db.parent.mkdir(parents=True)
    scope, key = "run:demo:data.build", "k-legacy"
    connection = sqlite3.connect(db)
    connection.execute(jobs.IDEMPOTENCY_SCHEMA)
    connection.execute(
        "INSERT INTO idempotency (scope, key, job_id, request_hash, created_at)"
        " VALUES (?, ?, ?, NULL, ?)",
        (scope, key, "job-old", datetime.now(UTC).isoformat(timespec="seconds")),
    )
    connection.commit()
    connection.close()

    with pytest.raises(IdempotencyConflictError) as conflict:
        jobs.idempotency_lookup(tmp_path, scope, key, fingerprint="hash-a")
    assert conflict.value.code == EXIT_CONFIG
    assert "换一个 Idempotency-Key" in str(conflict.value.hint)

    connection = sqlite3.connect(db)
    stored = connection.execute(
        "SELECT request_hash FROM idempotency WHERE scope = ? AND key = ?", (scope, key)
    ).fetchone()[0]
    connection.close()
    assert stored is None
    assert jobs.idempotency_lookup(tmp_path, scope, key) == (True, "job-old")


# --- SEC-11：pre-commit 钩子加固（大写后缀、UTF-8 文件名、cat-file fail-closed） ---


def test_pre_commit_rejects_uppercase_and_utf8_weight_filenames(workspace: Path) -> None:
    """SEC-11：大写扩展名与中文文件名均不能绕过 pre-commit 检查。"""
    project = new_project(workspace, "hook-check", "测试钩子", None)
    for filename in ("MODEL.SAFETENSORS", "中文权重.PT"):
        (project / filename).write_text("fake-weight\n", encoding="utf-8")
        subprocess.run(["git", "add", "-f", filename], cwd=project, check=True)
        result = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@local", "commit", "-m", "bad"],
            cwd=project,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode != 0, f"{filename} 不应允许提交"
        assert "pre-commit 拒绝" in result.stderr
        subprocess.run(["git", "reset", "--", filename], cwd=project, check=True)
        (project / filename).unlink()

    # 钩子本身不含 `|| echo 0` 降级放行，且使用 core.quotepath=false
    hook_body = (project / ".git" / "hooks" / "pre-commit").read_text(encoding="utf-8")
    assert "|| echo 0" not in hook_body
    assert "core.quotepath=false" in hook_body
