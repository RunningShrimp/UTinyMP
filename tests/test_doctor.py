"""REQ-UX-004 环境体检只读性与 doctor --fix 审批门 / R1/R7 保护单测（ADR-0023 §3）。"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from ftflow.core import doctor, jobs, models
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONCURRENT, FtwError
from ftflow.core.paths import WORKSPACE_CACHE_DIR
from ftflow.core.workspace import init_workspace


def _snapshot_tree(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


def _make_workspace_missing_dirs(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    shutil.rmtree(root / "state")
    shutil.rmtree(root / WORKSPACE_CACHE_DIR)
    assert not (root / WORKSPACE_CACHE_DIR).exists()
    assert not (root / "agent" / "audit").exists()
    return root


def test_req_ux_004_run_checks_is_strictly_readonly(tmp_path: Path) -> None:
    """REQ-UX-004：L1 只读体检绝不创建任何缺失目录或文件，覆盖全部核心维度。"""
    root = _make_workspace_missing_dirs(tmp_path)
    before = _snapshot_tree(root)

    checks = doctor.run_checks(root)

    assert _snapshot_tree(root) == before
    by_id = {check.id: check for check in checks}
    expected_ids = {
        "python_version",
        "tool_uv",
        "tool_git",
        "workspace_ready",
        "container_runtime",
        "hardware_accelerator",
        "train_engine",
        "model_cache",
    }
    assert expected_ids.issubset(by_id.keys())
    assert by_id["workspace_ready"].ok is False
    assert by_id["workspace_ready"].auto_fixable is True
    assert not (root / "state").exists()
    assert not (root / WORKSPACE_CACHE_DIR).exists()


def test_req_ux_004_remote_target_checker_callback_and_unregistered_error(tmp_path: Path) -> None:
    """远端目标检查走回调注册表，不反向 import deploy；未注册时返回 error 项。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    doctor.register_remote_checker(None)

    unregistered = doctor.run_checks(root, target="gpu1")
    remote_item = next(item for item in unregistered if item.id == "remote_target")
    assert remote_item.ok is False
    assert remote_item.severity == "error"

    try:
        doctor.register_remote_checker(
            lambda ws, alias: [
                doctor.DoctorCheck(
                    id="remote_target",
                    ok=True,
                    severity="info",
                    detail=f"{alias} ok at {ws.name}",
                )
            ]
        )
        registered = doctor.run_checks(root, target="gpu1")
        remote_ok = next(item for item in registered if item.id == "remote_target")
        assert remote_ok.ok is True
        assert "gpu1" in remote_ok.detail
    finally:
        doctor.register_remote_checker(None)

    # 显式 remote_check_fn 也可直接注入
    direct = doctor.run_checks(
        root,
        target="gpu2",
        remote_check_fn=lambda _ws, alias: [
            doctor.DoctorCheck(id="remote_ssh", ok=True, severity="info", detail=alias)
        ],
    )
    assert any(item.id == "remote_ssh" and item.ok for item in direct)


def test_req_ux_004_apply_fixes_blocks_when_job_running_exits_17(tmp_path: Path) -> None:
    """REQ-UX-004（R1/R7）：存在 running 任务时 apply_fixes(..., yes=True) 退码 17 且零改动。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    # 故意缺 cache/ 和 agent/audit/ 使其存在可修复项
    shutil.rmtree(root / WORKSPACE_CACHE_DIR)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.sft", "train", f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)

    checks = doctor.run_checks(root)
    assert any(c.id == "workspace_ready" and not c.ok for c in checks)
    before = _snapshot_tree(root)

    with pytest.raises(FtwError) as caught:
        doctor.apply_fixes(root, checks, yes=True)

    assert caught.value.code == EXIT_CONCURRENT
    assert _snapshot_tree(root) == before
    assert not (root / WORKSPACE_CACHE_DIR).exists()
    assert not (root / "agent" / "audit" / "doctor.jsonl").exists()


def test_req_ux_004_apply_fixes_requires_yes_approval_exits_6(tmp_path: Path) -> None:
    """REQ-UX-004（R4）：未传 yes=True 时拒绝执行修复并退码 6，保持零改动。"""
    root = _make_workspace_missing_dirs(tmp_path)
    checks = doctor.run_checks(root)
    before = _snapshot_tree(root)

    with pytest.raises(FtwError) as caught:
        doctor.apply_fixes(root, checks, yes=False)

    assert caught.value.code == EXIT_APPROVAL
    assert _snapshot_tree(root) == before
    assert not (root / "state").exists()
    assert not (root / "agent" / "audit" / "doctor.jsonl").exists()


def test_req_ux_004_apply_fixes_repairs_dirs_writes_audit_and_turns_green(tmp_path: Path) -> None:
    """REQ-UX-004：yes=True 补建缺失目录并修权限，写 doctor.jsonl 审计，复查项转绿。"""
    root = _make_workspace_missing_dirs(tmp_path)
    # 顺便测试目录权限修复：把 projects/ 设为只读
    projects_dir = root / "projects"
    os.chmod(projects_dir, 0o555)
    try:
        checks = doctor.run_checks(root)
        before_ws = next(c for c in checks if c.id == "workspace_ready")
        assert before_ws.ok is False

        result = doctor.apply_fixes(root, checks, yes=True, actor="rs")

        assert result["ok"] is True
        assert (root / "state").is_dir()
        assert (root / WORKSPACE_CACHE_DIR).is_dir()
        assert (root / "agent" / "audit").is_dir()
        assert os.access(projects_dir, os.W_OK | os.X_OK)

        audit_file = root / "agent" / "audit" / "doctor.jsonl"
        assert audit_file.is_file()
        records = [
            json.loads(line)
            for line in audit_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(records) >= 3
        for rec in records:
            assert rec["actor"] == "rs"
            assert rec["approved_by"] == "rs:--yes"
            assert rec["check_id"] in doctor.AUTO_FIX_CHECK_IDS
            assert rec["action"] in {"mkdir", "chmod"}
            assert rec["exit_code"] == 0
            assert rec["at"]

        after_ws = next(item for item in result["after"] if item["id"] == "workspace_ready")
        assert after_ws["ok"] is True
    finally:
        if projects_dir.exists():
            os.chmod(projects_dir, 0o755)


def test_plan_fixes_enforces_strict_whitelist(tmp_path: Path) -> None:
    """plan_fixes 仅接受白名单内检查项，绝不触碰系统 Python / 驱动 / 远端项。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    synthetic_non_whitelist = [
        doctor.DoctorCheck("python_version", False, "error", "old python", auto_fixable=True),
        doctor.DoctorCheck("hardware_accelerator", False, "error", "no cuda", auto_fixable=True),
        doctor.DoctorCheck("remote_target", False, "error", "bad key", auto_fixable=True),
        doctor.DoctorCheck("train_engine", False, "warn", "missing", auto_fixable=True),
    ]
    assert doctor.plan_fixes(root, synthetic_non_whitelist) == []


def test_model_cache_not_autofixable_outside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非工作区目录缺少 model_cache 时标记不可自动修复并提示 ftflow init。"""
    empty = tmp_path / "not-a-ws"
    empty.mkdir()
    monkeypatch.setattr(
        doctor.shutil,
        "which",
        lambda name: "/usr/bin/modelscope" if name == "modelscope" else None,
    )
    monkeypatch.delenv(models.MODELSCOPE_CACHE_ENV, raising=False)
    checks = doctor.run_checks(empty)
    cache_check = next(c for c in checks if c.id == "model_cache")
    assert cache_check.ok is False
    assert cache_check.auto_fixable is False
    assert cache_check.fix_cmd == "ftflow init"
    assert WORKSPACE_CACHE_DIR == "cache"
