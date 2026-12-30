"""planner 状态写入路径软链防护单测（Wave 19 Reviewer 2 Minor）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from ftflow.agent._planner_state import _enter_briefing, _run_audit_step
from ftflow.agent._planner_types import BRIEF_YAML_NAME
from ftflow.core import chat
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.workspace import init_workspace, new_project


def test_run_audit_step_rejects_symlink_reports_dir(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    proj_dir = new_project(ws, "demo", "demo", None)
    outside_dir = tmp_path / "outside-reports"
    outside_dir.mkdir()
    outside_file = outside_dir / "leakage.json"
    outside_file.write_text("KEEP", encoding="utf-8")

    reports_dir = proj_dir / "reports"
    if reports_dir.exists():
        for child in reports_dir.iterdir():
            child.unlink()
        reports_dir.rmdir()
    reports_dir.symlink_to(outside_dir)

    with pytest.raises(FtwError) as err:
        _run_audit_step(proj_dir)
    assert err.value.code == EXIT_CONFIG
    assert outside_file.read_text(encoding="utf-8") == "KEEP"


def test_run_audit_step_rejects_symlink_leakage_file(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    proj_dir = new_project(ws, "demo", "demo", None)
    outside_file = tmp_path / "outside-leakage.json"
    outside_file.write_text("KEEP", encoding="utf-8")

    reports_dir = proj_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    leakage = reports_dir / "leakage.json"
    leakage.unlink(missing_ok=True)
    leakage.symlink_to(outside_file)

    with pytest.raises(FtwError) as err:
        _run_audit_step(proj_dir)
    assert err.value.code == EXIT_CONFIG
    assert outside_file.read_text(encoding="utf-8") == "KEEP"


def test_enter_briefing_rejects_symlink_brief_yaml(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    conv, _ = chat.create(ws, "test", "hello")
    cid = conv.id
    outside_file = tmp_path / "outside-brief.yaml"
    outside_file.write_text("KEEP", encoding="utf-8")

    brief_dir = ws / "agent" / "chat" / cid
    brief_dir.mkdir(parents=True, exist_ok=True)
    (brief_dir / BRIEF_YAML_NAME).symlink_to(outside_file)

    with pytest.raises(FtwError) as err:
        _enter_briefing(ws, cid, {"goal": "demo"}, {})
    assert err.value.code == EXIT_CONFIG
    assert outside_file.read_text(encoding="utf-8") == "KEEP"


def test_enter_briefing_rejects_symlink_agent_chat_dir(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    conv, _ = chat.create(ws, "test", "hello")
    cid = conv.id
    outside_chat = tmp_path / "outside-chat"
    outside_brief_dir = outside_chat / cid
    outside_brief_dir.mkdir(parents=True)
    outside_file = outside_brief_dir / BRIEF_YAML_NAME
    outside_file.write_text("KEEP", encoding="utf-8")

    chat_dir = ws / "agent" / "chat"
    chat_dir.parent.mkdir(parents=True, exist_ok=True)
    assert not chat_dir.exists()
    chat_dir.symlink_to(outside_chat)

    with pytest.raises(FtwError) as err:
        _enter_briefing(ws, cid, {"goal": "demo"}, {})
    assert err.value.code == EXIT_CONFIG
    assert outside_file.read_text(encoding="utf-8") == "KEEP"
