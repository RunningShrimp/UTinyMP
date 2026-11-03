"""工程 git：保存产生提交、归档要求干净树、脏树拒绝归档。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ftflow.core import vcs
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def git(project: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=project, capture_output=True, text=True, check=True
    )
    return completed.stdout


def test_new_project_is_clean_repo(tmp_path: Path) -> None:
    project = make(tmp_path)
    assert vcs.is_repo(project)
    assert vcs.is_clean(project)


def test_save_commits_changes(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "README.md").write_text("# 改过\n", encoding="utf-8")
    assert not vcs.is_clean(project)
    commit = vcs.save(project, "docs: 改 README")
    assert commit
    assert vcs.is_clean(project)
    assert commit in git(project, "log", "--oneline")


def test_save_without_changes_returns_empty(tmp_path: Path) -> None:
    project = make(tmp_path)
    assert vcs.save(project, "noop") == ""


def test_archive_creates_tag(tmp_path: Path) -> None:
    project = make(tmp_path)
    tag = vcs.archive(project)
    assert tag.startswith("archive-")
    assert tag in git(project, "tag", "--list")


def test_archive_refuses_dirty_tree(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "README.md").write_text("# 未提交\n", encoding="utf-8")
    with pytest.raises(FtwError) as caught:
        vcs.archive(project)
    assert caught.value.code == 2
    assert "未提交" in caught.value.message
