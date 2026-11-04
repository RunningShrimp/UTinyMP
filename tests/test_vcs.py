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


def test_save_does_not_commit_weights(tmp_path: Path) -> None:
    """权重文件不进版本库（AGENTS §2.6 R5/R12）。"""
    project = make(tmp_path)
    (project / "checkpoint-0001.safetensors").write_bytes(b"0" * 200_000)
    (project / "README.md").write_text("# 改过\n", encoding="utf-8")
    commit = vcs.save(project, "docs: 改 README")
    assert commit
    listed = git(project, "show", "--name-only", "--pretty=format:", "HEAD")
    assert "README.md" in listed
    assert "checkpoint-0001.safetensors" not in listed
    assert "checkpoint-0001.safetensors" not in git(project, "ls-files")


def test_save_does_not_commit_proposals(tmp_path: Path) -> None:
    """提案里带真实数据样例，跟数据集一样不入库（AGENTS §2.6 R12）。"""
    project = make(tmp_path)
    proposals = project / "proposals"
    proposals.mkdir(parents=True, exist_ok=True)
    (proposals / "schema-v1.yaml").write_text("fields: []\n", encoding="utf-8")
    (project / "README.md").write_text("# 改过\n", encoding="utf-8")
    commit = vcs.save(project, "docs: 改 README")
    assert commit
    assert "proposals/schema-v1.yaml" not in git(project, "ls-files")
    assert vcs.is_clean(project)


def test_save_stages_seed_tasks_but_not_dataset_jsonl(tmp_path: Path) -> None:
    """种子任务是配置（入库），数据集 jsonl 是数据（不入库）。"""
    project = make(tmp_path)
    seeds = project / "distill" / "tasks" / "seeds.jsonl"
    seeds.parent.mkdir(parents=True, exist_ok=True)
    seeds.write_text('{"id": "s1", "input": "问题"}\n', encoding="utf-8")
    raw = project / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text('{"messages": []}\n', encoding="utf-8")
    commit = vcs.save(project, "chore: 加种子")
    assert commit
    listed = git(project, "show", "--name-only", "--pretty=format:", "HEAD")
    assert "distill/tasks/seeds.jsonl" in listed
    assert "datasets/source/raw.jsonl" not in listed


def test_save_skips_oversized_file(tmp_path: Path) -> None:
    """超大文件跳过并报告，不让整条命令失败。"""
    project = make(tmp_path)
    (project / "big.txt").write_text("x" * (vcs.MAX_STAGE_BYTES + 1), encoding="utf-8")
    (project / "README.md").write_text("# 改过\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="跳过"):
        commit = vcs.save(project, "docs: 改 README")
    assert commit
    listed = git(project, "show", "--name-only", "--pretty=format:", "HEAD")
    assert "big.txt" not in listed


def test_save_only_stages_whitelisted_text(tmp_path: Path) -> None:
    """非白名单后缀（如 .json）不进版本库。"""
    project = make(tmp_path)
    (project / "data.json").write_text("{}\n", encoding="utf-8")
    (project / "README.md").write_text("# 改过\n", encoding="utf-8")
    assert vcs.save(project, "docs: 改 README")
    listed = git(project, "show", "--name-only", "--pretty=format:", "HEAD")
    assert "data.json" not in listed


def test_archive_creates_tag(tmp_path: Path) -> None:
    project = make(tmp_path)
    tag = vcs.archive(project)
    assert tag.startswith("archive/")
    assert tag in git(project, "tag", "--list")


def test_archive_refuses_dirty_tree(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "README.md").write_text("# 未提交\n", encoding="utf-8")
    with pytest.raises(FtwError) as caught:
        vcs.archive(project)
    assert caught.value.code == 2
    assert "未提交" in caught.value.message


def commit(project: Path, message: str) -> subprocess.CompletedProcess[str]:
    """在工程里直接 git commit（带钩子）：返回结果自己看退出码与输出。"""
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@local", "commit", "-m", message],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )


def test_new_project_installs_pre_commit_hook(tmp_path: Path) -> None:
    """生成工程时装上 pre-commit 钩子（PRD US-MGR-005）。"""
    project = make(tmp_path)
    hook = project / ".git" / "hooks" / "pre-commit"
    assert hook.is_file()
    assert hook.stat().st_mode & 0o111


def test_pre_commit_rejects_large_file(tmp_path: Path) -> None:
    """大文件被拒绝进版本库，并提示放 artifacts/。"""
    project = make(tmp_path)
    (project / "big.bin").write_bytes(b"0" * (vcs.MAX_STAGE_BYTES + 1))
    git(project, "add", "-f", "big.bin")

    result = commit(project, "加个大文件")

    assert result.returncode != 0
    assert "pre-commit 拒绝" in result.stderr
    assert "artifacts/" in result.stderr
    assert "big.bin" not in git(project, "show", "--name-only", "--pretty=format:", "HEAD")


def test_pre_commit_rejects_weight_suffix(tmp_path: Path) -> None:
    """权重文件即使很小也不该进版本库。"""
    project = make(tmp_path)
    (project / "model.safetensors").write_text("fake\n", encoding="utf-8")
    git(project, "add", "-f", "model.safetensors")

    result = commit(project, "加个权重")

    assert result.returncode != 0
    assert "pre-commit 拒绝" in result.stderr


def test_pre_commit_allows_small_text(tmp_path: Path) -> None:
    """普通文本照常提交：钩子不能拦住正常改动。"""
    project = make(tmp_path)
    (project / "notes.md").write_text("写点东西\n", encoding="utf-8")
    git(project, "add", "-f", "notes.md")

    result = commit(project, "写点东西")

    assert result.returncode == 0
    assert "notes.md" in git(project, "show", "--name-only", "--pretty=format:", "HEAD")
