"""归档、取消归档与恢复（PRD US-MGR-005）。

- 归档：先看 diff、人确认后提交并打 tag `archive/<日期>`，登记表记状态与数据版本；
- 恢复：只恢复代码与配置，数据按登记表指纹校验，缺数据给拉取命令；
- 取消归档：登记表改回 active，git tag 保留。
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from ftflow.cli.main import main
from ftflow.core import registry, vcs

EXIT_OK = 0
EXIT_CONFIG = 2


class _Tty(io.StringIO):
    """假终端：能回答确认提示（isatty 为真）。"""

    def isatty(self) -> bool:
        return True


def _write_data(project: Path, rows: int = 2) -> Path:
    """造一份 validated 训练集（数据版本指纹靠它）。"""
    target = project / "datasets" / "validated" / "train.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    rows_text = "".join(
        f'{{"messages": [{{"role": "user", "content": "{index}"}}]}}\n' for index in range(rows)
    )
    target.write_text(rows_text, encoding="utf-8")
    return target


def test_archive_writes_registry_and_tag(demo: Path) -> None:
    """归档：打 tag + 写登记表（状态、tag、数据指纹）。"""
    project = demo
    workspace = demo.parent.parent
    _write_data(project)

    assert main(["project", "archive", "demo"]) == EXIT_OK

    record = registry.get_record(workspace, "demo")
    assert record is not None
    assert record["status"] == registry.STATUS_ARCHIVED
    assert record["tag"].startswith("archive/")
    assert record["data"]["present"] is True
    assert record["data"]["rows"] == 2
    assert vcs.tag_exists(project, record["tag"])


def test_archive_shows_diff_and_needs_confirmation(demo: Path) -> None:
    """有未提交改动：先给人看 diff；非交互环境不许瞎批准。"""
    project = demo
    (project / "project.yaml").write_text(
        (project / "project.yaml").read_text(encoding="utf-8") + "\n# 手改过\n",
        encoding="utf-8",
    )

    assert main(["project", "archive", "demo"]) == EXIT_CONFIG
    assert not vcs.list_tags(project)


def test_archive_commits_pending_changes_when_approved(demo: Path) -> None:
    """批准后：先提交改动再打 tag，归档的是确认过的那一版。"""
    project = demo
    workspace = demo.parent.parent
    (project / "project.yaml").write_text(
        (project / "project.yaml").read_text(encoding="utf-8") + "\n# 手改过\n",
        encoding="utf-8",
    )

    assert main(["project", "archive", "demo", "--yes"]) == EXIT_OK

    assert vcs.is_clean(project)
    record = registry.get_record(workspace, "demo")
    assert record is not None
    assert vcs.tag_exists(project, record["tag"])


def test_archive_rejection_changes_nothing(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """人拒绝：没有 tag、没有登记，退出码 0。"""
    monkeypatch.setattr("sys.stdin", _Tty("no\n"))
    project = demo
    workspace = demo.parent.parent
    (project / "project.yaml").write_text(
        (project / "project.yaml").read_text(encoding="utf-8") + "\n# 手改过\n",
        encoding="utf-8",
    )

    assert main(["project", "archive", "demo"]) == EXIT_OK
    assert not vcs.list_tags(project)
    assert registry.get_record(workspace, "demo") is None


def test_restore_brings_back_code_and_keeps_data(demo: Path) -> None:
    """恢复：代码回到归档那一版，数据不动，状态报一致。"""
    project = demo
    workspace = demo.parent.parent
    _write_data(project)
    assert main(["project", "archive", "demo"]) == EXIT_OK
    record = registry.get_record(workspace, "demo")
    tag = record["tag"] if record else ""

    (project / "project.yaml").write_text(
        (project / "project.yaml").read_text(encoding="utf-8") + "\n# 归档后改的\n",
        encoding="utf-8",
    )
    assert main(["project", "restore", "demo", tag, "--yes"]) == EXIT_OK

    assert "# 归档后改的" not in (project / "project.yaml").read_text(encoding="utf-8")
    assert (project / "datasets" / "validated" / "train.jsonl").is_file()
    after = registry.get_record(workspace, "demo")
    assert after is not None
    assert after["status"] == registry.STATUS_ACTIVE
    assert after["restored_from"] == tag


def test_restore_reports_missing_data_with_pull_command(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """数据没了：恢复照做，但要说清缺数据并给拉取命令。"""
    project = demo
    workspace = demo.parent.parent
    data = _write_data(project)
    assert main(["project", "archive", "demo"]) == EXIT_OK
    record = registry.get_record(workspace, "demo")
    tag = record["tag"] if record else ""
    data.unlink()

    assert main(["project", "restore", "demo", tag, "--yes"]) == EXIT_OK

    output = capsys.readouterr().out
    assert "缺失" in output
    assert "--collect" in output


def test_unarchive_clears_status_but_keeps_tag(demo: Path) -> None:
    """取消归档：登记表改回 active，tag 保留（还能再恢复）。"""
    project = demo
    workspace = demo.parent.parent
    assert main(["project", "archive", "demo"]) == EXIT_OK
    record = registry.get_record(workspace, "demo")
    tag = record["tag"] if record else ""

    assert main(["project", "unarchive", "demo"]) == EXIT_OK

    after = registry.get_record(workspace, "demo")
    assert after is not None
    assert after["status"] == registry.STATUS_ACTIVE
    assert vcs.tag_exists(project, tag)


def test_restore_unknown_tag_exits_2(demo: Path) -> None:
    """tag 不存在：退 2 并列出可用的 tag。"""
    assert main(["project", "restore", "demo", "archive/1999-01-01", "--yes"]) == EXIT_CONFIG


def test_unarchive_without_record_exits_2(demo: Path) -> None:
    """没有归档记录就不假装取消过。"""
    assert main(["project", "unarchive", "demo"]) == EXIT_CONFIG


def test_registry_survives_corrupted_file(demo: Path) -> None:
    """登记表坏了就当空表，不让整个命令崩掉。"""
    workspace = demo.parent.parent
    path = workspace / registry.REGISTRY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{半截", encoding="utf-8")
    assert registry.read_registry(workspace)["projects"] == []
    assert main(["project", "archive", "demo"]) == EXIT_OK
    assert registry.get_record(workspace, "demo") is not None


def test_top_level_archive_is_the_same_entry(demo: Path) -> None:
    """顶层 archive 与 project archive 是同一个入口。"""
    project = demo
    workspace = demo.parent.parent
    assert main(["archive", "demo"]) == EXIT_OK
    record = registry.get_record(workspace, "demo")
    assert record is not None
    assert vcs.tag_exists(project, record["tag"])
    payload = json.loads(json.dumps({"tag": record["tag"]}))
    assert payload["tag"].startswith("archive/")
