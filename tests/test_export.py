"""导出工程的契约测试：拷走即可交付，且不带数据与产物。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ftflow.cli.main import main
from ftflow.core.errors import FtwError
from ftflow.core.export import export_project


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    return tmp_path


def _seed_project(workspace: Path) -> Path:
    assert main(["new", "demo", "--goal", "客服问答"]) == 0
    project = workspace / "projects" / "demo"
    raw = project / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text('{"messages": []}\n', encoding="utf-8")
    return project


def test_export_copies_code_and_skips_data(workspace: Path, tmp_path: Path) -> None:
    project = _seed_project(workspace)
    target = tmp_path / "deliver"
    result = export_project(project, target)

    assert (target / "project.yaml").is_file()
    assert (target / "README.md").is_file()
    assert (target / "requirements.txt").is_file()
    assert not (target / "datasets").exists()
    assert not (target / ".git").exists()
    assert any("raw.jsonl" in name for name in result.skipped)


def test_export_refuses_non_empty_target(workspace: Path, tmp_path: Path) -> None:
    project = _seed_project(workspace)
    target = tmp_path / "deliver"
    target.mkdir()
    (target / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FtwError):
        export_project(project, target)
    assert (target / "keep.txt").read_text(encoding="utf-8") == "x"


def test_export_leaves_source_untouched(workspace: Path, tmp_path: Path) -> None:
    project = _seed_project(workspace)
    before = sorted(p.name for p in project.iterdir())
    export_project(project, tmp_path / "deliver")
    assert sorted(p.name for p in project.iterdir()) == before


def test_export_cli_emits_json(workspace: Path, tmp_path: Path,
                               capsys: pytest.CaptureFixture[str]) -> None:
    _seed_project(workspace)
    capsys.readouterr()
    assert main(["--json", "export", "demo", "--to", str(tmp_path / "out")]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"]["files"] > 0


def test_export_rejects_symlinks_with_exit_export(workspace: Path, tmp_path: Path) -> None:
    """非排除路径上的软链（文件、目录、悬空、project.yaml）均 fail-closed 退 EXIT_EXPORT。"""
    from ftflow.core.errors import EXIT_EXPORT

    project = _seed_project(workspace)
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    target = tmp_path / "deliver"

    # 1. 软链文件
    bad_file = project / "leak.txt"
    bad_file.symlink_to(outside)
    with pytest.raises(FtwError) as exc_file:
        export_project(project, target)
    assert exc_file.value.code == EXIT_EXPORT
    assert not target.exists()
    bad_file.unlink()

    # 2. 软链目录
    outside_dir = tmp_path / "ext_dir"
    outside_dir.mkdir()
    bad_dir = project / "ext"
    bad_dir.symlink_to(outside_dir)
    with pytest.raises(FtwError) as exc_dir:
        export_project(project, target)
    assert exc_dir.value.code == EXIT_EXPORT
    bad_dir.unlink()

    # 3. 悬空软链
    dangling = project / "dangling.txt"
    dangling.symlink_to(tmp_path / "missing.txt")
    with pytest.raises(FtwError) as exc_dang:
        export_project(project, target)
    assert exc_dang.value.code == EXIT_EXPORT
    dangling.unlink()

    # 4. project.yaml 为软链
    manifest = project / "project.yaml"
    manifest_copy = tmp_path / "project.yaml.bak"
    manifest_copy.write_bytes(manifest.read_bytes())
    manifest.unlink()
    manifest.symlink_to(manifest_copy)
    with pytest.raises(FtwError) as exc_man:
        export_project(project, target)
    assert exc_man.value.code == EXIT_EXPORT
    manifest.unlink()
    manifest.write_bytes(manifest_copy.read_bytes())

    # 5. 排除目录（如 .venv）内的软链不应阻断导出
    venv_link = project / ".venv" / "bin" / "python"
    venv_link.parent.mkdir(parents=True, exist_ok=True)
    venv_link.symlink_to(outside)
    result = export_project(project, target)
    assert (target / "project.yaml").is_file()
    assert not (target / ".venv").exists()
    assert result.included
