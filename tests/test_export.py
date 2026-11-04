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
