"""生成物契约验收：干净工程通过，四类破坏各被对应检查抓到。"""

from __future__ import annotations

from pathlib import Path

import yaml

from ftflow.core.verify import CHECKS, summarize, verify_project
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def checks(project: Path) -> set[str]:
    return {issue.check for issue in verify_project(project)}


def test_clean_project_passes(tmp_path: Path) -> None:
    project = make(tmp_path)
    assert verify_project(project) == []
    grouped = summarize([])
    assert set(CHECKS) <= set(grouped)


def test_g1_catches_platform_import(tmp_path: Path) -> None:
    project = make(tmp_path)
    script = project / "build_data.py"
    script.write_text(script.read_text(encoding="utf-8") + "\nimport ftflow\n", encoding="utf-8")
    assert "G1" in checks(project)


def test_g3_catches_absolute_path(tmp_path: Path) -> None:
    project = make(tmp_path)
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    spec["data"]["sources"][0]["path"] = "/Users/rs/data/raw.jsonl"
    (project / "project.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    assert {"G3", "G5"} & checks(project)


def test_g4_catches_unpinned_requirement(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "requirements.txt").write_text("pyyaml\n", encoding="utf-8")
    assert "G4" in checks(project)


def test_g5_catches_syntax_error(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "build_data.py").write_text("def broken(:\n", encoding="utf-8")
    assert "G5" in checks(project)


def test_missing_project_yaml_reports_spec(tmp_path: Path) -> None:
    issues = verify_project(tmp_path)
    assert [issue.check for issue in issues] == ["SPEC"]
