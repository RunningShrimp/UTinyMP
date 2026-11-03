"""CLI 冒烟：init / new / list / validate 与退出码。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ftflow.cli.main import main


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    return tmp_path


def test_init_creates_skeleton(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert (tmp_path / "ftflow.yaml").is_file()
    for rel in ("projects", "cache", "state", "targets"):
        assert (tmp_path / rel).is_dir()


def test_init_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["init"]) == 0


def test_new_then_validate_ok(workspace: Path) -> None:
    assert main(["new", "demo"]) == 0
    project = workspace / "projects" / "demo"
    assert (project / "project.yaml").is_file()
    assert (project / ".git").exists()
    assert (project / "datasets" / "source").is_dir()
    assert main(["validate", "demo"]) == 0


def test_new_twice_refuses(workspace: Path) -> None:
    assert main(["new", "demo"]) == 0
    assert main(["new", "demo"]) == 2


def test_list_json(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    capsys.readouterr()
    assert main(["--json", "list"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"][0]["name"] == "demo"


def test_validate_reports_broken_yaml(workspace: Path) -> None:
    assert main(["new", "demo"]) == 0
    path = workspace / "projects" / "demo" / "project.yaml"
    path.write_text("apiVersion: ftflow/v1\nkind: TrainingProject\n", encoding="utf-8")
    assert main(["validate", "demo"]) == 2


def test_commands_outside_workspace_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["list"]) == 2


def test_show_plan_lists_steps(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    capsys.readouterr()
    assert main(["--json", "show", "demo", "--plan"]) == 0
    payload = json.loads(capsys.readouterr().out)
    steps = payload["data"]["steps"]
    assert steps[0]["id"] == "data.inspect"
    assert steps[-1]["kind"] == "eval"
    assert steps[-1]["depends_on"] == ["train.qlora.sft"]
