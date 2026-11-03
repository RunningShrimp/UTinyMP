"""评测命令：生成物缺失报错、解释器由 FTFLOW_PYTHON 决定。"""

from __future__ import annotations

from pathlib import Path

import pytest

from ftflow.core import runner
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def test_eval_script_is_generated(tmp_path: Path) -> None:
    project = make(tmp_path)
    assert (project / "eval.py").is_file()


def test_describe_eval_uses_env_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    kind, command, argv = runner.describe_eval(project)
    assert kind == "eval.compare"
    assert argv == ["/fake/python", "eval.py"]
    assert command == "/fake/python eval.py"


def test_missing_eval_script_is_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make(tmp_path)
    (project / "eval.py").unlink()
    monkeypatch.delenv("FTFLOW_PYTHON", raising=False)
    with pytest.raises(FtwError) as caught:
        runner.describe_eval(project)
    assert caught.value.code == 2


def test_describe_for_kind_routes_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    kind, _, _ = runner.describe_for_kind(project, "eval.compare")
    assert kind == "eval.compare"


def test_describe_serve_builds_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    kind, command, argv = runner.describe_serve(project, 8123)
    assert kind == "serve.http"
    assert argv == ["/fake/python", "serve/app.py", "--port", "8123"]
    assert command.endswith("--port 8123")


def test_serve_rejects_bad_port(tmp_path: Path) -> None:
    project = make(tmp_path)
    with pytest.raises(FtwError) as caught:
        runner.describe_serve(project, 70000)
    assert caught.value.code == 2
