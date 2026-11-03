"""LLaMA-Factory 适配器：命令形状、环境变量优先级、缺配方/缺二进制的报错。"""

from __future__ import annotations

from pathlib import Path

import pytest

from ftflow.adapters import llamafactory
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def fake_binary(tmp_path: Path) -> Path:
    path = tmp_path / "llamafactory-cli"
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_train_argv_uses_env_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    binary = fake_binary(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(binary))
    argv = llamafactory.train_argv(project)
    assert argv == [str(binary), "train", str(project / "recipes" / "llamafactory_sft.yaml")]


def test_env_binary_must_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(tmp_path / "missing"))
    with pytest.raises(FtwError) as caught:
        llamafactory.binary()
    assert "不存在" in caught.value.message


def test_missing_binary_gives_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FTFLOW_LLAMAFACTORY", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FtwError) as caught:
        llamafactory.binary()
    assert "FTFLOW_LLAMAFACTORY" in (caught.value.hint or "")


def test_missing_recipe_is_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_binary(tmp_path)))
    (project / "recipes" / "llamafactory_sft.yaml").unlink()
    with pytest.raises(FtwError) as caught:
        llamafactory.train_argv(project)
    assert caught.value.code == 2
