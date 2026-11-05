"""LLaMA-Factory 适配器：命令形状、环境变量优先级、缺配方/缺二进制的报错。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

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


def _fake_run(output: str, code: int = 0):
    """假的 subprocess.run：按 stdout 回答探针。"""

    def run(argv, **kwargs):
        return SimpleNamespace(returncode=code, stdout=output, stderr="")

    return run


def test_has_gpu_reads_the_probe_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """探针答 1 就是有卡，答 0 就是没有。"""
    monkeypatch.setattr(llamafactory.shutil, "which", lambda name: None)
    monkeypatch.setattr(llamafactory, "engine_python", lambda: "/usr/bin/python3")
    monkeypatch.setattr(llamafactory.subprocess, "run", _fake_run("1\n"))

    assert llamafactory.has_gpu() is True


def test_has_gpu_is_unknown_when_the_probe_is_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """探针没给出 0/1 就是「查不到」：不能当成没有卡就拦下训练。"""
    monkeypatch.setattr(llamafactory.shutil, "which", lambda name: None)
    monkeypatch.setattr(llamafactory, "engine_python", lambda: "/usr/bin/python3")
    monkeypatch.setattr(llamafactory.subprocess, "run", _fake_run(""))

    assert llamafactory.has_gpu() is None


def test_version_status_reports_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """版本对不上要说清楚；比不了就说比不了。"""
    monkeypatch.setattr(llamafactory, "engine_present", lambda: True)
    monkeypatch.setattr(llamafactory, "version", lambda: "0.9.4")

    status, message = llamafactory.version_status("llamafactory", "0.9.5")

    assert status == "mismatch"
    assert "0.9.5" in message and "0.9.4" in message
    assert llamafactory.version_status("unsloth", "0.1.0")[0] == "unknown"


def test_install_command_uses_the_engine_interpreter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """安装命令优先用引擎解释器自己的 pip，别装到别的环境去。"""
    monkeypatch.setattr(llamafactory, "engine_python", lambda: "/opt/train/bin/python")

    assert llamafactory.install_command("0.9.5") == (
        "/opt/train/bin/python -m pip install llamafactory==0.9.5"
    )
