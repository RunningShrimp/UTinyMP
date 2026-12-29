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
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FTFLOW_LLAMAFACTORY", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FtwError) as caught:
        llamafactory.binary()
    assert "FTFLOW_LLAMAFACTORY" in (caught.value.hint or "")


def test_binary_auto_discovers_train_venv_from_cwd_and_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UX-04：未设环境变量且 PATH 无命中时，自动向上探测 .cache/train-venv/bin/llamafactory-cli。"""
    venv_bin = tmp_path / ".cache" / "train-venv" / "bin"
    venv_bin.mkdir(parents=True)
    discovered = fake_binary(venv_bin)
    nested = tmp_path / "projects" / "demo"
    nested.mkdir(parents=True)
    monkeypatch.delenv("FTFLOW_LLAMAFACTORY", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    monkeypatch.chdir(nested)
    assert llamafactory.binary() == str(discovered.resolve())
    # 显式环境变量始终最高优先
    explicit = fake_binary(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(explicit))
    assert llamafactory.binary() == str(explicit)


def test_parse_metric_rows_preserves_eval_loss_while_series_stays_train_only(
    tmp_path: Path,
) -> None:
    """PERF-04：parse_metric_rows 保留 loss/eval_loss，parse_metric_series 保持纯 loss。"""
    log = tmp_path / "train.log"
    log.write_text(
        "{'loss': '1.5', 'epoch': '0.5'}\n"
        "{'eval_loss': '1.2', 'epoch': '1.0'}\n"
        "{'train_runtime': '5.0', 'train_loss': '1.5', 'epoch': '1.0'}\n",
        encoding="utf-8",
    )
    rows = llamafactory.parse_metric_rows(log)
    assert len(rows) == 2
    assert rows[0]["loss"] == pytest.approx(1.5)
    assert rows[1]["eval_loss"] == pytest.approx(1.2)
    series = llamafactory.parse_metric_series(log)
    assert len(series) == 1
    assert "eval_loss" not in series[0]


def test_version_and_has_gpu_probe_cache_reduces_subprocess_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PERF-13：冷启探针进程内缓存，二次调用不重复起子进程，clear_probe_cache 可清空。"""
    llamafactory.clear_probe_cache()
    engine = fake_binary(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
    monkeypatch.setattr(llamafactory.shutil, "which", lambda name: None)
    calls = {"n": 0}

    def counting_run(argv, **kwargs):
        calls["n"] += 1
        if "version" in argv:
            return SimpleNamespace(returncode=0, stdout="version 0.9.5\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="1\n", stderr="")

    monkeypatch.setattr(llamafactory.subprocess, "run", counting_run)
    assert llamafactory.version() == "0.9.5"
    assert llamafactory.version() == "0.9.5"
    assert calls["n"] == 1

    monkeypatch.setattr(llamafactory, "engine_python", lambda: str(engine))
    assert llamafactory.has_gpu() is True
    assert llamafactory.has_gpu() is True
    assert calls["n"] == 2

    llamafactory.clear_probe_cache()
    assert llamafactory.has_gpu() is True
    assert calls["n"] == 3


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


def test_engine_python_parses_shebang_with_256_byte_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """engine_python 只读前 256 字节并用 shlex.split 解析 env python3 与绝对路径 shebang。"""
    script = tmp_path / "llamafactory-cli"
    script.write_bytes(b"#!/usr/bin/env python3\n" + b"\xff" * 4096)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(script))
    monkeypatch.setattr(
        llamafactory.shutil, "which", lambda name: "/usr/bin/python3" if name == "python3" else None
    )
    assert llamafactory.engine_python() == "/usr/bin/python3"

    script.write_bytes(b"#!/usr/bin/env -S python3\nprint('hi')\n")
    assert llamafactory.engine_python() == "/usr/bin/python3"

    script.write_bytes(b"#!/opt/venv/bin/python3.12 -s\nprint('hi')\n")
    assert llamafactory.engine_python() == "/opt/venv/bin/python3.12"

    script.write_bytes(b"#!/bin/sh\nexit 0\n")
    assert llamafactory.engine_python() is None

    script.write_bytes(b"#!/usr/bin/env 'unterminated\n")
    assert llamafactory.engine_python() is None

