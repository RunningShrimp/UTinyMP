"""失败诊断：OOM 认得出来、error.json 落盘、命令行给得出怎么调。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ftflow.adapters import llamafactory
from ftflow.cli.main import main
from ftflow.core import runner, sweep, vram
from ftflow.core.workspace import init_workspace, new_project

OOM_LINE = (
    "torch.cuda.OutOfMemoryError: CUDA out of memory. "
    "Tried to allocate 2.00 GiB (GPU 0; 12.28 GiB total capacity)"
)


def oom_engine(tmp_path: Path, seconds: float = 0.3) -> Path:
    """假引擎：打印 OOM 报错行后退 1。"""
    path = tmp_path / "llamafactory-cli"
    path.write_text(f'#!/bin/sh\nsleep {seconds}\necho "{OOM_LINE}"\nexit 1\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def fake_smi(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str = "8134") -> None:
    """假 nvidia-smi：报固定显存，让采样器能取到峰值。"""
    path = tmp_path / "nvidia-smi"
    path.write_text(f"#!/bin/sh\necho {value}\n", encoding="utf-8")
    path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', '')}")
    monkeypatch.setattr(vram, "SAMPLE_INTERVAL_S", 0.05)


def test_diagnose_recognizes_oom() -> None:
    """OOM 认得出来：这是最常见也最该给建议的失败。"""
    result = llamafactory.diagnose(f"some log\n{OOM_LINE}\n")
    assert result["code"] == "OOM"
    assert "CUDA out of memory" in result["message"]


def test_diagnose_falls_back_to_engine_error() -> None:
    """不是 OOM 就是引擎错误；日志里没报错行也不编。"""
    assert llamafactory.diagnose("ValueError: bad input")["code"] == "ENGINE_ERROR"
    assert llamafactory.diagnose("")["message"]


def test_error_json_has_code_vram_and_suggestions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OOM 失败要落 error.json：code、峰值显存、怎么调、最近 checkpoint（PRD US-RUN-004）。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服", None)
    fake_smi(monkeypatch, tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(oom_engine(tmp_path)))

    job = runner.run_train(root, project, "demo")

    assert job.status == "failed"
    report = json.loads(
        (project / "experiments" / "exp-001" / "error.json").read_text(encoding="utf-8")
    )
    assert report["code"] == "OOM"
    assert report["peak_vram_mib"] == 8134
    assert any("cutoff_len" in item for item in report["suggestions"])
    assert report["exit_code"] == 1


def test_error_json_points_at_latest_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """最近 checkpoint 要留在报告里：OOM 之后好从断点接着跑。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服", None)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(oom_engine(tmp_path, seconds=0)))
    checkpoint = project / "artifacts" / "adapters" / "exp-001" / "checkpoint-120"
    checkpoint.mkdir(parents=True)

    runner.run_train(root, project, "demo")

    report = json.loads(
        (project / "experiments" / "exp-001" / "error.json").read_text(encoding="utf-8")
    )
    assert report["latest_checkpoint"] == "artifacts/adapters/exp-001/checkpoint-120"


def test_cli_train_prints_diagnosis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """命令行直接说清为什么挂、怎么调，别让人自己去翻日志。"""
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(oom_engine(tmp_path, seconds=0)))

    assert main(["train", "demo", "--method", "lora"]) != 0

    output = capsys.readouterr().out
    assert "诊断：OOM" in output
    assert "cutoff_len" in output


def test_sweep_report_shows_failure_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sweep 的一组挂了，报告的「失败原因」要写明是什么错。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服", None)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(oom_engine(tmp_path, seconds=0)))
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", _oom_fake())

    summary = sweep.run(root, project, "modelA", "llamafactory_sft")

    assert summary["failed"] == 1
    body = sweep.render_report(summary)
    assert "CUDA out of memory" in body


def _oom_fake():
    """假引擎：往 train.log 里写 OOM 报错行并退 1。"""
    from types import SimpleNamespace

    def run(argv, **kwargs):
        recipe = Path(argv[-1])
        (recipe.parent / "train.log").write_text(f"{OOM_LINE}\n", encoding="utf-8")
        return SimpleNamespace(returncode=1)

    return run
