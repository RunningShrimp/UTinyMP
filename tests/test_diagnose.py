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


# --- error.json 只增字段：input_summary / log_tail（Fix-5-4） -------------------


def _error_dirs(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "projects" / "demo"
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True)
    return project, run_dir


def test_error_json_adds_input_summary_and_bounded_log_tail(tmp_path: Path) -> None:
    """失败诊断新增输入摘要与日志尾部；旧字段一个不少、尾部不超约 4000 字符。"""
    project, run_dir = _error_dirs(tmp_path)
    (run_dir / "cmd.json").write_text(
        json.dumps(
            {
                "kind": "train.llamafactory",
                "argv": ["python", "train/train.py", "--recipe", "exp.yaml"],
                "command": "llamafactory-cli train exp.yaml",
                "engine": {"version": "0.9.5"},
                "git": {"commit": "abc123"},
                "hyperparameters": {"batch_size": 4},
                "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct"},
                "recipe": {"per_device_train_batch_size": 4},
                "dataset": {"version": "v001"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tail = "x" * (runner.ERROR_LOG_TAIL_CHARS + 500)
    output = "ValueError: bad input\n" + tail

    report = runner.write_error_report(project, run_dir, output, exit_code=1)
    on_disk = json.loads((run_dir / "error.json").read_text(encoding="utf-8"))
    assert on_disk == report

    # 旧报告字段仍可读（只增不改）。
    for field in (
        "code", "message", "exit_code", "peak_vram_mib", "suggestions",
        "latest_checkpoint", "created_at",
    ):
        assert field in on_disk
    assert on_disk["code"] == "ENGINE_ERROR"
    assert on_disk["exit_code"] == 1
    assert isinstance(on_disk["suggestions"], list)
    assert on_disk["created_at"]

    # 新增：输入摘要引用 cmd.json，配方哈希是确定性摘要。
    summary = on_disk["input_summary"]
    assert summary["available"] is True
    assert summary["kind"] == "train.llamafactory"
    assert summary["argv"][-1] == "exp.yaml"
    assert summary["dataset_version"] == "v001"
    assert summary["recipe_sha256"] and len(summary["recipe_sha256"]) == 64

    # 新增：日志尾部截断，正文只留最后 4000 字符并带截断说明。
    log_tail = on_disk["log_tail"]
    assert "已截断" in log_tail
    assert len(log_tail) <= runner.ERROR_LOG_TAIL_CHARS + 60
    assert log_tail.endswith(tail[-runner.ERROR_LOG_TAIL_CHARS :])


def test_error_json_input_summary_unavailable_without_cmd_json(tmp_path: Path) -> None:
    """cmd.json 不在时 available=False，短日志不误报截断；旧字段照旧可读。"""
    project, run_dir = _error_dirs(tmp_path)

    report = runner.write_error_report(project, run_dir, "ValueError: bad input\n", 1)
    on_disk = json.loads((run_dir / "error.json").read_text(encoding="utf-8"))

    assert on_disk["input_summary"]["available"] is False
    assert on_disk["input_summary"]["recipe_sha256"] is None
    assert on_disk["input_summary"]["dataset_version"] is None
    assert on_disk["input_summary"]["argv"] == []
    assert "ValueError: bad input" in on_disk["log_tail"]
    assert "已截断" not in on_disk["log_tail"]
    for field in (
        "code", "message", "exit_code", "peak_vram_mib", "suggestions",
        "latest_checkpoint", "created_at",
    ):
        assert field in on_disk
    assert on_disk == report


def test_write_error_report_works_outside_workspace(tmp_path: Path) -> None:
    """非工作区目录仍正常写 error.json 并对 Bearer/sk-/hf_ 做正则脱敏。"""
    project, run_dir = _error_dirs(tmp_path)
    output = (
        "ValueError: Authorization: Bearer sk-abc1234567890 "
        "and hf_ZyxWvU9876543210 failed\n"
    )
    report = runner.write_error_report(project, run_dir, output, exit_code=1)
    rendered = json.dumps(report, ensure_ascii=False)
    assert "sk-abc1234567890" not in rendered
    assert "hf_ZyxWvU9876543210" not in rendered
    assert (run_dir / "error.json").is_file()

