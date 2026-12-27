"""显存采样：nvidia-smi 口径、峰值落盘，以及 status 与 sweep 报告里的呈现。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ftflow.cli.main import _status_lines
from ftflow.core import jobs as job_store
from ftflow.core import runner, sweep, vram
from ftflow.core.workspace import init_workspace, new_project


def use_smi(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, values: list[str]) -> Path:
    """把假 nvidia-smi 放进 PATH，并让采样间隔短一点。"""
    path = tmp_path / "nvidia-smi"
    body = "".join(f"echo {value}\n" for value in values)
    path.write_text(f"#!/bin/sh\n{body}", encoding="utf-8")
    path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', '')}")
    monkeypatch.setattr(vram, "SAMPLE_INTERVAL_S", 0.05)
    return path


def slow_engine(tmp_path: Path, seconds: float = 0.3) -> Path:
    """慢一点的假引擎：给采样线程留出窗口。"""
    path = tmp_path / "llamafactory-cli"
    path.write_text(f'#!/bin/sh\nsleep {seconds}\necho "fake-train $@"\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def fake_engine():
    """假引擎：造出 adapter 产物，让 sweep 认为这一组跑成了。"""

    def run(argv, **kwargs):
        # 假引擎只接训练与版本查询；git 之类别的命令给个空结果。
        if argv[0] == "git":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if len(argv) > 1 and argv[1] == "version":
            return SimpleNamespace(returncode=0, stdout="fake 0.0.1", stderr="")
        recipe = Path(argv[-1])
        output = recipe.parent / "adapter"
        output.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"train_loss": 1.0})
        (output / "train_results.json").write_text(payload, encoding="utf-8")
        return SimpleNamespace(returncode=0)

    return run


def test_used_mib_takes_max_of_gpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多卡时取最大的那张：同卡独占下它近似这次训练的占用。"""
    use_smi(monkeypatch, tmp_path, ["1000", "2000"])
    assert vram.used_mib() == 2000


def test_used_mib_is_none_without_nvidia_smi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """没有 NVIDIA 卡就返回 None：查不到不等于没用显存。"""
    monkeypatch.setenv("PATH", str(tmp_path))
    assert vram.used_mib() is None


def test_sampler_writes_peak_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """采样器把峰值写进 run 目录的 vram.json。"""
    use_smi(monkeypatch, tmp_path, ["4096"])
    run_dir = tmp_path / "exp-001"
    with vram.sampler(run_dir):
        time.sleep(0.2)
    payload = json.loads((run_dir / "vram.json").read_text(encoding="utf-8"))
    assert payload["peak_mib"] == 4096
    assert vram.read_peak(run_dir / "vram.json") == 4096


def test_sampler_without_gpu_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """没有卡就不落文件：别让缺采样看起来像峰值 0。"""
    monkeypatch.setenv("PATH", str(tmp_path))
    run_dir = tmp_path / "exp-001"
    with vram.sampler(run_dir):
        pass
    assert not (run_dir / "vram.json").exists()
    assert vram.read_peak(run_dir / "vram.json") is None


def test_status_metrics_include_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """跑完的训练在 status 的 metrics 里带显存峰值（PRD US-RUN-002）。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服", None)
    use_smi(monkeypatch, tmp_path, ["4096"])
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(slow_engine(tmp_path)))

    job = runner.run_train(root, project, "demo")

    metrics = runner.job_metrics(root, runner.MetricSource.of(job))
    assert metrics["vram_mib"] == 4096


def test_sweep_report_has_vram_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sweep 报告有显存列；本机没卡就标 n/a，不猜（PRD US-SWEEP-002）。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服", None)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(slow_engine(tmp_path, seconds=0)))
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake_engine())

    summary = sweep.run(root, project, "modelA", "llamafactory_sft")

    body = sweep.render_report(summary)
    assert "显存(MiB)" in body
    assert "n/a" in body


def test_status_table_has_vram_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """status 表有 VRAM 列；没有采样记录时留空，不显示 0。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    new_project(root, "demo", "客服", None)
    monkeypatch.chdir(root)

    rows = job_store.list_jobs(root, limit=5)
    body = "\n".join(_status_lines(rows, 0, {}))

    assert "VRAM(MiB)" in body


def test_read_peak_rejects_bool(tmp_path: Path) -> None:
    """JSON true/false 不得被当成 1/0 MiB 峰值。"""
    vram_file = tmp_path / "vram.json"
    for raw in ('{"peak_mib": true}', '{"peak_mib": false}'):
        vram_file.write_text(raw, encoding="utf-8")
        assert vram.read_peak(vram_file) is None

