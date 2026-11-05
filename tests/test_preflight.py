"""起跑前预检：方法、引擎版本与 GPU；缺 GPU 报 NO_GPU，--allow-cpu 可冒烟（PRD US-RUN-004）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from ftflow.adapters import llamafactory
from ftflow.cli.main import main
from ftflow.core import runner
from ftflow.core.errors import FtwError
from ftflow.core.workspace import new_project


def make_project(workspace: Path) -> Path:
    return new_project(workspace, "demo", "客服售后", None)


def fake_engine(tmp_path: Path) -> Path:
    """假的 llamafactory-cli：shebang 是 /bin/sh，引擎解释器查不到，方法预检不拦。"""
    path = tmp_path / "llamafactory-cli"
    path.write_text('#!/bin/sh\necho "fake-train $@"\nexit 0\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def failed_codes(checks: list[runner.Check]) -> list[str]:
    return [check.code for check in checks if not check.ok]


def test_preflight_reports_no_gpu(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """没有卡要说 NO_GPU，并退 10（PRD §10.4）。"""
    make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    assert main(["train", "demo", "--preflight"]) == runner.PREFLIGHT_EXIT

    assert "NO_GPU" in capsys.readouterr().out


def test_allow_cpu_passes_preflight(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--allow-cpu 是显式选择：预检过，但只做 CPU 冒烟。"""
    make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    checks = runner.preflight(
        workspace / "projects" / "demo", runner.RunOptions(allow_cpu=True)
    )

    assert failed_codes(checks) == []
    gpu = next(check for check in checks if check.code == "NO_GPU")
    assert gpu.ok and "allow-cpu" in gpu.message


def test_training_without_gpu_is_blocked(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """起跑前就拦：没有 GPU 又没 --allow-cpu，训练根本不该开始。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: True)

    with pytest.raises(FtwError) as caught:
        runner.run_train(workspace, project, "demo")

    assert caught.value.code == runner.PREFLIGHT_EXIT
    assert "NO_GPU" in caught.value.message
    # 拦下来之前不该已经建了运行目录。
    assert not (project / "experiments" / "exp-001").exists()


def test_allow_cpu_lets_training_start(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """显式 --allow-cpu 时照常起跑（CPU 冒烟）。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: True)

    job = runner.run_train(
        workspace, project, "demo", options=runner.RunOptions(method="lora", allow_cpu=True)
    )

    assert job.status == "succeeded"


def test_engine_version_mismatch_is_refused(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """引擎版本与工程钉的不符就拒，并给安装命令（PRD US-RUN-004）。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: True)
    monkeypatch.setattr(llamafactory, "version", lambda: "0.0.1")

    checks = runner.preflight(project)

    assert failed_codes(checks) == ["ENGINE_MISMATCH"]
    mismatch = next(check for check in checks if check.code == "ENGINE_MISMATCH")
    assert "pip install llamafactory==0.9.5" in mismatch.hint


def test_matching_engine_version_passes(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """版本与工程钉的一致就放行。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: True)
    monkeypatch.setattr(llamafactory, "version", lambda: "0.9.5")

    checks = runner.preflight(project)

    assert failed_codes(checks) == []


def test_missing_engine_is_reported(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """训练环境里没装引擎要说清楚，别让它跑到一半才炸。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: True)
    monkeypatch.setattr(llamafactory, "engine_present", lambda: False)

    checks = runner.preflight(project)

    assert failed_codes(checks) == ["NO_ENGINE"]


def test_unknown_gpu_is_not_blocked(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """查不出加速器不等于没有：探测失败不该拦下训练。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: None)

    checks = runner.preflight(project)

    assert failed_codes(checks) == []
    gpu = next(check for check in checks if check.code == "NO_GPU")
    assert gpu.ok and "跳过" in gpu.message
