"""sweep：矩阵、续跑跳过、失败不阻塞、对比报告。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ftflow.cli.main import main
from ftflow.core import sweep
from ftflow.core.workspace import init_workspace, new_project


@pytest.fixture(autouse=True)
def fake_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ftflow.core.sweep.llamafactory.binary", lambda: "llamafactory-cli")


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服", None)


def fake_run(losses: list[float | None], codes: list[int] | None = None):
    calls: list[list[str]] = []
    codes = codes or [0] * len(losses)

    def run(argv, **kwargs):
        index = len(calls)
        calls.append(list(argv))
        recipe = Path(argv[-1])
        output = recipe.parent / "adapter"
        output.mkdir(parents=True, exist_ok=True)
        loss = losses[index]
        payload = {"train_loss": loss} if loss is not None else {}
        (output / "train_results.json").write_text(json.dumps(payload), encoding="utf-8")
        return SimpleNamespace(returncode=codes[index])

    return run, calls


def test_plan_cartesian(tmp_path: Path) -> None:
    project = make(tmp_path)
    combos = sweep.plan(project, ["a", "b"], ["llamafactory_sft"])
    assert [combo.exp_id for combo in combos] == ["exp-001", "exp-002"]
    assert combos[1].model == "b"


def test_plan_rejects_unknown_recipe(tmp_path: Path) -> None:
    project = make(tmp_path)
    with pytest.raises(Exception) as caught:
        sweep.plan(project, ["a"], ["nope"])
    assert "配方不存在" in str(caught.value)


def test_run_then_skip_succeeded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    runner, calls = fake_run([2.0, 1.5])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", runner)
    summary = sweep.run(tmp_path, project, "a,b", "llamafactory_sft")
    assert summary["succeeded"] == 2
    assert len(calls) == 2

    runner2, calls2 = fake_run([9.9])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", runner2)
    again = sweep.run(tmp_path, project, "a,b", "llamafactory_sft")
    assert again["succeeded"] == 2
    assert calls2 == []


def test_fail_fast_stops_after_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    runner, calls = fake_run([None, None], codes=[1, 0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", runner)
    summary = sweep.run(tmp_path, project, "a,b", "llamafactory_sft", fail_fast=True)
    assert len(calls) == 1
    assert summary["failed"] == 1


def test_report_marks_best_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    runner, _ = fake_run([2.0, 1.5])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", runner)
    summary = sweep.run(tmp_path, project, "a,b", "llamafactory_sft")
    body = sweep.render_report(summary)
    assert "| exp-002 |" in body
    assert "train_loss 最低" in body
    assert body.count("| 是 |") >= 1


def test_cli_sweep_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    runner, _ = fake_run([2.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", runner)
    assert main(["sweep", "demo", "--models", "a", "--recipes", "llamafactory_sft"]) == 0
    report = tmp_path / "projects" / "demo" / "experiments" / "sweeps"
    found = list(report.glob("*/report.md"))
    assert found and "sweep 对比" in found[0].read_text(encoding="utf-8")
