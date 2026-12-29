"""sweep：矩阵、续跑跳过、失败不阻塞、对比报告与执行纪律。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from ftflow.adapters import llamafactory
from ftflow.cli.main import main
from ftflow.core import jobs, locks, runner, sweep
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(autouse=True)
def fake_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ftflow.core.sweep.llamafactory.binary", lambda: "llamafactory-cli")


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服", None)


def python_engine(tmp_path: Path) -> Path:
    """带 python shebang 的假引擎：方法预检查得到解释器。"""
    path = tmp_path / "llamafactory-cli"
    path.write_text(f"#!{sys.executable}\nprint('fake-train')\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def fake_run(
    losses: list[float | None],
    codes: list[int] | None = None,
    hook: Any = None,
):
    calls: list[list[str]] = []
    codes = codes or [0] * len(losses)

    def run(argv, **kwargs):
        # 假引擎只接训练与版本查询；git 之类别的命令给个空结果，不进训练分支。
        if not str(argv[0]).endswith("llamafactory-cli"):
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if len(argv) > 1 and argv[1] == "version":
            return SimpleNamespace(returncode=0, stdout="fake 0.0.1", stderr="")
        index = len(calls)
        calls.append(list(argv))
        if hook is not None:
            hook(argv)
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
    with pytest.raises(FtwError) as caught:
        sweep.plan(project, ["a"], ["nope"])
    assert "配方不存在" in caught.value.message


def test_plan_dirs_live_under_sweep_namespace(tmp_path: Path) -> None:
    """sweep 的目录不能和正常训练的 experiments/exp-<NNN>/ 撞号。"""
    project = make(tmp_path)
    combos = sweep.plan(project, ["a"], ["llamafactory_sft"])
    exp_dir = combos[0].exp_dir
    assert exp_dir.parent.parent.name == "sweeps"
    assert exp_dir.parent.parent.parent == project / "experiments"
    assert exp_dir.name == "exp-001"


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


def test_different_model_set_reruns_instead_of_skipping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """换了模型集必须重跑：不能把上一个模型的结果当这次的（PRD US-SWEEP-001）。"""
    project = make(tmp_path)
    runner, calls = fake_run([2.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", runner)
    sweep.run(tmp_path, project, "modelA", "llamafactory_sft")
    assert len(calls) == 1

    runner2, calls2 = fake_run([1.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", runner2)
    summary = sweep.run(tmp_path, project, "modelB", "llamafactory_sft")
    assert len(calls2) == 1
    assert summary["combos"][0]["model"] == "modelB"
    assert summary["combos"][0]["train_loss"] == 1.0

    body = sweep.render_report(summary)
    assert "modelB" in body
    assert "modelA" not in body


def test_sweep_result_is_not_shared_with_training_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sweep 的实验目录与训练目录互不覆盖。"""
    project = make(tmp_path)
    runner, _ = fake_run([2.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", runner)
    summary = sweep.run(tmp_path, project, "modelA", "llamafactory_sft")
    combo_dir = project / "experiments" / "sweeps" / summary["key"] / "exp-001"
    assert (combo_dir / "result.json").is_file()
    assert not (project / "experiments" / "exp-001" / "result.json").exists()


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


def test_sweep_holds_project_and_gpu_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sweep 跑的时候工程锁与 GPU 锁都在手里：别的训练进不来（AGENTS R6）。"""
    project = make(tmp_path)
    seen: list[str] = []

    def hook(argv: list[str]) -> None:
        resources = runner.lock_resources(runner.KIND_TRAIN, "demo", "all")
        try:
            with locks.acquire(tmp_path, resources):
                seen.append("acquired")
        except FtwError as exc:
            seen.append(f"blocked:{exc.code}")

    fake, _ = fake_run([1.0], hook=hook)
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)
    summary = sweep.run(tmp_path, project, "modelA", "llamafactory_sft")

    assert seen == ["blocked:17"]
    assert summary["succeeded"] == 1


def test_sweep_rejects_running_job_of_same_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同工程已有任务在跑就拒绝（PRD 退出码 17）。"""
    project = make(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(tmp_path, job_id, "demo", runner.KIND_TRAIN, "llamafactory-cli train x",
                    "state/logs/x.log")
    jobs.mark_running(tmp_path, job_id)
    fake, calls = fake_run([1.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    with pytest.raises(FtwError) as caught:
        sweep.run(tmp_path, project, "modelA", "llamafactory_sft")

    assert caught.value.code == 17
    assert calls == []


def test_sweep_resolves_model_to_local_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """组合的模型 id 先解析成本地快照：解析到就用快照，解析不到才保留 id。"""
    project = make(tmp_path)
    cache = tmp_path / "ms"
    snapshot = cache / "models" / MODEL_ID.replace("/", "--") / "snapshots" / "master"
    snapshot.mkdir(parents=True)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))
    fake, _ = fake_run([1.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    summary = sweep.run(tmp_path, project, MODEL_ID, "llamafactory_sft")

    recipe = yaml.safe_load(
        (
            project / "experiments" / "sweeps" / summary["key"] / "exp-001" / "recipe.yaml"
        ).read_text(encoding="utf-8")
    )
    assert recipe["model_name_or_path"] == str(snapshot)


def test_sweep_keeps_model_id_when_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """本机没有这份权重就保留 id，交给引擎自己下载。"""
    project = make(tmp_path)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "empty"))
    fake, _ = fake_run([1.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    summary = sweep.run(tmp_path, project, MODEL_ID, "llamafactory_sft")

    recipe = yaml.safe_load(
        (
            project / "experiments" / "sweeps" / summary["key"] / "exp-001" / "recipe.yaml"
        ).read_text(encoding="utf-8")
    )
    assert recipe["model_name_or_path"] == MODEL_ID


def test_sweep_writes_command_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """每个组合落命令凭证：事后能逐字复现（AGENTS §2.5 #3）。"""
    project = make(tmp_path)
    weights = tmp_path / "weights"
    weights.mkdir()
    fake, _ = fake_run([1.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    summary = sweep.run(tmp_path, project, str(weights), "llamafactory_sft")

    combo_dir = project / "experiments" / "sweeps" / summary["key"] / "exp-001"
    credentials = json.loads((combo_dir / "cmd.json").read_text(encoding="utf-8"))
    assert credentials["argv"][-1].endswith("recipe.yaml")
    assert credentials["model"]["id"] == str(weights)
    assert credentials["model"]["source"] == "local"
    assert credentials["model"]["local"] is True
    assert credentials["method"] == "qlora"


def test_sweep_preflight_failure_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """方法在这个环境跑不起来就记下原因，别白等 GPU 时间。"""
    project = make(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: False)
    fake, calls = fake_run([1.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    summary = sweep.run(tmp_path, project, "modelA", "llamafactory_sft")

    assert calls == []
    assert summary["succeeded"] == 0
    assert summary["preflight_failed"] == 1
    assert llamafactory.QLORA_PACKAGE in summary["combos"][0]["reason"]


def test_cli_sweep_exits_10_when_preflight_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """全组没过预检是环境问题：退 10，不是运行失败（PRD §10.4）。"""
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: False)
    fake, calls = fake_run([1.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    assert main(["sweep", "demo", "--models", "a", "--recipes", "llamafactory_sft"]) == 10
    assert calls == []
    report = tmp_path / "projects" / "demo" / "experiments" / "sweeps"
    body = next(report.glob("*/report.md")).read_text(encoding="utf-8")
    assert "失败原因" in body
    assert llamafactory.QLORA_PACKAGE in body


def test_sweep_registers_a_job_per_combo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """每个组合在任务库里有账：status 看得到，跑挂的也留记录。"""
    project = make(tmp_path)
    fake, _ = fake_run([1.5, 0.5], codes=[0, 1])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    summary = sweep.run(tmp_path, project, "modelA,modelB", "llamafactory_sft")

    by_exp = {record["exp_id"]: record for record in summary["combos"]}
    ok = jobs.get_job(tmp_path, by_exp["exp-001"]["job_id"])
    bad = jobs.get_job(tmp_path, by_exp["exp-002"]["job_id"])
    assert ok.status == "succeeded"
    assert bad.status == "failed"
    assert ok.kind == runner.KIND_SWEEP
    assert ok.log_path.endswith("train.log")


def test_sweep_job_log_is_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ftflow logs 能读到组合的日志。"""
    monkeypatch.chdir(tmp_path)
    project = make(tmp_path)
    fake, _ = fake_run([1.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    summary = sweep.run(tmp_path, project, "modelA", "llamafactory_sft")

    assert main(["logs", summary["combos"][0]["job_id"]]) == 0


def test_sweep_writes_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """每个组合落 summary.json（AGENTS §6.7 #5 的五件套之一）。"""
    project = make(tmp_path)
    fake, _ = fake_run([1.0])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    summary = sweep.run(tmp_path, project, "modelA", "llamafactory_sft")

    combo_dir = project / "experiments" / "sweeps" / summary["key"] / "exp-001"
    payload = json.loads((combo_dir / "summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "succeeded"
    assert payload["exit_code"] == 0
    assert payload["job_id"] == summary["combos"][0]["job_id"]


def test_retry_on_sweep_job_points_back_to_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sweep 的组合不单独重试：提示重跑 sweep 命令（已成功的会跳过）。"""
    project = make(tmp_path)
    fake, _ = fake_run([1.0], codes=[1])
    monkeypatch.setattr("ftflow.core.sweep.subprocess.run", fake)

    summary = sweep.run(tmp_path, project, "modelA", "llamafactory_sft")

    with pytest.raises(FtwError) as caught:
        runner.resume_job(tmp_path, project, summary["combos"][0]["job_id"])
    assert caught.value.code == 7
    assert "sweep" in (caught.value.hint or "")


def test_sweep_rejects_traversal_and_symlinked_recipes(tmp_path: Path) -> None:
    """plan() 与 _source_recipe() 拒绝穿越配方名、软链配方与软链 recipes 目录。"""
    from ftflow.core.errors import EXIT_CONFIG

    project = make(tmp_path)
    for bad_name in ("", ".", "..", "../secret", "sub/r", "sub\\r", "a..b", "bad\x00name"):
        with pytest.raises(FtwError) as exc_plan:
            sweep.plan(project, ["m"], [bad_name])
        assert exc_plan.value.code == EXIT_CONFIG
        with pytest.raises(FtwError) as exc_src:
            sweep._source_recipe(project, bad_name)
        assert exc_src.value.code == EXIT_CONFIG

    outside = tmp_path / "outside.yaml"
    outside.write_text("model_name_or_path: evil\n", encoding="utf-8")
    link = project / "recipes" / "evil.yaml"
    link.symlink_to(outside)
    with pytest.raises(FtwError) as exc_link:
        sweep.plan(project, ["m"], ["evil"])
    assert exc_link.value.code == EXIT_CONFIG
    with pytest.raises(FtwError) as exc_src_link:
        sweep._source_recipe(project, "evil")
    assert exc_src_link.value.code == EXIT_CONFIG
