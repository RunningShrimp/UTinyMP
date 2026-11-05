"""执行面：资源锁与并发拒绝、运行目录、命令凭证、超时口径与续训兼容性。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ftflow.core import jobs, locks, runner
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project


def make_project(root: Path, name: str = "demo") -> Path:
    init_workspace(root, "ws")
    return new_project(root, name, "客服售后", None)


def write_rows(project: Path, count: int = 20) -> None:
    """写可用的原始数据；数据构建要有输入才能跑通。"""
    target = project / "datasets" / "source" / "raw.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"question": f"订单 {1000 + index} 什么时候到？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(count)
    ]
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def fake_engine(tmp_path: Path, exit_code: int = 0) -> Path:
    """假的 llamafactory-cli：打印参数后按约定退出。"""
    path = tmp_path / "llamafactory-cli"
    path.write_text(f'#!/bin/sh\necho "fake-train $@"\nexit {exit_code}\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def test_same_project_second_run_is_rejected(tmp_path: Path) -> None:
    """同工程已有 run 在跑时拒绝，退出码 17（PRD §12）。"""
    root = tmp_path / "ws"
    project = make_project(root)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "data.build", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)

    with pytest.raises(FtwError) as caught:
        runner.run_build(root, project, "demo")
    assert caught.value.code == 17
    assert "同工程已有 run 在跑" in caught.value.message


def test_gpu_lock_is_exclusive(tmp_path: Path) -> None:
    """GPU 类任务同一时刻只允许一个；数据构建是 CPU 任务，不占 GPU 锁。"""
    root = tmp_path / "ws"
    make_project(root)
    assert runner.lock_resources(runner.KIND_TRAIN, "demo", "all") == ("project-demo", "gpu-all")
    assert runner.lock_resources(runner.KIND_BUILD, "demo", "all") == ("project-demo",)

    with locks.acquire(root, ("gpu-all",)):
        with pytest.raises(FtwError) as caught:
            with locks.acquire(root, ("gpu-all",)):
                pass
        assert caught.value.code == 17
        assert "gpu-all" in caught.value.message


def test_lock_is_released_after_run(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    project = make_project(root)
    write_rows(project)
    first = runner.run_build(root, project, "demo")
    assert first.status == "succeeded"
    second = runner.run_build(root, project, "demo")
    assert second.status == "succeeded"


def test_run_dir_numbers_are_monotonic(tmp_path: Path) -> None:
    """每次运行一个 experiments/exp-<NNN>/，编号不复用（AGENTS §6.7 #1）。"""
    root = tmp_path / "ws"
    project = make_project(root)
    write_rows(project)
    runner.run_build(root, project, "demo")
    runner.run_build(root, project, "demo")
    dirs = sorted(path.name for path in (project / "experiments").iterdir())
    assert dirs == ["exp-001", "exp-002"]


def test_run_dir_holds_command_credentials(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    project = make_project(root)
    write_rows(project)
    job = runner.run_build(root, project, "demo")
    run_dir = project / "experiments" / "exp-001"
    credentials = json.loads((run_dir / "cmd.json").read_text(encoding="utf-8"))
    assert credentials["job_id"] == job.id
    assert credentials["argv"]
    assert credentials["git"]["head"]
    assert credentials["kind"] == runner.KIND_BUILD
    assert credentials["dataset"]["sources"]["raw"]["path"] == "datasets/source/raw.jsonl"

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["exit_code"] == 0
    assert summary["status"] == "succeeded"
    assert summary["log_path"] == job.log_path
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["job_id"] == job.id


def test_training_uses_run_scoped_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """训练配方按运行目录改写 output_dir，第二次训练不会覆盖第一次的 adapter。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    job = runner.run_train(root, project, "demo")
    assert job.status == "succeeded"

    recipe = yaml.safe_load(
        (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    )
    assert recipe["output_dir"] == "artifacts/adapters/exp-001"
    original = yaml.safe_load(
        (project / "recipes" / "llamafactory_sft.yaml").read_text(encoding="utf-8")
    )
    assert original["output_dir"] == "artifacts/adapters"

    credentials = json.loads(
        (project / "experiments" / "exp-001" / "cmd.json").read_text(encoding="utf-8")
    )
    assert credentials["engine"]["name"] == "llamafactory"
    assert credentials["hyperparameters"]
    assert credentials["recipe"]["output_dir"] == "artifacts/adapters/exp-001"


def test_timeout_is_per_kind() -> None:
    """训练没有墙钟上限；便宜的任务有上限，免得卡死一直占锁。"""
    assert runner.timeout_for_kind(runner.KIND_TRAIN) is None
    assert runner.timeout_for_kind(runner.KIND_SERVE) is None
    assert runner.timeout_for_kind(runner.KIND_BUILD) == 3600
    assert runner.timeout_for_kind(runner.KIND_EVAL) == 7200


def test_resume_refuses_incompatible_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """断点与配置不兼容时拒绝续训，退出码 7（PRD §12、AGENTS R8）。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    assert failed.status == "failed"

    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    recipe["learning_rate"] = 0.005
    recipe_path.write_text(yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8")

    with pytest.raises(FtwError) as caught:
        runner.resume_job(root, project, failed.id)
    assert caught.value.code == 7
    assert "learning_rate" in caught.value.message


def snapshot_dir(cache: Path) -> Path:
    """在缓存里造一份模型快照。"""
    path = cache / "models" / "Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "master"
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path


def test_resume_accepts_model_resolved_to_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """模型解析成本地快照后不该判「配置不兼容」：id 没变，只是路径换了。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "ms"))
    snapshot_dir(tmp_path / "ms")
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    assert failed.status == "failed"

    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=0)))
    again = runner.resume_job(root, project, failed.id)

    assert again.status == "succeeded"


def test_resume_refuses_changed_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """真换了模型 id 仍要拒：换了权重还从旧断点续，结果不可复现。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "ms"))
    snapshot_dir(tmp_path / "ms")
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    assert failed.status == "failed"

    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    recipe["model_name_or_path"] = "other/Model-1B"
    recipe_path.write_text(yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8")

    with pytest.raises(FtwError) as caught:
        runner.resume_job(root, project, failed.id)
    assert caught.value.code == 7
    assert "model_name_or_path" in caught.value.message


def test_resume_starts_from_latest_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超参没变就从最近的 checkpoint 续，并记进审计（AGENTS R8）。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    assert failed.status == "failed"

    checkpoint = project / "artifacts" / "adapters" / "exp-001" / "checkpoint-120"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_text("x", encoding="utf-8")

    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=0)))
    again = runner.resume_job(root, project, failed.id)
    assert again.status == "succeeded"

    recipe = yaml.safe_load(
        (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    )
    assert recipe["resume_from_checkpoint"] == "artifacts/adapters/exp-001/checkpoint-120"
    events = jobs.list_events(root, failed.id)
    retry_event = [event for event in events if event["to_status"] == "queued"][-1]
    assert retry_event["actor"] == "human"
    assert retry_event["detail"]["resumed_from"] == "artifacts/adapters/exp-001/checkpoint-120"


def test_retry_uses_recorded_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """重试沿用任务记录里的结构化 argv，不再从展示字符串里抠命令。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    recorded = jobs.get_job(root, failed.id).argv
    assert recorded and recorded[-1].endswith("experiments/exp-001/recipe.yaml")

    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=0)))
    again = runner.resume_job(root, project, failed.id)
    assert again.status == "succeeded"
    assert jobs.get_job(root, failed.id).argv == recorded


def test_lock_follows_child_process(tmp_path: Path) -> None:
    """锁跟着子进程走：子进程活着就还占着，退出后内核自动释放。"""
    import subprocess
    import sys
    import time

    root = tmp_path / "ws"
    with locks.acquire(root, ("gpu-all",)) as held:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(2)"], pass_fds=held.fds()
        )
    with pytest.raises(FtwError):
        with locks.acquire(root, ("gpu-all",)):
            pass
    child.wait(timeout=10)

    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            with locks.acquire(root, ("gpu-all",)):
                break
        except FtwError:
            time.sleep(0.05)
    else:
        raise AssertionError("子进程退出后锁没有被释放")
