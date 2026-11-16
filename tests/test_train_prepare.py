"""训练前的准备：模型 id 解析到本地快照、方法预检、--method 覆盖与命令凭证。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
import yaml

from ftflow.adapters import llamafactory
from ftflow.cli.main import main
from ftflow.core import jobs, models, runner
from ftflow.core.errors import FtwError
from ftflow.core.workspace import new_project
from ftflow.supervisor.service import start_detached

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def make_project(workspace: Path) -> Path:
    return new_project(workspace, "demo", "客服售后", None)


def fake_python_engine(tmp_path: Path) -> Path:
    """假的 llamafactory-cli：shebang 指向 python，预检才查得到它所在的解释器。"""
    path = tmp_path / "llamafactory-cli"
    path.write_text(
        f"#!{sys.executable}\nimport sys\nprint('fake-train', *sys.argv[1:])\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def snapshot_dir(cache: Path, source: str = "modelscope") -> Path:
    """在缓存里造一份模型快照。"""
    if source == "modelscope":
        path = cache / "models" / MODEL_ID.replace("/", "--") / "snapshots" / "master"
    else:
        path = cache / "hub" / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots" / "abc123"
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path


def test_resolve_snapshot_finds_modelscope_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "ms"
    expected = snapshot_dir(cache)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))

    assert models.resolve_snapshot(MODEL_ID, "modelscope") == expected


def test_resolve_snapshot_finds_hf_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "hf"
    expected = snapshot_dir(cache, source="hf")
    monkeypatch.setenv("HF_HOME", str(cache))

    assert models.resolve_snapshot(MODEL_ID, "hf") == expected


def test_resolve_snapshot_keeps_local_path(tmp_path: Path) -> None:
    local = tmp_path / "my-model"
    local.mkdir()

    assert models.resolve_snapshot(str(local), "local") == local


def test_resolve_snapshot_returns_none_when_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """本地没有这份模型就交回 None，让引擎自己去下载。"""
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "empty"))

    assert models.resolve_snapshot(MODEL_ID, "modelscope") is None


def test_run_recipe_points_at_local_snapshot(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """训练用的配方副本写的是解析出来的快照路径，工程配方不动。"""
    project = make_project(workspace)
    cache = tmp_path / "ms"
    expected = snapshot_dir(cache)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: True)

    runner.run_train(workspace, project, "demo")

    recipe = yaml.safe_load(
        (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    )
    assert recipe["model_name_or_path"] == str(expected)
    # Spec 是唯一事实源：工程配方里仍是模型 id。
    engineering = yaml.safe_load(
        (project / "recipes" / "llamafactory_sft.yaml").read_text(encoding="utf-8")
    )
    assert engineering["model_name_or_path"] == MODEL_ID


def test_cmd_json_records_the_model(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """命令凭证里记着这次真用的权重路径（AGENTS §2.5 #3）。"""
    project = make_project(workspace)
    cache = tmp_path / "ms"
    expected = snapshot_dir(cache)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: True)

    runner.run_train(workspace, project, "demo")

    credentials = json.loads(
        (project / "experiments" / "exp-001" / "cmd.json").read_text(encoding="utf-8")
    )
    assert credentials["model"]["id"] == MODEL_ID
    assert credentials["model"]["source"] == "modelscope"
    assert credentials["model"]["path"] == str(expected)
    assert credentials["model"]["local"] is True


def test_cmd_json_marks_unresolved_model(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """本地没缓存时如实记 local=false，别假装已经解析好了。"""
    project = make_project(workspace)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "empty"))
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: True)

    runner.run_train(workspace, project, "demo")

    credentials = json.loads(
        (project / "experiments" / "exp-001" / "cmd.json").read_text(encoding="utf-8")
    )
    assert credentials["model"]["id"] == MODEL_ID
    assert credentials["model"]["path"] == MODEL_ID
    assert credentials["model"]["local"] is False


def wait_finished(root: Path, job_id: str, timeout: float = 15.0) -> None:
    """等后台任务收尾（detached 的 worker 自己结束 Job）。"""
    deadline = time.time() + timeout
    job = jobs.get_job(root, job_id)
    while job.status == "running" and time.time() < deadline:
        time.sleep(0.1)
        job = jobs.get_job(root, job_id)
    assert job.status != "running", "后台任务没在超时内结束"


def test_detached_method_override(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--detach 也要带上方法覆盖：后台训练用的是同一套配方副本规则。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: False)

    kind, command, _ = runner.describe_train(project)
    job = start_detached(
        workspace, "demo", kind, command, options=runner.RunOptions(method="lora")
    )
    wait_finished(workspace, job.id)

    recipe = yaml.safe_load(
        (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    )
    assert recipe["finetuning_type"] == "lora"
    assert "quantization_bit" not in recipe


def test_qlora_without_bitsandbytes_is_blocked(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """qlora 缺 bitsandbytes 就在起跑前说清楚，别等引擎报错。

    用确定性打桩把「缺包」造出来：不看当前解释器装没装 bitsandbytes，
    否则装了包的环境里这条路径会被 skip，等于没测（review QA P1-1）。
    """
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: False)

    with pytest.raises(FtwError) as caught:
        runner.run_train(workspace, project, "demo")

    assert caught.value.code == runner.PREFLIGHT_EXIT
    assert llamafactory.QLORA_PACKAGE in caught.value.message
    assert "--method lora" in (caught.value.hint or "")
    # 拦下来之前不该已经建了运行目录。
    assert not (project / "experiments" / "exp-001").exists()


def test_method_override_rewrites_run_recipe(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--method 只改这次运行的配方副本，Spec 与工程配方不动。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: False)

    assert main(["train", "demo", "--method", "lora"]) == 0

    recipe = yaml.safe_load(
        (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    )
    assert recipe["finetuning_type"] == "lora"
    assert "quantization_bit" not in recipe
    # 工程配方仍是 Spec 生成的 qlora 版本。
    engineering = yaml.safe_load(
        (project / "recipes" / "llamafactory_sft.yaml").read_text(encoding="utf-8")
    )
    assert engineering["quantization_bit"] == 4


def _strip_quantization(project: Path) -> None:
    """把工程配方改成 lora（删掉 quantization_bit）；Spec 保持 qlora 不动。"""
    path = project / "recipes" / "llamafactory_sft.yaml"
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    recipe.pop("quantization_bit", None)
    path.write_text(yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8")


def test_hand_edited_recipe_is_not_blocked(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """预检看的是实际配方：Spec 还写 qlora、配方已改成 lora 时不该被拦下。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: False)
    _strip_quantization(project)

    job = runner.run_train(workspace, project, "demo")

    assert job.status == "succeeded"
    recipe = yaml.safe_load(
        (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    )
    assert "quantization_bit" not in recipe


def test_method_override_wins_over_recipe(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--method 覆盖优先：手改成 lora 的配方上点名 qlora，照样拦。"""
    project = make_project(workspace)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_python_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "_has_module", lambda interpreter, module: False)
    _strip_quantization(project)

    assert main(["train", "demo", "--method", "qlora"]) == runner.PREFLIGHT_EXIT


def test_engine_version_reads_the_version_not_the_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """引擎版本要从欢迎横幅里认版本号：第一行是分隔线，不是版本。"""
    engine = tmp_path / "llamafactory-cli"
    engine.write_text(
        "#!/bin/sh\n"
        "echo '----------------------------------------------------------'\n"
        "echo '| Welcome to LLaMA Factory, version 0.9.5                |'\n",
        encoding="utf-8",
    )
    engine.chmod(0o755)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))

    assert llamafactory.version() == "0.9.5"
