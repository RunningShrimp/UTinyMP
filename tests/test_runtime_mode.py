"""runtime.mode：容器模式走 podman，host 模式直接调引擎 CLI（AGENTS R11）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.adapters import container, llamafactory
from ftflow.core import jobs, models, runner
from ftflow.core.spec import load_project
from ftflow.core.workspace import init_workspace, new_project
from ftflow.supervisor import service, worker


def make_project(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    return new_project(root, "demo", "客服售后", None)


def set_runtime(project: Path, runtime: dict[str, object]) -> None:
    path = project / "project.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec["runtime"] = runtime
    path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")


def test_default_project_runs_on_host(tmp_path: Path) -> None:
    """模板工程没写 runtime 段 → 走 host 冒烟路径（本机只有 CPU/MPS）。"""
    project = make_project(tmp_path)
    settings = runner.runtime_settings(project)
    assert settings.mode == "host"
    assert settings.image == container.IMAGE


def test_container_mode_builds_podman_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """显式写 runtime.mode: container 时，训练命令进容器，镜像引用带 digest。"""
    project = make_project(tmp_path)
    set_runtime(
        project,
        {"mode": "container", "image": "ftflow-train:9", "image_digest": "sha256:abc123"},
    )
    monkeypatch.setattr(container, "podman", lambda: "/usr/bin/podman")

    settings = runner.runtime_settings(project)
    assert settings.mode == "container"
    assert settings.image_ref() == "ftflow-train:9@sha256:abc123"

    kind, command, argv = runner.describe_train(project)
    ws_cache = project.parent.parent / "cache"
    assert kind == runner.KIND_TRAIN_CONTAINER
    assert argv[0] == "/usr/bin/podman"
    assert "run" in argv
    assert "ftflow-train:9@sha256:abc123" in argv
    assert f"{project}:/work" in argv
    assert f"{ws_cache}:/cache" in argv
    assert "MODELSCOPE_CACHE=/cache" in argv
    assert "HF_HOME=/cache/hf" in argv
    assert "USE_MODELSCOPE_HUB=1" in argv
    assert command == " ".join(argv)


def test_container_train_command_uses_relative_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """配方在工程内，容器里用 /work 下的相对路径（宿主绝对路径在容器里不存在）。"""
    project = make_project(tmp_path)
    monkeypatch.setattr(container, "podman", lambda: "/usr/bin/podman")
    recipe = project / "experiments" / "exp-001" / "recipe.yaml"
    recipe.parent.mkdir(parents=True)
    recipe.write_text("stage: sft\n", encoding="utf-8")

    argv = container.train_command(project, recipe, "ftflow-train:9")
    assert argv[-1] == "/work/experiments/exp-001/recipe.yaml"
    assert argv[-2] == "train"
    assert argv[-3] == container.train_binary()
    assert "ftflow-train:9" in argv


def test_container_train_command_options_and_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ContainerTrainOptions 补齐 --name、缓存挂载与模型源环境变量，且兼容位置参数调用。"""
    project = make_project(tmp_path)
    monkeypatch.setattr(container, "podman", lambda: "/usr/bin/podman")
    recipe = project / "experiments" / "exp-001" / "recipe.yaml"
    recipe.parent.mkdir(parents=True)
    recipe.write_text("stage: sft\n", encoding="utf-8")
    ws_cache = project.parent.parent / "cache"

    opts = container.ContainerTrainOptions(
        model_source="modelscope",
        cache_dir=ws_cache,
        name="ftflow-job-1",
    )
    argv = container.train_command(project, recipe, "ftflow-train:9", "none", options=opts)
    assert argv[0:4] == ["/usr/bin/podman", "run", "--name", "ftflow-job-1"]
    assert f"{ws_cache}:/cache" in argv
    assert "MODELSCOPE_CACHE=/cache" in argv
    assert "HF_HOME=/cache/hf" in argv
    assert "USE_MODELSCOPE_HUB=1" in argv

    hf_opts = container.ContainerTrainOptions(model_source="hf", cache_dir=ws_cache)
    hf_argv = container.train_command(project, recipe, "ftflow-train:9", "none", options=hf_opts)
    assert "--name" not in hf_argv
    assert "USE_MODELSCOPE_HUB=1" not in hf_argv

    positional = container.train_command(project, recipe, "ftflow-train:9", "none")
    assert "--name" not in positional
    assert "MODELSCOPE_CACHE=/cache" not in positional


def _make_container_job(job_id: str, run_dir: str | None) -> jobs.Job:
    return jobs.Job(
        id=job_id,
        project="demo",
        kind=runner.KIND_TRAIN_CONTAINER,
        status="running",
        command="train",
        log_path=f"state/logs/{job_id}.log",
        created_at="2026-12-26T00:00:00+00:00",
        started_at=None,
        finished_at=None,
        exit_code=None,
        argv=None,
        run_dir=run_dir,
    )


def test_prepare_run_and_execute_preserve_container_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """prepare_run/execute/start_detached 均保留容器名，且 describe_for_kind 识别容器训练。"""
    project = make_project(tmp_path)
    root = project.parent.parent
    set_runtime(project, {"mode": "container", "image": "ftflow-train:9", "gpu": "none"})
    monkeypatch.setattr(container, "podman", lambda: "/usr/bin/podman")
    monkeypatch.setattr(runner, "_require_preflight", lambda *_a, **_kw: None)
    monkeypatch.setattr(runner, "_stream_to_log", lambda *_a, **_kw: ("", 0))

    kind, _, _ = runner.describe_for_kind(project, runner.KIND_TRAIN_CONTAINER)
    assert kind == runner.KIND_TRAIN_CONTAINER

    settings = runner.runtime_settings(project)
    run = runner.prepare_run(
        project,
        runner.KIND_TRAIN_CONTAINER,
        [],
        settings,
        options=runner.RunOptions(job_id="job-123"),
    )
    assert run.argv[0:4] == ["/usr/bin/podman", "run", "--name", "ftflow-job-123"]

    executed = runner.execute(root, project, "demo", runner.KIND_TRAIN_CONTAINER, "train", [])
    assert executed.argv is not None
    assert executed.argv[0:4] == ["/usr/bin/podman", "run", "--name", f"ftflow-{executed.id}"]

    class _DummyProc:
        pid = 12345

    monkeypatch.setattr(service, "_spawn_worker", lambda *_a, **_kw: _DummyProc())
    monkeypatch.setattr(service, "_child_pgid", lambda _proc: 12345)
    detached = service.start_detached(root, "demo", runner.KIND_TRAIN_CONTAINER, "train")
    assert detached.argv is not None
    assert detached.argv[0:4] == ["/usr/bin/podman", "run", "--name", f"ftflow-{detached.id}"]


def test_worker_argv_prefers_container_branch_and_run_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """worker._argv 先判 .container 再判 train.，优先用 run_dir/recipe.yaml 并保留容器名。"""
    project = make_project(tmp_path)
    root = project.parent.parent
    set_runtime(project, {"mode": "container", "image": "ftflow-train:9", "gpu": "none"})
    monkeypatch.setattr(container, "podman", lambda: "/usr/bin/podman")
    monkeypatch.setattr(
        llamafactory,
        "train_argv",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call train_argv")),
    )
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True)
    (run_dir / "recipe.yaml").write_text("stage: sft\n", encoding="utf-8")

    rebuilt = worker._argv(_make_container_job("job-w1", "experiments/exp-001"), project)
    assert rebuilt[0:4] == ["/usr/bin/podman", "run", "--name", "ftflow-job-w1"]
    assert f"{root / 'cache'}:/cache" in rebuilt
    assert rebuilt[-1] == "/work/experiments/exp-001/recipe.yaml"
    assert "build_data.py" not in rebuilt

    fallback_argv = worker._argv(_make_container_job("job-w2", "experiments/exp-999"), project)
    expected_rel = llamafactory.recipe_path(project).relative_to(project).as_posix()
    assert fallback_argv[0:4] == ["/usr/bin/podman", "run", "--name", "ftflow-job-w2"]
    assert fallback_argv[-1] == f"/work/{expected_rel}"
    assert "build_data.py" not in fallback_argv


def _make_standalone_project(tmp_path: Path, source_project: Path) -> Path:
    detached = tmp_path / "standalone_demo"
    detached.mkdir()
    (detached / "project.yaml").write_text(
        (source_project / "project.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    src_recipe = llamafactory.recipe_path(detached)
    src_recipe.parent.mkdir(parents=True, exist_ok=True)
    src_recipe.write_text(
        llamafactory.recipe_path(source_project).read_text(encoding="utf-8"), encoding="utf-8"
    )
    (detached / "experiments" / "exp-001").mkdir(parents=True)
    return detached


def test_write_run_recipe_maps_cache_snapshot_or_keeps_model_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """容器模式仅把 <ws>/cache 内的快照映射到 /cache，其余情况保留 model.id 且不崩。"""
    project = make_project(tmp_path)
    root = project.parent.parent
    loaded, errors = load_project(project / "project.yaml")
    assert not errors
    model_id = loaded.model.id
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True)

    in_cache_snap = root / "cache" / "models" / "Org--Model" / "snapshots" / "master"
    in_cache_snap.mkdir(parents=True)
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: in_cache_snap)
    data: dict[str, Any] = yaml.safe_load(
        runner.write_run_recipe(project, run_dir, in_container=True).read_text(encoding="utf-8")
    )
    assert data["model_name_or_path"] == f"{container.CACHE_DIR}/models/Org--Model/snapshots/master"

    host_data: dict[str, Any] = yaml.safe_load(
        runner.write_run_recipe(project, run_dir, in_container=False).read_text(encoding="utf-8")
    )
    assert host_data["model_name_or_path"] == str(in_cache_snap)

    outside_snap = tmp_path / "home_cache" / "models" / "Org--Model" / "snapshots" / "master"
    outside_snap.mkdir(parents=True)
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: outside_snap)
    out_data: dict[str, Any] = yaml.safe_load(
        runner.write_run_recipe(project, run_dir, in_container=True).read_text(encoding="utf-8")
    )
    assert out_data["model_name_or_path"] == model_id

    detached = _make_standalone_project(tmp_path, project)
    assert models.platform_cache(detached) is None
    none_data: dict[str, Any] = yaml.safe_load(
        runner.write_run_recipe(
            detached, detached / "experiments" / "exp-001", in_container=True
        ).read_text(encoding="utf-8")
    )
    assert none_data["model_name_or_path"] == model_id


def test_model_reference_resolves_container_cache_safely(tmp_path: Path) -> None:
    """_model_reference 将 /cache/... 映射回工作区缓存并拦截路径穿越。"""
    project = make_project(tmp_path)
    root = project.parent.parent
    snap = root / "cache" / "models" / "Org--Model" / "snapshots" / "master"
    snap.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    rel = f"{container.CACHE_DIR}/models/Org--Model/snapshots/master"
    assert runner._model_reference(project, {"model_name_or_path": rel})["local"] is True
    missing = f"{container.CACHE_DIR}/models/Org--Model/snapshots/missing"
    assert runner._model_reference(project, {"model_name_or_path": missing})["local"] is False
    traversal = f"{container.CACHE_DIR}/../../outside"
    assert runner._model_reference(project, {"model_name_or_path": traversal})["local"] is False
    detached = _make_standalone_project(tmp_path, project)
    assert runner._model_reference(detached, {"model_name_or_path": rel})["local"] is False

