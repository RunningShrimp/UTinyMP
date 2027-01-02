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


def _assert_docker_argv(argv: list[str]) -> None:
    import os

    assert argv[0] == "/usr/bin/docker"
    assert "--userns=keep-id" not in argv
    rm_idx = argv.index("--rm")
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        assert argv[rm_idx + 1 : rm_idx + 3] == ["--user", f"{os.getuid()}:{os.getgid()}"]


def test_runtime_settings_mode_explicit_and_host_skips_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mode_explicit 区分缺省与显式 mode；host 模式下 container_options 不探测容器。"""
    project = make_project(tmp_path)
    default_settings = runner.runtime_settings(project)
    assert default_settings.mode_explicit is False
    assert default_settings.engine == "podman"

    set_runtime(project, {"engine": "docker"})
    implicit = runner.runtime_settings(project)
    assert implicit.mode == "host"
    assert implicit.engine == "docker"
    assert implicit.mode_explicit is False

    monkeypatch.setattr(
        container,
        "detect_engine",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("host mode must not probe")),
    )
    assert runner.container_options(project, implicit, "job-host").engine is None


def test_docker_engine_builds_docker_argv_with_user_after_rm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """engine: docker 时各路径均生成 Docker argv 且 --user 位于 --rm 后。"""
    project = make_project(tmp_path)
    set_runtime(project, {"mode": "container", "engine": "docker", "image": "ftflow-train:9"})
    explicit = runner.runtime_settings(project)
    assert explicit.mode == "container"
    assert explicit.engine == "docker"
    assert explicit.mode_explicit is True

    monkeypatch.setattr(container, "detect_engine", lambda preferred=None: preferred or "docker")
    monkeypatch.setattr(container, "docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(container, "image_exists", lambda _img, *, engine=None: engine == "docker")
    monkeypatch.setattr(runner, "_require_preflight", lambda *_a, **_kw: None)

    build_kind, _, build_argv = runner.describe_build(project, use_container=True)
    assert build_kind == runner.KIND_BUILD_CONTAINER
    _assert_docker_argv(build_argv)
    assert "--gpus" not in build_argv and "--device" not in build_argv
    train_kind, _, train_argv = runner.describe_train(project)
    assert train_kind == runner.KIND_TRAIN_CONTAINER
    _assert_docker_argv(train_argv)
    assert "--gpus" in train_argv
    run_ctx = runner.prepare_run(
        project, runner.KIND_TRAIN_CONTAINER, [], explicit, options=runner.RunOptions(job_id="j1")
    )
    _assert_docker_argv(run_ctx.argv)
    _assert_docker_argv(worker._argv(_make_container_job("job-dw1", None), project))
    build_job = jobs.Job(
        id="job-db1", project="demo", kind=runner.KIND_BUILD_CONTAINER, status="running",
        command="build", log_path="state/logs/job-db1.log",
        created_at="2026-12-26T00:00:00+00:00", started_at=None, finished_at=None,
        exit_code=None, argv=None, run_dir=None,
    )
    worker_build_argv = worker._argv(build_job, project)
    _assert_docker_argv(worker_build_argv)
    assert "--gpus" not in worker_build_argv and "--device" not in worker_build_argv


def test_running_container_ids_merges_podman_and_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """running_container_ids 合并 podman 与 docker，podman 优先，缺失/失败/超时静默返回。"""
    import subprocess

    from ftflow.core.errors import FtwError

    bins = {"podman": "/usr/bin/podman", "docker": "/usr/bin/docker"}
    monkeypatch.setattr(container, "runtime_binary", lambda engine: bins[engine])

    def _fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv[0] == "/usr/bin/podman":
            return subprocess.CompletedProcess(argv, 0, "p111 shared\np222 only-podman\n", "")
        return subprocess.CompletedProcess(argv, 0, "d111 shared\nd333 only-docker\n", "")

    monkeypatch.setattr(runner.subprocess, "run", _fake_run)
    assert runner.running_container_ids() == {
        "shared": "p111",
        "only-podman": "p222",
        "only-docker": "d333",
    }

    def _only_docker(engine: str) -> str:
        if engine == "podman":
            raise FtwError("missing podman", code=16)
        return "/usr/bin/docker"

    monkeypatch.setattr(container, "runtime_binary", _only_docker)
    assert runner.running_container_ids() == {"shared": "d111", "only-docker": "d333"}

    def _raise_os(_argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise OSError("boom")

    monkeypatch.setattr(runner.subprocess, "run", _raise_os)
    assert runner.running_container_ids() == {}
    monkeypatch.setattr(
        container,
        "runtime_binary",
        lambda _engine: (_ for _ in ()).throw(FtwError("none", code=16)),
    )
    assert runner.running_container_ids() == {}


def test_engine_for_project_dispatch_and_write_run_recipe_symlink_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非默认后端路由至对应适配器，write_run_recipe 拒绝软链配方逃逸。"""
    from ftflow.core import _runner_metrics, _runner_runtime, ports
    from ftflow.core.errors import EXIT_CONFIG, FtwError

    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    project = new_project(ws, "demo", "多引擎路由测试", None)
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "alt_engine"
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    alt_recipe = project / "recipes" / "alt.yaml"
    alt_recipe.parent.mkdir(parents=True, exist_ok=True)
    alt_recipe.write_text("model_name_or_path: m\n", encoding="utf-8")
    log_path = ws / "state" / "logs" / "j-alt.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("step 1\n", encoding="utf-8")
    seen: list[str] = []

    class _AltAdapter:
        KIND = "alt_engine"
        RECIPE_PATH = "recipes/alt.yaml"
        ENV_BINARY = "ALT_BIN"
        QLORA_PACKAGE = "bitsandbytes"

        def recipe_path(self, pdir: Path) -> Path:
            seen.append("recipe_path")
            return pdir / self.RECIPE_PATH

        def train_argv(self, pdir: Path, recipe: Path | None = None) -> list[str]:
            seen.append("train_argv")
            return ["alt-bin", str(recipe or self.recipe_path(pdir))]

        def method_of_recipe(self, _recipe: dict[str, Any]) -> str:
            seen.append("method_of_recipe")
            return "lora"

        def method_problem(self, _method: str) -> str | None:
            seen.append("method_problem")
            return None

        def version(self) -> str:
            seen.append("version")
            return "1.0.0"

        def version_status(self, _name: str, _locked: str | None) -> tuple[str, str]:
            seen.append("version_status")
            return "ok", "alt ok"

        def has_gpu(self) -> bool:
            seen.append("has_gpu")
            return True

        def diagnose(self, _output: str) -> dict[str, str]:
            seen.append("diagnose")
            return {"code": "ALT_ERR", "message": "alt boom"}

        def parse_metrics(self, _path: Path) -> dict[str, Any]:
            seen.append("parse_metrics")
            return {"step": 7}

        def parse_metric_rows(self, _path: Path) -> list[dict[str, Any]]:
            seen.append("parse_metric_rows")
            return [{"loss": 1.25}]

    real_get = ports.get_engine_adapter
    alt_adapter = _AltAdapter()
    monkeypatch.setattr(
        ports,
        "get_engine_adapter",
        lambda backend=None: alt_adapter if backend == "alt_engine" else real_get(backend),
    )

    _kind, _cmd, argv = _runner_runtime.describe_train(project)
    assert argv[0] == "alt-bin"
    checks = runner.preflight(project, runner.RunOptions())
    assert all(c.ok for c in checks[:3])
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    _runner_metrics.write_error_report(project, run_dir, "boom", 1)
    src = _runner_metrics.MetricSource(
        log_path="state/logs/j-alt.log",
        status="running",
        started_at=None,
        project="demo",
        run_dir="experiments/exp-001",
    )
    assert _runner_metrics.job_metrics(ws, src)["step"] == 7
    assert _runner_metrics.job_series(ws, src)["loss"] == [{"x": 1, "y": 1.25}]
    assert _runner_metrics._engine_info("train.alt", project)["name"] == "alt_engine"
    for hook in (
        "train_argv",
        "method_of_recipe",
        "version_status",
        "has_gpu",
        "diagnose",
        "parse_metrics",
        "parse_metric_rows",
        "version",
    ):
        assert hook in seen

    # write_run_recipe 拒绝软链配方文件。
    outside = tmp_path / "ext.yaml"
    outside.write_text("model_name_or_path: evil\n", encoding="utf-8")
    alt_recipe.unlink()
    alt_recipe.symlink_to(outside)
    with pytest.raises(FtwError) as sym_err:
        _runner_runtime.write_run_recipe(project, run_dir, runner.RunOptions())
    assert sym_err.value.code == EXIT_CONFIG


def test_resume_plan_unsloth_trl_unchanged_and_mutated_lr(tmp_path: Path) -> None:
    """unsloth_trl retry 应编译后再比对：未改配置放行，改 learning_rate 仍退 7。"""
    import json

    from ftflow.core import generator, spec
    from ftflow.core.errors import FtwError

    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    project = new_project(ws, "demo", "unsloth retry 回归", None)
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "unsloth_trl"
    spec_data["training"]["steps"][0]["method"] = "lora"
    spec_data["training"]["steps"][0]["precision"] = "bf16"
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    loaded, errs = spec.load_project(spec_path)
    assert not errs
    rendered = generator.render_files(loaded)
    recipe_path = project / "recipes" / "unsloth_trl.yaml"
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(rendered["recipes/unsloth_trl.yaml"], encoding="utf-8")

    # 生成真实 run 目录与 cmd.json（存编译后的扁平 TRL dict）。
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    compiled_path = runner.write_run_recipe(project, run_dir, runner.RunOptions())
    compiled = yaml.safe_load(compiled_path.read_text(encoding="utf-8"))
    (run_dir / "cmd.json").write_text(
        json.dumps(
            {
                "kind": runner.KIND_TRAIN,
                "recipe": compiled,
                "model": {"id": loaded.model.id, "path": loaded.model.id},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    job = jobs.Job(
        id="job-u1",
        project="demo",
        kind=runner.KIND_TRAIN,
        status="failed",
        command="python train/train.py",
        log_path="state/logs/job-u1.log",
        created_at="2027-01-01T00:00:00+00:00",
        started_at=None,
        finished_at=None,
        exit_code=1,
        argv=["python", "train/train.py"],
        run_dir="experiments/exp-001",
    )

    plan = runner._resume_plan(project, job)
    assert plan.detail["config_diff"] == []

    # 修改 recipes/unsloth_trl.yaml 的 hyperparameters.lr 必须仍被 R8 拦截（exit 7）。
    raw_recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    raw_recipe["hyperparameters"]["lr"] = 0.0005
    recipe_path.write_text(
        yaml.safe_dump(raw_recipe, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(FtwError) as caught:
        runner._resume_plan(project, job)
    assert caught.value.code == runner.RESUME_EXIT
    assert "learning_rate" in caught.value.message


def test_worker_argv_and_heal_plan_route_to_project_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """worker._argv 与 _heal_plan 应按 project.yaml 首步 backend 路由到对应适配器。"""
    from ftflow.core import ports

    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    project = new_project(ws, "demo", "worker 多引擎", None)
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "alt_worker"
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    log_path = ws / "state" / "logs" / "job-w.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("engine failed\n", encoding="utf-8")
    seen: list[str] = []

    class _AltWorkerAdapter:
        def recipe_path(self, pdir: Path) -> Path:
            seen.append("recipe_path")
            return pdir / "recipes" / "alt.yaml"

        def train_argv(self, _pdir: Path) -> list[str]:
            seen.append("train_argv")
            return ["alt-cli", "train"]

        def diagnose(self, _tail: str) -> dict[str, str]:
            seen.append("diagnose")
            return {"code": "OOM", "message": "alt engine out of memory"}

    real_get = ports.get_engine_adapter
    alt = _AltWorkerAdapter()
    monkeypatch.setattr(
        ports,
        "get_engine_adapter",
        lambda backend=None: alt if backend == "alt_worker" else real_get(backend),
    )

    host_job = jobs.Job(
        id="job-wh1",
        project="demo",
        kind=runner.KIND_TRAIN,
        status="running",
        command="train",
        log_path="state/logs/job-w.log",
        created_at="2027-01-01T00:00:00+00:00",
        started_at=None,
        finished_at=None,
        exit_code=None,
        argv=None,
        run_dir="experiments/exp-001",
    )
    assert worker._argv(host_job, project) == ["alt-cli", "train"]

    monkeypatch.setattr(container, "detect_engine", lambda preferred=None: preferred or "docker")
    monkeypatch.setattr(container, "podman", lambda: "/usr/bin/podman")
    monkeypatch.setattr(container, "docker", lambda: "/usr/bin/docker")
    ctr_job = _make_container_job("job-wc1", None)
    ctr_argv = worker._argv(ctr_job, project)
    assert any("recipes/alt.yaml" in part for part in ctr_argv)

    plan, evidence = worker._heal_plan(ws, host_job, project)
    assert plan is not None
    assert "alt engine out of memory" in evidence
    for hook in ("recipe_path", "train_argv", "diagnose"):
        assert hook in seen
