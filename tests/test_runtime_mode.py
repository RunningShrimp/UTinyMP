"""runtime.mode：容器模式走 podman，host 模式直接调引擎 CLI（AGENTS R11）。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ftflow.adapters import container
from ftflow.core import runner
from ftflow.core.workspace import init_workspace, new_project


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
    assert kind == runner.KIND_TRAIN
    assert argv[0] == "/usr/bin/podman"
    assert "run" in argv
    assert "ftflow-train:9@sha256:abc123" in argv
    assert f"{project}:/work" in argv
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
