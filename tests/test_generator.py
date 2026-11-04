"""工程生成：文件齐、配方与 Spec 一致、数据管线端到端可跑。"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ftflow import __version__
from ftflow.core.errors import FtwError
from ftflow.core.generator import render_files, template_hash
from ftflow.core.spec import Project, load_project
from ftflow.core.workspace import init_workspace, new_project

ROW = {"question": "订单什么时候到？", "answer": "已发货，预计 2-3 天到达。"}


def unique_rows(count: int) -> list[dict]:
    return [
        {"question": f"订单 {1000 + index} 什么时候到？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(count)
    ]


def make_project(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def write_rows(project: Path, rows: list[dict]) -> None:
    target = project / "datasets" / "source" / "raw.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def run_build(project: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "build_data.py"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )


def test_generated_files_exist(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    for relative in (
        "README.md",
        "requirements.txt",
        "launch.sh",
        "build_data.py",
        "pipelines/data_pipeline.yaml",
        "recipes/llamafactory_sft.yaml",
        "train/train.py",
        "train/recipe.yaml",
        "ftflow.lock",
        "project.yaml",
    ):
        assert (project / relative).is_file(), relative
    assert (project / "launch.sh").stat().st_mode & 0o111
    _, errors = load_project(project / "project.yaml")
    assert errors == []


def test_recipe_matches_spec(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    recipe = yaml.safe_load((project / "recipes" / "llamafactory_sft.yaml").read_text("utf-8"))
    assert recipe["model_name_or_path"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert recipe["stage"] == "sft"
    assert recipe["finetuning_type"] == "lora"
    assert recipe["quantization_bit"] == 4
    assert recipe["dataset_dir"] == "datasets/validated"


def test_train_recipe_is_same_as_sweep_recipe(tmp_path: Path) -> None:
    """train/recipe.yaml 是工程内训练入口，recipes/ 是 sweep 用的同一份配方。"""
    project = make_project(tmp_path)
    train_recipe = (project / "train" / "recipe.yaml").read_text("utf-8")
    sweep_recipe = (project / "recipes" / "llamafactory_sft.yaml").read_text("utf-8")
    assert train_recipe == sweep_recipe


def test_ftflow_lock_records_versions(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    lock = yaml.safe_load((project / "ftflow.lock").read_text("utf-8"))
    assert lock["generator"]["version"] == __version__
    assert lock["templates"]["hash"] == template_hash()
    assert lock["engine"]["name"] == "llamafactory"
    assert lock["engine"]["version"] == "0.9.5"
    assert "runtime" in lock


def test_train_script_is_thin_wrapper(tmp_path: Path) -> None:
    """US-GEN-003：train/train.py ≤200 行，只拼参数、起子进程、转发日志。"""
    project = make_project(tmp_path)
    body = (project / "train" / "train.py").read_text("utf-8")
    assert len(body.splitlines()) <= 200
    assert "llamafactory-cli" in body
    assert "subprocess.run" in body
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(ast.parse(body))
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "ftflow" not in imported


def test_train_script_dry_run_prints_command(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    result = subprocess.run(
        [sys.executable, "train/train.py", "--dry-run"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "llamafactory-cli train train/recipe.yaml" in result.stdout


def test_launch_script_uses_train_wrapper(tmp_path: Path) -> None:
    """launch.sh 不直接调引擎，统一走 train/train.py。"""
    project = make_project(tmp_path)
    body = (project / "launch.sh").read_text("utf-8")
    assert "train/train.py" in body
    assert "llamafactory-cli train" not in body


def test_generator_refuses_multi_step_spec(tmp_path: Path) -> None:
    """多段训练不静默只取第一段：生成器直接报错（校验层已挡过一次）。"""
    project = make_project(tmp_path)
    spec = yaml.safe_load((project / "project.yaml").read_text("utf-8"))
    spec["training"]["steps"].append(
        {"task": "sft", "method": "lora", "backend": "llamafactory"}
    )
    with pytest.raises(FtwError):
        render_files(Project.model_validate(spec))


def test_requirements_are_pinned_per_segment(tmp_path: Path) -> None:
    """依赖按段钉死：每段非空，没有注释掉的依赖。"""
    project = make_project(tmp_path)
    text = (project / "requirements.txt").read_text("utf-8")
    assert "llamafactory==0.9.5" in text
    segments = re.split(r"^#\s*---\s*.+?\s*---\s*$", text, flags=re.MULTILINE)[1:]
    assert len(segments) == 3
    for block in segments:
        pinned = [
            line
            for line in block.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert pinned, block
        assert all("==" in line for line in pinned)


def test_project_is_its_own_git_repo(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    log = subprocess.run(
        ["git", "log", "--oneline"], cwd=project, capture_output=True, text=True, check=False
    )
    assert log.returncode == 0
    assert "生成工程骨架" in log.stdout


def test_build_data_end_to_end(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    write_rows(project, unique_rows(20))
    result = run_build(project)
    assert result.returncode == 0, result.stderr
    for name in ("train", "valid", "test"):
        assert (project / "datasets" / "validated" / f"{name}.jsonl").is_file()
    info = json.loads((project / "datasets" / "validated" / "dataset_info.json").read_text("utf-8"))
    assert set(info) == {"train", "valid", "test"}
    assert info["train"]["formatting"] == "sharegpt"
    assert info["train"]["tags"]["role_tag"] == "role"
    report = json.loads((project / "reports" / "data_quality.json").read_text("utf-8"))
    assert report["input_rows"] == 20
    assert report["kept_rows"] == 20
    assert set(report["hashes"]) == {"train", "valid", "test"}


def test_bad_rows_above_threshold_abort(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    write_rows(project, unique_rows(17) + [{"note": "缺字段"} for _ in range(3)])
    result = run_build(project)
    assert result.returncode == 5
    assert "坏行率" in result.stderr
    assert not (project / "datasets" / "validated" / "train.jsonl").exists()


def test_duplicate_rows_are_deduped(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    write_rows(project, unique_rows(19) + [unique_rows(1)[0]])
    assert run_build(project).returncode == 0
    report = json.loads((project / "reports" / "data_quality.json").read_text("utf-8"))
    assert report["steps"]["dedupe"] == 19
