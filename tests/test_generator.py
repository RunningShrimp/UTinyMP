"""工程生成：文件齐、配方与 Spec 一致、数据管线端到端可跑；
11a 选型字段的配方映射与推荐接线（apply_recommendation / selector_brief）。"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ftflow import __version__
from ftflow.core import edits
from ftflow.core.errors import EXIT_APPROVAL, FtwError
from ftflow.core.generator import (
    apply_recommendation,
    plan_regeneration,
    render_files,
    resolve_regeneration,
    selector_brief,
    template_hash,
)
from ftflow.core.selector import Choice, EfficiencySwitches, Hyperparams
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


def test_generator_multi_step_emits_pipeline_steps_and_enforces_limit(tmp_path: Path) -> None:
    """单步零漂移不产出 pipeline_steps.yaml；2 步 sft->dpo 产出清单；4 步超限抛 FtwError。"""
    project = make_project(tmp_path)
    spec = yaml.safe_load((project / "project.yaml").read_text("utf-8"))
    single_files = render_files(Project.model_validate(spec))
    assert "recipes/pipeline_steps.yaml" not in single_files

    spec["training"]["steps"].append(
        {
            "task": "dpo",
            "method": "lora",
            "backend": "llamafactory",
            "quant_scheme": "none",
            "dpo": {"beta": 0.1, "loss_type": "sigmoid"},
        }
    )
    multi_files = render_files(Project.model_validate(spec))
    assert "recipes/pipeline_steps.yaml" in multi_files
    pipeline = yaml.safe_load(multi_files["recipes/pipeline_steps.yaml"])
    assert pipeline["kind"] == "TrainingPipelineSteps"
    assert [row["step"] for row in pipeline["steps"]] == [1, 2]
    assert [row["task"] for row in pipeline["steps"]] == ["sft", "dpo"]
    assert pipeline["steps"][0]["backend"] == "llamafactory"
    assert pipeline["steps"][1]["dpo"]["beta"] == 0.1
    assert pipeline["steps"][1]["quant_scheme"] == "none"

    spec["training"]["steps"].extend([
        {"task": "dpo", "method": "lora", "backend": "llamafactory"},
        {"task": "grpo", "method": "qlora", "backend": "unsloth_trl"},
    ])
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


# ---------------------------------------------------------------- 11a 选型字段


def _spec_variant(tmp_path: Path, **overrides: object) -> Project:
    """默认工程 Spec 的变体：改 model/training 子树后重新校验。"""
    project = make_project(tmp_path)
    spec = yaml.safe_load((project / "project.yaml").read_text("utf-8"))
    for key, value in overrides.items():
        spec[key] = value
    return Project.model_validate(spec)


def _recipe_of(project: Path) -> dict:
    return yaml.safe_load((project / "recipes" / "llamafactory_sft.yaml").read_text("utf-8"))


def test_recipe_consumes_precision_lora_efficiency(tmp_path: Path) -> None:
    """precision/lora/efficiency 进配方（03-selector §4）：bf16 与 fp16 互斥，
    all_linear 展开成具体线性层，开关只在 true 时写。"""
    spec_project = _spec_variant(
        tmp_path,
        training={
            "steps": [
                {
                    "task": "sft",
                    "method": "qlora",
                    "backend": "llamafactory",
                    "precision": "bf16",
                    "lora": {"rank": 32, "alpha": 64, "target_modules": "all_linear"},
                }
            ],
            "hyperparameters": {"epochs": 1, "lr": 1.0e-4, "batch_size": 1, "grad_accum": 8},
            "efficiency": {"liger": True, "flash_attn": True, "packing": True},
        },
    )
    recipe = yaml.safe_load(render_files(spec_project)["recipes/llamafactory_sft.yaml"])
    assert recipe["bf16"] is True
    assert "fp16" not in recipe
    assert recipe["lora_rank"] == 32
    assert recipe["lora_alpha"] == 64
    assert recipe["lora_target"] == "all"
    assert "lora_target_modules" not in recipe
    assert recipe["enable_liger_kernel"] is True
    assert recipe["flash_attn"] == "fa2"
    assert recipe["packing"] is True
    assert recipe["neat_packing"] is True
    assert "optim" not in recipe  # adamw_8bit 仅全参


def test_recipe_fp16_and_attention_modules(tmp_path: Path) -> None:
    spec_project = _spec_variant(
        tmp_path,
        training={
            "steps": [
                {
                    "task": "sft",
                    "method": "lora",
                    "backend": "llamafactory",
                    "precision": "fp16",
                    "lora": {"rank": 8, "alpha": 16, "target_modules": "attention"},
                }
            ],
            "hyperparameters": {"epochs": 1, "lr": 1.0e-4, "batch_size": 1, "grad_accum": 8},
        },
    )
    recipe = yaml.safe_load(render_files(spec_project)["recipes/llamafactory_sft.yaml"])
    assert recipe["fp16"] is True
    assert "bf16" not in recipe
    assert recipe["lora_rank"] == 8
    assert recipe["lora_target"] == "q_proj, k_proj, v_proj, o_proj"
    assert "enable_liger_kernel" not in recipe
    assert "flash_attn" not in recipe


def test_recipe_adamw_8bit_only_for_full(tmp_path: Path) -> None:
    for method, expected in (("full", True), ("qlora", False)):
        step: dict = {"task": "sft", "method": method, "backend": "llamafactory"}
        if method != "full":
            step["lora"] = {"rank": 16, "alpha": 32, "target_modules": "all_linear"}
        spec_project = _spec_variant(
            tmp_path / f"ws-{method}",
            training={
                "steps": [step],
                "hyperparameters": {
                    "epochs": 1, "lr": 1.0e-4, "batch_size": 1, "grad_accum": 8,
                },
                "efficiency": {"offload_optimizer": True},
            },
        )
        recipe = yaml.safe_load(render_files(spec_project)["recipes/llamafactory_sft.yaml"])
        assert (recipe.get("optim") == "adamw_8bit") is expected


def test_recipe_without_precision_stays_engine_default(tmp_path: Path) -> None:
    """precision/efficiency 缺省 = 引擎默认：配方零新增行（旧 YAML 零影响除 rank 外）。"""
    project = make_project(tmp_path)
    recipe = _recipe_of(project)
    assert "bf16" not in recipe
    assert "fp16" not in recipe
    # LoraSpec 默认值直接进配方（03-selector §1：引擎默认 rank 8 与调研冲突）。
    assert recipe["lora_rank"] == 16
    assert recipe["lora_alpha"] == 32
    assert "lora_target" in recipe


# ---------------------------------------------------------------- 选型接线


def _choice(method: str = "lora") -> Choice:
    return Choice(
        model="Qwen/Qwen3-4B",
        method=method,  # type: ignore[arg-type]
        precision="bf16",
        vram_est_gb=10.0,
        formula="4×2+2=10GB",
        hyperparams=Hyperparams(
            rank=16 if method != "full" else None,
            alpha=32 if method != "full" else None,
            lr=1.0e-4,
            epochs=2,
            cutoff_len=1280,
            bs=1,
            grad_accum=16,
            efficiency=EfficiencySwitches(
                liger=True, flash_attn=True, packing=True, offload_optimizer=False
            ),
        ),
    )


def test_selector_brief_reads_validated_rows_and_profile_p95(tmp_path: Path) -> None:
    project_dir = make_project(tmp_path)
    train = project_dir / "datasets" / "validated" / "train.jsonl"
    train.parent.mkdir(parents=True, exist_ok=True)
    train.write_text("".join(json.dumps(ROW) + "\n" for _ in range(7)), encoding="utf-8")
    profile = project_dir / "reports" / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "rows": 9,
                "fields": [
                    {"name": "q", "tokens": {"p95": 100}},
                    {"name": "a", "tokens": {"p95": 200}},
                ],
            }
        ),
        encoding="utf-8",
    )
    project, errors = load_project(project_dir / "project.yaml")
    assert errors == []
    brief = selector_brief(project, project_dir)
    assert brief.task == "sft"
    assert brief.sample_count == 7  # validated 行数优先于画像源行数
    assert brief.p95_tokens == 300  # 逐字段 p95 之和（上界近似）
    assert brief.goal == "客服售后"
    assert brief.code_heavy is False


def test_apply_recommendation_diff_and_keeps_user_keys(tmp_path: Path) -> None:
    """apply 写主推荐字段，用户已有的其他键保留，diff 用 JSON Pointer 定位。"""
    project_dir = make_project(tmp_path)
    spec = yaml.safe_load((project_dir / "project.yaml").read_text("utf-8"))
    spec["training"]["hyperparameters"]["lr"] = 5.0e-5
    spec["training"]["hyperparameters"]["weight_decay"] = 0.01
    spec["training"].setdefault("backend_options", {})["max_steps"] = 5
    (project_dir / "project.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    diff = apply_recommendation(project_dir, _choice(), "lab")
    locs = {change["loc"] for change in diff["changes"]}
    assert "/training/steps/0/method" in locs
    assert "/training/steps/0/precision" in locs
    assert "/training/target" in locs
    updated = yaml.safe_load((project_dir / "project.yaml").read_text("utf-8"))
    training = updated["training"]
    assert training["target"] == "lab"
    assert training["hyperparameters"]["lr"] == 1.0e-4  # 推荐值覆盖
    assert training["hyperparameters"]["weight_decay"] == 0.01  # 用户键保留
    assert training["backend_options"]["max_steps"] == 5  # 用户键保留
    assert training["backend_options"]["cutoff_len"] == 1280
    assert load_project(project_dir / "project.yaml")[1] == []
    # 幂等重放：同值重写 diff 为空。
    assert apply_recommendation(project_dir, _choice(), "lab")["changes"] == []


def test_apply_recommendation_writes_model_scheduler_warmup(tmp_path: Path) -> None:
    """REQ-FIX-003：apply_recommendation 写回 model.id、scheduler 与 warmup_ratio，
    保留 model.source，重渲染配方且幂等重放 diff 为空。"""
    project_dir = make_project(tmp_path)
    spec_path = project_dir / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text("utf-8"))
    spec["model"]["source"] = "hf"
    spec_path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), "utf-8")
    choice = _choice()
    diff = apply_recommendation(project_dir, choice, "lab")
    locs = {change["loc"] for change in diff["changes"]}
    assert "/model/id" in locs
    assert "/training/hyperparameters/scheduler" in locs
    assert "/training/hyperparameters/warmup_ratio" in locs
    updated = yaml.safe_load(spec_path.read_text("utf-8"))
    assert updated["model"]["id"] == choice.model
    assert updated["model"]["source"] == "hf"
    hyper = updated["training"]["hyperparameters"]
    assert hyper["scheduler"] == choice.hyperparams.scheduler
    assert hyper["warmup_ratio"] == choice.hyperparams.warmup_ratio
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        recipe = yaml.safe_load((project_dir / relative).read_text("utf-8"))
        assert recipe["model_name_or_path"] == choice.model
        assert recipe["lr_scheduler_type"] == choice.hyperparams.scheduler
        assert recipe["warmup_ratio"] == choice.hyperparams.warmup_ratio
    assert apply_recommendation(project_dir, choice, "lab")["changes"] == []


def test_apply_recommendation_rerenders_clean_recipes_and_protects_hand_edits(
    tmp_path: Path,
) -> None:
    """UX-05：apply_recommendation 重渲染未手改配方并刷新基线，手改配方保持受保护（§3.6）。"""
    project_dir = make_project(tmp_path)
    # 手改 train/recipe.yaml，保留 recipes/llamafactory_sft.yaml 为 clean
    hand_edited = project_dir / "train" / "recipe.yaml"
    hand_edited.write_text(
        hand_edited.read_text(encoding="utf-8") + "\n# 用户手改保护\n", encoding="utf-8"
    )
    apply_recommendation(project_dir, _choice(), "lab")

    # 未手改的 recipes/llamafactory_sft.yaml 自动同步新 Spec 且刷新基线
    clean_recipe = yaml.safe_load(
        (project_dir / "recipes" / "llamafactory_sft.yaml").read_text(encoding="utf-8")
    )
    assert clean_recipe["num_train_epochs"] == 2
    assert clean_recipe["cutoff_len"] == 1280
    assert clean_recipe["bf16"] is True
    assert "quantization_bit" not in clean_recipe
    clean_hash = hashlib.sha256(
        (project_dir / "recipes" / "llamafactory_sft.yaml").read_bytes()
    ).hexdigest()
    assert edits.baseline_read(project_dir)["recipes/llamafactory_sft.yaml"] == clean_hash
    # 手改的 train/recipe.yaml 未被覆写
    assert "# 用户手改保护" in hand_edited.read_text(encoding="utf-8")


def test_apply_recommendation_refuses_invalid_spec(tmp_path: Path) -> None:
    project_dir = make_project(tmp_path)
    path = project_dir / "project.yaml"
    path.write_text("metadata: [broken\n", encoding="utf-8")
    with pytest.raises(FtwError):
        apply_recommendation(project_dir, _choice(), "local")


def test_apply_recommendation_preserves_multi_step_and_quant_scheme(tmp_path: Path) -> None:
    """多阶段 sft->dpo 工程应用推荐时保留第 2 步及第 1 步已有 quant_scheme。"""
    project_dir = make_project(tmp_path)
    spec_path = project_dir / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text("utf-8"))
    spec["training"]["steps"][0]["quant_scheme"] = "nf4"
    spec["training"]["steps"].append(
        {
            "task": "dpo",
            "method": "lora",
            "backend": "llamafactory",
            "quant_scheme": "none",
            "dpo": {"beta": 0.2, "loss_type": "sigmoid"},
        }
    )
    spec_path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), "utf-8")

    apply_recommendation(project_dir, _choice(), "lab")
    updated = yaml.safe_load(spec_path.read_text("utf-8"))
    steps = updated["training"]["steps"]
    assert len(steps) == 2
    assert steps[0]["quant_scheme"] == "nf4"
    assert steps[0]["method"] == "lora"
    assert steps[1]["task"] == "dpo"
    assert steps[1]["dpo"]["beta"] == 0.2
    assert load_project(spec_path)[1] == []


# ------------------------------------------------------- 11c 基线与再生成裁决


def _spec_of(project: Path) -> Project:
    parsed, errors = load_project(project / "project.yaml")
    assert errors == []
    return parsed


def test_new_project_writes_baseline_at_canonical_name(tmp_path: Path) -> None:
    """生成即记基线（ADR-0017 §2）：new_project 的临时目录态生成后，基线落在
    正式工程名下，edits.baseline_read 能读到。"""
    project = make_project(tmp_path)
    baseline = tmp_path / "agent" / "edits" / "demo" / "baseline.json"
    assert baseline.is_file()
    # 临时目录态写的基线已搬到正式名：临时名目录下不留 baseline.json
    stale = [
        path
        for path in (tmp_path / "agent" / "edits").glob(".tmp-*/baseline.json")
    ]
    assert stale == []
    entries = json.loads(baseline.read_text(encoding="utf-8"))["files"]
    assert "train/recipe.yaml" in entries
    assert "ftflow.lock" in entries
    recipe_hash = hashlib.sha256(
        (project / "train" / "recipe.yaml").read_bytes()
    ).hexdigest()
    assert entries["train/recipe.yaml"] == recipe_hash
    assert edits.baseline_read(project) == entries


def test_resolve_regeneration_accept_new_requires_confirmation(tmp_path: Path) -> None:
    """accept_new 丢弃手改属破坏性：涉及手改文件时 confirmed=False 退 6。"""
    project = make_project(tmp_path)
    recipe = project / "train" / "recipe.yaml"
    recipe.write_text(
        recipe.read_text(encoding="utf-8").replace(
            "num_train_epochs: 1", "num_train_epochs: 5"
        ),
        encoding="utf-8",
    )
    with pytest.raises(FtwError) as excinfo:
        resolve_regeneration(
            tmp_path, "demo", {"train/recipe.yaml": "accept_new"}, actor="tester"
        )
    assert excinfo.value.code == EXIT_APPROVAL
    assert "num_train_epochs: 5" in recipe.read_text(encoding="utf-8")  # 未确认不落盘


def test_resolve_regeneration_accept_new_overwrites_and_updates_baseline(
    tmp_path: Path,
) -> None:
    project = make_project(tmp_path)
    recipe = project / "train" / "recipe.yaml"
    recipe.write_text(
        recipe.read_text(encoding="utf-8").replace(
            "num_train_epochs: 1", "num_train_epochs: 5"
        ),
        encoding="utf-8",
    )
    resolved = resolve_regeneration(
        tmp_path, "demo", {"train/recipe.yaml": "accept_new"},
        actor="tester", confirmed=True,
    )
    assert "num_train_epochs: 5" not in recipe.read_text(encoding="utf-8")
    assert recipe.read_text(encoding="utf-8") == render_files(_spec_of(project))[
        "train/recipe.yaml"
    ]
    assert "train/recipe.yaml" in resolved.unchanged  # 覆盖后回到 unchanged
    entries = json.loads(
        (tmp_path / "agent" / "edits" / "demo" / "baseline.json").read_text(encoding="utf-8")
    )["files"]
    assert entries["train/recipe.yaml"] == hashlib.sha256(
        recipe.read_bytes()
    ).hexdigest()  # 基线跟着新内容走


def test_resolve_regeneration_keep_mine_adopts_and_exits_tracking(tmp_path: Path) -> None:
    """keep_mine 标 adopted（退出模板追踪）：.ftflow-new 保留在场，
    此后 plan_regeneration 不再把它列进 changed。"""
    project = make_project(tmp_path)
    recipe = project / "train" / "recipe.yaml"
    recipe.write_text(
        recipe.read_text(encoding="utf-8").replace(
            "num_train_epochs: 1", "num_train_epochs: 5"
        ),
        encoding="utf-8",
    )
    resolved = resolve_regeneration(
        tmp_path, "demo", {"train/recipe.yaml": "keep_mine"}, actor="tester"
    )
    assert "num_train_epochs: 5" in recipe.read_text(encoding="utf-8")  # 手改保留
    assert resolved.adopted == ("train/recipe.yaml",)
    assert resolved.changed == {}  # 采纳后不再出现在 changed
    assert "train/recipe.yaml" in edits.baseline_read(project)  # baseline.json 未被破坏
    fresh = plan_regeneration(project, _spec_of(project))
    assert fresh.adopted == ("train/recipe.yaml",)
    assert "train/recipe.yaml" not in fresh.changed


# --- Fix-4：resolve_regeneration 全流程持 edit:<name> 锁 -----------------------


def _recording_lock(monkeypatch: pytest.MonkeyPatch):
    """替换 locks.acquire：记录资源与进出，并暴露「此刻是否持锁」。

    用 monkeypatch 模拟交错，不真起两个进程、也不真 flock。
    """
    state = {"held": False}
    events: list[tuple[str, tuple[str, ...]]] = []
    acquire_calls: list[tuple[str, ...]] = []

    @contextlib.contextmanager
    def recording_acquire(root: Path, resources: tuple[str, ...]):
        acquire_calls.append(tuple(resources))
        state["held"] = True
        events.append(("enter", tuple(resources)))
        try:
            yield object()
        finally:
            state["held"] = False
            events.append(("exit", tuple(resources)))

    monkeypatch.setattr("ftflow.core.locks.acquire", recording_acquire)
    return state, events, acquire_calls


def _hand_edit_recipe(project: Path) -> None:
    recipe = project / "train" / "recipe.yaml"
    recipe.write_text(
        recipe.read_text(encoding="utf-8").replace(
            "num_train_epochs: 1", "num_train_epochs: 5"
        ),
        encoding="utf-8",
    )


def test_resolve_regeneration_accept_new_holds_lock_and_skips_inner_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """accept 分支：plan→classify→apply→重算全程在 edit:demo 锁内；
    apply_regeneration 收到 lock_held=True，不再二次取同名锁（否则 flock errno 35）。

    回退 Fix-4 后外层锁消失、lock_held 参数也不传，断言会红。
    """
    from ftflow.core import generator

    project = make_project(tmp_path)
    _hand_edit_recipe(project)
    state, events, acquire_calls = _recording_lock(monkeypatch)

    observations: list[tuple[str, bool]] = []
    apply_kwargs: dict[str, object] = {}
    real_plan = generator.plan_regeneration
    real_classify = edits.classify_files
    real_apply = edits.apply_regeneration

    def spy_plan(*args: object, **kwargs: object):
        observations.append(("plan", state["held"]))
        return real_plan(*args, **kwargs)

    def spy_classify(*args: object, **kwargs: object):
        observations.append(("classify", state["held"]))
        return real_classify(*args, **kwargs)

    def spy_apply(*args: object, **kwargs: object):
        observations.append(("apply", state["held"]))
        apply_kwargs.update(kwargs)
        return real_apply(*args, **kwargs)

    monkeypatch.setattr(generator, "plan_regeneration", spy_plan)
    monkeypatch.setattr(edits, "classify_files", spy_classify)
    monkeypatch.setattr(edits, "apply_regeneration", spy_apply)

    resolved = resolve_regeneration(
        tmp_path, "demo", {"train/recipe.yaml": "accept_new"},
        actor="tester", confirmed=True,
    )

    assert "train/recipe.yaml" in resolved.unchanged
    assert observations and all(held for _, held in observations)
    assert {name for name, _ in observations} >= {"plan", "classify", "apply"}
    assert apply_kwargs.get("lock_held") is True
    # 只有外层一把锁：accept 分支没有再取第二次。
    assert acquire_calls == [("edit:demo",)]
    assert events[0][0] == "enter" and events[-1][0] == "exit"
    assert state["held"] is False


def test_resolve_regeneration_keep_mine_writes_baseline_inside_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """keep 分支对 baseline.json 的「读→改→写」发生在锁内。

    回退 Fix-4 后 _adopt_files 时不在锁里，observations 会记到 False，红。
    """
    from ftflow.core import generator

    project = make_project(tmp_path)
    _hand_edit_recipe(project)
    state, events, acquire_calls = _recording_lock(monkeypatch)

    observed: list[bool] = []
    real_adopt = generator._adopt_files

    def spy_adopt(*args: object, **kwargs: object):
        observed.append(state["held"])
        return real_adopt(*args, **kwargs)

    monkeypatch.setattr(generator, "_adopt_files", spy_adopt)

    resolved = resolve_regeneration(
        tmp_path, "demo", {"train/recipe.yaml": "keep_mine"}, actor="tester"
    )

    assert resolved.adopted == ("train/recipe.yaml",)
    baseline = json.loads(
        (tmp_path / "agent" / "edits" / "demo" / "baseline.json").read_text(encoding="utf-8")
    )
    assert "train/recipe.yaml" in baseline["adopted"]
    assert observed == [True]
    assert acquire_calls == [("edit:demo",)]
    assert events[0][0] == "enter" and events[-1][0] == "exit"
    assert state["held"] is False


def test_default_teacher_model_and_anthropic_base_url(tmp_path: Path) -> None:
    """默认教师模型切到 deepseek-v4-flash；anthropic 缺省时填入官方地址与密钥环境变量名。"""
    from ftflow.core import generator

    assert generator.DEFAULT_TEACHER_MODEL == "deepseek-v4-flash"
    spec_project = _spec_variant(
        tmp_path,
        distill={
            "enabled": True,
            "teacher": {"provider": "anthropic", "model": "claude-sonnet-4-5"},
        },
    )
    rendered = render_files(spec_project)["distill/teacher.yaml"]
    teacher_cfg = yaml.safe_load(rendered)
    assert teacher_cfg["provider"] == "anthropic"
    assert teacher_cfg["base_url"] == "https://api.anthropic.com"
    assert teacher_cfg["api_key_env"] == "ANTHROPIC_API_KEY"
