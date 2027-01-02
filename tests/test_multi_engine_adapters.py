"""M5 多引擎适配器契约测试：SPI 注册/路由、unsloth_trl、mlx 与零控制面引擎包导入。"""

from __future__ import annotations

import ast
import shutil
from pathlib import Path

import pytest
import yaml

import ftflow
from ftflow.adapters import llamafactory, mlx, unsloth_trl
from ftflow.core import ports
from ftflow.core.errors import EXIT_CONFIG, FtwError

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_ENGINE_IMPORTS = {"unsloth", "trl", "mlx", "mlx_lm", "mlx_vlm"}


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_adapters_satisfy_protocol_and_zero_engine_imports() -> None:
    for adapter in (llamafactory, unsloth_trl, mlx):
        assert isinstance(adapter, ports.EngineAdapter)
    for rel in ("src/ftflow/adapters/unsloth_trl.py", "src/ftflow/adapters/mlx.py"):
        assert _imported_roots(REPO_ROOT / rel).isdisjoint(FORBIDDEN_ENGINE_IMPORTS)


def test_default_wiring_registers_all_three_adapters() -> None:
    ports.reset_ports(clear_wirer=True)
    try:
        ftflow._register_default_wirer()
        listed = ports.list_engine_adapters()
        assert set(listed) == {"llamafactory", "unsloth_trl", "mlx"}
        assert ports.get_engine_adapter() is llamafactory
        assert ports.get_engine_adapter("unsloth_trl") is unsloth_trl
        assert ports.get_engine_adapter("mlx") is mlx
    finally:
        ports.reset_ports(clear_wirer=True)
        ftflow._register_default_wirer()


def test_select_engine_adapter_routing_and_all_rejected() -> None:
    ports.reset_ports(clear_wirer=True)
    try:
        ftflow._register_default_wirer()
        chosen, _ = ports.select_engine_adapter(
            task="grpo", method="qlora", accelerator="cuda"
        )
        assert chosen == "unsloth_trl"

        chosen, _ = ports.select_engine_adapter(
            task="sft", method="qlora", accelerator="mps"
        )
        assert chosen == "mlx"

        chosen, _ = ports.select_engine_adapter(
            task="sft", method="qlora", accelerator="cuda"
        )
        assert chosen == "llamafactory"

        with pytest.raises(FtwError) as exc_info:
            ports.select_engine_adapter(task="grpo", method="qlora", accelerator="mps")
        assert exc_info.value.code == EXIT_CONFIG
        message = str(exc_info.value)
        for name in ("llamafactory", "unsloth_trl", "mlx"):
            assert name in message
    finally:
        ports.reset_ports(clear_wirer=True)
        ftflow._register_default_wirer()


def test_unsloth_trl_feature_problem_cc_gates_and_qat() -> None:
    assert unsloth_trl.feature_problem(compute_capability=7.5) is None
    assert unsloth_trl.feature_problem(compute_capability=8.6, fp8_rollout=True) is not None
    assert unsloth_trl.feature_problem(compute_capability=7.5, fp8_rollout=True) is not None
    assert unsloth_trl.feature_problem(compute_capability=8.9, fp8_rollout=True) is None
    assert unsloth_trl.feature_problem(compute_capability=None, fp8_rollout=True) is not None
    assert (
        unsloth_trl.feature_problem(compute_capability=float("nan"), fp8_rollout=True)
        is not None
    )
    assert (
        unsloth_trl.feature_problem(compute_capability=float("inf"), fp8_rollout=True)
        is not None
    )

    for scheme in ("nvfp4", "mxfp4"):
        assert unsloth_trl.feature_problem(compute_capability=8.9, quant_scheme=scheme) is not None
        assert unsloth_trl.feature_problem(compute_capability=None, quant_scheme=scheme) is not None
        assert (
            unsloth_trl.feature_problem(compute_capability=float("nan"), quant_scheme=scheme)
            is not None
        )
        assert (
            unsloth_trl.feature_problem(compute_capability=float("inf"), quant_scheme=scheme)
            is not None
        )
        assert unsloth_trl.feature_problem(compute_capability=10.0, quant_scheme=scheme) is None

    qat_msg = unsloth_trl.feature_problem(compute_capability=10.0, quant_scheme="qat_int4")
    assert qat_msg is not None and "torchao" in qat_msg

    assert unsloth_trl.capability_problem("accelerator", "mps") is not None
    assert unsloth_trl.capability_problem("accelerator", "cpu") is not None
    assert unsloth_trl.combination_problem({"accelerator": "mps"}) is not None
    assert unsloth_trl.combination_problem({"accelerator": "cuda"}) is None


def test_unsloth_trl_recipes_argv_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = unsloth_trl.render_recipe(
        unsloth_trl.RecipeOptions(
            model_path="Qwen/Qwen3-4B",
            task="grpo",
            method="qlora",
            quant_scheme="nvfp4",
            num_generations=8,
            beta=0.04,
            fp8_rollout=True,
            tracking={"provider": "swanlab", "project": "grpo-demo", "mode": "local"},
        )
    )
    assert recipe["loss_type"] == "dapo"
    assert recipe["fp16"] is True and recipe["bf16"] is False
    assert "fp16" in recipe["precision_note"].lower()
    assert recipe["num_generations"] == 8
    assert recipe["beta"] == 0.04
    assert recipe["fp8_rollout"] is True
    assert recipe["quant_scheme"] == "nvfp4"
    assert recipe["tracking"]["provider"] == "swanlab"

    export_cfg = unsloth_trl.render_export_recipe(
        model_path="base", adapter_path="adapter", export_dir="out"
    )
    assert export_cfg["save_method"] == "merged_16bit"

    fake_py = tmp_path / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv(unsloth_trl.ENV_BINARY, str(fake_py))
    recipe_file = tmp_path / "unsloth_trl.yaml"
    recipe_file.write_text(yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8")
    assert unsloth_trl.train_argv(tmp_path, recipe_file) == [
        str(fake_py),
        "-m",
        "trl.scripts.grpo",
        "--config",
        str(recipe_file),
    ]
    export_argv = unsloth_trl.export_command(recipe_file)
    assert export_argv == [
        str(fake_py),
        "-c",
        unsloth_trl._MERGE_EXPORT_SCRIPT,
        str(recipe_file),
    ]
    ast.parse(export_argv[2])
    symlink_export = tmp_path / "sym_export.yaml"
    symlink_export.symlink_to(recipe_file)
    with pytest.raises(FtwError) as sym_exp_err:
        unsloth_trl.export_command(symlink_export)
    assert sym_exp_err.value.code == EXIT_CONFIG
    symlink_recipe = tmp_path / "sym_unsloth.yaml"
    symlink_recipe.symlink_to(recipe_file)
    with pytest.raises(FtwError) as sym_err:
        unsloth_trl.train_argv(tmp_path, symlink_recipe)
    assert sym_err.value.code == EXIT_CONFIG

    log_text = "\n".join([
        "{'loss': 0.5, 'learning_rate': '1e-4', 'epoch': 0.5, 'grad_norm': 1.1, "
        "'tokens_per_s': 320.0, 'rewards/chosen': 1.0, 'rewards/rejected': -0.2, "
        "'rewards/margins': 1.2}",
        "{'reward': 0.85, 'reward_std': 0.12, 'kl': 0.03, 'clip_ratio': 0.05, "
        "'completion_length': 128.0}",
        "{'eval_loss': 0.41, 'epoch': 1.0}",
    ])
    log_path = tmp_path / "train.log"
    log_path.write_text(log_text, encoding="utf-8")
    rows = unsloth_trl.parse_metric_rows(log_path)
    assert len(rows) == 3
    parsed = unsloth_trl.parse_metrics(log_path)
    assert parsed["loss"] == 0.5
    assert parsed["eval_loss"] == 0.41
    assert parsed["reward"] == 0.85
    assert parsed["reward_std"] == 0.12
    assert parsed["kl"] == 0.03
    assert parsed["clip_ratio"] == 0.05
    assert parsed["completion_length"] == 128.0
    assert parsed["rewards/margins"] == 1.2
    assert parsed["steps"] == 2
    assert unsloth_trl.diagnose("torch.OutOfMemoryError: CUDA out of memory")["code"] == "OOM"


def test_mlx_dequantize_guard_vision_argv_logs_and_diagnose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export_cfg = mlx.render_export_recipe(
        model_path="mlx-community/Qwen2.5-3B-4bit",
        adapter_path="adapters",
        export_dir="fused",
    )
    assert export_cfg["dequantize"] is True

    # 文件尚不存在时仍须回退并包含 --dequantize。
    missing_recipe = tmp_path / "missing_export.yaml"
    missing_argv = mlx.export_command(missing_recipe)
    assert missing_argv[0].endswith("mlx_lm.fuse")
    assert "--dequantize" in missing_argv

    # 即使 YAML 显式写 dequantize: false，仍强制追加 --dequantize（规避 mlx-lm#654）。
    tampered = tmp_path / "tampered_export.yaml"
    tampered.write_text(
        yaml.safe_dump({**export_cfg, "dequantize": False}),
        encoding="utf-8",
    )
    tampered_argv = mlx.export_command(tampered)
    assert tampered_argv[0].endswith("mlx_lm.fuse")
    assert "--dequantize" in tampered_argv
    assert f"--model={export_cfg['model']}" in tampered_argv
    assert f"--adapter-path={export_cfg['adapter_path']}" in tampered_argv
    assert f"--save-path={export_cfg['save_path']}" in tampered_argv

    # 拒绝 --evil 选项注入、控制字符、符号链接与超大 YAML。
    evil_recipe = tmp_path / "evil_export.yaml"
    evil_recipe.write_text(
        yaml.safe_dump({**export_cfg, "model": "--evil-flag"}),
        encoding="utf-8",
    )
    with pytest.raises(FtwError) as evil_err:
        mlx.export_command(evil_recipe)
    assert evil_err.value.code == EXIT_CONFIG

    ctrl_recipe = tmp_path / "ctrl_export.yaml"
    ctrl_recipe.write_text(
        yaml.safe_dump({**export_cfg, "adapter_path": "bad\x00path"}),
        encoding="utf-8",
    )
    with pytest.raises(FtwError) as ctrl_err:
        mlx.export_command(ctrl_recipe)
    assert ctrl_err.value.code == EXIT_CONFIG

    sym_export = tmp_path / "sym_export.yaml"
    sym_export.symlink_to(tampered)
    with pytest.raises(FtwError) as sym_exp_err:
        mlx.export_command(sym_export)
    assert sym_exp_err.value.code == EXIT_CONFIG

    huge_export = tmp_path / "huge_export.yaml"
    huge_export.write_bytes(b"model: " + b"a" * (mlx.MAX_RECIPE_BYTES + 16))
    with pytest.raises(FtwError) as huge_err:
        mlx.export_command(huge_export)
    assert huge_err.value.code == EXIT_CONFIG

    train_recipe = tmp_path / "mlx_lora.yaml"
    train_recipe.write_text("model: test\n", encoding="utf-8")
    sym_train = tmp_path / "sym_mlx_lora.yaml"
    sym_train.symlink_to(train_recipe)
    with pytest.raises(FtwError) as sym_train_err:
        mlx.train_argv(tmp_path, sym_train)
    assert sym_train_err.value.code == EXIT_CONFIG
    monkeypatch.delenv(mlx.ENV_BINARY, raising=False)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: f"/opt/mlx/bin/{name}" if name in {mlx.BINARY, mlx.VLM_BINARY} else None,
    )
    text_argv = mlx.train_argv(tmp_path, train_recipe, modality="text")
    vision_argv = mlx.train_argv(tmp_path, train_recipe, modality="vision")
    assert text_argv[0] == "/opt/mlx/bin/mlx_lm.lora"
    assert vision_argv[0] == "/opt/mlx/bin/mlx_vlm.lora"

    fake_bin = tmp_path / "custom_mlx_bin"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv(mlx.ENV_BINARY, str(fake_bin))
    assert mlx.train_argv(tmp_path, train_recipe, modality="text")[0] == str(fake_bin)
    assert mlx.train_argv(tmp_path, train_recipe, modality="vision")[0] == str(fake_bin)

    mlx_log = "\n".join([
        "Using Metal device: Apple M4",
        "Iter 10: Train loss 1.234, Learning Rate 1.000e-04, It/sec 2.500, "
        "Tokens/sec 420.0, Peak mem 6.200 GB",
        "Iter 10: Val loss 1.180",
    ])
    log_path = tmp_path / "mlx.log"
    log_path.write_text(mlx_log, encoding="utf-8")
    rows = mlx.parse_metric_rows(log_path)
    assert len(rows) == 2
    assert rows[0] == {
        "step": 10,
        "loss": 1.234,
        "learning_rate": 1.0e-4,
        "tokens_per_s": 420.0,
        "peak_mem_gb": 6.2,
    }
    assert rows[1] == {"step": 10, "eval_loss": 1.18}
    summary = mlx.parse_metrics(log_path)
    assert summary["step"] == 10
    assert summary["loss"] == 1.234
    assert summary["eval_loss"] == 1.18
    assert summary["peak_mem_gb"] == 6.2
    assert summary["steps"] == 1

    assert (
        mlx.diagnose(
            "RuntimeError: [METAL] Command buffer execution failed: Insufficient Memory"
        )["code"]
        == "OOM"
    )
    assert mlx.diagnose("Out of Metal memory during eval")["code"] == "OOM"
    assert mlx.diagnose("MLX memory limit exceeded")["code"] == "OOM"
    # 良性内存统计行 + 非 OOM 异常不得误报为 OOM。
    assert mlx.diagnose("Peak MLX memory: 4.2 GB\nValueError: bad config")["code"] == "ENGINE_ERROR"
    assert mlx.diagnose("Using Metal device: Apple M4")["code"] == "ENGINE_ERROR"
    assert "unsloth_trl" in (mlx.capability_problem("task", "dpo") or "")
    assert "unsloth_trl" in (mlx.capability_problem("task", "grpo") or "")
    assert mlx.capability_problem("method", "full") is not None
    assert mlx.capability_problem("accelerator", "cuda") is not None
    assert mlx.capability_problem("accelerator", "cpu") is not None


def test_unsloth_trl_grpo_rewards_lcm_and_method_of_recipe(tmp_path: Path) -> None:
    # 1. Explicit list, built-in, relative .py:fn, dotted path, fallback, unsafe rejection.
    assert unsloth_trl._resolve_grpo_reward_funcs(
        {"reward_funcs": ["  my_reward  ", "accuracy_reward"]}
    ) == ["my_reward", "accuracy_reward"]
    assert unsloth_trl._resolve_grpo_reward_funcs(
        {"reward_funcs": ["bad name", "ok"]}
    ) == ["think_format_reward"]
    assert unsloth_trl._resolve_grpo_reward_funcs(
        {"reward_funcs": ["-bad"]}
    ) == ["think_format_reward"]
    assert unsloth_trl._resolve_grpo_reward_funcs(
        {"grader_path": "reasoning_accuracy_reward"}
    ) == ["reasoning_accuracy_reward"]
    assert unsloth_trl._resolve_grpo_reward_funcs(
        {"grader_path": "rewards/custom.py:score_fn"}
    ) == ["rewards.custom.score_fn"]
    assert unsloth_trl._resolve_grpo_reward_funcs(
        {"grader_path": "rewards/custom.py"}
    ) == ["rewards.custom.reward_func"]
    assert unsloth_trl._resolve_grpo_reward_funcs(
        {"grader_path": "pkg.mod.reward"}
    ) == ["pkg.mod.reward"]
    for unsafe in ("/abs/path.py:fn", "../escape.py:fn", "a\\b.py:fn", "a/b.py:1bad"):
        assert unsloth_trl._resolve_grpo_reward_funcs({"grader_path": unsafe}) == [
            "think_format_reward"
        ]

    # 2. RecipeOptions / render_recipe / _recipe_options_from_payload carry reward_funcs.
    rendered = yaml.safe_load(
        unsloth_trl.render_standalone_recipe(
            {
                "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct"},
                "training": {
                    "steps": [
                        {
                            "task": "grpo",
                            "method": "qlora",
                            "grpo": {"reward_funcs": ["accuracy_reward"]},
                        }
                    ]
                },
            }
        )
    )
    assert rendered["reward_funcs"] == ["accuracy_reward"]

    # 3. LCM divisibility rounding for generation_batch_size.
    prepared = unsloth_trl.prepare_run_recipe(
        {
            "model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
            "output_dir": "out",
            "task": "grpo",
            "method": "qlora",
            "num_generations": 6,
            "hyperparameters": {"batch_size": 4, "grad_accum": 1},
        },
        project_dir=tmp_path,
    )
    assert prepared["reward_funcs"] == ["think_format_reward"]
    assert prepared["generation_batch_size"] == 12

    already_divisible = unsloth_trl.prepare_run_recipe(
        {
            "model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
            "output_dir": "out",
            "task": "grpo",
            "method": "qlora",
            "num_generations": 4,
            "hyperparameters": {"batch_size": 2, "grad_accum": 2},
        },
        project_dir=tmp_path,
    )
    assert "generation_batch_size" not in already_divisible

    explicit_gbs = unsloth_trl.prepare_run_recipe(
        {
            "model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
            "output_dir": "out",
            "task": "grpo",
            "method": "qlora",
            "num_generations": 6,
            "generation_batch_size": 18,
            "hyperparameters": {"batch_size": 3, "grad_accum": 1},
        },
        project_dir=tmp_path,
    )
    assert explicit_gbs["generation_batch_size"] == 18

    explicit_spg = unsloth_trl.prepare_run_recipe(
        {
            "model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
            "output_dir": "out",
            "task": "grpo",
            "method": "qlora",
            "num_generations": 6,
            "steps_per_generation": 4,
            "hyperparameters": {"batch_size": 3, "grad_accum": 1},
        },
        project_dir=tmp_path,
    )
    assert explicit_spg["steps_per_generation"] == 4
    assert "generation_batch_size" not in explicit_spg

    # 4. method_of_recipe priority: load_in_4bit/quantization_bit > method/finetuning_type.
    assert unsloth_trl.method_of_recipe({"method": "lora", "load_in_4bit": True}) == "qlora"
    assert unsloth_trl.method_of_recipe({"finetuning_type": "lora", "quantization_bit": 4}) == (
        "qlora"
    )
    assert unsloth_trl.method_of_recipe({"finetuning_type": "full"}) == "full"
    assert unsloth_trl.method_of_recipe({"finetuning_type": "lora"}) == "lora"

