"""Track W8-2 多引擎独立工程生成与 G1–G6 契约验收测试。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.adapters import llamafactory, mlx, unsloth_trl
from ftflow.core import generator, hardware, selector, verify
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.spec import Project
from ftflow.core.workspace import init_workspace, new_project


def _make_project(
    tmp_path: Path,
    name: str,
    *,
    model: dict[str, Any] | None = None,
    steps: list[dict[str, Any]],
    hyperparameters: dict[str, Any] | None = None,
) -> Path:
    root = tmp_path / name
    init_workspace(root, "ws")
    project_dir = new_project(root, name, "多引擎独立工程验证", None)
    spec_data: dict[str, Any] = {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": name, "goal": "多引擎独立工程验证"},
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": "datasets/raw/data.jsonl"}],
            "pipeline": [{"id": "inspect"}, {"id": "split"}],
        },
        "model": model or {"id": "Qwen/Qwen2.5-0.5B-Instruct", "source": "modelscope"},
        "training": {
            "steps": steps,
            "hyperparameters": hyperparameters or {"batch_size": 1, "lr": 1.0e-4, "epochs": 1},
        },
    }
    project = Project.model_validate(spec_data)
    (project_dir / "project.yaml").write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    default_recipe = project_dir / "recipes" / "llamafactory_sft.yaml"
    if default_recipe.exists():
        default_recipe.unlink()
    generator.generate_files(project_dir, project)
    return project_dir


def _run_train_dry_run(project_dir: Path) -> str:
    completed = subprocess.run(
        [sys.executable, "train/train.py", "--dry-run"],
        cwd=project_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    return completed.stdout.strip()


def _assert_g1_g6_pass(project_dir: Path) -> None:
    issues = verify.verify_project(project_dir)
    errors = [issue for issue in issues if issue.is_error]
    assert not errors, [f"{err.check}: {err.message}" for err in errors]


def _train_segment_lines(project_dir: Path) -> list[str]:
    text = (project_dir / "requirements.txt").read_text(encoding="utf-8")
    segments, problems = verify._parse_requirements(text)
    assert problems == []
    return dict(segments)["train"]


def test_default_llamafactory_standalone_backward_compatible(tmp_path: Path) -> None:
    """默认 llamafactory 保持 lock 无 package 字段、5 行 train 依赖与旧命令输出。"""
    project_dir = _make_project(
        tmp_path,
        "lf-sft",
        steps=[{"task": "sft", "method": "lora", "backend": "llamafactory"}],
    )
    _assert_g1_g6_pass(project_dir)
    assert (project_dir / "recipes" / "llamafactory_sft.yaml").is_file()
    lock = yaml.safe_load((project_dir / "ftflow.lock").read_text(encoding="utf-8"))
    assert lock["engine"] == {"name": "llamafactory", "version": "0.9.5"}
    assert "package" not in lock["engine"]
    assert _train_segment_lines(project_dir) == [
        "llamafactory==0.9.5",
        "torch==2.15.0",
        "transformers==5.6.0",
        "peft==0.18.1",
        'bitsandbytes==0.51.0; sys_platform == "linux"',
    ]
    out = _run_train_dry_run(project_dir)
    assert "llamafactory-cli train train/recipe.yaml" in out


def test_unsloth_trl_sft_grpo_and_multistep_standalone(tmp_path: Path) -> None:
    """unsloth_trl SFT、GRPO-DAPO 与 sft->grpo 多步均通过 G1–G6 与干跑命令验证。"""
    sft_dir = _make_project(
        tmp_path,
        "trl-sft",
        steps=[{"task": "sft", "method": "qlora", "backend": "unsloth_trl"}],
    )
    _assert_g1_g6_pass(sft_dir)
    assert (sft_dir / "recipes" / "unsloth_trl.yaml").is_file()
    assert not (sft_dir / "recipes" / "llamafactory_sft.yaml").exists()
    sft_lock = yaml.safe_load((sft_dir / "ftflow.lock").read_text(encoding="utf-8"))
    assert sft_lock["engine"] == {"name": "unsloth_trl", "version": "1.20.0", "package": "trl"}
    assert "trl==1.20.0" in _train_segment_lines(sft_dir)
    assert "peft==0.22.0" in _train_segment_lines(sft_dir)
    assert 'unsloth==2026.12.18; sys_platform == "linux"' in _train_segment_lines(sft_dir)
    assert " -m trl.scripts.sft --config train/recipe.yaml" in _run_train_dry_run(sft_dir)

    grpo_dir = _make_project(
        tmp_path,
        "trl-grpo",
        steps=[
            {
                "task": "grpo",
                "method": "qlora",
                "backend": "unsloth_trl",
                "grpo": {"loss_type": "dapo", "num_generations": 8},
            }
        ],
    )
    _assert_g1_g6_pass(grpo_dir)
    grpo_recipe = yaml.safe_load((grpo_dir / "recipes" / "unsloth_trl.yaml").read_text("utf-8"))
    assert grpo_recipe["loss_type"] == "dapo"
    assert grpo_recipe["fp16"] is True
    assert " -m trl.scripts.grpo --config train/recipe.yaml" in _run_train_dry_run(grpo_dir)

    multi_dir = _make_project(
        tmp_path,
        "trl-multi",
        steps=[
            {"task": "sft", "method": "qlora", "backend": "unsloth_trl"},
            {"task": "grpo", "method": "qlora", "backend": "unsloth_trl"},
        ],
    )
    _assert_g1_g6_pass(multi_dir)
    pipeline = yaml.safe_load((multi_dir / "recipes" / "pipeline_steps.yaml").read_text("utf-8"))
    assert [step["task"] for step in pipeline["steps"]] == ["sft", "grpo"]
    assert " -m trl.scripts.sft --config train/recipe.yaml" in _run_train_dry_run(multi_dir)


def test_mlx_text_and_vision_standalone(tmp_path: Path) -> None:
    """mlx text LoRA 与 vision VLM 生成 model: 配方、复合 PEP 508 标记并通过 G1–G6。"""
    marker = 'sys_platform == "darwin" and platform_machine == "arm64"'
    text_dir = _make_project(
        tmp_path,
        "mlx-text",
        steps=[{"task": "sft", "method": "lora", "backend": "mlx"}],
    )
    _assert_g1_g6_pass(text_dir)
    assert (text_dir / "recipes" / "mlx_lora.yaml").is_file()
    assert not (text_dir / "recipes" / "llamafactory_sft.yaml").exists()
    text_lock = yaml.safe_load((text_dir / "ftflow.lock").read_text(encoding="utf-8"))
    assert text_lock["engine"] == {"name": "mlx", "version": "0.33.0"}
    assert "package" not in text_lock["engine"]
    text_reqs = _train_segment_lines(text_dir)
    assert text_reqs == [
        f"mlx==0.33.0; {marker}",
        f"mlx-lm==0.32.2; {marker}",
        "torch==2.15.0",
        "transformers==5.6.0",
        "peft==0.18.1",
    ]
    text_recipe = yaml.safe_load((text_dir / "recipes" / "mlx_lora.yaml").read_text("utf-8"))
    assert text_recipe["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert text_recipe["data"] == "datasets/validated"
    assert "modality" not in text_recipe
    assert "mlx_lm.lora --config train/recipe.yaml" in _run_train_dry_run(text_dir)

    vl_dir = _make_project(
        tmp_path,
        "mlx-vlm",
        model={"id": "Qwen/Qwen3-VL-4B-Instruct", "source": "modelscope", "modality": "vision"},
        steps=[{"task": "sft", "method": "qlora", "backend": "mlx"}],
    )
    _assert_g1_g6_pass(vl_dir)
    vl_reqs = _train_segment_lines(vl_dir)
    assert f"mlx-vlm==0.8.6; {marker}" in vl_reqs
    vl_recipe = yaml.safe_load((vl_dir / "recipes" / "mlx_lora.yaml").read_text("utf-8"))
    assert vl_recipe["model"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert vl_recipe["data"] == "datasets/validated"
    assert vl_recipe["quantize"] is True
    assert vl_recipe["modality"] == "vision"
    assert "mlx_vlm.lora --config train/recipe.yaml" in _run_train_dry_run(vl_dir)


def test_adapter_version_status_and_install_alignment(monkeypatch: Any) -> None:
    """unsloth_trl 对齐 trl、mlx 对齐 mlx 的版本探测与钉死安装命令。"""
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        ver = "1.20.0" if "import trl;" in cmd[-1] else "0.33.0"
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{ver}\n", stderr="")

    monkeypatch.setattr(unsloth_trl, "_resolve_binary", lambda: "/venv/bin/python")
    monkeypatch.setattr(unsloth_trl.subprocess, "run", _fake_run)
    monkeypatch.setattr(mlx, "_engine_python", lambda: "/mlx/bin/python")
    monkeypatch.setattr(mlx, "engine_present", lambda: True)
    monkeypatch.setattr(mlx.subprocess, "run", _fake_run)

    assert unsloth_trl.version_status("unsloth_trl", "1.20.0")[0] == "ok"
    assert unsloth_trl.version_status("unsloth_trl", "1.19.0")[0] == "mismatch"
    assert "trl==1.20.0 unsloth==2026.12.18" in unsloth_trl.install_command("1.20.0")
    assert mlx.version_status("mlx", "0.33.0")[0] == "ok"
    assert mlx.version_status("mlx", "0.32.0")[0] == "mismatch"
    assert "mlx==0.33.0 mlx-lm==0.32.2" in mlx.install_command("0.33.0")
    assert any("import trl;" in cmd[-1] for cmd in seen_cmds)
    assert any("import mlx;" in cmd[-1] for cmd in seen_cmds)


def test_apply_recommendation_and_visual_config_sync_active_recipes(tmp_path: Path) -> None:
    """apply_recommendation 与 apply_visual_config 均同步各引擎真实活动配方文件。"""
    trl_dir = _make_project(
        tmp_path, "trl-sync", steps=[{"task": "sft", "method": "qlora", "backend": "unsloth_trl"}]
    )
    mlx_dir = _make_project(
        tmp_path, "mlx-sync", steps=[{"task": "sft", "method": "lora", "backend": "mlx"}]
    )
    trl_root, mlx_root = trl_dir.parents[1], mlx_dir.parents[1]
    cuda = hardware.HardwareProfile(target="gpu", accelerator="cuda", vram_total_mib=24576)
    rec = selector.recommend(selector.SelectorBrief(task="sft", backend="unsloth_trl"), cuda)
    generator.apply_recommendation(trl_dir, rec.choices[0], "gpu")
    for rel in ("train/recipe.yaml", "recipes/unsloth_trl.yaml"):
        loaded = yaml.safe_load((trl_dir / rel).read_text(encoding="utf-8"))
        assert loaded["model_name_or_path"] == rec.choices[0].model
    patch = generator.VisualConfigPatch(lr=5.0e-5, batch_size=2)
    generator.apply_visual_config(trl_root, "trl-sync", patch)
    generator.apply_visual_config(mlx_root, "mlx-sync", patch)
    trl_r = yaml.safe_load((trl_dir / "recipes" / "unsloth_trl.yaml").read_text("utf-8"))
    mlx_r = yaml.safe_load((mlx_dir / "recipes" / "mlx_lora.yaml").read_text("utf-8"))
    assert trl_r["hyperparameters"]["lr"] == 5.0e-5
    assert trl_r["hyperparameters"]["batch_size"] == 2
    assert mlx_r["learning_rate"] == 5.0e-5
    assert mlx_r["batch_size"] == 2
    assert not (trl_dir / "recipes" / "llamafactory_sft.yaml").exists()
    assert not (mlx_dir / "recipes" / "llamafactory_sft.yaml").exists()


def test_eval_and_serve_load_mlx_model_key(tmp_path: Path) -> None:
    """生成的 eval.py 与 serve/app.py 均兼容 MLX 的 model: 键（不退出 2）。"""
    mlx_dir = _make_project(
        tmp_path, "mlx-load", steps=[{"task": "sft", "method": "lora", "backend": "mlx"}]
    )
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    (stub_dir / "torch.py").write_text(
        "class _C:\n @staticmethod\n def is_available(): return False\n"
        "class _B:\n mps=_C()\n"
        "cuda=_C()\nbackends=_B()\nfloat32='f32'\nfloat16='f16'\nbfloat16='bf16'\n"
        "class OutOfMemoryError(RuntimeError): pass\n",
        encoding="utf-8",
    )
    (stub_dir / "peft.py").write_text(
        "class PeftModel:\n @staticmethod\n def from_pretrained(m, p): return m\n",
        encoding="utf-8",
    )
    (stub_dir / "transformers.py").write_text(
        "class _M:\n def to(self, d): return self\n"
        "class AutoTokenizer:\n @staticmethod\n def from_pretrained(*a, **kw): return object()\n"
        "class AutoModelForCausalLM:\n"
        " @staticmethod\n def from_pretrained(*a, **kw): return _M()\n",
        encoding="utf-8",
    )
    probe = (
        f"import importlib.util, sys; sys.path.insert(0, {str(stub_dir)!r}); "
        "import eval as ev; r, m = ev._load_recipe(); assert m == 'Qwen/Qwen2.5-0.5B-Instruct', m; "
        "spec = importlib.util.spec_from_file_location('srv', 'serve/app.py'); "
        "srv = importlib.util.module_from_spec(spec); spec.loader.exec_module(srv); "
        "sm, _ = srv.load(); assert sm == 'Qwen/Qwen2.5-0.5B-Instruct', sm"
    )
    res = subprocess.run([sys.executable, "-c", probe], cwd=mlx_dir, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout


def test_negative_task_gating_dpo_isolation_and_mlx_none_guards() -> None:
    """拒绝非法/越界任务；dpo 不串入 grpo 键；mlx 配方容忍显式 None 超参。"""
    for fn, bad_task in (
        (unsloth_trl.standalone_train_spec, "--bad"),
        (mlx.standalone_train_spec, "dpo"),
        (mlx.standalone_train_spec, "--bad"),
        (llamafactory.standalone_train_spec, "grpo"),
        (llamafactory.standalone_train_spec, "--bad"),
    ):
        try:
            fn(task=bad_task)
        except FtwError as exc:
            assert exc.code == EXIT_CONFIG
        else:
            raise AssertionError(f"expected EXIT_CONFIG for {fn.__name__}({bad_task!r})")

    dpo_yaml = unsloth_trl.render_standalone_recipe({
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct", "modality": "text"},
        "training": {
            "steps": [{
                "task": "dpo",
                "method": "lora",
                "grpo": {"num_generations": 16, "fp8_rollout": True, "grader_path": "g.py"},
            }]
        },
    })
    dpo_recipe = yaml.safe_load(dpo_yaml)
    assert dpo_recipe["loss_type"] == "sigmoid" and dpo_recipe["beta"] == 0.1
    assert "num_generations" not in dpo_recipe and "fp8_rollout" not in dpo_recipe

    mlx_recipe = yaml.safe_load(mlx.render_standalone_recipe({
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct", "modality": "text"},
        "training": {
            "steps": [{"task": "sft", "method": "lora", "lora": {"rank": None, "alpha": None}}],
            "hyperparameters": {"batch_size": None, "lr": None},
        },
    }))
    assert mlx_recipe["batch_size"] == 1 and mlx_recipe["learning_rate"] == 1.0e-4
    assert mlx_recipe["lora_parameters"]["rank"] == 16


def test_verify_hardening_negative_cases(tmp_path: Path, monkeypatch: Any) -> None:
    """verify 覆盖包名归一化、空白 package 回退、深度括号标记、软链配方与非字符串 model。"""
    assert verify._lock_engine_issues(
        {"name": "my-pkg", "package": "   ", "version": "1.0.0"},
        {"my-pkg": "1.0.0"},
    ) == []
    assert verify._lock_engine_issues(
        {"name": "x", "package": "My_Pkg", "version": "1.0.0"},
        {verify._normalize_package_name("My.Pkg"): "1.0.0"},
    ) == []
    assert verify._lock_engine_issues(
        {"name": "x", "package": "trl", "version": "1.20.0"}, {"other": "1.0.0"}
    )
    assert verify._lock_engine_issues(
        {"name": "x", "package": "trl", "version": "1.20.0"}, {"trl": "1.19.0"}
    )
    assert verify._valid_marker("(" * 100 + 'sys_platform == "linux"' + ")" * 100) is False
    assert verify._is_safe_recipe_relpath("../evil.yaml") is False

    project_dir = _make_project(
        tmp_path, "ver-neg", steps=[{"task": "sft", "method": "lora", "backend": "mlx"}]
    )
    recipe_path = project_dir / "recipes" / "mlx_lora.yaml"
    recipe_path.write_text("model: 123\n", encoding="utf-8")
    assert verify._recipe_issues(project_dir)

    outside = tmp_path / "ext.yaml"
    outside.write_text("model: Qwen/Qwen2.5-0.5B-Instruct\n", encoding="utf-8")
    recipe_path.unlink()
    recipe_path.symlink_to(outside)
    assert any("非法" in issue.message or "符号链接" in issue.message
               for issue in verify._recipe_issues(project_dir))

    monkeypatch.setattr(mlx, "RECIPE_PATH", "../evil.yaml")
    assert verify._active_recipe_relpath(project_dir) == verify.RECIPE_PATH


def test_unsloth_trl_prepare_run_recipe_and_runner_dispatch(tmp_path: Path) -> None:
    """prepare_run_recipe 输出扁平 dict，runner 自动选 unsloth_trl 配方与 scripts 入口。"""
    from ftflow.core import runner

    proj_dir = _make_project(
        tmp_path, "trl-prep", steps=[{"task": "sft", "method": "qlora", "backend": "unsloth_trl"}]
    )
    # 无 processed 目录时回退 datasets/validated
    base_recipe = {
        "backend": "unsloth_trl",
        "model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
        "task": "sft",
        "method": "qlora",
        "modality": "text",
        "quant_scheme": "nf4",
        "load_in_4bit": True,
        "bf16": True,
        "fp16": False,
        "qat_enabled": False,
        "qat_backend": "torchao",
        "lora": {"rank": 8, "alpha": 16, "target_modules": "all_linear"},
        "hyperparameters": {
            "batch_size": 2,
            "grad_accum": 4,
            "lr": "2e-4",
            "epochs": 1,
            "max_steps": 5,
            "cutoff_len": 512,
        },
        "tracking": {"provider": "swanlab"},
        "precision_note": "drop-me",
        "fp8_rollout": False,
        "grader_path": "g.py",
    }
    fallback_out = unsloth_trl.prepare_run_recipe(
        {**base_recipe, "output_dir": "artifacts/adapters/exp-001"}, project_dir=proj_dir
    )
    assert fallback_out["dataset_name"] == "datasets/validated"
    assert fallback_out["lora_target_modules"] == "all-linear"
    assert fallback_out["use_peft"] is True
    assert fallback_out["lora_r"] == 8
    assert fallback_out["lora_alpha"] == 16
    assert fallback_out["load_in_4bit"] is True
    assert fallback_out["per_device_train_batch_size"] == 2
    assert fallback_out["gradient_accumulation_steps"] == 4
    assert fallback_out["learning_rate"] == pytest.approx(2e-4)
    assert fallback_out["num_train_epochs"] == 1
    assert fallback_out["max_steps"] == 5
    assert fallback_out["max_length"] == 512
    assert fallback_out["logging_steps"] == 1
    assert fallback_out["report_to"] == "swanlab"
    for stripped_key in (
        "backend",
        "task",
        "method",
        "modality",
        "quant_scheme",
        "qat_enabled",
        "qat_backend",
        "lora",
        "hyperparameters",
        "tracking",
        "fp8_rollout",
        "precision_note",
        "grader_path",
    ):
        assert stripped_key not in fallback_out

    # 多个 processed 版本选择数值最大且含 train.jsonl 的版本
    for ver, with_train in (("v001", True), ("v002", True), ("v10", True), ("v99", False)):
        d = proj_dir / "datasets" / "processed" / ver
        d.mkdir(parents=True)
        if with_train:
            (d / "train.jsonl").write_text("{}\n", encoding="utf-8")
    run_dir = proj_dir / "experiments" / "exp-001"
    run_dir.mkdir(parents=True)
    written = runner.write_run_recipe(proj_dir, run_dir, runner.RunOptions(remote=True))
    parsed = yaml.safe_load(written.read_text(encoding="utf-8"))
    assert parsed["dataset_name"] == "datasets/processed/v10"
    assert parsed["output_dir"] == "artifacts/adapters/exp-001"
    assert "backend" not in parsed
    assert "task" not in parsed

    # DPO 与 GRPO 任务字段透传，且无 task 的 run recipe 仍回退工程配方识别脚本入口
    dpo_out = unsloth_trl.prepare_run_recipe(
        {
            **base_recipe,
            "task": "dpo",
            "output_dir": "out",
            "loss_type": "sigmoid",
            "beta": 0.1,
            "tracking": {"provider": "none"},
        },
        project_dir=proj_dir,
    )
    assert dpo_out["loss_type"] == "sigmoid"
    assert dpo_out["beta"] == 0.1
    assert "max_length" not in dpo_out
    assert dpo_out["report_to"] == "none"

    grpo_proj = _make_project(
        tmp_path,
        "trl-grpo-argv",
        steps=[
            {
                "task": "grpo",
                "method": "qlora",
                "backend": "unsloth_trl",
                "grpo": {"loss_type": "dapo", "num_generations": 8},
            }
        ],
    )
    grpo_run = grpo_proj / "experiments" / "exp-002"
    grpo_run.mkdir(parents=True)
    grpo_recipe_file = runner.write_run_recipe(grpo_proj, grpo_run, runner.RunOptions(remote=True))
    grpo_parsed = yaml.safe_load(grpo_recipe_file.read_text(encoding="utf-8"))
    assert grpo_parsed["loss_type"] == "dapo"
    assert grpo_parsed["num_generations"] == 8
    argv = unsloth_trl.train_argv(grpo_proj, grpo_recipe_file)
    assert argv[1:5] == ["-m", "trl.scripts.grpo", "--config", str(grpo_recipe_file)]


def test_generated_train_py_modelscope_override_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train.py --dry-run 不触发预下载；实跑在 USE_MODELSCOPE_HUB=1 时追加本地快照路径。"""
    import importlib.util
    import subprocess
    import sys
    import types

    proj_dir = _make_project(
        tmp_path, "trl-ms", steps=[{"task": "sft", "method": "qlora", "backend": "unsloth_trl"}]
    )
    train_py = proj_dir / "train" / "train.py"
    recipe_file = proj_dir / "train" / "recipe.yaml"
    recipe_file.write_text(
        "model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct\ndataset_name: datasets/validated\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("gen_train_ms", train_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    local_snap = str(tmp_path / "cached-qwen")
    dl_calls: list[str] = []
    fake_ms = types.ModuleType("modelscope")

    def fake_download(model_id: str) -> str:
        dl_calls.append(model_id)
        return local_snap

    fake_ms.snapshot_download = fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modelscope", fake_ms)
    monkeypatch.setenv("USE_MODELSCOPE_HUB", "1")
    monkeypatch.setattr(mod, "engine_available", lambda _b: True)

    seen_argv: list[list[str]] = []

    def fake_run(argv: list[str], cwd: Path, check: bool = False) -> types.SimpleNamespace:
        seen_argv.append(list(argv))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["train.py", "--dry-run"])
    assert mod.main() == 0
    assert dl_calls == []
    assert seen_argv == []

    monkeypatch.setattr(sys, "argv", ["train.py"])
    assert mod.main() == 0
    assert dl_calls == ["Qwen/Qwen2.5-0.5B-Instruct"]
    assert seen_argv[0][-2:] == ["--model_name_or_path", local_snap]
    assert seen_argv[0][1:4] == ["-m", "trl.scripts.sft", "--config"]


def test_unsloth_trl_method_overrides_and_dataset_sort_priority(tmp_path: Path) -> None:
    """_apply_method 覆盖生效，且数字版本 v010 优先级高于 v002 与非数字 vtmp。"""
    from ftflow.core import runner

    qlora_proj = _make_project(
        tmp_path, "trl-ov-q", steps=[{"task": "sft", "method": "qlora", "backend": "unsloth_trl"}]
    )
    for name in ("v002", "v010", "vtmp"):
        ds = qlora_proj / "datasets" / "processed" / name
        ds.mkdir(parents=True)
        (ds / "train.jsonl").write_text("{}\n", encoding="utf-8")
    assert unsloth_trl._latest_processed_dataset_dir(qlora_proj) == "datasets/processed/v010"

    run_lora = qlora_proj / "experiments" / "exp-lora"
    run_lora.mkdir(parents=True)
    lora_cfg = yaml.safe_load(
        runner.write_run_recipe(
            qlora_proj, run_lora, runner.RunOptions(remote=True, method="lora")
        ).read_text(encoding="utf-8")
    )
    assert lora_cfg["load_in_4bit"] is False
    assert lora_cfg["use_peft"] is True

    run_full = qlora_proj / "experiments" / "exp-full"
    run_full.mkdir(parents=True)
    full_cfg = yaml.safe_load(
        runner.write_run_recipe(
            qlora_proj, run_full, runner.RunOptions(remote=True, method="full")
        ).read_text(encoding="utf-8")
    )
    assert full_cfg["load_in_4bit"] is False
    assert "use_peft" not in full_cfg

    lora_proj = _make_project(
        tmp_path, "trl-ov-l", steps=[{"task": "sft", "method": "lora", "backend": "unsloth_trl"}]
    )
    run_qlora = lora_proj / "experiments" / "exp-qlora"
    run_qlora.mkdir(parents=True)
    qlora_cfg = yaml.safe_load(
        runner.write_run_recipe(
            lora_proj, run_qlora, runner.RunOptions(remote=True, method="qlora")
        ).read_text(encoding="utf-8")
    )
    assert qlora_cfg["load_in_4bit"] is True
    assert qlora_cfg["use_peft"] is True


def test_dataset_unicode_symlink_train_parser_and_runtime_multi_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import types

    proj_dir = _make_project(
        tmp_path, "trl-rt", steps=[{"task": "sft", "method": "qlora", "backend": "unsloth_trl"}]
    )
    # 1. _latest_processed_dataset_dir rejects symlinked train.jsonl and ranks ASCII > Unicode.
    proc = proj_dir / "datasets" / "processed"
    v_ok = proc / "v002"
    v_ok.mkdir(parents=True)
    (v_ok / "train.jsonl").write_text("{}\n", encoding="utf-8")
    v_uni = proc / "v٢٠"
    v_uni.mkdir(parents=True)
    (v_uni / "train.jsonl").write_text("{}\n", encoding="utf-8")
    outside = tmp_path / "outside.jsonl"
    outside.write_text("{}\n", encoding="utf-8")
    v_sym = proc / "v999"
    v_sym.mkdir(parents=True)
    (v_sym / "train.jsonl").symlink_to(outside)
    assert unsloth_trl._latest_processed_dataset_dir(proj_dir) == "datasets/processed/v002"

    # 2. train.py.tpl parser ignores indented lines, strips inline comments, rejects leading '-'.
    t_spec = importlib.util.spec_from_file_location(
        "gen_train_sec", proj_dir / "train" / "train.py"
    )
    assert t_spec is not None and t_spec.loader is not None
    t_mod = importlib.util.module_from_spec(t_spec)
    t_spec.loader.exec_module(t_mod)

    recipe_a = tmp_path / "r_a.yaml"
    recipe_a.write_text(
        "nested:\n  model_name_or_path: fake/nested\n"
        "model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct # comment\n",
        encoding="utf-8",
    )
    assert t_mod._extract_model_name_or_path(recipe_a) == "Qwen/Qwen2.5-0.5B-Instruct"

    recipe_dash = tmp_path / "r_dash.yaml"
    recipe_dash.write_text("model_name_or_path: '--malicious/flag'\n", encoding="utf-8")
    assert t_mod._extract_model_name_or_path(recipe_dash) is None

    fake_ms = types.ModuleType("modelscope")
    fake_ms.snapshot_download = lambda _mid: "--evil-path"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modelscope", fake_ms)
    monkeypatch.setenv("USE_MODELSCOPE_HUB", "1")
    assert t_mod._maybe_resolve_modelscope_model(recipe_a) is None

    # 3. _runtime.py.tpl multi-engine resolve_recipe, load_in_4bit, and ModelScope fallback.
    r_spec = importlib.util.spec_from_file_location("gen_rt_multi", proj_dir / "_runtime.py")
    assert r_spec is not None and r_spec.loader is not None
    r_mod = importlib.util.module_from_spec(r_spec)
    r_spec.loader.exec_module(r_mod)

    assert r_mod.resolve_recipe(proj_dir) == proj_dir / "train" / "recipe.yaml"
    (proj_dir / "train" / "recipe.yaml").unlink()
    assert r_mod.resolve_recipe(proj_dir) == proj_dir / "recipes" / "unsloth_trl.yaml"
    # Symlinked primary recipe is skipped cleanly.
    sym_primary = proj_dir / "train" / "recipe.yaml"
    sym_primary.symlink_to(recipe_a)
    assert r_mod.resolve_recipe(proj_dir) == proj_dir / "recipes" / "unsloth_trl.yaml"
    mlx_dir = _make_project(
        tmp_path, "mlx-rt", steps=[{"task": "sft", "method": "lora", "backend": "mlx"}]
    )
    (mlx_dir / "train" / "recipe.yaml").unlink()
    assert r_mod.resolve_recipe(mlx_dir) == mlx_dir / "recipes" / "mlx_lora.yaml"

    fake_bnb = types.ModuleType("transformers")

    class _FakeBnbConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_bnb.BitsAndBytesConfig = _FakeBnbConfig  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_bnb)
    monkeypatch.setattr(r_mod.importlib.util, "find_spec", lambda _n: object())
    qc = r_mod.load_quant_config("cuda", {"load_in_4bit": True}, "fp16")
    assert isinstance(qc, _FakeBnbConfig)
    assert qc.kwargs["load_in_4bit"] is True
    assert r_mod.load_quant_config("cpu", {"load_in_4bit": True}, "fp32") is None

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "ms"))
    uncached_id = "org-fake/uncached-w26-model"
    good_snap = str(tmp_path / "ms-snap")
    fake_ms.snapshot_download = lambda _mid: good_snap  # type: ignore[attr-defined]
    assert r_mod.resolve_model_path(uncached_id, proj_dir) == good_snap

    def _boom(_mid: str) -> str:
        raise RuntimeError("offline")

    fake_ms.snapshot_download = _boom  # type: ignore[attr-defined]
    assert r_mod.resolve_model_path(uncached_id, proj_dir) == uncached_id



