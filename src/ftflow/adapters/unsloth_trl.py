"""Unsloth + TRL 适配器：仅生成配方与拼装固定 CLI 命令，不 import 引擎（ADR-0035）。

面向 CUDA 单机/云卡（SFT/DPO/GRPO-DAPO、FP8 RL、NVFP4/MXFP4、TorchAO QAT 与 VLM）。
控制面严格零 `unsloth`/`trl` 包导入（AGENTS §3.3 #3）：所有探测与执行均通过目标解释器子进程完成。
"""

from __future__ import annotations

import ast
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import platform_ops, ports
from ftflow.core.errors import EXIT_CONFIG, FtwError

KIND = "unsloth_trl"
RECIPE_PATH = "recipes/unsloth_trl.yaml"
BINARY = "python"
ENV_BINARY = "FTFLOW_UNSLOTH_PYTHON"
QLORA_PACKAGE = "unsloth"
TRL_PACKAGE = "trl"
QAT_PACKAGE = "torchao"
ENGINE_PACKAGE = TRL_PACKAGE
ENGINE_VERSION = "1.20.0"
UNSLOTH_VERSION = "2026.12.18"
ENGINE_LABEL = "Unsloth + TRL"
TRAIN_ENV_VARS: tuple[str, ...] = (ENV_BINARY, "UNSLOTH_PYTHON_BIN")
TRAIN_REQUIREMENTS: tuple[str, ...] = (
    f"{ENGINE_PACKAGE}=={ENGINE_VERSION}",
    f'{QLORA_PACKAGE}=={UNSLOTH_VERSION}; sys_platform == "linux"',
    "torch==2.15.0",
    "transformers==5.6.0",
    "peft==0.22.0",
    'bitsandbytes==0.51.0; sys_platform == "linux"',
)

VERSION_TIMEOUT_S = 10
MODULE_CHECK_TIMEOUT_S = 30
PROBE_TIMEOUT_S = 20
MAX_RECIPE_BYTES = 1024 * 1024

DEFAULT_EXPORT_TEMPLATE = "qwen"
DEFAULT_EXPORT_METHOD = "merged_16bit"
DEFAULT_GRPO_LOSS_TYPE = "dapo"
DEFAULT_DPO_LOSS_TYPE = "sigmoid"
DEFAULT_NUM_GENERATIONS = 8
DEFAULT_GRPO_BETA = 0.04
DEFAULT_DPO_BETA = 0.1
DEFAULT_MAX_COMPLETION_LENGTH = 512

FP8_MIN_COMPUTE_CAPABILITY = 8.9
FP4_MIN_COMPUTE_CAPABILITY = 10.0
FP16_RL_NOTE = (
    "GRPO 默认采用 fp16 而非 bf16，以缓解 bf16 7-bit 尾数导致的训练-推理 logprobs 失配（ADR-0035）"
)

METRIC_KEYS = (
    "loss",
    "eval_loss",
    "learning_rate",
    "epoch",
    "grad_norm",
    "tokens_per_s",
    "rewards/chosen",
    "rewards/rejected",
    "rewards/margins",
    "reward",
    "reward_std",
    "kl",
    "clip_ratio",
    "completion_length",
)
_STEP_TRIGGER_KEYS = ("loss", "eval_loss", "reward", "rewards/chosen", "rewards/margins")
_TRAIN_ROW_KEYS = ("loss", "reward", "rewards/chosen", "rewards/margins")
ERROR_MARKERS = ("Traceback (most recent call last)", "Error:", "error:", "Exception:")
OOM_MARKERS = (
    "CUDA out of memory",
    "OutOfMemoryError",
    "out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
)
_ALLOWED_TRL_TASKS = ("sft", "dpo", "grpo")
_FP4_QUANT_SCHEMES = ("nvfp4", "mxfp4")
_BUILTIN_GRPO_REWARDS = frozenset(
    {
        "accuracy_reward",
        "reasoning_accuracy_reward",
        "think_format_reward",
        "get_soft_overlong_punishment",
    }
)
_MERGE_EXPORT_SCRIPT = (
    "import importlib, os, sys, yaml\n"
    "from pathlib import Path\n"
    "import torch\n"
    "from peft import PeftModel\n"
    "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
    "cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding='utf-8')) or {}\n"
    "model_id = str(cfg.get('model_name_or_path') or '').strip()\n"
    "adapter_dir = str(cfg.get('adapter_name_or_path') or '').strip()\n"
    "export_dir = str(cfg.get('export_dir') or '').strip()\n"
    "if not model_id or model_id.startswith('-'):\n"
    "    raise SystemExit('invalid model_name_or_path')\n"
    "if not adapter_dir or adapter_dir.startswith('-'):\n"
    "    raise SystemExit('invalid adapter_name_or_path')\n"
    "if not export_dir or export_dir.startswith('-'):\n"
    "    raise SystemExit('invalid export_dir')\n"
    "if (\n"
    "    os.environ.get('USE_MODELSCOPE_HUB') == '1'\n"
    "    and '/' in model_id\n"
    "    and not Path(model_id).exists()\n"
    "):\n"
    "    ms = importlib.import_module('modelscope')\n"
    "    model_id = str(ms.snapshot_download(model_id))\n"
    "try:\n"
    "    base = AutoModelForCausalLM.from_pretrained(\n"
    "        model_id, dtype=torch.float16, low_cpu_mem_usage=True\n"
    "    )\n"
    "except TypeError:\n"
    "    base = AutoModelForCausalLM.from_pretrained(\n"
    "        model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True\n"
    "    )\n"
    "merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()\n"
    "Path(export_dir).mkdir(parents=True, exist_ok=True)\n"
    "merged.save_pretrained(export_dir, safe_serialization=True)\n"
    "has_tok = (Path(adapter_dir) / 'tokenizer_config.json').is_file()\n"
    "tok_src = adapter_dir if has_tok else model_id\n"
    "AutoTokenizer.from_pretrained(tok_src).save_pretrained(export_dir)\n"
)


@dataclass(frozen=True)
class Capability:
    """单维能力表条目：支不支持、不支持原因模板与依赖包清单。"""

    supported: bool = True
    reason_template: str = ""
    requires_packages: tuple[str, ...] = ()
    packages_note: str = field(default="")


@dataclass(frozen=True)
class RecipeOptions:
    """unsloth_trl 配方渲染参数对象（避免超过 5 个函数参数，AGENTS §4 #2）。"""

    model_path: str
    task: str = "sft"
    method: str = "qlora"
    precision: str | None = None
    quant_scheme: str = "none"
    loss_type: str | None = None
    num_generations: int = DEFAULT_NUM_GENERATIONS
    beta: float | None = None
    max_completion_length: int = DEFAULT_MAX_COMPLETION_LENGTH
    fp8_rollout: bool = False
    grader_path: str | None = None
    reward_funcs: tuple[str, ...] | None = None
    modality: str = "text"
    tracking: dict[str, Any] | None = None
    hyperparameters: dict[str, Any] | None = None
    lora: dict[str, Any] | None = None


ADAPTER_CAPABILITIES: dict[str, dict[str, Capability]] = {
    "task": {
        "sft": Capability(),
        "dpo": Capability(),
        "grpo": Capability(),
    },
    "method": {
        "full": Capability(),
        "lora": Capability(
            requires_packages=(QLORA_PACKAGE, TRL_PACKAGE),
            packages_note="Unsloth + TRL 微调",
        ),
        "qlora": Capability(
            requires_packages=(QLORA_PACKAGE, TRL_PACKAGE),
            packages_note="Unsloth + TRL 量化微调",
        ),
    },
    "precision": {
        "bf16": Capability(),
        "fp16": Capability(),
    },
    "quantization": {
        "none": Capability(),
        "nf4": Capability(
            requires_packages=(QLORA_PACKAGE, TRL_PACKAGE),
            packages_note="4 位 NF4 量化",
        ),
        "nvfp4": Capability(
            requires_packages=(QLORA_PACKAGE, TRL_PACKAGE),
            packages_note="Blackwell NVFP4 量化（CC >= 10.0）",
        ),
        "mxfp4": Capability(
            requires_packages=(QLORA_PACKAGE, TRL_PACKAGE),
            packages_note="Blackwell MXFP4 量化（CC >= 10.0）",
        ),
        "qat_int4": Capability(
            requires_packages=(QAT_PACKAGE,),
            packages_note="TorchAO QAT 量化感知训练",
        ),
    },
    "accelerator": {
        "cuda": Capability(),
        "mps": Capability(
            supported=False,
            reason_template=(
                "unsloth_trl 仅支持 CUDA：accelerator={value} 请改用 mlx 适配器（ADR-0035）"
            ),
        ),
        "cpu": Capability(
            supported=False,
            reason_template=(
                "unsloth_trl 仅支持 CUDA：accelerator={value} 不可用于 Unsloth/TRL（ADR-0035）"
            ),
        ),
    },
    "modality": {
        "text": Capability(),
        "vision": Capability(),
    },
    "backend": {
        KIND: Capability(),
    },
}


def capability_problem(dimension: str, value: str) -> str | None:
    """查能力表：不支持返回原因；未登记取值返回 None。"""
    entry = ADAPTER_CAPABILITIES.get(dimension, {}).get(value)
    if entry is None or entry.supported:
        return None
    return entry.reason_template.format(value=value)


def combination_problem(dimensions: dict[str, str]) -> str | None:
    """拒绝非 CUDA 的组合（mps/cpu 或其他非 cuda 加速器）。"""
    accelerator = dimensions.get("accelerator")
    if accelerator is not None and accelerator != "cuda":
        return (
            f"{KIND} 仅支持 accelerator=cuda，当前组合含 accelerator={accelerator}"
            "（Apple Silicon 请改用 mlx，ADR-0035）"
        )
    return None


def feature_problem(
    *,
    compute_capability: float | None,
    fp8_rollout: bool = False,
    quant_scheme: str = "none",
) -> str | None:
    """按 CUDA Compute Capability 与依赖前提门控 FP8 RL、NVFP4/MXFP4 与 TorchAO QAT。"""
    problems: list[str] = []
    cc_invalid = compute_capability is None or not math.isfinite(compute_capability)
    if fp8_rollout:
        if cc_invalid:
            problems.append(
                f"fp8_rollout 需要 CUDA Compute Capability >= {FP8_MIN_COMPUTE_CAPABILITY}，"
                "当前 CC 未知或非有限值（保守回退，请关闭 fp8_rollout 或重新探测 GPU）"
            )
        elif compute_capability is not None and compute_capability < FP8_MIN_COMPUTE_CAPABILITY:
            problems.append(
                f"fp8_rollout 需要 CUDA Compute Capability >= {FP8_MIN_COMPUTE_CAPABILITY}"
                f"（Ada/Hopper 及以上），当前 CC={compute_capability}"
            )
    if quant_scheme in _FP4_QUANT_SCHEMES:
        if cc_invalid:
            problems.append(
                f"quant_scheme={quant_scheme} 需要 CUDA Compute Capability >= "
                f"{FP4_MIN_COMPUTE_CAPABILITY}，当前 CC 未知或非有限值"
            )
        elif compute_capability is not None and compute_capability < FP4_MIN_COMPUTE_CAPABILITY:
            problems.append(
                f"quant_scheme={quant_scheme} 需要 CUDA Compute Capability >= "
                f"{FP4_MIN_COMPUTE_CAPABILITY}（Blackwell 及以上），当前 CC={compute_capability}"
            )
    if quant_scheme == "qat_int4":
        problems.append(
            f"quant_scheme=qat_int4 需要安装 {QAT_PACKAGE}（TorchAO QAT 量化感知训练，ADR-0035）"
        )
    return "；".join(problems) if problems else None


def _discover_train_venv_binary(start: Path | None = None) -> str | None:
    """向上搜索 <dir>/.cache/train-venv 下的 python 可执行文件。"""
    base = (start or Path.cwd()).resolve()
    for root in (base, *base.parents):
        candidate = platform_ops.venv_executable(root / ".cache" / "train-venv", BINARY)
        if candidate.is_file() and (sys.platform == "win32" or os.access(candidate, os.X_OK)):
            return str(candidate)
    return None


def _resolve_binary() -> str | None:
    """解析训练解释器：FTFLOW_UNSLOTH_PYTHON > .cache/train-venv > PATH。"""
    override = os.environ.get(ENV_BINARY)
    if override:
        return override if Path(override).is_file() else None
    return _discover_train_venv_binary() or shutil.which(BINARY)


def binary() -> str:
    """返回训练环境 Python 路径；找不到抛出 FtwError。"""
    override = os.environ.get(ENV_BINARY)
    if override:
        if not Path(override).is_file():
            raise FtwError(f"{ENV_BINARY} 指向的文件不存在：{override}", hint="检查环境变量")
        return override
    found = _discover_train_venv_binary() or shutil.which(BINARY)
    if not found:
        raise FtwError(
            f"未找到 {BINARY}",
            hint=f"在 CUDA 训练环境安装 unsloth 与 trl，或设置 {ENV_BINARY} 指向解释器路径",
        )
    return found


def engine_present() -> bool:
    """训练解释器是否存在（FTFLOW_UNSLOTH_PYTHON 指向不存在路径时返回 False）。"""
    return _resolve_binary() is not None


def recipe_path(project_dir: Path) -> Path:
    return project_dir / RECIPE_PATH


def standalone_train_spec(
    task: str = "sft", modality: str = "text"
) -> ports.StandaloneTrainSpec:
    """返回独立生成工程所需的 Unsloth + TRL CLI、配方路径与钉死依赖。"""
    del modality
    if task not in _ALLOWED_TRL_TASKS:
        raise FtwError(
            f"unsloth_trl 不支持任务：{task}（可用：{'/'.join(_ALLOWED_TRL_TASKS)}）",
            code=EXIT_CONFIG,
        )
    return ports.StandaloneTrainSpec(
        engine_name=KIND,
        engine_package=ENGINE_PACKAGE,
        engine_version=ENGINE_VERSION,
        binary=BINARY,
        env_vars=TRAIN_ENV_VARS,
        train_subcmd=("-m", f"{TRL_PACKAGE}.scripts.{task}", "--config"),
        recipe_relpath=RECIPE_PATH,
        train_requirements=TRAIN_REQUIREMENTS,
        engine_label=ENGINE_LABEL,
    )


def _recipe_task_or_none(target: Path) -> str | None:
    if target.is_symlink():
        raise FtwError(f"训练配方不得为符号链接：{target}", code=EXIT_CONFIG)
    try:
        with target.open("rb") as handle:
            raw_bytes = handle.read(MAX_RECIPE_BYTES + 1)
    except OSError:
        return None
    if len(raw_bytes) > MAX_RECIPE_BYTES:
        raise FtwError(
            f"训练配方超过大小上限（{MAX_RECIPE_BYTES} 字节）：{target}",
            code=EXIT_CONFIG,
        )
    try:
        raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError):
        return None
    task = raw.get("task") if isinstance(raw, dict) else None
    if isinstance(task, str) and task in _ALLOWED_TRL_TASKS:
        return task
    return None


def _recipe_task(target: Path) -> str:
    return _recipe_task_or_none(target) or "sft"


def _latest_processed_dataset_dir(project_dir: Path) -> str:
    processed = project_dir / "datasets" / "processed"
    if processed.is_symlink() or not processed.is_dir():
        return "datasets/validated"
    candidates: list[tuple[tuple[int, int | str], str]] = []
    for entry in processed.glob("v*"):
        if entry.is_symlink() or not entry.is_dir():
            continue
        train_file = entry / "train.jsonl"
        if train_file.is_symlink() or not train_file.is_file():
            continue
        suffix = entry.name[1:]
        is_num = suffix.isascii() and suffix.isdigit()
        sort_key: tuple[int, int | str] = (1, int(suffix)) if is_num else (0, entry.name)
        candidates.append((sort_key, f"datasets/processed/{entry.name}"))
    if not candidates:
        return "datasets/validated"
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _normalize_target_modules(raw: Any) -> Any:
    if raw == "all_linear":
        return "all-linear"
    if isinstance(raw, list):
        return list(raw)
    return raw


def _apply_trl_lora(out: dict[str, Any], recipe: dict[str, Any], *, method: str) -> None:
    if method not in {"lora", "qlora"}:
        return
    raw_lora = recipe.get("lora")
    lora: dict[str, Any] = raw_lora if isinstance(raw_lora, dict) else {}
    out["use_peft"] = True
    out["lora_r"] = int(lora.get("rank", 16))
    out["lora_alpha"] = int(lora.get("alpha", 32))
    target_modules = lora.get("target_modules")
    if target_modules is not None:
        out["lora_target_modules"] = _normalize_target_modules(target_modules)


def _apply_trl_hyperparameters(out: dict[str, Any], recipe: dict[str, Any], task: str) -> None:
    raw_hyper = recipe.get("hyperparameters")
    hyper: dict[str, Any] = raw_hyper if isinstance(raw_hyper, dict) else {}
    if "batch_size" in hyper and hyper["batch_size"] is not None:
        out["per_device_train_batch_size"] = hyper["batch_size"]
    if "grad_accum" in hyper and hyper["grad_accum"] is not None:
        out["gradient_accumulation_steps"] = hyper["grad_accum"]
    if "lr" in hyper and hyper["lr"] is not None:
        out["learning_rate"] = float(hyper["lr"])
    if "epochs" in hyper and hyper["epochs"] is not None:
        out["num_train_epochs"] = hyper["epochs"]
    max_steps = hyper.get("max_steps")
    if isinstance(max_steps, int) and not isinstance(max_steps, bool) and max_steps > 0:
        out["max_steps"] = max_steps
    if task == "sft" and "cutoff_len" in hyper and hyper["cutoff_len"] is not None:
        out["max_length"] = hyper["cutoff_len"]
    out["logging_steps"] = 1
    tracking = recipe.get("tracking")
    provider = tracking.get("provider") if isinstance(tracking, dict) else None
    out["report_to"] = str(provider) if provider not in (None, "", "none") else "none"


def _resolve_grpo_reward_funcs(recipe: dict[str, Any]) -> list[str]:
    raw_funcs = recipe.get("reward_funcs")
    if isinstance(raw_funcs, list) and raw_funcs:
        cleaned = [
            item.strip()
            for item in raw_funcs
            if isinstance(item, str)
            and item.strip()
            and not item.strip().startswith("-")
            and not any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in item.strip())
        ]
        if len(cleaned) == len(raw_funcs):
            return cleaned
    grader = str(recipe.get("grader_path") or "").strip()
    if grader in _BUILTIN_GRPO_REWARDS:
        return [grader]
    if grader and not grader.startswith("/") and "\\" not in grader and ".." not in grader:
        if grader.count(":") <= 1 and (".py:" in grader or grader.endswith(".py")):
            rel_py, fn_name = grader.split(":", 1) if ":" in grader else (grader, "reward_func")
            mod_parts = rel_py[:-3].split("/") if rel_py.endswith(".py") else []
            if mod_parts and all(p.isidentifier() for p in mod_parts) and fn_name.isidentifier():
                return [".".join((*mod_parts, fn_name))]
        elif "." in grader and all(part.isidentifier() for part in grader.split(".")):
            return [grader]
    return ["think_format_reward"]


def _apply_trl_task_fields(out: dict[str, Any], recipe: dict[str, Any], task: str) -> None:
    if task == "dpo":
        keys: tuple[str, ...] = ("loss_type", "beta")
    elif task == "grpo":
        keys = ("loss_type", "beta", "num_generations", "max_completion_length")
    else:
        return
    for key in keys:
        if key in recipe and recipe[key] is not None:
            out[key] = recipe[key]
    if task != "grpo":
        return
    out["reward_funcs"] = _resolve_grpo_reward_funcs(recipe)
    if any(recipe.get(k) is not None for k in ("generation_batch_size", "steps_per_generation")):
        for opt_key in ("generation_batch_size", "steps_per_generation"):
            if recipe.get(opt_key) is not None:
                out[opt_key] = recipe[opt_key]
        return
    per_dev = max(1, int(out.get("per_device_train_batch_size", 1)))
    grad_acc = max(1, int(out.get("gradient_accumulation_steps", 1)))
    num_gen = max(2, int(out.get("num_generations", DEFAULT_NUM_GENERATIONS)))
    eff_bs = per_dev * grad_acc
    unit = math.lcm(per_dev, num_gen)
    if eff_bs % unit != 0:
        out["generation_batch_size"] = ((eff_bs + unit - 1) // unit) * unit


def prepare_run_recipe(
    recipe: dict[str, Any],
    *,
    project_dir: Path,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """将结构化 recipes/unsloth_trl.yaml 编译为 trl.scripts.<task> 兼容的扁平 dict。"""
    del run_dir
    task = str(recipe.get("task") or "sft").strip().lower()
    explicit_ds = str(recipe.get("dataset_name") or "").strip()
    dataset_name = explicit_ds or _latest_processed_dataset_dir(project_dir)
    if "finetuning_type" in recipe:
        if recipe["finetuning_type"] == "full":
            effective_method = "full"
        elif recipe.get("quantization_bit") is not None:
            effective_method = "qlora"
        else:
            effective_method = "lora"
        load_in_4bit = effective_method == "qlora"
    else:
        effective_method = str(recipe.get("method") or "").strip().lower()
        load_in_4bit = bool(recipe.get("load_in_4bit", False))
    out: dict[str, Any] = {
        "model_name_or_path": recipe["model_name_or_path"],
        "dataset_name": dataset_name,
        "output_dir": recipe["output_dir"],
        "load_in_4bit": load_in_4bit,
        "bf16": bool(recipe.get("bf16", False)),
        "fp16": bool(recipe.get("fp16", False)),
    }
    _apply_trl_lora(out, recipe, method=effective_method)
    _apply_trl_hyperparameters(out, recipe, task)
    _apply_trl_task_fields(out, recipe, task)
    return out


def train_argv(project_dir: Path, recipe: Path | None = None) -> list[str]:
    """返回固定 TRL CLI argv（无 shell=True）：`python -m trl.scripts.<task> --config <recipe>`。"""
    target = recipe if recipe is not None else recipe_path(project_dir)
    if target.is_symlink():
        raise FtwError(f"训练配方不得为符号链接：{target}", code=EXIT_CONFIG)
    if not target.is_file():
        relative = target.name if recipe is not None else RECIPE_PATH
        raise FtwError(f"缺少训练配方：{relative}", hint="先 ftflow regenerate")
    task = _recipe_task_or_none(target)
    if task is None:
        task = _recipe_task(recipe_path(project_dir))
    return [binary(), "-m", f"{TRL_PACKAGE}.scripts.{task}", "--config", str(target)]


def render_recipe(options: RecipeOptions) -> dict[str, Any]:
    """渲染 unsloth_trl 训练配方；GRPO 默认 loss_type=dapo 与 fp16 防 logprobs 失配。"""
    default_precision = "fp16" if options.task == "grpo" else "bf16"
    precision = options.precision or default_precision
    recipe: dict[str, Any] = {
        "backend": KIND,
        "model_name_or_path": options.model_path,
        "task": options.task,
        "method": options.method,
        "modality": options.modality,
        "quant_scheme": options.quant_scheme,
        "load_in_4bit": (
            options.method == "qlora"
            or options.quant_scheme in {"nf4", *_FP4_QUANT_SCHEMES}
        ),
        "fp16": precision == "fp16",
        "bf16": precision == "bf16",
        "qat_enabled": options.quant_scheme == "qat_int4",
    }
    if options.quant_scheme == "qat_int4":
        recipe["qat_backend"] = QAT_PACKAGE
    if options.task == "grpo":
        recipe["loss_type"] = options.loss_type or DEFAULT_GRPO_LOSS_TYPE
        recipe["num_generations"] = options.num_generations
        recipe["beta"] = DEFAULT_GRPO_BETA if options.beta is None else options.beta
        recipe["max_completion_length"] = options.max_completion_length
        recipe["fp8_rollout"] = options.fp8_rollout
        recipe["precision_note"] = FP16_RL_NOTE
        if options.grader_path:
            recipe["grader_path"] = options.grader_path
        if options.reward_funcs:
            recipe["reward_funcs"] = list(options.reward_funcs)
    elif options.task == "dpo":
        recipe["loss_type"] = options.loss_type or DEFAULT_DPO_LOSS_TYPE
        recipe["beta"] = DEFAULT_DPO_BETA if options.beta is None else options.beta
    if options.lora:
        recipe["lora"] = dict(options.lora)
    if options.hyperparameters:
        recipe["hyperparameters"] = dict(options.hyperparameters)
    if options.tracking and options.tracking.get("provider", "none") != "none":
        recipe["tracking"] = dict(options.tracking)
    return recipe


def _recipe_options_from_payload(project_payload: dict[str, Any]) -> RecipeOptions:
    model = project_payload.get("model") or {}
    training = project_payload.get("training") or {}
    steps = training.get("steps") or [{}]
    step = steps[0] if steps and isinstance(steps[0], dict) else {}
    task = str(step.get("task") or "sft")
    grpo = step.get("grpo") if task == "grpo" and isinstance(step.get("grpo"), dict) else None
    dpo = step.get("dpo") if task == "dpo" and isinstance(step.get("dpo"), dict) else None
    loss_type = grpo.get("loss_type") if grpo else (dpo.get("loss_type") if dpo else None)
    beta = grpo.get("beta") if grpo else (dpo.get("beta") if dpo else None)
    num_gens = (
        int(grpo.get("num_generations", DEFAULT_NUM_GENERATIONS))
        if grpo
        else DEFAULT_NUM_GENERATIONS
    )
    max_comp = (
        int(grpo.get("max_completion_length", DEFAULT_MAX_COMPLETION_LENGTH))
        if grpo
        else DEFAULT_MAX_COMPLETION_LENGTH
    )
    hyper = training.get("hyperparameters")
    lora = step.get("lora")
    tracking = training.get("tracking")
    raw_rf = grpo.get("reward_funcs") if grpo else None
    reward_funcs = (
        tuple(str(item) for item in raw_rf) if isinstance(raw_rf, list) and raw_rf else None
    )
    return RecipeOptions(
        model_path=str(model.get("id") or ""),
        task=task,
        method=str(step.get("method") or "qlora"),
        precision=step.get("precision"),
        quant_scheme=str(step.get("quant_scheme") or "none"),
        loss_type=loss_type,
        num_generations=num_gens,
        beta=beta,
        max_completion_length=max_comp,
        fp8_rollout=bool(grpo.get("fp8_rollout", False)) if grpo else False,
        grader_path=grpo.get("grader_path") if grpo else None,
        reward_funcs=reward_funcs,
        modality=str(model.get("modality") or "text"),
        tracking=dict(tracking) if isinstance(tracking, dict) else None,
        hyperparameters=dict(hyper) if isinstance(hyper, dict) else None,
        lora=dict(lora) if isinstance(lora, dict) else None,
    )


def render_standalone_recipe(project_payload: dict[str, Any]) -> str:
    """将 Canonical Spec 载荷渲染为独立的 Unsloth + TRL YAML 训练配方。"""
    recipe = render_recipe(_recipe_options_from_payload(project_payload))
    return yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False)


def render_export_recipe(
    *,
    model_path: str,
    adapter_path: str,
    export_dir: str,
    template: str = DEFAULT_EXPORT_TEMPLATE,
) -> dict[str, Any]:
    """生成 Unsloth 合并导出配方，强制使用 FP16 反量化合并（merged_16bit）。"""
    return {
        "backend": KIND,
        "model_name_or_path": model_path,
        "adapter_name_or_path": adapter_path,
        "template": template,
        "export_dir": export_dir,
        "save_method": DEFAULT_EXPORT_METHOD,
        "dequantize_merge": True,
    }


def export_command(recipe_path: Path) -> list[str]:
    """返回 FP16 反量化合并导出命令（python -c），拒绝符号链接配方。"""
    if recipe_path.is_symlink():
        raise FtwError(f"导出配方不得为符号链接：{recipe_path}", code=EXIT_CONFIG)
    return [binary(), "-c", _MERGE_EXPORT_SCRIPT, str(recipe_path)]


def _installed_version(interpreter: str) -> str | None:
    code = f"import {ENGINE_PACKAGE}; print({ENGINE_PACKAGE}.__version__)"
    try:
        completed = subprocess.run(
            [interpreter, "-c", code],
            capture_output=True,
            text=True,
            timeout=MODULE_CHECK_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def version() -> str | None:
    """探测目标解释器中 trl 包版本；控制面未安装时返回 None。"""
    interpreter = _resolve_binary()
    if interpreter is None:
        return None
    return _installed_version(interpreter)


def version_status(engine_name: str, locked_version: str | None) -> tuple[str, str]:
    """比对锁文件引擎版本（trl）与当前环境版本。"""
    if engine_name != KIND:
        return "unknown", f"锁文件钉的引擎是 {engine_name}，本适配器只认 {KIND}，跳过版本比对"
    if not locked_version:
        return "unknown", "锁文件没钉引擎版本，跳过版本比对"
    if not engine_present():
        return "missing", f"没找到 {BINARY}：训练环境里没装 {KIND}"
    current = version()
    if current is None:
        return "unknown", f"认不出本机 {ENGINE_PACKAGE} 版本，跳过版本比对"
    if current != locked_version:
        return (
            "mismatch",
            f"引擎版本不符：工程钉 {KIND} ({ENGINE_PACKAGE}) {locked_version}，"
            f"本机装的是 {current}",
        )
    return "ok", f"引擎版本一致（{KIND}/{ENGINE_PACKAGE} {current}）"


def install_command(locked_version: str) -> str:
    """返回安装钉死版本 trl 与 unsloth 的 pip 命令。"""
    interpreter = _resolve_binary()
    pip = f"{interpreter} -m pip" if interpreter else "pip"
    return (
        f"{pip} install {ENGINE_PACKAGE}=={locked_version} "
        f"{QLORA_PACKAGE}=={UNSLOTH_VERSION}"
    )


def _has_module(interpreter: str, module: str) -> bool | None:
    code = (
        "import importlib.util,sys;"
        f"sys.exit(0 if importlib.util.find_spec({module!r}) else 1)"
    )
    try:
        completed = subprocess.run(
            [interpreter, "-c", code],
            capture_output=True,
            text=True,
            timeout=MODULE_CHECK_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode == 0:
        return True
    if completed.returncode == 1:
        return False
    return None


def method_of_recipe(recipe: dict[str, Any]) -> str | None:
    """从配方读取实际微调方式；load_in_4bit/quantization_bit 优先判 qlora。"""
    if recipe.get("load_in_4bit") or recipe.get("quantization_bit") is not None:
        return "qlora"
    for key in ("method", "finetuning_type"):
        value = recipe.get(key)
        if value in {"full", "lora", "qlora"}:
            return str(value)
    return None


def method_problem(method: str) -> str | None:
    """探测该微调方式所需依赖包是否已在训练解释器内安装。"""
    entry = ADAPTER_CAPABILITIES["method"].get(method)
    if entry is None or not entry.requires_packages:
        return None
    interpreter = _resolve_binary()
    if interpreter is None:
        return None
    missing = [pkg for pkg in entry.requires_packages if _has_module(interpreter, pkg) is False]
    if not missing:
        return None
    note = f"（{entry.packages_note}）" if entry.packages_note else ""
    return f"{method} 需要 {'、'.join(missing)}{note}，但训练环境 {interpreter} 里没有装"


def _lists_gpu() -> bool:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0 and bool(completed.stdout.strip())


def has_gpu() -> bool | None:
    """仅探测 CUDA GPU（unsloth_trl 不支持 MPS）。"""
    if shutil.which("nvidia-smi") and _lists_gpu():
        return True
    interpreter = _resolve_binary()
    if interpreter is None:
        return None
    code = "import torch; print(int(bool(torch.cuda.is_available())))"
    try:
        completed = subprocess.run(
            [interpreter, "-c", code],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode == 0:
        answer = completed.stdout.strip()
        if answer in {"0", "1"}:
            return answer == "1"
    return None


def diagnose(output: str) -> dict[str, Any]:
    """识别 CUDA OOM 与一般引擎报错。"""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        if any(marker in line for marker in OOM_MARKERS):
            return {"code": "OOM", "message": line[:300]}
    for line in reversed(lines):
        if any(marker in line for marker in ERROR_MARKERS):
            return {"code": "ENGINE_ERROR", "message": line[:300]}
    return {"code": "ENGINE_ERROR", "message": "引擎退出但日志里没有报错行"}


def _number(value: Any) -> Any:
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _read_log(log_path: Path) -> str:
    if not log_path.is_file():
        return ""
    try:
        return log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _parse_dict_line(stripped: str) -> dict[str, Any] | None:
    if not stripped.startswith("{"):
        return None
    try:
        payload = ast.literal_eval(stripped)
    except (ValueError, SyntaxError):
        try:
            payload = json.loads(stripped)
        except ValueError:
            return None
    return payload if isinstance(payload, dict) else None


def _metric_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        payload = _parse_dict_line(line.strip())
        if payload is None:
            continue
        if not any(key in payload for key in _STEP_TRIGGER_KEYS):
            continue
        rows.append({key: _number(payload[key]) for key in METRIC_KEYS if key in payload})
    return rows


def _error_line(text: str) -> str:
    error = ""
    for line in text.splitlines():
        stripped = line.strip()
        if any(marker in stripped for marker in ERROR_MARKERS):
            error = stripped[:200]
    return error


def _epoch_index(points: list[dict[str, Any]]) -> int:
    index = 0
    previous: float | None = None
    for point in points:
        epoch = point.get("epoch")
        if not isinstance(epoch, float):
            continue
        if previous is not None and epoch < previous:
            index += 1
        previous = epoch
    return index


def parse_metric_rows_text(text: str) -> list[dict[str, Any]]:
    """从日志文本解析全部 SFT/DPO/GRPO 指标行。"""
    return _metric_rows(text)


def parse_metrics_text(text: str) -> dict[str, Any]:
    """从日志文本聚合最新训练/评估指标与错误摘要。"""
    if not text:
        return {}
    rows = _metric_rows(text)
    error = _error_line(text)
    if not rows:
        return {"error": error} if error else {}
    train = [row for row in rows if any(key in row for key in _TRAIN_ROW_KEYS)]
    # 不同日志行可能分批上报 loss / rewards/* / GRPO 指标，逐行叠加保留各键最新值。
    latest: dict[str, Any] = {}
    for row in train:
        latest.update(row)
    latest.update(rows[-1])
    return {
        **latest,
        "steps": len(train),
        "epoch_index": _epoch_index(train),
        "error": error,
    }


def parse_metrics(log_path: Path) -> dict[str, Any]:
    """从日志文件读取聚合指标。"""
    return parse_metrics_text(_read_log(log_path))


def parse_metric_rows(log_path: Path) -> list[dict[str, Any]]:
    """从日志文件读取全部指标行。"""
    return parse_metric_rows_text(_read_log(log_path))


def parse_metric_series(log_path: Path) -> list[dict[str, Any]]:
    """从日志文件读取训练步指标序列。"""
    return [row for row in parse_metric_rows(log_path) if any(k in row for k in _TRAIN_ROW_KEYS)]
