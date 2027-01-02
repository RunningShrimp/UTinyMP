"""MLX 适配器：面向 Apple Silicon 统一内存，仅拼装固定 CLI 命令，不 import 引擎（ADR-0035）。

纯文本走 `mlx_lm.lora`，VLM 走 `mlx_vlm.lora`；合并导出统一经 `mlx_lm.fuse` 并强制附加
`--dequantize` 护栏，规避 `mlx-lm#654` 量化权重直接 fuse 掉点/崩溃问题。
"""

from __future__ import annotations

import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import platform_ops, ports
from ftflow.core.errors import EXIT_CONFIG, FtwError

KIND = "mlx"
RECIPE_PATH = "recipes/mlx_lora.yaml"
BINARY = "mlx_lm.lora"
ENV_BINARY = "FTFLOW_MLX_BIN"
QLORA_PACKAGE = "mlx_lm"
FUSE_BINARY = "mlx_lm.fuse"
VLM_BINARY = "mlx_vlm.lora"
VLM_PACKAGE = "mlx_vlm"
ENGINE_PACKAGE = "mlx"
ENGINE_VERSION = "0.33.0"
MLX_LM_VERSION = "0.32.2"
MLX_VLM_VERSION = "0.8.6"
ENGINE_LABEL = "MLX"
DARWIN_ARM64_MARKER = 'sys_platform == "darwin" and platform_machine == "arm64"'
TRAIN_ENV_VARS: tuple[str, ...] = (ENV_BINARY, "MLX_LM_BIN")
TRAIN_SUBCMD: tuple[str, ...] = ("--config",)
DEFAULT_MLX_BATCH_SIZE = 1
DEFAULT_MLX_LEARNING_RATE = 1.0e-4
DEFAULT_MLX_DATA_DIR = "datasets/validated"
DEFAULT_MLX_ADAPTER_PATH = "artifacts/adapters"
DEFAULT_MLX_LORA_RANK = 16
DEFAULT_MLX_LORA_ALPHA = 32

DEFAULT_EXPORT_TEMPLATE = "qwen"
VERSION_TIMEOUT_S = 10
MODULE_CHECK_TIMEOUT_S = 30
PROBE_TIMEOUT_S = 20
SHEBANG_READ_BYTES = 256
MAX_RECIPE_BYTES = 1024 * 1024

_NUM = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|NaN|inf|Inf|-inf|-Inf)"
_TRAIN_RE = re.compile(rf"^\s*Iter\s+(\d+)\s*:\s*Train loss\s+{_NUM}(.*)$")
_VAL_RE = re.compile(rf"^\s*Iter\s+(\d+)\s*:\s*Val loss\s+{_NUM}(.*)$")
_LR_RE = re.compile(rf"Learning Rate\s+{_NUM}")
_TPS_RE = re.compile(rf"Tokens/sec\s+{_NUM}")
_MEM_RE = re.compile(rf"Peak mem\s+{_NUM}\s*GB")

ERROR_MARKERS = (
    "Traceback (most recent call last)",
    "Error:",
    "error:",
    "Exception:",
    "METAL error",
    "MetalError",
    "MLXError",
    "CommandBuffer",
)
OOM_MARKERS = (
    "kiogpucommandbuffercallbackerroroutofmemory",
    "outofmemoryerror",
    "out of memory",
    "out of metal memory",
    "metal out of memory",
    "mlx memory limit exceeded",
    "insufficient memory",
    "exceeds maximum buffer size",
    "failed to allocate",
)


@dataclass(frozen=True)
class Capability:
    """单维能力表条目：支不支持、不支持原因模板与依赖包清单。"""

    supported: bool = True
    reason_template: str = ""
    requires_packages: tuple[str, ...] = ()
    packages_note: str = field(default="")


ADAPTER_CAPABILITIES: dict[str, dict[str, Capability]] = {
    "task": {
        "sft": Capability(),
        "dpo": Capability(
            supported=False,
            reason_template=(
                "mlx 适配器当前仅支持 sft：task={value} 请转向 unsloth_trl 适配器（ADR-0035）"
            ),
        ),
        "grpo": Capability(
            supported=False,
            reason_template=(
                "mlx 适配器当前仅支持 sft：task={value} 请转向 unsloth_trl 适配器（ADR-0035）"
            ),
        ),
    },
    "method": {
        "full": Capability(
            supported=False,
            reason_template=(
                "mlx 适配器不支持全参微调（method={value}），请使用 lora 或 qlora（ADR-0035）"
            ),
        ),
        "lora": Capability(
            requires_packages=(QLORA_PACKAGE,),
            packages_note="Apple Silicon 原生 LoRA",
        ),
        "qlora": Capability(
            requires_packages=(QLORA_PACKAGE,),
            packages_note="Apple Silicon 统一内存 QLoRA",
        ),
    },
    "precision": {
        "bf16": Capability(),
        "fp16": Capability(),
    },
    "quantization": {
        "none": Capability(),
        "nf4": Capability(
            requires_packages=(QLORA_PACKAGE,),
            packages_note="统一内存 4-bit 量化",
        ),
    },
    "accelerator": {
        "mps": Capability(),
        "cuda": Capability(
            supported=False,
            reason_template=(
                "mlx 仅支持 Apple Silicon（mps）：accelerator={value} "
                "请改用 llamafactory 或 unsloth_trl（ADR-0035）"
            ),
        ),
        "cpu": Capability(
            supported=False,
            reason_template=(
                "mlx 仅支持 Apple Silicon（mps）：accelerator={value} 不可用于 MLX（ADR-0035）"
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
    """拒绝非 mps 组合（cuda/cpu 不可走 MLX）。"""
    accelerator = dimensions.get("accelerator")
    if accelerator is not None and accelerator != "mps":
        return (
            f"{KIND} 仅支持 accelerator=mps（Apple Silicon），当前组合含 accelerator={accelerator}"
            "（CUDA 请改用 llamafactory 或 unsloth_trl，ADR-0035）"
        )
    return None


def _discover_train_venv_binary(target: str = BINARY, start: Path | None = None) -> str | None:
    base = (start or Path.cwd()).resolve()
    for root in (base, *base.parents):
        candidate = platform_ops.venv_executable(root / ".cache" / "train-venv", target)
        if candidate.is_file() and (sys.platform == "win32" or os.access(candidate, os.X_OK)):
            return str(candidate)
    return None


def _resolve_binary(target: str = BINARY, *, allow_override: bool = True) -> str | None:
    if allow_override:
        override = os.environ.get(ENV_BINARY)
        if override:
            return override if Path(override).is_file() else None
    return shutil.which(target) or _discover_train_venv_binary(target)


def binary() -> str:
    """返回默认 MLX 训练 CLI 路径（尊重 FTFLOW_MLX_BIN 覆盖）。"""
    return _require_train_binary("text")


def _require_train_binary(modality: str) -> str:
    override = os.environ.get(ENV_BINARY)
    if override:
        if not Path(override).is_file():
            raise FtwError(f"{ENV_BINARY} 指向的文件不存在：{override}", hint="检查环境变量")
        return override
    target_bin = VLM_BINARY if modality == "vision" else BINARY
    found = shutil.which(target_bin) or _discover_train_venv_binary(target_bin)
    if not found:
        pkg = VLM_PACKAGE if modality == "vision" else QLORA_PACKAGE
        raise FtwError(
            f"未找到 {target_bin}",
            hint=f"在 Apple Silicon 训练环境安装 {pkg}，或设置 {ENV_BINARY} 指向可执行文件",
        )
    return found


def engine_present() -> bool:
    return _resolve_binary() is not None


def recipe_path(project_dir: Path) -> Path:
    return project_dir / RECIPE_PATH


def standalone_train_spec(
    task: str = "sft", modality: str = "text"
) -> ports.StandaloneTrainSpec:
    """返回 Apple Silicon MLX 独立生成工程所需的 CLI、配方路径与 PEP 508 依赖。"""
    entry = ADAPTER_CAPABILITIES["task"].get(task)
    if entry is None or not entry.supported:
        raise FtwError(
            f"{KIND} 不支持任务：{task}（可用：sft）",
            code=EXIT_CONFIG,
        )
    is_vision = modality == "vision"
    reqs = [
        f"{ENGINE_PACKAGE}=={ENGINE_VERSION}; {DARWIN_ARM64_MARKER}",
        f"mlx-lm=={MLX_LM_VERSION}; {DARWIN_ARM64_MARKER}",
    ]
    if is_vision:
        reqs.append(f"mlx-vlm=={MLX_VLM_VERSION}; {DARWIN_ARM64_MARKER}")
    # 工程内置 eval.py / serve/app.py / _runtime.py 直接 import 这三项，须一并钉死以满足 G4。
    reqs.extend(("torch==2.15.0", "transformers==5.6.0", "peft==0.18.1"))
    return ports.StandaloneTrainSpec(
        engine_name=KIND,
        engine_package=ENGINE_PACKAGE,
        engine_version=ENGINE_VERSION,
        binary=VLM_BINARY if is_vision else BINARY,
        env_vars=TRAIN_ENV_VARS,
        train_subcmd=TRAIN_SUBCMD,
        recipe_relpath=RECIPE_PATH,
        train_requirements=tuple(reqs),
        engine_label=ENGINE_LABEL,
    )


def render_standalone_recipe(project_payload: dict[str, Any]) -> str:
    """将 Canonical Spec 载荷渲染为 mlx_lm.lora / mlx_vlm.lora YAML 训练配方。"""
    model = project_payload.get("model") or {}
    training = project_payload.get("training") or {}
    steps = training.get("steps") or [{}]
    step = steps[0] if steps and isinstance(steps[0], dict) else {}
    hyper = training.get("hyperparameters") or {}
    lora = step.get("lora") or {}
    method = str(step.get("method") or "lora")
    modality = str(model.get("modality") or "text")
    raw_rank, raw_alpha = lora.get("rank"), lora.get("alpha")
    rank = DEFAULT_MLX_LORA_RANK if raw_rank is None else int(raw_rank)
    alpha = DEFAULT_MLX_LORA_ALPHA if raw_alpha is None else int(raw_alpha)
    raw_bs, raw_lr = hyper.get("batch_size"), hyper.get("lr")
    recipe: dict[str, Any] = {
        "model": str(model.get("id") or ""),
        "train": True,
        "fine_tune_type": "lora" if method in {"lora", "qlora"} else method,
        "data": DEFAULT_MLX_DATA_DIR,
        "adapter_path": DEFAULT_MLX_ADAPTER_PATH,
        "batch_size": DEFAULT_MLX_BATCH_SIZE if raw_bs is None else int(raw_bs),
        "learning_rate": DEFAULT_MLX_LEARNING_RATE if raw_lr is None else float(raw_lr),
        "lora_parameters": {
            "rank": rank,
            "scale": round(alpha / rank, 4) if rank > 0 else 1.0,
            "dropout": 0.0,
        },
    }
    if method == "qlora":
        recipe["quantize"] = True
    if modality == "vision":
        recipe["modality"] = "vision"
    if hyper.get("grad_accum") is not None:
        recipe["grad_accumulation_steps"] = int(hyper["grad_accum"])
    backend_opts = training.get("backend_options") or {}
    raw_cutoff = (
        backend_opts.get("cutoff_len")
        if backend_opts.get("cutoff_len") is not None
        else hyper.get("cutoff_len")
    )
    if raw_cutoff is not None:
        recipe["max_seq_length"] = int(raw_cutoff)
    return yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False)


def train_argv(
    project_dir: Path,
    recipe: Path | None = None,
    *,
    modality: str = "text",
) -> list[str]:
    """按模态选 mlx_vlm.lora（vision）或 mlx_lm.lora（text），尊重 ENV_BINARY 覆盖。"""
    target = recipe if recipe is not None else recipe_path(project_dir)
    if target.is_symlink():
        raise FtwError(f"训练配方不得为符号链接：{target}", code=EXIT_CONFIG)
    if not target.is_file():
        relative = target.name if recipe is not None else RECIPE_PATH
        raise FtwError(f"缺少训练配方：{relative}", hint="先 ftflow regenerate")
    return [_require_train_binary(modality), "--config", str(target)]


def render_export_recipe(
    *,
    model_path: str,
    adapter_path: str,
    export_dir: str,
    template: str = DEFAULT_EXPORT_TEMPLATE,
) -> dict[str, Any]:
    """生成 MLX 融合导出配置；固定 dequantize=True（规避 mlx-lm#654 4-bit fuse 掉点）。"""
    return {
        "backend": KIND,
        "model": model_path,
        "adapter_path": adapter_path,
        "save_path": export_dir,
        "template": template,
        "dequantize": True,
    }


def _read_export_yaml(recipe_path: Path) -> dict[str, Any]:
    """安全读取导出配方 YAML：拒绝符号链接与超大文件，缺失/损坏时返回空字典以回退。"""
    if recipe_path.is_symlink():
        raise FtwError(f"导出配方不得为符号链接：{recipe_path}", code=EXIT_CONFIG)
    if not recipe_path.is_file():
        return {}
    try:
        with recipe_path.open("rb") as handle:
            raw_bytes = handle.read(MAX_RECIPE_BYTES + 1)
    except OSError:
        return {}
    if len(raw_bytes) > MAX_RECIPE_BYTES:
        raise FtwError(
            f"导出配方超过大小上限（{MAX_RECIPE_BYTES} 字节）：{recipe_path}",
            code=EXIT_CONFIG,
        )
    try:
        loaded = yaml.safe_load(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _safe_export_arg(field_name: str, value: Any) -> str | None:
    """校验导出参数不含控制字符且不以 `-` 开头，防止 CLI 选项注入。"""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise FtwError(f"导出参数 {field_name} 含非法控制字符", code=EXIT_CONFIG)
    if cleaned.startswith("-"):
        raise FtwError(
            f"导出参数 {field_name} 不得以 '-' 开头：{cleaned}",
            code=EXIT_CONFIG,
        )
    return cleaned


def export_command(recipe_path: Path) -> list[str]:
    """构造含强制 `--dequantize` 的 mlx_lm.fuse argv（`--key=value` 防选项注入）。"""
    fuse_bin = _resolve_binary(FUSE_BINARY, allow_override=False) or FUSE_BINARY
    data = _read_export_yaml(recipe_path)
    model = _safe_export_arg("model", data.get("model") or data.get("model_name_or_path"))
    adapter = _safe_export_arg(
        "adapter_path", data.get("adapter_path") or data.get("adapter_name_or_path")
    )
    save_path = _safe_export_arg("save_path", data.get("save_path") or data.get("export_dir"))
    argv = [fuse_bin]
    if model is not None:
        argv.append(f"--model={model}")
    if adapter is not None:
        argv.append(f"--adapter-path={adapter}")
    if save_path is not None:
        argv.append(f"--save-path={save_path}")
    # 无论 YAML 是否写 dequantize: false，这里始终强加 --dequantize（规避 mlx-lm#654）。
    argv.append("--dequantize")
    return argv


def _engine_python() -> str | None:
    resolved = _resolve_binary()
    if resolved is None:
        return None
    try:
        with Path(resolved).open("rb") as handle:
            head = handle.read(SHEBANG_READ_BYTES)
    except OSError:
        return None
    first = (head.decode("utf-8", errors="replace").splitlines() or [""])[0]
    if not first.startswith("#!"):
        return None
    try:
        parts = shlex.split(first[2:].strip())
    except ValueError:
        return None
    if not parts:
        return None
    if parts[0].endswith("/env") or parts[0] == "env":
        idx = 1
        while idx < len(parts) and parts[idx].startswith("-"):
            idx += 1
        if idx >= len(parts) or "python" not in parts[idx]:
            return None
        return shutil.which(parts[idx])
    return parts[0] if "python" in parts[0] else None


def version() -> str | None:
    """探测 mlx 包版本；控制面未安装时返回 None。"""
    interpreter = _engine_python()
    if interpreter is None:
        return None
    code = f"import {ENGINE_PACKAGE}; print({ENGINE_PACKAGE}.__version__)"
    try:
        completed = subprocess.run(
            [interpreter, "-c", code],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def version_status(engine_name: str, locked_version: str | None) -> tuple[str, str]:
    """比对锁文件引擎版本（mlx）与当前环境版本。"""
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
        return "mismatch", f"引擎版本不符：工程钉 {KIND} {locked_version}，本机装的是 {current}"
    return "ok", f"引擎版本一致（{KIND} {current}）"


def install_command(locked_version: str) -> str:
    """返回安装钉死版本 mlx 与 mlx-lm 的 pip 命令。"""
    interpreter = _engine_python()
    pip = f"{interpreter} -m pip" if interpreter else "pip"
    return f"{pip} install {ENGINE_PACKAGE}=={locked_version} mlx-lm=={MLX_LM_VERSION}"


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
    """从配方读取微调方式。"""
    if (
        recipe.get("quantize")
        or recipe.get("load_in_4bit")
        or recipe.get("quantization_bit") is not None
    ):
        return "qlora"
    method = recipe.get("method")
    if method in {"lora", "qlora", "full"}:
        return str(method)
    fine_tune_type = recipe.get("fine_tune_type")
    if fine_tune_type in {"lora", "full"}:
        return str(fine_tune_type)
    return None


def method_problem(method: str) -> str | None:
    """探测方法所需 mlx_lm 包是否存在（full 等不支持方法由 capability_problem 拒绝）。"""
    entry = ADAPTER_CAPABILITIES["method"].get(method)
    if entry is None or not entry.requires_packages:
        return None
    interpreter = _engine_python()
    if interpreter is None:
        return None
    missing = [pkg for pkg in entry.requires_packages if _has_module(interpreter, pkg) is False]
    if not missing:
        return None
    note = f"（{entry.packages_note}）" if entry.packages_note else ""
    return f"{method} 需要 {'、'.join(missing)}{note}，但训练环境 {interpreter} 里没有装"


def has_gpu() -> bool | None:
    """非 macOS 确定返回 False；Apple Silicon 优先探测 Metal，失败时按 arm64 兜底。"""
    if sys.platform != "darwin":
        return False
    interpreter = _engine_python()
    if interpreter is not None:
        code = "import mlx.core as mx; print(int(bool(mx.metal.is_available())))"
        try:
            completed = subprocess.run(
                [interpreter, "-c", code],
                capture_output=True,
                text=True,
                timeout=PROBE_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            completed = None
        if completed is not None and completed.returncode == 0:
            answer = completed.stdout.strip()
            if answer in {"0", "1"}:
                return answer == "1"
    return True if platform.machine() == "arm64" else None


def diagnose(output: str) -> dict[str, Any]:
    """识别 Metal/MLX 内存溢出与引擎报错（不误判正常 Metal 初始化提示）。"""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        lowered = line.lower()
        if any(marker in lowered for marker in OOM_MARKERS):
            return {"code": "OOM", "message": line[:300]}
    for line in reversed(lines):
        if any(marker in line for marker in ERROR_MARKERS):
            return {"code": "ENGINE_ERROR", "message": line[:300]}
    return {"code": "ENGINE_ERROR", "message": "引擎退出但日志里没有报错行"}


def _read_log(log_path: Path) -> str:
    if not log_path.is_file():
        return ""
    try:
        return log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _parse_mlx_line(line: str) -> dict[str, Any] | None:
    train_match = _TRAIN_RE.match(line)
    if train_match is not None:
        row: dict[str, Any] = {
            "step": int(train_match.group(1)),
            "loss": float(train_match.group(2)),
        }
        tail = train_match.group(3)
        lr_match = _LR_RE.search(tail)
        if lr_match is not None:
            row["learning_rate"] = float(lr_match.group(1))
        tps_match = _TPS_RE.search(tail)
        if tps_match is not None:
            row["tokens_per_s"] = float(tps_match.group(1))
        mem_match = _MEM_RE.search(tail)
        if mem_match is not None:
            row["peak_mem_gb"] = float(mem_match.group(1))
        return row
    val_match = _VAL_RE.match(line)
    if val_match is not None:
        return {"step": int(val_match.group(1)), "eval_loss": float(val_match.group(2))}
    return None


def _error_line(text: str) -> str:
    error = ""
    for line in text.splitlines():
        stripped = line.strip()
        if any(marker in stripped for marker in ERROR_MARKERS):
            error = stripped[:200]
    return error


def parse_metric_rows_text(text: str) -> list[dict[str, Any]]:
    """解析 MLX 日志中的全部 Train/Val 指标行。"""
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        parsed = _parse_mlx_line(line)
        if parsed is not None:
            rows.append(parsed)
    return rows


def parse_metrics_text(text: str) -> dict[str, Any]:
    """聚合 MLX 训练/验证日志指标与错误摘要。"""
    if not text:
        return {}
    rows = parse_metric_rows_text(text)
    error = _error_line(text)
    if not rows:
        return {"error": error} if error else {}
    train = [row for row in rows if "loss" in row]
    latest = dict(train[-1]) if train else {}
    latest.update(rows[-1])
    return {
        **latest,
        "steps": len(train),
        "epoch_index": 0,
        "error": error,
    }


def parse_metrics(log_path: Path) -> dict[str, Any]:
    return parse_metrics_text(_read_log(log_path))


def parse_metric_rows(log_path: Path) -> list[dict[str, Any]]:
    return parse_metric_rows_text(_read_log(log_path))


def parse_metric_series(log_path: Path) -> list[dict[str, Any]]:
    return [row for row in parse_metric_rows(log_path) if "loss" in row]
