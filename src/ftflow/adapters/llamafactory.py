"""LLaMA-Factory 适配器：只拼固定版本 CLI 命令，不 import 引擎（AGENTS §3.3 / ADR-0002）。

引擎装在哪个环境由 `FTFLOW_LLAMAFACTORY` 决定；默认从 PATH 找 `llamafactory-cli`。
引擎名与配方路径都放在这一层：core 不该硬编码引擎名（AGENTS §3.3 #1 的 fitness check）。

能力声明首次落成数据结构 `ADAPTER_CAPABILITIES`（03-selector §3）：
task×method×precision×quantization×accelerator 的支持矩阵 + 不支持原因模板 +
跨维组合（如 qlora×mps）的拒绝表；method_problem 等判定消费这张表，不另写分支。
"""

from __future__ import annotations

import ast
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ftflow.core import platform_ops, ports
from ftflow.core.errors import EXIT_CONFIG, FtwError

# 引擎标识与配方路径属于适配器，不属于 core。
KIND = "llamafactory"
RECIPE_PATH = "recipes/llamafactory_sft.yaml"
BINARY = "llamafactory-cli"
ENV_BINARY = "FTFLOW_LLAMAFACTORY"
VERSION_TIMEOUT_S = 10
# QLoRA 的 4 位量化由 bitsandbytes 提供；缺它引擎会在跑到一半时才炸。
QLORA_PACKAGE = "bitsandbytes"
ENGINE_PACKAGE = "llamafactory"
ENGINE_VERSION = "0.9.5"
ENGINE_LABEL = "LLaMA-Factory"
TRAIN_ENV_VARS: tuple[str, ...] = (ENV_BINARY, "LLAMAFACTORY_BIN")
TRAIN_SUBCMD: tuple[str, ...] = ("train",)
TRAIN_REQUIREMENTS: tuple[str, ...] = (
    f"{ENGINE_PACKAGE}=={ENGINE_VERSION}",
    "torch==2.15.0",
    "transformers==5.6.0",
    "peft==0.18.1",
    'bitsandbytes==0.51.0; sys_platform == "linux"',
)
MODULE_CHECK_TIMEOUT_S = 30
# 探测加速器与引擎安装状态的超时：只是问一句，不该卡住预检。
PROBE_TIMEOUT_S = 20
SHEBANG_READ_BYTES = 256
TRAIN_VENV_BINARY = Path(".cache") / "train-venv" / "bin" / BINARY
_PROBE_CACHE_MAX = 64
_VERSION_CACHE: dict[tuple[Any, ...], str | None] = {}
_GPU_CACHE: dict[tuple[Any, ...], bool | None] = {}


def clear_probe_cache() -> None:
    """清空进程内冷启探针缓存（测试或环境变更后调用）。"""
    _VERSION_CACHE.clear()
    _GPU_CACHE.clear()


def _cache_put(cache: dict[tuple[Any, ...], Any], key: tuple[Any, ...], value: Any) -> None:
    if len(cache) >= _PROBE_CACHE_MAX:
        cache.clear()
    cache[key] = value


def _file_stamp(path: str | None) -> tuple[str | None, int | None]:
    if not path:
        return None, None
    try:
        return path, Path(path).stat().st_mtime_ns
    except OSError:
        return path, None


def _discover_train_venv_binary(start: Path | None = None) -> str | None:
    """向上搜索 <dir>/.cache/train-venv 下的 llamafactory-cli，找到可用文件即返回。"""
    base = (start or Path.cwd()).resolve()
    for root in (base, *base.parents):
        candidate = platform_ops.venv_executable(root / ".cache" / "train-venv", BINARY)
        if candidate.is_file() and (sys.platform == "win32" or os.access(candidate, os.X_OK)):
            return str(candidate)
    return None


def _resolve_binary() -> str | None:
    """解析引擎可执行文件：FTFLOW_LLAMAFACTORY > PATH > .cache/train-venv。"""
    override = os.environ.get(ENV_BINARY)
    if override:
        return override if Path(override).is_file() else None
    return shutil.which(BINARY) or _discover_train_venv_binary()


def binary() -> str:
    override = os.environ.get(ENV_BINARY)
    if override:
        if not Path(override).is_file():
            raise FtwError(f"{ENV_BINARY} 指向的文件不存在：{override}", hint="检查环境变量")
        return override
    found = shutil.which(BINARY) or _discover_train_venv_binary()
    if not found:
        raise FtwError(
            "未找到 llamafactory-cli",
            hint="在训练环境安装 LLaMA-Factory，或设置 FTFLOW_LLAMAFACTORY 指向可执行文件",
        )
    return found


def recipe_path(project_dir: Path) -> Path:
    return project_dir / RECIPE_PATH


def standalone_train_spec(
    task: str = "sft", modality: str = "text"
) -> ports.StandaloneTrainSpec:
    """返回独立生成工程所需的 LLaMA-Factory CLI、配方路径与钉死依赖。"""
    del modality
    entry = ADAPTER_CAPABILITIES["task"].get(task)
    if entry is None or not entry.supported:
        raise FtwError(
            f"{KIND} 不支持任务：{task}（可用：sft/dpo）",
            code=EXIT_CONFIG,
        )
    return ports.StandaloneTrainSpec(
        engine_name=KIND,
        engine_package=ENGINE_PACKAGE,
        engine_version=ENGINE_VERSION,
        binary=BINARY,
        env_vars=TRAIN_ENV_VARS,
        train_subcmd=TRAIN_SUBCMD,
        recipe_relpath=RECIPE_PATH,
        train_requirements=TRAIN_REQUIREMENTS,
        engine_label=ENGINE_LABEL,
    )


def train_argv(project_dir: Path, recipe: Path | None = None) -> list[str]:
    """`llamafactory-cli train <recipe>`；配方本身由 Spec 生成，不在这里拼超参。

    recipe 给了就用它（运行目录里的副本，output_dir 指向本次实验），
    不给则用工程内的 recipes/llamafactory_sft.yaml。
    """
    target = recipe if recipe is not None else recipe_path(project_dir)
    if not target.is_file():
        relative = target.name if recipe is not None else RECIPE_PATH
        raise FtwError(f"缺少训练配方：{relative}", hint="先 ftflow regenerate")
    return [binary(), "train", str(target)]


DEFAULT_EXPORT_TEMPLATE = "qwen"
DEFAULT_EXPORT_SIZE_GB = 2
DEFAULT_EXPORT_DEVICE = "auto"


def render_export_recipe(
    *,
    model_path: str,
    adapter_path: str,
    export_dir: str,
    template: str = DEFAULT_EXPORT_TEMPLATE,
) -> dict[str, Any]:
    """生成标准 LLaMA-Factory 权重合并导出 YAML 字典（ADR-0023 §1 / AGENTS §3.3 #3）。"""
    return {
        "model_name_or_path": model_path,
        "adapter_name_or_path": adapter_path,
        "template": template,
        "finetuning_type": "lora",
        "export_dir": export_dir,
        "export_size": DEFAULT_EXPORT_SIZE_GB,
        "export_device": DEFAULT_EXPORT_DEVICE,
        "export_legacy_format": False,
    }


def export_command(recipe_path: Path) -> list[str]:
    """返回固定版本引擎 CLI 权重合并导出命令：`llamafactory-cli export <recipe>`。"""
    return [binary(), "export", str(recipe_path)]


# 引擎 CLI 的欢迎横幅里版本号长这样：| Welcome to LLaMA Factory, version 0.9.5 |
VERSION_PATTERN = re.compile(r"version\s+([0-9][0-9A-Za-z.+-]*)")


def installed_version(interpreter: str) -> str | None:
    """引擎解释器里装的引擎包版本；取不到返回 None。"""
    code = "import llamafactory; print(llamafactory.__version__)"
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
    """引擎版本；取不到返回 None，不阻断运行。

    优先问引擎解释器里的包版本（准）；解释器认不出再从 CLI 的欢迎横幅里认版本号
    ——`llamafactory-cli version` 打的是横幅，第一行是分隔线，不是版本。
    结果按 (二进制路径+mtime, 解释器路径+mtime, 探针函数) 轻量缓存，降低冷启开销。

    控制面机器上可能根本没装引擎，硬失败会让「只调度不训练」的机器不可用；
    版本写进命令凭证是为了复现，不是为了卡流程。
    """
    interpreter = engine_python()
    resolved = _resolve_binary()
    cache_key: tuple[Any, ...] = (
        os.environ.get(ENV_BINARY),
        _file_stamp(resolved),
        _file_stamp(interpreter),
        installed_version,
        subprocess.run,
    )
    if cache_key in _VERSION_CACHE:
        return _VERSION_CACHE[cache_key]
    result: str | None = None
    if interpreter is not None:
        found = installed_version(interpreter)
        if found:
            result = found
    if result is None and resolved is not None:
        try:
            completed = subprocess.run(
                [resolved, "version"],
                capture_output=True,
                text=True,
                timeout=VERSION_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            completed = None
        if completed is not None and completed.returncode == 0:
            match = VERSION_PATTERN.search(completed.stdout + completed.stderr)
            result = match.group(1) if match else None
    _cache_put(_VERSION_CACHE, cache_key, result)
    return result


def engine_python() -> str | None:
    """引擎解释器：仅读取 llamafactory-cli 前 256 字节并用 shlex.split 解析 shebang。

    拿不到就返回 None（预检只做能确认的事，不猜）。
    """
    resolved = _resolve_binary()
    if resolved is None:
        return None
    try:
        with Path(resolved).open("rb") as handle:
            head = handle.read(SHEBANG_READ_BYTES)
    except OSError:
        return None
    lines = head.decode("utf-8", errors="replace").splitlines()
    first = lines[0] if lines else ""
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


def _has_module(interpreter: str, module: str) -> bool | None:
    """在引擎解释器里查一个包：True 有、False 确定没有、None 查不出来。

    查不出来时返回 None 而不是 False——不能因为查不到就拦下训练。
    """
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
    """配方实际用的微调方式；认不出就返回 None。

    引擎看的是配方字段，不是 Spec 里的方式名：用户手改过配方时，
    Spec 可能还写着 qlora，配方里却已经没有 quantization_bit 了。
    """
    if recipe.get("quantization_bit") is not None:
        return "qlora"
    finetuning_type = recipe.get("finetuning_type")
    if finetuning_type in {"full", "lora"}:
        return str(finetuning_type)
    return None


@dataclass(frozen=True)
class Capability:
    """能力表的一个格子：支不支持、不支持时的原因模板、依赖哪些包。

    reason_template 里的 {value} 会被替换成具体取值；requires_packages 非空表示
    该取值还要这些包在训练环境里才能跑（如 QLoRA 的 4 位量化）。
    """

    supported: bool = True
    reason_template: str = ""
    requires_packages: tuple[str, ...] = ()
    packages_note: str = field(default="")


# 能力矩阵（03-selector §3 / ADR-0035）：已启用 sft 与 dpo，grpo 移至 unsloth_trl；
# QLoRA 需要 bitsandbytes；引擎本身对 cuda/mps/cpu 都能跑，跨维冲突在 UNSUPPORTED_COMBINATIONS。
ADAPTER_CAPABILITIES: dict[str, dict[str, Capability]] = {
    "task": {
        "sft": Capability(),
        "dpo": Capability(),
        "grpo": Capability(
            supported=False,
            reason_template=(
                "llamafactory 适配器不支持 grpo：task={value} 请转向 unsloth_trl 适配器"
                "（ADR-0035）"
            ),
        ),
    },
    "method": {
        "full": Capability(),
        "lora": Capability(),
        "qlora": Capability(requires_packages=(QLORA_PACKAGE,), packages_note="4 位量化"),
    },
    "precision": {
        # 精度的硬件条件（CC≥8.0 等）由选型器 R3 判；引擎层 bf16/fp16 都接。
        "bf16": Capability(),
        "fp16": Capability(),
    },
    "quantization": {
        "none": Capability(),
        "nf4": Capability(requires_packages=(QLORA_PACKAGE,), packages_note="4 位量化"),
    },
    "accelerator": {
        "cuda": Capability(),
        "mps": Capability(),
        "cpu": Capability(),
    },
    "modality": {
        "text": Capability(),
        "vision": Capability(),
    },
    "backend": {
        KIND: Capability(),
        "unsloth": Capability(
            supported=False,
            reason_template="backend={value} 已统一为 unsloth_trl，由专属适配器承担（ADR-0035）",
        ),
        "unsloth_trl": Capability(
            supported=False,
            reason_template=(
                "backend={value} 由专属 unsloth_trl 适配器承担，不由 llamafactory 处理（ADR-0035）"
            ),
        ),
        "mlx": Capability(
            supported=False,
            reason_template=(
                "backend={value} 由专属 mlx 适配器承担，不由 llamafactory 处理（ADR-0035）"
            ),
        ),
    },
}

# 跨维组合拒绝表（03-selector §3 R2④）：单维都支持、组合起来跑不了的才进这里。
UNSUPPORTED_COMBINATIONS: tuple[tuple[str, str, str, str, str], ...] = (
    ("method", "qlora", "accelerator", "mps",
     "qlora 在 MPS 上不可用：bitsandbytes 无 MPS 后端（03-selector §3 R2④）"),
    ("backend", "unsloth", "accelerator", "mps",
     "backend=unsloth 在 MPS 上不可用：无 MPS 后端（03-selector §3 R2④）"),
)


def capability_problem(dimension: str, value: str) -> str | None:
    """查能力表：不支持给原因；表里没登记的值返回 None（不是本表管的事）。"""
    entry = ADAPTER_CAPABILITIES.get(dimension, {}).get(value)
    if entry is None or entry.supported:
        return None
    return entry.reason_template.format(value=value)


def combination_problem(dimensions: dict[str, str]) -> str | None:
    """查跨维组合（如 method=qlora × accelerator=mps）；无冲突返回 None。"""
    for dim_a, value_a, dim_b, value_b, reason in UNSUPPORTED_COMBINATIONS:
        if dimensions.get(dim_a) == value_a and dimensions.get(dim_b) == value_b:
            return reason
    return None


def method_problem(method: str) -> str | None:
    """这个微调方式在当前引擎环境里跑不了就说清楚；没问题返回 None。

    消费能力表：只有 requires_packages 里缺包的（现只有 QLoRA 缺 bitsandbytes
    ——唯一「方法本身跑不起来」的情况）报环境问题；表内其余判定（task/组合冲突）
    属能力边界，由 capability_problem/combination_problem 供组合根调用，
    不混进这个环境探测，行为与本表引入前一致。
    """
    entry = ADAPTER_CAPABILITIES["method"].get(method)
    if entry is None or not entry.requires_packages:
        return None
    interpreter = engine_python()
    if interpreter is None:
        return None
    missing = [pkg for pkg in entry.requires_packages if _has_module(interpreter, pkg) is False]
    if not missing:
        return None
    note = f"（{entry.packages_note}）" if entry.packages_note else ""
    return f"{method} 需要 {'、'.join(missing)}{note}，但训练环境 {interpreter} 里没有装"


def engine_present() -> bool:
    """引擎可执行文件在不在：override 指到了不存在的文件也算不在。"""
    return _resolve_binary() is not None


def _lists_gpu() -> bool:
    """nvidia-smi 能不能列出至少一块卡（驱动在但没卡也要认出来）。"""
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
    """这台机器有没有可用加速器：True 有、False 确定没有、None 查不出来。

    nvidia-smi 能列出卡就是有 CUDA；否则问引擎解释器里的 torch——CUDA 与
    Apple MPS 都算加速器。查不出来返回 None：探测失败不该拦下训练。
    结果按 (nvidia-smi, 解释器+mtime, 探针函数) 轻量缓存，降低预检冷启耗时。
    """
    nvidia_smi = shutil.which("nvidia-smi")
    interpreter = engine_python()
    cache_key: tuple[Any, ...] = (
        nvidia_smi,
        _file_stamp(interpreter),
        _lists_gpu,
        subprocess.run,
    )
    if cache_key in _GPU_CACHE:
        return _GPU_CACHE[cache_key]
    result: bool | None = None
    if nvidia_smi and _lists_gpu():
        result = True
    elif interpreter is not None:
        code = (
            "import torch;"
            "mps=getattr(torch.backends,'mps',None);"
            "print(int(bool(torch.cuda.is_available()) or bool(mps and mps.is_available())))"
        )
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
            # 只有明确答 0/1 才算数；输出看不懂就是「查不到」，不能当成没有卡。
            if answer in {"0", "1"}:
                result = answer == "1"
    _cache_put(_GPU_CACHE, cache_key, result)
    return result


def version_status(engine_name: str, locked_version: str | None) -> tuple[str, str]:
    """比对工程钉的引擎版本与本机装的：返回 (状态, 说明)。

    状态：ok 一致 / mismatch 不一致 / missing 引擎没装 / unknown 比不了。
    """
    if engine_name != KIND:
        return "unknown", f"锁文件钉的引擎是 {engine_name}，本平台只认 {KIND}，跳过版本比对"
    if not locked_version:
        return "unknown", "锁文件没钉引擎版本，跳过版本比对"
    if not engine_present():
        return "missing", f"没找到 {BINARY}：训练环境里没装 {KIND}"
    current = version()
    if current is None:
        return "unknown", "认不出本机引擎版本，跳过版本比对"
    if current != locked_version:
        return "mismatch", (
            f"引擎版本不符：工程钉 {KIND} {locked_version}，本机装的是 {current}"
        )
    return "ok", f"引擎版本一致（{KIND} {current}）"


def install_command(locked_version: str) -> str:
    """按工程钉的版本装引擎的命令：优先用引擎解释器自己的 pip。"""
    interpreter = engine_python()
    pip = f"{interpreter} -m pip" if interpreter else "pip"
    return f"{pip} install {KIND}=={locked_version}"


# 引擎每个 logging step 往 stdout 打一行 dict：loss/learning_rate/epoch/grad_norm。
# eval_loss / tokens_per_s 是监控规则表（ADR-0019）要的两项：收行只认 loss（训练行）
# 或 eval_loss（eval 行），行里出现哪个键就收哪个键；收尾汇总行没有这两个键，不收。
# tokens_per_s 在 LF 0.9.5 日志里尚未实测（#18）：解析不到就「缺」，监控侧不得用它
# 触发告警，这里不做任何缺省补值。
METRIC_KEYS = (
    "loss",
    "learning_rate",
    "epoch",
    "grad_norm",
    "eval_loss",
    "tokens_per_s",
    "rewards/chosen",
    "rewards/rejected",
    "rewards/margins",
    "reward",
    "kl",
    "clip_ratio",
)
# 报错行：平台要能说清「这次为什么挂了」。
ERROR_MARKERS = ("Traceback (most recent call last)", "Error:", "error:", "Exception:")
# OOM 的特征行：引擎分配显存时炸。
OOM_MARKERS = (
    "CUDA out of memory",
    "OutOfMemoryError",
    "out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
)


def diagnose(output: str) -> dict[str, Any]:
    """引擎输出里的失败原因：OOM 还是别的引擎错误。

    认不出具体原因就说引擎错误，不编：诊断是用来指路的，不是用来猜的。
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        if any(marker in line for marker in OOM_MARKERS):
            return {"code": "OOM", "message": line[:300]}
    for line in reversed(lines):
        if any(marker in line for marker in ERROR_MARKERS):
            return {"code": "ENGINE_ERROR", "message": line[:300]}
    return {"code": "ENGINE_ERROR", "message": "引擎退出但日志里没有报错行"}


def _number(value: Any) -> Any:
    """引擎把数字打成字符串（'5e-05'）；能转就转，转不了原样留着。"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _read_log(log_path: Path) -> str:
    """读日志文本；读不到返回空串。"""
    if not log_path.is_file():
        return ""
    try:
        return log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _metric_rows(text: str) -> list[dict[str, Any]]:
    """日志里的指标行：训练行（含 loss）与 eval 行（含 eval_loss）。

    收行只认 loss / eval_loss 这两个「这是一次 step 或一次 eval」的标记；
    收尾汇总行只有 train_loss/train_runtime/epoch，不能算一步。
    行是 Python dict 的字面量，用 ast.literal_eval 解析（不用 eval）。
    """
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            payload = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            continue
        if not isinstance(payload, dict):
            continue
        if "loss" not in payload and "eval_loss" not in payload:
            continue
        rows.append({key: _number(payload[key]) for key in METRIC_KEYS if key in payload})
    return rows


def _metric_points(text: str) -> list[dict[str, Any]]:
    """只要训练点（含 loss）；eval 行不进步数，也不进 loss 折线。"""
    return [row for row in _metric_rows(text) if "loss" in row]


def _error_line(text: str) -> str:
    """日志里的报错行：取最后一条（后面那句通常最具体）。"""
    error = ""
    for line in text.splitlines():
        stripped = line.strip()
        if any(marker in stripped for marker in ERROR_MARKERS):
            error = stripped[:200]
    return error


def _epoch_index(points: list[dict[str, Any]]) -> int:
    """epoch 分数回绕了几次（引擎每轮从头记 epoch）。"""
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


def parse_metrics_text(text: str) -> dict[str, Any]:
    """从日志文本解析训练指标与错误摘要；空文本返回空字典。"""
    if not text:
        return {}
    rows = parse_metric_rows_text(text)
    error = _error_line(text)
    if not rows:
        return {"error": error} if error else {}
    train = [row for row in rows if "loss" in row]
    # 最后一个训练点给 loss/lr；若它后面还有 eval 行，用 eval 行的 epoch（进度不倒退）。
    latest = dict(train[-1]) if train else {}
    latest.update(rows[-1])
    return {
        **latest,
        "steps": len(train),
        "epoch_index": _epoch_index(train),
        "error": error,
    }


def parse_metrics(log_path: Path) -> dict[str, Any]:
    """从引擎日志里读出训练指标（PRD US-RUN-002）。

    没有指标行就返回空 dict 或只带 error，不猜。
    """
    return parse_metrics_text(_read_log(log_path))


def parse_metric_rows_text(text: str) -> list[dict[str, Any]]:
    """从日志文本解析全部指标行（含 loss 与 eval_loss，保留 NaN/Inf 供规则检测）。"""
    return _metric_rows(text)


def parse_metric_rows(log_path: Path) -> list[dict[str, Any]]:
    """日志里的全部指标行（含训练 loss 行与 eval_loss 行），供监控规则评估使用。"""
    return parse_metric_rows_text(_read_log(log_path))


def parse_metric_series(log_path: Path) -> list[dict[str, Any]]:
    """日志里的指标序列：每个 logging step 一点，给折线用（PRD US-UI-004）。"""
    return _metric_points(_read_log(log_path))
