"""纯领域动态运行时规划与 CUDA wheel 选型器（ADR-0033）。

只依赖标准库、Pydantic 与 core 内部契约（errors/hardware/spec），
不包含任何训练引擎字面量、容器执行或远端连接逻辑。
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from ftflow.core import hardware, platform_ops
from ftflow.core.errors import EXIT_NO_RUNTIME, EXIT_PREFLIGHT, FtwError
from ftflow.core.spec import Strict

DEFAULT_GPU_IMAGE = "ftflow-train-gpu:0.1"
DEFAULT_RUNTIME_IMAGE = "ftflow-runtime:0.1"
MIN_CUDA_VERSION: tuple[int, int] = (11, 8)
MIN_REUSABLE_TORCH_VERSION: tuple[int, int] = (2, 6)
MAX_REUSABLE_TORCH_MAJOR = 3
FLASH_ATTN_MIN_CC = 8.0
MANAGED_VENV_RELATIVE_PYTHON = ".ftflow/venv/bin/python"
ENV_PROBE_TIMEOUT_S = 5
TRAIN_BINARY_ENV_VAR = "FTFLOW_TRAIN_BINARY"

DOCKERENV_PATH = Path("/.dockerenv")
CONTAINERENV_PATH = Path("/run/.containerenv")

_CUDA_VERSION_RE = re.compile(r"(\d+)\.(\d+)(?:\.\d+)?", re.ASCII)
_TORCH_VERSION_RE = re.compile(
    r"(\d+)\.(\d+)(?:\.\d+)?(?:\.post\d+)?(?:\+[A-Za-z0-9.]+)?", re.ASCII
)
_TORCH_PROBE_CODE = (
    "import json, torch;"
    "print(json.dumps({'version': getattr(torch, '__version__', None),"
    " 'cuda': getattr(getattr(torch, 'version', None), 'cuda', None)}))"
)

ContainerEngine = Literal["podman", "docker"]

# CUDA wheel 选型表：(min_major_minor, cuda_tag, torch_version, torch_index_url)，按版本降序。
# 注意：cu130 / 2.15.0 已与 docker/ftflow-train-gpu.Dockerfile:5-8 对齐并在 CUDA 13 宿主实测；
# cu124 / cu121 / cu118 的 torch_version 常量与 wheel index URL 尚未在真实 GPU 宿主核验，
# 不在此填入任何未经实测的 SHA-256 摘要（AGENTS.md §0.3）。
CUDA_WHEEL_TABLE: tuple[tuple[tuple[int, int], str, str, str], ...] = (
    ((13, 0), "cu130", "2.15.0", ""),
    ((12, 4), "cu124", "2.6.0", "https://download.pytorch.org/whl/cu124"),
    ((12, 1), "cu121", "2.5.1", "https://download.pytorch.org/whl/cu121"),
    ((11, 8), "cu118", "2.5.1", "https://download.pytorch.org/whl/cu118"),
)


class TargetEnvironment(Strict):
    """目标机运行环境快照，作为动态执行模式选型的唯一纯数据输入。"""

    os_name: str = ""
    arch: str = "unknown"
    accelerator: Literal["cuda", "mps", "cpu"] = "cpu"
    driver_version: str | None = None
    cuda_max_version: str | None = None
    gpu_name: str | None = None
    gpu_count: int = 0
    compute_capability: float | None = None
    uid_gid: str | None = None
    podman_available: bool = False
    podman_working: bool = False
    docker_available: bool = False
    docker_working: bool = False
    in_container_instance: bool = False
    python_executable: str | None = None
    python_version: str | None = None
    torch_version: str | None = None
    torch_cuda_version: str | None = None
    engine_cli_present: bool = False
    managed_venv_exists: bool = False
    managed_venv_python: str | None = None
    disk_free_gb: int | None = None
    source: Literal["local", "remote"] = "local"


class CudaWheelSpec(Strict):
    """与驱动 CUDA 上限和显卡架构匹配的 PyTorch wheel 及注意力后端选择。"""

    cuda_tag: str
    torch_version: str
    torch_index_url: str
    install_flash_attn: bool = False
    attention_backend: Literal["sdpa", "flash_attn"] = "sdpa"


class ExecutionPlan(Strict):
    """运行规划输出：执行模式、容器引擎/镜像构建参数或受管 venv 路径。"""

    mode: Literal["container", "managed_venv", "host"]
    engine: ContainerEngine | None = None
    image: str | None = None
    build_args: dict[str, str] = Field(default_factory=dict)
    cuda_wheel: CudaWheelSpec | None = None
    python_executable: str | None = None
    needs_venv_bootstrap: bool = False
    reuse_system_torch: bool = False
    fallback_used: bool = False
    training_backend: str | None = None
    reasons: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class PlanOptions:
    """规划选项：请求模式、首选容器引擎、镜像覆盖、GPU 与 FlashAttention 开关。"""

    requested_mode: Literal["auto", "container", "host"] = "auto"
    preferred_engine: ContainerEngine = "podman"
    image: str | None = None
    gpu: str = "all"
    allow_flash_attn: bool = False
    training_backend: str | None = None


def parse_cuda_version(raw: str | None) -> tuple[int, int] | None:
    """严格解析 major.minor（可选 .patch）CUDA 版本串，空值或脏串返回 None。"""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    match = _CUDA_VERSION_RE.fullmatch(text)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)))


def select_cuda_wheel(
    cuda_max_version: str | None,
    compute_capability: float | None = None,
    *,
    accelerator: str = "cuda",
    allow_flash_attn: bool = False,
) -> CudaWheelSpec | None:
    """按驱动 CUDA 上限选择最高兼容 wheel 档位；低于 11.8 抛 EXIT_PREFLIGHT。"""
    if accelerator != "cuda":
        return None
    parsed = parse_cuda_version(cuda_max_version)
    if parsed is None:
        return None
    if parsed < MIN_CUDA_VERSION:
        min_text = f"{MIN_CUDA_VERSION[0]}.{MIN_CUDA_VERSION[1]}"
        raise FtwError(
            f"驱动 CUDA 版本过低：{parsed[0]}.{parsed[1]}（最低要求 {min_text}）",
            code=EXIT_PREFLIGHT,
            hint=f"请升级 NVIDIA 驱动至支持 CUDA >= {min_text} 的版本",
        )
    use_flash = (
        allow_flash_attn is True
        and compute_capability is not None
        and compute_capability >= FLASH_ATTN_MIN_CC
    )
    for min_ver, cuda_tag, torch_version, torch_index_url in CUDA_WHEEL_TABLE:
        if parsed >= min_ver:
            return CudaWheelSpec(
                cuda_tag=cuda_tag,
                torch_version=torch_version,
                torch_index_url=torch_index_url,
                install_flash_attn=use_flash,
                attention_backend="flash_attn" if use_flash else "sdpa",
            )
    return None


def build_args_from_wheel(wheel: CudaWheelSpec | None) -> dict[str, str]:
    """将 CUDA wheel 选择转换为 GPU Dockerfile 对应的 build-args 映射。"""
    if wheel is None:
        return {}
    return {
        "TORCH_VERSION": wheel.torch_version,
        "TORCH_INDEX_URL": wheel.torch_index_url,
        "INSTALL_FLASH_ATTN": "1" if wheel.install_flash_attn else "0",
    }


def _select_container_engine(
    env: TargetEnvironment, preferred: ContainerEngine
) -> tuple[ContainerEngine | None, bool]:
    working: dict[ContainerEngine, bool] = {
        "podman": env.podman_working,
        "docker": env.docker_working,
    }
    other: ContainerEngine = "docker" if preferred == "podman" else "podman"
    if working[preferred]:
        return (preferred, False)
    if working[other]:
        return (other, True)
    return (None, False)


def _container_plan(
    opts: PlanOptions,
    selected: ContainerEngine,
    fallback_used: bool,
    cuda_wheel: CudaWheelSpec | None,
    use_gpu: bool,
) -> ExecutionPlan:
    image = opts.image or (DEFAULT_GPU_IMAGE if use_gpu else DEFAULT_RUNTIME_IMAGE)
    if fallback_used:
        reasons = [f"首选容器引擎 {opts.preferred_engine} 不可用，已回退到 {selected}"]
    else:
        reasons = [f"使用容器引擎 {selected}"]
    if cuda_wheel is not None:
        reasons.append(
            f"匹配 CUDA wheel {cuda_wheel.cuda_tag}"
            f" (torch=={cuda_wheel.torch_version}, attn={cuda_wheel.attention_backend})"
        )
    return ExecutionPlan(
        mode="container",
        engine=selected,
        image=image,
        build_args=build_args_from_wheel(cuda_wheel),
        cuda_wheel=cuda_wheel,
        fallback_used=fallback_used,
        reasons=reasons,
    )


def _torch_version_reusable(torch_version: str | None) -> bool:
    """解析 leading major.minor，仅复用 [2.6, 3.0) 的 torch 以满足 bitsandbytes==0.51.0。"""
    if not isinstance(torch_version, str):
        return False
    text = torch_version.strip()
    if not text:
        return False
    match = _TORCH_VERSION_RE.fullmatch(text)
    if match is None:
        return False
    major, minor = int(match.group(1)), int(match.group(2))
    return MIN_REUSABLE_TORCH_VERSION <= (major, minor) < (MAX_REUSABLE_TORCH_MAJOR, 0)


def _can_reuse_system_torch(env: TargetEnvironment, use_gpu: bool, torch_ok: bool) -> bool:
    return bool(
        use_gpu
        and torch_ok
        and env.python_executable
        and _torch_version_reusable(env.torch_version)
    )


def _torch_cuda_compatible(
    torch_cuda_version: str | None, cuda_max_version: str | None
) -> bool:
    torch_cuda = parse_cuda_version(torch_cuda_version)
    cuda_max = parse_cuda_version(cuda_max_version)
    if torch_cuda is None or torch_cuda < MIN_CUDA_VERSION:
        return False
    return cuda_max is not None and torch_cuda <= cuda_max


def _no_container_reason(env: TargetEnvironment) -> str:
    if env.in_container_instance:
        return "检测到当前处于容器实例内（不支持嵌套容器），改用 managed_venv"
    if env.podman_available or env.docker_available:
        return "检测到容器 CLI 但守护进程不可用，改用 managed_venv"
    return "未检测到可用容器引擎（podman/docker），改用 managed_venv"


def _managed_venv_plan(
    env: TargetEnvironment,
    use_gpu: bool,
    cuda_wheel: CudaWheelSpec | None,
) -> ExecutionPlan:
    reasons = [_no_container_reason(env)]
    torch_ok = (not use_gpu) or _torch_cuda_compatible(
        env.torch_cuda_version, env.cuda_max_version
    )
    if env.engine_cli_present and env.torch_version and torch_ok and env.python_executable:
        reasons.append("检测到预装训练 CLI 与兼容 torch，直接复用现有 Python 环境")
        return ExecutionPlan(
            mode="managed_venv",
            cuda_wheel=cuda_wheel,
            python_executable=env.python_executable,
            needs_venv_bootstrap=False,
            reasons=reasons,
        )
    if env.engine_cli_present and env.torch_version and not torch_ok:
        reasons.append(
            f"预装 torch CUDA ({env.torch_cuda_version}) 与驱动 CUDA ({env.cuda_max_version}) "
            "不兼容或缺失，不能直接复用"
        )
    if env.engine_cli_present and env.torch_version and not env.python_executable:
        reasons.append("未检测到可用 Python 解释器路径，不能直接复用预装环境")
    reuse_system_torch = _can_reuse_system_torch(env, use_gpu, torch_ok)
    if env.managed_venv_exists and env.managed_venv_python:
        reasons.append(f"复用已有受管 venv：{env.managed_venv_python}")
        return ExecutionPlan(
            mode="managed_venv",
            cuda_wheel=cuda_wheel,
            python_executable=env.managed_venv_python,
            needs_venv_bootstrap=False,
            reuse_system_torch=reuse_system_torch,
            reasons=reasons,
        )
    if reuse_system_torch:
        reasons.append(
            "检测到预装兼容 CUDA torch（>=2.6），"
            "引导受管 venv 时复用系统 site-packages 避免重下 PyTorch"
        )
    reasons.append("未检测到可用受管 venv，需要执行环境引导（bootstrap）")
    return ExecutionPlan(
        mode="managed_venv",
        cuda_wheel=cuda_wheel,
        python_executable=env.managed_venv_python or MANAGED_VENV_RELATIVE_PYTHON,
        needs_venv_bootstrap=True,
        reuse_system_torch=reuse_system_torch,
        reasons=reasons,
    )


def decide_execution_plan(
    env: TargetEnvironment, options: PlanOptions | None = None
) -> ExecutionPlan:
    """根据目标环境快照与选项计算确定性执行计划（纯函数，无副作用）。"""
    opts = options or PlanOptions()
    use_gpu = env.accelerator == "cuda" and opts.gpu != "none"
    cuda_wheel = (
        select_cuda_wheel(
            env.cuda_max_version,
            env.compute_capability,
            accelerator=env.accelerator,
            allow_flash_attn=opts.allow_flash_attn,
        )
        if use_gpu
        else None
    )
    if opts.requested_mode == "host":
        plan = ExecutionPlan(
            mode="host",
            python_executable=env.python_executable,
            cuda_wheel=cuda_wheel,
            reasons=["显式指定 requested_mode=host，使用宿主 Python 环境"],
        )
        return plan.model_copy(update={"training_backend": opts.training_backend})
    selected, fallback_used = _select_container_engine(env, opts.preferred_engine)
    if opts.requested_mode == "container":
        if selected is None:
            raise FtwError(
                "未检测到可用容器引擎（podman/docker 守护进程均未就绪）",
                code=EXIT_NO_RUNTIME,
                hint="请启动 podman/docker 守护进程，或改用 requested_mode='auto'/'host'",
            )
        plan = _container_plan(opts, selected, fallback_used, cuda_wheel, use_gpu)
    elif env.os_name.lower() == "darwin" or env.accelerator == "mps":
        plan = ExecutionPlan(
            mode="host",
            python_executable=env.python_executable,
            reasons=["macOS/MPS 环境默认使用宿主 Python 执行"],
        )
    elif selected is not None:
        plan = _container_plan(opts, selected, fallback_used, cuda_wheel, use_gpu)
    else:
        plan = _managed_venv_plan(env, use_gpu, cuda_wheel)
    return plan.model_copy(update={"training_backend": opts.training_backend})


def _probe_container_engine(name: ContainerEngine) -> tuple[bool, bool]:
    binary = shutil.which(name)
    if binary is None:
        return (False, False)
    try:
        completed = subprocess.run(
            [binary, "info"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=ENV_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return (True, False)
    return (True, completed.returncode == 0)


def _probe_torch_versions() -> tuple[str | None, str | None]:
    if not sys.executable:
        return (None, None)
    try:
        completed = subprocess.run(
            [sys.executable, "-c", _TORCH_PROBE_CODE],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=ENV_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return (None, None)
    if completed.returncode != 0:
        return (None, None)
    try:
        payload = json.loads(completed.stdout.strip())
    except json.JSONDecodeError:
        return (None, None)
    if not isinstance(payload, dict):
        return (None, None)
    version = payload.get("version")
    cuda = payload.get("cuda")
    return (
        version if isinstance(version, str) else None,
        cuda if isinstance(cuda, str) else None,
    )


def _detect_engine_cli(override: bool | None) -> bool:
    if override is not None:
        return bool(override)
    configured = os.environ.get(TRAIN_BINARY_ENV_VAR, "").strip()
    return bool(configured and shutil.which(configured))


def _safe_collect_hardware() -> hardware.HardwareProfile | None:
    try:
        return hardware.collect_local()
    except Exception:
        return None


def _detect_uid_gid() -> str | None:
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        return f"{os.getuid()}:{os.getgid()}"
    return None


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except (OSError, RuntimeError):
        return False


def _detect_managed_venv() -> tuple[bool, str | None]:
    try:
        managed_path = platform_ops.venv_executable(Path.home() / ".ftflow" / "venv", "python")
        if managed_path.is_file():
            return (True, str(managed_path))
    except (OSError, RuntimeError):
        return (False, None)
    return (False, None)


def collect_local_environment(
    *, engine_cli_present: bool | None = None
) -> TargetEnvironment:
    """采集本机运行环境快照；所有子探测均带超时与异常收敛，不向上抛出探测失败。"""
    hw = _safe_collect_hardware()
    podman_available, podman_working = _probe_container_engine("podman")
    docker_available, docker_working = _probe_container_engine("docker")
    in_container = _safe_exists(DOCKERENV_PATH) or _safe_exists(CONTAINERENV_PATH)
    managed_exists, managed_python = _detect_managed_venv()
    torch_version, torch_cuda_version = _probe_torch_versions()
    return TargetEnvironment(
        os_name=platform.system(),
        arch=hw.arch if hw is not None else "unknown",
        accelerator=hw.accelerator if hw is not None else "cpu",
        driver_version=hw.driver_version if hw is not None else None,
        cuda_max_version=hw.cuda_version if hw is not None else None,
        gpu_name=hw.gpu_name if hw is not None else None,
        gpu_count=hw.gpu_count if hw is not None else 0,
        compute_capability=hw.compute_capability if hw is not None else None,
        uid_gid=_detect_uid_gid(),
        podman_available=podman_available,
        podman_working=podman_working,
        docker_available=docker_available,
        docker_working=docker_working,
        in_container_instance=in_container,
        python_executable=sys.executable or None,
        python_version=platform.python_version(),
        torch_version=torch_version,
        torch_cuda_version=torch_cuda_version,
        engine_cli_present=_detect_engine_cli(engine_cli_present),
        managed_venv_exists=managed_exists,
        managed_venv_python=managed_python,
        disk_free_gb=hw.disk_free_gb if hw is not None else None,
        source="local",
    )
