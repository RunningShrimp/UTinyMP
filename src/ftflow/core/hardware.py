"""硬件画像：本机/远端的算力信息采集与缓存，给选型器当输入（03-selector §2）。

口径与既有模块对齐：
- nvidia-smi 查询模式照 core/vram.py（shutil.which + subprocess + 失败返回缺省，不猜）；
- 磁盘沿用 deploy/remote PREFLIGHT 的 `df -Pk $HOME` 口径（家目录所在盘）；
- 远端采集走已注册的公共 ssh 回调（core 不反向依赖 deploy，由 deploy.remote 注册或 runner 注入）。

字段判定规则（R3）：bf16_supported = CC≥8.0，CC 未知按 True（选型器会附「未确认」
警告）；MPS 是统一内存，vram_total_mib 恒为 None，显存上限按 memory_gb×0.6 折算。
Apple Silicon 的 bf16_supported=True 是推断口径（M 系 GPU 均支持 bf16，无官方矩阵可查）。

缓存落 `~/.ftflow/hardware/<target>.json`：collected_at 超 24 小时即重采；重采后
(gpu_name, driver_version, vram_total_mib) 指纹与缓存不符时新画像标 stale=True
——意思是「旧推荐基于旧画像，仅供参考」，警告不阻断（03-selector §2）。
"""

from __future__ import annotations

import ctypes
import json
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from ftflow.core.errors import FtwError
from ftflow.core.spec import Strict

BINARY = "nvidia-smi"
QUERY_ARGS = (
    "--query-gpu=name,memory.total,driver_version,compute_cap",
    "--format=csv,noheader,nounits",
)
# 只是问一句硬件信息，不该卡住选型；与 vram.SAMPLE_TIMEOUT_S 同量级。
PROBE_TIMEOUT_S = 20.0
# bf16 硬件支持从 Ampere（CC 8.0）起算（03-selector §3 R3）。
CC_BF16_MIN = 8.0
# 缓存有效期：超过就重采（03-selector §2）。
CACHE_TTL_HOURS = 24.0
# 指纹字段：这三样变了，旧推荐就不可信。
FINGERPRINT_FIELDS = ("gpu_name", "driver_version", "vram_total_mib")
# target 进缓存文件名，只收安全字符集（AGENTS §2.4 边界校验）。
TARGET_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# 远端采集脚本：一次 ssh 往返拿全部字段，printf 管道分隔（照 PROBE/PREFLIGHT 惯例）。
# 第 1 段只问 nvidia-smi 在不在：在但查不动（驱动坏了）要和「根本没卡」分开标 stale。
# 其余为 nvidia-smi 查询 + df（PREFLIGHT 磁盘口径）+ uname -m + /proc/meminfo。
# sed/awk 里的单引号与反斜杠由远端 shell 解析，ssh 只传一个 argv。
HARDWARE_SCRIPT = (
    'printf "%s|%s|%s|%s|%s|%s|%s" '
    '"$(command -v nvidia-smi || echo none)" '
    '"$(nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap '
    '--format=csv,noheader,nounits 2>/dev/null | head -1)" '
    '"$(nvidia-smi -L 2>/dev/null | wc -l)" '
    '"$(nvidia-smi 2>/dev/null | sed -n \'s/.*CUDA Version: \\([0-9.]*\\).*/\\1/p\' | head -1)" '
    '"$(df -Pk "$HOME" | awk \'NR==2{print $4}\')" '
    '"$(uname -m)" '
    '"$(awk \'/MemTotal/{print int($2/1024)}\' /proc/meminfo 2>/dev/null)"'
)

# torch 探测（照 adapters/llamafactory.has_gpu 的模式）：先 CUDA 后 MPS，都没有算 none。
TORCH_PROBE_CODE = (
    "import torch;"
    "m=getattr(torch.backends,'mps',None);"
    "print('cuda' if torch.cuda.is_available()"
    " else ('mps' if m and m.is_available() else 'none'))"
)


class HardwareProfile(Strict):
    """一台目标机的算力画像（03-selector §2）。stale=True 表示画像不完整或已换代。"""

    target: str = "local"
    accelerator: Literal["cuda", "mps", "cpu"] = "cpu"
    gpu_name: str | None = None
    gpu_count: int = 1
    vram_total_mib: int | None = None
    compute_capability: float | None = None
    bf16_supported: bool = False
    driver_version: str | None = None
    cuda_version: str | None = None
    memory_gb: int | None = None
    disk_free_gb: int | None = None
    arch: Literal["x86_64", "arm64", "unknown"] = "unknown"
    collected_at: str = ""
    stale: bool = False


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _arch_of(machine: str) -> Literal["x86_64", "arm64", "unknown"]:
    lowered = machine.lower()
    if lowered in {"x86_64", "amd64"}:
        return "x86_64"
    if lowered in {"arm64", "aarch64"}:
        return "arm64"
    return "unknown"


def _run(argv: list[str]) -> subprocess.CompletedProcess[str] | None:
    """跑一条只读探测命令；任何失败都返回 None，不向上抛（探测不该炸选型）。"""
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _probe_torch_accelerator() -> str | None:
    """引擎解释器口径的 torch 探测：cuda/mps/none；查不出来 None（不能当没有卡）。"""
    completed = _run([sys.executable, "-c", TORCH_PROBE_CODE])
    if completed is None or completed.returncode != 0:
        return None
    answer = completed.stdout.strip()
    return answer if answer in {"cuda", "mps", "none"} else None


def _is_apple_silicon() -> bool:
    """darwin + arm64 即 Apple Silicon：M 系整机必带可训练的 MPS GPU（推断口径）。"""
    return sys.platform == "darwin" and platform.machine() == "arm64"


class _MemoryStatusEx(ctypes.Structure):
    """Win32 MEMORYSTATUSEX 结构体（固定 64 字节）。"""

    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _windows_memory_gb() -> int | None:
    """通过 Win32 GlobalMemoryStatusEx 读取物理内存容量（GB）。"""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        global_mem = kernel32.GlobalMemoryStatusEx
        global_mem.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
        global_mem.restype = wintypes.BOOL
        if not global_mem(ctypes.byref(status)):
            return None
    except (AttributeError, OSError):
        return None
    return int(status.ullTotalPhys) // (1024**3)


def _memory_gb() -> int | None:
    """系统内存（GB）：win32 走 GlobalMemoryStatusEx，mac 用 sysctl，Linux 读 /proc/meminfo。"""
    if sys.platform == "win32":
        return _windows_memory_gb()
    if sys.platform == "darwin":
        completed = _run(["sysctl", "-n", "hw.memsize"])
        if completed is not None and completed.returncode == 0:
            try:
                return int(completed.stdout.strip()) // (1024**3)
            except ValueError:
                return None
        return None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return kb // (1024**2)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _disk_free_gb() -> int | None:
    """家目录所在盘的可用空间（GB）：与远端 PREFLIGHT 的 df $HOME 口径一致。"""
    try:
        return shutil.disk_usage(Path.home()).free // (1024**3)
    except OSError:
        return None


def _bf16_by_cc(cc: float | None) -> bool:
    """R3 判定：CC≥8.0 确认支持；CC 未知先按支持（选型器附「未确认」警告）。"""
    return cc is None or cc >= CC_BF16_MIN


def _cuda_profile(target: str, gpu_lines: list[str]) -> HardwareProfile:
    """nvidia-smi 查到了卡：按 CSV 行解析，解析不了的字段留 None。"""
    stale = False
    name = memory_mib = driver = cc = None
    first = gpu_lines[0].strip()
    fields = [field.strip() for field in first.split(",")]
    if len(fields) >= 4:
        name = fields[0] or None
        try:
            memory_mib = int(fields[1])
            cc = float(fields[3])
        except ValueError:
            stale = True
        driver = fields[2] or None
    else:
        stale = True
    cuda_version = None
    # query-gpu 没有 CUDA 版本字段，只能从横幅读；读不到就 None。
    banner = _run([BINARY])
    if banner is not None and banner.returncode == 0:
        match = re.search(r"CUDA Version\s*:\s*([0-9.]+)", banner.stdout)
        cuda_version = match.group(1) if match else None
    return HardwareProfile(
        target=target,
        accelerator="cuda",
        gpu_name=name,
        gpu_count=max(1, len(gpu_lines)),
        vram_total_mib=memory_mib,
        compute_capability=cc,
        bf16_supported=_bf16_by_cc(cc),
        driver_version=driver,
        cuda_version=cuda_version,
        memory_gb=_memory_gb(),
        disk_free_gb=_disk_free_gb(),
        arch=_arch_of(platform.machine()),
        collected_at=_now_iso(),
        stale=stale,
    )


def collect_local() -> HardwareProfile:
    """采本机画像：nvidia-smi → cuda；否则 torch 探测 / Apple Silicon 推断 → mps；再退 cpu。"""
    binary = shutil.which(BINARY)
    if binary is not None:
        query = _run([binary, *QUERY_ARGS])
        if query is not None and query.returncode == 0:
            gpu_lines = [line for line in query.stdout.splitlines() if line.strip()]
            if gpu_lines:
                return _cuda_profile("local", gpu_lines)
    torch_answer = _probe_torch_accelerator()
    if torch_answer == "cuda":
        # torch 认得 CUDA 但 nvidia-smi 不在：容量问不到，预算由选型器标「无法筛查」。
        return HardwareProfile(
            target="local",
            accelerator="cuda",
            bf16_supported=True,
            memory_gb=_memory_gb(),
            disk_free_gb=_disk_free_gb(),
            arch=_arch_of(platform.machine()),
            collected_at=_now_iso(),
            stale=True,
        )
    if torch_answer == "mps" or (torch_answer is None and _is_apple_silicon()):
        # torch 探测失败时按 Apple Silicon 推断：控制面 venv 常没装 torch，机器却有 MPS。
        return HardwareProfile(
            target="local",
            accelerator="mps",
            bf16_supported=True,
            memory_gb=_memory_gb(),
            disk_free_gb=_disk_free_gb(),
            arch=_arch_of(platform.machine()),
            collected_at=_now_iso(),
        )
    return HardwareProfile(
        target="local",
        accelerator="cpu",
        gpu_count=0,
        bf16_supported=False,
        memory_gb=_memory_gb(),
        disk_free_gb=_disk_free_gb(),
        arch=_arch_of(platform.machine()),
        collected_at=_now_iso(),
    )


RemoteRunner = Callable[[Path, str, str], str]
_REMOTE_RUNNER: RemoteRunner | None = None


def register_remote_runner(fn: RemoteRunner | None) -> None:
    """注册远端脚本执行器（由 deploy.remote 模块加载时注入，避免 core 反向依赖 deploy）。"""
    global _REMOTE_RUNNER
    _REMOTE_RUNNER = fn


def _remote_script_output(root: Path, alias: str, script: str) -> str:
    """经已注册的远端执行器跑采集脚本；未注册或执行失败抛 FtwError（退出码 13）。"""
    if _REMOTE_RUNNER is None:
        raise FtwError(
            f"远端硬件探测失败：{alias}：未注册远端执行器",
            code=13,
            hint="先导入 ftflow.deploy.remote 或通过 runner 参数注入执行器",
        )
    return _REMOTE_RUNNER(root, alias, script)


def collect_remote(
    alias: str,
    root: Path | None,
    *,
    runner: RemoteRunner | None = None,
) -> HardwareProfile:
    """采远端画像：一条 ssh 往返；字段拿不到就留 None 并标 stale（警告不阻断）。"""
    if root is None:
        raise FtwError("远端画像需要 workspace 根目录", hint="先 init workspace 并登记目标")
    stale = False
    execute = runner if runner is not None else _remote_script_output
    try:
        output = execute(root, alias, HARDWARE_SCRIPT)
    except FtwError:
        # 连不上/远端命令失败：给一份「全缺」画像，别让选型器拿到半个假数字。
        return HardwareProfile(
            target=alias,
            accelerator="cpu",
            bf16_supported=False,
            arch="unknown",
            collected_at=_now_iso(),
            stale=True,
        )
    parts = [part.strip() for part in output.strip().split("|")]
    if len(parts) != 7:
        stale = True
        parts += [""] * (7 - len(parts))
    smi_path, gpu_line, gpu_count_text, cuda_version, disk_kb_text, arch_text, mem_mb_text = parts
    accelerator: Literal["cuda", "mps", "cpu"] = "cpu"
    gpu_name = vram_total_mib = driver = cc = None
    gpu_count = 0
    if smi_path and smi_path != "none":
        # nvidia-smi 在但查询空：工具在、数据拿不到，必须标 stale，不能装作「没卡」。
        fields = [field.strip() for field in gpu_line.split(",")]
        if len(fields) >= 4 and fields[0]:
            accelerator = "cuda"
            gpu_name = fields[0]
            driver = fields[2] or None
            try:
                vram_total_mib = int(fields[1])
                cc = float(fields[3])
            except ValueError:
                stale = True
            try:
                gpu_count = max(1, int(gpu_count_text))
            except ValueError:
                gpu_count = 1
                stale = True
        else:
            stale = True
    disk_free_gb = None
    if disk_kb_text.isdigit():
        disk_free_gb = int(disk_kb_text) // (1024**2)
    else:
        stale = True
    memory_gb = None
    if mem_mb_text.isdigit():
        memory_gb = int(mem_mb_text) // 1024
    else:
        stale = True
    return HardwareProfile(
        target=alias,
        accelerator=accelerator,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        vram_total_mib=vram_total_mib,
        compute_capability=cc,
        bf16_supported=_bf16_by_cc(cc) if accelerator == "cuda" else False,
        driver_version=driver,
        cuda_version=cuda_version or None,
        memory_gb=memory_gb,
        disk_free_gb=disk_free_gb,
        arch=_arch_of(arch_text),
        collected_at=_now_iso(),
        stale=stale,
    )


def _check_target(target: str) -> str:
    if not TARGET_RE.match(target):
        raise FtwError(
            f"目标名非法：{target}",
            hint="目标别名只允许字母、数字、点、下划线与连字符",
        )
    return target


def cache_path(target: str) -> Path:
    """画像缓存文件：~/.ftflow/hardware/<target>.json（target 已校验）。"""
    return Path.home() / ".ftflow" / "hardware" / f"{_check_target(target)}.json"


def load_cached(target: str) -> HardwareProfile | None:
    """读缓存画像；文件缺失/损坏/形状不对都返回 None，不猜。"""
    path = cache_path(target)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return HardwareProfile.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def save_cache(profile: HardwareProfile) -> Path:
    """把画像写进缓存：目录不存在就建（首次采集的常规路径）。"""
    path = cache_path(profile.target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(profile.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def _age_hours(profile: HardwareProfile) -> float | None:
    """画像年龄（小时）；collected_at 读不懂按已过期（None）。"""
    if not profile.collected_at:
        return None
    try:
        collected = datetime.fromisoformat(profile.collected_at)
    except ValueError:
        return None
    if collected.tzinfo is None:
        collected = collected.replace(tzinfo=UTC)
    return (datetime.now(UTC) - collected).total_seconds() / 3600


def _is_fresh(profile: HardwareProfile) -> bool:
    age = _age_hours(profile)
    return age is not None and age <= CACHE_TTL_HOURS


def _fingerprint(profile: HardwareProfile) -> tuple[str | None, ...]:
    return tuple(getattr(profile, field) for field in FINGERPRINT_FIELDS)


def profile(target: str = "local", root: Path | None = None,
            refresh: bool = False) -> HardwareProfile:
    """取目标画像：缓存新鲜直接回，过期/refresh 才重采；指纹变了标 stale。

    target="local" 走本机采集；其余按目标别名走远端（root 是 workspace 根）。
    refresh 只跳过「新鲜即用」，指纹比对始终做：重采后与上一份画像不同，
    就说明旧推荐不可信（03-selector §2），新画像带 stale 让上层出警告。
    """
    _check_target(target)
    cached = load_cached(target)
    if cached is not None and not refresh and _is_fresh(cached):
        return cached
    fresh = collect_local() if target == "local" else collect_remote(target, root)
    if cached is not None and _fingerprint(cached) != _fingerprint(fresh):
        # 硬件换代（换卡/换驱动/显存变了）：旧推荐不可信，新画像带 stale 让上层出警告。
        fresh.stale = True
    save_cache(fresh)
    return fresh


def expired_after(hours: float = CACHE_TTL_HOURS) -> str:
    """`hours` 小时前的时间戳：测试构造过期缓存用。"""
    return (datetime.now(UTC) - timedelta(hours=hours)).isoformat(timespec="seconds")
