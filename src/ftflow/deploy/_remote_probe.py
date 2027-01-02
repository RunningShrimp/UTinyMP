"""远端环境/硬件探测、镜像与容器命令、工程同步、产物拉回、最小包打包与启动脚本渲染。"""

from __future__ import annotations

import hmac
import math
import os
import re
import shlex
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol

import ftflow
from ftflow.adapters import container
from ftflow.core import fs, hardware, paths, runner, runtime_plan
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.deploy._remote_ssh import (
    AGENT_DIR,
    AGENT_DIR_SFTP,
    EXIT_ENV_PRECHECK,
    EXIT_REMOTE_VERIFY,
    RunFn,
    SshHooks,
    _failure_code,
    _failure_hint,
    _known_hosts_path,
    _quote_remote_path,
    _remote_call,
    _run,
    scp_argv,
    scp_from_argv,
    ssh_argv,
)
from ftflow.deploy.remote_agent import build_hash

ENV_PROBE_TIMEOUT = 40
IMAGE_TAG_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# 共享 Python 候选列表：先查 PATH 版本化解释器，再查常见云卡 conda/mamba 环境。
_PYTHON_CANDIDATES = (
    'python3.13 python3.12 python3.11 python3 '
    '/opt/homebrew/bin/python3 /usr/local/bin/python3 '
    '"$HOME"/miniconda3/envs/*/bin/python "$HOME"/anaconda3/envs/*/bin/python '
    '/opt/conda/envs/*/bin/python /usr/local/miniconda3/envs/*/bin/python '
    '/usr/local/anaconda3/envs/*/bin/python '
    '"$HOME"/miniconda3/bin/python "$HOME"/anaconda3/bin/python '
    '/opt/conda/bin/python /usr/local/miniconda3/bin/python '
    '/usr/local/anaconda3/bin/python'
)

_ENV_PYTHON_DETECT = (
    'py="$(command -v python3 2>/dev/null || true)"; '
    'py_ok=no; '
    'if [ -n "$py" ]; then '
    '_pv="$("$py" -c \'import sys;print("%d.%d"%sys.version_info[:2])\' 2>/dev/null)" || _pv=""; '
    'case "$_pv" in 3.1[1-9]|3.[2-9][0-9]) py_ok=yes;; esac; '
    'fi; '
    'if [ "$py_ok" != "yes" ]; then '
    f'for _p in {_PYTHON_CANDIDATES}; do '
    'case "$_p" in '
    '/*) [ -f "$_p" ] && [ -x "$_p" ] || continue;; '
    '*) command -v "$_p" >/dev/null 2>&1 || continue;; '
    'esac; '
    '_pv="$("$_p" -c \'import sys;print("%d.%d"%sys.version_info[:2])\' 2>/dev/null)" || continue; '
    'case "$_pv" in 3.1[1-9]|3.[2-9][0-9]) '
    'case "$_p" in '
    '/*) py="$_p";; '
    '*) py="$(command -v "$_p" 2>/dev/null || printf \'%s\' "$_p")";; '
    'esac; '
    'break;; esac; '
    'done; fi; '
)

_CONTAINER_DETECT_SCRIPT = (
    'inc=no; '
    'if [ -e /.dockerenv ] || [ -e /run/.containerenv ]; then inc=yes; '
    'elif [ -r /proc/1/cgroup ] && '
    "grep -Eq 'docker|kubepods|containerd|libpod|lxc' /proc/1/cgroup 2>/dev/null; then inc=yes; "
    'fi; '
    '_p1=""; '
    'if [ -r /proc/1/comm ]; then IFS= read -r _p1 < /proc/1/comm || true; fi; '
    'if [ "$inc" = "no" ] && [ -n "$_p1" ]; then '
    'case "$_p1" in tini|dumb-init|docker-init|catatonit) inc=yes;; esac; '
    'fi; '
    'if [ "$inc" = "no" ] && [ "$os_s" = "Linux" ] && [ -r /proc/mounts ] && [ -n "$_p1" ]; then '
    'case "$_p1" in systemd|init) ;; '
    '*) if awk \'$2=="/" && $3=="overlay"{found=1} END{exit !found}\' '
    '/proc/mounts 2>/dev/null; then inc=yes; fi;; '
    'esac; fi; '
)

# 传统 7 字段探测脚本：复用 _ENV_PYTHON_DETECT 发现 conda >= 3.11（回退 python3 / none），
# 严格保留 7 字段 `|` 分隔格式兼容既有解析与 `ftflow target test`。
PROBE_SCRIPT = (
    _ENV_PYTHON_DETECT
    + 'py_v="none"; '
    'if [ -n "$py" ]; then py_v="$("$py" -V 2>&1 | head -1 | tr -d \'\\r\' | tr \'|\' \' \')"; fi; '
    'printf "%s|%s|%s|%s|%s|%s|%s" '
    '"$(uname -s)" "$py_v" '
    '"$(command -v nvidia-smi || echo none)" '
    '"$(test -d ' + AGENT_DIR + ' && echo yes || echo no)" '
    '"$(command -v podman >/dev/null 2>&1 && echo yes || echo no)" '
    '"$(command -v docker >/dev/null 2>&1 && echo yes || echo no)" '
    '"$(df -Pk "$HOME" 2>/dev/null | awk \'NR==2{print $4}\' || echo none)"'
)

ENV_PROBE_FIELD_COUNT = 22
_UID_GID_RE = re.compile(r"[0-9]+:[0-9]+")

# 独立环境探测脚本：保留 PROBE_SCRIPT 4/7 字段格式不变，供 probe_environment 单次 SSH 采集。
# 自由文本字段统一经 tr '\r\n|' '   ' 清洗，避免破坏管道分隔。
ENV_PROBE_SCRIPT = (
    _ENV_PYTHON_DETECT
    + 'os_s="$(uname -s 2>/dev/null | tr \'\\r\\n|\' \'   \' | tr -d \' \')"; '
    'arch_s="$(uname -m 2>/dev/null | tr \'\\r\\n|\' \'   \' | tr -d \' \')"; '
    'smi_l=""; gpu_n=0; '
    'if command -v nvidia-smi >/dev/null 2>&1; then '
    'smi_l="$(nvidia-smi -L 2>/dev/null)" || smi_l=""; '
    'if [ -n "$smi_l" ]; then '
    'gpu_n="$(printf \'%s\\n\' "$smi_l" | grep -c \'^GPU \' | tr -d \' \\t\\r\\n\' || true)"; '
    'fi; '
    'fi; '
    'case "$gpu_n" in ""|*[!0-9]*) gpu_n=0;; esac; '
    'if [ "$gpu_n" -gt 0 ]; then acc=cuda; '
    'elif [ "$os_s" = "Darwin" ] && [ "$arch_s" = "arm64" ]; then acc=mps; '
    'else acc=cpu; fi; '
    'drv=""; cuda_v=""; gname=""; ccap=""; '
    'if command -v nvidia-smi >/dev/null 2>&1 && [ "$gpu_n" -gt 0 ]; then '
    'q_out="$(nvidia-smi --query-gpu=driver_version,compute_cap,name '
    '--format=csv,noheader 2>/dev/null)" || q_out=""; '
    'if [ -n "$q_out" ]; then '
    'q_out="$(printf \'%s\\n\' "$q_out" | head -1 | tr \'\\r\\n|\' \'   \')"; '
    'drv="$(printf \'%s\\n\' "$q_out" | cut -sd, -f1)"; '
    'ccap="$(printf \'%s\\n\' "$q_out" | cut -sd, -f2)"; '
    'gname="$(printf \'%s\\n\' "$q_out" | cut -sd, -f3-)"; '
    'fi; '
    'smi_raw="$(nvidia-smi 2>/dev/null)" || smi_raw=""; '
    'if [ -n "$smi_raw" ]; then '
    'cuda_v="$(printf \'%s\\n\' "$smi_raw" '
    '| sed -n \'s/.*CUDA Version: \\([0-9.]*\\).*/\\1/p\' | head -1 | tr \'\\r\\n|\' \'   \')"; '
    'fi; '
    'fi; '
    'ug="$(id -u 2>/dev/null):$(id -g 2>/dev/null)"; '
    'pm_a=no; pm_w=no; '
    'if command -v podman >/dev/null 2>&1; then pm_a=yes; '
    'if command -v timeout >/dev/null 2>&1; then '
    'timeout 5 podman info >/dev/null 2>&1 && pm_w=yes; '
    'else podman info >/dev/null 2>&1 && pm_w=yes; fi; fi; '
    'dk_a=no; dk_w=no; '
    'if command -v docker >/dev/null 2>&1; then dk_a=yes; '
    'if command -v timeout >/dev/null 2>&1; then '
    'timeout 5 docker info >/dev/null 2>&1 && dk_w=yes; '
    'else docker info >/dev/null 2>&1 && dk_w=yes; fi; fi; '
    + _CONTAINER_DETECT_SCRIPT
    + 'py_v=""; t_v=""; t_c=""; '
    'if [ -n "$py" ]; then '
    'py_v="$("$py" -V 2>&1 | head -1 | tr \'\\r\\n|\' \'   \')"; '
    't_info="$("$py" -c "import torch; '
    's=lambda x: str(x or \'\').replace(\'\\r\',\' \')'
    '.replace(\'\\n\',\' \').replace(\'|\',\' \'); '
    'print(s(getattr(torch,\'__version__\',\'\'))+\'\\t\'+'
    's(getattr(getattr(torch,\'version\',None),\'cuda\',\'\')))" '
    '2>/dev/null | head -1)"; '
    't_v="$(printf \'%s\\n\' "$t_info" | cut -sf1 | tr \'\\r\\n|\' \'   \')"; '
    't_c="$(printf \'%s\\n\' "$t_info" | cut -sf2 | tr \'\\r\\n|\' \'   \')"; '
    'fi; '
    'cli=no; command -v llamafactory-cli >/dev/null 2>&1 && cli=yes; '
    'vp="$HOME/.ftflow/venv/bin/python"; ve=no; vo=""; '
    'if [ -f "$vp" ] && [ -x "$vp" ] && '
    '{ [ -f "$HOME/.ftflow/venv/.ftflow-venv-ready" ] || '
    '[ -x "$HOME/.ftflow/venv/bin/llamafactory-cli" ]; }; '
    'then ve=yes; vo="$vp"; fi; '
    'dk_kb="$(df -Pk "$HOME" 2>/dev/null | awk \'NR==2{print $4}\' '
    '| tr \'\\r\\n|\' \'   \' | tr -d \' \')"; '
    'printf "%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s" '
    '"$os_s" "$arch_s" "$acc" "$drv" "$cuda_v" "$gname" "$gpu_n" "$ccap" "$ug" '
    '"$pm_a" "$pm_w" "$dk_a" "$dk_w" "$inc" '
    '"$(printf \'%s\' "$py" | tr \'\\r\\n|\' \'   \')" "$py_v" "$t_v" "$t_c" '
    '"$cli" "$ve" "$(printf \'%s\' "$vo" | tr \'\\r\\n|\' \'   \')" "$dk_kb"'
)

AGENT_ROOT = "$HOME/.ftflow/agent"
AGENT_LAUNCHER = "$HOME/.ftflow/agent/bin/ftflow-agent"
MIN_DISK_KB = 2 * 1024 * 1024  # 2 GiB：底座 + 一次 0.5B 权重够用
INSTALL_TIMEOUT = 180
START_TIMEOUT = 20

PREFLIGHT_SCRIPT = (
    'printf "%s|%s|%s|%s|%s" '
    '"$(uname -s)" "$(uname -m)" '
    '"$(df -Pk "$HOME" | awk \'NR==2{print $4}\')" '
    '"$(command -v podman || command -v docker || echo none)" '
    '"$(command -v nvidia-smi || echo none)"'
)

# 远端 python3 常是系统自带的 3.9（macOS）或 3.8（老 Linux），直接用它会在 import 阶段炸。
# 逐个候选试，第一个 >=3.11 的胜出；都不满足就明确报错，不猜。
PYTHON_DETECT_SCRIPT = (
    f'for p in {_PYTHON_CANDIDATES}; do '
    'case "$p" in '
    '/*) [ -f "$p" ] && [ -x "$p" ] || continue;; '
    '*) command -v "$p" >/dev/null 2>&1 || continue;; '
    'esac; '
    'v=$("$p" -c \'import sys;print("%d.%d"%sys.version_info[:2])\' 2>/dev/null) || continue; '
    'case "$v" in 3.1[1-9]|3.[2-9][0-9]) echo "$p|$v"; exit 0;; esac; '
    'done; echo "none"; exit 0'
)

UNIT_NAME = "ftflow-agent.service"
UNIT_PATH = "$HOME/.config/systemd/user/ftflow-agent.service"
SYSTEMD_PROBE = "systemctl --user show-environment >/dev/null 2>&1 && echo yes || echo no"
LINGER_PROBE = 'loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo no'

# 远端任务目录：ssh 走 shell（$HOME 会展开），scp 走 SFTP（用 ~）。
REMOTE_RUNS_DIR = "$HOME/.ftflow/runs"
REMOTE_RUNS_DIR_SFTP = "~/.ftflow/runs"

# 同步到远端的工程内容：代码、配方与数据版本（产物与实验目录不带过去）。
SYNC_PATHS = (
    "project.yaml",
    "ftflow.lock",
    "requirements.txt",
    "build_data.py",
    "eval.py",
    "_runtime.py",
    "pipelines",
    "recipes",
    "train",
    "serve",
    "graders",
    "datasets/validated",
    "datasets/processed",
)

# 任务 id 会进远端路径与 shell 命令：只放平台自己生成的字符，不接受外部拼接。
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

REMOTE_BUILD_DIR = "$HOME/.ftflow/build"
REMOTE_BUILD_DIR_SFTP = "~/.ftflow/build"
IMAGE_BUILD_TIMEOUT = 1800

# 容器要用的驱动库：CUDA 驱动 API、工具与 torch 的 JIT 链。
# 只列常用几个，不整目录挂——整目录会把宿主的 glibc 盖到容器上。
GPU_LIBS = (
    "libcuda.so",
    "libcuda.so.1",
    "libnvidia-ml.so.1",
    "libnvidia-ptxjitcompiler.so.1",
    "libnvidia-nvvm.so.1",
    "libnvidia-gpucomp.so.1",
)


class ImageDigestFn(Protocol):
    """远端镜像 digest 查询回调签名。"""

    def __call__(
        self, target: dict[str, Any], image: str, *, engine: str = "podman"
    ) -> str: ...


@dataclass(frozen=True)
class ProbeHooks:
    """运行期注入点：保持 remote.py facade monkeypatch 目标兼容且无循环依赖。"""

    run: RunFn = _run
    known_hosts_path: Callable[[], Path] = _known_hosts_path
    remote_home: Callable[[dict[str, Any]], str] | None = None
    image_digest: ImageDigestFn | None = None


DEFAULT_PROBE_HOOKS = ProbeHooks()


def _ssh_hooks(hooks: ProbeHooks) -> SshHooks:
    return SshHooks(run=hooks.run, known_hosts_path=hooks.known_hosts_path)


def _resolve_home(target: dict[str, Any], hooks: ProbeHooks) -> str:
    if hooks.remote_home is not None:
        return hooks.remote_home(target)
    return remote_home(target, hooks=hooks)


def _resolve_digest(
    target: dict[str, Any], image: str, engine: str, hooks: ProbeHooks
) -> str:
    if hooks.image_digest is not None:
        return hooks.image_digest(target, image, engine=engine)
    return remote_image_digest(target, image, engine=engine, hooks=hooks)


def _parse_probe_output(output: str) -> dict[str, Any]:
    parts = output.strip().split("|")
    if len(parts) == 4:
        system, python, gpu, agent = parts
        containers = {"podman": False, "docker": False}
        disk_free_gb: int | None = None
    elif len(parts) == 7:
        system, python, gpu, agent, podman, docker_bin, disk_raw = parts
        containers = {"podman": podman == "yes", "docker": docker_bin == "yes"}
        disk_free_gb = (
            int(disk_raw) // (1024**2) if disk_raw.isascii() and disk_raw.isdigit() else None
        )
    else:
        raise FtwError(
            f"探测输出异常：{output.strip()[:80]}",
            hint="远端 shell 不是 POSIX",
        )
    return {
        "system": system,
        "python": python,
        "gpu": gpu if gpu != "none" else None,
        "agent_dir_exists": agent == "yes",
        "containers": containers,
        "disk_free_gb": disk_free_gb,
    }


def _probe_hardware(root: Path, alias: str) -> dict[str, Any] | None:
    try:
        profile = hardware.collect_remote(alias, root)
    except FtwError:
        return None
    # core/hardware.py:281-290 内部捕获 FtwError 返回 stale=True / arch="unknown" 兜底画像。
    if profile.stale or profile.arch == "unknown":
        return None
    hardware.save_cache(profile)
    return profile.model_dump()


def _clean_probe_text(raw: str) -> str | None:
    cleaned = raw.replace("\r", " ").replace("\n", " ").replace("|", " ").strip()
    return cleaned or None


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _parse_optional_disk_gb(raw: str) -> int | None:
    text = raw.strip()
    if text.isascii() and text.isdigit():
        return int(text) // (1024**2)
    return None


def _parse_accelerator(raw: str) -> Literal["cuda", "mps", "cpu"]:
    cleaned = raw.strip().lower()
    if cleaned == "cuda":
        return "cuda"
    if cleaned == "mps":
        return "mps"
    return "cpu"


def _parse_env_probe(output: str) -> runtime_plan.TargetEnvironment:
    """严格解析 ENV_PROBE_SCRIPT 输出（22 字段），异常字段数直接抛 EXIT_REMOTE_VERIFY。"""
    parts = output.strip("\r\n").split("|")
    if len(parts) != ENV_PROBE_FIELD_COUNT:
        raise FtwError(
            f"环境探测输出异常（期望 {ENV_PROBE_FIELD_COUNT} 字段，实得 {len(parts)}）："
            f"{output.strip()[:80]}",
            code=EXIT_REMOTE_VERIFY,
            hint="远端 shell 不是 POSIX 或输出含未清洗分隔符",
        )
    (
        os_raw, arch_raw, acc_raw, drv_raw, cuda_raw, gpu_name_raw, gpu_cnt_raw,
        ccap_raw, uid_raw, pm_a, pm_w, dk_a, dk_w, in_c, py_exec_raw, py_ver_raw,
        torch_raw, torch_cuda_raw, cli_raw, venv_raw, venv_py_raw, disk_raw,
    ) = parts
    uid_clean = uid_raw.strip()
    uid_gid = uid_clean if _UID_GID_RE.fullmatch(uid_clean) else None
    cnt_text = gpu_cnt_raw.strip()
    gpu_cnt = int(cnt_text) if cnt_text.isascii() and cnt_text.isdigit() else 0
    return runtime_plan.TargetEnvironment(
        os_name=_clean_probe_text(os_raw) or "",
        arch=_clean_probe_text(arch_raw) or "unknown",
        accelerator=_parse_accelerator(acc_raw),
        driver_version=_clean_probe_text(drv_raw),
        cuda_max_version=_clean_probe_text(cuda_raw),
        gpu_name=_clean_probe_text(gpu_name_raw),
        gpu_count=gpu_cnt,
        compute_capability=_parse_optional_float(ccap_raw),
        uid_gid=uid_gid,
        podman_available=pm_a.strip().lower() == "yes",
        podman_working=pm_w.strip().lower() == "yes",
        docker_available=dk_a.strip().lower() == "yes",
        docker_working=dk_w.strip().lower() == "yes",
        in_container_instance=in_c.strip().lower() == "yes",
        python_executable=_clean_probe_text(py_exec_raw),
        python_version=_clean_probe_text(py_ver_raw),
        torch_version=_clean_probe_text(torch_raw),
        torch_cuda_version=_clean_probe_text(torch_cuda_raw),
        engine_cli_present=cli_raw.strip().lower() == "yes",
        managed_venv_exists=venv_raw.strip().lower() == "yes",
        managed_venv_python=_clean_probe_text(venv_py_raw),
        disk_free_gb=_parse_optional_disk_gb(disk_raw),
        source="remote",
    )


def local_build() -> str:
    """本地远端 agent 代码指纹：远端 agent 自报同一个值，用来发现代码漂移。

    跟 _package_dir 同一处取值：仅覆盖 deploy/remote_agent.py 与 core/vram.py。
    """
    return build_hash(_package_dir(Path.cwd()) / "deploy")


def _package_dir(source_dir: Path) -> Path:
    """要拷到远端的平台包目录。

    调用方常把当前工作目录（workspace）传进来，那里没有 src/ftflow；
    这时回退到本包自身的位置（…/src/ftflow），保证生成的 scp 路径真实存在。
    """
    candidate = source_dir / "src" / "ftflow"
    if candidate.is_dir():
        return candidate
    return Path(ftflow.__file__).resolve().parents[0]


def install_plan(
    target: dict[str, Any],
    source_dir: Path,
    *,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> list[str]:
    """agent 安装：建目录 + 只读拷贝平台包；不装依赖、不改远端环境。

    只返回命令，不执行（本模块没有远端写操作）。
    source_dir 应当是含 src/ftflow 的平台源码根；不是的话回退到本包自身位置。
    """
    package = _package_dir(source_dir)
    agent_src = _quote_remote_path(f"{AGENT_DIR}/src")
    agent_bin = _quote_remote_path(f"{AGENT_DIR}/bin")
    mkdir = shlex.join(
        ssh_argv(target, f"mkdir -p {agent_src} {agent_bin}", known_hosts_fn=known_hosts_fn)
    )
    scp = shlex.join(
        scp_argv(target, package, f"{AGENT_DIR_SFTP}/src/", known_hosts_fn=known_hosts_fn)
    )
    return [mkdir, scp]


def launcher_script(python_path: str) -> str:
    """远端启动器：把 PYTHONPATH 钉在安装目录，避免落到系统 python 的包上。"""
    return (
        "#!/bin/sh\n"
        'PYTHONPATH="$HOME/.ftflow/agent/src"\n'
        "export PYTHONPATH\n"
        f"exec {shlex.quote(python_path)} -m ftflow.deploy.remote_agent "
        '--state "$HOME/.ftflow/agent" "$@"\n'
    )


def systemd_unit(python_path: str, port: int) -> str:
    """用户级单元：只随登录会话自启，不碰系统级服务，也不用 sudo。

    python_path 来自登记/请求，进 ExecStart 前加引号：路径带空格或特殊字符
    也不会被 systemd 的 shell 解析拆散（纵深防御，API 层已有 pattern）。
    """
    return (
        "[Unit]\nDescription=ftflow agent\nAfter=network.target\n\n"
        "[Service]\nType=simple\nKillMode=process\n"
        "Environment=PYTHONPATH=%h/.ftflow/agent/src\n"
        f"ExecStart={shlex.quote(python_path)} -m ftflow.deploy.remote_agent "
        f"--state %h/.ftflow/agent --serve --port {port}\n"
        "Restart=on-failure\nRestartSec=3\n\n"
        "[Install]\nWantedBy=default.target\n"
    )


def _parse_preflight(output: str) -> dict[str, Any]:
    parts = output.strip().split("|")
    if len(parts) != 5:
        raise FtwError(f"preflight 输出异常：{output.strip()[:80]}", code=EXIT_ENV_PRECHECK,
                       hint="远端 shell 不是 POSIX")
    system, arch, disk, runtime, gpu = parts
    try:
        disk_kb = int(disk)
    except ValueError as exc:
        raise FtwError(f"preflight 磁盘输出异常：{disk!r}", code=EXIT_ENV_PRECHECK) from exc
    return {
        "system": system,
        "arch": arch,
        "disk_kb": disk_kb,
        "runtime": None if runtime == "none" else runtime,
        "gpu": None if gpu == "none" else gpu,
    }


def _stage_minimal_package(tmp_dir: Path, package: Path) -> Path:
    """只打包远端 agent 所需的纯标准库最小文件集，避免携带 AI/API/pydantic 依赖。"""
    staged = tmp_dir / "ftflow"
    for rel in ("deploy/__init__.py", "deploy/remote_agent.py", "core/vram.py"):
        src = package / rel
        if not src.is_file():
            raise FtwError(
                f"缺少远端 agent 依赖文件：{rel}",
                code=EXIT_ENV_PRECHECK,
                hint="确认 ftflow 源码树完整",
            )
        dst = staged / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    # 远端只需版本号：避免复制控制面 __init__.py 的适配器装配钩子（ftflow.core.ports）。
    (staged / "__init__.py").write_text(
        f"__version__ = {ftflow.__version__!r}\n", encoding="utf-8"
    )
    (staged / "core" / "__init__.py").write_text("", encoding="utf-8")
    return staged


def remote_run_dir(job_id: str) -> str:
    """远端任务目录（shell 形式，$HOME 会展开）。"""
    if not JOB_ID_RE.match(job_id):
        raise FtwError(f"任务 id 非法：{job_id}", code=EXIT_ENV_PRECHECK,
                       hint="任务 id 由平台生成，不接受外部拼接")
    return f"{REMOTE_RUNS_DIR}/{job_id}"


def remote_run_dir_sftp(job_id: str) -> str:
    """远端任务目录（SFTP 形式，用 ~）：scp 不展开 $HOME。"""
    return f"{REMOTE_RUNS_DIR_SFTP}/{job_id}"


def remote_system(target: dict[str, Any], *, hooks: ProbeHooks = DEFAULT_PROBE_HOOKS) -> str:
    """远端系统名：容器参数按远端算（CDI 只在 Linux 上有）。"""
    argv = ssh_argv(target, "uname -s", known_hosts_fn=hooks.known_hosts_path)
    return (hooks.run(argv).stdout or "").strip()


def remote_home(target: dict[str, Any], *, hooks: ProbeHooks = DEFAULT_PROBE_HOOKS) -> str:
    """远端用户的家目录：容器挂载要用绝对路径。

    任务命令由 agent 直接 exec，不走 shell，$HOME 不会展开。
    """
    argv = ssh_argv(target, 'echo "$HOME"', known_hosts_fn=hooks.known_hosts_path)
    home = (hooks.run(argv).stdout or "").strip()
    if not home.startswith("/"):
        raise FtwError("拿不到远端家目录", code=EXIT_ENV_PRECHECK,
                       hint="确认远端 shell 环境正常")
    return home


def remote_image_digest(
    target: dict[str, Any],
    image: str,
    *,
    engine: str = "podman",
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> str:
    """远端镜像的 digest；远端没有这个镜像时返回空串。"""
    selected = container.validate_engine(engine)
    fmt = (
        "{{.Digest}}"
        if selected == "podman"
        else "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}"
    )
    cmd = f"{selected} image inspect --format {shlex.quote(fmt)} {shlex.quote(image)}"
    argv = ssh_argv(target, cmd, known_hosts_fn=hooks.known_hosts_path)
    completed = hooks.run(argv)
    if completed.returncode != 0:
        return ""
    return container.normalize_digest(completed.stdout) or ""


def _remote_build_arg_segment(dockerfile: Path, validated_args: Mapping[str, str]) -> str:
    if dockerfile.stem != container.GPU_BUILD_DOCKERFILE_STEM or not validated_args:
        return ""
    tokens: list[str] = []
    for key, value in validated_args.items():
        tokens.extend(["--build-arg", shlex.quote(f"{key}={value}")])
    return " " + " ".join(tokens)


def build_remote_image(
    target: dict[str, Any],
    image: str,
    *,
    engine: str = "podman",
    build_args: Mapping[str, str] | None = None,
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> str:
    """在远端构建镜像并返回 digest（仅 GPU Dockerfile 透传白名单 build-arg）。"""
    selected = container.validate_engine(engine)
    validated_args = container.validate_build_args(build_args)
    tag = image.replace("/", "_").replace(":", "_")
    if not IMAGE_TAG_RE.fullmatch(tag) or tag in {".", ".."}:
        raise FtwError(
            f"镜像名非法：{image}",
            code=EXIT_CONFIG,
            hint="镜像名仅允许字母、数字、点、下划线、连字符、/ 与 :",
        )
    dockerfile = container.dockerfile_for(image)
    context_dir = dockerfile.parent
    remote_ctx = f'"$HOME/.ftflow/build/"{shlex.quote(tag)}/{shlex.quote(context_dir.name)}'
    _remote_call(target, f"mkdir -p {remote_ctx}", hooks=_ssh_hooks(hooks))
    completed = hooks.run(
        scp_argv(
            target,
            context_dir,
            f"{REMOTE_BUILD_DIR_SFTP}/{tag}/",
            known_hosts_fn=hooks.known_hosts_path,
        ),
        timeout=INSTALL_TIMEOUT,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else "scp 失败"
        raise FtwError(
            f"同步构建上下文失败：{message}", code=EXIT_ENV_PRECHECK, hint="检查远端磁盘与网络"
        )
    arg_segment = _remote_build_arg_segment(dockerfile, validated_args)
    build_cmd = (
        f"{selected} build -t {shlex.quote(image)}{arg_segment} "
        f"-f {remote_ctx}/{shlex.quote(dockerfile.name)} {remote_ctx}"
    )
    completed = hooks.run(
        ssh_argv(target, build_cmd, known_hosts_fn=hooks.known_hosts_path),
        timeout=IMAGE_BUILD_TIMEOUT,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"exit={completed.returncode}"
        raise FtwError(
            f"远端构建镜像失败：{message}",
            code=EXIT_ENV_PRECHECK,
            hint=f"看远端 {selected} build 的完整输出",
        )
    return _resolve_digest(target, image, selected, hooks)


def remote_gpu_devices(
    target: dict[str, Any], gpu: str, *, hooks: ProbeHooks = DEFAULT_PROBE_HOOKS
) -> list[str]:
    """远端可用的 NVIDIA 设备节点。gpu 值要拼进远端 shell，quote 防注入。"""
    if gpu == "all":
        expr = f"-name {shlex.quote('nvidia*')}"
    else:
        indices = [idx.strip() for idx in gpu.split(",") if idx.strip()]
        names = [
            *(f"nvidia{idx}" for idx in indices),
            "nvidiactl",
            "nvidia-uvm",
            "nvidia-uvm-tools",
        ]
        clauses = " -o ".join(f"-name {shlex.quote(name)}" for name in names)
        expr = rf"\( {clauses} \)"
    # 只取字符设备：ls 会把目录标成 "名字:"，混进去 podman 会当成 src:dst 语法。
    argv = ssh_argv(
        target,
        f"find /dev -maxdepth 1 {expr} -type c 2>/dev/null",
        known_hosts_fn=hooks.known_hosts_path,
    )
    out = hooks.run(argv).stdout
    return sorted({line for line in out.splitlines() if line.startswith("/dev/nvidia")})


def remote_gpu_libs(
    target: dict[str, Any], *, hooks: ProbeHooks = DEFAULT_PROBE_HOOKS
) -> list[str]:
    """宿主上要挂进容器的驱动库：容器得看见它们才认得 GPU。"""
    names = " ".join(f"/usr/lib/*/{name}" for name in GPU_LIBS)
    argv = ssh_argv(target, f"ls -1 {names} 2>/dev/null", known_hosts_fn=hooks.known_hosts_path)
    out = hooks.run(argv).stdout
    return sorted({line for line in out.splitlines() if line.startswith("/usr/lib/")})


def _gpu_probe(
    target: dict[str, Any],
    image: str,
    device_args: list[str],
    *,
    engine: str = "podman",
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> str:
    """真的起一个立刻退出的容器试映射；返回空串表示通了。"""
    selected = container.validate_engine(engine)
    args = " ".join(shlex.quote(arg) for arg in device_args)
    cmd = f"{selected} run --rm {args} {shlex.quote(image)} true"
    completed = hooks.run(ssh_argv(target, cmd, known_hosts_fn=hooks.known_hosts_path))
    if completed.returncode == 0:
        return ""
    detail = (completed.stderr or completed.stdout or "").strip().splitlines()
    return detail[-1] if detail else f"exit={completed.returncode}"


def remote_cdi_spec_dir(
    target: dict[str, Any], *, hooks: ProbeHooks = DEFAULT_PROBE_HOOKS
) -> str:
    """远端 CDI 规格目录：rootless 用户的规格通常在 ~/.cdi。

    podman 5.7 的默认搜索路径不含家目录，不显式指明就报
    「unresolvable CDI devices」（2026-11-06 实测）。
    """
    return f"{_resolve_home(target, hooks)}/.cdi"


def gpu_plan(
    target: dict[str, Any],
    image: str,
    gpu: str,
    *,
    engine: str = "podman",
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> list[str]:
    """远端容器 GPU 映射：Docker 试 --gpus，Podman 先试 CDI 再回退显式绑定（ADR-0012/0033）。"""
    selected = container.validate_engine(engine)
    if not gpu or gpu == container.GPU_OFF:
        return []
    if remote_system(target, hooks=hooks) != "Linux":
        raise FtwError(
            f"远端不是 Linux，{selected} 容器拿不到 GPU（gpu={gpu}）",
            code=EXIT_ENV_PRECHECK,
            hint="把工程的 runtime.gpu 改成 none，或换一台 Linux 目标机",
        )
    if selected == "docker":
        docker_args = container.gpu_args(gpu, host_is_linux=True, engine="docker")
        docker_error = _gpu_probe(target, image, docker_args, engine="docker", hooks=hooks)
        if not docker_error:
            return docker_args
        raise FtwError(
            f"远端 docker 容器映射不了 GPU：{docker_error}",
            code=EXIT_ENV_PRECHECK,
            hint="目标机需安装并配置 nvidia-container-toolkit（docker --gpus）；"
                 "或先用 gpu: none 把容器链路跑通",
        )
    cdi_args = container.gpu_args(
        gpu,
        host_is_linux=True,
        cdi_spec_dir=remote_cdi_spec_dir(target, hooks=hooks),
        engine="podman",
    )
    cdi_error = _gpu_probe(target, image, cdi_args, engine="podman", hooks=hooks)
    if not cdi_error:
        return cdi_args
    devices = remote_gpu_devices(target, gpu, hooks=hooks)
    libs = remote_gpu_libs(target, hooks=hooks)
    bind_args = container.gpu_bind_args(devices, libs)
    if devices and not _gpu_probe(target, image, bind_args, engine="podman", hooks=hooks):
        return bind_args
    raise FtwError(
        f"远端 podman 容器映射不了 GPU：CDI 报「{cdi_error}」，显式设备绑定也不通",
        code=EXIT_ENV_PRECHECK,
        hint="目标机缺 nvidia-container-toolkit（CDI 规格与驱动库都靠它）；"
             "装上 toolkit，或先用 gpu: none 把容器链路跑通",
    )


def remote_cache_path(home: str) -> str:
    """远端模型缓存目录：容器把模型缓存挂在这里。"""
    return f"{home}/.ftflow/cache"


def ensure_remote_cache(
    target: dict[str, Any], *, hooks: ProbeHooks = DEFAULT_PROBE_HOOKS
) -> str:
    """远端缓存目录要先建出来。

    podman 不会自动创建不存在的挂载源：挂不上直接退 125（容器都没起）。
    """
    path = remote_cache_path(_resolve_home(target, hooks))
    _remote_call(target, f"mkdir -p {shlex.quote(path)}", hooks=_ssh_hooks(hooks))
    return path


@dataclass(frozen=True)
class RemoteContainerOptions:
    """远端容器训练附加选项（保持 build_container_train_argv 参数 <= 5）。"""

    image: str
    extra_args: list[str]
    engine: str = "podman"
    user: str | None = None


def build_container_train_argv(
    target: dict[str, Any],
    job_id: str,
    recipe_relative: str,
    options: RemoteContainerOptions,
    *,
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> list[str]:
    """按引擎组装远端容器训练命令；仅传远端 uid:gid，严禁泄露控制面 UID/GID。"""
    selected = container.validate_engine(options.engine)
    home = _resolve_home(target, hooks)
    cache_host = remote_cache_path(home)
    mount = f"{home}/.ftflow/runs/{job_id}"
    include_user = options.user not in {None, "", "0:0"}
    return [
        selected,
        "run",
        "--name",
        runner.container_name(job_id),
        *container.run_args(
            mount,
            options.extra_args,
            engine=selected,
            user=options.user,
            include_user=include_user,
        ),
        "-v",
        f"{cache_host}:/cache",
        "-e",
        "MODELSCOPE_CACHE=/cache/modelscope",
        "-e",
        "HF_HOME=/cache/hf",
        options.image,
        container.ENGINE_BINARY,
        "train",
        f"{container.WORK_DIR}/{recipe_relative}",
    ]


def sync_project(
    target: dict[str, Any],
    project_dir: Path,
    job_id: str,
    extra: tuple[str, ...] = (),
    *,
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> list[str]:
    """把工程同步到远端：同构目录 + 代码 + 数据版本（US-DEPLOY-003）。

    每项按「先建父目录、再 scp 到父目录」走：scp 会把源的 basename 放进目标目录，
    这样 datasets/processed 这类嵌套目录才能落到同样的相对位置。
    """
    synced: list[str] = []
    ssh_hooks = _ssh_hooks(hooks)
    for relative in (*SYNC_PATHS, *extra):
        source = project_dir / relative
        if not source.exists():
            continue
        parent = PurePosixPath(relative).parent.as_posix()
        remote_parent = remote_run_dir(job_id) + ("" if parent == "." else f"/{parent}")
        sftp_parent = remote_run_dir_sftp(job_id) + ("" if parent == "." else f"/{parent}")
        _remote_call(target, f"mkdir -p {_quote_remote_path(remote_parent)}", hooks=ssh_hooks)
        completed = hooks.run(
            scp_argv(target, source, f"{sftp_parent}/", known_hosts_fn=hooks.known_hosts_path),
            timeout=INSTALL_TIMEOUT,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip().splitlines()
            message = detail[-1] if detail else "scp 失败"
            raise FtwError(
                f"同步 {relative} 失败：{message}",
                code=_failure_code(message),
                hint=_failure_hint(_failure_code(message)),
            )
        synced.append(relative)
    return synced


def _sha256(path: Path) -> str:
    return fs.sha256_file(path, chunk_size=1024 * 1024)


def remove_part(part: Path) -> None:
    if part.is_dir() and not part.is_symlink():
        shutil.rmtree(part, ignore_errors=True)
    else:
        part.unlink(missing_ok=True)


def _fetch_one_artifact(
    target: dict[str, Any],
    remote_src: str,
    local: Path,
    expected: str,
    *,
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> tuple[str, str]:
    local.parent.mkdir(parents=True, exist_ok=True)
    fd, part_name = tempfile.mkstemp(dir=local.parent, prefix=f".{local.name}.", suffix=".part")
    os.close(fd)
    part = Path(part_name)
    try:
        completed = hooks.run(
            scp_from_argv(
                target, remote_src, part, known_hosts_fn=hooks.known_hosts_path
            ),
            timeout=INSTALL_TIMEOUT,
        )
        actual = _sha256(part) if part.is_file() and not part.is_symlink() else ""
        if completed.returncode == 0 and hmac.compare_digest(actual, expected):
            os.replace(part, local)
            return "ok", actual
        remove_part(part)
        return "mismatch", actual
    except BaseException:
        remove_part(part)
        raise


def fetch_artifacts(
    target: dict[str, Any],
    job_id: str,
    project_dir: Path,
    files: list[dict[str, Any]],
    *,
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> list[dict[str, Any]]:
    """按 manifest 把产物拉回本地并校验 sha256。

    缺失的重传；已有的不覆盖——哈希一致算已到位，不一致如实报冲突（AGENTS §2.3 #1）。
    """
    results: list[dict[str, Any]] = []
    base = project_dir.resolve()
    for row in files:
        relative = str(row.get("path") or "")
        raw_expected = row.get("sha256")
        parts = PurePosixPath(relative).parts
        if not relative or not raw_expected or (len(parts) >= 2 and parts[0] == "logs"):
            continue
        # manifest 由远端 agent 生成：不信任其中的路径，拒绝绝对路径、.. 与符号链接链。
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise FtwError(
                f"远端 manifest 路径非法：{relative}", code=EXIT_CONFIG,
                hint="拒绝绝对路径与 ..；排查远端 agent 产物清单",
            )
        local = paths.assert_no_symlink_chain(base / candidate, base)
        if (
            not isinstance(raw_expected, str)
            or not raw_expected.strip()
            or raw_expected.strip() != raw_expected
            or not raw_expected.isascii()
        ):
            raise FtwError(
                f"远端 manifest sha256 非法：{relative}", code=EXIT_REMOTE_VERIFY,
                hint="排查远端 agent 产物清单",
            )
        if local.is_file():
            actual = _sha256(local)
            status = "skipped" if hmac.compare_digest(actual, raw_expected) else "conflict"
            results.append({"path": relative, "status": status, "sha256": actual})
            continue
        remote_src = f"{remote_run_dir_sftp(job_id)}/{relative}"
        status, actual = _fetch_one_artifact(target, remote_src, local, raw_expected, hooks=hooks)
        results.append({"path": relative, "status": status, "sha256": actual})
    return results
