"""容器执行面：Podman/Docker 起数据构建与训练；镜像与参数集中在这里（ADR-0002/0033）。

控制面不 import 引擎，只拼 argv 与解析退出码。
镜像引用优先用 Spec 的 runtime.image / runtime.image_digest（PRD §7），
没有声明才回落到默认镜像。
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ftflow.core.errors import EXIT_CONFIG, EXIT_CONTAINER, FtwError
from ftflow.core.fs import package_asset_dir

ContainerEngine = Literal["podman", "docker"]
ENGINE_ORDER: tuple[ContainerEngine, ...] = ("podman", "docker")
ALLOWED_BUILD_ARGS: frozenset[str] = frozenset(
    {"TORCH_VERSION", "TORCH_INDEX_URL", "INSTALL_FLASH_ATTN"}
)
ALLOWED_TORCH_INDEX_URLS: frozenset[str] = frozenset(
    {
        "",
        "https://download.pytorch.org/whl/cu118",
        "https://download.pytorch.org/whl/cu121",
        "https://download.pytorch.org/whl/cu124",
        "https://download.pytorch.org/whl/cu130",
    }
)
ALLOWED_FLASH_ATTN_FLAGS: frozenset[str] = frozenset({"0", "1"})
GPU_BUILD_DOCKERFILE_STEM = "ftflow-train-gpu"
_TORCH_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:\+[a-z0-9]+)?")
_UID_GID_RE = re.compile(r"[0-9]+:[0-9]+")
_DIGEST_RE = re.compile(r"sha256:[0-9a-fA-F]{64}")

IMAGE = "ftflow-runtime:0.1"
DOCKER_DIR = package_asset_dir("docker")
BUILD_TIMEOUT = 900
EXIT_NO_RUNTIME = EXIT_CONTAINER
WORK_DIR = "/work"
CACHE_DIR = "/cache"
# 训练镜像里引擎二进制的位置；可用 FTFLOW_TRAIN_BINARY 覆盖。
ENGINE_BINARY = "llamafactory-cli"
ENV_TRAIN_BINARY = "FTFLOW_TRAIN_BINARY"
# GPU 用 CDI 映射（ADR-0002）：设备清单可版本化，比 --device 串可审计。
CDI_GPU_ALL = "nvidia.com/gpu=all"
GPU_OFF = "none"


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def podman() -> str:
    found = shutil.which("podman")
    if not found:
        raise FtwError(
            "NO_CONTAINER_RUNTIME：未找到 podman",
            code=EXIT_NO_RUNTIME,
            hint="安装 podman 并 `podman machine start` 后重试",
        )
    return found


def docker() -> str:
    found = shutil.which("docker")
    if not found:
        raise FtwError(
            "NO_CONTAINER_RUNTIME：未找到 docker",
            code=EXIT_NO_RUNTIME,
            hint="安装 docker 并启动 docker daemon 后重试",
        )
    return found


def validate_engine(engine: str) -> ContainerEngine:
    if engine == "podman":
        return "podman"
    if engine == "docker":
        return "docker"
    raise FtwError(
        f"不支持的容器引擎：{engine!r}",
        code=EXIT_CONFIG,
        hint="runtime.engine 仅支持 podman 或 docker",
    )


def _validate_build_arg_value(key: str, value: str) -> None:
    if key == "TORCH_INDEX_URL" and value not in ALLOWED_TORCH_INDEX_URLS:
        raise FtwError(f"不允许的 TORCH_INDEX_URL：{value!r}", code=EXIT_CONFIG)
    if key == "TORCH_VERSION" and not _TORCH_VERSION_RE.fullmatch(value):
        raise FtwError(f"不合法的 TORCH_VERSION：{value!r}", code=EXIT_CONFIG)
    if key == "INSTALL_FLASH_ATTN" and value not in ALLOWED_FLASH_ATTN_FLAGS:
        raise FtwError(f"不合法的 INSTALL_FLASH_ATTN：{value!r}", code=EXIT_CONFIG)


def validate_build_args(build_args: Mapping[str, str] | None) -> dict[str, str]:
    if build_args is None:
        return {}
    if not isinstance(build_args, Mapping):
        raise FtwError("容器 build_args 必须为映射", code=EXIT_CONFIG)
    if not build_args:
        return {}
    validated: dict[str, str] = {}
    for key, value in build_args.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise FtwError("容器 build_args 的键和值必须为字符串", code=EXIT_CONFIG)
        if _has_control_chars(key) or _has_control_chars(value):
            raise FtwError(f"容器 build_args 含控制字符：{key!r}", code=EXIT_CONFIG)
        if key not in ALLOWED_BUILD_ARGS:
            raise FtwError(f"不允许的容器 build_arg：{key!r}", code=EXIT_CONFIG)
        _validate_build_arg_value(key, value)
        validated[key] = value
    return validated


def normalize_digest(raw: str) -> str | None:
    """规范化镜像 digest：剥离 Docker RepoDigests 的 repo@ 前缀并校验 sha256 十六进制串。"""
    cleaned = raw.strip()
    if not cleaned or _has_control_chars(cleaned) or any(ch.isspace() for ch in cleaned):
        return None
    if "@" in cleaned:
        repo, _, digest_part = cleaned.partition("@")
        if not repo or "@" in digest_part:
            return None
        candidate = digest_part
    else:
        candidate = cleaned
    return candidate.lower() if _DIGEST_RE.fullmatch(candidate) else None


def _engine_binary_lookup(engine: ContainerEngine) -> str:
    return podman() if engine == "podman" else docker()


def detect_engine(preferred: ContainerEngine | None = None) -> ContainerEngine:
    """探测可用容器引擎：优先检查 preferred，Podman 必须走 podman() 以保留单测 monkeypatch 锁。"""
    if preferred is not None:
        first = validate_engine(preferred)
        order: tuple[ContainerEngine, ...] = (
            first,
            *(item for item in ENGINE_ORDER if item != first),
        )
    else:
        order = ENGINE_ORDER
    for candidate in order:
        try:
            _engine_binary_lookup(candidate)
        except FtwError:
            continue
        return candidate
    raise FtwError(
        "NO_CONTAINER_RUNTIME：未找到 podman 或 docker",
        code=EXIT_NO_RUNTIME,
        hint="安装 podman 或 docker 并启动对应 daemon 后重试",
    )


def _resolve_engine(engine: ContainerEngine | None) -> ContainerEngine:
    return validate_engine(engine) if engine is not None else detect_engine()


def runtime_binary(engine: ContainerEngine | None = None) -> str:
    return _engine_binary_lookup(_resolve_engine(engine))


def image_exists(image: str = IMAGE, *, engine: ContainerEngine | None = None) -> bool:
    selected = _resolve_engine(engine)
    binary = _engine_binary_lookup(selected)
    subcmd = ["image", "exists", image] if selected == "podman" else ["image", "inspect", image]
    completed = subprocess.run(
        [binary, *subcmd],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.returncode == 0


def dockerfile_for(image: str = IMAGE) -> Path:
    """镜像 tag 决定用哪张 Dockerfile：ftflow-train:0.1 → ftflow-train.Dockerfile。

    约定优于配置：镜像名就是 Dockerfile 名，少一处要同步的地方（ADR-0013）。
    """
    name = image.rsplit("/", 1)[-1].split(":", 1)[0]
    path = DOCKER_DIR / f"{name}.Dockerfile"
    if not path.is_file():
        raise FtwError(
            f"缺镜像定义：{path}",
            hint=f"在 {DOCKER_DIR} 放 {name}.Dockerfile，或把 runtime.image 改成已有的镜像",
        )
    return path


def build_image(
    image: str = IMAGE,
    *,
    engine: ContainerEngine | None = None,
    build_args: Mapping[str, str] | None = None,
) -> str:
    """从仓库内 Dockerfile 构建运行镜像；仅 GPU 镜像透传白名单 build-arg。"""
    dockerfile = dockerfile_for(image)
    validated_args = validate_build_args(build_args)
    selected = _resolve_engine(engine)
    binary = _engine_binary_lookup(selected)
    argv = [binary, "build", "-t", image, "-f", str(dockerfile)]
    if dockerfile.stem == GPU_BUILD_DOCKERFILE_STEM:
        for key, value in validated_args.items():
            argv.extend(["--build-arg", f"{key}={value}"])
    argv.append(str(dockerfile.parent))
    completed = subprocess.run(argv, text=True, check=False, timeout=BUILD_TIMEOUT)
    if completed.returncode != 0:
        raise FtwError(
            f"镜像构建失败，退出码 {completed.returncode}",
            hint=f"看上面 {selected} 的输出",
        )
    return image


def image_digest(image: str = IMAGE, *, engine: ContainerEngine | None = None) -> str | None:
    """镜像 digest（sha256:…）：钉住它才谈得上「跑的就是校验过的那个镜像」。"""
    selected = _resolve_engine(engine)
    binary = _engine_binary_lookup(selected)
    fmt = (
        "{{.Digest}}"
        if selected == "podman"
        else "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}"
    )
    completed = subprocess.run(
        [binary, "image", "inspect", "--format", fmt, image],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return normalize_digest(completed.stdout)


def gpu_args(
    gpu: str,
    *,
    host_is_linux: bool | None = None,
    cdi_spec_dir: str | None = None,
    engine: ContainerEngine = "podman",
) -> list[str]:
    """GPU 映射参数：Linux + NVIDIA 按引擎选择 CDI 或 --gpus（ADR-0002/0033）。

    host_is_linux 显式给出时按它算：远端容器跑在远端机上，参数按远端算。
    不给就按本机算——控制面是 macOS 时按本机算会什么都不给，远端就白拿不到 GPU。

    cdi_spec_dir 是 CDI 规格目录：podman 5.7 默认不搜用户家目录，规格放在
    ~/.cdi 时不指明就解析不了（实测 unresolvable CDI devices）。
    """
    selected = validate_engine(engine)
    if host_is_linux is None:
        host_is_linux = platform.system() == "Linux"
    if not host_is_linux or not gpu or gpu == GPU_OFF:
        return []
    if selected == "docker":
        if gpu == "all":
            return ["--gpus", "all"]
        # Go CSV 解析器会拆分未加引号的 device=0,1；多卡必须加双引号包裹。
        spec = f'"device={gpu}"' if "," in gpu else f"device={gpu}"
        return ["--gpus", spec]
    device = CDI_GPU_ALL if gpu == "all" else f"nvidia.com/gpu={gpu}"
    args = ["--device", device]
    if cdi_spec_dir:
        args += ["--cdi-spec-dir", cdi_spec_dir]
    return args


def gpu_notice() -> str:
    """macOS 上容器只有 CPU：MPS 透不进去，冒烟要走宿主模式。"""
    if platform.system() == "Darwin":
        return (
            "容器内只有 CPU（MPS 不可透传）；要跑 MPS 冒烟请用宿主模式："
            "ftflow run <name>（不加 --container）"
        )
    return ""


def gpu_bind_args(devices: list[str], libs: list[str]) -> list[str]:
    """显式绑定：CDI 用不了时的回退（ADR-0012）。

    设备节点与驱动库都从宿主 bind 进去——这正是 nvidia-container-toolkit 的 hook
    干的事。目标机没装 toolkit 时平台自己做：驱动库只读挂，版本天然对得上。
    """
    args: list[str] = []
    for device in devices:
        args += ["--device", device]
    for lib in libs:
        args += ["-v", f"{lib}:{lib}:ro"]
    return args


def hub_env(source: str) -> list[str]:
    """模型来源决定引擎从哪个 hub 拉模型。

    远端训练走 ModelScope：目标机到 huggingface.co 不通（实测超时），
    配方里留模型 id，引擎自己解析（ADR-0013）。
    """
    if source == "modelscope":
        return ["-e", "USE_MODELSCOPE_HUB=1"]
    return []


def _docker_user_args(user: str | None, include_user: bool) -> list[str]:
    if not include_user:
        return []
    if user is not None:
        if user in {"", "0:0"}:
            return []
        if not _UID_GID_RE.fullmatch(user):
            raise FtwError(f"不合法的容器用户标识：{user!r}", code=EXIT_CONFIG)
        return ["--user", user]
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        return ["--user", f"{os.getuid()}:{os.getgid()}"]
    return []


def run_args(
    mount_source: str,
    extra_args: list[str],
    *,
    engine: ContainerEngine = "podman",
    user: str | None = None,
    include_user: bool = True,
) -> list[str]:
    """容器 run 的公共参数：额外参数 + --rm + 身份映射（置于 --rm 之后）+ 只挂工程目录。"""
    selected = validate_engine(engine)
    identity = (
        ["--userns=keep-id"] if selected == "podman" else _docker_user_args(user, include_user)
    )
    return [
        *extra_args,
        "--rm",
        *identity,
        "-v",
        f"{mount_source}:{WORK_DIR}",
        "-w",
        WORK_DIR,
    ]


def stop_args(engine: ContainerEngine, name: str, grace_s: int) -> list[str]:
    selected = validate_engine(engine)
    flag = "--timeout" if selected == "podman" else "--time"
    return ["stop", flag, str(max(0, grace_s)), name]


def build_command(
    project_dir: Path,
    image: str = IMAGE,
    gpu: str = "",
    *,
    engine: ContainerEngine | None = None,
) -> list[str]:
    """在工程目录内跑 build_data.py；只挂载工程目录，不挂宿主其它路径。"""
    selected = _resolve_engine(engine)
    binary = _engine_binary_lookup(selected)
    return [
        binary,
        "run",
        *run_args(str(project_dir), gpu_args(gpu, engine=selected), engine=selected),
        image,
        "python",
        "build_data.py",
    ]


def train_binary() -> str:
    """镜像内引擎二进制的名字/路径。"""
    return os.environ.get(ENV_TRAIN_BINARY) or ENGINE_BINARY


SECRET_ENV_NAMES = frozenset({"HF_TOKEN", "MODELSCOPE_API_TOKEN", "HUGGING_FACE_HUB_TOKEN"})


def _validate_env_name(name: str) -> str:
    if not name or "=" in name or _has_control_chars(name):
        raise FtwError(f"容器环境变量名不合法：{name!r}", code=EXIT_CONFIG)
    return name


def _extra_env_args(opts: ContainerTrainOptions) -> list[str]:
    args: list[str] = []
    for key, value in opts.extra_env:
        _validate_env_name(key)
        if key in SECRET_ENV_NAMES:
            raise FtwError(
                f"机密环境变量 {key} 必须通过 forward_env 仅传变量名", code=EXIT_CONFIG
            )
        if _has_control_chars(value):
            raise FtwError(f"容器环境变量 {key} 的值含控制字符", code=EXIT_CONFIG)
        args.extend(["-e", f"{key}={value}"])
    for name in opts.forward_env:
        # 严禁拼 `-e VAR=<val>` 到 argv：只透传变量名，值由子进程 env 字典提供。
        args.extend(["-e", _validate_env_name(name)])
    return args


@dataclass(frozen=True)
class ContainerTrainOptions:
    """容器训练的附加选项：模型来源、宿主模型缓存根、容器名、机密变量名、非机密 env 与引擎。"""

    model_source: str = ""
    cache_dir: Path | None = None
    name: str | None = None
    forward_env: tuple[str, ...] = ()
    extra_env: tuple[tuple[str, str], ...] = ()
    engine: ContainerEngine | None = None


def train_command(
    project_dir: Path,
    recipe_path: Path,
    image: str = IMAGE,
    gpu: str = "",
    *,
    options: ContainerTrainOptions | None = None,
) -> list[str]:
    """在镜像里跑引擎 CLI：挂工程目录与可选模型缓存，配方走工程内相对路径。

    配方在工程目录内（experiments/exp-NNN/recipe.yaml），所以容器里用 /work 下的相对路径；
    宿主上的绝对路径在容器里不存在。
    """
    opts = options or ContainerTrainOptions()
    selected = _resolve_engine(opts.engine)
    binary = _engine_binary_lookup(selected)
    relative = recipe_path.resolve().relative_to(project_dir.resolve())
    name_args = ["--name", opts.name] if opts.name else []
    cache_args: list[str] = []
    if opts.cache_dir is not None:
        cache_args = [
            "-v",
            f"{opts.cache_dir}:{CACHE_DIR}",
            "-e",
            f"MODELSCOPE_CACHE={CACHE_DIR}",
            "-e",
            f"HF_HOME={CACHE_DIR}/hf",
        ]
    extra = [
        *gpu_args(gpu, engine=selected),
        *cache_args,
        *hub_env(opts.model_source),
        *_extra_env_args(opts),
    ]
    return [
        binary,
        "run",
        *name_args,
        *run_args(str(project_dir), extra, engine=selected),
        image,
        train_binary(),
        "train",
        f"{WORK_DIR}/{relative.as_posix()}",
    ]
