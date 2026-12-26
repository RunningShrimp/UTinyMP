"""容器执行面：Podman 起数据构建与训练；镜像与参数集中在这里（ADR-0002）。

控制面不 import 引擎，只拼 argv 与解析退出码。
镜像引用优先用 Spec 的 runtime.image / runtime.image_digest（PRD §7），
没有声明才回落到默认镜像。
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ftflow.core.errors import EXIT_CONFIG, FtwError

IMAGE = "ftflow-runtime:0.1"
DOCKER_DIR = Path(__file__).resolve().parents[3] / "docker"
BUILD_TIMEOUT = 900
EXIT_NO_RUNTIME = 16
WORK_DIR = "/work"
CACHE_DIR = "/cache"
# 训练镜像里引擎二进制的位置；可用 FTFLOW_TRAIN_BINARY 覆盖。
ENGINE_BINARY = "llamafactory-cli"
ENV_TRAIN_BINARY = "FTFLOW_TRAIN_BINARY"
# GPU 用 CDI 映射（ADR-0002）：设备清单可版本化，比 --device 串可审计。
CDI_GPU_ALL = "nvidia.com/gpu=all"
GPU_OFF = "none"


def podman() -> str:
    found = shutil.which("podman")
    if not found:
        raise FtwError(
            "NO_CONTAINER_RUNTIME：未找到 podman",
            code=EXIT_NO_RUNTIME,
            hint="安装 podman 并 `podman machine start` 后重试",
        )
    return found


def image_exists(image: str = IMAGE) -> bool:
    completed = subprocess.run(
        [podman(), "image", "exists", image],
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


def build_image(image: str = IMAGE) -> str:
    """从仓库内 Dockerfile 构建运行镜像；输出直接透传给用户。"""
    dockerfile = dockerfile_for(image)
    completed = subprocess.run(
        [podman(), "build", "-t", image, "-f", str(dockerfile), str(dockerfile.parent)],
        text=True,
        check=False,
        timeout=BUILD_TIMEOUT,
    )
    if completed.returncode != 0:
        raise FtwError(f"镜像构建失败，退出码 {completed.returncode}", hint="看上面 podman 的输出")
    return image


def image_digest(image: str = IMAGE) -> str | None:
    """镜像 digest（sha256:…）：钉住它才谈得上「跑的就是校验过的那个镜像」。"""
    completed = subprocess.run(
        [podman(), "image", "inspect", "--format", "{{.Digest}}", image],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    digest = completed.stdout.strip()
    return digest or None


def gpu_args(gpu: str, *, host_is_linux: bool | None = None,
             cdi_spec_dir: str | None = None) -> list[str]:
    """GPU 映射参数：Linux + NVIDIA 用 CDI；别的主机不给 GPU（ADR-0002）。

    host_is_linux 显式给出时按它算：远端容器跑在远端机上，参数按远端算。
    不给就按本机算——控制面是 macOS 时按本机算会什么都不给，远端就白拿不到 GPU。

    cdi_spec_dir 是 CDI 规格目录：podman 5.7 默认不搜用户家目录，规格放在
    ~/.cdi 时不指明就解析不了（实测 unresolvable CDI devices）。
    """
    if host_is_linux is None:
        host_is_linux = platform.system() == "Linux"
    if not host_is_linux or not gpu or gpu == GPU_OFF:
        return []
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


def run_args(mount_source: str, extra_args: list[str]) -> list[str]:
    """podman run 的公共参数：额外参数 + 只挂工程目录。

    mount_source 是宿主上的工程目录：本机传本地路径，远端传远端运行目录。
    extra_args 是调用方定好的 podman 参数（设备映射、引擎环境变量）。
    """
    return [
        *extra_args,
        "--rm",
        "--userns=keep-id",
        "-v",
        f"{mount_source}:{WORK_DIR}",
        "-w",
        WORK_DIR,
    ]


def build_command(project_dir: Path, image: str = IMAGE, gpu: str = "") -> list[str]:
    """在工程目录内跑 build_data.py；只挂载工程目录，不挂宿主其它路径。"""
    return [
        podman(),
        "run",
        *run_args(str(project_dir), gpu_args(gpu)),
        image,
        "python",
        "build_data.py",
    ]


def train_binary() -> str:
    """镜像内引擎二进制的名字/路径。"""
    return os.environ.get(ENV_TRAIN_BINARY) or ENGINE_BINARY


SECRET_ENV_NAMES = frozenset({"HF_TOKEN", "MODELSCOPE_API_TOKEN", "HUGGING_FACE_HUB_TOKEN"})


def _validate_env_name(name: str) -> str:
    if not name or "=" in name or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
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
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
            raise FtwError(f"容器环境变量 {key} 的值含控制字符", code=EXIT_CONFIG)
        args.extend(["-e", f"{key}={value}"])
    for name in opts.forward_env:
        # 严禁拼 `-e VAR=<val>` 到 argv：只透传变量名，值由子进程 env 字典提供。
        args.extend(["-e", _validate_env_name(name)])
    return args


@dataclass(frozen=True)
class ContainerTrainOptions:
    """容器训练的附加选项：模型来源、宿主模型缓存根、容器名、机密变量名与非机密 env。"""

    model_source: str = ""
    cache_dir: Path | None = None
    name: str | None = None
    forward_env: tuple[str, ...] = ()
    extra_env: tuple[tuple[str, str], ...] = ()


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
        *gpu_args(gpu),
        *cache_args,
        *hub_env(opts.model_source),
        *_extra_env_args(opts),
    ]
    return [
        podman(),
        "run",
        *name_args,
        *run_args(str(project_dir), extra),
        image,
        train_binary(),
        "train",
        f"{WORK_DIR}/{relative.as_posix()}",
    ]
