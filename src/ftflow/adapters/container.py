"""容器执行面：Podman 起数据构建与训练；镜像与参数集中在这里（ADR-0002）。

控制面不 import 引擎，只拼 argv 与解析退出码。
镜像引用优先用 Spec 的 runtime.image / runtime.image_digest（PRD §7），
没有声明才回落到默认镜像。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from ftflow.core.errors import FtwError

IMAGE = "ftflow-runtime:0.1"
DOCKERFILE = Path(__file__).resolve().parents[3] / "docker" / "ftflow-runtime.Dockerfile"
BUILD_TIMEOUT = 900
EXIT_NO_RUNTIME = 16
WORK_DIR = "/work"
# 训练镜像里引擎二进制的位置；可用 FTFLOW_TRAIN_BINARY 覆盖。
ENGINE_BINARY = "llamafactory-cli"
ENV_TRAIN_BINARY = "FTFLOW_TRAIN_BINARY"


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


def build_image(image: str = IMAGE) -> str:
    """从仓库内 Dockerfile 构建运行镜像；输出直接透传给用户。"""
    if not DOCKERFILE.is_file():
        raise FtwError(f"缺少 Dockerfile：{DOCKERFILE}", hint="检查仓库是否完整")
    completed = subprocess.run(
        [podman(), "build", "-t", image, "-f", str(DOCKERFILE), str(DOCKERFILE.parent)],
        text=True,
        check=False,
        timeout=BUILD_TIMEOUT,
    )
    if completed.returncode != 0:
        raise FtwError(f"镜像构建失败，退出码 {completed.returncode}", hint="看上面 podman 的输出")
    return image


def build_command(project_dir: Path, image: str = IMAGE) -> list[str]:
    """在工程目录内跑 build_data.py；只挂载工程目录，不挂宿主其它路径。"""
    return [
        podman(),
        "run",
        "--rm",
        "--userns=keep-id",
        "-v",
        f"{project_dir}:{WORK_DIR}",
        "-w",
        WORK_DIR,
        image,
        "python",
        "build_data.py",
    ]


def train_binary() -> str:
    """镜像内引擎二进制的名字/路径。"""
    return os.environ.get(ENV_TRAIN_BINARY) or ENGINE_BINARY


def train_command(project_dir: Path, recipe_path: Path, image: str = IMAGE) -> list[str]:
    """在镜像里跑引擎 CLI：只挂工程目录，配方走工程内相对路径。

    配方在工程目录内（experiments/exp-NNN/recipe.yaml），所以容器里用 /work 下的相对路径；
    宿主上的绝对路径在容器里不存在。
    """
    relative = recipe_path.resolve().relative_to(project_dir.resolve())
    return [
        podman(),
        "run",
        "--rm",
        "--userns=keep-id",
        "-v",
        f"{project_dir}:{WORK_DIR}",
        "-w",
        WORK_DIR,
        image,
        train_binary(),
        "train",
        f"{WORK_DIR}/{relative.as_posix()}",
    ]
