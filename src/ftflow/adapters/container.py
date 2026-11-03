"""容器执行面：Podman 起数据构建；镜像与参数集中在这里（ADR-0002）。

控制面不 import 引擎，只拼 argv 与解析退出码。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ftflow.core.errors import FtwError

IMAGE = "ftflow-runtime:0.1"
DOCKERFILE = Path(__file__).resolve().parents[3] / "docker" / "ftflow-runtime.Dockerfile"
BUILD_TIMEOUT = 900
EXIT_CONFIG = 2


def podman() -> str:
    found = shutil.which("podman")
    if not found:
        raise FtwError("未找到 podman", hint="安装 podman 并 `podman machine start` 后重试")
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
        f"{project_dir}:/work",
        "-w",
        "/work",
        image,
        "python",
        "build_data.py",
    ]
