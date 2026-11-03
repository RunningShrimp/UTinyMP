"""LLaMA-Factory 适配器：只拼固定版本 CLI 命令，不 import 引擎（AGENTS §3.3 / ADR-0002）。

引擎装在哪个环境由 `FTFLOW_LLAMAFACTORY` 决定；默认从 PATH 找 `llamafactory-cli`。
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from ftflow.core.errors import FtwError

BINARY = "llamafactory-cli"
ENV_BINARY = "FTFLOW_LLAMAFACTORY"
TRAIN_RECIPE = "recipes/llamafactory_sft.yaml"


def binary() -> str:
    override = os.environ.get(ENV_BINARY)
    if override:
        if not Path(override).is_file():
            raise FtwError(f"{ENV_BINARY} 指向的文件不存在：{override}", hint="检查环境变量")
        return override
    found = shutil.which(BINARY)
    if not found:
        raise FtwError(
            "未找到 llamafactory-cli",
            hint="在训练环境安装 LLaMA-Factory，或设置 FTFLOW_LLAMAFACTORY 指向可执行文件",
        )
    return found


def recipe_path(project_dir: Path) -> Path:
    return project_dir / TRAIN_RECIPE


def train_argv(project_dir: Path) -> list[str]:
    """`llamafactory-cli train <recipe>`；配方本身由 Spec 生成，不在这里拼超参。"""
    recipe = recipe_path(project_dir)
    if not recipe.is_file():
        raise FtwError(
            f"缺少训练配方：{recipe.relative_to(project_dir)}", hint="先 ftflow regenerate"
        )
    return [binary(), "train", str(recipe)]
