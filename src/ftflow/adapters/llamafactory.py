"""LLaMA-Factory 适配器：只拼固定版本 CLI 命令，不 import 引擎（AGENTS §3.3 / ADR-0002）。

引擎装在哪个环境由 `FTFLOW_LLAMAFACTORY` 决定；默认从 PATH 找 `llamafactory-cli`。
引擎名与配方路径都放在这一层：core 不该硬编码引擎名（AGENTS §3.3 #1 的 fitness check）。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from ftflow.core.errors import FtwError

# 引擎标识与配方路径属于适配器，不属于 core。
KIND = "llamafactory"
RECIPE_PATH = "recipes/llamafactory_sft.yaml"
BINARY = "llamafactory-cli"
ENV_BINARY = "FTFLOW_LLAMAFACTORY"
VERSION_TIMEOUT_S = 10
# QLoRA 的 4 位量化由 bitsandbytes 提供；缺它引擎会在跑到一半时才炸。
QLORA_PACKAGE = "bitsandbytes"
MODULE_CHECK_TIMEOUT_S = 30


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
    return project_dir / RECIPE_PATH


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


def version() -> str | None:
    """引擎版本；取不到返回 None，不阻断运行。

    控制面机器上可能根本没装引擎，硬失败会让「只调度不训练」的机器不可用；
    版本写进命令凭证是为了复现，不是为了卡流程。
    """
    override = os.environ.get(ENV_BINARY)
    resolved = override if override and Path(override).is_file() else shutil.which(BINARY)
    if resolved is None:
        return None
    try:
        completed = subprocess.run(
            [resolved, "version"],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    text = (completed.stdout + completed.stderr).strip()
    return text.splitlines()[0].strip() if text else None


def engine_python() -> str | None:
    """引擎解释器：llamafactory-cli 的 shebang 就是它所在的 python。

    拿不到就返回 None（预检只做能确认的事，不猜）。
    """
    override = os.environ.get(ENV_BINARY)
    resolved = override if override and Path(override).is_file() else shutil.which(BINARY)
    if resolved is None:
        return None
    try:
        first = Path(resolved).read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return None
    if not first.startswith("#!"):
        return None
    shebang = first[2:].strip()
    return shebang if "python" in shebang else None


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


def method_problem(method: str) -> str | None:
    """这个微调方式在当前引擎环境里跑不了就说清楚；没问题返回 None。

    只认 QLoRA 缺 bitsandbytes 这一种——它是唯一「方法本身跑不起来」的情况，
    其余环境问题留给引擎自己报。
    """
    if method != "qlora":
        return None
    interpreter = engine_python()
    if interpreter is None:
        return None
    if _has_module(interpreter, QLORA_PACKAGE) is not False:
        return None
    return (
        f"qlora 需要 {QLORA_PACKAGE}（4 位量化），"
        f"但训练环境 {interpreter} 里没有装"
    )
