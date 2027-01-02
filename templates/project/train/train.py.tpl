#!/usr/bin/env python3
"""薄封装训练脚本：组装引擎 CLI 参数并启动子进程。

工程：{{NAME}}
只做三件事：拼 argv、起子进程、转发日志；不含训练循环（US-GEN-003，≤200 行）。
不 import ftflow（契约 G1）；路径全部相对工程根（契约 G3）。
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RECIPE = "train/recipe.yaml"
ENGINE_BIN = {{TRAIN_ENGINE_BIN}}
ENGINE_ENV = {{TRAIN_ENGINE_ENV}}
ENGINE_SUBCMD = {{TRAIN_SUBCMD}}
ENGINE_LABEL = {{TRAIN_ENGINE_LABEL}}
EXIT_CONFIG = 2
EXIT_ENGINE = 7


def engine_command() -> str:
    """找引擎可执行文件：先看环境变量，再看 PATH。

    环境变量优先：训练环境常把引擎装在独立 venv 里，PATH 里不一定有。
    """
    for name in ENGINE_ENV:
        value = os.environ.get(name)
        if value:
            return value
    return shutil.which(ENGINE_BIN) or ENGINE_BIN


def resolve_recipe(value: str) -> Path:
    """把配方路径解析到工程根下；越出工程目录即失败。"""
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"配方路径越出工程目录：{value}")
    return path


def build_argv(recipe: Path) -> list[str]:
    """引擎命令行：`<引擎> <子命令...> <配方>`，配方用相对工程根的路径。"""
    return [engine_command(), *ENGINE_SUBCMD, recipe.relative_to(ROOT).as_posix()]


def engine_available(binary: str) -> bool:
    """引擎可执行文件是否可用：环境变量指向的文件或 PATH 里的命令。"""
    if os.sep in binary:
        return Path(binary).is_file()
    return shutil.which(binary) is not None


def _strip_unquoted_comment(raw: str) -> str:
    quote: str | None = None
    for idx, ch in enumerate(raw):
        if ch in ("'", '"') and (idx == 0 or raw[idx - 1] != "\\"):
            quote = None if quote == ch else (ch if quote is None else quote)
        elif ch == "#" and quote is None and (idx == 0 or raw[idx - 1].isspace()):
            return raw[:idx].strip()
    return raw.strip()


def _extract_model_name_or_path(recipe: Path) -> str | None:
    """从 YAML 配方提取顶层 model_name_or_path（纯标准库，忽略缩进行与行内注释）。"""
    try:
        text = recipe.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if not line or line[0].isspace() or line.startswith("#"):
            continue
        if not line.startswith("model_name_or_path:"):
            continue
        raw = _strip_unquoted_comment(line.split(":", 1)[1].strip())
        if not raw:
            return None
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
            raw = raw[1:-1].strip()
        if not raw or raw.startswith("-"):
            return None
        return raw
    return None


def _maybe_resolve_modelscope_model(recipe: Path) -> str | None:
    """ModelScope 模式下将模型 ID 预下载到本地快照路径（仅 python 引擎）。"""
    if os.environ.get("USE_MODELSCOPE_HUB") != "1" or ENGINE_BIN != "python":
        return None
    model_id = _extract_model_name_or_path(recipe)
    if not model_id or model_id.startswith("-") or "/" not in model_id or Path(model_id).exists():
        return None
    try:
        snapshot_download = importlib.import_module("modelscope").snapshot_download
        resolved = str(snapshot_download(model_id)).strip()
    except Exception as exc:  # noqa: BLE001 - 回退让下游引擎自行处理下载
        print(f"[train] modelscope 预下载跳过（{model_id}）：{exc}", file=sys.stderr)
        return None
    if not resolved or resolved.startswith("-"):
        return None
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(description=f"按配方启动 {ENGINE_LABEL} 训练")
    parser.add_argument("--recipe", default=DEFAULT_RECIPE, help="配方路径（相对工程根）")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不启动引擎")
    args = parser.parse_args()

    try:
        recipe = resolve_recipe(args.recipe)
    except ValueError as exc:
        print(f"{exc}（退出码 {EXIT_CONFIG}）", file=sys.stderr)
        return EXIT_CONFIG
    if not recipe.is_file():
        print(
            f"缺少配方：{recipe.relative_to(ROOT)}（退出码 {EXIT_CONFIG}）",
            file=sys.stderr,
        )
        return EXIT_CONFIG

    argv = build_argv(recipe)
    print("[train] " + " ".join(argv), flush=True)
    if args.dry_run:
        return 0
    if not engine_available(argv[0]):
        hint = f"或用 {ENGINE_ENV[0]}=<路径> 指定" if ENGINE_ENV else "请确认已加入 PATH"
        print(
            f"未找到训练引擎 {argv[0]}：装 {ENGINE_LABEL}，{hint}（退出码 {EXIT_ENGINE}）",
            file=sys.stderr,
        )
        return EXIT_ENGINE
    ms_model = _maybe_resolve_modelscope_model(recipe)
    if ms_model:
        argv.extend(["--model_name_or_path", ms_model])

    # 不接管 stdout/stderr：引擎日志原样转发到调用方，退出码原样传回。
    return subprocess.run(argv, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
