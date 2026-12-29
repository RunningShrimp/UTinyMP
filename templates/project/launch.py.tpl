#!/usr/bin/env python3
"""跨平台工程启动入口：{{NAME}}。

数据构建 + 训练启动。不 import ftflow（G1），所有路径相对工程根（G3）。
再生成只出 diff / 写 <file>.ftflow-new，手改不会被静默覆盖，用 ftflow regenerate 裁决。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run_step(argv: list[str]) -> int:
    return subprocess.run(argv, cwd=ROOT, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="数据构建与训练启动（跨平台入口）")
    parser.add_argument("--dry-run", action="store_true", help="只打印将要执行的训练命令，不启动训练")
    args = parser.parse_args()

    build_rc = _run_step([sys.executable, "build_data.py"])
    if build_rc != 0:
        return build_rc

    if args.dry_run:
        print("[dry-run] python build_data.py            # 已完成")
        print(f"[dry-run] {sys.executable} train/train.py --dry-run")
        return 0

    return _run_step([sys.executable, "train/train.py"])


if __name__ == "__main__":
    raise SystemExit(main())
