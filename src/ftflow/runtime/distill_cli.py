"""蒸馏后台任务入口：`python -m ftflow.runtime.distill_cli <project> [--limit N]`。

只做参数解析与退出码映射；真正逻辑在 `ftflow.runtime.distill`，与 CLI 同源。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ftflow.core.errors import FtwError
from ftflow.runtime import distill


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ftflow-distill")
    parser.add_argument("project", help="工程目录")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--approve", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        summary = distill.run(
            Path(args.project),
            limit=args.limit,
            concurrency=args.concurrency,
            approve=bool(args.approve),
        )
    except FtwError as exc:
        print(f"蒸馏失败：{exc.message}", file=sys.stderr)
        if exc.hint:
            print(f"提示：{exc.hint}", file=sys.stderr)
        return exc.code
    print(
        f"done={summary['done']} failed={summary['failed']} cached={summary['cached']} "
        f"tokens_in={summary['tokens_in']} tokens_out={summary['tokens_out']} "
        f"cost={summary['cost']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
