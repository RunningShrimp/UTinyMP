"""人工确认：破坏性或高成本动作执行前，人点头才动手（AGENTS §2.6 R4）。

非交互环境必须显式 `--yes`：脚本里没人能点头，猜错就是不可逆动作。
"""

from __future__ import annotations

import sys
from typing import TextIO

from ftflow.core.errors import FtwError

AFFIRMATIONS = frozenset({"y", "yes", "是", "好"})
EXIT_CONFIG = 2


def confirm(
    prompt: str,
    *,
    yes: bool = False,
    stream_in: TextIO | None = None,
    stream_out: TextIO | None = None,
) -> bool:
    """人确认才动手；返回 False 表示人拒绝。

    非交互环境没有 `--yes` 就直接报错退出：不能把「没人应答」当成同意。
    """
    out = stream_out if stream_out is not None else sys.stdout
    if yes:
        out.write("已用 --yes 批准执行\n")
        return True
    source = stream_in if stream_in is not None else sys.stdin
    if not source.isatty():
        raise FtwError(
            "非交互环境不能确认执行：加 --yes 显式批准",
            code=EXIT_CONFIG,
        )
    out.write(prompt)
    out.flush()
    return source.readline().strip().lower() in AFFIRMATIONS
