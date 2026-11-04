"""数据 Agent：只做理解与规划，产出可评审的提案（AGENTS §3.5）。

本包只做导出与装配，不写业务；执行永远由确定性 Runtime 负责。
导出走惰性 __getattr__：远端 agent 只跑 `ftflow.agent.service`，
不该因为 import 这个包就把 pydantic / yaml 一并拖进来。
"""

from __future__ import annotations

from typing import Any

__all__ = ["cleaning_proposal", "schema_proposal"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ftflow.agent import proposals

        return getattr(proposals, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
