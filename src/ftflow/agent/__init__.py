"""数据 Agent：只做理解与规划，产出可评审的提案（AGENTS §3.5）。

本包只做导出与装配，不写业务；执行永远由确定性 Runtime 负责。
"""

from __future__ import annotations

from ftflow.agent.proposals import cleaning_proposal, schema_proposal

__all__ = ["cleaning_proposal", "schema_proposal"]
