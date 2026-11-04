"""执行面：教师蒸馏引擎等独立进程侧能力（AGENTS §3.1）。

执行面只消费 Canonical Spec 与事件，不反向依赖控制面（api / agent / supervisor）。
本包只做导出与装配，不写业务；子模块按需 import（from ftflow.runtime import distill）。
"""

from __future__ import annotations

__all__: list[str] = []
