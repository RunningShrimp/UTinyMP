"""Pipeline Compiler：把 Canonical Spec 编译成可执行 Plan（步骤 DAG + 内容寻址键）。

设计见 docs/design/architecture.md §5.1 / §7.2。缓存键 = sha256(步骤配置 + 上游键 + 工具版本)。
编译只做静态计算，不读数据、不写状态。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from ftflow import __version__
from ftflow.core.errors import FtwError
from ftflow.core.spec import Project

EXIT_CONFIG = 2
DATA_STEP_IDS = (
    "inspect",
    "normalize",
    "dedupe",
    "quality_filter",
    "split",
    "tokenize_preview",
)


@dataclass(frozen=True)
class PlanStep:
    """一个可执行节点。id 带命名空间：data.* / train.* / eval.*。"""

    id: str
    kind: str
    params: dict[str, Any]
    depends_on: tuple[str, ...]
    cache_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "params": self.params,
            "depends_on": list(self.depends_on),
            "cache_key": self.cache_key,
        }


@dataclass(frozen=True)
class Plan:
    project: str
    steps: tuple[PlanStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"project": self.project, "steps": [step.to_dict() for step in self.steps]}

    def step(self, step_id: str) -> PlanStep | None:
        return next((step for step in self.steps if step.id == step_id), None)


def _digest(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def compile_plan(project: Project) -> Plan:
    """数据步骤线性串联，训练接在最后一个数据步骤后，评测接在训练后。"""
    steps: list[PlanStep] = []
    previous: str | None = None
    previous_key: str | None = None

    for step in project.data.pipeline:
        if step.id not in DATA_STEP_IDS:
            raise FtwError(
                f"未知的数据步骤：{step.id}",
                code=EXIT_CONFIG,
                hint=f"可用步骤：{', '.join(DATA_STEP_IDS)}",
            )
        step_id = f"data.{step.id}"
        key = _digest(
            {
                "kind": "data",
                "id": step.id,
                "with": step.params or {},
                "up": previous_key,
                "tool": __version__,
            }
        )
        steps.append(
            PlanStep(
                id=step_id,
                kind="data",
                params=step.params or {},
                depends_on=(previous,) if previous else (),
                cache_key=key,
            )
        )
        previous = step_id
        previous_key = key

    if previous is None:
        raise FtwError("数据管线为空", code=EXIT_CONFIG)

    for index, training in enumerate(project.training.steps, start=1):
        step_id = f"train.{training.method}.{training.task}"
        if any(step.id == step_id for step in steps):
            step_id = f"{step_id}#{index}"
        key = _digest(
            {
                "kind": "train",
                "task": training.task,
                "method": training.method,
                "backend": training.backend,
                "model": project.model.id,
                "hyper": project.training.hyperparameters,
                "backend_options": project.training.backend_options,
                "up": previous_key,
                "tool": __version__,
            }
        )
        steps.append(
            PlanStep(
                id=step_id,
                kind="train",
                params={
                    "task": training.task,
                    "method": training.method,
                    "backend": training.backend,
                    "model": project.model.id,
                },
                depends_on=(previous,),
                cache_key=key,
            )
        )
        previous = step_id
        previous_key = key

    if project.evaluation.enabled:
        key = _digest(
            {
                "kind": "eval",
                "compare_with_base": project.evaluation.compare_with_base,
                "metrics": project.evaluation.metrics,
                "up": previous_key,
                "tool": __version__,
            }
        )
        steps.append(
            PlanStep(
                id="eval.compare",
                kind="eval",
                params={
                    "compare_with_base": project.evaluation.compare_with_base,
                    "metrics": project.evaluation.metrics,
                },
                depends_on=(previous,) if previous else (),
                cache_key=key,
            )
        )

    return Plan(project=project.metadata.name, steps=tuple(steps))
