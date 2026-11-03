"""Pipeline Compiler：DAG、缓存键稳定性与未知步骤报错。"""

from __future__ import annotations

from typing import Any

import pytest

from ftflow.core.compiler import compile_plan
from ftflow.core.errors import FtwError
from ftflow.core.spec import Project


def spec(**overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": "demo", "goal": "客服售后"},
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": "datasets/source/raw.jsonl"}],
            "pipeline": [
                {"id": "inspect"},
                {"id": "normalize", "with": {"schema": "chat"}},
                {"id": "dedupe", "with": {"method": "exact"}},
                {"id": "split", "with": {"train": 0.9, "valid": 0.05, "test": 0.05}},
            ],
        },
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct", "source": "modelscope"},
        "training": {
            "steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}],
            "hyperparameters": {"epochs": 1, "lr": 1.0e-4},
        },
    }
    raw.update(overrides)
    return raw


def test_data_chain_then_training() -> None:
    plan = compile_plan(Project.model_validate(spec()))
    assert [step.id for step in plan.steps] == [
        "data.inspect",
        "data.normalize",
        "data.dedupe",
        "data.split",
        "train.qlora.sft",
        "eval.compare",
    ]
    split = plan.step("data.split")
    assert split is not None
    assert split.depends_on == ("data.dedupe",)
    train = plan.step("train.qlora.sft")
    assert train is not None
    assert train.depends_on == ("data.split",)


def test_cache_key_is_stable_and_param_sensitive() -> None:
    first = compile_plan(Project.model_validate(spec()))
    second = compile_plan(Project.model_validate(spec()))
    assert first.to_dict() == second.to_dict()

    changed = spec()
    changed["data"]["pipeline"][1]["with"] = {"schema": "sharegpt"}
    third = compile_plan(Project.model_validate(changed))
    assert first.step("data.inspect").cache_key == third.step("data.inspect").cache_key
    assert first.step("data.split").cache_key != third.step("data.split").cache_key


def test_unknown_step_is_config_error() -> None:
    raw = spec()
    raw["data"]["pipeline"] = [{"id": "inspect"}, {"id": "explode"}]
    with pytest.raises(FtwError) as caught:
        compile_plan(Project.model_validate(raw))
    assert caught.value.code == 2
    assert "explode" in caught.value.message


def test_empty_pipeline_is_rejected_by_spec() -> None:
    from pydantic import ValidationError

    raw = spec()
    raw["data"]["pipeline"] = []
    with pytest.raises(ValidationError):
        Project.model_validate(raw)
