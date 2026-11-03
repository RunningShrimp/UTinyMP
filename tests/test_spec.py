"""Spec 校验：字段级报错与语义规则。"""

from __future__ import annotations

from typing import Any

import pytest

from ftflow.core.spec import validate_mapping


def minimal(**overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": "demo"},
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": "datasets/source/raw.jsonl"}],
            "pipeline": [{"id": "inspect"}, {"id": "split", "with": {"train": 0.9}}],
        },
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct", "source": "modelscope"},
        "training": {"steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}]},
    }
    raw.update(overrides)
    return raw


def test_minimal_ok() -> None:
    assert validate_mapping(minimal()) == []


def test_unknown_top_level_field_is_reported() -> None:
    errors = validate_mapping(minimal(unknown_key=1))
    assert [e.loc for e in errors] == ["unknown_key"]
    assert "extra" in errors[0].message.lower()


def test_bad_name_points_at_field() -> None:
    errors = validate_mapping(minimal(metadata={"name": "Bad_Name"}))
    assert [e.loc for e in errors] == ["metadata.name"]


def test_duplicate_pipeline_id() -> None:
    raw = minimal()
    raw["data"]["pipeline"] = [{"id": "inspect"}, {"id": "inspect"}, {"id": "split"}]
    assert any("重复的步骤 id" in e.message for e in validate_mapping(raw))


def test_missing_split_is_semantic_error() -> None:
    raw = minimal()
    raw["data"]["pipeline"] = [{"id": "inspect"}]
    assert any("split" in e.message for e in validate_mapping(raw))


def test_missing_raw_source() -> None:
    raw = minimal()
    raw["data"]["sources"] = [{"id": "s3raw", "type": "local", "path": "x.jsonl"}]
    assert any("raw" in e.message for e in validate_mapping(raw))


@pytest.mark.parametrize("method", ["full", "lora", "qlora"])
def test_methods_accepted(method: str) -> None:
    raw = minimal()
    raw["training"]["steps"] = [{"task": "sft", "method": method, "backend": "llamafactory"}]
    assert validate_mapping(raw) == []
