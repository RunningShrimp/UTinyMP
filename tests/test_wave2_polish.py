"""Wave 2 polish 回归测试：追踪项目名 YAML 引号、ROI 金额上限与默认成本提示、README 参数。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from ftflow.core.generator import render_files
from ftflow.core.roi import MAX_MONEY_AMOUNT, RoiInput, estimate_roi
from ftflow.core.spec import Project

REPO_ROOT = Path(__file__).resolve().parent.parent
RECIPE_REL_PATHS = ("train/recipe.yaml", "recipes/llamafactory_sft.yaml")


def _base_spec(**training_overrides: Any) -> dict[str, Any]:
    training: dict[str, Any] = {
        "steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}],
        "hyperparameters": {"epochs": 1, "lr": 1.0e-4, "batch_size": 1, "grad_accum": 8},
    }
    training.update(training_overrides)
    return {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": "demo"},
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": "datasets/source/raw.jsonl"}],
            "pipeline": [{"id": "inspect"}, {"id": "split", "with": {"train": 0.9}}],
        },
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct", "source": "modelscope"},
        "training": training,
    }


@pytest.mark.parametrize(
    ("provider", "field_name"),
    [("swanlab", "swanlab_project"), ("trackio", "run_name")],
)
@pytest.mark.parametrize("project_name", ["123", "1.0", "true", "null"])
def test_tracking_project_stays_string_in_yaml(
    provider: str, field_name: str, project_name: str
) -> None:
    rendered = render_files(
        Project.model_validate(
            _base_spec(tracking={"provider": provider, "project": project_name})
        )
    )
    for rel_path in RECIPE_REL_PATHS:
        parsed = yaml.safe_load(rendered[rel_path])
        value = parsed[field_name]
        assert isinstance(value, str)
        assert value == project_name


def test_tracking_provider_none_is_byte_identical() -> None:
    default_files = render_files(Project.model_validate(_base_spec()))
    explicit_none = render_files(
        Project.model_validate(
            _base_spec(tracking={"provider": "none", "project": "123", "mode": "cloud"})
        )
    )
    assert default_files == explicit_none
    for rel_path in RECIPE_REL_PATHS:
        assert default_files[rel_path].encode("utf-8") == explicit_none[rel_path].encode("utf-8")


@pytest.mark.parametrize(
    "field_name",
    ["api_input_per_1m", "api_output_per_1m", "monthly_infra_cost", "one_time_train_cost"],
)
def test_roi_rejects_huge_finite_decimal_on_money_fields(field_name: str) -> None:
    from decimal import Decimal

    kwargs: dict[str, Any] = {
        "monthly_requests": 1000,
        "avg_input_tokens": 100,
        "avg_output_tokens": 100,
        field_name: Decimal("1e27"),
    }
    with pytest.raises(ValidationError):
        RoiInput(**kwargs)
    assert MAX_MONEY_AMOUNT == Decimal("1000000000")


@pytest.mark.parametrize(
    "task_type",
    ["dynamic_knowledge_qa", "distill_small_model", "other"],
)
def test_roi_notes_default_infra_cost_when_api_prices_overridden(task_type: Any) -> None:
    from decimal import Decimal

    report = estimate_roi(
        RoiInput(
            monthly_requests=100_000,
            avg_input_tokens=1000,
            avg_output_tokens=500,
            api_input_per_1m=Decimal("5"),
            api_output_per_1m=Decimal("10"),
            monthly_infra_cost=None,
            task_type=task_type,
        )
    )
    assert any("自定义 API 单价" in reason for reason in report.reasons)
    assert any(
        "自建月度固定成本仍使用 2026 参考估算值" in reason for reason in report.reasons
    )


def test_roi_infra_cost_note_independent_of_default_api_price() -> None:
    from decimal import Decimal

    with_default_infra = estimate_roi(
        RoiInput(
            monthly_requests=100_000,
            avg_input_tokens=1000,
            avg_output_tokens=500,
            api_input_per_1m=Decimal("5"),
            monthly_infra_cost=None,
        )
    )
    assert any("单价含内置参考估算值" in reason for reason in with_default_infra.reasons)
    assert any(
        "自建月度固定成本仍使用 2026 参考估算值" in reason for reason in with_default_infra.reasons
    )

    with_custom_infra = estimate_roi(
        RoiInput(
            monthly_requests=100_000,
            avg_input_tokens=1000,
            avg_output_tokens=500,
            monthly_infra_cost=Decimal("200"),
        )
    )
    assert any("单价含内置参考估算值" in reason for reason in with_custom_infra.reasons)
    assert not any(
        "自建月度固定成本仍使用 2026 参考估算值" in reason for reason in with_custom_infra.reasons
    )


def test_readme_uses_source_flag_for_ftflow_import() -> None:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"ftflow import .+ --source\b", text)
    assert not re.search(r"\bimport\s+.*--from\b", text)
