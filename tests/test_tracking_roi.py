"""实验追踪透传（TrackingSpec / generator）与纯函数 ROI 测算器单测。"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from ftflow.core.generator import render_files
from ftflow.core.roi import (
    DEFAULT_API_PRICES,
    DEFAULT_CLOUD_GPU_HOURLY,
    DEFAULT_HOSTED_MONTHLY_COST,
    DEFAULT_TRAIN_HOURS,
    RoiInput,
    RoiReport,
    estimate_roi,
)
from ftflow.core.spec import Project, TrackingSpec, validate_mapping

GOLDEN_SCHEMA = Path(__file__).parent / "golden" / "project_schema.json"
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


def _recipe_delta(tracking: dict[str, Any]) -> list[str]:
    base_files = render_files(Project.model_validate(_base_spec()))
    tracked_files = render_files(Project.model_validate(_base_spec(tracking=tracking)))
    base_lines = base_files[RECIPE_REL_PATHS[0]].splitlines()
    tracked_lines = tracked_files[RECIPE_REL_PATHS[0]].splitlines()
    assert tracked_lines[: len(base_lines)] == base_lines
    assert tracked_files[RECIPE_REL_PATHS[0]] == tracked_files[RECIPE_REL_PATHS[1]]
    return tracked_lines[len(base_lines) :]


def test_tracking_spec_valid_and_defaults() -> None:
    default_spec = TrackingSpec()
    assert default_spec.provider == "none"
    assert default_spec.project is None
    assert default_spec.mode == "local"

    for provider in ("none", "swanlab", "trackio", "mlflow", "wandb"):
        parsed = TrackingSpec(provider=provider, project="Demo_Proj-1.0", mode="cloud")
        assert parsed.provider == provider
        assert parsed.project == "Demo_Proj-1.0"
        assert parsed.mode == "cloud"

    assert validate_mapping(_base_spec()) == []
    project = Project.model_validate(_base_spec())
    assert project.training.tracking == default_spec


@pytest.mark.parametrize(
    "bad_project",
    ["bad name", "../evil", "", ".hidden", "-dash", "a" * 65, "proj/sub", "proj:v1"],
)
def test_tracking_spec_rejects_invalid_project_name(bad_project: str) -> None:
    errors = validate_mapping(_base_spec(tracking={"provider": "swanlab", "project": bad_project}))
    assert any(err.loc == "/training/tracking/project" for err in errors)


def test_tracking_spec_rejects_unknown_provider_and_extra_fields() -> None:
    bad_provider = validate_mapping(_base_spec(tracking={"provider": "tensorboard"}))
    assert any(err.loc == "/training/tracking/provider" for err in bad_provider)

    bad_mode = validate_mapping(_base_spec(tracking={"provider": "swanlab", "mode": "hybrid"}))
    assert any(err.loc == "/training/tracking/mode" for err in bad_mode)

    extra_field = validate_mapping(_base_spec(tracking={"provider": "mlflow", "host": "x"}))
    assert [err.loc for err in extra_field] == ["/training/tracking/host"]


def test_project_schema_matches_golden_with_tracking() -> None:
    golden = json.loads(GOLDEN_SCHEMA.read_text(encoding="utf-8"))
    assert Project.model_json_schema() == golden


def test_generator_zero_drift_when_tracking_none() -> None:
    without_tracking = render_files(Project.model_validate(_base_spec()))
    explicit_none = render_files(
        Project.model_validate(
            _base_spec(tracking={"provider": "none", "project": "ignored", "mode": "cloud"})
        )
    )
    for rel_path in RECIPE_REL_PATHS:
        assert explicit_none[rel_path] == without_tracking[rel_path]
        assert explicit_none[rel_path].encode("utf-8") == without_tracking[rel_path].encode("utf-8")


@pytest.mark.parametrize(
    ("tracking", "expected_lines"),
    [
        (
            {"provider": "swanlab", "project": "my-exp", "mode": "local"},
            ["use_swanlab: true", 'swanlab_project: "my-exp"', "swanlab_mode: local"],
        ),
        (
            {"provider": "swanlab", "mode": "local"},
            ["use_swanlab: true", "swanlab_mode: local"],
        ),
        (
            {"provider": "swanlab", "project": "cloud-exp", "mode": "cloud"},
            ["use_swanlab: true", 'swanlab_project: "cloud-exp"'],
        ),
        (
            {"provider": "trackio", "project": "trk-1"},
            ["report_to: trackio", 'run_name: "trk-1"'],
        ),
        (
            {"provider": "trackio"},
            ["report_to: trackio"],
        ),
        (
            {"provider": "mlflow", "project": "ignored-by-mlflow"},
            ["report_to: mlflow"],
        ),
        (
            {"provider": "wandb", "project": "ignored-by-wandb"},
            ["report_to: wandb"],
        ),
    ],
)
def test_generator_tracking_provider_mapping(
    tracking: dict[str, Any], expected_lines: list[str]
) -> None:
    assert _recipe_delta(tracking) == expected_lines
    rendered = render_files(Project.model_validate(_base_spec(tracking=tracking)))
    parsed = yaml.safe_load(rendered[RECIPE_REL_PATHS[0]])
    if tracking["provider"] == "swanlab":
        assert parsed["use_swanlab"] is True
        assert ("swanlab_mode" in parsed) is (tracking.get("mode", "local") == "local")
    else:
        assert parsed["report_to"] == tracking["provider"]
        assert "use_swanlab" not in parsed


def test_roi_defaults_constants_present() -> None:
    assert ("CNY", "default") in DEFAULT_API_PRICES
    assert ("USD", "frontier") in DEFAULT_API_PRICES
    assert ("CNY", "local_ollama") in DEFAULT_HOSTED_MONTHLY_COST
    assert ("USD", "cloud_gpu") in DEFAULT_HOSTED_MONTHLY_COST
    assert DEFAULT_TRAIN_HOURS > 0
    assert DEFAULT_CLOUD_GPU_HOURLY["CNY"] > 0
    assert DEFAULT_CLOUD_GPU_HOURLY["USD"] > 0


def test_roi_dynamic_knowledge_qa_always_prefers_rag_first() -> None:
    report = estimate_roi(
        RoiInput(
            monthly_requests=5_000_000,
            avg_input_tokens=2000,
            avg_output_tokens=500,
            currency="CNY",
            api_preset="frontier",
            task_type="dynamic_knowledge_qa",
            one_time_train_cost=Decimal("500"),
        )
    )
    assert report.recommendation == "try_prompt_rag_first"
    assert report.monthly_savings > Decimal("0")
    assert report.payback_days is not None
    assert "RAG" in report.suggested_baseline
    assert any("动态知识问答" in reason for reason in report.reasons)


@pytest.mark.parametrize(
    "task_type",
    ["distill_small_model", "structured_tool_use", "domain_style_ocr", "other"],
)
def test_roi_recommend_finetune_exact_decimal_math(task_type: Any) -> None:
    # 1_000_000 次请求 * (1000 入 + 500 出) tokens = 1000M 入 + 500M 出
    # 输入 0.10 / 1M = 100.00；输出 0.20 / 1M = 100.00；合计 API = 200.00
    # 减去自建 50.00 → 月省 150.00；一次性训练 25.00 → 25 * 30 / 150 = 5.0 天
    report = estimate_roi(
        RoiInput(
            monthly_requests=1_000_000,
            avg_input_tokens=1000,
            avg_output_tokens=500,
            currency="USD",
            api_input_per_1m=Decimal("0.10"),
            api_output_per_1m=Decimal("0.20"),
            monthly_infra_cost=Decimal("50.00"),
            one_time_train_cost=Decimal("25.00"),
            task_type=task_type,
        )
    )
    assert report.recommendation == "recommend_finetune"
    assert report.monthly_api_cost == Decimal("200.00")
    assert report.monthly_self_hosted_cost == Decimal("50.00")
    assert report.monthly_savings == Decimal("150.00")
    assert report.one_time_train_cost == Decimal("25.00")
    assert report.payback_days == Decimal("5.0")
    assert report.annual_net_savings == Decimal("1775.00")
    assert any("自定义 API 单价" in reason for reason in report.reasons)


def test_roi_zero_train_cost_and_rounding_precision() -> None:
    free_train = estimate_roi(
        RoiInput(
            monthly_requests=100_000,
            avg_input_tokens=1000,
            avg_output_tokens=500,
            currency="CNY",
            api_input_per_1m=Decimal("10"),
            api_output_per_1m=Decimal("20"),
            monthly_infra_cost=Decimal("100"),
        )
    )
    # 100M * 10 + 50M * 20 = 1000 + 1000 = 2000; 2000 - 100 = 1900
    assert free_train.recommendation == "recommend_finetune"
    assert free_train.monthly_api_cost == Decimal("2000.00")
    assert free_train.monthly_savings == Decimal("1900.00")
    assert free_train.payback_days == Decimal("0.0")
    assert free_train.annual_net_savings == Decimal("22800.00")

    # 30 天内 exact 回本：100 * 30 / 100 = 30.0（无 1/30 截断偏差）
    exact_days = estimate_roi(
        RoiInput(
            monthly_requests=1_000_000,
            avg_input_tokens=1000,
            avg_output_tokens=1000,
            currency="USD",
            api_input_per_1m=Decimal("0.1"),
            api_output_per_1m=Decimal("0.2"),
            monthly_infra_cost=Decimal("200.00"),
            one_time_train_cost=Decimal("100.00"),
        )
    )
    assert exact_days.monthly_api_cost == Decimal("300.00")
    assert exact_days.monthly_savings == Decimal("100.00")
    assert exact_days.payback_days == Decimal("30.0")


def test_roi_marginal_on_zero_negative_and_rounding_to_zero() -> None:
    break_even = estimate_roi(
        RoiInput(
            monthly_requests=1_000,
            avg_input_tokens=500,
            avg_output_tokens=500,
            currency="CNY",
            api_input_per_1m=Decimal("100"),
            api_output_per_1m=Decimal("200"),
            monthly_infra_cost=Decimal("150"),
            one_time_train_cost=Decimal("500"),
        )
    )
    assert break_even.recommendation == "marginal_roi"
    assert break_even.monthly_savings == Decimal("0.00")
    assert break_even.payback_days is None
    assert break_even.annual_net_savings == Decimal("-500.00")

    negative = estimate_roi(
        RoiInput(
            monthly_requests=1000,
            avg_input_tokens=500,
            avg_output_tokens=200,
            currency="CNY",
            deploy_mode="cloud_gpu",
            one_time_train_cost=Decimal("100"),
        )
    )
    assert negative.recommendation == "marginal_roi"
    assert negative.monthly_self_hosted_cost == DEFAULT_HOSTED_MONTHLY_COST[("CNY", "cloud_gpu")]
    assert negative.monthly_savings < Decimal("0")
    assert negative.payback_days is None

    # 原始差值 0.001 取整后为 0.00，不得触发 ZeroDivisionError。
    tiny_positive = estimate_roi(
        RoiInput(
            monthly_requests=1,
            avg_input_tokens=1,
            avg_output_tokens=1,
            currency="USD",
            api_input_per_1m=Decimal("1000"),
            api_output_per_1m=Decimal("0"),
            monthly_infra_cost=Decimal("0"),
            one_time_train_cost=Decimal("10"),
        )
    )
    assert tiny_positive.monthly_savings == Decimal("0.00")
    assert tiny_positive.recommendation == "marginal_roi"
    assert tiny_positive.payback_days is None


def test_roi_currency_presets_and_partial_override() -> None:
    cny_report = estimate_roi(
        RoiInput(
            monthly_requests=100_000,
            avg_input_tokens=1000,
            avg_output_tokens=1000,
            currency="CNY",
            api_preset="fast",
            deploy_mode="local_ollama",
        )
    )
    # CNY fast: 100M 入 + 100M 出 => 100 * 2 + 100 * 8 = 1000; infra = 150
    assert cny_report.monthly_api_cost == Decimal("1000.00")
    assert cny_report.monthly_self_hosted_cost == Decimal("150.00")
    assert cny_report.monthly_savings == Decimal("850.00")

    usd_override = estimate_roi(
        RoiInput(
            monthly_requests=100_000,
            avg_input_tokens=1000,
            avg_output_tokens=1000,
            currency="USD",
            api_preset="default",
            api_input_per_1m=Decimal("2.00"),
            deploy_mode="cloud_gpu",
        )
    )
    # USD default output=4.00, override input=2.00 => 100*2 + 100*4 = 600; cloud_gpu=260
    assert usd_override.monthly_api_cost == Decimal("600.00")
    assert usd_override.monthly_self_hosted_cost == Decimal("260.00")
    assert usd_override.monthly_savings == Decimal("340.00")
    assert any("参考估算值" in reason for reason in usd_override.reasons)


@pytest.mark.parametrize(
    "field_name",
    ["api_input_per_1m", "api_output_per_1m", "monthly_infra_cost", "one_time_train_cost"],
)
@pytest.mark.parametrize(
    "bad_value",
    [
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("-0.01"),
        float("nan"),
        float("inf"),
    ],
)
def test_roi_rejects_non_finite_and_negative_decimals(field_name: str, bad_value: Any) -> None:
    kwargs: dict[str, Any] = {
        "monthly_requests": 1000,
        "avg_input_tokens": 100,
        "avg_output_tokens": 100,
        field_name: bad_value,
    }
    with pytest.raises(ValidationError):
        RoiInput(**kwargs)


def test_roi_rejects_invalid_bounds_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        RoiInput(monthly_requests=0, avg_input_tokens=100, avg_output_tokens=100)
    with pytest.raises(ValidationError):
        RoiInput(monthly_requests=1_000_000_001, avg_input_tokens=100, avg_output_tokens=100)
    with pytest.raises(ValidationError):
        RoiInput(monthly_requests=10, avg_input_tokens=0, avg_output_tokens=100)
    with pytest.raises(ValidationError):
        RoiInput(monthly_requests=10, avg_input_tokens=100, avg_output_tokens=0)
    with pytest.raises(ValidationError):
        RoiInput(monthly_requests=10, avg_input_tokens=100, avg_output_tokens=100, extra_x=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        RoiReport(
            currency="CNY",
            recommendation="marginal_roi",
            monthly_api_cost=Decimal("0.00"),
            monthly_self_hosted_cost=Decimal("0.00"),
            monthly_savings=Decimal("0.00"),
            one_time_train_cost=Decimal("0.00"),
            payback_days=None,
            annual_net_savings=Decimal("0.00"),
            reasons=[],
            suggested_baseline="keep api",
            unexpected=True,  # type: ignore[call-arg]
        )
