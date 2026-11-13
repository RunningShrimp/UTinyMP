"""Spec 扩展 task.brief：字段级校验、旧 YAML 兼容与 schema 快照（ADR-0015 / G-CHAT-002/003）。

schema 快照由本文件首次建立（tests/golden/project_schema.json）：
后续 Spec 变更须与快照对照，diff 可读，变更走 ADR。
"""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

import pytest

from ftflow.core.spec import Project, validate_mapping

GOLDEN_SCHEMA = Path(__file__).parent / "golden" / "project_schema.json"


def minimal(**overrides: Any) -> dict[str, Any]:
    """不带 task 段的最小合法 Spec，与 test_spec.minimal 同构。"""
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


def brief(**overrides: Any) -> dict[str, Any]:
    """一份合法完整的简报（09-contracts §3 brief payload 形状）。"""
    payload: dict[str, Any] = {
        "background": "工单分类目前靠规则，准确率不够",
        "goal": "exact-match ≥ 0.6",
        "non_goals": ["多轮对话", "英文语料"],
        "acceptance": [
            {"criterion": "exact-match ≥ 0.6", "how_to_verify": "eval.py 跑 valid split"}
        ],
    }
    payload.update(overrides)
    return payload


def with_brief(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = minimal()
    raw["task"] = {"brief": brief() if payload is None else payload}
    return raw


def test_g_chat_003_brief_validate_zero_errors() -> None:
    """含合法完整 /task/brief 的映射必须零错误（G-CHAT-003 前置）。"""
    assert validate_mapping(with_brief()) == []


def test_g_chat_003_brief_only_goal_zero_errors() -> None:
    """background/non_goals/acceptance 全缺省合法：只有 goal 也过。"""
    assert validate_mapping(with_brief({"goal": "exact-match ≥ 0.6"})) == []


@pytest.mark.parametrize("goal", [None, "", "   "])
def test_g_chat_002_brief_missing_goal_single_error(goal: str | None) -> None:
    """缺 goal / 空串 / 纯空白 → 恰好一条错误，loc 指到 /task/brief/goal。"""
    payload = brief()
    if goal is None:
        del payload["goal"]
    else:
        payload["goal"] = goal
    errors = validate_mapping(with_brief(payload))
    assert len(errors) == 1
    assert errors[0].loc == "/task/brief/goal"
    assert "目标必填" in errors[0].message


def test_g_chat_003_brief_acceptance_missing_key_points_at_item() -> None:
    """acceptance 条目缺字段（Pydantic 形状校验）→ loc 指到对应数组项字段。"""
    payload = brief(acceptance=[{"criterion": "exact-match ≥ 0.6"}])
    errors = validate_mapping(with_brief(payload))
    assert [e.loc for e in errors] == ["/task/brief/acceptance/0/how_to_verify"]


def test_g_chat_002_brief_acceptance_empty_field_points_at_item() -> None:
    """acceptance 字段为空白串（语义校验）→ loc 指到对应数组项字段。"""
    payload = brief(
        acceptance=[
            {"criterion": "exact-match ≥ 0.6", "how_to_verify": "eval.py"},
            {"criterion": "  ", "how_to_verify": ""},
        ]
    )
    errors = validate_mapping(with_brief(payload))
    assert [e.loc for e in errors] == [
        "/task/brief/acceptance/1/criterion",
        "/task/brief/acceptance/1/how_to_verify",
    ]


def test_g_chat_003_empty_task_section_zero_errors() -> None:
    """整个 task 段缺省合法：task: {} 与无 task 段等价。"""
    raw = minimal()
    raw["task"] = {}
    assert validate_mapping(raw) == []


def test_g_chat_003_null_brief_treated_as_absent() -> None:
    """brief 显式为 null 视同缺省：不触发 goal 必填（planner 不会写这种形状）。"""
    raw = minimal()
    raw["task"] = {"brief": None}
    assert validate_mapping(raw) == []


def test_g_chat_003_legacy_yaml_without_task_loads_clean() -> None:
    """迁移测试：旧 YAML（无 task 段）加载成功，错误数不因本变更增加。"""
    raw = minimal()
    assert validate_mapping(raw) == []
    # 字段齐全的旧样例（带 distill/runtime 段）同样零错误。
    legacy = minimal(
        distill={"enabled": False},
        runtime={"mode": "host", "gpu": "none"},
        evaluation={"enabled": True},
        serve={"enabled": False},
    )
    assert validate_mapping(legacy) == []


def test_adr_0015_brief_extra_field_rejected() -> None:
    """Project 是 extra=forbid：brief 里的未知字段报字段级错误，不静默吞掉。"""
    errors = validate_mapping(with_brief(brief(owner="someone")))
    assert [e.loc for e in errors] == ["/task/brief/owner"]
    assert "extra" in errors[0].message.lower()


def test_adr_0015_project_schema_matches_golden() -> None:
    """Project.model_json_schema() 与 golden 对照；不匹配时输出可读 diff。

    golden 由 ADR-0015（T-M1-06）首次生成；后续 Spec 变更走 ADR 并同步快照。
    """
    actual = Project.model_json_schema()
    golden = json.loads(GOLDEN_SCHEMA.read_text(encoding="utf-8"))
    if actual == golden:
        return
    diff = "\n".join(
        difflib.unified_diff(
            json.dumps(golden, ensure_ascii=False, indent=2, sort_keys=True).splitlines(),
            json.dumps(actual, ensure_ascii=False, indent=2, sort_keys=True).splitlines(),
            fromfile=str(GOLDEN_SCHEMA),
            tofile="Project.model_json_schema()",
        )
    )
    pytest.fail(f"Project schema 与 golden 不一致（变更走 ADR）:\n{diff}")


# ---------------------------------------------------------------------------
# 增补（2026-11-13）：11a Spec 扩展（precision / lora / efficiency / target）
# ---------------------------------------------------------------------------


def with_training(training: dict[str, Any]) -> dict[str, Any]:
    """换掉 training 段的最小合法 Spec。"""
    return minimal(training=training)


def test_adr_0015_ext_new_fields_default_and_accepted() -> None:
    """五组新字段全缺省合法；显式值也合法；旧 YAML（不带新字段）零影响。"""
    assert validate_mapping(minimal()) == []
    raw = with_training({
        "steps": [{
            "task": "sft",
            "method": "qlora",
            "backend": "llamafactory",
            "precision": "bf16",
            "lora": {"rank": 16, "alpha": 32, "target_modules": "all_linear"},
        }],
        "efficiency": {"liger": True, "flash_attn": True, "packing": True},
        "target": "gpu-box",
    })
    assert validate_mapping(raw) == []
    project = Project.model_validate(raw)
    step = project.training.steps[0]
    assert step.precision == "bf16"
    assert (step.lora.rank, step.lora.alpha, step.lora.target_modules) == (16, 32, "all_linear")
    assert project.training.efficiency.liger is True
    assert project.training.efficiency.offload_optimizer is None
    assert project.training.target == "gpu-box"


def test_adr_0015_ext_defaults_when_absent() -> None:
    """不带新字段的旧 Spec：lora 默认 rank16/alpha32，efficiency 全 None，target None。"""
    project = Project.model_validate(minimal())
    step = project.training.steps[0]
    assert step.precision is None
    assert (step.lora.rank, step.lora.alpha) == (16, 32)
    assert project.training.efficiency.model_dump() == {
        "liger": None,
        "flash_attn": None,
        "packing": None,
        "offload_optimizer": None,
    }
    assert project.training.target is None


def test_adr_0015_ext_unknown_lora_field_rejected() -> None:
    """Strict：lora 未知字段按 JSON Pointer 报错，不静默吞掉。"""
    raw = with_training({"steps": [{"lora": {"rank": 16, "dropout": 0.1}}]})
    errors = validate_mapping(raw)
    assert [e.loc for e in errors] == ["/training/steps/0/lora/dropout"]


def test_adr_0015_ext_unknown_efficiency_field_rejected() -> None:
    raw = with_training({"steps": [{}], "efficiency": {"galore": True}})
    assert [e.loc for e in validate_mapping(raw)] == ["/training/efficiency/galore"]


def test_adr_0015_ext_invalid_precision_and_lora_rejected() -> None:
    """precision 只收 bf16/fp16；rank/alpha 有 ge=1 下限。"""
    bad_precision = with_training({"steps": [{"precision": "fp8"}]})
    assert any(e.loc == "/training/steps/0/precision" for e in validate_mapping(bad_precision))
    bad_rank = with_training({"steps": [{"lora": {"rank": 0}}]})
    assert any(e.loc == "/training/steps/0/lora/rank" for e in validate_mapping(bad_rank))
