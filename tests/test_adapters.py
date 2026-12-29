"""adapter 能力表契约：矩阵内容与 03-selector §3 R6「本版仅 sft」一致（AGENTS §3.3）。"""

from __future__ import annotations

import pytest

from ftflow.adapters import llamafactory


def test_task_dimension_sft_dpo_enabled_grpo_redirected() -> None:
    """M5（ADR-0035）：llamafactory 支持 sft/dpo，grpo 拒绝并提示转向 unsloth_trl。"""
    tasks = llamafactory.ADAPTER_CAPABILITIES["task"]
    assert set(tasks) == {"sft", "dpo", "grpo"}
    assert tasks["sft"].supported is True
    assert tasks["dpo"].supported is True
    assert llamafactory.capability_problem("task", "dpo") is None
    assert tasks["grpo"].supported is False
    grpo_reason = llamafactory.capability_problem("task", "grpo")
    assert grpo_reason is not None and "unsloth_trl" in grpo_reason


def test_method_dimension_and_package_requirement() -> None:
    """full/lora 直接支持；qlora 静态支持但依赖 bitsandbytes（动态探测在 method_problem）。"""
    methods = llamafactory.ADAPTER_CAPABILITIES["method"]
    assert set(methods) == {"full", "lora", "qlora"}
    assert llamafactory.capability_problem("method", "qlora") is None
    assert methods["qlora"].requires_packages == (llamafactory.QLORA_PACKAGE,)


def test_precision_quantization_accelerator_modality_dimensions() -> None:
    """bf16/fp16、none/nf4、cuda/mps/cpu、text/vision 都在表内且单维全支持。"""
    for dimension, values in (
        ("precision", {"bf16", "fp16"}),
        ("quantization", {"none", "nf4"}),
        ("accelerator", {"cuda", "mps", "cpu"}),
        ("modality", {"text", "vision"}),
    ):
        entries = llamafactory.ADAPTER_CAPABILITIES[dimension]
        assert set(entries) == values
        assert all(entry.supported for entry in entries.values())


def test_backend_dimension_mps_combinations() -> None:
    """qlora×mps 与 unsloth×mps 仍被跨维拒绝；其他后端标为不由 LF 承担。"""
    assert llamafactory.combination_problem(
        {"method": "qlora", "accelerator": "mps"}
    ) is not None
    assert llamafactory.combination_problem(
        {"backend": "unsloth", "accelerator": "mps"}
    ) is not None
    assert llamafactory.combination_problem(
        {"method": "lora", "accelerator": "mps"}
    ) is None
    assert llamafactory.combination_problem(
        {"method": "qlora", "accelerator": "cuda"}
    ) is None
    backend = llamafactory.ADAPTER_CAPABILITIES["backend"]
    assert backend["llamafactory"].supported is True
    for other in ("unsloth", "unsloth_trl", "mlx"):
        assert backend[other].supported is False
        assert llamafactory.capability_problem("backend", other) is not None


def test_metric_keys_include_dpo_and_grpo_fields() -> None:
    expected = {
        "rewards/chosen",
        "rewards/rejected",
        "rewards/margins",
        "reward",
        "kl",
        "clip_ratio",
    }
    assert expected.issubset(set(llamafactory.METRIC_KEYS))
    row = (
        "{'loss': 0.42, 'rewards/chosen': 1.2, 'rewards/rejected': -0.3, "
        "'rewards/margins': 1.5, 'reward': 0.9, 'kl': 0.04, 'clip_ratio': 0.1}\n"
    )
    parsed = llamafactory.parse_metrics_text(row)
    assert parsed["rewards/margins"] == 1.5
    assert parsed["kl"] == 0.04
    assert parsed["clip_ratio"] == 0.1


def test_unknown_values_are_not_ours() -> None:
    """表外取值不算「不支持」：返回 None，交给上层按契约报错。"""
    assert llamafactory.capability_problem("task", "orpo") is None
    assert llamafactory.combination_problem({"method": "dpo"}) is None


def test_method_problem_keeps_env_probe_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    """method_problem 行为不变：qlora 缺包报错、有包/其他方法返回 None。"""
    monkeypatch.setattr(llamafactory, "engine_python", lambda: "/opt/train/bin/python")
    monkeypatch.setattr(llamafactory, "_has_module", lambda interp, mod: False)
    problem = llamafactory.method_problem("qlora")
    assert problem is not None
    assert "bitsandbytes" in problem and "/opt/train/bin/python" in problem
    monkeypatch.setattr(llamafactory, "_has_module", lambda interp, mod: True)
    assert llamafactory.method_problem("qlora") is None
    monkeypatch.setattr(llamafactory, "engine_python", lambda: None)
    assert llamafactory.method_problem("qlora") is None
    assert llamafactory.method_problem("full") is None
    assert llamafactory.method_problem("unknown-method") is None
