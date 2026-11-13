"""adapter 能力表契约：矩阵内容与 03-selector §3 R6「本版仅 sft」一致（AGENTS §3.3）。"""

from __future__ import annotations

import pytest

from ftflow.adapters import llamafactory


def test_task_dimension_only_sft() -> None:
    """R6：本版仅 sft；dpo/grpo 拒且原因指向 ADR 里程碑。"""
    tasks = llamafactory.ADAPTER_CAPABILITIES["task"]
    assert set(tasks) == {"sft", "dpo", "grpo"}
    assert tasks["sft"].supported is True
    for task in ("dpo", "grpo"):
        assert tasks[task].supported is False
        assert "仅支持 sft" in llamafactory.capability_problem("task", task)


def test_method_dimension_and_package_requirement() -> None:
    """full/lora 直接支持；qlora 静态支持但依赖 bitsandbytes（动态探测在 method_problem）。"""
    methods = llamafactory.ADAPTER_CAPABILITIES["method"]
    assert set(methods) == {"full", "lora", "qlora"}
    assert llamafactory.capability_problem("method", "qlora") is None
    assert methods["qlora"].requires_packages == (llamafactory.QLORA_PACKAGE,)


def test_precision_quantization_accelerator_dimensions() -> None:
    """bf16/fp16、none/nf4、cuda/mps/cpu 都在表内且单维全支持。"""
    for dimension, values in (
        ("precision", {"bf16", "fp16"}),
        ("quantization", {"none", "nf4"}),
        ("accelerator", {"cuda", "mps", "cpu"}),
    ):
        entries = llamafactory.ADAPTER_CAPABILITIES[dimension]
        assert set(entries) == values
        assert all(entry.supported for entry in entries.values())


def test_backend_dimension_mps_combinations() -> None:
    """qlora×mps 与 unsloth×mps 是仅有的两条跨维拒绝（03-selector §3 R2④）。"""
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
    assert backend["unsloth"].supported is False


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
