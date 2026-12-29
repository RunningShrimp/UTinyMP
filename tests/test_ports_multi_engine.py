"""多引擎端口注册表与能力选择契约测试（zero engine literals in core/ports.py）。"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

import ftflow
from ftflow.core import ports
from ftflow.core.errors import EXIT_CONFIG, FtwError

PORTS_PATH = Path(__file__).resolve().parents[1] / "src" / "ftflow" / "core" / "ports.py"
FORBIDDEN_ENGINE_LITERALS = ("llamafactory", "unsloth", "unsloth_trl", "mlx")


class _StubAdapter:
    def __init__(
        self,
        kind: str | None,
        *,
        dim_rejections: dict[tuple[str, str], str] | None = None,
        combo_reason: str | None = None,
    ) -> None:
        self.KIND = kind
        self._dim_rejections = dim_rejections or {}
        self._combo_reason = combo_reason
        self.seen_combos: list[dict[str, str]] = []

    def capability_problem(self, dimension: str, value: str) -> str | None:
        return self._dim_rejections.get((dimension, value))

    def combination_problem(self, dimensions: dict[str, str]) -> str | None:
        self.seen_combos.append(dict(dimensions))
        # 故意尝试篡改入参，确认 ports 传入的是副本。
        dimensions["task"] = "mutated"
        return self._combo_reason


@pytest.fixture(autouse=True)
def _isolate_ports() -> Iterator[None]:
    ports.reset_ports(clear_wirer=True)
    try:
        yield
    finally:
        ports.reset_ports(clear_wirer=True)
        ftflow._register_default_wirer()


def test_ports_has_zero_engine_name_literals() -> None:
    source = PORTS_PATH.read_text(encoding="utf-8")
    for literal in FORBIDDEN_ENGINE_LITERALS:
        assert f"'{literal}'" not in source
        assert f'"{literal}"' not in source
        assert literal not in source

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for literal in FORBIDDEN_ENGINE_LITERALS:
                assert literal not in node.value


def test_keyed_registration_default_and_validation() -> None:
    alpha = _StubAdapter("alpha")
    beta = _StubAdapter("beta")
    gamma = _StubAdapter(None)

    with pytest.raises(FtwError) as none_err:
        ports.register_engine_adapter(None)
    assert none_err.value.code == EXIT_CONFIG

    for bad_adapter, bad_name in ((gamma, None), (gamma, "   "), (object(), None)):
        with pytest.raises(FtwError) as empty_err:
            ports.register_engine_adapter(bad_adapter, name=bad_name)
        assert empty_err.value.code == EXIT_CONFIG

    # 单参向后兼容：首个注册项自动成为默认后端。
    ports.register_engine_adapter(alpha)
    assert ports.get_engine_adapter() is alpha
    assert ports.get_engine_adapter("   ") is alpha
    assert ports.get_engine_adapter("alpha") is alpha

    # 非 default 注册不覆盖既有默认项。
    ports.register_engine_adapter(beta)
    assert ports.get_engine_adapter() is alpha
    assert ports.get_engine_adapter("beta") is beta

    # 显式 name 与 default=True 覆盖默认后端。
    ports.register_engine_adapter(gamma, name="gamma", default=True)
    assert ports.get_engine_adapter() is gamma
    assert ports.get_engine_adapter("gamma") is gamma

    # 缺失键报 EXIT_CONFIG 并列出已注册键。
    with pytest.raises(FtwError) as missing_err:
        ports.get_engine_adapter("missing")
    assert missing_err.value.code == EXIT_CONFIG
    assert "alpha" in missing_err.value.hint
    assert "beta" in missing_err.value.hint
    assert "gamma" in missing_err.value.hint


def test_list_engine_adapters_triggers_wirer_and_returns_copy() -> None:
    alpha = _StubAdapter("alpha")
    calls = 0

    def wirer() -> None:
        nonlocal calls
        calls += 1
        ports.register_engine_adapter(alpha)

    ports.set_default_wirer(wirer)
    listed = ports.list_engine_adapters()
    assert calls == 1
    assert listed == {"alpha": alpha}

    # 改动返回副本不得污染全局注册表。
    listed["injected"] = _StubAdapter("injected")
    assert set(ports.list_engine_adapters()) == {"alpha"}
    assert calls == 1


def test_select_engine_adapter_order_fallback_and_unregistered_preferred() -> None:
    alpha = _StubAdapter(
        "alpha",
        dim_rejections={("task", "grpo"): "不支持 grpo", ("accelerator", "mps"): "不支持 mps"},
    )
    beta = _StubAdapter("beta", dim_rejections={("accelerator", "mps"): "仅支持 cuda"})
    gamma = _StubAdapter("gamma")
    ports.register_engine_adapter(alpha)
    ports.register_engine_adapter(gamma)
    ports.register_engine_adapter(beta)

    # 默认优先：alpha 满足条件时先选 alpha。
    chosen, reasons = ports.select_engine_adapter(
        task="sft", method="lora", accelerator="cuda", modality="text"
    )
    assert chosen == "alpha"
    assert reasons == [
        "已按能力声明选择引擎 alpha（task=sft, method=lora, accelerator=cuda, modality=text）"
    ]

    # preferred 命中优先于 default。
    chosen, reasons = ports.select_engine_adapter(
        task="sft", method="lora", accelerator="cuda", preferred="beta"
    )
    assert chosen == "beta"
    assert "beta" in reasons[0]

    # default（alpha）不支持 grpo -> 其余按字典序选 beta（先于 gamma）。
    chosen, _ = ports.select_engine_adapter(task="grpo", method="lora", accelerator="cuda")
    assert chosen == "beta"

    # preferred 未注册时继续回退到兼容引擎。
    chosen, _ = ports.select_engine_adapter(
        task="sft", method="qlora", accelerator="mps", preferred="delta"
    )
    assert chosen == "gamma"

    # 无可选能力声明方法的适配器视为兼容。
    ports.reset_ports(clear_wirer=True)

    class _LegacyAdapter:
        KIND = "legacy"

    ports.register_engine_adapter(_LegacyAdapter())
    chosen, _ = ports.select_engine_adapter(task="sft", method="lora", accelerator="cuda")
    assert chosen == "legacy"


def test_select_engine_adapter_all_rejected_and_empty_registry() -> None:
    with pytest.raises(FtwError) as empty_err:
        ports.select_engine_adapter(task="sft", method="lora", accelerator="cuda")
    assert empty_err.value.code == EXIT_CONFIG

    alpha = _StubAdapter("alpha", dim_rejections={("modality", "vision"): "不支持 vision"})
    beta = _StubAdapter("beta", combo_reason="量化与平台不兼容")
    ports.register_engine_adapter(alpha)
    ports.register_engine_adapter(beta)

    with pytest.raises(FtwError) as exc_info:
        ports.select_engine_adapter(
            task="grpo",
            method="qlora",
            accelerator="mps",
            modality="vision",
            preferred="unknown_engine",
        )
    assert exc_info.value.code == EXIT_CONFIG
    msg = exc_info.value.message
    assert "unknown_engine: 未注册该引擎适配器" in msg
    assert "alpha: 不支持 vision" in msg
    assert "beta: 量化与平台不兼容" in msg
    assert beta.seen_combos == [
        {"task": "grpo", "method": "qlora", "accelerator": "mps", "modality": "vision"}
    ]


def test_reset_ports_clears_state_and_optionally_wirer() -> None:
    calls = 0

    def wirer() -> None:
        nonlocal calls
        calls += 1
        ports.register_engine_adapter(_StubAdapter("alpha"))
        ports.register_container_runtime(object())

    ports.set_default_wirer(wirer)
    assert ports.get_engine_adapter().KIND == "alpha"
    assert ports.get_container_runtime() is not None
    assert calls == 1

    ports.reset_ports()
    assert ports.get_engine_adapter().KIND == "alpha"
    assert calls == 2

    ports.reset_ports(clear_wirer=True)
    with pytest.raises(FtwError) as err:
        ports.get_engine_adapter()
    assert err.value.code == EXIT_CONFIG
    with pytest.raises(FtwError) as c_err:
        ports.get_container_runtime()
    assert c_err.value.code == EXIT_CONFIG
    assert calls == 2
