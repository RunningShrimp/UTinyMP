"""M5 W4-4 单测：Agentic Tool-Calling/Thinking 体检、2026 目录与增强显存估算。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ftflow.core import models, selector, template_guard
from ftflow.core.hardware import HardwareProfile
from ftflow.core.selector import (
    MODEL_CATALOG,
    SelectorBrief,
    VramOptions,
    estimate_vram_gb,
    lookup_catalog_model,
    recommend,
)
from ftflow.core.workspace import init_workspace, new_project


def _cuda_card(vram_mib: int = 12282, cc: float = 8.9) -> HardwareProfile:
    return HardwareProfile(
        target="gpu-box",
        accelerator="cuda",
        gpu_name="Test GPU",
        gpu_count=1,
        vram_total_mib=vram_mib,
        compute_capability=cc,
        bf16_supported=True,
        memory_gb=64,
        arch="x86_64",
        collected_at="2026-12-29T00:00:00+00:00",
    )


def _msg_sample(*messages: dict[str, Any]) -> dict[str, Any]:
    return {"messages": list(messages)}


def test_thinking_leakage_unclosed_orphan_and_tool_call_args() -> None:
    """未闭合 <think>、孤立 </think> 与 tool_calls/inline <tool_call> 泄漏均触发 error。"""
    unclosed = [
        _msg_sample(
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "<think>推理"},
        )
    ]
    stats_u = template_guard.compute_thinking_stats(unclosed)
    assert stats_u.unclosed_think_count == 1
    assert stats_u.orphan_close_think_count == 0
    findings_u = template_guard.audit_tool_calling_and_thinking(unclosed)
    assert [f.code for f in findings_u] == ["THINKING_LEAKAGE"]
    assert findings_u[0].severity == "error"

    orphan = [_msg_sample({"role": "assistant", "content": "答案</think>多余"})]
    stats_o = template_guard.compute_thinking_stats(orphan)
    assert stats_o.orphan_close_think_count == 1
    orphan_findings = template_guard.audit_tool_calling_and_thinking(orphan)
    assert any(f.code == "THINKING_LEAKAGE" for f in orphan_findings)

    leaked_args = [
        _msg_sample(
            {
                "role": "assistant",
                "content": "<think>规划</think>调用工具",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": json.dumps({"q": "<think>泄漏</think>天气"}),
                        },
                    }
                ],
            }
        )
    ]
    stats_l = template_guard.compute_thinking_stats(leaked_args)
    assert stats_l.unclosed_think_count == 0
    assert stats_l.orphan_close_think_count == 0
    assert stats_l.leaked_think_after_close_count == 1
    findings_l = template_guard.audit_tool_calling_and_thinking(leaked_args)
    assert [f.code for f in findings_l] == ["THINKING_LEAKAGE"]
    assert findings_l[0].severity == "error"

    leaked_inline = [
        _msg_sample(
            {
                "role": "assistant",
                "content": '<think>ok</think><tool_call>{"q":"</think>x"}</tool_call>',
            }
        )
    ]
    stats_i = template_guard.compute_thinking_stats(leaked_inline)
    assert stats_i.leaked_think_after_close_count == 1


def test_think_ratio_imbalance_boundaries() -> None:
    """total_assistant_turns>=10 且 0<ratio<0.05 或 >0.95 触发 warning；均衡时不报。"""
    low_samples = [_msg_sample({"role": "assistant", "content": "<think>t</think>a"})] + [
        _msg_sample({"role": "assistant", "content": "直答"}) for _ in range(20)
    ]
    stats_low = template_guard.compute_thinking_stats(low_samples)
    assert stats_low.total_assistant_turns == 21
    assert stats_low.thinking_turns == 1
    assert stats_low.thinking_ratio < 0.05
    findings_low = template_guard.audit_tool_calling_and_thinking(low_samples)
    assert [f.code for f in findings_low] == ["THINK_RATIO_IMBALANCE"]
    assert findings_low[0].severity == "warning"

    high_samples = [
        _msg_sample({"role": "assistant", "content": "<think>t</think>a"}) for _ in range(20)
    ] + [_msg_sample({"role": "assistant", "content": "直答"})]
    findings_high = template_guard.audit_tool_calling_and_thinking(high_samples)
    assert [f.code for f in findings_high] == ["THINK_RATIO_IMBALANCE"]

    small_count = [
        _msg_sample({"role": "assistant", "content": "<think>t</think>a"}) for _ in range(5)
    ]
    assert template_guard.audit_tool_calling_and_thinking(small_count) == []

    balanced = [
        _msg_sample({"role": "assistant", "content": "<think>t</think>a"}) for _ in range(5)
    ] + [_msg_sample({"role": "assistant", "content": "直答"}) for _ in range(5)]
    assert template_guard.audit_tool_calling_and_thinking(balanced) == []


def test_tool_call_schema_invalid_and_consecutive_tool_roles_allowed() -> None:
    """缺 name、非法 JSON arguments 与孤立 role=tool 报 error；连续多条合法 tool 回包放行。"""
    missing_name = [
        _msg_sample(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "   ", "arguments": "{}"}}],
            }
        )
    ]
    bad_json = [
        _msg_sample(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "calc", "arguments": "{not-json"}}],
            }
        )
    ]
    orphan_tool = [
        _msg_sample(
            {"role": "user", "content": "你好"},
            {"role": "tool", "content": '{"temp": 20}'},
        )
    ]
    for sample_set in (missing_name, bad_json, orphan_tool):
        findings = template_guard.audit_tool_calling_and_thinking(
            sample_set, chat_template="{% if tools %}{% endif %}"
        )
        assert [f.code for f in findings] == ["TOOL_CALL_SCHEMA_INVALID"]
        assert findings[0].severity == "error"

    valid_multi = [
        _msg_sample(
            {"role": "user", "content": "查北京和上海天气"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "weather", "arguments": '{"city":"BJ"}'}},
                    {"function": {"name": "weather", "arguments": {"city": "SH"}}},
                ],
            },
            {"role": "tool", "content": '{"temp": 10}'},
            {"role": "tool", "content": '{"temp": 15}'},
            {"role": "assistant", "content": "北京 10 度，上海 15 度。"},
        ),
        _msg_sample(
            {"role": "user", "content": "查时间"},
            {"role": "assistant", "content": '<tool_call>{"name":"clock"}</tool_call>'},
            {"role": "tool", "content": "12:00"},
            {"role": "assistant", "content": "现在 12 点。"},
        ),
    ]
    stats_ok = template_guard.compute_thinking_stats(valid_multi)
    assert stats_ok.tool_call_turns == 2
    assert stats_ok.tool_role_turns == 3
    assert stats_ok.invalid_tool_call_count == 0
    assert stats_ok.orphan_tool_role_count == 0
    assert (
        template_guard.audit_tool_calling_and_thinking(
            valid_multi, chat_template="{% if message.tool_calls %}{% endif %}"
        )
        == []
    )


def test_tool_role_loss_masking_template_with_and_without_tool() -> None:
    """含 role=tool 时：模板无 tool/tool_calls 报警告并提醒 assistant-only loss；含 tool 则放行。"""
    samples = [
        _msg_sample(
            {"role": "user", "content": "call"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "ping", "arguments": "{}"}}],
            },
            {"role": "tool", "content": "pong"},
        )
    ]
    warn_plain = template_guard.audit_tool_calling_and_thinking(
        samples, chat_template="{{ messages }}"
    )
    assert [f.code for f in warn_plain] == ["TOOL_ROLE_LOSS_MASKING"]
    assert warn_plain[0].severity == "warning"
    assert "assistant-only loss" in warn_plain[0].hint

    warn_empty = template_guard.audit_tool_calling_and_thinking(samples, chat_template="")
    assert [f.code for f in warn_empty] == ["TOOL_ROLE_LOSS_MASKING"]

    for tmpl in (
        "{% if message['role'] == 'tool' %}...{% endif %}",
        "{% if message.tool_calls %}...{% endif %}",
    ):
        assert template_guard.audit_tool_calling_and_thinking(samples, chat_template=tmpl) == []


def test_clean_sft_zero_false_positives_and_project_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """纯文本 SFT 零误报；audit_project_template 接入 JSONL 检查并安全跳过损坏行。"""
    plain = [
        _msg_sample(
            {"role": "user", "content": "什么是 LoRA？"},
            {"role": "assistant", "content": "低秩适配微调方法。"},
        )
        for _ in range(15)
    ]
    clean_findings = template_guard.audit_tool_calling_and_thinking(
        plain, chat_template="{{ messages }}"
    )
    assert clean_findings == []

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "工具微调", None)
    snap = root / "cache" / "models" / "Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "master"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8"
    )
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: snap)

    train_jsonl = project / "datasets" / "validated" / "train.jsonl"
    train_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ok_line = json.dumps(
        _msg_sample({"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"})
    )
    train_jsonl.write_text("{corrupt-line\n" + ok_line + "\n", encoding="utf-8")
    clean_audit = template_guard.audit_project_template(project)
    assert clean_audit.ok is True
    assert clean_audit.findings == []

    train_jsonl.write_text(
        "{corrupt-line\n"
        + json.dumps(_msg_sample({"role": "assistant", "content": "<think>unclosed"}))
        + "\n",
        encoding="utf-8",
    )
    bad_audit = template_guard.audit_project_template(project)
    assert bad_audit.ok is False
    assert any(f.code == "THINKING_LEAKAGE" for f in bad_audit.findings)


def test_2026_catalog_entries_and_glm_not_in_liger() -> None:
    """核验 8 条 2026 M5 目录项字段、5 系列不变且 GLM 族不在 LIGER_FAMILIES。"""
    assert selector.CATALOG_SERIES == ("Qwen", "DeepSeek", "Llama", "Gemma", "GLM")
    assert {m.series for m in MODEL_CATALOG} == set(selector.CATALOG_SERIES)
    assert len(MODEL_CATALOG) == 28
    glm_families = {m.family for m in MODEL_CATALOG if m.series == "GLM"}
    assert glm_families.isdisjoint(selector.LIGER_FAMILIES)

    expected = [
        ("Qwen/Qwen3.5-0.8B", None, "Qwen", "Qwen3.5", 0.8, "tiny", "text", True, True),
        ("Qwen/Qwen3.5-4B", None, "Qwen", "Qwen3.5", 4.0, "small", "text", True, True),
        ("Qwen/Qwen3.5-9B", None, "Qwen", "Qwen3.5", 9.0, "medium", "text", True, True),
        (
            "Qwen/Qwen3-VL-4B-Instruct",
            None, "Qwen", "Qwen3-VL", 4.0, "small", "vision", True, False,
        ),
        (
            "Qwen/Qwen3-VL-8B-Instruct",
            None, "Qwen", "Qwen3-VL", 8.0, "medium", "vision", True, False,
        ),
        (
            "LLM-Research/gemma-4-E2B-it",
            "google/gemma-4-E2B-it", "Gemma", "Gemma-4", 2.3, "small", "vision", True, False,
        ),
        (
            "LLM-Research/gemma-4-E4B-it",
            "google/gemma-4-E4B-it", "Gemma", "Gemma-4", 4.5, "small", "vision", True, False,
        ),
        (
            "LLM-Research/FunctionGemma-270M-it",
            "google/functiongemma-270m-it", "Gemma", "Gemma-4", 0.27, "tiny", "text", True, False,
        ),
    ]
    for model_id, hf_id, series, family, params_b, tier, modality, tools, thinking in expected:
        entry = lookup_catalog_model(model_id)
        assert entry is not None, f"missing {model_id}"
        assert entry.hf_id == hf_id
        assert entry.series == series
        assert entry.family == family
        assert entry.params_b == params_b
        assert entry.tier == tier
        assert entry.modality == modality
        assert entry.supports_tools is tools
        assert entry.supports_thinking is thinking


def test_estimate_vram_gb_formulas_and_monotonicity() -> None:
    """增强显存估算与 SFT 基准精确对齐，并随 cutoff_len、DPO、GRPO、vision 单调递增。"""
    base_lora = selector.vram_est_gb(4.0, "lora")
    assert estimate_vram_gb(4.0, "lora") == pytest.approx(base_lora)
    ctx_2k = estimate_vram_gb(4.0, "lora", options=VramOptions(cutoff_len=2048))
    assert ctx_2k == pytest.approx(base_lora)

    ctx_8k = estimate_vram_gb(4.0, "lora", options=VramOptions(cutoff_len=8192))
    assert ctx_8k == pytest.approx(base_lora + ((8192 - 2048) / 2048.0) * (0.35 * 4.0))
    assert ctx_8k > base_lora

    dpo_lora = estimate_vram_gb(4.0, "lora", options=VramOptions(task="dpo"))
    dpo_full = estimate_vram_gb(4.0, "full", options=VramOptions(task="dpo"))
    assert dpo_lora == pytest.approx(base_lora + 4.0 * 0.52)
    assert dpo_full == pytest.approx(selector.vram_est_gb(4.0, "full") + 4.0 * 2.0)

    grpo_8 = estimate_vram_gb(4.0, "lora", options=VramOptions(task="grpo", num_generations=8))
    grpo_1 = estimate_vram_gb(4.0, "lora", options=VramOptions(task="grpo", num_generations=1))
    assert grpo_8 == pytest.approx(base_lora + 4.0 * 0.15 * 8 + 1.5)
    assert grpo_1 == pytest.approx(base_lora + 4.0 * 0.15 * 2 + 1.5)
    assert grpo_8 > grpo_1

    vision = estimate_vram_gb(4.0, "lora", options=VramOptions(modality="vision"))
    assert vision == pytest.approx(base_lora + 1.8)


def test_recommend_dpo_grpo_and_vision_catalog_selection() -> None:
    """recommend 支持 dpo、grpo（附 R6）与 modality='vision' 自动筛选视觉候选池。"""
    card_12g = _cuda_card(12282)
    dpo_rec = recommend(SelectorBrief(task="dpo", sample_count=1000), card_12g)
    assert len(dpo_rec.choices) == 1
    assert dpo_rec.choices[0].model == "Qwen/Qwen2.5-3B-Instruct"
    assert dpo_rec.choices[0].vram_est_gb == pytest.approx(9.56)
    assert "3×0.52" in dpo_rec.choices[0].formula

    grpo_rec = recommend(
        SelectorBrief(task="grpo", sample_count=1000, num_generations=8), card_12g
    )
    assert len(grpo_rec.choices) == 1
    assert grpo_rec.choices[0].model == "Qwen/Qwen3-1.7B"
    assert grpo_rec.choices[0].vram_est_gb == pytest.approx(8.94)
    r6 = [n for n in grpo_rec.warnings if n.rule_id == "R6"]
    assert len(r6) == 1
    assert "DAPO" in r6[0].message and "GRPO" in r6[0].message and "FP16" in r6[0].message

    vision_12g = recommend(SelectorBrief(task="sft", modality="vision"), card_12g)
    assert len(vision_12g.choices) == 1
    picked_12g = lookup_catalog_model(vision_12g.choices[0].model)
    assert picked_12g is not None and picked_12g.modality == "vision"
    assert vision_12g.choices[0].model == "LLM-Research/gemma-4-E2B-it"
    assert vision_12g.choices[0].vram_est_gb == pytest.approx(8.4)
    assert "+1.8=" in vision_12g.choices[0].formula

    vision_24g = recommend(SelectorBrief(task="sft", modality="vision"), _cuda_card(24576))
    assert vision_24g.choices[0].model == "Qwen/Qwen3-VL-8B-Instruct"
    assert vision_24g.choices[0].vram_est_gb == pytest.approx(19.8)

    long_ctx = recommend(SelectorBrief(task="sft", cutoff_len=8192), _cuda_card(24576))
    assert long_ctx.choices[0].hyperparams.cutoff_len == 8192
    assert "0.35" in long_ctx.choices[0].formula
