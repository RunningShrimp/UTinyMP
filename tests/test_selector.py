"""选型器 R0–R6：REQ-SEL-001~005 的 GWT 与纯函数可复算断言（03-selector §3/§7）。

REQ-SEL-006（YAML 直填 warning）属接线层，本文件不测。
"""

from __future__ import annotations

import pytest

from ftflow.core import selector
from ftflow.core.hardware import HardwareProfile
from ftflow.core.selector import (
    DEFAULT_CANDIDATES,
    ModelCandidate,
    Recommendation,
    SelectorBrief,
    recommend,
)

QWEN25_7B = ModelCandidate(id="Qwen/Qwen2.5-7B-Instruct", params_b=7.0, family="Qwen2.5")
QWEN25_05B = ModelCandidate(id="Qwen/Qwen2.5-0.5B-Instruct", params_b=0.5, family="Qwen2.5")
QWEN3_17B = ModelCandidate(id="Qwen/Qwen3-1.7B", params_b=1.7, family="Qwen3")


def cuda_12g(cc: float | None = 8.9) -> HardwareProfile:
    """12G Ada 目标机（REQ-SEL-001/002 的 Given）。"""
    return HardwareProfile(
        target="gpu-box",
        accelerator="cuda",
        gpu_name="NVIDIA GeForce RTX 4070 Ti",
        gpu_count=1,
        vram_total_mib=12282,
        compute_capability=cc,
        bf16_supported=True,
        driver_version="615.71.09",
        cuda_version="13.0",
        memory_gb=32,
        disk_free_gb=200,
        arch="x86_64",
        collected_at="2026-11-13T00:00:00+00:00",
    )


def mps_24g() -> HardwareProfile:
    """MPS 本机（REQ-SEL-003 的 Given）：24G 统一内存 → 预算 14.4G。"""
    return HardwareProfile(
        target="local",
        accelerator="mps",
        memory_gb=24,
        bf16_supported=True,
        arch="arm64",
        collected_at="2026-11-13T00:00:00+00:00",
    )


def brief(**overrides: object) -> SelectorBrief:
    payload: dict[str, object] = {
        "task": "sft",
        "sample_count": 5000,
        "p95_tokens": 256,  # cutoff=512，packing 判据 256 ≤ 512/2 成立
    }
    payload.update(overrides)
    return SelectorBrief(**payload)  # type: ignore[arg-type]


def messages(rec: Recommendation) -> list[str]:
    return [note.message for note in rec.warnings + rec.alternatives + rec.unsupported]


def test_req_sel_001_12g_7b_prefers_qlora() -> None:
    """12G(CC 8.9)+7B+5k → 主推 QLoRA，bf16 LoRA 被拒且理由含「16GB > 10.8GB」。"""
    rec = recommend(brief(), cuda_12g(), candidates=[QWEN25_7B])
    assert len(rec.choices) == 1
    choice = rec.choices[0]
    assert choice.model == "Qwen/Qwen2.5-7B-Instruct"
    assert choice.method == "qlora"
    assert choice.precision == "bf16"
    assert choice.vram_est_gb == 6.64
    assert choice.formula == "7×0.52+3=6.64GB"
    hyper = choice.hyperparams
    assert (hyper.rank, hyper.alpha) == (16, 32)
    assert hyper.lr == 2.0e-4
    assert hyper.efficiency.liger is True
    assert hyper.efficiency.flash_attn is True
    assert hyper.efficiency.packing is True
    assert hyper.efficiency.offload_optimizer is False
    # QLoRA 剩余显存 10.8-6.64=4.15 ≥ 4 → bs=2（R5）
    assert hyper.bs == 2 and hyper.grad_accum == 16
    rejection = " / ".join(messages(rec))
    assert "16GB > 10.8GB" in rejection
    assert "12G×0.9=10.8GB" in rejection


def test_req_sel_002_12g_17b_prefers_bf16_lora() -> None:
    """同机 + 1.7B 候选 → 主推 bf16 LoRA（≈5.4GB），QLoRA 备选注明质量 gap 与时间差。"""
    rec = recommend(brief(), cuda_12g(), candidates=[QWEN3_17B])
    choice = rec.choices[0]
    assert choice.model == "Qwen/Qwen3-1.7B"
    assert choice.method == "lora"
    assert choice.vram_est_gb == 5.4
    assert choice.formula == "1.7×2+2=5.4GB"
    assert choice.hyperparams.lr == 1.0e-4
    assert choice.hyperparams.bs == 1  # 只有 QLoRA 才升 bs=2
    qlora_alts = [note for note in rec.alternatives if note.method == "qlora"]
    assert len(qlora_alts) == 1
    assert "质量 gap 小" in qlora_alts[0].message
    assert "30%" in qlora_alts[0].message
    assert qlora_alts[0].formula == "1.7×0.52+3=3.88GB"


def test_req_sel_003_mps_rejects_qlora_and_non_default_backend() -> None:
    """MPS → 拒 qlora（bitsandbytes 无 MPS 后端），改推 ≤1B bf16 LoRA；点名 backend 也拒。"""
    rec = recommend(brief(), mps_24g(), candidates=[QWEN25_05B, QWEN25_7B])
    assert len(rec.choices) == 1
    choice = rec.choices[0]
    assert choice.model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert choice.method == "lora"
    assert choice.precision == "bf16"
    assert choice.hyperparams.efficiency.liger is False  # MPS 全关
    assert choice.hyperparams.efficiency.flash_attn is False
    assert not [c for c in rec.choices if c.method == "qlora"]
    assert any("无 MPS 后端" in m for m in messages(rec))
    named = recommend(brief(backend="unsloth"), mps_24g(), candidates=[QWEN25_05B])
    assert any("backend=unsloth" in m and "无 MPS 后端" in m for m in messages(named))


def test_req_sel_004_old_card_gets_fp16() -> None:
    """CC=7.5 老卡 → precision=fp16，警告引用 finetune §5.3 与 loss scaler。"""
    rec = recommend(brief(), cuda_12g(cc=7.5), candidates=[QWEN25_05B])
    choice = rec.choices[0]
    assert choice.precision == "fp16"
    assert choice.hyperparams.efficiency.flash_attn is False  # CC<8.0 不开 fa2
    assert any("loss scaler" in m and "finetune-research §5.3" in m for m in messages(rec))


def test_req_sel_005_grpo_supported_with_enhanced_vram_and_dapo_note() -> None:
    """ADR-0035：task=grpo 产出增强显存推荐并附 R6（DAPO 默认 / 参考 / FP16 防失配）。"""
    rec = recommend(brief(task="grpo"), cuda_12g())
    assert rec.unsupported == []
    assert len(rec.choices) == 1
    choice = rec.choices[0]
    base_est = selector.vram_est_gb(selector.params_b_of(choice.model), choice.method)
    assert choice.vram_est_gb > base_est
    assert "×" in choice.formula and choice.formula.endswith("GB")
    r6_notes = [note for note in rec.warnings if note.rule_id == "R6"]
    assert len(r6_notes) == 1
    message = r6_notes[0].message
    assert "DAPO" in message
    assert "0.5B~4B" in message
    assert "num_generations=8" in message
    assert "FP16" in message


def test_dpo_supported_and_unknown_task_orpo_unsupported() -> None:
    """ADR-0035：dpo 产出含 ref 显存增量的推荐卡；未知任务 orpo 返回 unsupported 且无 GRPO 提示。"""
    dpo_rec = recommend(brief(task="dpo"), cuda_12g())
    assert dpo_rec.unsupported == []
    assert len(dpo_rec.choices) == 1
    dpo_choice = dpo_rec.choices[0]
    base_est = selector.vram_est_gb(selector.params_b_of(dpo_choice.model), dpo_choice.method)
    assert dpo_choice.vram_est_gb > base_est
    assert not [note for note in dpo_rec.warnings if note.rule_id == "R6"]

    orpo_rec = recommend(brief(task="orpo"), cuda_12g())
    assert orpo_rec.choices == []
    assert len(orpo_rec.unsupported) == 1
    assert "本版不支持" in orpo_rec.unsupported[0].message
    assert "GRPO" not in orpo_rec.unsupported[0].message


def test_every_output_carries_rule_id_and_formula() -> None:
    """每张卡带 rule_id 与显存算式；reasons 覆盖 R0–R5；警告/备选带 rule_id。"""
    rec = recommend(brief(), cuda_12g(), candidates=[QWEN25_7B])
    choice = rec.choices[0]
    assert choice.rule_id == "R2"
    assert "×" in choice.formula and choice.formula.endswith("GB")
    joined = "\n".join(choice.reasons)
    for rule in ("R0", "R1", "R2", "R4", "R5"):
        assert f"{rule} " in joined
    assert all(note.rule_id.startswith("R") for note in rec.warnings + rec.alternatives)


def test_default_candidates_pick_largest_lora_feasible() -> None:
    """缺省候选（0.5B~14B）在 12G 上主选 bf16 LoRA 可行的最大者 = Qwen3-4B（R0/efficient §4.4）。"""
    rec = recommend(brief(), cuda_12g())
    assert rec.choices[0].model == "Qwen/Qwen3-4B"
    assert rec.choices[0].method == "lora"


def test_full_when_50k_samples_and_fits() -> None:
    """R2①：全参可行 + 样本≥50k + 非 code_heavy → full（lr 1e-5、adamw_8bit）。"""
    card = HardwareProfile(
        target="big", accelerator="cuda", vram_total_mib=24576,
        compute_capability=8.9, bf16_supported=True, memory_gb=64,
        collected_at="2026-11-13T00:00:00+00:00",
    )
    rec = recommend(brief(sample_count=60_000, p95_tokens=None), card,
                    candidates=[QWEN25_05B])
    choice = rec.choices[0]
    assert choice.method == "full"
    assert choice.hyperparams.lr == 1.0e-5
    assert choice.hyperparams.rank is None
    assert choice.hyperparams.efficiency.offload_optimizer is True


def test_code_heavy_flags_lora_risk() -> None:
    """R2⑤：code_heavy 且方法非 full → 「换目标机」风险警告。"""
    rec = recommend(brief(code_heavy=True), cuda_12g(), candidates=[QWEN25_05B])
    assert rec.choices[0].method == "lora"  # 样本 5k < 50k，full 不参与
    assert any("换目标机" in m for m in messages(rec))


def test_smoke_goal_limits_to_1b() -> None:
    """goal 含「冒烟」→ 候选按 ≤1B 过滤（R0）。"""
    rec = recommend(brief(goal="冒烟验证链路"), cuda_12g(),
                    candidates=[QWEN25_7B, QWEN25_05B])
    assert rec.choices[0].model == "Qwen/Qwen2.5-0.5B-Instruct"


def test_cpu_and_missing_vram_produce_no_choice() -> None:
    """cpu / 显存容量缺失 → 预算不可估，不出卡片但给警告（R1）。"""
    cpu = HardwareProfile(target="c", accelerator="cpu",
                          collected_at="2026-11-13T00:00:00+00:00")
    assert recommend(brief(), cpu).choices == []
    blind = HardwareProfile(target="b", accelerator="cuda",
                            collected_at="2026-11-13T00:00:00+00:00")
    rec = recommend(brief(), blind)
    assert rec.choices == []
    assert any("显存预算不可估" in m for m in messages(rec))


@pytest.mark.parametrize(
    ("p95", "expected"),
    [
        (None, 1024),  # 缺 p95 回退
        (100, 512),  # 120 → clamp 下限 512
        (256, 512),  # 307.2 → clamp 512（已是 128 倍数）
        (900, 1152),  # 1080 上取 128 倍数
        (2000, 2048),  # 2400 → clamp 上限 2048
    ],
)
def test_cutoff_len_clamp_and_round(p95: int | None, expected: int) -> None:
    assert selector._cutoff_len(p95) == expected


def test_packing_requires_short_samples() -> None:
    """packing 只在 sft 且 p95 ≤ cutoff/2 时开（R4）。"""
    short = recommend(brief(p95_tokens=256), cuda_12g(), candidates=[QWEN25_05B])
    assert short.choices[0].hyperparams.efficiency.packing is True
    long = recommend(brief(p95_tokens=1000), cuda_12g(), candidates=[QWEN25_05B])
    assert long.choices[0].hyperparams.cutoff_len == 1280  # 1200 → 1280
    assert long.choices[0].hyperparams.efficiency.packing is False


def test_epochs_by_sample_count() -> None:
    """<1k（含未知）→3、1k~10k→2、>10k→1（R5）。"""
    card = cuda_12g()
    cands = [QWEN25_05B]
    assert recommend(brief(sample_count=None), card, candidates=cands).choices[0] \
        .hyperparams.epochs == 3
    assert recommend(brief(sample_count=999), card, candidates=cands).choices[0] \
        .hyperparams.epochs == 3
    assert recommend(brief(sample_count=1000), card, candidates=cands).choices[0] \
        .hyperparams.epochs == 2
    assert recommend(brief(sample_count=10_000), card, candidates=cands).choices[0] \
        .hyperparams.epochs == 2
    assert recommend(brief(sample_count=10_001), card, candidates=cands).choices[0] \
        .hyperparams.epochs == 1


def test_recommend_is_pure_and_deterministic() -> None:
    """同输入必同输出（可复算口径）。"""
    first = recommend(brief(), cuda_12g(), candidates=DEFAULT_CANDIDATES)
    second = recommend(brief(), cuda_12g(), candidates=DEFAULT_CANDIDATES)
    assert first == second


def test_mps_budget_lifts_1b_cap_forbids_qlora_and_full() -> None:
    """24GB MPS 放开 ≤1B 限制推荐 >1B LoRA 且主推与备选均无 qlora；64GB+60k 样本仍拒 full。"""
    rec = recommend(brief(), mps_24g(), candidates=DEFAULT_CANDIDATES)
    assert len(rec.choices) == 1
    choice = rec.choices[0]
    assert choice.method == "lora"
    assert choice.model == "Qwen/Qwen3-4B"
    assert not [note for note in rec.alternatives if note.method == "qlora"]
    assert any("无 MPS 后端" in m for m in messages(rec))

    # 仅给 1.7B 候选时旧版 _alternatives 会误推 qlora 备选（MPS 预算 14.4GB >= 3.88GB）
    alt_rec = recommend(brief(), mps_24g(), candidates=[QWEN3_17B])
    assert alt_rec.choices[0].method == "lora"
    assert not [note for note in alt_rec.alternatives if note.method == "qlora"]

    # 64GB MPS + 60k 样本仍禁 full，保持 lora
    mps_64g = HardwareProfile(
        target="local", accelerator="mps", memory_gb=64,
        bf16_supported=True, arch="arm64", collected_at="2026-11-13T00:00:00+00:00",
    )
    big_rec = recommend(brief(sample_count=60_000), mps_64g, candidates=[QWEN25_05B])
    assert big_rec.choices[0].method == "lora"
    assert not [note for note in big_rec.alternatives if note.method == "qlora"]
    r2_lines = [line for line in big_rec.choices[0].reasons if line.startswith("R2 ")]
    assert r2_lines and "MPS 禁全参" in r2_lines[0]
    assert "全参不可行" not in r2_lines[0]

    # 8GB MPS（预算 4.8GB）放不下 7B bf16 LoRA，绝不回退 QLoRA
    mps_8g = HardwareProfile(
        target="local", accelerator="mps", memory_gb=8,
        bf16_supported=True, arch="arm64", collected_at="2026-11-13T00:00:00+00:00",
    )
    tight = recommend(brief(), mps_8g, candidates=[QWEN25_7B])
    assert tight.choices == []


def test_catalog_five_series_glm_not_liger_and_presets_keep_model() -> None:
    """五系列目录齐全，GLM 严禁进 LIGER_FAMILIES，三档预设绝不替换 model.id。"""
    series_set = {item.series for item in selector.MODEL_CATALOG}
    assert series_set == {"Qwen", "DeepSeek", "Llama", "Gemma", "GLM"}
    glm_families = {item.family for item in selector.MODEL_CATALOG if item.series == "GLM"}
    assert glm_families.isdisjoint(selector.LIGER_FAMILIES)

    rec = recommend(brief(), cuda_12g(), candidates=DEFAULT_CANDIDATES)
    choice = rec.choices[0]
    eta_cuda = selector.estimate_duration_minutes(4.0, "lora", 500, 3, "cuda")
    eta_mps = selector.estimate_duration_minutes(4.0, "lora", 500, 3, "mps")
    eta_zero = selector.estimate_duration_minutes(4.0, "lora", 0, 3, "cuda")
    assert eta_zero == 0.0
    assert 0.0 < eta_cuda < eta_mps
    with pytest.raises(ValueError):
        selector.estimate_duration_minutes(float("nan"), "lora", 500, 3, "cuda")
    with pytest.raises(ValueError):
        selector.estimate_duration_minutes(float("inf"), "lora", 500, 3, "cuda")

    explanation = selector.plain_explanation(choice, cuda_12g(), 500)
    assert choice.model in explanation
    assert "GB" in explanation

    presets = selector.preset_configs(choice, cuda_12g(), 500)
    assert [p["id"] for p in presets] == ["speed", "balanced", "quality"]
    assert all(p["model"] == choice.model for p in presets)
    assert all(p["patch"]["cutoff_len"] % 64 == 0 for p in presets)

    mps_rec = recommend(brief(), mps_24g(), candidates=DEFAULT_CANDIDATES)
    mps_presets = selector.preset_configs(mps_rec.choices[0], mps_24g(), 500)
    assert all(p["method"] == "lora" for p in mps_presets)
    assert all(p["patch"]["efficiency"]["packing"] is False for p in mps_presets)

