"""选型器：简报 + 硬件画像 → 基座/方法/精度/开关/超参推荐（03-selector §3，规则 R0–R6）。

纯函数、无 IO：同输入必同输出，每条结论都能按下面的口径独立复算。
规则出处：docs/design/agent-workflow/03-selector.md §3；数值依据
docs/guide/finetune-research.md（§2.7 显存估算、§2.8 适用建议、§5.3 超参与精度）、
docs/guide/efficient-training-research.md（§2.3 开关清单、§3.2 LoRA 配方、§3.3 QLoRA 边界、
§4.4 小模型、§5.4 GRPO 显存）。

## 可复算口径（全部阈值与算式）

显存预算（R1）：cuda → vram_total_mib/1024×0.9；mps → memory_gb×0.6（统一内存折算）；
cpu → 无法估算，不出卡片。

显存估算（finetune-research §2.7，GB）：full = params_b×16；lora = params_b×2+2；
qlora = params_b×0.52+3。可行判据：估算 ≤ 预算。

R0 基座：候选缺省取 DEFAULT_CANDIDATES（Qwen2.5/Qwen3 0.5B~14B，id 口径同 Spec
model.id）。主选 =「bf16 LoRA 可行」的最大候选；没有再回退「QLoRA 可行」的最大候选
（此时主推必为 QLoRA，出 R1 拒绝警告）；都没有 → 不出卡片。goal 含「冒烟」→ 候选先按
params_b≤1 过滤；MPS 上候选先按 params_b≤1 过滤（R2④）。主选 >4B 出 efficient §4.4
舒适区警告。同参数量并列取传入顺序第一个。

R2 方法（对主选候选）：①full 可行 且 sample_count≥50000 且非 code_heavy → full；
②否则 bf16 LoRA 可行 → lora；③否则 → qlora（R0 已保证此时 QLoRA 可行）；
④MPS：拒绝 qlora（bitsandbytes 无 MPS 后端）、拒绝非默认 backend（backend 与
spec.TrainingStep 默认值不同即拒，引擎名不进 core，由能力表在组合根终判）；
⑤code_heavy 且方法非 full → 「LoRA 劣于全参；放不下全参建议换目标机」警告。

R3 精度：cuda 且 CC≥8.0 → bf16；CC<8.0 → fp16 +「fp16+loss scaler」警告；
CC 未知 → bf16 +「未确认」警告；mps → bf16。

R4 开关：liger = cuda 且 family ∈ LIGER_FAMILIES（Qwen2.5/Qwen3），开启时附
0.9.5 兼容风险警告（社区 issue #5542）；flash_attn = cuda 且 CC≥8.0；
packing = task=sft 且 p95_tokens≤cutoff/2；offload_optimizer = method=full
（对应配方 optim=adamw_8bit；P1 的 GaLore/offload 不默认开，只在备选建议）。MPS 全关。

R5 超参：rank=16、alpha=32、target_modules=all_linear（仅 lora/qlora）；
lr：qlora 2e-4 / lora 1e-4 / full 1e-5；scheduler=cosine、warmup_ratio=0.03；
epochs：sample_count<1000（含未知）→3、≤10000→2、>10000→1；
cutoff_len = clamp(p95×1.2, 512, 2048) 上取 128 倍数，p95 缺失回退 1024；
bs=1、grad_accum=16（等效 16）；method=qlora 且 预算−估算 ≥4GB → bs=2。

R6：task ∉ spec.SUPPORTED_TASKS → unsupported 行，不出卡片；task=grpo 附显存参考
（0.5B~4B 12G 可行：LoRA/QLoRA + num_generations=8 起步；7B 全参 40~80 GB 拒）。

数字格式：估算两位小数去尾零（6.64/16/5.4），预算一位小数去尾零（10.8）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from ftflow.core.hardware import HardwareProfile
from ftflow.core.spec import SUPPORTED_TASKS, Strict, TrainingStep

# 引擎名不进 core（fitness check）：默认 backend 从 Spec 字段定义里取，不写字面量。
DEFAULT_BACKEND: str = str(TrainingStep.model_fields["backend"].default)

# --- 显存公式与预算（finetune-research §2.7；03-selector §3） -------------------
VRAM_FULL_PER_B = 16.0
VRAM_LORA_PER_B = 2.0
VRAM_LORA_BASE_GB = 2.0
VRAM_QLORA_PER_B = 0.52
VRAM_QLORA_BASE_GB = 3.0
BUDGET_RATIO = 0.9
MPS_MEMORY_RATIO = 0.6

# --- 规则阈值（03-selector §3 R0–R6） ------------------------------------------
CC_BF16_MIN = 8.0
FULL_MIN_SAMPLES = 50_000
SMOKE_MAX_BASE_B = 1.0
MPS_MAX_BASE_B = 1.0
COMFORT_MAX_BASE_B = 4.0
CUTOFF_MIN = 512
CUTOFF_MAX = 2048
CUTOFF_ROUND_TO = 128
CUTOFF_FALLBACK = 1024
SMALL_SAMPLES = 1_000
MEDIUM_SAMPLES = 10_000
QLORA_BS_HEADROOM_GB = 4.0

LR_BY_METHOD: dict[str, float] = {"full": 1.0e-5, "lora": 1.0e-4, "qlora": 2.0e-4}
LORA_RANK = 16
LORA_ALPHA = 32
GRAD_ACCUM = 16
BS_DEFAULT = 1
BS_QLORA_HEADROOM = 2
WARMUP_RATIO = 0.03
SCHEDULER = "cosine"

# Liger 支持列表常量（efficient-training §2.3：Qwen2.5/Qwen3 系已覆盖）。
LIGER_FAMILIES: tuple[str, ...] = ("Qwen2.5", "Qwen3")
LIGER_RISK = "Liger × 引擎 0.9.5 兼容风险（社区 issue #5542），正式训练前先跑 10 步冒烟"

BASIS_VRAM = "finetune-research §2.7"
BASIS_METHOD = "finetune-research §2.8；efficient-training §3.2/§3.3"
BASIS_PRECISION = "finetune-research §5.3"
BASIS_EFFICIENCY = "efficient-training §2.3"
BASIS_HYPER = "finetune-research §5.3；efficient-training §3.2"
BASIS_BASE = "efficient-training §4.4"
BASIS_SUPPORT = "PRD §5.3 #1；efficient-training §5.4"

GRPO_REFERENCE = (
    "GRPO 显存参考（efficient-training §5.4）：0.5B~4B 在 12G 卡可行"
    "（LoRA/QLoRA + num_generations=8 起步）；7B 全参 40~80 GB 拒"
)


class ModelCandidate(Strict):
    """基座候选：id 口径与 Spec model.id 一致（如 Qwen/Qwen2.5-7B-Instruct）。"""

    id: str
    params_b: float
    family: str


# 候选白名单常量表（03-selector §3：Qwen2.5/Qwen3 0.5B~14B）。
DEFAULT_CANDIDATES: tuple[ModelCandidate, ...] = (
    ModelCandidate(id="Qwen/Qwen2.5-0.5B-Instruct", params_b=0.5, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen2.5-1.5B-Instruct", params_b=1.5, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen2.5-3B-Instruct", params_b=3.0, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen2.5-7B-Instruct", params_b=7.0, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen2.5-14B-Instruct", params_b=14.0, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen3-0.6B", params_b=0.6, family="Qwen3"),
    ModelCandidate(id="Qwen/Qwen3-1.7B", params_b=1.7, family="Qwen3"),
    ModelCandidate(id="Qwen/Qwen3-4B", params_b=4.0, family="Qwen3"),
    ModelCandidate(id="Qwen/Qwen3-8B", params_b=8.0, family="Qwen3"),
    ModelCandidate(id="Qwen/Qwen3-14B", params_b=14.0, family="Qwen3"),
)


class SelectorBrief(Strict):
    """选型输入（03-selector §3 的 TaskBrief；为避免与 spec.TaskBrief 撞名改名）。

    backend 是可选附加项：用户点名 backend 时选择器才做 MPS 拒判（REQ-SEL-003）。
    """

    task: str = "sft"
    sample_count: int | None = None
    p95_tokens: int | None = None
    goal: str | None = None
    code_heavy: bool = False
    backend: str | None = None


class EfficiencySwitches(Strict):
    """R4 产出的效率开关，形状与 spec.EfficiencySpec 对齐。"""

    liger: bool = False
    flash_attn: bool = False
    packing: bool = False
    offload_optimizer: bool = False


class Hyperparams(Strict):
    """R5 产出的超参与开关。rank/alpha 仅 lora/qlora 有值（full 为 None）。"""

    rank: int | None = None
    alpha: int | None = None
    lr: float = 1.0e-4
    epochs: int = 3
    cutoff_len: int = CUTOFF_FALLBACK
    bs: int = BS_DEFAULT
    grad_accum: int = GRAD_ACCUM
    scheduler: str = SCHEDULER
    warmup_ratio: float = WARMUP_RATIO
    efficiency: EfficiencySwitches = Field(default_factory=EfficiencySwitches)


class Choice(Strict):
    """一张主推荐卡：每条字段都能按模块 docstring 的口径独立复算。"""

    model: str
    method: Literal["full", "lora", "qlora"]
    precision: Literal["bf16", "fp16"]
    vram_est_gb: float
    formula: str
    rule_id: str = "R2"
    basis: str = (
        f"{BASIS_VRAM}；{BASIS_METHOD}；{BASIS_PRECISION}；{BASIS_EFFICIENCY}；{BASIS_HYPER}"
    )
    reasons: list[str] = Field(default_factory=list)
    hyperparams: Hyperparams = Field(default_factory=Hyperparams)


class Note(Strict):
    """警告 / 备选 / 不支持行：统一带 rule_id、依据章节与（可选）显存算式。"""

    rule_id: str
    basis: str
    message: str
    model: str | None = None
    method: str | None = None
    vram_est_gb: float | None = None
    formula: str | None = None


class Recommendation(Strict):
    """recommend 的输出：主推卡 + 警告 + 备选 + 不支持行。"""

    choices: list[Choice] = Field(default_factory=list)
    warnings: list[Note] = Field(default_factory=list)
    alternatives: list[Note] = Field(default_factory=list)
    unsupported: list[Note] = Field(default_factory=list)


def _est_gb(params_b: float, method: str) -> float:
    """显存估算（GB）：full=params×16、lora=params×2+2、qlora=params×0.52+3。"""
    if method == "full":
        return params_b * VRAM_FULL_PER_B
    if method == "lora":
        return params_b * VRAM_LORA_PER_B + VRAM_LORA_BASE_GB
    return params_b * VRAM_QLORA_PER_B + VRAM_QLORA_BASE_GB


def _formula(params_b: float, method: str) -> str:
    """算式字符串，如「7×2+2=16GB」「7×0.52+3=6.64GB」「0.5×16=8GB」。"""
    est = _fmt2(_est_gb(params_b, method))
    if method == "full":
        return f"{params_b:g}×{VRAM_FULL_PER_B:g}={est}GB"
    per_b = VRAM_LORA_PER_B if method == "lora" else VRAM_QLORA_PER_B
    base = VRAM_LORA_BASE_GB if method == "lora" else VRAM_QLORA_BASE_GB
    return f"{params_b:g}×{per_b:g}+{base:g}={est}GB"


def _fmt2(value: float) -> str:
    """两位小数去尾零：6.64 / 16 / 5.4。"""
    return f"{value:.2f}".rstrip("0").rstrip(".") or "0"


def _fmt1(value: float) -> str:
    """一位小数去尾零：10.8 / 14.4。"""
    return f"{value:.1f}".rstrip("0").rstrip(".") or "0"


def _budget_gb(profile: HardwareProfile) -> float | None:
    """显存预算（GB）：cuda=vram×0.9；mps=memory×0.6；cpu/缺容量 → None。"""
    if profile.accelerator == "cuda" and profile.vram_total_mib:
        return profile.vram_total_mib / 1024 * BUDGET_RATIO
    if profile.accelerator == "mps" and profile.memory_gb:
        return profile.memory_gb * MPS_MEMORY_RATIO
    return None


def _budget_label(profile: HardwareProfile, budget: float) -> str:
    """预算的呈现口径，写明来源算式（如「12G×0.9=10.8GB」）。"""
    if profile.accelerator == "cuda" and profile.vram_total_mib:
        return f"{round(profile.vram_total_mib / 1024)}G×{BUDGET_RATIO}={_fmt1(budget)}GB"
    if profile.accelerator == "mps" and profile.memory_gb:
        return f"{profile.memory_gb}G×{MPS_MEMORY_RATIO}={_fmt1(budget)}GB"
    return f"{_fmt1(budget)}GB"


def _cutoff_len(p95_tokens: int | None) -> int:
    """clamp(p95×1.2, 512, 2048) 上取 128 倍数；p95 缺失回退 1024（R5）。"""
    if not p95_tokens or p95_tokens <= 0:
        return CUTOFF_FALLBACK
    clamped = min(float(CUTOFF_MAX), max(float(CUTOFF_MIN), p95_tokens * 1.2))
    return int((clamped + CUTOFF_ROUND_TO - 1) // CUTOFF_ROUND_TO * CUTOFF_ROUND_TO)


def _epochs(sample_count: int | None) -> int:
    """<1k（含未知）→3、1k~10k →2、>10k →1（R5）。"""
    if sample_count is None or sample_count < SMALL_SAMPLES:
        return 3
    if sample_count <= MEDIUM_SAMPLES:
        return 2
    return 1


def _pool_for(brief: SelectorBrief, profile: HardwareProfile,
              pool: Sequence[ModelCandidate]) -> list[ModelCandidate]:
    """R0 候选过滤：冒烟 ≤1B；MPS 上仅 ≤1B（R2④）。"""
    kept = list(pool)
    if brief.goal is not None and "冒烟" in brief.goal:
        kept = [c for c in kept if c.params_b <= SMOKE_MAX_BASE_B]
    if profile.accelerator == "mps":
        kept = [c for c in kept if c.params_b <= MPS_MAX_BASE_B]
    return kept


def _pick_candidate(brief: SelectorBrief, profile: HardwareProfile, pool: list[ModelCandidate],
                    budget: float, warnings: list[Note]) -> ModelCandidate | None:
    """R0：bf16 LoRA 可行的最大候选；没有回退 QLoRA 可行的最大者（cuda）。"""
    kept = _pool_for(brief, profile, pool)
    if not kept:
        return None
    lora_ok = [c for c in kept if _est_gb(c.params_b, "lora") <= budget]
    if lora_ok:
        return max(lora_ok, key=lambda c: c.params_b)
    if profile.accelerator == "mps":
        warnings.append(
            Note(
                rule_id="R2",
                basis=BASIS_METHOD,
                message="MPS 上仅 ≤1B bf16 LoRA 可选，传入候选都放不下或超出 1B",
            )
        )
        return None
    qlora_ok = [c for c in kept if _est_gb(c.params_b, "qlora") <= budget]
    if qlora_ok:
        return max(qlora_ok, key=lambda c: c.params_b)
    overflow = "、".join(c.id for c in kept)
    warnings.append(
        Note(
            rule_id="R1",
            basis=BASIS_VRAM,
            message=(f"候选都放不下（预算 {_fmt1(budget)}GB）：{overflow}；"
                     "换更大显存目标机或减小基座"),
        )
    )
    return None


def _method_of(brief: SelectorBrief, profile: HardwareProfile, pick: ModelCandidate,
               budget: float) -> Literal["full", "lora", "qlora"]:
    """R2：①full 可行且样本≥50k 且非 code_heavy；②lora 可行；③qlora 兜底（R0 已保证）。"""
    if (
        _est_gb(pick.params_b, "full") <= budget
        and brief.sample_count is not None
        and brief.sample_count >= FULL_MIN_SAMPLES
        and not brief.code_heavy
    ):
        return "full"
    if _est_gb(pick.params_b, "lora") <= budget:
        return "lora"
    return "qlora"


def _precision_of(profile: HardwareProfile,
                  warnings: list[Note]) -> Literal["bf16", "fp16"]:
    """R3：CC≥8.0 → bf16；CC<8.0 → fp16+loss scaler；CC 未知 → bf16+未确认；mps → bf16。"""
    if profile.accelerator != "cuda":
        return "bf16"
    cc = profile.compute_capability
    if cc is None:
        warnings.append(
            Note(rule_id="R3", basis=BASIS_PRECISION,
                 message="compute capability 未确认，按 bf16 处理；上机前先确认"
                         "（finetune-research §5.3）")
        )
        return "bf16"
    if cc >= CC_BF16_MIN:
        return "bf16"
    warnings.append(
        Note(rule_id="R3", basis=BASIS_PRECISION,
             message=f"CC {cc:g} < {CC_BF16_MIN:g} 无硬件 bf16：用 fp16 + loss scaler"
                     "（finetune-research §5.3）")
    )
    return "fp16"


def _switches_of(brief: SelectorBrief, profile: HardwareProfile, method: str,
                 family: str, cutoff: int) -> EfficiencySwitches:
    """R4：liger 按 family；fa2 按 CC；packing 按 p95/cutoff；offload 仅 full；MPS 全关。"""
    if profile.accelerator != "cuda":
        return EfficiencySwitches()
    cc_ok = profile.compute_capability is not None and profile.compute_capability >= CC_BF16_MIN
    return EfficiencySwitches(
        liger=family in LIGER_FAMILIES,
        flash_attn=cc_ok,
        packing=(
            brief.task == "sft"
            and brief.p95_tokens is not None
            and brief.p95_tokens <= cutoff // 2
        ),
        offload_optimizer=method == "full",
    )


def _qlora_fallback_note(pick: ModelCandidate, budget: float,
                         profile: HardwareProfile) -> Note:
    """R1：主推落到 QLoRA 时，把 bf16 LoRA 被拒的算式写出来（REQ-SEL-001）。"""
    lora_est = _est_gb(pick.params_b, "lora")
    return Note(
        rule_id="R1",
        basis=BASIS_VRAM,
        model=pick.id,
        method="lora",
        vram_est_gb=round(lora_est, 2),
        formula=_formula(pick.params_b, "lora"),
        message=(
            f"bf16 LoRA 放不下：{pick.params_b:g}×2+2={_fmt2(lora_est)}GB > "
            f"{_fmt1(budget)}GB（{_budget_label(profile, budget)}）；"
            "主推降级 QLoRA、降基座或换更大显存目标机"
        ),
    )


def _method_warnings(brief: SelectorBrief, profile: HardwareProfile, pick: ModelCandidate,
                     budget: float, method: str) -> list[Note]:
    """R1/R2 的过程性警告：QLoRA 兜底的算式 + code_heavy 风险（R2⑤）。"""
    notes: list[Note] = []
    if method == "qlora":
        notes.append(_qlora_fallback_note(pick, budget, profile))
    if brief.code_heavy and method != "full":
        notes.append(
            Note(
                rule_id="R2",
                basis=BASIS_METHOD,
                message="code_heavy：LoRA 劣于全参（efficient-training §3.3，arXiv 2410.21228）；"
                        "全参放不下建议换目标机而非降级量化",
            )
        )
    return notes


def _hyperparams_of(brief: SelectorBrief, method: str, cutoff: int,
                    efficiency: EfficiencySwitches, bs_headroom: bool) -> Hyperparams:
    """R5：rank/lr/epochs/cutoff/bs 的唯一实现（reasons 里按同式镜像，改要两处同步）。"""
    bs = BS_QLORA_HEADROOM if method == "qlora" and bs_headroom else BS_DEFAULT
    return Hyperparams(
        rank=LORA_RANK if method != "full" else None,
        alpha=LORA_ALPHA if method != "full" else None,
        lr=LR_BY_METHOD[method],
        epochs=_epochs(brief.sample_count),
        cutoff_len=cutoff,
        bs=bs,
        grad_accum=GRAD_ACCUM,
        efficiency=efficiency,
    )


def _method_reason(brief: SelectorBrief, profile: HardwareProfile, pick: ModelCandidate,
                   budget: float, method: str) -> str:
    """R2 的判语：写清每一步为什么，便于对照算式复核。"""
    label = _budget_label(profile, budget)
    full_est = _fmt2(_est_gb(pick.params_b, "full"))
    if method == "full":
        return (f"全参可行（{full_est}GB ≤ {label}）且样本 {brief.sample_count} ≥ "
                f"{FULL_MIN_SAMPLES} 且非 code_heavy → full（R2①）")
    lora_est = _fmt2(_est_gb(pick.params_b, "lora"))
    if method == "lora":
        return f"全参不可行（{full_est}GB > {label}）；bf16 LoRA 可行（{lora_est}GB）→ lora（R2②）"
    return (f"全参不可行（{full_est}GB > {label}）；bf16 LoRA 不可行（{lora_est}GB）"
            f"→ QLoRA（R2③）")


def _reasons_of(brief: SelectorBrief, profile: HardwareProfile, pick: ModelCandidate,
                budget: float, method: str) -> list[str]:
    """R0–R5 判语各一行；bs/cutoff/开关按 _hyperparams_of 同式镜像（纯函数，值必一致）。"""
    cutoff = _cutoff_len(brief.p95_tokens)
    eff = _switches_of(brief, profile, method, pick.family, cutoff)
    lr = LR_BY_METHOD[method]
    rank = LORA_RANK if method != "full" else None
    alpha = LORA_ALPHA if method != "full" else None
    headroom = method == "qlora" and budget - _est_gb(pick.params_b, method) >= QLORA_BS_HEADROOM_GB
    bs = BS_QLORA_HEADROOM if headroom else BS_DEFAULT
    flags = (f"liger={'✓' if eff.liger else '✗'} fa2={'✓' if eff.flash_attn else '✗'} "
             f"packing={'✓' if eff.packing else '✗'} "
             f"optim8bit={'✓' if eff.offload_optimizer else '✗'}")
    return [
        f"R0 基座：候选中可行方法下的最大者 {pick.id}（{pick.params_b:g}B）",
        f"R1 显存：{_formula(pick.params_b, method)} ≤ 预算 {_budget_label(profile, budget)}",
        f"R2 方法：{_method_reason(brief, profile, pick, budget, method)}",
        f"R4 开关：{flags}（efficient-training §2.3）",
        (f"R5 超参：rank={rank}/alpha={alpha}/lr={lr:g}/epochs={_epochs(brief.sample_count)}/"
         f"cutoff={cutoff}/bs={bs}×ga={GRAD_ACCUM}"
         f"（scheduler={SCHEDULER}、warmup={WARMUP_RATIO:g}）"),
    ]


def _choice_for(brief: SelectorBrief, profile: HardwareProfile, pick: ModelCandidate,
                budget: float, warnings: list[Note]) -> Choice:
    """对主选候选跑 R2–R5，产出主推卡；过程性警告就地追加。"""
    method = _method_of(brief, profile, pick, budget)
    est = _est_gb(pick.params_b, method)
    warnings.extend(_method_warnings(brief, profile, pick, budget, method))
    precision = _precision_of(profile, warnings)
    cutoff = _cutoff_len(brief.p95_tokens)
    efficiency = _switches_of(brief, profile, method, pick.family, cutoff)
    if efficiency.liger:
        warnings.append(Note(rule_id="R4", basis=BASIS_EFFICIENCY, message=LIGER_RISK))
    headroom = method == "qlora" and budget - est >= QLORA_BS_HEADROOM_GB
    return Choice(
        model=pick.id,
        method=method,
        precision=precision,
        vram_est_gb=round(est, 2),
        formula=_formula(pick.params_b, method),
        reasons=_reasons_of(brief, profile, pick, budget, method),
        hyperparams=_hyperparams_of(brief, method, cutoff, efficiency, headroom),
    )


def _qlora_alternatives(pick: ModelCandidate, kept: list[ModelCandidate], budget: float,
                        ) -> list[Note]:
    """主推 QLoRA 时的备选：更小基座的 bf16 LoRA + 换目标机（03-selector §5 卡片）。"""
    notes: list[Note] = []
    better = [c for c in kept if c.id != pick.id and _est_gb(c.params_b, "lora") <= budget]
    if better:
        alt = max(better, key=lambda c: c.params_b)
        est = _est_gb(alt.params_b, "lora")
        notes.append(
            Note(
                rule_id="R0",
                basis=BASIS_BASE,
                model=alt.id,
                method="lora",
                vram_est_gb=round(est, 2),
                formula=_formula(alt.params_b, "lora"),
                message=(f"备选：{alt.id} bf16 LoRA（{_fmt2(est)}GB / {_fmt1(budget)}GB）"
                         "质量更稳（efficient-training §4.4：Qwen3-4B 为微调最优基座）"),
            )
        )
    lora_est = _est_gb(pick.params_b, "lora")
    notes.append(
        Note(
            rule_id="R1",
            basis=BASIS_VRAM,
            model=pick.id,
            method="lora",
            vram_est_gb=round(lora_est, 2),
            formula=_formula(pick.params_b, "lora"),
            message=(f"备选：换 ≥{math.ceil(lora_est / BUDGET_RATIO)}G 显存目标机 → "
                     f"{pick.id} bf16 LoRA（{_fmt2(lora_est)}GB）可行"),
        )
    )
    return notes


def _alternatives(pick: ModelCandidate, kept: list[ModelCandidate], budget: float,
                  choice: Choice) -> list[Note]:
    """备选卡：主推 QLoRA → 见 _qlora_alternatives；主推 LoRA → QLoRA 备选（R2/§3.2）。"""
    if choice.method == "qlora":
        return _qlora_alternatives(pick, kept, budget)
    notes: list[Note] = []
    if choice.method == "lora" and _est_gb(pick.params_b, "qlora") <= budget:
        est = _est_gb(pick.params_b, "qlora")
        notes.append(
            Note(
                rule_id="R2",
                basis=BASIS_METHOD,
                model=pick.id,
                method="qlora",
                vram_est_gb=round(est, 2),
                formula=_formula(pick.params_b, "qlora"),
                message=(f"备选：QLoRA（{_fmt2(est)}GB）质量 gap 小；bf16 LoRA 反而快约 30%"
                         "（efficient-training §3.2：QLoRA 时间 +30%）"),
            )
        )
    return notes


def _unsupported_note(task: str) -> Note:
    """R6：本版不支持的任务行；grpo 附显存参考（efficient §5.4）。"""
    message = (f"task={task} 本版不支持"
               f"（SUPPORTED_TASKS={'/'.join(SUPPORTED_TASKS)}，走 ADR 里程碑）")
    if task == "grpo":
        message += f"；{GRPO_REFERENCE}"
    return Note(rule_id="R6", basis=BASIS_SUPPORT, message=message)


def _mps_notes(profile: HardwareProfile) -> list[Note]:
    """MPS 的常驻警告：qlora 拒判依据 + 显存折算口径（R2④/R1）。"""
    notes = [
        Note(rule_id="R2", basis=BASIS_METHOD,
             message="qlora 在 MPS 上不可用（bitsandbytes 无 MPS 后端）；仅 bf16 LoRA 且基座 ≤1B")
    ]
    if profile.memory_gb:
        notes.append(
            Note(rule_id="R1", basis=BASIS_VRAM,
                 message=(f"MPS 统一内存：显存上限按 {profile.memory_gb}G×{MPS_MEMORY_RATIO}"
                          f"={_fmt1(profile.memory_gb * MPS_MEMORY_RATIO)}GB 折算"))
        )
    return notes


def _backend_note(brief: SelectorBrief, profile: HardwareProfile) -> list[Note]:
    """用户点名 backend 且是 MPS 时：非默认 backend 拒（引擎名不进 core，模板泛化）。"""
    if profile.accelerator != "mps" or brief.backend is None or brief.backend == DEFAULT_BACKEND:
        return []
    return [
        Note(rule_id="R2", basis=BASIS_METHOD,
             message=(f"backend={brief.backend} 在 MPS 上不可用（无 MPS 后端）；"
                      "仅默认 backend（Spec backend 默认值）可用"))
    ]


def recommend(brief: SelectorBrief, profile: HardwareProfile,
              candidates: Sequence[ModelCandidate] | None = None) -> Recommendation:
    """选型入口：brief + 画像 (+候选白名单) → Recommendation。纯函数，无 IO。"""
    if brief.task not in SUPPORTED_TASKS:
        return Recommendation(unsupported=[_unsupported_note(brief.task)])
    warnings: list[Note] = []
    if profile.accelerator == "mps":
        warnings += _mps_notes(profile)
    warnings += _backend_note(brief, profile)
    budget = _budget_gb(profile)
    if budget is None:
        warnings.append(
            Note(rule_id="R1", basis=BASIS_VRAM,
                 message="显存预算不可估（无 NVIDIA 容量或 MPS 缺系统内存），不出推荐")
        )
        return Recommendation(warnings=warnings)
    pool = list(DEFAULT_CANDIDATES if candidates is None else candidates)
    pick = _pick_candidate(brief, profile, pool, budget, warnings)
    if pick is None:
        return Recommendation(warnings=warnings)
    if pick.params_b > COMFORT_MAX_BASE_B:
        warnings.append(
            Note(rule_id="R0", basis=BASIS_BASE, model=pick.id,
                 message=(f"{pick.id}（{pick.params_b:g}B）超出单卡舒适区 "
                          f"{COMFORT_MAX_BASE_B:g}B；Qwen3-4B 为微调最优基座"
                          "（efficient-training §4.4）"))
        )
    choice = _choice_for(brief, profile, pick, budget, warnings)
    kept = _pool_for(brief, profile, pool)
    return Recommendation(
        choices=[choice], warnings=warnings,
        alternatives=_alternatives(pick, kept, budget, choice),
    )
