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
params_b≤1 过滤；MPS 按统一内存×0.6 预算筛选 bf16 LoRA（R2④）。主选 >4B 出 efficient §4.4
舒适区警告。同参数量并列取传入顺序第一个。

R2 方法（对主选候选）：①full 可行 且 sample_count≥50000 且非 code_heavy（非 MPS）→ full；
②否则 bf16 LoRA 可行 → lora；③否则 → qlora（R0 已保证此时 QLoRA 可行，非 MPS）；
④MPS：拒绝 full 与 qlora（bitsandbytes 无 MPS 后端）、拒绝非默认 backend（backend 与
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

R6：task ∉ spec.SUPPORTED_TASKS → unsupported 行，不出卡片；task=dpo/grpo 按增强显存
算式输出推荐卡（task=grpo 附 DAPO 默认、GRPO 显存参考与 FP16 防失配提示）。

数字格式：估算两位小数去尾零（6.64/16/5.4），预算一位小数去尾零（10.8）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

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
VRAM_CONTEXT_REF_LEN = 2048
VRAM_CONTEXT_PER_2K_PER_B = 0.35
VRAM_DPO_REF_FULL_PER_B = 2.0
VRAM_DPO_REF_ADAPTER_PER_B = 0.52
VRAM_GRPO_GEN_PER_B = 0.15
VRAM_GRPO_BASE_GB = 1.5
VRAM_GRPO_MIN_GENERATIONS = 2
DEFAULT_GRPO_GENERATIONS = 8
VRAM_VISION_TOWER_GB = 1.8
BUDGET_RATIO = 0.9
MPS_MEMORY_RATIO = 0.6

# --- 规则阈值（03-selector §3 R0–R6） ------------------------------------------
CC_BF16_MIN = 8.0
FULL_MIN_SAMPLES = 50_000
SMOKE_MAX_BASE_B = 1.0
MPS_MAX_BASE_B: float | None = None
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

# 耗时估算经验常量（按样本/秒基准折算，仅作相对量级参考）。
ESTIMATE_DEFAULT_SAMPLES = 200
ESTIMATE_FALLBACK_PARAMS_B = 4.0
ESTIMATE_SPS_BY_ACCEL: dict[str, float] = {"cuda": 8.0, "mps": 2.0, "cpu": 0.3}
ESTIMATE_METHOD_FACTOR: dict[str, float] = {"full": 0.5, "lora": 1.0, "qlora": 0.77}
ESTIMATE_PARAMS_EXPONENT = 0.75
ESTIMATE_MIN_MINUTES = 0.1
ESTIMATE_MIN_SPS = 0.05
PRESET_CUTOFF_ROUND = 64

# Liger 支持列表常量（efficient-training §2.3：Qwen2.5/Qwen3 系已覆盖；严禁加入 GLM）。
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

CatalogSeries = Literal["Qwen", "DeepSeek", "Llama", "Gemma", "GLM"]
CatalogTier = Literal["tiny", "small", "medium", "large"]
CATALOG_SERIES: tuple[CatalogSeries, ...] = ("Qwen", "DeepSeek", "Llama", "Gemma", "GLM")


class ModelCandidate(Strict):
    """基座候选：id 口径与 Spec model.id 一致（如 Qwen/Qwen2.5-7B-Instruct）。"""

    id: str
    params_b: float
    family: str


class CatalogModel(Strict):
    """五系列可选模型目录条目：series 供 UI 筛选，family 供 Liger 等内核判断。"""

    id: str
    hf_id: str | None = None
    series: CatalogSeries
    family: str
    params_b: float
    tier: CatalogTier
    download_gb: float
    chinese_score: int
    summary: str
    modality: Literal["text", "vision"] = "text"
    supports_tools: bool = True
    supports_thinking: bool = False


# 候选白名单常量表（03-selector §3：Qwen2.5/Qwen3 0.5B~14B，默认自动选型基线不动）。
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

MODEL_CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        id="Qwen/Qwen2.5-0.5B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=0.5, tier="tiny", download_gb=1.0, chinese_score=72,
        summary="轻量冒烟与快速验证首选",
    ),
    CatalogModel(
        id="Qwen/Qwen2.5-1.5B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=1.5, tier="tiny", download_gb=3.1, chinese_score=78,
        summary="低显存入门微调，中文基础稳健",
    ),
    CatalogModel(
        id="Qwen/Qwen2.5-3B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=3.0, tier="small", download_gb=6.2, chinese_score=83,
        summary="小卡友好，客服与分类任务性价比高",
    ),
    CatalogModel(
        id="Qwen/Qwen2.5-7B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=7.0, tier="medium", download_gb=14.5, chinese_score=88,
        summary="经典中文对话基座，生态完善",
    ),
    CatalogModel(
        id="Qwen/Qwen2.5-14B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=14.0, tier="large", download_gb=28.0, chinese_score=92,
        summary="中大型中文基座，复杂指令遵循强",
    ),
    CatalogModel(
        id="Qwen/Qwen3-0.6B", series="Qwen", family="Qwen3",
        params_b=0.6, tier="tiny", download_gb=1.2, chinese_score=76,
        summary="新一代超轻量基座，端侧与冒烟推荐",
    ),
    CatalogModel(
        id="Qwen/Qwen3-1.7B", series="Qwen", family="Qwen3",
        params_b=1.7, tier="tiny", download_gb=3.5, chinese_score=82,
        summary="轻量高能效，笔记本 MPS 可流畅运行",
    ),
    CatalogModel(
        id="Qwen/Qwen3-4B", series="Qwen", family="Qwen3",
        params_b=4.0, tier="small", download_gb=8.0, chinese_score=89,
        summary="12G 单卡与 24G MPS 默认推荐甜点基座",
    ),
    CatalogModel(
        id="Qwen/Qwen3-8B", series="Qwen", family="Qwen3",
        params_b=8.0, tier="medium", download_gb=16.0, chinese_score=93,
        summary="主流 8B 强基座，综合中文表现出色",
    ),
    CatalogModel(
        id="Qwen/Qwen3-14B", series="Qwen", family="Qwen3",
        params_b=14.0, tier="large", download_gb=28.0, chinese_score=95,
        summary="高阶 14B 旗舰，适合大显存精调",
    ),
    CatalogModel(
        id="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", series="DeepSeek",
        family="DeepSeek-R1-Distill", params_b=1.5, tier="tiny",
        download_gb=3.6, chinese_score=79, summary="轻量推理蒸馏基座",
        supports_thinking=True,
    ),
    CatalogModel(
        id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", series="DeepSeek",
        family="DeepSeek-R1-Distill", params_b=7.0, tier="medium",
        download_gb=15.2, chinese_score=89, summary="7B 推理增强，适合复杂问答与思维链",
        supports_thinking=True,
    ),
    CatalogModel(
        id="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", series="DeepSeek",
        family="DeepSeek-R1-Distill", params_b=14.0, tier="large",
        download_gb=29.0, chinese_score=92, summary="14B 推理蒸馏，高难度推理优选",
        supports_thinking=True,
    ),
    CatalogModel(
        id="LLM-Research/Llama-3.2-1B-Instruct",
        hf_id="meta-llama/Llama-3.2-1B-Instruct", series="Llama", family="Llama-3.2",
        params_b=1.0, tier="tiny", download_gb=2.5, chinese_score=68,
        summary="英文与多语言超轻量基座",
    ),
    CatalogModel(
        id="LLM-Research/Llama-3.2-3B-Instruct",
        hf_id="meta-llama/Llama-3.2-3B-Instruct", series="Llama", family="Llama-3.2",
        params_b=3.0, tier="small", download_gb=6.4, chinese_score=73,
        summary="轻量多语言对话基座，英文表现强",
    ),
    CatalogModel(
        id="LLM-Research/Meta-Llama-3.1-8B-Instruct",
        hf_id="meta-llama/Llama-3.1-8B-Instruct", series="Llama", family="Llama-3.1",
        params_b=8.0, tier="medium", download_gb=16.1, chinese_score=78,
        summary="经典 8B 英文通用微调基座",
    ),
    CatalogModel(
        id="LLM-Research/gemma-2-2b-it",
        hf_id="google/gemma-2-2b-it", series="Gemma", family="Gemma-2",
        params_b=2.0, tier="small", download_gb=5.2, chinese_score=72,
        summary="Google 紧凑型指令基座，多语言均衡",
    ),
    CatalogModel(
        id="LLM-Research/gemma-2-9b-it",
        hf_id="google/gemma-2-9b-it", series="Gemma", family="Gemma-2",
        params_b=9.0, tier="medium", download_gb=18.5, chinese_score=80,
        summary="Google 中等规模高质量指令基座",
    ),
    CatalogModel(
        id="ZhipuAI/glm-4-9b-chat",
        hf_id="THUDM/glm-4-9b-chat", series="GLM", family="GLM-4",
        params_b=9.0, tier="medium", download_gb=18.8, chinese_score=91,
        summary="智谱中文长文本对话基座",
    ),
    CatalogModel(
        id="ZhipuAI/GLM-4-9B-0414",
        hf_id="THUDM/GLM-4-9B-0414", series="GLM", family="GLM-4",
        params_b=9.0, tier="medium", download_gb=18.8, chinese_score=92,
        summary="智谱更新版 9B 基座，中文理解与工具调用强",
    ),
    CatalogModel(
        id="Qwen/Qwen3.5-0.8B", series="Qwen", family="Qwen3.5",
        params_b=0.8, tier="tiny", download_gb=1.6, chinese_score=80,
        summary="Qwen3.5 超轻量原生思考基座，适合冒烟与端侧实验",
        supports_thinking=True,
    ),
    CatalogModel(
        id="Qwen/Qwen3.5-4B", series="Qwen", family="Qwen3.5",
        params_b=4.0, tier="small", download_gb=8.0, chinese_score=91,
        summary="Qwen3.5 4B 思考增强甜点基座，单卡友好",
        supports_thinking=True,
    ),
    CatalogModel(
        id="Qwen/Qwen3.5-9B", series="Qwen", family="Qwen3.5",
        params_b=9.0, tier="medium", download_gb=18.0, chinese_score=95,
        summary="Qwen3.5 9B 旗舰思考基座，复杂推理与工具调用兼备",
        supports_thinking=True,
    ),
    CatalogModel(
        id="Qwen/Qwen3-VL-4B-Instruct", series="Qwen", family="Qwen3-VL",
        params_b=4.0, tier="small", download_gb=8.8, chinese_score=89,
        summary="Qwen3-VL 4B 图文多模态指令基座",
        modality="vision",
    ),
    CatalogModel(
        id="Qwen/Qwen3-VL-8B-Instruct", series="Qwen", family="Qwen3-VL",
        params_b=8.0, tier="medium", download_gb=17.0, chinese_score=93,
        summary="Qwen3-VL 8B 图文多模态主力基座",
        modality="vision",
    ),
    CatalogModel(
        id="LLM-Research/gemma-4-E2B-it",
        hf_id="google/gemma-4-E2B-it", series="Gemma", family="Gemma-4",
        params_b=2.3, tier="small", download_gb=5.2, chinese_score=78,
        summary="Gemma-4 紧凑多模态基座，低显存视觉微调优选",
        modality="vision",
    ),
    CatalogModel(
        id="LLM-Research/gemma-4-E4B-it",
        hf_id="google/gemma-4-E4B-it", series="Gemma", family="Gemma-4",
        params_b=4.5, tier="small", download_gb=9.6, chinese_score=83,
        summary="Gemma-4 均衡多模态指令基座",
        modality="vision",
    ),
    CatalogModel(
        id="LLM-Research/FunctionGemma-270M-it",
        hf_id="google/functiongemma-270m-it", series="Gemma", family="Gemma-4",
        params_b=0.27, tier="tiny", download_gb=0.6, chinese_score=65,
        summary="超轻量端侧工具调用专用基座",
        supports_tools=True,
    ),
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
    modality: Literal["text", "vision"] = "text"
    cutoff_len: int | None = None
    num_generations: int = DEFAULT_GRPO_GENERATIONS


@dataclass(frozen=True)
class VramOptions:
    """增强显存估算附加项：上下文长度、对齐/强化任务、组采样数与视觉模态。"""

    cutoff_len: int = CUTOFF_MAX
    task: str = "sft"
    num_generations: int = DEFAULT_GRPO_GENERATIONS
    modality: Literal["text", "vision"] = "text"


@dataclass(frozen=True)
class _SelectCtx:
    brief: SelectorBrief
    profile: HardwareProfile
    budget: float
    vram: VramOptions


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


def estimate_vram_gb(
    params_b: float,
    method: str,
    *,
    options: VramOptions | None = None,
) -> float:
    """增强显存估算（GB）：在 SFT 基准上叠加长上下文、DPO/GRPO 与视觉开销。"""
    opt = options or VramOptions()
    total = _est_gb(params_b, method)
    if opt.cutoff_len > VRAM_CONTEXT_REF_LEN:
        extra_blocks = (opt.cutoff_len - VRAM_CONTEXT_REF_LEN) / float(VRAM_CONTEXT_REF_LEN)
        total += extra_blocks * (VRAM_CONTEXT_PER_2K_PER_B * params_b)
    if opt.task == "dpo":
        ref_per_b = VRAM_DPO_REF_FULL_PER_B if method == "full" else VRAM_DPO_REF_ADAPTER_PER_B
        total += params_b * ref_per_b
    elif opt.task == "grpo":
        gens = max(VRAM_GRPO_MIN_GENERATIONS, opt.num_generations)
        total += params_b * VRAM_GRPO_GEN_PER_B * gens + VRAM_GRPO_BASE_GB
    if opt.modality == "vision":
        total += VRAM_VISION_TOWER_GB
    return total


def _uses_enhanced_vram(opt: VramOptions) -> bool:
    return opt.task != "sft" or opt.cutoff_len > VRAM_CONTEXT_REF_LEN or opt.modality != "text"


def _effective_cutoff(brief: SelectorBrief) -> int:
    if brief.cutoff_len is not None and brief.cutoff_len > 0:
        return brief.cutoff_len
    return _cutoff_len(brief.p95_tokens)


def _vram_options_for(brief: SelectorBrief) -> VramOptions:
    return VramOptions(
        cutoff_len=_effective_cutoff(brief),
        task=brief.task,
        num_generations=brief.num_generations,
        modality=brief.modality,
    )


def _est_for(params_b: float, method: str, opt: VramOptions) -> float:
    if not _uses_enhanced_vram(opt):
        return _est_gb(params_b, method)
    return estimate_vram_gb(params_b, method, options=opt)


def _formula(params_b: float, method: str) -> str:
    """算式字符串，如「7×2+2=16GB」「7×0.52+3=6.64GB」「0.5×16=8GB」。"""
    est = _fmt2(_est_gb(params_b, method))
    if method == "full":
        return f"{params_b:g}×{VRAM_FULL_PER_B:g}={est}GB"
    per_b = VRAM_LORA_PER_B if method == "lora" else VRAM_QLORA_PER_B
    base = VRAM_LORA_BASE_GB if method == "lora" else VRAM_QLORA_BASE_GB
    return f"{params_b:g}×{per_b:g}+{base:g}={est}GB"


def _formula_for(params_b: float, method: str, opt: VramOptions) -> str:
    """默认 SFT 复用既有 _formula，其余场景显式列出增强项以便复算。"""
    if not _uses_enhanced_vram(opt):
        return _formula(params_b, method)
    if method == "full":
        parts = [f"{params_b:g}×{VRAM_FULL_PER_B:g}"]
    else:
        per_b = VRAM_LORA_PER_B if method == "lora" else VRAM_QLORA_PER_B
        base = VRAM_LORA_BASE_GB if method == "lora" else VRAM_QLORA_BASE_GB
        parts = [f"{params_b:g}×{per_b:g}+{base:g}"]
    if opt.cutoff_len > VRAM_CONTEXT_REF_LEN:
        extra_blocks = (opt.cutoff_len - VRAM_CONTEXT_REF_LEN) / float(VRAM_CONTEXT_REF_LEN)
        parts.append(f"{_fmt2(extra_blocks)}×{VRAM_CONTEXT_PER_2K_PER_B:g}×{params_b:g}")
    if opt.task == "dpo":
        ref_per_b = VRAM_DPO_REF_FULL_PER_B if method == "full" else VRAM_DPO_REF_ADAPTER_PER_B
        parts.append(f"{params_b:g}×{ref_per_b:g}")
    elif opt.task == "grpo":
        gens = max(VRAM_GRPO_MIN_GENERATIONS, opt.num_generations)
        parts.append(f"{params_b:g}×{VRAM_GRPO_GEN_PER_B:g}×{gens}+{VRAM_GRPO_BASE_GB:g}")
    if opt.modality == "vision":
        parts.append(f"{VRAM_VISION_TOWER_GB:g}")
    total = estimate_vram_gb(params_b, method, options=opt)
    return f"{'+'.join(parts)}={_fmt2(total)}GB"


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
    """R0 候选过滤：冒烟 ≤1B；MPS 按统一内存×0.6 预算筛选。"""
    kept = list(pool)
    if brief.goal is not None and "冒烟" in brief.goal:
        kept = [c for c in kept if c.params_b <= SMOKE_MAX_BASE_B]
    if profile.accelerator == "mps" and MPS_MAX_BASE_B is not None:
        kept = [c for c in kept if c.params_b <= MPS_MAX_BASE_B]
    return kept


def _pick_candidate(
    ctx: _SelectCtx,
    pool: list[ModelCandidate],
    warnings: list[Note],
) -> ModelCandidate | None:
    """R0：bf16 LoRA 可行的最大候选；没有回退 QLoRA 可行的最大者（cuda）。"""
    kept = _pool_for(ctx.brief, ctx.profile, pool)
    if not kept:
        return None
    lora_ok = [c for c in kept if _est_for(c.params_b, "lora", ctx.vram) <= ctx.budget]
    if lora_ok:
        return max(lora_ok, key=lambda c: c.params_b)
    if ctx.profile.accelerator == "mps":
        warnings.append(
            Note(
                rule_id="R2",
                basis=BASIS_METHOD,
                message=(
                    f"MPS 上仅 bf16 LoRA 可用（预算 {_fmt1(ctx.budget)}GB），传入候选都放不下"
                ),
            )
        )
        return None
    qlora_ok = [c for c in kept if _est_for(c.params_b, "qlora", ctx.vram) <= ctx.budget]
    if qlora_ok:
        return max(qlora_ok, key=lambda c: c.params_b)
    overflow = "、".join(c.id for c in kept)
    warnings.append(
        Note(
            rule_id="R1",
            basis=BASIS_VRAM,
            message=(f"候选都放不下（预算 {_fmt1(ctx.budget)}GB）：{overflow}；"
                     "换更大显存目标机或减小基座"),
        )
    )
    return None


def _method_of(ctx: _SelectCtx, pick: ModelCandidate) -> Literal["full", "lora", "qlora"]:
    """R2：①full 可行且样本≥50k 且非 code_heavy（非 MPS）；②lora 可行；③qlora 兜底（非 MPS）。"""
    if (
        ctx.profile.accelerator != "mps"
        and _est_for(pick.params_b, "full", ctx.vram) <= ctx.budget
        and ctx.brief.sample_count is not None
        and ctx.brief.sample_count >= FULL_MIN_SAMPLES
        and not ctx.brief.code_heavy
    ):
        return "full"
    if _est_for(pick.params_b, "lora", ctx.vram) <= ctx.budget or ctx.profile.accelerator == "mps":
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


def _qlora_fallback_note(ctx: _SelectCtx, pick: ModelCandidate) -> Note:
    """R1：主推落到 QLoRA 时，把 bf16 LoRA 被拒的算式写出来（REQ-SEL-001）。"""
    lora_est = _est_for(pick.params_b, "lora", ctx.vram)
    lora_formula = _formula_for(pick.params_b, "lora", ctx.vram)
    return Note(
        rule_id="R1",
        basis=BASIS_VRAM,
        model=pick.id,
        method="lora",
        vram_est_gb=round(lora_est, 2),
        formula=lora_formula,
        message=(
            f"bf16 LoRA 放不下：{lora_formula} > "
            f"{_fmt1(ctx.budget)}GB（{_budget_label(ctx.profile, ctx.budget)}）；"
            "主推降级 QLoRA、降基座或换更大显存目标机"
        ),
    )


def _method_warnings(ctx: _SelectCtx, pick: ModelCandidate, method: str) -> list[Note]:
    """R1/R2 的过程性警告：QLoRA 兜底的算式 + code_heavy 风险（R2⑤）。"""
    notes: list[Note] = []
    if method == "qlora":
        notes.append(_qlora_fallback_note(ctx, pick))
    if ctx.brief.code_heavy and method != "full":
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


def _method_reason(ctx: _SelectCtx, pick: ModelCandidate, method: str) -> str:
    """R2 的判语：写清每一步为什么，便于对照算式复核。"""
    label = _budget_label(ctx.profile, ctx.budget)
    full_est = _fmt2(_est_for(pick.params_b, "full", ctx.vram))
    if method == "full":
        return (f"全参可行（{full_est}GB ≤ {label}）且样本 {ctx.brief.sample_count} ≥ "
                f"{FULL_MIN_SAMPLES} 且非 code_heavy → full（R2①）")
    lora_est = _fmt2(_est_for(pick.params_b, "lora", ctx.vram))
    if method == "lora":
        full_fits = _est_for(pick.params_b, "full", ctx.vram) <= ctx.budget
        if ctx.profile.accelerator == "mps" and full_fits:
            return (
                f"MPS 禁全参（R2④，即便 {full_est}GB ≤ {label}）；"
                f"bf16 LoRA 可行（{lora_est}GB）→ lora（R2②）"
            )
        return f"全参不可行（{full_est}GB > {label}）；bf16 LoRA 可行（{lora_est}GB）→ lora（R2②）"
    return (f"全参不可行（{full_est}GB > {label}）；bf16 LoRA 不可行（{lora_est}GB）"
            f"→ QLoRA（R2③）")


def _reasons_of(ctx: _SelectCtx, pick: ModelCandidate, method: str) -> list[str]:
    """R0–R5 判语各一行；bs/cutoff/开关按 _hyperparams_of 同式镜像（纯函数，值必一致）。"""
    cutoff = _effective_cutoff(ctx.brief)
    eff = _switches_of(ctx.brief, ctx.profile, method, pick.family, cutoff)
    lr = LR_BY_METHOD[method]
    rank = LORA_RANK if method != "full" else None
    alpha = LORA_ALPHA if method != "full" else None
    headroom = (
        method == "qlora"
        and ctx.budget - _est_for(pick.params_b, method, ctx.vram) >= QLORA_BS_HEADROOM_GB
    )
    bs = BS_QLORA_HEADROOM if headroom else BS_DEFAULT
    flags = (f"liger={'✓' if eff.liger else '✗'} fa2={'✓' if eff.flash_attn else '✗'} "
             f"packing={'✓' if eff.packing else '✗'} "
             f"optim8bit={'✓' if eff.offload_optimizer else '✗'}")
    return [
        f"R0 基座：候选中可行方法下的最大者 {pick.id}（{pick.params_b:g}B）",
        f"R1 显存：{_formula_for(pick.params_b, method, ctx.vram)} ≤ 预算 "
        f"{_budget_label(ctx.profile, ctx.budget)}",
        f"R2 方法：{_method_reason(ctx, pick, method)}",
        f"R4 开关：{flags}（efficient-training §2.3）",
        (f"R5 超参：rank={rank}/alpha={alpha}/lr={lr:g}/epochs={_epochs(ctx.brief.sample_count)}/"
         f"cutoff={cutoff}/bs={bs}×ga={GRAD_ACCUM}"
         f"（scheduler={SCHEDULER}、warmup={WARMUP_RATIO:g}）"),
    ]


def _choice_for(ctx: _SelectCtx, pick: ModelCandidate, warnings: list[Note]) -> Choice:
    """对主选候选跑 R2–R5，产出主推卡；过程性警告就地追加。"""
    method = _method_of(ctx, pick)
    est = _est_for(pick.params_b, method, ctx.vram)
    warnings.extend(_method_warnings(ctx, pick, method))
    precision = _precision_of(ctx.profile, warnings)
    cutoff = _effective_cutoff(ctx.brief)
    efficiency = _switches_of(ctx.brief, ctx.profile, method, pick.family, cutoff)
    if efficiency.liger:
        warnings.append(Note(rule_id="R4", basis=BASIS_EFFICIENCY, message=LIGER_RISK))
    if ctx.brief.task == "grpo":
        warnings.append(
            Note(
                rule_id="R6",
                basis=BASIS_SUPPORT,
                message=(
                    f"GRPO 强化微调默认启用 DAPO；{GRPO_REFERENCE}；"
                    "注意 FP16 防失配（rollout 与训练保持同精度）"
                ),
            )
        )
    headroom = method == "qlora" and ctx.budget - est >= QLORA_BS_HEADROOM_GB
    return Choice(
        model=pick.id,
        method=method,
        precision=precision,
        vram_est_gb=round(est, 2),
        formula=_formula_for(pick.params_b, method, ctx.vram),
        reasons=_reasons_of(ctx, pick, method),
        hyperparams=_hyperparams_of(ctx.brief, method, cutoff, efficiency, headroom),
    )


def _qlora_alternatives(
    ctx: _SelectCtx,
    pick: ModelCandidate,
    kept: list[ModelCandidate],
) -> list[Note]:
    """主推 QLoRA 时的备选：更小基座的 bf16 LoRA + 换目标机（03-selector §5 卡片）。"""
    notes: list[Note] = []
    better = [
        c for c in kept if c.id != pick.id and _est_for(c.params_b, "lora", ctx.vram) <= ctx.budget
    ]
    if better:
        alt = max(better, key=lambda c: c.params_b)
        est = _est_for(alt.params_b, "lora", ctx.vram)
        notes.append(
            Note(
                rule_id="R0",
                basis=BASIS_BASE,
                model=alt.id,
                method="lora",
                vram_est_gb=round(est, 2),
                formula=_formula_for(alt.params_b, "lora", ctx.vram),
                message=(f"备选：{alt.id} bf16 LoRA（{_fmt2(est)}GB / {_fmt1(ctx.budget)}GB）"
                         "质量更稳（efficient-training §4.4：Qwen3-4B 为微调最优基座）"),
            )
        )
    lora_est = _est_for(pick.params_b, "lora", ctx.vram)
    notes.append(
        Note(
            rule_id="R1",
            basis=BASIS_VRAM,
            model=pick.id,
            method="lora",
            vram_est_gb=round(lora_est, 2),
            formula=_formula_for(pick.params_b, "lora", ctx.vram),
            message=(f"备选：换 ≥{math.ceil(lora_est / BUDGET_RATIO)}G 显存目标机 → "
                     f"{pick.id} bf16 LoRA（{_fmt2(lora_est)}GB）可行"),
        )
    )
    return notes


def _alternatives(
    ctx: _SelectCtx,
    pick: ModelCandidate,
    kept: list[ModelCandidate],
    choice: Choice,
) -> list[Note]:
    """备选卡：MPS 禁推荐 qlora；主推 QLoRA → _qlora_alternatives；主推 LoRA → QLoRA 备选。"""
    if ctx.profile.accelerator == "mps":
        return []
    if choice.method == "qlora":
        return _qlora_alternatives(ctx, pick, kept)
    notes: list[Note] = []
    if choice.method == "lora" and _est_for(pick.params_b, "qlora", ctx.vram) <= ctx.budget:
        est = _est_for(pick.params_b, "qlora", ctx.vram)
        notes.append(
            Note(
                rule_id="R2",
                basis=BASIS_METHOD,
                model=pick.id,
                method="qlora",
                vram_est_gb=round(est, 2),
                formula=_formula_for(pick.params_b, "qlora", ctx.vram),
                message=(f"备选：QLoRA（{_fmt2(est)}GB）质量 gap 小；bf16 LoRA 反而快约 30%"
                         "（efficient-training §3.2：QLoRA 时间 +30%）"),
            )
        )
    return notes


def _unsupported_note(task: str) -> Note:
    """R6：本版不支持的任务行。"""
    message = (f"task={task} 本版不支持"
               f"（SUPPORTED_TASKS={'/'.join(SUPPORTED_TASKS)}，走 ADR 里程碑）")
    return Note(rule_id="R6", basis=BASIS_SUPPORT, message=message)


def _mps_notes(profile: HardwareProfile) -> list[Note]:
    """MPS 的常驻警告：qlora 拒判依据 + 显存折算口径（R2④/R1）。"""
    notes = [
        Note(
            rule_id="R2",
            basis=BASIS_METHOD,
            message=(
                "qlora 在 MPS 上不可用（bitsandbytes 无 MPS 后端）；"
                "仅 bf16 LoRA（按统一内存×0.6 预算筛选）"
            ),
        )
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


def budget_gb(profile: HardwareProfile) -> float | None:
    """公开显存预算计算（GB）：供目录与推荐 API 复用，避免访问私有 _budget_gb。"""
    return _budget_gb(profile)


def vram_est_gb(params_b: float, method: str) -> float:
    """公开显存估算（GB）：full/lora/qlora 三口径。"""
    return _est_gb(params_b, method)


def lookup_catalog_model(model_id: str) -> CatalogModel | None:
    """按模型 id 查五系列目录条目；未收录返回 None。"""
    for item in MODEL_CATALOG:
        if item.id == model_id:
            return item
    return None


def params_b_of(model_id: str) -> float:
    """查询模型参数量（B）；优先目录与默认候选，未收录回退 4B。"""
    item = lookup_catalog_model(model_id)
    if item is not None:
        return item.params_b
    for candidate in DEFAULT_CANDIDATES:
        if candidate.id == model_id:
            return candidate.params_b
    return ESTIMATE_FALLBACK_PARAMS_B


def estimate_duration_minutes(
    params_b: float,
    method: str,
    sample_count: int | None,
    epochs: int,
    accelerator: str,
) -> float:
    """纯函数训练耗时估算（分钟）：随参数量、样本数、epochs 与硬件单调变化。"""
    if not math.isfinite(params_b):
        raise ValueError("params_b 必须为有限数字")
    if sample_count is not None and sample_count <= 0:
        return 0.0
    samples = sample_count if sample_count is not None else ESTIMATE_DEFAULT_SAMPLES
    base_sps = ESTIMATE_SPS_BY_ACCEL.get(accelerator, ESTIMATE_SPS_BY_ACCEL["cpu"])
    method_factor = ESTIMATE_METHOD_FACTOR.get(method, 1.0)
    scale = max(params_b, 0.5) ** ESTIMATE_PARAMS_EXPONENT
    sps = max(base_sps * method_factor / scale, ESTIMATE_MIN_SPS)
    minutes = (samples * max(epochs, 1)) / sps / 60.0
    return max(ESTIMATE_MIN_MINUTES, round(minutes, 1))


def plain_explanation(
    choice: Choice, profile: HardwareProfile, sample_count: int | None
) -> str:
    """生成面向零基础用户的白话推荐理由（纯函数）。"""
    budget = _budget_gb(profile)
    budget_text = (
        f"约 {_fmt1(budget)} GB（{_budget_label(profile, budget)}）"
        if budget is not None
        else "未知"
    )
    sample_text = f"约 {sample_count} 条样本" if sample_count is not None else "暂未导入数据"
    params_b = params_b_of(choice.model)
    eta = estimate_duration_minutes(
        params_b, choice.method, sample_count, choice.hyperparams.epochs, profile.accelerator
    )
    method_label = {"full": "全参数微调", "lora": "bf16 LoRA", "qlora": "QLoRA 量化微调"}.get(
        choice.method, choice.method
    )
    return (
        f"当前目标机（{profile.accelerator.upper()}）可用显存预算{budget_text}，"
        f"结合{sample_text}，推荐使用 {choice.model}（{method_label} / {choice.precision}）。"
        f"预计占用显存约 {_fmt2(choice.vram_est_gb)} GB，"
        f"训练 {choice.hyperparams.epochs} 轮预计耗时约 {eta:g} 分钟。"
    )


def _round_cutoff_64(value: int) -> int:
    rounded = max(128, min(32768, (value // PRESET_CUTOFF_ROUND) * PRESET_CUTOFF_ROUND))
    return rounded


def _build_preset(
    preset_id: Literal["speed", "balanced", "quality"],
    choice: Choice,
    profile: HardwareProfile,
    sample_count: int | None,
    patch: dict[str, Any],
) -> dict[str, Any]:
    labels = {"speed": "速度优先", "balanced": "平衡推荐", "quality": "效果优先"}
    descs = {
        "speed": "缩短轮次与上下文并减小 LoRA rank，适合快速试跑验证",
        "balanced": "采用硬件感知默认推荐配置，兼顾训练速度与稳定效果",
        "quality": "增加训练轮次与 LoRA rank 并适度放长上下文，追求更稳效果",
    }
    params_b = params_b_of(choice.model)
    eta = estimate_duration_minutes(
        params_b, choice.method, sample_count, int(patch["epochs"]), profile.accelerator
    )
    return {
        "id": preset_id,
        "label": labels[preset_id],
        "description": descs[preset_id],
        "model": choice.model,
        "method": choice.method,
        "precision": choice.precision,
        "estimated_minutes": eta,
        "patch": patch,
    }


def preset_configs(
    choice: Choice, profile: HardwareProfile, sample_count: int | None
) -> list[dict[str, Any]]:
    """产出速度/平衡/效果三档预设（绝不替换 model.id，且遵守 MPS 限制）。"""
    hyper = choice.hyperparams
    base_eff = hyper.efficiency.model_dump()
    is_full = choice.method == "full"
    base_patch: dict[str, Any] = {
        "epochs": hyper.epochs,
        "lr": hyper.lr,
        "batch_size": hyper.bs,
        "grad_accum": hyper.grad_accum,
        "cutoff_len": _round_cutoff_64(hyper.cutoff_len),
        "lora_rank": hyper.rank,
        "lora_alpha": hyper.alpha,
        "scheduler": hyper.scheduler,
        "warmup_ratio": hyper.warmup_ratio,
        "efficiency": dict(base_eff),
    }
    speed_patch: dict[str, Any] = {
        **base_patch,
        "epochs": max(1, hyper.epochs - 1),
        "cutoff_len": _round_cutoff_64(min(hyper.cutoff_len, CUTOFF_MIN)),
        "lora_rank": None if is_full else 8,
        "lora_alpha": None if is_full else 16,
        "efficiency": {**base_eff, "packing": profile.accelerator == "cuda"},
    }
    quality_patch: dict[str, Any] = {
        **base_patch,
        "epochs": min(20, hyper.epochs + 1),
        "lr": max(1.0e-7, round(hyper.lr * 0.8, 8)),
        "cutoff_len": _round_cutoff_64(min(CUTOFF_MAX, max(hyper.cutoff_len, CUTOFF_FALLBACK))),
        "lora_rank": None if is_full else 32,
        "lora_alpha": None if is_full else 64,
        "warmup_ratio": min(0.5, max(hyper.warmup_ratio, 0.05)),
    }
    return [
        _build_preset("speed", choice, profile, sample_count, speed_patch),
        _build_preset("balanced", choice, profile, sample_count, base_patch),
        _build_preset("quality", choice, profile, sample_count, quality_patch),
    ]


def _default_pool_for(brief: SelectorBrief) -> list[ModelCandidate]:
    if brief.modality == "vision":
        return [
            ModelCandidate(id=item.id, params_b=item.params_b, family=item.family)
            for item in MODEL_CATALOG
            if item.modality == "vision"
        ]
    return list(DEFAULT_CANDIDATES)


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
    ctx = _SelectCtx(brief=brief, profile=profile, budget=budget, vram=_vram_options_for(brief))
    pool = list(candidates) if candidates is not None else _default_pool_for(brief)
    pick = _pick_candidate(ctx, pool, warnings)
    if pick is None:
        return Recommendation(warnings=warnings)
    if pick.params_b > COMFORT_MAX_BASE_B:
        warnings.append(
            Note(rule_id="R0", basis=BASIS_BASE, model=pick.id,
                 message=(f"{pick.id}（{pick.params_b:g}B）超出单卡舒适区 "
                          f"{COMFORT_MAX_BASE_B:g}B；Qwen3-4B 为微调最优基座"
                          "（efficient-training §4.4）"))
        )
    choice = _choice_for(ctx, pick, warnings)
    kept = _pool_for(brief, profile, pool)
    return Recommendation(
        choices=[choice], warnings=warnings,
        alternatives=_alternatives(ctx, pick, kept, choice),
    )
