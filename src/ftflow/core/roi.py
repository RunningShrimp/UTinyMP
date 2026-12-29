"""微调 ROI 测算与「是否应该微调」纯函数闸门。

全部金额计算使用 Decimal，避免浮点累积误差；内置单价与资源成本仅为
2026 年参考估算值，正式决策时可通过输入字段显式覆盖。
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Currency = Literal["CNY", "USD"]
ApiPreset = Literal["default", "frontier", "fast"]
DeployMode = Literal["local_ollama", "cloud_gpu"]
TaskType = Literal[
    "dynamic_knowledge_qa",
    "distill_small_model",
    "structured_tool_use",
    "domain_style_ocr",
    "other",
]
RecommendationType = Literal["recommend_finetune", "try_prompt_rag_first", "marginal_roi"]

TOKENS_PER_MILLION = Decimal("1000000")
DAYS_PER_MONTH = Decimal("30")
MONTHS_PER_YEAR = Decimal("12")
MONEY_QUANT = Decimal("0.01")
DAYS_QUANT = Decimal("0.1")
# 限制金额上限防止超大有限 Decimal 在 quantize() 时触发 InvalidOperation。
MAX_MONEY_AMOUNT = Decimal("1000000000")

# 2026 年参考估算单价（单位：每百万 token）；仅作缺省估算，不代表供应商实时报价。
DEFAULT_API_PRICES: dict[tuple[Currency, ApiPreset], tuple[Decimal, Decimal]] = {
    ("CNY", "default"): (Decimal("8"), Decimal("24")),
    ("CNY", "frontier"): (Decimal("20"), Decimal("80")),
    ("CNY", "fast"): (Decimal("2"), Decimal("8")),
    ("USD", "default"): (Decimal("1.20"), Decimal("4.00")),
    ("USD", "frontier"): (Decimal("3.00"), Decimal("15.00")),
    ("USD", "fast"): (Decimal("0.30"), Decimal("1.20")),
}

# 默认单次训练耗时与云卡小时单价（参考估算值，供调用方估算 one_time_train_cost）。
DEFAULT_TRAIN_HOURS = Decimal("4")
DEFAULT_CLOUD_GPU_HOURLY: dict[Currency, Decimal] = {
    "CNY": Decimal("12"),
    "USD": Decimal("1.80"),
}

# 自建推理默认月度固定成本：local_ollama 计电费与硬件折旧，cloud_gpu 计常驻单卡租金。
DEFAULT_HOSTED_MONTHLY_COST: dict[tuple[Currency, DeployMode], Decimal] = {
    ("CNY", "local_ollama"): Decimal("150"),
    ("CNY", "cloud_gpu"): Decimal("1800"),
    ("USD", "local_ollama"): Decimal("25"),
    ("USD", "cloud_gpu"): Decimal("260"),
}

_TASK_REASON_TEXT: dict[TaskType, str] = {
    "distill_small_model": "小模型蒸馏场景适合将高频固定能力内化为权重，显著降低调用成本与延迟。",
    "structured_tool_use": "结构化工具调用与 JSON 约束收益明确，微调通常比超长提示词更稳。",
    "domain_style_ocr": "领域风格、术语与 OCR 后处理属于稳定模式迁移，微调边际收益较高。",
    "other": "当前任务非高频变动知识问答，且成本回收模型为正，可纳入小规模微调验证。",
    "dynamic_knowledge_qa": (
        "动态知识问答的知识更新频繁，微调难以持续记住易变事实且反复重训成本高。"
    ),
}


class RoiInput(BaseModel):
    """ROI 测算输入载荷（边界严格禁止未知字段与非有限小数）。"""

    model_config = ConfigDict(extra="forbid")

    monthly_requests: int = Field(ge=1, le=1_000_000_000)
    avg_input_tokens: int = Field(ge=1, le=1_000_000)
    avg_output_tokens: int = Field(ge=1, le=1_000_000)
    currency: Currency = "CNY"
    api_preset: ApiPreset = "default"
    api_input_per_1m: Decimal | None = Field(
        default=None, ge=0, le=MAX_MONEY_AMOUNT, allow_inf_nan=False
    )
    api_output_per_1m: Decimal | None = Field(
        default=None, ge=0, le=MAX_MONEY_AMOUNT, allow_inf_nan=False
    )
    deploy_mode: DeployMode = "local_ollama"
    monthly_infra_cost: Decimal | None = Field(
        default=None, ge=0, le=MAX_MONEY_AMOUNT, allow_inf_nan=False
    )
    one_time_train_cost: Decimal = Field(
        default=Decimal("0"), ge=0, le=MAX_MONEY_AMOUNT, allow_inf_nan=False
    )
    task_type: TaskType = "distill_small_model"

    @field_validator(
        "api_input_per_1m",
        "api_output_per_1m",
        "monthly_infra_cost",
        "one_time_train_cost",
    )
    @classmethod
    def _reject_non_finite(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and not value.is_finite():
            raise ValueError("金额字段必须为有限数值（禁止 NaN/Infinity）")
        return value


class RoiReport(BaseModel):
    """ROI 测算报告：给出金额明细、回本天数、推荐决策与可执行基线建议。"""

    model_config = ConfigDict(extra="forbid")

    currency: Currency
    recommendation: RecommendationType
    monthly_api_cost: Decimal
    monthly_self_hosted_cost: Decimal
    monthly_savings: Decimal
    one_time_train_cost: Decimal
    payback_days: Decimal | None
    annual_net_savings: Decimal
    reasons: list[str]
    suggested_baseline: str


def _round_money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def _round_days(value: Decimal) -> Decimal:
    return value.quantize(DAYS_QUANT, rounding=ROUND_HALF_UP)


def _resolve_api_prices(payload: RoiInput) -> tuple[Decimal, Decimal]:
    default_in, default_out = DEFAULT_API_PRICES[(payload.currency, payload.api_preset)]
    input_price = payload.api_input_per_1m if payload.api_input_per_1m is not None else default_in
    output_price = (
        payload.api_output_per_1m if payload.api_output_per_1m is not None else default_out
    )
    return input_price, output_price


def _resolve_infra_cost(payload: RoiInput) -> Decimal:
    if payload.monthly_infra_cost is not None:
        return payload.monthly_infra_cost
    return DEFAULT_HOSTED_MONTHLY_COST[(payload.currency, payload.deploy_mode)]


def _monthly_api_cost(payload: RoiInput, input_price: Decimal, output_price: Decimal) -> Decimal:
    requests = Decimal(payload.monthly_requests)
    input_cost = (requests * Decimal(payload.avg_input_tokens) / TOKENS_PER_MILLION) * input_price
    output_cost = (
        requests * Decimal(payload.avg_output_tokens) / TOKENS_PER_MILLION
    ) * output_price
    return _round_money(input_cost + output_cost)


def _compute_payback_days(monthly_savings: Decimal, one_time_train_cost: Decimal) -> Decimal | None:
    if monthly_savings <= 0:
        return None
    if one_time_train_cost == 0:
        return Decimal("0.0")
    # 先乘 30 天再除，避免 1/30 中间截断引入的舍入偏差。
    return _round_days((one_time_train_cost * DAYS_PER_MONTH) / monthly_savings)


def _cost_notes(payload: RoiInput) -> list[str]:
    used_default_price = payload.api_input_per_1m is None or payload.api_output_per_1m is None
    notes = [
        "单价含内置参考估算值（2026 口径），正式立项请以实际账单或供应商报价覆盖。"
        if used_default_price
        else "已使用自定义 API 单价进行精确测算。"
    ]
    if payload.monthly_infra_cost is None:
        notes.append("自建月度固定成本仍使用 2026 参考估算值，正式立项请以实际部署成本覆盖。")
    return notes


def _build_decision(
    payload: RoiInput,
    monthly_savings: Decimal,
    payback_days: Decimal | None,
) -> tuple[RecommendationType, list[str], str]:
    currency = payload.currency
    cost_notes = _cost_notes(payload)
    if payload.task_type == "dynamic_knowledge_qa":
        reasons = [
            _TASK_REASON_TEXT[payload.task_type],
            f"即使按成本测算月度净差额为 {monthly_savings} {currency}，仍应优先验证知识检索方案。",
            *cost_notes,
        ]
        baseline = (
            "先搭建上下文工程（Context Engineering）+ RAG 基线"
            "（检索召回、重排与引用校验），仅在格式或延迟仍不达标时再评估微调。"
        )
        return "try_prompt_rag_first", reasons, baseline

    if monthly_savings <= 0:
        reasons = [
            f"当前月度自建成本不低于 API 支出（月度净节省 {monthly_savings} {currency}），"
            "单纯靠调用成本无法回本。",
            "若无严格离线隐私合规或硬性延迟 SLA 要求，过早微调会增加维护与升级负担。",
            *cost_notes,
        ]
        baseline = (
            "暂缓微调，保留 API + 提示词/缓存优化基线；"
            "待调用量上涨或可改用更低固定成本部署后再重算。"
        )
        return "marginal_roi", reasons, baseline

    payback_text = "即时回本（0.0 天）" if payback_days == 0 else f"预计约 {payback_days} 天回本"
    reasons = [
        _TASK_REASON_TEXT[payload.task_type],
        f"按当前用量月均节省 {monthly_savings} {currency}，{payback_text}。",
        *cost_notes,
    ]
    baseline = (
        "先固定小型只读评测集并记录基座提示词基线分，再用低成本 LoRA/QLoRA 实验对比准确率、"
        "延迟与单位成本。"
    )
    return "recommend_finetune", reasons, baseline


def estimate_roi(payload: RoiInput) -> RoiReport:
    """按输入用量、单价与任务类型计算微调 ROI 并输出决策建议。"""
    input_price, output_price = _resolve_api_prices(payload)
    api_cost = _monthly_api_cost(payload, input_price, output_price)
    self_hosted_cost = _round_money(_resolve_infra_cost(payload))
    # 先对月度两端金额取整再求差，保证报告内 API - 自建 = 净节省 与年化公式自洽。
    monthly_savings = _round_money(api_cost - self_hosted_cost)
    one_time_cost = _round_money(payload.one_time_train_cost)
    payback_days = _compute_payback_days(monthly_savings, one_time_cost)
    annual_net_savings = _round_money(monthly_savings * MONTHS_PER_YEAR - one_time_cost)
    recommendation, reasons, suggested_baseline = _build_decision(
        payload, monthly_savings, payback_days
    )
    return RoiReport(
        currency=payload.currency,
        recommendation=recommendation,
        monthly_api_cost=api_cost,
        monthly_self_hosted_cost=self_hosted_cost,
        monthly_savings=monthly_savings,
        one_time_train_cost=one_time_cost,
        payback_days=payback_days,
        annual_net_savings=annual_net_savings,
        reasons=reasons,
        suggested_baseline=suggested_baseline,
    )
