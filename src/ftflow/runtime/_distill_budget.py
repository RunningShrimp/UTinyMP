"""蒸馏预算闸门、凭据校验、脱敏与 Decimal 分币种计费汇总。"""

from __future__ import annotations

import os
from decimal import Decimal, InvalidOperation
from typing import Any

from ftflow.core import llm_client
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, FtwError
from ftflow.core.paths import workspace_root
from ftflow.runtime._distill_config import (
    CHARS_PER_TOKEN,
    COST_Q8,
    EXIT_BUDGET,
    INPUT_OVERHEAD_FACTOR,
    JUDGE_OUTPUT_TOKENS_ESTIMATE,
    MIXED_CURRENCY,
    TOKENS_PER_MILLION,
    UNPRICED_CURRENCY,
    BudgetConfig,
    DistillPlan,
    FixtureReplayer,
    RunContext,
    TeacherConfig,
    VerifyConfig,
    _fixture_configured,
)


def _teacher_api_key(cfg: TeacherConfig) -> str:
    if cfg.api_key_env:
        return os.environ.get(cfg.api_key_env, "")
    return cfg.secret_key or ""


def _judge_api_key(verify: VerifyConfig) -> str:
    if verify.judge_api_key_env:
        return os.environ.get(verify.judge_api_key_env, "")
    return verify.judge_secret_key or ""


def _scrub_error(ctx: RunContext, text: str) -> str:
    extra: list[str] = []
    for candidate in (_teacher_api_key(ctx.cfg), _judge_api_key(ctx.cfg.verify)):
        if candidate:
            extra.append(candidate)
    try:
        extra.extend(ws_settings.secret_values_for_scrub(workspace_root(ctx.project_dir)))
    except FtwError:
        pass
    return ws_settings.scrub_secrets(text, extra)


def _check_api_key(cfg: TeacherConfig) -> None:
    """只报变量名，绝不打印变量值或密钥本身（AGENTS §2.1 #1）。

    显式声明 api_key_env 时严格查环境变量（不回退工作区机密）；配 fixture 除外。
    """
    if not cfg.api_key_env or _fixture_configured():
        return
    if os.environ.get(cfg.api_key_env):
        return
    raise FtwError(
        f"环境变量 {cfg.api_key_env} 未设置：教师凭据缺失",
        code=EXIT_CONFIG,
        hint=f"export {cfg.api_key_env}=...（密钥只放环境变量，别写进工程文件）",
    )


def _check_credentials(cfg: TeacherConfig, fixture: FixtureReplayer | None) -> None:
    """没有 key 又没有 fixture 就早失败：别让命令空跑（退出码 2）。"""
    if cfg.api_key_env or cfg.secret_key or fixture or llm_client.is_local_provider(cfg.provider):
        return
    raise FtwError(
        "没有教师凭据：teacher.yaml 未设 api_key_env，也没有可回放的 fixture",
        code=EXIT_CONFIG,
        hint="设置 api_key_env 指向的环境变量，或用 --fixture 回放录制的教师响应",
    )


def _check_judge(cfg: TeacherConfig) -> None:
    """评委必须与教师不同模型：同模型自评不成立（PRD §12）。"""
    if not cfg.verify.judge_enabled:
        return
    model = cfg.verify.judge_model
    if not model:
        raise FtwError(
            "启用了 judge 但没有指定评委模型",
            code=EXIT_CONFIG,
            hint="在 Spec 的 distill.verify.judge.model 写另一个模型",
        )
    if model == cfg.model:
        raise FtwError(
            f"judge 与 teacher 是同一个模型（{model}）：拒绝启用",
            code=EXIT_CONFIG,
            hint="换一个不同的评委模型；自评没有意义",
        )


def _effective_budget_cap(budget: BudgetConfig) -> tuple[float | None, str | None]:
    if budget.usd is not None:
        return budget.usd, "USD"
    if budget.limit is not None:
        return budget.limit, budget.currency or "USD"
    return None, budget.currency


def format_cost_display(
    cost: float | None,
    currency: str | None,
    costs_by_currency: dict[str, float] | None = None,
) -> str:
    """安全格式化单币种/MIXED/UNPRICED 金额，避免 TypeError 与 `None MIXED`。"""
    buckets = costs_by_currency or {}
    if len(buckets) > 1 or currency == MIXED_CURRENCY:
        if buckets:
            return " + ".join(f"{amount:.4f} {cur}" for cur, amount in sorted(buckets.items()))
        return "多币种（未知明细）"
    if len(buckets) == 1:
        cur, amount = next(iter(buckets.items()))
        return f"{amount:.4f} {cur}"
    if cost is None or currency == UNPRICED_CURRENCY:
        return "未核价"
    return f"{cost:.4f} {currency or ''}".strip()


def _check_paid_approval(
    cfg: TeacherConfig, fixture: FixtureReplayer | None, *, approve: bool
) -> None:
    """付费云端教师未配置预算上限或未核价（token_only）时须显式审批（AGENTS §2.6 R4）。"""
    if fixture is not None or llm_client.is_local_provider(cfg.provider) or approve:
        return
    if cfg.unpriced:
        raise FtwError(
            f"付费云端教师 {cfg.provider}/{cfg.model} 未配置单价（token_only），"
            "法币成本未知，需要人工审批",
            code=EXIT_APPROVAL,
            hint="配置 pricing 单价，或显式审批（approve=True）后继续",
        )
    cap, _ = _effective_budget_cap(cfg.budget)
    if cap is None and cfg.budget.tokens is None:
        raise FtwError(
            f"付费云端教师 {cfg.provider}/{cfg.model} 未设预算上限"
            "（distill.budget.usd / limit / tokens 均为空），需要人工审批",
            code=EXIT_APPROVAL,
            hint="在 project.yaml 配置 distill.budget.usd / limit / tokens，"
            "或显式审批（approve=True）后继续",
        )


def _to_decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if value is None or value == "" or isinstance(value, bool):
        return Decimal("0")
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return Decimal("0")
    return parsed if parsed.is_finite() else Decimal("0")


def _format_decimal_cost(amount: Decimal) -> str:
    text = format(amount.quantize(COST_Q8), "f").rstrip("0").rstrip(".")
    return text or "0"


def _budget_exceeded_reason(ctx: RunContext) -> str | None:
    if ctx.budget_exceeded is not None:
        return ctx.budget_exceeded
    if ctx.approved and ctx.cfg.budget.on_exceed == "ask":
        return None
    cap, cap_currency = _effective_budget_cap(ctx.cfg.budget)
    if cap is not None and cap_currency is not None:
        spent = ctx.spent_by_currency.get(cap_currency, Decimal("0"))
        cap_d = _to_decimal(cap)
        if spent > cap_d:
            return (
                f"实际花费 {_format_decimal_cost(spent)} {cap_currency} "
                f"超过预算 {_format_decimal_cost(cap_d)} {cap_currency}"
            )
    if ctx.cfg.budget.tokens is not None and ctx.spent_tokens > ctx.cfg.budget.tokens:
        return f"实际 token {ctx.spent_tokens} 超过预算 {ctx.cfg.budget.tokens}"
    return None


def _check_runtime_budget(ctx: RunContext) -> bool:
    """检查实时预算；超限时置位 abort 并记录原因，返回 True 表示可继续。"""
    with ctx.lock:
        reason = _budget_exceeded_reason(ctx)
        if reason is not None:
            ctx.budget_exceeded = reason
            ctx.abort.set()
            return False
        return True


def _charge_usage(
    ctx: RunContext,
    tokens: int,
    currency: str | None,
    cost: Decimal,
) -> bool:
    """累加真实已计费 token 与分币种法币花费，并立即触发硬预算闸门。"""
    with ctx.lock:
        ctx.spent_tokens += max(0, tokens)
        if isinstance(currency, str) and currency.strip():
            cur = currency.strip().upper()
            ctx.spent_by_currency[cur] = ctx.spent_by_currency.get(cur, Decimal("0")) + cost
        reason = _budget_exceeded_reason(ctx)
        if reason is not None:
            ctx.budget_exceeded = reason
            ctx.abort.set()
            return False
        return True


def _raise_runtime_budget(ctx: RunContext) -> None:
    suggestions = (
        "建议：1) 减样本（调小 distill.tasks.limit）；"
        "2) 换便宜教师（比较 distill plan 的单价）；"
        "3) 降 max_tokens（teacher.yaml 的 params.max_tokens）"
    )
    raise FtwError(
        f"{ctx.budget_exceeded}，已中止后续请求并保留已完成样本。{suggestions}",
        code=EXIT_BUDGET,
        hint="已完成的样本已缓存并写入 trace/report；放宽 distill.budget 后重跑可续跑",
    )


def _check_budget(
    plan: DistillPlan, budget: BudgetConfig, *, approve: bool = False
) -> None:
    """预算闸门：严禁跨币种比较/混算；超预算停（14）或转人工审批（6）。"""
    cap, cap_currency = _effective_budget_cap(budget)
    override_allowed = approve and budget.on_exceed == "ask"
    if cap is not None and cap_currency is not None:
        mismatched = sorted(cur for cur in plan.costs_by_currency if cur != cap_currency)
        if mismatched:
            raise FtwError(
                f"币种不一致：预估包含 {'/'.join(mismatched)}，"
                f"但预算币种为 {cap_currency}（禁止自动折算汇率）",
                code=EXIT_CONFIG,
                hint="改用 distill.budget.limit + currency 对齐预算币种，或调整教师/评委定价币种",
            )
        spent = _to_decimal(plan.costs_by_currency.get(cap_currency, 0.0))
        if spent > _to_decimal(cap) and not override_allowed:
            cost_text = format_cost_display(
                plan.total_cost, plan.currency, plan.costs_by_currency
            )
            _raise_budget(f"预估花费 {cost_text} 超过预算 {cap} {cap_currency}", plan, budget)
    if budget.tokens is not None:
        total_tokens = plan.samples * (
            plan.tokens_in_per_sample
            + plan.tokens_out_per_sample
            + plan.judge_tokens_in_per_sample
            + plan.judge_tokens_out_per_sample
        )
        if total_tokens > budget.tokens and not override_allowed:
            _raise_budget(f"预估 token {total_tokens} 超过预算 {budget.tokens}", plan, budget)


def _raise_budget(message: str, plan: DistillPlan, budget: BudgetConfig) -> None:
    """预算超限：给三条可执行的建议；on_exceed=ask 时改为要审批。"""
    suggestions = (
        "建议：1) 减样本（调小 distill.tasks.limit）；"
        "2) 换便宜教师（比较 distill plan 的单价）；"
        "3) 降 max_tokens（teacher.yaml 的 params.max_tokens）"
    )
    if budget.on_exceed == "ask":
        cost_text = format_cost_display(plan.total_cost, plan.currency, plan.costs_by_currency)
        raise FtwError(
            f"{message}；预算 on_exceed=ask，需要人工审批",
            code=EXIT_APPROVAL,
            hint=f"{suggestions}；确认要花 {cost_text} 再放行",
        )
    raise FtwError(
        f"{message}。{suggestions}",
        code=EXIT_BUDGET,
        hint="放宽 distill.budget 或按建议缩小规模",
    )


def _assumptions(cfg: TeacherConfig, tokens_in: int, tokens_out: int) -> tuple[str, ...]:
    """预估口径写清楚：用户要能判断这个数字靠不靠谱。"""
    items = [
        f"输入 token 按种子平均长度 ÷ {CHARS_PER_TOKEN} 字符每 token，再乘 "
        f"{INPUT_OVERHEAD_FACTOR} 的指令开销系数估算（本次 {tokens_in} token/条）",
        f"输出按 --tokens-per-sample 给定值 {tokens_out} token/条（教师侧 max_tokens）",
        "未计缓存命中、教师折扣与失败重试",
        f"单价来源：{cfg.price_source}（核对于 {cfg.price_verified_on or '未标注'}），可能已过期，"
        "可用 teacher.yaml 的 pricing: 覆盖",
    ]
    if cfg.verify.judge_enabled:
        items.append(
            f"评委来源：{cfg.verify.judge_price_source}"
            f"（核对于 {cfg.verify.judge_price_verified_on or '未标注'}），"
            f"输出按 {JUDGE_OUTPUT_TOKENS_ESTIMATE} token/条估算"
        )
    return tuple(items)


def _cost_decimal(cfg: TeacherConfig, tokens_in: int, tokens_out: int) -> Decimal:
    raw = (
        Decimal(tokens_in) * _to_decimal(cfg.price_in)
        + Decimal(tokens_out) * _to_decimal(cfg.price_out)
    ) / Decimal(TOKENS_PER_MILLION)
    return raw.quantize(COST_Q8)


def _cost(cfg: TeacherConfig, tokens_in: int, tokens_out: int) -> float:
    """按单价表算钱；本地教师单价为 0。"""
    return float(_cost_decimal(cfg, tokens_in, tokens_out))


def _judge_cost_decimal(verify: VerifyConfig, tokens_in: int, tokens_out: int) -> Decimal:
    if verify.judge_price_unverified or verify.judge_currency is None:
        return Decimal("0")
    raw = (
        Decimal(tokens_in) * _to_decimal(verify.judge_price_in)
        + Decimal(tokens_out) * _to_decimal(verify.judge_price_out)
    ) / Decimal(TOKENS_PER_MILLION)
    return raw.quantize(COST_Q8)


def _judge_cost(verify: VerifyConfig, tokens_in: int, tokens_out: int) -> float:
    return float(_judge_cost_decimal(verify, tokens_in, tokens_out))


def _add_decimal_bucket(target: dict[str, Decimal], currency: Any, amount: Any) -> None:
    cur = currency.strip().upper() if isinstance(currency, str) else ""
    if not cur:
        return
    target[cur] = target.get(cur, Decimal("0")) + _to_decimal(amount)


def _add_cost_bucket(target: dict[str, float], currency: Any, amount: Any) -> None:
    cur = currency.strip().upper() if isinstance(currency, str) else ""
    if not cur:
        return
    total = _to_decimal(target.get(cur, 0.0)) + _to_decimal(amount)
    target[cur] = float(total.quantize(COST_Q8))


def _accumulate_record_costs(
    row: dict[str, Any],
    teacher_costs: dict[str, Decimal],
    judge_costs: dict[str, Decimal],
    total_costs: dict[str, Decimal],
    unpriced: set[str],
) -> tuple[int, int, bool, bool]:
    has_unpriced = False
    judge_unverified = False
    row_cur = row.get("currency")
    if isinstance(row_cur, str) and row_cur.strip():
        _add_decimal_bucket(teacher_costs, row_cur, row.get("cost"))
        _add_decimal_bucket(total_costs, row_cur, row.get("cost"))
    elif row.get("unpriced") is True or (
        "currency" in row and row_cur is None and row.get("status") == "ok"
    ):
        has_unpriced = True
        unpriced.add(f"teacher:{row.get('provider') or row.get('teacher_model') or 'unknown'}")
    judge = row.get("judge")
    j_in, j_out = 0, 0
    if isinstance(judge, dict):
        j_in = int(judge.get("tokens_in") or 0)
        j_out = int(judge.get("tokens_out") or 0)
        if judge.get("price_unverified"):
            judge_unverified = True
            has_unpriced = True
            unpriced.add(f"judge:{judge.get('provider') or 'default'}")
        j_cur = judge.get("currency")
        if isinstance(j_cur, str) and j_cur.strip():
            _add_decimal_bucket(judge_costs, j_cur, judge.get("cost"))
            _add_decimal_bucket(total_costs, j_cur, judge.get("cost"))
    return j_in, j_out, has_unpriced, judge_unverified


def _aggregate_costs(
    records: list[dict[str, Any]], *, cfg: TeacherConfig | None = None
) -> dict[str, Any]:
    """按币种用 Decimal 分桶汇总教师与评委真实开销；currency=None 不造假桶。"""
    teacher_dec: dict[str, Decimal] = {}
    judge_dec: dict[str, Decimal] = {}
    total_dec: dict[str, Decimal] = {}
    unpriced: set[str] = set()
    j_in_total = j_out_total = 0
    has_unpriced = bool(cfg and cfg.unpriced)
    judge_unverified = bool(cfg and cfg.verify.judge_enabled and cfg.verify.judge_price_unverified)
    if cfg and cfg.unpriced:
        unpriced.add(f"teacher:{cfg.provider}")
    if judge_unverified and cfg is not None:
        has_unpriced = True
        unpriced.add(f"judge:{cfg.verify.judge_provider or 'default'}")
    for row in records:
        ji, jo, hu, ju = _accumulate_record_costs(
            row, teacher_dec, judge_dec, total_dec, unpriced
        )
        j_in_total += ji
        j_out_total += jo
        has_unpriced = has_unpriced or hu
        judge_unverified = judge_unverified or ju
    teacher_costs = {cur: float(val.quantize(COST_Q8)) for cur, val in teacher_dec.items()}
    judge_costs = {cur: float(val.quantize(COST_Q8)) for cur, val in judge_dec.items()}
    total_costs = {cur: float(val.quantize(COST_Q8)) for cur, val in total_dec.items()}
    if len(total_costs) > 1:
        total, currency = None, MIXED_CURRENCY
    elif len(total_costs) == 1:
        currency, total = next(iter(total_costs.items()))
    elif has_unpriced:
        total, currency = None, UNPRICED_CURRENCY
    else:
        total, currency = 0.0, (cfg.currency if cfg and cfg.currency else "USD")
    return {
        "total": total,
        "currency": currency,
        "costs_by_currency": total_costs,
        "teacher_costs_by_currency": teacher_costs,
        "judge_costs_by_currency": judge_costs,
        "judge_tokens_in": j_in_total,
        "judge_tokens_out": j_out_total,
        "has_unpriced": has_unpriced,
        "judge_price_unverified": judge_unverified,
        "unpriced_currencies": sorted(unpriced),
    }


def _cost_fields(agg: dict[str, Any]) -> dict[str, Any]:
    return {
        "currency": agg["currency"],
        "costs_by_currency": agg["costs_by_currency"],
        "teacher_costs_by_currency": agg["teacher_costs_by_currency"],
        "judge_costs_by_currency": agg["judge_costs_by_currency"],
        "judge_tokens_in": agg["judge_tokens_in"],
        "judge_tokens_out": agg["judge_tokens_out"],
        "has_unpriced": agg["has_unpriced"],
        "judge_price_unverified": agg["judge_price_unverified"],
        "unpriced_currencies": agg["unpriced_currencies"],
    }
