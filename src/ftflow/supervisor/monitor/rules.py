"""诊断信号规则表（05-ops §3.3；REQ-OPS-001）。

只产 findings/告警，不改任何参数、不发任何信号（R1）——参数治理只走
recovery 的白名单路径。输入是 `llamafactory.parse_metric_series` 的行序列
（每行一次 logging step 或一次 eval），输出 RuleAlert 列表；全部纯函数，
同输入同输出。缺失的序列（如 tokens_per_s 尚无解析口径，#18）对应信号
恒「缺」，不误报。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# 窗口与阈值全部具名常量（AGENTS §4 #5），口径见各行注释。
OSC_WINDOW = 8        # 震荡窗口：最近 8 个训练 loss 点
OSC_FLIPS = 4         # 相邻差分方向翻转 ≥4 次 = 来回震荡（05 §3.3 第 1 行）
EVAL_MIN_POINTS = 3   # 过拟合判定至少 3 个 eval 点
EVAL_RISES = 2        # eval loss 连续回升 2 次（3 点单调升）
GRAD_WINDOW = 3       # grad_norm 爆炸看最近 3 点
GRAD_FACTOR = 10      # 且都 > 历史基线（中位数）×10
FLAT_EVAL_POINTS = 6  # eval 平坦判定至少 6 个点
FLAT_TOL = 0.02       # 首尾相对变化 < 2% 视为平坦
VRAM_RATIO = 0.9      # 峰值/总量 > 90% 预警（不等真 OOM，05 §3.3）
TPS_DROP = 0.5        # tokens_per_s 跌破历史中位数一半
NAN_WINDOW = 5        # NaN/Inf 检查看最近 5 个 loss/grad 值


@dataclass(frozen=True)
class RuleAlert:
    rule_id: str
    signal: str      # 05 §3.3 的信号名（loss_swing/overfit/nan_loss/…）
    severity: str    # "error" | "warn"
    message: str
    suggestion: str
    dedup_key: str
    evidence: dict[str, Any] = field(default_factory=dict)


def _format_value(value: Any) -> str:
    """将规则证据值转成可读文本，避免 NaN/Inf 直接进 JSON。"""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.6g}"
    if isinstance(value, list):
        return "[" + ", ".join(_format_value(item) for item in value) + "]"
    return str(value)


def format_evidence(
    alert: RuleAlert, *, path: str = "", line: int = 0
) -> list[dict[str, Any]]:
    """把 RuleAlert.evidence 转为 ADR-0021 §2 统一的 [{path, line, text}] 列表。"""
    line_no = max(0, line)
    if not alert.evidence:
        return [{"path": path, "line": line_no, "text": alert.message}]
    summary = "; ".join(
        f"{key}={_format_value(value)}" for key, value in alert.evidence.items()
    )
    return [{"path": path, "line": line_no, "text": summary}]


def _finite(values: list[float]) -> list[float]:
    return [v for v in values if math.isfinite(v)]


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _series(points: list[dict[str, Any]], key: str) -> list[float]:
    """取某键的数值序列；非有限值（NaN/Inf）原样保留，由各规则自己筛。"""
    values: list[float] = []
    for point in points:
        value = point.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    return values


def _loss_swing(losses: list[float]) -> RuleAlert | None:
    """loss 逐点方向频繁翻转：学习率过大（只告警，lr 在白名单外不自动改）。"""
    window = _finite(losses[-OSC_WINDOW:])
    if len(window) < OSC_WINDOW:
        return None
    directions = [
        (curr > prev) - (curr < prev) for prev, curr in zip(window, window[1:], strict=False)
    ]
    directions = [d for d in directions if d]  # 持平点不构成方向
    flips = sum(
        1 for prev, curr in zip(directions, directions[1:], strict=False) if prev != curr
    )
    if flips < OSC_FLIPS:
        return None
    return RuleAlert(
        rule_id="R-LOSS-SWING",
        signal="loss_swing",
        severity="warn",
        message=f"loss 连续震荡（最近 {OSC_WINDOW} 点方向翻转 {flips} 次）",
        suggestion="学习率可能过大：下调 lr（白名单外，人工改 Spec 后重跑）",
        dedup_key="loss_swing",
        evidence={"window": window},
    )


def _overfit(eval_losses: list[float], train_losses: list[float]) -> RuleAlert | None:
    """eval 连续回升而 train 仍在降：过拟合拐点（提示减 epoch，不自动改）。"""
    window = [v for v in eval_losses if math.isfinite(v)]
    if len(window) < EVAL_MIN_POINTS:
        return None
    last_three = window[-3:]
    rising = all(
        last_three[i + 1] > last_three[i] for i in range(EVAL_RISES)
    )
    if not rising:
        return None
    train_window = _finite(train_losses)
    if train_window and train_window[-1] >= train_window[0]:
        return None  # train 也没在降：更像欠拟合/平台，不算过拟合
    return RuleAlert(
        rule_id="R-OVERFIT",
        signal="eval_rising",
        severity="warn",
        message="eval loss 连续 2 个 eval 点回升而 train loss 仍在降",
        suggestion="过拟合迹象：减 epochs 或补数据（人工评估后改 Spec）",
        dedup_key="eval_rising",
        evidence={"eval_last3": last_three},
    )


def _nan_loss(losses: list[float], grad_norms: list[float]) -> RuleAlert | None:
    """最近窗口出现 NaN/Inf：fp16 溢出或学习率过大。"""
    recent = [v for v in losses[-NAN_WINDOW:] + grad_norms[-NAN_WINDOW:]]
    if any(not math.isfinite(v) for v in recent):
        return RuleAlert(
            rule_id="R-NAN-LOSS",
            signal="loss_nan",
            severity="error",
            message="loss/grad_norm 出现 NaN 或 Inf",
            suggestion="fp16 溢出或 lr 过大：改 bf16 或下调 lr（白名单外，人工改）",
            dedup_key="loss_nan",
            evidence={"recent": recent[-NAN_WINDOW:]},
        )
    return None


def _grad_explosion(grad_norms: list[float]) -> RuleAlert | None:
    """最近 GRAD_WINDOW 点都超过历史中位数 ×GRAD_FACTOR：梯度爆炸。"""
    values = _finite(grad_norms)
    if len(values) < GRAD_WINDOW + 1:
        return None
    baseline = _median(values[:-GRAD_WINDOW])
    if baseline <= 0:
        return None
    recent = values[-GRAD_WINDOW:]
    if all(v > GRAD_FACTOR * baseline for v in recent):
        return RuleAlert(
            rule_id="R-GRAD-NORM",
            signal="grad_explosion",
            severity="error",
            message=f"grad_norm 持续 > 基线 ×{GRAD_FACTOR}（基线 {baseline:.4g}）",
            suggestion="梯度爆炸：开/检查 grad clip（默认 1.0），必要时降 lr",
            dedup_key="grad_explosion",
            evidence={"baseline": baseline, "recent": recent},
        )
    return None


def _eval_flat(eval_losses: list[float]) -> RuleAlert | None:
    """eval 长期不动：数据量不足或任务过易（建议回数据阶段）。"""
    window = [v for v in eval_losses if math.isfinite(v)]
    if len(window) < FLAT_EVAL_POINTS:
        return None
    first, last = window[0], window[-1]
    if abs(last - first) / max(abs(first), 1e-9) < FLAT_TOL:
        return RuleAlert(
            rule_id="R-EVAL-FLAT",
            signal="eval_flat",
            severity="warn",
            message=f"eval loss {FLAT_EVAL_POINTS} 点首尾变化 < {FLAT_TOL:.0%}",
            suggestion="数据量不足或任务过易：回数据阶段补数据（数据 Agent）",
            dedup_key="eval_flat",
            evidence={"first": first, "last": last},
        )
    return None


def _vram_premark(peak: float | None, total: float | None) -> RuleAlert | None:
    """显存峰值 > 总量 90%：OOM 前兆预警（不等真 OOM）。"""
    if peak is None or total is None or total <= 0:
        return None
    if peak / total > VRAM_RATIO:
        return RuleAlert(
            rule_id="R-VRAM-PRE",
            signal="vram_pressure",
            severity="warn",
            message=f"显存峰值 {peak:.0f} MiB > 总量 {total:.0f} MiB 的 {VRAM_RATIO:.0%}",
            suggestion="OOM 前兆：若再 OOM 由白名单自愈（batch/accum/cutoff）接管",
            dedup_key="vram_pressure",
            evidence={"peak_mib": peak, "total_mib": total},
        )
    return None


def _tps_drop(tokens_per_s: list[float]) -> RuleAlert | None:
    """步速跌破历史中位数一半：环境降速（共享卡/磁盘满），只提示。"""
    values = _finite(tokens_per_s)
    if len(values) < 3:
        return None  # #18：tokens_per_s 解析口径未实测，缺数据恒「缺」
    baseline = _median(values[:-1])
    if baseline > 0 and values[-1] < TPS_DROP * baseline:
        return RuleAlert(
            rule_id="R-TPS-DROP",
            signal="tokens_drop",
            severity="warn",
            message=f"tokens/s 跌至 {values[-1]:.0f}（基线 {baseline:.0f}）",
            suggestion="环境降速：检查共享卡/磁盘剩余（只提示，无自动动作）",
            dedup_key="tokens_drop",
            evidence={"baseline": baseline, "last": values[-1]},
        )
    return None


def evaluate(
    points: list[dict[str, Any]],
    *,
    vram_peak_mib: float | None = None,
    vram_total_mib: float | None = None,
) -> list[RuleAlert]:
    """规则表入口：指标行序列 → 告警列表（05 §3.3 七行，顺序即优先级）。"""
    losses = _series(points, "loss")
    eval_losses = _series(points, "eval_loss")
    grad_norms = _series(points, "grad_norm")
    tokens = _series(points, "tokens_per_s")
    alerts: list[RuleAlert] = []
    for alert in (
        _nan_loss(losses, grad_norms),
        _loss_swing(losses),
        _overfit(eval_losses, losses),
        _eval_flat(eval_losses),
        _grad_explosion(grad_norms),
        _vram_premark(vram_peak_mib, vram_total_mib),
        _tps_drop(tokens),
    ):
        if alert is not None:
            alerts.append(alert)
    return alerts
