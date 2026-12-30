"""自愈 OOM 检测与修复规划子模块（纯逻辑，无副作用）。

从 supervisor/recovery.py 拆出以降低单模块体积；严禁反向 import recovery
（AGENTS.md §5.2，零延迟 import）。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ftflow.core import hardware, models, selector

# 白名单的边界：再往下就不是「自救」，得人工决定。
MIN_BATCH_SIZE = 1
MAX_GRAD_ACCUM = 1024
MIN_CUTOFF_LEN = 256
# MIN_CUTOFF_LEN (256) 仅限制自动自愈；人工审批越界方案允许压到 128。
MIN_OUT_OF_WHITELIST_CUTOFF_LEN = 128
MAX_CUTOFF_LEN = 4096
MIN_LORA_RANK = 4
MIN_LORA_ALPHA = 8
DEFAULT_LORA_RANK = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_LORA_TARGET_MODULES = "all_linear"

# OOM 的常见说法；命中才算 OOM，不靠猜退出码。
OOM_PATTERNS = (
    "out of memory",
    "outofmemoryerror",
    "cuda oom",
    "oom-killer",
    "oom killer",
    "memoryerror",
    "cannot allocate memory",
    "cublas_status_alloc_failed",
)
EVIDENCE_LINES = 5
MAX_EVIDENCE_CHARS = 200
ERROR_REPORT_FILE = "error.json"


@dataclass(frozen=True)
class PlanContext:
    """越界规划上下文（保持 plan_fix / exhausted_plan <= 5 参数）。"""

    model_id: str | None = None
    model_source: str | None = None
    modality: Literal["text", "vision"] | None = None
    profile: hardware.HardwareProfile | None = None
    root: Path | None = None


@dataclass(frozen=True)
class Fix:
    """一次自愈修复：改哪个字段、从多少到多少、为什么。"""

    field: str
    before: int | float | str
    after: int | float | str
    reason: str


@dataclass(frozen=True)
class RecoveryOption:
    """越界自愈候选方案：供人工审批选择后整体应用。"""

    id: str
    label: str
    description: str
    fixes: tuple[Fix, ...]
    requires_new_run: bool = True
    download_gb: float | None = None
    cached: bool | None = None


@dataclass(frozen=True)
class ApprovalDecision:
    """自愈审批决策：是否批准、操作者与可选方案 ID。"""

    approved: bool
    actor: str = "human"
    option_id: str | None = None


@dataclass(frozen=True)
class Plan:
    """自愈计划：有修复就照做；只剩人工手段就停下等审批。"""

    fixes: tuple[Fix, ...]
    requires_approval: bool
    reason: str
    evidence: tuple[str, ...] = ()
    options: tuple[RecoveryOption, ...] = ()


def fix_to_dict(fix: Fix) -> dict[str, Any]:
    """序列化单条 Fix，供 recovery.json 与信号流复用。"""
    return {
        "field": fix.field,
        "before": fix.before,
        "after": fix.after,
        "reason": fix.reason,
    }


def option_to_dict(option: RecoveryOption) -> dict[str, Any]:
    """序列化单条 RecoveryOption，供 recovery.json 与信号流复用。"""
    payload: dict[str, Any] = {
        "id": option.id,
        "label": option.label,
        "description": option.description,
        "fixes": [fix_to_dict(fix) for fix in option.fixes],
        "requires_new_run": option.requires_new_run,
    }
    if option.download_gb is not None:
        payload["download_gb"] = option.download_gb
    if option.cached is not None:
        payload["cached"] = option.cached
    return payload


def _is_strict_int(value: Any) -> bool:
    """排除 bool（Python 中 bool 是 int 子类，YAML yes/on 也会变 bool）。"""
    return not isinstance(value, bool) and isinstance(value, int)


def _as_int(value: Any, fallback: int) -> int:
    """读整数超参；bool 或读不出来就用默认值，不猜。"""
    if isinstance(value, bool):
        return fallback
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def detect_oom(log_text: str) -> list[str]:
    """日志里的 OOM 证据行；没有证据就不当 OOM（结论要有证据）。"""
    hits: list[str] = []
    for line in log_text.splitlines():
        low = line.lower()
        if any(pattern in low for pattern in OOM_PATTERNS):
            hits.append(line.strip()[:MAX_EVIDENCE_CHARS])
    return hits[:EVIDENCE_LINES]


def detect_oom_from_error_report(
    run_dir: Path | None,
    *,
    detect_oom_fn: Callable[[str], list[str]] = detect_oom,
) -> list[str]:
    """从既有或远端回传的 error.json 读取 OOM 证据行。"""
    if run_dir is None:
        return []
    path = run_dir / ERROR_REPORT_FILE
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []
    hits: list[str] = []
    code = payload.get("code")
    message = payload.get("message")
    if isinstance(code, str) and code.upper() == "OOM":
        if isinstance(message, str) and message.strip():
            hits.append(message.strip()[:MAX_EVIDENCE_CHARS])
        else:
            hits.append("error.json: code=OOM")
    if isinstance(message, str):
        hits.extend(detect_oom_fn(message))
    log_tail = payload.get("log_tail")
    if isinstance(log_tail, str):
        hits.extend(detect_oom_fn(log_tail))
    return list(dict.fromkeys(hits))[:EVIDENCE_LINES]


def _whitelist_fixes(batch: int, accum: int, cutoff: int) -> list[Fix]:
    """计算白名单内的自动自愈修复。"""
    fixes: list[Fix] = []
    if batch > MIN_BATCH_SIZE:
        fixes.append(
            Fix(
                "batch_size",
                batch,
                max(MIN_BATCH_SIZE, batch // 2),
                "batch_size 减半，压低显存峰值",
            )
        )
        if accum < MAX_GRAD_ACCUM:
            # 翻倍不能越过白名单上限：600 -> 1024，而不是 1200。
            fixes.append(
                Fix(
                    "grad_accum",
                    accum,
                    min(accum * 2, MAX_GRAD_ACCUM),
                    "grad_accum 翻倍（不超过上限），等效 batch 保持不变",
                )
            )
        if cutoff > MAX_CUTOFF_LEN:
            fixes.append(Fix("cutoff_len", cutoff, MAX_CUTOFF_LEN, "cutoff_len 降到平台上限内"))
        return fixes
    # batch_size 已是最小值：空翻倍 grad_accum 不降显存峰值，改为压缩 cutoff_len。
    if cutoff > MAX_CUTOFF_LEN:
        fixes.append(Fix("cutoff_len", cutoff, MAX_CUTOFF_LEN, "cutoff_len 降到平台上限内"))
    elif cutoff > MIN_CUTOFF_LEN:
        fixes.append(
            Fix(
                "cutoff_len",
                cutoff,
                max(MIN_CUTOFF_LEN, cutoff // 2),
                "batch_size 已最小，cutoff_len 减半压低显存峰值",
            )
        )
    return fixes


def _method_option(method: Any, *, accelerator: str | None = None) -> RecoveryOption | None:
    """方法降级选项：full -> lora 或 lora -> qlora（MPS 禁 qlora）。"""
    if method == "full":
        return RecoveryOption(
            id="method_lora",
            label="降级为 LoRA 微调",
            description="将训练方法从 full 改为 lora，显著降低显存占用",
            fixes=(Fix("method", "full", "lora", "full 全参显存超限，人工审批后改为 lora"),),
        )
    if method == "lora":
        if accelerator == "mps":
            return None
        return RecoveryOption(
            id="method_qlora",
            label="降级为 QLoRA 4-bit",
            description="将训练方法从 lora 改为 qlora（4-bit 量化基座），显著降低显存占用",
            fixes=(Fix("method", "lora", "qlora", "lora 显存超限，人工审批后改为 qlora"),),
        )
    return None


def _lora_rank_option(step_ctx: dict[str, Any]) -> RecoveryOption | None:
    """LoRA/QLoRA 下按比例减半 rank/alpha（下限 rank>=4，alpha>=8）。"""
    if step_ctx.get("method") not in ("lora", "qlora"):
        return None
    raw_lora = step_ctx.get("lora")
    lora_cfg = raw_lora if isinstance(raw_lora, dict) else {}
    rank = _as_int(lora_cfg.get("rank"), DEFAULT_LORA_RANK)
    alpha = _as_int(lora_cfg.get("alpha"), DEFAULT_LORA_ALPHA)
    if rank <= MIN_LORA_RANK:
        return None
    new_rank = max(MIN_LORA_RANK, rank // 2)
    new_alpha = min(alpha, max(MIN_LORA_ALPHA, round(alpha * new_rank / rank)))
    fixes = [Fix("lora.rank", rank, new_rank, "人工审批后将 LoRA rank 减半以降低显存")]
    if new_alpha != alpha:
        fixes.append(Fix("lora.alpha", alpha, new_alpha, "按 rank 比例同步调整 LoRA alpha"))
    return RecoveryOption(
        id="halve_lora_rank",
        label=f"LoRA rank 减半（{rank}→{new_rank}）",
        description="降低可训练适配器参数规模，适度减少显存占用",
        fixes=tuple(fixes),
    )


def _model_vram_fits(
    candidate: selector.CatalogModel, profile: hardware.HardwareProfile | None
) -> bool:
    if profile is None:
        return True
    budget = selector.budget_gb(profile)
    if budget is None:
        return True
    min_method = "lora" if profile.accelerator == "mps" else "qlora"
    opts = selector.VramOptions(modality=candidate.modality)
    return selector.estimate_vram_gb(candidate.params_b, min_method, options=opts) <= budget


def _lookup_catalog_entry(model_id: str) -> selector.CatalogModel | None:
    """按 id 或 hf_id 查五系列目录条目；未收录返回 None。"""
    for item in selector.MODEL_CATALOG:
        if item.id == model_id or item.hf_id == model_id:
            return item
    return None


def _switch_model_fixes(
    current_id: str, current_source: str, candidate: selector.CatalogModel
) -> tuple[Fix, ...] | None:
    target_id = (candidate.hf_id or candidate.id) if current_source == "hf" else candidate.id
    reason = f"人工审批后切换更小基座 {target_id}（{candidate.params_b:g}B）以降低显存"
    if current_source == "hf":
        return (Fix("model.id", current_id, target_id, reason),)
    if current_source == "local":
        return (
            Fix(
                "model.source",
                "local",
                "modelscope",
                "从本地路径切换至模型目录，来源改为 modelscope",
            ),
            Fix("model.id", current_id, candidate.id, reason),
        )
    if current_source == "modelscope":
        return (Fix("model.id", current_id, candidate.id, reason),)
    return None


def _switch_cache_info(
    candidate: selector.CatalogModel, root: Path | None
) -> tuple[bool | None, float | None, str]:
    cached: bool | None = None
    download_gb: float | None = candidate.download_gb
    if root is not None:
        cached = models.is_model_cached(root, candidate.id, hf_id=candidate.hf_id)
        download_gb = 0.0 if cached else candidate.download_gb
    note = (
        "已本地缓存，无需下载"
        if cached is True
        else f"预计需下载约 {candidate.download_gb:g} GB（不会自动下载）"
    )
    return cached, download_gb, note


def _resolve_modality(
    ctx: PlanContext, current_entry: selector.CatalogModel | None
) -> Literal["text", "vision"]:
    """已收录模型以目录模态为准（防默认 text 覆盖视觉基座）；未收录时按 Spec/回退 text。"""
    if current_entry is not None:
        return current_entry.modality
    return "vision" if ctx.modality == "vision" else "text"


def _select_smaller_candidate(
    current_model_id: str,
    current_entry: selector.CatalogModel | None,
    ctx: PlanContext,
) -> tuple[selector.CatalogModel, float] | None:
    current_params = (
        current_entry.params_b
        if current_entry is not None
        else selector.params_b_of(current_model_id)
    )
    current_series = current_entry.series if current_entry is not None else None
    current_modality = _resolve_modality(ctx, current_entry)
    candidates = [
        item
        for item in selector.MODEL_CATALOG
        if item.modality == current_modality
        and item.params_b < current_params
        and _model_vram_fits(item, ctx.profile)
    ]
    if not candidates:
        return None
    candidate = max(
        candidates,
        key=lambda item: (
            item.params_b,
            1 if current_series is not None and item.series == current_series else 0,
            item.chinese_score,
        ),
    )
    return candidate, current_params


def _switch_model_option(
    current_model_id: str | None, *, context: PlanContext | None = None
) -> RecoveryOption | None:
    """从五系列目录挑选同模态、严格更小且满足硬件预算的最大模型；不自动下载。"""
    if not current_model_id or not current_model_id.strip():
        return None
    ctx = context or PlanContext()
    source = (ctx.model_source or "modelscope").strip() or "modelscope"
    current_entry = _lookup_catalog_entry(current_model_id)
    selected = _select_smaller_candidate(current_model_id, current_entry, ctx)
    if selected is None:
        return None
    candidate, current_params = selected
    fixes = _switch_model_fixes(current_model_id, source, candidate)
    if fixes is None:
        return None
    display_id = (candidate.hf_id or candidate.id) if source == "hf" else candidate.id
    cached, download_gb, cache_note = _switch_cache_info(candidate, ctx.root)
    baseline_note = (
        ""
        if current_entry is not None
        else f"；未收录自定义模型，按估算基准 {current_params:g}B 筛选更小模型"
    )
    desc = f"降低模型参数规模，{cache_note}；须新建 exp-NNN+1 运行（R8/R9）{baseline_note}"
    return RecoveryOption(
        id="switch_model",
        label=f"切换更小基座（{display_id}，{candidate.params_b:g}B）",
        description=desc,
        fixes=fixes,
        requires_new_run=True,
        download_gb=download_gb,
        cached=cached,
    )


def _out_of_whitelist_options(
    cutoff: int,
    step_context: dict[str, Any] | None,
    *,
    context: PlanContext | None = None,
) -> tuple[RecoveryOption, ...]:
    """按显存收益排序生成越界候选方案：方法 → LoRA rank → 精度 → cutoff → 换模型。"""
    ctx = step_context if isinstance(step_context, dict) else {}
    accel = context.profile.accelerator if (context and context.profile) else None
    options: list[RecoveryOption] = []
    method_opt = _method_option(ctx.get("method"), accelerator=accel)
    if method_opt is not None:
        options.append(method_opt)
    lora_opt = _lora_rank_option(ctx)
    if lora_opt is not None:
        options.append(lora_opt)
    if ctx.get("precision") == "bf16":
        options.append(
            RecoveryOption(
                id="precision_fp16",
                label="精度改为 fp16",
                description="将训练精度从 bf16 改为 fp16（两者互斥）",
                fixes=(Fix("precision", "bf16", "fp16", "人工审批后将精度从 bf16 改为 fp16"),),
            )
        )
    if cutoff > MIN_OUT_OF_WHITELIST_CUTOFF_LEN:
        new_cutoff = max(MIN_OUT_OF_WHITELIST_CUTOFF_LEN, cutoff // 2)
        options.append(
            RecoveryOption(
                id="reduce_cutoff",
                label=f"上下文长度降至 {new_cutoff}",
                description=(
                    f"超出自动自愈下限（{MIN_CUTOFF_LEN}），进一步压缩 cutoff_len 以换取显存余量"
                ),
                fixes=(
                    Fix(
                        "cutoff_len",
                        cutoff,
                        new_cutoff,
                        "超出自动自愈下限，人工审批后进一步压缩 cutoff_len",
                    ),
                ),
            )
        )
    switch_opt = _switch_model_option(context.model_id if context else None, context=context)
    if switch_opt is not None:
        options.append(switch_opt)
    return tuple(options)


def exhausted_plan(
    hyper: dict[str, Any],
    options: dict[str, Any],
    evidence: list[str],
    *,
    step_context: dict[str, Any] | None = None,
    context: PlanContext | None = None,
) -> Plan:
    """始终生成停下等人工审批的计划及排序后的越界候选方案。"""
    del hyper
    cutoff = _as_int(options.get("cutoff_len"), 1024)
    ranked = _out_of_whitelist_options(cutoff, step_context, context=context)
    default_fixes = ranked[0].fixes if ranked else ()
    return Plan(
        default_fixes,
        True,
        "白名单内的手段已用尽或已达自动自愈上限；"
        "继续救要改方法/精度/模型，超出白名单，需要人工审批",
        tuple(evidence),
        ranked,
    )


def plan_fix(
    hyper: dict[str, Any],
    options: dict[str, Any],
    evidence: list[str],
    *,
    step_context: dict[str, Any] | None = None,
    context: PlanContext | None = None,
) -> Plan:
    """白名单内的修复计划；没得改了就产出排序后的越界选项并等待人工审批。"""
    batch = _as_int(hyper.get("batch_size"), 1)
    accum = _as_int(hyper.get("grad_accum"), 8)
    cutoff = _as_int(options.get("cutoff_len"), 1024)
    fixes = _whitelist_fixes(batch, accum, cutoff)
    if fixes:
        return Plan(tuple(fixes), False, "白名单内自愈", tuple(evidence))
    return exhausted_plan(hyper, options, evidence, step_context=step_context, context=context)
