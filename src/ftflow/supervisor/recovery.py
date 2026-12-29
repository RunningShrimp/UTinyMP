"""失败后的自愈：白名单内改超参，越界就停下等审批（PRD US-MGR-003）。

白名单（AGENTS §3.5 #5）：
- `batch_size` 减半（最小 1）
- `grad_accum` 翻倍（保持等效 batch 不变）
- `cutoff_len` 降到平台上限内

方法、精度、模型、步数、学习率都不在白名单里：真要动它们才能救回来时，
停下等人工审批，退出码 6，不擅自改（AGENTS §2.6 R4）。

每次改动都写 before/after 与理由，落在 `recovery.json` 与任务事件里；
Spec 是唯一事实源，配方是它的渲染物，两边都要跟着改（AGENTS §3.2 #1）。

修复计划的依据是 Spec 里的超参；配方按行改那三个键（不整份重渲染，
手改过的内容不丢，AGENTS §3.6），所以重启用的配方与 Spec 一致。
改完逐份回读校验，任一不对就整体回滚（含先落盘的 Spec）并抛 FtwError，
交给上层失败/审批路径，不留下半改状态。
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from ftflow.core import generator, hardware, jobs, lifecycle, models, runner, selector

# EXIT_APPROVAL 本模块不直接用：worker.py 按 recovery.EXIT_APPROVAL 取「停下等审批」
# 的退出码，模块属性必须继续存在（worker.py 不在本模块改动范围）。
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, FtwError  # noqa: F401
from ftflow.core.spec import validate_mapping
from ftflow.supervisor import monitor

SPEC_PATH = "project.yaml"
RECOVERY_FILE = "recovery.json"
MAX_OOM_HEALS = 2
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
LOG_TAIL_LINES = 120
ERROR_REPORT_FILE = "error.json"
# Spec 字段 → 配方字段：复用 generator.SPEC_PARAM_MAP，单一事实源避免双份维护。
_WHITELIST_POINTERS: dict[str, str] = {
    "batch_size": "/training/hyperparameters/batch_size",
    "grad_accum": "/training/hyperparameters/grad_accum",
    "cutoff_len": "/training/backend_options/cutoff_len",
}
RECIPE_KEYS: dict[str, str] = {
    field: generator.SPEC_PARAM_MAP[pointer]
    for field, pointer in _WHITELIST_POINTERS.items()
}
_INT_FIX_FIELDS = frozenset({"batch_size", "grad_accum", "cutoff_len", "lora.rank", "lora.alpha"})
_VALID_METHODS = frozenset({"full", "lora", "qlora"})
_VALID_PRECISIONS = frozenset({"bf16", "fp16"})
_VALID_MODEL_SOURCES = frozenset({"local", "modelscope", "hf"})
_SWITCH_TARGET_SOURCES = frozenset({"modelscope", "hf"})
_DECISION_ACTIONS = frozenset({"heal_approved", "heal_rejected"})
# 仅可选的扩展配方键允许在缺失时追加；核心必填键缺失时必须走回读校验回滚。
_INSERTABLE_RECIPE_KEYS = frozenset({
    "fp16",
    "bf16",
    "quantization_bit",
    "lora_rank",
    "lora_alpha",
    "lora_target",
})
RecipeValue = int | float | str | bool | None
# 块标量宿主行：`note: |` / `note: >-` / `note: |2` / `note: |-2` 这类
# （缩进指示与 chomping 两个先后顺序都是合法 YAML）；其后缩进更深的行是文本。
_BLOCK_SCALAR = re.compile(r"^(\s*)([^:#\s][^:]*):\s*[|>](?:[0-9][+-]?|[+-][0-9]?)?\s*(?:#.*)?$")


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


def detect_oom_from_error_report(run_dir: Path | None) -> list[str]:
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
        hits.extend(detect_oom(message))
    log_tail = payload.get("log_tail")
    if isinstance(log_tail, str):
        hits.extend(detect_oom(log_tail))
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


def _read_spec(project_dir: Path) -> dict[str, Any]:
    """读 project.yaml 的原始映射：保留原样结构，只动超参。"""
    path = project_dir / SPEC_PATH
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"读取 {SPEC_PATH} 失败：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(raw, dict):
        raise FtwError(f"{SPEC_PATH} 顶层必须是映射", code=EXIT_CONFIG)
    return raw


def read_recovery_context(
    project_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """一次读取 Spec 返回 (hyperparameters, backend_options, steps[0])。"""
    raw = _read_spec(project_dir)
    training = raw.get("training")
    if not isinstance(training, dict):
        return {}, {}, None
    hyper = training.get("hyperparameters")
    options = training.get("backend_options")
    steps = training.get("steps")
    step = steps[0] if isinstance(steps, list) and steps and isinstance(steps[0], dict) else None
    return (
        hyper if isinstance(hyper, dict) else {},
        options if isinstance(options, dict) else {},
        step,
    )


def read_plan_context(
    project_dir: Path,
    *,
    root: Path | None = None,
    profile: hardware.HardwareProfile | None = None,
) -> PlanContext:
    """从 project.yaml 读取模型 ID、来源与模态，构造越界规划上下文。"""
    raw = _read_spec(project_dir)
    model = raw.get("model")
    if not isinstance(model, dict):
        return PlanContext(profile=profile, root=root)
    raw_id = model.get("id")
    raw_src = model.get("source")
    raw_modality = model.get("modality")
    modality: Literal["text", "vision"] | None = None
    if raw_modality == "vision":
        modality = "vision"
    elif raw_modality == "text":
        modality = "text"
    return PlanContext(
        model_id=raw_id if isinstance(raw_id, str) else None,
        model_source=raw_src if isinstance(raw_src, str) else None,
        modality=modality,
        profile=profile,
        root=root,
    )


def read_training_params(project_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """读训练超参与引擎私有参数：(hyperparameters, backend_options)。"""
    hyper, options, _ = read_recovery_context(project_dir)
    return hyper, options


def read_step_context(project_dir: Path) -> dict[str, Any] | None:
    """读 training.steps[0] 作为越界自愈方案上下文；缺失返回 None。"""
    _, _, step = read_recovery_context(project_dir)
    return step


def _format_recipe_scalar(value: int | float | str | bool) -> str:
    """渲染配方标量：bool 用小写 YAML，安全裸串原样写，其余 JSON 双引号转义。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if generator.PLAIN_SCALAR.match(value):
        return value
    return json.dumps(value, ensure_ascii=False)


def _patch_recipe_line(line: str, values: dict[str, RecipeValue]) -> tuple[str | None, str | None]:
    """按行判定并替换/删除单个配方键；命中返回 (matched_key, replacement)，否则 (None, line)。"""
    key = line.split(":", 1)[0].strip()
    if key not in values:
        return None, line
    new_val = values[key]
    if new_val is None:
        return key, None
    rendered = _format_recipe_scalar(new_val)
    tail = line.split(":", 1)[1]
    if "#" in tail:
        hash_index = tail.index("#")
        comment = tail[hash_index:]
        prefix = tail[:hash_index]
        sep = " " if prefix and prefix[-1].isspace() else ""
        return key, f"{key}: {rendered}{sep}{comment}"
    return key, f"{key}: {rendered}"


def _patch_recipe_text(text: str, values: dict[str, RecipeValue]) -> str:
    """按行改配方里的目标键（保留注释与手改内容，AGENTS §3.6）。

    块标量（`note: |`）内部与列表项（`- key: v`）里的同名键不改动；
    仅 `_INSERTABLE_RECIPE_KEYS` 中的可选扩展键在缺失且非 None 时追加。
    锚点悬空与贴死注释由写后回读校验 `_assert_recipe_values` 捕获并整体回滚。
    """
    out: list[str] = []
    seen: set[str] = set()
    block_indent: int | None = None
    for line in text.splitlines():
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if block_indent is not None:
            if not stripped or indent > block_indent:
                out.append(line)
                continue
            block_indent = None
        matched_key, replacement = _patch_recipe_line(line, values)
        if matched_key is not None:
            seen.add(matched_key)
            if replacement is not None:
                out.append(replacement)
            continue
        out.append(line)
        marker = _BLOCK_SCALAR.match(line)
        if marker is not None:
            block_indent = len(marker.group(1))
    for key, val in values.items():
        if key not in seen and key in _INSERTABLE_RECIPE_KEYS and val is not None:
            out.append(f"{key}: {_format_recipe_scalar(val)}")
    return "\n".join(out) + "\n"


def _lora_recipe_entries(step_lora: dict[str, Any]) -> dict[str, RecipeValue]:
    """把 Spec 的 lora 配置展开为配方键（lora_rank/lora_alpha/lora_target）。"""
    rank = step_lora.get("rank", DEFAULT_LORA_RANK)
    alpha = step_lora.get("alpha", DEFAULT_LORA_ALPHA)
    if not _is_strict_int(rank) or not _is_strict_int(alpha):
        raise FtwError(
            f"lora.rank/alpha 必须是整数，实际 rank={rank!r}, alpha={alpha!r}",
            code=EXIT_CONFIG,
        )
    target_modules = str(step_lora.get("target_modules", DEFAULT_LORA_TARGET_MODULES))
    if target_modules == DEFAULT_LORA_TARGET_MODULES:
        target = "all"
    elif target_modules in generator.TARGET_MODULES:
        target = ", ".join(generator.TARGET_MODULES[target_modules])
    else:
        raise FtwError(f"不支持的 lora.target_modules：{target_modules!r}", code=EXIT_CONFIG)
    return {"lora_rank": rank, "lora_alpha": alpha, "lora_target": target}


def _recipe_values(
    applied: list[dict[str, Any]], raw: dict[str, Any] | None = None
) -> dict[str, RecipeValue]:
    """applied 记录 → 配方键目标值映射（None 表示删除该键）。"""
    values: dict[str, RecipeValue] = {}
    for item in applied:
        field = str(item["field"])
        after = item["after"]
        if field in RECIPE_KEYS:
            if not _is_strict_int(after):
                raise FtwError(f"{field} 的新值必须是整数，实际 {after!r}", code=EXIT_CONFIG)
            values[RECIPE_KEYS[field]] = after
        elif field == "precision":
            if after == "fp16":
                values["bf16"] = None
                values["fp16"] = True
            elif after == "bf16":
                values["fp16"] = None
                values["bf16"] = True
        elif field == "method":
            ft_type, quant_bit = generator.recipe_method(str(after))
            values["finetuning_type"] = ft_type
            values["quantization_bit"] = quant_bit
            if ft_type == "full":
                values["lora_rank"] = None
                values["lora_alpha"] = None
                values["lora_target"] = None
            elif item.get("before") == "full" and isinstance(raw, dict):
                training = raw.get("training")
                if isinstance(training, dict):
                    step = _ensure_primary_step(training)
                    values.update(_lora_recipe_entries(_ensure_lora_dict(step)))
        elif field in ("lora.rank", "lora.alpha"):
            if not _is_strict_int(after):
                raise FtwError(f"{field} 的新值必须是整数，实际 {after!r}", code=EXIT_CONFIG)
            values["lora_rank" if field == "lora.rank" else "lora_alpha"] = after
        elif field == "model.id":
            if not isinstance(after, str) or not models.is_safe_hub_id(after):
                raise FtwError(f"model.id 新值不合法：{after!r}", code=EXIT_CONFIG)
            values["model_name_or_path"] = after
    return values


def _matches_recipe_value(key: str, expected: RecipeValue, actual: Any) -> bool:
    """按字段语义严格比对回读值（防止 bool 伪装 int 或错删/错写）。"""
    if expected is None:
        return actual is None
    if key in ("bf16", "fp16") or isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if key in ("finetuning_type", "lora_target") or isinstance(expected, str):
        return isinstance(actual, str) and actual == expected
    return _is_strict_int(actual) and actual == expected


def _assert_recipe_values(path: Path, values: dict[str, RecipeValue]) -> None:
    """回读校验：目标键必须落上预期类型与值；不对就带证据行报错（回滚由调用方做）。"""
    text = path.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise FtwError(f"配方 {path.name} 改完后解析失败，已回滚：{exc}") from exc
    if not isinstance(parsed, dict):
        raise FtwError(f"配方 {path.name} 改完后顶层不是映射，已回滚")
    for key, expected in values.items():
        actual = parsed.get(key)
        if not _matches_recipe_value(key, expected, actual):
            evidence = next(
                (line for line in text.splitlines() if line.split(":", 1)[0].strip() == key),
                "",
            )
            raise FtwError(
                f"配方 {path.name} 的 {key} 改完后不是预期的 {expected}"
                f"（实际 {actual!r}），已回滚；证据行：{evidence.strip()}"
            )


def _patch_recipes(
    project_dir: Path,
    run_dir: Path | None,
    values: dict[str, RecipeValue],
    *,
    preserve_run_recipe: bool = False,
) -> None:
    """patch 全部配方文件并逐份回读校验；任一不对就把所有配方写回原文再抛错。

    配方是 Spec 的渲染物：半改状态比不改更危险，要么全改要么全不改；
    requires_new_run=True 时保留旧失败运行的 run_dir/recipe.yaml 原文作为取证（AGENTS §6.7 #6）。
    """
    targets = [
        project_dir / generator.RECIPE_PATH,
        project_dir / generator.TRAIN_RECIPE_PATH,
    ]
    if run_dir is not None and not preserve_run_recipe:
        targets.append(run_dir / "recipe.yaml")
    originals = {p: p.read_text(encoding="utf-8") for p in targets if p.is_file()}
    try:
        for path, before in originals.items():
            path.write_text(_patch_recipe_text(before, values), encoding="utf-8")
        for path in originals:
            _assert_recipe_values(path, values)
    except BaseException:
        for path, before in originals.items():
            try:
                path.write_text(before, encoding="utf-8")
            except OSError:
                pass
        raise


def _text_or_none(path: Path) -> str | None:
    """读文件原文；读不到（不存在等）返回 None。"""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _atomic_write(path: Path, text: str) -> None:
    """临时文件 + replace：崩溃时要么旧文件、要么新文件，不留半截。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _restore_text(path: Path, text: str | None) -> None:
    """把文件恢复为原文；原文不存在就删掉（恢复到改之前的样子）。"""
    if text is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(text, encoding="utf-8")


def _validate_model_id_fix(
    before: Any, after: Any, *, allow_local_before: bool
) -> None:
    if not isinstance(before, str) or not before.strip():
        raise FtwError(f"自愈字段 model.id.before 非法：{before!r}", code=EXIT_CONFIG)
    if not allow_local_before and not models.is_safe_hub_id(before):
        raise FtwError(f"自愈字段 model.id.before 非安全 Hub ID：{before!r}", code=EXIT_CONFIG)
    if not isinstance(after, str) or not models.is_safe_hub_id(after):
        raise FtwError(f"自愈字段 model.id.after 非安全 Hub ID：{after!r}", code=EXIT_CONFIG)


def _validate_fix(
    field: str,
    before: Any,
    after: Any,
    reason: str,
    *,
    allow_local_before: bool = False,
) -> Fix:
    """按字段校验 Fix 类型（拒绝 bool 伪装 int、非法枚举与不安全 Hub ID）。"""
    if field in _INT_FIX_FIELDS:
        if not _is_strict_int(before) or before < 0:
            raise FtwError(
                f"自愈字段 {field}.before 必须是非负整数，实际 {before!r}", code=EXIT_CONFIG
            )
        if not _is_strict_int(after) or after < 1:
            raise FtwError(
                f"自愈字段 {field}.after 必须是正整数，实际 {after!r}", code=EXIT_CONFIG
            )
    elif field == "method":
        if not isinstance(before, str) or before not in _VALID_METHODS:
            raise FtwError(f"自愈字段 method.before 非法：{before!r}", code=EXIT_CONFIG)
        if not isinstance(after, str) or after not in _VALID_METHODS:
            raise FtwError(f"自愈字段 method.after 非法：{after!r}", code=EXIT_CONFIG)
    elif field == "precision":
        if not isinstance(before, str) or before not in _VALID_PRECISIONS:
            raise FtwError(f"自愈字段 precision.before 非法：{before!r}", code=EXIT_CONFIG)
        if not isinstance(after, str) or after not in _VALID_PRECISIONS:
            raise FtwError(f"自愈字段 precision.after 非法：{after!r}", code=EXIT_CONFIG)
    elif field == "model.id":
        _validate_model_id_fix(before, after, allow_local_before=allow_local_before)
    elif field == "model.source":
        if not isinstance(before, str) or before not in _VALID_MODEL_SOURCES:
            raise FtwError(f"自愈字段 model.source.before 非法：{before!r}", code=EXIT_CONFIG)
        if not isinstance(after, str) or after not in _SWITCH_TARGET_SOURCES:
            raise FtwError(f"自愈字段 model.source.after 非法：{after!r}", code=EXIT_CONFIG)
    else:
        raise FtwError(f"不支持的自愈字段：{field!r}", code=EXIT_CONFIG)
    return Fix(field=field, before=before, after=after, reason=reason)


def _switching_from_local(items: Sequence[Any]) -> bool:
    for item in items:
        field: Any
        before: Any
        after: Any
        if isinstance(item, Fix):
            field, before, after = item.field, item.before, item.after
        elif isinstance(item, dict):
            field, before, after = item.get("field"), item.get("before"), item.get("after")
        else:
            continue
        if field == "model.source" and before == "local" and after in _SWITCH_TARGET_SOURCES:
            return True
    return False


def _validate_fix_item(raw: Any, *, allow_local_before: bool = False) -> Fix:
    """把 recovery.json 里的单条计划 dict 校验并转回 Fix。"""
    if not isinstance(raw, dict):
        raise FtwError(f"自愈计划条目必须是对象，实际 {raw!r}", code=EXIT_CONFIG)
    field = raw.get("field")
    if not isinstance(field, str) or not field:
        raise FtwError(f"自愈计划条目缺少合法 field：{raw!r}", code=EXIT_CONFIG)
    reason_raw = raw.get("reason", "")
    reason = "" if reason_raw is None else str(reason_raw)
    return _validate_fix(
        field, raw.get("before"), raw.get("after"), reason, allow_local_before=allow_local_before
    )


def _ensure_primary_step(training: dict[str, Any]) -> dict[str, Any]:
    """取出 training.steps[0]；缺失或结构不对抛 EXIT_CONFIG。"""
    steps = training.get("steps")
    if not isinstance(steps, list) or not steps or not isinstance(steps[0], dict):
        raise FtwError(f"{SPEC_PATH} 缺 training.steps[0]", code=EXIT_CONFIG)
    return steps[0]


def _ensure_lora_dict(step: dict[str, Any]) -> dict[str, Any]:
    """确保 step['lora'] 是完整字典并补齐默认值。"""
    lora = step.get("lora")
    if not isinstance(lora, dict):
        lora = {
            "rank": DEFAULT_LORA_RANK,
            "alpha": DEFAULT_LORA_ALPHA,
            "target_modules": DEFAULT_LORA_TARGET_MODULES,
        }
        step["lora"] = lora
        return lora
    lora.setdefault("rank", DEFAULT_LORA_RANK)
    lora.setdefault("alpha", DEFAULT_LORA_ALPHA)
    lora.setdefault("target_modules", DEFAULT_LORA_TARGET_MODULES)
    return lora


def _apply_model_fix(raw: dict[str, Any], fix: Fix, *, allow_local_before: bool = False) -> None:
    _validate_fix(
        fix.field, fix.before, fix.after, fix.reason, allow_local_before=allow_local_before
    )
    model = raw.get("model")
    if not isinstance(model, dict):
        raise FtwError(f"{SPEC_PATH} 缺 model 段", code=EXIT_CONFIG)
    if fix.field == "model.id":
        model["id"] = fix.after
    elif fix.field == "model.source":
        model["source"] = fix.after


def _apply_single_fix(training: dict[str, Any], fix: Fix) -> None:
    """把单条校验后的 Fix 写入 training 原始映射。"""
    _validate_fix(fix.field, fix.before, fix.after, fix.reason)
    if fix.field in ("batch_size", "grad_accum"):
        hyper = training.get("hyperparameters")
        if not isinstance(hyper, dict):
            hyper = {}
            training["hyperparameters"] = hyper
        hyper[fix.field] = fix.after
    elif fix.field == "cutoff_len":
        options = training.get("backend_options")
        if not isinstance(options, dict):
            options = {}
            training["backend_options"] = options
        options["cutoff_len"] = fix.after
    elif fix.field == "method":
        step = _ensure_primary_step(training)
        step["method"] = fix.after
        if fix.after in ("lora", "qlora"):
            _ensure_lora_dict(step)
    elif fix.field == "precision":
        _ensure_primary_step(training)["precision"] = fix.after
    elif fix.field in ("lora.rank", "lora.alpha"):
        lora = _ensure_lora_dict(_ensure_primary_step(training))
        lora["rank" if fix.field == "lora.rank" else "alpha"] = fix.after


def _apply_to_spec(raw: dict[str, Any], plan: Plan) -> list[dict[str, Any]]:
    """把修复写进 Spec 的对应字段，校验后返回 before/after。"""
    training = raw.get("training")
    if not isinstance(training, dict):
        raise FtwError(f"{SPEC_PATH} 缺 training 段", code=EXIT_CONFIG)
    allow_local_before = _switching_from_local(plan.fixes)
    if allow_local_before:
        model = raw.get("model")
        if not isinstance(model, dict) or model.get("source") != "local":
            raise FtwError(
                "仅当 project.yaml 的 model.source 为 local 时才允许切换来源并使用本地路径 before",
                code=EXIT_CONFIG,
            )
    applied: list[dict[str, Any]] = []
    for fix in plan.fixes:
        if fix.field in ("model.id", "model.source"):
            _apply_model_fix(raw, fix, allow_local_before=allow_local_before)
        else:
            _apply_single_fix(training, fix)
        applied.append(fix_to_dict(fix))
    errors = validate_mapping(raw)
    if errors:
        raise FtwError(f"自愈改动落不进 Spec：{errors[0].message}", code=EXIT_CONFIG)
    return applied


def _assert_accelerator_allowed(fixes: Sequence[Fix], accelerator: str | None) -> None:
    if accelerator != "mps":
        return
    if any(fix.field == "method" and fix.after == "qlora" for fix in fixes):
        raise FtwError(
            "MPS 硬件不支持 QLoRA（bitsandbytes 无 MPS 后端）",
            code=EXIT_CONFIG,
            hint="请改选 LoRA rank 减半、fp16、压缩 cutoff_len 或切换更小模型",
        )


def apply_plan(
    project_dir: Path,
    run_dir: Path | None,
    plan: Plan,
    *,
    accelerator: str | None = None,
    requires_new_run: bool | None = None,
) -> list[dict[str, Any]]:
    """把修复落到 Spec 与配方上；返回 before/after 记录（严禁在此抢 project_lock）。"""
    _assert_accelerator_allowed(plan.fixes, accelerator)
    if not plan.fixes:
        return []
    preserve_run_recipe = (
        _requires_new_run(plan.fixes, False) if requires_new_run is None else requires_new_run
    )
    raw = _read_spec(project_dir)
    applied = _apply_to_spec(raw, plan)
    spec_path = project_dir / SPEC_PATH
    spec_before = _text_or_none(spec_path)
    _atomic_write(spec_path, yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
    try:
        _patch_recipes(
            project_dir,
            run_dir,
            _recipe_values(applied, raw),
            preserve_run_recipe=preserve_run_recipe,
        )
    except BaseException:
        # 不只是 FtwError：OSError/KeyboardInterrupt 也要把 Spec 写回，
        # 否则留下「Spec 改了、配方没改」的半改状态。
        _restore_text(spec_path, spec_before)
        raise
    return applied


def record_attempt(
    run_dir: Path | None, job_id: str, record: dict[str, Any]
) -> Path | None:
    """追加一次尝试到 recovery.json：退出码、日志摘要与动作。

    只增不删，历史可回溯（AGENTS §6.7 #6）。
    """
    if run_dir is None:
        return None
    path = run_dir / RECOVERY_FILE
    payload: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            payload = loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            payload = {}
    attempts = payload.get("attempts")
    if not isinstance(attempts, list):
        attempts = []
    attempts.append({**record, "at": runner.timestamp()})
    payload.update(
        {
            "apiVersion": "ftflow.dev/v1",
            "kind": "RecoveryRecord",
            "job_id": job_id,
            "attempts": attempts,
            "updated_at": runner.timestamp(),
        }
    )
    _atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2))
    return path


def _read_attempts(run_dir: Path | None) -> list[dict[str, Any]]:
    if run_dir is None:
        return []
    path = run_dir / RECOVERY_FILE
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []
    attempts = payload.get("attempts")
    if not isinstance(attempts, list):
        return []
    return [item for item in attempts if isinstance(item, dict)]


def count_oom_heals(run_dir: Path | None) -> int:
    """统计 recovery.json 中已执行的白名单自愈（action='heal'）次数。"""
    return sum(1 for item in _read_attempts(run_dir) if item.get("action") == "heal")


def pending_approval(run_dir: Path | None) -> dict[str, Any] | None:
    """最近一条「停下等审批」且尚未被决策的记录（含计划本身）。

    worker._note_approval 现在随记录落 plan（11d heal/decision 的输入）；
    历史记录没有 plan 字段时仍返回，由调用方按「缺 plan 无法执行」处理。
    """
    for record in reversed(_read_attempts(run_dir)):
        action = record.get("action")
        if action in _DECISION_ACTIONS:
            return None  # 最近一次已是决策：当前没有待审批
        if action == "requires_approval":
            return record
    return None


def read_recovery_state(
    root: Path,
    project_dir: Path,
    job: jobs.Job,
    *,
    accelerator: str | None = None,
) -> dict[str, Any]:
    """读取只读自愈状态视图，供 GET /jobs/{job_id}/recovery 返回。"""
    del root
    run_dir = project_dir / job.run_dir if job.run_dir else None
    attempts = _read_attempts(run_dir)
    last_decision = next(
        (item for item in reversed(attempts) if item.get("action") in _DECISION_ACTIONS),
        None,
    )
    return {
        "job_id": job.id,
        "run_dir": job.run_dir or "",
        "recovery_ref": f"{job.run_dir}/{RECOVERY_FILE}" if job.run_dir else "",
        "pending": pending_approval(run_dir),
        "attempts": attempts,
        "oom_heal_count": count_oom_heals(run_dir),
        "max_oom_heals": MAX_OOM_HEALS,
        "last_decision": last_decision,
        "accelerator": accelerator,
    }


def _select_approval_fixes(
    record: dict[str, Any], option_id: str | None
) -> tuple[list[Any], bool]:
    """从待审批记录选取待执行 fixes 及选项的 requires_new_run 标记。"""
    if option_id is not None:
        options = record.get("options")
        if isinstance(options, list):
            for opt in options:
                if isinstance(opt, dict) and opt.get("id") == option_id:
                    raw_fixes = opt.get("fixes")
                    if isinstance(raw_fixes, list) and raw_fixes:
                        return raw_fixes, bool(opt.get("requires_new_run", False))
                    raise FtwError(f"自愈选项 {option_id} 缺少可执行 fixes", code=EXIT_CONFIG)
        raise FtwError(
            f"未找到自愈选项：{option_id}",
            code=EXIT_CONFIG,
            hint="检查 recovery.json 中的 options 列表",
        )
    raw_plan = record.get("plan")
    if isinstance(raw_plan, list) and raw_plan:
        return raw_plan, False
    options = record.get("options")
    if isinstance(options, list) and options and isinstance(options[0], dict):
        fallback = options[0].get("fixes")
        if isinstance(fallback, list) and fallback:
            return fallback, bool(options[0].get("requires_new_run", False))
    raise FtwError(
        "待审批记录没有可执行的自愈计划",
        code=EXIT_CONFIG,
        hint="请人工调整 project.yaml 后重开训练",
    )


def _requires_new_run(fixes: tuple[Fix, ...], option_flag: bool) -> bool:
    """越界自愈（选项标重开、触碰非白名单键或 cutoff_len < 256）必须重开新 run。"""
    if option_flag:
        return True
    for fix in fixes:
        if fix.field not in RECIPE_KEYS:
            return True
        if (
            fix.field == "cutoff_len"
            and isinstance(fix.after, int)
            and not isinstance(fix.after, bool)
            and fix.after < MIN_CUTOFF_LEN
        ):
            return True
    return False


def _recovery_rel_ref(project_dir: Path, run_dir: Path | None) -> str:
    if run_dir is None:
        return ""
    try:
        rel = run_dir.resolve().relative_to(project_dir.resolve()).as_posix()
    except ValueError:
        return ""
    return f"{rel}/{RECOVERY_FILE}"


def _emit_decision_audit(
    project_dir: Path,
    job_id: str,
    decision: ApprovalDecision,
    payload: dict[str, Any],
) -> None:
    """写审计、job_events；仅批准时发射 train.heal.applied（严守 9 事件契约）。"""
    if project_dir.parent.name != "projects":
        return
    root, project_name = project_dir.parent.parent, project_dir.name
    fixes = list(payload.get("fixes") or ())
    needs_new_run = bool(payload.get("requires_new_run", False))
    meta = {
        "job_id": job_id,
        "actor": decision.actor,
        "option_id": decision.option_id,
        "requires_new_run": needs_new_run,
        "fixes": fixes,
    }
    action_name = "heal.approved" if decision.approved else "heal.rejected"
    lifecycle.append_project_audit(root, project_name, {"action": action_name, **meta})
    if jobs.store_path(root).is_file():
        job = jobs.get_project_job(root, project_name, job_id)
        if job is not None:
            summary = "自愈审批通过" if decision.approved else "自愈审批被驳回"
            detail = {k: meta[k] for k in ("fixes", "option_id", "requires_new_run")}
            jobs.append_event(
                root, jobs.Event(job_id, job.status, job.status, decision.actor, summary, detail)
            )
    if decision.approved:
        monitor.append_signal(
            root,
            job_id,
            monitor.EVENT_HEAL_APPLIED,
            {"plan": fixes, "recovery_ref": str(payload.get("recovery_ref") or "")},
            project=project_name,
        )


def _prepare_approved_plan(
    record: dict[str, Any], option_id: str | None, accelerator: str | None
) -> tuple[Plan, bool]:
    raw_fixes, option_new_run = _select_approval_fixes(record, option_id)
    allow_local_before = _switching_from_local(raw_fixes)
    fixes = tuple(
        _validate_fix_item(item, allow_local_before=allow_local_before) for item in raw_fixes
    )
    _assert_accelerator_allowed(fixes, accelerator)
    plan = Plan(
        fixes=fixes,
        requires_approval=False,
        reason=str(record.get("reason", "")),
        evidence=tuple(str(item) for item in record.get("evidence") or ()),
    )
    return plan, _requires_new_run(fixes, option_new_run)


def decide_approval(
    run_dir: Path | None,
    project_dir: Path,
    job_id: str,
    decision: ApprovalDecision,
    *,
    accelerator: str | None = None,
) -> dict[str, Any]:
    """heal/decision 核心（REQ-OPS-002 / REQ-RUN-103）：批准→校验落盘并留痕；驳回→留痕。"""
    record = pending_approval(run_dir)
    if record is None:
        raise FtwError(
            "没有待审批的自愈计划", code=EXIT_CONFIG, hint="看 recovery.json 的最近动作"
        )
    opt_extra = {"option_id": decision.option_id} if decision.option_id is not None else {}
    common: dict[str, Any] = {"actor": decision.actor, "reason": record.get("reason"), **opt_extra}
    recovery_ref = _recovery_rel_ref(project_dir, run_dir)
    if not decision.approved:
        entry = {"action": "heal_rejected", "approved_plan": record.get("plan") or [], **common}
        record_attempt(run_dir, job_id, entry)
        _emit_decision_audit(
            project_dir, job_id, decision, {"fixes": [], "recovery_ref": recovery_ref}
        )
        return {"action": "heal_rejected"}
    plan, needs_new_run = _prepare_approved_plan(record, decision.option_id, accelerator)
    applied = apply_plan(
        project_dir,
        run_dir,
        plan,
        accelerator=accelerator,
        requires_new_run=needs_new_run,
    )
    entry = {
        "action": "heal_approved",
        "approved_plan": [fix_to_dict(fix) for fix in plan.fixes],
        "requires_new_run": needs_new_run,
        **common,
    }
    record_attempt(run_dir, job_id, entry)
    audit_data = {"fixes": applied, "requires_new_run": needs_new_run, "recovery_ref": recovery_ref}
    _emit_decision_audit(project_dir, job_id, decision, audit_data)
    return {
        "action": "heal_approved",
        "applied": applied,
        "requires_new_run": needs_new_run,
        **opt_extra,
    }
