"""基座换代纯模型画像、迁移告警、三方样本对比判定与 Markdown 渲染叶模块。

由 `upgrade_regression.py` 拆出：
- 严格无环：本模块不得反向 import `upgrade_regression.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
- 纯函数/数据模型：零磁盘 I/O 与审计副作用。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field, field_validator

from ftflow.core import selector
from ftflow.core.spec import Strict

LOWER_IS_BETTER = frozenset({"loss", "ppl"})
MAX_TOP_SAMPLES = 5
MAX_SAMPLES = 500
MAX_METRICS_COUNT = 64
MAX_METRIC_KEY_LEN = 64
MAX_NESTED_DEPTH = 16
MAX_CLIP_CHARS = 240
TIE_EPSILON = 1e-6
SCORE_FALLBACK_KEYS = ("score", "f1", "pass", "correct")
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_BACKTICK_RUN_RE = re.compile(r"`+")
PARAMS_B_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])")

PrimaryMetric = Literal["char_f1", "loss", "ppl", "pass_rate"]
Verdict = Literal[
    "use_new_base_directly",
    "need_new_finetune",
    "upgrade_and_finetune",
    "keep_old",
    "inconclusive",
]

# family 匹配顺序与 eval_report.MODEL_FAMILIES 对齐：deepseek 必须先于 qwen/llama。
_FAMILY_RULES: tuple[tuple[tuple[str, ...], str, str, str | None, str, bool], ...] = (
    (("deepseek",), "DeepSeek", "DeepSeek", None, "text", False),
    (("qwen3.5", "qwen-3.5", "qwen3_5"), "Qwen", "Qwen3.5", "3.5", "text", True),
    (("qwen3-vl", "qwen3_vl", "qwen3vl"), "Qwen", "Qwen3-VL", "3-vl", "vision", False),
    (("qwen3", "qwen-3"), "Qwen", "Qwen3", "3", "text", False),
    (("qwen2.5", "qwen-2.5", "qwen2_5"), "Qwen", "Qwen2.5", "2.5", "text", False),
    (("qwen",), "Qwen", "Qwen", None, "text", False),
    (("functiongemma",), "Gemma", "Gemma-4", "4", "text", False),
    (("gemma-4", "gemma4", "gemma_4"), "Gemma", "Gemma-4", "4", "text", False),
    (("gemma-3", "gemma3", "gemma_3"), "Gemma", "Gemma-3", "3", "text", False),
    (("gemma-2", "gemma2", "gemma_2"), "Gemma", "Gemma-2", "2", "text", False),
    (("gemma",), "Gemma", "Gemma", None, "text", False),
    (("llama-3.2", "llama3.2", "llama_3.2"), "Llama", "Llama-3.2", "3.2", "text", False),
    (("llama-3.1", "llama3.1", "llama_3.1"), "Llama", "Llama-3.1", "3.1", "text", False),
    (("llama",), "Llama", "Llama", None, "text", False),
    (("glm-4", "glm4", "chatglm"), "GLM", "GLM-4", "4", "text", False),
    (("glm",), "GLM", "GLM", None, "text", False),
    (("mistral", "mixtral"), "Mistral", "Mistral", None, "text", False),
)


def _strict_finite_float(value: Any, label: str = "数值") -> float:
    """严格校验有限浮点数：拒绝 bool、隐式字符串强转及 NaN/Inf。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}必须是有限数字（拒绝布尔值与非数值类型）")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label}无法转换为浮点数") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label}必须是有限浮点数（拒绝 NaN/Inf）")
    return number


def _assert_finite_nested(value: Any, depth: int = 0) -> None:
    """递归拒绝样本载荷中的 NaN/Inf 与异常深层嵌套。"""
    if depth > MAX_NESTED_DEPTH:
        raise ValueError(f"samples 嵌套层级超过上限 {MAX_NESTED_DEPTH}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("samples 中不能包含 NaN 或 Infinity")
    if isinstance(value, dict):
        for item in value.values():
            _assert_finite_nested(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _assert_finite_nested(item, depth + 1)


def _validate_clean_text(value: str, label: str) -> str:
    if not value.strip():
        raise ValueError(f"{label}不能为空白")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"{label}不能包含控制字符")
    return value.strip()


class EvalSnapshot(Strict):
    """单个模型在冻结评测集上的指标与样本快照（禁 extra 与非有限数）。"""

    label: str = Field(min_length=1, max_length=80)
    model_id: str = Field(min_length=1, max_length=256)
    exp_id: str | None = Field(default=None, min_length=1, max_length=64)
    metrics: dict[str, float]
    samples: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_SAMPLES)

    @field_validator("label", "model_id")
    @classmethod
    def _clean_required_text(cls, value: str, info: Any) -> str:
        return _validate_clean_text(value, str(info.field_name or "字段"))

    @field_validator("exp_id")
    @classmethod
    def _validate_exp_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _validate_clean_text(value, "exp_id")
        if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
            raise ValueError("exp_id 不能包含路径分隔符或 ..")
        return cleaned

    @field_validator("metrics", mode="before")
    @classmethod
    def _validate_metrics(cls, value: Any) -> dict[str, float]:
        if not isinstance(value, dict):
            raise ValueError("metrics 必须是 JSON 对象")
        if len(value) > MAX_METRICS_COUNT:
            raise ValueError(f"metrics 字段数不能超过 {MAX_METRICS_COUNT}")
        cleaned: dict[str, float] = {}
        for key, raw in value.items():
            if not isinstance(key, str) or not key.strip() or len(key) > MAX_METRIC_KEY_LEN:
                raise ValueError(f"metrics 键名非法：{key!r}")
            cleaned[key] = _strict_finite_float(raw, f"metrics.{key}")
        return cleaned

    @field_validator("samples")
    @classmethod
    def _validate_samples(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for row in value:
            _assert_finite_nested(row)
        return value


class UpgradeCompareRequest(Strict):
    """三方回归对比请求（old_finetuned / new_base / 可选 new_finetuned）。"""

    old_finetuned: EvalSnapshot
    new_base: EvalSnapshot
    new_finetuned: EvalSnapshot | None = None
    primary_metric: PrimaryMetric = "char_f1"
    min_gain: float = Field(default=0.0, ge=0.0)
    max_regression_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    save: bool = True
    expected_test_sha256: str | None = None

    @field_validator("min_gain", "max_regression_rate", mode="before")
    @classmethod
    def _validate_thresholds(cls, value: Any, info: Any) -> float:
        return _strict_finite_float(value, str(info.field_name or "阈值"))

    @field_validator("expected_test_sha256", mode="after")
    @classmethod
    def _validate_expected_test_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not SHA256_HEX_RE.fullmatch(value):
            raise ValueError("expected_test_sha256 必须是 64 位十六进制 SHA-256 字符串")
        return value.lower()


@dataclass(frozen=True)
class _ModelProfile:
    model_id: str
    family: str
    series: str | None
    generation: str | None
    params_b: float | None
    modality: Literal["text", "vision"]
    supports_thinking: bool
    in_catalog: bool

    def to_dict(self, *, source: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.model_id,
            "family": self.family,
            "series": self.series,
            "generation": self.generation,
            "params_b": self.params_b,
            "modality": self.modality,
            "supports_thinking": self.supports_thinking,
            "in_catalog": self.in_catalog,
        }
        if source is not None:
            payload["source"] = source
        return payload


@dataclass(frozen=True)
class _VerdictInputs:
    old_val: float | None
    base_val: float | None
    ft_val: float | None
    base_regression_rate: float
    ft_regression_rate: float | None


def _clip(text: Any) -> str:
    compact = " ".join(str(text or "").split())
    return compact if len(compact) <= MAX_CLIP_CHARS else compact[: MAX_CLIP_CHARS - 1] + "…"


def _lookup_catalog_any(model_id: str) -> selector.CatalogModel | None:
    lowered = model_id.strip().lower()
    for item in selector.MODEL_CATALOG:
        if item.id.lower() == lowered:
            return item
        if item.hf_id is not None and item.hf_id.lower() == lowered:
            return item
    return None


def _generation_from_family(family: str) -> str | None:
    match = re.search(r"(\d+(?:\.\d+)?(?:-vl)?)", family.lower())
    return match.group(1) if match else None


def _match_family_rule(
    lowered: str,
) -> tuple[str | None, str, str | None, Literal["text", "vision"], bool]:
    series: str | None = None
    family = "custom"
    generation: str | None = None
    modality: Literal["text", "vision"] = "text"
    supports_thinking = False
    for tokens, rule_series, rule_family, rule_gen, rule_mod, rule_think in _FAMILY_RULES:
        if any(tok in lowered for tok in tokens):
            series, family, generation = rule_series, rule_family, rule_gen
            modality = "vision" if rule_mod == "vision" else "text"
            supports_thinking = rule_think
            break
    if (series == "DeepSeek" and "r1" in lowered) or (series == "Qwen" and "thinking" in lowered):
        supports_thinking = True
    if any(tok in lowered for tok in ("-vl", "_vl", "vision")):
        modality = "vision"
    if family == "Gemma-4" and any(tok in lowered for tok in ("e2b", "e4b")):
        modality = "vision"
    return series, family, generation, modality, supports_thinking


def _infer_model_profile(model_id: str) -> _ModelProfile:
    entry = _lookup_catalog_any(model_id)
    if entry is not None:
        supports_thinking = entry.supports_thinking or (
            entry.series == "DeepSeek" and "r1" in model_id.lower()
        )
        return _ModelProfile(
            model_id=model_id,
            family=entry.family,
            series=entry.series,
            generation=_generation_from_family(entry.family),
            params_b=entry.params_b,
            modality=entry.modality,
            supports_thinking=supports_thinking,
            in_catalog=True,
        )
    lowered = model_id.strip().lower()
    series, family, generation, modality, supports_thinking = _match_family_rule(lowered)
    size_match = PARAMS_B_RE.search(lowered)
    params_b = float(size_match.group(1)) if size_match else None
    return _ModelProfile(
        model_id=model_id,
        family=family,
        series=series,
        generation=generation,
        params_b=params_b,
        modality=modality,
        supports_thinking=supports_thinking,
        in_catalog=False,
    )


def _family_change_note(old_p: _ModelProfile, new_p: _ModelProfile) -> dict[str, str] | None:
    if old_p.series != new_p.series:
        return {
            "code": "cross_family_template_change",
            "severity": "warning",
            "message": (
                f"跨家族切换（{old_p.family} → {new_p.family}）：chat template、"
                "特殊 token、分词器与 LoRA target_modules 可能变化；旧 adapter 不可复用。"
            ),
        }
    if old_p.family == "Qwen2.5" and new_p.family in {"Qwen3", "Qwen3.5", "Qwen3-VL"}:
        return {
            "code": "qwen_thinking_template_migration",
            "severity": "warning",
            "message": (
                f"{old_p.family} → {new_p.family} 代际升级涉及 chat template 与原生思考标签"
                "（<think>...</think>）变化；请核对数据/评测是否需要思考标签或显式关闭思考。"
            ),
        }
    if old_p.series == "Gemma" and old_p.family != new_p.family:
        return {
            "code": "gemma_template_migration",
            "severity": "warning",
            "message": (
                f"{old_p.family} → {new_p.family} 升级涉及对话模板、特殊 token 与"
                "工具/多模态格式变化；旧 adapter 不可复用，建议隔离全量回归。"
            ),
        }
    if old_p.family != new_p.family:
        return {
            "code": "family_generation_change",
            "severity": "warning",
            "message": (
                f"同家族跨代切换（{old_p.family} → {new_p.family}）："
                "请复核 chat template 与 EOS/stop token 配置。"
            ),
        }
    return None


def _thinking_and_modality_notes(
    old_p: _ModelProfile, new_p: _ModelProfile, has_qwen_note: bool
) -> list[dict[str, str]]:
    notes: list[dict[str, str]] = []
    if not old_p.supports_thinking and new_p.supports_thinking and not has_qwen_note:
        notes.append(
            {
                "code": "thinking_tags_enabled",
                "severity": "warning",
                "message": "新基座原生启用思考标签，请确认评测解析器与生成上限兼容思考输出。",
            }
        )
    elif old_p.supports_thinking and not new_p.supports_thinking:
        notes.append(
            {
                "code": "thinking_tags_removed",
                "severity": "warning",
                "message": "新基座不包含原生思考标签，请核对数据中是否残留思维链标签。",
            }
        )
    if old_p.modality != new_p.modality:
        notes.append(
            {
                "code": "modality_change",
                "severity": "warning",
                "message": (
                    f"模态从 {old_p.modality} 变为 {new_p.modality}："
                    "请确认数据格式、视觉塔依赖与评测管线匹配。"
                ),
            }
        )
    return notes


def _migration_warnings(old_p: _ModelProfile, new_p: _ModelProfile) -> list[dict[str, str]]:
    if old_p.model_id == new_p.model_id:
        return [
            {
                "code": "same_model",
                "severity": "info",
                "message": "新旧基座 ID 相同：本次规划用于同基座重训与回归基线验证。",
            }
        ]
    notes: list[dict[str, str]] = []
    family_note = _family_change_note(old_p, new_p)
    if family_note is not None:
        notes.append(family_note)
    has_qwen_note = family_note is not None and (
        family_note["code"] == "qwen_thinking_template_migration"
    )
    notes.extend(_thinking_and_modality_notes(old_p, new_p, has_qwen_note))
    if not new_p.in_catalog:
        size_hint = (
            f"按 ID 推断 {new_p.params_b:g}B"
            if new_p.params_b is not None
            else f"回退默认 {selector.ESTIMATE_FALLBACK_PARAMS_B:g}B"
        )
        notes.append(
            {
                "code": "uncatalogued_model",
                "severity": "info",
                "message": (
                    f"新基座未在内置目录收录，显存估算{size_hint}；"
                    "正式训练前建议先跑 10 步冒烟。"
                ),
            }
        )
    return notes


def _effective_gain(old_val: float, cand_val: float, metric: str) -> float:
    return (old_val - cand_val) if metric in LOWER_IS_BETTER else (cand_val - old_val)


def _pair_metric_delta(
    old_val: float | None, cand_val: float | None, metric: str
) -> dict[str, Any] | None:
    if old_val is None or cand_val is None:
        return None
    gain = _effective_gain(old_val, cand_val, metric)
    improved: bool | None = None
    if gain > TIE_EPSILON:
        improved = True
    elif gain < -TIE_EPSILON:
        improved = False
    return {
        "raw_delta": round(cand_val - old_val, 6),
        "gain": round(gain, 6),
        "improved": improved,
    }


def _compute_metric_deltas(req: UpgradeCompareRequest) -> dict[str, dict[str, Any]]:
    keys: set[str] = set(req.old_finetuned.metrics) | set(req.new_base.metrics)
    if req.new_finetuned is not None:
        keys |= set(req.new_finetuned.metrics)
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(keys):
        old_val = req.old_finetuned.metrics.get(key)
        base_val = req.new_base.metrics.get(key)
        ft_val = req.new_finetuned.metrics.get(key) if req.new_finetuned is not None else None
        out[key] = {
            "direction": "lower" if key in LOWER_IS_BETTER else "higher",
            "old_finetuned": round(old_val, 6) if old_val is not None else None,
            "new_base": round(base_val, 6) if base_val is not None else None,
            "new_finetuned": round(ft_val, 6) if ft_val is not None else None,
            "new_base_vs_old": _pair_metric_delta(old_val, base_val, key),
            "new_finetuned_vs_old": _pair_metric_delta(old_val, ft_val, key),
            "new_finetuned_vs_new_base": _pair_metric_delta(base_val, ft_val, key),
        }
    return out


def _index_samples(
    samples: list[dict[str, Any]],
) -> dict[tuple[str, str, int], dict[str, Any]]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in samples:
        if "prompt" not in row and "gold" not in row:
            continue
        pair = (str(row.get("prompt") or ""), str(row.get("gold") or ""))
        occ = counts[pair]
        counts[pair] += 1
        indexed[(pair[0], pair[1], occ)] = row
    return indexed


def _candidate_score_keys(primary_metric: str) -> tuple[str, ...]:
    if primary_metric in LOWER_IS_BETTER:
        return (primary_metric,)
    return (primary_metric, *SCORE_FALLBACK_KEYS)


def _extract_numeric_field(row: Mapping[str, Any], key: str) -> float | None:
    if key not in row:
        return None
    raw = row[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    num = float(raw)
    return num if math.isfinite(num) else None


def _extract_paired_scores(
    old_row: Mapping[str, Any], cand_row: Mapping[str, Any], primary_metric: str
) -> tuple[float, float] | None:
    for key in _candidate_score_keys(primary_metric):
        old_s = _extract_numeric_field(old_row, key)
        cand_s = _extract_numeric_field(cand_row, key)
        if old_s is not None and cand_s is not None:
            return old_s, cand_s
    return None


def _build_scored_sample(
    key: tuple[str, str, int],
    old_row: Mapping[str, Any],
    cand_row: Mapping[str, Any],
    primary_metric: str,
) -> tuple[float, dict[str, Any]] | None:
    paired = _extract_paired_scores(old_row, cand_row, primary_metric)
    if paired is None:
        return None
    old_s, cand_s = paired
    gain = _effective_gain(old_s, cand_s, primary_metric)
    return gain, {
        "prompt": _clip(key[0]),
        "gold": _clip(key[1]),
        "old_score": round(old_s, 6),
        "candidate_score": round(cand_s, 6),
        "raw_delta": round(cand_s - old_s, 6),
        "gain": round(gain, 6),
        "old_answer": _clip(old_row.get("answer") or old_row.get("output") or ""),
        "candidate_answer": _clip(cand_row.get("answer") or cand_row.get("output") or ""),
    }


def _compare_samples(
    old_snap: EvalSnapshot, cand_snap: EvalSnapshot, primary_metric: str
) -> dict[str, Any]:
    old_idx = _index_samples(old_snap.samples)
    cand_idx = _index_samples(cand_snap.samples)
    common_keys = [key for key in old_idx if key in cand_idx]
    scored_pairs = [
        pair
        for key in common_keys
        if (pair := _build_scored_sample(key, old_idx[key], cand_idx[key], primary_metric))
        is not None
    ]
    improved = sum(1 for raw_gain, _ in scored_pairs if raw_gain > TIE_EPSILON)
    regressed = sum(1 for raw_gain, _ in scored_pairs if raw_gain < -TIE_EPSILON)
    scored_count = len(scored_pairs)
    unchanged = scored_count - improved - regressed
    top_regressions = [
        item
        for _, item in sorted(
            (p for p in scored_pairs if p[0] < -TIE_EPSILON),
            key=lambda p: p[0],
        )[:MAX_TOP_SAMPLES]
    ]
    top_wins = [
        item
        for _, item in sorted(
            (p for p in scored_pairs if p[0] > TIE_EPSILON),
            key=lambda p: p[0],
            reverse=True,
        )[:MAX_TOP_SAMPLES]
    ]
    return {
        "compared_label": cand_snap.label,
        "aligned_count": len(common_keys),
        "scored_count": scored_count,
        "unmatched_old": len(old_idx) - len(common_keys),
        "unmatched_candidate": len(cand_idx) - len(common_keys),
        "improved": improved,
        "regressed": regressed,
        "unchanged": unchanged,
        "regression_rate": round(regressed / scored_count, 4) if scored_count else 0.0,
        "top_regressions": top_regressions,
        "top_wins": top_wins,
    }


def _decide_two_way(
    req: UpgradeCompareRequest, base_gain_old: float, base_reg: float
) -> tuple[Verdict, str]:
    metric = req.primary_metric
    if base_gain_old >= req.min_gain - TIE_EPSILON and base_reg <= req.max_regression_rate + (
        TIE_EPSILON
    ):
        return (
            "use_new_base_directly",
            f"new_base 在 {metric} 上较旧微调提升 {base_gain_old:.4f}（≥ {req.min_gain:g}）"
            f"且回归率 {base_reg:.4f} ≤ {req.max_regression_rate:g}。",
        )
    return (
        "need_new_finetune",
        f"new_base 尚未满足直接替换阈值（增益 {base_gain_old:.4f} / 目标 {req.min_gain:g}，"
        f"回归率 {base_reg:.4f} / 上限 {req.max_regression_rate:g}），"
        "建议基于新基座继续微调。",
    )


def _decide_verdict(req: UpgradeCompareRequest, inputs: _VerdictInputs) -> tuple[Verdict, str]:
    metric = req.primary_metric
    if inputs.old_val is None or inputs.base_val is None:
        return "inconclusive", f"old_finetuned 或 new_base 缺少主指标 {metric}，无法判定。"
    base_gain_old = _effective_gain(inputs.old_val, inputs.base_val, metric)
    if req.new_finetuned is None:
        return _decide_two_way(req, base_gain_old, inputs.base_regression_rate)
    if inputs.ft_val is None or inputs.ft_regression_rate is None:
        return "inconclusive", f"new_finetuned 缺少主指标 {metric}，无法完成三方判定。"
    base_gain_ft = _effective_gain(inputs.ft_val, inputs.base_val, metric)
    base_ok_margin = base_gain_old >= req.min_gain - TIE_EPSILON
    base_ok_reg = inputs.base_regression_rate <= req.max_regression_rate + TIE_EPSILON
    if base_ok_margin and base_gain_ft >= -TIE_EPSILON and base_ok_reg:
        return (
            "use_new_base_directly",
            f"new_base 已达标并追平或优于 new_finetuned（{metric} 差值 {base_gain_ft:.4f}），"
            "可直接切换新基座以节省微调维护成本。",
        )
    ft_gain_old = _effective_gain(inputs.old_val, inputs.ft_val, metric)
    ft_ok_margin = ft_gain_old >= req.min_gain - TIE_EPSILON
    ft_ok_reg = inputs.ft_regression_rate <= req.max_regression_rate + TIE_EPSILON
    if ft_ok_margin and ft_ok_reg:
        return (
            "upgrade_and_finetune",
            f"new_finetuned 在 {metric} 上较旧微调提升 {ft_gain_old:.4f}（≥ {req.min_gain:g}）"
            f"且回归率 {inputs.ft_regression_rate:.4f} ≤ {req.max_regression_rate:g}。",
        )
    return (
        "keep_old",
        f"new_finetuned 未达替换阈值（增益 {ft_gain_old:.4f} / 目标 {req.min_gain:g}，"
        f"回归率 {inputs.ft_regression_rate:.4f} / 上限 {req.max_regression_rate:g}），"
        "建议保留旧微调模型。",
    )


def _inline_code(text: Any) -> str:
    """用比文本最长连续反引号多 1 个的围栏包裹单行文本，防 Markdown 逃逸。"""
    single = " ".join(str(text or "").split())
    max_run = max((len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(single)), default=0)
    fence = "`" * (max_run + 1)
    inner = f" {single} " if single.startswith("`") or single.endswith("`") else single
    return f"{fence}{inner}{fence}"


def _render_sample_section(title: str, items: list[dict[str, Any]]) -> list[str]:
    if not items:
        return []
    lines = ["", f"### {title}", ""]
    for item in items:
        lines.append(
            f"- {_inline_code(item['prompt'])}：{item['old_score']} → {item['candidate_score']}"
            f"（gain={item['gain']}）"
        )
    return lines


def _render_markdown(report: Mapping[str, Any]) -> str:
    header = (
        "| 指标 | 方向 | old_finetuned | new_base | new_finetuned "
        "| new_base vs old | new_ft vs old |"
    )
    lines = [
        f"# 基座换代回归报告：{report.get('report_id') or 'dry-run'}",
        "",
        f"- 工程：`{report['project']}`",
        f"- 时间：{report['created_at']}",
        f"- 主指标：`{report['primary_metric']}`（方向：{report['direction']}）",
        f"- 判定：**`{report['verdict']}`**",
        f"- 原因：{report['verdict_reason']}",
        "",
        "## 三方指标对比",
        "",
        header,
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for metric, entry in report["metric_deltas"].items():
        b_delta = entry["new_base_vs_old"]["raw_delta"] if entry["new_base_vs_old"] else "-"
        ft_pair = entry["new_finetuned_vs_old"]
        f_delta = ft_pair["raw_delta"] if ft_pair else "-"
        safe_metric = (
            str(metric).replace("\\", "\\\\").replace("|", "\\|")
            .replace("\r", " ").replace("\n", " ")
        )
        lines.append(
            f"| {safe_metric} | {entry['direction']} | {entry['old_finetuned']} | "
            f"{entry['new_base']} | {entry['new_finetuned']} | {b_delta} | {f_delta} |"
        )
    sc = report["sample_comparison"]
    max_reg = report["thresholds"]["max_regression_rate"]
    lines.extend(
        [
            "",
            f"## 样本级回归（对比 `{report['compared_against']}`）",
            "",
            f"- 对齐：{sc['aligned_count']}，有效评分：{sc['scored_count']}",
            f"- 提升：{sc['improved']}，回退：{sc['regressed']}，持平：{sc['unchanged']}",
            f"- 回归率：{sc['regression_rate']:.4f}（上限 {max_reg:g}）",
        ]
    )
    lines.extend(_render_sample_section("Top 5 回退样例", sc["top_regressions"]))
    lines.extend(_render_sample_section("Top 5 提升样例", sc["top_wins"]))
    return "\n".join(lines) + "\n"
