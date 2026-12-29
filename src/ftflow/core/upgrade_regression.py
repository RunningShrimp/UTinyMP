"""基座换代一键重训回归套件（W5-2）：只读升级规划、三方对比判定与不可变报告。

严守分层与红线：
- 仅依赖标准库、Pydantic 与 core 内部模块，零反向依赖、零引擎名字面量。
- 升级规划（plan_model_upgrade）严格只读，不修改 project.yaml 或冻结测试集。
- 评测对比默认保留不可变 JSON + Markdown 报告（atomic_write_text）与审计记录；
  save=False 时零磁盘写入。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from ftflow.core import fs, hardware, lifecycle, models, paths, selector, spec, workspace
from ftflow.core.errors import EXIT_CONFIG, EXIT_LEAK, EXIT_PARSE, FtwError
from ftflow.core.spec import Strict

REPORT_ID_RE = re.compile(r"^upg-[0-9a-f]{12}$")
REPORTS_REL_DIR = "reports/upgrade_regression"
TEST_DATASET_REL = "datasets/validated/test.jsonl"
EXPERIMENTS_REL_DIR = "experiments/upgrade_regression"
LOWER_IS_BETTER = frozenset({"loss", "ppl"})
MAX_TOP_SAMPLES = 5
MAX_REPORT_BYTES = 4 * 1024 * 1024
MAX_DATA_QUALITY_BYTES = 2 * 1024 * 1024
MAX_TEST_SPLIT_BYTES = 50 * 1024 * 1024
MAX_SAMPLES = 500
MAX_REPORT_LIST_LIMIT = 100
MAX_METRICS_COUNT = 64
MAX_METRIC_KEY_LEN = 64
MAX_NESTED_DEPTH = 16
MAX_CLIP_CHARS = 240
TIE_EPSILON = 1e-6
MIN_REPORT_LIST_LIMIT = 1
SCORE_FALLBACK_KEYS = ("score", "f1", "pass", "correct")
DATASET_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
TARGET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_BACKTICK_RUN_RE = re.compile(r"`+")
PARAMS_B_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])")

PrimaryMetric = Literal["char_f1", "loss", "ppl", "pass_rate"]
ModelSource = Literal["modelscope", "hf", "local"]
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


class UpgradePlanRequest(Strict):
    """基座换代只读升级规划请求。"""

    new_model_id: str = Field(min_length=1, max_length=256)
    new_model_source: ModelSource = "modelscope"
    dataset_version: str | None = Field(default=None, min_length=1, max_length=64)
    target: str = Field(default="local", min_length=1, max_length=64)

    @field_validator("dataset_version")
    @classmethod
    def _validate_dataset_version(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not DATASET_VERSION_RE.fullmatch(value):
            raise ValueError(f"dataset_version 字符非法：{value!r}")
        return value

    @field_validator("target")
    @classmethod
    def _validate_target(cls, value: str) -> str:
        if not TARGET_RE.fullmatch(value):
            raise ValueError(f"target 别名非法：{value!r}")
        return value

    @model_validator(mode="after")
    def _validate_model_id(self) -> UpgradePlanRequest:
        if self.new_model_source == "local":
            if (
                not self.new_model_id.strip()
                or "\x00" in self.new_model_id
                or ".." in self.new_model_id
                or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in self.new_model_id)
            ):
                raise ValueError("local 模型路径非法（禁止空串、控制字符或 ..）")
            return self
        try:
            models.validate_strict_hub_id(self.new_model_id)
        except FtwError as exc:
            raise ValueError(exc.message) from exc
        return self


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
class _ProjectContext:
    proj_dir: Path
    project: spec.Project
    cutoff_len: int
    task: str
    method: str
    num_generations: int


@dataclass(frozen=True)
class _VerdictInputs:
    old_val: float | None
    base_val: float | None
    ft_val: float | None
    base_regression_rate: float
    ft_regression_rate: float | None


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _clip(text: Any) -> str:
    compact = " ".join(str(text or "").split())
    return compact if len(compact) <= MAX_CLIP_CHARS else compact[: MAX_CLIP_CHARS - 1] + "…"


def _project_path(root: Path, name: str) -> Path:
    workspace.validate_project_name(name)
    projects_dir = root / "projects"
    paths.assert_no_symlink_chain(projects_dir, root)
    proj_dir = projects_dir / name
    paths.assert_no_symlink_chain(proj_dir, root)
    manifest = proj_dir / "project.yaml"
    paths.assert_no_symlink_chain(manifest, root)
    if not proj_dir.is_dir() or not manifest.is_file():
        raise FtwError(f"工程不存在：{name}", code=EXIT_CONFIG)
    return proj_dir


def _load_project_context(root: Path, name: str) -> _ProjectContext:
    proj_dir = _project_path(root, name)
    project, errors = spec.load_project(proj_dir / "project.yaml")
    if errors:
        raise FtwError(f"工程 Spec 校验失败：{errors[0]}", code=EXIT_CONFIG)
    step = project.training.steps[0]
    raw_cutoff = project.training.hyperparameters.get("cutoff_len")
    cutoff = (
        int(raw_cutoff)
        if isinstance(raw_cutoff, (int, float))
        and not isinstance(raw_cutoff, bool)
        and raw_cutoff > 0
        else selector.CUTOFF_FALLBACK
    )
    num_gens = (
        step.grpo.num_generations if step.grpo is not None else selector.DEFAULT_GRPO_GENERATIONS
    )
    return _ProjectContext(
        proj_dir=proj_dir,
        project=project,
        cutoff_len=cutoff,
        task=step.task,
        method=step.method,
        num_generations=num_gens,
    )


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


def _count_jsonl_rows(path: Path) -> int:
    rows = 0
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                rows += 1
    return rows


def _read_bounded_bytes(path: Path, max_bytes: int) -> bytes | None:
    with path.open("rb") as handle:
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        return None
    return data


def _read_data_version_safe(proj_dir: Path) -> str | None:
    reports_dir = proj_dir / "reports"
    report_path = reports_dir / "data_quality.json"
    paths.assert_no_symlink_chain(reports_dir, proj_dir)
    paths.assert_no_symlink_chain(report_path, proj_dir)
    if not report_path.is_file():
        return None
    try:
        raw_bytes = _read_bounded_bytes(report_path, MAX_DATA_QUALITY_BYTES)
        if raw_bytes is None:
            return None
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    version = payload.get("version")
    return version if isinstance(version, str) and version else None


def _inspect_frozen_test(
    root: Path, proj_dir: Path, requested_version: str | None
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    test_path = proj_dir / TEST_DATASET_REL
    paths.assert_no_symlink_chain(test_path, root)
    resolved_version = requested_version or _read_data_version_safe(proj_dir)
    if requested_version is not None:
        ver_dir = proj_dir / "datasets" / "processed" / requested_version
        paths.assert_no_symlink_chain(ver_dir, root)
        if not ver_dir.is_dir():
            warnings.append(f"指定的数据版本目录不存在：datasets/processed/{requested_version}")
    if not test_path.is_file():
        warnings.append(
            f"未找到冻结评测集 {TEST_DATASET_REL}（R2）：请先完成数据构建并锁定测试集后再执行对比。"
        )
        return (
            {
                "path": TEST_DATASET_REL,
                "present": False,
                "sha256": None,
                "rows": 0,
                "bytes": 0,
                "dataset_version": resolved_version,
            },
            warnings,
        )
    return (
        {
            "path": TEST_DATASET_REL,
            "present": True,
            "sha256": fs.sha256_file(test_path),
            "rows": _count_jsonl_rows(test_path),
            "bytes": test_path.stat().st_size,
            "dataset_version": resolved_version,
        },
        warnings,
    )


def _safe_load_hardware(target: str) -> hardware.HardwareProfile | None:
    try:
        return hardware.load_cached(target)
    except (FtwError, OSError):
        return None


def _evaluate_budget_fit(
    target: str,
    profile: hardware.HardwareProfile | None,
    method: str,
    by_method: Mapping[str, float],
) -> tuple[float | None, bool | None, str | None, list[str]]:
    budget = selector.budget_gb(profile) if profile is not None else None
    if budget is None:
        return None, None, None, []
    is_mps = profile is not None and profile.accelerator == "mps"
    est_gb = by_method.get(method, by_method["lora"])
    fits = est_gb <= budget and not (is_mps and method in {"full", "qlora"})
    rec = (
        "lora"
        if by_method["lora"] <= budget
        else ("qlora" if not is_mps and by_method["qlora"] <= budget else None)
    )
    warnings: list[str] = []
    if is_mps and method in {"full", "qlora"}:
        rec_hint = (
            f"建议改用 {rec}。"
            if rec is not None
            else "当前候选超出 MPS 预算，建议换用更小基座。"
        )
        warnings.append(f"目标机 {target} 为 MPS，当前方法 {method} 不可用，{rec_hint}")
    elif est_gb > budget:
        rec_hint = (
            f"建议改用 {rec} 或切换更大显存目标机。"
            if rec is not None
            else "建议换用更小基座或切换更大显存目标机。"
        )
        warnings.append(
            f"新基座预计占用 {est_gb:g} GB，超出目标机 {target} 预算 {budget:.1f} GB；{rec_hint}"
        )
    return budget, fits, rec, warnings


def _estimate_vram_fit(
    ctx: _ProjectContext, new_p: _ModelProfile, target: str
) -> tuple[dict[str, Any], list[str]]:
    params_b = new_p.params_b if new_p.params_b is not None else selector.ESTIMATE_FALLBACK_PARAMS_B
    opts = selector.VramOptions(
        cutoff_len=ctx.cutoff_len,
        task=ctx.task,
        num_generations=ctx.num_generations,
        modality=new_p.modality,
    )
    by_method = {
        method: round(selector.estimate_vram_gb(params_b, method, options=opts), 2)
        for method in ("full", "lora", "qlora")
    }
    profile = _safe_load_hardware(target)
    budget, fits, recommended_method, warnings = _evaluate_budget_fit(
        target, profile, ctx.method, by_method
    )
    return (
        {
            "target": target,
            "hardware_known": profile is not None,
            "accelerator": profile.accelerator if profile is not None else None,
            "budget_gb": round(budget, 2) if budget is not None else None,
            "current_method": ctx.method,
            "cutoff_len": ctx.cutoff_len,
            "task": ctx.task,
            "params_b_used": params_b,
            "estimated_gb": by_method.get(ctx.method, by_method["lora"]),
            "by_method": by_method,
            "fits": fits,
            "recommended_method": recommended_method,
        },
        warnings,
    )


def _build_three_step_plan(old_model_id: str, new_model_id: str) -> list[dict[str, Any]]:
    return [
        {
            "step": 1,
            "id": "eval_old_finetuned",
            "title": "评测旧微调基线（old_finetuned）",
            "model_id": old_model_id,
            "output_dir": f"{EXPERIMENTS_REL_DIR}/old_finetuned",
            "uses_frozen_test": True,
            "mutates_project_yaml": False,
        },
        {
            "step": 2,
            "id": "eval_new_base",
            "title": "评测新基座零样本（new_base）",
            "model_id": new_model_id,
            "output_dir": f"{EXPERIMENTS_REL_DIR}/new_base",
            "uses_frozen_test": True,
            "mutates_project_yaml": False,
        },
        {
            "step": 3,
            "id": "retrain_and_eval_new_finetuned",
            "title": "隔离重训并评测新微调模型（new_finetuned）",
            "model_id": new_model_id,
            "output_dir": f"{EXPERIMENTS_REL_DIR}/new_finetuned",
            "uses_frozen_test": True,
            "mutates_project_yaml": False,
            "condition": "若第 2 步对比判定 use_new_base_directly 且回归率达标，可跳过重训。",
        },
    ]


def plan_model_upgrade(root: Path, name: str, req: UpgradePlanRequest) -> dict[str, Any]:
    """只读干跑生成基座换代规划：不修改 project.yaml 或冻结测试集。"""
    ctx = _load_project_context(root, name)
    old_p = _infer_model_profile(ctx.project.model.id)
    new_p = _infer_model_profile(req.new_model_id)
    frozen_test, test_warnings = _inspect_frozen_test(root, ctx.proj_dir, req.dataset_version)
    vram_fit, vram_warnings = _estimate_vram_fit(ctx, new_p, req.target)
    migration_warnings = _migration_warnings(old_p, new_p)
    flat_warnings = [
        *test_warnings,
        *vram_warnings,
        *(item["message"] for item in migration_warnings if item["severity"] == "warning"),
    ]
    return {
        "project": name,
        "read_only": True,
        "target": req.target,
        "current_model": old_p.to_dict(source=ctx.project.model.source),
        "new_model": new_p.to_dict(source=req.new_model_source),
        "frozen_test": frozen_test,
        "vram_fit": vram_fit,
        "migration_warnings": migration_warnings,
        "warnings": flat_warnings,
        "workspace_isolated_dir": EXPERIMENTS_REL_DIR,
        "steps": _build_three_step_plan(old_p.model_id, new_p.model_id),
    }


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


def _reports_dir(root: Path, proj_dir: Path) -> Path:
    paths.assert_no_symlink_chain(proj_dir / "reports", root)
    target = proj_dir / REPORTS_REL_DIR
    paths.assert_no_symlink_chain(target, root)
    return target


def _allocate_report_id(reports_dir: Path) -> str:
    while True:
        candidate = f"upg-{uuid.uuid4().hex[:12]}"
        if not (reports_dir / f"{candidate}.json").exists() and not (
            reports_dir / f"{candidate}.md"
        ).exists():
            return candidate


def _write_immutable_pair(
    json_path: Path, md_path: Path, encoded_json: str, encoded_md: str
) -> None:
    if len(encoded_json.encode("utf-8")) > MAX_REPORT_BYTES:
        raise FtwError(f"回归报告超过体积上限 {MAX_REPORT_BYTES} 字节", code=EXIT_CONFIG)
    if len(encoded_md.encode("utf-8")) > MAX_REPORT_BYTES:
        raise FtwError(f"Markdown 报告超过体积上限 {MAX_REPORT_BYTES} 字节", code=EXIT_CONFIG)
    fs.atomic_write_text(json_path, encoded_json)
    try:
        fs.atomic_write_text(md_path, encoded_md)
    except BaseException:
        json_path.unlink(missing_ok=True)
        raise


def _audit_entry(report: Mapping[str, Any]) -> dict[str, Any]:
    ft_meta = report["snapshots"]["new_finetuned"]
    new_model_id = (
        ft_meta["model_id"] if ft_meta is not None else report["snapshots"]["new_base"]["model_id"]
    )
    return {
        "action": "upgrade_regression.compare",
        "report_id": report["report_id"],
        "verdict": report["verdict"],
        "primary_metric": report["primary_metric"],
        "old_model_id": report["snapshots"]["old_finetuned"]["model_id"],
        "new_model_id": new_model_id,
        "json_path": report["json_path"],
        "md_path": report["md_path"],
    }


def _persist_report(
    root: Path,
    name: str,
    proj_dir: Path,
    report: dict[str, Any],
) -> dict[str, Any]:
    reports_dir = _reports_dir(root, proj_dir)
    report_id = _allocate_report_id(reports_dir)
    if not REPORT_ID_RE.fullmatch(report_id):
        raise FtwError(f"生成的报告 ID 非法：{report_id}", code=EXIT_CONFIG)
    json_path = reports_dir / f"{report_id}.json"
    md_path = reports_dir / f"{report_id}.md"
    paths.assert_no_symlink_chain(json_path, root)
    paths.assert_no_symlink_chain(md_path, root)
    paths.assert_no_symlink_chain(root / "agent" / "audit" / f"{name}.jsonl", root)
    if json_path.exists() or md_path.exists():
        raise FtwError(f"回归报告不可覆盖：{report_id}", code=EXIT_CONFIG)
    json_rel, md_rel = f"{REPORTS_REL_DIR}/{report_id}.json", f"{REPORTS_REL_DIR}/{report_id}.md"
    report.update({"report_id": report_id, "saved": True, "json_path": json_rel, "md_path": md_rel})
    encoded_json = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_immutable_pair(json_path, md_path, encoded_json, _render_markdown(report))
    try:
        report["audit_ref"] = lifecycle.append_project_audit(root, name, _audit_entry(report))
    except BaseException:
        json_path.unlink(missing_ok=True)
        md_path.unlink(missing_ok=True)
        raise
    return report


def _snapshot_meta(snap: EvalSnapshot) -> dict[str, Any]:
    return {
        "label": snap.label,
        "model_id": snap.model_id,
        "exp_id": snap.exp_id,
        "sample_count": len(snap.samples),
        "metrics": {key: round(val, 6) for key, val in sorted(snap.metrics.items())},
    }


def _hash_frozen_test_only(project_dir: Path, root: Path) -> str | None:
    """仅校验冻结 test.jsonl 软链链与有界流式 SHA-256，跳过 data_quality.json 与行计数。"""
    validated_dir = project_dir / "datasets" / "validated"
    test_path = project_dir / TEST_DATASET_REL
    paths.assert_no_symlink_chain(validated_dir, root)
    paths.assert_no_symlink_chain(test_path, root)
    if not test_path.is_file():
        return None
    digest = hashlib.sha256()
    total = 0
    with test_path.open("rb") as handle:
        while chunk := handle.read(fs.DEFAULT_HASH_CHUNK_BYTES):
            total += len(chunk)
            if total > MAX_TEST_SPLIT_BYTES:
                raise FtwError(
                    f"冻结测试集 {TEST_DATASET_REL} 超过体积上限 {MAX_TEST_SPLIT_BYTES} 字节",
                    code=EXIT_PARSE,
                )
            digest.update(chunk)
    return digest.hexdigest().lower()


def _verify_expected_test_sha256(
    root: Path, proj_dir: Path, expected_sha256: str | None
) -> bool | None:
    if expected_sha256 is None:
        return None
    actual_sha256 = _hash_frozen_test_only(proj_dir, root)
    if actual_sha256 is None:
        raise FtwError(
            f"冻结测试集缺失：{TEST_DATASET_REL}（无法校验 expected_test_sha256）",
            code=EXIT_LEAK,
            hint="请先完成数据构建并锁定 test.jsonl 后再执行对比",
        )
    if actual_sha256 != expected_sha256:
        raise FtwError(
            f"冻结测试集 SHA-256 不匹配：期望 {expected_sha256}，实际 {actual_sha256}",
            code=EXIT_LEAK,
            hint="冻结测试集可能已被篡改或替换，请重新执行 plan 核验哈希（R2）",
        )
    return True


def _build_compare_report(
    name: str,
    actor: str,
    req: UpgradeCompareRequest,
    stats: tuple[dict[str, Any], dict[str, Any] | None],
    test_sha256_verified: bool | None = None,
) -> dict[str, Any]:
    base_stats, ft_stats = stats
    active_stats = ft_stats if ft_stats is not None else base_stats
    compared_against = "new_finetuned" if ft_stats is not None else "new_base"
    old_val = req.old_finetuned.metrics.get(req.primary_metric)
    base_val = req.new_base.metrics.get(req.primary_metric)
    ft_val = req.new_finetuned.metrics.get(req.primary_metric) if req.new_finetuned else None
    verdict, reason = _decide_verdict(
        req,
        _VerdictInputs(
            old_val=old_val,
            base_val=base_val,
            ft_val=ft_val,
            base_regression_rate=float(base_stats["regression_rate"]),
            ft_regression_rate=float(ft_stats["regression_rate"]) if ft_stats is not None else None,
        ),
    )
    return {
        "report_id": None,
        "saved": False,
        "project": name,
        "actor": actor,
        "created_at": _now_iso(),
        "primary_metric": req.primary_metric,
        "direction": "lower" if req.primary_metric in LOWER_IS_BETTER else "higher",
        "thresholds": {"min_gain": req.min_gain, "max_regression_rate": req.max_regression_rate},
        "verdict": verdict,
        "verdict_reason": reason,
        "compared_against": compared_against,
        "base_vs_old_regression_rate": base_stats["regression_rate"],
        "test_sha256_verified": test_sha256_verified,
        "snapshots": {
            "old_finetuned": _snapshot_meta(req.old_finetuned),
            "new_base": _snapshot_meta(req.new_base),
            "new_finetuned": _snapshot_meta(req.new_finetuned) if req.new_finetuned else None,
        },
        "metric_deltas": _compute_metric_deltas(req),
        "sample_comparison": active_stats,
        "json_path": None,
        "md_path": None,
        "audit_ref": None,
    }


def compare_three_way(
    root: Path,
    name: str,
    req: UpgradeCompareRequest,
    *,
    actor: str = "web",
) -> dict[str, Any]:
    """执行三方回归对比与确定性判定；save=False 时保证零磁盘写入。"""
    proj_dir = _project_path(root, name)
    verified = _verify_expected_test_sha256(root, proj_dir, req.expected_test_sha256)
    base_stats = _compare_samples(req.old_finetuned, req.new_base, req.primary_metric)
    ft_stats = (
        _compare_samples(req.old_finetuned, req.new_finetuned, req.primary_metric)
        if req.new_finetuned is not None
        else None
    )
    report = _build_compare_report(name, actor, req, (base_stats, ft_stats), verified)
    if not req.save:
        return report
    return _persist_report(root, name, proj_dir, report)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _summarize_report_dict(report_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    snaps = _as_dict(payload.get("snapshots"))
    old_s = _as_dict(snaps.get("old_finetuned"))
    base_s = _as_dict(snaps.get("new_base"))
    ft_s = _as_dict(snaps.get("new_finetuned"))
    sc = _as_dict(payload.get("sample_comparison"))
    return {
        "report_id": report_id,
        "created_at": payload.get("created_at"),
        "verdict": payload.get("verdict"),
        "verdict_reason": payload.get("verdict_reason"),
        "primary_metric": payload.get("primary_metric"),
        "old_model_id": old_s.get("model_id"),
        "new_base_model_id": base_s.get("model_id"),
        "new_finetuned_model_id": ft_s.get("model_id") if ft_s else None,
        "regression_rate": sc.get("regression_rate"),
        "scored_count": sc.get("scored_count"),
        "json_path": f"{REPORTS_REL_DIR}/{report_id}.json",
        "md_path": f"{REPORTS_REL_DIR}/{report_id}.md",
    }


def _read_report_json(root: Path, json_path: Path) -> dict[str, Any] | None:
    paths.assert_no_symlink_chain(json_path, root)
    if not json_path.is_file():
        return None
    try:
        raw_bytes = _read_bounded_bytes(json_path, MAX_REPORT_BYTES)
        if raw_bytes is None:
            return None
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def list_upgrade_reports(root: Path, name: str, *, limit: int = 20) -> list[dict[str, Any]]:
    """列出工程下不可变基座换代报告摘要（最新在前，拒绝目录软链与非法条目）。"""
    if isinstance(limit, bool) or not isinstance(limit, int) or not (
        MIN_REPORT_LIST_LIMIT <= limit <= MAX_REPORT_LIST_LIMIT
    ):
        raise FtwError(
            f"limit 必须在 {MIN_REPORT_LIST_LIMIT}..{MAX_REPORT_LIST_LIMIT} 之间",
            code=EXIT_CONFIG,
        )
    proj_dir = _project_path(root, name)
    reports_dir = _reports_dir(root, proj_dir)
    if not reports_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(reports_dir.iterdir()):
        if entry.suffix != ".json" or not REPORT_ID_RE.fullmatch(entry.stem):
            continue
        if entry.is_symlink():
            continue
        payload = _read_report_json(root, entry)
        if payload is not None:
            items.append(_summarize_report_dict(entry.stem, payload))
    items.sort(
        key=lambda item: (str(item.get("created_at") or ""), str(item.get("report_id") or "")),
        reverse=True,
    )
    return items[:limit]


def get_upgrade_report(root: Path, name: str, report_id: str) -> dict[str, Any] | None:
    """按 report_id 读取单份不可变回归报告；ID 非法或路径含软链抛出 EXIT_CONFIG，缺失返回 None。"""
    proj_dir = _project_path(root, name)
    if not REPORT_ID_RE.fullmatch(report_id):
        raise FtwError(f"回归报告 ID 不合法：{report_id!r}", code=EXIT_CONFIG)
    reports_dir = _reports_dir(root, proj_dir)
    json_path = reports_dir / f"{report_id}.json"
    paths.assert_no_symlink_chain(json_path, root)
    if not json_path.is_file():
        return None
    try:
        raw_bytes = _read_bounded_bytes(json_path, MAX_REPORT_BYTES)
    except OSError as exc:
        raise FtwError(f"回归报告无法读取：{report_id}", code=EXIT_CONFIG) from exc
    if raw_bytes is None:
        raise FtwError(f"回归报告超过体积上限 {MAX_REPORT_BYTES} 字节", code=EXIT_CONFIG)
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FtwError(f"回归报告无法读取：{report_id}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict):
        raise FtwError(f"回归报告顶层必须是对象：{report_id}", code=EXIT_CONFIG)
    return payload
