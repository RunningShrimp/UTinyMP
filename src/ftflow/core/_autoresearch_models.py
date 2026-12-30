"""Safe-AutoResearch Pydantic 模型、参数校验与评测失败聚类叶模块。

由 `autoresearch.py` 拆出：
- 严格无环：本模块不得反向 import `autoresearch.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator

from ftflow.core import paths
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.spec import Strict

RUN_ID_RE = re.compile(r"^ar-[0-9a-f]{12}$")
SAFE_REF_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SAFE_TAG_RE = re.compile(r"[^a-z0-9_]+")
ASCII_HEAD_RE = re.compile(r"^[a-z]{2,16}")
CJK_HEAD_RE = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]{2,4}")
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

EVAL_REPORT_REL = Path("reports") / "evaluation.json"
MAX_EVAL_REPORT_BYTES = 2 * 1024 * 1024
MAX_ALLOWED_BUDGET = 10000.0
MAX_ROUNDS_LIMIT = 20
MAX_NO_IMPROVE_LIMIT = 10

LOW_F1_THRESHOLD = 0.6
MAX_CLUSTERS_DEFAULT = 5
MAX_SAMPLE_PROMPTS_PER_CLUSTER = 3
MAX_PROMPT_PREVIEW_CHARS = 160
MIN_SUGGESTED_SYNTH = 5
MAX_SUGGESTED_SYNTH = 50
SYNTH_PER_SAMPLE = 5
LONG_CONTEXT_CHARS = 200

MUTATION_WHITELIST = frozenset(
    {
        "learning_rate",
        "lora_rank",
        "num_epochs",
        "cutoff_len",
        "batch_size",
        "grad_accum",
        "failure_synth_count",
    }
)
_NUMERIC_INT_MUTATIONS = frozenset(
    {"lora_rank", "num_epochs", "cutoff_len", "batch_size", "grad_accum", "failure_synth_count"}
)

Currency = Literal["CNY", "USD"]
MetricName = Literal["eval_loss", "char_f1", "grpo_reward", "judge_win_rate"]
RoundStatus = Literal["succeeded", "failed", "skipped"]
SessionStatus = Literal["active", "stopped_budget", "stopped_converged", "rolled_back"]


class AutoResearchNotFoundError(FtwError):
    """AutoResearch 会话不存在（API 边界映射为 HTTP 404）。"""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("数值字段不接受布尔值（bool）")
    return value


def _check_finite(value: float | None) -> float | None:
    if value is not None and not math.isfinite(value):
        raise ValueError("数值必须为有限浮点数（禁止 NaN/Infinity）")
    return value


def _to_decimal(value: float | int) -> Decimal:
    if isinstance(value, bool):
        raise FtwError("金额/指标数值不接受布尔值", code=EXIT_CONFIG)
    if isinstance(value, float) and not math.isfinite(value):
        raise FtwError("金额/指标数值必须有限", code=EXIT_CONFIG)
    return Decimal(str(value))


def _fmt_decimal(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    return "0" if text in {"-0", "-0.0", ""} else text


def _validate_mutation_dict(mutation: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(mutation, dict):
        raise ValueError("mutation 必须是 JSON 对象")
    unknown = sorted(k for k in mutation if k not in MUTATION_WHITELIST)
    if unknown:
        raise ValueError(f"mutation 包含白名单外字段：{', '.join(unknown)}")
    cleaned: dict[str, Any] = {}
    for key, val in mutation.items():
        if isinstance(val, bool):
            raise ValueError(f"mutation.{key} 不接受布尔值")
        if key in _NUMERIC_INT_MUTATIONS:
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"mutation.{key} 必须是正整数")
        elif key == "learning_rate":
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)) or val <= 0:
                raise ValueError("mutation.learning_rate 必须是正的有限数值")
            val = float(val)
        cleaned[key] = val
    return cleaned


class AutoResearchBudget(Strict):
    """预算上限与早停约束（禁止 bool 与非有限浮点）。"""

    max_budget: float = Field(gt=0.0, le=MAX_ALLOWED_BUDGET, allow_inf_nan=False)
    currency: Currency = "CNY"
    max_rounds: int = Field(ge=1, le=MAX_ROUNDS_LIMIT)
    cost_per_round_estimate: float = Field(gt=0.0, allow_inf_nan=False)
    max_consecutive_no_improve: int = Field(default=3, ge=1, le=MAX_NO_IMPROVE_LIMIT)

    @field_validator(
        "max_budget",
        "max_rounds",
        "cost_per_round_estimate",
        "max_consecutive_no_improve",
        mode="before",
    )
    @classmethod
    def _no_bool(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("max_budget", "cost_per_round_estimate", mode="after")
    @classmethod
    def _finite_budget(cls, value: float) -> float:
        checked = _check_finite(value)
        assert checked is not None
        return checked


class AutoResearchGoal(Strict):
    """优化目标指标与最小有效改善幅度。"""

    metric: MetricName
    target_value: float = Field(allow_inf_nan=False)
    min_delta: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @field_validator("target_value", "min_delta", mode="before")
    @classmethod
    def _no_bool(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("target_value", "min_delta", mode="after")
    @classmethod
    def _finite_goal(cls, value: float) -> float:
        checked = _check_finite(value)
        assert checked is not None
        return checked


class AutoResearchPlanRequest(Strict):
    """Safe-AutoResearch 预演或创建会话请求体。"""

    goal: AutoResearchGoal
    budget: AutoResearchBudget
    allow_failure_driven_synth: bool = True
    confirm: bool = False
    note: str = Field(default="", max_length=500)


class RoundOutcomeInput(Strict):
    """单轮实验结果上报载荷。"""

    round_index: int = Field(ge=1)
    status: RoundStatus
    exp_id: str | None = Field(default=None, max_length=64)
    dataset_version: str | None = Field(default=None, max_length=64)
    mutation: dict[str, Any] = Field(default_factory=dict)
    metric_value: float | None = Field(default=None, allow_inf_nan=False)
    cost_spent: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    currency: Currency = "CNY"
    evidence_path: str | None = Field(default=None, max_length=500)
    reason: str = Field(default="", max_length=500)

    @field_validator("round_index", "metric_value", "cost_spent", mode="before")
    @classmethod
    def _no_bool(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("metric_value", "cost_spent", mode="after")
    @classmethod
    def _finite_outcome(cls, value: float | None) -> float | None:
        return _check_finite(value)

    @field_validator("mutation", mode="after")
    @classmethod
    def _check_mutation(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_mutation_dict(value)

    @field_validator("exp_id", "dataset_version", mode="after")
    @classmethod
    def _check_safe_ref_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if ".." in value or not SAFE_REF_ID_RE.fullmatch(value):
            raise ValueError("标识符仅允许字母、数字、点、下划线和连字符（1..64），且禁止 '..'")
        return value


class AutoResearchRollbackRequest(Strict):
    """非破坏性回滚请求体（收敛 rollback_autoresearch 参数至 <= 5）。"""

    target_round: int | None = Field(default=None, ge=1)
    confirm: bool = False
    note: str = Field(default="", max_length=500)

    @field_validator("target_round", mode="before")
    @classmethod
    def _no_bool(cls, value: Any) -> Any:
        return _reject_bool(value)


class AutoResearchRoundRecord(Strict):
    """已落盘的单轮结果记录。"""

    round_index: int = Field(ge=1)
    status: RoundStatus
    exp_id: str | None = None
    dataset_version: str | None = None
    mutation: dict[str, Any] = Field(default_factory=dict)
    metric_value: float | None = Field(default=None, allow_inf_nan=False)
    cost_spent: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    currency: Currency = "CNY"
    evidence_path: str | None = None
    reason: str = ""
    improved: bool = False
    recorded_at: str

    @field_validator("round_index", "metric_value", "cost_spent", mode="before")
    @classmethod
    def _no_bool(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("metric_value", "cost_spent", mode="after")
    @classmethod
    def _finite_record(cls, value: float | None) -> float | None:
        return _check_finite(value)

    @field_validator("mutation", mode="after")
    @classmethod
    def _check_mutation(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_mutation_dict(value)


class AutoResearchSession(Strict):
    """Safe-AutoResearch 会话持久化结构。"""

    run_id: str = Field(pattern=r"^ar-[0-9a-f]{12}$")
    project: str
    status: SessionStatus = "active"
    goal: AutoResearchGoal
    budget: AutoResearchBudget
    allow_failure_driven_synth: bool = True
    note: str = ""
    actor: str = "web"
    baseline_spec_sha256: str = ""
    baseline_exp_id: str | None = None
    total_cost: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    rounds: list[AutoResearchRoundRecord] = Field(default_factory=list)
    best_round: int | None = Field(default=None, ge=1)
    best_metric_value: float | None = Field(default=None, allow_inf_nan=False)
    consecutive_no_improve: int = Field(default=0, ge=0)
    stop_reason: str = ""
    failure_clusters: list[dict[str, Any]] = Field(default_factory=list)
    next_mutation: dict[str, Any] = Field(default_factory=dict)
    rolled_back_to_round: int | None = Field(default=None, ge=1)
    rolled_back_at: str | None = None
    created_at: str
    updated_at: str

    @field_validator(
        "total_cost",
        "best_round",
        "best_metric_value",
        "consecutive_no_improve",
        "rolled_back_to_round",
        mode="before",
    )
    @classmethod
    def _no_bool(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("total_cost", "best_metric_value", mode="after")
    @classmethod
    def _finite_session(cls, value: float | None) -> float | None:
        return _check_finite(value)


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise FtwError(f"非法的 AutoResearch run_id：{run_id!r}", code=EXIT_CONFIG)
    return run_id


def _validate_evidence_path(evidence_path: str | None) -> str | None:
    if evidence_path is None:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in evidence_path):
        raise FtwError("evidence_path 不能包含控制字符", code=EXIT_CONFIG)
    cleaned = evidence_path.strip()
    if not cleaned:
        return None
    if cleaned.startswith(("/", "\\")) or WINDOWS_DRIVE_RE.match(cleaned):
        raise FtwError("evidence_path 必须是工程内相对路径", code=EXIT_CONFIG)
    normalized = cleaned.replace("\\", "/")
    if any(part == ".." for part in normalized.split("/")):
        raise FtwError("evidence_path 不能包含路径穿越（..）", code=EXIT_CONFIG)
    return normalized


def _read_bounded_json(path: Path, max_bytes: int) -> dict[str, Any] | None:
    try:
        if not path.is_file() or path.stat().st_size > max_bytes:
            return None
        with path.open("rb") as handle:
            raw = handle.read(max_bytes + 1)
    except OSError:
        return None
    if len(raw) > max_bytes:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _cluster_key(row: dict[str, Any], prompt: str) -> str:
    for field in ("category", "tag", "task_type"):
        raw = row.get(field)
        if isinstance(raw, str) and raw.strip():
            slug = SAFE_TAG_RE.sub("_", raw.strip().lower()).strip("_")[:24]
            if slug:
                return f"tag_{slug}"
    lower = prompt.lower()
    if "json" in lower:
        return "format_json"
    if "```" in prompt or "sql" in lower or "python" in lower or "代码" in prompt:
        return "code_or_sql"
    if len(prompt) >= LONG_CONTEXT_CHARS:
        return "long_context"
    norm = prompt.strip().lower()
    ascii_hit = ASCII_HEAD_RE.match(norm)
    if ascii_hit:
        return f"topic_{ascii_hit.group(0)}"
    cjk_hit = CJK_HEAD_RE.match(norm)
    if cjk_hit:
        return f"topic_{cjk_hit.group(0)}"
    return "general_low_f1"


def _collect_failed_samples(payload: dict[str, Any]) -> list[tuple[str, float, str]]:
    ft_sec = payload.get("finetuned")
    base_sec = payload.get("base")
    ft_samples = ft_sec.get("samples") if isinstance(ft_sec, dict) else None
    if not isinstance(ft_samples, list):
        return []
    base_samples = base_sec.get("samples") if isinstance(base_sec, dict) else None
    failures: list[tuple[str, float, str]] = []
    for idx, f_row in enumerate(ft_samples):
        if not isinstance(f_row, dict):
            continue
        ft_f1 = _finite_number(f_row.get("f1"))
        prompt = str(f_row.get("prompt") or "").strip()
        if ft_f1 is None or not prompt:
            continue
        base_f1: float | None = None
        if isinstance(base_samples, list) and idx < len(base_samples):
            b_row = base_samples[idx]
            if isinstance(b_row, dict) and str(b_row.get("prompt") or "").strip() == prompt:
                base_f1 = _finite_number(b_row.get("f1"))
        regressed = base_f1 is not None and ft_f1 < base_f1
        if ft_f1 < LOW_F1_THRESHOLD or regressed:
            failures.append((_cluster_key(f_row, prompt), ft_f1, prompt))
    return failures


def extract_failure_clusters(
    project_dir: Path, *, max_clusters: int = MAX_CLUSTERS_DEFAULT
) -> list[dict[str, Any]]:
    """安全读取 reports/evaluation.json（<=2 MiB、拒软链）并确定性聚类低 F1/退化样本。"""
    if isinstance(max_clusters, bool) or max_clusters <= 0:
        return []
    eval_path = project_dir / EVAL_REPORT_REL
    paths.assert_no_symlink_chain(eval_path, project_dir)
    payload = _read_bounded_json(eval_path, MAX_EVAL_REPORT_BYTES)
    if payload is None:
        return []
    buckets: dict[str, list[tuple[float, str]]] = {}
    for cid, f1_val, prompt in _collect_failed_samples(payload):
        buckets.setdefault(cid, []).append((f1_val, prompt))
    clusters: list[dict[str, Any]] = []
    for cid, items in buckets.items():
        items.sort(key=lambda pair: (pair[0], pair[1]))
        prompts: list[str] = []
        for _, prompt in items:
            preview = prompt[:MAX_PROMPT_PREVIEW_CHARS]
            if preview not in prompts:
                prompts.append(preview)
            if len(prompts) >= MAX_SAMPLE_PROMPTS_PER_CLUSTER:
                break
        avg_f1 = round(sum(pair[0] for pair in items) / len(items), 4)
        suggested = max(
            MIN_SUGGESTED_SYNTH,
            min(MAX_SUGGESTED_SYNTH, len(items) * SYNTH_PER_SAMPLE),
        )
        clusters.append(
            {
                "cluster_id": cid,
                "count": len(items),
                "avg_f1": avg_f1,
                "sample_prompts": prompts,
                "suggested_synth_count": suggested,
            }
        )
    clusters.sort(key=lambda item: (-int(item["count"]), float(item["avg_f1"]), item["cluster_id"]))
    return clusters[:max_clusters]
