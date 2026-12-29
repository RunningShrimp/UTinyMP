"""Safe-AutoResearch 有限预算过夜实验循环（状态机、预算闸门与失败聚类）。

严守分层边界（AGENTS §3.1）：零反向依赖 api/supervisor/runtime/agent/deploy/cli/adapters，
零引擎名字面量。全部金额使用 Decimal 精确核算，写入走原子替换并落只增审计日志。

状态与终止优先级（record_round_outcome）：
1. 累计花费 > max_budget → stopped_budget（超支立即熔断）
2. 本轮成功且达到 goal.target_value → stopped_converged
3. 累计轮次 >= max_rounds 或累计花费 >= max_budget → stopped_budget
4. 连续无有效提升 >= max_consecutive_no_improve → stopped_converged
"""

from __future__ import annotations

import json
import math
import re
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, field_validator

from ftflow.core import audit, fs, jobs, lifecycle, locks, paths, runner, spec, workspace
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_BUDGET,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_INVALID_STATE,
    EXIT_LEAK,
    FtwError,
)
from ftflow.core.spec import Strict

RUN_ID_RE = re.compile(r"^ar-[0-9a-f]{12}$")
EXP_DIR_RE = re.compile(r"^exp-(\d+)$")
SAFE_REF_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SAFE_TAG_RE = re.compile(r"[^a-z0-9_]+")
ASCII_HEAD_RE = re.compile(r"^[a-z]{2,16}")
CJK_HEAD_RE = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]{2,4}")
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

AUTORESEARCH_REL_DIR = Path("experiments") / "autoresearch"
SESSION_FILE = "session.json"
EVAL_REPORT_REL = Path("reports") / "evaluation.json"
MAX_EVAL_REPORT_BYTES = 2 * 1024 * 1024
MAX_SESSION_FILE_BYTES = 2 * 1024 * 1024
MAX_ALLOWED_BUDGET = 10000.0
MAX_ROUNDS_LIMIT = 20
MAX_NO_IMPROVE_LIMIT = 10
MAX_LIST_LIMIT = 100
DEFAULT_LIST_LIMIT = 20

LOW_F1_THRESHOLD = 0.6
MAX_CLUSTERS_DEFAULT = 5
MAX_SAMPLE_PROMPTS_PER_CLUSTER = 3
MAX_PROMPT_PREVIEW_CHARS = 160
MIN_SUGGESTED_SYNTH = 5
MAX_SUGGESTED_SYNTH = 50
SYNTH_PER_SAMPLE = 5
LONG_CONTEXT_CHARS = 200

DEFAULT_LR = 2e-4
MIN_LR = 1e-6
MAX_LR = 1e-2
DEFAULT_LORA_RANK = 16
MAX_LORA_RANK = 64
FALLBACK_HIGH_RANK = 32
DEFAULT_EPOCHS = 3
MAX_EPOCHS = 10
DEFAULT_CUTOFF_LEN = 1024
MAX_CUTOFF_LEN = 4096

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
_HYPER_KEY_ALIASES: dict[str, str] = {
    "lr": "learning_rate",
    "epochs": "num_epochs",
    "lora_r": "lora_rank",
}
LOWER_IS_BETTER_METRICS = frozenset({"eval_loss"})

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


def _project_dir(root: Path, name: str) -> Path:
    workspace.validate_project_name(name)
    project_dir = root / "projects" / name
    paths.assert_no_symlink_chain(project_dir, root)
    manifest = project_dir / "project.yaml"
    paths.assert_no_symlink_chain(manifest, root)
    if not project_dir.is_dir() or not manifest.is_file():
        raise FtwError(f"工程不存在：{name}", code=EXIT_CONFIG)
    return project_dir


def _session_path(root: Path, project_dir: Path, run_id: str) -> Path:
    _validate_run_id(run_id)
    target = project_dir / AUTORESEARCH_REL_DIR / run_id / SESSION_FILE
    paths.assert_no_symlink_chain(target, root)
    return target


def _write_session(root: Path, project_dir: Path, session: AutoResearchSession) -> None:
    target = _session_path(root, project_dir, session.run_id)
    payload = json.dumps(session.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    fs.atomic_write_text(target, payload)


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


def _load_session_required(root: Path, project_dir: Path, run_id: str) -> AutoResearchSession:
    target = _session_path(root, project_dir, run_id)
    if not target.is_file():
        raise AutoResearchNotFoundError(f"AutoResearch 会话不存在：{run_id}", code=EXIT_CONFIG)
    raw = _read_bounded_json(target, MAX_SESSION_FILE_BYTES)
    if raw is None:
        raise FtwError(f"AutoResearch 会话文件损坏或超大：{run_id}", code=EXIT_CONFIG)
    try:
        return AutoResearchSession.model_validate(raw)
    except ValidationError as exc:
        raise FtwError(f"AutoResearch 会话格式非法：{run_id}", code=EXIT_CONFIG) from exc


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


def _filter_baseline_hyper(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {}
    out: dict[str, Any] = {}
    for key, val in raw.items():
        canonical = _HYPER_KEY_ALIASES.get(key, key)
        if canonical not in MUTATION_WHITELIST or isinstance(val, bool):
            continue
        if canonical in _NUMERIC_INT_MUTATIONS and isinstance(val, int) and val > 0:
            out[canonical] = val
        elif canonical == "learning_rate":
            num = _finite_number(val)
            if num is not None and num > 0:
                out[canonical] = num
    return out


def _baseline_hyperparameters(project_dir: Path) -> dict[str, Any]:
    project, errors = spec.load_project(project_dir / "project.yaml")
    if errors:
        return {}
    base = _filter_baseline_hyper(project.training.hyperparameters)
    if "lora_rank" not in base and project.training.steps:
        lora = getattr(project.training.steps[0], "lora", None)
        rank = getattr(lora, "rank", None) if lora is not None else None
        if isinstance(rank, int) and not isinstance(rank, bool) and rank > 0:
            base["lora_rank"] = rank
    return base


def _select_mutation_changes(
    session: AutoResearchSession, base: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    round_num = len(session.rounds) + 1
    base_lr = float(base.get("learning_rate", DEFAULT_LR))
    base_rank = int(base.get("lora_rank", DEFAULT_LORA_RANK))
    base_epochs = int(base.get("num_epochs", DEFAULT_EPOCHS))
    base_cutoff = int(base.get("cutoff_len", DEFAULT_CUTOFF_LEN))
    last_mutation = session.rounds[-1].mutation if session.rounds else {}
    synth_count = (
        int(session.failure_clusters[0].get("suggested_synth_count", MIN_SUGGESTED_SYNTH))
        if session.allow_failure_driven_synth and session.failure_clusters
        else 0
    )
    changes: dict[str, Any] = {}
    if round_num == 1:
        changes["learning_rate"] = max(MIN_LR, min(MAX_LR, round(base_lr * 0.8, 8)))
        if synth_count > 0:
            changes["failure_synth_count"] = max(
                MIN_SUGGESTED_SYNTH, min(MAX_SUGGESTED_SYNTH, synth_count)
            )
        return changes, "首轮小幅收敛学习率并优先针对失败聚类补样（不触碰 test.jsonl）。"
    if round_num == 2 or (
        session.consecutive_no_improve >= 1 and "lora_rank" not in last_mutation
    ):
        new_rank = (
            min(MAX_LORA_RANK, base_rank * 2) if base_rank < MAX_LORA_RANK else FALLBACK_HIGH_RANK
        )
        changes["lora_rank"] = new_rank
        return changes, "调整 LoRA rank 以提升表达能力；按 R9 需基于新实验目录重新训练。"
    if round_num % 3 == 0:
        changes["num_epochs"] = min(MAX_EPOCHS, base_epochs + 1)
        return changes, "适度增加训练轮数以验证欠拟合假设。"
    changes["cutoff_len"] = min(MAX_CUTOFF_LEN, base_cutoff + 512)
    if synth_count > 0:
        changes["failure_synth_count"] = max(
            MIN_SUGGESTED_SYNTH, min(MAX_SUGGESTED_SYNTH, synth_count)
        )
    return changes, "扩展上下文截断长度并按失败聚类补充训练样本。"


def propose_next_mutation(
    session: AutoResearchSession,
    *,
    baseline_hyper: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """仅基于白名单生成下一轮候选变更；修改 lora_rank 时标记 requires_fresh_exp=True（R9）。"""
    base = _filter_baseline_hyper(baseline_hyper)
    raw_changes, rationale = _select_mutation_changes(session, base)
    changes = {k: v for k, v in raw_changes.items() if k in MUTATION_WHITELIST}
    base_rank = base.get("lora_rank")
    requires_fresh = "lora_rank" in changes and (
        base_rank is None or changes["lora_rank"] != base_rank
    )
    return {
        "changes": changes,
        "requires_fresh_exp": requires_fresh,
        "touches_test_set": False,
        "rationale": rationale,
    }


def _budget_math(budget: AutoResearchBudget) -> tuple[int, Decimal, Decimal]:
    max_dec = _to_decimal(budget.max_budget)
    est_dec = _to_decimal(budget.cost_per_round_estimate)
    if max_dec < est_dec:
        affordable = 0
    elif max_dec >= est_dec * Decimal(budget.max_rounds):
        # 短路避免极端小单价（如 1e-29）触发 Decimal.DivisionImpossible。
        affordable = budget.max_rounds
    else:
        affordable = int(max_dec // est_dec)
    eff_rounds = min(budget.max_rounds, affordable)
    return eff_rounds, est_dec, est_dec * Decimal(eff_rounds)


def _latest_exp_id(project_dir: Path) -> str | None:
    exp_root = project_dir / "experiments"
    if exp_root.is_symlink() or not exp_root.is_dir():
        return None
    best: tuple[int, str] | None = None
    for entry in exp_root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        match = EXP_DIR_RE.fullmatch(entry.name)
        if match is None:
            continue
        num = int(match.group(1))
        if best is None or num > best[0]:
            best = (num, entry.name)
    return best[1] if best is not None else None


def plan_autoresearch(root: Path, name: str, req: AutoResearchPlanRequest) -> dict[str, Any]:
    """零副作用预演 Safe-AutoResearch 计划：Decimal 预算、R2 预检与失败聚类预览。"""
    project_dir = _project_dir(root, name)
    leak = audit.audit_overlaps(project_dir, require_splits=False)
    active = jobs.active_project_jobs(root, name)
    clusters = extract_failure_clusters(project_dir)
    eff_rounds, est_dec, worst_dec = _budget_math(req.budget)
    warnings: list[str] = []
    if eff_rounds == 0:
        warnings.append("max_budget 小于单轮估算成本，无法执行任何轮次")
    if active:
        ids = ", ".join(job.id for job in active[:5])
        warnings.append(f"工程存在活跃任务（{ids}），启动前需等待结束（R1/R6）")
    if not leak["ok"]:
        warnings.append(f"R2 防泄露审计异常：{leak['message']}")
    elif leak["missing_splits"]:
        warnings.append(f"缺少分片（正式启动将阻断）：{', '.join(leak['missing_splits'])}")
    schedule = [
        {
            "round_index": idx,
            "estimated_cost": float(est_dec),
            "cumulative_cost_estimate": float(est_dec * Decimal(idx)),
        }
        for idx in range(1, eff_rounds + 1)
    ]
    return {
        "project": name,
        "goal": req.goal.model_dump(mode="json"),
        "budget": req.budget.model_dump(mode="json"),
        "allow_failure_driven_synth": req.allow_failure_driven_synth,
        "effective_max_rounds": eff_rounds,
        "worst_case_cost": float(worst_dec),
        "worst_case_cost_decimal": _fmt_decimal(worst_dec),
        "round_schedule": schedule,
        "failure_clusters": clusters,
        "leak_audit": {
            "ok": bool(leak["ok"]),
            "exit_code": int(leak["exit_code"]),
            "missing_splits": list(leak["missing_splits"]),
            "overlap_count": len(leak["overlaps"]),
            "message": str(leak["message"]),
        },
        "active_job_ids": [job.id for job in active],
        "warnings": warnings,
        "requires_approval": True,
        "dry_run": True,
    }


def _new_run_id(sessions_dir: Path) -> str:
    while True:
        candidate = f"ar-{uuid.uuid4().hex[:12]}"
        if not (sessions_dir / candidate).exists():
            return candidate


def _ensure_no_active_jobs(root: Path, name: str) -> None:
    active = jobs.active_project_jobs(root, name)
    if active:
        ids = ", ".join(job.id for job in active[:5])
        raise FtwError(
            f"工程 {name} 存在活跃任务（{ids}），拒绝启动 AutoResearch 循环",
            code=EXIT_CONCURRENT,
            hint="请等待活跃任务结束或先停止任务（R1/R6）",
        )


def _build_and_save_session(
    root: Path,
    project_dir: Path,
    req: AutoResearchPlanRequest,
    actor: str,
) -> AutoResearchSession:
    name = project_dir.name
    sessions_dir = project_dir / AUTORESEARCH_REL_DIR
    paths.assert_no_symlink_chain(sessions_dir, root)
    run_id = _new_run_id(sessions_dir)
    now = _now_iso()
    spec_hash = fs.sha256_file(project_dir / "project.yaml")
    baseline_exp = _latest_exp_id(project_dir)
    clusters = extract_failure_clusters(project_dir) if req.allow_failure_driven_synth else []
    session = AutoResearchSession(
        run_id=run_id,
        project=name,
        goal=req.goal,
        budget=req.budget,
        allow_failure_driven_synth=req.allow_failure_driven_synth,
        note=req.note,
        actor=actor,
        baseline_spec_sha256=spec_hash,
        baseline_exp_id=baseline_exp,
        failure_clusters=clusters,
        created_at=now,
        updated_at=now,
    )
    proposal = propose_next_mutation(session, baseline_hyper=_baseline_hyperparameters(project_dir))
    session = session.model_copy(update={"next_mutation": proposal})
    _write_session(root, project_dir, session)
    lifecycle.append_project_audit(
        root,
        name,
        {
            "action": "autoresearch.create",
            "run_id": run_id,
            "actor": actor,
            "max_budget": req.budget.max_budget,
            "currency": req.budget.currency,
            "max_rounds": req.budget.max_rounds,
            "baseline_spec_sha256": spec_hash,
            "baseline_exp_id": baseline_exp,
        },
    )
    return session


def create_autoresearch_session(
    root: Path,
    name: str,
    req: AutoResearchPlanRequest,
    *,
    actor: str = "web",
) -> AutoResearchSession:
    """校验 R4/预算/R2/R1 后创建持久化 AutoResearch 会话并记录审计快照。"""
    _project_dir(root, name)
    if not req.confirm:
        raise FtwError(
            "启动 Safe-AutoResearch 预算循环命中 R4 审批红线，需要显式确认",
            code=EXIT_APPROVAL,
            hint="请先调用 plan 预览预算与失败聚类，确认后传入 confirm=true",
        )
    eff_rounds, _, _ = _budget_math(req.budget)
    if eff_rounds < 1:
        raise FtwError(
            "max_budget 小于单轮估算成本，至少需够执行 1 轮",
            code=EXIT_BUDGET,
            hint="请提高 max_budget 或调低 cost_per_round_estimate",
        )
    with locks.acquire(root, (runner.project_lock(name),)):
        project_dir = _project_dir(root, name)
        _ensure_no_active_jobs(root, name)
        leak = audit.audit_overlaps(project_dir, require_splits=True)
        if not leak["ok"]:
            raise FtwError(
                f"R2 防泄露审计未通过：{leak['message']}",
                code=EXIT_LEAK,
                hint="请先补齐 train/valid/test 分片并清除跨分片重叠后再启动循环",
            )
        return _build_and_save_session(root, project_dir, req, actor)


def _evaluate_improvement(
    session: AutoResearchSession, outcome: RoundOutcomeInput
) -> tuple[bool, bool, int | None, float | None, int]:
    """返回 (improved, target_reached, best_round, best_metric, consecutive_no_improve)。"""
    if outcome.status != "succeeded" or outcome.metric_value is None:
        return (
            False,
            False,
            session.best_round,
            session.best_metric_value,
            session.consecutive_no_improve + 1,
        )
    lower_is_better = session.goal.metric in LOWER_IS_BETTER_METRICS
    metric_dec = _to_decimal(outcome.metric_value)
    target_dec = _to_decimal(session.goal.target_value)
    target_reached = metric_dec <= target_dec if lower_is_better else metric_dec >= target_dec
    if session.best_metric_value is None:
        return True, target_reached, outcome.round_index, outcome.metric_value, 0
    prev_dec = _to_decimal(session.best_metric_value)
    min_delta = _to_decimal(session.goal.min_delta)
    gain = prev_dec - metric_dec if lower_is_better else metric_dec - prev_dec
    improved = gain >= min_delta if min_delta > Decimal("0") else gain > Decimal("0")
    if improved:
        return True, target_reached, outcome.round_index, outcome.metric_value, 0
    return (
        False,
        target_reached,
        session.best_round,
        session.best_metric_value,
        session.consecutive_no_improve + 1,
    )


def _decide_status(
    session: AutoResearchSession,
    new_total: Decimal,
    round_count: int,
    target_reached: bool,
    no_improve: int,
) -> tuple[SessionStatus, str]:
    max_budget = _to_decimal(session.budget.max_budget)
    currency = session.budget.currency
    if new_total > max_budget:
        return (
            "stopped_budget",
            f"累计花费 {_fmt_decimal(new_total)} {currency} 已超预算上限 "
            f"{_fmt_decimal(max_budget)} {currency}",
        )
    if target_reached:
        return "stopped_converged", f"指标 {session.goal.metric} 已达到目标值"
    if round_count >= session.budget.max_rounds:
        return "stopped_budget", f"已达最大轮次上限（{session.budget.max_rounds} 轮）"
    if new_total >= max_budget:
        return (
            "stopped_budget",
            f"累计花费 {_fmt_decimal(new_total)} {currency} 已触及预算上限 "
            f"{_fmt_decimal(max_budget)} {currency}",
        )
    if no_improve >= session.budget.max_consecutive_no_improve:
        return "stopped_converged", f"连续 {no_improve} 轮无有效提升，提前收敛停止"
    return "active", ""


def _validate_round_preconditions(
    session: AutoResearchSession, outcome: RoundOutcomeInput
) -> str | None:
    if session.status != "active":
        raise FtwError(
            f"AutoResearch 会话当前状态为 {session.status}，不再接收新轮次",
            code=EXIT_INVALID_STATE,
        )
    if outcome.currency != session.budget.currency:
        raise FtwError(
            f"币种不匹配：会话为 {session.budget.currency}，上报为 {outcome.currency}",
            code=EXIT_CONFIG,
        )
    if any(item.round_index == outcome.round_index for item in session.rounds):
        raise FtwError(f"轮次 {outcome.round_index} 已存在，拒绝重复上报", code=EXIT_CONFIG)
    return _validate_evidence_path(outcome.evidence_path)


def _apply_round_record(
    project_dir: Path,
    session: AutoResearchSession,
    outcome: RoundOutcomeInput,
    safe_evidence: str | None,
) -> tuple[AutoResearchSession, bool]:
    prior_total = sum((_to_decimal(item.cost_spent) for item in session.rounds), Decimal("0"))
    new_total = prior_total + _to_decimal(outcome.cost_spent)
    improved, target_hit, best_round, best_val, no_improve = _evaluate_improvement(
        session, outcome
    )
    now = _now_iso()
    record = AutoResearchRoundRecord(
        round_index=outcome.round_index,
        status=outcome.status,
        exp_id=outcome.exp_id,
        dataset_version=outcome.dataset_version,
        mutation=dict(outcome.mutation),
        metric_value=outcome.metric_value,
        cost_spent=float(_to_decimal(outcome.cost_spent)),
        currency=outcome.currency,
        evidence_path=safe_evidence,
        reason=outcome.reason,
        improved=improved,
        recorded_at=now,
    )
    rounds = [*session.rounds, record]
    new_status, stop_reason = _decide_status(
        session, new_total, len(rounds), target_hit, no_improve
    )
    updated = session.model_copy(
        update={
            "status": new_status,
            "total_cost": float(new_total),
            "rounds": rounds,
            "best_round": best_round,
            "best_metric_value": best_val,
            "consecutive_no_improve": no_improve,
            "stop_reason": stop_reason,
            "updated_at": now,
        }
    )
    next_mut = (
        propose_next_mutation(updated, baseline_hyper=_baseline_hyperparameters(project_dir))
        if new_status == "active"
        else {}
    )
    return updated.model_copy(update={"next_mutation": next_mut}), improved


def record_round_outcome(
    root: Path,
    name: str,
    run_id: str,
    outcome: RoundOutcomeInput,
) -> AutoResearchSession:
    """上报单轮结果：Decimal 累加预算、判定目标/停滞收敛并原子落盘。"""
    _project_dir(root, name)
    with locks.acquire(root, (runner.project_lock(name),)):
        project_dir = _project_dir(root, name)
        session = _load_session_required(root, project_dir, run_id)
        safe_evidence = _validate_round_preconditions(session, outcome)
        updated, improved = _apply_round_record(project_dir, session, outcome, safe_evidence)
        _write_session(root, project_dir, updated)
        lifecycle.append_project_audit(
            root,
            name,
            {
                "action": "autoresearch.round",
                "run_id": run_id,
                "round_index": outcome.round_index,
                "round_status": outcome.status,
                "cost_spent": outcome.cost_spent,
                "total_cost": updated.total_cost,
                "status": updated.status,
                "improved": improved,
            },
        )
    return updated


def _apply_rollback(
    session: AutoResearchSession, req: AutoResearchRollbackRequest
) -> AutoResearchSession:
    if session.status == "rolled_back":
        raise FtwError("会话已回滚，不能重复回滚", code=EXIT_INVALID_STATE)
    if req.target_round is not None and not any(
        item.round_index == req.target_round for item in session.rounds
    ):
        raise FtwError(f"目标轮次不存在：{req.target_round}", code=EXIT_CONFIG)
    now = _now_iso()
    target_label = f"第 {req.target_round} 轮" if req.target_round is not None else "基线快照"
    return session.model_copy(
        update={
            "status": "rolled_back",
            "rolled_back_to_round": req.target_round,
            "rolled_back_at": now,
            "stop_reason": req.note.strip() or f"人工回滚至{target_label}（历史产物完整保留）",
            "next_mutation": {},
            "updated_at": now,
        }
    )


def rollback_autoresearch(
    root: Path,
    name: str,
    run_id: str,
    req: AutoResearchRollbackRequest,
    *,
    actor: str = "web",
) -> AutoResearchSession:
    """非破坏性回滚：仅标记会话回滚点并写审计，绝不删除历史 exp-NNN 或数据版本 vNNN。"""
    _project_dir(root, name)
    if not req.confirm:
        raise FtwError(
            "回滚 AutoResearch 会话命中 R4 审批红线，需要显式确认",
            code=EXIT_APPROVAL,
            hint="请传入 confirm=true 后再执行",
        )
    with locks.acquire(root, (runner.project_lock(name),)):
        project_dir = _project_dir(root, name)
        session = _load_session_required(root, project_dir, run_id)
        updated = _apply_rollback(session, req)
        _write_session(root, project_dir, updated)
        lifecycle.append_project_audit(
            root,
            name,
            {
                "action": "autoresearch.rollback",
                "run_id": run_id,
                "actor": actor,
                "target_round": req.target_round,
                "baseline_exp_id": session.baseline_exp_id,
                "note": req.note,
            },
        )
    return updated


def get_autoresearch_session(
    root: Path, name: str, run_id: str
) -> AutoResearchSession | None:
    """按工程与 run_id 读取单个会话；不存在返回 None，非法 run_id/软链/损坏抛 FtwError。"""
    project_dir = _project_dir(root, name)
    target = _session_path(root, project_dir, run_id)
    if not target.is_file():
        return None
    raw = _read_bounded_json(target, MAX_SESSION_FILE_BYTES)
    if raw is None:
        raise FtwError(f"AutoResearch 会话文件损坏或超大：{run_id}", code=EXIT_CONFIG)
    try:
        return AutoResearchSession.model_validate(raw)
    except ValidationError as exc:
        raise FtwError(f"AutoResearch 会话格式非法：{run_id}", code=EXIT_CONFIG) from exc


def list_autoresearch_sessions(
    root: Path, name: str, *, limit: int = DEFAULT_LIST_LIMIT
) -> list[AutoResearchSession]:
    """按创建时间倒序枚举工程的 AutoResearch 会话（防软链、限制返回条数）。"""
    project_dir = _project_dir(root, name)
    safe_limit = 1 if isinstance(limit, bool) or limit < 1 else min(limit, MAX_LIST_LIMIT)
    sessions_dir = project_dir / AUTORESEARCH_REL_DIR
    paths.assert_no_symlink_chain(sessions_dir, root)
    if not sessions_dir.is_dir():
        return []
    items: list[AutoResearchSession] = []
    for entry in sessions_dir.iterdir():
        if not RUN_ID_RE.fullmatch(entry.name) or entry.is_symlink() or not entry.is_dir():
            continue
        session_file = entry / SESSION_FILE
        if session_file.is_symlink() or not session_file.is_file():
            continue
        raw = _read_bounded_json(session_file, MAX_SESSION_FILE_BYTES)
        if raw is None:
            continue
        try:
            items.append(AutoResearchSession.model_validate(raw))
        except ValidationError:
            continue
    items.sort(key=lambda item: (item.created_at, item.run_id), reverse=True)
    return items[:safe_limit]
