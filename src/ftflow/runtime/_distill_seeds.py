"""蒸馏种子读取、开销计划构建、trace 文件管理与近重复检测。"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from ftflow.core import audit, llm_client
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.runtime._distill_budget import _assumptions, _effective_budget_cap, _to_decimal
from ftflow.runtime._distill_config import (
    CHARS_PER_TOKEN,
    COST_Q6,
    DEFAULT_TOKENS_PER_SAMPLE,
    DUPLICATE_MAX_COMPARE,
    DUPLICATE_THRESHOLD,
    INPUT_OVERHEAD_FACTOR,
    JUDGE_OUTPUT_TOKENS_ESTIMATE,
    JUDGE_SYSTEM,
    MIXED_CURRENCY,
    TOKENS_PER_MILLION,
    TRACES_DIR,
    UNPRICED_CURRENCY,
    DistillPlan,
    TeacherConfig,
)


def _load_seeds(project_dir: Path, cfg: TeacherConfig) -> list[dict[str, Any]]:
    """读种子任务：每行一个 JSON 对象，坏行直接报错（退出码 2）。"""
    path = project_dir / cfg.tasks_path
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            raise FtwError(
                f"{cfg.tasks_path} 第 {number} 行不是合法 JSON：{exc.msg}",
                code=EXIT_CONFIG,
                hint="种子文件是 JSONL：每行一个 JSON 对象，不支持注释行",
            ) from exc
        if not isinstance(row, dict):
            raise FtwError(
                f"{cfg.tasks_path} 第 {number} 行必须是 JSON 对象",
                code=EXIT_CONFIG,
            )
        rows.append(row)
    return rows


def _seed_input(row: dict[str, Any]) -> str:
    """种子里的问题文本：兼容 input / prompt / question / messages。"""
    for key in ("input", "prompt", "question"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    messages = row.get("messages")
    if isinstance(messages, list):
        parts = [
            str(item.get("content") or "")
            for item in messages
            if isinstance(item, dict) and item.get("role") == "user"
        ]
        text = "\n".join(part for part in parts if part.strip())
        if text.strip():
            return text.strip()
    return ""


def _seed_id(row: dict[str, Any], input_text: str) -> str:
    """样本 id：种子自带就用它，否则按输入哈希，保证同一条稳定。"""
    seed_id = row.get("id")
    if isinstance(seed_id, str) and seed_id.strip():
        return seed_id.strip()
    return "seed-" + hashlib.sha256(input_text.encode("utf-8")).hexdigest()[:12]


def _sample_count(cfg: TeacherConfig, seeds: list[dict[str, Any]]) -> int:
    """样本数：取 limit 与实际种子数的较小值（估算的是真要跑的量）。"""
    if not seeds:
        return max(0, cfg.tasks_limit)
    if cfg.tasks_limit > 0:
        return min(cfg.tasks_limit, len(seeds))
    return len(seeds)


def _select_seeds(
    seeds: list[dict[str, Any]], limit: int | None, cfg: TeacherConfig
) -> list[dict[str, Any]]:
    """选中要合成的种子：limit 覆盖 Spec 的 limit。"""
    usable = [row for row in seeds if _seed_input(row)]
    cap = limit if limit is not None else cfg.tasks_limit
    if cap > 0:
        return usable[:cap]
    return usable


def _estimate_input_tokens(seeds: list[dict[str, Any]]) -> int:
    """按种子平均长度估输入 token。"""
    lengths = [len(_seed_input(row)) for row in seeds]
    usable = [size for size in lengths if size > 0] or [0]
    average = sum(usable) / len(usable)
    return max(1, int(round(average / CHARS_PER_TOKEN * INPUT_OVERHEAD_FACTOR)))


def _estimate_judge_plan(
    cfg: TeacherConfig, samples: int, tokens_in: int, tokens_out: int
) -> tuple[int, int, dict[str, float], list[str]]:
    if not cfg.verify.judge_enabled:
        return 0, 0, {}, []
    sys_len = len(JUDGE_SYSTEM.replace("{rubric}", cfg.verify.judge_rubric))
    j_in = tokens_in + tokens_out + max(1, int(round(sys_len / CHARS_PER_TOKEN)))
    j_out = JUDGE_OUTPUT_TOKENS_ESTIMATE
    if cfg.verify.judge_price_unverified or cfg.verify.judge_currency is None:
        label = f"judge:{cfg.verify.judge_provider or 'default'}"
        return j_in, j_out, {}, [label]
    raw_cost = (
        Decimal(samples)
        * (
            Decimal(j_in) * _to_decimal(cfg.verify.judge_price_in)
            + Decimal(j_out) * _to_decimal(cfg.verify.judge_price_out)
        )
        / Decimal(TOKENS_PER_MILLION)
    )
    cost = float(raw_cost.quantize(COST_Q6))
    return j_in, j_out, {cfg.verify.judge_currency: cost}, []


def _plan_currency_summary(
    cfg: TeacherConfig, total_costs: dict[str, float]
) -> tuple[str, float | None, list[str]]:
    warnings: list[str] = []
    if cfg.unpriced:
        warnings.append("教师未配置单价（token_only 模式），法币总价未知，运行前须审批")
    if cfg.verify.judge_enabled and cfg.verify.judge_price_unverified:
        warnings.append("评委未核价（未配置 judge.pricing），评委费用未计入法币总额")
    if len(total_costs) > 1:
        warnings.append("教师与评委币种不同，已分币种统计，不自动折算汇率")
        return MIXED_CURRENCY, None, warnings
    if len(total_costs) == 1:
        cur, amount = next(iter(total_costs.items()))
        return cur, amount, warnings
    if cfg.unpriced or (cfg.verify.judge_enabled and cfg.verify.judge_price_unverified):
        return UNPRICED_CURRENCY, None, warnings
    return cfg.currency or "USD", 0.0, warnings


def _build_plan(
    cfg: TeacherConfig, samples: int, tokens_in: int, tokens_out: int
) -> DistillPlan:
    teacher_cost_d = (
        Decimal(samples)
        * (
            Decimal(tokens_in) * _to_decimal(cfg.price_in)
            + Decimal(tokens_out) * _to_decimal(cfg.price_out)
        )
        / Decimal(TOKENS_PER_MILLION)
    ).quantize(COST_Q6)
    teacher_cost = float(teacher_cost_d)
    t_costs: dict[str, float] = {}
    unpriced: list[str] = []
    if cfg.unpriced or cfg.currency is None:
        unpriced.append(f"teacher:{cfg.provider}")
    else:
        t_costs[cfg.currency] = teacher_cost
    j_in, j_out, j_costs, j_unpriced = _estimate_judge_plan(cfg, samples, tokens_in, tokens_out)
    unpriced.extend(j_unpriced)
    total_dec: dict[str, Decimal] = {}
    for bucket in (t_costs, j_costs):
        for cur, amount in bucket.items():
            total_dec[cur] = (total_dec.get(cur, Decimal("0")) + _to_decimal(amount)).quantize(
                COST_Q6
            )
    total_costs = {cur: float(val) for cur, val in total_dec.items()}
    currency, total_cost, warnings = _plan_currency_summary(cfg, total_costs)
    cap, _ = _effective_budget_cap(cfg.budget)
    has_budget = (
        llm_client.is_local_provider(cfg.provider)
        or cap is not None
        or cfg.budget.tokens is not None
    )
    return DistillPlan(
        samples=samples,
        tokens_in_per_sample=tokens_in,
        tokens_out_per_sample=tokens_out,
        price_in=cfg.price_in,
        price_out=cfg.price_out,
        total_cost=total_cost,
        currency=currency,
        assumptions=_assumptions(cfg, tokens_in, tokens_out),
        price_source=cfg.price_source,
        price_verified_on=cfg.price_verified_on,
        costs_by_currency=total_costs,
        teacher_costs_by_currency=t_costs,
        judge_costs_by_currency=j_costs,
        judge_tokens_in_per_sample=j_in,
        judge_tokens_out_per_sample=j_out,
        unpriced=cfg.unpriced,
        judge_price_unverified=cfg.verify.judge_enabled and cfg.verify.judge_price_unverified,
        unpriced_currencies=tuple(sorted(set(unpriced))),
        warnings=tuple(warnings),
        has_budget=has_budget,
    )


def _plan_for(cfg: TeacherConfig, seeds: list[dict[str, Any]]) -> DistillPlan:
    """run 之前按将要跑的样本做一次预估（预算闸门用）。"""
    tokens_in = _estimate_input_tokens(seeds)
    tokens_out = int(cfg.params.get("max_tokens") or DEFAULT_TOKENS_PER_SAMPLE)
    return _build_plan(cfg, len(seeds), tokens_in, tokens_out)


# --- trace 与目录 --------------------------------------------------------------


def _next_trace_path(project_dir: Path) -> Path:
    """新 trace 文件名：v001、v002…… 绝不覆盖已有文件。"""
    traces_dir = project_dir / TRACES_DIR
    traces_dir.mkdir(parents=True, exist_ok=True)
    index = 1
    while (traces_dir / f"v{index:03d}.jsonl").exists():
        index += 1
    return traces_dir / f"v{index:03d}.jsonl"


def _trace_files(project_dir: Path) -> list[Path]:
    traces_dir = project_dir / TRACES_DIR
    if not traces_dir.is_dir():
        return []
    return sorted(traces_dir.glob("v*.jsonl"))


def _latest_trace_path(project_dir: Path) -> Path | None:
    files = _trace_files(project_dir)
    return files[-1] if files else None


def _latest_trace_name(project_dir: Path) -> str | None:
    path = _latest_trace_path(project_dir)
    return path.name if path else None


def _append_trace(path: Path, record: dict[str, Any]) -> None:
    """追加一条 trace：按完成顺序，一行一个 JSON 对象。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_trace(path: Path) -> list[dict[str, Any]]:
    """读 trace 文件：坏行跳过并计数，不让一行坏行毁掉整个统计。"""
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def normalize_version(raw: str) -> str:
    """公开的数据集版本号归一化入口（供控制面复用）。"""
    return _normalize_version(raw)


def _normalize_version(dataset_version: str) -> str:
    """版本号统一成 vNNN：001 与 v001 都认。"""
    text = dataset_version.strip().lower()
    if not text:
        raise FtwError("数据集版本不能为空", code=EXIT_CONFIG, hint="用 --version v001")
    digits = "".join(char for char in text if char.isdigit())
    if not digits:
        raise FtwError(
            f"数据集版本不合法：{dataset_version}",
            code=EXIT_CONFIG,
            hint="用 --version v001 这样的格式",
        )
    return f"v{int(digits):03d}"


# --- 近重复 --------------------------------------------------------------------


def _shingles(text: str) -> frozenset[str]:
    """字符 shingle：复用 core/audit.py 公开的 8-gram 口径。"""
    return frozenset(audit.shingles(text))


def _is_duplicate_shingles(
    target: frozenset[str], accepted: list[frozenset[str]]
) -> bool:
    """基于已缓存 frozenset shingles 判近重复：长度比剪枝 + 复用 audit.jaccard。"""
    if not target:
        return False
    target_len = len(target)
    for other in accepted:
        other_len = len(other)
        if not other_len:
            continue
        if min(target_len, other_len) / max(target_len, other_len) < DUPLICATE_THRESHOLD:
            continue
        if audit.jaccard(target, other) >= DUPLICATE_THRESHOLD:
            return True
    return False


def _duplicate_rate(texts: list[str]) -> tuple[float, int]:
    """重复率与重复条数：缓存已收 frozenset shingles，避免内层重复切分。"""
    accepted: list[frozenset[str]] = []
    duplicates = 0
    compares = 0
    for text in texts:
        if not text:
            continue
        if compares > DUPLICATE_MAX_COMPARE:
            break
        shingles = _shingles(text)
        if _is_duplicate_shingles(shingles, accepted):
            duplicates += 1
            continue
        if shingles:
            accepted.append(shingles)
        compares += len(accepted)
    rate = duplicates / len(texts) if texts else 0.0
    return rate, duplicates
