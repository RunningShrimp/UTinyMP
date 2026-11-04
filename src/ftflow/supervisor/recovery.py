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
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import generator, runner
from ftflow.core.errors import FtwError
from ftflow.core.spec import validate_mapping

SPEC_PATH = "project.yaml"
RECOVERY_FILE = "recovery.json"
EXIT_CONFIG = 2
EXIT_APPROVAL = 6
# 白名单的边界：再往下就不是「自救」，得人工决定。
MIN_BATCH_SIZE = 1
MAX_GRAD_ACCUM = 1024
MAX_CUTOFF_LEN = 4096
# OOM 的常见说法；命中才算 OOM，不靠猜退出码。
OOM_PATTERNS = (
    "out of memory",
    "outofmemoryerror",
    "cuda oom",
    "oom-killer",
    "oom killer",
    "memoryerror",
    "cannot allocate memory",
)
EVIDENCE_LINES = 5
LOG_TAIL_LINES = 8
# Spec 字段 → 配方字段：配方是 Spec 的渲染物，键名不同。
RECIPE_KEYS = {
    "batch_size": "per_device_train_batch_size",
    "grad_accum": "gradient_accumulation_steps",
    "cutoff_len": "cutoff_len",
}


@dataclass(frozen=True)
class Fix:
    """一次白名单内的修复：改哪个字段、从多少到多少、为什么。"""

    field: str
    before: int
    after: int
    reason: str


@dataclass(frozen=True)
class Plan:
    """自愈计划：有修复就照做；只剩人工手段就停下等审批。"""

    fixes: tuple[Fix, ...]
    requires_approval: bool
    reason: str
    evidence: tuple[str, ...] = ()


def _as_int(value: Any, fallback: int) -> int:
    """读整数超参；读不出来就用默认值，不猜。"""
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
            hits.append(line.strip()[:200])
    return hits[:EVIDENCE_LINES]


def plan_fix(
    hyper: dict[str, Any], options: dict[str, Any], evidence: list[str]
) -> Plan:
    """白名单内的修复计划；没得改了就要人工审批。"""
    batch = _as_int(hyper.get("batch_size"), 1)
    accum = _as_int(hyper.get("grad_accum"), 8)
    cutoff = _as_int(options.get("cutoff_len"), 1024)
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
        fixes.append(
            Fix("grad_accum", accum, accum * 2, "grad_accum 翻倍，等效 batch 保持不变")
        )
    if cutoff > MAX_CUTOFF_LEN:
        fixes.append(
            Fix("cutoff_len", cutoff, MAX_CUTOFF_LEN, "cutoff_len 降到平台上限内")
        )
    if not fixes:
        return Plan(
            (),
            True,
            "白名单内的手段已用尽（batch_size 已最小、grad_accum 已到上限、"
            "cutoff_len 已在上限内）；继续救要改方法/精度/模型，超出白名单，需要人工审批",
            tuple(evidence),
        )
    return Plan(tuple(fixes), False, "白名单内自愈", tuple(evidence))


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


def read_training_params(project_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """读训练超参与引擎私有参数：(hyperparameters, backend_options)。"""
    raw = _read_spec(project_dir)
    training = raw.get("training")
    if not isinstance(training, dict):
        return {}, {}
    hyper = training.get("hyperparameters")
    options = training.get("backend_options")
    return (
        hyper if isinstance(hyper, dict) else {},
        options if isinstance(options, dict) else {},
    )


def _patch_recipe(path: Path, applied: list[dict[str, Any]]) -> None:
    """按行改配方里的白名单键：只动这三个键，注释与手改的其他字段都留着。

    不整份重渲染：手改过的配方不能被静默覆盖（AGENTS §3.6）。
    """
    if not path.is_file():
        return
    values = {
        RECIPE_KEYS[str(item["field"])]: item["after"]
        for item in applied
        if str(item["field"]) in RECIPE_KEYS
    }
    if not values:
        return
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        key = line.split(":", 1)[0].strip()
        if key in values:
            tail = line.split(":", 1)[1]
            comment = tail[tail.index("#") :] if "#" in tail else ""
            lines.append(f"{key}: {values[key]}{comment}")
        else:
            lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_plan(
    project_dir: Path, run_dir: Path | None, plan: Plan
) -> list[dict[str, Any]]:
    """把白名单内的修复落到 Spec 与配方上；返回 before/after 记录。

    Spec 是事实源，配方是它的渲染物：两边都要改，否则下一次重启跑的还是旧参数。
    """
    if not plan.fixes:
        return []
    raw = _read_spec(project_dir)
    training = raw.get("training")
    if not isinstance(training, dict):
        raise FtwError(f"{SPEC_PATH} 缺 training 段", code=EXIT_CONFIG)
    hyper = training.setdefault("hyperparameters", {})
    options = training.setdefault("backend_options", {})
    applied: list[dict[str, Any]] = []
    for fix in plan.fixes:
        if fix.field == "batch_size":
            hyper["batch_size"] = fix.after
        elif fix.field == "grad_accum":
            hyper["grad_accum"] = fix.after
        elif fix.field == "cutoff_len":
            options["cutoff_len"] = fix.after
        applied.append(
            {
                "field": fix.field,
                "before": fix.before,
                "after": fix.after,
                "reason": fix.reason,
            }
        )
    errors = validate_mapping(raw)
    if errors:
        raise FtwError(
            f"自愈改动落不进 Spec：{errors[0].message}", code=EXIT_CONFIG
        )
    (project_dir / SPEC_PATH).write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    for relative in (generator.RECIPE_PATH, generator.TRAIN_RECIPE_PATH):
        _patch_recipe(project_dir / relative, applied)
    if run_dir is not None:
        _patch_recipe(run_dir / "recipe.yaml", applied)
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
