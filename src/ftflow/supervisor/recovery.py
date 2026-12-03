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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import generator, runner

# EXIT_APPROVAL 本模块不直接用：worker.py 按 recovery.EXIT_APPROVAL 取「停下等审批」
# 的退出码，模块属性必须继续存在（worker.py 不在本模块改动范围）。
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, FtwError  # noqa: F401
from ftflow.core.spec import validate_mapping

SPEC_PATH = "project.yaml"
RECOVERY_FILE = "recovery.json"
# 白名单的边界：再往下就不是「自救」，得人工决定。
MIN_BATCH_SIZE = 1
MAX_GRAD_ACCUM = 1024
MIN_CUTOFF_LEN = 256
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
# 块标量宿主行：`note: |` / `note: >-` / `note: |2` / `note: |-2` 这类
# （缩进指示与 chomping 两个先后顺序都是合法 YAML）；其后缩进更深的行是文本。
_BLOCK_SCALAR = re.compile(r"^(\s*)([^:#\s][^:]*):\s*[|>](?:[0-9][+-]?|[+-][0-9]?)?\s*(?:#.*)?$")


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
            fixes.append(
                Fix("cutoff_len", cutoff, MAX_CUTOFF_LEN, "cutoff_len 降到平台上限内")
            )
    else:
        # batch_size 已是最小值：空翻倍 grad_accum 不降显存峰值，改为压缩 cutoff_len。
        if cutoff > MAX_CUTOFF_LEN:
            fixes.append(
                Fix("cutoff_len", cutoff, MAX_CUTOFF_LEN, "cutoff_len 降到平台上限内")
            )
        elif cutoff > MIN_CUTOFF_LEN:
            fixes.append(
                Fix(
                    "cutoff_len",
                    cutoff,
                    max(MIN_CUTOFF_LEN, cutoff // 2),
                    "batch_size 已最小，cutoff_len 减半压低显存峰值",
                )
            )
    if not fixes:
        return Plan(
            (),
            True,
            "白名单内的手段已用尽（batch_size 已最小、cutoff_len 已达下限）；"
            "继续救要改方法/精度/模型，超出白名单，需要人工审批",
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


def _patch_recipe_text(text: str, values: dict[str, int]) -> str:
    """按行改配方里的白名单键：只动这三个键，注释与手改的其他字段都留着。

    不整份重渲染：手改过的配方不能被静默覆盖（AGENTS §3.6）。
    行级替换实测有四类坑，各自的对策：
    ① 锚点行（`key: &base 8`）被改后别名悬空、整份 YAML 解析崩，② 行尾注释贴死
    （`8# 注`）替换后会拼成 `4# 注`、值变字符串——这两类靠写后的回读校验兜住；
    ③ 块标量（`note: |`）内部的同名键、④ 列表项（`- key: v`）里的同名键不该被
    当成配置改——③ 按缩进跳过、④ 键提取（`- key`）天然不匹配，本函数都不动。
    ①②④ 真发生时由 `_assert_recipe_values` 抛 FtwError，调用方整体回滚，
    不留半改状态；自愈救不了就转人工审批路径。
    """
    out: list[str] = []
    block_indent: int | None = None
    for line in text.splitlines():
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if block_indent is not None:
            # 块标量内容：空行与比宿主键更深的缩进都算，同名键也只是文本。
            if not stripped or indent > block_indent:
                out.append(line)
                continue
            block_indent = None
        key = line.split(":", 1)[0].strip()
        if key in values:
            tail = line.split(":", 1)[1]
            if "#" in tail:
                hash_index = tail.index("#")
                comment = tail[hash_index:]
                prefix = tail[:hash_index]
                sep = " " if prefix and prefix[-1].isspace() else ""
                out.append(f"{key}: {values[key]}{sep}{comment}")
            else:
                out.append(f"{key}: {values[key]}")
        else:
            out.append(line)
            marker = _BLOCK_SCALAR.match(line)
            if marker is not None:
                block_indent = len(marker.group(1))
    return "\n".join(out) + "\n"


def _recipe_values(applied: list[dict[str, Any]]) -> dict[str, int]:
    """applied 记录 → 配方键的新值映射。"""
    return {
        RECIPE_KEYS[str(item["field"])]: int(item["after"])
        for item in applied
        if str(item["field"]) in RECIPE_KEYS
    }


def _assert_recipe_values(path: Path, values: dict[str, int]) -> None:
    """回读校验：目标键必须落上预期的新 int；不对就带证据行报错（回滚由调用方做）。

    bool 在 YAML 里会伪装成 int（yes/on），一并排除。
    """
    text = path.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise FtwError(f"配方 {path.name} 改完后解析失败，已回滚：{exc}") from exc
    if not isinstance(parsed, dict):
        raise FtwError(f"配方 {path.name} 改完后顶层不是映射，已回滚")
    for key, expected in values.items():
        actual = parsed.get(key)
        if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
            evidence = next(
                (
                    line
                    for line in text.splitlines()
                    if line.split(":", 1)[0].strip() == key
                ),
                "",
            )
            raise FtwError(
                f"配方 {path.name} 的 {key} 改完后不是预期的 {expected}"
                f"（实际 {actual!r}），已回滚；证据行：{evidence.strip()}"
            )


def _patch_recipes(project_dir: Path, run_dir: Path | None, values: dict[str, int]) -> None:
    """patch 全部配方文件并逐份回读校验；任一不对就把所有配方写回原文再抛错。

    配方是 Spec 的渲染物：半改状态比不改更危险，要么全改要么全不改。
    """
    targets = [
        project_dir / generator.RECIPE_PATH,
        project_dir / generator.TRAIN_RECIPE_PATH,
    ]
    if run_dir is not None:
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


def _apply_to_spec(raw: dict[str, Any], plan: Plan) -> list[dict[str, Any]]:
    """把修复写进 Spec 的 hyperparameters/backend_options，校验后返回 before/after。"""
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
    return applied


def apply_plan(
    project_dir: Path, run_dir: Path | None, plan: Plan
) -> list[dict[str, Any]]:
    """把白名单内的修复落到 Spec 与配方上；返回 before/after 记录。

    Spec 是事实源，配方是它的渲染物：两边都要改，否则下一次重启跑的还是旧参数。
    Spec 先落盘、配方后 patch 不是原子操作：配方 patch 失败时把 Spec 一并写回
    原文，保证「要么全改要么全不改」。
    """
    if not plan.fixes:
        return []
    raw = _read_spec(project_dir)
    applied = _apply_to_spec(raw, plan)
    spec_path = project_dir / SPEC_PATH
    spec_before = _text_or_none(spec_path)
    _atomic_write(
        spec_path, yaml.safe_dump(raw, allow_unicode=True, sort_keys=False)
    )
    try:
        _patch_recipes(project_dir, run_dir, _recipe_values(applied))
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


def pending_approval(run_dir: Path | None) -> dict[str, Any] | None:
    """最近一条「停下等审批」且尚未被决策的记录（含计划本身）。

    worker._note_approval 现在随记录落 plan（11d heal/decision 的输入）；
    历史记录没有 plan 字段时仍返回，由调用方按「缺 plan 无法执行」处理。
    """
    if run_dir is None:
        return None
    path = run_dir / RECOVERY_FILE
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    attempts = payload.get("attempts")
    if not isinstance(attempts, list):
        return None
    for record in reversed(attempts):
        if not isinstance(record, dict):
            continue
        action = record.get("action")
        if action in ("heal_approved", "heal_rejected"):
            return None  # 最近一次已是决策：当前没有待审批
        if action == "requires_approval":
            return record
    return None


def decide_approval(
    run_dir: Path | None,
    project_dir: Path,
    job_id: str,
    approved: bool,
    *,
    actor: str = "human",
) -> dict[str, Any]:
    """heal/decision 的核心（REQ-OPS-002）：批准→按落盘计划重建 apply_plan；
    驳回→只留痕。返回 {action, applied?, plan?}；没有待审批抛 EXIT_CONFIG。

    批准后的重派/重试不在这里：改动只对下次启动生效（R7），重派由调用方
    （对话流或用户 CLI）发起。
    """
    record = pending_approval(run_dir)
    if record is None:
        raise FtwError(
            "没有待审批的自愈计划", code=EXIT_CONFIG, hint="看 recovery.json 的最近动作"
        )
    if not approved:
        record_attempt(
            run_dir,
            job_id,
            {
                "action": "heal_rejected",
                "actor": actor,
                "approved_plan": record.get("plan") or [],
                "reason": record.get("reason"),
            },
        )
        return {"action": "heal_rejected"}
    fixes = tuple(
        Fix(
            field=str(fix.get("field")),
            before=int(fix.get("before", 0)),
            after=int(fix.get("after", 0)),
            reason=str(fix.get("reason", "")),
        )
        for fix in record.get("plan") or []
    )
    plan = Plan(
        fixes=fixes,
        requires_approval=False,
        reason=str(record.get("reason", "")),
        evidence=tuple(str(item) for item in record.get("evidence") or ()),
    )
    applied = apply_plan(project_dir, run_dir, plan)
    record_attempt(
        run_dir,
        job_id,
        {
            "action": "heal_approved",
            "actor": actor,
            "approved_plan": record.get("plan") or [],
            "reason": record.get("reason"),
        },
    )
    return {"action": "heal_approved", "applied": applied}
