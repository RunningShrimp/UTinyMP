"""执行已批准的数据提案（清洗/划分）：改 Spec → 重渲染管线 → 跑构建 → 自动审计 → 记审计。

审批与执行分离（PRD US-AGENT-004）：
- Agent 只出提案；这里是「人确认之后」的那一步，提案本身不会自动生效。
- 没确认就没有任何数据变更；确认了也要留审计（提案 id、批准时间、命令、产物哈希）。
- 执行走确定性 Runtime（跑生成物里的 build_data.py），Agent 不自己拼清洗逻辑。

两类提案的落 Spec 语义不同（ADR-0018）：
- CleaningProposal：steps 是整条管线，整体替换 data.pipeline（既有行为）；
- SplitProposal：steps 只含 split 步骤参数，就地替换现有管线的 split 步骤，
  其余步骤原样保留。

泄漏审计衔接（02-data §4 / R2 fail-closed）：构建退出码 0 后自动跑
`audit.audit_overlaps(require_splits=True)`，结果写 `reports/leakage.json` 并入
审计行；重叠≠0 或缺分片 → 执行标 failed、退出码 11——审计不过不许说「数据就绪」。

两条底线（AGENTS §2.3 数据不丢、§2.6 R4 先问再做）：
- 覆盖前先快照：旧 Spec、旧管线、旧数据集都留一份到 experiments/agent/snapshots/。
- 不可逆动作要审批：交互确认（或 --yes）之后才动数据。

提案落在哪：Spec 的 data.pipeline 是唯一事实源，pipelines/data_pipeline.yaml 只是它的
渲染物（生成器写的）。所以「套用到管线」= 改 Spec 再重渲染，不是直接改那个 YAML。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import yaml

from ftflow.core import audit, runner
from ftflow.core.errors import EXIT_CONFIG, EXIT_LEAK, FtwError
from ftflow.core.generator import PIPELINE_PATH, render_files
from ftflow.core.paths import assert_no_symlink_chain
from ftflow.core.spec import Project, validate_mapping
from ftflow.core.workspace import (
    agent_audit_path,
    agent_home,
    agent_snapshot_root,
    workspace_root,
)

PROPOSAL_KINDS = frozenset({"CleaningProposal", "SplitProposal"})
KIND_CLEANING = "CleaningProposal"
KIND_SPLIT = "SplitProposal"
SPEC_PATH = "project.yaml"
LEAKAGE_REPORT = "reports/leakage.json"
# 快照要留的东西：改 Spec 前先留底，改完还能回去（含旧泄漏报告）。
SNAPSHOT_FILES = (SPEC_PATH, PIPELINE_PATH, "reports/data_quality.json", LEAKAGE_REPORT)
SNAPSHOT_DIRS = ("datasets/validated",)
# 构建或泄漏审计失败时自动回滚的文件与目录，确保泄漏数据不留在生效目录。
RESTORE_FILES = (SPEC_PATH, PIPELINE_PATH)
RESTORE_DIRS = ("datasets/validated",)
AFFIRMATIONS = frozenset({"y", "yes", "是", "好"})


def _now() -> str:
    """ISO8601 本地时间：带时区偏移，审计时间能和日志对上。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    """文件摘要：审计要能证明产物是哪一个字节版本。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ApplyPlan:
    """执行计划：人确认之前要看到的东西（改哪些步骤、影响多少行）。"""

    proposal_id: str
    proposal_path: str
    steps: tuple[dict[str, Any], ...]
    impact_rows: int
    requires_approval: bool
    pipeline_text: str


@dataclass(frozen=True)
class ApplyOptions:
    """执行选项：确认方式与交互流。测试注入假流，不碰真终端。"""

    yes: bool = False
    stream_in: TextIO | None = None
    stream_out: TextIO | None = None
    prompt: str = "确认执行？输入 yes 继续："


def load_proposal(project_dir: Path, relative: str) -> dict[str, Any]:
    """读提案文件。默认相对 agent/<project>/proposals/，绝对路径也接受；越界拒绝。"""
    base = agent_home(project_dir) / "proposals" / project_dir.name
    candidate = Path(relative)
    path = (candidate if candidate.is_absolute() else base / candidate).resolve()
    if not path.is_relative_to(base.resolve()):
        raise FtwError(f"提案路径越出工程目录：{relative}", code=EXIT_CONFIG)
    if not path.is_file():
        raise FtwError(
            f"提案不存在：{relative}",
            code=EXIT_CONFIG,
            hint="先跑 ftflow agent data <name> --plan 生成提案",
        )
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"提案无法解析：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict) or payload.get("kind") not in PROPOSAL_KINDS:
        raise FtwError(
            f"不是可执行的数据提案（kind 应为 {' 或 '.join(sorted(PROPOSAL_KINDS))}）：{relative}",
            code=EXIT_CONFIG,
        )
    return payload


def _proposal_steps(proposal: dict[str, Any]) -> list[dict[str, Any]]:
    """提案步骤 → Spec 的 data.pipeline 形态（id + with）。"""
    steps: list[dict[str, Any]] = []
    for step in proposal.get("steps") or []:
        if not isinstance(step, dict):
            continue
        step_id = str(step.get("id", ""))
        if not step_id:
            continue
        steps.append({"id": step_id, "with": dict(step.get("params") or {})})
    return steps


def _merge_split_steps(raw: dict[str, Any], steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """SplitProposal 落 Spec：就地替换现有管线的 split 步骤，其余步骤原样保留（ADR-0018）。

    CleaningProposal 才是整条管线替换；划分提案只动 split——其余清洗步骤是人的
    既有决定，划分提案无权改写。
    """
    split_steps = [step for step in steps if step.get("id") == "split"]
    if not split_steps:
        raise FtwError("划分提案里没有 split 步骤", code=EXIT_CONFIG)
    current = raw.get("data", {}).get("pipeline") or []
    if not any(isinstance(step, dict) and step.get("id") == "split" for step in current):
        raise FtwError(
            "现有管线缺少 split 步骤，无法就地替换划分参数", code=EXIT_CONFIG
        )
    merged: list[dict[str, Any]] = []
    for step in current:
        if isinstance(step, dict) and step.get("id") == "split":
            merged.append(dict(split_steps[0]))
        else:
            merged.append(dict(step))
    return merged


def _read_spec_raw(project_dir: Path) -> dict[str, Any]:
    """读 project.yaml 的原始映射：保留原样结构，只改 data.pipeline。"""
    path = project_dir / SPEC_PATH
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"读取 {SPEC_PATH} 失败：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(raw, dict):
        raise FtwError(f"{SPEC_PATH} 顶层必须是映射", code=EXIT_CONFIG)
    return raw


def plan_apply(project_dir: Path, relative: str) -> ApplyPlan:
    """算执行计划：提案步骤 → 新的 Spec 管线 → 要写回的管线文件内容。

    提案落不进 Spec 时在这里就报错：不让一个非法提案走到确认那一步。
    SplitProposal 只替换现有管线的 split 步骤（ADR-0018）；CleaningProposal
    整条替换（既有行为）。
    """
    proposal = load_proposal(project_dir, relative)
    kind = str(proposal.get("kind"))
    steps = _proposal_steps(proposal)
    if not steps:
        raise FtwError(f"提案里没有步骤：{relative}", code=EXIT_CONFIG)
    raw = _read_spec_raw(project_dir)
    if kind == KIND_SPLIT:
        steps = _merge_split_steps(raw, steps)
    raw["data"]["pipeline"] = steps
    errors = validate_mapping(raw)
    if errors:
        raise FtwError(
            f"提案落不进 Spec：{errors[0].message}",
            code=EXIT_CONFIG,
            hint=f"位置 {errors[0].loc}",
        )
    project = Project.model_validate(raw)
    impact = 0
    for step in proposal.get("steps") or []:
        if isinstance(step, dict):
            impact += int((step.get("expected_impact") or {}).get("rows", 0) or 0)
    return ApplyPlan(
        proposal_id=str(proposal.get("proposal_id", "")),
        proposal_path=relative,
        steps=tuple(steps),
        impact_rows=impact,
        requires_approval=bool(proposal.get("requires_approval")),
        pipeline_text=render_files(project)[PIPELINE_PATH],
    )


def _print_plan(out: TextIO, plan: ApplyPlan) -> None:
    """把要动的东西摊开给人看：步骤、影响行数、审批标记。"""
    out.write(f"提案 {plan.proposal_path}（id={plan.proposal_id}）\n")
    for step in plan.steps:
        params = step.get("with") or {}
        suffix = f" {params}" if params else ""
        out.write(f"  - {step['id']}{suffix}\n")
    approval = "是" if plan.requires_approval else "否"
    out.write(f"预计影响 {plan.impact_rows} 行；需审批：{approval}\n")


def _confirm_tty(
    prompt: str,
    *,
    yes: bool = False,
    stream_in: TextIO | None = None,
    stream_out: TextIO | None = None,
) -> bool:
    """破坏性/不可逆动作交互确认；非交互环境未传 --yes 时抛 EXIT_CONFIG。"""
    out = stream_out if stream_out is not None else sys.stdout
    if yes:
        out.write("已用 --yes 批准执行\n")
        return True
    source = stream_in if stream_in is not None else sys.stdin
    if not source.isatty():
        raise FtwError(
            "非交互环境不能确认执行：加 --yes 显式批准",
            code=EXIT_CONFIG,
        )
    out.write(prompt)
    out.flush()
    return source.readline().strip().lower() in AFFIRMATIONS


def _confirm(options: ApplyOptions) -> bool:
    """人确认才动手；非交互环境须显式 --yes。"""
    return _confirm_tty(
        options.prompt,
        yes=options.yes,
        stream_in=options.stream_in,
        stream_out=options.stream_out,
    )


def _snapshot_target(project_dir: Path, plan: ApplyPlan) -> Path:
    """快照落点：同提案重复 apply 不覆盖旧底，改落到带时间戳的新目录（AGENTS §6.7 #6）。"""
    base = agent_snapshot_root(project_dir) / (plan.proposal_id or "unknown")
    if not base.exists():
        return base
    # 时间戳格式与 jobs.next_id 一致；同一秒内再 apply 会撞名，追加序号兜底。
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = base.parent / f"{base.name}-{stamp}"
    serial = 1
    while candidate.exists():
        candidate = base.parent / f"{base.name}-{stamp}-{serial}"
        serial += 1
    return candidate


def _snapshot(project_dir: Path, plan: ApplyPlan) -> str:
    """覆盖前留底：旧 Spec、旧管线、旧数据集。返回工程内相对路径。"""
    target = _snapshot_target(project_dir, plan)
    for relative in SNAPSHOT_FILES:
        source = project_dir / relative
        if source.is_file():
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    for relative in SNAPSHOT_DIRS:
        source = project_dir / relative
        if source.is_dir():
            shutil.copytree(source, target / relative, dirs_exist_ok=True)
    return target.relative_to(workspace_root(project_dir)).as_posix()


def _write_spec(project_dir: Path, plan: ApplyPlan) -> None:
    """写 Spec 与管线文件：Spec 是事实源，管线文件是它的渲染物。"""
    raw = _read_spec_raw(project_dir)
    raw["data"]["pipeline"] = [dict(step) for step in plan.steps]
    (project_dir / SPEC_PATH).write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    pipeline_path = project_dir / PIPELINE_PATH
    pipeline_path.parent.mkdir(parents=True, exist_ok=True)
    pipeline_path.write_text(plan.pipeline_text, encoding="utf-8")


def _artifacts(project_dir: Path) -> list[dict[str, Any]]:
    """产物清单：路径 + sha256 + 字节数。审计要能证明产出是哪一版。"""
    entries: list[dict[str, Any]] = []
    targets = sorted((project_dir / "datasets" / "validated").glob("*"))
    targets.append(project_dir / "reports" / "data_quality.json")
    for path in targets:
        if not path.is_file():
            continue
        entries.append(
            {
                "path": path.relative_to(project_dir).as_posix(),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    return entries


def _append_audit(project_dir: Path, record: dict[str, Any]) -> None:
    """追加一条审计行：只增不删，历史可回溯（AGENTS §6.7 #6）。"""
    path = agent_audit_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _audit_record(
    plan: ApplyPlan,
    *,
    action: str,
    command: list[str],
    exit_code: int | None,
    artifacts: list[dict[str, Any]],
    snapshot: str | None,
    leakage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stamp = _now()
    return {
        "ts": stamp,
        "approved_at": stamp if action == "approved" else None,
        "action": action,
        "actor": "human",
        "proposal_id": plan.proposal_id,
        "proposal": plan.proposal_path,
        "requires_approval": plan.requires_approval,
        "steps": [str(step["id"]) for step in plan.steps],
        "impact_rows": plan.impact_rows,
        "command": list(command),
        "exit_code": exit_code,
        "artifacts": artifacts,
        "snapshot": snapshot,
        "leakage": leakage,
    }


def run_leakage_audit(project_dir: Path) -> dict[str, Any]:
    """构建后自动审计：`audit_overlaps(require_splits=True)`，报告写 reports/leakage.json。

    fail-closed（R2）：缺分片/重叠/解析失败都 ok=False，退出码 11——不许输出
    「没有重叠」给缺分片的数据开脱。
    """
    result = audit.audit_overlaps(project_dir, require_splits=True)
    path = project_dir / LEAKAGE_REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def leakage_summary(result: dict[str, Any]) -> dict[str, Any]:
    """审计行里的 leakage 块：条数、样例、理由与建议（对话回填用，02-data §4）。"""
    overlaps = result.get("overlaps") or []
    suggestions: list[str] = []
    if overlaps:
        suggestions = [
            "先跑去重（dedupe exact）再重建",
            "换一个 seed 重新划分",
            "调 ratios，或改 strategy=by_source 按来源整组切分防泄漏",
        ]
    elif result.get("reasons"):
        suggestions = ["按 reasons 补齐缺失分片后重跑（缺分片不许说「没有重叠」）"]
    return {
        "ok": bool(result.get("ok")),
        "overlaps": len(overlaps),
        "samples": overlaps[:3],
        "checked": dict(result.get("checked") or {}),
        "reasons": [str(item) for item in result.get("reasons") or []],
        "suggestions": suggestions,
    }


def _restore_from_snapshot(project_dir: Path, snapshot_dir: Path) -> None:
    """构建或泄漏审计失败时从快照恢复 project.yaml、管线与 datasets/validated/。"""
    ws_root = workspace_root(project_dir)
    assert_no_symlink_chain(snapshot_dir, ws_root)
    for relative in RESTORE_FILES:
        backed = snapshot_dir / relative
        if backed.is_file():
            assert_no_symlink_chain(backed, snapshot_dir)
            target = project_dir / relative
            assert_no_symlink_chain(target, project_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backed, target)
    for relative in RESTORE_DIRS:
        target_dir = project_dir / relative
        backed_dir = snapshot_dir / relative
        if target_dir.exists() or target_dir.is_symlink():
            assert_no_symlink_chain(target_dir, project_dir)
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        if backed_dir.is_dir():
            assert_no_symlink_chain(backed_dir, snapshot_dir)
            shutil.copytree(backed_dir, target_dir, dirs_exist_ok=True)


def execute_apply(
    root: Path,
    project_dir: Path,
    plan: ApplyPlan,
    options: ApplyOptions,
) -> dict[str, Any]:
    """确认 → 快照 → 写 Spec 与管线 → 跑构建 → 自动泄漏审计 → 失败自动回滚 → 记审计。

    拒绝也是一种结果：无数据变更，但同样记审计（PRD US-AGENT-004）。
    构建退出码 0 后自动跑 audit_overlaps（R2 fail-closed）：重叠≠0 或缺分片
    → 执行标 failed、退出码 11，自动从快照恢复旧 Spec/管线/validated 数据，
    审计行带重叠条数、样例与建议（02-data §4）。
    """
    out = options.stream_out if options.stream_out is not None else sys.stdout
    _print_plan(out, plan)
    if not _confirm(options):
        record = _audit_record(
            plan, action="rejected", command=[], exit_code=None, artifacts=[], snapshot=None
        )
        _append_audit(project_dir, record)
        return {"status": "rejected", "audit": record, "exit_code": 0}
    # 动 Spec 之前先拒并发（PRD 退出码 17）：写了一半才发现有任务在跑，快照就白留了。
    # execute 内部拿锁后还会再查一次，这里只是把失败提前到任何写盘动作之前。
    runner.reject_concurrent(root, project_dir.name)
    snapshot = _snapshot(project_dir, plan)
    snapshot_dir = root / snapshot
    try:
        _write_spec(project_dir, plan)
        kind, command, argv = runner.describe_build(project_dir, False)
        job = runner.execute(root, project_dir, project_dir.name, kind, command, argv)
        exit_code = job.exit_code if job.exit_code is not None else 1
        leakage: dict[str, Any] | None = None
        if exit_code == 0:
            result = run_leakage_audit(project_dir)
            leakage = leakage_summary(result)
            if not result.get("ok"):
                exit_code = int(result.get("exit_code") or EXIT_LEAK)
        if exit_code != 0:
            _restore_from_snapshot(project_dir, snapshot_dir)
    except BaseException:
        _restore_from_snapshot(project_dir, snapshot_dir)
        raise
    record = _audit_record(
        plan,
        action="approved",
        command=list(argv),
        exit_code=exit_code,
        artifacts=_artifacts(project_dir),
        snapshot=snapshot,
        leakage=leakage,
    )
    _append_audit(project_dir, record)
    return {
        "status": "applied" if exit_code == 0 else "failed",
        "job": job.to_dict(),
        "audit": record,
        "leakage": leakage,
        "exit_code": exit_code,
    }
