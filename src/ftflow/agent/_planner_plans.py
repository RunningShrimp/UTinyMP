"""11b 任务计划产物（agent/<name>/plans/plan-vNNN.yaml，02-data §2 / REQ-TASK-001）。

独立叶子模块：仅依赖标准库、PyYAML 与 core.{errors,jobs,locks,workspace}。
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import jobs, locks, workspace
from ftflow.core.errors import EXIT_CONFIG, FtwError

PLAN_API_VERSION = "ftflow.dev/v1"
PLAN_KIND = "TaskPlan"
PLAN_MODE = "rule"
PLAN_NAME_PATTERN = re.compile(r"^plan-v(\d{3})$")
PLAN_STATUS_DRAFT = "draft"
PLAN_STATUS_CONFIRMED = "confirmed"
PLAN_STATUS_SUPERSEDED = "superseded"

# 固定五阶段骨架：任务澄清 → 数据获取 → 画像与提案 → 划分与审计 → 数据就绪。
# acceptance 用 GWT 句式（§6.2），req_id 与 02-data §8 的验收编号一一对应。
PLAN_STAGES: tuple[dict[str, Any], ...] = (
    {
        "id": "clarify",
        "title": "任务澄清",
        "req_id": "REQ-TASK-001",
        "depends_on": [],
        "actions": ["task.analyze", "spec.validate"],
        "acceptance": (
            "Given 用户给出目标 When task.analyze Then 槽位缺口清单与简报草稿"
            "落会话，每条结论引用输入原文"
        ),
    },
    {
        "id": "data",
        "title": "数据获取",
        "req_id": "REQ-DATA-101",
        "depends_on": ["clarify"],
        "actions": ["data.search", "data.select", "data.collect"],
        "acceptance": (
            "Given 搜索选中超阈值候选 When data.collect 未带审批 Then 退出码 6，"
            "datasets/source/ 无新目录"
        ),
    },
    {
        "id": "profile",
        "title": "画像与提案",
        "req_id": "REQ-DATA-102",
        "depends_on": ["data"],
        "actions": ["data.profile", "data.split.propose"],
        "acceptance": (
            "Given 源数据在位 When data.profile Then reports/profile.json 落盘，"
            "划分提案只写 proposals/ 并带证据路径"
        ),
    },
    {
        "id": "split-audit",
        "title": "划分与审计",
        "req_id": "REQ-DATA-103",
        "depends_on": ["profile"],
        "actions": ["data.apply", "audit.run"],
        "acceptance": (
            "Given 划分提案被确认 When data.apply 构建退出码 0 Then 自动重叠审计，"
            "leakage 结果入审计行；重叠或缺分片退 11"
        ),
    },
    {
        "id": "ready",
        "title": "数据就绪",
        "req_id": "REQ-DATA-105",
        "depends_on": ["split-audit"],
        "actions": [],
        "acceptance": (
            "Given 同一源文件与同一 split 参数 When 重跑 build_data Then "
            "命中构建键缓存，版本号与产物哈希不变"
        ),
    },
)


def plans_dir(root: Path, project: str | None) -> Path:
    """计划落点：agent/<project>/plans/；工程未定（project=None）落 agent/plans/。"""
    base = root / "agent"
    if project:
        if not workspace.PROJECT_NAME_PATTERN.fullmatch(project):
            raise FtwError(
                f"工程名不合法：{project}",
                code=EXIT_CONFIG,
                hint="工程名只能用小写字母、数字和连字符（2-39 位，字母开头）",
            )
        base = base / project
    return base / "plans"


def _plan_audit_path(root: Path, project: str | None) -> Path:
    """计划审计行：agent/audit/<project>.jsonl；工程未定落 workspace.jsonl。"""
    return root / "agent" / "audit" / f"{project or 'workspace'}.jsonl"


def _append_plan_audit(root: Path, project: str | None, record: Mapping[str, Any]) -> None:
    """追加一条计划审计行：只增不删，历史可回溯（apply._append_audit 同款骨架）。"""
    path = _plan_audit_path(root, project)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")


def _plan_versions(root: Path, project: str | None) -> list[int]:
    directory = plans_dir(root, project)
    if not directory.is_dir():
        return []
    out: list[int] = []
    for path in directory.glob("plan-v*.yaml"):
        matched = PLAN_NAME_PATTERN.match(path.stem)
        if matched:
            out.append(int(matched.group(1)))
    return sorted(out)


def _plan_path(root: Path, project: str | None, plan_id: str) -> Path:
    if not PLAN_NAME_PATTERN.fullmatch(plan_id):
        raise FtwError(
            f"plan_id 不合法：{plan_id}",
            code=EXIT_CONFIG,
            hint="plan_id 形如 plan-v001（文件名 plan-vNNN.yaml）",
        )
    return plans_dir(root, project) / f"{plan_id}.yaml"


def _dump_plan(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(dict(payload), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def _load_plan(root: Path, project: str | None, plan_id: str) -> tuple[Path, dict[str, Any]]:
    path = _plan_path(root, project, plan_id)
    if not path.is_file():
        raise FtwError(
            f"计划不存在：{plan_id}",
            code=EXIT_CONFIG,
            hint=f"先 plan.create（计划落 {plans_dir(root, project)}）",
        )
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"计划无法解析：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict) or payload.get("kind") != PLAN_KIND:
        raise FtwError(f"不是任务计划（kind 应为 {PLAN_KIND}）：{path.name}", code=EXIT_CONFIG)
    return path, payload


def _resolve_plan_project(root: Path, plan_id: str) -> str | None:
    """跨工程解析 plan_id（09 §4 plan.revise/confirm 没有 project 参数）。

    在 agent/plans/ 与各 agent/<project>/plans/ 里找同名计划；找不到报不存在，
    多处同名报歧义——不猜。
    """
    hits: list[str | None] = []
    names = [row["name"] for row in workspace.list_projects(root)]
    for project in [None, *names]:
        if (plans_dir(root, project) / f"{plan_id}.yaml").is_file():
            hits.append(project)
    if not hits:
        raise FtwError(
            f"计划不存在：{plan_id}",
            code=EXIT_CONFIG,
            hint="先 plan.create；带 project 参数可加速定位",
        )
    if len(hits) > 1:
        raise FtwError(
            f"plan_id 在多个工程下重名：{plan_id}",
            code=EXIT_CONFIG,
            hint="plan.revise/confirm 补 project 参数消歧",
        )
    return hits[0]


def _stage_ids() -> list[str]:
    return [str(stage["id"]) for stage in PLAN_STAGES]


def create_plan(
    root: Path,
    *,
    project: str | None = None,
    brief: Mapping[str, Any] | None = None,
    constraints: Mapping[str, Any] | None = None,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """产出新计划 plan-vNNN.yaml（status=draft）：五阶段骨架 + 简报 goal 填槽。

    02-data §2 / REQ-TASK-001：五阶段齐全、每阶段有 REQ-ID 与 GWT 判据；
    rule 模式无 LLM key 也出（骨架是固定的，goal 只填 metadata）。
    """
    goal = str((brief or {}).get("goal") or "").strip()
    if not goal:
        raise FtwError(
            "简报缺 goal：计划的三/四/五阶段都要围着目标验收转",
            code=EXIT_CONFIG,
            hint="先走澄清拿全五项，brief.goal 非空再 plan.create",
        )
    number = (_plan_versions(root, project)[-1:] or [0])[0] + 1
    plan_id = f"plan-v{number:03d}"
    payload = {
        "apiVersion": PLAN_API_VERSION,
        "kind": PLAN_KIND,
        "mode": PLAN_MODE,
        "plan_id": plan_id,
        "status": PLAN_STATUS_DRAFT,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": {
            "goal": goal,
            "constraints": dict(constraints or {}),
            "revise_of": None,
            "instruction": None,
            "scope": [],
        },
        "stages": [dict(stage) for stage in PLAN_STAGES],
    }
    path = _plan_path(root, project, plan_id)
    _dump_plan(path, payload)
    relative = path.relative_to(root).as_posix()
    _append_plan_audit(
        root,
        project,
        {
            "ts": payload["generated_at"],
            "action": "plan.create",
            "actor": "planner",
            "conversation_id": conversation_id,
            "plan_id": plan_id,
            "path": relative,
            "status": PLAN_STATUS_DRAFT,
            "stages": _stage_ids(),
        },
    )
    return {
        "plan_id": plan_id,
        "path": relative,
        "steps": _stage_ids(),
        "diff": None,
    }


def revise_plan(
    root: Path,
    *,
    project: str | None = None,
    plan_id: str,
    instruction: str,
    scope: list[str] | None = None,
) -> dict[str, Any]:
    """产出 plan-vNNN+1（draft）与相对旧版的 unified diff（02-data §2）。

    旧版若还是 draft 则标 superseded；旧版已 confirmed（active）则保持生效
    ——未经确认的新计划不替换 active，confirm 新版那一刻才交接。
    """
    if not instruction.strip():
        raise FtwError("revise 需要非空 instruction", code=EXIT_CONFIG)
    if project is None:
        project = _resolve_plan_project(root, plan_id)
    old_path, old = _load_plan(root, project, plan_id)
    status = str(old.get("status"))
    if status == PLAN_STATUS_SUPERSEDED:
        raise FtwError(
            f"计划 {plan_id} 已被更新版本取代，不能再改它",
            code=EXIT_CONFIG,
            hint="revise 最新的 draft 或 confirmed 计划",
        )
    number = (_plan_versions(root, project)[-1:] or [0])[0] + 1
    new_id = f"plan-v{number:03d}"
    new: dict[str, Any] = {
        "apiVersion": PLAN_API_VERSION,
        "kind": PLAN_KIND,
        "mode": PLAN_MODE,
        "plan_id": new_id,
        "status": PLAN_STATUS_DRAFT,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": {
            "goal": (old.get("metadata") or {}).get("goal"),
            "constraints": dict((old.get("metadata") or {}).get("constraints") or {}),
            "revise_of": plan_id,
            "instruction": instruction.strip(),
            "scope": [str(item) for item in scope or []],
        },
        "stages": [dict(stage) for stage in old.get("stages") or PLAN_STAGES],
    }
    old_text = old_path.read_text(encoding="utf-8")
    new_text = yaml.safe_dump(new, allow_unicode=True, sort_keys=False)
    diff_lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=plan_id,
        tofile=new_id,
    )
    diff_body = "".join(diff_lines) or f"# {plan_id} 与 {new_id} 内容一致\n"
    new_path = _plan_path(root, project, new_id)
    _dump_plan(new_path, new)
    (plans_dir(root, project) / f"{new_id}.diff").write_text(diff_body, encoding="utf-8")
    superseded: str | None = None
    if status == PLAN_STATUS_DRAFT:
        # draft 被改：直接标 superseded（没有 active 身份要保）
        old["status"] = PLAN_STATUS_SUPERSEDED
        _dump_plan(old_path, old)
        superseded = plan_id
    relative = new_path.relative_to(root).as_posix()
    _append_plan_audit(
        root,
        project,
        {
            "ts": new["generated_at"],
            "action": "plan.revise",
            "actor": "planner",
            "plan_id": new_id,
            "path": relative,
            "status": PLAN_STATUS_DRAFT,
            "revise_of": plan_id,
            "superseded": superseded,
            "instruction": instruction.strip()[:500],
            "stages": [str(stage.get("id")) for stage in new["stages"]],
        },
    )
    return {"new_plan_id": new_id, "diff": diff_body, "path": relative}


def confirm_plan(
    root: Path,
    *,
    project: str | None = None,
    plan_id: str,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """确认计划（可逆写 + 审计）：新版 confirmed 生效，其余 confirmed 版让位。

    幂等（09 §4）：scope=plan:{project}:{plan_id}（防多工程 plan-v001 碰撞），
    仅已绑定（bound is not None）重放返回 replayed=True；在途未绑定按并发 17 拒绝；
    失败路径自动释放键，成功后绑定 plan_id。
    """
    if project is None:
        project = _resolve_plan_project(root, plan_id)
    path, payload = _load_plan(root, project, plan_id)
    status = str(payload.get("status"))
    resolved_project = project or "workspace"
    scope_key = f"plan:{resolved_project}:{plan_id}"
    # 与 api/tools 同口径：同键异体（换 project/plan_id）不能静默回放旧确认。
    fingerprint = jobs.request_fingerprint({"plan_id": plan_id, "project": project})
    if idempotency_key:
        found, bound = jobs.idempotency_lookup(
            root, scope_key, idempotency_key, fingerprint=fingerprint
        )
        if found and bound is not None:
            return {"plan_id": plan_id, "active": True, "replayed": True}
        if found:
            raise FtwError(
                "同一幂等键的确认正在处理",
                code=locks.CONCURRENT_EXIT,
                hint="稍后重试，或换一个 Idempotency-Key",
            )
    if status == PLAN_STATUS_SUPERSEDED:
        raise FtwError(
            f"计划 {plan_id} 已被更新版本取代，不能确认",
            code=EXIT_CONFIG,
            hint="确认最新的 draft 计划",
        )
    if idempotency_key and not jobs.idempotency_claim(
        root, scope_key, idempotency_key, fingerprint=fingerprint
    ):
        raise FtwError(
            "同一幂等键的确认正在处理",
            code=locks.CONCURRENT_EXIT,
            hint="稍后重试，或换一个 Idempotency-Key",
        )
    try:
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        if status != PLAN_STATUS_CONFIRMED:
            payload["status"] = PLAN_STATUS_CONFIRMED
            _dump_plan(path, payload)
        # active 交接：同目录其余 confirmed 版标 superseded（只可能有一份 active）
        for other_path in plans_dir(root, project).glob("plan-v*.yaml"):
            if other_path == path or not PLAN_NAME_PATTERN.match(other_path.stem):
                continue
            try:
                other = yaml.safe_load(other_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                continue
            if isinstance(other, dict) and other.get("status") == PLAN_STATUS_CONFIRMED:
                other["status"] = PLAN_STATUS_SUPERSEDED
                _dump_plan(other_path, other)
        relative = path.relative_to(root).as_posix()
        _append_plan_audit(
            root,
            project,
            {
                "ts": stamp,
                "approved_at": stamp,
                "action": "plan.confirm",
                "actor": "human",
                "plan_id": plan_id,
                "path": relative,
                "status": PLAN_STATUS_CONFIRMED,
            },
        )
    except BaseException:
        if idempotency_key:
            jobs.idempotency_release(root, scope_key, idempotency_key)
        raise
    if idempotency_key:
        jobs.idempotency_bind(root, scope_key, idempotency_key, plan_id)
    return {"plan_id": plan_id, "active": True, "replayed": False}


def active_plan(root: Path, project: str | None) -> dict[str, Any] | None:
    """当前生效（confirmed）的计划；没有就 None——不猜、不拿 draft 顶替。"""
    for number in reversed(_plan_versions(root, project)):
        path = plans_dir(root, project) / f"plan-v{number:03d}.yaml"
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(payload, dict) and payload.get("status") == PLAN_STATUS_CONFIRMED:
            return payload
    return None
