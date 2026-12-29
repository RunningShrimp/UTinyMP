"""L1 只读工具实现：task.analyze / spec.validate / job.status / job.logs / train.diagnose。

从 agent/tools.py 拆分；仅依赖 ``_tools_schemas`` 与 ``ftflow.core.*``。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.agent._tools_schemas import (
    EVIDENCE_EXCERPT_CHARS,
    JOBS_EVIDENCE_LIMIT,
    RECOVERY_ATTEMPTS_LIMIT,
    RECOVERY_FILE_NAME,
    TOOL_JOB_LOGS,
    TOOL_JOB_STATUS,
    TOOL_SPEC_VALIDATE,
    TOOL_TASK_ANALYZE,
    TOOL_TRAIN_DIAGNOSE,
    JobLogsParams,
    JobStatusParams,
    SpecValidateParams,
    TaskAnalyzeParams,
    TrainDiagnoseParams,
)
from ftflow.core import jobs, logs, paths, profile, settings, spec
from ftflow.core.chat import Finding, FindingEvidence
from ftflow.core.errors import EXIT_CONFIG, EXIT_PARSE, FtwError
from ftflow.core.runner import MetricSource, job_metrics


def _planner_module() -> Any:
    """按需加载 planner：planner 顶层 import tools，此处为严格循环依赖隔离点。"""
    from ftflow.agent import planner

    return planner


def _require_root(root: Path | None, tool_name: str) -> Path:
    if root is None:
        raise FtwError(
            f"工具 {tool_name} 需要 workspace 根：executors['root'] 未提供",
            code=EXIT_CONFIG,
            hint="调 run_tool 时在 executors 里传 root",
        )
    return root


# --- L1：task.analyze ----------------------------------------------------------


def _collect_evidence(root: Path, params: TaskAnalyzeParams) -> list[str]:
    """真实读到的文件才进 evidence_refs（相对工作区路径，09 §1 refs_json 口径）。"""
    evidence: list[str] = []
    if params.project:
        relative = f"projects/{params.project}/{profile.PROFILE_PATH}"
        if (root / relative).is_file():
            evidence.append(relative)
    if not params.include_jobs:
        return evidence
    for job in jobs.list_jobs(root, limit=JOBS_EVIDENCE_LIMIT):
        if job.log_path and job.log_path not in evidence and (root / job.log_path).is_file():
            evidence.append(job.log_path)
    return evidence


def _task_analyze(
    root: Path | None, params: TaskAnalyzeParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """槽位解析 + workspace 证据（08 §1 第 1 轮：task.analyze 出缺口）。"""
    planner = _planner_module()

    workspace_root = _require_root(root, TOOL_TASK_ANALYZE)
    evidence = _collect_evidence(workspace_root, params)
    extracted = planner.extract_slots(params.user_input)
    gaps = [
        {
            "key": key,
            "question": planner.SLOT_QUESTIONS[key],
            "priority": "required" if key in planner.REQUIRED_SLOTS else "skippable",
        }
        for key in planner.slot_gaps(extracted)
    ]
    brief_draft = None if gaps else planner.compose_brief(extracted, params.user_input)
    return {"gaps": gaps, "brief_draft": brief_draft, "evidence_refs": evidence}


# --- L1：spec.validate ---------------------------------------------------------


def _deep_merge(base: dict[str, Any], patch: Mapping[str, Any]) -> None:
    """递归合并：patch 覆盖 base；dict 值继续下钻，列表/标量整体替换。"""
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _load_project_mapping(root: Path, project: str) -> dict[str, Any]:
    path = root / "projects" / project / "project.yaml"
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(
            f"读取工程 {project} 的 project.yaml 失败：{exc}",
            code=EXIT_PARSE,
            hint="确认工程已创建（ftflow new）且 project.yaml 可读",
        ) from exc
    if not isinstance(loaded, dict):
        raise FtwError(f"工程 {project} 的 project.yaml 顶层必须是映射", code=EXIT_PARSE)
    return loaded


def _spec_validate(
    root: Path | None, params: SpecValidateParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """包 core.spec.validate_mapping：patch 深合并后校验，返回字段级错误列表。"""
    mapping = params.spec_mapping
    if mapping is None and params.project is not None:
        mapping = _load_project_mapping(_require_root(root, TOOL_SPEC_VALIDATE), params.project)
    if mapping is None and params.patch is None:
        raise FtwError(
            "spec.validate 需要三参至少一项：project / spec_mapping / patch",
            code=EXIT_PARSE,
            hint="09 §4：三参同缺按 422 validation 处理",
        )
    merged: dict[str, Any] = deepcopy(dict(mapping)) if mapping else {}
    if params.patch:
        _deep_merge(merged, params.patch)
    errors = spec.validate_mapping(merged)
    return {"valid": not errors, "errors": [error.model_dump() for error in errors]}


# --- L1：job.status / job.logs -------------------------------------------------


def _job_status(
    root: Path | None, params: JobStatusParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    workspace_root = _require_root(root, TOOL_JOB_STATUS)
    job = jobs.get_job(workspace_root, params.job_id)
    if params.project is not None and job.project != params.project:
        raise FtwError(
            f"任务 {job.id} 属于工程 {job.project}，不是 {params.project}",
            hint="核对 job_id 与工程名（job 不存在沿既有 FtwError → 404，09 §4）",
        )
    result: dict[str, Any] = dict(job.to_dict())
    if params.with_metrics:
        result["metrics"] = job_metrics(workspace_root, MetricSource.of(job))
    return result


def scrub_workspace_text(root: Path, text: str) -> str:
    """抹除工作区绝对路径与已知机密，避免日志回执泄露本机目录或密钥。"""
    for candidate in (str(root.resolve()), str(root)):
        if len(candidate) > 1:
            text = text.replace(candidate, "")
    return settings.scrub_secrets(text, settings.secret_values_for_scrub(root))


def _job_logs(
    root: Path | None, params: JobLogsParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    workspace_root = _require_root(root, TOOL_JOB_LOGS)
    job = jobs.get_job(workspace_root, params.job_id)
    if params.follow:
        raise FtwError(
            "job.logs 的 follow 需要 SSE 事件流；M1 工具入口只做同步返回",
            hint="follow 走 /api/projects/{name}/jobs/{id}/logs 事件流（05 §3）",
        )
    if not job.log_path or "\x00" in job.log_path:
        raise FtwError("任务日志路径无效", code=EXIT_CONFIG)
    log_rel = Path(job.log_path)
    if log_rel.is_absolute():
        raise FtwError(f"任务日志路径越出工作区：{job.log_path}", code=EXIT_CONFIG)
    raw_path = workspace_root / log_rel
    path = paths.assert_no_symlink_chain(raw_path, workspace_root)
    if log_rel.parts[:2] == ("state", "logs"):
        path = paths.assert_no_symlink_chain(raw_path, workspace_root / "state" / "logs")
    if params.since_bytes is not None:
        text, position = logs.read_new(path, params.since_bytes)
    else:
        text, position = logs.read_new(path, logs.tail_start(path))
        lines = text.splitlines()
        if len(lines) > params.tail_lines:
            text = "\n".join(lines[-params.tail_lines :]) + "\n"
    return {
        "text": scrub_workspace_text(workspace_root, text),
        "position": position,
        "status": job.status,
    }


# --- L1：train.diagnose（M1 只读部分，08 §0 R3） --------------------------------


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _evidence(path: str, text: str) -> FindingEvidence:
    """整文件级证据：JSON 报告没有行号，line=0 表示文件级；摘录截断防膨胀。"""
    return FindingEvidence(path=path, line=0, text=text[:EVIDENCE_EXCERPT_CHARS])


def read_json_file(path: Path) -> dict[str, Any] | None:
    """只读解析；坏文件不写不删，按无材料处理（诊断不改现场）。"""
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


# 向后兼容别名（供既有测试或调用方平滑过渡）
_read_json_file = read_json_file


def _attempts_of(payload: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    if not payload:
        return []
    attempts = payload.get("attempts")
    if not isinstance(attempts, list):
        return []
    return [entry for entry in attempts if isinstance(entry, Mapping)]


def _finding_no_materials(job: jobs.Job) -> Finding:
    """没有 run 目录或报告时的兜底结论：无证据不出诊断（§3.5 #5）。"""
    evidence = [_evidence(job.log_path, "任务日志（如存在）")] if job.log_path else []
    return Finding(
        id=f"diag-{job.id}-none",
        signal="NO_ERROR_REPORT",
        severity="info",
        evidence=evidence,
        conclusion="无 error.json/recovery.json：任务未失败或诊断报告未生成（只读，不补写）",
        at=_now_iso(),
    )


def _finding_from_error(job: jobs.Job, payload: Mapping[str, Any]) -> Finding:
    error_rel = f"projects/{job.project}/{job.run_dir}/error.json"
    evidence = [_evidence(error_rel, json.dumps(payload, ensure_ascii=False))]
    if job.log_path:
        evidence.append(_evidence(job.log_path, "训练日志（结论以该文件为原始证据）"))
    suggestions = payload.get("suggestions") or []
    return Finding(
        id=f"diag-{job.id}-error",
        signal=str(payload.get("code") or "UNKNOWN"),
        severity="error",
        evidence=evidence,
        conclusion=str(payload.get("message") or f"失败码 {payload.get('code') or 'UNKNOWN'}"),
        suggestion="；".join(str(item) for item in suggestions) or None,
        at=str(payload.get("created_at") or _now_iso()),
    )


def _finding_from_recovery(job: jobs.Job, attempts: list[Mapping[str, Any]]) -> Finding:
    recovery_rel = f"projects/{job.project}/{job.run_dir}/{RECOVERY_FILE_NAME}"
    exhausted = len(attempts) >= RECOVERY_ATTEMPTS_LIMIT
    return Finding(
        id=f"diag-{job.id}-recovery",
        signal="AUTO_HEAL_ATTEMPTS",
        severity="info",
        evidence=[_evidence(recovery_rel, json.dumps(attempts[-1], ensure_ascii=False))],
        conclusion=f"白名单自愈已记录 {len(attempts)} 次（recovery.json 只增不删）",
        suggestion="白名单重试已用尽，需要人工确认后续参数（码 6 语义，出 heal 卡片）"
        if exhausted
        else None,
        at=str(attempts[-1].get("at") or _now_iso()),
    )


def _train_diagnose(
    root: Path | None, params: TrainDiagnoseParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """只读诊断：汇总 run 目录 error.json + recovery.json（08 §0 R3，不写参数）。

    requires_approval：有失败报告且白名单自愈次数达到上限（§3.5 #5 重试 ≤2）。
    retried 恒 False：M1 重试回路延后（R3），重试由 planner 后续批次驱动。
    """
    del executors  # 只读实现不使用注入执行器
    workspace_root = _require_root(root, TOOL_TRAIN_DIAGNOSE)
    job = jobs.get_job(workspace_root, params.job_id)
    if not job.project or not job.run_dir:
        return {
            "findings": [_finding_no_materials(job).model_dump(mode="json")],
            "heal_plan": None,
            "requires_approval": False,
            "retried": False,
        }
    project_dir = workspace_root / "projects" / job.project
    error_payload = read_json_file(project_dir / job.run_dir / "error.json")
    recovery_payload = read_json_file(project_dir / job.run_dir / RECOVERY_FILE_NAME)
    findings: list[Finding] = []
    if error_payload:
        findings.append(_finding_from_error(job, error_payload))
    else:
        findings.append(_finding_no_materials(job))
    attempts = _attempts_of(recovery_payload)
    if attempts:
        findings.append(_finding_from_recovery(job, attempts))
    requires_approval = bool(error_payload) and len(attempts) >= RECOVERY_ATTEMPTS_LIMIT
    return {
        # 09 §4 约定：返回 Pydantic 模型 model_dump(mode="json")，消息载荷可直接落库
        "findings": [finding.model_dump(mode="json") for finding in findings],
        "heal_plan": None,
        "requires_approval": requires_approval,
        "retried": False,
    }
