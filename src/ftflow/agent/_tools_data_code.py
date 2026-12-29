"""L3 审批绑定门禁、11c 代码修改回路与 11b 数据管道工具。

从 agent/tools.py 拆分；仅依赖 ``_tools_schemas``、``_tools_read``、同层数据模块与
``ftflow.core.*``。
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ftflow.agent import apply as apply_module
from ftflow.agent import code_proposals as code_proposals_module
from ftflow.agent import collect as collect_module
from ftflow.agent import proposals as proposals_module
from ftflow.agent import search as search_module
from ftflow.agent._tools_read import _planner_module, _require_root, read_json_file
from ftflow.agent._tools_schemas import (
    EXEC_APPROVAL,
    EXEC_DISPATCH_STOP,
    EXEC_DISPATCH_TRAIN,
    EXEC_START_DETACHED,
    EXEC_STOP_JOB,
    TOOL_AUDIT_RUN,
    TOOL_CODE_APPLY,
    TOOL_CODE_GENERATE,
    TOOL_CODE_PROPOSE,
    TOOL_DATA_APPLY,
    TOOL_DATA_COLLECT,
    TOOL_DATA_PROFILE,
    TOOL_DATA_SEARCH,
    TOOL_DATA_SELECT,
    TOOL_DATA_SPLIT_PROPOSE,
    TOOL_EVAL_RUN,
    TOOL_MODEL_EXPORT,
    TOOL_PLAN_CONFIRM,
    TOOL_PLAN_CREATE,
    TOOL_PLAN_REVISE,
    TOOL_TRAIN_DEPLOY,
    TOOL_TRAIN_STOP,
    ApprovalLike,
    AuditRunParams,
    CodeApplyParams,
    CodeGenerateParams,
    CodeProposeParams,
    DataApplyParams,
    DataCollectParams,
    DataProfileParams,
    DataSearchParams,
    DataSelectParams,
    DataSplitProposeParams,
    PlanConfirmParams,
    PlanCreateParams,
    PlanReviseParams,
    ToolParamError,
    ToolSpec,
    TrainDeployParams,
    TrainStopParams,
)
from ftflow.core import audit, chat, fs, jobs, paths, profile, runner, workspace
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_LEAK, FtwError

# --- 审批与参数绑定门禁（R4 / 09 §3/§4） -------------------------------------


def _approval_view(approval: ApprovalLike) -> tuple[str | None, str | None, Mapping[str, Any]]:
    """审批记录 → (status, kind, payload)；接受 ApprovalRecord 对象或映射。"""
    if approval is None:
        return None, None, {}
    if isinstance(approval, Mapping):
        status: Any = approval.get("status")
        kind: Any = approval.get("kind")
        raw_payload: Any = approval.get("payload")
    else:
        status = getattr(approval, "status", None)
        kind = getattr(approval, "kind", None)
        raw_payload = getattr(approval, "payload", None)
    if raw_payload is None:
        payload: Mapping[str, Any] = {}
    elif isinstance(raw_payload, Mapping):
        payload = raw_payload
    else:
        raise FtwError(
            "审批载荷格式不合法：必须为对象",
            code=EXIT_APPROVAL,
            hint="审批 payload 必须是 JSON 对象或空",
        )
    kind_text = str(getattr(kind, "value", kind)) if kind is not None else None
    return (str(status) if status is not None else None), kind_text, payload


def _validate_target_alias(raw: str) -> str:
    """校验目标别名：禁路径穿越、分隔符与控制字符。"""
    if (
        not raw
        or raw != raw.strip()
        or raw in {".", ".."}
        or ".." in raw
        or "/" in raw
        or "\\" in raw
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw)
        or not chat.TARGET_ALIAS_RE.fullmatch(raw)
    ):
        raise ToolParamError(
            f"目标别名不合法：{raw!r}",
            errors=[
                {
                    "loc": "/target",
                    "message": "只允许字母、数字、点、下划线、连字符，禁止 ..、分隔符或控制字符",
                }
            ],
            hint="传 'local' 或已登记的远端别名",
        )
    return raw


def _check_deploy_action(tool_name: str, payload: Mapping[str, Any]) -> None:
    """校验 kind=deploy 卡片的 payload.action 与工具语义严格匹配。"""
    action = payload.get("action")
    if tool_name == TOOL_TRAIN_DEPLOY and action not in (None, "", "train"):
        raise FtwError(
            f"审批载荷不符：action={action!r} 的卡片不能用于 train.deploy 起训",
            code=EXIT_APPROVAL,
            hint="请使用起训审批卡片执行 train.deploy",
        )
    required = {
        TOOL_TRAIN_STOP: "stop",
        TOOL_EVAL_RUN: "eval",
        TOOL_MODEL_EXPORT: "export",
    }.get(tool_name)
    if required is not None and action != required:
        raise FtwError(
            f"审批载荷不符：{tool_name} 必须持已批准的 kind=deploy 且 action={required} 卡片",
            code=EXIT_APPROVAL,
            hint=f"请先发起对应请求并批准 action={required} 的卡片",
        )


def _check_binding_mismatch(tool_name: str, field: str, actual: Any, expected: Any) -> None:
    raise FtwError(
        f"审批载荷不符：{tool_name} 的 {field}={expected!r} 与卡片绑定 {actual!r} 不一致",
        code=EXIT_APPROVAL,
        hint="严禁跨工程或篡改参数复用审批卡片，请重新发起审批",
    )


def _check_str_binding(
    tool_name: str,
    payload: Mapping[str, Any],
    key: str,
    expected: str,
    *,
    required: bool = False,
) -> None:
    if key not in payload:
        if required:
            _check_binding_mismatch(tool_name, key, None, expected)
        return
    actual = payload[key]
    if not isinstance(actual, str) or not actual or actual != expected:
        _check_binding_mismatch(tool_name, key, actual, expected)


def _check_eval_export_binding(name: str, payload: Mapping[str, Any], params: Any) -> None:
    project = str(getattr(params, "project", "") or "")
    _check_str_binding(name, payload, "project", project, required=True)
    if name == TOOL_EVAL_RUN:
        if "adapter" in payload and payload["adapter"] is not None:
            expected_adapter = str(getattr(params, "adapter", ""))
            if not isinstance(payload["adapter"], str) or payload["adapter"] != expected_adapter:
                _check_binding_mismatch(name, "adapter", payload["adapter"], expected_adapter)
        if "max_new_tokens" in payload and payload["max_new_tokens"] is not None:
            tokens = payload["max_new_tokens"]
            expected_tokens = getattr(params, "max_new_tokens", None)
            if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens != expected_tokens:
                _check_binding_mismatch(name, "max_new_tokens", tokens, expected_tokens)
        return
    for key in ("fmt", "quant", "adapter"):
        if key in payload and payload[key] is not None:
            expected = getattr(params, key, None)
            if not isinstance(payload[key], str) or payload[key] != expected:
                _check_binding_mismatch(name, key, payload[key], expected)


def _check_deploy_binding(name: str, payload: Mapping[str, Any], params: Any) -> None:
    """校验 L3 审批卡的工程与关键参数绑定，防止跨工程/篡改参数重放。"""
    if name in (TOOL_EVAL_RUN, TOOL_MODEL_EXPORT):
        _check_eval_export_binding(name, payload, params)
    elif name == TOOL_TRAIN_DEPLOY:
        project = str(getattr(params, "project", "") or "")
        expected_target = str(getattr(params, "target", "local") or "local")
        _check_str_binding(name, payload, "project", project, required=True)
        _check_str_binding(name, payload, "target", expected_target, required=True)
    elif name == TOOL_TRAIN_STOP:
        _check_str_binding(
            name, payload, "job_id", str(getattr(params, "job_id", "") or ""), required=True
        )
        proj = payload.get("project")
        if not isinstance(proj, str) or not proj:
            _check_binding_mismatch(name, "project", proj, "<job.project>")
    elif name == TOOL_CODE_APPLY:
        _check_str_binding(
            name, payload, "project", str(getattr(params, "project", "") or ""), required=True
        )
        _check_str_binding(
            name,
            payload,
            "proposal_id",
            str(getattr(params, "proposal_id", "") or ""),
            required=True,
        )
    elif name == TOOL_DATA_APPLY:
        _check_str_binding(
            name, payload, "project", str(getattr(params, "project", "") or ""), required=True
        )
        _check_str_binding(
            name,
            payload,
            "proposal_id",
            str(getattr(params, "proposal_id", "") or ""),
            required=True,
        )
    elif name == TOOL_CODE_GENERATE:
        # planner._enter_briefing 在工程尚不存在时签发 kind=brief 卡片（project_name=None），
        # 故仅在卡片携带 project 键时强校验一致性，不设 required=True。
        _check_str_binding(name, payload, "project", str(getattr(params, "project", "") or ""))


def _require_approval(
    registry_spec: ToolSpec, approval: ApprovalLike, params: Any = None
) -> None:
    """档位门禁：L3 必须 approved（R4）；声明了 approval_kind 的还要 kind 与动作语义匹配。"""
    if registry_spec.tier != "L3":
        return
    if registry_spec.name == TOOL_MODEL_EXPORT and getattr(params, "dry_run", False) is True:
        return
    status, kind, payload = _approval_view(approval)
    if status != "approved":
        raise FtwError(
            f"工具 {registry_spec.name} 属 L3 档：需要已批准（approved）的审批记录才能执行",
            code=EXIT_APPROVAL,
            hint="先在会话审批卡片批准（09 §3），再由 planner 持卡调用",
        )
    if registry_spec.approval_kind is not None and kind != registry_spec.approval_kind:
        raise FtwError(
            f"审批种类不符：{registry_spec.name} 需要 kind={registry_spec.approval_kind}，"
            f"得到 {kind}",
            code=EXIT_APPROVAL,
            hint="审批 kind 枚举见 09 §1 approvals.kind CHECK",
        )
    _check_deploy_action(registry_spec.name, payload)
    _check_deploy_binding(registry_spec.name, payload, params)


# --- L3 执行链（T-M1-12）：执行体经 executors 注入，本模块不 import 两执行层 ----


def _require_executor(
    executors: Mapping[str, Any], key: str, tool_name: str
) -> Callable[..., Any]:
    fn = executors.get(key)
    if fn is None:
        raise FtwError(
            f"工具 {tool_name} 需要执行器 {key}，组合根未注入"
            "（Executors 装配归 api/cli，批次 4/5）",
            code=EXIT_CONFIG,
            hint="组合根构造 planner.Executors 并把它 as_mapping() 进 run_tool",
        )
    return fn


def _tool_fingerprint(params: BaseModel) -> str:
    """工具请求的载荷指纹：同键异体不静默回放（与 API 写路由同一口径）。"""
    return jobs.request_fingerprint(params.model_dump())


def _generated_files(project_dir: Path) -> list[str]:
    """工程内文件清单（相对工程根，排除 .git）；added/unchanged 都用这份口径。"""
    return sorted(
        path.relative_to(project_dir).as_posix()
        for path in project_dir.rglob("*")
        if path.is_file() and ".git" not in path.parts
    )


def _extract_codegen_options(raw_spec: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """从 Spec 映射提取可选 method 与已校验 target。"""
    method: str | None = None
    target: str | None = None
    training = raw_spec.get("training")
    if isinstance(training, Mapping):
        steps = training.get("steps")
        if isinstance(steps, list) and steps and isinstance(steps[0], Mapping):
            raw_method = steps[0].get("method")
            if isinstance(raw_method, str) and raw_method.strip():
                method = raw_method.strip()
        raw_target = training.get("target")
        if raw_target is not None:
            if not isinstance(raw_target, str):
                raise ToolParamError(
                    "spec.training.target 必须是字符串",
                    errors=[{"loc": "/spec/training/target", "message": "必须是字符串"}],
                )
            target = _validate_target_alias(raw_target) if raw_target != "" else None
    return method, target


def _create_project_from_spec(
    workspace_root: Path, params: CodeGenerateParams, method: str | None, target: str | None
) -> None:
    metadata = params.spec.get("metadata")
    model = params.spec.get("model")
    task = params.spec.get("task")
    goal = str(metadata.get("goal") or "") or None if isinstance(metadata, Mapping) else None
    model_id = str(model.get("id") or "") or None if isinstance(model, Mapping) else None
    brief = task.get("brief") if isinstance(task, Mapping) else None
    workspace.new_project(
        workspace_root,
        params.project,
        goal,
        model_id,
        options=workspace.NewProjectOptions(
            brief=dict(brief) if isinstance(brief, Mapping) and brief else None,
            method=method,
            auto_method=(method is None),
            target=target,
        ),
    )


def _code_generate(
    root: Path | None, params: CodeGenerateParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """工程生成（staging 链第①步；M1 由 kind=brief 审批覆盖，09 §4）。"""
    del executors  # 纯 core 调用，不需要注入执行体
    workspace_root = _require_root(root, TOOL_CODE_GENERATE)
    method, target = _extract_codegen_options(params.spec)
    project_dir = workspace_root / "projects" / params.project
    diff_ref = f"projects/{params.project}/project.yaml"
    scope = f"codegen:{params.project}"
    fingerprint = _tool_fingerprint(params)
    claimed, _ = jobs.idempotency_lookup(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    )
    if claimed and not project_dir.is_dir():
        jobs.idempotency_release(workspace_root, scope, params.idempotency_key)
        claimed = False
    if claimed or project_dir.is_dir():
        return {
            "created": False,
            "added": [],
            "changed": [],
            "unchanged": _generated_files(project_dir),
            "diff_ref": diff_ref,
        }
    _create_project_from_spec(workspace_root, params, method, target)
    jobs.idempotency_claim(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    )
    return {
        "created": True,
        "added": _generated_files(project_dir),
        "changed": [],
        "unchanged": [],
        "diff_ref": diff_ref,
    }


# --- 11c 修改回路（ADR-0017 / 04-codegen §3；09 §4 code.propose/code.apply 转正）


def _code_propose(
    root: Path | None, params: CodeProposeParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """code.propose（L2）：diff + 预检，只读不落盘（REQ-EDIT-002 的入口）。"""
    del executors
    workspace_root_dir = _require_root(root, TOOL_CODE_PROPOSE)
    result = code_proposals_module.propose_code_change(
        workspace_root_dir,
        params.project,
        params.instruction,
        files=params.files,
        base_rev=params.base_rev,
    )
    return {
        "proposal_id": result["proposal_id"],
        "files": result["files"],
        "diff_ref": result["diff_ref"],
        # 09 §4 preflight 是 {verify_ok}；issues 是 04 §3「带问题清单回对话」的载体
        # （加键不加列的扩展，交付说明已记录）。
        "preflight": {
            "verify_ok": result["preflight"]["verify_ok"],
            "issues": result["preflight"]["issues"],
        },
        "awaiting_edit": bool(result.get("awaiting_edit", False)),
        "status": str(result.get("status") or ""),
    }


def _code_apply(
    root: Path | None, params: CodeApplyParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """code.apply（L3，kind=code）：提案落盘，verify 不过整体回滚（REQ-EDIT-003）。

    幂等 scope=apply_code:{name}:{proposal_id}；同键重放返回同一结论，不重复落盘。
    """
    del executors
    workspace_root_dir = _require_root(root, TOOL_CODE_APPLY)
    if not params.yes:
        raise FtwError(
            "code.apply 属 L3：落盘生成物，需要显式确认",
            code=EXIT_APPROVAL,
            hint="加 yes=true（或先批 kind=code 审批卡）再重试",
        )
    scope = f"apply_code:{params.project}:{params.proposal_id}"
    fingerprint = _tool_fingerprint(params)
    claimed, bound = jobs.idempotency_lookup(
        workspace_root_dir, scope, params.idempotency_key, fingerprint=fingerprint
    )
    if claimed:
        # 同键重放：以提案元数据重建清单，不再触碰磁盘（09 §4 幂等约定）
        payload = code_proposals_module.load_proposal(
            workspace_root_dir, params.project, params.proposal_id
        )
        raw_files = payload.get("files")
        files = [dict(row) for row in raw_files] if isinstance(raw_files, list) else []
        return {
            "applied": files,
            "verify": {"ok": bool(bound)},
            "rolled_back": False,
        }
    if not jobs.idempotency_claim(
        workspace_root_dir, scope, params.idempotency_key, fingerprint=fingerprint
    ):
        raise FtwError("同一幂等键的落盘正在处理", hint="稍后重试，或换一个 Idempotency-Key")
    try:
        result = code_proposals_module.apply_proposal(
            workspace_root_dir, params.project, params.proposal_id, actor="planner"
        )
    except BaseException:
        jobs.idempotency_release(workspace_root_dir, scope, params.idempotency_key)
        raise
    jobs.idempotency_bind(
        workspace_root_dir,
        scope,
        params.idempotency_key,
        ",".join(str(row.get("path")) for row in result["applied"]),
    )
    return result


def _preflight_dicts(project_dir: Path, params: TrainDeployParams) -> list[dict[str, Any]]:
    """预检结果转 dict（09 §3 deploy payload 的 preflight 形状）。

    远端目标不在本机预检（runner.prepare_run 对 remote 同样跳过）：预检在目标机执行。
    """
    if params.target != "local":
        return [
            {
                "code": "REMOTE",
                "ok": True,
                "message": f"远端目标 {params.target}：预检在目标机执行",
                "hint": "",
            }
        ]
    return [
        {"code": check.code, "ok": check.ok, "message": check.message, "hint": check.hint}
        for check in runner.preflight(project_dir)
    ]


def _start_train(
    workspace_root: Path,
    project_dir: Path,
    params: TrainDeployParams,
    executors: Mapping[str, Any],
) -> Any:
    """起训练：本机 start_detached，远端 dispatch_train(detach=True)；返回 Job 形状对象。"""
    if params.target == "local":
        start = _require_executor(executors, EXEC_START_DETACHED, TOOL_TRAIN_DEPLOY)
        kind, command, argv = runner.describe_train(project_dir)
        return start(workspace_root, params.project, kind, command, argv=argv)
    dispatch = _require_executor(executors, EXEC_DISPATCH_TRAIN, TOOL_TRAIN_DEPLOY)
    return dispatch(workspace_root, project_dir, params.project, params.target, detach=True)


def _train_deploy(
    root: Path | None, params: TrainDeployParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """起训（09 §4 train.deploy 行；staging→running 的执行体，R11：容器与否以 Spec
    runtime.mode 为准，API 的 container 标记 M1 不覆盖 Spec）。

    幂等：scope=deploy:{name}:{target}，同键回放同一 job_id（REQ-OPS-005）；
    预检不过抛 10；起跑失败释放幂等键允许修好重试。
    """
    workspace_root = _require_root(root, TOOL_TRAIN_DEPLOY)
    project_dir = workspace_root / "projects" / params.project
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(
            f"工程不存在或没有 project.yaml：{params.project}",
            hint="先完成工程生成（staging 链第①步）",
        )
    checks = _preflight_dicts(project_dir, params)
    if params.preflight_only:
        return {
            "job_id": None,
            "command": "",
            "argv": [],
            "preflight": checks,
            "target": params.target,
            "replayed": False,
        }
    failed = [check for check in checks if check["ok"] is False]
    if failed:
        first = failed[0]
        raise FtwError(
            f"预检未过：{first['code']}：{first['message']}",
            code=runner.PREFLIGHT_EXIT,
            hint=str(first.get("hint") or "按 checks 逐项修复"),
        )
    scope = f"deploy:{params.project}:{params.target}"
    fingerprint = _tool_fingerprint(params)
    claimed, bound = jobs.idempotency_lookup(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    )
    if claimed and bound:
        job = jobs.get_job(workspace_root, bound)
        return {
            "job_id": job.id,
            "command": job.command,
            "argv": list(job.argv or []),
            "preflight": checks,
            "target": params.target,
            "replayed": True,
        }
    if not jobs.idempotency_claim(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    ):
        raise FtwError("同一幂等键的部署正在处理", hint="稍后重试，或换一个 Idempotency-Key")
    try:
        started = _start_train(workspace_root, project_dir, params, executors)
    except BaseException:
        jobs.idempotency_release(workspace_root, scope, params.idempotency_key)
        raise
    job_id = str(getattr(started, "id", ""))
    jobs.idempotency_bind(workspace_root, scope, params.idempotency_key, job_id)
    return {
        "job_id": job_id,
        "command": str(getattr(started, "command", "") or ""),
        "argv": [str(item) for item in (getattr(started, "argv", None) or [])],
        "preflight": checks,
        "target": params.target,
        "replayed": False,
    }


def _remote_alias(project_dir: Path, job: jobs.Job) -> str:
    """远端任务的目标别名：派发时写进运行目录的 remote.json（deploy/dispatch 口径）。"""
    if not job.run_dir:
        raise FtwError(f"远端任务 {job.id} 没有运行目录", hint="用 ftflow status 查看")
    path = project_dir / job.run_dir / "remote.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FtwError(
            f"读不到远端目标别名：{path}", hint="remote.json 在派发时写入，缺失时重新派发"
        ) from exc
    alias = payload.get("alias") if isinstance(payload, dict) else None
    if not alias:
        raise FtwError(f"{path.name} 里没有目标别名", hint="重新派发会补写 remote.json")
    return str(alias)


def _dispatch_stop(
    workspace_root: Path, job: jobs.Job, params: TrainStopParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """停任务：远端任务走 dispatch_stop（按 remote.json 的别名），本机走 stop_job。"""
    if job.kind == runner.KIND_TRAIN_REMOTE:
        dispatch = _require_executor(executors, EXEC_DISPATCH_STOP, TOOL_TRAIN_STOP)
        alias = _remote_alias(workspace_root / "projects" / job.project, job)
        result = dict(dispatch(workspace_root, alias, job.id))
        result.setdefault("signalled", True)
        result.setdefault("forced", False)
        return result
    stop = _require_executor(executors, EXEC_STOP_JOB, TOOL_TRAIN_STOP)
    return dict(stop(workspace_root, params.job_id, params.grace_s))


def _train_stop(
    root: Path | None, params: TrainStopParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """人工停止（R1 唯一杀进程出口）：幂等键 scope=stop:{job_id}，重放不二次发信号。"""
    workspace_root = _require_root(root, TOOL_TRAIN_STOP)
    job = jobs.get_job(workspace_root, params.job_id)
    approval = executors.get(EXEC_APPROVAL)
    if approval is not None:
        _status, _kind, payload = _approval_view(approval)
        _check_str_binding(TOOL_TRAIN_STOP, payload, "project", job.project, required=True)
    scope = f"stop:{params.job_id}"
    fingerprint = _tool_fingerprint(params)
    claimed, _ = jobs.idempotency_lookup(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    )
    if claimed:
        # 同键重放：任务状态以库为准，绝不再发信号（09 §4 stop 行）
        current = jobs.get_job(workspace_root, params.job_id)
        return {
            "job_id": current.id,
            "status": current.status,
            "signalled": False,
            "forced": False,
        }
    if not jobs.idempotency_claim(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    ):
        raise FtwError("同一幂等键的停止正在处理", hint="稍后重试，或换一个 Idempotency-Key")
    try:
        result = _dispatch_stop(workspace_root, job, params, executors)
    except BaseException:
        jobs.idempotency_release(workspace_root, scope, params.idempotency_key)
        raise
    jobs.idempotency_bind(workspace_root, scope, params.idempotency_key, job.id)
    return {
        "job_id": job.id,
        "status": jobs.get_job(workspace_root, job.id).status,
        "signalled": bool(result.get("signalled", True)),
        "forced": bool(result.get("forced", False)),
    }


# --- 11b 数据阶段（02-data §2~§5 / 09 §4 后续里程碑各行） ----------------------
# plan 产物逻辑在 agent/planner.py、搜索在 agent/search.py；此处惰性 import
# planner（planner 顶层引 tools，反向引用只能放函数内，防循环）。


def _require_project_dir(root: Path | None, name: str, tool_name: str) -> Path:
    workspace_root = _require_root(root, tool_name)
    project_dir = workspace_root / "projects" / name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(
            f"工程不存在或没有 project.yaml：{name}",
            code=EXIT_CONFIG,
            hint="先完成工程生成（ftflow new 或会话 staging 链）",
        )
    return project_dir


def _plan_create(
    root: Path | None, params: PlanCreateParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """plan.create（L2）：五阶段骨架 + 简报 goal 填槽 → plans/plan-vNNN.yaml。"""
    planner = _planner_module()

    del executors
    workspace_root = _require_root(root, TOOL_PLAN_CREATE)
    return planner.create_plan(
        workspace_root,
        project=params.project,
        brief=params.brief.model_dump(),
        constraints=params.constraints.model_dump(exclude_none=True),
        conversation_id=params.conversation_id,
    )


def _plan_revise(
    root: Path | None, params: PlanReviseParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """plan.revise（L2）：新版 draft + 相对旧版 unified diff；draft 旧版标 superseded。"""
    planner = _planner_module()

    del executors
    workspace_root = _require_root(root, TOOL_PLAN_REVISE)
    result = planner.revise_plan(
        workspace_root,
        project=params.project,
        plan_id=params.plan_id,
        instruction=params.instruction,
        scope=params.scope,
    )
    return {"new_plan_id": result["new_plan_id"], "diff": result["diff"]}


def _plan_confirm(
    root: Path | None, params: PlanConfirmParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """plan.confirm（L2 + 审计）：新版 confirmed 生效为 active，旧 confirmed 让位。"""
    planner = _planner_module()

    del executors
    workspace_root = _require_root(root, TOOL_PLAN_CONFIRM)
    result = planner.confirm_plan(
        workspace_root,
        project=params.project,
        plan_id=params.plan_id,
        idempotency_key=params.idempotency_key,
    )
    return {"plan_id": result["plan_id"], "active": result["active"]}


def _data_search(
    root: Path | None, params: DataSearchParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """data.search（L1）：只读元数据，候选清单落 agent/search/，datasets/ 不动。"""
    del executors
    workspace_root = _require_root(root, TOOL_DATA_SEARCH)
    payload = search_module.search(
        workspace_root,
        query=params.query,
        source=params.source,
        limit=params.limit,
        license_allow=params.license_allow,
    )
    candidates: list[dict[str, Any]] = []
    for card in payload["candidates"]:
        view = {"id": str(card["id"]), "name": str(card["name"])}
        if card.get("rows") is not None:
            view["rows"] = card["rows"]
        if card.get("license") is not None:
            view["license"] = card["license"]
        if card.get("est_bytes") is not None:
            view["est_bytes"] = card["est_bytes"]
        candidates.append(view)
    return {"search_id": str(payload["search_id"]), "candidates": candidates}


def _resolve_select_project(root: Path | None, project: str | None) -> Path:
    """select 的工程定位：project 缺省且 workspace 恰有一个工程时用之，否则报错。"""
    workspace_root = _require_root(root, TOOL_DATA_SELECT)
    if project is not None:
        return workspace_root / "projects" / project
    rows = [row for row in workspace.list_projects(workspace_root) if row["status"] == "ok"]
    if len(rows) != 1:
        raise FtwError(
            f"data.select 需要指定 project（workspace 里有 {len(rows)} 个工程）",
            code=EXIT_CONFIG,
            hint="传 project=工程名，或保证 workspace 只有一个工程",
        )
    return workspace_root / "projects" / rows[0]["name"]


def _data_select(
    root: Path | None, params: DataSelectParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """data.select（L2）：按勾选生成 datasets/source/collect.yaml，license 从卡片带入。"""
    del executors
    workspace_root = _require_root(root, TOOL_DATA_SELECT)
    project_dir = _resolve_select_project(root, params.project)
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(
            f"工程不存在或没有 project.yaml：{project_dir.name}",
            code=EXIT_CONFIG,
            hint="先完成工程生成，再勾选候选",
        )
    return search_module.select_candidates(
        workspace_root, project_dir, params.search_id, params.candidate_ids
    )


def _data_collect(
    root: Path | None, params: DataCollectParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """data.collect（L2；阈值/付费/未知体积→码 6）：scope=collect:{name}。

    阈值审批失败发生在任何数据落地之前，此时不占幂等键（或在异常时释放），批准后同键可重跑。
    若经 run_tool 传入 approval 上下文，须为 status=approved 且 kind=collect。
    """
    workspace_root = _require_root(root, TOOL_DATA_COLLECT)
    project_dir = _require_project_dir(root, params.project, TOOL_DATA_COLLECT)
    if "\x00" in params.manifest_ref:
        raise FtwError(f"非法的 manifest_ref 路径：{params.manifest_ref}", code=EXIT_CONFIG)
    manifest = Path(params.manifest_ref).expanduser()
    if manifest.is_absolute():
        manifest_path = paths.assert_no_symlink_chain(manifest, workspace_root)
    else:
        manifest_path = paths.assert_no_symlink_chain(project_dir / manifest, workspace_root)
        manifest_path = paths.assert_no_symlink_chain(manifest_path, project_dir)
    scope = f"collect:{params.project}"
    fingerprint = _tool_fingerprint(params)
    claimed, bound = jobs.idempotency_lookup(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    )
    if claimed and bound is not None:
        # 同键重放：收集已完成过，来源清单以落盘报告为准，不重复拉取
        report = read_json_file(project_dir / collect_module.REPORT_PATH) or {}
        collected = (
            bound.split(",")
            if bound
            else [
                str(entry.get("id"))
                for entry in report.get("sources") or []
                if isinstance(entry, dict) and entry.get("id")
            ]
        )
        return {
            "job_id": None,
            "collected": collected,
            "requires_approval": False,
            "exit_code": 0,
        }
    specs = collect_module.load_manifest(manifest_path)
    limit = (
        min(int(params.max_bytes), collect_module.SIZE_LIMIT_BYTES)
        if params.max_bytes is not None
        else collect_module.SIZE_LIMIT_BYTES
    )
    plan = collect_module.plan_collect(specs, project_dir, limit=limit)
    approval = executors.get(EXEC_APPROVAL)
    approved_via_card = False
    if plan.approvals:
        if approval is not None:
            status, kind, approval_payload = _approval_view(approval)
            if status != "approved" or kind != "collect":
                raise FtwError(
                    "data.collect 需要已批准且 kind=collect 的审批记录，"
                    f"得到 status={status}, kind={kind}",
                    code=EXIT_APPROVAL,
                    hint="请先批准 kind=collect 的审批卡片后重试",
                )
            _check_str_binding(
                TOOL_DATA_COLLECT, approval_payload, "project", params.project, required=True
            )
            _check_str_binding(
                TOOL_DATA_COLLECT,
                approval_payload,
                "manifest_ref",
                params.manifest_ref,
                required=True,
            )
            approved_via_card = True
        elif not params.yes:
            reasons = "；".join(f"{source_id}：{reason}" for source_id, reason in plan.approvals)
            raise FtwError(
                f"以下来源需要审批：{reasons}",
                code=EXIT_APPROVAL,
                hint="确认成本后带 yes=true 或附已批准的 kind=collect 审批卡片重试",
            )
    if claimed or not jobs.idempotency_claim(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    ):
        raise FtwError("同一幂等键的收集正在处理", hint="稍后重试，或换一个 Idempotency-Key")
    try:
        payload = collect_module.collect_sources(
            project_dir,
            manifest_path,
            approve=params.yes or approved_via_card,
            max_bytes=params.max_bytes,
        )
    except BaseException:
        jobs.idempotency_release(workspace_root, scope, params.idempotency_key)
        raise
    collected_ids = ",".join(str(entry["id"]) for entry in payload["sources"])
    jobs.idempotency_bind(workspace_root, scope, params.idempotency_key, collected_ids)
    return {
        "job_id": None,
        "collected": [str(entry["id"]) for entry in payload["sources"]],
        "requires_approval": False,
        "exit_code": 0,
    }


def _data_profile(
    root: Path | None, params: DataProfileParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """data.profile（L1）：包 profile.generate_profile，幂等覆盖（重跑跟源数据走）。"""
    del executors
    _require_root(root, TOOL_DATA_PROFILE)
    project_dir = _require_project_dir(root, params.project, TOOL_DATA_PROFILE)
    if params.max_depth != 3 or params.sample_rows != 1000:
        # 09 §4 占位参数：本版画像不支持自定义（profile.MAX_DEPTH=3），显式拒绝不静默忽略
        raise FtwError(
            "画像参数化未实现：max_depth/sample_rows 本版只认默认值（3/1000）",
            code=EXIT_CONFIG,
            hint="省略这两个参数；参数化另立 ADR 再放开",
        )
    result = profile.generate_profile(project_dir)
    if params.source_path is not None:
        declared = (project_dir / str(result.get("source") or "")).resolve()
        given = Path(params.source_path).expanduser().resolve()
        if declared != given:
            raise FtwError(
                f"source_path 与 Spec 的数据源不一致：{params.source_path}",
                code=EXIT_CONFIG,
                hint="画像跟源数据走：先改 project.yaml 的 data.sources 再重跑",
            )
    return {
        "path": profile.PROFILE_PATH,
        "rows": int(result.get("rows") or 0),
        "fields": [str(field.get("name")) for field in result.get("fields") or []],
    }


def _data_split_propose(
    root: Path | None, params: DataSplitProposeParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """data.split.propose（L2）：只写 proposals/split-v1.yaml + diff，不碰 datasets/。"""
    del executors
    workspace_root = _require_root(root, TOOL_DATA_SPLIT_PROPOSE)
    project_dir = _require_project_dir(root, params.project, TOOL_DATA_SPLIT_PROPOSE)
    ratios = params.ratios.model_dump()
    if abs(sum(ratios.values()) - 1.0) > proposals_module.RATIO_EPS:
        raise ToolParamError(
            "data.split.propose 参数不合法：ratios 和≠1",
            errors=[{"loc": "/ratios", "message": "train+valid+test 必须等于 1"}],
            hint="09 §4：ratios 和≠1 按 422 validation 处理",
        )
    payload = proposals_module.split_proposal(
        project_dir,
        strategy=params.strategy,
        ratios=ratios,
        key_field=params.key_field,
    )
    proposal_path = proposals_module.proposal_dir(project_dir) / proposals_module.SPLIT_PROPOSAL
    return {
        "proposal_id": str(payload["proposal_id"]),
        "path": proposal_path.relative_to(workspace_root).as_posix(),
        "preview_counts": proposals_module.split_preview_counts(project_dir, ratios),
    }


def _data_apply(
    root: Path | None, params: DataApplyParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """data.apply（L3，kind=split）：快照 → 改 Spec → 构建 → 自动泄漏审计（R2 fail-closed）。

    未确认 → 码 6；构建成功但审计不过（重叠≠0 / 缺分片）→ 码 11，快照可回退。
    scope=apply:{name}:{proposal_id}；审计通过后绑定数据版本，同键重放返回同一版本。
    """
    workspace_root = _require_root(root, TOOL_DATA_APPLY)
    project_dir = _require_project_dir(root, params.project, TOOL_DATA_APPLY)
    scope = f"apply:{params.project}:{params.proposal_id}"
    fingerprint = _tool_fingerprint(params)
    claimed, bound = jobs.idempotency_lookup(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    )
    if claimed and bound:
        leakage = read_json_file(project_dir / apply_module.LEAKAGE_REPORT) or {}
        return {
            "audit_ref": f"agent/audit/{params.project}.jsonl",
            "snapshot_ref": "",
            "version": bound,
            "job_id": "",
            "leakage": {
                "ok": bool(leakage.get("ok")),
                "overlaps": len(leakage.get("overlaps") or []),
            },
        }
    if not params.yes:
        raise FtwError(
            "data.apply 属 L3：改 Spec 并重建数据版本，需要显式确认",
            code=EXIT_APPROVAL,
            hint="加 yes=true（或先批 kind=split 审批卡）再重试",
        )
    if not jobs.idempotency_claim(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    ):
        raise FtwError("同一幂等键的执行正在处理", hint="稍后重试，或换一个 Idempotency-Key")
    try:
        plan = apply_module.plan_apply(project_dir, params.proposal_id)
        result = apply_module.execute_apply(
            workspace_root,
            project_dir,
            plan,
            apply_module.ApplyOptions(yes=True, stream_in=None, stream_out=io.StringIO()),
        )
    except BaseException:
        jobs.idempotency_release(workspace_root, scope, params.idempotency_key)
        raise
    version = workspace.data_version(project_dir)
    jobs.idempotency_bind(workspace_root, scope, params.idempotency_key, version)
    leakage_block = result.get("leakage") or {}
    exit_code = int(result.get("exit_code") or 0)
    if exit_code != 0:
        if leakage_block:
            samples = "；".join(
                str(item.get("prompt", ""))[:60] for item in leakage_block.get("samples") or []
            )
            message = (
                f"泄漏审计未过：{leakage_block.get('overlaps')} 处重叠；样例：{samples}"
                if leakage_block.get("overlaps")
                else f"泄漏审计未过：{'；'.join(leakage_block.get('reasons') or [])}"
            )
        else:
            message = f"数据构建失败（退出码 {exit_code}）：看 run 日志"
        raise FtwError(
            message,
            code=exit_code,
            hint=f"修数据后重试；快照可回退：{result.get('audit', {}).get('snapshot') or ''}",
        )
    job = result.get("job") or {}
    return {
        "audit_ref": f"agent/audit/{params.project}.jsonl",
        "snapshot_ref": str(result.get("audit", {}).get("snapshot") or ""),
        "version": version,
        "job_id": str(job.get("id") or ""),
        "leakage": {
            "ok": bool(leakage_block.get("ok")),
            "overlaps": int(leakage_block.get("overlaps") or 0),
        },
    }


def _audit_run(
    root: Path | None, params: AuditRunParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """audit.run（L1）：只读比对 + 写 reports/leakage.json；缺分片且 require → 码 11。"""
    del executors
    _require_root(root, TOOL_AUDIT_RUN)
    project_dir = _require_project_dir(root, params.project, TOOL_AUDIT_RUN)
    if params.threshold != audit.THRESHOLD:
        # 审计阈值未参数化（core/audit.THRESHOLD=0.8）：传别的值显式拒绝，不静默用默认
        raise FtwError(
            f"审计阈值未参数化：core/audit 固定 {audit.THRESHOLD}",
            code=EXIT_CONFIG,
            hint=f"省略 threshold 或传 {audit.THRESHOLD}；参数化另立 ADR",
        )
    result = audit.audit_overlaps(project_dir, require_splits=params.require_splits)
    report_path = project_dir / "reports" / "leakage.json"
    paths.assert_no_symlink_chain(report_path.parent, project_dir)
    paths.assert_no_symlink_chain(report_path, project_dir)
    fs.atomic_write_text(report_path, json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("ok"):
        overlaps = result.get("overlaps") or []
        samples = "；".join(str(item.get("prompt", ""))[:60] for item in overlaps[:3])
        raise FtwError(
            str(result.get("message") or "泄漏审计未过"),
            code=int(result.get("exit_code") or EXIT_LEAK),
            hint=f"修数据后重跑（样例：{samples}）" if samples else "按 reasons 补齐后重跑",
        )
    return {
        "ok": True,
        "checked": {name: int(count) for name, count in (result.get("checked") or {}).items()},
        "overlaps": [],
        "report_ref": "reports/leakage.json",
    }
