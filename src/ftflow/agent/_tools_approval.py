"""L3 审批绑定门禁、执行器校验、载荷指纹与工程目录守卫（从 _tools_data_code.py 拆分）。

位于严格无环 DAG：
tools.py -> _tools_data_code.py -> _tools_approval.py -> _tools_read / _tools_schemas。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ftflow.agent._tools_read import _require_root
from ftflow.agent._tools_schemas import (
    TOOL_CODE_APPLY,
    TOOL_CODE_GENERATE,
    TOOL_DATA_APPLY,
    TOOL_EVAL_RUN,
    TOOL_MODEL_EXPORT,
    TOOL_TRAIN_DEPLOY,
    TOOL_TRAIN_STOP,
    ApprovalLike,
    ToolParamError,
    ToolSpec,
)
from ftflow.core import chat, jobs
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, FtwError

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
