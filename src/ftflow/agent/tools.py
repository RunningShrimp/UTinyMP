"""工具注册表：M1 的 L1 只读子集与 L3 档位（T-M1-10，REQ-M1-005）+ 11b/11c 扩展。

依据：docs/design/agent-workflow/09-contracts.md §4（22 工具签名表；本文件实现
M1 子集、11b 数据阶段各行与 11c 的 code.propose/code.apply）、§2（tool_call/
tool_result content 形状）、§7（错误码）；档位与权限矩阵见
docs/design/agent-workflow/00-overview.md §4.2/§4.6。

边界（AGENTS §3.5、§2.6 R3）：
- 参数一律 Pydantic ``extra="forbid"``，非法参数在注册表边界抛字段级错误
  （ToolParamError，errors 属性带 [{loc, message}]，API/CLI 层转 422 validation）；
- tier=L3 的工具必须持 approved 审批记录才放行（R4），否则抛
  FtwError(code=EXIT_APPROVAL)，即 09 §7 码 6 语义；
- 本模块只 import ftflow.core.*；supervisor 与 api 包的执行器经 executors 由组合根
  注入（T-M1-12 落地注入点），分层 grep 门禁（agent 层禁引两包）保持为空；
- 无 shell 拼串：注册表与 handler 只做结构化调用，不拼接 shell 命令（R3）。

executors 约定：Mapping，固定键 ``"root"`` = workspace 根目录（L1 读函数需要）；
L3 执行体按 EXEC_* 键注入（start_detached/stop_job/dispatch_train/dispatch_stop，
形状即 supervisor.service / deploy.dispatch 同名函数），planner 侧的 Executors
dataclass（agent/planner.py）负责构造与组合根对接；缺执行器时 handler 抛
EXIT_CONFIG（批次 4/5 装配前的默认桩行为）。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    ValidationError,
    field_validator,
)

from ftflow.agent import apply as apply_module
from ftflow.agent import code_proposals as code_proposals_module
from ftflow.agent import collect as collect_module
from ftflow.agent import proposals as proposals_module
from ftflow.agent import search as search_module
from ftflow.core import (
    audit,
    chat,
    edits,
    generator,
    hardware,
    jobs,
    lifecycle,
    locks,
    logs,
    model_export,
    paths,
    profile,
    runner,
    runtime_plan,
    selector,
    settings,
    spec,
    workspace,
)
from ftflow.core.chat import Finding, FindingEvidence
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_LEAK,
    EXIT_PARSE,
    EXIT_RUNTIME,
    FtwError,
)
from ftflow.core.runner import MetricSource, job_metrics

# --- 工具名（注册表键的唯一定义处，planner 按此处常量调用） -------------------
TOOL_TASK_ANALYZE = "task.analyze"
TOOL_SPEC_VALIDATE = "spec.validate"
TOOL_JOB_STATUS = "job.status"
TOOL_JOB_LOGS = "job.logs"
TOOL_TRAIN_DIAGNOSE = "train.diagnose"
TOOL_CODE_GENERATE = "code.generate"
TOOL_CODE_PROPOSE = "code.propose"
TOOL_CODE_APPLY = "code.apply"
TOOL_TRAIN_DEPLOY = "train.deploy"
TOOL_TRAIN_STOP = "train.stop"
# 11b 数据阶段（02-data §6 / 09 §4）：plan.*/data.*/audit.run
TOOL_PLAN_CREATE = "plan.create"
TOOL_PLAN_REVISE = "plan.revise"
TOOL_PLAN_CONFIRM = "plan.confirm"
TOOL_DATA_SEARCH = "data.search"
TOOL_DATA_SELECT = "data.select"
TOOL_DATA_COLLECT = "data.collect"
TOOL_DATA_PROFILE = "data.profile"
TOOL_DATA_SPLIT_PROPOSE = "data.split.propose"
TOOL_DATA_APPLY = "data.apply"
TOOL_AUDIT_RUN = "audit.run"
# M2-C 对话助手与卡片扩展（ADR-0031 D4）
TOOL_SELECTOR_RECOMMEND = "selector.recommend"
TOOL_TARGET_LIST = "target.list"
TOOL_EVAL_RUN = "eval.run"
TOOL_MODEL_EXPORT = "model.export"
TOOL_PLAYGROUND_STATUS = "playground.status"
# M3-B 动态运行规划（ADR-0033 D5）
TOOL_RUNTIME_PLAN = "runtime.plan"

# --- 注入执行器的映射键（Executors dataclass 的 as_mapping 产物，T-M1-12） ------
# agent 层不 import supervisor/deploy（分层 grep 门禁）：执行体由 api/cli
# 组合根构造并注入，planner/tools 只见键名与被注入的值。
EXEC_START_DETACHED = "start_detached"      # supervisor.service.start_detached
EXEC_STOP_JOB = "stop_job"                  # supervisor.service.stop_job
EXEC_DISPATCH_TRAIN = "dispatch_train"      # deploy.dispatch.dispatch_train
EXEC_DISPATCH_STOP = "dispatch_stop"        # deploy.dispatch.stop_remote
EXEC_LIST_TARGETS = "list_targets"          # deploy.remote.list_remotes（剥离 key）
EXEC_PREFLIGHT_REMOTE = "preflight_remote"  # deploy.orchestrate.preflight_deploy
EXEC_RUNTIME_PLAN = "runtime_plan"          # api/cli 注入的 runtime.plan 只读适配器
EXEC_APPROVAL = "_approval"                 # run_tool 透传给条件审批工具（如 data.collect）的上下文
EXECUTOR_KEYS: tuple[str, ...] = (
    EXEC_START_DETACHED,
    EXEC_STOP_JOB,
    EXEC_DISPATCH_TRAIN,
    EXEC_DISPATCH_STOP,
    EXEC_LIST_TARGETS,
    EXEC_PREFLIGHT_REMOTE,
    EXEC_RUNTIME_PLAN,
)

# 09 §4 参数约束：CID=会话 id、NAME=工程名（复用 workspace 同一常量）、KEY=幂等键。
CID_PATTERN = r"^conv-\d{8}-\d{6}-[0-9a-f]{4}$"
PROJECT_NAME = workspace.PROJECT_NAME_PATTERN.pattern
KEY = Annotated[str, StringConstraints(min_length=1, max_length=64)]
USER_INPUT_MAX = 8000  # 与 09 §2 text 上限同源
JOB_ID = Annotated[str, StringConstraints(min_length=1, max_length=64)]

# 诊断只读约定：supervisor/recovery.RECOVERY_FILE 的落盘文件名（不 import supervisor，
# 只按落盘路径读）；§3.5 #5 自动重试 ≤2 次，用尽即需要审批介入。
RECOVERY_FILE_NAME = "recovery.json"
RECOVERY_ATTEMPTS_LIMIT = 2
EVIDENCE_EXCERPT_CHARS = 200
JOBS_EVIDENCE_LIMIT = 5


class ToolParamError(FtwError):
    """工具参数非法：字段级错误列表随异常携带（message 里已渲染，API 层转 422）。

    code=EXIT_PARSE（09 §7 码 3，validation 族）；09 未给「参数校验失败」定专用码，
    取 validation 族最接近值，后续若 09 增补再随迁。
    """

    def __init__(
        self, message: str, *, errors: list[dict[str, str]], hint: str | None = None
    ) -> None:
        super().__init__(message, code=EXIT_PARSE, hint=hint)
        self.errors = errors


# --- 参数模型（09 §4 各行；一律 extra=forbid，缺/多/类型错都在这里拦） --------
class TaskAnalyzeParams(BaseModel):
    """09 §4 task.analyze 行。model_config 禁多余字段。"""

    model_config = {"extra": "forbid"}

    conversation_id: Annotated[str, StringConstraints(pattern=CID_PATTERN)]
    user_input: Annotated[str, StringConstraints(min_length=1, max_length=USER_INPUT_MAX)]
    project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None
    max_questions: int = Field(default=3, ge=1, le=3)
    include_jobs: bool = True


class SpecValidateParams(BaseModel):
    """09 §4 spec.validate 行：三参同缺在 handler 里按 422 语义拒绝。"""

    model_config = {"extra": "forbid"}

    project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None
    spec_mapping: dict[str, Any] | None = None
    patch: dict[str, Any] | None = None


class JobStatusParams(BaseModel):
    model_config = {"extra": "forbid"}

    job_id: JOB_ID
    project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None
    with_metrics: bool = True


class JobLogsParams(BaseModel):
    model_config = {"extra": "forbid"}

    job_id: JOB_ID
    tail_lines: int = Field(default=50, ge=1, le=5000)
    follow: bool = False
    since_bytes: int | None = Field(default=None, ge=0)


class TrainDiagnoseParams(BaseModel):
    model_config = {"extra": "forbid"}

    job_id: JOB_ID
    error: str | None = None
    attempt: int = Field(default=0, ge=0, le=2)
    auto_heal: bool = True


class CodeGenerateParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    spec: dict[str, Any]
    idempotency_key: KEY
    force: bool = False


class CodeProposeParams(BaseModel):
    """09 §4 code.propose 行（11c 转正）：diff + 预检，只读不落盘。

    外部 diff 内容（开放问题 #13）经 code_proposals.propose_code_change 的
    new_contents 参数提交，工具签名按 09 §4 保持四参不变。
    """

    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    instruction: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    files: list[Annotated[str, StringConstraints(min_length=1)]] | None = None
    base_rev: str | None = None


class CodeApplyParams(BaseModel):
    """09 §4 code.apply 行（11c 转正）：L3（kind=code 卡 + yes 双保险）。"""

    model_config = {"extra": "forbid"}

    proposal_id: Annotated[str, StringConstraints(pattern=r"^code-v1-[0-9a-f]{16}$")]
    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    yes: bool = False
    idempotency_key: KEY


class TrainDeployParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    target: str = "local"
    container: bool = True
    idempotency_key: KEY
    preflight_only: bool = False


class TrainStopParams(BaseModel):
    model_config = {"extra": "forbid"}

    job_id: JOB_ID
    grace_s: int = Field(default=5, ge=0, le=30)
    idempotency_key: KEY


# --- 11b 数据阶段参数模型（09 §4 对应行；一律 extra=forbid） --------------------


class BriefAcceptanceItem(BaseModel):
    """task.brief.acceptance 的一项（ADR-0015 形状）。"""

    model_config = {"extra": "forbid"}

    criterion: str = ""
    how_to_verify: str = ""


class BriefPayload(BaseModel):
    """plan.create 的 brief 参数：task.brief 形状（09 §4 `brief: Brief`）。"""

    model_config = {"extra": "forbid"}

    background: str | None = None
    goal: str | None = None
    non_goals: list[str] = Field(default_factory=list)
    acceptance: list[BriefAcceptanceItem] = Field(default_factory=list)


class PlanConstraints(BaseModel):
    """plan.create 的 constraints：显存/时限约束，只作记录不参与判定。"""

    model_config = {"extra": "forbid"}

    vram_mib: int | None = Field(default=None, ge=1)
    deadline_hours: float | None = Field(default=None, gt=0)


class PlanCreateParams(BaseModel):
    model_config = {"extra": "forbid"}

    conversation_id: Annotated[str, StringConstraints(pattern=CID_PATTERN)]
    project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None
    brief: BriefPayload
    constraints: PlanConstraints = Field(default_factory=PlanConstraints)


class PlanReviseParams(BaseModel):
    model_config = {"extra": "forbid"}

    plan_id: Annotated[str, StringConstraints(pattern=r"^plan-v\d{3}$")]
    instruction: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    scope: list[str] | None = None
    project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None


class PlanConfirmParams(BaseModel):
    model_config = {"extra": "forbid"}

    plan_id: Annotated[str, StringConstraints(pattern=r"^plan-v\d{3}$")]
    idempotency_key: KEY
    project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None


class DataSearchParams(BaseModel):
    model_config = {"extra": "forbid"}

    query: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    source: Literal["local", "workspace", "modelscope", "hf"] = "modelscope"
    limit: int = Field(default=20, ge=1, le=50)
    license_allow: list[str] | None = None


class DataSelectParams(BaseModel):
    model_config = {"extra": "forbid"}

    search_id: Annotated[str, StringConstraints(pattern=r"^candidates-\d{8}-\d{6}-[0-9a-f]{4}$")]
    candidate_ids: list[Annotated[str, StringConstraints(min_length=1)]] = Field(
        min_length=1, max_length=20
    )
    project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None


class DataCollectParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    manifest_ref: Annotated[str, StringConstraints(min_length=1)]
    idempotency_key: KEY
    yes: bool = False
    max_bytes: int | None = Field(default=None, ge=1)


class DataProfileParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    source_path: str | None = None
    max_depth: int = Field(default=3, ge=1, le=3)
    sample_rows: int = Field(default=1000, ge=1, le=10000)


class SplitRatios(BaseModel):
    """split 三段比例：和=1 的校验在 handler（字段级 ToolParamError → 422）。"""

    model_config = {"extra": "forbid"}

    train: float = Field(ge=0.0, le=1.0)
    valid: float = Field(ge=0.0, le=1.0)
    test: float = Field(ge=0.0, le=1.0)


class DataSplitProposeParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    strategy: Literal["random", "stratified", "temporal", "by_source"]
    ratios: SplitRatios
    key_field: str | None = None


class DataApplyParams(BaseModel):
    model_config = {"extra": "forbid"}

    proposal_id: Annotated[str, StringConstraints(min_length=1)]
    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    yes: bool = False
    idempotency_key: KEY


class AuditRunParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    require_splits: bool = True
    # 审计阈值未参数化（core/audit.THRESHOLD=0.8）：默认 0.8，传别的值 handler 显式拒绝
    threshold: float = Field(default=0.8, ge=0.0, le=1.0)


class SelectorRecommendParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    target: str = "local"
    apply: bool = False
    allow_model_override: bool = False


class TargetListParams(BaseModel):
    model_config = {"extra": "forbid"}

    include_local: bool = True


class EvalRunParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    adapter: str = ""
    max_new_tokens: StrictInt = Field(
        default=256,
        ge=runner.MIN_EVAL_NEW_TOKENS,
        le=runner.MAX_EVAL_NEW_TOKENS,
    )
    idempotency_key: KEY


class ModelExportParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]
    fmt: Literal["merged", "gguf", "ollama"] = "merged"
    quant: Literal["q4_k_m", "q8_0", "f16"] = "q4_k_m"
    adapter: str = ""
    dry_run: StrictBool = False
    idempotency_key: str = Field(default="", max_length=64)


class PlaygroundStatusParams(BaseModel):
    model_config = {"extra": "forbid"}

    project: Annotated[str, StringConstraints(pattern=PROJECT_NAME)]


_CANONICAL_TARGET_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$")
_ASCII_CTRL_LIMIT = 0x20
_ASCII_DEL = 0x7F


class RuntimePlanParams(BaseModel):
    model_config = {"extra": "forbid"}

    target: str = "local"
    project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None

    @field_validator("target")
    @classmethod
    def _validate_target(cls, value: str) -> str:
        if (
            not _CANONICAL_TARGET_ALIAS_RE.fullmatch(value)
            or ".." in value
            or any(ord(ch) < _ASCII_CTRL_LIMIT or ord(ch) == _ASCII_DEL for ch in value)
        ):
            raise ValueError("target 须为 'local' 或合法远端别名（1-32 位字母数字开头，禁 ..）")
        return value


ToolHandler = Callable[..., dict[str, Any]]  # 参数型 handler 各自收窄，注册表层放宽到 ...
ApprovalLike = Mapping[str, Any] | object | None


@dataclass(frozen=True)
class ToolSpec:
    """一个工具的注册项：名字、档位、参数 schema、handler 与审批 kind。

    handler=None 表示本里程碑 deferred（L3 占位）：档位校验先行，持 approved
    记录调用到此处会得到「未实现」错误（T-M1-12 接执行链后补 handler）。
    """

    name: str
    tier: Literal["L1", "L2", "L3"]
    params_model: type[BaseModel]
    handler: ToolHandler | None = None
    approval_kind: str | None = None  # L3 需要的审批 kind；None=不校验 kind


def _pointer(loc: tuple[int | str, ...]) -> str:
    """Pydantic loc → RFC 6901 JSON Pointer（镜像 spec._loc，口径一致防两处漂移）。"""
    out = ""
    for part in loc:
        token = str(part).replace("~", "~0").replace("/", "~1")
        out += f"/{token}"
    return out


def validate_tool_params(registry_spec: ToolSpec, params_dict: Any) -> BaseModel:
    """参数校验入口：缺字段/多余字段/类型错 → ToolParamError（字段级 errors）。"""
    if not isinstance(params_dict, Mapping):
        raise ToolParamError(
            f"工具 {registry_spec.name} 参数必须是对象，得到 {type(params_dict).__name__}",
            errors=[{"loc": "/", "message": "参数必须是 JSON 对象"}],
            hint="参数 schema 见 09 §4 对应行",
        )
    try:
        return registry_spec.params_model.model_validate(dict(params_dict))
    except ValidationError as exc:
        errors = [
            {"loc": _pointer(item["loc"]), "message": str(item["msg"])} for item in exc.errors()
        ]
        detail = "；".join(f"{item['loc']}: {item['message']}" for item in errors)
        raise ToolParamError(
            f"工具 {registry_spec.name} 参数不合法：{detail}",
            errors=errors,
            hint="参数 schema 见 09 §4 对应行；多余/缺失/类型错误都在这里拦截",
        ) from exc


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
        # 暂无内置 split 发卡器，且存量跨域测试未传 payload；键存在时严格校验。
        _check_str_binding(name, payload, "project", str(getattr(params, "project", "") or ""))
        _check_str_binding(
            name, payload, "proposal_id", str(getattr(params, "proposal_id", "") or "")
        )
    elif name == TOOL_CODE_GENERATE:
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


def run_tool(
    name: str,
    params_dict: dict[str, Any],
    *,
    approval: ApprovalLike = None,
    executors: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """注册表统一入口：参数校验 → 档位门禁 → handler。

    返回 Pydantic 形状的 dict（09 §4 返回列）；工具内失败抛 FtwError，
    API/CLI 层按 09 §7 映射。executors 固定键 "root" 传 workspace 根。
    """
    registry_spec = TOOL_REGISTRY.get(name)
    if registry_spec is None:
        raise FtwError(
            f"未注册的工具：{name}", hint="工具清单见 agent/tools.py 的 TOOL_REGISTRY（09 §4）"
        )
    params = validate_tool_params(registry_spec, params_dict)
    _require_approval(registry_spec, approval, params)
    if registry_spec.handler is None:
        raise FtwError(
            f"工具 {name} 本里程碑未实现（注册表占位，档位校验已通过）",
            code=EXIT_CONFIG,
            hint="执行链在 T-M1-12 落地：code.generate/train.deploy/train.stop",
        )
    executors_map: dict[str, Any] = dict(executors or {})
    if approval is not None:
        executors_map[EXEC_APPROVAL] = approval
    return registry_spec.handler(executors_map.get("root"), params, executors_map)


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
        _check_str_binding(TOOL_TRAIN_STOP, payload, "project", job.project)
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
# planner（planner 顶层引本模块，反向引用只能放函数内，防循环）。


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
        collected = bound.split(",") if bound else [
            str(entry.get("id"))
            for entry in report.get("sources") or []
            if isinstance(entry, dict) and entry.get("id")
        ]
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
            _check_str_binding(TOOL_DATA_COLLECT, approval_payload, "project", params.project)
            _check_str_binding(
                TOOL_DATA_COLLECT, approval_payload, "manifest_ref", params.manifest_ref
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
            apply_module.ApplyOptions(
                yes=True, stream_in=None, stream_out=io.StringIO()
            ),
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
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not result.get("ok"):
        overlaps = result.get("overlaps") or []
        samples = "；".join(str(item.get("prompt", ""))[:60] for item in overlaps[:3])
        raise FtwError(
            str(result.get("message") or "泄漏审计未过"),
            code=int(result.get("exit_code") or apply_module.EXIT_LEAK),
            hint=f"修数据后重跑（样例：{samples}）" if samples else "按 reasons 补齐后重跑",
        )
    return {
        "ok": True,
        "checked": {name: int(count) for name, count in (result.get("checked") or {}).items()},
        "overlaps": [],
        "report_ref": "reports/leakage.json",
    }


# --- M2-C 扩展工具（ADR-0031 D4）：选型 / 目标 / 评测 / 导出 / 试聊 ------------


def _atomic_write_text(path: Path, text: str) -> None:
    """同目录临时文件 + fsync + os.replace 原子落盘，失败时清理临时文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", text=True
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _change_entry(loc: str, old: Any, new: Any) -> dict[str, Any]:
    return {"loc": loc, "old": old, "new": new, "changed": old != new}


def _apply_step_updates(
    training_raw: dict[str, Any], project: spec.Project, choice: selector.Choice
) -> list[dict[str, Any]]:
    step = project.training.steps[0]
    hyper = choice.hyperparams
    steps_raw = training_raw.setdefault("steps", [{}])
    step_raw = dict(steps_raw[0]) if isinstance(steps_raw[0], Mapping) else {}
    changes = [
        _change_entry("/training/steps/0/precision", step.precision, choice.precision),
        _change_entry("/training/steps/0/method", step.method, choice.method),
    ]
    step_raw.update({"method": choice.method, "precision": choice.precision})
    if hyper.rank is not None:
        step_raw["lora"] = {
            "rank": hyper.rank,
            "alpha": hyper.alpha,
            "target_modules": "all_linear",
        }
        changes.extend(
            [
                _change_entry("/training/steps/0/lora/rank", step.lora.rank, hyper.rank),
                _change_entry("/training/steps/0/lora/alpha", step.lora.alpha, hyper.alpha),
                _change_entry(
                    "/training/steps/0/lora/target_modules",
                    step.lora.target_modules,
                    "all_linear",
                ),
            ]
        )
    elif "lora" in step_raw:
        old_lora = step_raw.pop("lora")
        changes.append(_change_entry("/training/steps/0/lora", old_lora, None))
    steps_raw[0] = step_raw
    return changes


def _apply_hyper_updates(
    training_raw: dict[str, Any], project: spec.Project, choice: selector.Choice
) -> list[dict[str, Any]]:
    hyper = choice.hyperparams
    efficiency = {
        "liger": hyper.efficiency.liger,
        "flash_attn": hyper.efficiency.flash_attn,
        "packing": hyper.efficiency.packing,
        "offload_optimizer": hyper.efficiency.offload_optimizer,
    }
    training_raw["efficiency"] = efficiency
    changes = [
        _change_entry(
            f"/training/efficiency/{key}", getattr(project.training.efficiency, key), val
        )
        for key, val in efficiency.items()
    ]
    rec_hyper = {
        "lr": hyper.lr,
        "epochs": hyper.epochs,
        "batch_size": hyper.bs,
        "grad_accum": hyper.grad_accum,
        "scheduler": hyper.scheduler,
        "warmup_ratio": hyper.warmup_ratio,
    }
    hyper_raw = dict(training_raw.get("hyperparameters") or {})
    hyper_raw.update(rec_hyper)
    training_raw["hyperparameters"] = hyper_raw
    changes.extend(
        _change_entry(
            f"/training/hyperparameters/{key}", project.training.hyperparameters.get(key), val
        )
        for key, val in rec_hyper.items()
    )
    opts_raw = dict(training_raw.get("backend_options") or {})
    changes.append(
        _change_entry(
            "/training/backend_options/cutoff_len", opts_raw.get("cutoff_len"), hyper.cutoff_len
        )
    )
    opts_raw["cutoff_len"] = hyper.cutoff_len
    training_raw["backend_options"] = opts_raw
    return changes


def _build_recommended_spec(
    project: spec.Project,
    raw: dict[str, Any],
    choice: selector.Choice,
    params: SelectorRecommendParams,
) -> tuple[selector.Choice, dict[str, Any], list[dict[str, Any]]]:
    keep_model = not params.allow_model_override and bool(project.model.id)
    effective = choice.model_copy(update={"model": project.model.id}) if keep_model else choice
    updated_raw = deepcopy(raw)
    changes = [_change_entry("/model/id", project.model.id, effective.model)]
    model_raw = dict(updated_raw.get("model") or {})
    model_raw["id"] = effective.model
    updated_raw["model"] = model_raw
    training_raw = updated_raw.setdefault("training", {})
    changes.extend(_apply_step_updates(training_raw, project, effective))
    changes.extend(_apply_hyper_updates(training_raw, project, effective))
    changes.append(_change_entry("/training/target", project.training.target, params.target))
    training_raw["target"] = params.target
    return effective, updated_raw, [item for item in changes if item["changed"]]


def _sync_recipes_after_apply(
    project_dir: Path,
    states: Mapping[str, edits.FileState],
    adopted: set[str],
) -> list[str]:
    """按更新后的 project.yaml 重渲染未手改/未采纳配方并更新基线；返回跳过项。"""
    updated_project, updated_errors = spec.load_project(project_dir / "project.yaml")
    if updated_errors:
        return []
    rendered = generator.render_files(updated_project)
    fresh_baselines: dict[str, str] = {}
    skipped: list[str] = []
    for relative in (paths.RECIPE_PATH, paths.TRAIN_RECIPE_PATH):
        if relative in adopted or states.get(relative) in edits.HAND_EDITED_STATES:
            skipped.append(relative)
            continue
        body = rendered.get(relative)
        if body is None:
            continue
        dest = project_dir / relative
        paths.assert_no_symlink_chain(dest, project_dir)
        _atomic_write_text(dest, body)
        fresh_baselines[relative] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if fresh_baselines:
        edits.baseline_update(project_dir, fresh_baselines)
    return skipped


def _append_skipped_recipe_warning(base: dict[str, Any], skipped: list[str]) -> None:
    if not skipped:
        return
    msg = f"以下配方存在手改或已保留，未自动覆盖：{', '.join(skipped)}"
    note = {"rule_id": "RECIPE_HAND_EDITED", "basis": "edits.classify_files", "message": msg}
    base["warnings"] = [*base["warnings"], note]
    base["warning"] = f"{base['warning']}；{msg}" if base["warning"] else msg


def _apply_selector_choice(
    workspace_root: Path,
    project_dir: Path,
    choice: selector.Choice,
    params: SelectorRecommendParams,
) -> dict[str, Any]:
    project_yaml = project_dir / "project.yaml"
    paths.assert_no_symlink_chain(project_yaml, workspace_root)
    with locks.acquire(workspace_root, (f"edit:{params.project}",)):
        paths.assert_no_symlink_chain(project_yaml, workspace_root)
        raw = _load_project_mapping(workspace_root, params.project)
        project, errors = spec.load_project(project_yaml)
        if errors:
            raise FtwError(f"工程 Spec 校验不过：{errors[0]}", code=EXIT_CONFIG)
        states = edits.classify_files(project_dir, project)
        adopted = set(generator.adopted_files(project_dir))
        effective, updated_raw, changes = _build_recommended_spec(project, raw, choice, params)
        spec_errors = spec.validate_mapping(updated_raw)
        if spec_errors:
            raise FtwError(
                f"改动落不进 Spec：{spec_errors[0].message}",
                code=EXIT_CONFIG,
                hint=f"位置 {spec_errors[0].loc}",
            )
        _atomic_write_text(
            project_yaml, yaml.safe_dump(updated_raw, allow_unicode=True, sort_keys=False)
        )
        skipped_recipes = _sync_recipes_after_apply(project_dir, states, adopted)
    audit_ref = lifecycle.append_project_audit(
        workspace_root,
        params.project,
        {
            "action": "selector.recommend.apply",
            "actor": "agent",
            "target": params.target,
            "model_id": effective.model,
            "model_overridden": effective.model != project.model.id,
            "method": effective.method,
            "precision": effective.precision,
            "changes": changes,
            "skipped_recipes": skipped_recipes,
        },
    )
    return {
        "choice": effective.model_dump(mode="json"),
        "spec_diff": {"path": "project.yaml", "changes": changes},
        "audit_ref": audit_ref,
        "skipped_recipes": skipped_recipes,
    }


def _selector_recommend(
    root: Path | None, params: SelectorRecommendParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """selector.recommend（L2）：仅 local 采硬件画像并按需原子改写 Spec。"""
    del executors  # 不调用 EXEC_PREFLIGHT_REMOTE（其返回 Check 列表而非 HardwareProfile）
    target = _validate_target_alias(params.target)
    workspace_root = _require_root(root, TOOL_SELECTOR_RECOMMEND)
    project_dir = _require_project_dir(root, params.project, TOOL_SELECTOR_RECOMMEND)
    base: dict[str, Any] = {
        "project": params.project,
        "target": target,
        "feasible": None,
        "applied": False,
        "choices": [],
        "warnings": [],
        "warning": None,
    }
    if target != "local":
        base["warning"] = "远端目标暂未注入硬件画像执行器，已跳过自动改写 project.yaml"
        return base
    hw_profile = hardware.profile("local", workspace_root)
    recommendation = generator.project_recommendation(project_dir, hw_profile)
    warnings = [item.model_dump(mode="json") for item in recommendation.warnings]
    base["warnings"] = warnings
    if not recommendation.choices:
        base["feasible"] = False
        base["warning"] = (
            warnings[0]["message"] if warnings else "当前硬件无可推荐方案，已跳过改写 project.yaml"
        )
        return base
    base["feasible"] = True
    base["warning"] = warnings[0]["message"] if warnings else None
    if not params.apply:
        base["choices"] = [item.model_dump(mode="json") for item in recommendation.choices]
        return base
    applied = _apply_selector_choice(
        workspace_root, project_dir, recommendation.choices[0], params
    )
    _append_skipped_recipe_warning(base, applied["skipped_recipes"])
    base.update(
        {
            "applied": True,
            "choices": [applied["choice"]],
            "spec_diff": applied["spec_diff"],
            "audit_ref": applied["audit_ref"],
        }
    )
    return base


def _public_target_row(record: Mapping[str, Any], alias: str | None = None) -> dict[str, Any]:
    row_copy = dict(record)
    row_copy.pop("key", None)
    hardware_info = row_copy.get("hardware")
    if isinstance(hardware_info, Mapping):
        hw_copy = dict(hardware_info)
        hw_copy.pop("key", None)
        row_copy["hardware"] = hw_copy
    if alias is not None:
        return {"alias": alias, **row_copy}
    return row_copy


def _target_list(
    root: Path | None, params: TargetListParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """target.list（L1）：枚举可用执行目标并无条件剥离 SSH 私钥路径。"""
    workspace_root = _require_root(root, TOOL_TARGET_LIST)
    rows: list[dict[str, Any]] = []
    if params.include_local:
        rows.append({"alias": "local", "label": "本机", "kind": "local"})
    list_fn = executors.get(EXEC_LIST_TARGETS)
    if list_fn is not None:
        raw_targets = list_fn(workspace_root)
        if isinstance(raw_targets, Mapping):
            for alias, record in sorted(raw_targets.items()):
                if not isinstance(record, Mapping):
                    continue
                alias_str = str(alias)
                if params.include_local and alias_str == "local":
                    continue
                rows.append(_public_target_row(record, alias=alias_str))
        elif isinstance(raw_targets, list):
            for record in raw_targets:
                if not isinstance(record, Mapping):
                    continue
                if params.include_local and record.get("alias") == "local":
                    continue
                rows.append(_public_target_row(record))
    return {"targets": rows, "count": len(rows)}


def _validate_eval_adapter(project_dir: Path, adapter_arg: str) -> None:
    if not adapter_arg:
        return
    if "\x00" in adapter_arg or "\\" in adapter_arg:
        raise FtwError(f"非法的 adapter 路径：{adapter_arg}", code=EXIT_CONFIG)
    adapter_rel = Path(adapter_arg)
    if adapter_rel.is_absolute() or ".." in adapter_rel.parts:
        raise FtwError(f"adapter 路径越出工程目录：{adapter_arg}", code=EXIT_CONFIG)
    target = project_dir / adapter_rel
    resolved = paths.assert_no_symlink_chain(target, project_dir)
    if resolved == project_dir.resolve():
        raise FtwError(f"adapter 路径越出工程目录：{adapter_arg}", code=EXIT_CONFIG)
    cfg = target / "adapter_config.json"
    paths.assert_no_symlink_chain(cfg, project_dir)
    if not resolved.is_dir() or not cfg.is_file():
        raise FtwError(
            f"adapter 目录缺少有效 adapter_config.json：{adapter_arg}",
            code=EXIT_CONFIG,
        )


def _run_eval_audit(workspace_root: Path, project_dir: Path) -> None:
    result = audit.audit_overlaps(project_dir, require_splits=True)
    report_path = project_dir / "reports" / "leakage.json"
    paths.assert_no_symlink_chain(report_path.parent, workspace_root)
    paths.assert_no_symlink_chain(report_path, workspace_root)
    _atomic_write_text(report_path, json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("ok"):
        overlaps = result.get("overlaps") or []
        samples = "；".join(str(item.get("prompt", ""))[:60] for item in overlaps[:3])
        raise FtwError(
            str(result.get("message") or "泄漏审计未过"),
            code=int(result.get("exit_code") or EXIT_LEAK),
            hint=f"修数据后重跑（样例：{samples}）" if samples else "按 reasons 补齐后重跑",
        )


def _require_started_job_id(started: Any, tool_name: str) -> str:
    job_id = str(getattr(started, "id", "") or "").strip()
    if not job_id:
        raise FtwError(
            f"{tool_name} 启动返回缺少有效 job_id",
            code=EXIT_RUNTIME,
            hint="任务可能已启动，请先核查运行中任务后再重试",
        )
    return job_id


def _eval_run(
    root: Path | None, params: EvalRunParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """eval.run（L3，kind=deploy, action=eval）：先跑 R2 审计，再后台起评测。"""
    workspace_root = _require_root(root, TOOL_EVAL_RUN)
    project_dir = _require_project_dir(root, params.project, TOOL_EVAL_RUN)
    if not params.idempotency_key.strip():
        raise ToolParamError(
            "eval.run 必须提供非空 idempotency_key",
            errors=[{"loc": "/idempotency_key", "message": "不能为空白"}],
        )
    scope = f"eval:{params.project}"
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
            "replayed": True,
        }
    if claimed or not jobs.idempotency_claim(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    ):
        raise FtwError("同一幂等键的评测正在处理", hint="稍后重试，或换一个 Idempotency-Key")
    try:
        _run_eval_audit(workspace_root, project_dir)
        adapter_arg = params.adapter.strip()
        _validate_eval_adapter(project_dir, adapter_arg)
        kind, command, argv = runner.describe_eval(
            project_dir, adapter=adapter_arg, max_new_tokens=params.max_new_tokens
        )
        start = _require_executor(executors, EXEC_START_DETACHED, TOOL_EVAL_RUN)
        started = start(workspace_root, params.project, kind, command, argv=argv)
    except BaseException:
        jobs.idempotency_release(workspace_root, scope, params.idempotency_key)
        raise
    job_id = _require_started_job_id(started, TOOL_EVAL_RUN)
    jobs.idempotency_bind(workspace_root, scope, params.idempotency_key, job_id)
    return {
        "job_id": job_id,
        "command": command,
        "argv": list(argv),
        "replayed": False,
        "report_ref": "reports/leakage.json",
    }


def _dispatch_model_export(
    workspace_root: Path,
    params: ModelExportParams,
    opts: model_export.ExportOptions,
    executors: Mapping[str, Any],
) -> dict[str, Any]:
    if not params.idempotency_key.strip():
        raise ToolParamError(
            "model.export 在 dry_run=False 时必须提供非空 idempotency_key",
            errors=[{"loc": "/idempotency_key", "message": "非 dry_run 导出需要幂等键"}],
        )
    scope = f"model_export:{params.project}"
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
            "replayed": True,
            "dry_run": False,
        }
    if claimed or not jobs.idempotency_claim(
        workspace_root, scope, params.idempotency_key, fingerprint=fingerprint
    ):
        raise FtwError("同一幂等键的导出正在处理", hint="稍后重试，或换一个 Idempotency-Key")
    try:
        kind, command, argv, preview = model_export.describe_model_export(
            workspace_root, params.project, options=opts
        )
        start = _require_executor(executors, EXEC_START_DETACHED, TOOL_MODEL_EXPORT)
        started = start(workspace_root, params.project, kind, command, argv=argv)
    except BaseException:
        jobs.idempotency_release(workspace_root, scope, params.idempotency_key)
        raise
    job_id = _require_started_job_id(started, TOOL_MODEL_EXPORT)
    jobs.idempotency_bind(workspace_root, scope, params.idempotency_key, job_id)
    return {
        "job_id": job_id,
        "command": command,
        "argv": list(argv),
        "replayed": False,
        "dry_run": False,
        "export_id": preview["export_id"],
        "output_dir": preview["output_dir"],
    }


def _model_export(
    root: Path | None, params: ModelExportParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """model.export（L3，kind=deploy, action=export）：dry_run 仅预览，永不自动装 llama.cpp。"""
    workspace_root = _require_root(root, TOOL_MODEL_EXPORT)
    _require_project_dir(root, params.project, TOOL_MODEL_EXPORT)
    opts = model_export.ExportOptions(
        fmt=params.fmt,
        adapter=params.adapter,
        quant=params.quant,
        dry_run=params.dry_run,
    )
    if params.dry_run is True:
        _kind, command, argv, preview = model_export.describe_model_export(
            workspace_root, params.project, options=opts
        )
        return {**preview, "command": command, "argv": argv, "job_id": None, "replayed": False}
    return _dispatch_model_export(workspace_root, params, opts, executors)


def _playground_status(
    root: Path | None, params: PlaygroundStatusParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """playground.status（L1）：只读枚举有效 exp-NNN adapter。"""
    del executors
    _require_root(root, TOOL_PLAYGROUND_STATUS)
    project_dir = _require_project_dir(root, params.project, TOOL_PLAYGROUND_STATUS)
    adapters = runner.list_adapters(project_dir)
    return {"project": params.project, "ready": bool(adapters), "adapters": adapters}


def _scrub_recursive(root: Path | None, value: Any) -> Any:
    """递归擦除载荷字符串中的工作区绝对路径与已知机密。"""
    if root is None:
        return value
    if isinstance(value, str):
        return scrub_workspace_text(root, value)
    if isinstance(value, Mapping):
        return {key: _scrub_recursive(root, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_recursive(root, item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_recursive(root, item) for item in value)
    return value


def _runtime_plan_options(root: Path | None, project: str | None) -> runtime_plan.PlanOptions:
    """解析可选工程的运行规划选项；直接取 spec.runtime.image 避免遮蔽 GPU 默认镜像。"""
    if project is None:
        return runtime_plan.PlanOptions(requested_mode="auto")
    workspace_root = _require_root(root, TOOL_RUNTIME_PLAN)
    proj_dir = workspace_root / "projects" / project
    proj_yaml = proj_dir / "project.yaml"
    paths.assert_no_symlink_chain(proj_yaml, workspace_root)
    if (
        not proj_dir.resolve().is_relative_to((workspace_root / "projects").resolve())
        or not proj_dir.is_dir()
        or not proj_yaml.is_file()
    ):
        raise FtwError(
            f"工程不存在或没有 project.yaml：{project}",
            code=EXIT_CONFIG,
            hint="先完成工程生成（ftflow new 或会话 staging 链）",
        )
    project_spec, _ = spec.load_project(proj_yaml)
    rt = project_spec.runtime
    requested: Literal["auto", "container", "host"] = (
        rt.mode if "mode" in rt.model_fields_set else "auto"
    )
    return runtime_plan.PlanOptions(
        requested_mode=requested,
        preferred_engine=rt.engine,
        image=rt.image,
        gpu=rt.gpu,
    )


def _runtime_plan(
    root: Path | None, params: RuntimePlanParams, executors: Mapping[str, Any]
) -> dict[str, Any]:
    """runtime.plan（L1）：只读输出环境快照与运行规划，不含 deploy/supervisor 依赖与 shell。"""
    exec_fn = executors.get(EXEC_RUNTIME_PLAN)
    if params.target == "local":
        if exec_fn is not None:
            result = exec_fn(_require_root(root, TOOL_RUNTIME_PLAN), "local", params.project)
            payload: dict[str, Any] = {**result, "target": "local"}
        else:
            opts = _runtime_plan_options(root, params.project)
            env = runtime_plan.collect_local_environment()
            plan = runtime_plan.decide_execution_plan(env, opts)
            payload = {
                "target": "local",
                "environment": env.model_dump(),
                "plan": plan.model_dump(),
            }
        return {key: _scrub_recursive(root, item) for key, item in payload.items()}
    workspace_root = _require_root(root, TOOL_RUNTIME_PLAN)
    if exec_fn is None:
        raise FtwError(
            f"工具 {TOOL_RUNTIME_PLAN} 缺少远端执行器：{EXEC_RUNTIME_PLAN}",
            code=EXIT_CONFIG,
            hint="由 api/cli 组合根注入 runtime_plan 适配器",
        )
    result = exec_fn(workspace_root, params.target, params.project)
    payload = {**result, "target": params.target}
    return {key: _scrub_recursive(root, item) for key, item in payload.items()}


TOOL_REGISTRY: dict[str, ToolSpec] = {
    TOOL_TASK_ANALYZE: ToolSpec(
        name=TOOL_TASK_ANALYZE, tier="L1", params_model=TaskAnalyzeParams, handler=_task_analyze
    ),
    TOOL_SPEC_VALIDATE: ToolSpec(
        name=TOOL_SPEC_VALIDATE, tier="L1", params_model=SpecValidateParams, handler=_spec_validate
    ),
    TOOL_JOB_STATUS: ToolSpec(
        name=TOOL_JOB_STATUS, tier="L1", params_model=JobStatusParams, handler=_job_status
    ),
    TOOL_JOB_LOGS: ToolSpec(
        name=TOOL_JOB_LOGS, tier="L1", params_model=JobLogsParams, handler=_job_logs
    ),
    TOOL_TRAIN_DIAGNOSE: ToolSpec(
        name=TOOL_TRAIN_DIAGNOSE,
        tier="L1",  # M1 只读部分（00 §4.6：diagnose 的评估部分属 L1）；自愈写延后
        params_model=TrainDiagnoseParams,
        handler=_train_diagnose,
    ),
    TOOL_CODE_GENERATE: ToolSpec(
        name=TOOL_CODE_GENERATE,
        tier="L3",
        params_model=CodeGenerateParams,
        handler=_code_generate,
        # M1 例外（09 §4 / 08 §0 R1）：简报批准即含工程创建，无独立 code 卡片
        # → 门禁认 approved 的 kind=brief 卡；11c 增量改码起换 kind=code。
        approval_kind="brief",
    ),
    # --- 11c 修改回路（ADR-0017；09 §4 code.propose/code.apply 从占位转正） ------
    TOOL_CODE_PROPOSE: ToolSpec(
        name=TOOL_CODE_PROPOSE,
        tier="L2",  # 可逆写：只写提案目录（agent/proposals/），可删可回退
        params_model=CodeProposeParams,
        handler=_code_propose,
    ),
    TOOL_CODE_APPLY: ToolSpec(
        name=TOOL_CODE_APPLY,
        tier="L3",
        params_model=CodeApplyParams,
        handler=_code_apply,
        approval_kind="code",  # 09 §1 approvals.kind 枚举；批准卡 + yes 双保险
    ),
    TOOL_TRAIN_DEPLOY: ToolSpec(
        name=TOOL_TRAIN_DEPLOY,
        tier="L3",
        params_model=TrainDeployParams,
        handler=_train_deploy,
        approval_kind="deploy",
    ),
    TOOL_TRAIN_STOP: ToolSpec(
        name=TOOL_TRAIN_STOP,
        tier="L3",
        params_model=TrainStopParams,
        handler=_train_stop,  # R1 唯一杀进程出口；必须持 kind=deploy 且 payload.action=stop 卡
        approval_kind="deploy",
    ),
    # --- 11b 数据阶段（00-overview §4.2/§4.6 档位） ---------------------------
    TOOL_PLAN_CREATE: ToolSpec(
        name=TOOL_PLAN_CREATE, tier="L2", params_model=PlanCreateParams, handler=_plan_create
    ),
    TOOL_PLAN_REVISE: ToolSpec(
        name=TOOL_PLAN_REVISE, tier="L2", params_model=PlanReviseParams, handler=_plan_revise
    ),
    TOOL_PLAN_CONFIRM: ToolSpec(
        name=TOOL_PLAN_CONFIRM, tier="L2", params_model=PlanConfirmParams, handler=_plan_confirm
    ),
    TOOL_DATA_SEARCH: ToolSpec(
        name=TOOL_DATA_SEARCH, tier="L1", params_model=DataSearchParams, handler=_data_search
    ),
    TOOL_DATA_SELECT: ToolSpec(
        name=TOOL_DATA_SELECT, tier="L2", params_model=DataSelectParams, handler=_data_select
    ),
    TOOL_DATA_COLLECT: ToolSpec(
        name=TOOL_DATA_COLLECT, tier="L2", params_model=DataCollectParams, handler=_data_collect
    ),
    TOOL_DATA_PROFILE: ToolSpec(
        name=TOOL_DATA_PROFILE, tier="L1", params_model=DataProfileParams, handler=_data_profile
    ),
    TOOL_DATA_SPLIT_PROPOSE: ToolSpec(
        name=TOOL_DATA_SPLIT_PROPOSE,
        tier="L2",
        params_model=DataSplitProposeParams,
        handler=_data_split_propose,
    ),
    TOOL_DATA_APPLY: ToolSpec(
        name=TOOL_DATA_APPLY,
        tier="L3",
        params_model=DataApplyParams,
        handler=_data_apply,
        approval_kind="split",  # 09 §1 approvals.kind 枚举；批准卡 + yes 双保险
    ),
    TOOL_AUDIT_RUN: ToolSpec(
        name=TOOL_AUDIT_RUN, tier="L1", params_model=AuditRunParams, handler=_audit_run
    ),
    # --- M2-C 对话助手与卡片扩展（ADR-0031 D4） -------------------------------
    TOOL_SELECTOR_RECOMMEND: ToolSpec(
        name=TOOL_SELECTOR_RECOMMEND,
        tier="L2",
        params_model=SelectorRecommendParams,
        handler=_selector_recommend,
    ),
    TOOL_TARGET_LIST: ToolSpec(
        name=TOOL_TARGET_LIST,
        tier="L1",
        params_model=TargetListParams,
        handler=_target_list,
    ),
    TOOL_EVAL_RUN: ToolSpec(
        name=TOOL_EVAL_RUN,
        tier="L3",
        params_model=EvalRunParams,
        handler=_eval_run,
        approval_kind="deploy",
    ),
    TOOL_MODEL_EXPORT: ToolSpec(
        name=TOOL_MODEL_EXPORT,
        tier="L3",
        params_model=ModelExportParams,
        handler=_model_export,
        approval_kind="deploy",
    ),
    TOOL_PLAYGROUND_STATUS: ToolSpec(
        name=TOOL_PLAYGROUND_STATUS,
        tier="L1",
        params_model=PlaygroundStatusParams,
        handler=_playground_status,
    ),
    # --- M3-B 动态运行规划（ADR-0033 D5） ------------------------------------
    TOOL_RUNTIME_PLAN: ToolSpec(
        name=TOOL_RUNTIME_PLAN,
        tier="L1",
        params_model=RuntimePlanParams,
        handler=_runtime_plan,
    ),
}
