"""工具注册表常量、异常与参数 schema（从 agent/tools.py 拆分）。

本模块为无内部兄弟依赖的叶模块：集中定义工具名、执行器映射键、约束常量、
ToolParamError、全部 Pydantic ``*Params`` 模型及 ``ToolSpec`` 元数据。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StrictBool, StrictInt, StringConstraints, field_validator

from ftflow.core import runner, workspace
from ftflow.core.errors import EXIT_PARSE, FtwError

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
EXEC_START_DETACHED = "start_detached"  # supervisor.service.start_detached
EXEC_STOP_JOB = "stop_job"  # supervisor.service.stop_job
EXEC_DISPATCH_TRAIN = "dispatch_train"  # deploy.dispatch.dispatch_train
EXEC_DISPATCH_STOP = "dispatch_stop"  # deploy.dispatch.stop_remote
EXEC_LIST_TARGETS = "list_targets"  # deploy.remote.list_remotes（剥离 key）
EXEC_PREFLIGHT_REMOTE = "preflight_remote"  # deploy.orchestrate.preflight_deploy
EXEC_RUNTIME_PLAN = "runtime_plan"  # api/cli 注入的 runtime.plan 只读适配器
EXEC_APPROVAL = "_approval"  # run_tool 透传给条件审批工具（如 data.collect）的上下文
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
