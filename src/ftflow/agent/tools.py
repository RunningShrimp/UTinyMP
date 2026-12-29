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

模块拆分（严格无环 DAG，外部统一经本门面导入）：
- ``_tools_schemas.py``：工具名、执行器键、约束常量、ToolParamError、``*Params`` 与 ToolSpec；
- ``_tools_read.py``：L1 只读工具（task.analyze/spec.validate/job.status/job.logs/train.diagnose）；
- ``_tools_data_code.py``：L3 审批绑定门禁、11c 代码修改回路、起停部署与 11b 数据管道；
- ``_tools_extensions.py``：M2-C/M3-B 扩展（selector/target/eval/export/playground/runtime.plan）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ValidationError

from ftflow.agent._tools_data_code import (
    _approval_view as _approval_view,
)
from ftflow.agent._tools_data_code import (
    _audit_run as _audit_run,
)
from ftflow.agent._tools_data_code import (
    _check_binding_mismatch as _check_binding_mismatch,
)
from ftflow.agent._tools_data_code import (
    _check_deploy_action as _check_deploy_action,
)
from ftflow.agent._tools_data_code import (
    _check_deploy_binding as _check_deploy_binding,
)
from ftflow.agent._tools_data_code import (
    _check_eval_export_binding as _check_eval_export_binding,
)
from ftflow.agent._tools_data_code import (
    _check_str_binding as _check_str_binding,
)
from ftflow.agent._tools_data_code import (
    _code_apply as _code_apply,
)
from ftflow.agent._tools_data_code import (
    _code_generate as _code_generate,
)
from ftflow.agent._tools_data_code import (
    _code_propose as _code_propose,
)
from ftflow.agent._tools_data_code import (
    _create_project_from_spec as _create_project_from_spec,
)
from ftflow.agent._tools_data_code import (
    _data_apply as _data_apply,
)
from ftflow.agent._tools_data_code import (
    _data_collect as _data_collect,
)
from ftflow.agent._tools_data_code import (
    _data_profile as _data_profile,
)
from ftflow.agent._tools_data_code import (
    _data_search as _data_search,
)
from ftflow.agent._tools_data_code import (
    _data_select as _data_select,
)
from ftflow.agent._tools_data_code import (
    _data_split_propose as _data_split_propose,
)
from ftflow.agent._tools_data_code import (
    _dispatch_stop as _dispatch_stop,
)
from ftflow.agent._tools_data_code import (
    _extract_codegen_options as _extract_codegen_options,
)
from ftflow.agent._tools_data_code import (
    _generated_files as _generated_files,
)
from ftflow.agent._tools_data_code import (
    _plan_confirm as _plan_confirm,
)
from ftflow.agent._tools_data_code import (
    _plan_create as _plan_create,
)
from ftflow.agent._tools_data_code import (
    _plan_revise as _plan_revise,
)
from ftflow.agent._tools_data_code import (
    _preflight_dicts as _preflight_dicts,
)
from ftflow.agent._tools_data_code import (
    _remote_alias as _remote_alias,
)
from ftflow.agent._tools_data_code import (
    _require_approval as _require_approval,
)
from ftflow.agent._tools_data_code import (
    _require_executor as _require_executor,
)
from ftflow.agent._tools_data_code import (
    _require_project_dir as _require_project_dir,
)
from ftflow.agent._tools_data_code import (
    _resolve_select_project as _resolve_select_project,
)
from ftflow.agent._tools_data_code import (
    _start_train as _start_train,
)
from ftflow.agent._tools_data_code import (
    _tool_fingerprint as _tool_fingerprint,
)
from ftflow.agent._tools_data_code import (
    _train_deploy as _train_deploy,
)
from ftflow.agent._tools_data_code import (
    _train_stop as _train_stop,
)
from ftflow.agent._tools_data_code import (
    _validate_target_alias as _validate_target_alias,
)
from ftflow.agent._tools_extensions import (
    _append_skipped_recipe_warning as _append_skipped_recipe_warning,
)
from ftflow.agent._tools_extensions import (
    _apply_hyper_updates as _apply_hyper_updates,
)
from ftflow.agent._tools_extensions import (
    _apply_selector_choice as _apply_selector_choice,
)
from ftflow.agent._tools_extensions import (
    _apply_step_updates as _apply_step_updates,
)
from ftflow.agent._tools_extensions import (
    _build_recommended_spec as _build_recommended_spec,
)
from ftflow.agent._tools_extensions import (
    _change_entry as _change_entry,
)
from ftflow.agent._tools_extensions import (
    _dispatch_model_export as _dispatch_model_export,
)
from ftflow.agent._tools_extensions import (
    _eval_run as _eval_run,
)
from ftflow.agent._tools_extensions import (
    _model_export as _model_export,
)
from ftflow.agent._tools_extensions import (
    _playground_status as _playground_status,
)
from ftflow.agent._tools_extensions import (
    _public_target_row as _public_target_row,
)
from ftflow.agent._tools_extensions import (
    _require_started_job_id as _require_started_job_id,
)
from ftflow.agent._tools_extensions import (
    _run_eval_audit as _run_eval_audit,
)
from ftflow.agent._tools_extensions import (
    _runtime_plan as _runtime_plan,
)
from ftflow.agent._tools_extensions import (
    _runtime_plan_options as _runtime_plan_options,
)
from ftflow.agent._tools_extensions import (
    _scrub_recursive as _scrub_recursive,
)
from ftflow.agent._tools_extensions import (
    _selector_recommend as _selector_recommend,
)
from ftflow.agent._tools_extensions import (
    _sync_recipes_after_apply as _sync_recipes_after_apply,
)
from ftflow.agent._tools_extensions import (
    _target_list as _target_list,
)
from ftflow.agent._tools_extensions import (
    _validate_eval_adapter as _validate_eval_adapter,
)
from ftflow.agent._tools_read import (
    _attempts_of as _attempts_of,
)
from ftflow.agent._tools_read import (
    _collect_evidence as _collect_evidence,
)
from ftflow.agent._tools_read import (
    _deep_merge as _deep_merge,
)
from ftflow.agent._tools_read import (
    _evidence as _evidence,
)
from ftflow.agent._tools_read import (
    _finding_from_error as _finding_from_error,
)
from ftflow.agent._tools_read import (
    _finding_from_recovery as _finding_from_recovery,
)
from ftflow.agent._tools_read import (
    _finding_no_materials as _finding_no_materials,
)
from ftflow.agent._tools_read import (
    _job_logs as _job_logs,
)
from ftflow.agent._tools_read import (
    _job_status as _job_status,
)
from ftflow.agent._tools_read import (
    _load_project_mapping as _load_project_mapping,
)
from ftflow.agent._tools_read import (
    _now_iso as _now_iso,
)
from ftflow.agent._tools_read import (
    _planner_module as _planner_module,
)
from ftflow.agent._tools_read import (
    _read_json_file as _read_json_file,
)
from ftflow.agent._tools_read import (
    _require_root as _require_root,
)
from ftflow.agent._tools_read import (
    _spec_validate as _spec_validate,
)
from ftflow.agent._tools_read import (
    _task_analyze as _task_analyze,
)
from ftflow.agent._tools_read import (
    _train_diagnose as _train_diagnose,
)
from ftflow.agent._tools_read import (
    read_json_file as read_json_file,
)
from ftflow.agent._tools_read import (
    scrub_workspace_text as scrub_workspace_text,
)
from ftflow.agent._tools_schemas import (
    _ASCII_CTRL_LIMIT as _ASCII_CTRL_LIMIT,
)
from ftflow.agent._tools_schemas import (
    _ASCII_DEL as _ASCII_DEL,
)
from ftflow.agent._tools_schemas import (
    _CANONICAL_TARGET_ALIAS_RE as _CANONICAL_TARGET_ALIAS_RE,
)
from ftflow.agent._tools_schemas import (
    CID_PATTERN as CID_PATTERN,
)
from ftflow.agent._tools_schemas import (
    EVIDENCE_EXCERPT_CHARS as EVIDENCE_EXCERPT_CHARS,
)
from ftflow.agent._tools_schemas import (
    EXEC_APPROVAL as EXEC_APPROVAL,
)
from ftflow.agent._tools_schemas import (
    EXEC_DISPATCH_STOP as EXEC_DISPATCH_STOP,
)
from ftflow.agent._tools_schemas import (
    EXEC_DISPATCH_TRAIN as EXEC_DISPATCH_TRAIN,
)
from ftflow.agent._tools_schemas import (
    EXEC_LIST_TARGETS as EXEC_LIST_TARGETS,
)
from ftflow.agent._tools_schemas import (
    EXEC_PREFLIGHT_REMOTE as EXEC_PREFLIGHT_REMOTE,
)
from ftflow.agent._tools_schemas import (
    EXEC_RUNTIME_PLAN as EXEC_RUNTIME_PLAN,
)
from ftflow.agent._tools_schemas import (
    EXEC_START_DETACHED as EXEC_START_DETACHED,
)
from ftflow.agent._tools_schemas import (
    EXEC_STOP_JOB as EXEC_STOP_JOB,
)
from ftflow.agent._tools_schemas import (
    EXECUTOR_KEYS as EXECUTOR_KEYS,
)
from ftflow.agent._tools_schemas import (
    JOB_ID as JOB_ID,
)
from ftflow.agent._tools_schemas import (
    JOBS_EVIDENCE_LIMIT as JOBS_EVIDENCE_LIMIT,
)
from ftflow.agent._tools_schemas import (
    KEY as KEY,
)
from ftflow.agent._tools_schemas import (
    PROJECT_NAME as PROJECT_NAME,
)
from ftflow.agent._tools_schemas import (
    RECOVERY_ATTEMPTS_LIMIT as RECOVERY_ATTEMPTS_LIMIT,
)
from ftflow.agent._tools_schemas import (
    RECOVERY_FILE_NAME as RECOVERY_FILE_NAME,
)
from ftflow.agent._tools_schemas import (
    TOOL_AUDIT_RUN as TOOL_AUDIT_RUN,
)
from ftflow.agent._tools_schemas import (
    TOOL_CODE_APPLY as TOOL_CODE_APPLY,
)
from ftflow.agent._tools_schemas import (
    TOOL_CODE_GENERATE as TOOL_CODE_GENERATE,
)
from ftflow.agent._tools_schemas import (
    TOOL_CODE_PROPOSE as TOOL_CODE_PROPOSE,
)
from ftflow.agent._tools_schemas import (
    TOOL_DATA_APPLY as TOOL_DATA_APPLY,
)
from ftflow.agent._tools_schemas import (
    TOOL_DATA_COLLECT as TOOL_DATA_COLLECT,
)
from ftflow.agent._tools_schemas import (
    TOOL_DATA_PROFILE as TOOL_DATA_PROFILE,
)
from ftflow.agent._tools_schemas import (
    TOOL_DATA_SEARCH as TOOL_DATA_SEARCH,
)
from ftflow.agent._tools_schemas import (
    TOOL_DATA_SELECT as TOOL_DATA_SELECT,
)
from ftflow.agent._tools_schemas import (
    TOOL_DATA_SPLIT_PROPOSE as TOOL_DATA_SPLIT_PROPOSE,
)
from ftflow.agent._tools_schemas import (
    TOOL_EVAL_RUN as TOOL_EVAL_RUN,
)
from ftflow.agent._tools_schemas import (
    TOOL_JOB_LOGS as TOOL_JOB_LOGS,
)
from ftflow.agent._tools_schemas import (
    TOOL_JOB_STATUS as TOOL_JOB_STATUS,
)
from ftflow.agent._tools_schemas import (
    TOOL_MODEL_EXPORT as TOOL_MODEL_EXPORT,
)
from ftflow.agent._tools_schemas import (
    TOOL_PLAN_CONFIRM as TOOL_PLAN_CONFIRM,
)
from ftflow.agent._tools_schemas import (
    TOOL_PLAN_CREATE as TOOL_PLAN_CREATE,
)
from ftflow.agent._tools_schemas import (
    TOOL_PLAN_REVISE as TOOL_PLAN_REVISE,
)
from ftflow.agent._tools_schemas import (
    TOOL_PLAYGROUND_STATUS as TOOL_PLAYGROUND_STATUS,
)
from ftflow.agent._tools_schemas import (
    TOOL_RUNTIME_PLAN as TOOL_RUNTIME_PLAN,
)
from ftflow.agent._tools_schemas import (
    TOOL_SELECTOR_RECOMMEND as TOOL_SELECTOR_RECOMMEND,
)
from ftflow.agent._tools_schemas import (
    TOOL_SPEC_VALIDATE as TOOL_SPEC_VALIDATE,
)
from ftflow.agent._tools_schemas import (
    TOOL_TARGET_LIST as TOOL_TARGET_LIST,
)
from ftflow.agent._tools_schemas import (
    TOOL_TASK_ANALYZE as TOOL_TASK_ANALYZE,
)
from ftflow.agent._tools_schemas import (
    TOOL_TRAIN_DEPLOY as TOOL_TRAIN_DEPLOY,
)
from ftflow.agent._tools_schemas import (
    TOOL_TRAIN_DIAGNOSE as TOOL_TRAIN_DIAGNOSE,
)
from ftflow.agent._tools_schemas import (
    TOOL_TRAIN_STOP as TOOL_TRAIN_STOP,
)
from ftflow.agent._tools_schemas import (
    USER_INPUT_MAX as USER_INPUT_MAX,
)
from ftflow.agent._tools_schemas import (
    ApprovalLike as ApprovalLike,
)
from ftflow.agent._tools_schemas import (
    AuditRunParams as AuditRunParams,
)
from ftflow.agent._tools_schemas import (
    BriefAcceptanceItem as BriefAcceptanceItem,
)
from ftflow.agent._tools_schemas import (
    BriefPayload as BriefPayload,
)
from ftflow.agent._tools_schemas import (
    CodeApplyParams as CodeApplyParams,
)
from ftflow.agent._tools_schemas import (
    CodeGenerateParams as CodeGenerateParams,
)
from ftflow.agent._tools_schemas import (
    CodeProposeParams as CodeProposeParams,
)
from ftflow.agent._tools_schemas import (
    DataApplyParams as DataApplyParams,
)
from ftflow.agent._tools_schemas import (
    DataCollectParams as DataCollectParams,
)
from ftflow.agent._tools_schemas import (
    DataProfileParams as DataProfileParams,
)
from ftflow.agent._tools_schemas import (
    DataSearchParams as DataSearchParams,
)
from ftflow.agent._tools_schemas import (
    DataSelectParams as DataSelectParams,
)
from ftflow.agent._tools_schemas import (
    DataSplitProposeParams as DataSplitProposeParams,
)
from ftflow.agent._tools_schemas import (
    EvalRunParams as EvalRunParams,
)
from ftflow.agent._tools_schemas import (
    JobLogsParams as JobLogsParams,
)
from ftflow.agent._tools_schemas import (
    JobStatusParams as JobStatusParams,
)
from ftflow.agent._tools_schemas import (
    ModelExportParams as ModelExportParams,
)
from ftflow.agent._tools_schemas import (
    PlanConfirmParams as PlanConfirmParams,
)
from ftflow.agent._tools_schemas import (
    PlanConstraints as PlanConstraints,
)
from ftflow.agent._tools_schemas import (
    PlanCreateParams as PlanCreateParams,
)
from ftflow.agent._tools_schemas import (
    PlanReviseParams as PlanReviseParams,
)
from ftflow.agent._tools_schemas import (
    PlaygroundStatusParams as PlaygroundStatusParams,
)
from ftflow.agent._tools_schemas import (
    RuntimePlanParams as RuntimePlanParams,
)
from ftflow.agent._tools_schemas import (
    SelectorRecommendParams as SelectorRecommendParams,
)
from ftflow.agent._tools_schemas import (
    SpecValidateParams as SpecValidateParams,
)
from ftflow.agent._tools_schemas import (
    SplitRatios as SplitRatios,
)
from ftflow.agent._tools_schemas import (
    TargetListParams as TargetListParams,
)
from ftflow.agent._tools_schemas import (
    TaskAnalyzeParams as TaskAnalyzeParams,
)
from ftflow.agent._tools_schemas import (
    ToolHandler as ToolHandler,
)
from ftflow.agent._tools_schemas import (
    ToolParamError as ToolParamError,
)
from ftflow.agent._tools_schemas import (
    ToolSpec as ToolSpec,
)
from ftflow.agent._tools_schemas import (
    TrainDeployParams as TrainDeployParams,
)
from ftflow.agent._tools_schemas import (
    TrainDiagnoseParams as TrainDiagnoseParams,
)
from ftflow.agent._tools_schemas import (
    TrainStopParams as TrainStopParams,
)

# 保留既有模块属性路径（测试经 planner.tools.model_export 打桩 describe_model_export）
from ftflow.core import model_export as model_export
from ftflow.core.errors import EXIT_CONFIG, FtwError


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
