"""M2-C 与 M3-B 扩展工具：selector/target/eval/model.export/playground/runtime.plan。

从 agent/tools.py 拆分；仅依赖 ``_tools_schemas``、``_tools_read``、``_tools_data_code``
与 ``ftflow.core.*``。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import yaml

from ftflow.agent._tools_data_code import (
    _require_executor,
    _require_project_dir,
    _tool_fingerprint,
    _validate_target_alias,
)
from ftflow.agent._tools_read import _load_project_mapping, _require_root, scrub_workspace_text
from ftflow.agent._tools_schemas import (
    EXEC_LIST_TARGETS,
    EXEC_RUNTIME_PLAN,
    EXEC_START_DETACHED,
    TOOL_EVAL_RUN,
    TOOL_MODEL_EXPORT,
    TOOL_PLAYGROUND_STATUS,
    TOOL_RUNTIME_PLAN,
    TOOL_SELECTOR_RECOMMEND,
    TOOL_TARGET_LIST,
    EvalRunParams,
    ModelExportParams,
    PlaygroundStatusParams,
    RuntimePlanParams,
    SelectorRecommendParams,
    TargetListParams,
    ToolParamError,
)
from ftflow.core import (
    audit,
    edits,
    fs,
    generator,
    hardware,
    jobs,
    lifecycle,
    locks,
    model_export,
    paths,
    ports,
    runner,
    runtime_plan,
    selector,
    spec,
)
from ftflow.core.errors import EXIT_CONFIG, EXIT_LEAK, EXIT_RUNTIME, FtwError

# --- M2-C 扩展工具（ADR-0031 D4）：选型 / 目标 / 评测 / 导出 / 试聊 ------------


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
    backend = updated_project.training.steps[0].backend if updated_project.training.steps else None
    for relative in ports.active_recipe_relpaths(backend):
        if relative in adopted or states.get(relative) in edits.HAND_EDITED_STATES:
            skipped.append(relative)
            continue
        body = rendered.get(relative)
        if body is None:
            continue
        dest = project_dir / relative
        paths.assert_no_symlink_chain(dest, project_dir)
        fs.atomic_write_text(dest, body)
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
        fs.atomic_write_text(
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
    fs.atomic_write_text(report_path, json.dumps(result, ensure_ascii=False, indent=2))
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
        training_backend=project_spec.training.steps[0].backend
        if project_spec.training.steps
        else None,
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
