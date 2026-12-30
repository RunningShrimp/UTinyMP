"""可视化配置写回子模块（M1-C）：补丁校验、漂移冲突检查与双锁原子写回。

从 generator.py 拆出以降低单模块体积；严禁反向 import generator、drift 或 runner
（AGENTS.md §5.2，零延迟 import），且保持零引擎字面量（scripts/fitness_check.sh）。
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import edits, jobs, locks, models
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_VERIFY,
    FtwError,
)
from ftflow.core.hardware import HardwareProfile
from ftflow.core.paths import PROJECT_NAME_PATTERN, RECIPE_PATH, TRAIN_RECIPE_PATH
from ftflow.core.spec import Project, TrainingStep, load_project, validate_mapping

RECIPE_FILES: frozenset[str] = frozenset({TRAIN_RECIPE_PATH, RECIPE_PATH})
PROJECT_LOCK_PREFIX = "project-"
EFFICIENCY_KEYS: tuple[str, ...] = ("liger", "flash_attn", "packing", "offload_optimizer")
MPS_QLORA_WARNING = (
    "当前工程在 MPS（Apple Silicon）上仍使用不支持的 qlora"
    "（bitsandbytes 无 MPS 后端）；建议切换为 lora 后再启动训练"
)


class ConfigDriftConflictError(FtwError):
    """配方文件存在手改、已采纳或漂移且未显式 force_overwrite（HTTP 409 / code 6）。"""

    def __init__(
        self,
        message: str,
        *,
        hand_edited_files: Sequence[str],
        adopted_files: Sequence[str],
        drifts: Sequence[dict[str, Any]],
    ) -> None:
        super().__init__(
            message,
            code=EXIT_APPROVAL,
            hint="确认放弃手改并覆写后带 force_overwrite=true 重试，或先处理配方漂移",
        )
        self.hand_edited_files = list(hand_edited_files)
        self.adopted_files = list(adopted_files)
        self.drifts = list(drifts)


@dataclass(frozen=True)
class VisualConfigPatch:
    """可视化配置补丁：None 表示保持原 Spec 字段不变。"""

    epochs: int | None = None
    lr: float | None = None
    batch_size: int | None = None
    grad_accum: int | None = None
    cutoff_len: int | None = None
    lora_rank: int | None = None
    lora_alpha: int | None = None
    warmup_ratio: float | None = None
    scheduler: str | None = None
    efficiency: Mapping[str, bool | None] | None = None
    method: str | None = None
    precision: str | None = None
    model_id: str | None = None
    model_source: str | None = None


@dataclass(frozen=True)
class ApplyConfigOptions:
    """apply_visual_config 选项与组合根注入的漂移检测回调。"""

    force_overwrite: bool = False
    actor: str = "web"
    target_profile: HardwareProfile | None = None
    drift_checker: Callable[[Path], Sequence[dict[str, Any]]] | None = None


@dataclass(frozen=True)
class VisualApplyDeps:
    """可视化配置写回注入依赖（避免反向 import generator）。"""

    render_files: Callable[[Project], dict[str, str]]
    recipe_relpaths: Callable[[Project], tuple[str, ...]]
    adopted_files: Callable[[Path], Collection[str]]
    clear_adopted_files: Callable[[Path, Collection[str]], None]
    primary_step: Callable[[Project], TrainingStep]
    change: Callable[[str, Any, Any], dict[str, Any]]


@dataclass(frozen=True)
class _VisualWriteContext:
    root: Path
    name: str
    patch: VisualConfigPatch
    opts: ApplyConfigOptions
    deps: VisualApplyDeps


def _validate_model_id_value(model_id: str, source: str) -> str:
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in model_id):
        raise FtwError("model_id 不能包含控制字符", code=EXIT_CONFIG)
    cleaned = model_id.strip()
    if not cleaned:
        raise FtwError("model_id 不能为空", code=EXIT_CONFIG)
    if source != "local" and not models.is_safe_hub_id(cleaned):
        raise FtwError(f"非法的 Hub model_id：{cleaned}", code=EXIT_CONFIG)
    return cleaned


def _apply_model_and_step_patch(
    updated_raw: dict[str, Any],
    project: Project,
    patch: VisualConfigPatch,
    changes: list[dict[str, Any]],
    deps: VisualApplyDeps,
) -> None:
    model_raw = updated_raw.setdefault("model", {})
    effective_source = patch.model_source or project.model.source
    if patch.model_source is not None:
        changes.append(deps.change("/model/source", project.model.source, patch.model_source))
        model_raw["source"] = patch.model_source
    if patch.model_id is not None:
        clean_id = _validate_model_id_value(patch.model_id, effective_source)
        changes.append(deps.change("/model/id", project.model.id, clean_id))
        model_raw["id"] = clean_id
    elif patch.model_source is not None and effective_source != "local":
        _validate_model_id_value(project.model.id, effective_source)
    step = deps.primary_step(project)
    step_raw = updated_raw.setdefault("training", {}).setdefault("steps", [{}])[0]
    if patch.method is not None:
        changes.append(deps.change("/training/steps/0/method", step.method, patch.method))
        step_raw["method"] = patch.method
    if patch.precision is not None:
        changes.append(deps.change("/training/steps/0/precision", step.precision, patch.precision))
        step_raw["precision"] = patch.precision
    if patch.lora_rank is not None or patch.lora_alpha is not None:
        lora_raw = step_raw.get("lora")
        if not isinstance(lora_raw, dict):
            lora_raw = step.lora.model_dump()
            step_raw["lora"] = lora_raw
        if patch.lora_rank is not None:
            changes.append(
                deps.change("/training/steps/0/lora/rank", step.lora.rank, patch.lora_rank)
            )
            lora_raw["rank"] = patch.lora_rank
        if patch.lora_alpha is not None:
            changes.append(
                deps.change("/training/steps/0/lora/alpha", step.lora.alpha, patch.lora_alpha)
            )
            lora_raw["alpha"] = patch.lora_alpha


def _apply_hyper_and_eff_patch(
    updated_raw: dict[str, Any],
    project: Project,
    patch: VisualConfigPatch,
    changes: list[dict[str, Any]],
    deps: VisualApplyDeps,
) -> None:
    training_raw = updated_raw.setdefault("training", {})
    hyper_raw = training_raw.setdefault("hyperparameters", {})
    for field_name in ("epochs", "lr", "batch_size", "grad_accum", "scheduler", "warmup_ratio"):
        new_val = getattr(patch, field_name)
        if new_val is not None:
            old_val = project.training.hyperparameters.get(field_name)
            changes.append(deps.change(f"/training/hyperparameters/{field_name}", old_val, new_val))
            hyper_raw[field_name] = new_val
    if patch.cutoff_len is not None:
        options_raw = training_raw.setdefault("backend_options", {})
        old_cutoff = project.training.backend_options.get("cutoff_len")
        changes.append(
            deps.change("/training/backend_options/cutoff_len", old_cutoff, patch.cutoff_len)
        )
        options_raw["cutoff_len"] = patch.cutoff_len
    if patch.efficiency is not None:
        eff_raw = training_raw.setdefault("efficiency", {})
        for key, value in patch.efficiency.items():
            if key not in EFFICIENCY_KEYS:
                raise FtwError(f"不支持的效率开关：{key}", code=EXIT_CONFIG)
            if value is not None:
                old_flag = getattr(project.training.efficiency, key)
                changes.append(deps.change(f"/training/efficiency/{key}", old_flag, value))
                eff_raw[key] = value


def _apply_visual_patch(
    raw: dict[str, Any],
    project: Project,
    patch: VisualConfigPatch,
    deps: VisualApplyDeps,
) -> tuple[dict[str, Any], Project, list[dict[str, Any]]]:
    updated_raw = copy.deepcopy(raw)
    changes: list[dict[str, Any]] = []
    _apply_model_and_step_patch(updated_raw, project, patch, changes, deps)
    _apply_hyper_and_eff_patch(updated_raw, project, patch, changes, deps)
    errors = validate_mapping(updated_raw)
    if errors:
        raise FtwError(
            f"配置校验失败：{errors[0].message}",
            code=EXIT_CONFIG,
            hint=f"位置 {errors[0].loc}",
        )
    return updated_raw, Project.model_validate(updated_raw), [c for c in changes if c["changed"]]


def _check_recipe_conflicts(
    project_dir: Path,
    project: Project,
    drift_checker: Callable[[Path], Sequence[dict[str, Any]]] | None,
    deps: VisualApplyDeps,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    recipe_files = frozenset(deps.recipe_relpaths(project))
    states = edits.classify_files(project_dir, project)
    adopted = set(deps.adopted_files(project_dir))
    hand_edited = sorted(
        rel for rel in recipe_files if states.get(rel) in edits.HAND_EDITED_STATES
    )
    adopted_recipes = sorted(rel for rel in recipe_files if rel in adopted)
    raw_drifts = list(drift_checker(project_dir)) if drift_checker is not None else []
    recipe_drifts = [
        entry
        for entry in raw_drifts
        if entry.get("file") in recipe_files
        and (
            entry.get("file") in adopted
            or states.get(str(entry.get("file"))) != edits.FileState.SPEC_AHEAD
        )
    ]
    return hand_edited, adopted_recipes, recipe_drifts


def _clear_sidecars_and_adopted(
    project_dir: Path,
    targets: Collection[str],
    fresh_rendered: Mapping[str, str],
    clear_adopted_fn: Callable[[Path, Collection[str]], None],
) -> None:
    clear_adopted_fn(project_dir, targets)
    refresh_hashes: dict[str, str] = {}
    for rel in targets:
        sidecar = edits.resolve_inside(project_dir, f"{rel}{edits.FTFLOW_NEW_SUFFIX}")
        sidecar.unlink(missing_ok=True)
        body = fresh_rendered.get(rel)
        dest = edits.resolve_inside(project_dir, rel)
        if body is not None and dest.is_file():
            try:
                matches = dest.read_text(encoding="utf-8") == body
            except (OSError, UnicodeDecodeError):
                matches = False
            if matches:
                refresh_hashes[rel] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if refresh_hashes:
        edits.baseline_update(project_dir, refresh_hashes)


def _load_spec_raw_and_model(project_dir: Path) -> tuple[dict[str, Any], Project]:
    spec_path = project_dir / "project.yaml"
    if spec_path.is_symlink():
        raise FtwError("project.yaml 不得为符号链接", code=EXIT_CONFIG)
    if not spec_path.is_file():
        raise FtwError(f"工程不存在：{project_dir.name}", hint="先 ftflow new 创建工程")
    try:
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"读取 project.yaml 失败：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(raw, dict):
        raise FtwError("project.yaml 顶层必须是映射", code=EXIT_CONFIG)
    project, errors = load_project(spec_path)
    if errors:
        raise FtwError(f"工程 Spec 校验不过：{errors[0]}", code=EXIT_CONFIG)
    return raw, project


def _check_mps_and_warnings(
    profile: HardwareProfile | None,
    patch: VisualConfigPatch,
    updated_project: Project,
    deps: VisualApplyDeps,
) -> list[str]:
    if profile is not None and profile.accelerator == "mps" and patch.method == "qlora":
        raise FtwError(
            "MPS（Apple Silicon）不支持 qlora（bitsandbytes 无 MPS 后端）",
            code=EXIT_CONFIG,
            hint="请将微调方式切换为 lora",
        )
    if (
        profile is not None
        and profile.accelerator == "mps"
        and patch.method is None
        and deps.primary_step(updated_project).method == "qlora"
    ):
        return [MPS_QLORA_WARNING]
    return []


def _commit_visual_files(
    ctx: _VisualWriteContext,
    updated_raw: dict[str, Any],
    updated_project: Project,
) -> tuple[dict[str, Any], dict[str, str]]:
    fresh_rendered = ctx.deps.render_files(updated_project)
    recipe_files = sorted(set(ctx.deps.recipe_relpaths(updated_project)))
    files_to_write = {
        "project.yaml": yaml.safe_dump(updated_raw, allow_unicode=True, sort_keys=False),
        **{rel: fresh_rendered[rel] for rel in recipe_files if rel in fresh_rendered},
    }
    reason = (
        "visual config update（覆盖配方手改）"
        if ctx.opts.force_overwrite
        else "visual config update"
    )
    regen_result = edits.apply_regeneration(
        ctx.root,
        ctx.name,
        files_to_write,
        source=edits.EditSource.GUI,
        actor=ctx.opts.actor,
        reason=reason,
        lock_held=True,
        update_baseline=True,
    )
    if regen_result.get("rolled_back"):
        raise FtwError(
            "配置写回校验失败，已整批回滚",
            code=EXIT_VERIFY,
            hint=f"查看校验报告：{regen_result.get('verify_report') or '无'}",
        )
    return regen_result, fresh_rendered


def _drift_after_summary(
    project_dir: Path,
    drift_checker: Callable[[Path], Sequence[dict[str, Any]]] | None,
    recipe_files: Collection[str] = RECIPE_FILES,
) -> dict[str, Any]:
    after_raw = list(drift_checker(project_dir)) if drift_checker is not None else []
    recipe_after = [entry for entry in after_raw if entry.get("file") in recipe_files]
    return {"has_drift": bool(recipe_after), "count": len(recipe_after), "drifts": recipe_after}


def _write_visual_config_locked(ctx: _VisualWriteContext) -> dict[str, Any]:
    if jobs.active_project_jobs(ctx.root, ctx.name):
        raise FtwError(
            f"工程 {ctx.name} 有运行中或排队中的任务，暂不允许修改配置",
            code=EXIT_CONCURRENT,
            hint="等待任务结束或先停止任务再保存配置",
        )
    project_dir = ctx.root / "projects" / ctx.name
    raw, project = _load_spec_raw_and_model(project_dir)
    updated_raw, updated_project, changes = _apply_visual_patch(
        raw, project, ctx.patch, ctx.deps
    )
    warnings = _check_mps_and_warnings(
        ctx.opts.target_profile, ctx.patch, updated_project, ctx.deps
    )
    hand_edited, adopted_recipes, recipe_drifts = _check_recipe_conflicts(
        project_dir, project, ctx.opts.drift_checker, ctx.deps
    )
    if (hand_edited or adopted_recipes or recipe_drifts) and not ctx.opts.force_overwrite:
        raise ConfigDriftConflictError(
            "配方文件存在手改、已采纳或漂移，请确认是否覆盖写入",
            hand_edited_files=hand_edited,
            adopted_files=adopted_recipes,
            drifts=recipe_drifts,
        )
    regen_result, fresh_rendered = _commit_visual_files(ctx, updated_raw, updated_project)
    updated_recipes = frozenset(ctx.deps.recipe_relpaths(updated_project))
    written_recipes = set(regen_result.get("written", [])) & updated_recipes
    cleared_targets = sorted(
        written_recipes
        | (set(hand_edited) | set(adopted_recipes) if ctx.opts.force_overwrite else set())
    )
    _clear_sidecars_and_adopted(
        project_dir, cleared_targets, fresh_rendered, ctx.deps.clear_adopted_files
    )
    return {
        "ok": True,
        "changes": changes,
        "warnings": warnings,
        "edit_id": regen_result.get("edit_id"),
        "overwritten": cleared_targets,
        "drift_after": _drift_after_summary(project_dir, ctx.opts.drift_checker, updated_recipes),
        "spec": updated_project.model_dump(mode="json"),
    }


def apply_visual_config(
    root: Path,
    name: str,
    patch: VisualConfigPatch,
    *,
    options: ApplyConfigOptions | None = None,
    deps: VisualApplyDeps,
) -> dict[str, Any]:
    """在双锁内完成漂移检查与配方原子写回（lock_held=True，零循环依赖）。"""
    if not PROJECT_NAME_PATTERN.fullmatch(name):
        raise FtwError(f"工程名非法：{name}", code=EXIT_CONFIG)
    opts = options or ApplyConfigOptions()
    ctx = _VisualWriteContext(root=root, name=name, patch=patch, opts=opts, deps=deps)
    with locks.acquire(root, (f"{PROJECT_LOCK_PREFIX}{name}", f"edit:{name}")):
        return _write_visual_config_locked(ctx)
