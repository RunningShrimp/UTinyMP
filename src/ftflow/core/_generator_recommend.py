"""选型接线、推荐卡读写与主推荐写回 Spec 叶模块（由 `generator.py` 拆出）。

约束：
- 严格无环：本模块不得反向 import `generator.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
- 通过 `RecommendApplyDeps` 动态注入 `render_files` 等回调，确保测试 monkeypatch 透传。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import edits
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.hardware import HardwareProfile
from ftflow.core.profile import PROFILE_PATH
from ftflow.core.registry import TRAIN_FILE
from ftflow.core.selector import (
    DEFAULT_BACKEND,
    Choice,
    Recommendation,
    SelectorBrief,
    recommend,
)
from ftflow.core.spec import (
    SUPPORTED_TASKS,
    Project,
    TrainingStep,
    load_project,
    patch_spec,
)

# 推荐卡落盘目录（03-selector §5：卡片与冲突 warning 落 state/recommend/）。
RECOMMEND_DIR = Path("state") / "recommend"


@dataclass(frozen=True)
class RecommendApplyDeps:
    """注入 generator 的主步骤解析、渲染与配方路径依赖，兼容 monkeypatch。"""

    primary_step: Callable[[Project], TrainingStep]
    adopted_files: Callable[[Path], Collection[str]]
    render_files: Callable[[Project], dict[str, str]]
    recipe_relpaths: Callable[[Project], tuple[str, ...]]


def _count_lines(path: Path) -> int | None:
    """按字节块数行；末行没有换行符也算一行。读不了返回 None，不猜。"""
    try:
        lines = 0
        last = b"\n"
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                lines += chunk.count(b"\n")
                last = chunk[-1:]
        return lines + (0 if last == b"\n" else 1)
    except OSError:
        return None


def _profile_p95_tokens(project_dir: Path) -> int | None:
    """画像里各字段 token p95 之和（p95_tokens 的构造口径）。"""
    path = project_dir / PROFILE_PATH
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    fields = payload.get("fields") if isinstance(payload, dict) else None
    if not isinstance(fields, list) or not fields:
        return None
    total = 0
    for field in fields:
        tokens = field.get("tokens") if isinstance(field, dict) else None
        p95 = tokens.get("p95") if isinstance(tokens, dict) else None
        if not isinstance(p95, int) or p95 < 0:
            return None
        total += p95
    return total


def _sample_count(project_dir: Path) -> int | None:
    """sample_count 口径：validated/train.jsonl 优先，回退画像源行数，缺失返回 None。"""
    rows = _count_lines(project_dir / TRAIN_FILE)
    if rows is not None:
        return rows
    path = project_dir / PROFILE_PATH
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    rows = payload.get("rows") if isinstance(payload, dict) else None
    return rows if isinstance(rows, int) and rows >= 0 else None


def project_sample_count(project_dir: Path) -> int | None:
    """公开读取工程样本数（优先 validated/train.jsonl，回退画像源行数）。"""
    return _sample_count(project_dir)


def selector_brief(
    project: Project,
    project_dir: Path,
    *,
    primary_step: Callable[[Project], TrainingStep],
) -> SelectorBrief:
    """工程 Spec + 数据事实 → SelectorBrief（api/cli 共用的简报构造口径）。"""
    step = primary_step(project)
    brief = project.task.brief
    return SelectorBrief(
        task=step.task,
        sample_count=_sample_count(project_dir),
        p95_tokens=_profile_p95_tokens(project_dir),
        goal=(brief.goal if brief and brief.goal else None) or project.metadata.goal,
        code_heavy=False,
        backend=step.backend,
    )


def project_recommendation(
    project_dir: Path,
    profile: HardwareProfile,
    *,
    primary_step: Callable[[Project], TrainingStep],
) -> Recommendation:
    """工程目录 + 硬件画像 → 推荐（task 不在 SUPPORTED_TASKS 时仍返回 unsupported 行）。"""
    path = project_dir / "project.yaml"
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"读取 project.yaml 失败：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(raw, dict):
        raise FtwError("project.yaml 顶层必须是映射", code=EXIT_CONFIG)
    training = raw.get("training")
    steps = training.get("steps") if isinstance(training, dict) else None
    head: dict[str, Any] = {}
    if isinstance(steps, list) and steps and isinstance(steps[0], dict):
        head = steps[0]
    task = head.get("task")
    if isinstance(task, str) and task not in SUPPORTED_TASKS:
        backend = head.get("backend")
        return recommend(
            SelectorBrief(
                task=task,
                backend=backend if isinstance(backend, str) else DEFAULT_BACKEND,
            ),
            profile,
        )
    project, errors = load_project(path)
    if errors:
        raise FtwError(
            f"工程 Spec 校验不过：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先 ftflow validate <name>",
        )
    return recommend(selector_brief(project, project_dir, primary_step=primary_step), profile)


def recommend_target(project_dir: Path, requested: str | None) -> str:
    """选型目标解析口径：显式请求优先，否则 Spec training.target，再退 local。"""
    if requested:
        return requested
    project, errors = load_project(project_dir / "project.yaml")
    if errors or project.training.target is None:
        return "local"
    return project.training.target


def recommend_card_path(root: Path, name: str) -> Path:
    """推荐卡落盘位置：state/recommend/<project>.json。名字只允许工程名字符集。"""
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,39}", name):
        raise FtwError(f"工程名非法：{name}", code=EXIT_CONFIG)
    return root / RECOMMEND_DIR / f"{name}.json"


def save_recommend_card(root: Path, name: str, payload: dict[str, Any]) -> Path:
    """推荐卡落盘（03-selector §5：卡片与冲突 warning 都要可回看）。目录不存在就建。"""
    path = recommend_card_path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _change(loc: str, old: Any, new: Any) -> dict[str, Any]:
    return {"loc": loc, "old": old, "new": new, "changed": old != new}


def _build_recommended_step(
    step: TrainingStep, choice: Choice
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    hyper = choice.hyperparams
    changes = [
        _change("/training/steps/0/precision", step.precision, choice.precision),
        _change("/training/steps/0/method", step.method, choice.method),
    ]
    new_step: dict[str, Any] = {
        "task": step.task,
        "method": choice.method,
        "backend": step.backend,
        "precision": choice.precision,
    }
    if step.quant_scheme != "none":
        new_step["quant_scheme"] = step.quant_scheme
    if step.dpo is not None:
        new_step["dpo"] = step.dpo.model_dump()
    if step.grpo is not None:
        new_step["grpo"] = step.grpo.model_dump()
    if hyper.rank is not None:
        new_step["lora"] = {
            "rank": hyper.rank,
            "alpha": hyper.alpha,
            "target_modules": "all_linear",
        }
        changes.extend(
            [
                _change("/training/steps/0/lora/rank", step.lora.rank, hyper.rank),
                _change("/training/steps/0/lora/alpha", step.lora.alpha, hyper.alpha),
                _change(
                    "/training/steps/0/lora/target_modules",
                    step.lora.target_modules,
                    "all_linear",
                ),
            ]
        )
    return new_step, changes


def _build_step_and_changes(
    project: Project, step: TrainingStep, choice: Choice, target: str
) -> tuple[dict[str, Any], dict[str, bool], dict[str, Any], list[dict[str, Any]]]:
    hyper = choice.hyperparams
    new_step, step_changes = _build_recommended_step(step, choice)
    changes = [_change("/model/id", project.model.id, choice.model), *step_changes]
    training = project.training
    efficiency = {
        "liger": hyper.efficiency.liger,
        "flash_attn": hyper.efficiency.flash_attn,
        "packing": hyper.efficiency.packing,
        "offload_optimizer": hyper.efficiency.offload_optimizer,
    }
    for key, flag_value in efficiency.items():
        changes.append(
            _change(
                f"/training/efficiency/{key}",
                getattr(training.efficiency, key),
                flag_value,
            )
        )
    changes.append(_change("/training/target", training.target, target))
    recommended_hyper = {
        "lr": hyper.lr,
        "epochs": hyper.epochs,
        "batch_size": hyper.bs,
        "grad_accum": hyper.grad_accum,
        "scheduler": hyper.scheduler,
        "warmup_ratio": hyper.warmup_ratio,
    }
    for key, hyper_value in recommended_hyper.items():
        changes.append(
            _change(
                f"/training/hyperparameters/{key}",
                training.hyperparameters.get(key),
                hyper_value,
            )
        )
    changes.append(
        _change(
            "/training/backend_options/cutoff_len",
            training.backend_options.get("cutoff_len"),
            hyper.cutoff_len,
        )
    )
    return new_step, efficiency, recommended_hyper, changes


def _sync_unmodified_recipes(
    project_dir: Path,
    path: Path,
    states: Mapping[str, str],
    adopted: set[str],
    deps: RecommendApplyDeps,
) -> None:
    updated_project, updated_errors = load_project(path)
    if updated_errors:
        return
    rendered = deps.render_files(updated_project)
    fresh_baselines: dict[str, str] = {}
    for relative in deps.recipe_relpaths(updated_project):
        if relative in adopted or states.get(relative) in edits.HAND_EDITED_STATES:
            continue
        body = rendered.get(relative)
        if body is None:
            continue
        dest = project_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
        fresh_baselines[relative] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if fresh_baselines:
        edits.baseline_update(project_dir, fresh_baselines)


def apply_recommendation(
    project_dir: Path,
    choice: Choice,
    target: str,
    *,
    deps: RecommendApplyDeps,
) -> dict[str, Any]:
    """把主推荐写进 Spec（api/cli 共用的唯一写入路径），返回 JSON Pointer diff。"""
    path = project_dir / "project.yaml"
    project, errors = load_project(path)
    if errors:
        raise FtwError(
            f"工程 Spec 校验不过：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先 ftflow validate <name>",
        )
    step = deps.primary_step(project)
    new_step, efficiency, recommended_hyper, changes = _build_step_and_changes(
        project, step, choice, target
    )
    states = edits.classify_files(project_dir, project)
    adopted = set(deps.adopted_files(project_dir))
    trailing_steps = [
        trailing.model_dump(exclude_none=True) for trailing in project.training.steps[1:]
    ]
    training = project.training
    patch_spec(
        project_dir,
        {
            "model": {**project.model.model_dump(), "id": choice.model},
            "training": {
                "steps": [new_step, *trailing_steps],
                "efficiency": efficiency,
                "target": target,
                "hyperparameters": {**training.hyperparameters, **recommended_hyper},
                "backend_options": {
                    **training.backend_options,
                    "cutoff_len": choice.hyperparams.cutoff_len,
                },
            },
        },
    )
    _sync_unmodified_recipes(project_dir, path, states, adopted, deps)
    return {
        "path": "project.yaml",
        "changes": [change for change in changes if change["changed"]],
    }
