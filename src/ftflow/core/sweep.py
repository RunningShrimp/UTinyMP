"""M4：sweep —— 固定 Spec，换模型或配方跑多组，失败不阻塞，重跑跳过成功组合。

每组一个 experiments/sweeps/<key>/exp-<NNN>/：recipe.yaml（改 model 与 output_dir）、
train.log、result.json、adapter/。组合键由 models+recipes 内容算 sha256 前 8 位。

两处隔离（别让结果串味）：
- 目录放在 experiments/sweeps/<key>/ 下，不与正常训练的 experiments/exp-<NNN>/ 撞号；
- 跳过与否看「模型 + 配方」是否与当前组合一致，只看槽位编号会把别的模型的结果当自己的。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow.adapters import llamafactory
from ftflow.core.errors import FtwError

BASE_RECIPE = "recipes/llamafactory_sft.yaml"
SWEEPS_DIR = "experiments/sweeps"
RESULT_FILE = "result.json"
REPORT_FILE = "report.md"


@dataclass
class Combo:
    index: int
    model: str
    recipe: str
    exp_id: str
    exp_dir: Path


def _split(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise FtwError("sweep 需要至少一个 model 与一个 recipe", hint="--models A,B --recipes r1")
    return items


def sweep_key(models: list[str], recipes: list[str]) -> str:
    raw = json.dumps({"models": models, "recipes": recipes}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:8]


def plan(project_dir: Path, models: list[str], recipes: list[str]) -> list[Combo]:
    """列出组合；每个组合的目录挂在自己的 sweep 键下，与正常训练不共用目录。"""
    for name in recipes:
        if not (project_dir / "recipes" / f"{name}.yaml").is_file():
            available = sorted(p.stem for p in (project_dir / "recipes").glob("*.yaml"))
            raise FtwError(
                f"配方不存在：{name}", hint=f"可用配方：{', '.join(available) or '无'}"
            )
    key = sweep_key(models, recipes)
    combos: list[Combo] = []
    index = 0
    for model in models:
        for recipe in recipes:
            index += 1
            exp_id = f"exp-{index:03d}"
            exp_dir = project_dir / SWEEPS_DIR / key / exp_id
            combos.append(Combo(index, model, recipe, exp_id, exp_dir))
    return combos


def _write_recipe(project_dir: Path, combo: Combo) -> Path:
    source = project_dir / "recipes" / f"{combo.recipe}.yaml"
    recipe = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    recipe["model_name_or_path"] = combo.model
    recipe["output_dir"] = str(combo.exp_dir.relative_to(project_dir) / "adapter")
    target = combo.exp_dir / "recipe.yaml"
    target.write_text(yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return target


def _train_loss(combo: Combo) -> float | None:
    path = combo.exp_dir / "adapter" / "train_results.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("train_loss")
    except (OSError, json.JSONDecodeError):
        return None
    return round(float(value), 4) if value is not None else None


def short_model(model: str) -> str:
    """表里只显示可辨认的名字：.../snapshots/<rev> 取仓库名，其他绝对路径取目录名。"""
    path = Path(model)
    if path.name in {"master", "main"} and path.parent.name == "snapshots":
        return path.parent.parent.name
    return path.name if path.is_absolute() else model


def _same_combo(previous: dict[str, Any], combo: Combo) -> bool:
    """是不是同一个组合：模型与配方都要对得上，槽位编号不算。"""
    return previous.get("model") == combo.model and previous.get("recipe") == combo.recipe


def _read_result(path: Path) -> dict[str, Any]:
    """读上次的 result.json；坏文件当没有，不让审计式检查崩掉。"""
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def render_report(summary: dict[str, Any]) -> str:
    combos = summary["combos"]
    best = min(
        (c for c in combos if c["status"] == "succeeded" and c.get("train_loss") is not None),
        key=lambda c: c["train_loss"],
        default=None,
    )
    lines = [
        f"# sweep 对比：{summary['key']}",
        "",
        f"- 模型：{', '.join(summary['models'])}；配方：{', '.join(summary['recipes'])}",
        f"- 完成：{summary['succeeded']}/{len(combos)}；失败 {summary['failed']}",
        "",
        "| 实验 | 模型 | 配方 | 状态 | 耗时(s) | train_loss | 推荐 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for combo in combos:
        loss = f"{combo['train_loss']:.4f}" if combo.get("train_loss") is not None else "n/a"
        mark = "是" if best is not None and combo["exp_id"] == best["exp_id"] else ""
        lines.append(
            f"| {combo['exp_id']} | {short_model(combo['model'])} | {combo['recipe']} | "
            f"{combo['status']} | {combo['duration_s']:.1f} | {loss} | {mark} |"
        )
    if best is not None:
        lines += [
            "",
            f"结论：{best['exp_id']}（{short_model(best['model'])} + {best['recipe']}）"
            "train_loss 最低。",
        ]
    else:
        lines += ["", "结论：没有成功的组合，先看各自 train.log。"]
    return "\n".join(lines) + "\n"


def run(
    root: Path,
    project_dir: Path,
    models_value: str,
    recipes_value: str,
    fail_fast: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    models, recipes = _split(models_value), _split(recipes_value)
    combos = plan(project_dir, models, recipes)
    key = sweep_key(models, recipes)
    sweep_dir = project_dir / SWEEPS_DIR / key
    sweep_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for combo in combos:
        combo.exp_dir.mkdir(parents=True, exist_ok=True)
        result_path = combo.exp_dir / RESULT_FILE
        previous = _read_result(result_path)
        if previous.get("status") == "succeeded" and _same_combo(previous, combo):
            log(f"{combo.exp_id}  跳过（已完成）")
            records.append(previous)
            continue
        recipe_file = _write_recipe(project_dir, combo)
        started = time.time()
        with (combo.exp_dir / "train.log").open("w", encoding="utf-8") as handle:
            handle.write(f"model={combo.model}\nrecipe={combo.recipe}\n")
            handle.flush()
            completed = subprocess.run(
                [llamafactory.binary(), "train", str(recipe_file)],
                cwd=project_dir,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        duration = round(time.time() - started, 1)
        record = {
            "exp_id": combo.exp_id,
            "model": combo.model,
            "recipe": combo.recipe,
            "status": "succeeded" if completed.returncode == 0 else "failed",
            "exit_code": completed.returncode,
            "duration_s": duration,
            "train_loss": _train_loss(combo),
        }
        result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append(record)
        log(f"{combo.exp_id}  {combo.model} + {combo.recipe}  {record['status']}  {duration}s")
        if record["status"] == "failed" and fail_fast:
            log("--fail-fast：停止剩余组合")
            break

    summary = {
        "key": key,
        "models": models,
        "recipes": recipes,
        "combos": records,
        "succeeded": sum(1 for record in records if record["status"] == "succeeded"),
        "failed": sum(1 for record in records if record["status"] == "failed"),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (sweep_dir / "sweep.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (sweep_dir / REPORT_FILE).write_text(render_report(summary), encoding="utf-8")
    return summary


def load_summary(project_dir: Path, key: str) -> dict[str, Any]:
    path = project_dir / SWEEPS_DIR / key / "sweep.json"
    if not path.is_file():
        raise FtwError(f"sweep 不存在：{key}", hint="先跑 ftflow sweep <name>")
    return json.loads(path.read_text(encoding="utf-8"))
