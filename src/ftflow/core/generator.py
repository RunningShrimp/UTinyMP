"""工程生成器：把 Project 渲染成可独立运行的目录（G1–G5，见 AGENTS §3.6）。

生成物不 import ftflow；模板只做占位符替换，所有判定都在 core。
`render_files` 是纯函数（不进磁盘），`generate_files` 落新工程，
`plan_regeneration` 只算差异、供 CLI 写 `.ftflow-new`，不覆盖手改。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow import __version__
from ftflow.core.errors import FtwError
from ftflow.core.spec import Project

TEMPLATE_DIR = Path(__file__).resolve().parents[3] / "templates" / "project"

TEMPLATES = (
    ("README.md.tpl", "README.md"),
    ("requirements.txt.tpl", "requirements.txt"),
    ("launch.sh.tpl", "launch.sh"),
    ("build_data.py.tpl", "build_data.py"),
    ("eval.py.tpl", "eval.py"),
    ("serve/app.py.tpl", "serve/app.py"),
)

PIPELINE_PATH = "pipelines/data_pipeline.yaml"
RECIPE_PATH = "recipes/llamafactory_sft.yaml"


@dataclass(frozen=True)
class Regeneration:
    """一次重新生成的差异：新增、改动（需人工合并）、未变。"""

    added: dict[str, str]
    changed: dict[str, tuple[str, str]]
    unchanged: tuple[str, ...]


def _render(template: str, values: dict[str, str], name: str) -> str:
    text = template
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise FtwError(f"模板 {name} 残留占位符", hint="检查 render 的键是否齐全")
    return text


def _recipe(project: Project) -> dict[str, Any]:
    """把 Spec 的超参与引擎配置翻成 LLaMA-Factory 配置；引擎私有参数从 backend_options 取。"""
    step = project.training.steps[0]
    hyper = project.training.hyperparameters
    options = project.training.backend_options
    recipe: dict[str, Any] = {
        "model_name_or_path": project.model.id,
        "stage": step.task,
        "do_train": True,
        "dataset_dir": "datasets/validated",
        "dataset": "train",
        "eval_dataset": "valid",
        "cutoff_len": options.get("cutoff_len", 1024),
        "per_device_train_batch_size": hyper.get("batch_size", 1),
        "gradient_accumulation_steps": hyper.get("grad_accum", 8),
        "learning_rate": hyper.get("lr", 1.0e-4),
        "num_train_epochs": hyper.get("epochs", 1),
        "output_dir": "artifacts/adapters",
        "logging_steps": 1,
        "save_steps": 50,
        "finetuning_type": "full" if step.method == "full" else "lora",
    }
    if step.method == "qlora":
        recipe["quantization_bit"] = 4
    if "max_steps" in options:
        recipe["max_steps"] = int(options["max_steps"])
    return recipe


def render_files(project: Project) -> dict[str, str]:
    """按工程相对路径返回全部生成物内容；不读写磁盘。"""
    first = project.training.steps[0]
    values = {
        "NAME": project.metadata.name,
        "MODEL": project.model.id,
        "VERSION": __version__,
        "GOAL": project.metadata.goal or "",
        "METHOD": first.method,
        "TASK": first.task,
        "BACKEND": first.backend,
    }
    files = {
        relative: _render((TEMPLATE_DIR / name).read_text(encoding="utf-8"), values, name)
        for name, relative in TEMPLATES
    }
    pipeline = {
        "apiVersion": "ftflow/v1",
        "kind": "DataPipeline",
        "steps": [{"id": step.id, "with": step.params or {}} for step in project.data.pipeline],
    }
    files[PIPELINE_PATH] = yaml.safe_dump(pipeline, allow_unicode=True, sort_keys=False)
    files[RECIPE_PATH] = yaml.safe_dump(_recipe(project), allow_unicode=True, sort_keys=False)
    return files


def generate_files(target: Path, project: Project) -> list[Path]:
    """写全部生成物；仅用于新建工程，已存在的目录由调用方拒绝。"""
    written: list[Path] = []
    for relative, body in render_files(project).items():
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
        if relative.endswith(".sh"):
            dest.chmod(0o755)
        written.append(dest)
    return written


def plan_regeneration(target: Path, project: Project) -> Regeneration:
    """对比磁盘与当前 Spec 渲染结果；不写文件，供 `ftflow regenerate` 出 diff。"""
    added: dict[str, str] = {}
    changed: dict[str, tuple[str, str]] = {}
    unchanged: list[str] = []
    for relative, fresh in render_files(project).items():
        path = target / relative
        if not path.is_file():
            added[relative] = fresh
            continue
        current = path.read_text(encoding="utf-8")
        if current == fresh:
            unchanged.append(relative)
        else:
            changed[relative] = (current, fresh)
    return Regeneration(added=added, changed=changed, unchanged=tuple(unchanged))
