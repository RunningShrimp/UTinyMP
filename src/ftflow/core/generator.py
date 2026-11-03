"""工程生成器：把 Project 渲染成可独立运行的目录（G1–G5，见 AGENTS §3.6）。

生成物不 import ftflow；模板只做占位符替换，所有判定都在 core。
重新生成时由调用方保证不覆盖用户手改（当前只在新建时调用）。
"""

from __future__ import annotations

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
)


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
    return recipe


def generate_files(target: Path, project: Project) -> list[Path]:
    """写 README / requirements / launch.sh / build_data.py / 管线 / 配方。"""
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

    written: list[Path] = []
    for template_name, relative in TEMPLATES:
        source = TEMPLATE_DIR / template_name
        body = _render(source.read_text(encoding="utf-8"), values, template_name)
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
        if relative.endswith(".sh"):
            dest.chmod(0o755)
        written.append(dest)

    pipeline = {
        "apiVersion": "ftflow/v1",
        "kind": "DataPipeline",
        "steps": [{"id": step.id, "with": step.params or {}} for step in project.data.pipeline],
    }
    pipeline_path = target / "pipelines" / "data_pipeline.yaml"
    pipeline_path.write_text(
        yaml.safe_dump(pipeline, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    written.append(pipeline_path)

    recipe_path = target / "recipes" / "llamafactory_sft.yaml"
    recipe_path.write_text(
        yaml.safe_dump(_recipe(project), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    written.append(recipe_path)
    return written
