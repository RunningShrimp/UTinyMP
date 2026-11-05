"""工程生成器：把 Project 渲染成可独立运行的目录（G1–G5，见 AGENTS §3.6）。

生成物不 import ftflow；模板只做占位符替换，所有判定都在 core。
`render_files` 是纯函数（不进磁盘），`generate_files` 落新工程，
`plan_regeneration` 只算差异、供 CLI 写 `.ftflow-new`，不覆盖手改。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow import __version__
from ftflow.core.errors import FtwError
from ftflow.core.spec import Project, TrainingStep

TEMPLATE_DIR = Path(__file__).resolve().parents[3] / "templates" / "project"

PIPELINE_PATH = "pipelines/data_pipeline.yaml"
RECIPE_PATH = "recipes/llamafactory_sft.yaml"
TRAIN_RECIPE_PATH = "train/recipe.yaml"
LOCK_PATH = "ftflow.lock"

TEMPLATES = (
    ("README.md.tpl", "README.md"),
    ("requirements.txt.tpl", "requirements.txt"),
    ("launch.sh.tpl", "launch.sh"),
    ("build_data.py.tpl", "build_data.py"),
    ("eval.py.tpl", "eval.py"),
    ("serve/app.py.tpl", "serve/app.py"),
    ("train/train.py.tpl", "train/train.py"),
    ("train/recipe.yaml.tpl", TRAIN_RECIPE_PATH),
    # 同一份配方写两处：train/ 是工程内训练入口，recipes/ 是 sweep 与评测的历史路径。
    ("train/recipe.yaml.tpl", RECIPE_PATH),
    # 蒸馏三件套：教师配置、提示词模板、种子任务（PRD §7 生成物）。
    ("distill/teacher.yaml.tpl", "distill/teacher.yaml"),
    ("distill/prompts/default.yaml.tpl", "distill/prompts/default.yaml"),
    ("distill/tasks/seeds.jsonl.tpl", "distill/tasks/seeds.jsonl"),
)

PLAIN_SCALAR = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-/]*$")

# 蒸馏教师兜底值：Spec 里没写 distill.teacher 时，生成一份可编辑但未启用的默认配置。
# 镜像 runtime/distill.py 的同名默认值（core 不能反向 import runtime，AGENTS §3.1）。
DEFAULT_TEACHER_PROVIDER = "deepseek"
DEFAULT_TEACHER_MODEL = "deepseek-reasoner"
DEFAULT_TEACHER_TIMEOUT_S = 60
DEFAULT_TEACHER_BASE_URLS = {
    "deepseek": "https://api.deepseek.com",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "openai": "https://api.openai.com/v1",
    "vllm": "http://127.0.0.1:8000/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}
DEFAULT_TEACHER_KEY_ENVS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
    "openai": "OPENAI_API_KEY",
}
DEFAULT_TEACHER_PARAMS = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 8192}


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


def _scalar(value: str | int | float | bool) -> str:
    """把标量渲染成 YAML 片段：安全的裸写，其余用双引号（YAML 双引号风格与 JSON 兼容）。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if PLAIN_SCALAR.match(value):
        return value
    return json.dumps(value, ensure_ascii=False)


def recipe_method(method: str) -> tuple[str, int | None]:
    """微调方式 → (finetuning_type, quantization_bit)。

    生成配方与按 --method 覆盖配方副本共用这一条规则，别写两套。
    """
    if method == "full":
        return "full", None
    if method == "qlora":
        return "lora", 4
    return "lora", None


def _recipe_values(project: Project) -> dict[str, str]:
    """把 Spec 的超参与引擎配置翻成配方模板的占位符值。

    引擎私有参数从 backend_options 取；配方结构在模板里，参数在这里，两者不重叠。
    """
    step = _single_step(project)
    hyper = project.training.hyperparameters
    options = project.training.backend_options
    finetuning_type, quantization_bit = recipe_method(step.method)
    extra: list[str] = []
    if quantization_bit is not None:
        extra.append(f"quantization_bit: {quantization_bit}")
    if "max_steps" in options:
        extra.append(f"max_steps: {int(options['max_steps'])}")
    return {
        "RECIPE_MODEL": _scalar(project.model.id),
        "RECIPE_STAGE": _scalar(step.task),
        "RECIPE_CUTOFF_LEN": _scalar(int(options.get("cutoff_len", 1024))),
        "RECIPE_BATCH_SIZE": _scalar(int(hyper.get("batch_size", 1))),
        "RECIPE_GRAD_ACCUM": _scalar(int(hyper.get("grad_accum", 8))),
        "RECIPE_LR": _scalar(float(hyper.get("lr", 1.0e-4))),
        "RECIPE_EPOCHS": _scalar(int(hyper.get("epochs", 1))),
        "RECIPE_FINETUNING_TYPE": _scalar(finetuning_type),
        "RECIPE_EXTRA": "\n".join(extra),
    }


def _yaml_block(data: dict[str, Any], indent: str = "  ") -> str:
    """把 dict 渲染成缩进后的 YAML 片段：给模板里的子键用。"""
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=True, default_flow_style=False)
    return "\n".join(indent + line for line in text.strip("\n").splitlines())


def _distill_values(project: Project) -> dict[str, str]:
    """把 Spec 的 distill 段翻成 teacher.yaml 的占位符值。

    Spec 是唯一事实来源（PRD §3.2 #1）；teacher.yaml 只是它的可编辑副本。
    默认值与 runtime/distill.py 的兜底保持一致——core 不能反向 import runtime
    （AGENTS §3.1），所以这里镜像一份并在两边互相标注。
    """
    teacher = project.distill.teacher
    provider = teacher.provider if teacher else DEFAULT_TEACHER_PROVIDER
    model = teacher.model if teacher else DEFAULT_TEACHER_MODEL
    base_url = (teacher.base_url if teacher and teacher.base_url
                else DEFAULT_TEACHER_BASE_URLS.get(provider, ""))
    api_key_env = teacher.api_key_env if teacher else DEFAULT_TEACHER_KEY_ENVS.get(provider)
    params = dict(teacher.params) if teacher and teacher.params else DEFAULT_TEACHER_PARAMS
    return {
        "TEACHER_PROVIDER": _scalar(provider),
        "TEACHER_MODEL": _scalar(model),
        "TEACHER_BASE_URL": _scalar(base_url),
        "TEACHER_API_KEY_ENV": _scalar(api_key_env or ""),
        "TEACHER_PARAMS": _yaml_block(params),
        "TEACHER_TIMEOUT_S": str(DEFAULT_TEACHER_TIMEOUT_S),
    }


def template_hash() -> str:
    """模板集 hash：templates/project 下所有模板源文件按相对路径排序求 sha256，取前 16 位。

    只覆盖模板源，不覆盖渲染结果：渲染结果随 Spec 变，模板集只随 ftflow 版本变，
    因此这个 hash 能回答「这份工程是不是用当前这版模板生成的」。
    """
    digest = hashlib.sha256()
    for path in sorted(TEMPLATE_DIR.rglob("*")):
        if not path.is_file():
            continue
        digest.update(path.relative_to(TEMPLATE_DIR).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _engine_version(package: str) -> str | None:
    """从 requirements 模板取引擎包钉住的版本；取不到返回 None（由 verify 报出来）。"""
    text = (TEMPLATE_DIR / "requirements.txt.tpl").read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(package)}==([^\s#]+)", text, re.MULTILINE)
    return match.group(1) if match else None


def _single_step(project: Project) -> TrainingStep:
    """取唯一的训练步骤；多段直接报错，不静默只取第一段。

    校验层已经挡住多段（spec._training_errors），这里是绕过校验时的第二道闸。
    """
    if len(project.training.steps) != 1:
        raise FtwError(
            f"生成器只支持单段训练：Spec 里有 {len(project.training.steps)} 段",
            hint="先 ftflow validate 修好 Spec（PRD §15：training.steps 预留）",
        )
    return project.training.steps[0]


def _lock(project: Project) -> dict[str, Any]:
    """ftflow.lock 内容：生成器版本、模板 hash、引擎版本、镜像引用（运行时不读）。"""
    step = _single_step(project)
    return {
        "generator": {"name": "ftflow", "version": __version__},
        "templates": {"hash": template_hash()},
        "engine": {"name": step.backend, "version": _engine_version(step.backend)},
        "runtime": {
            "image": project.runtime.image,
            "image_digest": project.runtime.image_digest,
        },
    }


def locked_engine(project_dir: Path) -> tuple[str, str]:
    """锁文件里钉的引擎名与版本；读不到就返回空串（预检据此跳过比对）。"""
    path = project_dir / LOCK_PATH
    if not path.is_file():
        return "", ""
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return "", ""
    engine = payload.get("engine") if isinstance(payload, dict) else None
    if not isinstance(engine, dict):
        return "", ""
    return str(engine.get("name") or ""), str(engine.get("version") or "")


def render_files(project: Project) -> dict[str, str]:
    """按工程相对路径返回全部生成物内容；不读写磁盘。"""
    values = {
        "NAME": project.metadata.name,
        "VERSION": __version__,
        "GOAL": project.metadata.goal or "",
        **_recipe_values(project),
        **_distill_values(project),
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
    files[LOCK_PATH] = yaml.safe_dump(_lock(project), allow_unicode=True, sort_keys=False)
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


def patch_lock(project_dir: Path, runtime: dict[str, Any]) -> Path | None:
    """同步 ftflow.lock 的 runtime 段（如钉了镜像 digest）。

    锁文件是生成物，但镜像引用是运行事实：钉完 digest 不同步，锁里还写着旧镜像。
    只改 runtime 段，生成器版本与模板 hash 仍归生成器管。
    """
    path = project_dir / LOCK_PATH
    if not path.is_file():
        return None
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(raw, dict):
        return None
    section = raw.get("runtime")
    if not isinstance(section, dict):
        section = {}
        raw["runtime"] = section
    section.update(runtime)
    path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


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
