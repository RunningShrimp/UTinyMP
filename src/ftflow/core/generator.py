"""工程生成器：把 Project 渲染成可独立运行的目录（G1–G5，见 AGENTS §3.6）。

生成物不 import ftflow；模板只做占位符替换，所有判定都在 core。
`render_files` 是纯函数（不进磁盘），`generate_files` 落新工程（落盘即记
edits 基线，ADR-0017 §2），`plan_regeneration` 只算差异、供 CLI/API 写
`.ftflow-new`，不覆盖手改；裁决走 `resolve_regeneration`（accept_new 覆盖
+ 更新基线 / keep_mine 标 adopted 退出模板追踪）。

本模块还承载 11a 选型接线（03-selector §4 三入口一致性）：推荐值 → Spec 字段
的映射与写入只有一份（`apply_recommendation`），GET /recommend 与 `ftflow select`
都调它——api/cli 是组合根，组合胶水不各写一套（AGENTS §3.2 #2、§4 #8）。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow import __version__
from ftflow.core import edits, jobs, locks, models, ports
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_VERIFY,
    FtwError,
)
from ftflow.core.hardware import HardwareProfile
from ftflow.core.paths import (
    LOCK_PATH,
    PIPELINE_PATH,
    PROJECT_NAME_PATTERN,
    RECIPE_PATH,
    TEMP_PROJECT_PREFIX,
    TEMPLATE_DIR,
    TRAIN_RECIPE_PATH,
    template_hash,
)
from ftflow.core.paths import TEACHER_PATH as TEACHER_PATH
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
    MAX_TRAINING_STEPS,
    SUPPORTED_TASKS,
    Project,
    TrackingSpec,
    TrainingStep,
    load_project,
    patch_spec,
    validate_mapping,
)

PIPELINE_STEPS_PATH = "recipes/pipeline_steps.yaml"

# Spec → 配方键的直拷映射（ADR-0017 §5）：11c 漂移检测（core/drift.py）与改参数
# 路由（agent/code_proposals.py）共用这一份，别再各写一张表。只收「值原样进配方」
# 的键；method→finetuning_type/quantization_bit 是派生关系不是拷贝，走
# recipe_method（唯一映射函数），不进本表。双 recipe（train/ + recipes/）同源键
# 都按本表映射（#15 裁决：不收敛，drift 两处同报）。
SPEC_PARAM_MAP: dict[str, str] = {
    "/model/id": "model_name_or_path",
    "/training/steps/0/task": "stage",
    "/training/hyperparameters/epochs": "num_train_epochs",
    "/training/hyperparameters/lr": "learning_rate",
    "/training/hyperparameters/batch_size": "per_device_train_batch_size",
    "/training/hyperparameters/grad_accum": "gradient_accumulation_steps",
    "/training/hyperparameters/scheduler": "lr_scheduler_type",
    "/training/hyperparameters/warmup_ratio": "warmup_ratio",
    "/training/backend_options/cutoff_len": "cutoff_len",
}

TEMPLATES = (
    ("README.md.tpl", "README.md"),
    ("requirements.txt.tpl", "requirements.txt"),
    ("launch.sh.tpl", "launch.sh"),
    ("launch.py.tpl", "launch.py"),
    ("build_data.py.tpl", "build_data.py"),
    ("_runtime.py.tpl", "_runtime.py"),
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
DEFAULT_TEACHER_MODEL = "deepseek-v4-flash"
DEFAULT_TEACHER_TIMEOUT_S = 60
DEFAULT_TEACHER_BASE_URLS = {
    "deepseek": "https://api.deepseek.com",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "vllm": "http://127.0.0.1:8000/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}
DEFAULT_TEACHER_KEY_ENVS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
DEFAULT_TEACHER_PARAMS = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 8192}

# LoRA 挂载点的展开表（efficient-training §3.2：全线性层挂载追平全参效果）。
# 模块名是基座侧的线性层命名（LLaMA/Qwen 同构），不是引擎名。
TARGET_MODULES: dict[str, tuple[str, ...]] = {
    "all_linear": (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ),
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
}


@dataclass(frozen=True)
class Regeneration:
    """一次重新生成的差异：新增、改动（需人工合并）、未变、已采纳。

    adopted 是 keep_mine 采纳的文件（ADR-0017 §4）：已退出模板追踪，此后
    plan_regeneration 不再把它列进 changed，只在 adopted 里点名。
    """

    added: dict[str, str]
    changed: dict[str, tuple[str, str]]
    unchanged: tuple[str, ...]
    adopted: tuple[str, ...] = ()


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


def _tracking_recipe_lines(tracking: TrackingSpec) -> list[str]:
    """实验追踪配置 → 配方附加行；provider=none 返回空列表以保持旧工程零漂移。"""
    if tracking.provider == "none":
        return []
    if tracking.provider == "swanlab":
        lines = ["use_swanlab: true"]
        if tracking.project:
            # 始终加双引号，避免 "123"/"1.0"/"true"/"null" 被 YAML 解析成非字符串。
            lines.append(f"swanlab_project: {json.dumps(tracking.project, ensure_ascii=False)}")
        if tracking.mode == "local":
            lines.append("swanlab_mode: local")
        return lines
    if tracking.provider == "trackio":
        lines = ["report_to: trackio"]
        if tracking.project:
            lines.append(f"run_name: {json.dumps(tracking.project, ensure_ascii=False)}")
        return lines
    if tracking.provider == "mlflow":
        return ["report_to: mlflow"]
    if tracking.provider == "wandb":
        return ["report_to: wandb"]
    return []


def _recipe_extra_lines(
    project: Project, step: TrainingStep, finetuning_type: str, quantization_bit: int | None
) -> list[str]:
    """拼装量化、精度、LoRA、效率开关、调度器与追踪的配方附加行。"""
    hyper, options = project.training.hyperparameters, project.training.backend_options
    efficiency = project.training.efficiency
    extra: list[str] = []
    if quantization_bit is not None:
        extra.append(f"quantization_bit: {quantization_bit}")
    if step.precision in ("bf16", "fp16"):
        extra.append(f"{step.precision}: true")
    if finetuning_type == "lora":
        # 远端真机实测（2026-11-16 gpu198）：参数名是 lora_target，lora_target_modules
        # 会被 HfArgumentParser 拒收（exit 9）；`all` 表示全部线性层。
        mods = step.lora.target_modules
        target = "all" if mods == "all_linear" else ", ".join(TARGET_MODULES[mods])
        extra.extend([
            f"lora_rank: {step.lora.rank}",
            f"lora_alpha: {step.lora.alpha}",
            f"lora_target: {target}",
        ])
    if efficiency.liger:
        extra.append("enable_liger_kernel: true")
    if efficiency.flash_attn:
        extra.append("flash_attn: fa2")
    if efficiency.packing:
        extra.extend(["packing: true", "neat_packing: true"])
    if efficiency.offload_optimizer and finetuning_type == "full":
        extra.append("optim: adamw_8bit")
    if "max_steps" in options:
        extra.append(f"max_steps: {int(options['max_steps'])}")
    if hyper.get("scheduler") is not None:
        extra.append(f"lr_scheduler_type: {_scalar(str(hyper['scheduler']))}")
    if hyper.get("warmup_ratio") is not None:
        extra.append(f"warmup_ratio: {_scalar(float(hyper['warmup_ratio']))}")
    extra.extend(_tracking_recipe_lines(project.training.tracking))
    return extra


def _recipe_values(project: Project) -> dict[str, str]:
    """把 Spec 的超参与引擎配置翻成配方模板的占位符值。

    引擎私有参数从 backend_options 取；配方结构在模板里，参数在这里，两者不重叠。
    11a 选型字段（03-selector §4）也在这里进配方：
    - precision → bf16/fp16 二选一互斥；None = 引擎默认，不写；
    - lora.rank/alpha/target_modules → lora_rank/lora_alpha/lora_target
      （仅 finetuning_type=lora 时有效，全参不挂 adapter）；
    - efficiency → true 才进配方，false/None = 引擎默认；adamw_8bit 仅全参
      （LoRA 的优化器状态不在基座权重上，8bit 化无意义）；
    - training.target 不进配方（选型依据字段，供 `ftflow select` 复用）；
    - scheduler/warmup_ratio 仅在 hyperparameters 中显式存在且非 None 时写入，
      避免旧工程产生误报漂移。
    """
    step = _primary_step(project)
    hyper = project.training.hyperparameters
    options = project.training.backend_options
    finetuning_type, quantization_bit = recipe_method(step.method)
    extra = _recipe_extra_lines(project, step, finetuning_type, quantization_bit)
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
    api_key_env = (teacher.api_key_env if teacher and teacher.api_key_env
                   else DEFAULT_TEACHER_KEY_ENVS.get(provider))
    params = dict(teacher.params) if teacher and teacher.params else DEFAULT_TEACHER_PARAMS
    return {
        "TEACHER_PROVIDER": _scalar(provider),
        "TEACHER_MODEL": _scalar(model),
        "TEACHER_BASE_URL": _scalar(base_url),
        "TEACHER_API_KEY_ENV": _scalar(api_key_env or ""),
        "TEACHER_PARAMS": _yaml_block(params),
        "TEACHER_TIMEOUT_S": str(DEFAULT_TEACHER_TIMEOUT_S),
    }


def _primary_step(project: Project) -> TrainingStep:
    """取主训练步骤（steps[0]）；校验 1 <= len(steps) <= MAX_TRAINING_STEPS。

    校验层已经挡住空序列与超限步骤（spec._training_errors），这里是绕过校验时的第二道闸。
    """
    count = len(project.training.steps)
    if count < 1 or count > MAX_TRAINING_STEPS:
        raise FtwError(
            f"生成器仅支持 1–{MAX_TRAINING_STEPS} 段训练：Spec 里有 {count} 段",
            code=EXIT_CONFIG,
            hint="先 ftflow validate 修好 Spec",
        )
    return project.training.steps[0]


def _render_pipeline_steps(steps: Sequence[TrainingStep]) -> str:
    """渲染多阶段顺序训练清单（仅 len(steps) > 1 时调用，单步工程零漂移）。"""
    rows: list[dict[str, Any]] = []
    for index, step in enumerate(steps, start=1):
        entry: dict[str, Any] = {
            "step": index,
            "task": step.task,
            "method": step.method,
            "backend": step.backend,
            "quant_scheme": step.quant_scheme,
        }
        if step.dpo is not None:
            entry["dpo"] = step.dpo.model_dump()
        if step.grpo is not None:
            entry["grpo"] = step.grpo.model_dump()
        rows.append(entry)
    payload = {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingPipelineSteps",
        "steps": rows,
    }
    return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)


def _standalone_spec(project: Project) -> tuple[Any, ports.StandaloneTrainSpec]:
    """通过端口读取主训练后端的独立工程规格；core 层保持零引擎字面量。"""
    step = _primary_step(project)
    adapter = ports.get_engine_adapter(step.backend)
    spec_fn = getattr(adapter, "standalone_train_spec", None)
    if not callable(spec_fn):
        raise FtwError(
            f"引擎适配器 {step.backend} 未实现 standalone_train_spec",
            code=EXIT_CONFIG,
            hint="请升级或补全该引擎适配器的独立工程生成接口",
        )
    return adapter, spec_fn(task=step.task, modality=project.model.modality)


def _recipe_relpaths(project: Project) -> tuple[str, ...]:
    """返回当前工程主后端生效的配方相对路径集合（去重，零引擎字面量）。"""
    _, train_spec = _standalone_spec(project)
    return tuple(dict.fromkeys((TRAIN_RECIPE_PATH, train_spec.recipe_relpath)))


def _train_script_values(train_spec: ports.StandaloneTrainSpec) -> dict[str, str]:
    return {
        "TRAIN_ENGINE_BIN": repr(train_spec.binary),
        "TRAIN_ENGINE_ENV": repr(train_spec.env_vars),
        "TRAIN_SUBCMD": repr(train_spec.train_subcmd),
        "TRAIN_ENGINE_LABEL": repr(train_spec.engine_label),
        "TRAIN_REQUIREMENTS": "\n".join(train_spec.train_requirements),
    }


def _lock(
    project: Project, train_spec: ports.StandaloneTrainSpec | None = None
) -> dict[str, Any]:
    """ftflow.lock 内容：生成器版本、模板 hash、引擎版本、镜像引用（运行时不读）。"""
    step = _primary_step(project)
    if train_spec is None:
        _, train_spec = _standalone_spec(project)
    engine_entry: dict[str, Any] = {
        "name": step.backend,
        "version": train_spec.engine_version,
    }
    if train_spec.engine_package != step.backend:
        engine_entry["package"] = train_spec.engine_package
    return {
        "generator": {"name": "ftflow", "version": __version__},
        "templates": {"hash": template_hash()},
        "engine": engine_entry,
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
    adapter, train_spec = _standalone_spec(project)
    values = {
        "NAME": project.metadata.name,
        "VERSION": __version__,
        "GOAL": project.metadata.goal or "",
        **_recipe_values(project),
        **_distill_values(project),
        **_train_script_values(train_spec),
    }
    raw_renderer = getattr(adapter, "render_standalone_recipe", None)
    recipe_renderer = (
        raw_renderer
        if callable(raw_renderer) and train_spec.recipe_relpath != RECIPE_PATH
        else None
    )
    files: dict[str, str] = {}
    for name, relative in TEMPLATES:
        if recipe_renderer is not None and relative in (TRAIN_RECIPE_PATH, RECIPE_PATH):
            continue
        files[relative] = _render((TEMPLATE_DIR / name).read_text(encoding="utf-8"), values, name)
    if recipe_renderer is not None:
        rendered_recipe = str(recipe_renderer(project.model_dump()))
        files[TRAIN_RECIPE_PATH] = rendered_recipe
        files[train_spec.recipe_relpath] = rendered_recipe
    pipeline = {
        "apiVersion": "ftflow/v1",
        "kind": "DataPipeline",
        "steps": [{"id": step.id, "with": step.params or {}} for step in project.data.pipeline],
    }
    files[PIPELINE_PATH] = yaml.safe_dump(pipeline, allow_unicode=True, sort_keys=False)
    files[LOCK_PATH] = yaml.safe_dump(
        _lock(project, train_spec), allow_unicode=True, sort_keys=False
    )
    if len(project.training.steps) > 1:
        files[PIPELINE_STEPS_PATH] = _render_pipeline_steps(project.training.steps)
    return files


def generate_files(target: Path, project: Project) -> list[Path]:
    """写全部生成物；仅用于新建工程，已存在的目录由调用方拒绝。

    落盘即记 edits 基线（11c 接线 / ADR-0017 §2）。edits.baseline_init 按
    目录名落点，而 new_project 先在临时目录生成再改名——临时目录态下把基线
    搬到正式工程名下，改名后 edits_home 才找得到。
    """
    written: list[Path] = []
    for relative, body in render_files(project).items():
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
        if relative.endswith(".sh"):
            dest.chmod(0o755)
        written.append(dest)
    baseline = edits.baseline_init(target)
    if target.name.startswith(TEMP_PROJECT_PREFIX) and target.name != project.metadata.name:
        canonical = baseline.parent.parent / project.metadata.name / baseline.name
        canonical.parent.mkdir(parents=True, exist_ok=True)
        baseline.replace(canonical)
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
    """对比磁盘与当前 Spec 渲染结果；不写文件，供 `ftflow regenerate` 出 diff。

    adopted（keep_mine 采纳）的文件退出模板追踪（ADR-0017 §4）：不进 changed，
    单列在 adopted 里供 UI 点名。
    """
    adopted = set(adopted_files(target))
    added: dict[str, str] = {}
    changed: dict[str, tuple[str, str]] = {}
    unchanged: list[str] = []
    for relative, fresh in render_files(project).items():
        if relative in adopted:
            continue
        path = target / relative
        if not path.is_file():
            added[relative] = fresh
            continue
        current = path.read_text(encoding="utf-8")
        if current == fresh:
            unchanged.append(relative)
        else:
            changed[relative] = (current, fresh)
    return Regeneration(
        added=added,
        changed=changed,
        unchanged=tuple(unchanged),
        adopted=tuple(sorted(adopted)),
    )


# ---------------------------------------------------------------- 修改回路接线（11c）
#
# ADR-0017 §4：生成/再生成落盘处挂基线；再生成差异的逐文件裁决（accept_new /
# keep_mine）在生成器收口，CLI 与 POST /regenerate 共用同一口径。edits 反向
# import generator（render_files），本节的 edits 一律函数内导入，避免模块级环。

REGEN_ACCEPT_NEW = "accept_new"
REGEN_KEEP_MINE = "keep_mine"


def adopted_files(project_dir: Path) -> tuple[str, ...]:
    """keep_mine 采纳（退出模板追踪）的文件清单；无基线或无记录返回空。

    adopted 集合存在 edits 的 baseline.json 里（加 "adopted" 键）：
    baseline_update 只动 files 键、原样保留其余键，两个写入方互不踩。
    """
    rows = _baseline_payload(project_dir).get("adopted")
    if not isinstance(rows, list):
        return ()
    return tuple(sorted({str(row) for row in rows}))


def _baseline_payload(project_dir: Path) -> dict[str, Any]:
    path = edits.baseline_path(project_dir)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _adopt_files(project_dir: Path, files: list[str]) -> None:
    """把文件写进 baseline.json 的 adopted 键（其余键原样保留）。"""
    payload = _baseline_payload(project_dir)
    rows = payload.get("adopted")
    known = {str(row) for row in rows} if isinstance(rows, list) else set()
    payload["adopted"] = sorted(known | set(files))
    payload.setdefault(
        "generated_at", datetime.now().astimezone().isoformat(timespec="seconds")
    )
    path = edits.baseline_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def clear_adopted_files(project_dir: Path, files: Collection[str]) -> None:
    """从 baseline.json 的 adopted 集合移除指定文件（其余键原样保留）。"""
    if not files:
        return
    payload = _baseline_payload(project_dir)
    rows = payload.get("adopted")
    if not isinstance(rows, list):
        return
    existing = sorted({str(row) for row in rows})
    remaining = sorted(set(existing) - set(files))
    if remaining == existing:
        return
    if remaining:
        payload["adopted"] = remaining
    else:
        payload.pop("adopted", None)
    path = edits.baseline_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def stage_regeneration(target: Path, project: Project) -> Regeneration:
    """再生成暂存（CLI regenerate 与 POST /regenerate 同口径，REQ-EDIT-001）：
    added 直接落盘（盘上没有的东西不存在覆盖损失），changed 写
    `<file>.ftflow-new` 不覆盖原文件；adopted 不落任何东西。added 顺手更新
    基线——没有基线条目的话，Spec 下次再变它们会被误判成手改。
    """
    # 与 apply_edit/apply_regeneration 共用 edit:<name> 锁：并发再生成与对话改码
    # 会互相覆盖 baseline/文件（审查发现 stage 原先不取锁）。plan 也必须在锁内
    # 计算，否则两次 regenerate 会拿同一份旧 plan 各写一遍。
    root = target.parents[1] if target.parent.name == "projects" else target
    with locks.acquire(root, (f"edit:{target.name}",)):
        plan = plan_regeneration(target, project)
        fresh_baselines: dict[str, str] = {}
        for relative, body in plan.added.items():
            dest = edits.resolve_inside(target, relative)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body, encoding="utf-8")
            if relative.endswith(".sh"):
                dest.chmod(0o755)
            fresh_baselines[relative] = hashlib.sha256(body.encode("utf-8")).hexdigest()
        for relative, (_current, fresh) in plan.changed.items():
            dest = edits.resolve_inside(target, f"{relative}{edits.FTFLOW_NEW_SUFFIX}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(fresh, encoding="utf-8")
        if fresh_baselines:
            edits.baseline_update(target, fresh_baselines)
    return plan


def resolve_regeneration(
    root: Path,
    name: str,
    resolutions: Mapping[str, str],
    *,
    actor: str,
    confirmed: bool = False,
    source: str | edits.EditSource = "gui",
) -> Regeneration:
    """逐文件裁决再生成差异（04-codegen §4 / REQ-EDIT-001 的落盘半边）。

    accept_new：按新渲染覆盖并更新基线——丢弃手改属破坏性（R4 精神），涉及
    手改文件（generated_modified/diverged）时必须 confirmed=True 否则退 6；
    覆盖走 edits.apply_regeneration（一批一验一提交），冗余的 .ftflow-new
    一并清掉。keep_mine：文件标 adopted（退出模板追踪），.ftflow-new 保留在
    场，合并由用户在 IDE 手工做。user_added 不在 changed 清单里，永不触碰。
    resolutions 的路径不在 changed 清单时退 2（先跑 regenerate 拿清单）。
    返回裁决后重算的差异：accept_new 的文件回到 unchanged，keep_mine 进 adopted。
    """
    if not PROJECT_NAME_PATTERN.fullmatch(name):
        raise FtwError(f"工程名非法：{name}", code=EXIT_CONFIG)
    project_dir = root / "projects" / name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{name}", hint="先 ftflow new 或经会话生成工程")
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        raise FtwError(
            f"工程 Spec 校验不过：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先 ftflow validate <name>",
        )
    # 与 stage_regeneration / edits.apply_* 共用同一把 edit:<name> 锁：裁决全流程
    # （plan → classify → accept/keep → 重算）必须串行，否则 keep 分支对
    # baseline.json 的「读→改→写」会丢并发更新（审查发现 resolve 原先无锁）。
    with locks.acquire(root, (f"edit:{name}",)):
        plan = plan_regeneration(project_dir, project)
        classify = edits.classify_files(project_dir, project)
        accept: dict[str, str] = {}
        keep: list[str] = []
        for raw_path, action in resolutions.items():
            relative = edits.check_target(raw_path)  # 禁改清单 + 路径穿越（复用 core 口径）
            if relative not in plan.changed:
                raise FtwError(
                    f"{relative} 不在本次再生成的改动清单",
                    code=EXIT_CONFIG,
                    hint="先跑 regenerate（或 POST /regenerate）拿 changed 清单",
                )
            if action == REGEN_ACCEPT_NEW:
                if classify.get(relative) in edits.HAND_EDITED_STATES and not confirmed:
                    raise FtwError(
                        f"accept_new 将丢弃 {relative} 的手改",
                        code=EXIT_APPROVAL,
                        hint="确认丢弃后带 confirmed=true 重试；要保留手改用 keep_mine",
                    )
                accept[relative] = plan.changed[relative][1]
            elif action == REGEN_KEEP_MINE:
                keep.append(relative)
            else:
                raise FtwError(
                    f"resolution 只收 {REGEN_ACCEPT_NEW}/{REGEN_KEEP_MINE}：{action}",
                    code=EXIT_CONFIG,
                )
        if accept:
            # 外层已持有 edit:<name>：让 apply_regeneration 跳过内层同名锁。
            edits.apply_regeneration(
                root,
                name,
                accept,
                source=source,
                actor=actor,
                reason="regenerate resolve（accept_new 覆盖手改）",
                lock_held=True,
            )
            for relative in accept:
                sidecar = project_dir / f"{relative}{edits.FTFLOW_NEW_SUFFIX}"
                sidecar.unlink(missing_ok=True)
        if keep:
            _adopt_files(project_dir, keep)
        return plan_regeneration(project_dir, project)


# ---------------------------------------------------------------- 选型接线（11a）
#
# GET /projects/{name}/recommend 与 `ftflow select` 共用下面这一组函数：
# 简报构造、推荐入口与「推荐 → Spec 写入」都只有一份，api/cli 只做协议转换
# （AGENTS §3.2 #2 三入口同一决策表、§4 #8 两处重复抽公共函数）。
# 放生成器的原因：与 recipe_method/_recipe_values 同族，都是 Spec 级取值映射。

# 推荐卡落盘目录（03-selector §5：卡片与冲突 warning 落 state/recommend/）。
RECOMMEND_DIR = Path("state") / "recommend"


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
    """画像里各字段 token p95 之和（p95_tokens 的构造口径）。

    单条样本是全部字段拼接后的文本，画像只有逐字段分位；p95(和) 无法从逐字段
    分位精确推出，取「逐字段 p95 之和」是可从画像确定性复算的上界近似（选 cutoff
    宁可偏大）。画像缺失、字段形状不对或 fields 为空都返回 None（R5 回退 1024）。
    """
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
    """sample_count 的构造口径：validated/train.jsonl 行数优先（真正入训的分片），
    没建过数据再退画像的源行数；都缺 = None（R5 的 epochs 走 <1k 档）。"""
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


def selector_brief(project: Project, project_dir: Path) -> SelectorBrief:
    """工程 Spec + 数据事实 → SelectorBrief（api/cli 共用的简报构造口径）。

    task 取唯一训练步（多段已被校验挡住）；goal 取 task.brief.goal，缺省退
    metadata.goal；code_heavy 本版没有识别口径，恒 False（03-selector §3 输入表）。
    """
    step = _primary_step(project)
    brief = project.task.brief
    return SelectorBrief(
        task=step.task,
        sample_count=_sample_count(project_dir),
        p95_tokens=_profile_p95_tokens(project_dir),
        goal=(brief.goal if brief and brief.goal else None) or project.metadata.goal,
        code_heavy=False,
        backend=step.backend,
    )


def project_recommendation(project_dir: Path, profile: HardwareProfile) -> Recommendation:
    """工程目录 + 硬件画像 → 推荐（api/cli 共用的推荐入口）。

    task 不在 SUPPORTED_TASKS 时直接出 unsupported 行（REQ-SEL-005）：dpo/grpo 的
    工程过不了 Spec 校验，但推荐卡必须拿得到，这条分支按原始 YAML 取 task，
    不要求其余字段合法。task 受支持时 Spec 必须校验通过才继续。
    """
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
    return recommend(selector_brief(project, project_dir), profile)


def recommend_target(project_dir: Path, requested: str | None) -> str:
    """选型目标的解析口径（api/cli 共用）：显式请求优先，否则 Spec 的
    training.target，再退 local（03-selector §4：选型与执行目标绑定）。
    Spec 读不了按 local。"""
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


def apply_recommendation(project_dir: Path, choice: Choice, target: str) -> dict[str, Any]:
    """把主推荐写进 Spec（api/cli 共用的唯一写入路径），返回 JSON Pointer diff。

    写入字段（00-overview §4.3 / 03-selector §4）：model.id 进 /model/id（保留
    model.source 等兄弟字段）；precision/method/lora 进 /training/steps/0（主选卡
    的方法一并写入：否则 MPS 场景应用推荐后 Spec 仍是跑不了的 qlora，推荐永远
    落不成）；efficiency/target 进 /training；lr/epochs/batch_size/grad_accum/
    scheduler/warmup_ratio 进 /training/hyperparameters；cutoff_len 进
    /training/backend_options（配方生成从那里取，见 _recipe_values）。
    hyperparameters/backend_options 里用户已有的其他键保留。
    应用是幂等覆写：同值重放产生相同 Spec，diff 为空。
    """
    path = project_dir / "project.yaml"
    project, errors = load_project(path)
    if errors:
        raise FtwError(
            f"工程 Spec 校验不过：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先 ftflow validate <name>",
        )
    step = _primary_step(project)
    hyper = choice.hyperparams
    changes = [
        _change("/model/id", project.model.id, choice.model),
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
        changes.append(_change("/training/steps/0/lora/rank", step.lora.rank, hyper.rank))
        changes.append(_change("/training/steps/0/lora/alpha", step.lora.alpha, hyper.alpha))
        changes.append(
            _change(
                "/training/steps/0/lora/target_modules",
                step.lora.target_modules,
                "all_linear",
            )
        )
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
    states = edits.classify_files(project_dir, project)
    adopted = set(adopted_files(project_dir))
    trailing_steps = [
        trailing.model_dump(exclude_none=True) for trailing in project.training.steps[1:]
    ]
    patch_spec(
        project_dir,
        {
            "model": {**project.model.model_dump(), "id": choice.model},
            "training": {
                "steps": [new_step, *trailing_steps],
                "efficiency": efficiency,
                "target": target,
                "hyperparameters": {**training.hyperparameters, **recommended_hyper},
                "backend_options": {**training.backend_options, "cutoff_len": hyper.cutoff_len},
            },
        },
    )
    updated_project, updated_errors = load_project(path)
    if not updated_errors:
        rendered = render_files(updated_project)
        fresh_baselines: dict[str, str] = {}
        for relative in _recipe_relpaths(updated_project):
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
    return {
        "path": "project.yaml",
        "changes": [change for change in changes if change["changed"]],
    }


# ---------------------------------------------------------------- 可视化配置写回（M1-C）
#
# generator 不得反向 import drift 或 runner（防止模块级与函数级循环依赖）：
# 锁前缀与 runner.project_lock 保持一致；漂移检测由组合根通过 drift_checker 回调注入。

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
) -> None:
    model_raw = updated_raw.setdefault("model", {})
    effective_source = patch.model_source or project.model.source
    if patch.model_source is not None:
        changes.append(_change("/model/source", project.model.source, patch.model_source))
        model_raw["source"] = patch.model_source
    if patch.model_id is not None:
        clean_id = _validate_model_id_value(patch.model_id, effective_source)
        changes.append(_change("/model/id", project.model.id, clean_id))
        model_raw["id"] = clean_id
    elif patch.model_source is not None and effective_source != "local":
        _validate_model_id_value(project.model.id, effective_source)
    step = _primary_step(project)
    step_raw = updated_raw.setdefault("training", {}).setdefault("steps", [{}])[0]
    if patch.method is not None:
        changes.append(_change("/training/steps/0/method", step.method, patch.method))
        step_raw["method"] = patch.method
    if patch.precision is not None:
        changes.append(_change("/training/steps/0/precision", step.precision, patch.precision))
        step_raw["precision"] = patch.precision
    if patch.lora_rank is not None or patch.lora_alpha is not None:
        lora_raw = step_raw.get("lora")
        if not isinstance(lora_raw, dict):
            lora_raw = step.lora.model_dump()
            step_raw["lora"] = lora_raw
        if patch.lora_rank is not None:
            changes.append(_change("/training/steps/0/lora/rank", step.lora.rank, patch.lora_rank))
            lora_raw["rank"] = patch.lora_rank
        if patch.lora_alpha is not None:
            changes.append(
                _change("/training/steps/0/lora/alpha", step.lora.alpha, patch.lora_alpha)
            )
            lora_raw["alpha"] = patch.lora_alpha


def _apply_hyper_and_eff_patch(
    updated_raw: dict[str, Any],
    project: Project,
    patch: VisualConfigPatch,
    changes: list[dict[str, Any]],
) -> None:
    training_raw = updated_raw.setdefault("training", {})
    hyper_raw = training_raw.setdefault("hyperparameters", {})
    for field_name in ("epochs", "lr", "batch_size", "grad_accum", "scheduler", "warmup_ratio"):
        new_val = getattr(patch, field_name)
        if new_val is not None:
            old_val = project.training.hyperparameters.get(field_name)
            changes.append(_change(f"/training/hyperparameters/{field_name}", old_val, new_val))
            hyper_raw[field_name] = new_val
    if patch.cutoff_len is not None:
        options_raw = training_raw.setdefault("backend_options", {})
        old_cutoff = project.training.backend_options.get("cutoff_len")
        changes.append(
            _change("/training/backend_options/cutoff_len", old_cutoff, patch.cutoff_len)
        )
        options_raw["cutoff_len"] = patch.cutoff_len
    if patch.efficiency is not None:
        eff_raw = training_raw.setdefault("efficiency", {})
        for key, value in patch.efficiency.items():
            if key not in EFFICIENCY_KEYS:
                raise FtwError(f"不支持的效率开关：{key}", code=EXIT_CONFIG)
            if value is not None:
                old_flag = getattr(project.training.efficiency, key)
                changes.append(_change(f"/training/efficiency/{key}", old_flag, value))
                eff_raw[key] = value


def _apply_visual_patch(
    raw: dict[str, Any], project: Project, patch: VisualConfigPatch
) -> tuple[dict[str, Any], Project, list[dict[str, Any]]]:
    updated_raw = copy.deepcopy(raw)
    changes: list[dict[str, Any]] = []
    _apply_model_and_step_patch(updated_raw, project, patch, changes)
    _apply_hyper_and_eff_patch(updated_raw, project, patch, changes)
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
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    recipe_files = frozenset(_recipe_relpaths(project))
    states = edits.classify_files(project_dir, project)
    adopted = set(adopted_files(project_dir))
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
) -> None:
    clear_adopted_files(project_dir, targets)
    refresh_hashes: dict[str, str] = {}
    for rel in targets:
        sidecar = edits.resolve_inside(project_dir, f"{rel}{edits.FTFLOW_NEW_SUFFIX}")
        sidecar.unlink(missing_ok=True)
        body = fresh_rendered.get(rel)
        dest = edits.resolve_inside(project_dir, rel)
        if body is not None and dest.is_file() and dest.read_text(encoding="utf-8") == body:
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
        and _primary_step(updated_project).method == "qlora"
    ):
        return [MPS_QLORA_WARNING]
    return []


def _commit_visual_files(
    root: Path,
    name: str,
    updated_raw: dict[str, Any],
    updated_project: Project,
    opts: ApplyConfigOptions,
) -> tuple[dict[str, Any], dict[str, str]]:
    fresh_rendered = render_files(updated_project)
    recipe_files = sorted(set(_recipe_relpaths(updated_project)))
    files_to_write = {
        "project.yaml": yaml.safe_dump(updated_raw, allow_unicode=True, sort_keys=False),
        **{rel: fresh_rendered[rel] for rel in recipe_files if rel in fresh_rendered},
    }
    reason = (
        "visual config update（覆盖配方手改）"
        if opts.force_overwrite
        else "visual config update"
    )
    regen_result = edits.apply_regeneration(
        root,
        name,
        files_to_write,
        source=edits.EditSource.GUI,
        actor=opts.actor,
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


def _write_visual_config_locked(
    root: Path,
    name: str,
    patch: VisualConfigPatch,
    opts: ApplyConfigOptions,
) -> dict[str, Any]:
    if jobs.active_project_jobs(root, name):
        raise FtwError(
            f"工程 {name} 有运行中或排队中的任务，暂不允许修改配置",
            code=EXIT_CONCURRENT,
            hint="等待任务结束或先停止任务再保存配置",
        )
    project_dir = root / "projects" / name
    raw, project = _load_spec_raw_and_model(project_dir)
    profile = opts.target_profile
    updated_raw, updated_project, changes = _apply_visual_patch(raw, project, patch)
    warnings = _check_mps_and_warnings(profile, patch, updated_project)
    hand_edited, adopted_recipes, recipe_drifts = _check_recipe_conflicts(
        project_dir, project, opts.drift_checker
    )
    if (hand_edited or adopted_recipes or recipe_drifts) and not opts.force_overwrite:
        raise ConfigDriftConflictError(
            "配方文件存在手改、已采纳或漂移，请确认是否覆盖写入",
            hand_edited_files=hand_edited,
            adopted_files=adopted_recipes,
            drifts=recipe_drifts,
        )
    regen_result, fresh_rendered = _commit_visual_files(
        root, name, updated_raw, updated_project, opts
    )
    updated_recipes = frozenset(_recipe_relpaths(updated_project))
    written_recipes = set(regen_result.get("written", [])) & updated_recipes
    cleared_targets = sorted(
        written_recipes
        | (set(hand_edited) | set(adopted_recipes) if opts.force_overwrite else set())
    )
    _clear_sidecars_and_adopted(project_dir, cleared_targets, fresh_rendered)
    return {
        "ok": True,
        "changes": changes,
        "warnings": warnings,
        "edit_id": regen_result.get("edit_id"),
        "overwritten": cleared_targets,
        "drift_after": _drift_after_summary(project_dir, opts.drift_checker, updated_recipes),
        "spec": updated_project.model_dump(mode="json"),
    }


def apply_visual_config(
    root: Path,
    name: str,
    patch: VisualConfigPatch,
    *,
    options: ApplyConfigOptions | None = None,
) -> dict[str, Any]:
    """在双锁内完成漂移检查与配方原子写回（lock_held=True，零循环依赖）。"""
    if not PROJECT_NAME_PATTERN.fullmatch(name):
        raise FtwError(f"工程名非法：{name}", code=EXIT_CONFIG)
    opts = options or ApplyConfigOptions()
    with locks.acquire(root, (f"{PROJECT_LOCK_PREFIX}{name}", f"edit:{name}")):
        return _write_visual_config_locked(root, name, patch, opts)


# 向 edits 注册渲染器，打破 generator ↔ edits 双向模块导入。
edits.register_renderer(render_files)
