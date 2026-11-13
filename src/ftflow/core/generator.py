"""工程生成器：把 Project 渲染成可独立运行的目录（G1–G5，见 AGENTS §3.6）。

生成物不 import ftflow；模板只做占位符替换，所有判定都在 core。
`render_files` 是纯函数（不进磁盘），`generate_files` 落新工程，
`plan_regeneration` 只算差异、供 CLI 写 `.ftflow-new`，不覆盖手改。

本模块还承载 11a 选型接线（03-selector §4 三入口一致性）：推荐值 → Spec 字段
的映射与写入只有一份（`apply_recommendation`），GET /recommend 与 `ftflow select`
都调它——api/cli 是组合根，组合胶水不各写一套（AGENTS §3.2 #2、§4 #8）。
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
from ftflow.core.spec import SUPPORTED_TASKS, Project, TrainingStep, load_project, patch_spec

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
    11a 选型字段（03-selector §4）也在这里进配方：
    - precision → bf16/fp16 二选一互斥；None = 引擎默认，不写；
    - lora.rank/alpha/target_modules → lora_rank/lora_alpha/lora_target_modules
      （仅 finetuning_type=lora 时有效，全参不挂 adapter）；
    - efficiency → true 才进配方，false/None = 引擎默认；adamw_8bit 仅全参
      （LoRA 的优化器状态不在基座权重上，8bit 化无意义）；
    - training.target 不进配方（选型依据字段，供 `ftflow select` 复用）。
    """
    step = _single_step(project)
    hyper = project.training.hyperparameters
    options = project.training.backend_options
    finetuning_type, quantization_bit = recipe_method(step.method)
    extra: list[str] = []
    if quantization_bit is not None:
        extra.append(f"quantization_bit: {quantization_bit}")
    if step.precision == "bf16":
        extra.append("bf16: true")
    elif step.precision == "fp16":
        extra.append("fp16: true")
    if finetuning_type == "lora":
        extra.append(f"lora_rank: {step.lora.rank}")
        extra.append(f"lora_alpha: {step.lora.alpha}")
        modules = TARGET_MODULES[step.lora.target_modules]
        extra.append(f"lora_target_modules: [{', '.join(modules)}]")
    efficiency = project.training.efficiency
    if efficiency.liger:
        extra.append("enable_liger_kernel: true")
    if efficiency.flash_attn:
        extra.append("flash_attn: fa2")
    if efficiency.packing:
        extra.append("packing: true")
        extra.append("neat_packing: true")
    if efficiency.offload_optimizer and finetuning_type == "full":
        extra.append("optim: adamw_8bit")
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


def selector_brief(project: Project, project_dir: Path) -> SelectorBrief:
    """工程 Spec + 数据事实 → SelectorBrief（api/cli 共用的简报构造口径）。

    task 取唯一训练步（多段已被校验挡住）；goal 取 task.brief.goal，缺省退
    metadata.goal；code_heavy 本版没有识别口径，恒 False（03-selector §3 输入表）。
    """
    step = _single_step(project)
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

    写入字段（00-overview §4.3 / 03-selector §4）：precision/method/lora 进
    /training/steps/0（主选卡的方法一并写入：否则 MPS 场景应用推荐后 Spec 仍是
    跑不了的 qlora，推荐永远落不成）；efficiency/target 进 /training；
    lr/epochs/batch_size/grad_accum 进 /training/hyperparameters；cutoff_len 进
    /training/backend_options（配方生成从那里取，见 _recipe_values）。
    model.id 不写：换基座是对话确认/可编辑表单（11c）的事，推荐卡以备选行呈现。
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
    step = _single_step(project)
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
    patch_spec(
        project_dir,
        {
            "training": {
                "steps": [new_step],
                "efficiency": efficiency,
                "target": target,
                "hyperparameters": {**training.hyperparameters, **recommended_hyper},
                "backend_options": {**training.backend_options, "cutoff_len": hyper.cutoff_len},
            }
        },
    )
    return {
        "path": "project.yaml",
        "changes": [change for change in changes if change["changed"]],
    }
