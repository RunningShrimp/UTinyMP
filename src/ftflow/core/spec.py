"""Canonical Spec：project.yaml 的 Pydantic 模型与校验入口。

字段语义见 docs/spec/prd-v0.2.md §10.3；引擎私有参数走 backend_options，不进统一协议。
字段定位统一用 RFC 6901 JSON Pointer（AGENTS §3.2 #5），便于前端与 CLI 跳字段。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ftflow.core.errors import FtwError
from ftflow.core.fs import atomic_write_text


class SpecError(BaseModel):
    """一条校验失败：loc 用 JSON Pointer 风格，便于定位到字段。"""

    loc: str
    message: str

    def __str__(self) -> str:
        return f"{self.loc}: {self.message}" if self.loc else self.message


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Metadata(Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{1,38}$")
    display_name: str | None = Field(default=None, max_length=80)
    version: str = "0.1.0"
    generated_by: str = "ftflow-0.1.0"
    goal: str | None = None


class AcceptanceItem(Strict):
    """一条验收判据：判什么 + 怎么验（09-contracts §3 brief payload）。"""

    criterion: str
    how_to_verify: str


class TaskBrief(Strict):
    """任务简报（ADR-0015）：对话工作流确认后的第一份事实源。

    字段本身只声明形状；goal/acceptance 的非空要求在 validate_mapping 做
    字段级校验（仅当 brief 存在时才要求，整段缺省合法）。
    """

    background: str | None = None
    goal: str | None = None
    non_goals: list[str] = Field(default_factory=list)
    acceptance: list[AcceptanceItem] = Field(default_factory=list)


class TaskSpec(Strict):
    brief: TaskBrief | None = None


class Source(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    type: Literal["local", "hf", "modelscope", "s3", "http", "db"]
    path: str


class PipelineStep(Strict):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    params: dict[str, Any] | None = Field(default=None, alias="with")


class DataSpec(Strict):
    sources: list[Source] = Field(min_length=1)
    pipeline: list[PipelineStep] = Field(min_length=1)


class Teacher(Strict):
    provider: Literal["deepseek", "qwen", "openai", "anthropic", "vllm", "ollama"]
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class Thinking(Strict):
    capture: bool = True
    mode: Literal["full", "answer_only"] = "full"


class DistillTasks(Strict):
    path: str
    limit: int = Field(default=1000, ge=1)


class BudgetPricing(Strict):
    """自定义单价覆盖：每百万 token 单价、币种、来源与核验日期。"""

    input_per_million: float = Field(ge=0, allow_inf_nan=False)
    output_per_million: float = Field(ge=0, allow_inf_nan=False)
    currency: Literal["USD", "CNY"] = "USD"
    source: str = Field(min_length=1, max_length=300)
    verified_on: str = Field(default="", max_length=64)


class Budget(Strict):
    usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    tokens: int | None = Field(default=None, ge=0)
    on_exceed: Literal["stop", "ask"] = "stop"
    limit: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    currency: Literal["USD", "CNY"] | None = None
    token_only: bool = False
    pricing: BudgetPricing | None = None


class DistillExecutable(Strict):
    """蒸馏产物的可执行校验：跑一遍产物，看它是不是真的能跑。"""

    enabled: bool = False
    timeout_s: int = Field(default=10, ge=1)


class DistillJudge(Strict):
    """蒸馏产物的模型判定：按 rubric 打分，通过率与阈值都过才算合格。"""

    enabled: bool = False
    model: str | None = None
    rubric: str = "correctness_then_format"
    threshold: float = Field(default=0.8, ge=0, le=1)
    min_pass_rate: float = Field(default=0.7, ge=0, le=1)


class DistillVerify(Strict):
    """蒸馏质量闸门：可执行校验 + 模型判定，两道闸门都过才算合格。"""

    executable: DistillExecutable = Field(default_factory=DistillExecutable)
    judge: DistillJudge = Field(default_factory=DistillJudge)


class DistillSpec(Strict):
    enabled: bool = False
    teacher: Teacher | None = None
    thinking: Thinking = Field(default_factory=Thinking)
    tasks: DistillTasks | None = None
    budget: Budget = Field(default_factory=Budget)
    concurrency: int = Field(default=4, ge=1, le=64)
    verify: DistillVerify = Field(default_factory=DistillVerify)
    output: dict[str, Any] = Field(default_factory=dict)


class Restart(Strict):
    max: int = Field(default=3, ge=0)
    backoff_s: list[int] = Field(default_factory=lambda: [10, 30, 60])


class AutoFix(Strict):
    """重启自愈的确定性策略：不是 LLM agent，只按白名单改参数。"""

    enabled: bool = False
    whitelist: list[str] = Field(default_factory=list)


class RuntimeSpec(Strict):
    mode: Literal["container", "host"] = "container"
    engine: Literal["podman", "docker"] = "podman"
    image: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]*(:[A-Za-z0-9._-]+)?$",
    )
    image_digest: str | None = None
    # gpu 值会拼进远端 CDI 设备串与 /dev 探测命令（deploy/dispatch → remote.gpu_plan），
    # 边界上只收 all / none / 卡号列表，引号与 shell 元字符在 Spec 层就拒掉。
    gpu: str = Field(default="all", pattern=r"^(all|none|[0-9]+(,[0-9]+)*)$")
    restart: Restart = Field(default_factory=Restart)
    auto_fix: AutoFix = Field(default_factory=AutoFix)


class ModelSpec(Strict):
    id: str
    source: Literal["modelscope", "hf", "local", "http"] = "modelscope"
    modality: Literal["text", "vision"] = "text"


class LoraSpec(Strict):
    """LoRA/QLoRA 的挂载配置（ADR-0015 增补，11a）。

    默认 rank=16/alpha=32/all_linear 是 efficient-training §3.2 的实证结论
    （rank 8-16 够用、全线性层挂载追平全参）；ge=1 是边界下限（§2.4）。
    """

    rank: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    target_modules: Literal["all_linear", "attention"] = "all_linear"


class EfficiencySpec(Strict):
    """效率开关（ADR-0015 增补，11a）：None = 由选型器默认决定，显式值覆盖推荐。"""

    liger: bool | None = None
    flash_attn: bool | None = None
    packing: bool | None = None
    offload_optimizer: bool | None = None


class DpoStepConfig(Strict):
    """DPO 偏好对齐步骤配置（ADR-0035）。"""

    beta: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    loss_type: Literal["sigmoid", "hinge", "ipo", "kto_pair"] = "sigmoid"
    ref_model: str | None = None


class GrpoStepConfig(Strict):
    """GRPO/DAPO 强化微调步骤配置（ADR-0035）。"""

    loss_type: Literal["dapo", "grpo", "dr_grpo"] = "dapo"
    num_generations: int = Field(default=8, ge=2, le=64)
    beta: float = Field(default=0.04, ge=0, allow_inf_nan=False)
    max_completion_length: int = Field(default=512, ge=32, le=16384)
    fp8_rollout: bool = False
    grader_path: str | None = None


class TrainingStep(Strict):
    task: Literal["sft", "dpo", "grpo"] = "sft"
    method: Literal["full", "lora", "qlora"] = "qlora"
    backend: Literal["llamafactory", "unsloth_trl", "mlx", "unsloth"] = "llamafactory"
    # precision/lora 是 11a 选型器的写入目标（ADR-0015 增补）：缺省 = 未选型，
    # 旧 YAML 零影响；M5 增补 quant_scheme/dpo/grpo（ADR-0035）。
    precision: Literal["bf16", "fp16"] | None = None
    quant_scheme: Literal["none", "nf4", "nvfp4", "mxfp4", "qat_int4"] = "none"
    lora: LoraSpec = Field(default_factory=LoraSpec)
    dpo: DpoStepConfig | None = None
    grpo: GrpoStepConfig | None = None


class TrackingSpec(Strict):
    """实验追踪透传配置：默认 none 保持生成配方零漂移。"""

    provider: Literal["none", "swanlab", "trackio", "mlflow", "wandb"] = "none"
    project: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    mode: Literal["local", "cloud"] = "local"


class TrainingSpec(Strict):
    steps: list[TrainingStep] = Field(min_length=1)
    backend_options: dict[str, Any] = Field(default_factory=dict)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    # efficiency/target 是 11a 选型器的写入目标（ADR-0015 增补）：
    # target 记选型依据的目标机 alias，None = 本机。
    efficiency: EfficiencySpec = Field(default_factory=EfficiencySpec)
    target: str | None = None
    tracking: TrackingSpec = Field(default_factory=TrackingSpec)


class JudgeSpec(Strict):
    enabled: bool = False
    model: str | None = None
    threshold: float | None = Field(default=None, ge=0, le=1)


class EvaluationSpec(Strict):
    enabled: bool = True
    compare_with_base: bool = True
    metrics: list[str] = Field(default_factory=lambda: ["loss", "perplexity"])
    judge: JudgeSpec = Field(default_factory=JudgeSpec)


class ServeSpec(Strict):
    enabled: bool = False
    runtime: Literal["fastapi", "vllm"] = "fastapi"
    max_batch_size: int = Field(default=1, ge=1)


class Project(Strict):
    apiVersion: Literal["ftflow/v1"] = "ftflow/v1"
    kind: Literal["TrainingProject"] = "TrainingProject"
    metadata: Metadata
    task: TaskSpec = Field(default_factory=TaskSpec)
    data: DataSpec
    distill: DistillSpec = Field(default_factory=DistillSpec)
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    model: ModelSpec
    training: TrainingSpec
    evaluation: EvaluationSpec = Field(default_factory=EvaluationSpec)
    serve: ServeSpec = Field(default_factory=ServeSpec)


def _loc(parts: tuple[int | str, ...]) -> str:
    """把 Pydantic 的 loc 转成 RFC 6901 JSON Pointer；~ 与 / 要转义。

    根指针是空串（RFC 6901 §3），字段指针形如 /data/pipeline/2/id。
    """
    out = ""
    for part in parts:
        token = str(part).replace("~", "~0").replace("/", "~1")
        out += f"/{token}"
    return out


# 与 compiler.DATA_STEP_IDS 保持一致：compiler 不能反向 import spec（循环依赖），故此处镜像。
ALLOWED_DATA_STEPS = (
    "inspect",
    "normalize",
    "dedupe",
    "quality_filter",
    "split",
    "tokenize_preview",
)
# M5 放开 SFT/DPO/GRPO 多阶段训练（ADR-0035）：最多 3 步且禁止对齐后回退 SFT。
SUPPORTED_TASKS = ("sft", "dpo", "grpo")
# M5 支持三大后端；旧写法 unsloth 暂留于 Literal 中以便校验期输出迁移提示。
SUPPORTED_BACKENDS = ("llamafactory", "unsloth_trl", "mlx")
MAX_TRAINING_STEPS = 3


def _data_step_errors(project: Project) -> list[SpecError]:
    """数据步骤 id 的语义校验：必须在编译器的白名单里，否则 validate 与 show 会各说各话。"""
    errors: list[SpecError] = []
    for index, step in enumerate(project.data.pipeline):
        if step.id not in ALLOWED_DATA_STEPS:
            errors.append(
                SpecError(
                    loc=f"/data/pipeline/{index}/id",
                    message=(
                        f"未知的数据步骤：{step.id}"
                        f"（可用：{', '.join(ALLOWED_DATA_STEPS)}）"
                    ),
                )
            )
    return errors


def _grader_path_error(index: int, grader_path: str | None) -> SpecError | None:
    """校验 grpo.grader_path 为工程内安全相对路径（禁空、前导 /、\\、.. 与控制字符）。"""
    if grader_path is None:
        return None
    loc = f"/training/steps/{index}/grpo/grader_path"
    stripped = grader_path.strip()
    if not stripped:
        return SpecError(loc=loc, message="grader_path 不能为空或纯空白")
    if (
        any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in grader_path)
        or stripped.startswith("/")
        or "\\" in grader_path
        or ".." in stripped.split("/")
    ):
        return SpecError(
            loc=loc,
            message="grader_path 必须是工程内安全相对路径（禁前导 /、\\、.. 与控制字符）",
        )
    return None


def _training_step_errors(
    index: int,
    step: TrainingStep,
    *,
    seen_post_sft: bool,
) -> list[SpecError]:
    """单步训练配置的语义校验：顺序、后端、子配置对齐与 grader_path 安全。"""
    errors: list[SpecError] = []
    if seen_post_sft and step.task == "sft":
        errors.append(
            SpecError(
                loc=f"/training/steps/{index}/task",
                message="阶段顺序非法：出现 dpo/grpo 后不得再回到 sft",
            )
        )
    if step.backend not in SUPPORTED_BACKENDS:
        if step.backend == "unsloth":
            message = "backend=unsloth 已统一为 unsloth_trl，请更新配置"
        else:
            message = (
                f"不支持的 backend：{step.backend}"
                f"（可用：{'/'.join(SUPPORTED_BACKENDS)}）"
            )
        errors.append(SpecError(loc=f"/training/steps/{index}/backend", message=message))
    if step.dpo is not None and step.task != "dpo":
        errors.append(
            SpecError(
                loc=f"/training/steps/{index}/dpo",
                message=f"dpo 配置仅可用于 task=dpo，当前 task={step.task}",
            )
        )
    if step.grpo is not None:
        if step.task != "grpo":
            errors.append(
                SpecError(
                    loc=f"/training/steps/{index}/grpo",
                    message=f"grpo 配置仅可用于 task=grpo，当前 task={step.task}",
                )
            )
        grader_err = _grader_path_error(index, step.grpo.grader_path)
        if grader_err is not None:
            errors.append(grader_err)
    return errors


def _training_errors(project: Project) -> list[SpecError]:
    """训练段的语义校验：步数上限、阶段顺序护栏、后端白名单与子配置对齐。"""
    errors: list[SpecError] = []
    steps = project.training.steps
    if len(steps) > MAX_TRAINING_STEPS:
        errors.append(
            SpecError(
                loc="/training/steps",
                message=f"训练阶段最多支持 {MAX_TRAINING_STEPS} 步，当前为 {len(steps)} 步",
            )
        )
    seen_post_sft = False
    for index, step in enumerate(steps):
        errors.extend(_training_step_errors(index, step, seen_post_sft=seen_post_sft))
        if step.task in ("dpo", "grpo"):
            seen_post_sft = True
    return errors


def _brief_errors(project: Project) -> list[SpecError]:
    """task.brief 的字段级校验（ADR-0015 / G-CHAT-002）：仅当 brief 存在时生效。

    旧 YAML 没有 task 段时零新增错误——简报缺省合法，由对话流在澄清阶段补齐。
    错误 loc 按 JSON Pointer 指到字段，简报审批（kind=brief）以 0 错误为前置。
    """
    brief = project.task.brief
    if brief is None:
        return []
    errors: list[SpecError] = []
    if brief.goal is None or not brief.goal.strip():
        errors.append(
            SpecError(loc="/task/brief/goal", message="目标必填：简报存在时 goal 不能缺省或为空白")
        )
    for index, item in enumerate(brief.acceptance):
        if not item.criterion.strip():
            errors.append(
                SpecError(
                    loc=f"/task/brief/acceptance/{index}/criterion",
                    message="验收判据必填：criterion 不能为空白",
                )
            )
        if not item.how_to_verify.strip():
            errors.append(
                SpecError(
                    loc=f"/task/brief/acceptance/{index}/how_to_verify",
                    message="验收判据必填：how_to_verify 不能为空白",
                )
            )
    return errors


def _display_name_errors(project: Project) -> list[SpecError]:
    """display_name 可选；一旦填写，不得为空白或包含 ASCII 控制字符。"""
    display_name = project.metadata.display_name
    if display_name is None:
        return []
    if not display_name.strip():
        return [SpecError(loc="/metadata/display_name", message="display_name 不能为空白")]
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in display_name):
        return [SpecError(loc="/metadata/display_name", message="display_name 不能包含控制字符")]
    return []


def _budget_errors(project: Project) -> list[SpecError]:
    """distill.budget 的语义校验：阻断 usd/currency/limit 冲突与无上限 token_only。"""
    budget = project.distill.budget
    errors: list[SpecError] = []
    if budget.usd is not None and budget.currency == "CNY":
        errors.append(
            SpecError(
                loc="/distill/budget/currency",
                message="usd 与 currency=CNY 冲突：请改用 limit + currency=CNY",
            )
        )
    if budget.usd is not None and budget.limit is not None:
        errors.append(
            SpecError(
                loc="/distill/budget/limit",
                message="usd 与 limit 不能同时设置：请只保留其一",
            )
        )
    if budget.token_only and budget.tokens is None:
        errors.append(
            SpecError(
                loc="/distill/budget/tokens",
                message="token_only=true 时必须填写 tokens 上限",
            )
        )
    return errors


def _semantic_errors(project: Project) -> list[SpecError]:
    errors: list[SpecError] = []
    seen: set[str] = set()
    for index, step in enumerate(project.data.pipeline):
        if step.id in seen:
            errors.append(
                SpecError(loc=f"/data/pipeline/{index}/id", message=f"重复的步骤 id: {step.id}")
            )
        seen.add(step.id)

    if "split" not in seen:
        errors.append(
            SpecError(loc="/data/pipeline", message="缺少 split 步骤：训练/验证/测试划分是入训前提")
        )

    source_ids = {source.id for source in project.data.sources}
    if "raw" not in source_ids:
        errors.append(
            SpecError(
                loc="/data/sources",
                message="缺少 id=raw 的源：生成器与管线按此约定查找原始数据",
            )
        )
    errors += _display_name_errors(project)
    errors += _data_step_errors(project)
    errors += _training_errors(project)
    errors += _brief_errors(project)
    errors += _budget_errors(project)
    return errors


def patch_spec(project_dir: Path, sections: dict[str, dict[str, Any]]) -> Path:
    """改 project.yaml 的若干段（如 runtime）：只动给的字段，其余保持原样。

    改完必须仍然合法——不合法的 Spec 写回去会让工程直接跑不起来。
    """
    from ftflow.core import locks

    # patch_spec 是 read-modify-write：并发调用会丢更新（审查发现原先无锁）。
    # 与 apply_edit 共用 edit:<name>，工程在 workspace/projects/<name> 下时用
    # workspace 根，独立测试目录则用目录自身。
    root = project_dir.parents[1] if project_dir.parent.name == "projects" else project_dir
    with locks.acquire(root, (f"edit:{project_dir.name}",)):
        path = project_dir / "project.yaml"
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise FtwError(f"读取 project.yaml 失败：{exc}", code=2) from exc
        if not isinstance(raw, dict):
            raise FtwError("project.yaml 顶层必须是映射", code=2)
        for name, values in sections.items():
            section = raw.get(name)
            if not isinstance(section, dict):
                section = {}
                raw[name] = section
            section.update(values)
        errors = validate_mapping(raw)
        if errors:
            raise FtwError(
                f"改动落不进 Spec：{errors[0].message}", code=2, hint=f"位置 {errors[0].loc}"
            )
        atomic_write_text(path, yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
        return path


def _validate_project_mapping(raw: dict[str, Any]) -> tuple[Project, list[SpecError]]:
    """单次校验并返回 Project 与全部错误（避免 load_project 重复 model_validate）。"""
    try:
        project = Project.model_validate(raw)
    except ValidationError as exc:
        return _default_project(), [
            SpecError(loc=_loc(err["loc"]), message=str(err["msg"])) for err in exc.errors()
        ]
    errors = _semantic_errors(project)
    return (project if not errors else _default_project()), errors


def validate_mapping(raw: dict[str, Any]) -> list[SpecError]:
    """校验一个已解析的 project.yaml；返回全部错误，不在第一条停下。"""
    _, errors = _validate_project_mapping(raw)
    return errors


def _default_project() -> Project:
    """字段齐全的默认 Project。

    校验失败时用它占位：调用方读 project.metadata 之类属性不会 AttributeError。
    """
    return Project(
        metadata=Metadata(name="invalid"),
        data=DataSpec(
            sources=[Source(id="raw", type="local", path="datasets/source/raw.jsonl")],
            pipeline=[PipelineStep(id="split")],
        ),
        model=ModelSpec(id="unknown"),
        training=TrainingSpec(steps=[TrainingStep()]),
    )


def load_project(path: Path) -> tuple[Project, list[SpecError]]:
    """读取并校验 project.yaml。YAML 解析失败也折算成一条 SpecError。

    出错时返回的仍是字段齐全的默认 Project（见 _default_project），属性访问始终安全。
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return _default_project(), [SpecError(loc=str(path), message=f"读取失败: {exc}")]
    if not isinstance(raw, dict):
        return _default_project(), [SpecError(loc=str(path), message="顶层必须是映射")]
    return _validate_project_mapping(raw)
