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
    version: str = "0.1.0"
    generated_by: str = "ftflow-0.1.0"
    goal: str | None = None


class Source(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    type: Literal["local", "hf", "s3", "http", "db"]
    path: str


class PipelineStep(Strict):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    params: dict[str, Any] | None = Field(default=None, alias="with")


class DataSpec(Strict):
    sources: list[Source] = Field(min_length=1)
    pipeline: list[PipelineStep] = Field(min_length=1)


class Teacher(Strict):
    provider: Literal["deepseek", "qwen", "openai", "vllm", "ollama"]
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


class Budget(Strict):
    usd: float | None = Field(default=None, ge=0)
    tokens: int | None = Field(default=None, ge=0)
    on_exceed: Literal["stop", "ask"] = "stop"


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


class AgentFix(Strict):
    enabled: bool = False
    whitelist: list[str] = Field(default_factory=list)


class RuntimeSpec(Strict):
    mode: Literal["container", "host"] = "container"
    engine: Literal["podman", "docker"] = "podman"
    image: str | None = None
    image_digest: str | None = None
    gpu: str = "all"
    restart: Restart = Field(default_factory=Restart)
    agent_fix: AgentFix = Field(default_factory=AgentFix)


class ModelSpec(Strict):
    id: str
    source: Literal["modelscope", "hf", "local", "http"] = "modelscope"


class TrainingStep(Strict):
    task: Literal["sft", "dpo", "grpo"] = "sft"
    method: Literal["full", "lora", "qlora"] = "qlora"
    backend: Literal["llamafactory", "unsloth"] = "llamafactory"


class TrainingSpec(Strict):
    steps: list[TrainingStep] = Field(min_length=1)
    backend_options: dict[str, Any] = Field(default_factory=dict)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)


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


class AgentSpec(Strict):
    mode: Literal["assisted", "manual"] = "assisted"
    allow: list[str] = Field(default_factory=list)
    require_approval: list[str] = Field(default_factory=list)


class Project(Strict):
    apiVersion: Literal["ftflow/v1"] = "ftflow/v1"
    kind: Literal["TrainingProject"] = "TrainingProject"
    metadata: Metadata
    data: DataSpec
    distill: DistillSpec = Field(default_factory=DistillSpec)
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    model: ModelSpec
    training: TrainingSpec
    evaluation: EvaluationSpec = Field(default_factory=EvaluationSpec)
    serve: ServeSpec = Field(default_factory=ServeSpec)
    agent: AgentSpec = Field(default_factory=AgentSpec)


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
# 首版只承诺 SFT/LoRA/QLoRA + 单机；GRPO/DPO 走 ADR 另立里程碑（PRD §5.3 #1）。
SUPPORTED_TASKS = ("sft",)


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


def _training_errors(project: Project) -> list[SpecError]:
    """训练段的语义校验：单段、且任务在本版支持范围内。

    多段串联无法用 LLaMA-Factory 单段配方表达，与其让 plan 与产物各说各话，
    不如在校验期直接报错（PRD §15：方法串联先做扎实单段，training.steps 预留）。
    """
    errors: list[SpecError] = []
    if len(project.training.steps) > 1:
        errors.append(
            SpecError(
                loc="/training/steps",
                message=(
                    "本版本不支持多段串联训练：单段引擎配方无法表达多步"
                    "（PRD §15：先做扎实单段，training.steps 预留）"
                ),
            )
        )
    for index, step in enumerate(project.training.steps):
        if step.task not in SUPPORTED_TASKS:
            errors.append(
                SpecError(
                    loc=f"/training/steps/{index}/task",
                    message=(
                        f"本版本只支持 task={'/'.join(SUPPORTED_TASKS)}："
                        f"{step.task} 走 ADR 另立里程碑（PRD §5.3 #1）"
                    ),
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
    errors += _data_step_errors(project)
    errors += _training_errors(project)
    return errors


def patch_spec(project_dir: Path, sections: dict[str, dict[str, Any]]) -> Path:
    """改 project.yaml 的若干段（如 runtime）：只动给的字段，其余保持原样。

    改完必须仍然合法——不合法的 Spec 写回去会让工程直接跑不起来。
    """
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
    path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def validate_mapping(raw: dict[str, Any]) -> list[SpecError]:
    """校验一个已解析的 project.yaml；返回全部错误，不在第一条停下。"""
    try:
        project = Project.model_validate(raw)
    except ValidationError as exc:
        return [SpecError(loc=_loc(err["loc"]), message=str(err["msg"])) for err in exc.errors()]
    return _semantic_errors(project)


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
    errors = validate_mapping(raw)
    project = Project.model_validate(raw) if not errors else _default_project()
    return project, errors
