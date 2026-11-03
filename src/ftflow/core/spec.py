"""Canonical Spec：project.yaml 的 Pydantic 模型与校验入口。

字段语义见 docs/spec/prd-v0.2.md §10.3；引擎私有参数走 backend_options，不进统一协议。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class SpecError(BaseModel):
    """一条校验失败：loc 用 JSON Pointer 风格，便于定位到字段。"""

    loc: str
    message: str

    def __str__(self) -> str:
        return f"{self.loc}: {self.message}"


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


class DistillSpec(Strict):
    enabled: bool = False
    teacher: Teacher | None = None
    thinking: Thinking = Field(default_factory=Thinking)
    tasks: DistillTasks | None = None
    budget: Budget = Field(default_factory=Budget)
    concurrency: int = Field(default=4, ge=1, le=64)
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
    out = ""
    for part in parts:
        out += f"[{part}]" if isinstance(part, int) else (part if not out else f".{part}")
    return out or "<root>"


def _semantic_errors(project: Project) -> list[SpecError]:
    errors: list[SpecError] = []
    seen: set[str] = set()
    for index, step in enumerate(project.data.pipeline):
        if step.id in seen:
            errors.append(
                SpecError(loc=f"data.pipeline[{index}].id", message=f"重复的步骤 id: {step.id}")
            )
        seen.add(step.id)

    if "split" not in seen:
        errors.append(
            SpecError(loc="data.pipeline", message="缺少 split 步骤：训练/验证/测试划分是入训前提")
        )

    source_ids = {source.id for source in project.data.sources}
    if "raw" not in source_ids:
        errors.append(
            SpecError(
                loc="data.sources",
                message="缺少 id=raw 的源：生成器与管线按此约定查找原始数据",
            )
        )
    return errors


def validate_mapping(raw: dict[str, Any]) -> list[SpecError]:
    """校验一个已解析的 project.yaml；返回全部错误，不在第一条停下。"""
    try:
        project = Project.model_validate(raw)
    except ValidationError as exc:
        return [SpecError(loc=_loc(err["loc"]), message=str(err["msg"])) for err in exc.errors()]
    return _semantic_errors(project)


def load_project(path: Path) -> tuple[Project, list[SpecError]]:
    """读取并校验 project.yaml。YAML 解析失败也折算成一条 SpecError。"""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return Project.model_construct(), [SpecError(loc=str(path), message=f"读取失败: {exc}")]
    if not isinstance(raw, dict):
        return Project.model_construct(), [SpecError(loc=str(path), message="顶层必须是映射")]
    errors = validate_mapping(raw)
    project = Project.model_validate(raw) if not errors else Project.model_construct()
    return project, errors
