"""Spec 校验：字段级报错与语义规则。"""

# 下面内嵌 PRD §10.3 的官方示例，必须逐字保留（含长行），故本文件放宽行长检查。
# ruff: noqa: E501

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.core.spec import load_project, validate_mapping

# PRD docs/spec/prd-v0.2.md §10.3 的最小示例，原样贴进来当夹具：
# 官方示例必须零错误通过，否则文档与实现对不上。
PRD_MINIMAL_EXAMPLE = """
apiVersion: ftflow/v1
kind: TrainingProject
metadata: {name: cs-bot, version: 0.1.0, generated_by: ftflow-0.1.0}
data:
  sources:
    - {id: raw, type: local, path: datasets/source/raw.jsonl}
  pipeline:
    - {id: inspect}
    - {id: normalize, with: {schema: chat, field_map: {question: user, answer: assistant}}}
    - {id: dedupe, with: {method: exact_then_minhash, threshold: 0.9}}
    - {id: quality_filter, with: {min_chars: 4, max_chars: 2048, language: zh}}
    - {id: split, with: {train: 0.9, valid: 0.05, test: 0.05, seed: 42}}
distill:
  enabled: true
  teacher:
    provider: deepseek            # 预设：deepseek / qwen / openai / vllm / ollama
    model: deepseek-reasoner
    base_url: ${DEEPSEEK_BASE_URL}
    api_key_env: DEEPSEEK_API_KEY
    params: {temperature: 0.7, top_p: 0.95, max_tokens: 8192}
  thinking: {capture: true, mode: full}       # full | answer_only
  tasks: {path: distill/tasks/seeds.jsonl, limit: 2000}
  budget: {usd: 20, tokens: 5000000, on_exceed: stop}
  concurrency: 4
  verify:
    executable: {enabled: true, timeout_s: 10}
    judge: {enabled: true, model: qwen-plus, rubric: correctness_then_format, threshold: 0.8, min_pass_rate: 0.7}
  output: {schema: chat, include_reasoning: true, max_cot_tokens: 4096}
runtime:
  mode: container                 # container | host（macOS MPS 冒烟用 host）
  engine: podman
  image: ftflow/trainer:llamafactory-0.9.2-cu121
  image_digest: sha256:...        # verify 校验实际运行镜像一致
  gpu: all                        # podman CDI
  restart: {max: 3, backoff_s: [10, 30, 60]}
  auto_fix: {enabled: true, whitelist: [reduce_batch, raise_grad_accum, lower_cutoff, retry_fetch, use_prev_checkpoint]}
model: {id: Qwen/Qwen2.5-0.5B-Instruct, source: modelscope}
training:
  steps:
    - {task: sft, method: qlora, backend: llamafactory}
  backend_options: {quantization: 4bit, cutoff_len: 1024}
  hyperparameters: {epochs: 1, lr: 1.0e-4, batch_size: 1, grad_accum: 8}
evaluation: {enabled: true, compare_with_base: true, metrics: [loss, perplexity, accuracy, f1], judge: {enabled: false}}
serve: {enabled: true, runtime: fastapi, max_batch_size: 1}
"""


def minimal(**overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": "demo"},
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": "datasets/source/raw.jsonl"}],
            "pipeline": [{"id": "inspect"}, {"id": "split", "with": {"train": 0.9}}],
        },
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct", "source": "modelscope"},
        "training": {"steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}]},
    }
    raw.update(overrides)
    return raw


def test_minimal_ok() -> None:
    assert validate_mapping(minimal()) == []


def test_prd_minimal_example_has_no_errors() -> None:
    """PRD §10.3 的官方示例必须零错误通过（含 distill.verify）。"""
    raw = yaml.safe_load(PRD_MINIMAL_EXAMPLE)
    assert validate_mapping(raw) == []


def test_agent_section_is_rejected() -> None:
    """Agent 属于平台：生成工程的 Spec 里出现 agent 段必须报错（ADR-0004）。"""
    errors = validate_mapping(minimal(agent={"mode": "assisted"}))
    assert [e.loc for e in errors] == ["/agent"]


def test_legacy_agent_fix_is_rejected() -> None:
    """不做向后兼容：旧的 runtime.agent_fix 必须报字段错误，不能静默映射。"""
    errors = validate_mapping(minimal(runtime={"agent_fix": {"enabled": True}}))
    assert [e.loc for e in errors] == ["/runtime/agent_fix"]


def test_unknown_top_level_field_is_reported() -> None:
    errors = validate_mapping(minimal(unknown_key=1))
    assert [e.loc for e in errors] == ["/unknown_key"]
    assert "extra" in errors[0].message.lower()


def test_bad_name_points_at_field() -> None:
    errors = validate_mapping(minimal(metadata={"name": "Bad_Name"}))
    assert [e.loc for e in errors] == ["/metadata/name"]


def test_duplicate_pipeline_id() -> None:
    raw = minimal()
    raw["data"]["pipeline"] = [{"id": "inspect"}, {"id": "inspect"}, {"id": "split"}]
    assert any("重复的步骤 id" in e.message for e in validate_mapping(raw))


def test_missing_split_is_semantic_error() -> None:
    raw = minimal()
    raw["data"]["pipeline"] = [{"id": "inspect"}]
    assert any("split" in e.message for e in validate_mapping(raw))


def test_missing_raw_source() -> None:
    raw = minimal()
    raw["data"]["sources"] = [{"id": "s3raw", "type": "local", "path": "x.jsonl"}]
    assert any("raw" in e.message for e in validate_mapping(raw))


@pytest.mark.parametrize("method", ["full", "lora", "qlora"])
def test_methods_accepted(method: str) -> None:
    raw = minimal()
    raw["training"]["steps"] = [{"task": "sft", "method": method, "backend": "llamafactory"}]
    assert validate_mapping(raw) == []


def test_multi_step_training_is_rejected() -> None:
    """多段串联本版不支持：宁可报错，也不让 plan 与产物各说各话。"""
    raw = minimal()
    raw["training"]["steps"] = [{"task": "sft"}, {"task": "sft"}]
    errors = validate_mapping(raw)
    assert [e.loc for e in errors] == ["/training/steps"]
    assert "多段串联" in errors[0].message


def test_unsupported_task_is_rejected() -> None:
    raw = minimal()
    raw["training"]["steps"] = [{"task": "grpo", "method": "qlora"}]
    errors = validate_mapping(raw)
    assert [e.loc for e in errors] == ["/training/steps/0/task"]
    assert "grpo" in errors[0].message


def test_unknown_data_step_is_rejected() -> None:
    """数据步骤白名单：validate 与 show --plan 必须说同一件事。"""
    raw = minimal()
    raw["data"]["pipeline"] = [{"id": "totally_unknown"}, {"id": "split"}]
    errors = validate_mapping(raw)
    assert [e.loc for e in errors] == ["/data/pipeline/0/id"]
    assert "split" in errors[0].message


def test_load_project_error_path_returns_usable_project(tmp_path: Path) -> None:
    """坏文件也要给出字段齐全的 Project：调用方读属性不该炸。"""
    path = tmp_path / "project.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    project, errors = load_project(path)
    assert errors and errors[0].message == "顶层必须是映射"
    assert project.metadata.name
    assert project.data.sources


def test_runtime_gpu_accepts_known_shapes() -> None:
    """gpu 值会拼进远端 shell（CDI 与 /dev 探测）：合法形态只有 all/none/卡号列表。"""
    for gpu in ("all", "none", "0", "0,1", "3,7,11"):
        raw = minimal(runtime={"gpu": gpu})
        assert validate_mapping(raw) == [], gpu


def test_runtime_gpu_rejects_shell_metacharacters() -> None:
    """引号与 shell 元字符在 Spec 边界就拒，错误定位到 /runtime/gpu。"""
    for gpu in ("'; rm -rf /", "all; id", "0 1", "$(x)", "", "all,nvidia*"):
        raw = minimal(runtime={"gpu": gpu})
        errors = validate_mapping(raw)
        assert [e.loc for e in errors] == ["/runtime/gpu"], gpu


def test_runtime_image_accepts_valid_and_rejects_metacharacters() -> None:
    """runtime.image 只收合法 OCI 镜像名，阻断 shell 元字符与空格（SEC-01）。"""
    for image in (
        "ftflow-runtime:0.1",
        "ftflow/trainer:llamafactory-0.9.2-cu121",
        "ghcr.io/org/image:v1.2.3",
        "python",
    ):
        assert validate_mapping(minimal(runtime={"image": image})) == [], image
    for bad in (
        "ftflow; rm -rf /",
        "$(whoami)",
        "img name:latest",
        "-leading-dash:0.1",
        "img:tag;id",
        "",
    ):
        errors = validate_mapping(minimal(runtime={"image": bad}))
        assert [e.loc for e in errors] == ["/runtime/image"], bad


def test_teacher_provider_anthropic_is_accepted() -> None:
    """Teacher.provider 允许 anthropic（EXT-05）。"""
    raw = minimal(
        distill={
            "enabled": True,
            "teacher": {"provider": "anthropic", "model": "claude-sonnet-4-5"},
        }
    )
    assert validate_mapping(raw) == []


def test_unsupported_backend_is_rejected() -> None:
    """首版仅支持 llamafactory，unsloth 在校验期指向 /training/steps/0/backend（EXT-08）。"""
    raw = minimal()
    raw["training"]["steps"] = [{"task": "sft", "method": "qlora", "backend": "unsloth"}]
    errors = validate_mapping(raw)
    assert [e.loc for e in errors] == ["/training/steps/0/backend"]
    assert "unsloth" in errors[0].message and "M8" in errors[0].message


def test_budget_legacy_usd_and_new_currency_variants() -> None:
    """Budget 兼容旧 usd，支持多币种 limit/currency、token_only 与 custom pricing。"""
    valid_pricing = {
        "input_per_million": 1.0,
        "output_per_million": 2.0,
        "currency": "USD",
        "source": "custom",
        "verified_on": "2026-12-27",
    }
    valid_budgets = (
        {"usd": 20, "tokens": 5000000, "on_exceed": "stop"},
        {"limit": 50, "currency": "CNY"},
        {"token_only": True, "tokens": 10000},
        {"limit": 10, "currency": "USD", "pricing": valid_pricing},
    )
    for budget in valid_budgets:
        assert validate_mapping(minimal(distill={"budget": budget})) == [], budget

    invalid_cases: list[tuple[dict[str, Any], str]] = [
        ({"usd": 10, "currency": "CNY"}, "/distill/budget/currency"),
        ({"usd": 10, "limit": 20}, "/distill/budget/limit"),
        ({"token_only": True}, "/distill/budget/tokens"),
        ({"currency": "EUR"}, "/distill/budget/currency"),
        ({"usd": float("nan")}, "/distill/budget/usd"),
        ({"usd": float("inf")}, "/distill/budget/usd"),
        ({"limit": float("nan")}, "/distill/budget/limit"),
        ({"limit": float("inf")}, "/distill/budget/limit"),
        (
            {"pricing": {**valid_pricing, "input_per_million": float("nan")}},
            "/distill/budget/pricing/input_per_million",
        ),
        (
            {"pricing": {**valid_pricing, "input_per_million": float("inf")}},
            "/distill/budget/pricing/input_per_million",
        ),
        (
            {"pricing": {**valid_pricing, "output_per_million": float("nan")}},
            "/distill/budget/pricing/output_per_million",
        ),
        (
            {"pricing": {**valid_pricing, "output_per_million": float("inf")}},
            "/distill/budget/pricing/output_per_million",
        ),
        (
            {"pricing": {**valid_pricing, "verified_on": "2" * 65}},
            "/distill/budget/pricing/verified_on",
        ),
    ]
    for budget, expected_loc in invalid_cases:
        errors = validate_mapping(minimal(distill={"budget": budget}))
        assert [e.loc for e in errors] == [expected_loc], (budget, errors)


def test_load_project_validates_once_and_patch_spec_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_project 仅调用一次 Project.model_validate；patch_spec 经 atomic_write_text 落盘。"""
    from ftflow.core import spec as spec_mod

    spec_path = tmp_path / "project.yaml"
    spec_path.write_text(yaml.safe_dump(minimal(), allow_unicode=True), encoding="utf-8")
    calls = 0
    orig_validate = spec_mod.Project.model_validate

    @classmethod  # type: ignore[misc]
    def _counting_validate(cls: type[spec_mod.Project], obj: Any, **kw: Any) -> spec_mod.Project:
        nonlocal calls
        calls += 1
        return orig_validate.__func__(cls, obj, **kw)  # type: ignore[attr-defined]

    monkeypatch.setattr(spec_mod.Project, "model_validate", _counting_validate)
    project, errors = spec_mod.load_project(spec_path)
    assert errors == []
    assert project.metadata.name == "demo"
    assert calls == 1

    written: list[Path] = []
    orig_atomic = spec_mod.atomic_write_text

    def _spy_atomic(path: Path, content: str, *, mode: int | None = None) -> None:
        written.append(path)
        orig_atomic(path, content, mode=mode)

    monkeypatch.setattr(spec_mod, "atomic_write_text", _spy_atomic)
    spec_mod.patch_spec(tmp_path, {"metadata": {"goal": "更新后的目标"}})
    assert written == [spec_path]

