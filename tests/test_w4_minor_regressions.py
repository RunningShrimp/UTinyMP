"""Wave 4 非阻断 Minor 修复与边界回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

import ftflow
from ftflow.adapters import mlx, unsloth_trl
from ftflow.core import (
    generator,
    model_export,
    models,
    ports,
    rft_graders,
    selector,
    spec,
    template_guard,
)
from ftflow.core.errors import EXIT_CONFIG, EXIT_EXPORT, FtwError
from ftflow.core.workspace import init_workspace, new_project


def _make_project(tmp_path: Path, *, backend: str = "llamafactory") -> tuple[Path, Path]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project_dir = new_project(root, "demo", "回归测试工程", None)
    spec_path = project_dir / "project.yaml"
    data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    data["training"]["steps"][0]["backend"] = backend
    spec_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), "utf-8")
    return root, project_dir


def _write_fake_adapter(project_dir: Path) -> None:
    adapter_dir = project_dir / "artifacts" / "adapters" / "exp-001"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16}), encoding="utf-8"
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter")


def _sample_choice() -> selector.Choice:
    return selector.Choice(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        method="lora",
        precision="bf16",
        vram_est_gb=6.5,
        formula="test",
        hyperparams=selector.Hyperparams(rank=8, alpha=16, lr=2.0e-4, epochs=2, cutoff_len=1024),
    )


def test_rft_regex_handles_lone_surrogate_without_crash() -> None:
    """孤立代理字符 \\ud800 不应触发 UnicodeEncodeError 崩溃，须返回 0.0 / passed=False。"""
    grader = rft_graders.GraderSpec(
        name="surrogate_guard",
        rules=[
            rft_graders.GraderRule(
                id="re_check",
                kind="regex",
                params={"pattern": r"ok", "must_match": True},
            )
        ],
    )
    sample = rft_graders.GraderSample.model_construct(
        prompt="", response="prefix\ud800suffix", expected=None, metadata={}
    )
    result = rft_graders.evaluate_grader(grader, sample)
    assert result.score == 0.0
    assert result.passed is False
    assert len(result.outcomes) == 1
    assert result.outcomes[0].score == 0.0
    assert result.outcomes[0].passed is False
    assert "Unicode" in result.outcomes[0].reason

    pattern_grader = rft_graders.GraderSpec(
        name="surrogate_pattern_guard",
        rules=[
            rft_graders.GraderRule(
                id="re_pat",
                kind="regex",
                params={"pattern": "ok\ud800", "must_match": True},
            )
        ],
    )
    pat_result = rft_graders.evaluate_grader(
        pattern_grader, rft_graders.GraderSample(response="ok")
    )
    assert pat_result.score == 0.0
    assert pat_result.passed is False
    assert "Unicode" in pat_result.outcomes[0].reason


@pytest.mark.parametrize("bad_char", ["\n", "\x01", "\x7f"])
def test_spec_rejects_control_chars_in_grader_path(bad_char: str) -> None:
    """grader_path 包含任意 ASCII 控制字符时必须在 Spec 校验阶段拒绝。"""
    raw: dict[str, Any] = {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": "demo"},
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": "datasets/source/raw.jsonl"}],
            "pipeline": [{"id": "split"}],
        },
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct"},
        "training": {
            "steps": [
                {
                    "task": "grpo",
                    "grpo": {"grader_path": f"graders/check{bad_char}.py"},
                }
            ]
        },
    }
    errors = spec.validate_mapping(raw)
    assert [err.loc for err in errors] == ["/training/steps/0/grpo/grader_path"]


def test_template_guard_deep_json_and_single_tokenizer_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超深 JSON 嵌套安全返回 False；audit_project_template 仅读取一次 tokenizer_config.json。"""
    assert template_guard._is_valid_json_args("[" * 5000) is False

    _root, project_dir = _make_project(tmp_path)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>", "pad_token": "<|pad|>", "chat_template": "ok"}),
        encoding="utf-8",
    )
    train_path = project_dir / template_guard.TRAIN_JSONL_REL
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train_path.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_args, **_kw: snapshot)

    read_calls: list[str] = []
    orig_read = template_guard._read_safe_json

    def _spy_read(base_dir: Path, filename: str) -> dict[str, Any] | None:
        read_calls.append(filename)
        return orig_read(base_dir, filename)

    monkeypatch.setattr(template_guard, "_read_safe_json", _spy_read)
    audit = template_guard.audit_project_template(project_dir)
    assert audit.ok is True
    assert read_calls.count(template_guard.TOKENIZER_CONFIG_NAME) == 1


def test_model_export_rejects_zero_byte_mmproj(tmp_path: Path) -> None:
    """0 字节 mmproj 文件必须以 EXIT_EXPORT 拒绝。"""
    mmproj = tmp_path / model_export.MMPROJ_F16_NAME
    mmproj.write_bytes(b"")
    with pytest.raises(FtwError) as caught:
        model_export._assert_mmproj_present(mmproj)
    assert caught.value.code == EXIT_EXPORT
    assert "0 字节" in caught.value.message


def test_execute_export_under_job_mlx_writes_dequantize_cmd_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mlx 适配器走 _execute_export_under_job 时，cmd.json 须包含 --dequantize 等固定参数。"""
    root, project_dir = _make_project(tmp_path, backend="mlx")
    _write_fake_adapter(project_dir)
    plan = model_export._build_plan(root, "demo", model_export.ExportOptions(fmt="merged"))
    ports.reset_ports(clear_wirer=True)
    try:
        ftflow._register_default_wirer()
        monkeypatch.setattr(
            model_export,
            "_run_export_pipeline",
            lambda *_args, **_kw: model_export._PipelineOutcome(
                cleaned_intermediate=[], gguf_verification=None
            ),
        )
        monkeypatch.setattr(mlx, "version", lambda: "0.0.0-test")
        model_export._execute_export_under_job(plan, "job-mlx-1", "state/logs/job-mlx-1.log", None)
    finally:
        ports.reset_ports(clear_wirer=True)
        ftflow._register_default_wirer()

    cmd_payload = json.loads((plan.destination / model_export.CMD_NAME).read_text("utf-8"))
    merge_argv = cmd_payload["argv_steps"][0]
    assert any(arg.startswith("--model=") for arg in merge_argv)
    assert any(arg.startswith("--adapter-path=") for arg in merge_argv)
    assert any(arg.startswith("--save-path=") for arg in merge_argv)
    assert "--dequantize" in merge_argv


def test_apply_recommendation_preserves_multistep_and_step0_configs(tmp_path: Path) -> None:
    """3 步 sft->dpo->grpo 与 step-0 的 dpo/grpo 配置在 apply_recommendation 后完整保留。"""
    _root, project_dir = _make_project(tmp_path)
    spec_path = project_dir / "project.yaml"
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    raw["training"]["steps"] = [
        {"task": "sft", "method": "qlora", "backend": "llamafactory"},
        {"task": "dpo", "method": "lora", "backend": "unsloth_trl", "dpo": {"beta": 0.2}},
        {
            "task": "grpo",
            "method": "lora",
            "backend": "unsloth_trl",
            "grpo": {"loss_type": "dapo", "num_generations": 4},
        },
    ]
    spec_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), "utf-8")
    generator.apply_recommendation(project_dir, _sample_choice(), "lab")
    updated = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert [s["task"] for s in updated["training"]["steps"]] == ["sft", "dpo", "grpo"]
    assert updated["training"]["steps"][1]["dpo"]["beta"] == 0.2
    assert updated["training"]["steps"][2]["grpo"]["num_generations"] == 4

    for task, cfg_key, cfg_val in (
        ("dpo", "dpo", {"beta": 0.25, "loss_type": "ipo"}),
        ("grpo", "grpo", {"loss_type": "dr_grpo", "num_generations": 6}),
    ):
        raw["training"]["steps"] = [
            {"task": task, "method": "lora", "backend": "unsloth_trl", cfg_key: cfg_val}
        ]
        spec_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), "utf-8")
        generator.apply_recommendation(project_dir, _sample_choice(), "lab")
        step0 = yaml.safe_load(spec_path.read_text(encoding="utf-8"))["training"]["steps"][0]
        assert step0["task"] == task
        for key, expected in cfg_val.items():
            assert step0[cfg_key][key] == expected


def test_unsloth_trl_recipe_task_oversized_and_corrupt_yaml(tmp_path: Path) -> None:
    """超大配方抛 EXIT_CONFIG；损坏 YAML 安全回退 'sft'。"""
    oversized = tmp_path / "oversized.yaml"
    oversized.write_bytes(b"a" * (unsloth_trl.MAX_RECIPE_BYTES + 1))
    with pytest.raises(FtwError) as caught:
        unsloth_trl._recipe_task(oversized)
    assert caught.value.code == EXIT_CONFIG

    corrupt = tmp_path / "corrupt.yaml"
    corrupt.write_text("task: [unclosed", encoding="utf-8")
    assert unsloth_trl._recipe_task(corrupt) == "sft"


def test_select_engine_adapter_uses_single_lock_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """select_engine_adapter 只获取一次 _LOCK 完成适配器与默认名快照。"""

    class _CountingLock:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.enters = 0

        def __enter__(self) -> Any:
            self.enters += 1
            return self._inner.__enter__()

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

    class _Stub:
        KIND = "stub_a"

        def capability_problem(self, _dim: str, _val: str) -> str | None:
            return None

    ports.reset_ports(clear_wirer=True)
    try:
        ports.register_engine_adapter(_Stub(), default=True)
        spy = _CountingLock(ports._LOCK)
        monkeypatch.setattr(ports, "_LOCK", spy)
        chosen, _ = ports.select_engine_adapter(task="sft", method="lora", accelerator="cuda")
        assert chosen == "stub_a"
        assert spy.enters == 1
    finally:
        ports.reset_ports(clear_wirer=True)
        ftflow._register_default_wirer()
