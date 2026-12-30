"""drift：Spec↔生成物漂移检测与 code_wins/spec_wins 处置（ADR-0017 / 04-codegen §5）。

验收锚点：REQ-EDIT-005（手改 recipe → 字段级漂移 + code_wins 回写 Spec 后文件回
generated_clean）、#15（双 recipe 同源键两处同报）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ftflow.core import drift, edits
from ftflow.core.errors import EXIT_APPROVAL, FtwError
from ftflow.core.generator import SPEC_PARAM_MAP, apply_recommendation, render_files
from ftflow.core.selector import Choice, Hyperparams
from ftflow.core.spec import load_project, patch_spec
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    project = new_project(tmp_path, "demo", "客服售后", None)
    edits.baseline_init(project)
    return tmp_path, project


def load_spec(project: Path):
    project_model, errors = load_project(project / "project.yaml")
    assert not errors
    return project_model


def hand_edit_epochs(project: Path, value: int) -> None:
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        path = project / relative
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "num_train_epochs: 1", f"num_train_epochs: {value}"
            ),
            encoding="utf-8",
        )


def test_detect_drift_field_level_both_recipes(tmp_path: Path) -> None:
    """手改 recipe 字段：字段级 diff，双 recipe 同源键两处同报（#15）。"""
    _root, project = make(tmp_path)
    assert not drift.detect_drift(project).has_drift
    hand_edit_epochs(project, 7)
    report = drift.detect_drift(project)
    assert report.has_drift
    epochs_entries = [
        entry
        for entry in report.drifts
        if entry.pointer == "/training/hyperparameters/epochs"
    ]
    assert {entry.file for entry in epochs_entries} == {
        "train/recipe.yaml",
        "recipes/llamafactory_sft.yaml",
    }
    for entry in epochs_entries:
        assert entry.key == SPEC_PARAM_MAP["/training/hyperparameters/epochs"]
        assert entry.spec_value == 1  # Spec 仍是 1（渲染值）
        assert entry.code_value == 7  # 磁盘手改值
    assert report.to_dict()["count"] >= 2


def test_detect_drift_spec_ahead(tmp_path: Path) -> None:
    """Spec 改了未再生成：同样报字段级漂移（方向相反）。"""
    _root, project = make(tmp_path)
    patch_spec(project, {"training": {"hyperparameters": {"epochs": 5}}})
    report = drift.detect_drift(project)
    entries = [entry for entry in report.drifts if entry.pointer.endswith("/epochs")]
    assert len(entries) == 2
    assert all(entry.spec_value == 5 and entry.code_value == 1 for entry in entries)


def test_detect_drift_pipeline(tmp_path: Path) -> None:
    _root, project = make(tmp_path)
    patch_spec(project, {"data": {"pipeline": [
        {"id": "inspect"},
        {"id": "normalize", "params": {"schema": "chat"}},
        {"id": "dedupe", "params": {"method": "exact"}},
        {"id": "split", "params": {"train": 0.8, "valid": 0.1, "test": 0.1, "seed": 42}},
    ]}})
    report = drift.detect_drift(project)
    pointers = {entry.pointer for entry in report.drifts}
    assert "/data/pipeline/3/with/train" in pointers
    assert "/data/pipeline/3/with/valid" in pointers


def test_resolve_code_wins_migrates_hand_edit(tmp_path: Path) -> None:
    """REQ-EDIT-005：code_wins 回写 Spec 后，手改值进 project.yaml，文件回 generated_clean。"""
    root, project = make(tmp_path)
    hand_edit_epochs(project, 5)
    result = drift.resolve_code_wins(project, actor="tester")
    assert "/training/hyperparameters/epochs" in result["patched"]
    assert result["verify_passed"]
    loaded, errors = load_project(project / "project.yaml")
    assert not errors
    assert loaded.training.hyperparameters["epochs"] == 5
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        text = (project / relative).read_text(encoding="utf-8")
        assert "num_train_epochs: 5" in text
        rendered = render_files(load_spec(project))[relative]
        assert text == rendered  # 与当前 Spec 渲染一致
    states = edits.classify_files(project, load_spec(project))
    assert states["train/recipe.yaml"] == edits.FileState.GENERATED_CLEAN
    assert states["recipes/llamafactory_sft.yaml"] == edits.FileState.GENERATED_CLEAN
    assert not drift.detect_drift(project).has_drift
    # 审计行在案（reason=code_wins）
    audit_path = root / "agent" / "edits" / "demo.jsonl"
    assert "code_wins" in audit_path.read_text(encoding="utf-8")


def test_resolve_code_wins_no_drift_is_noop(tmp_path: Path) -> None:
    _root, project = make(tmp_path)
    result = drift.resolve_code_wins(project)
    assert result["patched"] == [] and result["commit"] == ""


def test_resolve_spec_wins_requires_confirmation_and_drops(tmp_path: Path) -> None:
    """spec_wins：涉及手改必须 confirmed=True，否则退 6；确认后丢弃清单留痕。"""
    _root, project = make(tmp_path)
    patch_spec(project, {"training": {"hyperparameters": {"epochs": 3}}})
    hand_edit_epochs(project, 7)
    with pytest.raises(FtwError) as denied:
        drift.resolve_spec_wins(project, actor="tester")
    assert denied.value.code == EXIT_APPROVAL
    # 手改还在
    assert "num_train_epochs: 7" in (project / "train/recipe.yaml").read_text(encoding="utf-8")
    result = drift.resolve_spec_wins(project, actor="tester", confirmed=True)
    assert set(result["dropped_edits"]) == {
        "train/recipe.yaml", "recipes/llamafactory_sft.yaml",
    }
    assert result["verify_passed"]
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        assert "num_train_epochs: 3" in (project / relative).read_text(encoding="utf-8")
    states = edits.classify_files(project, load_spec(project))
    assert states["train/recipe.yaml"] == edits.FileState.GENERATED_CLEAN


def test_resolve_spec_wins_clean_files_no_confirmation(tmp_path: Path) -> None:
    """无手改（spec_ahead）时 spec_wins 不需要确认，直接覆盖。"""
    _root, project = make(tmp_path)
    patch_spec(project, {"training": {"hyperparameters": {"epochs": 4}}})
    result = drift.resolve_spec_wins(project, actor="tester")
    assert result["dropped_edits"] == []
    assert result["verify_passed"]
    assert "num_train_epochs: 4" in (project / "train/recipe.yaml").read_text(encoding="utf-8")


def test_resolve_code_wins_method_roundtrip(tmp_path: Path) -> None:
    """手改 method（qlora→lora）：ft 逆推回 Spec，再生成后无漂移。"""
    _root, project = make(tmp_path)
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        path = project / relative
        text = path.read_text(encoding="utf-8")
        # 手改：去掉 quantization_bit 行（qlora 的 RECIPE_EXTRA），finetuning_type 已是 lora
        text = text.replace("quantization_bit: 4\n", "")
        path.write_text(text, encoding="utf-8")
    report = drift.detect_drift(project)
    assert any(entry.pointer == "/training/steps/0/method" for entry in report.drifts)
    result = drift.resolve_code_wins(project, actor="tester")
    loaded, errors = load_project(project / "project.yaml")
    assert not errors
    assert loaded.training.steps[0].method == "lora"
    assert result["verify_passed"]
    assert not drift.detect_drift(project).has_drift


def _sample_choice(*, warmup_ratio: float | None = None) -> Choice:
    kwargs: dict[str, object] = {} if warmup_ratio is None else {"warmup_ratio": warmup_ratio}
    return Choice(
        model="Qwen/Qwen3-4B",
        method="lora",
        precision="bf16",
        vram_est_gb=10.0,
        formula="4×2+2=10GB",
        hyperparams=Hyperparams(
            rank=16, alpha=32, lr=1.0e-4, epochs=3, cutoff_len=1024, bs=1, grad_accum=16, **kwargs
        ),
    )


def test_scheduler_warmup_no_legacy_drift_and_code_wins_roundtrip(tmp_path: Path) -> None:
    """REQ-FIX-003：旧工程缺 scheduler/warmup_ratio 零漂移；推荐写回后干净；
    双配方手改后检出并由 code_wins 迁回 Spec。"""
    _root, project = make(tmp_path)
    assert not drift.detect_drift(project).has_drift
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        text = (project / relative).read_text(encoding="utf-8")
        assert "lr_scheduler_type:" not in text and "warmup_ratio:" not in text

    apply_recommendation(project, _sample_choice(), "local")
    assert not drift.detect_drift(project).has_drift
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        path = project / relative
        updated = (
            path.read_text(encoding="utf-8")
            .replace("lr_scheduler_type: cosine", "lr_scheduler_type: linear")
            .replace("warmup_ratio: 0.03", "warmup_ratio: 0.1")
        )
        path.write_text(updated, encoding="utf-8")
    report = drift.detect_drift(project)
    for pointer, key, spec_val, code_val in (
        ("/training/hyperparameters/scheduler", "lr_scheduler_type", "cosine", "linear"),
        ("/training/hyperparameters/warmup_ratio", "warmup_ratio", 0.03, 0.1),
    ):
        entries = [entry for entry in report.drifts if entry.pointer == pointer]
        assert {entry.file for entry in entries} == {
            "train/recipe.yaml", "recipes/llamafactory_sft.yaml",
        }
        assert all(
            e.key == key and e.spec_value == spec_val and e.code_value == code_val for e in entries
        )

    result = drift.resolve_code_wins(project, actor="tester")
    assert "/training/hyperparameters/scheduler" in result["patched"]
    assert "/training/hyperparameters/warmup_ratio" in result["patched"]
    assert result["verify_passed"]
    loaded = load_spec(project)
    assert loaded.training.hyperparameters["scheduler"] == "linear"
    assert loaded.training.hyperparameters["warmup_ratio"] == 0.1
    states = edits.classify_files(project, loaded)
    assert states["train/recipe.yaml"] == edits.FileState.GENERATED_CLEAN
    assert states["recipes/llamafactory_sft.yaml"] == edits.FileState.GENERATED_CLEAN
    assert not drift.detect_drift(project).has_drift


def test_warmup_ratio_zero_roundtrip(tmp_path: Path) -> None:
    """falsy warmup_ratio=0.0 仍须显式写入双配方并无漂移往返。"""
    _root, project = make(tmp_path)
    apply_recommendation(project, _sample_choice(warmup_ratio=0.0), "local")
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        assert "warmup_ratio: 0.0" in (project / relative).read_text(encoding="utf-8")
    loaded = load_spec(project)
    assert loaded.training.hyperparameters["warmup_ratio"] == 0.0
    assert not drift.detect_drift(project).has_drift
    assert drift.resolve_code_wins(project, actor="tester")["patched"] == []
    assert edits.classify_files(project, loaded)["train/recipe.yaml"] == (
        edits.FileState.GENERATED_CLEAN
    )


def test_drift_ten_new_keys_zero_legacy_false_drift_and_detect_only_code_wins(
    tmp_path: Path,
) -> None:
    """新增 10 键在旧工程零假漂移；逐键篡改均检出且 code_wins 归入 unmigrated 只检测。"""
    _root, project = make(tmp_path)
    assert not drift.detect_drift(project).has_drift

    # 将工程切为 lora 并打开所有效率开关与 bf16，便于同时验证全部 10 个键
    patch_spec(
        project,
        {
            "training": {
                "steps": [
                    {
                        "task": "sft",
                        "method": "lora",
                        "precision": "bf16",
                        "lora": {"rank": 16, "alpha": 32, "target_modules": "all_linear"},
                    }
                ],
                "efficiency": {
                    "liger": True,
                    "flash_attn": True,
                    "packing": True,
                    "offload_optimizer": False,
                },
            }
        },
    )
    rendered = render_files(load_spec(project))
    for rel in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        (project / rel).write_text(rendered[rel], encoding="utf-8")
    edits.baseline_init(project)
    assert not drift.detect_drift(project).has_drift

    # 篡改全部 10 个键（补入 fp16 与 optim 冲突项）
    extra_tamper = (
        "\nfp16: true\noptim: adamw_8bit\n"
    )
    for rel in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        path = project / rel
        text = path.read_text(encoding="utf-8")
        text = (
            text.replace("lora_rank: 16", "lora_rank: 32")
            .replace("lora_alpha: 32", "lora_alpha: 64")
            .replace("lora_target: all", "lora_target: q_proj, v_proj")
            .replace("bf16: true", "bf16: false")
            .replace("enable_liger_kernel: true", "enable_liger_kernel: false")
            .replace("flash_attn: fa2", "flash_attn: sdpa")
            .replace("packing: true", "packing: false")
            .replace("neat_packing: true", "neat_packing: false")
        ) + extra_tamper
        path.write_text(text, encoding="utf-8")

    report = drift.detect_drift(project)
    detected_keys = {entry.key for entry in report.drifts}
    expected_keys = {key for _ptr, key in drift.EXTENDED_RECIPE_KEYS}
    assert expected_keys == {
        "lora_rank", "lora_alpha", "lora_target", "bf16", "fp16",
        "enable_liger_kernel", "flash_attn", "packing", "neat_packing", "optim",
    }
    assert expected_keys.issubset(detected_keys)

    result = drift.resolve_code_wins(project, actor="tester")
    joined = "\n".join(result["unmigrated"])
    for key in expected_keys:
        assert key in joined
    assert result["patched"] == []


def test_drift_unsloth_trl_no_false_positive_and_detects_edit(tmp_path: Path) -> None:
    """unsloth_trl 配方不含 finetuning_type/quantization_bit 时不得误报 method 漂移。"""
    _ws, project = make(tmp_path)
    proj = load_spec(project)
    step = proj.training.steps[0].model_dump(exclude_none=True)
    step["backend"] = "unsloth_trl"
    step["method"] = "lora"
    step["precision"] = "bf16"
    patch_spec(
        project,
        {"training": {**proj.training.model_dump(exclude_none=True), "steps": [step]}},
    )
    updated = load_spec(project)
    rendered = render_files(updated)
    assert "recipes/unsloth_trl.yaml" in rendered
    for rel in ("train/recipe.yaml", "recipes/unsloth_trl.yaml"):
        dest = project / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rendered[rel], encoding="utf-8")

    clean_report = drift.detect_drift(project)
    assert clean_report.drifts == ()

    unsloth_path = project / "recipes" / "unsloth_trl.yaml"
    original_text = unsloth_path.read_text(encoding="utf-8")
    tampered = original_text.replace(
        "model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct",
        "model_name_or_path: Qwen/Qwen3-8B",
    )
    assert tampered != original_text
    unsloth_path.write_text(tampered, encoding="utf-8")

    tampered_report = drift.detect_drift(project)
    assert any(
        entry.file == "recipes/unsloth_trl.yaml" and entry.key == "model_name_or_path"
        for entry in tampered_report.drifts
    )

