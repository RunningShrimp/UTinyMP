"""drift：Spec↔生成物漂移检测与 code_wins/spec_wins 处置（ADR-0017 / 04-codegen §5）。

验收锚点：REQ-EDIT-005（手改 recipe → 字段级漂移 + code_wins 回写 Spec 后文件回
generated_clean）、#15（双 recipe 同源键两处同报）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ftflow.core import drift, edits
from ftflow.core.errors import EXIT_APPROVAL, FtwError
from ftflow.core.generator import SPEC_PARAM_MAP, render_files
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
