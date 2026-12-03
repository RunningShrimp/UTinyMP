"""edits：基线、FileState 分类、统一落盘与外部改动登记（ADR-0017 / 04-codegen §2）。

验收锚点：REQ-EDIT-001（手改保护在分类层）、REQ-EDIT-003（verify 失败回滚）、
REQ-EDIT-004（禁改清单硬拦、磁盘无变化）、#16（per-project flock 互斥）。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from ftflow.core import edits, locks
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.spec import load_project, patch_spec
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    project = new_project(tmp_path, "demo", "客服售后", None)
    return tmp_path, project


def spec_of(project: Path):
    project_model, errors = load_project(project / "project.yaml")
    assert not errors
    return project_model


def audit_rows(root: Path) -> list[dict]:
    path = root / "agent" / "edits" / "demo.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# --- 基线与 FileState 五分类 ----------------------------------------------------


def test_baseline_init_records_rendered_files(tmp_path: Path) -> None:
    _root, project = make(tmp_path)
    edits.baseline_init(project)
    baseline = edits.baseline_read(project)
    assert "train/recipe.yaml" in baseline
    assert "recipes/llamafactory_sft.yaml" in baseline
    assert "ftflow.lock" in baseline


def test_classify_files_five_states(tmp_path: Path) -> None:
    _root, project = make(tmp_path)
    edits.baseline_init(project)
    states = edits.classify_files(project, spec_of(project))
    assert states["train/recipe.yaml"] == edits.FileState.GENERATED_CLEAN
    assert states["README.md"] == edits.FileState.GENERATED_CLEAN

    # user_added：不在可渲染集却存在的文件
    (project / "notes.md").write_text("# 手记\n", encoding="utf-8")
    states = edits.classify_files(project, spec_of(project))
    assert states["notes.md"] == edits.FileState.USER_ADDED

    # generated_modified：磁盘 != 基线（手改）
    (project / "README.md").write_text("# 手改\n", encoding="utf-8")
    states = edits.classify_files(project, spec_of(project))
    assert states["README.md"] == edits.FileState.GENERATED_MODIFIED

    # spec_ahead：磁盘 == 基线但 != 新渲染（Spec 改了未再生成）
    patch_spec(project, {"training": {"hyperparameters": {"epochs": 5}}})
    states = edits.classify_files(project, spec_of(project))
    assert states["train/recipe.yaml"] == edits.FileState.SPEC_AHEAD

    # diverged：手改 + Spec 再变
    recipe = project / "train" / "recipe.yaml"
    recipe.write_text(
        recipe.read_text(encoding="utf-8").replace(
            "num_train_epochs: 1", "num_train_epochs: 7"
        ),
        encoding="utf-8",
    )
    states = edits.classify_files(project, spec_of(project))
    assert states["train/recipe.yaml"] == edits.FileState.DIVERGED


def test_classify_without_baseline_conservative(tmp_path: Path) -> None:
    """无基线按保守口径：磁盘 != 渲染一律按手改（宁可误报，不静默覆盖）。"""
    _root, project = make(tmp_path)
    (project / "README.md").write_text("# 手改\n", encoding="utf-8")
    states = edits.classify_files(project, spec_of(project))
    assert states["README.md"] == edits.FileState.GENERATED_MODIFIED
    assert states["train/recipe.yaml"] == edits.FileState.GENERATED_CLEAN


# --- apply_edit 全链 ------------------------------------------------------------


def test_apply_edit_success_commits_and_audits(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    edits.baseline_init(project)
    fresh = (project / "README.md").read_text(encoding="utf-8") + "\n# 对话改的\n"
    result = edits.apply_edit(
        root, "demo", "README.md", fresh,
        source=edits.EditSource.AGENT, actor="tester",
    )
    assert result.applied and result.verify_passed and not result.rolled_back
    assert result.commit
    assert (project / "README.md").read_text(encoding="utf-8") == fresh
    rows = audit_rows(root)
    assert rows and rows[-1]["edit_id"] == result.edit_id
    assert rows[-1]["file"] == "README.md"
    assert rows[-1]["verify_passed"] is True
    assert rows[-1]["source"] == "agent"
    assert rows[-1]["commit"] == result.commit
    report = root / str(result.verify_report)
    assert report.is_file() and result.edit_id in report.name
    # 对话改码的内容视为手改（基线不刷新）：回到 generated_modified 受保护
    states = edits.classify_files(project, spec_of(project))
    assert states["README.md"] == edits.FileState.GENERATED_MODIFIED


def test_apply_edit_verify_failure_rolls_back_and_audits(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    old = (project / "requirements.txt").read_text(encoding="utf-8")
    result = edits.apply_edit(
        root, "demo", "requirements.txt", "flask\nrequests\n",
        source=edits.EditSource.GUI, actor="tester",
    )
    assert result.applied is False
    assert result.verify_passed is False
    assert result.rolled_back
    assert (project / "requirements.txt").read_text(encoding="utf-8") == old
    rows = audit_rows(root)
    assert rows[-1]["verify_passed"] is False
    assert rows[-1]["file"] == "requirements.txt"
    assert (root / str(result.verify_report)).is_file()


def test_apply_edit_noop_skips_verify(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    current = (project / "README.md").read_text(encoding="utf-8")
    result = edits.apply_edit(
        root, "demo", "README.md", current,
        source=edits.EditSource.AGENT, actor="tester",
    )
    assert result.applied is False and result.verify_passed is None
    assert audit_rows(root) == []


def test_apply_edit_forbidden_files_rejected_no_disk_change(tmp_path: Path) -> None:
    """REQ-EDIT-004：禁改清单硬拦，磁盘无变化、无审计行。"""
    root, project = make(tmp_path)
    lock_before = (project / "ftflow.lock").read_text(encoding="utf-8")
    for target in (
        "ftflow.lock",
        ".git/config",
        "datasets/processed/v001/data.jsonl",
        "datasets/validated/train.jsonl",
        "experiments/exp-001/summary.json",
        "artifacts/adapters/adapter.safetensors",
        "reports/leakage.json",
        "/etc/passwd",
        "../escape.yaml",
    ):
        with pytest.raises(FtwError) as denied:
            edits.apply_edit(
                root, "demo", target, "x",
                source=edits.EditSource.AGENT, actor="tester",
            )
        assert denied.value.code == EXIT_CONFIG
    assert (project / "ftflow.lock").read_text(encoding="utf-8") == lock_before
    assert audit_rows(root) == []


def test_apply_edit_source_validated(tmp_path: Path) -> None:
    root, _project = make(tmp_path)
    with pytest.raises(FtwError) as bad_source:
        edits.apply_edit(
            root, "demo", "README.md", "x", source="cron", actor="tester",
        )
    assert bad_source.value.code == EXIT_CONFIG


def test_apply_edit_flock_mutual_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#16 裁决：同工程并发落盘互斥（flock 第二方退 17）。"""
    root, project = make(tmp_path)
    real_verify = edits.verify_project
    fresh = (project / "README.md").read_text(encoding="utf-8") + "\n# 线程 A\n"
    entered = threading.Event()
    release = threading.Event()

    def slow_verify(project_dir: Path):
        entered.set()
        release.wait(timeout=10)
        return real_verify(project_dir)

    monkeypatch.setattr(edits, "verify_project", slow_verify)
    outcome: dict[str, object] = {}

    def worker() -> None:
        try:
            outcome["result"] = edits.apply_edit(
                root, "demo", "README.md", fresh,
                source=edits.EditSource.AGENT, actor="thread-a",
            )
        except FtwError as exc:  # pragma: no cover - 期望路径是成功
            outcome["error"] = exc

    thread = threading.Thread(target=worker)
    thread.start()
    assert entered.wait(timeout=10), "线程 A 未进入 verify（flock 未按预期持有）"
    with pytest.raises(FtwError) as denied:
        edits.apply_edit(
            root, "demo", "README.md", fresh + "\n# 线程 B\n",
            source=edits.EditSource.AGENT, actor="thread-b",
        )
    assert denied.value.code == locks.CONCURRENT_EXIT
    release.set()
    thread.join(timeout=10)
    result = outcome["result"]
    assert isinstance(result, edits.EditResult) and result.applied


# --- apply_regeneration（一批一验一提交） ----------------------------------------


def test_apply_regeneration_success_batch(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    edits.baseline_init(project)
    fresh = (project / "README.md").read_text(encoding="utf-8") + "\n<!-- 再生成 -->\n"
    result = edits.apply_regeneration(
        root, "demo", {"README.md": fresh},
        source=edits.EditSource.AGENT, actor="tester", reason="测试再生成",
    )
    assert result["verify_passed"] and result["commit"] and result["written"] == ["README.md"]
    rows = [row for row in audit_rows(root) if row["action"] == "regenerate"]
    assert len(rows) == 1 and rows[0]["edit_id"] == result["edit_id"]
    # 再生成落盘刷新基线（生成状态），磁盘==渲染 → generated_clean
    assert edits.baseline_read(project)["README.md"] == edits._sha256_text(fresh)


def test_apply_regeneration_verify_failure_rolls_back_whole_batch(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    readme_before = (project / "README.md").read_text(encoding="utf-8")
    recipe_before = (project / "train" / "recipe.yaml").read_text(encoding="utf-8")
    broken_recipe = recipe_before.replace(
        "model_name_or_path:", "model_path:"  # 缺 model_name_or_path → G4 error
    )
    result = edits.apply_regeneration(
        root, "demo",
        {"README.md": "# 改了\n", "train/recipe.yaml": broken_recipe},
        source=edits.EditSource.AGENT, actor="tester", reason="测试失败回滚",
    )
    assert result["verify_passed"] is False and result["rolled_back"]
    assert (project / "README.md").read_text(encoding="utf-8") == readme_before
    assert (project / "train" / "recipe.yaml").read_text(encoding="utf-8") == recipe_before
    rows = [row for row in audit_rows(root) if row["action"] == "regenerate"]
    assert {row["file"] for row in rows} == {"README.md", "train/recipe.yaml"}
    assert all(row["verify_passed"] is False for row in rows)


def test_revert_edits_restores_pre_states(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    before = (project / "README.md").read_text(encoding="utf-8")
    (project / "README.md").write_text("# 改坏\n", encoding="utf-8")
    (project / "extra.md").write_text("新增\n", encoding="utf-8")
    restored = edits.revert_edits(
        root, "demo", {"README.md": before, "extra.md": None},
        actor="tester", reason="测试回滚",
    )
    assert restored == ["README.md", "extra.md"]
    assert (project / "README.md").read_text(encoding="utf-8") == before
    assert not (project / "extra.md").exists()
    rows = [row for row in audit_rows(root) if row["action"] == "revert"]
    assert len(rows) == 2 and rows[0]["verify_passed"] is None


# --- record_external_changes（拉取式感知） ----------------------------------------


def test_record_external_changes_registers_and_dedupes(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    edits.baseline_init(project)
    (project / "README.md").write_text("# IDE 手改\n", encoding="utf-8")
    (project / "notes.md").write_text("便签\n", encoding="utf-8")
    records = edits.record_external_changes(project, actor="tester")
    by_file = {record["file"]: record for record in records}
    assert "README.md" in by_file and "notes.md" in by_file
    assert by_file["README.md"]["action"] == "external_modified"
    assert by_file["notes.md"]["action"] == "external_added"
    assert all(record["verify_passed"] is None for record in records)
    rows = audit_rows(root)
    assert any(row["action"] == "external_modified" for row in rows)
    # 同内容重复拉取不重复登记
    before = len(audit_rows(root))
    assert edits.record_external_changes(project) == []
    assert len(audit_rows(root)) == before
    # 再改一次出第二条
    (project / "README.md").write_text("# IDE 再改\n", encoding="utf-8")
    records = edits.record_external_changes(project)
    assert [record["action"] for record in records] == ["external_modified"]


# --- 符号链接越界（审查 P0） ---------------------------------------------------


def test_apply_edit_refuses_symlink_outside_project(tmp_path: Path) -> None:
    """工程内指向外部的符号链接不能成为读写工程外文件的通道。"""
    _root, project = make(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET", encoding="utf-8")
    (project / "leak.txt").symlink_to(outside)

    with pytest.raises(FtwError) as caught:
        edits.apply_edit(
            tmp_path, "demo", "leak.txt", "PWNED", source="gui", actor="human"
        )

    assert caught.value.code == EXIT_CONFIG
    assert outside.read_text(encoding="utf-8") == "SECRET"


def test_apply_edit_refuses_symlinked_parent_directory(tmp_path: Path) -> None:
    """中间目录是链接时同样拒绝（只查最后一段不够）。"""
    _root, project = make(tmp_path)
    outside = tmp_path / "outside-dir"
    outside.mkdir()
    (project / "custom").symlink_to(outside, target_is_directory=True)

    with pytest.raises(FtwError) as caught:
        edits.apply_edit(
            tmp_path, "demo", "custom/new.md", "# x", source="gui", actor="human"
        )

    assert caught.value.code == EXIT_CONFIG
    assert not (outside / "new.md").exists()


def test_is_forbidden_blocks_env_and_key_files_and_classify_prunes_large_dirs(
    tmp_path: Path,
) -> None:
    """SEC-09 + PERF-06：拒绝 .env/.env.*/.pem/.key；classify_files 跳过大目录但保留模板文件。"""
    for secret in (".env", "sub/.env", ".env.local", "config/.env.prod", "a.pem", "sub/k.key"):
        assert edits.is_forbidden(secret), secret
    assert not edits.is_forbidden("README.md")

    _root, project = make(tmp_path)
    (project / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (project / "artifacts" / "checkpoints" / "big.bin").parent.mkdir(parents=True, exist_ok=True)
    (project / "artifacts" / "checkpoints" / "big.bin").write_bytes(b"x" * 16)
    (project / "distill" / "cache" / "cached.json").write_text("{}", encoding="utf-8")
    (project / "datasets" / "source" / "raw.jsonl").write_text("{}\n", encoding="utf-8")

    states = edits.classify_files(project, spec_of(project))
    assert "ftflow.lock" in states
    assert "train/recipe.yaml" in states
    assert ".env" not in states
    assert "artifacts/checkpoints/big.bin" not in states
    assert "distill/cache/cached.json" not in states
    assert "datasets/source/raw.jsonl" not in states
