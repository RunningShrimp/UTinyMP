"""生成物契约验收：干净工程通过，各类破坏各被对应检查抓到。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ftflow.cli.main import main as cli_main
from ftflow.core.verify import CHECKS, split_notes, summarize, verify_project
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def checks(project: Path) -> set[str]:
    return {issue.check for issue in verify_project(project)}


def test_clean_project_passes(tmp_path: Path) -> None:
    project = make(tmp_path)
    assert verify_project(project) == []
    grouped = summarize([])
    assert set(CHECKS) <= set(grouped)


def test_g6_catches_agent_section(tmp_path: Path) -> None:
    """生成工程里写 agent 段会被 G6 抓到。"""
    project = make(tmp_path)
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    spec["agent"] = {"mode": "assisted"}
    (project / "project.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    assert "G6" in checks(project)


def test_g6_catches_agent_dirs(tmp_path: Path) -> None:
    """生成工程里出现 proposals/ 或 experiments/agent/ 也算越界。"""
    project = make(tmp_path)
    (project / "proposals").mkdir()
    assert "G6" in checks(project)


def test_g1_catches_platform_import(tmp_path: Path) -> None:
    project = make(tmp_path)
    script = project / "build_data.py"
    script.write_text(script.read_text(encoding="utf-8") + "\nimport ftflow\n", encoding="utf-8")
    assert "G1" in checks(project)


def test_g1_catches_comma_style_import(tmp_path: Path) -> None:
    """逗号式与相对导入也算 import 平台包。"""
    project = make(tmp_path)
    script = project / "build_data.py"
    script.write_text(
        script.read_text(encoding="utf-8") + "\nimport os, ftflow\n", encoding="utf-8"
    )
    assert "G1" in checks(project)


def test_g1_catches_relative_import(tmp_path: Path) -> None:
    project = make(tmp_path)
    script = project / "build_data.py"
    script.write_text(
        script.read_text(encoding="utf-8") + "\nfrom . import ftflow\n", encoding="utf-8"
    )
    assert "G1" in checks(project)


def test_g2_requires_exact_command_line(tmp_path: Path) -> None:
    """子串不算：README 写 bash launch.sh 不能顶替 bash launch.sh --dry-run。"""
    project = make(tmp_path)
    readme = project / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace(
            "bash launch.sh --dry-run", "bash launch.sh"
        ),
        encoding="utf-8",
    )
    assert "G2" in checks(project)


def test_g3_catches_absolute_path(tmp_path: Path) -> None:
    project = make(tmp_path)
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    spec["data"]["sources"][0]["path"] = "/Users/rs/data/raw.jsonl"
    (project / "project.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    assert {"G3", "G5"} & checks(project)


def test_g3_catches_quoted_absolute_path(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "notes.txt").write_text('SRC="/opt/data/raw.jsonl"\n', encoding="utf-8")
    assert "G3" in checks(project)


def test_g3_catches_windows_path(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "notes.txt").write_text("RAW = C:\\Users\\rs\\data\n", encoding="utf-8")
    assert "G3" in checks(project)


def test_g3_ignores_prose_with_absolute_path(tmp_path: Path) -> None:
    """散文里的路径不是路径依赖：目标与说明不该把发布门禁挡住。"""
    project = make(tmp_path)
    readme = project / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8") + "\n数据放在 /usr/local/share\n", encoding="utf-8"
    )
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    spec["metadata"]["goal"] = "处理 /usr/local/share 的数据"
    (project / "project.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    assert "G3" not in checks(project)


def test_g3_ignores_data_samples_in_proposals(tmp_path: Path) -> None:
    """提案里带真实数据样例：样例里的路径不是运行依赖。"""
    project = make(tmp_path)
    proposals = project / "proposals"
    proposals.mkdir(parents=True, exist_ok=True)
    (proposals / "schema-v1.yaml").write_text(
        "fields:\n  - samples:\n      - '报错 /usr/local/bin/python: not found'\n",
        encoding="utf-8",
    )
    assert "G3" not in checks(project)


def test_g4_catches_unpinned_requirement(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "requirements.txt").write_text("pyyaml\n", encoding="utf-8")
    assert "G4" in checks(project)


def test_g4_requires_ftflow_lock(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "ftflow.lock").unlink()
    assert "G4" in checks(project)


def test_template_drift_is_a_note_not_a_failure(tmp_path: Path) -> None:
    """模板更新后旧工程仍能通过验收：漂移只提示，不阻断（否则 verify 对存量工程全废）。"""
    project = make(tmp_path)
    lock_path = project / "ftflow.lock"
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    lock["templates"]["hash"] = "deadbeefdeadbeef"
    lock_path.write_text(
        yaml.safe_dump(lock, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    errors, notes = split_notes(verify_project(project))
    assert "G4" not in {issue.check for issue in errors}
    assert any("旧模板集" in note.message for note in notes)


def test_g4_catches_commented_out_dependency(tmp_path: Path) -> None:
    """注释掉的依赖等于没钉死。"""
    project = make(tmp_path)
    path = project / "requirements.txt"
    path.write_text(
        path.read_text(encoding="utf-8").replace("torch==2.15.0", "# torch==2.15.0"),
        encoding="utf-8",
    )
    assert "G4" in checks(project)


def test_g4_catches_dependency_missing_from_requirements(tmp_path: Path) -> None:
    """工程代码 import 的包必须被钉住，否则 G4 是空的。"""
    project = make(tmp_path)
    path = project / "requirements.txt"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("peft==0.18.1\n", ""), encoding="utf-8")
    issues = verify_project(project)
    assert "G4" in {issue.check for issue in issues}
    assert any("peft" in issue.message for issue in issues)


def test_g4_catches_empty_segment(tmp_path: Path) -> None:
    project = make(tmp_path)
    path = project / "requirements.txt"
    path.write_text(
        path.read_text(encoding="utf-8") + "\n# --- extra ---\n", encoding="utf-8"
    )
    assert "G4" in checks(project)


def test_g4_requires_recipe_in_train_dir(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "train" / "recipe.yaml").unlink()
    assert "G4" in checks(project)


def test_g5_catches_syntax_error(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "build_data.py").write_text("def broken(:\n", encoding="utf-8")
    assert "G5" in checks(project)


def test_g5_reports_failed_standalone_run(tmp_path: Path) -> None:
    """独立运行失败要带出退出码，stdout/stderr 尾巴能定位。"""
    project = make(tmp_path)
    (project / "build_data.py").write_text(
        "import sys\nprint('boom', file=sys.stderr)\nsys.exit(3)\n", encoding="utf-8"
    )
    issues = [issue for issue in verify_project(project) if issue.check == "G5"]
    assert any("退出码 3" in issue.message for issue in issues)


def test_g5_accepts_missing_data_source(tmp_path: Path) -> None:
    """新工程没有数据源，build_data.py 退出码 4 是正常状态，不算违约。"""
    project = make(tmp_path)
    assert "G5" not in checks(project)


def test_non_mapping_project_yaml_is_reported_not_crashed(tmp_path: Path) -> None:
    project = make(tmp_path)
    (project / "project.yaml").write_text("- a\n- b\n", encoding="utf-8")
    issues = verify_project(project)
    assert "SPEC" in {issue.check for issue in issues}
    assert any("顶层必须是映射" in issue.message for issue in issues)


def test_missing_project_yaml_reports_spec(tmp_path: Path) -> None:
    issues = verify_project(tmp_path)
    assert [issue.check for issue in issues] == ["SPEC"]


def test_verify_skips_heavy_artifact_and_cache_dirs(tmp_path: Path) -> None:
    """SEC-14：verify 跳过 artifacts/experiments/reports/datasets/processed 等大目录。"""
    project = make(tmp_path)
    skipped_files = (
        project / "artifacts" / "checkpoints" / "dummy.py",
        project / "experiments" / "exp-001" / "notes.txt",
        project / "reports" / "extra.txt",
        project / "datasets" / "processed" / "v001" / "notes.txt",
        project / "distill" / "cache" / "cached.txt",
        project / "distill" / "traces" / "trace.txt",
    )
    for path in skipped_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("import ftflow\nPATH = '/Users/ignored/file.bin'\n", encoding="utf-8")
    assert verify_project(project) == []


def test_serve_app_playground_features_pass_standalone_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-UX-002：含 use_adapter / disable_adapter / --idle-timeout 的 serve/app.py 过 G1–G6。"""
    project = make(tmp_path)
    serve_code = (project / "serve" / "app.py").read_text(encoding="utf-8")
    assert "use_adapter" in serve_code
    assert "disable_adapter" in serve_code
    assert "--idle-timeout" in serve_code
    assert "idle_timeout_s" in serve_code

    assert verify_project(project) == []
    monkeypatch.chdir(tmp_path)
    assert cli_main(["verify", "demo", "--standalone"]) == 0
