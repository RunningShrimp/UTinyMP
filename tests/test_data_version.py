"""数据版本化：每次构建产出不可变版本，同输入同参数命中缓存，版本被删 validate 报错。"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from ftflow.core import runner
from ftflow.core.workspace import init_workspace, new_project, validate_project_file


def make_project(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def rows(count: int, offset: int = 0) -> list[dict]:
    return [
        {
            "question": f"订单 {1000 + offset + index} 什么时候到？",
            "answer": f"订单 {1000 + offset + index} 已发货。",
        }
        for index in range(count)
    ]


def write_rows(project: Path, data: list[dict]) -> None:
    target = project / "datasets" / "source" / "raw.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data), encoding="utf-8"
    )


def run_build(project: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "build_data.py"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )


def read_meta(project: Path, version: str) -> dict:
    path = project / "datasets" / "processed" / version / "dataset.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_build_produces_an_immutable_version(tmp_path: Path) -> None:
    """每次构建产出 datasets/processed/vNNN/、dataset.yaml 与一页结论。"""
    project = make_project(tmp_path)
    write_rows(project, rows(20))

    assert run_build(project).returncode == 0

    version_dir = project / "datasets" / "processed" / "v001"
    for name in ("train", "valid", "test"):
        assert (version_dir / f"{name}.jsonl").is_file()
    meta = read_meta(project, "v001")
    assert meta["version"] == "v001"
    assert meta["parent"] is None
    assert meta["rows"]["input"] == 20
    assert meta["seed"] == 42
    assert set(meta["hashes"]) == {"train", "valid", "test"}
    # 训练入口指向这一版。
    assert (project / "datasets" / "validated" / "train.jsonl").is_file()
    summary = (project / "reports" / "summary.md").read_text(encoding="utf-8")
    assert "v001" in summary
    assert len(summary.splitlines()) <= 40


def test_same_input_hits_the_cache(tmp_path: Path) -> None:
    """同一输入与同一参数重跑：命中缓存，产物哈希不变，也不新增版本。"""
    project = make_project(tmp_path)
    write_rows(project, rows(20))
    assert run_build(project).returncode == 0
    first = (project / "datasets" / "processed" / "v001" / "train.jsonl").read_bytes()

    result = run_build(project)

    assert result.returncode == 0
    assert "命中缓存" in result.stdout
    assert (project / "datasets" / "processed" / "v001" / "train.jsonl").read_bytes() == first
    assert not (project / "datasets" / "processed" / "v002").exists()


def test_changed_data_creates_a_new_version(tmp_path: Path) -> None:
    """改了输入再构建：出 v002，v001 原样不动。"""
    project = make_project(tmp_path)
    write_rows(project, rows(20))
    assert run_build(project).returncode == 0
    first = read_meta(project, "v001")

    write_rows(project, rows(20, offset=100))
    assert run_build(project).returncode == 0

    meta = read_meta(project, "v002")
    assert meta["parent"] == "v001"
    assert meta["build_key"] != first["build_key"]
    assert read_meta(project, "v001") == first


def test_validate_reports_a_deleted_data_version(tmp_path: Path) -> None:
    """训练引用的数据版本被删了，validate 要报错（PRD US-DATA-005）。"""
    project = make_project(tmp_path)
    write_rows(project, rows(20))
    assert run_build(project).returncode == 0
    shutil.rmtree(project / "datasets" / "processed" / "v001")

    errors = validate_project_file(project / "project.yaml")

    assert any("v001" in error for error in errors)


def test_credentials_point_at_the_data_version(tmp_path: Path) -> None:
    """命令凭证记着这次用的数据版本，事后能指回确切那份数据。"""
    project = make_project(tmp_path)
    write_rows(project, rows(20))
    assert run_build(project).returncode == 0

    credentials = runner.command_credentials(project, ["python", "build_data.py"], "data.build")

    assert credentials["dataset"]["version"] == "v001"
