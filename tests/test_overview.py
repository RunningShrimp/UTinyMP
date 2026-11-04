"""工程概览：Spec 摘要、数据版本、最近 run、锁文件漂移与可用磁盘（PRD US-MGR-004）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ftflow.cli.main import main
from ftflow.core import overview, registry

EXIT_OK = 0
EXIT_CONFIG = 2


def test_show_reports_spec_data_and_runs(demo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """概览要一次给全：Spec、数据版本、最近 run、锁文件、磁盘。"""
    project = demo
    (project / "datasets" / "validated").mkdir(parents=True, exist_ok=True)
    (project / "datasets" / "validated" / "train.jsonl").write_text(
        '{"messages": [{"role": "user", "content": "x"}]}\n', encoding="utf-8"
    )

    assert main(["project", "show", "demo"]) == EXIT_OK

    output = capsys.readouterr().out
    assert "Spec：" in output
    assert "客服问答" in output
    assert "数据版本" in output
    assert "锁文件" in output
    assert "可用磁盘" in output


def test_show_json_has_structured_fields(demo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--json 给结构化字段：spec/data/runs/lock/disk。"""
    assert main(["project", "show", "demo", "--json"]) == EXIT_OK

    payload = json.loads(capsys.readouterr().out)
    data = payload["data"]
    assert data["name"] == "demo"
    assert data["spec"]["valid"] is True
    assert data["spec"]["model"]
    assert data["data"]["present"] is False
    assert data["lock"]["present"] is True
    assert data["disk"]["available"] is True


def test_show_detects_template_drift(demo: Path) -> None:
    """模板 hash 与当前不一致时报漂移（工程是旧模板生成的）。"""
    lock_path = demo / "ftflow.lock"
    payload = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    payload["templates"]["hash"] = "deadbeefdeadbeef"
    lock_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    drift = overview.lock_drift(demo)["drift"]

    assert any("模板 hash" in item for item in drift)


def test_show_missing_project_exits_2(demo: Path) -> None:
    """工程不存在就退 2，不给半截概览。"""
    assert main(["project", "show", "nope"]) == EXIT_CONFIG


def test_show_data_fingerprint_matches_registry(demo: Path) -> None:
    """概览里的数据指纹与登记表用的是同一套口径。"""
    assert overview.project_overview(demo.parent.parent, "demo")["data"] == (
        registry.data_fingerprint(demo)
    )
