"""数据 Agent 竖切：画像 → schema 提案 → 清洗提案与 diff。

对应 US-UI-002（画像）、US-AGENT-001（schema 建议）、US-AGENT-002（清洗策略）。
边界也在测里：Agent 只写 proposals/，datasets/ 一个字节都不能动。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from ftflow.cli.main import main

RAW_ROWS = [
    {"instruction": "订单 1001 到哪了？", "output": "订单 1001 已发货，预计明天到。"},
    {"instruction": "订单 1002 到哪了？", "output": "订单 1002 已发货，预计明天到。"},
    {"instruction": "订单 1003 到哪了？", "output": "订单 1003 已发货，预计明天到。"},
    # 与第 1 行完全重复：画像要算出重复行，清洗提案据此给去重步骤。
    {"instruction": "订单 1001 到哪了？", "output": "订单 1001 已发货，预计明天到。"},
    # 正文过短：画像要算出过短行，清洗提案据此加 quality_filter。
    {"instruction": "?", "output": "好"},
]


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    return tmp_path


@pytest.fixture()
def raw_file(tmp_path: Path) -> Path:
    path = tmp_path / "raw.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in RAW_ROWS),
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def demo(workspace: Path, raw_file: Path) -> Path:
    """带数据的工程：ftflow new --data 之后画像与生成说明已经在位。"""
    assert main(["new", "demo", "--goal", "客服问答", "--data", str(raw_file)]) == 0
    return workspace / "projects" / "demo"


def _tree_digest(root: Path) -> str:
    """目录内容摘要：用来证明 Agent 没动 datasets/。"""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def test_new_with_data_writes_profile_and_generation(demo: Path) -> None:
    """PRD §5 入口 A：导入数据后自动出画像与生成说明。"""
    profile_path = demo / "reports" / "profile.json"
    generation_path = demo / "reports" / "generation.md"
    assert profile_path.is_file()
    assert generation_path.is_file()

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    assert profile["apiVersion"] == "ftflow.dev/v1"
    assert profile["kind"] == "DataProfile"
    assert profile["source"] == "datasets/source/raw.jsonl"
    assert profile["rows"] == len(RAW_ROWS)
    assert profile["token_method"] == "chars/4 (estimate)"
    names = [field["name"] for field in profile["fields"]]
    assert "messages[].content" in names
    content = next(f for f in profile["fields"] if f["name"] == "messages[].content")
    assert content["present"] == len(RAW_ROWS)
    assert content["missing"] == 0
    assert content["length"]["p50"] > 0
    assert content["tokens"]["max"] >= content["tokens"]["min"]
    assert content["token_method"] == "chars/4 (estimate)"
    assert len(profile["preview"]) == len(RAW_ROWS)

    generation = generation_path.read_text(encoding="utf-8")
    assert "demo" in generation
    assert "客服问答" in generation
    assert "Qwen/Qwen2.5-0.5B-Instruct" in generation


def test_data_profile_refreshes_after_data_change(
    demo: Path, workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """数据后来变了要能刷新画像。"""
    source = demo / "datasets" / "source" / "raw.jsonl"
    source.write_text(source.read_text(encoding="utf-8") + json.dumps(RAW_ROWS[0]) + "\n",
                      encoding="utf-8")
    capsys.readouterr()
    assert main(["data", "profile", "demo"]) == 0
    capsys.readouterr()
    profile = json.loads((demo / "reports" / "profile.json").read_text(encoding="utf-8"))
    assert profile["rows"] == len(RAW_ROWS) + 1


def test_agent_dry_run_writes_schema_proposal(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """US-AGENT-001：判断 + 置信度 + 证据 + 待确认点；无 LLM key 也产出。"""
    capsys.readouterr()
    assert main(["agent", "data", "demo", "--dry-run"]) == 0
    capsys.readouterr()
    path = demo / "proposals" / "schema-v1.yaml"
    assert path.is_file()
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert payload["apiVersion"] == "ftflow.dev/v1"
    assert payload["kind"] == "DataSchemaProposal"
    assert payload["mode"] == "rule"
    assert len(payload["proposal_id"]) == 16
    assert payload["evidence"][0]["path"] == "reports/profile.json"
    fields = {field["name"]: field for field in payload["fields"]}
    content = fields["messages[].content"]
    assert content["type"] == "string"
    assert 0 < content["confidence"] <= 1
    assert content["evidence"].startswith("datasets/source/raw.jsonl:")
    assert content["samples"]
    assert content["open_questions"]


def test_agent_plan_writes_cleaning_proposal_and_diff(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """US-AGENT-002：步骤、参数、阈值、预期影响 + 与现有管线的 diff。"""
    capsys.readouterr()
    assert main(["agent", "data", "demo", "--plan"]) == 0
    capsys.readouterr()
    proposal_path = demo / "proposals" / "cleaning-v1.yaml"
    diff_path = demo / "proposals" / "cleaning-v1.diff"
    assert proposal_path.is_file()
    assert diff_path.is_file()

    payload = yaml.safe_load(proposal_path.read_text(encoding="utf-8"))
    assert payload["kind"] == "CleaningProposal"
    assert payload["mode"] == "rule"
    # 含删除类步骤：必须标要审批，并给影响行数估算。
    assert payload["requires_approval"] is True
    steps = {step["id"]: step for step in payload["steps"]}
    assert steps["dedupe"]["requires_approval"] is True
    assert steps["dedupe"]["expected_impact"]["rows"] >= 1
    assert steps["dedupe"]["params"]["threshold"] > 0
    assert steps["quality_filter"]["expected_impact"]["rows"] >= 1

    diff = diff_path.read_text(encoding="utf-8")
    assert diff.startswith("--- pipelines/data_pipeline.yaml\n")
    assert "+++ pipelines/data_pipeline.yaml" in diff
    assert "@@" in diff


def test_agent_does_not_touch_datasets(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Agent 边界：只写 proposals/，datasets/ 与 reports/ 里的画像都不许被改。"""
    datasets = demo / "datasets"
    before = _tree_digest(datasets)
    profile_before = (demo / "reports" / "profile.json").read_bytes()
    capsys.readouterr()
    assert main(["agent", "data", "demo", "--dry-run"]) == 0
    assert main(["agent", "data", "demo", "--plan"]) == 0
    capsys.readouterr()
    assert _tree_digest(datasets) == before
    assert (demo / "reports" / "profile.json").read_bytes() == profile_before


def test_agent_without_profile_fails(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """没有画像就没有提案：退出码 2，并提示先出画像。"""
    assert main(["new", "demo"]) == 0
    capsys.readouterr()
    assert main(["agent", "data", "demo", "--dry-run"]) == 2
    assert "画像" in capsys.readouterr().out


def test_agent_requires_mode_flag(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--dry-run 与 --plan 只能选一个；都不给就报错。"""
    capsys.readouterr()
    assert main(["agent", "data", "demo"]) == 2
    assert main(["agent", "data", "demo", "--dry-run", "--plan"]) == 2


def test_agent_json_envelope(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--json 信封可解析（PRD §10.4）。"""
    capsys.readouterr()
    assert main(["--json", "agent", "data", "demo", "--plan"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["code"] == 0
    assert payload["data"]["kind"] == "CleaningProposal"


@pytest.mark.skipif(shutil.which("patch") is None, reason="本机没有 patch")
def test_diff_is_applicable_by_patch(demo: Path) -> None:
    """产出的 diff 要能被 patch 读：--dry-run 能干净地打上。"""
    assert main(["agent", "data", "demo", "--plan"]) == 0
    result = subprocess.run(
        ["patch", "--dry-run", "-p0"],
        cwd=demo,
        input=(demo / "proposals" / "cleaning-v1.diff").read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
