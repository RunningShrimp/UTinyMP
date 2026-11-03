"""数据导入：jsonl / json / csv → chat JSONL；坏行报告、原子写入。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ftflow.cli.main import main
from ftflow.core import importer
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服", None)


def test_jsonl_messages_passthrough(tmp_path: Path) -> None:
    project = make(tmp_path)
    source = tmp_path / "in.jsonl"
    source.write_text(
        json.dumps({"messages": [
            {"role": "user", "content": "退款"}, {"role": "assistant", "content": "走售后"},
        ]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report = importer.run_import(project, source)
    assert report["rows"] == 1
    target = project / "datasets" / "source" / "raw.jsonl"
    row = json.loads(target.read_text(encoding="utf-8").splitlines()[0])
    assert row["messages"][1]["content"] == "走售后"


def test_json_array_prompt_response(tmp_path: Path) -> None:
    project = make(tmp_path)
    source = tmp_path / "in.json"
    source.write_text(json.dumps([
        {"instruction": "退货怎么走", "output": "先申请售后"},
        {"prompt": "多久到", "response": "三天"},
    ], ensure_ascii=False), encoding="utf-8")
    report = importer.run_import(project, source)
    assert report["rows"] == 2
    assert report["format"] == "json"


def test_csv_with_aliases_and_bad_rows(tmp_path: Path) -> None:
    project = make(tmp_path)
    source = tmp_path / "in.csv"
    source.write_text("question,answer\n问1,答1\n只有问题,\n", encoding="utf-8")
    report = importer.run_import(project, source)
    assert report["rows"] == 1
    assert report["rejected"] == 1
    samples = report["rejected_samples"]
    assert samples and samples[0]["line"] == 3


def test_all_rejected_keeps_previous_file(tmp_path: Path) -> None:
    project = make(tmp_path)
    target = project / "datasets" / "source" / "raw.jsonl"
    target.write_text('{"messages": []}\n', encoding="utf-8")
    source = tmp_path / "bad.csv"
    source.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(FtwError) as caught:
        importer.run_import(project, source)
    assert caught.value.code == 3
    assert target.read_text(encoding="utf-8") == '{"messages": []}\n'


def test_missing_source_code_4(tmp_path: Path) -> None:
    project = make(tmp_path)
    with pytest.raises(FtwError) as caught:
        importer.run_import(project, tmp_path / "nope.jsonl")
    assert caught.value.code == 4


def test_cli_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    source = tmp_path / "in.jsonl"
    source.write_text(
        json.dumps({"prompt": "问", "response": "答"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    assert main(["import", "demo", "--source", str(source)]) == 0
    assert "导入 1 行" in capsys.readouterr().out
