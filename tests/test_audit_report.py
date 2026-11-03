"""评测集重叠审计与 markdown 报告。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ftflow.cli.main import main
from ftflow.core import audit, report
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def write_rows(project: Path, name: str, prompts: list[str]) -> None:
    path = project / "datasets" / "validated" / f"{name}.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": prompt},
                      {"role": "assistant", "content": "答：" + prompt}]}
        for prompt in prompts
    ]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_exact_overlap_detected(tmp_path: Path) -> None:
    project = make(tmp_path)
    write_rows(project, "train", ["退款怎么处理"])
    write_rows(project, "valid", ["发货要多久"])
    write_rows(project, "test", ["退款怎么处理"])
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["overlaps"][0]["kind"] == "exact"
    assert result["overlaps"][0]["split"] == "train"


def test_near_duplicate_detected(tmp_path: Path) -> None:
    project = make(tmp_path)
    base = "订单显示已发货但三天没到，请帮我查一下物流并给出预计送达时间"
    write_rows(project, "train", [base])
    write_rows(project, "test", [base + "，谢谢"])
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["overlaps"][0]["kind"] == "near"


def test_clean_splits_pass(tmp_path: Path) -> None:
    project = make(tmp_path)
    write_rows(project, "train", ["退款怎么处理"])
    write_rows(project, "test", ["发票可以重开吗"])
    assert audit.audit_overlaps(project)["ok"] is True


def test_audit_cli_blocks_with_11(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    project = tmp_path / "projects" / "demo"
    write_rows(project, "train", ["退款怎么处理"])
    write_rows(project, "test", ["退款怎么处理"])
    assert main(["audit", "demo"]) == 11
    assert "重叠" in capsys.readouterr().out
    assert (project / "reports" / "leakage.json").is_file()


def build_evaluation(project: Path) -> None:
    payload = {
        "model": "demo", "device": "cpu", "rows": 2,
        "created_at": "2026-11-03T00:00:00+00:00",
        "base": {
            "loss": 3.5, "ppl": 33.1, "char_f1": 0.2,
            "samples": [
                {"prompt": "退款怎么处理", "gold": "走售后", "answer": "解释一下", "f1": 0.1},
                {"prompt": "发票重开", "gold": "可以", "answer": "可以", "f1": 1.0},
            ],
        },
        "finetuned": {
            "loss": 1.4, "ppl": 4.3, "char_f1": 0.6,
            "samples": [
                {"prompt": "退款怎么处理", "gold": "走售后", "answer": "走售后流程", "f1": 0.5},
                {"prompt": "发票重开", "gold": "可以", "answer": "可以", "f1": 1.0},
            ],
        },
    }
    path = project / "reports" / "evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_report_has_sections_and_budget(tmp_path: Path) -> None:
    project = make(tmp_path)
    build_evaluation(project)
    body = report.render_report(project)
    assert "# 评测报告" in body
    assert "## 结论" in body and "## 指标" in body
    assert "走售后流程" in body
    assert len(body.splitlines()) <= 60


def test_report_cli_writes_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    project = tmp_path / "projects" / "demo"
    build_evaluation(project)
    assert main(["report", "demo"]) == 0
    text = (project / "reports" / "report.md").read_text(encoding="utf-8")
    assert "评测报告" in text


def test_report_missing_evaluation_is_config_error(tmp_path: Path) -> None:
    project = make(tmp_path)
    with pytest.raises(Exception) as caught:
        report.render_report(project)
    assert "evaluation.json" in str(caught.value)
