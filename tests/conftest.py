"""测试共用夹具：工作区与带数据的工程。

数据里故意放一行重复与一行过短：画像要算出重复行与过短行，
清洗提案据此给出去重与 quality_filter 步骤，apply 才有东西可落。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
def fake_engine(tmp_path: Path) -> Path:
    """假的 llamafactory-cli：打印参数后按约定退出。

    shebang 是 /bin/sh（不是 python）：引擎解释器查不到，方法预检不拦。
    """
    path = tmp_path / "llamafactory-cli"
    path.write_text('#!/bin/sh\necho "fake-train $@"\nexit 0\n', encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture()
def demo(workspace: Path, raw_file: Path) -> Path:
    """带数据的工程：ftflow new --data 之后画像与生成说明已经在位。"""
    assert main(["new", "demo", "--goal", "客服问答", "--data", str(raw_file)]) == 0
    return workspace / "projects" / "demo"
