"""容器执行：argv 形状默认测；真跑 podman 需要 FTFLOW_CONTAINER=1 且能访问 VM。"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from ftflow.adapters import container
from ftflow.core.workspace import init_workspace, new_project

integration = pytest.mark.skipif(
    os.environ.get("FTFLOW_CONTAINER") != "1",
    reason="需要 podman machine 与 danger-full-access；设置 FTFLOW_CONTAINER=1 后运行",
)


def test_build_command_mounts_only_project(tmp_path: Path) -> None:
    argv = container.build_command(tmp_path)
    assert argv[1:3] == ["run", "--rm"]
    assert f"{tmp_path}:/work" in argv
    assert argv[-2:] == ["python", "build_data.py"]
    assert container.IMAGE in argv


@integration
def test_container_runs_data_pipeline(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    raw = project / "datasets" / "source" / "raw.jsonl"
    rows = [
        {"question": f"订单 {1000 + index} 到哪了？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(20)
    ]
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    completed = subprocess.run(
        container.build_command(project), cwd=project, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert (project / "datasets" / "validated" / "train.jsonl").is_file()
    assert "数据构建完成" in completed.stdout
