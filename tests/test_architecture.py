"""架构 fitness check：core 不反向依赖，也不得按引擎名分支（AGENTS §3.1/§3.3）。"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "fitness_check.sh"


def test_fitness_check_script_passes() -> None:
    """门禁脚本自身要绿：分层被破坏时这里就红。"""
    result = subprocess.run(
        ["bash", str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
