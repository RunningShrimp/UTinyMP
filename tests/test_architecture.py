"""架构 fitness check：core 不反向依赖，也不得按引擎名分支（AGENTS §3.1/§3.3）。"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "fitness_check.sh"


def _run_fitness(src_dir: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if src_dir is not None:
        env["FTFLOW_FITNESS_SRC_DIR"] = str(src_dir)
    return subprocess.run(
        ["bash", str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def _seed_tree(base: Path) -> Path:
    src = base / "ftflow"
    (src / "core").mkdir(parents=True)
    (src / "deploy").mkdir(parents=True)
    return src


def test_fitness_check_script_passes() -> None:
    """门禁脚本自身要绿：分层被破坏时这里就红。"""
    result = _run_fitness()

    assert result.returncode == 0, result.stdout + result.stderr


def test_fitness_check_allows_only_spec_engine_literals(tmp_path: Path) -> None:
    src = _seed_tree(tmp_path)
    (src / "core" / "spec.py").write_text(
        'ENGINE = "llamafactory"\n'
        "ALT = 'unsloth'\n"
        'RL = "unsloth_trl"\n'
        "RL_ALT = 'unsloth_trl'\n"
        'APPLE = "mlx"\n'
        "APPLE_ALT = 'mlx'\n",
        "utf-8",
    )

    result = _run_fitness(src)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("rel_path", "content"),
    [
        ("core/doctor.py", "from ftflow.adapters import llamafactory\n"),
        ("core/model_export.py", "from ftflow.adapters import llamafactory\n"),
        ("core/overview.py", "from ftflow.adapters import llamafactory\n"),
        ("core/runner.py", "from ftflow.adapters import container, llamafactory\n"),
        ("core/sweep.py", "from ftflow.adapters import llamafactory\n"),
        ("core/new_mod.py", "from ftflow.adapters import llamafactory\n"),
        ("core/sub/doctor.py", "from ftflow.adapters import container\n"),
        ("core/new_mod.py", "import importlib\nimportlib.import_module('ftflow.adapters.x')\n"),
        ("core/new_mod.py", "from ftflow.api import app\n"),
        ("core/new_mod.py", "from ..runtime import distill\n"),
        ("core/new_mod.py", "ENGINE = 'llamafactory'\n"),
        ("core/new_mod.py", 'ENGINE = "unsloth"\n'),
        ("core/new_mod.py", "ENGINE = 'unsloth'\n"),
        ("core/new_mod.py", 'ENGINE = "unsloth_trl"\n'),
        ("core/new_mod.py", "ENGINE = 'unsloth_trl'\n"),
        ("core/new_mod.py", 'ENGINE = "mlx"\n'),
        ("core/new_mod.py", "ENGINE = 'mlx'\n"),
        ("deploy/remote.py", "from ftflow.agent.service import LOG_TAIL_LIMIT, build_hash\n"),
        ("deploy/remote.py", "from ftflow.agent.tools import run_tool\n"),
        ("deploy/remote.py", "import importlib\nimportlib.import_module('ftflow.agent.service')\n"),
        ("deploy/dispatch.py", "from ftflow.agent.service import build_hash\n"),
        ("deploy/dispatch.py", "from ftflow.supervisor import daemon\n"),
        ("deploy/remote.py", "import importlib\nimportlib.import_module(\"ftflow.supervisor\")\n"),
        ("deploy/remote.py", "from ..supervisor import service\n"),
    ],
)
def test_fitness_check_rejects_violations(tmp_path: Path, rel_path: str, content: str) -> None:
    src = _seed_tree(tmp_path)
    target = src / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    result = _run_fitness(src)

    assert result.returncode != 0, f"expected failure for {rel_path}: {content}"

