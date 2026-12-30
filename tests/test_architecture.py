"""架构 fitness check：core 不反向依赖，也不得按引擎名分支（AGENTS §3.1/§3.3）。"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "fitness_check.sh"


def _run_fitness(
    src_dir: Path | None = None,
    desktop_dir: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if src_dir is not None:
        env["FTFLOW_FITNESS_SRC_DIR"] = str(src_dir)
    if desktop_dir is not None:
        env["FTFLOW_FITNESS_DESKTOP_DIR"] = str(desktop_dir)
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


def _write_lines(path: Path, count: int, *, trailing_newline: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"# line {idx}" for idx in range(1, count + 1))
    if count > 0 and trailing_newline:
        body += "\n"
    path.write_text(body, encoding="utf-8")


@pytest.mark.parametrize(
    ("rel_path", "line_count", "trailing_newline", "should_pass"),
    [
        ("core/empty_mod.py", 0, False, True),
        ("core/ok_999.py", 999, True, True),
        ("core/bad_1000_nl.py", 1000, True, False),
        ("core/bad_1000_no_nl.py", 1000, False, False),
        ("deploy/remote_agent.py", 1200, True, True),
        ("core/remote_agent.py", 1000, True, False),
    ],
)
def test_fitness_check_line_count_ratchet(
    tmp_path: Path,
    rel_path: str,
    line_count: int,
    trailing_newline: bool,
    should_pass: bool,
) -> None:
    """硬行数棘轮：<1000 行通过，>=1000 行（含无尾换行）拦截，白名单仅 ./deploy/remote_agent.py。"""
    src = _seed_tree(tmp_path)
    _write_lines(src / rel_path, line_count, trailing_newline=trailing_newline)

    result = _run_fitness(src)
    output = result.stdout + result.stderr
    if should_pass:
        assert result.returncode == 0, output
    else:
        assert result.returncode != 0, output
        assert f"{rel_path}: {line_count} lines (>= 1000)" in output


def test_fitness_check_rejects_missing_directories(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    res_missing = _run_fitness(missing)
    assert res_missing.returncode != 0
    assert "缺少源码目录" in (res_missing.stdout + res_missing.stderr)

    no_core = tmp_path / "no_core"
    (no_core / "deploy").mkdir(parents=True)
    res_no_core = _run_fitness(no_core)
    assert res_no_core.returncode != 0
    assert "缺少目录" in (res_no_core.stdout + res_no_core.stderr)

    no_deploy = tmp_path / "no_deploy"
    (no_deploy / "core").mkdir(parents=True)
    res_no_deploy = _run_fitness(no_deploy)
    assert res_no_deploy.returncode != 0
    assert "缺少目录" in (res_no_deploy.stdout + res_no_deploy.stderr)


def test_fitness_check_resolves_relative_src_dir_from_caller_cwd(tmp_path: Path) -> None:
    src = _seed_tree(tmp_path)
    (src / "core" / "ok.py").write_text("VALUE = 1\n", encoding="utf-8")
    env = dict(os.environ)
    env["FTFLOW_FITNESS_SRC_DIR"] = "ftflow"
    ok = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr

    _write_lines(src / "core" / "too_big.py", 1000)
    bad = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "core/too_big.py: 1000 lines (>= 1000)" in (bad.stdout + bad.stderr)


@pytest.mark.parametrize(
    ("rel_path", "line_count", "trailing_newline", "should_pass"),
    [
        ("crates/core/src/empty.rs", 0, False, True),
        ("crates/core/src/ok_999.rs", 999, True, True),
        ("crates/core/src/bad_1000_nl.rs", 1000, True, False),
        ("crates/core/src/bad_1000_no_nl.rs", 1000, False, False),
        ("target/gen.rs", 1500, True, True),
        ("crates/a/target/debug/gen.rs", 1500, True, True),
    ],
)
def test_fitness_check_rust_line_count_ratchet(
    tmp_path: Path,
    rel_path: str,
    line_count: int,
    trailing_newline: bool,
    should_pass: bool,
) -> None:
    """Rust 硬行数棘轮：<1000 行通过，>=1000 行拦截（零白名单），自动剪枝 target/ 目录。"""
    desktop = tmp_path / "desktop"
    desktop.mkdir()
    _write_lines(desktop / rel_path, line_count, trailing_newline=trailing_newline)

    result = _run_fitness(desktop_dir=desktop)
    output = result.stdout + result.stderr
    if should_pass:
        assert result.returncode == 0, output
    else:
        assert result.returncode != 0, output
        assert f"{rel_path}: {line_count} lines (>= 1000)" in output


def test_fitness_check_desktop_dir_validation_and_relative_cwd(tmp_path: Path) -> None:
    missing = tmp_path / "missing_desktop"
    res_missing = _run_fitness(desktop_dir=missing)
    assert res_missing.returncode != 0
    assert "缺少桌面目录" in (res_missing.stdout + res_missing.stderr)

    desktop = tmp_path / "desk"
    (desktop / "src").mkdir(parents=True)
    _write_lines(desktop / "src" / "main.rs", 10)
    env = dict(os.environ)
    env["FTFLOW_FITNESS_DESKTOP_DIR"] = "desk"
    ok = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr

    _write_lines(desktop / "src" / "too_big.rs", 1000)
    bad = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "src/too_big.rs: 1000 lines (>= 1000)" in (bad.stdout + bad.stderr)


