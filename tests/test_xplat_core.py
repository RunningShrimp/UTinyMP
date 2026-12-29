"""跨平台核心原语、锁文件名编码、硬件/venv 探测与 AST 门禁测试（REQ-XPLAT-001）。"""

from __future__ import annotations

import ast
import ctypes
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ftflow.adapters import llamafactory
from ftflow.core import (
    _runner_runtime,
    hardware,
    llama_cpp,
    locks,
    platform_ops,
    runtime_plan,
    settings,
)
from ftflow.core.errors import EXIT_CONFIG, FtwError

CORE_DIR = Path(__file__).resolve().parent.parent / "src" / "ftflow" / "core"


# --- locks.py -----------------------------------------------------------------


def test_lock_filename_percent_encoding_and_disk_creation(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    assert locks.lock_path(root, "edit:demo").name == "edit%3Ademo.lock"
    assert locks.lock_path(root, "signal:job-1").name == "signal%3Ajob-1.lock"
    assert locks.lock_path(root, "gpu-0").name == "gpu-0.lock"
    assert locks.lock_path(root, "shared:gpu-all").name == "gpu-all.lock"
    assert locks.lock_path(root, "a%3Ab").name == "a%253Ab.lock"
    assert locks.lock_path(root, "a:b").name == "a%3Ab.lock"
    assert locks.lock_path(root, "a:b") != locks.lock_path(root, "a%3Ab")

    with locks.acquire(root, ("edit:demo",)):
        lock_files = [p.name for p in (root / locks.LOCK_DIR).iterdir()]
    assert lock_files == ["edit%3Ademo.lock"]
    assert all(":" not in name for name in lock_files)


@pytest.mark.parametrize(
    "bad_name",
    [
        "CON",
        "con",
        "nul.foo",
        "COM1",
        "lpt9.lock",
        "prn",
        "aux.txt",
        "demo.",
        "demo ",
        "demo\t",
        "shared:CON",
        "shared:demo.",
        "CON .txt",
        "nul \t.log",
        "a\nb",
        "a\tb",
        "a\x1fb",
        "a\x00b",
    ],
)
def test_lock_rejects_windows_reserved_and_trailing_dot_or_space(
    tmp_path: Path, bad_name: str
) -> None:
    with pytest.raises(FtwError) as caught:
        locks.lock_path(tmp_path / "ws", bad_name)
    assert caught.value.code == EXIT_CONFIG


# --- platform_ops.py ----------------------------------------------------------


def test_win32_lock_flags_and_error_mapping() -> None:
    assert platform_ops._win32_lock_flags(shared=False, blocking=False) == 0x3
    assert platform_ops._win32_lock_flags(shared=True, blocking=False) == 0x1
    assert platform_ops._win32_lock_flags(shared=False, blocking=True) == 0x2
    assert platform_ops._win32_lock_flags(shared=True, blocking=True) == 0x0

    err_lock = platform_ops._map_win32_lock_error(33)
    err_share = platform_ops._map_win32_lock_error(32)
    err_other = platform_ops._map_win32_lock_error(5)
    assert isinstance(err_lock, BlockingIOError)
    assert isinstance(err_share, BlockingIOError)
    assert isinstance(err_other, OSError) and not isinstance(err_other, BlockingIOError)


def test_platform_ops_win32_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert platform_ops.popen_pass_fds_kwargs((3, 4)) == (
        {} if sys.platform == "win32" else {"pass_fds": (3, 4)}
    )

    monkeypatch.setattr(platform_ops.sys, "platform", "win32")
    assert platform_ops.popen_pass_fds_kwargs((3, 4)) == {}
    venv = tmp_path / "venv"
    assert platform_ops.venv_executable(venv, "python") == venv / "Scripts" / "python.exe"
    assert platform_ops.venv_executable(venv, "tool.EXE") == venv / "Scripts" / "tool.EXE"
    assert platform_ops.current_pgrp() == os.getpid()
    assert platform_ops.child_pgid(4321) == 4321
    assert platform_ops.is_zombie(1234) is False

    monkeypatch.setattr(platform_ops.shutil, "which", lambda _cmd: None)
    platform_ops.restrict_private_mode(tmp_path / "secret.json")

    monkeypatch.setattr(platform_ops.sys, "platform", "linux")
    assert platform_ops.popen_pass_fds_kwargs((3, 4)) == {"pass_fds": (3, 4)}
    assert platform_ops.venv_executable(venv, "python") == venv / "bin" / "python"


def test_platform_ops_win32_kill_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform_ops.sys, "platform", "win32")
    run_calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: object) -> SimpleNamespace:
        run_calls.append(argv)
        return SimpleNamespace(returncode=0)

    kill_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(platform_ops.subprocess, "run", fake_run)
    monkeypatch.setattr(platform_ops.os, "kill", lambda pid, sig: kill_calls.append((pid, sig)))

    platform_ops.kill_process_group(999, force=True)
    assert run_calls == [["taskkill", "/T", "/F", "/PID", "999"]]

    platform_ops.kill_process_group(999, force=False)
    expected_sig = getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM)
    assert kill_calls == [(999, expected_sig)]


def test_platform_ops_win32_taskkill_nonzero_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform_ops.sys, "platform", "win32")
    monkeypatch.setattr(
        platform_ops.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1),
    )
    kill_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(platform_ops.os, "kill", lambda pid, sig: kill_calls.append((pid, sig)))

    monkeypatch.setattr(platform_ops, "process_alive", lambda _pid: True)
    platform_ops.kill_process_group(888, force=True)
    assert kill_calls == [(888, signal.SIGTERM)]

    kill_calls.clear()
    monkeypatch.setattr(platform_ops, "process_alive", lambda _pid: False)
    platform_ops.kill_process_group(888, force=True)
    assert kill_calls == []


def test_platform_ops_win32_restrict_private_mode_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(platform_ops.sys, "platform", "win32")
    monkeypatch.setattr(platform_ops.shutil, "which", lambda _cmd: "C:\\Windows\\icacls.exe")
    monkeypatch.setenv("USERNAME", "alice")
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(argv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(platform_ops.subprocess, "run", fake_run)
    secret = tmp_path / "secret.json"
    secret.write_text("{}", encoding="utf-8")
    script = tmp_path / "run.cmd"
    script.write_text("@echo off\n", encoding="utf-8")
    folder = tmp_path / "keys"
    folder.mkdir()

    platform_ops.restrict_private_mode(secret, mode=0o600)
    platform_ops.restrict_private_mode(script, mode=0o700)
    platform_ops.restrict_private_mode(folder, mode=0o700)

    assert calls == [
        ["C:\\Windows\\icacls.exe", str(secret), "/inheritance:r", "/grant:r", "alice:(M)"],
        ["C:\\Windows\\icacls.exe", str(script), "/inheritance:r", "/grant:r", "alice:(F)"],
        ["C:\\Windows\\icacls.exe", str(folder), "/inheritance:r", "/grant:r", "alice:(OI)(CI)F"],
    ]


def test_win32_ctypes_struct_sizes() -> None:
    # 自然对齐：OVERLAPPED = 2 * size_t + 2 * uint32 + void*（64 位 32 字节，32 位 20 字节）。
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    assert ctypes.sizeof(platform_ops._Overlapped) == 3 * ptr_size + 8
    # MEMORYSTATUSEX = 2 * uint32 + 7 * uint64 = 64 字节。
    assert ctypes.sizeof(hardware._MemoryStatusEx) == 64


def test_platform_ops_posix_liveness(monkeypatch: pytest.MonkeyPatch) -> None:
    assert platform_ops.process_alive(0) is False
    assert platform_ops.group_alive(0) is False
    if sys.platform == "win32":
        return
    assert platform_ops.process_alive(os.getpid()) is True
    monkeypatch.setattr(
        platform_ops.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="Z+\n"),
    )
    assert platform_ops.is_zombie(12345) is True

    monkeypatch.setattr(platform_ops.os, "kill", lambda _pid, _sig: None)
    assert platform_ops.process_alive(12345) is False

    monkeypatch.setattr(platform_ops.os, "killpg", lambda _pgid, _sig: None)
    monkeypatch.setattr(
        platform_ops.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="  42 Z\n  42 Z+\n"),
    )
    assert platform_ops.group_alive(42) is False


def test_platform_ops_is_zombie_handles_subprocess_error(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "win32":
        return

    def boom(*_args: object, **_kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd=["ps"], timeout=2.0)

    monkeypatch.setattr(platform_ops.subprocess, "run", boom)
    assert platform_ops.is_zombie(12345) is False


# --- hardware.py & settings.py ------------------------------------------------


def test_hardware_arch_case_insensitive_and_win32_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hardware._arch_of("AMD64") == "x86_64"
    assert hardware._arch_of("amd64") == "x86_64"
    assert hardware._arch_of("x86_64") == "x86_64"
    assert hardware._arch_of("ARM64") == "arm64"
    assert hardware._arch_of("aarch64") == "arm64"
    assert hardware._arch_of("riscv64") == "unknown"

    monkeypatch.setattr(hardware.sys, "platform", "win32")
    monkeypatch.setattr(hardware, "_windows_memory_gb", lambda: 64)
    assert hardware._memory_gb() == 64


def test_settings_skips_secrets_mode_check_on_win32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_file = tmp_path / "secrets.json"
    secret_file.write_text("{}", encoding="utf-8")
    os.chmod(secret_file, 0o644)
    monkeypatch.setattr(settings.sys, "platform", "win32")
    assert settings._check_and_fix_secrets_mode(secret_file) is None


# --- venv discovery -----------------------------------------------------------


def test_venv_discovery_uses_win32_scripts_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "ws" / "projects" / "demo"
    project.mkdir(parents=True)
    scripts = tmp_path / "ws" / ".cache" / "train-venv" / "Scripts"
    scripts.mkdir(parents=True)
    py_exe = scripts / "python.exe"
    py_exe.write_bytes(b"exe")
    cli_exe = scripts / "llamafactory-cli.exe"
    cli_exe.write_bytes(b"exe")
    home_venv = tmp_path / "home" / ".ftflow" / "venv" / "Scripts"
    home_venv.mkdir(parents=True)
    managed_py = home_venv / "python.exe"
    managed_py.write_bytes(b"exe")

    monkeypatch.delenv(_runner_runtime.EVAL_PYTHON_ENV, raising=False)
    monkeypatch.setattr(platform_ops.sys, "platform", "win32")
    monkeypatch.setattr(_runner_runtime.sys, "platform", "win32")
    monkeypatch.setattr(llamafactory.sys, "platform", "win32")
    monkeypatch.setattr(runtime_plan.Path, "home", lambda: tmp_path / "home")

    assert _runner_runtime.eval_python(project) == str(py_exe)
    assert llamafactory._discover_train_venv_binary(project) == str(cli_exe)
    assert runtime_plan._detect_managed_venv() == (True, str(managed_py))


# --- llama_cpp.py -------------------------------------------------------------


def test_llama_cpp_windows_manifest_and_exe_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset = llama_cpp.RELEASE_MANIFEST["windows-x86_64"]
    assert asset.archive_type == "zip"
    assert asset.verified is True
    assert len(asset.sha256) == 64 and llama_cpp.SHA256_HEX_RE.fullmatch(asset.sha256)
    assert asset.url.endswith("win-cpu-x64.zip")
    assert len(asset.convert_script_sha256) == 64
    assert llama_cpp.SHA256_HEX_RE.fullmatch(asset.convert_script_sha256)

    monkeypatch.setattr(llama_cpp.platform, "system", lambda: "Windows")
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: "AMD64")
    assert llama_cpp.detect_platform_key() == "windows-x86_64"
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: "x86_64")
    assert llama_cpp.detect_platform_key() == "windows-x86_64"

    monkeypatch.setattr(llama_cpp.sys, "platform", "win32")
    q_candidates = llama_cpp._tool_candidates(tmp_path, llama_cpp.QUANTIZE_BINARY)
    assert tmp_path / "bin" / "llama-quantize.exe" in q_candidates
    py_candidates = llama_cpp._tool_candidates(tmp_path, llama_cpp.CONVERT_SCRIPT)
    assert all(not p.name.endswith(".py.exe") for p in py_candidates)
    exe_candidates = llama_cpp._tool_candidates(tmp_path, "llama-quantize.exe")
    assert all(not p.name.endswith(".exe.exe") for p in exe_candidates)

    env_dir = tmp_path / "llama_win"
    (env_dir / "build" / "bin").mkdir(parents=True)
    win_q = env_dir / "build" / "bin" / "llama-quantize.exe"
    win_q.write_bytes(b"mz")
    monkeypatch.setenv(llama_cpp.ENV_LLAMA_CPP_DIR, str(env_dir))
    assert llama_cpp.find_tool(llama_cpp.QUANTIZE_BINARY) == win_q.resolve()


# --- AST guards ---------------------------------------------------------------


def _is_signal_sigkill(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "SIGKILL"
        and isinstance(node.value, ast.Name)
        and node.value.id == "signal"
    )


def test_core_ast_no_top_level_lock_imports_or_sigkill_defaults() -> None:
    for path in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert alias.name not in {"fcntl", "msvcrt"}, f"{path}: top-level {alias.name}"
            elif isinstance(stmt, ast.ImportFrom):
                assert stmt.module not in {"fcntl", "msvcrt"}, f"{path}: top-level {stmt.module}"
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defaults = [*node.args.defaults, *(d for d in node.args.kw_defaults if d)]
                for default in defaults:
                    assert not _is_signal_sigkill(default), (
                        f"{path}:{node.lineno} {node.name} uses signal.SIGKILL default"
                    )
