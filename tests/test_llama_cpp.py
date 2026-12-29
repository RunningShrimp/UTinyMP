"""llama.cpp 本地探测、离线回退与 fail-closed 安装桩单测（OQ-01 / REQ-EXP-102）。"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ftflow.core import llama_cpp
from ftflow.core.errors import EXIT_APPROVAL, EXIT_PREFLIGHT, FtwError
from ftflow.core.workspace import init_workspace


def test_default_manifest_empty_digests_and_fail_closed_install(tmp_path: Path) -> None:
    """默认清单留空 SHA-256；confirm=False 退 6，confirm=True fail-closed 退 10。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")

    assert llama_cpp.RELEASE_MANIFEST
    for asset in llama_cpp.RELEASE_MANIFEST.values():
        assert asset.sha256 == ""
        assert asset.convert_script_sha256 == ""
        assert asset.verified is False

    status = llama_cpp.probe_status(root)
    assert status["download_available"] is False
    assert status["manifest_verified"] is False
    assert status["env_var"] == "FTFLOW_LLAMA_CPP_DIR"

    with pytest.raises(FtwError) as unconfirmed:
        llama_cpp.install_llama_cpp(root, options=llama_cpp.InstallOptions(confirm=False))
    assert unconfirmed.value.code == EXIT_APPROVAL

    with pytest.raises(FtwError) as confirmed:
        llama_cpp.install_llama_cpp(root, options=llama_cpp.InstallOptions(confirm=True))
    assert confirmed.value.code == EXIT_PREFLIGHT
    assert "FTFLOW_LLAMA_CPP_DIR" in (confirmed.value.hint or "")


def test_detect_platform_key_maps_known_systems(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llama_cpp.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: "arm64")
    assert llama_cpp.detect_platform_key() == "darwin-arm64"

    monkeypatch.setattr(llama_cpp.platform, "system", lambda: "Linux")
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: "amd64")
    assert llama_cpp.detect_platform_key() == "linux-x86_64"

    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: "aarch64")
    assert llama_cpp.detect_platform_key() == "linux-arm64"


def test_find_tool_precedence_and_symlink_cache_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FTFLOW_LLAMA_CPP_DIR > 非软链工作区缓存 > PATH；probe_status 使用 find_spec。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    monkeypatch.delenv(llama_cpp.ENV_LLAMA_CPP_DIR, raising=False)

    platform_key = llama_cpp.detect_platform_key()
    cache_tool_dir = root / llama_cpp.CACHE_REL_ROOT / llama_cpp.PINNED_TAG / platform_key / "bin"
    cache_tool_dir.mkdir(parents=True)
    cached_q = cache_tool_dir / llama_cpp.QUANTIZE_BINARY
    cached_q.write_bytes(b"cached-q")
    cached_c = cache_tool_dir / llama_cpp.CONVERT_SCRIPT
    cached_c.write_text("# convert\n", encoding="utf-8")

    # 缓存命中优于 PATH
    path_q = tmp_path / "path-q"
    path_q.write_bytes(b"path")
    assert (
        llama_cpp.find_tool(
            llama_cpp.QUANTIZE_BINARY, root=root, which=lambda _name: str(path_q)
        )
        == cached_q.resolve()
    )

    # 环境变量命中优于缓存
    env_dir = tmp_path / "custom_llama"
    (env_dir / "bin").mkdir(parents=True)
    env_q = env_dir / "bin" / llama_cpp.QUANTIZE_BINARY
    env_q.write_bytes(b"env-bin")
    monkeypatch.setenv(llama_cpp.ENV_LLAMA_CPP_DIR, str(env_dir))
    assert llama_cpp.find_tool(llama_cpp.QUANTIZE_BINARY, root=root) == env_q.resolve()

    monkeypatch.setattr(
        llama_cpp.importlib.util,
        "find_spec",
        lambda name: object() if name == "gguf" else None,
    )
    status = llama_cpp.probe_status(root)
    assert status["gguf_python_available"] is True
    assert status["installed"] is True

    # 缓存根替换为软链时必须拒绝读取
    monkeypatch.delenv(llama_cpp.ENV_LLAMA_CPP_DIR, raising=False)
    sym_root = tmp_path / "ws_sym"
    init_workspace(sym_root, "ws_sym")
    outside = tmp_path / "outside"
    (outside / "tools" / "llama.cpp" / llama_cpp.PINNED_TAG / platform_key).mkdir(parents=True)
    (
        outside / "tools" / "llama.cpp" / llama_cpp.PINNED_TAG / platform_key / "llama-quantize"
    ).write_bytes(b"evil")
    shutil.rmtree(sym_root / "cache")
    (sym_root / "cache").symlink_to(outside)
    assert (
        llama_cpp.find_tool(llama_cpp.QUANTIZE_BINARY, root=sym_root, which=lambda _n: None)
        is None
    )
