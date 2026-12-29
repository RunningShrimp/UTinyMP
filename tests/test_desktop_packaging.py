"""Track D2 packaging & contract tests for Tauri 2 desktop shell and runtime bundler."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import struct
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_DIR = REPO_ROOT / "desktop"
SRC_TAURI = DESKTOP_DIR / "src-tauri"
ICONS_DIR = SRC_TAURI / "icons"
BUNDLER_PATH = DESKTOP_DIR / "scripts" / "prepare_python_runtime.py"


def _load_bundler() -> Any:
    spec = importlib.util.spec_from_file_location("prepare_python_runtime", BUNDLER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["prepare_python_runtime"] = module
    spec.loader.exec_module(module)
    return module


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    length, kind = struct.unpack(">I4s", raw[8:16])
    assert kind == b"IHDR" and length == 13
    width, height = struct.unpack(">II", raw[16:24])
    return int(width), int(height)


def test_cargo_manifests_and_no_pyinstaller() -> None:
    ws = tomllib.loads((DESKTOP_DIR / "Cargo.toml").read_text(encoding="utf-8"))
    assert ws["workspace"]["members"] == ["crates/ftflow-desktop-core", "src-tauri"]
    assert ws["workspace"]["default-members"] == ["crates/ftflow-desktop-core"]
    assert ws["workspace"]["resolver"] == "2"

    raw_tauri = (SRC_TAURI / "Cargo.toml").read_text(encoding="utf-8")
    assert "pyinstaller" not in raw_tauri.lower()
    assert "--onefile" not in raw_tauri.lower()
    pkg = tomllib.loads(raw_tauri)
    assert pkg["package"]["name"] == "ftflow-desktop"
    assert pkg["lib"]["name"] == "ftflow_desktop_lib"
    assert "tray-icon" in pkg["dependencies"]["tauri"]["features"]
    assert pkg["build-dependencies"]["tauri-build"]["version"] == "2"
    assert pkg["dependencies"]["ftflow-desktop-core"]["path"] == "../crates/ftflow-desktop-core"


def test_tauri_conf_and_capabilities_security() -> None:
    conf = json.loads((SRC_TAURI / "tauri.conf.json").read_text(encoding="utf-8"))
    assert conf["$schema"] == "https://schema.tauri.app/config/2"
    assert conf["productName"] == "ftflow"
    assert conf["identifier"] == "dev.ftflow.desktop"
    assert conf["app"]["windows"] == []
    csp = conf["app"]["security"]["csp"]
    assert "http://127.0.0.1:*" in csp
    assert "https://" not in csp
    assert "http://" not in csp.replace("http://127.0.0.1:*", "")
    assert set(conf["bundle"]["targets"]) >= {"msi", "nsis", "dmg", "app", "deb", "appimage"}
    assert conf["bundle"]["resources"] == ["resources/python-runtime", "resources/web-dist"]
    assert conf["bundle"]["macOS"]["minimumSystemVersion"] == "12.0"

    caps = json.loads((SRC_TAURI / "capabilities" / "default.json").read_text(encoding="utf-8"))
    assert caps["identifier"] == "default"
    assert caps["windows"] == ["main"]
    assert caps["remote"] == {"urls": ["http://127.0.0.1:*"]}
    perms = caps["permissions"]
    assert "core:default" in perms
    assert not any("shell" in p or "fs:" in p for p in perms)


def test_rust_shell_contracts() -> None:
    main_rs = (SRC_TAURI / "src" / "main.rs").read_text(encoding="utf-8")
    assert 'windows_subsystem = "windows"' in main_rs
    assert "ftflow_desktop_lib::run()" in main_rs

    lib_rs = (SRC_TAURI / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "token_consumed" in lib_rs and "swap(true" in lib_rs
    assert "initialization_script" in lib_rs
    assert ".on_navigation(" in lib_rs
    assert 'join("resources")' in lib_rs
    assert "validate_loopback_http_url" in lib_rs
    assert "shutdown_gracefully()" in lib_rs
    assert "prevent_close()" in lib_rs
    assert "?token=" not in lib_rs
    for label in ("显示主窗口", "在浏览器中打开", "查看后台任务状态", "安全退出（不停止训练任务）"):
        assert label in lib_rs
    assert "pyinstaller" not in lib_rs.lower()
    assert "shell=True" not in lib_rs


def test_desktop_icons_valid_magic_and_dimensions() -> None:
    assert _read_png_dimensions(ICONS_DIR / "32x32.png") == (32, 32)
    assert _read_png_dimensions(ICONS_DIR / "128x128.png") == (128, 128)
    assert _read_png_dimensions(ICONS_DIR / "128x128@2x.png") == (256, 256)

    ico = (ICONS_DIR / "icon.ico").read_bytes()
    reserved, ico_type, count = struct.unpack("<HHH", ico[:6])
    assert reserved == 0 and ico_type == 1 and count >= 3

    icns = (ICONS_DIR / "icon.icns").read_bytes()
    assert icns[:4] == b"icns"
    total_len = struct.unpack(">I", icns[4:8])[0]
    assert total_len == len(icns)
    assert b"ic07" in icns and b"ic08" in icns


def test_prepare_python_runtime_dry_run_and_verify(tmp_path: Path) -> None:
    dry = subprocess.run(
        [sys.executable, str(BUNDLER_PATH), "--dry-run", "--target-dir", str(tmp_path / "res")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    dry_data = json.loads(dry.stdout)
    assert dry_data["ok"] is True and dry_data["dry_run"] is True
    assert dry_data["manifest"]["bundler"] == "python-build-standalone+uv"

    target = tmp_path / "staged"
    py_bin = target / "python-runtime" / "python" / "bin" / "python3"
    py_bin.parent.mkdir(parents=True, exist_ok=True)
    py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    web_dist = target / "web-dist"
    web_dist.mkdir(parents=True, exist_ok=True)
    (web_dist / "index.html").write_text("<html></html>\n", encoding="utf-8")
    manifest = target / "runtime-manifest.json"
    manifest.write_text(json.dumps(dry_data["manifest"]), encoding="utf-8")

    ok = subprocess.run(
        [sys.executable, str(BUNDLER_PATH), "--verify", "--target-dir", str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr


def test_prepare_python_runtime_rejects_traversal_sha_and_pyinstaller(tmp_path: Path) -> None:
    bundler = _load_bundler()
    bad_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        payload = b"evil"
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(RuntimeError, match="不安全"):
        bundler.extract_python_archive(bad_tar, tmp_path / "out")

    good_tar = tmp_path / "good.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        payload = b"ok"
        info = tarfile.TarInfo(name="python/bin/python3")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    digest = hashlib.sha256(good_tar.read_bytes()).hexdigest()
    wrong = ("0" if digest[0] != "0" else "1") + digest[1:]
    with pytest.raises(RuntimeError, match="SHA-256"):
        bundler.verify_archive_sha256(good_tar, wrong)

    bad_cli = subprocess.run(
        [sys.executable, str(BUNDLER_PATH), "--dry-run", "--onefile"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cli.returncode == 2


def test_prepare_python_runtime_rejects_links_bombs_zst_and_missing_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundler = _load_bundler()
    for link_type, label in ((tarfile.SYMTYPE, "sym"), (tarfile.LNKTYPE, "hard")):
        tar_path = tmp_path / f"{label}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            info = tarfile.TarInfo(name=f"python/{label}")
            info.type = link_type
            info.linkname = "/etc/passwd"
            tf.addfile(info)
        with pytest.raises(RuntimeError, match="链接"):
            bundler.extract_python_archive(tar_path, tmp_path / f"out-{label}")

    sym_zip = tmp_path / "sym.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zinfo = zipfile.ZipInfo("python/link")
        zinfo.external_attr = 0o120777 << 16
        zf.writestr(zinfo, "/etc/passwd")
    with pytest.raises(RuntimeError, match="符号链接"):
        bundler.extract_python_archive(sym_zip, tmp_path / "out-zip-sym")

    zst_path = tmp_path / "python.tar.zst"
    zst_path.write_bytes(b"placeholder")
    with pytest.raises(RuntimeError, match="不支持"):
        bundler.extract_python_archive(zst_path, tmp_path / "out-zst")

    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w") as zf:
        zf.writestr("a.bin", b"A" * 32)
        zf.writestr("b.bin", b"B" * 32)
    monkeypatch.setattr(bundler, "MAX_SINGLE_FILE_BYTES", 16)
    with pytest.raises(ValueError, match="超限"):
        bundler.extract_python_archive(bomb_zip, tmp_path / "out-bomb-1")
    monkeypatch.setattr(bundler, "MAX_SINGLE_FILE_BYTES", 64)
    monkeypatch.setattr(bundler, "MAX_TOTAL_EXTRACTED_BYTES", 40)
    with pytest.raises(ValueError, match="累计"):
        bundler.extract_python_archive(bomb_zip, tmp_path / "out-bomb-2")

    _assert_wheel_requires_venv(tmp_path, bundler)


def _assert_wheel_requires_venv(tmp_path: Path, bundler: Any) -> None:
    target = tmp_path / "wheel-stage"
    py_bin = target / "python-runtime" / "python" / "bin" / "python3"
    py_bin.parent.mkdir(parents=True, exist_ok=True)
    py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    (target / "web-dist").mkdir(parents=True, exist_ok=True)
    (target / "web-dist" / "index.html").write_text("<html></html>\n", encoding="utf-8")
    manifest = target / "runtime-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": bundler.SCHEMA_VERSION,
                "bundler": "python-build-standalone+uv",
                "wheel": "ftflow-0.1.0-py3-none-any.whl",
            }
        ),
        encoding="utf-8",
    )
    cfg = bundler.PrepareConfig(target, None, None, None, None, manifest, False)
    with pytest.raises(RuntimeError, match="venv Python"):
        bundler.verify_staged_runtime(cfg)
    venv_py = target / "python-runtime" / "venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_text("#!/bin/sh\n", encoding="utf-8")
    assert bundler.verify_staged_runtime(cfg)["ok"] is True
