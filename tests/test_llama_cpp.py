"""llama.cpp 本地探测、b13801 核验清单与 fail-closed 安全安装单测（REQ-EXP-102）。"""

from __future__ import annotations

import hashlib
import http.client
import io
import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest

from ftflow.core import llama_cpp
from ftflow.core.errors import EXIT_APPROVAL, EXIT_PREFLIGHT, FtwError
from ftflow.core.workspace import init_workspace


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_tar_gz(entries: list[tuple[str, bytes, int, bytes]]) -> bytes:
    """构建测试用 tar.gz；entry = (name, payload, mode, typeflag)。"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, payload, mode, typeflag in entries:
            info = tarfile.TarInfo(name=name)
            info.type = typeflag
            info.mode = mode
            if typeflag in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                info.linkname = payload.decode("utf-8")
                tf.addfile(info)
            elif typeflag == tarfile.DIRTYPE:
                tf.addfile(info)
            else:
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _build_zip(entries: list[tuple[str, bytes, int]]) -> bytes:
    """构建测试用 zip；entry = (name, payload, unix_mode)。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as zf:
        for name, payload, unix_mode in entries:
            info = zipfile.ZipInfo(name)
            info.external_attr = unix_mode << 16
            zf.writestr(info, payload)
    return buf.getvalue()


def _patch_manifest(
    monkeypatch: pytest.MonkeyPatch,
    platform_key: str,
    archive_bytes: bytes,
    script_bytes: bytes,
    archive_type: str = "tar.gz",
) -> llama_cpp.ReleaseAsset:
    asset = llama_cpp.ReleaseAsset(
        tag="b13801",
        platform_key=platform_key,
        url=f"https://github.com/ggml-org/llama.cpp/releases/download/b13801/test.{archive_type}",
        sha256=_sha256(archive_bytes),
        archive_type=archive_type,
        convert_script_url=llama_cpp.CONVERT_SCRIPT_URL,
        convert_script_sha256=_sha256(script_bytes),
        verified=True,
    )
    monkeypatch.setitem(llama_cpp.RELEASE_MANIFEST, platform_key, asset)
    return asset


def test_verified_manifest_b13801_entries_and_status(tmp_path: Path) -> None:
    """官方 b13801 清单四平台齐全、64 位十六进制摘要核验且 darwin-arm64 为 tar.gz。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")

    assert llama_cpp.PINNED_TAG == "b13801"
    assert set(llama_cpp.RELEASE_MANIFEST) == {
        "darwin-arm64",
        "linux-x86_64",
        "linux-arm64",
        "windows-x86_64",
    }
    assert llama_cpp.RELEASE_MANIFEST["darwin-arm64"].archive_type == "tar.gz"
    assert llama_cpp.RELEASE_MANIFEST["windows-x86_64"].archive_type == "zip"
    for asset in llama_cpp.RELEASE_MANIFEST.values():
        assert asset.tag == "b13801"
        assert asset.verified is True
        assert llama_cpp.SHA256_HEX_RE.fullmatch(asset.sha256)
        assert llama_cpp.SHA256_HEX_RE.fullmatch(asset.convert_script_sha256)
        assert asset.url.startswith("https://github.com/ggml-org/llama.cpp/releases/download/b13801/")
        assert asset.convert_script_url == llama_cpp.CONVERT_SCRIPT_URL

    status = llama_cpp.probe_status(root)
    assert status["manifest_verified"] is True
    assert status["download_available"] is True
    assert status["pinned_tag"] == "b13801"
    assert status["env_var"] == "FTFLOW_LLAMA_CPP_DIR"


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

    path_q = tmp_path / "path-q"
    path_q.write_bytes(b"path")
    found = llama_cpp.find_tool(
        llama_cpp.QUANTIZE_BINARY, root=root, which=lambda _name: str(path_q)
    )
    assert found == cached_q.resolve()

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


def test_offline_verified_tar_gz_and_zip_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """离线注入 fetcher 验证 tar.gz（含单层目录拍平）与 zip 安全安装及可执行位。"""
    monkeypatch.delenv(llama_cpp.ENV_LLAMA_CPP_DIR, raising=False)
    script_bytes = b"#!/usr/bin/env python3\nprint('convert')\n"

    root_tar = tmp_path / "ws_tar"
    init_workspace(root_tar, "ws_tar")
    tar_bytes = _build_tar_gz(
        [("llama-b13801/llama-quantize", b"#!/bin/sh\necho q\n", 0o644, tarfile.REGTYPE)]
    )
    tar_asset = _patch_manifest(
        monkeypatch, llama_cpp.detect_platform_key(), tar_bytes, script_bytes, "tar.gz"
    )
    payloads = {tar_asset.url: tar_bytes, tar_asset.convert_script_url: script_bytes}
    status_tar = llama_cpp.install_llama_cpp(
        root_tar,
        options=llama_cpp.InstallOptions(confirm=True, fetcher=lambda url, _m: payloads[url]),
    )
    assert status_tar["installed"] is True
    q_path = Path(status_tar["quantize_binary"])
    c_path = Path(status_tar["convert_script"])
    assert q_path.is_file() and c_path.is_file()
    if os.name == "posix":
        assert q_path.stat().st_mode & 0o111
        assert c_path.stat().st_mode & 0o111

    root_zip = tmp_path / "ws_zip"
    init_workspace(root_zip, "ws_zip")
    zip_bytes = _build_zip([("llama-b13801/llama-quantize", b"zip-q", 0o100644)])
    zip_asset = _patch_manifest(
        monkeypatch, llama_cpp.detect_platform_key(), zip_bytes, script_bytes, "zip"
    )
    zip_payloads = {zip_asset.url: zip_bytes, zip_asset.convert_script_url: script_bytes}
    status_zip = llama_cpp.install_llama_cpp(
        root_zip,
        options=llama_cpp.InstallOptions(confirm=True, fetcher=lambda url, _m: zip_payloads[url]),
    )
    assert status_zip["installed"] is True


def test_install_fail_closed_confirm_and_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """confirm=False 退 6；归档或脚本 SHA-256 不匹配退 10。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    with pytest.raises(FtwError) as unconfirmed:
        llama_cpp.install_llama_cpp(root, options=llama_cpp.InstallOptions(confirm=False))
    assert unconfirmed.value.code == EXIT_APPROVAL

    good_tar = _build_tar_gz([("llama-quantize", b"ok", 0o755, tarfile.REGTYPE)])
    good_script = b"# ok\n"
    asset = _patch_manifest(
        monkeypatch, llama_cpp.detect_platform_key(), good_tar, good_script, "tar.gz"
    )
    with pytest.raises(FtwError) as bad_arch:
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True,
                fetcher=lambda u, _m: b"tampered" if u == asset.url else good_script,
            ),
        )
    assert bad_arch.value.code == EXIT_PREFLIGHT

    with pytest.raises(FtwError) as bad_script:
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True,
                fetcher=lambda u, _m: good_tar if u == asset.url else b"tampered",
            ),
        )
    assert bad_script.value.code == EXIT_PREFLIGHT


def test_install_fail_closed_unverified_platform_and_symlink_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """未核验清单、不支持平台与软链缓存根均 fail-closed 退 10。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    good_tar = _build_tar_gz([("llama-quantize", b"ok", 0o755, tarfile.REGTYPE)])
    good_script = b"# ok\n"
    pkey = llama_cpp.detect_platform_key()

    monkeypatch.setitem(
        llama_cpp.RELEASE_MANIFEST,
        pkey,
        llama_cpp.ReleaseAsset(tag="b13801", platform_key=pkey, verified=False),
    )
    with pytest.raises(FtwError) as unverified:
        llama_cpp.install_llama_cpp(root, options=llama_cpp.InstallOptions(confirm=True))
    assert unverified.value.code == EXIT_PREFLIGHT
    assert llama_cpp.probe_status(root)["download_available"] is False

    monkeypatch.setattr(llama_cpp, "detect_platform_key", lambda: "freebsd-sparc64")
    with pytest.raises(FtwError) as unsupported:
        llama_cpp.install_llama_cpp(root, options=llama_cpp.InstallOptions(confirm=True))
    assert unsupported.value.code == EXIT_PREFLIGHT

    monkeypatch.setattr(llama_cpp, "detect_platform_key", lambda: pkey)
    asset = _patch_manifest(monkeypatch, pkey, good_tar, good_script, "tar.gz")
    sym_root = tmp_path / "ws_sym"
    init_workspace(sym_root, "ws_sym")
    shutil.rmtree(sym_root / "cache")
    (sym_root / "cache").symlink_to(tmp_path)
    with pytest.raises(FtwError) as sym_err:
        llama_cpp.install_llama_cpp(
            sym_root,
            options=llama_cpp.InstallOptions(
                confirm=True, fetcher=lambda u, _m: good_tar if u == asset.url else good_script
            ),
        )
    assert sym_err.value.code == EXIT_PREFLIGHT


@pytest.mark.parametrize(
    ("kind", "archive_bytes"),
    [
        ("tar.gz", _build_tar_gz([("../escape", b"x", 0o644, tarfile.REGTYPE)])),
        ("tar.gz", _build_tar_gz([("sym", b"/etc/passwd", 0o777, tarfile.SYMTYPE)])),
        ("tar.gz", _build_tar_gz([("hard", b"target", 0o644, tarfile.LNKTYPE)])),
        ("zip", _build_zip([("../evil.txt", b"x", 0o100644)])),
        ("zip", _build_zip([("sym", b"/etc/passwd", 0o120777)])),
    ],
)
def test_extractor_blocks_traversal_and_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, archive_bytes: bytes
) -> None:
    """tar/zip 穿越、软链与硬链一律被拦截（EXIT_PREFLIGHT=10）且不留 staging。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    script = b"# ok\n"
    asset = _patch_manifest(
        monkeypatch, llama_cpp.detect_platform_key(), archive_bytes, script, kind
    )
    with pytest.raises(FtwError) as caught:
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True, fetcher=lambda u, _m: archive_bytes if u == asset.url else script
            ),
        )
    assert caught.value.code == EXIT_PREFLIGHT
    tag_dir = root / llama_cpp.CACHE_REL_ROOT / asset.tag
    if tag_dir.exists():
        assert not list(tag_dir.glob(".staging-*"))


def test_extractor_blocks_member_count_and_size_bombs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """成员数量与解压字节上限同时防御归档炸弹。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    script = b"# ok\n"
    archive = _build_tar_gz(
        [("a", b"123456", 0o644, tarfile.REGTYPE), ("b", b"789012", 0o644, tarfile.REGTYPE)]
    )
    asset = _patch_manifest(monkeypatch, llama_cpp.detect_platform_key(), archive, script, "tar.gz")
    monkeypatch.setattr(llama_cpp, "MAX_ARCHIVE_MEMBERS", 1)
    with pytest.raises(FtwError) as count_err:
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True, fetcher=lambda u, _m: archive if u == asset.url else script
            ),
        )
    assert count_err.value.code == EXIT_PREFLIGHT

    monkeypatch.setattr(llama_cpp, "MAX_ARCHIVE_MEMBERS", 4096)
    monkeypatch.setattr(llama_cpp, "MAX_EXTRACTED_BYTES", 8)
    with pytest.raises(FtwError) as size_err:
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True, fetcher=lambda u, _m: archive if u == asset.url else script
            ),
        )
    assert size_err.value.code == EXIT_PREFLIGHT


def test_url_allowlist_and_redirect_handler_enforce_https(monkeypatch: pytest.MonkeyPatch) -> None:
    """拒绝 HTTP/非白名单初始 URL 与重定向目标，并限制重定向跳数。"""
    for bad_url in (
        "http://github.com/ggml-org/llama.cpp/releases/download/b13801/a.tar.gz",
        "https://evil.example/ggml-org/llama.cpp/a.tar.gz",
        "https://user@github.com/ggml-org/llama.cpp/a.tar.gz",
    ):
        with pytest.raises(FtwError) as err:
            llama_cpp._fetch_url_bytes(bad_url, 1024)
        assert err.value.code == EXIT_PREFLIGHT

    handler = llama_cpp._SafeRedirectHandler()
    req = urllib.request.Request(llama_cpp.CONVERT_SCRIPT_URL)
    allowed = handler.redirect_request(
        req, None, 302, "Found", {}, "https://release-assets.githubusercontent.com/asset.tar.gz"
    )
    assert allowed is not None and allowed.full_url.startswith("https://release-assets.")

    for bad_redir in ("http://github.com/x", "https://evil.example/x"):
        with pytest.raises(FtwError) as bad_err:
            handler.redirect_request(req, None, 302, "Found", {}, bad_redir)
        assert bad_err.value.code == EXIT_PREFLIGHT

    monkeypatch.setattr(llama_cpp, "MAX_REDIRECTS", 2)
    fresh_handler = llama_cpp._SafeRedirectHandler()
    for _ in range(2):
        fresh_handler.redirect_request(
            req, None, 302, "Found", {}, "https://objects.githubusercontent.com/x"
        )
    with pytest.raises(FtwError) as loop_err:
        fresh_handler.redirect_request(
            req, None, 302, "Found", {}, "https://objects.githubusercontent.com/x"
        )
    assert loop_err.value.code == EXIT_PREFLIGHT
    assert "超过上限" in loop_err.value.message


def test_fetch_url_bytes_enforces_streaming_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """流式读取超过 max_bytes 时立即 fail-closed 退 EXIT_PREFLIGHT(10)。"""

    class _FakeResp:
        headers: dict[str, str] = {}

        def __init__(self) -> None:
            self._stream = io.BytesIO(b"x" * 2048)

        def read(self, size: int) -> bytes:
            return self._stream.read(size)

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    class _FakeOpener:
        def open(self, _req: Any, timeout: int = 0) -> _FakeResp:
            _ = timeout
            return _FakeResp()

    monkeypatch.setattr(llama_cpp.urllib.request, "build_opener", lambda *_a: _FakeOpener())
    monkeypatch.setattr(llama_cpp, "FETCH_CHUNK_BYTES", 512)
    with pytest.raises(FtwError) as cap_err:
        llama_cpp._fetch_url_bytes(llama_cpp.CONVERT_SCRIPT_URL, 1024)
    assert cap_err.value.code == EXIT_PREFLIGHT


def test_fetch_url_bytes_maps_http_exception_and_rejects_non_ascii_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IncompleteRead 映射为 EXIT_PREFLIGHT；非 ASCII 数字 Content-Length 被拒绝。"""

    class _IncompleteResp:
        headers: dict[str, str] = {}

        def read(self, _size: int) -> bytes:
            raise http.client.IncompleteRead(b"part", 10)

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    class _Opener:
        def __init__(self, resp: Any) -> None:
            self._resp = resp

        def open(self, _req: Any, timeout: int = 0) -> Any:
            _ = timeout
            return self._resp

    monkeypatch.setattr(
        llama_cpp.urllib.request, "build_opener", lambda *_a: _Opener(_IncompleteResp())
    )
    with pytest.raises(FtwError) as inc_err:
        llama_cpp._fetch_url_bytes(llama_cpp.CONVERT_SCRIPT_URL, 1024)
    assert inc_err.value.code == EXIT_PREFLIGHT

    with pytest.raises(FtwError) as len_err:
        llama_cpp._check_content_length({"Content-Length": "²"}, 1024)
    assert len_err.value.code == EXIT_PREFLIGHT


def test_install_cleans_staging_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KeyboardInterrupt 中断安装时仍清理 .staging-* 临时目录。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    archive = _build_tar_gz([("llama-quantize", b"ok", 0o755, tarfile.REGTYPE)])
    script = b"# ok\n"
    asset = _patch_manifest(monkeypatch, llama_cpp.detect_platform_key(), archive, script, "tar.gz")

    def _interrupt(_data: bytes, _stage: Path) -> None:
        raise KeyboardInterrupt()

    monkeypatch.setattr(llama_cpp, "_extract_tar_gz", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True,
                fetcher=lambda u, _m: archive if u == asset.url else script,
            ),
        )
    tag_dir = root / llama_cpp.CACHE_REL_ROOT / asset.tag
    assert tag_dir.is_dir()
    assert not list(tag_dir.glob(".staging-*"))


def test_extract_tar_gz_materializes_chained_soname_symlinks(tmp_path: Path) -> None:
    """官方归档同目录 SONAME 链（libfoo.so -> .1 -> .1.2.3）物化为普通非软链文件。"""
    payload = b"ELF-MOCK-LIB-PAYLOAD"
    archive = _build_tar_gz(
        [
            ("llama-b13801/libfoo.so", b"libfoo.so.1", 0o777, tarfile.SYMTYPE),
            ("llama-b13801/libfoo.so.1", b"libfoo.so.1.2.3", 0o777, tarfile.SYMTYPE),
            ("llama-b13801/libfoo.so.1.2.3", payload, 0o755, tarfile.REGTYPE),
        ]
    )
    stage = tmp_path / "stage"
    stage.mkdir()
    llama_cpp._extract_tar_gz(archive, stage)
    lib_dir = stage / "llama-b13801"
    for name in ("libfoo.so", "libfoo.so.1", "libfoo.so.1.2.3"):
        path = lib_dir / name
        assert path.is_file()
        assert not path.is_symlink()
        assert path.read_bytes() == payload
    assert (lib_dir / "libfoo.so").stat().st_mode & 0o111 == 0


@pytest.mark.parametrize(
    ("entries", "max_bytes"),
    [
        (
            [
                ("llama-b13801/libfoo.so.1", b"ok", 0o644, tarfile.REGTYPE),
                ("llama-b13801/libfoo.so", b"../libfoo.so.1", 0o777, tarfile.SYMTYPE),
            ],
            1024,
        ),
        (
            [
                ("llama-b13801/libfoo.so", b"/lib/libfoo.so.1", 0o777, tarfile.SYMTYPE),
            ],
            1024,
        ),
        (
            [
                ("llama-b13801/target", b"ok", 0o644, tarfile.REGTYPE),
                ("llama-b13801/sym", b"target", 0o777, tarfile.SYMTYPE),
            ],
            1024,
        ),
        (
            [
                ("llama-b13801/libdangling.so", b"libmissing.so.1", 0o777, tarfile.SYMTYPE),
            ],
            1024,
        ),
        (
            [
                ("llama-b13801/liba.so", b"libb.so", 0o777, tarfile.SYMTYPE),
                ("llama-b13801/libb.so", b"liba.so", 0o777, tarfile.SYMTYPE),
            ],
            1024,
        ),
        (
            [
                ("llama-b13801/libbig.so.1", b"123456", 0o644, tarfile.REGTYPE),
                ("llama-b13801/libbig.so", b"libbig.so.1", 0o777, tarfile.SYMTYPE),
            ],
            10,
        ),
        (
            [
                ("llama-b13801/libdup.so.1", b"ok", 0o644, tarfile.REGTYPE),
                ("llama-b13801/libdup.so", b"existing", 0o644, tarfile.REGTYPE),
                ("llama-b13801/libdup.so", b"libdup.so.1", 0o777, tarfile.SYMTYPE),
            ],
            1024,
        ),
    ],
)
def test_extract_tar_gz_rejects_unsafe_soname_links(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entries: list[tuple[str, bytes, int, bytes]],
    max_bytes: int,
) -> None:
    monkeypatch.setattr(llama_cpp, "MAX_EXTRACTED_BYTES", max_bytes)
    stage = tmp_path / "stage"
    stage.mkdir()
    archive = _build_tar_gz(entries)
    with pytest.raises(FtwError) as err:
        llama_cpp._extract_tar_gz(archive, stage)
    assert err.value.code == EXIT_PREFLIGHT


def test_conversion_bundle_extract_redirect_probe_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """codeload 重定向放行；bundle 仅提取必要目录；缺文件/软链/非 gzip 均退 EXIT_PREFLIGHT。"""
    assert "codeload.github.com" in llama_cpp.ALLOWED_REDIRECT_HOSTS
    handler = llama_cpp._SafeRedirectHandler()
    req = urllib.request.Request(llama_cpp.CONVERT_SCRIPT_URL)
    allowed = handler.redirect_request(
        req, None, 302, "Found", {}, "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/b13801"
    )
    assert allowed is not None and "codeload.github.com" in allowed.full_url

    bundle = _build_tar_gz(
        [
            (
                "llama.cpp-b13801/convert_hf_to_gguf.py",
                b"#!/usr/bin/env python3\n",
                0o644,
                tarfile.REGTYPE,
            ),
            ("llama.cpp-b13801/conversion/__init__.py", b"# conv\n", 0o644, tarfile.REGTYPE),
            ("llama.cpp-b13801/gguf-py/gguf/__init__.py", b"# gguf\n", 0o644, tarfile.REGTYPE),
            ("llama.cpp-b13801/src/ignored.cpp", b"int main() {}\n", 0o644, tarfile.REGTYPE),
        ]
    )
    bin_archive = _build_tar_gz([("llama-b13801/llama-quantize", b"bin", 0o755, tarfile.REGTYPE)])
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    asset = _patch_manifest(
        monkeypatch, llama_cpp.detect_platform_key(), bin_archive, bundle, "tar.gz"
    )
    monkeypatch.setattr(llama_cpp.importlib.util, "find_spec", lambda _name: None)
    status = llama_cpp.install_llama_cpp(
        root,
        options=llama_cpp.InstallOptions(
            confirm=True, fetcher=lambda u, _m: bin_archive if u == asset.url else bundle
        ),
    )
    cache_dir = Path(status["cache_dir"])
    assert (cache_dir / "convert_hf_to_gguf.py").is_file()
    assert (cache_dir / "conversion" / "__init__.py").is_file()
    assert (cache_dir / "gguf-py" / "gguf" / "__init__.py").is_file()
    assert not (cache_dir / "src" / "ignored.cpp").exists()
    assert status["gguf_python_available"] is True
    assert status["conversion_bundle_available"] is True

    # Missing conversion/__init__.py, gguf-py/gguf/__init__.py, or symlink in conversion/.
    for bad_entries in (
        [
            ("llama.cpp-b13801/convert_hf_to_gguf.py", b"#\n", 0o644, tarfile.REGTYPE),
            ("llama.cpp-b13801/gguf-py/gguf/__init__.py", b"#\n", 0o644, tarfile.REGTYPE),
        ],
        [
            ("llama.cpp-b13801/convert_hf_to_gguf.py", b"#\n", 0o644, tarfile.REGTYPE),
            ("llama.cpp-b13801/conversion/__init__.py", b"#\n", 0o644, tarfile.REGTYPE),
        ],
        [
            ("llama.cpp-b13801/convert_hf_to_gguf.py", b"#\n", 0o644, tarfile.REGTYPE),
            ("llama.cpp-b13801/conversion/__init__.py", b"#\n", 0o644, tarfile.REGTYPE),
            ("llama.cpp-b13801/conversion/link.py", b"/etc/passwd", 0o777, tarfile.SYMTYPE),
            ("llama.cpp-b13801/gguf-py/gguf/__init__.py", b"#\n", 0o644, tarfile.REGTYPE),
        ],
    ):
        stage = tmp_path / f"bad_stage_{abs(hash(str(bad_entries)))}"
        stage.mkdir()
        with pytest.raises(FtwError) as bad_err:
            llama_cpp._extract_conversion_bundle_tar_gz(_build_tar_gz(bad_entries), stage)
        assert bad_err.value.code == EXIT_PREFLIGHT

    # Non-gzip payload rejected when opts.fetcher is None and convert_script_url ends with .tar.gz.
    raw_plain = b"not-gzip"
    _patch_manifest(
        monkeypatch, llama_cpp.detect_platform_key(), bin_archive, raw_plain, "tar.gz"
    )
    monkeypatch.setattr(
        llama_cpp, "_fetch_url_bytes", lambda u, _m: bin_archive if u == asset.url else raw_plain
    )
    with pytest.raises(FtwError) as plain_err:
        llama_cpp.install_llama_cpp(root, options=llama_cpp.InstallOptions(confirm=True))
    assert plain_err.value.code == EXIT_PREFLIGHT


