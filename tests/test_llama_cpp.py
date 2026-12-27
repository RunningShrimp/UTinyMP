"""llama.cpp fail-closed 清单、重定向校验、安全解包与离线回退单测（OQ-01 / REQ-EXP-102）。"""

from __future__ import annotations

import hashlib
import io
import stat
import tarfile
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from ftflow.core import llama_cpp
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_PREFLIGHT, FtwError
from ftflow.core.workspace import init_workspace


class _FakeStreamResponse:
    def __init__(
        self,
        status_code: int,
        payload: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def iter_bytes(self, chunk_size: int = 65536) -> Iterator[bytes]:
        for start in range(0, len(self._payload), chunk_size):
            yield self._payload[start : start + chunk_size]


def _build_zip_bytes(entries: list[tuple[str, bytes, int]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data, mode in entries:
            info = zipfile.ZipInfo(name)
            info.external_attr = (mode & 0xFFFF) << 16
            zf.writestr(info, data)
    return buf.getvalue()


def _build_tar_gz_bytes(
    entries: list[tuple[str, bytes, bytes, str]],
) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data, kind, linkname in entries:
            info = tarfile.TarInfo(name=name)
            info.type = kind
            if kind == tarfile.REGTYPE:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            else:
                info.linkname = linkname
                tf.addfile(info)
    return buf.getvalue()


def _verified_asset(
    archive_bytes: bytes,
    script_bytes: bytes,
    *,
    tag: str = "b9999-test",
    platform_key: str = "linux-x86_64",
    archive_type: str = "zip",
) -> llama_cpp.ReleaseAsset:
    return llama_cpp.ReleaseAsset(
        tag=tag,
        platform_key=platform_key,
        url=f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/tool.{archive_type}",
        sha256=hashlib.sha256(archive_bytes).hexdigest(),
        archive_type=archive_type,
        convert_script_url=(
            f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{tag}/convert_hf_to_gguf.py"
        ),
        convert_script_sha256=hashlib.sha256(script_bytes).hexdigest(),
        verified=True,
    )


def test_default_manifest_empty_digests_fail_closed(tmp_path: Path) -> None:
    """默认清单不伪造 SHA-256，confirm=True 时 fail-closed 退 10 并提示 FTFLOW_LLAMA_CPP_DIR。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")

    for asset in llama_cpp.RELEASE_MANIFEST.values():
        assert asset.sha256 == ""
        assert asset.convert_script_sha256 == ""
        assert asset.verified is False

    status = llama_cpp.probe_status(root)
    assert status["download_available"] is False
    assert status["manifest_verified"] is False
    assert status["env_var"] == "FTFLOW_LLAMA_CPP_DIR"

    with pytest.raises(FtwError) as caught:
        llama_cpp.install_llama_cpp(root, options=llama_cpp.InstallOptions(confirm=True))
    assert caught.value.code == EXIT_PREFLIGHT
    assert "FTFLOW_LLAMA_CPP_DIR" in (caught.value.hint or "")


def test_install_requires_confirm_and_manual_redirect_allowlist(tmp_path: Path) -> None:
    """confirm=False 退 6；双资产均执行手工逐跳重定向校验（HTTPS/白名单/<=5跳/禁userinfo）。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    with pytest.raises(FtwError) as unconfirmed:
        llama_cpp.install_llama_cpp(root, options=llama_cpp.InstallOptions(confirm=False))
    assert unconfirmed.value.code == EXIT_APPROVAL

    archive = _build_zip_bytes([("llama-quantize", b"bin", stat.S_IFREG | 0o755)])
    script = b"print('convert')\n"
    asset = _verified_asset(archive, script)

    bad_urls = [
        "http://github.com/evil.zip",
        "https://evil.example.com/tool.zip",
        "https://user:pass@github.com/tool.zip",
        "https://github.com/tool.zip#frag",
    ]
    for bad_url in bad_urls:
        def _redirect_bad(_url: str, target: str = bad_url) -> _FakeStreamResponse:
            return _FakeStreamResponse(302, headers={"location": target})

        with pytest.raises(FtwError) as caught_bad:
            llama_cpp.install_llama_cpp(
                root,
                options=llama_cpp.InstallOptions(
                    confirm=True, downloader=_redirect_bad, manifest_override=asset
                ),
            )
        assert caught_bad.value.code == EXIT_PREFLIGHT

    # 超过 5 跳重定向被拒
    hop_calls = 0

    def _too_many_hops(_url: str) -> _FakeStreamResponse:
        nonlocal hop_calls
        hop_calls += 1
        return _FakeStreamResponse(
            302, headers={"location": f"https://objects.githubusercontent.com/hop-{hop_calls}"}
        )

    with pytest.raises(FtwError) as caught_hops:
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True, downloader=_too_many_hops, manifest_override=asset
            ),
        )
    assert caught_hops.value.code == EXIT_PREFLIGHT
    assert hop_calls == 6

    # convert_hf_to_gguf.py 同样校验重定向白名单
    def _bad_script_redirect(url: str) -> _FakeStreamResponse:
        if url == asset.url:
            return _FakeStreamResponse(200, payload=archive)
        return _FakeStreamResponse(302, headers={"location": "https://evil.example.com/c.py"})

    with pytest.raises(FtwError) as caught_script:
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True, downloader=_bad_script_redirect, manifest_override=asset
            ),
        )
    assert caught_script.value.code == EXIT_PREFLIGHT


def test_httpx_client_uses_follow_redirects_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """默认下载路径必须显式传入 follow_redirects=False 与 trust_env=False。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    archive = _build_zip_bytes([("llama-quantize", b"bin", stat.S_IFREG | 0o755)])
    script = b"print('ok')\n"
    asset = _verified_asset(archive, script)
    seen_kwargs: list[dict[str, Any]] = []

    class _SpyClient:
        def __init__(self, **kwargs: Any) -> None:
            seen_kwargs.append(kwargs)

        def __enter__(self) -> _SpyClient:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def stream(self, method: str, url: str) -> _FakeStreamResponse:
            assert method == "GET"
            payload = archive if url == asset.url else script
            return _FakeStreamResponse(200, payload=payload)

    monkeypatch.setattr(llama_cpp.httpx, "Client", _SpyClient)
    result = llama_cpp.install_llama_cpp(
        root, options=llama_cpp.InstallOptions(confirm=True, manifest_override=asset)
    )
    assert result["ok"] is True
    assert seen_kwargs
    for kwargs in seen_kwargs:
        assert kwargs.get("follow_redirects") is False
        assert kwargs.get("trust_env") is False
    # 确认真实依赖 httpx 未被替换成错误模块
    assert hasattr(httpx, "Client")


def test_install_sha256_mismatch_unlinks_temp_and_fails_closed(tmp_path: Path) -> None:
    """压缩包或 convert 脚本 SHA-256 不符时立即清理临时文件并退 10。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    good_archive = _build_zip_bytes([("llama-quantize", b"good", stat.S_IFREG | 0o755)])
    good_script = b"print('good')\n"
    asset = _verified_asset(good_archive, good_script)

    def _bad_archive(url: str) -> _FakeStreamResponse:
        payload = b"corrupted" if url == asset.url else good_script
        return _FakeStreamResponse(200, payload=payload)

    with pytest.raises(FtwError) as caught_a:
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True, downloader=_bad_archive, manifest_override=asset
            ),
        )
    assert caught_a.value.code == EXIT_PREFLIGHT
    assert not (root / "cache" / "tools" / "llama.cpp" / asset.tag / asset.platform_key).exists()

    def _bad_script(url: str) -> _FakeStreamResponse:
        payload = good_archive if url == asset.url else b"evil-script"
        return _FakeStreamResponse(200, payload=payload)

    with pytest.raises(FtwError) as caught_s:
        llama_cpp.install_llama_cpp(
            root,
            options=llama_cpp.InstallOptions(
                confirm=True, downloader=_bad_script, manifest_override=asset
            ),
        )
    assert caught_s.value.code == EXIT_PREFLIGHT
    tag_dir = root / "cache" / "tools" / "llama.cpp" / asset.tag
    assert not (tag_dir / asset.platform_key).exists()
    assert not list(tag_dir.glob(".staging-*")) if tag_dir.exists() else True


def test_safe_extract_blocks_zipslip_tarslip_symlink_special_bits_and_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """拦截 ZipSlip/TarSlip/软链/特殊类型/反斜杠/盘符/NUL/体积与成员上限。"""
    # Python ZipInfo.__init__ 会提前截断 \x00，这里单独直测路径校验器覆盖 NUL 字节。
    with pytest.raises(FtwError) as caught_nul:
        llama_cpp._validate_member_path("bad\x00name")
    assert caught_nul.value.code == EXIT_PREFLIGHT

    bad_zip_cases = [
        [("../escape", b"x", stat.S_IFREG | 0o644)],
        [("/abs/escape", b"x", stat.S_IFREG | 0o644)],
        [("dir\\escape", b"x", stat.S_IFREG | 0o644)],
        [("C:drive.txt", b"x", stat.S_IFREG | 0o644)],
        [("link", b"/etc/passwd", stat.S_IFLNK | 0o777)],
        [("fifo", b"", stat.S_IFIFO | 0o644)],
    ]
    for idx, entries in enumerate(bad_zip_cases):
        arc = tmp_path / f"bad-{idx}.zip"
        arc.write_bytes(_build_zip_bytes(entries))
        dest = tmp_path / f"out-zip-{idx}"
        with pytest.raises(FtwError) as caught:
            llama_cpp.safe_extract_archive(arc, dest)
        assert caught.value.code == EXIT_PREFLIGHT

    bad_tar_cases = [
        [("../escape", b"x", tarfile.REGTYPE, "")],
        [("C:drive", b"x", tarfile.REGTYPE, "")],
        [("a\\b", b"x", tarfile.REGTYPE, "")],
        [("sym", b"", tarfile.SYMTYPE, "/etc/passwd")],
        [("hard", b"", tarfile.LNKTYPE, "other")],
        [("fifo", b"", tarfile.FIFOTYPE, "")],
    ]
    for idx, entries in enumerate(bad_tar_cases):
        arc = tmp_path / f"bad-{idx}.tar.gz"
        arc.write_bytes(_build_tar_gz_bytes(entries))
        dest = tmp_path / f"out-tar-{idx}"
        with pytest.raises(FtwError) as caught:
            llama_cpp.safe_extract_archive(arc, dest)
        assert caught.value.code == EXIT_PREFLIGHT

    # setuid/setgid/sticky 剥离，仅 llama-quantize 保留执行位
    perm_zip = tmp_path / "perms.zip"
    perm_zip.write_bytes(
        _build_zip_bytes(
            [
                ("llama-quantize", b"bin", stat.S_IFREG | 0o6755),
                ("helper.sh", b"echo hi", stat.S_IFREG | 0o6755),
            ]
        )
    )
    perm_dest = tmp_path / "perm-out"
    llama_cpp.safe_extract_archive(perm_zip, perm_dest)
    q_mode = stat.S_IMODE((perm_dest / "llama-quantize").stat().st_mode)
    h_mode = stat.S_IMODE((perm_dest / "helper.sh").stat().st_mode)
    assert q_mode == 0o755
    assert h_mode == 0o644

    # 强制单文件、累计字节数、成员数上限（通过 monkeypatch 缩小阈值测真实流式计数）
    monkeypatch.setattr(llama_cpp, "MAX_ENTRY_BYTES", 5)
    cap_zip = tmp_path / "cap-entry.zip"
    cap_zip.write_bytes(_build_zip_bytes([("big.bin", b"123456", stat.S_IFREG | 0o644)]))
    with pytest.raises(FtwError) as caught_entry:
        llama_cpp.safe_extract_archive(cap_zip, tmp_path / "cap-out-1")
    assert caught_entry.value.code == EXIT_PREFLIGHT

    monkeypatch.setattr(llama_cpp, "MAX_ENTRY_BYTES", 10)
    monkeypatch.setattr(llama_cpp, "MAX_ARCHIVE_TOTAL_BYTES", 8)
    cap_total = tmp_path / "cap-total.zip"
    cap_total.write_bytes(
        _build_zip_bytes(
            [
                ("a.bin", b"12345", stat.S_IFREG | 0o644),
                ("b.bin", b"12345", stat.S_IFREG | 0o644),
            ]
        )
    )
    with pytest.raises(FtwError) as caught_total:
        llama_cpp.safe_extract_archive(cap_total, tmp_path / "cap-out-2")
    assert caught_total.value.code == EXIT_PREFLIGHT

    monkeypatch.setattr(llama_cpp, "MAX_ARCHIVE_TOTAL_BYTES", 100)
    monkeypatch.setattr(llama_cpp, "MAX_ARCHIVE_MEMBERS", 1)
    with pytest.raises(FtwError) as caught_members:
        llama_cpp.safe_extract_archive(cap_total, tmp_path / "cap-out-3")
    assert caught_members.value.code == EXIT_PREFLIGHT

    # tag / platform_key 校验拒绝穿越
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    bad_asset = _verified_asset(b"x", b"y", tag="../evil")
    with pytest.raises(FtwError) as caught_tag:
        llama_cpp.install_llama_cpp(
            root, options=llama_cpp.InstallOptions(confirm=True, manifest_override=bad_asset)
        )
    assert caught_tag.value.code == EXIT_CONFIG


def test_install_valid_fixture_archive_env_fallback_and_find_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """合法压缩包原子落盘、环境变量优先回退、软链缓存拒读，且使用 find_spec 无副作用探测。"""
    import shutil

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    monkeypatch.delenv("FTFLOW_LLAMA_CPP_DIR", raising=False)

    archive = _build_zip_bytes([("llama-quantize", b"quant-bin", stat.S_IFREG | 0o755)])
    script = b"print('convert')\n"
    asset = _verified_asset(archive, script, platform_key=llama_cpp.detect_platform_key())

    def _ok_download(url: str) -> _FakeStreamResponse:
        if url == asset.url:
            return _FakeStreamResponse(
                302, headers={"location": "https://objects.githubusercontent.com/pkg"}
            )
        if url == "https://objects.githubusercontent.com/pkg":
            return _FakeStreamResponse(200, payload=archive)
        return _FakeStreamResponse(200, payload=script)

    res = llama_cpp.install_llama_cpp(
        root,
        options=llama_cpp.InstallOptions(
            confirm=True, downloader=_ok_download, manifest_override=asset
        ),
    )
    assert res["ok"] is True
    found_q = llama_cpp.find_tool("llama-quantize", root=root, which=lambda _: None)
    found_c = llama_cpp.find_tool("convert_hf_to_gguf.py", root=root, which=lambda _: None)
    assert found_q is not None and found_q.is_file()
    assert found_c is not None and found_c.is_file()

    # 环境变量优先
    env_dir = tmp_path / "custom_llama"
    (env_dir / "bin").mkdir(parents=True)
    env_q = env_dir / "bin" / "llama-quantize"
    env_q.write_bytes(b"env-bin")
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(env_dir))
    assert llama_cpp.find_tool("llama-quantize", root=root) == env_q.resolve()

    # probe_status 使用 importlib.util.find_spec("gguf") 而非直接 import gguf
    monkeypatch.setattr(
        llama_cpp.importlib.util,
        "find_spec",
        lambda name: object() if name == "gguf" else None,
    )
    status = llama_cpp.probe_status(root)
    assert status["gguf_python_available"] is True
    assert status["installed"] is True

    # 缓存目录被替换为软链时 install 必须拒绝
    monkeypatch.delenv("FTFLOW_LLAMA_CPP_DIR", raising=False)
    sym_root = tmp_path / "ws_sym"
    init_workspace(sym_root, "ws_sym")
    outside = tmp_path / "outside"
    outside.mkdir()
    cache_dir = sym_root / "cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.symlink_to(outside)
    with pytest.raises(FtwError) as caught_sym:
        llama_cpp.install_llama_cpp(
            sym_root,
            options=llama_cpp.InstallOptions(
                confirm=True, downloader=_ok_download, manifest_override=asset
            ),
        )
    assert caught_sym.value.code == EXIT_CONFIG


def test_validate_https_url_rejects_bad_port_empty_userinfo_fragment_and_controls() -> None:
    """URL 校验应拒绝非数字端口、非 443 端口、空 userinfo/fragment 与控制/空白字符并退 10。"""
    bad_urls = [
        "https://github.com:abc/tool.zip",
        "https://github.com:8443/tool.zip",
        "https://@github.com/tool.zip",
        "https://github.com/tool.zip#",
        "https://github.com/tool.zip\t",
        "https://github.com/tool zip",
        "https://github.com/tool\x7f.zip",
        "https://github.com/tool\x01.zip",
    ]
    for url in bad_urls:
        with pytest.raises(FtwError) as caught:
            llama_cpp._validate_https_url(url)
        assert caught.value.code == EXIT_PREFLIGHT, url
    assert llama_cpp._validate_https_url("https://github.com:443/tool.zip").endswith("tool.zip")


def test_safe_extract_rejects_duplicate_and_case_colliding_zip_and_tar_entries(
    tmp_path: Path,
) -> None:
    """ZIP 与 Tar 中的重名、大小写碰撞或文件/目录冲突路径均须退 10。"""
    zip_cases = [
        [
            ("a.txt", b"1", stat.S_IFREG | 0o644),
            ("a.txt", b"2", stat.S_IFREG | 0o644),
        ],
        [
            ("llama-quantize", b"1", stat.S_IFREG | 0o755),
            ("LLAMA-QUANTIZE", b"2", stat.S_IFREG | 0o755),
        ],
        [
            ("dir/", b"", stat.S_IFDIR | 0o755),
            ("DIR", b"file", stat.S_IFREG | 0o644),
        ],
        [
            ("item", b"file", stat.S_IFREG | 0o644),
            ("ITEM/sub.txt", b"sub", stat.S_IFREG | 0o644),
        ],
    ]
    for idx, entries in enumerate(zip_cases):
        arc = tmp_path / f"dup-{idx}.zip"
        arc.write_bytes(_build_zip_bytes(entries))
        with pytest.raises(FtwError) as caught:
            llama_cpp.safe_extract_archive(arc, tmp_path / f"dup-zip-out-{idx}")
        assert caught.value.code == EXIT_PREFLIGHT

    tar_cases = [
        [
            ("foo.txt", b"1", tarfile.REGTYPE, ""),
            ("foo.txt", b"2", tarfile.REGTYPE, ""),
        ],
        [
            ("foo.txt", b"1", tarfile.REGTYPE, ""),
            ("FOO.TXT", b"2", tarfile.REGTYPE, ""),
        ],
        [
            ("foo", b"file", tarfile.REGTYPE, ""),
            ("FOO/", b"", tarfile.DIRTYPE, ""),
        ],
    ]
    for idx, entries in enumerate(tar_cases):
        arc = tmp_path / f"dup-{idx}.tar.gz"
        arc.write_bytes(_build_tar_gz_bytes(entries))
        with pytest.raises(FtwError) as caught:
            llama_cpp.safe_extract_archive(arc, tmp_path / f"dup-tar-out-{idx}")
        assert caught.value.code == EXIT_PREFLIGHT


def test_extract_tar_iterates_lazily_and_stops_at_member_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tar 解压不得调用 getmembers()，并在成员超过上限时立即中止遍历。"""
    cap = 5
    monkeypatch.setattr(llama_cpp, "MAX_ARCHIVE_MEMBERS", cap)
    entries = [(f"f{i}.txt", b"x", tarfile.REGTYPE, "") for i in range(cap + 20)]
    arc = tmp_path / "many.tar.gz"
    arc.write_bytes(_build_tar_gz_bytes(entries))

    def _forbid_getmembers(self: tarfile.TarFile) -> list[tarfile.TarInfo]:
        raise AssertionError("getmembers() must not be called")

    seen_names: list[str] = []
    real_extract = llama_cpp._extract_tar_member

    def _spy_extract(
        tf: tarfile.TarFile, member: tarfile.TarInfo, dest_dir: Path, state: llama_cpp._ExtractState
    ) -> Path | None:
        seen_names.append(member.name)
        return real_extract(tf, member, dest_dir, state)

    monkeypatch.setattr(tarfile.TarFile, "getmembers", _forbid_getmembers)
    monkeypatch.setattr(llama_cpp, "_extract_tar_member", _spy_extract)

    with pytest.raises(FtwError) as caught:
        llama_cpp.safe_extract_archive(arc, tmp_path / "many-out")
    assert caught.value.code == EXIT_PREFLIGHT
    assert len(seen_names) == cap + 1


def test_swap_directory_cleans_up_regular_file_and_symlink_backups(tmp_path: Path) -> None:
    """_swap_directory 替换普通文件或软链旧目标后不得残留 .backup-* 文件。"""
    parent = tmp_path / "swap"
    parent.mkdir()
    target_file = parent / "target"
    target_file.write_bytes(b"old-file")
    staging_a = parent / "staging-a"
    staging_a.mkdir()
    (staging_a / "ok.txt").write_bytes(b"new-a")
    llama_cpp._swap_directory(staging_a, target_file)
    assert (target_file / "ok.txt").read_bytes() == b"new-a"
    assert not list(parent.glob(".backup-*"))

    outside = tmp_path / "outside-dir"
    outside.mkdir()
    target_link = parent / "link-target"
    target_link.symlink_to(outside)
    staging_b = parent / "staging-b"
    staging_b.mkdir()
    (staging_b / "ok.txt").write_bytes(b"new-b")
    llama_cpp._swap_directory(staging_b, target_link)
    assert not target_link.is_symlink()
    assert (target_link / "ok.txt").read_bytes() == b"new-b"
    assert outside.is_dir()
    assert not list(parent.glob(".backup-*"))

