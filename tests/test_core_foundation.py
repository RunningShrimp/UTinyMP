"""核心基础模块单元测试：fs / platform_ops / ports / sqlite_store / llm_client / xlsx_guard。"""

from __future__ import annotations

import ast
import io
import json
import os
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from ftflow.adapters import container, llamafactory
from ftflow.core import fs, llm_client, platform_ops, ports, sqlite_store, xlsx_guard
from ftflow.core.errors import EXIT_CONFIG, EXIT_PARSE, EXIT_TEACHER, FtwError

REPO_ROOT = Path(__file__).resolve().parents[1]
_RELS_NS = b"http://schemas.openxmlformats.org/package/2006/relationships"
_DOC_RELS = b"http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_CONTENT_TYPES_XML = (
    b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    b'<Default Extension="rels" '
    b'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    b'<Default Extension="xml" ContentType="application/xml"/>'
    b'<Override PartName="/xl/workbook.xml" '
    b'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
    b'<Override PartName="/xl/worksheets/sheet1.xml" '
    b'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
    b"</Types>"
)
_ROOT_RELS_XML = (
    b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    b'<Relationships xmlns="' + _RELS_NS + b'">'
    b'<Relationship Id="rId1" Type="' + _DOC_RELS + b'/officeDocument" Target="xl/workbook.xml"/>'
    b"</Relationships>"
)
_WORKBOOK_XML = (
    b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    b'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
    b'xmlns:r="' + _DOC_RELS + b'">'
    b'<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>'
    b"</workbook>"
)
_WORKBOOK_RELS_XML = (
    b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    b'<Relationships xmlns="' + _RELS_NS + b'">'
    b'<Relationship Id="rId1" Type="' + _DOC_RELS + b'/worksheet" Target="worksheets/sheet1.xml"/>'
    b"</Relationships>"
)
_SHEET1_XML = (
    b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    b"<sheetData/></worksheet>"
)


def _build_xlsx_bytes(
    overrides: dict[str, bytes] | None = None,
    *,
    drop: tuple[str, ...] = (),
    extra_infos: list[tuple[zipfile.ZipInfo, bytes]] | None = None,
    compression: int = zipfile.ZIP_DEFLATED,
) -> bytes:
    entries: dict[str, bytes] = {
        "[Content_Types].xml": _CONTENT_TYPES_XML,
        "_rels/.rels": _ROOT_RELS_XML,
        "xl/workbook.xml": _WORKBOOK_XML,
        "xl/_rels/workbook.xml.rels": _WORKBOOK_RELS_XML,
        "xl/worksheets/sheet1.xml": _SHEET1_XML,
    }
    for name in drop:
        entries.pop(name, None)
    if overrides:
        entries.update(overrides)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
        for info, data in extra_infos or ():
            zf.writestr(info, data)
    return buf.getvalue()


# --- fs.py --------------------------------------------------------------------


def test_fs_atomic_writes_and_symlink_rejection(tmp_path: Path) -> None:
    bin_path = tmp_path / "nested" / "data.bin"
    fs.atomic_write_bytes(bin_path, b"\x00\x01ok", mode=0o600)
    assert bin_path.read_bytes() == b"\x00\x01ok"
    if os.name != "nt":
        assert stat.S_IMODE(bin_path.stat().st_mode) == 0o600

    txt_path = tmp_path / "note.txt"
    fs.atomic_write_text(txt_path, "你好\n")
    assert txt_path.read_text(encoding="utf-8") == "你好\n"

    json_path = tmp_path / "cfg.json"
    fs.atomic_write_json(json_path, {"中文": 1, "b": [2, 3]}, indent=2, mode=0o640)
    raw = json_path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert json.loads(raw) == {"中文": 1, "b": [2, 3]}
    if os.name != "nt":
        assert stat.S_IMODE(json_path.stat().st_mode) == 0o640

    target = tmp_path / "real.txt"
    target.write_text("orig", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    with pytest.raises(FtwError) as err:
        fs.atomic_write_text(link, "new")
    assert err.value.code == EXIT_CONFIG
    assert target.read_text(encoding="utf-8") == "orig"


def test_fs_sha256_dir_bytes_and_atomic_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = tmp_path / "blob.bin"
    sample.write_bytes(b"hello world")
    assert (
        fs.sha256_file(sample, chunk_size=4)
        == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    )
    with pytest.raises(FtwError) as err:
        fs.sha256_file(sample, chunk_size=0)
    assert err.value.code == EXIT_CONFIG

    # 原子替换失败时须清理临时文件。
    dest = tmp_path / "fail.bin"
    dest.write_bytes(b"old")

    def boom_replace(src: Path, dst: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom_replace)
    with pytest.raises(OSError, match="disk full"):
        fs.atomic_write_bytes(dest, b"new")
    assert dest.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    # dir_bytes 绝不跟随软链文件或软链目录。
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "a.bin").write_bytes(b"12345")
    (tree / "sub" / "b.bin").write_bytes(b"6789")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "huge.bin").write_bytes(b"x" * 1000)
    (tree / "link_file").symlink_to(outside / "huge.bin")
    (tree / "link_dir").symlink_to(outside)
    assert fs.dir_bytes(tree) == 9
    assert fs.dir_bytes(tree / "link_dir") == 0


def test_fs_package_asset_dir_and_wheel_contents(tmp_path: Path) -> None:
    assert fs.package_asset_dir("templates").is_dir()
    assert fs.package_asset_dir("docker").is_dir()
    for bad in ("", ".", "..", "../templates", "a/b", "a\\b", "templates\x00"):
        with pytest.raises(FtwError) as err:
            fs.package_asset_dir(bad)
        assert err.value.code == EXIT_CONFIG
    with pytest.raises(FtwError) as missing_err:
        fs.package_asset_dir("nonexistent_asset_kind")
    assert missing_err.value.code == EXIT_CONFIG

    out_dir = tmp_path / "dist"
    env = dict(os.environ)
    env.setdefault("UV_CACHE_DIR", str(REPO_ROOT / ".cache" / "uv"))
    env.setdefault("UV_PYTHON_INSTALL_DIR", str(REPO_ROOT / ".cache" / "uv-python"))
    completed = subprocess.run(
        ["uv", "build", "--wheel", "--offline", "--out-dir", str(out_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        completed = subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(out_dir)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    wheels = list(out_dir.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0], "r") as zf:
        names = set(zf.namelist())
    assert "ftflow/assets/templates/project/project.yaml" in names
    assert "ftflow/assets/docker/ftflow-runtime.Dockerfile" in names


# --- platform_ops.py ----------------------------------------------------------


def test_platform_ops_no_top_level_platform_lock_imports() -> None:
    source = (REPO_ROOT / "src" / "ftflow" / "core" / "platform_ops.py").read_text("utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in {"fcntl", "msvcrt"}
        elif isinstance(node, ast.ImportFrom):
            assert node.module not in {"fcntl", "msvcrt"}


def test_platform_ops_locking_and_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_file = tmp_path / "res.lock"
    lock_file.write_bytes(b"\x00")
    fd1 = os.open(lock_file, os.O_RDWR)
    fd2 = os.open(lock_file, os.O_RDWR)
    try:
        platform_ops.lock_fd(fd1, shared=False)
        with pytest.raises(BlockingIOError):
            platform_ops.lock_fd(fd2, shared=False)
    finally:
        os.close(fd1)
        os.close(fd2)

    if sys.platform != "win32":
        fd_s1 = os.open(lock_file, os.O_RDWR)
        fd_s2 = os.open(lock_file, os.O_RDWR)
        try:
            platform_ops.lock_fd(fd_s1, shared=True)
            platform_ops.lock_fd(fd_s2, shared=True)
        finally:
            os.close(fd_s1)
            os.close(fd_s2)

    kwargs = platform_ops.popen_group_kwargs()
    if sys.platform == "win32":
        assert "creationflags" in kwargs
    else:
        assert kwargs == {"start_new_session": True}

    with pytest.raises(ValueError, match="pid"):
        platform_ops.kill_process_group(0)

    calls: list[tuple[str, int, int]] = []

    def fake_killpg(pid: int, sig: int) -> None:
        calls.append(("killpg", pid, sig))
        raise ProcessLookupError("not a group leader")

    def fake_kill(pid: int, sig: int) -> None:
        calls.append(("kill", pid, sig))

    if sys.platform != "win32":
        monkeypatch.setattr(os, "killpg", fake_killpg)
        monkeypatch.setattr(os, "kill", fake_kill)
        platform_ops.kill_process_group(4321, force=False)
        assert calls == [("killpg", 4321, signal.SIGTERM), ("kill", 4321, signal.SIGTERM)]


# --- ports.py -----------------------------------------------------------------


def test_ports_protocols_and_lazy_wirer() -> None:
    import ftflow

    assert isinstance(llamafactory, ports.EngineAdapter)
    assert isinstance(container, ports.ContainerRuntime)

    ports.reset_ports(clear_wirer=True)
    try:
        with pytest.raises(FtwError) as err:
            ports.get_engine_adapter()
        assert err.value.code == EXIT_CONFIG
        with pytest.raises(FtwError) as err2:
            ports.get_container_runtime()
        assert err2.value.code == EXIT_CONFIG

        wired = 0

        def wirer() -> None:
            nonlocal wired
            wired += 1
            ports.register_engine_adapter(llamafactory)
            ports.register_container_runtime(container)

        ports.set_default_wirer(wirer)
        assert ports.get_engine_adapter() is llamafactory
        assert ports.get_container_runtime() is container
        assert wired == 1

        with pytest.raises(FtwError) as none_err:
            ports.register_engine_adapter(None)
        assert none_err.value.code == EXIT_CONFIG
    finally:
        ports.reset_ports(clear_wirer=True)
        ftflow._register_default_wirer()

    assert ports._default_wirer is not None
    assert ports.get_engine_adapter() is llamafactory


# --- sqlite_store.py ----------------------------------------------------------


def test_sqlite_store_inode_reinit_foreign_keys_and_cursor(tmp_path: Path) -> None:
    db_path = tmp_path / "state" / "sample.db"
    calls = 0

    def init_schema(conn: sqlite3.Connection) -> None:
        nonlocal calls
        calls += 1
        conn.execute("CREATE TABLE IF NOT EXISTS parents (id INTEGER PRIMARY KEY)")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS children ("
            "id INTEGER PRIMARY KEY, "
            "parent_id INTEGER NOT NULL REFERENCES parents(id))"
        )

    conn = sqlite_store.connect(db_path, init_fn=init_schema)
    try:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO children (parent_id) VALUES (999)")
    finally:
        conn.close()
    assert calls == 1

    # 同一 inode 再次连接不重复执行 init_fn。
    with sqlite_store.transaction(db_path, init_fn=init_schema) as tx:
        tx.execute("INSERT INTO parents (id) VALUES (1)")
        tx.execute("INSERT INTO children (parent_id) VALUES (1)")
    assert calls == 1

    # 事务异常必须回滚。
    with pytest.raises(RuntimeError, match="abort"):
        with sqlite_store.transaction(db_path, init_fn=init_schema) as tx:
            tx.execute("INSERT INTO parents (id) VALUES (2)")
            raise RuntimeError("abort")
    check = sqlite_store.connect(db_path, init_fn=init_schema)
    try:
        rows = check.execute("SELECT id FROM parents ORDER BY id").fetchall()
        assert [r["id"] for r in rows] == [1]
    finally:
        check.close()
    assert calls == 1

    # 替换文件（新 inode）必须自动重新初始化。
    replacement = tmp_path / "state" / "replacement.db"
    tmp_conn = sqlite3.connect(replacement)
    tmp_conn.execute("CREATE TABLE marker (v INTEGER)")
    tmp_conn.commit()
    tmp_conn.close()
    os.replace(replacement, db_path)
    reopened = sqlite_store.connect(db_path, init_fn=init_schema)
    try:
        assert calls == 2
        tables = {
            r[0] for r in reopened.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"marker", "parents", "children"}.issubset(tables)
    finally:
        reopened.close()

    # 删除后重建（即使 inode 可能被内核复用）也必须重新初始化。
    db_path.unlink()
    recreated = sqlite_store.connect(db_path, init_fn=init_schema)
    try:
        assert calls == 3
        assert recreated.execute("SELECT COUNT(*) FROM parents").fetchone()[0] == 0
    finally:
        recreated.close()

    # 分页游标编解码与非法值拒绝。
    token = sqlite_store.encode_cursor({"created_at": "2026-12-28T00:00:00Z", "id": "job-1"})
    assert sqlite_store.decode_cursor(token) == {
        "created_at": "2026-12-28T00:00:00Z",
        "id": "job-1",
    }
    for bad_token in ("", "!!!", "W10", "a b", "x" * (sqlite_store.MAX_CURSOR_CHARS + 1)):
        with pytest.raises(FtwError) as cur_err:
            sqlite_store.decode_cursor(bad_token)
        assert cur_err.value.code == EXIT_CONFIG


def test_sqlite_store_reinits_on_schema_change_and_reused_inode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "state" / "reuse.db"
    calls = 0

    def init_schema(conn: sqlite3.Connection) -> None:
        nonlocal calls
        calls += 1
        conn.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY)")

    conn = sqlite_store.connect(db_path, init_fn=init_schema)
    conn.close()
    assert calls == 1

    # 正常重连命中缓存，不重复执行 init_fn。
    with sqlite_store.transaction(db_path, init_fn=init_schema) as tx:
        tx.execute("INSERT INTO items (id) VALUES (1)")
    assert calls == 1

    # 外部 DDL 删表会递增 schema_version，必须触发重新初始化。
    ext = sqlite3.connect(db_path)
    ext.execute("DROP TABLE items")
    ext.commit()
    ext.close()
    reopened = sqlite_store.connect(db_path, init_fn=init_schema)
    try:
        assert calls == 2
        assert reopened.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 0
    finally:
        reopened.close()

    # 模拟 tmpfs 删除重建时复用相同 (st_dev, st_ino)：仍须靠 schema_version 触发 init_fn。
    fixed_stat = db_path.stat()
    real_stat = Path.stat

    def same_inode_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == db_path:
            return fixed_stat
        return real_stat(self, follow_symlinks=follow_symlinks)

    wiped = tmp_path / "state" / "wiped.db"
    wiped_conn = sqlite3.connect(wiped)
    wiped_conn.execute("PRAGMA user_version = 1")
    wiped_conn.commit()
    wiped_conn.close()
    os.replace(wiped, db_path)
    monkeypatch.setattr(Path, "stat", same_inode_stat)

    rebuilt = sqlite_store.connect(db_path, init_fn=init_schema)
    try:
        assert calls == 3
        assert rebuilt.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 0
    finally:
        rebuilt.close()

    # 恢复后再次正常连接仍命中缓存。
    again = sqlite_store.connect(db_path, init_fn=init_schema)
    again.close()
    assert calls == 3


# --- llm_client.py ------------------------------------------------------------


def _fake_addrinfo(ip: str) -> Any:
    def _resolver(
        host: str, port: int, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0
    ) -> list[Any]:
        fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(fam, socket.SOCK_STREAM, 6, "", (ip, port))]

    return _resolver


def test_llm_client_ssrf_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    assert llm_client.validate_endpoint_url("", provider="openai") == ""
    assert (
        llm_client.validate_endpoint_url("http://127.0.0.1:11434", provider="ollama")
        == "http://127.0.0.1:11434"
    )
    assert (
        llm_client.validate_endpoint_url("http://localhost:8000/v1", provider="vllm")
        == "http://localhost:8000/v1"
    )
    assert not llm_client.should_trust_env("ollama", "http://127.0.0.1:11434")
    assert llm_client.should_trust_env("openai", "https://api.openai.com/v1")

    blocked_literals = [
        ("http://127.0.0.1:8000", "openai"),
        ("http://localhost:8000", "openai"),
        ("http://[::ffff:127.0.0.1]:8000", "openai"),
        ("http://[::ffff:169.254.169.254]/latest", "ollama"),
        ("http://169.254.169.254/latest", "ollama"),
        ("http://10.0.0.1/v1", "ollama"),
        ("http://100.64.0.1/v1", "openai"),
        ("http://0.0.0.0/v1", "ollama"),
        ("http://224.0.0.1/v1", "openai"),
        ("http://myhost.local:11434", "openai"),
        ("http://user:pass@93.184.216.34/v1", "openai"),
        ("https://93.184.216.34/v1?x=1", "openai"),
        ("ftp://93.184.216.34/v1", "openai"),
        ("http://93.184.216.34:99999/v1", "openai"),
    ]
    for url, provider in blocked_literals:
        with pytest.raises(FtwError) as err:
            llm_client.validate_endpoint_url(url, provider=provider)
        assert err.value.code == EXIT_CONFIG, f"expected block for {url} ({provider})"

    # DNS fail-closed：空结果 / 异常 / 非法 IP / 内网解析结果均须拒绝。
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [])
    with pytest.raises(FtwError):
        llm_client.validate_endpoint_url("https://api.example.com", provider="openai")

    def boom_dns(*a: Any, **kw: Any) -> list[Any]:
        raise OSError("dns failed")

    monkeypatch.setattr(socket, "getaddrinfo", boom_dns)
    with pytest.raises(FtwError):
        llm_client.validate_endpoint_url("https://api.example.com", provider="openai")

    monkeypatch.setattr(socket, "getaddrinfo", _fake_addrinfo("not-an-ip"))
    with pytest.raises(FtwError):
        llm_client.validate_endpoint_url("https://api.example.com", provider="openai")

    monkeypatch.setattr(socket, "getaddrinfo", _fake_addrinfo("192.168.1.5"))
    with pytest.raises(FtwError):
        llm_client.validate_endpoint_url("https://api.example.com", provider="openai")

    monkeypatch.setattr(socket, "getaddrinfo", _fake_addrinfo("93.184.216.34"))
    assert (
        llm_client.validate_endpoint_url("https://api.example.com/v1", provider="openai")
        == "https://api.example.com/v1"
    )


def test_llm_client_headers_builders_extract_and_post_json() -> None:
    empty_oa = llm_client.build_auth_headers(provider="openai", api_key="   ")
    assert "Authorization" not in empty_oa
    assert empty_oa == {"Content-Type": "application/json"}

    keyed_ant = llm_client.build_auth_headers(provider="anthropic", api_key="sk-ant-test")
    assert keyed_ant["x-api-key"] == "sk-ant-test"
    assert keyed_ant["anthropic-version"] == llm_client.ANTHROPIC_VERSION
    assert "Authorization" not in keyed_ant

    empty_ant = llm_client.build_auth_headers(provider="anthropic", api_key="")
    assert "x-api-key" not in empty_ant

    oa_url, oa_headers, oa_body = llm_client.build_chat_request(
        llm_client.ChatRequestSpec(
            provider="openai",
            base_url="https://api.openai.com/v1/",
            model="gpt-4o-mini",
            api_key="sk-1",
            system="sys",
            prompt="hi",
            max_tokens=16,
            temperature=0,
        )
    )
    assert oa_url == "https://api.openai.com/v1/chat/completions"
    assert oa_headers["Authorization"] == "Bearer sk-1"
    assert oa_body["messages"][0]["role"] == "system"
    assert oa_body["max_tokens"] == 16
    assert (
        llm_client.extract_chat_text("openai", {"choices": [{"message": {"content": "ok"}}]})
        == "ok"
    )

    ant_url, _, ant_body = llm_client.build_chat_request(
        llm_client.ChatRequestSpec(
            provider="anthropic",
            base_url="https://api.anthropic.com/",
            model="claude-test",
            api_key="sk-ant",
            system="sys",
            prompt="hi",
        )
    )
    assert ant_url == "https://api.anthropic.com/v1/messages"
    assert ant_body["system"] == "sys"
    assert ant_body["max_tokens"] == llm_client.DEFAULT_ANTHROPIC_MAX_TOKENS
    assert (
        llm_client.extract_chat_text(
            "anthropic", {"content": [{"type": "text", "text": "hello"}]}
        )
        == "hello"
    )

    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "pong"}}]})

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        status, body = llm_client.post_json(
            oa_url, oa_body, headers=oa_headers, max_response_bytes=1024, client=client
        )
    assert status == 200
    assert llm_client.extract_chat_text("openai", body) == "pong"

    # 3xx 重定向必须拒绝。
    def redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})

    with httpx.Client(transport=httpx.MockTransport(redirect_handler)) as client:
        with pytest.raises(FtwError) as redir_err:
            llm_client.post_json(oa_url, oa_body, headers=oa_headers, client=client)
        assert redir_err.value.code == EXIT_TEACHER

    # 超过 max_response_bytes（无 content-length 分块）必须拒绝。
    def big_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"x":"' + b"a" * 2048 + b'"}')

    with httpx.Client(transport=httpx.MockTransport(big_handler)) as client:
        with pytest.raises(FtwError) as size_err:
            llm_client.post_json(
                oa_url, oa_body, headers=oa_headers, max_response_bytes=128, client=client
            )
        assert size_err.value.code == EXIT_TEACHER

    # 非 JSON 4xx 错误体保留 error_text。
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="bad gateway")

    with httpx.Client(transport=httpx.MockTransport(err_handler)) as client:
        err_status, err_body = llm_client.post_json(
            oa_url, oa_body, headers=oa_headers, client=client
        )
    assert err_status == 502
    assert err_body == {"error_text": "bad gateway"}


# --- xlsx_guard.py ------------------------------------------------------------


def test_xlsx_guard_valid_archive_and_benign_media(tmp_path: Path) -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    rels = _WORKBOOK_RELS_XML.replace(
        b"</Relationships>",
        (
            b'<Relationship Id="rId2" '
            b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            b'Target="media/logo.png"/>'
            b'<Relationship Id="rId3" '
            b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
            b'Target="https://example.com/help" TargetMode="External"/>'
            b"</Relationships>"
        ),
    )
    payload = _build_xlsx_bytes(
        {
            "xl/_rels/workbook.xml.rels": rels,
            "xl/media/logo.png": png,
        }
    )
    xlsx_guard.validate_xlsx_bytes(payload)
    archive = tmp_path / "ok.xlsx"
    archive.write_bytes(payload)
    xlsx_guard.validate_xlsx_archive(archive)
    assert xlsx_guard.check_cell_bytes("ok") == "ok"
    with pytest.raises(FtwError) as cell_err:
        xlsx_guard.check_cell_bytes("a" * (xlsx_guard.XLSX_MAX_CELL_BYTES + 1))
    assert cell_err.value.code == EXIT_PARSE


def test_xlsx_guard_rejects_attack_vectors(tmp_path: Path) -> None:
    dup_info = zipfile.ZipInfo("XL/WORKBOOK.XML")
    symlink_info = zipfile.ZipInfo("xl/link.xml")
    symlink_info.external_attr = (0o120777 << 16)
    encrypted_raw = bytearray(
        _build_xlsx_bytes(extra_infos=[(zipfile.ZipInfo("xl/secret.xml"), b"<a/>")])
    )
    cd_idx = encrypted_raw.rfind(b"PK\x01\x02")
    assert cd_idx >= 0
    encrypted_raw[cd_idx + 8] |= 0x1

    cases: dict[str, bytes] = {
        "not_zip": b"plain text",
        "missing_content_types": _build_xlsx_bytes(drop=("[Content_Types].xml",)),
        "xxe_doctype": _build_xlsx_bytes(
            {"xl/worksheets/sheet1.xml": b'<?xml version="1.0"?><!DOCTYPE a><worksheet/>'}
        ),
        "utf16_xml": _build_xlsx_bytes(
            {"xl/worksheets/sheet1.xml": "\ufeff<?xml version='1.0'?>".encode("utf-16-le")}
        ),
        "ebcdic_xml": _build_xlsx_bytes({"xl/worksheets/sheet1.xml": b"\x4c\x6f\xa7\x94\x40"}),
        "macro_vba": _build_xlsx_bytes({"xl/vbaProject.bin": b"macro"}),
        "duplicate_member": _build_xlsx_bytes(extra_infos=[(dup_info, _WORKBOOK_XML)]),
        "symlink_member": _build_xlsx_bytes(extra_infos=[(symlink_info, b"<a/>")]),
        "encrypted_member": bytes(encrypted_raw),
        "bad_image_magic": _build_xlsx_bytes({"xl/media/fake.png": b"not-a-png-header"}),
        "binary_xml_smuggle": _build_xlsx_bytes({"xl/media/evil.bin": b"  <?xml version='1.0'?>"}),
        "bad_rels_traversal": _build_xlsx_bytes(
            {
                "xl/_rels/workbook.xml.rels": (
                    b'<Relationships xmlns="' + _RELS_NS + b'">'
                    b'<Relationship Id="rId1" Type="' + _DOC_RELS + b'/worksheet" '
                    b'Target="../../etc/passwd.xml"/></Relationships>'
                )
            }
        ),
        "dup_rel_id": _build_xlsx_bytes(
            {
                "xl/_rels/workbook.xml.rels": (
                    b'<Relationships xmlns="' + _RELS_NS + b'">'
                    b'<Relationship Id="rId1" Type="' + _DOC_RELS + b'/worksheet" '
                    b'Target="worksheets/sheet1.xml"/>'
                    b'<Relationship Id="rId1" Type="' + _DOC_RELS + b'/worksheet" '
                    b'Target="worksheets/sheet1.xml"/></Relationships>'
                )
            }
        ),
        "external_non_hyperlink": _build_xlsx_bytes(
            {
                "xl/_rels/workbook.xml.rels": (
                    b'<Relationships xmlns="' + _RELS_NS + b'">'
                    b'<Relationship Id="rId1" Type="' + _DOC_RELS + b'/worksheet" '
                    b'Target="https://evil.example/s.xml" TargetMode="external"/></Relationships>'
                )
            }
        ),
        "bad_sheet_rel": _build_xlsx_bytes(
            {
                "xl/workbook.xml": (
                    b'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    b'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    b'<sheets><sheet name="S1" sheetId="1" r:id="rId99"/></sheets></workbook>'
                )
            }
        ),
        "content_type_smuggle": _build_xlsx_bytes(
            {
                "[Content_Types].xml": _CONTENT_TYPES_XML.replace(
                    b"</Types>",
                    b'<Override PartName="/xl/media/x.bin" ContentType="application/xml"/></Types>',
                )
            }
        ),
        "zip_bomb": _build_xlsx_bytes(
            {"xl/worksheets/sheet1.xml": b"A" * 200_000},
            compression=zipfile.ZIP_DEFLATED,
        ),
    }
    for name, data in cases.items():
        with pytest.raises(FtwError) as err:
            xlsx_guard.validate_xlsx_bytes(data, label=name)
        assert err.value.code == EXIT_PARSE, f"failed to reject {name}"

    with pytest.raises(FtwError) as missing_err:
        xlsx_guard.validate_xlsx_archive(tmp_path / "does_not_exist.xlsx")
    assert missing_err.value.code == EXIT_PARSE


def test_xlsx_guard_content_type_media_matching() -> None:
    printer_ct = _CONTENT_TYPES_XML.replace(
        b"</Types>",
        (
            b'<Override PartName="/xl/printerSettings/printerSettings1.bin" '
            b'ContentType="application/vnd.openxmlformats-officedocument.'
            b'spreadsheetml.printerSettings"/></Types>'
        ),
    )
    printer_rels = _WORKBOOK_RELS_XML.replace(
        b"</Relationships>",
        (
            b'<Relationship Id="rId2" Type="' + _DOC_RELS + b'/printerSettings" '
            b'Target="printerSettings/printerSettings1.bin"/></Relationships>'
        ),
    )
    benign = _build_xlsx_bytes(
        {
            "[Content_Types].xml": printer_ct,
            "xl/_rels/workbook.xml.rels": printer_rels,
            "xl/printerSettings/printerSettings1.bin": b"HP LaserJet\x00\x01\x02",
        }
    )
    xlsx_guard.validate_xlsx_bytes(benign)

    for media_type in (
        b"application/xml",
        b"text/xml; charset=utf-8",
        b"application/vnd.custom+xml",
        b"application/xml-external-parsed-entity",
    ):
        smuggled_ct = _CONTENT_TYPES_XML.replace(
            b"</Types>",
            (
                b'<Override PartName="/xl/media/x.bin" ContentType="'
                + media_type
                + b'"/></Types>'
            ),
        )
        with pytest.raises(FtwError) as err:
            xlsx_guard.validate_xlsx_bytes(_build_xlsx_bytes({"[Content_Types].xml": smuggled_ct}))
        assert err.value.code == EXIT_PARSE, f"failed to reject {media_type!r}"

