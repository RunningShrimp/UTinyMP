"""共享 SQLite 连接、inode 感知幂等建表、写事务与不透明分页游标工具。"""

from __future__ import annotations

import base64
import binascii
import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from ftflow.core.errors import EXIT_CONFIG, FtwError

DEFAULT_BUSY_TIMEOUT_MS = 5000
MAX_CURSOR_CHARS = 4096

_DbStamp = tuple[Path, int, int, int]
_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: set[_DbStamp] = set()


def _validate_busy_timeout(busy_timeout_ms: int) -> int:
    if isinstance(busy_timeout_ms, bool) or not isinstance(busy_timeout_ms, int):
        raise FtwError("busy_timeout_ms 必须为非负整数", code=EXIT_CONFIG)
    if busy_timeout_ms < 0:
        raise FtwError("busy_timeout_ms 必须为非负整数", code=EXIT_CONFIG)
    return busy_timeout_ms


def _discard_path(resolved: Path) -> None:
    stale = [stamp for stamp in _INITIALIZED_DBS if stamp[0] == resolved]
    for stamp in stale:
        _INITIALIZED_DBS.discard(stamp)


def _schema_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA schema_version").fetchone()
    return int(row[0]) if row is not None else 0


def _db_stamp(conn: sqlite3.Connection, db_path: Path, resolved: Path) -> _DbStamp | None:
    try:
        st = db_path.stat()
    except OSError:
        return None
    return (resolved, st.st_dev, st.st_ino, _schema_version(conn))


def _configure_connection(conn: sqlite3.Connection, timeout_ms: int) -> None:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA busy_timeout = {timeout_ms}")
    conn.execute("PRAGMA synchronous = NORMAL")


def _ensure_initialized(
    conn: sqlite3.Connection,
    db_path: Path,
    resolved: Path,
    init_fn: Callable[[sqlite3.Connection], None],
) -> None:
    with _INIT_LOCK:
        stamp = _db_stamp(conn, db_path, resolved)
        if stamp is not None and stamp in _INITIALIZED_DBS:
            return
        _discard_path(resolved)
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("BEGIN IMMEDIATE")
        try:
            init_fn(conn)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                with suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
            raise
        final_stamp = _db_stamp(conn, db_path, resolved)
        if final_stamp is not None:
            _INITIALIZED_DBS.add(final_stamp)


def connect(
    db_path: Path,
    *,
    init_fn: Callable[[sqlite3.Connection], None],
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
) -> sqlite3.Connection:
    """打开并配置 SQLite 连接；按 (resolved_path, st_dev, st_ino, schema_version) 自动重初始化。"""
    timeout_ms = _validate_busy_timeout(busy_timeout_ms)
    resolved = db_path.resolve()
    if not db_path.is_file():
        # 删除后重建可能复用相同 inode，连接前先清除旧记录。
        with _INIT_LOCK:
            _discard_path(resolved)
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, isolation_level=None)
    try:
        _configure_connection(conn, timeout_ms)
        _ensure_initialized(conn, db_path, resolved, init_fn)
    except BaseException:
        conn.close()
        raise
    return conn


@contextmanager
def transaction(
    db_path: Path,
    *,
    init_fn: Callable[[sqlite3.Connection], None],
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
) -> Iterator[sqlite3.Connection]:
    """开启 BEGIN IMMEDIATE 写事务，退出时自动提交或回滚并关闭连接。"""
    conn = connect(db_path, init_fn=init_fn, busy_timeout_ms=busy_timeout_ms)
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            with suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def encode_cursor(payload: dict[str, Any]) -> str:
    """将字典载荷编码为无填充 urlsafe Base64 不透明分页游标。"""
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(token: str) -> dict[str, Any]:
    """解码 urlsafe Base64 JSON 分页游标；非法格式抛出 EXIT_CONFIG 错误。"""
    if (
        not isinstance(token, str)
        or not token
        or len(token) > MAX_CURSOR_CHARS
        or any(ch.isspace() for ch in token)
    ):
        raise FtwError("无效的分页游标", code=EXIT_CONFIG)
    try:
        ascii_token = token.encode("ascii")
        padded = ascii_token + b"=" * (-len(ascii_token) % 4)
        decoded = base64.b64decode(padded, altchars=b"-_", validate=True)
        payload = json.loads(decoded.decode("utf-8"))
    except (UnicodeEncodeError, UnicodeDecodeError, binascii.Error, ValueError) as exc:
        raise FtwError("无效的分页游标", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict):
        raise FtwError("无效的分页游标", code=EXIT_CONFIG)
    return payload
