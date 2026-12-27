"""日志增量读取：CLI 跟随与 API 的 SSE 流共用同一份实现。

按字节记位置：多字节字符不会被截成乱码；行缓冲留给调用方，因为打印方式
（整行、逐行、JSON）由调用方决定。
"""

from __future__ import annotations

from pathlib import Path

# 历史太长时只给最近这一段，别一次灌满终端或浏览器。
TAIL_BYTES = 64 * 1024
# 反向 seek 读日志尾部的单块大小。
TAIL_CHUNK_BYTES = 8192


def _trim_incomplete_utf8(data: bytes) -> bytes:
    """截掉末尾未闭合的多字节 UTF-8 序列，保证增量读的字节游标落在字符边界上。"""
    if not data:
        return data
    length = len(data)
    # UTF-8 单字符最长 4 字节，最多回退 3 个续字节找首字节。
    start = max(0, length - 4)
    idx = length - 1
    while idx >= start and (data[idx] & 0xC0) == 0x80:
        idx -= 1
    if idx < start:
        return data
    lead = data[idx]
    if lead < 0x80:
        return data
    if (lead & 0xE0) == 0xC0:
        needed = 2
    elif (lead & 0xF0) == 0xE0:
        needed = 3
    elif (lead & 0xF8) == 0xF0:
        needed = 4
    else:
        return data
    return data[:idx] if (length - idx) < needed else data


def tail_start(path: Path, limit: int = TAIL_BYTES) -> int:
    """从文件尾往回留一段，返回起始字节位置。文件不存在时从 0 开始。"""
    if not path.is_file():
        return 0
    return max(0, path.stat().st_size - limit)


def read_new(path: Path, position: int, *, max_bytes: int = TAIL_BYTES) -> tuple[str, int]:
    """读文件新增部分，返回 (文本, 新字节位置)。文件不存在时原样返回。

    位置越过文件尾说明日志被截断/轮转（超限清理、rotate）：返回位置 0 让调用方
    从头跟随，别在错位的字节上继续读。调用方靠「进 >0、出 0」识别这次重置。
    单次读取受 max_bytes 上限约束，避免单帧 SSE 撑爆内存。
    """
    if not path.is_file():
        return "", position
    size = path.stat().st_size
    if position > size:
        return "", 0
    with path.open("rb") as handle:
        handle.seek(position)
        data = handle.read(max_bytes) if max_bytes > 0 else handle.read()
    if max_bytes > 0 and len(data) == max_bytes and position + len(data) < size:
        data = _trim_incomplete_utf8(data)
    return data.decode("utf-8", errors="replace"), position + len(data)


def tail_lines(path: Path, count: int) -> list[str]:
    """末尾若干行：从文件尾反向分块 seek 读取，不全量加载大日志。"""
    if count <= 0 or not path.is_file():
        return []
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size == 0:
        return []
    chunks: list[bytes] = []
    pos = size
    newlines = 0
    with path.open("rb") as handle:
        while pos > 0 and newlines <= count:
            step = min(TAIL_CHUNK_BYTES, pos)
            pos -= step
            handle.seek(pos)
            chunk = handle.read(step)
            chunks.append(chunk)
            newlines += chunk.count(b"\n")
    raw = b"".join(reversed(chunks))
    return raw.decode("utf-8", errors="replace").splitlines()[-count:]


def read_tail_text(path: Path, limit: int = TAIL_BYTES) -> tuple[str, bool]:
    """读取至多 limit 字节的文件尾部文本，返回 (text, truncated)。

    文件不存在、读失败或 limit <= 0 时返回 ("", False)。
    超过 limit 且尾窗含换行符时丢弃首条半截行；
    若尾窗内无换行符（超 limit 的单行），保留解码后的尾窗内容避免丢空。
    """
    if limit <= 0 or not path.is_file():
        return "", False
    try:
        size = path.stat().st_size
        if size <= limit:
            return path.read_bytes().decode("utf-8", errors="replace"), False
        with path.open("rb") as handle:
            handle.seek(size - limit)
            raw = handle.read(limit)
    except OSError:
        return "", False
    newline = raw.find(b"\n")
    if newline != -1:
        raw = raw[newline + 1 :]
    return raw.decode("utf-8", errors="replace"), True

