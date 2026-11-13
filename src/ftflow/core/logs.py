"""日志增量读取：CLI 跟随与 API 的 SSE 流共用同一份实现。

按字节记位置：多字节字符不会被截成乱码；行缓冲留给调用方，因为打印方式
（整行、逐行、JSON）由调用方决定。
"""

from __future__ import annotations

from pathlib import Path

# 历史太长时只给最近这一段，别一次灌满终端或浏览器。
TAIL_BYTES = 64 * 1024


def tail_start(path: Path, limit: int = TAIL_BYTES) -> int:
    """从文件尾往回留一段，返回起始字节位置。文件不存在时从 0 开始。"""
    if not path.is_file():
        return 0
    return max(0, path.stat().st_size - limit)


def read_new(path: Path, position: int) -> tuple[str, int]:
    """读文件新增部分，返回 (文本, 新字节位置)。文件不存在时原样返回。

    位置越过文件尾说明日志被截断/轮转（超限清理、rotate）：返回位置 0 让调用方
    从头跟随，别在错位的字节上继续读。调用方靠「进 >0、出 0」识别这次重置。
    """
    if not path.is_file():
        return "", position
    if position > path.stat().st_size:
        return "", 0
    with path.open("rb") as handle:
        handle.seek(position)
        data = handle.read()
    return data.decode("utf-8", errors="replace"), position + len(data)


def tail_lines(path: Path, count: int) -> list[str]:
    """末尾若干行：给 `ftflow logs` 的一次性输出用。"""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    return text.splitlines()[-count:]
