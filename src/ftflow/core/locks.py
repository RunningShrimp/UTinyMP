"""跨进程资源锁：GPU 独占与同工程并发拒绝（AGENTS R6、PRD 退出码 17）。

用 fcntl.flock 而不是 PID 文件：flock 由内核在进程退出时自动释放，
进程被 kill 也不会留下「假占用」的锁；PID 文件还得额外判断进程是否活着，
而且判断和占用之间存在竞态。flock 是 POSIX 语义，Windows 不支持，
本项目只承诺 Linux + macOS。
"""

from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from ftflow.core.errors import FtwError

LOCK_DIR = "state/locks"
CONCURRENT_EXIT = 17


def lock_path(root: Path, resource: str) -> Path:
    return root / LOCK_DIR / f"{resource}.lock"


@dataclass
class ResourceLock:
    """一组已持有的 flock。release() 关闭 fd 即释放锁（内核行为）。"""

    root: Path
    resources: tuple[str, ...]
    _fds: list[int] = field(default_factory=list)

    def acquire(self) -> ResourceLock:
        base = self.root / LOCK_DIR
        base.mkdir(parents=True, exist_ok=True)
        for resource in self.resources:
            handle = os.open(lock_path(self.root, resource), os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                os.close(handle)
                raise FtwError(
                    f"资源被占用：{resource}",
                    code=CONCURRENT_EXIT,
                    hint="同工程或同一 GPU 上已有任务在跑，先 stop 它或等它结束",
                ) from exc
            self._fds.append(handle)
        return self

    def fds(self) -> tuple[int, ...]:
        """已持有的 fd；交给子进程继承，锁随子进程存活而保持。"""
        return tuple(self._fds)

    def release(self) -> None:
        while self._fds:
            handle = self._fds.pop()
            try:
                os.close(handle)
            except OSError:
                continue


@contextmanager
def acquire(root: Path, resources: tuple[str, ...]) -> Iterator[ResourceLock]:
    """拿一组资源锁；退出时释放（异常路径也释放）。

    中途拿不到（比如工程锁拿到了但 GPU 锁被占）时，已经拿到的锁要立刻放掉，
    否则会留下一个没人持有的「假占用」。
    """
    lock = ResourceLock(root=root, resources=resources)
    try:
        lock.acquire()
        yield lock
    finally:
        lock.release()
