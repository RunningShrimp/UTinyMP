"""跨进程资源锁：GPU 独占与同工程并发拒绝（AGENTS R6、PRD 退出码 17）。

用 fcntl.flock 而不是 PID 文件：flock 由内核在进程退出时自动释放，
进程被 kill 也不会留下「假占用」的锁；PID 文件还得额外判断进程是否活着，
而且判断和占用之间存在竞态。flock 是 POSIX 语义，Windows 不支持，
本项目只承诺 Linux + macOS。
"""

from __future__ import annotations

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from ftflow.core.errors import EXIT_CONCURRENT, EXIT_CONFIG, EXIT_RUNTIME, FtwError
from ftflow.core.platform_ops import lock_fd

LOCK_DIR = "state/locks"
CONCURRENT_EXIT = EXIT_CONCURRENT
SHARED_PREFIX = "shared:"


def _validate_resource(resource: str) -> tuple[str, bool]:
    """解析可选 shared: 前缀并拒绝路径分隔符、..、空名与空字节。"""
    is_shared = resource.startswith(SHARED_PREFIX)
    canonical = resource[len(SHARED_PREFIX) :] if is_shared else resource
    if (
        not canonical
        or canonical in (".", "..")
        or "/" in canonical
        or "\\" in canonical
        or ".." in canonical
        or "\x00" in canonical
    ):
        raise FtwError(
            f"非法的锁资源名：{resource!r}",
            code=EXIT_CONFIG,
            hint="锁资源名不能包含路径分隔符、.. 或空字节",
        )
    return canonical, is_shared


def _normalize_resources(resources: tuple[str, ...]) -> tuple[tuple[str, bool], ...]:
    """去重并按规范名排序（同一资源同时请求独占与共享时保留独占）。"""
    modes: dict[str, bool] = {}
    for resource in resources:
        canonical, is_shared = _validate_resource(resource)
        if canonical in modes:
            modes[canonical] = modes[canonical] and is_shared
        else:
            modes[canonical] = is_shared
    return tuple(sorted(modes.items(), key=lambda item: item[0]))


def lock_path(root: Path, resource: str) -> Path:
    canonical, _ = _validate_resource(resource)
    return root / LOCK_DIR / f"{canonical}.lock"


@dataclass
class ResourceLock:
    """一组已持有的 flock。release() 关闭 fd 即释放锁（内核行为）。"""

    root: Path
    resources: tuple[str, ...]
    _fds: list[int] = field(default_factory=list)

    def acquire(self) -> ResourceLock:
        normalized = _normalize_resources(self.resources)
        base = self.root / LOCK_DIR
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise FtwError(
                f"创建锁目录失败：{exc}",
                code=EXIT_RUNTIME,
                hint="检查 state/locks 目录权限与磁盘空间",
            ) from exc
        for canonical, is_shared in normalized:
            self._acquire_one(base / f"{canonical}.lock", canonical, is_shared)
        return self

    def _close_quietly(self, handle: int | None) -> None:
        if handle is not None:
            try:
                os.close(handle)
            except OSError:
                pass

    def _acquire_one(self, path: Path, canonical: str, is_shared: bool) -> None:
        handle: int | None = None
        try:
            handle = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
            lock_fd(handle, shared=is_shared)
        except BlockingIOError as exc:
            self._close_quietly(handle)
            self.release()
            raise FtwError(
                f"资源被占用：{canonical}",
                code=EXIT_CONCURRENT,
                hint="同工程或同一 GPU 上已有任务在跑，先 stop 它或等它结束",
            ) from exc
        except OSError as exc:
            self._close_quietly(handle)
            self.release()
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                raise FtwError(
                    f"资源被占用：{canonical}",
                    code=EXIT_CONCURRENT,
                    hint="同工程或同一 GPU 上已有任务在跑，先 stop 它或等它结束",
                ) from exc
            raise FtwError(
                f"获取资源锁失败：{canonical}（{exc}）",
                code=EXIT_RUNTIME,
                hint="检查 state/locks 目录权限、磁盘空间或文件系统是否支持 flock",
            ) from exc
        self._fds.append(handle)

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
