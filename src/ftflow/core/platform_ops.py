"""跨平台 OS 原语：非阻塞文件锁与进程组启停（零顶层 fcntl / msvcrt 导入）。"""

from __future__ import annotations

import errno
import os
import signal
import subprocess
import sys
from typing import Any

_WIN_CREATE_NEW_PROCESS_GROUP = 0x00000200


def lock_fd(fd: int, *, shared: bool = False) -> None:
    """对已打开的文件描述符加非阻塞锁；竞争失败统一抛出 BlockingIOError。"""
    if sys.platform == "win32":
        import msvcrt

        # msvcrt.locking 不提供共享非阻塞锁，Windows 侧回退为 1 字节独占锁。
        pos = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLOCK):
                raise BlockingIOError(exc.errno, exc.strerror or "资源锁已被占用") from exc
            raise
        finally:
            os.lseek(fd, pos, os.SEEK_SET)
        return

    import fcntl

    flag = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB
    try:
        fcntl.flock(fd, flag)
    except BlockingIOError:
        raise
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
            raise BlockingIOError(exc.errno, exc.strerror or "资源锁已被占用") from exc
        raise


def popen_group_kwargs() -> dict[str, Any]:
    """返回 subprocess.Popen 所需的跨平台独立进程组参数。"""
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", _WIN_CREATE_NEW_PROCESS_GROUP)
        return {"creationflags": flags}
    return {"start_new_session": True}


def kill_process_group(pid: int, *, force: bool = True) -> None:
    """向目标进程组发送终止信号；POSIX 下 killpg 失败回退为 os.kill。"""
    if pid <= 0:
        raise ValueError(f"pid 必须为正整数：{pid}")
    if sys.platform == "win32":
        os.kill(pid, signal.SIGTERM)
        return
    sig = signal.SIGKILL if force else signal.SIGTERM
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        os.kill(pid, sig)
