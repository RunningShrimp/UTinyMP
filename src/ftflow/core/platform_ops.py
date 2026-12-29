"""跨平台 OS 原语：非阻塞/阻塞文件锁、进程组探活与启停、venv 可执行路径与私钥权限收敛。

保持零顶层 fcntl / msvcrt 导入，确保模块可在 Linux/macOS/Windows 任意平台安全加载。
"""

from __future__ import annotations

import ctypes
import errno
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

_WIN_CREATE_NEW_PROCESS_GROUP = 0x00000200
_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
_ERROR_ACCESS_DENIED = 5
_ERROR_SHARING_VIOLATION = 32
_ERROR_LOCK_VIOLATION = 33
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_PS_TIMEOUT_S = 2.0
_TASKKILL_TIMEOUT_S = 5.0


def _win32_lock_flags(*, shared: bool, blocking: bool) -> int:
    """计算 Win32 LockFileEx 标志位：非 shared 加独占，非 blocking 加立即失败。"""
    flags = 0 if shared else _LOCKFILE_EXCLUSIVE_LOCK
    if not blocking:
        flags |= _LOCKFILE_FAIL_IMMEDIATELY
    return flags


def _map_win32_lock_error(err: int) -> OSError:
    """将 Win32 锁竞争错误码映射为 BlockingIOError，其余错误保留为 OSError。"""
    if err in (_ERROR_LOCK_VIOLATION, _ERROR_SHARING_VIOLATION):
        return BlockingIOError(err, "资源锁已被占用")
    return OSError(err, f"Windows 文件锁失败（WinError {err}）")


class _Overlapped(ctypes.Structure):
    """Win32 OVERLAPPED 结构体（自然对齐：32 位 20 字节，64 位 32 字节）。"""

    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    ]


def _lock_fd_win32(fd: int, *, shared: bool, blocking: bool) -> None:
    if sys.platform != "win32":
        raise RuntimeError("_lock_fd_win32 仅支持 Windows 平台")
    import msvcrt
    from ctypes import wintypes

    # LockFileEx 同时支持共享与独占锁，且不修改 fd 当前读写偏移。
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    lock_file_ex = kernel32.LockFileEx
    lock_file_ex.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    lock_file_ex.restype = wintypes.BOOL
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
    overlapped = _Overlapped()
    flags = _win32_lock_flags(shared=shared, blocking=blocking)
    if not lock_file_ex(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
        raise _map_win32_lock_error(ctypes.get_last_error())


def _lock_fd_posix(fd: int, *, shared: bool, blocking: bool) -> None:
    import fcntl

    flag = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    if not blocking:
        flag |= fcntl.LOCK_NB
    try:
        fcntl.flock(fd, flag)
    except BlockingIOError:
        raise
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
            raise BlockingIOError(exc.errno, exc.strerror or "资源锁已被占用") from exc
        raise


def lock_fd(fd: int, *, shared: bool = False, blocking: bool = False) -> None:
    """对已打开的文件描述符加文件锁；非阻塞竞争失败统一抛出 BlockingIOError。"""
    if sys.platform == "win32":
        _lock_fd_win32(fd, shared=shared, blocking=blocking)
        return
    _lock_fd_posix(fd, shared=shared, blocking=blocking)


def popen_group_kwargs() -> dict[str, Any]:
    """返回 subprocess.Popen 所需的跨平台独立进程组参数。"""
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", _WIN_CREATE_NEW_PROCESS_GROUP)
        return {"creationflags": flags}
    return {"start_new_session": True}


def popen_pass_fds_kwargs(fds: tuple[int, ...]) -> dict[str, Any]:
    """POSIX 透传需继承的锁 fd；Windows 不支持 pass_fds。"""
    if sys.platform != "win32":
        return {"pass_fds": fds}
    return {}


def is_zombie(pid: int) -> bool:
    """判断 POSIX 进程是否处于 zombie(Z) 态；Windows 恒返回 False。"""
    if pid <= 0 or sys.platform == "win32":
        return False
    try:
        completed = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=_PS_TIMEOUT_S,
            check=False,
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0 and completed.stdout.strip().startswith("Z")


def _process_alive_win32(pid: int) -> bool:
    if sys.platform != "win32":
        raise RuntimeError("_process_alive_win32 仅支持 Windows 平台")
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    get_exit_code = kernel32.GetExitCodeProcess
    get_exit_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    get_exit_code.restype = wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL

    handle = open_process(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return int(ctypes.get_last_error()) == _ERROR_ACCESS_DENIED
    try:
        exit_code = wintypes.DWORD()
        if not get_exit_code(handle, ctypes.byref(exit_code)):
            return False
        return int(exit_code.value) == _STILL_ACTIVE
    finally:
        close_handle(handle)


def process_alive(pid: int) -> bool:
    """判断进程是否存活；POSIX 排除 zombie 态，权限拒绝视为存活。"""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        return _process_alive_win32(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return not is_zombie(pid)


def _group_only_zombies(pgid: int) -> bool:
    try:
        completed = subprocess.run(
            ["ps", "-eo", "pgid=,stat="],
            capture_output=True,
            text=True,
            timeout=_PS_TIMEOUT_S,
            check=False,
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if completed.returncode != 0:
        return False
    target = str(pgid)
    stats = [
        parts[1]
        for line in completed.stdout.splitlines()
        if len(parts := line.split()) >= 2 and parts[0] == target
    ]
    return bool(stats) and all(stat.startswith("Z") for stat in stats)


def group_alive(pgid: int) -> bool:
    """判断进程组是否仍有非 zombie 成员；Windows 委托 process_alive。"""
    if pgid <= 0:
        return False
    if sys.platform == "win32":
        return process_alive(pgid)
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return not _group_only_zombies(pgid)


def current_pgrp() -> int:
    """返回当前进程组 ID；Windows 回退为当前 PID。"""
    if sys.platform == "win32":
        return os.getpid()
    return os.getpgrp()


def child_pgid(pid: int) -> int:
    """返回子进程所属进程组 ID；Windows 或查询失败时回退为 pid。"""
    if sys.platform == "win32":
        return pid
    try:
        return os.getpgid(pid)
    except OSError:
        return pid


def _kill_process_group_win32(pid: int, *, force: bool) -> None:
    if not force:
        ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
        if ctrl_break is not None:
            try:
                os.kill(pid, ctrl_break)
                return
            except OSError:
                pass
        os.kill(pid, signal.SIGTERM)
        return
    try:
        completed = subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            capture_output=True,
            timeout=_TASKKILL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        os.kill(pid, signal.SIGTERM)
        return
    if completed.returncode != 0 and process_alive(pid):
        os.kill(pid, signal.SIGTERM)


def kill_process_group(pid: int, *, force: bool = True) -> None:
    """向目标进程组发送终止信号；POSIX 下 killpg 失败回退为 os.kill。"""
    if pid <= 0:
        raise ValueError(f"pid 必须为正整数：{pid}")
    if sys.platform == "win32":
        _kill_process_group_win32(pid, force=force)
        return
    sig = signal.SIGKILL if force else signal.SIGTERM
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        os.kill(pid, sig)


def venv_executable(venv_dir: Path, name: str) -> Path:
    """返回虚拟环境内可执行文件路径（POSIX bin/<name>，Windows Scripts/<name>.exe）。"""
    if sys.platform == "win32":
        exe = name if name.lower().endswith(".exe") else f"{name}.exe"
        return venv_dir / "Scripts" / exe
    return venv_dir / "bin" / name


def restrict_private_mode(path: Path, mode: int = 0o600) -> None:
    """收敛私钥/机密文件权限；Windows 尽力调用 icacls，缺失或失败时静默跳过。"""
    if sys.platform != "win32":
        os.chmod(path, mode)
        return
    icacls = shutil.which("icacls")
    if icacls is None:
        return
    user = os.environ.get("USERNAME") or os.environ.get("USER")
    if not user:
        return
    if path.is_dir():
        perm = f"{user}:(OI)(CI)F"
    elif mode & 0o100:
        perm = f"{user}:(F)"
    else:
        perm = f"{user}:(M)"
    try:
        subprocess.run(
            [icacls, str(path), "/inheritance:r", "/grant:r", perm],
            capture_output=True,
            timeout=_TASKKILL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return
