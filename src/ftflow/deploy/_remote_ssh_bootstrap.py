"""SSH 平台密钥对生成、PTY 与 SSH_ASKPASS 公钥注入引导子模块。

从 _remote_ssh.py 拆出以降低单模块体积；严格禁止反向 import _remote_ssh
或 import supervisor/agent（AGENTS.md §5.2，scripts/fitness_check.sh）。
注意：顶层绝不导入 pty / fcntl / termios（仅在 _run_pty_session 内延迟导入 pty），
保持 Windows 控制面可正常导入 ftflow.deploy.remote。
"""

from __future__ import annotations

import errno
import os
import re
import select
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftflow.core import platform_ops
from ftflow.core.errors import EXIT_CONFIG, FtwError

CONNECT_TIMEOUT = 8
PROBE_TIMEOUT = 20
EXIT_ENV_PRECHECK = 10
EXIT_REMOTE_UNREACHABLE = 13
EXIT_REMOTE_VERIFY = 18

PTY_READ_BYTES = 4096
PTY_POLL_INTERVAL_S = 0.2
PTY_OUTPUT_CAP_BYTES = 65536
PTY_TERM_WAIT_S = 2.0
_PTY_TRAMPOLINE = (
    "import fcntl, os, sys, termios; "
    "fcntl.ioctl(0, termios.TIOCSCTTY, 0); "
    "os.execvp(sys.argv[1], sys.argv[1:])"
)
_ASKPASS_ENV_VAR = "FTFLOW_SSH_ASKPASS_SECRET"
_UMASK_LOCK = threading.Lock()

_PUBKEY_RE = re.compile(
    r"^(?:ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)"
    r"|sk-ssh-ed25519@openssh\.com|sk-ecdsa-sha2-nistp256@openssh\.com)"
    r" [A-Za-z0-9+/=]+(?: [^\r\n]*)?$"
)
_HOST_KEY_PROMPT_RE = re.compile(
    r"\(yes/no(?:/\[fingerprint\])?\)|continue connecting|host key fingerprint",
    re.IGNORECASE,
)
_OTP_PROMPT_RE = re.compile(
    r"(?:verification code|one[- ]time|totp|hotp|\botp\b|\bmfa\b|"
    r"second[- ]factor|security code|\b2fa\b|two[- ]factor|authenticator|"
    r"passcode)",
    re.IGNORECASE,
)
_PASSWORD_PROMPT_RE = re.compile(r"(?:password|passphrase)[^\r\n]*:[ \t]*\Z", re.IGNORECASE)


@dataclass(frozen=True)
class FailureClassifier:
    """由 _remote_ssh.py 注入的 SSH 失败分类与提示回调（零反向 import）。"""

    code: Callable[[str], int]
    hint: Callable[[int], str]


@dataclass(frozen=True)
class InjectOptions:
    """公钥注入可选参数（保持函数 <= 5 参数）。"""

    timeout: int = PROBE_TIMEOUT
    known_hosts_fn: Callable[[], Path] | None = None
    failure: FailureClassifier | None = None


def _default_failure_code(_message: str) -> int:
    return EXIT_REMOTE_UNREACHABLE


def _default_failure_hint(_code: int) -> str:
    return "检查网络、端口与远端 sshd 状态"


_DEFAULT_FAILURE = FailureClassifier(code=_default_failure_code, hint=_default_failure_hint)


def _scrub_secret(text: str, secret: str) -> str:
    """将输出或异常文本里的非空密码替换为占位符，防止凭据外泄。"""
    if not secret:
        return text
    return text.replace(secret, "***")


def _validate_pubkey(pubkey: str) -> None:
    if not pubkey or "\r" in pubkey or "\n" in pubkey or "\x00" in pubkey:
        raise FtwError("公钥格式非法：必须为单行 OpenSSH 公钥", code=EXIT_CONFIG)
    if not _PUBKEY_RE.fullmatch(pubkey):
        raise FtwError("公钥格式非法：不支持的 OpenSSH 公钥类型或结构", code=EXIT_CONFIG)


def _write_pubkey_atomic(pub_path: Path, pubkey: str) -> None:
    if pub_path.is_symlink():
        raise FtwError("平台公钥路径不能是符号链接", code=EXIT_CONFIG)
    descriptor, tmp_name = tempfile.mkstemp(
        dir=pub_path.parent, prefix=".id_ed25519_pub-", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(pubkey + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if sys.platform != "win32":
            os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, pub_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _derive_pubkey_file(priv_path: Path, pub_path: Path) -> None:
    try:
        completed = subprocess.run(
            ["ssh-keygen", "-y", "-f", str(priv_path)],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FtwError(
            "本机没有 ssh-keygen 命令", code=EXIT_ENV_PRECHECK, hint="安装 OpenSSH 客户端"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise FtwError(
            f"导出平台公钥超时（>{PROBE_TIMEOUT}s）",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="检查本机 ssh-keygen 状态",
        ) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise FtwError(f"导出平台公钥失败：{detail[:120]}", code=EXIT_CONFIG)
    derived = completed.stdout[:-1] if completed.stdout.endswith("\n") else completed.stdout
    _validate_pubkey(derived)
    _write_pubkey_atomic(pub_path, derived)


def _generate_keypair_files(priv_path: Path, pub_path: Path) -> None:
    if pub_path.exists():
        raise FtwError("发现孤立公钥文件 ~/.ftflow/id_ed25519.pub（缺少私钥）", code=EXIT_CONFIG)
    try:
        with _UMASK_LOCK:
            old_umask = os.umask(0o077)
            try:
                completed = subprocess.run(
                    ["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "ftflow", "-f", str(priv_path)],
                    capture_output=True,
                    text=True,
                    timeout=PROBE_TIMEOUT,
                    check=False,
                )
            finally:
                os.umask(old_umask)
    except FileNotFoundError as exc:
        raise FtwError(
            "本机没有 ssh-keygen 命令", code=EXIT_ENV_PRECHECK, hint="安装 OpenSSH 客户端"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise FtwError(
            f"生成平台密钥对超时（>{PROBE_TIMEOUT}s）",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="检查本机 ssh-keygen 状态",
        ) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise FtwError(f"生成平台密钥对失败：{detail[:120]}", code=EXIT_CONFIG)


def _ensure_platform_keypair(
    *, derive_pubkey: Callable[[Path, Path], None] | None = None
) -> tuple[Path, Path]:
    """确保 ~/.ftflow/id_ed25519(.pub) 存在且权限合规，拒绝符号链接。"""
    ftflow_dir = Path(os.path.expanduser("~/.ftflow"))
    if ftflow_dir.is_symlink():
        raise FtwError("~/.ftflow 不能是符号链接", code=EXIT_CONFIG)
    ftflow_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if ftflow_dir.is_symlink() or not ftflow_dir.is_dir():
        raise FtwError("~/.ftflow 必须是普通目录", code=EXIT_CONFIG)
    platform_ops.restrict_private_mode(ftflow_dir, 0o700)
    priv_path = ftflow_dir / "id_ed25519"
    pub_path = ftflow_dir / "id_ed25519.pub"
    if priv_path.is_symlink() or pub_path.is_symlink():
        raise FtwError("平台密钥文件不能是符号链接", code=EXIT_CONFIG)
    if priv_path.exists() and not pub_path.exists():
        platform_ops.restrict_private_mode(priv_path, 0o600)
        derive = derive_pubkey if derive_pubkey is not None else _derive_pubkey_file
        derive(priv_path, pub_path)
    elif not priv_path.exists():
        _generate_keypair_files(priv_path, pub_path)
    if priv_path.is_symlink() or pub_path.is_symlink():
        raise FtwError("平台密钥文件不能是符号链接", code=EXIT_CONFIG)
    platform_ops.restrict_private_mode(priv_path, 0o600)
    if sys.platform != "win32":
        os.chmod(pub_path, 0o644)
    return priv_path, pub_path


def _bootstrap_ssh_argv(
    target: dict[str, Any],
    remote_cmd: str,
    *,
    known_hosts_path: Path,
) -> list[str]:
    return [
        "ssh",
        "-o", "BatchMode=no",
        "-o", "NumberOfPasswordPrompts=1",
        "-o", "GSSAPIAuthentication=no",
        "-o", "HostbasedAuthentication=no",
        "-o", "KbdInteractiveAuthentication=yes",
        "-o", "PubkeyAuthentication=no",
        "-o", "PreferredAuthentications=password,keyboard-interactive",
        "-o", "ForwardAgent=no",
        "-o", "ClearAllForwardings=yes",
        "-o", "IdentitiesOnly=yes",
        "-o", f"ConnectTimeout={CONNECT_TIMEOUT}",
        "-o", "ControlMaster=no",
        "-o", "ControlPath=none",
        "-o", "StrictHostKeyChecking=yes",
        "-o", f"UserKnownHostsFile={known_hosts_path}",
        "-p", str(target["port"]),
        f"{target['user']}@{target['host']}",
        remote_cmd,
    ]


def _pubkey_install_script(pubkey: str) -> str:
    return (
        f"PUB={shlex.quote(pubkey)}; "
        'umask 077 && mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh" && '
        'touch "$HOME/.ssh/authorized_keys" && chmod 600 "$HOME/.ssh/authorized_keys" && '
        '{ grep -qxF -- "$PUB" "$HOME/.ssh/authorized_keys" || '
        '{ [ -s "$HOME/.ssh/authorized_keys" ] && '
        '[ -n "$(tail -c1 "$HOME/.ssh/authorized_keys")" ] && '
        'printf \'\\n\' >> "$HOME/.ssh/authorized_keys"; '
        'printf \'%s\\n\' "$PUB" >> "$HOME/.ssh/authorized_keys"; }; }'
    )


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        platform_ops.kill_process_group(proc.pid, force=False)
    except ProcessLookupError:
        return
    except (OSError, ValueError):
        proc.terminate()
    try:
        proc.wait(timeout=PTY_TERM_WAIT_S)
    except subprocess.TimeoutExpired:
        try:
            platform_ops.kill_process_group(proc.pid, force=True)
        except ProcessLookupError:
            return
        except (OSError, ValueError):
            proc.kill()
        proc.wait(timeout=PTY_TERM_WAIT_S)


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])


def _handle_pty_prompts(
    master_fd: int, pending: str, password: str, sent: bool
) -> tuple[bool, str]:
    if _HOST_KEY_PROMPT_RE.search(pending):
        raise FtwError(
            "引导中止：SSH 提示确认主机指纹（需先完成指纹钉死）",
            code=EXIT_REMOTE_VERIFY,
            hint="先确认主机指纹再执行公钥引导",
        )
    if _OTP_PROMPT_RE.search(pending):
        raise FtwError(
            "引导中止：目标主机要求 OTP/2FA 二次验证，不支持一次性密码自动引导",
            code=EXIT_REMOTE_VERIFY,
            hint="改用本地私钥路径或手动将 ~/.ftflow/id_ed25519.pub 加入 authorized_keys",
        )
    if _PASSWORD_PROMPT_RE.search(pending):
        if sent:
            raise FtwError(
                "引导中止：密码认证被拒（出现第二次密码提示）",
                code=EXIT_REMOTE_VERIFY,
                hint="确认密码正确且远端允许密码登录",
            )
        _write_all(master_fd, (password + "\n").encode("utf-8"))
        return True, ""
    return sent, pending[-2048:]


def _drain_pty_session(
    master_fd: int, proc: subprocess.Popen[bytes], password: str, timeout: int
) -> tuple[int, bytes]:
    deadline = time.monotonic() + timeout
    raw_buf = bytearray()
    pending = ""
    sent = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FtwError("公钥引导超时", code=EXIT_REMOTE_UNREACHABLE, hint="检查网络与 sshd")
        readable, _, _ = select.select([master_fd], [], [], min(PTY_POLL_INTERVAL_S, remaining))
        if not readable:
            if proc.poll() is not None:
                break
            continue
        try:
            chunk = os.read(master_fd, PTY_READ_BYTES)
        except OSError as exc:
            if exc.errno == errno.EIO:
                break
            raise
        if not chunk:
            break
        raw_buf.extend(chunk)
        if len(raw_buf) > PTY_OUTPUT_CAP_BYTES:
            del raw_buf[:-PTY_OUTPUT_CAP_BYTES]
        pending += chunk.decode("utf-8", errors="replace")
        sent, pending = _handle_pty_prompts(master_fd, pending, password, sent)
    wait_budget = max(0.5, deadline - time.monotonic())
    try:
        rc = proc.wait(timeout=wait_budget)
    except subprocess.TimeoutExpired as exc:
        raise FtwError(
            "公钥引导超时", code=EXIT_REMOTE_UNREACHABLE, hint="检查网络与 sshd"
        ) from exc
    return rc, bytes(raw_buf)


def _spawn_pty_ssh(argv: list[str], slave_fd: int) -> subprocess.Popen[bytes]:
    if not argv or shutil.which(argv[0]) is None:
        raise FtwError(
            "本机没有 ssh 命令", code=EXIT_ENV_PRECHECK, hint="安装 OpenSSH 客户端"
        )
    trampoline_argv = [sys.executable, "-c", _PTY_TRAMPOLINE, *argv]
    try:
        return subprocess.Popen(
            trampoline_argv,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            start_new_session=True,
            close_fds=True,
        )
    except FileNotFoundError as exc:
        raise FtwError(
            "本机没有 ssh 命令", code=EXIT_ENV_PRECHECK, hint="安装 OpenSSH 客户端"
        ) from exc


def _create_askpass_script() -> Path:
    """生成临时 SSH_ASKPASS 脚本：仅从环境变量读密，脚本内绝不写入密码明文。"""
    py_snippet = (
        "import os, sys; "
        f"sys.stdout.write(os.environ.get('{_ASKPASS_ENV_VAR}', '') + '\\n')"
    )
    if sys.platform == "win32":
        suffix = ".cmd"
        exe = sys.executable.replace("%", "%%")
        body = (
            "@echo off\r\n"
            "chcp 65001 >nul\r\n"
            "setlocal DisableDelayedExpansion\r\n"
            f'"{exe}" -c "{py_snippet}"\r\n'
        )
    else:
        suffix = ".sh"
        exe = shlex.quote(sys.executable)
        body = f'#!/bin/sh\nexec {exe} -c "{py_snippet}"\n'
    fd, raw_path = tempfile.mkstemp(prefix="ftflow-askpass-", suffix=suffix)
    script_path = Path(raw_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(body)
        platform_ops.restrict_private_mode(script_path, 0o700)
        return script_path
    except BaseException:
        script_path.unlink(missing_ok=True)
        raise


def _raise_askpass_failure(
    completed: subprocess.CompletedProcess[str],
    password: str,
    failure: FailureClassifier,
) -> None:
    combined = "\n".join(part for part in (completed.stderr, completed.stdout) if part).strip()
    if _HOST_KEY_PROMPT_RE.search(combined):
        raise FtwError(
            "引导中止：SSH 提示确认主机指纹（需先完成指纹钉死）",
            code=EXIT_REMOTE_VERIFY,
            hint="先确认主机指纹再执行公钥引导",
        )
    if _OTP_PROMPT_RE.search(combined):
        raise FtwError(
            "引导中止：目标主机要求 OTP/2FA 二次验证，不支持一次性密码自动引导",
            code=EXIT_REMOTE_VERIFY,
            hint="改用本地私钥路径或手动将 ~/.ftflow/id_ed25519.pub 加入 authorized_keys",
        )
    lines = combined.splitlines()
    detail = _scrub_secret(lines[-1] if lines else f"exit={completed.returncode}", password)
    code = failure.code(detail)
    raise FtwError(f"注入公钥失败：{detail}", code=code, hint=failure.hint(code))


def _build_askpass_env(script_path: Path, password: str) -> dict[str, str]:
    env = dict(os.environ)
    env[_ASKPASS_ENV_VAR] = password
    env["SSH_ASKPASS"] = str(script_path)
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env["DISPLAY"] = "ftflow:0"
    return env


def _inject_pubkey_via_askpass(
    target: dict[str, Any],
    pubkey: str,
    password: str,
    *,
    known_hosts_path: Path,
    options: InjectOptions | None = None,
) -> None:
    """Windows/无 PTY 公钥引导：经临时 SSH_ASKPASS 脚本 + 环境变量传密，全链路脱敏并清理。"""
    opts = options or InjectOptions()
    failure = opts.failure or _DEFAULT_FAILURE
    _validate_pubkey(pubkey)
    argv = _bootstrap_ssh_argv(
        target, _pubkey_install_script(pubkey), known_hosts_path=known_hosts_path
    )
    script_path = _create_askpass_script()
    try:
        completed = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=opts.timeout,
            env=_build_askpass_env(script_path, password),
            check=False,
        )
        if completed.returncode != 0:
            _raise_askpass_failure(completed, password, failure)
    except FileNotFoundError:
        raise FtwError(
            "本机没有 ssh 命令", code=EXIT_ENV_PRECHECK, hint="安装 OpenSSH 客户端"
        ) from None
    except subprocess.TimeoutExpired:
        raise FtwError(
            "公钥引导超时", code=EXIT_REMOTE_UNREACHABLE, hint="检查网络与 sshd"
        ) from None
    except FtwError as exc:
        hint = _scrub_secret(exc.hint, password) if exc.hint else None
        raise FtwError(_scrub_secret(exc.message, password), code=exc.code, hint=hint) from None
    except (OSError, UnicodeDecodeError) as exc:
        msg = _scrub_secret(str(exc), password)
        label = "公钥引导输出解码失败" if isinstance(exc, UnicodeDecodeError) else "公钥引导失败"
        raise FtwError(f"{label}：{msg}", code=EXIT_REMOTE_UNREACHABLE) from None
    finally:
        script_path.unlink(missing_ok=True)
        del password


def _run_pty_session(
    argv: list[str],
    password: str,
    timeout: int,
    *,
    failure: FailureClassifier = _DEFAULT_FAILURE,
) -> None:
    import pty

    master_fd, slave_fd = pty.openpty()
    proc: subprocess.Popen[bytes] | None = None
    slave_open = True
    try:
        proc = _spawn_pty_ssh(argv, slave_fd)
        os.close(slave_fd)
        slave_open = False
        rc, output = _drain_pty_session(master_fd, proc, password, timeout)
        if rc != 0:
            lines = output.decode("utf-8", errors="replace").strip().splitlines()
            detail = _scrub_secret(lines[-1] if lines else f"exit={rc}", password)
            code = failure.code(detail)
            raise FtwError(f"注入公钥失败：{detail}", code=code, hint=failure.hint(code))
    except FtwError as exc:
        if proc is not None:
            _terminate_process_group(proc)
        hint = _scrub_secret(exc.hint, password) if exc.hint else None
        raise FtwError(_scrub_secret(exc.message, password), code=exc.code, hint=hint) from None
    except OSError as exc:
        if proc is not None:
            _terminate_process_group(proc)
        msg = _scrub_secret(str(exc), password)
        raise FtwError(f"公钥引导失败：{msg}", code=EXIT_REMOTE_UNREACHABLE) from None
    finally:
        if slave_open:
            os.close(slave_fd)
        os.close(master_fd)
        if proc is not None and proc.poll() is None:
            _terminate_process_group(proc)
        # Python str 不可变，无法原地清零内存；仅主动丢弃局部引用。
        del password


def _inject_pubkey_via_pty(
    target: dict[str, Any],
    pubkey: str,
    password: str,
    *,
    known_hosts_path: Path,
    options: InjectOptions | None = None,
) -> None:
    """用 pty.openpty() + Popen 单次状态机注入公钥；Windows 派发至临时 SSH_ASKPASS 路径。"""
    opts = options or InjectOptions()
    if sys.platform == "win32":
        _inject_pubkey_via_askpass(
            target, pubkey, password, known_hosts_path=known_hosts_path, options=opts
        )
        return
    _validate_pubkey(pubkey)
    argv = _bootstrap_ssh_argv(
        target, _pubkey_install_script(pubkey), known_hosts_path=known_hosts_path
    )
    _run_pty_session(argv, password, opts.timeout, failure=opts.failure or _DEFAULT_FAILURE)


def _verify_pubkey_login(
    target: dict[str, Any],
    priv_path: Path,
    password: str,
    *,
    ssh_argv_fn: Callable[..., list[str]],
    run_fn: Callable[..., subprocess.CompletedProcess[str]],
    known_hosts_fn: Callable[[], Path],
) -> None:
    candidate = {**target, "key": str(priv_path)}
    argv = ssh_argv_fn(candidate, "true", known_hosts_fn=known_hosts_fn)
    # 置顶以覆盖 ssh_argv 的默认复用选项，防止既有 ControlMaster socket 掩盖新公钥失败。
    argv[1:1] = [
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ControlMaster=no",
        "-o",
        "ControlPath=none",
    ]
    try:
        completed = run_fn(argv)
    except FtwError as exc:
        raise FtwError(
            _scrub_secret(exc.message, password),
            code=exc.code,
            hint=_scrub_secret(exc.hint, password) if exc.hint else None,
        ) from None
    if completed.returncode != 0:
        lines = (completed.stderr or completed.stdout or "").strip().splitlines()
        detail = _scrub_secret(lines[-1] if lines else f"exit={completed.returncode}", password)
        raise FtwError(
            f"公钥注入后免密验证失败：{detail}",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="确认远端 sshd 允许 PubkeyAuthentication 且家目录权限安全",
        )
