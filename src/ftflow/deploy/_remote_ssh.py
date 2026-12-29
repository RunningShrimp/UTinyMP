"""SSH/SCP 通道、主机指纹钉死、平台密钥对与懒加载 PTY 公钥引导。

注意：本模块不在顶层导入 pty / fcntl / termios（仅在 _inject_pubkey_via_pty 内延迟导入 pty），
保持 Windows 控制面可正常导入 ftflow.deploy.remote。
"""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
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
from typing import Any, Protocol

from ftflow.core import platform_ops
from ftflow.core.errors import EXIT_CONFIG, FtwError

CONNECT_TIMEOUT = 8
DEFAULT_PORT = 22
DEFAULT_USER = "root"
PROBE_TIMEOUT = 20
MIN_PORT = 1
MAX_PORT = 65535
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

# 远端 agent 目录：ssh 的远端命令走 shell，用 $HOME；scp 走 SFTP，不展开 $HOME，用 ~。
AGENT_DIR = "$HOME/.ftflow/agent"
AGENT_DIR_SFTP = "~/.ftflow/agent"

# ssh 与 scp 共用同一套选项：策略必须一致，不能一个严一个松。
SSH_OPTIONS = (
    "BatchMode=yes",
    f"ConnectTimeout={CONNECT_TIMEOUT}",
)
SSH_CONTROL_PATH = "~/.ftflow/ssh-%C"
SSH_CONTROL_PERSIST = "60"

_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,31}$")
_HOST_START_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.:-]{0,252}$")
_PUBKEY_RE = re.compile(
    r"^(?:ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)"
    r"|sk-ssh-ed25519@openssh\.com|sk-ecdsa-sha2-nistp256@openssh\.com)"
    r" [A-Za-z0-9+/=]+(?: [^\r\n]*)?$"
)
_SSH_METACHARS = frozenset(";|&$`<>'\"\\(){}[]")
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

# PRD §10.4 的退出码。
EXIT_ENV_PRECHECK = 10
EXIT_REMOTE_UNREACHABLE = 13
EXIT_REMOTE_VERIFY = 18

# 主机指纹相关的 ssh 报错：这类不是「连不上」，要单独给 18。
HOST_KEY_MARKERS = (
    "host key verification failed",
    "host key has changed",
    "remote host identification has changed",
)

# 三族指纹错误的消息前缀（PRD §10.4 退出码 18）：错误码区分不了三族，
# api/app.py 按这些常量把消息映射到 Problem type，两边不许各写一份字面量。
HOST_KEY_CONFIRM_PREFIX = "首次连接要确认主机指纹"
HOST_KEY_MISMATCH_PREFIX = "主机指纹变了"
HOST_KEY_VERIFY_FAIL_PREFIX = "主机指纹校验失败"


class RemoteNotFound(FtwError):
    """目标别名没登记：API 按类型映射 404，不再用消息子串猜。"""

    def __init__(self, alias: str) -> None:
        super().__init__(f"远程目标不存在：{alias}", hint="ftflow target list 查看已有目标")


class RunFn(Protocol):
    """SSH/SCP 子进程执行回调签名（供 facade 透传 monkeypatch 后的 _run）。"""

    def __call__(
        self, argv: list[str], timeout: int = PROBE_TIMEOUT
    ) -> subprocess.CompletedProcess[str]: ...


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_remote_fields(host: str, user: str, key: str | None) -> None:
    """parse_ssh_command / add_remote 共用同口径校验，防选项注入与路径穿越。"""
    if not user or _has_control_chars(user) or not _USER_RE.fullmatch(user):
        raise FtwError(
            f"user 非法：{user!r}",
            code=EXIT_CONFIG,
            hint="user 仅允许字母数字/下划线开头，后接字母数字._-，长度 1–32",
        )
    if not host or _has_control_chars(host) or not _HOST_START_RE.fullmatch(host):
        raise FtwError(
            f"host 非法：{host!r}",
            code=EXIT_CONFIG,
            hint="host 须以字母或数字开头（仅接受无方括号 IPv6），不含空白或控制字符",
        )
    if key is not None:
        if (
            not key
            or not key.strip()
            or key.startswith("-")
            or _has_control_chars(key)
            or ".." in Path(key).parts
        ):
            raise FtwError(
                f"key 路径非法：{key!r}",
                code=EXIT_CONFIG,
                hint="key 不能以 - 开头，不能含控制字符或 .. 路径段",
            )


def _parse_ssh_port(port_text: str) -> int:
    if not (port_text.isascii() and port_text.isdigit()):
        raise FtwError(f"SSH 端口非法：{port_text!r}", code=EXIT_CONFIG, hint="端口范围 1–65535")
    port = int(port_text)
    if not MIN_PORT <= port <= MAX_PORT:
        raise FtwError(f"端口非法：{port}", code=EXIT_CONFIG, hint="端口范围 1–65535")
    return port


def _parse_ssh_tokens(tokens: list[str]) -> tuple[str, int, str | None]:
    user_host: str | None = None
    port: int | None = None
    key: str | None = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "-p":
            if port is not None or index + 1 >= len(tokens):
                raise FtwError("SSH 命令 -p 选项缺失或重复", code=EXIT_CONFIG)
            port = _parse_ssh_port(tokens[index + 1])
            index += 2
        elif token == "-i":
            if key is not None or index + 1 >= len(tokens):
                raise FtwError("SSH 命令 -i 选项缺失或重复", code=EXIT_CONFIG)
            key = tokens[index + 1]
            index += 2
        elif token.startswith("-"):
            raise FtwError(
                f"不支持的 SSH 选项：{token}",
                code=EXIT_CONFIG,
                hint="仅允许 -p <port>、-i <key_path> 与 <user>@<host>",
            )
        else:
            if user_host is not None:
                raise FtwError("SSH 命令包含多余参数", code=EXIT_CONFIG)
            user_host = token
            index += 1
    if user_host is None or user_host.count("@") != 1:
        raise FtwError(
            "SSH 命令缺少合法的 <user>@<host>",
            code=EXIT_CONFIG,
            hint="示例：ssh -p 2222 root@connect.example.com",
        )
    return user_host, DEFAULT_PORT if port is None else port, key


def parse_ssh_command(raw: str) -> dict[str, Any]:
    """严格解析标准 SSH 连接命令，拒绝 shell 元字符、控制字符与危险选项。"""
    if not isinstance(raw, str) or _has_control_chars(raw):
        raise FtwError("SSH 命令非法：包含控制字符", code=EXIT_CONFIG)
    if any(ch in _SSH_METACHARS for ch in raw):
        raise FtwError("SSH 命令非法：包含不支持的元字符或引号", code=EXIT_CONFIG)
    tokens = raw.strip().split()
    if tokens and tokens[0] == "ssh":
        tokens = tokens[1:]
    if not tokens:
        raise FtwError("SSH 命令不能为空", code=EXIT_CONFIG)
    user_host, port, key = _parse_ssh_tokens(tokens)
    user, host = user_host.split("@", 1)
    _validate_remote_fields(host, user, key)
    return {
        "host": host,
        "user": user,
        "port": port,
        "key": str(Path(key).expanduser()) if key is not None else None,
    }


def _quote_remote_path(path: str) -> str:
    """对远端路径做 shell 转义，同时保留开头的 $HOME 展开。"""
    if path == "$HOME":
        return '"$HOME"'
    if path.startswith("$HOME/"):
        return f'"$HOME"/{shlex.quote(path[len("$HOME/"):])}'
    return shlex.quote(path)


def _known_hosts_path() -> Path:
    """平台自己的 known_hosts：指纹钉在这里，不动用户的 ~/.ssh/known_hosts。"""
    return Path(os.path.expanduser("~/.ftflow/known_hosts"))


def fingerprint_of(line: str) -> str:
    """OpenSSH 指纹：SHA256 + base64(sha256(公钥本体))，去掉尾部填充。"""
    parts = line.split()
    if len(parts) < 3:
        return ""
    try:
        raw = base64.b64decode(parts[2])
    except (ValueError, binascii.Error):
        return ""
    digest = hashlib.sha256(raw).digest()
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def _host_key_names(host: str, port: int) -> set[str]:
    """known_hosts 里该主机/端口对应的主机名表示。"""
    if port == DEFAULT_PORT:
        return {host, f"[{host}]:{port}"}
    return {f"[{host}]:{port}"}


def _matches_host_key(line: str, host: str, port: int) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return False
    parts = stripped.split()
    if len(parts) < 3:
        return False
    return bool(set(parts[0].split(",")) & _host_key_names(host, port))


def _host_key_line(host: str, port: int, path: Path) -> str:
    """known_hosts 里这台机器的公钥行；没有就空串。"""
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if _matches_host_key(line, host, port):
            return line.strip()
    return ""


def _pin_host_key_line(
    host: str,
    port: int,
    host_key_line: str,
    *,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> None:
    """原子更新平台 known_hosts：先移除该 host/port 的旧行，再写入已确认的新公钥行。"""
    path = known_hosts_fn() if known_hosts_fn is not None else _known_hosts_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    names = _host_key_names(host, port)
    kept: list[str] = []
    if path.is_file():
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not _matches_host_key(raw, host, port):
                kept.append(raw)
                continue
            parts = raw.strip().split(None, 1)
            remaining = [entry for entry in parts[0].split(",") if entry not in names]
            if remaining and len(parts) == 2:
                kept.append(f"{','.join(remaining)} {parts[1]}")
    kept.append(host_key_line.strip())
    payload = "\n".join(kept) + "\n"
    descriptor, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=".known_hosts-", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        platform_ops.restrict_private_mode(Path(tmp_name), 0o600)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    platform_ops.restrict_private_mode(path, 0o600)


def _ssh_options(
    accept_new: bool = False,
    *,
    known_hosts: Path | None = None,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> list[str]:
    """ssh/scp 共用的选项，顺序固定，便于逐条断言。

    主机公钥钉在平台自己的 known_hosts 上：正常连接只认已确认的指纹并开启 ControlMaster
    连接复用；accept_new / 临时 known_hosts 只用于抓一次未知公钥，禁止复用连接并关闭
    HashKnownHosts，避免 Debian/Ubuntu 默认哈希化主机名导致读不到捕获的公钥行。
    """
    argv: list[str] = []
    for option in SSH_OPTIONS:
        argv += ["-o", option]
    strict = "accept-new" if accept_new else "yes"
    if known_hosts is not None:
        kh_path = known_hosts
    elif known_hosts_fn is not None:
        kh_path = known_hosts_fn()
    else:
        kh_path = _known_hosts_path()
    argv += ["-o", f"StrictHostKeyChecking={strict}"]
    argv += ["-o", f"UserKnownHostsFile={kh_path}"]
    if accept_new or known_hosts is not None:
        argv += ["-o", "HashKnownHosts=no", "-o", "ControlMaster=no"]
    elif sys.platform == "win32":
        # Windows OpenSSH 不支持 ControlMaster Unix socket 复用，显式关闭。
        argv += ["-o", "ControlMaster=no", "-o", "ControlPath=none"]
    else:
        argv += [
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={SSH_CONTROL_PATH}",
            "-o", f"ControlPersist={SSH_CONTROL_PERSIST}",
        ]
    return argv


def ssh_argv(
    target: dict[str, Any],
    remote_command: str,
    *,
    accept_new: bool = False,
    known_hosts: Path | None = None,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> list[str]:
    """ssh 的 argv；用户输入只进参数，不进 shell 串。"""
    argv = [
        "ssh",
        *_ssh_options(accept_new, known_hosts=known_hosts, known_hosts_fn=known_hosts_fn),
        "-p",
        str(target["port"]),
    ]
    if target.get("key"):
        argv += ["-i", target["key"]]
    destination = f"{target['user']}@{target['host']}"
    argv += [destination, remote_command]
    return argv


def scp_argv(
    target: dict[str, Any],
    source: Path,
    destination: str,
    *,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> list[str]:
    """scp 的 argv，选项与 ssh 完全一致。

    远端路径必须用 ~ 形式：OpenSSH 9 起 scp 默认走 SFTP，
    远端路径由 SFTP 服务端处理，$HOME 不会被 shell 展开。
    """
    argv = [
        "scp",
        *_ssh_options(known_hosts_fn=known_hosts_fn),
        "-P",
        str(target["port"]),
    ]
    if target.get("key"):
        argv += ["-i", target["key"]]
    argv += ["-r", str(source), f"{target['user']}@{target['host']}:{destination}"]
    return argv


def scp_from_argv(
    target: dict[str, Any],
    remote_source: str,
    local_destination: Path,
    *,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> list[str]:
    """从远端拷回：选项与 ssh 一致，方向相反。"""
    argv = [
        "scp",
        *_ssh_options(known_hosts_fn=known_hosts_fn),
        "-P",
        str(target["port"]),
    ]
    if target.get("key"):
        argv += ["-i", target["key"]]
    argv += ["-r", f"{target['user']}@{target['host']}:{remote_source}", str(local_destination)]
    return argv


def _run(argv: list[str], timeout: int = PROBE_TIMEOUT) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError as exc:
        raise FtwError(
            "本机没有 ssh 命令",
            code=EXIT_ENV_PRECHECK,
            hint="安装 OpenSSH 客户端",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise FtwError(
            f"ssh 超时（>{timeout}s）：{argv[-2]}",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="检查网络与 sshd",
        ) from exc


def _failure_code(detail: str) -> int:
    """区分「连不上」与「指纹不对」：后者按 PRD 给 18。"""
    lowered = detail.lower()
    if any(marker in lowered for marker in HOST_KEY_MARKERS):
        return EXIT_REMOTE_VERIFY
    return EXIT_REMOTE_UNREACHABLE


def _failure_message(host: str, detail: str, code: int) -> str:
    if code == EXIT_REMOTE_VERIFY:
        return f"{HOST_KEY_VERIFY_FAIL_PREFIX}：{host}：{detail}"
    return f"连不上 {host}：{detail}"


def _failure_hint(code: int) -> str:
    if code == EXIT_REMOTE_VERIFY:
        return (
            "先 ftflow target test <alias> --accept-new-host-key 确认主机指纹；"
            "指纹变了要先确认是换机器了"
        )
    return "确认远端 sshd 已开、公钥已进 authorized_keys；本机 macOS 可开「远程登录」"


def _raise_if_ssh_255(prefix: str, completed: subprocess.CompletedProcess[str]) -> None:
    """保留 SSH 退出码 255 的网络/指纹错误语义，避免被压平成 EXIT_ENV_PRECHECK。"""
    if completed.returncode == 255:
        raw = (completed.stderr or "").strip() or (completed.stdout or "").strip()
        lines = raw.splitlines()
        msg = lines[-1] if lines else "ssh failed"
        code = _failure_code(raw)
        raise FtwError(f"{prefix}：{msg}", code=code, hint=_failure_hint(code))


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


@dataclass(frozen=True)
class SshHooks:
    """运行期注入点：让 remote.py facade 的 monkeypatch 无循环依赖地渗透到子模块。"""

    run: RunFn = _run
    known_hosts_path: Callable[[], Path] = _known_hosts_path
    derive_pubkey: Callable[[Path, Path], None] = _derive_pubkey_file


DEFAULT_SSH_HOOKS = SshHooks()


def _remote_call(
    target: dict[str, Any],
    command: str,
    timeout: int = PROBE_TIMEOUT,
    *,
    hooks: SshHooks = DEFAULT_SSH_HOOKS,
) -> subprocess.CompletedProcess[str]:
    argv = ssh_argv(target, command, known_hosts_fn=hooks.known_hosts_path)
    completed = hooks.run(argv, timeout=timeout)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"exit={completed.returncode}"
        if completed.returncode != 255:
            # 连上了但远端命令自己失败：这是部署失败（18），不要说成「连不上」。
            raise FtwError(
                f"远端命令失败（exit {completed.returncode}）：{message}",
                code=EXIT_REMOTE_VERIFY,
                hint=f"看远端日志与解释器：{command.split(' ')[0]}",
            )
        code = _failure_code(message)
        raise FtwError(
            f"远端命令失败（{command.split(' ')[0]}）：{message}",
            code=code,
            hint=_failure_hint(code),
        )
    return completed


def _capture_host_key_entry(
    target: dict[str, Any], *, hooks: SshHooks = DEFAULT_SSH_HOOKS
) -> tuple[str, str]:
    """在临时 UserKnownHostsFile 抓一次主机公钥，返回 (fingerprint, host_key_line)。

    这一步只确认「这台机器的公钥是什么」，绝不把未确认公钥提前写进 ~/.ftflow/known_hosts。
    仅密码登录的主机在 BatchMode=yes 下会于认证阶段退 255，但握手已完成并写入 tmp_known，
    因此必须先读 tmp_known，再决定是否按连接失败抛错。
    """
    with tempfile.TemporaryDirectory(prefix="ftflow-kh-") as tmp_dir:
        tmp_known = Path(tmp_dir) / "known_hosts"
        argv = ssh_argv(
            target,
            "true",
            accept_new=True,
            known_hosts=tmp_known,
            known_hosts_fn=hooks.known_hosts_path,
        )
        completed = hooks.run(argv)
        line = _host_key_line(str(target["host"]), int(target["port"]), tmp_known)
        fingerprint = fingerprint_of(line) if line else ""
        if fingerprint and line:
            return (fingerprint, line)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip().splitlines()
            message = detail[-1] if detail else f"exit={completed.returncode}"
            code = _failure_code(message)
            raise FtwError(
                f"连不上 {target['host']}：{message}", code=code, hint=_failure_hint(code)
            )
        return ("", line)


def capture_host_key(target: dict[str, Any], *, hooks: SshHooks = DEFAULT_SSH_HOOKS) -> str:
    """连一次（只跑 true）在临时文件抓主机公钥并返回指纹，不写入平台 known_hosts。"""
    fingerprint, _line = _capture_host_key_entry(target, hooks=hooks)
    return fingerprint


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
    known_hosts_fn: Callable[[], Path] | None = None,
) -> list[str]:
    kh_path = known_hosts_fn() if known_hosts_fn is not None else _known_hosts_path()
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
        "-o", f"UserKnownHostsFile={kh_path}",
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


def _raise_askpass_failure(completed: subprocess.CompletedProcess[str], password: str) -> None:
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
    code = _failure_code(detail)
    raise FtwError(f"注入公钥失败：{detail}", code=code, hint=_failure_hint(code))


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
    timeout: int = PROBE_TIMEOUT,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> None:
    """Windows/无 PTY 公钥引导：经临时 SSH_ASKPASS 脚本 + 环境变量传密，全链路脱敏并清理。"""
    _validate_pubkey(pubkey)
    argv = _bootstrap_ssh_argv(
        target, _pubkey_install_script(pubkey), known_hosts_fn=known_hosts_fn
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
            timeout=timeout,
            env=_build_askpass_env(script_path, password),
            check=False,
        )
        if completed.returncode != 0:
            _raise_askpass_failure(completed, password)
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


def _run_pty_session(argv: list[str], password: str, timeout: int) -> None:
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
            code = _failure_code(detail)
            raise FtwError(f"注入公钥失败：{detail}", code=code, hint=_failure_hint(code))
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
    timeout: int = PROBE_TIMEOUT,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> None:
    """用 pty.openpty() + Popen 单次状态机注入公钥；Windows 派发至临时 SSH_ASKPASS 路径。"""
    if sys.platform == "win32":
        _inject_pubkey_via_askpass(
            target, pubkey, password, timeout=timeout, known_hosts_fn=known_hosts_fn
        )
        return
    _validate_pubkey(pubkey)
    argv = _bootstrap_ssh_argv(
        target, _pubkey_install_script(pubkey), known_hosts_fn=known_hosts_fn
    )
    _run_pty_session(argv, password, timeout)


def _verify_pubkey_login(
    target: dict[str, Any],
    priv_path: Path,
    password: str,
    *,
    hooks: SshHooks = DEFAULT_SSH_HOOKS,
) -> None:
    candidate = {**target, "key": str(priv_path)}
    argv = ssh_argv(candidate, "true", known_hosts_fn=hooks.known_hosts_path)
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
        completed = hooks.run(argv)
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
