"""SSH/SCP 通道、主机指纹钉死、平台密钥对与懒加载 PTY 公钥引导。

注意：本模块不在顶层导入 pty / fcntl / termios（仅在 _run_pty_session 内延迟导入 pty），
保持 Windows 控制面可正常导入 ftflow.deploy.remote。
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ftflow.core import platform_ops
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.deploy import _remote_ssh_bootstrap as _boot
from ftflow.deploy._remote_ssh_bootstrap import (
    _ASKPASS_ENV_VAR as _ASKPASS_ENV_VAR,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _OTP_PROMPT_RE as _OTP_PROMPT_RE,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _PASSWORD_PROMPT_RE as _PASSWORD_PROMPT_RE,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _PTY_TRAMPOLINE as _PTY_TRAMPOLINE,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    PTY_OUTPUT_CAP_BYTES as PTY_OUTPUT_CAP_BYTES,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    PTY_POLL_INTERVAL_S as PTY_POLL_INTERVAL_S,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    PTY_READ_BYTES as PTY_READ_BYTES,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    PTY_TERM_WAIT_S as PTY_TERM_WAIT_S,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _derive_pubkey_file as _derive_pubkey_file,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _drain_pty_session as _drain_pty_session,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _ensure_platform_keypair as _ensure_platform_keypair,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _generate_keypair_files as _generate_keypair_files,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _scrub_secret as _scrub_secret,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _spawn_pty_ssh as _spawn_pty_ssh,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _terminate_process_group as _terminate_process_group,
)
from ftflow.deploy._remote_ssh_bootstrap import (
    _validate_pubkey as _validate_pubkey,
)

CONNECT_TIMEOUT = 8
DEFAULT_PORT = 22
DEFAULT_USER = "root"
PROBE_TIMEOUT = 20
MIN_PORT = 1
MAX_PORT = 65535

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
_SSH_METACHARS = frozenset(";|&$`<>'\"\\(){}[]")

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


_FAILURE_CLASSIFIER = _boot.FailureClassifier(code=_failure_code, hint=_failure_hint)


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


def _bootstrap_ssh_argv(
    target: dict[str, Any],
    remote_cmd: str,
    *,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> list[str]:
    kh_path = known_hosts_fn() if known_hosts_fn is not None else _known_hosts_path()
    return _boot._bootstrap_ssh_argv(target, remote_cmd, known_hosts_path=kh_path)


def _inject_pubkey_via_askpass(
    target: dict[str, Any],
    pubkey: str,
    password: str,
    *,
    timeout: int = PROBE_TIMEOUT,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> None:
    kh_path = known_hosts_fn() if known_hosts_fn is not None else _known_hosts_path()
    opts = _boot.InjectOptions(timeout=timeout, failure=_FAILURE_CLASSIFIER)
    _boot._inject_pubkey_via_askpass(
        target, pubkey, password, known_hosts_path=kh_path, options=opts
    )


def _inject_pubkey_via_pty(
    target: dict[str, Any],
    pubkey: str,
    password: str,
    *,
    timeout: int = PROBE_TIMEOUT,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> None:
    kh_path = known_hosts_fn() if known_hosts_fn is not None else _known_hosts_path()
    opts = _boot.InjectOptions(timeout=timeout, failure=_FAILURE_CLASSIFIER)
    _boot._inject_pubkey_via_pty(
        target, pubkey, password, known_hosts_path=kh_path, options=opts
    )


def _verify_pubkey_login(
    target: dict[str, Any],
    priv_path: Path,
    password: str,
    *,
    hooks: SshHooks = DEFAULT_SSH_HOOKS,
) -> None:
    _boot._verify_pubkey_login(
        target,
        priv_path,
        password,
        ssh_argv_fn=ssh_argv,
        run_fn=hooks.run,
        known_hosts_fn=hooks.known_hosts_path,
    )
