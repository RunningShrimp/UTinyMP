"""远程目标：SSH 通道、连通性探测与 agent 安装检查（M5）。

不做容器模拟：远端就是一台能 ssh 的机器（本机开 Remote Login 也算）。
所有命令走 ssh 的 BatchMode，绝不交互式要密码；失败即报错，不自动重试。

能力边界（模块 09 / PRD §10.4）：连通性探测、preflight、agent 安装与版本握手、
任务派发与产物回收已实现；`target plan` 仍只打印命令不执行。
主机指纹确认流程（`--accept-new-host-key`）属后续。
"""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import hmac
import json
import math
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import ftflow
from ftflow.adapters import container
from ftflow.core import doctor, fs, hardware, paths, runner, runtime_plan
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_FINGERPRINT,
    FtwError,
)
from ftflow.deploy.remote_agent import LOG_TAIL_LIMIT, build_hash

STATE_DIR = "state"
REMOTES_FILE = "remotes.json"
CONNECT_TIMEOUT = 8
DEFAULT_PORT = 22
DEFAULT_USER = "root"
PROBE_TIMEOUT = 20
ENV_PROBE_TIMEOUT = 40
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
AGENT_TOKEN_PATH = "~/.ftflow/agent/agent.token"
IMAGE_TAG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,31}$")
_HOST_START_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.:-]{0,252}$")
_PUBKEY_RE = re.compile(
    r"^(?:ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)"
    r"|sk-ssh-ed25519@openssh\.com|sk-ecdsa-sha2-nistp256@openssh\.com)"
    r" [A-Za-z0-9+/=]+(?: [^\r\n]*)?$"
)
_SSH_METACHARS = frozenset(";|&$`<>'\"\\(){}[]")
_ALLOWED_AGENT_QUERY_KEYS = frozenset(
    {"tail", "offset", "log_offset", "vram_offset", "max_bytes"}
)
_QUERY_INT_RE = re.compile(r"^[0-9]{1,9}$")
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

PROBE_SCRIPT = (
    'printf "%s|%s|%s|%s|%s|%s|%s" '
    '"$(uname -s)" "$(python3 -V 2>&1)" '
    '"$(command -v nvidia-smi || echo none)" '
    '"$(test -d ' + AGENT_DIR + ' && echo yes || echo no)" '
    '"$(command -v podman >/dev/null 2>&1 && echo yes || echo no)" '
    '"$(command -v docker >/dev/null 2>&1 && echo yes || echo no)" '
    '"$(df -Pk "$HOME" 2>/dev/null | awk \'NR==2{print $4}\' || echo none)"'
)

ENV_PROBE_FIELD_COUNT = 22
MIN_MANAGED_VENV_DISK_GB = 10
_UID_GID_RE = re.compile(r"[0-9]+:[0-9]+")
# 纯文本训练阶段省略 torchvision/torchaudio/torchdata，待 M5 VLM 接入时按需补齐（ADR-0033 D4）。
MANAGED_VENV_PACKAGES: tuple[str, ...] = (
    "llamafactory==0.9.5",
    "bitsandbytes==0.51.0",
    "modelscope==1.40.2",
    "liger-kernel==0.8.6",
)

# 独立环境探测脚本：保留 PROBE_SCRIPT 4/7 字段格式不变，供 probe_environment 单次 SSH 采集。
# 自由文本字段统一经 tr '\r\n|' '   ' 清洗，避免破坏管道分隔。
ENV_PROBE_SCRIPT = (
    'py="$(command -v python3 2>/dev/null || true)"; '
    'os_s="$(uname -s 2>/dev/null | tr \'\\r\\n|\' \'   \' | tr -d \' \')"; '
    'arch_s="$(uname -m 2>/dev/null | tr \'\\r\\n|\' \'   \' | tr -d \' \')"; '
    'smi_l=""; gpu_n=0; '
    'if command -v nvidia-smi >/dev/null 2>&1; then '
    'smi_l="$(nvidia-smi -L 2>/dev/null)" || smi_l=""; '
    'if [ -n "$smi_l" ]; then '
    'gpu_n="$(printf \'%s\\n\' "$smi_l" | grep -c \'^GPU \' | tr -d \' \\t\\r\\n\' || true)"; '
    'fi; '
    'fi; '
    'case "$gpu_n" in ""|*[!0-9]*) gpu_n=0;; esac; '
    'if [ "$gpu_n" -gt 0 ]; then acc=cuda; '
    'elif [ "$os_s" = "Darwin" ] && [ "$arch_s" = "arm64" ]; then acc=mps; '
    'else acc=cpu; fi; '
    'drv=""; cuda_v=""; gname=""; ccap=""; '
    'if command -v nvidia-smi >/dev/null 2>&1 && [ "$gpu_n" -gt 0 ]; then '
    'q_out="$(nvidia-smi --query-gpu=driver_version,compute_cap,name '
    '--format=csv,noheader 2>/dev/null)" || q_out=""; '
    'if [ -n "$q_out" ]; then '
    'q_out="$(printf \'%s\\n\' "$q_out" | head -1 | tr \'\\r\\n|\' \'   \')"; '
    'drv="$(printf \'%s\\n\' "$q_out" | cut -sd, -f1)"; '
    'ccap="$(printf \'%s\\n\' "$q_out" | cut -sd, -f2)"; '
    'gname="$(printf \'%s\\n\' "$q_out" | cut -sd, -f3-)"; '
    'fi; '
    'smi_raw="$(nvidia-smi 2>/dev/null)" || smi_raw=""; '
    'if [ -n "$smi_raw" ]; then '
    'cuda_v="$(printf \'%s\\n\' "$smi_raw" '
    '| sed -n \'s/.*CUDA Version: \\([0-9.]*\\).*/\\1/p\' | head -1 | tr \'\\r\\n|\' \'   \')"; '
    'fi; '
    'fi; '
    'ug="$(id -u 2>/dev/null):$(id -g 2>/dev/null)"; '
    'pm_a=no; pm_w=no; '
    'if command -v podman >/dev/null 2>&1; then pm_a=yes; '
    'if command -v timeout >/dev/null 2>&1; then '
    'timeout 5 podman info >/dev/null 2>&1 && pm_w=yes; '
    'else podman info >/dev/null 2>&1 && pm_w=yes; fi; fi; '
    'dk_a=no; dk_w=no; '
    'if command -v docker >/dev/null 2>&1; then dk_a=yes; '
    'if command -v timeout >/dev/null 2>&1; then '
    'timeout 5 docker info >/dev/null 2>&1 && dk_w=yes; '
    'else docker info >/dev/null 2>&1 && dk_w=yes; fi; fi; '
    'inc=no; '
    'if [ -e /.dockerenv ] || [ -e /run/.containerenv ]; then inc=yes; fi; '
    'py_v=""; t_v=""; t_c=""; '
    'if [ -n "$py" ]; then '
    'py_v="$("$py" -V 2>&1 | head -1 | tr \'\\r\\n|\' \'   \')"; '
    't_info="$("$py" -c "import torch; '
    's=lambda x: str(x or \'\').replace(\'\\r\',\' \')'
    '.replace(\'\\n\',\' \').replace(\'|\',\' \'); '
    'print(s(getattr(torch,\'__version__\',\'\'))+\'\\t\'+'
    's(getattr(getattr(torch,\'version\',None),\'cuda\',\'\')))" '
    '2>/dev/null | head -1)"; '
    't_v="$(printf \'%s\\n\' "$t_info" | cut -sf1 | tr \'\\r\\n|\' \'   \')"; '
    't_c="$(printf \'%s\\n\' "$t_info" | cut -sf2 | tr \'\\r\\n|\' \'   \')"; '
    'fi; '
    'cli=no; command -v llamafactory-cli >/dev/null 2>&1 && cli=yes; '
    'vp="$HOME/.ftflow/venv/bin/python"; ve=no; vo=""; '
    'if [ -f "$vp" ] && [ -x "$vp" ] && '
    '{ [ -f "$HOME/.ftflow/venv/.ftflow-venv-ready" ] || '
    '[ -x "$HOME/.ftflow/venv/bin/llamafactory-cli" ]; }; '
    'then ve=yes; vo="$vp"; fi; '
    'dk_kb="$(df -Pk "$HOME" 2>/dev/null | awk \'NR==2{print $4}\' '
    '| tr \'\\r\\n|\' \'   \' | tr -d \' \')"; '
    'printf "%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s" '
    '"$os_s" "$arch_s" "$acc" "$drv" "$cuda_v" "$gname" "$gpu_n" "$ccap" "$ug" '
    '"$pm_a" "$pm_w" "$dk_a" "$dk_w" "$inc" '
    '"$(printf \'%s\' "$py" | tr \'\\r\\n|\' \'   \')" "$py_v" "$t_v" "$t_c" '
    '"$cli" "$ve" "$(printf \'%s\' "$vo" | tr \'\\r\\n|\' \'   \')" "$dk_kb"'
)


class RemoteNotFound(FtwError):
    """目标别名没登记：API 按类型映射 404，不再用消息子串猜。"""

    def __init__(self, alias: str) -> None:
        super().__init__(f"远程目标不存在：{alias}", hint="ftflow target list 查看已有目标")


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


def _pin_host_key_line(host: str, port: int, host_key_line: str) -> None:
    """原子更新平台 known_hosts：先移除该 host/port 的旧行，再写入已确认的新公钥行。"""
    path = _known_hosts_path()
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
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    os.chmod(path, 0o600)


def _capture_host_key_entry(target: dict[str, Any]) -> tuple[str, str]:
    """在临时 UserKnownHostsFile 抓一次主机公钥，返回 (fingerprint, host_key_line)。

    这一步只确认「这台机器的公钥是什么」，绝不把未确认公钥提前写进 ~/.ftflow/known_hosts。
    仅密码登录的主机在 BatchMode=yes 下会于认证阶段退 255，但握手已完成并写入 tmp_known，
    因此必须先读 tmp_known，再决定是否按连接失败抛错。
    """
    with tempfile.TemporaryDirectory(prefix="ftflow-kh-") as tmp_dir:
        tmp_known = Path(tmp_dir) / "known_hosts"
        completed = _run(ssh_argv(target, "true", accept_new=True, known_hosts=tmp_known))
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


def capture_host_key(target: dict[str, Any]) -> str:
    """连一次（只跑 true）在临时文件抓主机公钥并返回指纹，不写入平台 known_hosts。"""
    fingerprint, _line = _capture_host_key_entry(target)
    return fingerprint


def _save_fingerprint(root: Path, alias: str, fingerprint: str) -> None:
    """把确认过的指纹写进目标登记（PRD：指纹写进目标记录）。"""
    data = _read(root)
    record = dict(data[alias])
    record["fingerprint"] = fingerprint
    record["fingerprint_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    data[alias] = record
    _write(root, data)


def ensure_host_key(root: Path, alias: str, accept_new: bool = False) -> str:
    """首次连接要确认主机指纹；确认后钉住，之后指纹变了就拒（退出码 18）。

    未确认前绝不写入 ~/.ftflow/known_hosts；accept_new=True 时写入（换机时覆盖旧行）
    并更新 remotes.json。
    """
    record = get_remote(root, alias)
    host = str(record["host"])
    port = int(record["port"])
    recorded = str(record.get("fingerprint") or "")
    line = _host_key_line(host, port, _known_hosts_path())
    if recorded and line and not accept_new:
        actual = fingerprint_of(line)
        if not actual:
            # 公钥行读不懂就说读不懂，别报「指纹变了」把人引到错误的排查方向。
            raise FtwError(
                f"known_hosts 里 {alias} 的公钥行看不懂",
                code=EXIT_REMOTE_VERIFY,
                hint="删掉 ~/.ftflow/known_hosts 里这台机器的行，重新确认指纹",
            )
        if actual != recorded:
            raise FtwError(
                f"{HOST_KEY_MISMATCH_PREFIX}：{alias} 记录 {recorded}，现在是 {actual}",
                code=EXIT_REMOTE_VERIFY,
                hint="确认是同一台机器后重试；确认是换机器了，用 --accept-new-host-key 重录",
            )
        return recorded
    actual, captured_line = _capture_host_key_entry(record)
    if not actual or not captured_line:
        raise FtwError(
            f"拿不到 {alias} 的主机公钥",
            code=EXIT_REMOTE_VERIFY,
            hint="确认远端 sshd 在跑，或清掉旧的 known_hosts 记录再试",
        )
    if recorded:
        if actual != recorded:
            if not accept_new:
                raise FtwError(
                    f"{HOST_KEY_MISMATCH_PREFIX}：{alias} 记录 {recorded}，现在是 {actual}",
                    code=EXIT_REMOTE_VERIFY,
                    hint="确认是换机器了，用 --accept-new-host-key 重录指纹",
                )
            _pin_host_key_line(host, port, captured_line)
            _save_fingerprint(root, alias, actual)
            return actual
        # 登记里的指纹就是平台自己的信任锚：known_hosts 被清过时补写已确认的公钥行。
        if line != captured_line:
            _pin_host_key_line(host, port, captured_line)
        return recorded
    if not accept_new:
        raise FtwError(
            f"{HOST_KEY_CONFIRM_PREFIX}：{alias} = {actual}",
            code=EXIT_REMOTE_VERIFY,
            hint="核对无误后加 --accept-new-host-key 重试；确认后指纹钉住，之后变了就拒",
        )
    _pin_host_key_line(host, port, captured_line)
    _save_fingerprint(root, alias, actual)
    return actual


def _path(root: Path) -> Path:
    return root / STATE_DIR / REMOTES_FILE


def _read(root: Path) -> dict[str, dict[str, Any]]:
    path = _path(root)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        # 损坏的登记文件裸抛 JSONDecodeError 会在 API 层变成无定位的 500；
        # 这里折算成 FtwError，告诉人文件在哪、怎么修。
        raise FtwError(
            f"目标登记文件损坏：{STATE_DIR}/{REMOTES_FILE} 不是合法 JSON",
            code=EXIT_CONFIG,
            hint=(f"备份后修复或删除 {STATE_DIR}/{REMOTES_FILE}（内容形如 "
                  "{alias: {host, user, port, key}}），再重新登记目标"),
        ) from exc
    if not isinstance(data, dict):
        raise FtwError(
            f"目标登记文件损坏：{STATE_DIR}/{REMOTES_FILE} 顶层必须是对象",
            code=EXIT_CONFIG,
            hint=f"备份后修复或删除 {STATE_DIR}/{REMOTES_FILE}，再重新登记目标",
        )
    return data


def _write(root: Path, data: dict[str, dict[str, Any]]) -> None:
    """写远程目标登记文件：原子替换且权限收紧到 0600（AGENTS §2.1 #1）。"""
    fs.atomic_write_json(_path(root), data, mode=0o600)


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


def add_remote(
    root: Path,
    alias: str,
    host: str,
    user: str = DEFAULT_USER,
    port: int = DEFAULT_PORT,
    key: str | None = None,
) -> dict[str, Any]:
    if not host:
        raise FtwError("host 不能为空", hint="ftflow target add <alias> --host <host>")
    if not _is_plain_int(port) or not MIN_PORT <= port <= MAX_PORT:
        raise FtwError(f"端口非法：{port}", code=EXIT_CONFIG, hint="端口范围 1–65535")
    _validate_remote_fields(host, user, key or None)
    data = _read(root)
    if alias in data:
        raise FtwError(f"远程目标已存在：{alias}", hint="先 ftflow target remove，或换个别名")
    record = {"host": host, "user": user, "port": port,
              "key": str(Path(key).expanduser()) if key else None,
              "added_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    data[alias] = record
    _write(root, data)
    return record


def list_remotes(root: Path) -> dict[str, dict[str, Any]]:
    return _read(root)


def get_remote(root: Path, alias: str) -> dict[str, Any]:
    data = _read(root)
    if alias not in data:
        raise RemoteNotFound(alias)
    return data[alias]


def remove_remote(root: Path, alias: str) -> None:
    data = _read(root)
    if alias not in data:
        raise RemoteNotFound(alias)
    del data[alias]
    _write(root, data)


def _ssh_options(
    accept_new: bool = False, *, known_hosts: Path | None = None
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
    kh_path = known_hosts if known_hosts is not None else _known_hosts_path()
    argv += ["-o", f"StrictHostKeyChecking={strict}"]
    argv += ["-o", f"UserKnownHostsFile={kh_path}"]
    if accept_new or known_hosts is not None:
        argv += ["-o", "HashKnownHosts=no", "-o", "ControlMaster=no"]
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
) -> list[str]:
    """ssh 的 argv；用户输入只进参数，不进 shell 串。"""
    argv = [
        "ssh",
        *_ssh_options(accept_new, known_hosts=known_hosts),
        "-p",
        str(target["port"]),
    ]
    if target.get("key"):
        argv += ["-i", target["key"]]
    destination = f"{target['user']}@{target['host']}"
    argv += [destination, remote_command]
    return argv


def scp_argv(target: dict[str, Any], source: Path, destination: str) -> list[str]:
    """scp 的 argv，选项与 ssh 完全一致。

    远端路径必须用 ~ 形式：OpenSSH 9 起 scp 默认走 SFTP，
    远端路径由 SFTP 服务端处理，$HOME 不会被 shell 展开。
    """
    argv = ["scp", *_ssh_options(), "-P", str(target["port"])]
    if target.get("key"):
        argv += ["-i", target["key"]]
    argv += ["-r", str(source), f"{target['user']}@{target['host']}:{destination}"]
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


def run_ssh(
    root: Path, alias: str, script: str, *, timeout: int = PROBE_TIMEOUT
) -> subprocess.CompletedProcess[str]:
    """公共 SSH 执行入口：供跨模块（orchestrate / hardware）复用统一 ssh 通道。"""
    target = get_remote(root, alias)
    return _run(ssh_argv(target, script), timeout=timeout)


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


def _ensure_platform_keypair() -> tuple[Path, Path]:
    """确保 ~/.ftflow/id_ed25519(.pub) 存在且权限合规，拒绝符号链接。"""
    ftflow_dir = Path(os.path.expanduser("~/.ftflow"))
    if ftflow_dir.is_symlink():
        raise FtwError("~/.ftflow 不能是符号链接", code=EXIT_CONFIG)
    ftflow_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if ftflow_dir.is_symlink() or not ftflow_dir.is_dir():
        raise FtwError("~/.ftflow 必须是普通目录", code=EXIT_CONFIG)
    os.chmod(ftflow_dir, 0o700)
    priv_path = ftflow_dir / "id_ed25519"
    pub_path = ftflow_dir / "id_ed25519.pub"
    if priv_path.is_symlink() or pub_path.is_symlink():
        raise FtwError("平台密钥文件不能是符号链接", code=EXIT_CONFIG)
    if priv_path.exists() and not pub_path.exists():
        os.chmod(priv_path, 0o600)
        _derive_pubkey_file(priv_path, pub_path)
    elif not priv_path.exists():
        _generate_keypair_files(priv_path, pub_path)
    if priv_path.is_symlink() or pub_path.is_symlink():
        raise FtwError("平台密钥文件不能是符号链接", code=EXIT_CONFIG)
    os.chmod(priv_path, 0o600)
    os.chmod(pub_path, 0o644)
    return priv_path, pub_path


def _bootstrap_ssh_argv(target: dict[str, Any], remote_cmd: str) -> list[str]:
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
        "-o", f"UserKnownHostsFile={_known_hosts_path()}",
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
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=PTY_TERM_WAIT_S)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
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


def _inject_pubkey_via_pty(
    target: dict[str, Any], pubkey: str, password: str, *, timeout: int = PROBE_TIMEOUT
) -> None:
    """用 pty.openpty() + Popen 单次状态机注入公钥；绝不使用 pty.fork()（防多线程死锁）。

    注：非 PTY 环境或后续 Windows（M4）端口可走临时 SSH_ASKPASS 助手脚本回退路径。
    """
    import pty

    _validate_pubkey(pubkey)
    argv = _bootstrap_ssh_argv(target, _pubkey_install_script(pubkey))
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


def _verify_pubkey_login(target: dict[str, Any], priv_path: Path, password: str) -> None:
    candidate = {**target, "key": str(priv_path)}
    argv = ssh_argv(candidate, "true")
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
        completed = _run(argv)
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


def bootstrap_public_key(
    root: Path, alias: str, password: str, *, accept_new_host_key: bool = False
) -> dict[str, Any]:
    """一次性密码引导：先钉指纹、生成平台密钥、PTY 注入、验证免密通过后再落盘 key。"""
    try:
        if not password or "\r" in password or "\n" in password or "\x00" in password:
            raise FtwError("密码不能为空且不能包含换行或空字符", code=EXIT_CONFIG)
        fingerprint = ensure_host_key(root, alias, accept_new=accept_new_host_key)
        priv_path, pub_path = _ensure_platform_keypair()
        raw_pub = pub_path.read_text(encoding="utf-8")
        pubkey = raw_pub[:-1] if raw_pub.endswith("\n") else raw_pub
        _validate_pubkey(pubkey)
        target = get_remote(root, alias)
        _inject_pubkey_via_pty(target, pubkey, password)
        _verify_pubkey_login(target, priv_path, password)
        data = _read(root)
        record = dict(data[alias])
        record["key"] = str(priv_path)
        data[alias] = record
        _write(root, data)
        return {"alias": alias, "bootstrapped": True, "fingerprint": fingerprint}
    finally:
        # Python str 不可变，无法原地覆写内存；退出作用域前主动解除引用。
        del password


def _parse_probe_output(output: str) -> dict[str, Any]:
    parts = output.strip().split("|")
    if len(parts) == 4:
        system, python, gpu, agent = parts
        containers = {"podman": False, "docker": False}
        disk_free_gb: int | None = None
    elif len(parts) == 7:
        system, python, gpu, agent, podman, docker_bin, disk_raw = parts
        containers = {"podman": podman == "yes", "docker": docker_bin == "yes"}
        disk_free_gb = (
            int(disk_raw) // (1024**2) if disk_raw.isascii() and disk_raw.isdigit() else None
        )
    else:
        raise FtwError(
            f"探测输出异常：{output.strip()[:80]}",
            hint="远端 shell 不是 POSIX",
        )
    return {
        "system": system,
        "python": python,
        "gpu": gpu if gpu != "none" else None,
        "agent_dir_exists": agent == "yes",
        "containers": containers,
        "disk_free_gb": disk_free_gb,
    }


def _probe_hardware(root: Path, alias: str) -> dict[str, Any] | None:
    try:
        profile = hardware.collect_remote(alias, root)
    except FtwError:
        return None
    # core/hardware.py:281-290 内部捕获 FtwError 返回 stale=True / arch="unknown" 兜底画像。
    if profile.stale or profile.arch == "unknown":
        return None
    hardware.save_cache(profile)
    return profile.model_dump()


def probe(root: Path, alias: str, *, with_hardware: bool = False) -> dict[str, Any]:
    """一次 ssh 往返拿到内核、Python、GPU 工具、容器引擎、磁盘与 agent 目录是否存在。

    只报「目录存在」，不报「agent 已装」：本模块没有版本握手，
    目录存在可能是手工留下的，装没装、版本对不对都还不能确认。
    """
    target = get_remote(root, alias)
    completed = _run(ssh_argv(target, PROBE_SCRIPT))
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "").strip().splitlines()
        detail = message[-1] if message else f"exit={completed.returncode}"
        code = _failure_code(detail)
        raise FtwError(
            _failure_message(str(target["host"]), detail, code),
            code=code,
            hint=_failure_hint(code),
        )
    parsed = _parse_probe_output(completed.stdout)
    hw_summary = _probe_hardware(root, alias) if with_hardware else None
    return {
        "alias": alias,
        "host": target["host"],
        **parsed,
        "hardware": hw_summary,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _clean_probe_text(raw: str) -> str | None:
    cleaned = raw.replace("\r", " ").replace("\n", " ").replace("|", " ").strip()
    return cleaned or None


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _parse_optional_disk_gb(raw: str) -> int | None:
    text = raw.strip()
    if text.isascii() and text.isdigit():
        return int(text) // (1024**2)
    return None


def _parse_accelerator(raw: str) -> Literal["cuda", "mps", "cpu"]:
    cleaned = raw.strip().lower()
    if cleaned == "cuda":
        return "cuda"
    if cleaned == "mps":
        return "mps"
    return "cpu"


def _parse_env_probe(output: str) -> runtime_plan.TargetEnvironment:
    """严格解析 ENV_PROBE_SCRIPT 输出（22 字段），异常字段数直接抛 EXIT_REMOTE_VERIFY。"""
    parts = output.strip("\r\n").split("|")
    if len(parts) != ENV_PROBE_FIELD_COUNT:
        raise FtwError(
            f"环境探测输出异常（期望 {ENV_PROBE_FIELD_COUNT} 字段，实得 {len(parts)}）："
            f"{output.strip()[:80]}",
            code=EXIT_REMOTE_VERIFY,
            hint="远端 shell 不是 POSIX 或输出含未清洗分隔符",
        )
    (
        os_raw, arch_raw, acc_raw, drv_raw, cuda_raw, gpu_name_raw, gpu_cnt_raw,
        ccap_raw, uid_raw, pm_a, pm_w, dk_a, dk_w, in_c, py_exec_raw, py_ver_raw,
        torch_raw, torch_cuda_raw, cli_raw, venv_raw, venv_py_raw, disk_raw,
    ) = parts
    uid_clean = uid_raw.strip()
    uid_gid = uid_clean if _UID_GID_RE.fullmatch(uid_clean) else None
    cnt_text = gpu_cnt_raw.strip()
    gpu_cnt = int(cnt_text) if cnt_text.isascii() and cnt_text.isdigit() else 0
    return runtime_plan.TargetEnvironment(
        os_name=_clean_probe_text(os_raw) or "",
        arch=_clean_probe_text(arch_raw) or "unknown",
        accelerator=_parse_accelerator(acc_raw),
        driver_version=_clean_probe_text(drv_raw),
        cuda_max_version=_clean_probe_text(cuda_raw),
        gpu_name=_clean_probe_text(gpu_name_raw),
        gpu_count=gpu_cnt,
        compute_capability=_parse_optional_float(ccap_raw),
        uid_gid=uid_gid,
        podman_available=pm_a.strip().lower() == "yes",
        podman_working=pm_w.strip().lower() == "yes",
        docker_available=dk_a.strip().lower() == "yes",
        docker_working=dk_w.strip().lower() == "yes",
        in_container_instance=in_c.strip().lower() == "yes",
        python_executable=_clean_probe_text(py_exec_raw),
        python_version=_clean_probe_text(py_ver_raw),
        torch_version=_clean_probe_text(torch_raw),
        torch_cuda_version=_clean_probe_text(torch_cuda_raw),
        engine_cli_present=cli_raw.strip().lower() == "yes",
        managed_venv_exists=venv_raw.strip().lower() == "yes",
        managed_venv_python=_clean_probe_text(venv_py_raw),
        disk_free_gb=_parse_optional_disk_gb(disk_raw),
        source="remote",
    )


def probe_environment(root: Path, alias: str) -> runtime_plan.TargetEnvironment:
    """单次 SSH 往返采集远端目标完整运行环境快照，供动态运行规划使用。"""
    target = get_remote(root, alias)
    completed = _run(ssh_argv(target, ENV_PROBE_SCRIPT), timeout=ENV_PROBE_TIMEOUT)
    if completed.returncode != 0:
        raw = (completed.stderr or "").strip() or (completed.stdout or "").strip()
        lines = raw.splitlines()
        detail = lines[-1] if lines else f"exit={completed.returncode}"
        code = _failure_code(raw)
        raise FtwError(
            _failure_message(str(target["host"]), detail, code),
            code=code,
            hint=_failure_hint(code),
        )
    return _parse_env_probe(completed.stdout)


def local_build() -> str:
    """本地远端 agent 代码指纹：远端 agent 自报同一个值，用来发现代码漂移。

    跟 _package_dir 同一处取值：仅覆盖 deploy/remote_agent.py 与 core/vram.py。
    """
    return build_hash(_package_dir(Path.cwd()) / "deploy")


def _package_dir(source_dir: Path) -> Path:
    """要拷到远端的平台包目录。

    调用方常把当前工作目录（workspace）传进来，那里没有 src/ftflow；
    这时回退到本包自身的位置（…/src/ftflow），保证生成的 scp 路径真实存在。
    """
    candidate = source_dir / "src" / "ftflow"
    if candidate.is_dir():
        return candidate
    return Path(ftflow.__file__).resolve().parents[0]


def install_plan(target: dict[str, Any], source_dir: Path) -> list[str]:
    """agent 安装：建目录 + 只读拷贝平台包；不装依赖、不改远端环境。

    只返回命令，不执行（本模块没有远端写操作）。
    source_dir 应当是含 src/ftflow 的平台源码根；不是的话回退到本包自身位置。
    """
    package = _package_dir(source_dir)
    agent_src = _quote_remote_path(f"{AGENT_DIR}/src")
    agent_bin = _quote_remote_path(f"{AGENT_DIR}/bin")
    mkdir = shlex.join(ssh_argv(target, f"mkdir -p {agent_src} {agent_bin}"))
    scp = shlex.join(scp_argv(target, package, f"{AGENT_DIR_SFTP}/src/"))
    return [mkdir, scp]


# ---------------------------------------------------------------------------
# M5：preflight、安装、版本握手、常驻 agent 启停
# ---------------------------------------------------------------------------

AGENT_ROOT = "$HOME/.ftflow/agent"
AGENT_LAUNCHER = "$HOME/.ftflow/agent/bin/ftflow-agent"
MIN_DISK_KB = 2 * 1024 * 1024  # 2 GiB：底座 + 一次 0.5B 权重够用
INSTALL_TIMEOUT = 180
START_TIMEOUT = 20

PREFLIGHT_SCRIPT = (
    'printf "%s|%s|%s|%s|%s" '
    '"$(uname -s)" "$(uname -m)" '
    '"$(df -Pk "$HOME" | awk \'NR==2{print $4}\')" '
    '"$(command -v podman || command -v docker || echo none)" '
    '"$(command -v nvidia-smi || echo none)"'
)

# 远端 python3 常是系统自带的 3.9（macOS）或 3.8（老 Linux），直接用它会在 import 阶段炸。
# 逐个候选试，第一个 >=3.11 的胜出；都不满足就明确报错，不猜。
PYTHON_DETECT_SCRIPT = (
    'for p in python3.13 python3.12 python3.11 python3 '
    '/opt/homebrew/bin/python3 /usr/local/bin/python3; do '
    'if command -v "$p" >/dev/null 2>&1; then '
    'v=$("$p" -c \'import sys;print("%d.%d"%sys.version_info[:2])\' 2>/dev/null) || continue; '
    'case "$v" in 3.1[1-9]|3.[2-9][0-9]) echo "$p|$v"; exit 0;; esac; '
    'fi; done; echo "none"; exit 0'
)


def launcher_script(python_path: str) -> str:
    """远端启动器：把 PYTHONPATH 钉在安装目录，避免落到系统 python 的包上。"""
    return (
        "#!/bin/sh\n"
        'PYTHONPATH="$HOME/.ftflow/agent/src"\n'
        "export PYTHONPATH\n"
        f"exec {shlex.quote(python_path)} -m ftflow.deploy.remote_agent "
        '--state "$HOME/.ftflow/agent" "$@"\n'
    )


UNIT_NAME = "ftflow-agent.service"
UNIT_PATH = "$HOME/.config/systemd/user/ftflow-agent.service"
SYSTEMD_PROBE = "systemctl --user show-environment >/dev/null 2>&1 && echo yes || echo no"
LINGER_PROBE = 'loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo no'


def systemd_unit(python_path: str, port: int) -> str:
    """用户级单元：只随登录会话自启，不碰系统级服务，也不用 sudo。

    python_path 来自登记/请求，进 ExecStart 前加引号：路径带空格或特殊字符
    也不会被 systemd 的 shell 解析拆散（纵深防御，API 层已有 pattern）。
    """
    return (
        "[Unit]\nDescription=ftflow agent\nAfter=network.target\n\n"
        "[Service]\nType=simple\nKillMode=process\n"
        "Environment=PYTHONPATH=%h/.ftflow/agent/src\n"
        f"ExecStart={shlex.quote(python_path)} -m ftflow.deploy.remote_agent "
        f"--state %h/.ftflow/agent --serve --port {port}\n"
        "Restart=on-failure\nRestartSec=3\n\n"
        "[Install]\nWantedBy=default.target\n"
    )


def _unit_mode(target: dict[str, Any], requested: str,
               current: dict[str, Any] | None = None) -> str:
    """auto：systemd 可用且开了 linger 才用 unit，否则退回 nohup。

    已经在 systemd 管的 agent 继续用 systemd：auto 不该把在跑的守护降级成 nohup。
    """
    if requested in {"systemd", "nohup"}:
        return requested
    if current and current.get("unit") == "systemd":
        return "systemd"
    if _remote_call(target, SYSTEMD_PROBE).stdout.strip() != "yes":
        return "nohup"
    linger = _remote_call(target, LINGER_PROBE).stdout.strip().lower()
    return "systemd" if linger == "yes" else "nohup"


def _free_port(target: dict[str, Any], python_path: str) -> int:
    code = ('import socket;s=socket.socket();s.bind(("127.0.0.1",0));'
            'print(s.getsockname()[1])')
    out = _remote_call(target, f"{shlex.quote(python_path)} -c {shlex.quote(code)}").stdout.strip()
    if not out.isdigit():
        raise FtwError(f"拿不到空闲端口：{out[:60]}", code=EXIT_ENV_PRECHECK)
    return int(out)


def _install_unit(target: dict[str, Any], python_path: str, port: int) -> None:
    unit = systemd_unit(python_path, port)
    unit_dir = _quote_remote_path("$HOME/.config/systemd/user")
    unit_path = _quote_remote_path(UNIT_PATH)
    _remote_call(
        target,
        f"mkdir -p {unit_dir} && "
        f"printf '%s' {shlex.quote(unit)} > {unit_path}",
        timeout=START_TIMEOUT,
    )
    _remote_call(target, "systemctl --user daemon-reload", timeout=START_TIMEOUT)
    _remote_call(target, f"systemctl --user enable --now {UNIT_NAME}", timeout=START_TIMEOUT)


def _remote_call(target: dict[str, Any], command: str,
                 timeout: int = PROBE_TIMEOUT) -> subprocess.CompletedProcess[str]:
    completed = _run(ssh_argv(target, command), timeout=timeout)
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


def _parse_preflight(output: str) -> dict[str, Any]:
    parts = output.strip().split("|")
    if len(parts) != 5:
        raise FtwError(f"preflight 输出异常：{output.strip()[:80]}", code=EXIT_ENV_PRECHECK,
                       hint="远端 shell 不是 POSIX")
    system, arch, disk, runtime, gpu = parts
    try:
        disk_kb = int(disk)
    except ValueError as exc:
        raise FtwError(f"preflight 磁盘输出异常：{disk!r}", code=EXIT_ENV_PRECHECK) from exc
    return {
        "system": system,
        "arch": arch,
        "disk_kb": disk_kb,
        "runtime": None if runtime == "none" else runtime,
        "gpu": None if gpu == "none" else gpu,
    }


def _resolve_python(target: dict[str, Any], requested: str | None) -> str:
    if requested:
        probe = f"{shlex.quote(requested)} -c 'import sys;print(sys.version)'"
        completed = _run(ssh_argv(target, probe))
        if completed.returncode != 0:
            raise FtwError(f"远端 python 不可用：{requested}", code=EXIT_ENV_PRECHECK,
                           hint="确认路径存在，或去掉 --python 让平台自动探测")
        return requested
    completed = _remote_call(target, PYTHON_DETECT_SCRIPT)
    line = completed.stdout.strip()
    if line == "none" or "|" not in line:
        raise FtwError(
            "远端没有 Python 3.11+",
            code=EXIT_ENV_PRECHECK,
            hint="远端装 python3.12，或用 ftflow target deploy <alias> "
                 "--python /path/to/python3.12",
        )
    return line.split("|", 1)[0]


_LEGACY_DEPLOY_KEYS = frozenset(
    {"python", "port", "force", "unit", "confirm_with_running_jobs"}
)


@dataclass(frozen=True)
class DeployOptions:
    """deploy() 配置选项（避免参数超过 5 个，AGENTS.md §4 #2）。"""

    python: str | None = None
    port: int = 0
    force: bool = False
    unit: str = "auto"
    confirm_with_running_jobs: bool = False


class RunningJobsError(FtwError):
    """远端仍有运行中任务时拦截未经确认的 agent 升级/重启（EXIT_APPROVAL）。"""

    def __init__(self, alias: str, running_jobs: int) -> None:
        self.running_jobs = int(running_jobs)
        super().__init__(
            f"远端 {alias} 仍有 {self.running_jobs} 个运行中任务，升级会重启 agent",
            code=EXIT_APPROVAL,
            hint="确认允许重启后传 confirm_with_running_jobs=True（持锁训练子进程不受影响）",
        )


_VALID_DEPLOY_UNITS = frozenset({"auto", "systemd", "nohup"})


def _validate_deploy_options(opts: DeployOptions) -> DeployOptions:
    if not _is_plain_int(opts.port) or not (0 <= opts.port <= MAX_PORT):
        raise FtwError(
            f"agent 端口非法：{opts.port!r}",
            code=EXIT_CONFIG,
            hint="端口须为 0（自动）或 1–65535 整数",
        )
    if not isinstance(opts.unit, str) or opts.unit not in _VALID_DEPLOY_UNITS:
        raise FtwError(
            f"unit 模式非法：{opts.unit!r}",
            code=EXIT_CONFIG,
            hint="仅允许 auto / systemd / nohup",
        )
    return opts


def _resolve_deploy_options(
    options: DeployOptions | None, legacy_kwargs: dict[str, Any]
) -> DeployOptions:
    unknown = sorted(set(legacy_kwargs) - _LEGACY_DEPLOY_KEYS)
    if unknown:
        raise FtwError(
            f"未知 deploy 参数：{', '.join(unknown)}",
            code=EXIT_CONFIG,
            hint="仅允许 python/port/force/unit/confirm_with_running_jobs",
        )
    if options is not None and legacy_kwargs:
        raise FtwError("不能同时传 DeployOptions 与旧关键字参数", code=EXIT_CONFIG)
    if options is not None:
        return _validate_deploy_options(options)
    raw_port = legacy_kwargs.get("port", 0)
    if not _is_plain_int(raw_port):
        raise FtwError(
            f"agent 端口非法：{raw_port!r}",
            code=EXIT_CONFIG,
            hint="端口须为 0（自动）或 1–65535 整数",
        )
    return _validate_deploy_options(
        DeployOptions(
            python=legacy_kwargs.get("python"),
            port=raw_port,
            force=bool(legacy_kwargs.get("force", False)),
            unit=legacy_kwargs.get("unit", "auto"),
            confirm_with_running_jobs=bool(legacy_kwargs.get("confirm_with_running_jobs", False)),
        )
    )


def _check_preflight_disk(target: dict[str, Any]) -> dict[str, Any]:
    preflight = _parse_preflight(_remote_call(target, PREFLIGHT_SCRIPT).stdout)
    if preflight["disk_kb"] < MIN_DISK_KB:
        raise FtwError(
            f"远端磁盘不足：{preflight['disk_kb'] // 1024} MiB 可用，"
            f"至少需要 {MIN_DISK_KB // 1024} MiB",
            code=EXIT_ENV_PRECHECK,
            hint="清理 $HOME 或换一台机器",
        )
    return preflight


def _cleanup_staging(target: dict[str, Any]) -> None:
    _run(ssh_argv(target, f'rm -rf "{AGENT_ROOT}/src.new" "{AGENT_LAUNCHER}.new"'))


def _stage_minimal_package(tmp_dir: Path, package: Path) -> Path:
    """只打包远端 agent 所需的纯标准库最小文件集，避免携带 AI/API/pydantic 依赖。"""
    staged = tmp_dir / "ftflow"
    for rel in ("deploy/__init__.py", "deploy/remote_agent.py", "core/vram.py"):
        src = package / rel
        if not src.is_file():
            raise FtwError(
                f"缺少远端 agent 依赖文件：{rel}",
                code=EXIT_ENV_PRECHECK,
                hint="确认 ftflow 源码树完整",
            )
        dst = staged / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    # 远端只需版本号：避免复制控制面 __init__.py 的适配器装配钩子（ftflow.core.ports）。
    (staged / "__init__.py").write_text(
        f"__version__ = {ftflow.__version__!r}\n", encoding="utf-8"
    )
    (staged / "core" / "__init__.py").write_text("", encoding="utf-8")
    return staged


def _stage_and_verify_agent(target: dict[str, Any], python_path: str) -> None:
    _remote_call(
        target,
        f'rm -rf "{AGENT_ROOT}/src.new" && mkdir -p "{AGENT_ROOT}/src.new" "{AGENT_ROOT}/bin"',
        timeout=START_TIMEOUT,
    )
    package = _package_dir(Path.cwd())
    with tempfile.TemporaryDirectory(prefix="ftflow-agent-stage-") as tmp_dir:
        staged = _stage_minimal_package(Path(tmp_dir), package)
        completed = _run(
            scp_argv(target, staged, f"{AGENT_DIR_SFTP}/src.new/"), timeout=INSTALL_TIMEOUT
        )
    if completed.returncode != 0:
        _cleanup_staging(target)
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        code = _failure_code(detail[-1] if detail else "scp 失败")
        raise FtwError(
            f"拷贝 agent 失败：{detail[-1] if detail else 'scp 失败'}",
            code=code,
            hint=_failure_hint(code),
        )
    script = launcher_script(python_path)
    version_cmd = (
        f'PYTHONPATH="{AGENT_ROOT}/src.new" {shlex.quote(python_path)} '
        f'-m ftflow.deploy.remote_agent --state "{AGENT_ROOT}" --version'
    )
    try:
        _remote_call(
            target,
            f"printf '%s' {shlex.quote(script)} > \"{AGENT_LAUNCHER}.new\" "
            f'&& chmod 700 "{AGENT_LAUNCHER}.new"',
            timeout=START_TIMEOUT,
        )
        handshake = _parse_json(_remote_call(target, version_cmd).stdout, "版本握手")
    except FtwError:
        _cleanup_staging(target)
        raise
    if handshake.get("version") != ftflow.__version__:
        _cleanup_staging(target)
        raise FtwError(
            f"agent 版本不匹配：远端 {handshake.get('version')}，控制面 {ftflow.__version__}",
            code=EXIT_REMOTE_VERIFY,
            hint="用同版本的 ftflow 重新 deploy；不要跨版本混用协议",
        )


def _parse_positive_pid(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value if value > 0 else None
    if isinstance(value, str) and value.isascii() and value.isdigit():
        parsed = int(value)
        return parsed if parsed > 0 else None
    return None


def _stop_agent(target: dict[str, Any], current: dict[str, Any]) -> None:
    if not current.get("running"):
        return
    if current.get("unit") == "systemd":
        _remote_call(
            target, f"systemctl --user stop {UNIT_NAME} 2>/dev/null || true", timeout=START_TIMEOUT
        )
    else:
        pid = _parse_positive_pid(current.get("pid"))
        if pid is None:
            raise FtwError(
                f"agent pid 非法：{current.get('pid')!r}",
                code=EXIT_REMOTE_VERIFY,
                hint="检查远端 ~/.ftflow/agent/agent.json 中的 pid 字段",
            )
        _remote_call(target, f"kill {pid} 2>/dev/null || true", timeout=START_TIMEOUT)
    _wait_stopped(target)


def _backup_and_swap_agent(target: dict[str, Any], mode: str) -> None:
    stale_rm = f'rm -rf "{AGENT_ROOT}/src.old" "{AGENT_LAUNCHER}.old"'
    parts = [
        stale_rm,
        f'{{ [ ! -f "{AGENT_LAUNCHER}" ] || mv "{AGENT_LAUNCHER}" "{AGENT_LAUNCHER}.old"; }}',
    ]
    if mode == "systemd":
        parts[0] += f' "{UNIT_PATH}.old"'
        parts.append(f'{{ [ ! -f "{UNIT_PATH}" ] || mv "{UNIT_PATH}" "{UNIT_PATH}.old"; }}')
    parts.extend([
        f'{{ [ ! -d "{AGENT_ROOT}/src" ] || mv "{AGENT_ROOT}/src" "{AGENT_ROOT}/src.old"; }}',
        f'mv "{AGENT_ROOT}/src.new" "{AGENT_ROOT}/src"',
        f'mv "{AGENT_LAUNCHER}.new" "{AGENT_LAUNCHER}"',
        f'chmod 700 "{AGENT_LAUNCHER}"',
    ])
    _remote_call(target, " && ".join(parts), timeout=START_TIMEOUT)


def _start_agent(target: dict[str, Any], python_path: str, mode: str, port: int) -> str:
    if mode == "systemd":
        _install_unit(target, python_path, port)
        main_pid = _remote_call(
            target, f"systemctl --user show -p MainPID --value {UNIT_NAME}", timeout=START_TIMEOUT
        ).stdout.strip()
        return main_pid if main_pid.isascii() and main_pid.isdigit() and int(main_pid) > 0 else ""
    started = _remote_call(
        target,
        f"nohup {AGENT_LAUNCHER} --serve --port {port} >> {AGENT_ROOT}/agent.log 2>&1 & echo $!",
        timeout=START_TIMEOUT,
    ).stdout.strip().splitlines()
    return started[-1] if started else ""


@dataclass
class _RollbackContext:
    mode: str
    previous: dict[str, Any]
    swapped: bool = False
    unit_written: bool = False
    new_pid: str = ""


def _stop_new_agent(target: dict[str, Any], rb: _RollbackContext) -> bool:
    if rb.mode == "systemd":
        cmd = f"systemctl --user stop {UNIT_NAME} 2>/dev/null || true"
        if rb.previous.get("unit") != "systemd":
            cmd += f"; systemctl --user disable {UNIT_NAME} 2>/dev/null || true"
        ok = _run(ssh_argv(target, cmd), timeout=START_TIMEOUT).returncode == 0
        _wait_stopped(target)
        return ok
    if rb.new_pid.isascii() and rb.new_pid.isdigit() and int(rb.new_pid) > 0:
        kill_cmd = f"kill {int(rb.new_pid)} 2>/dev/null || true"
        ok = _run(ssh_argv(target, kill_cmd), timeout=START_TIMEOUT).returncode == 0
        _wait_stopped(target)
        return ok
    return True


def _restore_agent_files(target: dict[str, Any], rb: _RollbackContext) -> bool:
    parts: list[str] = []
    if rb.swapped:
        parts.append(
            f'if [ -d "{AGENT_ROOT}/src.old" ]; then '
            f'rm -rf "{AGENT_ROOT}/src.failed" && '
            f'{{ [ ! -d "{AGENT_ROOT}/src" ] || '
            f'mv "{AGENT_ROOT}/src" "{AGENT_ROOT}/src.failed"; }} && '
            f'mv "{AGENT_ROOT}/src.old" "{AGENT_ROOT}/src"; '
            f'elif [ ! -d "{AGENT_ROOT}/src.new" ] && [ -d "{AGENT_ROOT}/src" ]; then '
            f'rm -rf "{AGENT_ROOT}/src.failed" && '
            f'mv "{AGENT_ROOT}/src" "{AGENT_ROOT}/src.failed"; fi'
        )
        parts.append(
            f'if [ -f "{AGENT_LAUNCHER}.old" ]; then '
            f'mv -f "{AGENT_LAUNCHER}.old" "{AGENT_LAUNCHER}"; '
            f'elif [ ! -f "{AGENT_LAUNCHER}.new" ]; then '
            f'rm -f "{AGENT_LAUNCHER}"; fi'
        )
    else:
        parts.append(
            f'{{ [ ! -f "{AGENT_LAUNCHER}.old" ] || '
            f'mv -f "{AGENT_LAUNCHER}.old" "{AGENT_LAUNCHER}"; }}'
        )
    parts.append(f'rm -rf "{AGENT_ROOT}/src.new" "{AGENT_LAUNCHER}.new"')
    if rb.mode == "systemd":
        if rb.unit_written:
            parts.append(
                f'if [ -f "{UNIT_PATH}.old" ]; then '
                f'mv -f "{UNIT_PATH}.old" "{UNIT_PATH}"; '
                f'else rm -f "{UNIT_PATH}"; fi && '
                "systemctl --user daemon-reload"
            )
        else:
            parts.append(
                f'{{ [ ! -f "{UNIT_PATH}.old" ] || '
                f'mv -f "{UNIT_PATH}.old" "{UNIT_PATH}"; }} && '
                "systemctl --user daemon-reload"
            )
    return _run(ssh_argv(target, " && ".join(parts)), timeout=START_TIMEOUT).returncode == 0


def _restart_previous_agent(target: dict[str, Any], previous: dict[str, Any]) -> bool:
    if not previous.get("running"):
        return True
    if previous.get("unit") == "systemd":
        cmd = f"systemctl --user daemon-reload && systemctl --user restart {UNIT_NAME}"
    else:
        prev_port = int(previous.get("port") or 0)
        cmd = (
            f"nohup {AGENT_LAUNCHER} --serve --port {prev_port} "
            f">> {AGENT_ROOT}/agent.log 2>&1 &"
        )
    return _run(ssh_argv(target, cmd), timeout=START_TIMEOUT).returncode == 0


def _rollback_deploy(target: dict[str, Any], rb: _RollbackContext) -> bool:
    stopped_ok = _stop_new_agent(target, rb)
    restored_ok = _restore_agent_files(target, rb)
    restarted_ok = _restart_previous_agent(target, rb.previous)
    return stopped_ok and restored_ok and restarted_ok


def _swap_and_start_with_rollback(
    target: dict[str, Any], python_path: str, port: int, rb: _RollbackContext
) -> tuple[dict[str, Any], str]:
    try:
        rb.swapped = True
        _backup_and_swap_agent(target, rb.mode)
        if rb.mode == "systemd":
            rb.unit_written = True
        pid = _start_agent(target, python_path, rb.mode, port)
        rb.new_pid = pid
        if not (pid.isascii() and pid.isdigit() and int(pid) > 0):
            raise FtwError(
                "agent 启动失败：没有拿到 pid",
                code=EXIT_REMOTE_UNREACHABLE,
                hint=f"看远端 {AGENT_ROOT}/agent.log 或 systemctl --user status {UNIT_NAME}",
            )
        return _wait_ready(target, python_path), pid
    except FtwError as exc:
        rolled_back = _rollback_deploy(target, rb)
        suffix = "（已回滚至旧版本）" if rolled_back else "（回滚命令部分失败，请检查远端）"
        raise FtwError(f"{exc.message}{suffix}", code=exc.code, hint=exc.hint) from exc


def _is_unchanged_deploy(current: dict[str, Any], mode: str, opts: DeployOptions) -> bool:
    # 代码指纹也要对上：版本号在开发周期里一直不变，只比版本号发现不了漂移。
    return bool(
        current["running"]
        and current["version"] == ftflow.__version__
        and not opts.force
        and (current.get("unit") or "nohup") == mode
        and current.get("build") == local_build()
    )


def deploy(
    root: Path,
    alias: str,
    options: DeployOptions | None = None,
    **legacy_kwargs: Any,
) -> dict[str, Any]:
    """装 agent 并自启；先暂存校验再原子切换，启动失败自动回滚。"""
    opts = _resolve_deploy_options(options, legacy_kwargs)
    ensure_host_key(root, alias, accept_new=False)
    target = get_remote(root, alias)
    preflight = _check_preflight_disk(target)
    python_path = _resolve_python(target, opts.python)
    # fail-closed：status() 抛 13/18 时绝不盲目覆盖部署。
    current = status(root, alias)
    mode = _unit_mode(target, opts.unit, current)
    current_unit = current.get("unit") or "nohup"
    if _is_unchanged_deploy(current, mode, opts):
        _save_deploy(
            root, alias,
            _DeployState(python_path, current["port"], "ready", current_unit,
                         str(current.get("build") or local_build())),
        )
        return {
            "alias": alias, "status": "ready", "action": "unchanged",
            "unit": current_unit, "python": python_path,
            "port": current["port"], "preflight": preflight,
        }
    running_jobs = int(current.get("running_jobs") or 0)
    if running_jobs > 0 and not opts.confirm_with_running_jobs:
        raise RunningJobsError(alias, running_jobs)
    port = _free_port(target, python_path) if mode == "systemd" and opts.port == 0 else opts.port
    _stage_and_verify_agent(target, python_path)
    _stop_agent(target, current)
    rb = _RollbackContext(mode=mode, previous=current)
    ready, pid = _swap_and_start_with_rollback(target, python_path, port, rb)
    _save_deploy(
        root, alias,
        _DeployState(python_path, int(ready["port"]), "ready", mode,
                     str(ready.get("build") or local_build())),
    )
    return {
        "alias": alias, "status": "ready", "action": "started", "pid": int(pid),
        "unit": mode, "python": python_path, "port": int(ready["port"]), "preflight": preflight,
    }


@dataclass(frozen=True)
class _DeployState:
    python_path: str
    agent_port: int
    state: str
    unit: str = "nohup"
    build: str = ""


def _save_deploy(root: Path, alias: str, info: _DeployState) -> None:
    """`port` 是 SSH 端口，`agent_port` 才是 agent 监听端口：两者不能互相覆盖。"""
    data = _read(root)
    record = dict(data[alias])
    record.update({
        "python": info.python_path,
        "agent_port": info.agent_port,
        "unit": info.unit,
        "version": ftflow.__version__,
        "build": info.build or local_build(),
        "status": info.state,
        "deployed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    data[alias] = record
    _write(root, data)


def _parse_json(output: str, action: str) -> dict[str, Any]:
    try:
        payload = json.loads(output.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise FtwError(f"{action}输出不是 JSON：{output.strip()[:80]}",
                       code=EXIT_REMOTE_VERIFY) from exc
    if not isinstance(payload, dict):
        raise FtwError(f"{action}输出不是对象：{output.strip()[:80]}", code=EXIT_REMOTE_VERIFY)
    return payload


def _wait_stopped(target: dict[str, Any], attempts: int = 20) -> None:
    for _ in range(attempts):
        completed = _run(ssh_argv(target, f"{AGENT_LAUNCHER} --status"))
        if completed.returncode != 0:
            return
        try:
            if not json.loads(completed.stdout.strip().splitlines()[-1]).get("running"):
                return
        except (ValueError, IndexError):
            return
        time.sleep(0.25)


def _wait_ready(target: dict[str, Any], python_path: str, attempts: int = 40) -> dict[str, Any]:
    """轮询 --status，再打一次 /health；两个都过才算 ready。"""
    last: dict[str, Any] = {}
    for _ in range(attempts):
        completed = _run(ssh_argv(target, f"{AGENT_LAUNCHER} --status"))
        if completed.returncode == 0:
            try:
                last = json.loads(completed.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                last = {}
            if last.get("running") and last.get("port"):
                if _health_ok(target, python_path, int(last["port"])):
                    return last
        time.sleep(0.25)
    raise FtwError("agent 没有就绪", code=EXIT_REMOTE_UNREACHABLE,
                   hint=f"看远端 agent.log；最后一次状态：{json.dumps(last, ensure_ascii=False)}")


def _health_ok(target: dict[str, Any], python_path: str, port: int) -> bool:
    # 端口进远端命令行前先收紧：必须 1-65535（目标登记口的校验外再加一道）。
    if not 1 <= int(port) <= 65535:
        raise FtwError(
            f"agent 端口非法：{port}", code=EXIT_CONFIG, hint="ftflow target add 重新登记"
        )
    # 远端健康检查：http.client + 字面量回环主机名（agent 只绑 127.0.0.1）；
    # 从 $HOME/.ftflow/agent/agent.token 读令牌（不经命令行参数传递密钥）。
    code = (
        "import http.client, os, sys\n"
        "headers = {}\n"
        f"token_path = os.path.expanduser({AGENT_TOKEN_PATH!r})\n"
        "try:\n"
        "    if os.path.isfile(token_path):\n"
        "        with open(token_path, encoding='utf-8') as f:\n"
        "            token = f.read().strip()\n"
        "        if token:\n"
        "            headers['Authorization'] = f'Bearer {token}'\n"
        "except OSError:\n"
        "    pass\n"
        "connection = http.client.HTTPConnection('127.0.0.1', int(sys.argv[1]), timeout=3)\n"
        "connection.request('GET', '/health', headers=headers)\n"
        "response = connection.getresponse()\n"
        "sys.stdout.write(response.read().decode())\n"
    )
    argv = f"{shlex.quote(python_path)} -c {shlex.quote(code)} {int(port)}"
    completed = _run(ssh_argv(target, argv))
    if completed.returncode != 0:
        return False
    try:
        return bool(json.loads(completed.stdout).get("ok"))
    except ValueError:
        return False


def _attach_status_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """在 status() 三条返回路径统一补齐 local_build / drift / running_jobs。"""
    current_build = local_build()
    running = bool(payload.get("running"))
    payload["local_build"] = current_build
    payload["drift"] = bool(running and payload.get("build") != current_build)
    payload["running_jobs"] = int(payload.get("running_jobs") or 0) if running else 0
    return payload


def status(root: Path, alias: str) -> dict[str, Any]:
    """远端 agent 的运行状态；连不上时按 PRD 退 13，不假装「没在跑」。"""
    ensure_host_key(root, alias, accept_new=False)
    target = get_remote(root, alias)
    # 单元归谁管要问 systemd 本人：登记里可能压根没写 unit，
    # 照登记判断会把 systemd 管的 agent 误当成 nohup 杀掉再降级。
    active = _run(ssh_argv(target, f"systemctl --user is-active {UNIT_NAME}"))
    state = (active.stdout or "").strip() or (active.stderr or "").strip()
    systemd_managed = state == "active"
    if target.get("unit") == "systemd" and not systemd_managed:
        return _attach_status_fields(
            {
                "alias": alias, "running": False, "installed": True, "pid": 0,
                "port": target.get("agent_port", 0), "version": target.get("version"),
                "unit": "systemd", "state": state,
            }
        )
    completed = _run(ssh_argv(target, f"{AGENT_LAUNCHER} --status"))
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"exit={completed.returncode}"
        if completed.returncode == 127 or "No such file" in message or "not found" in message:
            return _attach_status_fields(
                {
                    "alias": alias, "running": False, "installed": False, "pid": 0,
                    "port": 0, "version": None,
                }
            )
        code = _failure_code(message)
        raise FtwError(f"查询 agent 状态失败：{message}", code=code, hint=_failure_hint(code))
    payload = _parse_json(completed.stdout, "状态查询")
    payload["alias"] = alias
    payload["unit"] = "systemd" if systemd_managed else "nohup"
    payload["state"] = state
    return _attach_status_fields(payload)


# ---------------------------------------------------------------------------
# M5：任务派发与回收（US-DEPLOY-003）
# ---------------------------------------------------------------------------

# 远端任务目录：ssh 走 shell（$HOME 会展开），scp 走 SFTP（用 ~）。
REMOTE_RUNS_DIR = "$HOME/.ftflow/runs"
REMOTE_RUNS_DIR_SFTP = "~/.ftflow/runs"
AGENT_TIMEOUT = 30
AGENT_HTTP_TIMEOUT = 15
POLL_INTERVAL_S = 5.0

# 同步到远端的工程内容：代码、配方与数据版本（产物与实验目录不带过去）。
SYNC_PATHS = (
    "project.yaml",
    "ftflow.lock",
    "requirements.txt",
    "build_data.py",
    "eval.py",
    "pipelines",
    "recipes",
    "train",
    "serve",
    "datasets/validated",
    "datasets/processed",
)


def scp_from_argv(target: dict[str, Any], remote_source: str, local_destination: Path) -> list[str]:
    """从远端拷回：选项与 ssh 一致，方向相反。"""
    argv = ["scp", *_ssh_options(), "-P", str(target["port"])]
    if target.get("key"):
        argv += ["-i", target["key"]]
    argv += ["-r", f"{target['user']}@{target['host']}:{remote_source}", str(local_destination)]
    return argv


def _validate_agent_query(query: str) -> None:
    """严格校验 agent HTTP 查询串：仅允许白名单非负整数参数且不可重复。"""
    hint = "仅允许 tail/offset/log_offset/vram_offset/max_bytes=<数字>"
    if not query:
        raise FtwError("agent 调用查询串非法：不能为空", code=EXIT_CONFIG, hint=hint)
    seen: set[str] = set()
    for part in query.split("&"):
        key, sep, value = part.partition("=")
        if (
            not sep
            or key not in _ALLOWED_AGENT_QUERY_KEYS
            or key in seen
            or not _QUERY_INT_RE.fullmatch(value)
        ):
            raise FtwError(f"agent 调用查询串非法：{query}", code=EXIT_CONFIG, hint=hint)
        seen.add(key)


def _validate_agent_call_args(target: dict[str, Any], path: str) -> int:
    port = int(target.get("agent_port") or 0)
    if port <= 0:
        raise FtwError(
            "目标还没有 agent 端口",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="先 ftflow deploy <target>",
        )
    # 端口与路径在拼进远端命令前收紧：端口必须 1-65535，路径只允许安全字符集
    #（agent 只绑 127.0.0.1，SSRF 面收敛为「打自己」，但仍防畸形输入进命令行）。
    if not MIN_PORT <= port <= MAX_PORT:
        raise FtwError(
            f"agent 端口非法：{port}", code=EXIT_CONFIG, hint="ftflow target add 重新登记"
        )
    # 路径与 query 分开校验：query 仅放行白名单非负整数键。
    path_only, separator, query = path.partition("?")
    if not re.fullmatch(r"/[A-Za-z0-9/._-]*", path_only):
        raise FtwError(
            f"agent 调用路径非法：{path}", code=EXIT_CONFIG, hint="仅允许 / 与字母数字._-"
        )
    if separator:
        _validate_agent_query(query)
    return port


def _build_agent_call_script(
    port: int,
    method: str,
    path: str,
    body: bytes | None,
    timeout: int = AGENT_HTTP_TIMEOUT,
) -> str:
    # 内嵌脚本用 http.client + 字面量回环主机名（端口/路径已在上文校验）；
    # 认证令牌由远端脚本直接从 $HOME/.ftflow/agent/agent.token 读取，绝不经命令行传密钥。
    req_timeout = max(1, int(timeout))
    return (
        "import http.client, json, os\n"
        "headers = {'Content-Type': 'application/json'}\n"
        f"token_path = os.path.expanduser({AGENT_TOKEN_PATH!r})\n"
        "try:\n"
        "    if os.path.isfile(token_path):\n"
        "        with open(token_path, encoding='utf-8') as f:\n"
        "            token = f.read().strip()\n"
        "        if token:\n"
        "            headers['Authorization'] = f'Bearer {token}'\n"
        "except OSError:\n"
        "    pass\n"
        "try:\n"
        f"    connection = http.client.HTTPConnection('127.0.0.1', {port}, timeout={req_timeout})\n"
        f"    connection.request({method!r}, {path!r}, body={body!r}, headers=headers)\n"
        "    response = connection.getresponse()\n"
        "    print(response.read().decode())\n"
        "except (ConnectionError, TimeoutError, OSError) as exc:\n"
        f"    print(json.dumps({{'error': str(exc), 'code': {EXIT_REMOTE_UNREACHABLE}}}))\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'error': str(exc)}))\n"
    )


def agent_call(
    target: dict[str, Any],
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: int = AGENT_TIMEOUT,
) -> dict[str, Any]:
    """经 ssh 调远端 agent 的 HTTP 接口。

    agent 只绑 127.0.0.1，控制面不开隧道：一条远端命令把请求打过去。
    远端不一定有 curl，用它自己的 python + urllib。
    """
    port = _validate_agent_call_args(target, path)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    http_timeout = min(AGENT_HTTP_TIMEOUT, max(1, int(timeout) - 2))
    script = _build_agent_call_script(port, method, path, body, timeout=http_timeout)
    python = str(target.get("python") or "python3")
    completed = _run(
        ssh_argv(target, f"{shlex.quote(python)} -c {shlex.quote(script)}"), timeout=timeout
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        code = _failure_code(detail)
        raise FtwError(
            f"远端 agent 调用失败：{detail[:120]}",
            code=code,
            hint=_failure_hint(code),
        )
    data = _parse_json(completed.stdout, "agent 调用")
    if data.get("error"):
        _raise_agent_error(data)
    return data


def _raise_agent_error(data: dict[str, Any]) -> None:
    msg = str(data["error"])[:120]
    if data.get("code") == EXIT_CONCURRENT:
        raw_blocker = data.get("blocking_job_id")
        blocker = raw_blocker.strip() if isinstance(raw_blocker, str) else ""
        has_blocker = bool(blocker)
        suffix = f"（占用任务：{blocker}）" if has_blocker else ""
        hint = (
            f"等待任务 {blocker} 结束或先 ftflow stop {blocker}"
            if has_blocker
            else "同一张远端 GPU 同时只跑一个训练；等它结束或先 ftflow stop"
        )
        raise FtwError(f"远端 agent 报错：{msg}{suffix}", code=EXIT_CONCURRENT, hint=hint)
    if data.get("code") == EXIT_REMOTE_UNREACHABLE:
        raise FtwError(
            f"远端 agent 不可达：{msg}",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="检查远端 agent 是否在跑，必要时 ftflow target deploy",
        )
    raise FtwError(f"远端 agent 报错：{msg}", code=EXIT_REMOTE_VERIFY, hint="看远端 agent 日志")


def dispatch_job(target: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """派一个任务给远端 agent；进程在远端起，平台不持有它。"""
    return agent_call(target, "POST", "/jobs", spec)


def job_status(target: dict[str, Any], job_id: str) -> dict[str, Any]:
    return agent_call(target, "GET", f"/jobs/{job_id}")


def job_log(target: dict[str, Any], job_id: str, tail: int = 200_000) -> str:
    return str(agent_call(target, "GET", f"/jobs/{job_id}/log?tail={tail}").get("log") or "")


def job_telemetry(
    target: dict[str, Any],
    job_id: str,
    *,
    log_offset: int = 0,
    vram_offset: int = 0,
    max_bytes: int = LOG_TAIL_LIMIT,
) -> dict[str, Any]:
    """按字节偏移增量拉取远端任务状态、日志与显存采样。"""
    if not JOB_ID_RE.fullmatch(job_id) or job_id in {".", ".."}:
        raise FtwError(
            f"任务 id 非法：{job_id}",
            code=EXIT_CONFIG,
            hint="任务 id 由平台生成，不接受外部拼接",
        )
    if (
        not _is_plain_int(log_offset)
        or not _is_plain_int(vram_offset)
        or log_offset < 0
        or vram_offset < 0
    ):
        raise FtwError(
            "遥测偏移量必须为非负整数",
            code=EXIT_CONFIG,
            hint="log_offset 与 vram_offset 必须 >= 0",
        )
    if not _is_plain_int(max_bytes):
        raise FtwError(
            "max_bytes 必须为整数",
            code=EXIT_CONFIG,
            hint="max_bytes 必须为整数",
        )
    clamped_max = max(1, min(max_bytes, LOG_TAIL_LIMIT))
    path = (
        f"/jobs/{job_id}/telemetry"
        f"?log_offset={log_offset}&vram_offset={vram_offset}&max_bytes={clamped_max}"
    )
    return agent_call(target, "GET", path)


def job_manifest(target: dict[str, Any], job_id: str) -> list[dict[str, Any]]:
    files = agent_call(target, "GET", f"/jobs/{job_id}/manifest").get("files")
    return list(files) if isinstance(files, list) else []


def stop_remote_job(target: dict[str, Any], job_id: str) -> dict[str, Any]:
    return agent_call(target, "POST", f"/jobs/{job_id}/stop")


# 任务 id 会进远端路径与 shell 命令：只放平台自己生成的字符，不接受外部拼接。
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def remote_run_dir(job_id: str) -> str:
    """远端任务目录（shell 形式，$HOME 会展开）。"""
    if not JOB_ID_RE.match(job_id):
        raise FtwError(f"任务 id 非法：{job_id}", code=EXIT_ENV_PRECHECK,
                       hint="任务 id 由平台生成，不接受外部拼接")
    return f"{REMOTE_RUNS_DIR}/{job_id}"


def remote_run_dir_sftp(job_id: str) -> str:
    """远端任务目录（SFTP 形式，用 ~）：scp 不展开 $HOME。"""
    return f"{REMOTE_RUNS_DIR_SFTP}/{job_id}"


# ---------------------------------------------------------------------------
# M5：远端容器（镜像在目标机上构建，CDI 参数按远端算）
# ---------------------------------------------------------------------------

REMOTE_BUILD_DIR = "$HOME/.ftflow/build"
REMOTE_BUILD_DIR_SFTP = "~/.ftflow/build"
IMAGE_BUILD_TIMEOUT = 1800


def remote_system(target: dict[str, Any]) -> str:
    """远端系统名：容器参数按远端算（CDI 只在 Linux 上有）。"""
    return (_run(ssh_argv(target, "uname -s")).stdout or "").strip()


def remote_home(target: dict[str, Any]) -> str:
    """远端用户的家目录：容器挂载要用绝对路径。

    任务命令由 agent 直接 exec，不走 shell，$HOME 不会展开。
    """
    home = (_run(ssh_argv(target, 'echo "$HOME"')).stdout or "").strip()
    if not home.startswith("/"):
        raise FtwError("拿不到远端家目录", code=EXIT_ENV_PRECHECK,
                       hint="确认远端 shell 环境正常")
    return home


def remote_image_digest(
    target: dict[str, Any], image: str, *, engine: str = "podman"
) -> str:
    """远端镜像的 digest；远端没有这个镜像时返回空串。"""
    selected = container.validate_engine(engine)
    fmt = (
        "{{.Digest}}"
        if selected == "podman"
        else "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}"
    )
    cmd = f"{selected} image inspect --format {shlex.quote(fmt)} {shlex.quote(image)}"
    completed = _run(ssh_argv(target, cmd))
    if completed.returncode != 0:
        return ""
    return container.normalize_digest(completed.stdout) or ""


def _remote_build_arg_segment(dockerfile: Path, validated_args: Mapping[str, str]) -> str:
    if dockerfile.stem != container.GPU_BUILD_DOCKERFILE_STEM or not validated_args:
        return ""
    tokens: list[str] = []
    for key, value in validated_args.items():
        tokens.extend(["--build-arg", shlex.quote(f"{key}={value}")])
    return " " + " ".join(tokens)


def build_remote_image(
    target: dict[str, Any],
    image: str,
    *,
    engine: str = "podman",
    build_args: Mapping[str, str] | None = None,
) -> str:
    """在远端构建镜像并返回 digest（仅 GPU Dockerfile 透传白名单 build-arg）。"""
    selected = container.validate_engine(engine)
    validated_args = container.validate_build_args(build_args)
    tag = image.replace("/", "_").replace(":", "_")
    if not IMAGE_TAG_RE.fullmatch(tag) or tag in {".", ".."}:
        raise FtwError(
            f"镜像名非法：{image}",
            code=EXIT_CONFIG,
            hint="镜像名仅允许字母、数字、点、下划线、连字符、/ 与 :",
        )
    dockerfile = container.dockerfile_for(image)
    context_dir = dockerfile.parent
    remote_ctx = f'"$HOME/.ftflow/build/"{shlex.quote(tag)}/{shlex.quote(context_dir.name)}'
    _remote_call(target, f"mkdir -p {remote_ctx}")
    completed = _run(
        scp_argv(target, context_dir, f"{REMOTE_BUILD_DIR_SFTP}/{tag}/"),
        timeout=INSTALL_TIMEOUT,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else "scp 失败"
        raise FtwError(
            f"同步构建上下文失败：{message}", code=EXIT_ENV_PRECHECK, hint="检查远端磁盘与网络"
        )
    arg_segment = _remote_build_arg_segment(dockerfile, validated_args)
    build_cmd = (
        f"{selected} build -t {shlex.quote(image)}{arg_segment} "
        f"-f {remote_ctx}/{shlex.quote(dockerfile.name)} {remote_ctx}"
    )
    completed = _run(ssh_argv(target, build_cmd), timeout=IMAGE_BUILD_TIMEOUT)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"exit={completed.returncode}"
        raise FtwError(
            f"远端构建镜像失败：{message}",
            code=EXIT_ENV_PRECHECK,
            hint=f"看远端 {selected} build 的完整输出",
        )
    return remote_image_digest(target, image, engine=selected)


def ensure_remote_image(
    target: dict[str, Any],
    image: str,
    pinned_digest: str = "",
    *,
    engine: str = "podman",
    build_args: Mapping[str, str] | None = None,
) -> str:
    """远端要有这个镜像，且 digest 对得上 Spec 钉的那个（缺失则在目标机按引擎构建）。"""
    selected = container.validate_engine(engine)
    validated_args = container.validate_build_args(build_args)
    digest = remote_image_digest(target, image, engine=selected)
    if not digest:
        digest = build_remote_image(
            target, image, engine=selected, build_args=validated_args
        )
    if pinned_digest and digest != pinned_digest:
        raise FtwError(
            f"远端镜像 digest 不符：{image} 钉的是 {pinned_digest}，远端是 {digest}",
            code=EXIT_REMOTE_VERIFY,
            hint="在远端重建镜像并更新 Spec 的 runtime.image_digest",
        )
    return digest


# 容器要用的驱动库：CUDA 驱动 API、工具与 torch 的 JIT 链。
# 只列常用几个，不整目录挂——整目录会把宿主的 glibc 盖到容器上。
GPU_LIBS = (
    "libcuda.so",
    "libcuda.so.1",
    "libnvidia-ml.so.1",
    "libnvidia-ptxjitcompiler.so.1",
    "libnvidia-nvvm.so.1",
    "libnvidia-gpucomp.so.1",
)


def remote_gpu_devices(target: dict[str, Any], gpu: str) -> list[str]:
    """远端可用的 NVIDIA 设备节点。gpu 值要拼进远端 shell，quote 防注入。"""
    if gpu == "all":
        expr = f"-name {shlex.quote('nvidia*')}"
    else:
        indices = [idx.strip() for idx in gpu.split(",") if idx.strip()]
        names = [
            *(f"nvidia{idx}" for idx in indices),
            "nvidiactl",
            "nvidia-uvm",
            "nvidia-uvm-tools",
        ]
        clauses = " -o ".join(f"-name {shlex.quote(name)}" for name in names)
        expr = rf"\( {clauses} \)"
    # 只取字符设备：ls 会把目录标成 "名字:"，混进去 podman 会当成 src:dst 语法。
    out = _run(ssh_argv(
        target,
        f"find /dev -maxdepth 1 {expr} -type c 2>/dev/null",
    )).stdout
    return sorted({line for line in out.splitlines() if line.startswith("/dev/nvidia")})


def remote_gpu_libs(target: dict[str, Any]) -> list[str]:
    """宿主上要挂进容器的驱动库：容器得看见它们才认得 GPU。"""
    names = " ".join(f"/usr/lib/*/{name}" for name in GPU_LIBS)
    out = _run(ssh_argv(target, f"ls -1 {names} 2>/dev/null")).stdout
    return sorted({line for line in out.splitlines() if line.startswith("/usr/lib/")})


def _gpu_probe(
    target: dict[str, Any],
    image: str,
    device_args: list[str],
    *,
    engine: str = "podman",
) -> str:
    """真的起一个立刻退出的容器试映射；返回空串表示通了。"""
    selected = container.validate_engine(engine)
    args = " ".join(shlex.quote(arg) for arg in device_args)
    completed = _run(
        ssh_argv(target, f"{selected} run --rm {args} {shlex.quote(image)} true")
    )
    if completed.returncode == 0:
        return ""
    detail = (completed.stderr or completed.stdout or "").strip().splitlines()
    return detail[-1] if detail else f"exit={completed.returncode}"


def remote_cdi_spec_dir(target: dict[str, Any]) -> str:
    """远端 CDI 规格目录：rootless 用户的规格通常在 ~/.cdi。

    podman 5.7 的默认搜索路径不含家目录，不显式指明就报
    「unresolvable CDI devices」（2026-11-06 实测）。
    """
    return f"{remote_home(target)}/.cdi"


def gpu_plan(
    target: dict[str, Any], image: str, gpu: str, *, engine: str = "podman"
) -> list[str]:
    """远端容器 GPU 映射：Docker 试 --gpus，Podman 先试 CDI 再回退显式绑定（ADR-0012/0033）。"""
    selected = container.validate_engine(engine)
    if not gpu or gpu == container.GPU_OFF:
        return []
    if remote_system(target) != "Linux":
        raise FtwError(
            f"远端不是 Linux，{selected} 容器拿不到 GPU（gpu={gpu}）",
            code=EXIT_ENV_PRECHECK,
            hint="把工程的 runtime.gpu 改成 none，或换一台 Linux 目标机",
        )
    if selected == "docker":
        docker_args = container.gpu_args(gpu, host_is_linux=True, engine="docker")
        docker_error = _gpu_probe(target, image, docker_args, engine="docker")
        if not docker_error:
            return docker_args
        raise FtwError(
            f"远端 docker 容器映射不了 GPU：{docker_error}",
            code=EXIT_ENV_PRECHECK,
            hint="目标机需安装并配置 nvidia-container-toolkit（docker --gpus）；"
                 "或先用 gpu: none 把容器链路跑通",
        )
    cdi_args = container.gpu_args(
        gpu, host_is_linux=True, cdi_spec_dir=remote_cdi_spec_dir(target), engine="podman"
    )
    cdi_error = _gpu_probe(target, image, cdi_args, engine="podman")
    if not cdi_error:
        return cdi_args
    devices = remote_gpu_devices(target, gpu)
    libs = remote_gpu_libs(target)
    bind_args = container.gpu_bind_args(devices, libs)
    if devices and not _gpu_probe(target, image, bind_args, engine="podman"):
        return bind_args
    raise FtwError(
        f"远端 podman 容器映射不了 GPU：CDI 报「{cdi_error}」，显式设备绑定也不通",
        code=EXIT_ENV_PRECHECK,
        hint="目标机缺 nvidia-container-toolkit（CDI 规格与驱动库都靠它）；"
             "装上 toolkit，或先用 gpu: none 把容器链路跑通",
    )


def remote_cache_path(home: str) -> str:
    """远端模型缓存目录：容器把模型缓存挂在这里。"""
    return f"{home}/.ftflow/cache"


def ensure_remote_cache(target: dict[str, Any]) -> str:
    """远端缓存目录要先建出来。

    podman 不会自动创建不存在的挂载源：挂不上直接退 125（容器都没起）。
    """
    path = remote_cache_path(remote_home(target))
    _remote_call(target, f"mkdir -p {shlex.quote(path)}")
    return path


@dataclass(frozen=True)
class RemoteContainerOptions:
    """远端容器训练附加选项（保持 build_container_train_argv 参数 <= 5）。"""

    image: str
    extra_args: list[str]
    engine: str = "podman"
    user: str | None = None


def build_container_train_argv(
    target: dict[str, Any],
    job_id: str,
    recipe_relative: str,
    options: RemoteContainerOptions,
) -> list[str]:
    """按引擎组装远端容器训练命令；仅传远端 uid:gid，严禁泄露控制面 UID/GID。"""
    selected = container.validate_engine(options.engine)
    home = remote_home(target)
    cache_host = remote_cache_path(home)
    mount = f"{home}/.ftflow/runs/{job_id}"
    include_user = options.user not in {None, "", "0:0"}
    return [
        selected,
        "run",
        "--name",
        runner.container_name(job_id),
        *container.run_args(
            mount,
            options.extra_args,
            engine=selected,
            user=options.user,
            include_user=include_user,
        ),
        "-v",
        f"{cache_host}:/cache",
        "-e",
        "MODELSCOPE_CACHE=/cache/modelscope",
        "-e",
        "HF_HOME=/cache/hf",
        options.image,
        container.ENGINE_BINARY,
        "train",
        f"{container.WORK_DIR}/{recipe_relative}",
    ]


def container_train_argv(
    target: dict[str, Any],
    job_id: str,
    recipe_relative: str,
    image: str,
    extra_args: list[str],
) -> list[str]:
    """向后兼容的 5 参数远端容器训练命令封装（默认 Podman）。"""
    return build_container_train_argv(
        target,
        job_id,
        recipe_relative,
        RemoteContainerOptions(image=image, extra_args=extra_args, engine="podman"),
    )


def _resolve_managed_venv_python(
    target: dict[str, Any], plan: runtime_plan.ExecutionPlan
) -> str:
    py_path = plan.python_executable or runtime_plan.MANAGED_VENV_RELATIVE_PYTHON
    if py_path.startswith("/"):
        return py_path
    return f"{remote_home(target)}/{py_path}"


def _raise_if_ssh_255(prefix: str, completed: subprocess.CompletedProcess[str]) -> None:
    """保留 SSH 退出码 255 的网络/指纹错误语义，避免被压平成 EXIT_ENV_PRECHECK。"""
    if completed.returncode == 255:
        raw = (completed.stderr or "").strip() or (completed.stdout or "").strip()
        lines = raw.splitlines()
        msg = lines[-1] if lines else "ssh failed"
        code = _failure_code(raw)
        raise FtwError(f"{prefix}：{msg}", code=code, hint=_failure_hint(code))


def _verify_existing_venv(target: dict[str, Any], python_path: str) -> str:
    quoted = shlex.quote(python_path)
    completed = _run(ssh_argv(target, f"test -f {quoted} && test -x {quoted}"))
    if completed.returncode != 0:
        _raise_if_ssh_255("校验远端托管 venv 失败", completed)
        raise FtwError(
            f"远端受管 Python 不可执行：{python_path}",
            code=EXIT_ENV_PRECHECK,
            hint="重新探测运行环境或删除损坏的 ~/.ftflow/venv 后重试",
        )
    return python_path


def _check_managed_venv_disk(target: dict[str, Any], disk_free_gb: int | None) -> None:
    if disk_free_gb is None:
        raw = _remote_call(
            target, 'df -Pk "$HOME" 2>/dev/null | awk \'NR==2{print $4}\''
        ).stdout.strip()
        probed = _parse_optional_disk_gb(raw)
        if probed is None:
            raise FtwError(
                f"无法探测远端 $HOME 可用磁盘空间：{raw[:40]!r}",
                code=EXIT_ENV_PRECHECK,
                hint="确认远端 df -Pk 可用且空间 >= 10 GiB",
            )
        free_gb = probed
    else:
        free_gb = disk_free_gb
    if free_gb < MIN_MANAGED_VENV_DISK_GB:
        raise FtwError(
            f"远端磁盘不足：{free_gb} GiB 可用，"
            f"引导托管隔离 venv 至少需要 {MIN_MANAGED_VENV_DISK_GB} GiB",
            code=EXIT_ENV_PRECHECK,
            hint="清理远端 $HOME 空间或更换目标机",
        )


def _managed_venv_torch_args(plan: runtime_plan.ExecutionPlan) -> list[str]:
    if plan.cuda_wheel is None:
        return ["torch"]
    validated = container.validate_build_args(
        {
            "TORCH_VERSION": plan.cuda_wheel.torch_version,
            "TORCH_INDEX_URL": plan.cuda_wheel.torch_index_url,
        }
    )
    torch_spec = f"torch=={validated['TORCH_VERSION']}"
    index_url = validated["TORCH_INDEX_URL"]
    if index_url:
        return ["--index-url", index_url, torch_spec]
    return [torch_spec]


def ensure_remote_managed_venv(
    target: dict[str, Any],
    plan: runtime_plan.ExecutionPlan,
    *,
    disk_free_gb: int | None = None,
) -> str:
    """复用已有远端受管 Python，或在磁盘校验通过后引导隔离 ~/.ftflow/venv。"""
    if not plan.needs_venv_bootstrap:
        return _verify_existing_venv(target, _resolve_managed_venv_python(target, plan))
    _check_managed_venv_disk(target, disk_free_gb)
    torch_args = _managed_venv_torch_args(plan)
    packages = (
        (torch_args[-1], *MANAGED_VENV_PACKAGES)
        if plan.cuda_wheel is not None
        else MANAGED_VENV_PACKAGES
    )
    python_bin = shlex.quote(str(target.get("python") or "python3"))
    stage_pip = '"$stage/bin/pip"'
    torch_cmd = f"{stage_pip} install --no-cache-dir " + " ".join(
        shlex.quote(tok) for tok in torch_args
    )
    pkgs_cmd = f"{stage_pip} install --no-cache-dir " + " ".join(
        shlex.quote(pkg) for pkg in packages
    )
    bootstrap_cmd = (
        'mkdir -p "$HOME/.ftflow" && '
        'stage="$HOME/.ftflow/venv.staging.$$" && '
        'target="$HOME/.ftflow/venv" && '
        'backup="$HOME/.ftflow/venv.backup.$$" && '
        'had_backup=0 && '
        'trap \'rc=$?; '
        'if [ "$had_backup" = "1" ] && [ ! -e "$target" ] && [ ! -L "$target" ] '
        '&& { [ -e "$backup" ] || [ -L "$backup" ]; }; then '
        'mv "$backup" "$target" || true; fi; '
        'rm -rf "$stage"; exit $rc\' EXIT && '
        'trap \'exit 130\' INT && trap \'exit 143\' TERM && '
        'rm -rf "$stage" "$backup" && '
        f'{python_bin} -m venv "$stage" && '
        f"{torch_cmd} && "
        f"{pkgs_cmd} && "
        'touch "$stage/.ftflow-venv-ready" && '
        'if [ -e "$target" ] || [ -L "$target" ]; then '
        'had_backup=1 && mv "$target" "$backup"; fi && '
        'if mv "$stage" "$target"; then '
        'if [ "$had_backup" -eq 1 ]; then rm -rf "$backup"; fi; '
        'else rc=$?; '
        'if [ "$had_backup" -eq 1 ]; then mv "$backup" "$target"; fi; '
        'exit "$rc"; fi && '
        'trap - EXIT INT TERM'
    )
    completed = _run(ssh_argv(target, bootstrap_cmd), timeout=IMAGE_BUILD_TIMEOUT)
    if completed.returncode != 0:
        _raise_if_ssh_255("远端引导托管隔离 venv 失败", completed)
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        msg = detail[-1] if detail else f"exit={completed.returncode}"
        raise FtwError(
            f"远端引导托管隔离 venv 失败：{msg}",
            code=EXIT_ENV_PRECHECK,
            hint="检查远端网络、pip 源与 python3-venv 模块",
        )
    return f"{remote_home(target)}/{runtime_plan.MANAGED_VENV_RELATIVE_PYTHON}"


def _quote_remote_path(path: str) -> str:
    """对远端路径做 shell 转义，同时保留开头的 $HOME 展开。"""
    if path == "$HOME":
        return '"$HOME"'
    if path.startswith("$HOME/"):
        return f'"$HOME"/{shlex.quote(path[len("$HOME/"):])}'
    return shlex.quote(path)


def sync_project(
    target: dict[str, Any], project_dir: Path, job_id: str, extra: tuple[str, ...] = ()
) -> list[str]:
    """把工程同步到远端：同构目录 + 代码 + 数据版本（US-DEPLOY-003）。

    每项按「先建父目录、再 scp 到父目录」走：scp 会把源的 basename 放进目标目录，
    这样 datasets/processed 这类嵌套目录才能落到同样的相对位置。
    """
    synced: list[str] = []
    for relative in (*SYNC_PATHS, *extra):
        source = project_dir / relative
        if not source.exists():
            continue
        parent = PurePosixPath(relative).parent.as_posix()
        remote_parent = remote_run_dir(job_id) + ("" if parent == "." else f"/{parent}")
        sftp_parent = remote_run_dir_sftp(job_id) + ("" if parent == "." else f"/{parent}")
        _remote_call(target, f"mkdir -p {_quote_remote_path(remote_parent)}")
        completed = _run(
            scp_argv(target, source, f"{sftp_parent}/"), timeout=INSTALL_TIMEOUT
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip().splitlines()
            message = detail[-1] if detail else "scp 失败"
            raise FtwError(
                f"同步 {relative} 失败：{message}",
                code=_failure_code(message),
                hint=_failure_hint(_failure_code(message)),
            )
        synced.append(relative)
    return synced


def _sha256(path: Path) -> str:
    return fs.sha256_file(path, chunk_size=1024 * 1024)


def remove_part(part: Path) -> None:
    if part.is_dir() and not part.is_symlink():
        shutil.rmtree(part, ignore_errors=True)
    else:
        part.unlink(missing_ok=True)


def _fetch_one_artifact(
    target: dict[str, Any], remote_src: str, local: Path, expected: str
) -> tuple[str, str]:
    local.parent.mkdir(parents=True, exist_ok=True)
    fd, part_name = tempfile.mkstemp(dir=local.parent, prefix=f".{local.name}.", suffix=".part")
    os.close(fd)
    part = Path(part_name)
    try:
        completed = _run(scp_from_argv(target, remote_src, part), timeout=INSTALL_TIMEOUT)
        actual = _sha256(part) if part.is_file() and not part.is_symlink() else ""
        if completed.returncode == 0 and hmac.compare_digest(actual, expected):
            os.replace(part, local)
            return "ok", actual
        remove_part(part)
        return "mismatch", actual
    except BaseException:
        remove_part(part)
        raise


def fetch_artifacts(
    target: dict[str, Any], job_id: str, project_dir: Path, files: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """按 manifest 把产物拉回本地并校验 sha256。

    缺失的重传；已有的不覆盖——哈希一致算已到位，不一致如实报冲突（AGENTS §2.3 #1）。
    """
    results: list[dict[str, Any]] = []
    base = project_dir.resolve()
    for row in files:
        relative = str(row.get("path") or "")
        raw_expected = row.get("sha256")
        parts = PurePosixPath(relative).parts
        if not relative or not raw_expected or (len(parts) >= 2 and parts[0] == "logs"):
            continue
        # manifest 由远端 agent 生成：不信任其中的路径，拒绝绝对路径、.. 与符号链接链。
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise FtwError(
                f"远端 manifest 路径非法：{relative}", code=EXIT_CONFIG,
                hint="拒绝绝对路径与 ..；排查远端 agent 产物清单",
            )
        local = paths.assert_no_symlink_chain(base / candidate, base)
        if (
            not isinstance(raw_expected, str)
            or not raw_expected.strip()
            or raw_expected.strip() != raw_expected
            or not raw_expected.isascii()
        ):
            raise FtwError(
                f"远端 manifest sha256 非法：{relative}", code=EXIT_REMOTE_VERIFY,
                hint="排查远端 agent 产物清单",
            )
        if local.is_file():
            actual = _sha256(local)
            status = "skipped" if hmac.compare_digest(actual, raw_expected) else "conflict"
            results.append({"path": relative, "status": status, "sha256": actual})
            continue
        remote_src = f"{remote_run_dir_sftp(job_id)}/{relative}"
        status, actual = _fetch_one_artifact(target, remote_src, local, raw_expected)
        results.append({"path": relative, "status": status, "sha256": actual})
    return results


def _hardware_remote_runner(root: Path, alias: str, script: str) -> str:
    """供 core.hardware 使用的远端探测执行器：经公共 run_ssh 通道执行。"""
    completed = run_ssh(root, alias, script)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"exit={completed.returncode}"
        raise FtwError(
            f"远端硬件探测失败：{alias}：{message}",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="先 ftflow target test <alias> 确认连通",
        )
    return completed.stdout


def _doctor_host_key_check(root: Path, alias: str) -> tuple[doctor.DoctorCheck, bool]:
    try:
        fingerprint = ensure_host_key(root, alias, accept_new=False)
    except RemoteNotFound:
        return (
            doctor.DoctorCheck(
                "remote_target",
                False,
                "error",
                f"远程目标未登记：{alias}",
                fix_cmd=f"ftflow target add {alias} --host <host>",
            ),
            False,
        )
    except FtwError as exc:
        check_id = "remote_host_key" if exc.code == EXIT_FINGERPRINT else "remote_ssh"
        fix = (
            f"ftflow target test {alias} --accept-new-host-key"
            if exc.code == EXIT_FINGERPRINT
            else f"ftflow target test {alias}"
        )
        return doctor.DoctorCheck(check_id, False, "error", exc.message, fix_cmd=fix), False
    return (
        doctor.DoctorCheck(
            "remote_host_key",
            True,
            "info",
            f"远端 {alias} 主机指纹已钉住（{fingerprint or 'ok'}）",
        ),
        True,
    )


def _doctor_probe_checks(root: Path, alias: str) -> tuple[list[doctor.DoctorCheck], bool]:
    try:
        info = probe(root, alias)
    except FtwError as exc:
        return (
            [
                doctor.DoctorCheck(
                    "remote_ssh",
                    False,
                    "error",
                    exc.message,
                    fix_cmd=f"ftflow target test {alias}",
                )
            ],
            False,
        )
    ssh_check = doctor.DoctorCheck(
        "remote_ssh",
        True,
        "info",
        f"SSH 连通：{info['host']}（{info['system']}，{info['python']}）",
    )
    if info.get("gpu"):
        gpu_check = doctor.DoctorCheck(
            "remote_gpu", True, "info", f"远端 GPU 工具可用：{info['gpu']}"
        )
    else:
        gpu_check = doctor.DoctorCheck(
            "remote_gpu",
            False,
            "warn",
            f"远端 {alias} 未检测到 nvidia-smi",
            fix_cmd="检查远端机 NVIDIA 驱动",
        )
    return [ssh_check, gpu_check], True


def _doctor_agent_check(root: Path, alias: str) -> doctor.DoctorCheck:
    fix = f"ftflow target deploy {alias}"
    try:
        st = status(root, alias)
    except FtwError as exc:
        return doctor.DoctorCheck("remote_agent", False, "warn", exc.message, fix_cmd=fix)
    if not st.get("installed", True):
        return doctor.DoctorCheck(
            "remote_agent", False, "warn", f"远端 {alias} 尚未安装 agent", fix_cmd=fix
        )
    if st.get("running"):
        ver = st.get("version") or "未知"
        detail = f"远端 agent 运行中（pid={st.get('pid')}, port={st.get('port')}, version={ver}）"
        return doctor.DoctorCheck("remote_agent", True, "info", detail)
    return doctor.DoctorCheck(
        "remote_agent", False, "warn", f"远端 {alias} agent 未运行", fix_cmd=fix
    )


def doctor_remote_checker(root: Path, alias: str) -> list[doctor.DoctorCheck]:
    """供 core.doctor 使用的远端体检回调：连通、主机指纹、GPU 与 agent 版本。"""
    host_check, ok = _doctor_host_key_check(root, alias)
    if not ok:
        return [host_check]
    probe_checks, ok = _doctor_probe_checks(root, alias)
    checks = [host_check, *probe_checks]
    if not ok:
        return checks
    checks.append(_doctor_agent_check(root, alias))
    return checks


hardware.register_remote_runner(_hardware_remote_runner)
