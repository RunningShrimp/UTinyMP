"""远程目标：SSH 通道、连通性探测与 agent 安装检查（M5）。

不做容器模拟：远端就是一台能 ssh 的机器（本机开 Remote Login 也算）。
所有命令走 ssh 的 BatchMode，绝不交互式要密码；失败即报错，不自动重试。

能力边界（模块 09 / PRD §10.4）：本模块只做连通性与环境探测，
agent 安装命令**只打印不执行**；主机指纹确认与 agent 版本握手都还没实现。
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

import ftflow
from ftflow.core.errors import FtwError

STATE_DIR = "state"
REMOTES_FILE = "remotes.json"
CONNECT_TIMEOUT = 8
DEFAULT_PORT = 22
DEFAULT_USER = "root"
PROBE_TIMEOUT = 20

# 远端 agent 目录：ssh 的远端命令走 shell，用 $HOME；scp 走 SFTP，不展开 $HOME，用 ~。
AGENT_DIR = "$HOME/.ftflow/agent"
AGENT_DIR_SFTP = "~/.ftflow/agent"

# ssh 与 scp 共用同一套选项：策略必须一致，不能一个严一个松。
SSH_OPTIONS = (
    "BatchMode=yes",
    "StrictHostKeyChecking=accept-new",
    f"ConnectTimeout={CONNECT_TIMEOUT}",
)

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

PROBE_SCRIPT = (
    'printf "%s|%s|%s|%s" "$(uname -s)" "$(python3 -V 2>&1)" '
    '"$(command -v nvidia-smi || echo none)" "$(test -d ' + AGENT_DIR + ' && echo yes || echo no)"'
)


def _path(root: Path) -> Path:
    return root / STATE_DIR / REMOTES_FILE


def _read(root: Path) -> dict[str, dict[str, Any]]:
    path = _path(root)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write(root: Path, data: dict[str, dict[str, Any]]) -> None:
    """写远程目标登记文件。里面有私钥路径，权限收紧到 0600（AGENTS §2.1 #1）。"""
    path = _path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(payload)
    os.chmod(path, 0o600)


def add_remote(
    root: Path,
    alias: str,
    host: str,
    user: str = DEFAULT_USER,
    port: int = DEFAULT_PORT,
    key: str | None = None,
) -> dict[str, Any]:
    if not host:
        raise FtwError("host 不能为空", hint="ftflow remote add <alias> --host <host>")
    if not 1 <= port <= 65535:
        raise FtwError(f"端口非法：{port}", hint="端口范围 1–65535")
    data = _read(root)
    if alias in data:
        raise FtwError(f"远程目标已存在：{alias}", hint="先 ftflow remote remove，或换个别名")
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
        raise FtwError(f"远程目标不存在：{alias}", hint="ftflow remote list 查看已有目标")
    return data[alias]


def remove_remote(root: Path, alias: str) -> None:
    data = _read(root)
    if alias not in data:
        raise FtwError(f"远程目标不存在：{alias}", hint="ftflow remote list 查看已有目标")
    del data[alias]
    _write(root, data)


def _ssh_options() -> list[str]:
    """ssh/scp 共用的选项，顺序固定，便于逐条断言。"""
    argv: list[str] = []
    for option in SSH_OPTIONS:
        argv += ["-o", option]
    return argv


def ssh_argv(target: dict[str, Any], remote_command: str) -> list[str]:
    """ssh 的 argv；用户输入只进参数，不进 shell 串。"""
    argv = ["ssh", *_ssh_options(), "-p", str(target["port"])]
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


def _failure_code(detail: str) -> int:
    """区分「连不上」与「指纹不对」：后者按 PRD 给 18。"""
    lowered = detail.lower()
    if any(marker in lowered for marker in HOST_KEY_MARKERS):
        return EXIT_REMOTE_VERIFY
    return EXIT_REMOTE_UNREACHABLE


def _failure_message(host: str, detail: str, code: int) -> str:
    if code == EXIT_REMOTE_VERIFY:
        return f"主机指纹校验失败：{host}：{detail}"
    return f"连不上 {host}：{detail}"


def _failure_hint(code: int) -> str:
    if code == EXIT_REMOTE_VERIFY:
        return "确认主机指纹后再连（指纹确认流程尚未实现，见 PRD US-DEPLOY-001）"
    return "确认远端 sshd 已开、公钥已进 authorized_keys；本机 macOS 可开「远程登录」"


def probe(root: Path, alias: str) -> dict[str, Any]:
    """一次 ssh 往返拿到内核、Python、GPU 工具与远端 agent 目录是否存在。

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
    parts = completed.stdout.strip().split("|")
    if len(parts) != 4:
        raise FtwError(
            f"探测输出异常：{completed.stdout.strip()[:80]}",
            hint="远端 shell 不是 POSIX",
        )
    system, python, gpu, agent = parts
    return {
        "alias": alias,
        "host": target["host"],
        "system": system,
        "python": python,
        "gpu": gpu if gpu != "none" else None,
        "agent_dir_exists": agent == "yes",
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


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
    mkdir = shlex.join(ssh_argv(target, f"mkdir -p {AGENT_DIR}/src {AGENT_DIR}/bin"))
    scp = shlex.join(scp_argv(target, package, f"{AGENT_DIR_SFTP}/src/"))
    return [mkdir, scp]
