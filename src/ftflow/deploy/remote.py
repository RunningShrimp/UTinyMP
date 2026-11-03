"""远程目标：SSH 通道、连通性探测与 agent 安装检查（M5）。

不做容器模拟：远端就是一台能 ssh 的机器（本机开 Remote Login 也算）。
所有命令走 ssh 的 BatchMode，绝不交互式要密码；失败即报错，不自动重试。
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from ftflow.core.errors import FtwError

STATE_DIR = "state"
REMOTES_FILE = "remotes.json"
CONNECT_TIMEOUT = 8
DEFAULT_PORT = 22
DEFAULT_USER = "root"
PROBE_TIMEOUT = 20
AGENT_DIR = "$HOME/.ftflow/agent"
AGENT_MARKER = "agent=yes"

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
    path = _path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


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


def ssh_argv(target: dict[str, Any], remote_command: str) -> list[str]:
    argv = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"ConnectTimeout={CONNECT_TIMEOUT}",
        "-p", str(target["port"]),
    ]
    if target.get("key"):
        argv += ["-i", target["key"]]
    destination = f"{target['user']}@{target['host']}"
    argv += [destination, remote_command]
    return argv


def _run(argv: list[str], timeout: int = PROBE_TIMEOUT) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError as exc:
        raise FtwError("本机没有 ssh 命令", hint="安装 OpenSSH 客户端") from exc
    except subprocess.TimeoutExpired as exc:
        raise FtwError(f"ssh 超时（>{timeout}s）：{argv[-2]}", hint="检查网络与 sshd") from exc


def probe(root: Path, alias: str) -> dict[str, Any]:
    """一次 ssh 往返拿到内核、Python、GPU 工具、agent 是否已装。"""
    target = get_remote(root, alias)
    completed = _run(ssh_argv(target, PROBE_SCRIPT))
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "").strip().splitlines()
        detail = message[-1] if message else f"exit={completed.returncode}"
        raise FtwError(
            f"连不上 {target['host']}：{detail}",
            hint="确认远端 sshd 已开、公钥已进 authorized_keys；本机 macOS 可开「远程登录」",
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
        "agent": agent == "yes",
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def install_plan(target: dict[str, Any], source_dir: Path) -> list[str]:
    """agent 安装：建目录 + 只读拷贝 src 与 pyproject；不装依赖、不改远端环境。"""
    remote = f"{target['user']}@{target['host']}"
    ssh_base = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={CONNECT_TIMEOUT}",
                "-p", str(target["port"])]
    if target.get("key"):
        ssh_base += ["-i", target["key"]]
    mkdir = shlex.join(ssh_base + [remote, f"mkdir -p {AGENT_DIR}/src {AGENT_DIR}/bin"])
    scp = ["scp", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={CONNECT_TIMEOUT}",
           "-P", str(target["port"])]
    if target.get("key"):
        scp += ["-i", target["key"]]
    scp += ["-r", str(source_dir / "src" / "ftflow"), f"{remote}:{AGENT_DIR}/src/"]
    return [mkdir, shlex.join(scp)]
