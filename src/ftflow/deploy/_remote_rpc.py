"""远端 agent HTTP-over-SSH RPC、健康探针、查询串校验与启停/切换/回滚原语。"""

from __future__ import annotations

import json
import re
import shlex
import time
from dataclasses import dataclass
from typing import Any

from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONCURRENT, EXIT_CONFIG, FtwError
from ftflow.deploy._remote_probe import (
    AGENT_LAUNCHER,
    AGENT_ROOT,
    LINGER_PROBE,
    MIN_DISK_KB,
    PREFLIGHT_SCRIPT,
    PYTHON_DETECT_SCRIPT,
    START_TIMEOUT,
    SYSTEMD_PROBE,
    UNIT_NAME,
    UNIT_PATH,
    _parse_preflight,
    systemd_unit,
)
from ftflow.deploy._remote_ssh import (
    DEFAULT_SSH_HOOKS,
    EXIT_ENV_PRECHECK,
    EXIT_REMOTE_UNREACHABLE,
    EXIT_REMOTE_VERIFY,
    MAX_PORT,
    MIN_PORT,
    SshHooks,
    _failure_code,
    _failure_hint,
    _is_plain_int,
    _quote_remote_path,
    _remote_call,
    ssh_argv,
)

AGENT_TOKEN_PATH = "~/.ftflow/agent/agent.token"
AGENT_TIMEOUT = 30
AGENT_HTTP_TIMEOUT = 15
POLL_INTERVAL_S = 5.0

_ALLOWED_AGENT_QUERY_KEYS = frozenset(
    {"tail", "offset", "log_offset", "vram_offset", "max_bytes"}
)
_QUERY_INT_RE = re.compile(r"^[0-9]{1,9}$")


@dataclass(frozen=True)
class AgentRequest:
    """远端 agent HTTP 请求参数（保持 send_agent_request 参数 <= 5）。"""

    method: str
    path: str
    payload: dict[str, Any] | None = None
    timeout: int = AGENT_TIMEOUT


def _parse_json(output: str, action: str) -> dict[str, Any]:
    try:
        payload = json.loads(output.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise FtwError(
            f"{action}输出不是 JSON：{output.strip()[:80]}",
            code=EXIT_REMOTE_VERIFY,
        ) from exc
    if not isinstance(payload, dict):
        raise FtwError(f"{action}输出不是对象：{output.strip()[:80]}", code=EXIT_REMOTE_VERIFY)
    return payload


def _health_ok(
    target: dict[str, Any],
    python_path: str,
    port: int,
    *,
    hooks: SshHooks = DEFAULT_SSH_HOOKS,
) -> bool:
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
    cmd = f"{shlex.quote(python_path)} -c {shlex.quote(code)} {int(port)}"
    completed = hooks.run(ssh_argv(target, cmd, known_hosts_fn=hooks.known_hosts_path))
    if completed.returncode != 0:
        return False
    try:
        return bool(json.loads(completed.stdout).get("ok"))
    except ValueError:
        return False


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


def send_agent_request(
    target: dict[str, Any],
    request: AgentRequest,
    *,
    hooks: SshHooks = DEFAULT_SSH_HOOKS,
) -> dict[str, Any]:
    """经 ssh 调远端 agent 的 HTTP 接口。"""
    port = _validate_agent_call_args(target, request.path)
    body = (
        json.dumps(request.payload, ensure_ascii=False).encode("utf-8")
        if request.payload is not None
        else None
    )
    http_timeout = min(AGENT_HTTP_TIMEOUT, max(1, int(request.timeout) - 2))
    script = _build_agent_call_script(
        port, request.method, request.path, body, timeout=http_timeout
    )
    python = str(target.get("python") or "python3")
    argv = ssh_argv(
        target,
        f"{shlex.quote(python)} -c {shlex.quote(script)}",
        known_hosts_fn=hooks.known_hosts_path,
    )
    completed = hooks.run(argv, timeout=request.timeout)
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


# ---------------------------------------------------------------------------
# 远端 agent 部署选项、启停、systemd 单元安装与原子切换/回滚原语
# ---------------------------------------------------------------------------

_LEGACY_DEPLOY_KEYS = frozenset(
    {"python", "port", "force", "unit", "confirm_with_running_jobs"}
)
_VALID_DEPLOY_UNITS = frozenset({"auto", "systemd", "nohup"})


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


def _check_preflight_disk(
    target: dict[str, Any], *, hooks: SshHooks = DEFAULT_SSH_HOOKS
) -> dict[str, Any]:
    preflight = _parse_preflight(_remote_call(target, PREFLIGHT_SCRIPT, hooks=hooks).stdout)
    if preflight["disk_kb"] < MIN_DISK_KB:
        raise FtwError(
            f"远端磁盘不足：{preflight['disk_kb'] // 1024} MiB 可用，"
            f"至少需要 {MIN_DISK_KB // 1024} MiB",
            code=EXIT_ENV_PRECHECK,
            hint="清理 $HOME 或换一台机器",
        )
    return preflight


@dataclass
class _RollbackContext:
    mode: str
    previous: dict[str, Any]
    swapped: bool = False
    unit_written: bool = False
    new_pid: str = ""


def _parse_positive_pid(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value if value > 0 else None
    if isinstance(value, str) and value.isascii() and value.isdigit():
        parsed = int(value)
        return parsed if parsed > 0 else None
    return None


def _unit_mode(
    target: dict[str, Any],
    requested: str,
    current: dict[str, Any] | None = None,
    *,
    hooks: SshHooks = DEFAULT_SSH_HOOKS,
) -> str:
    """auto：systemd 可用且开了 linger 才用 unit，否则退回 nohup。"""
    if requested in {"systemd", "nohup"}:
        return requested
    if current and current.get("unit") == "systemd":
        return "systemd"
    if _remote_call(target, SYSTEMD_PROBE, hooks=hooks).stdout.strip() != "yes":
        return "nohup"
    linger = _remote_call(target, LINGER_PROBE, hooks=hooks).stdout.strip().lower()
    return "systemd" if linger == "yes" else "nohup"


def _free_port(
    target: dict[str, Any], python_path: str, *, hooks: SshHooks = DEFAULT_SSH_HOOKS
) -> int:
    code = (
        'import socket;s=socket.socket();s.bind(("127.0.0.1",0));'
        "print(s.getsockname()[1])"
    )
    cmd = f"{shlex.quote(python_path)} -c {shlex.quote(code)}"
    out = _remote_call(target, cmd, hooks=hooks).stdout.strip()
    if not out.isdigit():
        raise FtwError(f"拿不到空闲端口：{out[:60]}", code=EXIT_ENV_PRECHECK)
    return int(out)


def _install_unit(
    target: dict[str, Any],
    python_path: str,
    port: int,
    *,
    hooks: SshHooks = DEFAULT_SSH_HOOKS,
) -> None:
    unit = systemd_unit(python_path, port)
    unit_dir = _quote_remote_path("$HOME/.config/systemd/user")
    unit_path = _quote_remote_path(UNIT_PATH)
    _remote_call(
        target,
        f"mkdir -p {unit_dir} && printf '%s' {shlex.quote(unit)} > {unit_path}",
        timeout=START_TIMEOUT,
        hooks=hooks,
    )
    _remote_call(target, "systemctl --user daemon-reload", timeout=START_TIMEOUT, hooks=hooks)
    _remote_call(
        target, f"systemctl --user enable --now {UNIT_NAME}", timeout=START_TIMEOUT, hooks=hooks
    )


def _resolve_python(
    target: dict[str, Any],
    requested: str | None,
    *,
    hooks: SshHooks = DEFAULT_SSH_HOOKS,
) -> str:
    if requested:
        probe_cmd = f"{shlex.quote(requested)} -c 'import sys;print(sys.version)'"
        completed = hooks.run(ssh_argv(target, probe_cmd, known_hosts_fn=hooks.known_hosts_path))
        if completed.returncode != 0:
            raise FtwError(
                f"远端 python 不可用：{requested}",
                code=EXIT_ENV_PRECHECK,
                hint="确认路径存在，或去掉 --python 让平台自动探测",
            )
        return requested
    completed = _remote_call(target, PYTHON_DETECT_SCRIPT, hooks=hooks)
    line = completed.stdout.strip()
    if line == "none" or "|" not in line:
        raise FtwError(
            "远端没有 Python 3.11+",
            code=EXIT_ENV_PRECHECK,
            hint="远端装 python3.12，或用 ftflow target deploy <alias> "
                 "--python /path/to/python3.12",
        )
    return line.split("|", 1)[0]


def _cleanup_staging(target: dict[str, Any], *, hooks: SshHooks = DEFAULT_SSH_HOOKS) -> None:
    argv = ssh_argv(
        target,
        f'rm -rf "{AGENT_ROOT}/src.new" "{AGENT_LAUNCHER}.new"',
        known_hosts_fn=hooks.known_hosts_path,
    )
    hooks.run(argv)


def _wait_stopped(
    target: dict[str, Any], attempts: int = 20, *, hooks: SshHooks = DEFAULT_SSH_HOOKS
) -> None:
    for _ in range(attempts):
        argv = ssh_argv(
            target, f"{AGENT_LAUNCHER} --status", known_hosts_fn=hooks.known_hosts_path
        )
        completed = hooks.run(argv)
        if completed.returncode != 0:
            return
        try:
            if not json.loads(completed.stdout.strip().splitlines()[-1]).get("running"):
                return
        except (ValueError, IndexError):
            return
        time.sleep(0.25)


def _backup_and_swap_agent(
    target: dict[str, Any], mode: str, *, hooks: SshHooks = DEFAULT_SSH_HOOKS
) -> None:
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
    _remote_call(target, " && ".join(parts), timeout=START_TIMEOUT, hooks=hooks)


def _start_agent(
    target: dict[str, Any],
    python_path: str,
    mode: str,
    port: int,
    *,
    hooks: SshHooks = DEFAULT_SSH_HOOKS,
) -> str:
    if mode == "systemd":
        _install_unit(target, python_path, port, hooks=hooks)
        main_pid = _remote_call(
            target,
            f"systemctl --user show -p MainPID --value {UNIT_NAME}",
            timeout=START_TIMEOUT,
            hooks=hooks,
        ).stdout.strip()
        return main_pid if main_pid.isascii() and main_pid.isdigit() and int(main_pid) > 0 else ""
    started = _remote_call(
        target,
        f"nohup {AGENT_LAUNCHER} --serve --port {port} >> {AGENT_ROOT}/agent.log 2>&1 & echo $!",
        timeout=START_TIMEOUT,
        hooks=hooks,
    ).stdout.strip().splitlines()
    return started[-1] if started else ""


def _stop_new_agent(
    target: dict[str, Any], rb: _RollbackContext, *, hooks: SshHooks = DEFAULT_SSH_HOOKS
) -> bool:
    if rb.mode == "systemd":
        cmd = f"systemctl --user stop {UNIT_NAME} 2>/dev/null || true"
        if rb.previous.get("unit") != "systemd":
            cmd += f"; systemctl --user disable {UNIT_NAME} 2>/dev/null || true"
        ok = (
            hooks.run(
                ssh_argv(target, cmd, known_hosts_fn=hooks.known_hosts_path),
                timeout=START_TIMEOUT,
            ).returncode
            == 0
        )
        _wait_stopped(target, hooks=hooks)
        return ok
    if rb.new_pid.isascii() and rb.new_pid.isdigit() and int(rb.new_pid) > 0:
        kill_cmd = f"kill {int(rb.new_pid)} 2>/dev/null || true"
        ok = (
            hooks.run(
                ssh_argv(target, kill_cmd, known_hosts_fn=hooks.known_hosts_path),
                timeout=START_TIMEOUT,
            ).returncode
            == 0
        )
        _wait_stopped(target, hooks=hooks)
        return ok
    return True


def _restore_agent_files(
    target: dict[str, Any], rb: _RollbackContext, *, hooks: SshHooks = DEFAULT_SSH_HOOKS
) -> bool:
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
    argv = ssh_argv(target, " && ".join(parts), known_hosts_fn=hooks.known_hosts_path)
    return hooks.run(argv, timeout=START_TIMEOUT).returncode == 0


def _restart_previous_agent(
    target: dict[str, Any], previous: dict[str, Any], *, hooks: SshHooks = DEFAULT_SSH_HOOKS
) -> bool:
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
    argv = ssh_argv(target, cmd, known_hosts_fn=hooks.known_hosts_path)
    return hooks.run(argv, timeout=START_TIMEOUT).returncode == 0
