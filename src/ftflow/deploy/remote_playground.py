"""远端 GPU Playground SSH 隧道代理（REQ-EVAL-103）。

在远端 agent 上以 ``exclusive_gpu=True`` 拉起 ``serve/app.py``（仅绑远端回环 127.0.0.1），
并在本机建立 ``ssh -N -L 127.0.0.1:{local_port}:127.0.0.1:{remote_port}`` 隧道。
控制面 Playground API 的 ``/health``、``/compare``、``/compare/stream`` 与停止逻辑
均只经本机回环访问。

安全约定：
- 全程使用 list argv（zero shell interpolation），禁用 ``ControlMaster`` 以便 PID 终止干净生效。
- 隧道启动失败或立即退出时立即尝试 ``POST /jobs/{id}/stop``，避免遗留远端孤儿 GPU 进程。
- 元数据落盘于 ``state/playground_remote/<job_id>.json``（原子写入 + 拒符号链接链 + 0600）。
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from ftflow.core import fs, jobs, paths, runner
from ftflow.core.errors import EXIT_CONFIG, EXIT_REMOTE_UNREACHABLE, FtwError
from ftflow.deploy import _remote_ssh as _ssh
from ftflow.deploy import _remote_venv, remote

PLAYGROUND_REMOTE_DIR = "state/playground_remote"
TUNNEL_STARTUP_WAIT_S = 0.15
TUNNEL_STOP_WAIT_S = 2.0
TUNNEL_KILL_POLL_S = 0.05
MAX_STDERR_BYTES = 4096
MIN_IDLE_TIMEOUT_S = 1
MAX_IDLE_TIMEOUT_S = 7200
TERMINAL_REMOTE_STATUSES = frozenset({"succeeded", "failed", "cancelled", "stopped"})
TARGET_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

_TUNNEL_LOCK = threading.Lock()
_TUNNELS: dict[str, Any] = {}
logger = logging.getLogger("ftflow.deploy.remote_playground")


@dataclass(frozen=True)
class RemotePlaygroundOptions:
    """远端 Playground 启动配置（保持 start_remote_playground 参数 ≤5）。"""

    target_alias: str
    adapter_path: str | None = None
    idle_timeout_s: int = 900
    local_port: int = 0
    remote_port: int = 0


@dataclass(frozen=True)
class TunnelHooks:
    """可注入回调集合，便于离线单测完全隔离真实 SSH 与子进程。"""

    popen_fn: Callable[..., Any] | None = None
    agent_call_fn: Callable[..., dict[str, Any]] | None = None
    free_port_fn: Callable[[dict[str, Any], str], int] | None = None
    sync_fn: Callable[..., list[str]] | None = None
    ensure_host_key_fn: Callable[..., str] | None = None
    get_remote_fn: Callable[[Path, str], dict[str, Any]] | None = None
    known_hosts_fn: Callable[[], Path] | None = None
    pid_alive_fn: Callable[[int], bool] | None = None
    kill_pid_fn: Callable[[int], None] | None = None
    sleep_fn: Callable[[float], None] | None = None


@dataclass(frozen=True)
class _ResolvedHooks:
    popen_fn: Callable[..., Any]
    agent_call_fn: Callable[..., dict[str, Any]]
    free_port_fn: Callable[[dict[str, Any], str], int]
    sync_fn: Callable[..., list[str]]
    ensure_host_key_fn: Callable[..., str] | None
    get_remote_fn: Callable[[Path, str], dict[str, Any]]
    known_hosts_fn: Callable[[], Path]
    pid_alive_fn: Callable[[int], bool]
    kill_pid_fn: Callable[[int], None]
    sleep_fn: Callable[[float], None]


@dataclass(frozen=True)
class _LaunchContext:
    target: dict[str, Any]
    alias: str
    job_id: str
    remote_job_id: str
    local_port: int
    remote_port: int
    adapter_path: str | None
    idle_timeout_s: int
    model_source: str = "modelscope"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _default_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _default_kill_pid(pid: int) -> None:
    if pid <= 0:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    deadline = time.monotonic() + TUNNEL_STOP_WAIT_S
    while time.monotonic() < deadline:
        if not _default_pid_alive(pid):
            return
        time.sleep(TUNNEL_KILL_POLL_S)
    with suppress(ProcessLookupError, PermissionError, OSError):
        os.kill(pid, signal.SIGKILL)


def _resolve_hooks(hooks: TunnelHooks | None) -> _ResolvedHooks:
    src = hooks or TunnelHooks()
    return _ResolvedHooks(
        popen_fn=src.popen_fn or subprocess.Popen,
        agent_call_fn=src.agent_call_fn or remote.agent_call,
        free_port_fn=src.free_port_fn or remote._free_port,
        sync_fn=src.sync_fn or remote.sync_project,
        ensure_host_key_fn=src.ensure_host_key_fn,
        get_remote_fn=src.get_remote_fn or remote.get_remote,
        known_hosts_fn=src.known_hosts_fn or remote._known_hosts_path,
        pid_alive_fn=src.pid_alive_fn or _default_pid_alive,
        kill_pid_fn=src.kill_pid_fn or _default_kill_pid,
        sleep_fn=src.sleep_fn or time.sleep,
    )


def validate_alias(alias: str) -> str:
    """校验远端目标别名：仅允许字母数字开头及 ``._-``，长度 1–64。"""
    if not isinstance(alias, str) or not TARGET_ALIAS_RE.fullmatch(alias):
        raise FtwError(
            f"远程目标别名非法：{alias!r}",
            code=EXIT_CONFIG,
            hint="别名仅允许字母数字开头，后接字母数字._-，长度 1–64",
        )
    return alias


def validate_port(port: int, *, label: str = "port", allow_zero: bool = False) -> int:
    """校验 TCP 端口号：拒绝 bool 与越界值。"""
    if not _ssh._is_plain_int(port):
        raise FtwError(f"{label} 非法：{port!r}", code=EXIT_CONFIG, hint="端口范围 1–65535")
    if allow_zero and port == 0:
        return 0
    if not remote.MIN_PORT <= port <= remote.MAX_PORT:
        raise FtwError(f"{label} 越界：{port}", code=EXIT_CONFIG, hint="端口范围 1–65535")
    return port


def _validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not job_id or job_id in {".", ".."}:
        raise FtwError(f"任务 id 非法：{job_id!r}", code=EXIT_CONFIG)
    if not remote.JOB_ID_RE.fullmatch(job_id):
        raise FtwError(f"任务 id 非法：{job_id!r}", code=EXIT_CONFIG)
    return job_id


def _normalize_adapter(adapter_path: str | None) -> str | None:
    if adapter_path is None:
        return None
    cleaned = adapter_path.strip()
    if not cleaned:
        return None
    if "\x00" in cleaned or cleaned.startswith("-"):
        raise FtwError(f"adapter 路径非法：{cleaned!r}", code=EXIT_CONFIG)
    rel = PurePosixPath(cleaned.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise FtwError(f"adapter 路径越界：{cleaned!r}", code=EXIT_CONFIG)
    normalized = rel.as_posix().rstrip("/")
    return normalized if normalized and normalized != "." else None


def _meta_path(root: Path, job_id: str) -> Path:
    safe_id = _validate_job_id(job_id)
    path = root / PLAYGROUND_REMOTE_DIR / f"{safe_id}.json"
    paths.assert_no_symlink_chain(path, root)
    return path


def _unlink_meta(root: Path, job_id: str) -> None:
    with suppress(FtwError, OSError):
        _meta_path(root, job_id).unlink(missing_ok=True)


def _pick_local_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((runner.SERVE_HOST, 0))
        return int(sock.getsockname()[1])


def _validate_target_for_tunnel(target: dict[str, Any]) -> tuple[str, str, int, str | None]:
    host = str(target.get("host") or "")
    user = str(target.get("user") or "")
    raw_key = target.get("key")
    if raw_key is not None and not isinstance(raw_key, str):
        raise FtwError(f"key 路径非法：{raw_key!r}", code=EXIT_CONFIG)
    key = raw_key if raw_key else None
    _ssh._validate_remote_fields(host, user, key)
    raw_port = target.get("port", _ssh.DEFAULT_PORT)
    ssh_port = validate_port(raw_port, label="ssh_port")
    return host, user, ssh_port, key


def build_tunnel_argv(
    target: dict[str, Any],
    local_port: int,
    remote_port: int,
    *,
    known_hosts_fn: Callable[[], Path] | None = None,
) -> list[str]:
    """构造无复用、失败即退的 ``ssh -N -L`` 隧道参数列表（禁止 shell 字符串拼接）。"""
    lport = validate_port(local_port, label="local_port")
    rport = validate_port(remote_port, label="remote_port")
    host, user, ssh_port, key = _validate_target_for_tunnel(target)
    kh_path = known_hosts_fn() if known_hosts_fn is not None else remote._known_hosts_path()
    kh_text = str(kh_path)
    if _ssh._has_control_chars(kh_text):
        raise FtwError(f"known_hosts 路径非法：{kh_text!r}", code=EXIT_CONFIG)
    argv: list[str] = ["ssh", "-N"]
    for option in _ssh.SSH_OPTIONS:
        argv.extend(["-o", option])
    # 显式关闭 ControlMaster/ControlPersist，确保终止本地隧道 PID 会立即释放端口转发。
    argv.extend([
        "-o", "ExitOnForwardFailure=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", f"UserKnownHostsFile={kh_text}",
        "-o", "ControlMaster=no",
        "-o", "ControlPath=none",
        "-L", f"127.0.0.1:{lport}:127.0.0.1:{rport}",
        "-p", str(ssh_port),
    ])
    if key is not None:
        argv.extend(["-i", key])
    argv.extend(["--", f"{user}@{host}"])
    return argv


def _read_proc_stderr(proc: Any) -> str:
    stream = getattr(proc, "stderr", None)
    if stream is None:
        return ""
    try:
        raw = stream.read(MAX_STDERR_BYTES)
    except Exception:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace").strip()
    return raw.strip() if isinstance(raw, str) else ""


def _close_proc_stderr(proc: Any) -> None:
    stream = getattr(proc, "stderr", None)
    if stream is not None:
        with suppress(Exception):
            stream.close()


def _terminate_handle(proc: Any) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=TUNNEL_STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                with suppress(subprocess.TimeoutExpired, Exception):
                    proc.wait(timeout=TUNNEL_STOP_WAIT_S)
    except Exception as exc:
        logger.warning("终止 SSH 隧道子进程异常：%s", exc)
    finally:
        _close_proc_stderr(proc)


def _best_effort_stop_remote(
    target: dict[str, Any], remote_job_id: str, hooks: _ResolvedHooks
) -> None:
    try:
        hooks.agent_call_fn(target, "POST", f"/jobs/{remote_job_id}/stop", {})
    except (FtwError, OSError) as exc:
        logger.warning("回滚停止远端试聊任务失败（%s）：%s", remote_job_id, exc)


def _open_tunnel_raw(tunnel_argv: list[str], hooks: _ResolvedHooks) -> Any:
    try:
        proc = hooks.popen_fn(
            tunnel_argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise FtwError(
            f"启动 SSH 隧道失败：{exc}",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="确认本机已安装 OpenSSH 客户端且远端 sshd 可达",
        ) from exc
    try:
        hooks.sleep_fn(TUNNEL_STARTUP_WAIT_S)
        exit_code = proc.poll()
    except BaseException:
        _terminate_handle(proc)
        raise
    if exit_code is not None:
        detail = _read_proc_stderr(proc)[:200] or f"exit={exit_code}"
        _close_proc_stderr(proc)
        raise FtwError(
            f"SSH 隧道启动后立即退出（exit {exit_code}）：{detail}",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="确认本机与远端端口未冲突、免密 SSH 正常且主机指纹未变化",
        )
    return proc


def _validate_options(opts: RemotePlaygroundOptions) -> tuple[str, str | None, int]:
    alias = validate_alias(opts.target_alias)
    adapter = _normalize_adapter(opts.adapter_path)
    if not _ssh._is_plain_int(opts.idle_timeout_s):
        raise FtwError(f"idle_timeout_s 非法：{opts.idle_timeout_s!r}", code=EXIT_CONFIG)
    if not MIN_IDLE_TIMEOUT_S <= opts.idle_timeout_s <= MAX_IDLE_TIMEOUT_S:
        raise FtwError(
            f"idle_timeout_s 超出范围（{MIN_IDLE_TIMEOUT_S}–{MAX_IDLE_TIMEOUT_S}）："
            f"{opts.idle_timeout_s}",
            code=EXIT_CONFIG,
        )
    validate_port(opts.local_port, label="local_port", allow_zero=True)
    validate_port(opts.remote_port, label="remote_port", allow_zero=True)
    return alias, adapter, opts.idle_timeout_s


def _project_runtime_meta(proj_dir: Path) -> tuple[str, str | None]:
    """安全读取 project.yaml 的 model.source 与首步 training backend，异常回退默认值。"""
    spec_path = proj_dir / "project.yaml"
    try:
        paths.assert_no_symlink_chain(spec_path, proj_dir)
        if not spec_path.is_file():
            return "modelscope", None
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    except (FtwError, OSError, yaml.YAMLError):
        return "modelscope", None
    if not isinstance(raw, dict):
        return "modelscope", None
    model = raw.get("model")
    source = (
        str(model.get("source") or "").strip() or "modelscope"
        if isinstance(model, dict)
        else "modelscope"
    )
    training = raw.get("training")
    steps = training.get("steps") if isinstance(training, dict) else None
    backend: str | None = None
    if isinstance(steps, list) and steps and isinstance(steps[0], dict):
        raw_backend = str(steps[0].get("backend") or "").strip()
        backend = raw_backend or None
    return source, backend


def _project_model_source(proj_dir: Path) -> str:
    """安全读取 project.yaml 的 model.source，缺失/空白/不可读回退 modelscope。"""
    model_source, _backend = _project_runtime_meta(proj_dir)
    return model_source


def _build_remote_spec(
    job_id: str, python_path: str, remote_port: int, ctx: _LaunchContext
) -> dict[str, Any]:
    serve_argv = [
        python_path,
        "serve/app.py",
        "--host",
        "127.0.0.1",
        "--port",
        str(remote_port),
        "--idle-timeout",
        str(ctx.idle_timeout_s),
    ]
    if ctx.adapter_path:
        serve_argv.extend(["--adapter", ctx.adapter_path])
    env: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
    if "/" in python_path or os.sep in python_path:
        env["PATH_PREFIX"] = PurePosixPath(python_path).parent.as_posix()
    if ctx.model_source == "modelscope":
        env["USE_MODELSCOPE_HUB"] = "1"
    return {
        "id": job_id,
        "kind": "serve",
        "workdir": remote.remote_run_dir_sftp(job_id),
        "command": serve_argv,
        "exclusive_gpu": True,
        "env": env,
    }


def _session_meta_and_cmd(
    ctx: _LaunchContext, proc: Any
) -> tuple[dict[str, Any], list[str]]:
    raw_pid = getattr(proc, "pid", None)
    tunnel_pid = (
        raw_pid
        if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0
        else None
    )
    meta: dict[str, Any] = {
        "target": ctx.alias,
        "remote_job_id": ctx.remote_job_id,
        "remote_port": ctx.remote_port,
        "local_port": ctx.local_port,
        "tunnel_pid": tunnel_pid,
        "adapter_path": ctx.adapter_path,
        "idle_timeout_s": ctx.idle_timeout_s,
        "created_at": _now_iso(),
    }
    cmd_parts = [
        "ssh-tunnel",
        f"{ctx.alias}:{ctx.remote_port}",
        "->",
        f"127.0.0.1:{ctx.local_port}",
        "--port",
        str(ctx.local_port),
        "--idle-timeout",
        str(ctx.idle_timeout_s),
    ]
    if ctx.adapter_path:
        cmd_parts.extend(["--adapter", ctx.adapter_path])
    return meta, cmd_parts


def _persist_local_session(
    root: Path, name: str, ctx: _LaunchContext, proc: Any
) -> tuple[jobs.Job, dict[str, Any]]:
    meta, cmd_parts = _session_meta_and_cmd(ctx, proc)
    job_created = False
    try:
        jobs.create_job(
            root,
            ctx.job_id,
            name,
            runner.KIND_SERVE,
            " ".join(cmd_parts),
            f"state/logs/{ctx.job_id}.log",
            argv=cmd_parts,
            port=ctx.local_port,
        )
        job_created = True
        jobs.mark_running(
            root, ctx.job_id, actor=jobs.ACTOR_SYSTEM, reason=f"远端试聊启动（{ctx.alias}）"
        )
        fs.atomic_write_json(_meta_path(root, ctx.job_id), meta, mode=0o600)
        with _TUNNEL_LOCK:
            _TUNNELS[ctx.job_id] = proc
        return jobs.get_job(root, ctx.job_id), meta
    except BaseException:
        with _TUNNEL_LOCK:
            _TUNNELS.pop(ctx.job_id, None)
        _unlink_meta(root, ctx.job_id)
        if job_created:
            with suppress(FtwError, OSError):
                jobs.cancel(
                    root,
                    ctx.job_id,
                    "本地元数据持久化失败，已回滚远端试聊",
                    actor=jobs.ACTOR_SYSTEM,
                )
        raise


def _dispatch_remote_serve(
    proj_dir: Path, draft_ctx: _LaunchContext, python_path: str, hooks: _ResolvedHooks
) -> str:
    extra: tuple[str, ...] = (draft_ctx.adapter_path,) if draft_ctx.adapter_path else ()
    hooks.sync_fn(draft_ctx.target, proj_dir, draft_ctx.job_id, extra=extra)
    spec = _build_remote_spec(draft_ctx.job_id, python_path, draft_ctx.remote_port, draft_ctx)
    # 远端 agent 强制 exclusive_gpu=True（R6），避免与同卡训练抢显存。
    created = hooks.agent_call_fn(draft_ctx.target, "POST", "/jobs", spec)
    raw_remote_id = created.get("id") if isinstance(created, dict) else None
    if not raw_remote_id:
        return draft_ctx.job_id
    try:
        return _validate_job_id(str(raw_remote_id))
    except BaseException:
        _best_effort_stop_remote(draft_ctx.target, draft_ctx.job_id, hooks)
        raise


def _resolve_target_and_ports(
    root: Path,
    alias: str,
    opts: RemotePlaygroundOptions,
    hooks: _ResolvedHooks,
    *,
    engine: str | None = None,
) -> tuple[dict[str, Any], str, int, int]:
    target = hooks.get_remote_fn(root, alias)
    if hooks.ensure_host_key_fn is not None:
        hooks.ensure_host_key_fn(target, accept_new=False)
    else:
        remote.ensure_host_key(root, alias, accept_new=False)
    python_path = _remote_venv.resolve_recorded_venv_python(target, engine=engine)
    local_port = opts.local_port or _pick_local_free_port()
    remote_port = opts.remote_port or validate_port(
        hooks.free_port_fn(target, python_path), label="remote_port"
    )
    return target, python_path, local_port, remote_port


def start_remote_playground(
    root: Path,
    name: str,
    proj_dir: Path,
    opts: RemotePlaygroundOptions,
    *,
    hooks: TunnelHooks | None = None,
) -> tuple[jobs.Job, dict[str, Any]]:
    """同步工程并在远端 GPU 独占启动 ``serve/app.py``，再拉起本机 SSH 端口转发隧道。"""
    alias, adapter_path, idle_timeout_s = _validate_options(opts)
    h = _resolve_hooks(hooks)
    model_source, training_backend = _project_runtime_meta(proj_dir)
    target, python_path, local_port, remote_port = _resolve_target_and_ports(
        root, alias, opts, h, engine=training_backend
    )
    # 先校验并构造隧道参数，确保参数非法时不向远端派发 GPU 任务。
    tunnel_argv = build_tunnel_argv(
        target, local_port, remote_port, known_hosts_fn=h.known_hosts_fn
    )
    job_id = jobs.next_id()
    draft_ctx = _LaunchContext(
        target, alias, job_id, job_id, local_port, remote_port,
        adapter_path, idle_timeout_s, model_source=model_source,
    )
    remote_job_id = _dispatch_remote_serve(proj_dir, draft_ctx, python_path, h)
    proc: Any = None
    try:
        ctx = _LaunchContext(
            target, alias, job_id, remote_job_id, local_port, remote_port,
            adapter_path, idle_timeout_s, model_source=model_source,
        )
        proc = _open_tunnel_raw(tunnel_argv, h)
        return _persist_local_session(root, name, ctx, proc)
    except BaseException:
        if proc is not None:
            _terminate_handle(proc)
        _best_effort_stop_remote(target, remote_job_id, h)
        raise


def read_remote_meta(root: Path, job_id: str) -> dict[str, Any] | None:
    """读取远端试聊元数据；不存在或损坏返回 ``None``，符号链接逃逸直接报错。"""
    path = _meta_path(root, job_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if not data.get("target") or not data.get("remote_job_id"):
        return None
    return data


def _is_tunnel_alive(job_id: str, tunnel_pid: Any, hooks: _ResolvedHooks) -> bool:
    with _TUNNEL_LOCK:
        proc = _TUNNELS.get(job_id)
    if proc is not None:
        return bool(proc.poll() is None)
    if _ssh._is_plain_int(tunnel_pid) and tunnel_pid > 0:
        return bool(hooks.pid_alive_fn(tunnel_pid))
    return False


def _stop_tunnel(job_id: str, tunnel_pid: Any, hooks: _ResolvedHooks) -> None:
    with _TUNNEL_LOCK:
        proc = _TUNNELS.pop(job_id, None)
    if proc is not None:
        _terminate_handle(proc)
        return
    if _ssh._is_plain_int(tunnel_pid) and tunnel_pid > 0 and hooks.pid_alive_fn(tunnel_pid):
        with suppress(OSError):
            hooks.kill_pid_fn(tunnel_pid)


def _terminal_exit_code(remote_status: str, remote_state: dict[str, Any] | None) -> int:
    if remote_status == "succeeded":
        return 0
    if isinstance(remote_state, dict):
        raw_code = remote_state.get("exit_code")
        if isinstance(raw_code, int) and not isinstance(raw_code, bool):
            return raw_code
    return 1


def reconcile_remote_playground(
    root: Path, job_id: str, *, hooks: TunnelHooks | None = None
) -> dict[str, Any] | None:
    """对账远端任务与本机 SSH 隧道状态；终态或隧道已断时回收本地资源并返回 ``None``。"""
    meta = read_remote_meta(root, job_id)
    if meta is None:
        return None
    h = _resolve_hooks(hooks)
    alias = str(meta["target"])
    remote_job_id = str(meta["remote_job_id"])
    tunnel_alive = _is_tunnel_alive(job_id, meta.get("tunnel_pid"), h)
    target: dict[str, Any] | None = None
    remote_state: dict[str, Any] | None = None
    try:
        target = h.get_remote_fn(root, alias)
        raw = h.agent_call_fn(target, "GET", f"/jobs/{remote_job_id}")
        remote_state = raw if isinstance(raw, dict) else None
    except (FtwError, OSError) as exc:
        # 单次网络抖动不误杀在跑试聊；仅在已知终态或本地隧道已死时收尾。
        logger.warning("查询远端试聊状态失败（%s/%s）：%s", alias, remote_job_id, exc)
    remote_status = str(remote_state.get("status") or "").lower() if remote_state else ""
    if remote_status in TERMINAL_REMOTE_STATUSES or not tunnel_alive:
        _stop_tunnel(job_id, meta.get("tunnel_pid"), h)
        if (
            not tunnel_alive
            and remote_status not in TERMINAL_REMOTE_STATUSES
            and target is not None
        ):
            # 隧道已断但远端仍持有 exclusive_gpu=True：清理元数据前先尽力停止远端任务。
            _best_effort_stop_remote(target, remote_job_id, h)
        exit_code = _terminal_exit_code(remote_status, remote_state)
        reason = (
            f"远端试聊已结束（status={remote_status}）"
            if remote_status in TERMINAL_REMOTE_STATUSES
            else "SSH 隧道已断开"
        )
        with suppress(FtwError):
            jobs.mark_finished(
                root, job_id, exit_code, actor=jobs.ACTOR_SYSTEM, reason=reason
            )
        _unlink_meta(root, job_id)
        return None
    return meta


def stop_remote_playground(
    root: Path, job_id: str, *, hooks: TunnelHooks | None = None
) -> bool:
    """尽力停止远端试聊任务、终止本机 SSH 隧道、置本地任务终态并清理元数据。"""
    meta = read_remote_meta(root, job_id)
    if meta is None:
        return False
    h = _resolve_hooks(hooks)
    alias = str(meta["target"])
    remote_job_id = str(meta["remote_job_id"])
    try:
        target = h.get_remote_fn(root, alias)
        h.agent_call_fn(target, "POST", f"/jobs/{remote_job_id}/stop", {})
    except (FtwError, OSError) as exc:
        logger.warning("停止远端试聊任务失败（%s/%s）：%s", alias, remote_job_id, exc)
    _stop_tunnel(job_id, meta.get("tunnel_pid"), h)
    with suppress(FtwError):
        jobs.cancel(root, job_id, "人工停止远端试聊", actor=jobs.ACTOR_HUMAN)
    _unlink_meta(root, job_id)
    return True
