"""远端常驻 agent：只绑 127.0.0.1，控制面经 ssh 远端命令访问（M5）。

只用标准库：远端机器上不需要装 pydantic、fastapi，一个 python3.11+ 解释器即可。
显存采样按文件路径加载 core/vram.py——它本身纯标准库，但包级 __init__ 的
重导出链会拉 pydantic（远端没有），按文件加载绕开那条链（§1.3 远端显存采样）。
除 /health 与状态查询外，还提供任务派发接口（US-DEPLOY-003）：
POST /jobs 起任务，GET /jobs[/<id>[/log|/manifest]] 查状态、日志与产物清单，
POST /jobs/<id>/stop 停任务。进程由 agent 拉起（独立进程组），状态落
state/jobs/<id>.json，日志落 state/jobs/<id>.log。
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib.util
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import ftflow

STATE_FILE = "agent.json"
TOKEN_FILE = "agent.token"
JOBS_DIR = "jobs"
# 日志尾巴上限：控制面只带最后一段回来，本地留个现场就够。
LOG_TAIL_LIMIT = 200_000
# POST 请求体上限：防止恶意或异常请求耗尽内存（SEC-04）。
MAX_BODY_BYTES = 1024 * 1024
# 停任务时先 SIGTERM 整个进程组，宽限到了再 SIGKILL。
STOP_GRACE_S = 10
# 任务 id 白名单：防止路径穿越进 state/jobs/ 之外（SEC-04）。
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# agent 进程自己拉起的任务：只有同一进程能拿到退出码。
_PROCS: dict[str, subprocess.Popen[bytes]] = {}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _state_path(state_dir: Path) -> Path:
    return state_dir / STATE_FILE


def _token_path(state_dir: Path) -> Path:
    return state_dir / TOKEN_FILE


def _write_token(state_dir: Path, token: str) -> Path:
    """原子写 agent.token 并收紧到 0600，绝不先落全局可读文件。"""
    state_dir.mkdir(parents=True, exist_ok=True)
    path = _token_path(state_dir)
    fd, tmp_name = tempfile.mkstemp(dir=state_dir, prefix=f".{TOKEN_FILE}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(token)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    os.chmod(path, 0o600)
    return path


def _validate_job_id(job_id: str) -> str:
    """校验任务 id 只含安全字符，拒绝路径穿越。"""
    if not job_id or job_id in {".", ".."} or not JOB_ID_RE.fullmatch(job_id):
        raise ValueError(f"非法任务 id：{job_id}")
    return job_id


def read_state(state_dir: Path) -> dict[str, Any]:
    path = _state_path(state_dir)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _write_state(state_dir: Path, payload: dict[str, Any]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    path = _state_path(state_dir)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def version_payload() -> dict[str, Any]:
    return {
        "version": ftflow.__version__,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "executable": sys.executable,
    }


def build_hash(root: Path) -> str:
    """装在盘上的 agent 代码指纹：文件清单 + 内容。

    版本号在开发周期里一直不变，只比版本号发现不了「代码变了但版本没变」，
    远端就会跑着旧 agent 还以为一切正常。控制面用同一个函数算本地那份，
    两边的值可以直接比。

    只算 agent 自己的子树：core 改动不该把远端 agent 拖着重启。
    """
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def status_payload(state_dir: Path) -> dict[str, Any]:
    state = read_state(state_dir)
    pid = int(state.get("pid", 0) or 0)
    running = _pid_alive(pid) and bool(state.get("port"))
    return {
        "running": running,
        "pid": pid if running else 0,
        "port": int(state.get("port", 0) or 0) if running else 0,
        "version": state.get("version") if running else None,
        "build": state.get("build") if running else None,
        "started_at": state.get("started_at") if running else None,
        "state_dir": str(state_dir),
    }


# ---------------------------------------------------------------------------
# 任务派发（US-DEPLOY-003）
# ---------------------------------------------------------------------------


def _wrapped_argv(job_id: str, state_dir: Path, command: list[str]) -> list[str]:
    """用一层 sh 包住命令：退出码落盘，agent 重启后仍读得到。

    子进程的退出码只有它的父进程拿得到；agent 挂了重启就拿不到了。
    """
    wrapper = '"$@"; code=$?; printf "%s" "$code" > "$0"; exit $code'
    return ["/bin/sh", "-c", wrapper, str(_exit_file(state_dir, job_id)), *command]


def _job_file(state_dir: Path, job_id: str) -> Path:
    safe_id = _validate_job_id(job_id)
    return state_dir / JOBS_DIR / f"{safe_id}.json"


def _log_file(state_dir: Path, job_id: str) -> Path:
    safe_id = _validate_job_id(job_id)
    return state_dir / JOBS_DIR / f"{safe_id}.log"


def _write_job(state_dir: Path, job_id: str, payload: dict[str, Any]) -> None:
    path = _job_file(state_dir, job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_job(state_dir: Path, job_id: str) -> dict[str, Any]:
    path = _job_file(state_dir, job_id)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _job_env(spec: dict[str, Any]) -> dict[str, str]:
    """任务环境：spec 的 env 覆盖 agent 的环境。

    PATH_PREFIX 给 PATH 加前缀：远端引擎常在独立 venv 里，
    控制面知道那个 venv 的 bin 目录，任务自己就找得到引擎。
    """
    env = {str(key): str(value) for key, value in (spec.get("env") or {}).items()}
    prefix = env.pop("PATH_PREFIX", "")
    if prefix:
        env["PATH"] = f"{prefix}{os.pathsep}{os.environ.get('PATH', '')}"
    return env


def _exit_file(state_dir: Path, job_id: str) -> Path:
    safe_id = _validate_job_id(job_id)
    return state_dir / JOBS_DIR / f"{safe_id}.exit"


_VRAM_MODULE: Any = None


def _vram_module() -> Any:
    """按文件路径加载 core/vram.py（缓存）：绕开 ftflow.core.__init__ 的
    pydantic 重导出链——远端只有解释器，包级 import 会 ModuleNotFoundError。
    """
    global _VRAM_MODULE
    if _VRAM_MODULE is None:
        path = Path(__file__).resolve().parents[1] / "core" / "vram.py"
        module_spec = importlib.util.spec_from_file_location("ftflow_agent_vram", path)
        if module_spec is None or module_spec.loader is None:
            raise RuntimeError(f"加载 vram 失败：{path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        _VRAM_MODULE = module
    return _VRAM_MODULE


def _watch_vram(process: subprocess.Popen[bytes], run_dir: Path) -> None:
    """远端任务的显存采样：agent 在宿主上，nvidia-smi 查的是真卡。

    复用平台 vram.sampler 的源码（按文件加载，采样口径、落盘格式与本地
    执行路径完全一致）；没有 nvidia-smi 时采样器自身 no-op，全程不落文件。
    容器里看不到宿主 pid，沿用整卡口径（core/vram.py 注释的取舍同样成立）。
    """
    with _vram_module().sampler(run_dir):
        while process.poll() is None:
            time.sleep(0.5)


def _read_exit_code(state_dir: Path, job_id: str) -> int | None:
    """任务的真实退出码：agent 重启后子进程没了，只能从落盘的文件读。"""
    path = _exit_file(state_dir, job_id)
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def start_job(state_dir: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """起一个任务：独立进程组，日志落盘，状态记在 jobs/<id>.json。"""
    job_id = str(spec.get("id") or "").strip()
    command = spec.get("command")
    if not job_id or not isinstance(command, list) or not command:
        raise ValueError("任务需要 id 与 command")
    _validate_job_id(job_id)
    workdir = Path(str(spec.get("workdir") or ".")).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **_job_env(spec)}
    log_path = _log_file(state_dir, job_id)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("wb")
    try:
        process = subprocess.Popen(
            _wrapped_argv(job_id, state_dir, [str(part) for part in command]),
            cwd=str(workdir),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    finally:
        handle.close()
    _PROCS[job_id] = process
    # GPU 任务的显存采样：spec 带 run_dir（相对 workdir）才起线程；
    # 路径越出 workdir 直接不采（spec 来自控制面，但仍按 §2.4 #4 校验）。
    run_relative = str(spec.get("run_dir") or "")
    run_dir = (workdir / run_relative).resolve() if run_relative else None
    if run_dir is not None and run_dir.is_relative_to(workdir.resolve()):
        threading.Thread(
            target=_watch_vram, args=(process, run_dir), daemon=True, name=f"vram-{job_id}"
        ).start()
    payload = {
        "id": job_id,
        "kind": str(spec.get("kind") or ""),
        "workdir": str(workdir),
        "command": [str(part) for part in command],
        "artifacts": [str(item) for item in (spec.get("artifacts") or [])],
        "pid": process.pid,
        "status": "running",
        "exit_code": None,
        "started_at": _now(),
        "finished_at": None,
    }
    _write_job(state_dir, job_id, payload)
    return payload


def job_status(state_dir: Path, job_id: str) -> dict[str, Any]:
    """任务状态：退出码只有 agent 自己拉起的任务才拿得到。"""
    payload = read_job(state_dir, job_id)
    if not payload:
        return {}
    process = _PROCS.get(job_id)
    if process is not None:
        code = process.poll()
        if code is None:
            payload["status"] = "running"
            payload["exit_code"] = None
        else:
            payload["status"] = "succeeded" if code == 0 else "failed"
            payload["exit_code"] = code
            payload["finished_at"] = payload.get("finished_at") or _now()
            _write_job(state_dir, job_id, payload)
        return payload
    # agent 重启过：进程还在就还在；退出了就按落盘的退出码算终态。
    if payload.get("status") == "running":
        pid = int(payload.get("pid") or 0)
        reaped, reaped_code = _reap_if_child(pid)
        if not reaped and _pid_alive(pid):
            payload["status"] = "running"
        else:
            code = _read_exit_code(state_dir, job_id)
            if code is None:
                code = reaped_code
            if code is None:
                payload["status"] = "lost"
            else:
                payload["status"] = "succeeded" if code == 0 else "failed"
                payload["exit_code"] = code
                payload["finished_at"] = payload.get("finished_at") or _now()
                _write_job(state_dir, job_id, payload)
    return payload


def list_jobs(state_dir: Path) -> list[dict[str, Any]]:
    directory = state_dir / JOBS_DIR
    if not directory.is_dir():
        return []
    rows = []
    for path in sorted(directory.glob("*.json")):
        if not JOB_ID_RE.fullmatch(path.stem) or path.stem in {".", ".."}:
            continue
        status = job_status(state_dir, path.stem)
        if status:
            rows.append(status)
    return rows


def _reap_if_child(pid: int) -> tuple[bool, int | None]:
    """若 pid 是当前进程的子进程且已退出，非阻塞回收并返回退出码。"""
    if pid <= 0:
        return False, None
    try:
        waited, status = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return False, None
    if waited == pid:
        if os.WIFEXITED(status):
            return True, os.WEXITSTATUS(status)
        if os.WIFSIGNALED(status):
            return True, -os.WTERMSIG(status)
        return True, -1
    return False, None


def _wait_pid_exit(pid: int, timeout: float) -> tuple[bool, int | None]:
    """轮询等待指定 pid 退出；若为当前进程子进程则顺带回收避免僵尸态。"""
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        reaped, code = _reap_if_child(pid)
        if reaped:
            return True, code
        if not _pid_alive(pid):
            return True, None
        if time.monotonic() >= deadline:
            return False, None
        time.sleep(0.05)


def _podman_container_name(command: Any) -> str | None:
    """若命令是 podman run 且带 --name，返回容器名；否则 None。"""
    if not isinstance(command, list) or len(command) < 2:
        return None
    if Path(str(command[0])).name != "podman" or str(command[1]) != "run":
        return None
    for index, token in enumerate(command[2:], start=2):
        text = str(token)
        if text == "--name" and index + 1 < len(command):
            return str(command[index + 1]) or None
        if text.startswith("--name="):
            return text.split("=", 1)[1] or None
    return None


def _stop_podman_container(command: Any, timeout: int = STOP_GRACE_S) -> None:
    """尽力停止 podman run 起来的具名容器；不可用或已退出时静默跳过。"""
    name = _podman_container_name(command)
    if not name:
        return
    try:
        subprocess.run(
            ["podman", "stop", "-t", str(max(1, int(timeout))), name],
            capture_output=True,
            text=True,
            timeout=max(5, int(timeout) + 5),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return


def _signal_group(pid: int, sig: int) -> None:
    """给整个进程组发信号；组没了就退回到单进程。"""
    if pid <= 0:
        return
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, sig)
        except OSError:
            return


def stop_job(state_dir: Path, job_id: str) -> dict[str, Any]:
    """停任务：先 SIGTERM 进程组，宽限到了再 SIGKILL（R1：不半路改参数）。

    agent 重启后 `_PROCS` 为空时，按持久化的 pid 向原进程组发信号并落终态；
    若命令为 `podman run` 且带容器名，一并触发 `podman stop`。
    """
    payload = read_job(state_dir, job_id)
    if not payload:
        return {}
    process = _PROCS.get(job_id)
    pid = int(payload.get("pid") or 0)
    command = payload.get("command")
    if process is not None and process.poll() is None:
        _stop_podman_container(command)
        _signal_group(pid, signal.SIGTERM)
        try:
            process.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            _signal_group(pid, signal.SIGKILL)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        return job_status(state_dir, job_id) or payload
    if process is None and payload.get("status") == "running":
        _stop_podman_container(command)
        if pid > 0 and _pid_alive(pid):
            _signal_group(pid, signal.SIGTERM)
            exited, reaped_code = _wait_pid_exit(pid, STOP_GRACE_S)
            forced = False
            if not exited:
                forced = True
                _signal_group(pid, signal.SIGKILL)
                exited, reaped_code = _wait_pid_exit(pid, 2.0)
            if exited:
                code = _read_exit_code(state_dir, job_id)
                if code is None:
                    code = reaped_code if reaped_code is not None else (
                        -int(signal.SIGKILL) if forced else -int(signal.SIGTERM)
                    )
                payload["status"] = "succeeded" if code == 0 else "failed"
                payload["exit_code"] = code
                payload["finished_at"] = payload.get("finished_at") or _now()
                _write_job(state_dir, job_id, payload)
                return payload
    return job_status(state_dir, job_id) or payload


def read_log(state_dir: Path, job_id: str, tail: int = LOG_TAIL_LIMIT) -> str:
    """日志尾巴；读不到就空串。"""
    path = _log_file(state_dir, job_id)
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max(0, tail)))
            data = handle.read()
    except OSError:
        return ""
    return data.decode("utf-8", "replace")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def job_manifest(state_dir: Path, job_id: str) -> list[dict[str, Any]]:
    """产物清单：相对路径 + sha256 + 大小（控制面据此拉回并校验）。"""
    payload = read_job(state_dir, job_id)
    if not payload:
        return []
    workdir = Path(str(payload.get("workdir") or ".")).expanduser().resolve()
    rows: list[dict[str, Any]] = []
    for relative in payload.get("artifacts") or []:
        raw = Path(str(relative))
        if raw.is_absolute():
            continue
        candidate = workdir / raw
        if candidate.is_symlink():
            if not candidate.resolve().is_relative_to(workdir):
                continue
        base = candidate.resolve()
        if not base.is_relative_to(workdir):
            continue
        if base.is_file():
            rows.append(_manifest_row(base, workdir))
        elif base.is_dir():
            for path in sorted(base.rglob("*")):
                if path.is_symlink():
                    continue
                resolved = path.resolve()
                if not resolved.is_relative_to(workdir):
                    continue
                if resolved.is_file():
                    rows.append(_manifest_row(resolved, workdir))
    log_path = _log_file(state_dir, job_id)
    if log_path.is_file():
        rows.append(
            {
                "path": f"logs/{job_id}.log",
                "sha256": _sha256(log_path),
                "size": log_path.stat().st_size,
            }
        )
    return rows


def _manifest_row(path: Path, workdir: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(workdir).as_posix(),
        "sha256": _sha256(path),
        "size": path.stat().st_size,
    }


class _Server(ThreadingHTTPServer):
    """带状态目录与认证令牌的 HTTP 服务。"""

    def __init__(
        self,
        address: tuple[str, int],
        handler: type,
        state_dir: Path,
        auth_token: str = "",
    ) -> None:
        super().__init__(address, handler)
        self.state_dir = state_dir
        self.auth_token = auth_token


class _Handler(BaseHTTPRequestHandler):
    server_version = "ftflow-agent"

    def _authorized(self) -> bool:
        expected = str(getattr(self.server, "auth_token", "") or "")
        if not expected:
            return False
        header = self.headers.get("Authorization") or ""
        scheme, sep, token = header.partition(" ")
        if not sep or scheme != "Bearer" or not token:
            return False
        return hmac.compare_digest(token, expected)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
        path, _, query = self.path.partition("?")
        state_dir = self.server.state_dir  # type: ignore[attr-defined]
        if path in ("/health", "/"):
            payload = version_payload()
            payload.update({"ok": True, "pid": os.getpid(), "time": _now()})
            self._send(200, payload)
            return
        if path == "/jobs" or path.startswith("/jobs/"):
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
        if path == "/jobs":
            self._send(200, {"jobs": list_jobs(state_dir)})
            return
        parts = path.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == "jobs":
            try:
                job_id = _validate_job_id(parts[1])
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
                return
            if len(parts) == 2:
                status = job_status(state_dir, job_id)
                self._send(200 if status else 404, status or {"error": "job 不存在"})
                return
            if len(parts) == 3 and parts[2] == "log":
                tail = _query_int(query, "tail", LOG_TAIL_LIMIT)
                self._send(200, {"log": read_log(state_dir, job_id, tail)})
                return
            if len(parts) == 3 and parts[2] == "manifest":
                self._send(200, {"files": job_manifest(state_dir, job_id)})
                return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
        path = self.path.partition("?")[0]
        state_dir = self.server.state_dir  # type: ignore[attr-defined]
        if path == "/jobs" or path.startswith("/jobs/"):
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
        raw_length = self.headers.get("Content-Length")
        if raw_length is None or raw_length == "":
            length = 0
        else:
            try:
                length = int(raw_length)
            except ValueError:
                self._send(400, {"error": "Content-Length 非法"})
                return
        if length < 0:
            self._send(400, {"error": "Content-Length 非法"})
            return
        if length > MAX_BODY_BYTES:
            self._send(413, {"error": "请求体过大"})
            return
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            self._send(400, {"error": "body 不是 JSON"})
            return
        if not isinstance(payload, dict):
            self._send(400, {"error": "body 必须是对象"})
            return
        if path == "/jobs":
            try:
                job = start_job(state_dir, payload)
            except (ValueError, OSError) as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(202, job)
            return
        parts = path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "stop":
            try:
                job_id = _validate_job_id(parts[1])
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(200, stop_job(state_dir, job_id))
            return
        self._send(404, {"error": "not found"})

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - 基类签名
        return  # 日志由调用方的重定向文件负责，不往 stderr 刷


def _query_int(query: str, key: str, default: int) -> int:
    for item in query.split("&"):
        name, _, value = item.partition("=")
        if name == key and value.isdigit():
            return int(value)
    return default


def serve(state_dir: Path, port: int) -> int:
    token = secrets.token_hex(32)
    _write_token(state_dir, token)
    server = _Server(("127.0.0.1", port), _Handler, state_dir, auth_token=token)
    actual_port = int(server.server_address[1])
    _write_state(state_dir, {
        "pid": os.getpid(),
        "port": actual_port,
        "version": version_payload()["version"],
        # 启动时算一次就定住：之后盘上的源码被换掉，跑着的这份仍是旧的。
        "build": build_hash(Path(__file__).resolve().parents[0]),
        "started_at": _now(),
    })
    stop = threading.Event()

    def _stop(signum: int, frame: Any) -> None:
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        for path in (_state_path(state_dir), _token_path(state_dir)):
            if path.is_file():
                path.unlink()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ftflow-agent", description="ftflow 远端常驻 agent")
    parser.add_argument("--state", default=os.path.expanduser("~/.ftflow/agent"),
                        help="状态目录（agent.json 写在这里）")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--version", action="store_true", help="打印版本后退出")
    group.add_argument("--status", action="store_true", help="打印运行状态后退出")
    group.add_argument("--serve", action="store_true", help="前台启动 HTTP 服务")
    parser.add_argument("--port", type=int, default=0, help="监听端口，0 表示由系统分配")
    args = parser.parse_args(argv)
    state_dir = Path(args.state).expanduser()
    if args.version:
        print(json.dumps(version_payload(), ensure_ascii=False))
        return 0
    if args.status:
        print(json.dumps(status_payload(state_dir), ensure_ascii=False))
        return 0
    return serve(state_dir, args.port)


if __name__ == "__main__":
    raise SystemExit(main())
