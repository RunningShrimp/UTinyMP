"""远端常驻 agent（`ftflow.deploy.remote_agent`）：只绑 127.0.0.1，控制面经 ssh 访问（M5）。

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
import errno
import hashlib
import hmac
import importlib.util
import json
import math
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import ftflow

STATE_FILE = "agent.json"
TOKEN_FILE = "agent.token"
JOBS_DIR = "jobs"
RUNS_DIR = "runs"
LOCKS_DIR = "locks"
GPU_LOCK_FILE = "gpu.lock"
GPU_OWNER_FILE = "gpu.owner"
VRAM_FILE_NAME = "vram.json"
VRAM_SAMPLES_FILE_NAME = "vram_samples.jsonl"
VRAM_JSON_MAX_BYTES = 65_536
GPU_BUSY_EXIT_CODE = 17
CLEANUP_MAX_PATHS = 200
# 日志尾巴上限：控制面只带最后一段回来，本地留个现场就够。
LOG_TAIL_LIMIT = 200_000
# POST 请求体上限：防止恶意或异常请求耗尽内存（SEC-04）。
MAX_BODY_BYTES = 1024 * 1024
# 停任务时先 SIGTERM 整个进程组，宽限到了再 SIGKILL。
STOP_GRACE_S = 10
# spawn 后登记 gpu.owner 失败时终止未纳管子进程组的宽限秒数。
ORPHAN_STOP_GRACE_S = 2.0
# 任务 id 白名单：防止路径穿越进 state/jobs/ 之外（SEC-04）。
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})
CONTAINER_BINARIES = frozenset({"podman", "docker"})
DEFAULT_CACHE_CANDIDATES: tuple[str, ...] = ("/root/autodl-tmp", "/workspace")
CACHE_SUBDIRS: dict[str, str] = {
    "HF_HOME": "hf",
    "MODELSCOPE_CACHE": "modelscope",
    "HF_DATASETS_CACHE": "hf-datasets",
    "PIP_CACHE_DIR": "pip",
}
FINOPS_CACHE_DIRNAME = "ftflow-cache"
ALLOWED_POST_JOB_ACTIONS: frozenset[str] = frozenset({"none", "shutdown_after_idle"})
DEFAULT_IDLE_GRACE_MINUTES = 15.0
MAX_IDLE_GRACE_MINUTES = 1440.0
MIN_RUNTIME_MINUTES = 0.001
MAX_RUNTIME_MINUTES = 10080.0
FINOPS_POLL_INTERVAL_S = 1.0
FINOPS_SHUTDOWN_TIMEOUT_S = 15

# 保护 _PROCS 与 _JOB_LOCK_FDS 的模块级互斥锁，确保 close-once 与线程安全。
_STATE_LOCK = threading.Lock()
# agent 进程自己拉起的任务：只有同一进程能拿到退出码。
_PROCS: dict[str, subprocess.Popen[bytes]] = {}
# 父侧暂存的 gpu.lock fd（仅 spawn 期间登记，Popen 返回后立即 close-once）。
_JOB_LOCK_FDS: dict[str, int] = {}


class GpuBusyError(RuntimeError):
    """远端 GPU 独占锁被占用（对应退出码 17 / HTTP 409）。"""

    def __init__(self, message: str, blocking_job_id: str = "") -> None:
        super().__init__(message)
        self.blocking_job_id = blocking_job_id


class JobBusyError(RuntimeError):
    """任务仍在运行，拒绝执行破坏性清理（R1，对应退出码 17 / HTTP 409）。"""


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


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _write_state(state_dir: Path, payload: dict[str, Any]) -> None:
    _write_json_atomic(_state_path(state_dir), payload)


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


def build_hash(root: Path | None = None) -> str:
    """装在盘上的远端 agent 代码指纹：仅哈希 remote_agent.py 与 core/vram.py。

    版本号在开发周期里一直不变，只比版本号发现不了「代码变了但版本没变」，
    远端就会跑着旧 agent 还以为一切正常。控制面用同一个函数算本地那份，
    两边的值可以直接比；排除无关文件与 AI agent 模块，避免误报漂移。
    """
    if root is None:
        agent_file = Path(__file__).resolve()
    elif root.is_file():
        agent_file = root.resolve()
    else:
        agent_file = root.resolve() / "remote_agent.py"
    digest = hashlib.sha256()
    if agent_file.is_file():
        digest.update(b"remote_agent.py")
        digest.update(hashlib.sha256(agent_file.read_bytes()).digest())
    vram_path = agent_file.parent.parent / "core" / "vram.py"
    if vram_path.is_file():
        digest.update(b"../core/vram.py")
        digest.update(hashlib.sha256(vram_path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def _is_safe_job_id(job_id: str) -> bool:
    return bool(job_id) and job_id not in {".", ".."} and bool(JOB_ID_RE.fullmatch(job_id))


def _read_job_is_running(path: Path) -> bool:
    """纯只读判断 jobs/<id>.json 是否处于running且 pid 存活，坏文件静默跳过。"""
    if not path.is_file() or path.is_symlink():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(payload, dict) or payload.get("status") != "running":
        return False
    try:
        pid = int(payload.get("pid") or 0)
    except (ValueError, TypeError):
        return False
    return _pid_alive(pid)


def _running_jobs_count(state_dir: Path) -> int:
    """只读统计在跑任务数：严禁调用 list_jobs()，避免 /health 触发 waitpid 或写盘。"""
    live_ids: set[str] = set()
    exited_ids: set[str] = set()
    with _STATE_LOCK:
        procs_snapshot = list(_PROCS.items())
        # 纳管尚未完成 _spawn_job_process / owner 登记的在途任务，消除空闲关机 TOCTOU。
        inflight_ids = set(_JOB_LOCK_FDS.keys())
    for job_id, process in procs_snapshot:
        try:
            if process.poll() is None:
                live_ids.add(job_id)
            else:
                exited_ids.add(job_id)
        except Exception:
            continue
    live_ids.update(inflight_ids)
    directory = state_dir / JOBS_DIR
    if directory.is_dir():
        for path in directory.glob("*.json"):
            if path.stem in live_ids or path.stem in exited_ids or not _is_safe_job_id(path.stem):
                continue
            if _read_job_is_running(path):
                live_ids.add(path.stem)
    return len(live_ids)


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
        "running_jobs": _running_jobs_count(state_dir),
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
    _write_json_atomic(_job_file(state_dir, job_id), payload)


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


def detect_cache_root(
    candidates: tuple[str, ...] = DEFAULT_CACHE_CANDIDATES,
) -> Path | None:
    """探测大容量数据盘缓存根：按顺序选首个存在、非软链且可写的真实目录。"""
    for raw in candidates:
        if not raw or not raw.strip():
            continue
        path = Path(raw)
        try:
            if (
                not path.is_symlink()
                and path.exists()
                and path.is_dir()
                and os.access(path, os.W_OK | os.X_OK)
            ):
                return path
        except OSError:
            continue
    return None


def build_finops_env(
    spec_env: dict[str, str],
    base_env: dict[str, str],
    *,
    cache_root: Path | None = None,
) -> dict[str, str]:
    """构建 FinOps 环境覆盖字典（叠加在 base_env 之上）。

    仅在 spec_env 与 base_env 均未显式定义时注入 HF_HUB_DISABLE_XET=1；
    仅在 cache_root 非空且非软链、且两边均无非空设置时重定向缓存子目录；
    若 spec_env 把某缓存键设为空串而 base_env 已有非空值，则移除覆盖以保留宿主路径。
    """
    overlay = dict(spec_env)
    if "HF_HUB_DISABLE_XET" not in spec_env and "HF_HUB_DISABLE_XET" not in base_env:
        overlay["HF_HUB_DISABLE_XET"] = "1"
    valid_cache_root = cache_root is not None and not cache_root.is_symlink()
    for env_key, subdir in CACHE_SUBDIRS.items():
        if spec_env.get(env_key):
            continue
        if base_env.get(env_key):
            overlay.pop(env_key, None)
            continue
        if valid_cache_root and cache_root is not None:
            overlay[env_key] = str(cache_root / FINOPS_CACHE_DIRNAME / subdir)
    return overlay


def _validate_minutes(
    value: Any, *, field: str, min_value: float, max_value: float
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} 必须是数值")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} 必须是有限数值") from exc
    if not math.isfinite(num):
        raise ValueError(f"{field} 必须是有限数值")
    if num < min_value or num > max_value:
        raise ValueError(f"{field} 超出允许范围 [{min_value}, {max_value}]：{num}")
    return num


def parse_finops_policy(spec: dict[str, Any]) -> dict[str, Any]:
    """解析并严格校验任务 FinOps 策略（超时止损与空闲自动关机）。"""
    raw_action = spec.get("post_job_action", "none")
    action = "none" if raw_action is None else raw_action
    if not isinstance(action, str) or action not in ALLOWED_POST_JOB_ACTIONS:
        raise ValueError(f"非法 post_job_action：{action!r}")
    raw_idle = spec.get("idle_grace_minutes")
    if raw_idle is None:
        idle_grace = DEFAULT_IDLE_GRACE_MINUTES
    else:
        idle_grace = _validate_minutes(
            raw_idle,
            field="idle_grace_minutes",
            min_value=0.0,
            max_value=MAX_IDLE_GRACE_MINUTES,
        )
    raw_max_rt = spec.get("max_runtime_minutes")
    max_rt = (
        None
        if raw_max_rt is None
        else _validate_minutes(
            raw_max_rt,
            field="max_runtime_minutes",
            min_value=MIN_RUNTIME_MINUTES,
            max_value=MAX_RUNTIME_MINUTES,
        )
    )
    return {
        "post_job_action": action,
        "idle_grace_minutes": float(idle_grace),
        "max_runtime_minutes": float(max_rt) if max_rt is not None else None,
    }


def _default_shutdown() -> bool:
    """调用系统 shutdown -h now（优先 /usr/bin/shutdown）；缺失或失败返回 False。"""
    candidate = Path("/usr/bin/shutdown")
    if candidate.is_file() and os.access(candidate, os.X_OK):
        binary: str | None = str(candidate)
    else:
        binary = shutil.which("shutdown")
    if not binary:
        return False
    try:
        completed = subprocess.run(
            [binary, "-h", "now"],
            shell=False,
            check=False,
            capture_output=True,
            timeout=FINOPS_SHUTDOWN_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def _mutate_job(
    state_dir: Path, job_id: str, mutator: Callable[[dict[str, Any]], None]
) -> dict[str, Any]:
    """在 _STATE_LOCK 下原子读改写 jobs/<id>.json，避免并发状态更新互相覆盖。"""
    with _STATE_LOCK:
        latest = read_job(state_dir, job_id)
        if not latest:
            return {}
        mutator(latest)
        _write_job(state_dir, job_id, latest)
        return latest


def _update_job_fields(
    state_dir: Path, job_id: str, updates: dict[str, Any]
) -> dict[str, Any]:
    """在 _STATE_LOCK 下重读最新记录并合并指定字段（保留既有 finished_at）。"""

    def _apply(latest: dict[str, Any]) -> None:
        for key, value in updates.items():
            if key == "finished_at" and latest.get("finished_at"):
                continue
            latest[key] = value

    return _mutate_job(state_dir, job_id, _apply)


def _record_finops_event(
    state_dir: Path, job_id: str, event: str, **extra: Any
) -> None:
    """在 _STATE_LOCK 下更新 FinOps 最新事件字段并追加至 finops_events 历史列表。"""

    def _apply(latest: dict[str, Any]) -> None:
        at = _now()
        latest["finops_event"] = event
        latest["finops_event_at"] = at
        latest.update(extra)
        history = latest.get("finops_events")
        entries: list[dict[str, Any]] = list(history) if isinstance(history, list) else []
        entries.append({"event": event, "at": at, **extra})
        latest["finops_events"] = entries

    _mutate_job(state_dir, job_id, _apply)


class _PollableProcess(Protocol):
    def poll(self) -> int | None: ...


@dataclass(frozen=True)
class _FinopsDeps:
    """_watch_finops 的可注入依赖（便于单测隔离系统 shutdown 与时间流逝）。"""

    shutdown_fn: Callable[[], bool] = _default_shutdown
    sleep_fn: Callable[[float], None] = time.sleep
    clock_fn: Callable[[], float] = time.monotonic
    poll_interval_s: float = FINOPS_POLL_INTERVAL_S


def _watch_finops_runtime(
    state_dir: Path,
    job_id: str,
    process: _PollableProcess,
    max_runtime_minutes: float | None,
    deps: _FinopsDeps,
) -> None:
    max_runtime_s = (
        float(max_runtime_minutes) * 60.0 if max_runtime_minutes is not None else None
    )
    started = deps.clock_fn()
    while process.poll() is None:
        if max_runtime_s is None:
            deps.sleep_fn(max(0.0, deps.poll_interval_s))
            continue
        elapsed = deps.clock_fn() - started
        if elapsed >= max_runtime_s:
            stop_job(state_dir, job_id)
            _record_finops_event(
                state_dir, job_id, "max_runtime_exceeded", elapsed_s=round(elapsed, 3)
            )
            return
        deps.sleep_fn(min(max(0.0, deps.poll_interval_s), max_runtime_s - elapsed))


def _watch_finops(
    state_dir: Path,
    job_id: str,
    process: _PollableProcess,
    policy: dict[str, Any],
    *,
    deps: _FinopsDeps | None = None,
) -> None:
    """监控任务超时止损与完成后空闲自动关机（R1：关机前复查无在跑任务）。"""
    resolved = deps or _FinopsDeps()
    _watch_finops_runtime(
        state_dir, job_id, process, policy.get("max_runtime_minutes"), resolved
    )
    if policy.get("post_job_action") != "shutdown_after_idle":
        return
    grace_s = float(policy.get("idle_grace_minutes", DEFAULT_IDLE_GRACE_MINUTES)) * 60.0
    if grace_s > 0:
        resolved.sleep_fn(grace_s)
    running = _running_jobs_count(state_dir)
    if running > 0:
        _record_finops_event(
            state_dir, job_id, "idle_shutdown_aborted_busy", running_jobs=running
        )
        return
    shutdown_ok = bool(resolved.shutdown_fn())
    _record_finops_event(
        state_dir, job_id, "idle_shutdown_triggered", shutdown_ok=shutdown_ok
    )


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


def _assert_no_symlink_segments(path: Path, base: Path) -> bool:
    """逐段拒绝 symlink：从 base 起至叶子文件每一级都不得为符号链接。"""
    if base.is_symlink():
        return False
    try:
        rel = path.relative_to(base)
    except ValueError:
        return False
    current = base
    for part in rel.parts:
        if part in ("", "."):
            continue
        if part == "..":
            return False
        current = current / part
        if current.is_symlink():
            return False
    try:
        return current.resolve().is_relative_to(base.resolve())
    except OSError:
        return False


def _safe_run_dir(workdir: Path, run_relative: str) -> Path | None:
    """校验 run_dir：拒绝绝对路径、..、任一分段 symlink 及解析后越出 workdir。"""
    text = run_relative.strip()
    if not text or "\x00" in text:
        return None
    raw = Path(text)
    if raw.is_absolute() or ".." in raw.parts:
        return None
    parts = [part for part in raw.parts if part not in ("", ".")]
    if not parts:
        return None
    rel = Path(*parts)
    if not _assert_no_symlink_segments(workdir / rel, workdir):
        return None
    return rel


def _locks_dir(state_dir: Path) -> Path:
    return state_dir / LOCKS_DIR


def _gpu_lock_path(state_dir: Path) -> Path:
    return _locks_dir(state_dir) / GPU_LOCK_FILE


def _gpu_owner_path(state_dir: Path) -> Path:
    return _locks_dir(state_dir) / GPU_OWNER_FILE


def _open_nofollow(path: Path, flags: int, mode: int = 0o644) -> int:
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), mode)


def _open_read_nofollow(path: Path) -> BinaryIO:
    fd = _open_nofollow(path, os.O_RDONLY)
    try:
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _read_gpu_owner(state_dir: Path) -> dict[str, Any]:
    path = _gpu_owner_path(state_dir)
    if not _assert_no_symlink_segments(path, state_dir) or not path.is_file():
        return {}
    try:
        with _open_read_nofollow(path) as handle:
            payload = json.loads(handle.read().decode("utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_gpu_owner_atomic(state_dir: Path, job_id: str, pid: int) -> None:
    """原子写 locks/gpu.owner：mkstemp + fsync + os.replace，避免读到半截 JSON。"""
    locks_dir = _locks_dir(state_dir)
    if state_dir.is_symlink() or locks_dir.is_symlink():
        raise ValueError("锁目录包含符号链接")
    locks_dir.mkdir(parents=True, exist_ok=True)
    path = _gpu_owner_path(state_dir)
    if not _assert_no_symlink_segments(path, state_dir):
        raise ValueError("gpu.owner 包含符号链接")
    body = json.dumps({"job_id": job_id, "pid": pid}, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(dir=locks_dir, prefix=f".{GPU_OWNER_FILE}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _cleanup_gpu_owner(state_dir: Path, job_id: str, pid: int) -> None:
    """在持有 gpu.lock（非阻塞）时校验并清理 gpu.owner，避免与并发新任务或存活孙进程竞态。"""
    lock_file = _gpu_lock_path(state_dir)
    if not _assert_no_symlink_segments(lock_file, state_dir) or not lock_file.is_file():
        return
    try:
        lock_fd = _open_nofollow(lock_file, os.O_RDWR)
    except OSError:
        return
    import fcntl

    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        owner = _read_gpu_owner(state_dir)
        if owner.get("job_id") != job_id:
            return
        try:
            owner_pid = int(owner.get("pid") or 0)
        except (ValueError, TypeError):
            return
        if owner_pid != pid:
            return
        owner_path = _gpu_owner_path(state_dir)
        if _assert_no_symlink_segments(owner_path, state_dir):
            try:
                owner_path.unlink(missing_ok=True)
            except OSError:
                return
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            pass


def _acquire_gpu_lock(state_dir: Path, job_id: str) -> int:
    """非阻塞获取 <state_dir>/locks/gpu.lock，失败抛 GpuBusyError（默认 blocking_job_id=''）。"""
    del job_id  # 预留签名供调用方对齐日志上下文
    locks_dir = _locks_dir(state_dir)
    if state_dir.is_symlink() or locks_dir.is_symlink():
        raise ValueError("锁目录包含符号链接")
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_file = _gpu_lock_path(state_dir)
    if not _assert_no_symlink_segments(lock_file, state_dir):
        raise ValueError("GPU 锁文件包含符号链接")
    import fcntl

    fd = _open_nofollow(lock_file, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN) or isinstance(exc, BlockingIOError):
            owner = _read_gpu_owner(state_dir)
            blocking = str(owner.get("job_id") or "")
            msg = f"GPU 正被任务占用：{blocking}" if blocking else "GPU 正被其他任务占用"
            raise GpuBusyError(msg, blocking_job_id=blocking) from exc
        raise
    return fd


def _close_job_lock_fd(job_id: str) -> None:
    with _STATE_LOCK:
        fd = _JOB_LOCK_FDS.pop(job_id, None)
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            return


def _close_all_job_lock_fds() -> None:
    with _STATE_LOCK:
        fds = list(_JOB_LOCK_FDS.values())
        _JOB_LOCK_FDS.clear()
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            continue


def _terminate_orphan_process(process: subprocess.Popen[bytes]) -> None:
    """终止并回收刚启动但登记失败的子进程组，立即释放其继承的 gpu.lock fd。"""
    if process.poll() is not None:
        return
    _signal_group(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=ORPHAN_STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        _signal_group(process.pid, signal.SIGKILL)
        try:
            process.wait(timeout=ORPHAN_STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            pass


def _spawn_job_process(
    state_dir: Path, job_id: str, spec: dict[str, Any], lock_fd: int | None
) -> subprocess.Popen[bytes]:
    """校验日志路径无 symlink 并拉起独立进程组；经 pass_fds 让子进程继承 gpu.lock。"""
    workdir = Path(str(spec.get("workdir") or ".")).expanduser()
    command = [str(part) for part in spec["command"]]
    base_env = dict(os.environ)
    env = {
        **base_env,
        **build_finops_env(_job_env(spec), base_env, cache_root=detect_cache_root()),
    }
    jobs_dir = state_dir / JOBS_DIR
    if state_dir.is_symlink() or jobs_dir.is_symlink():
        raise ValueError("日志目录包含符号链接")
    jobs_dir.mkdir(parents=True, exist_ok=True)
    log_path = _log_file(state_dir, job_id)
    if not _assert_no_symlink_segments(log_path, state_dir):
        raise ValueError("日志路径包含符号链接")
    pass_fds: tuple[int, ...] = (lock_fd,) if lock_fd is not None else ()
    log_fd = _open_nofollow(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        handle = os.fdopen(log_fd, "wb")
    except BaseException:
        os.close(log_fd)
        raise
    try:
        return subprocess.Popen(
            _wrapped_argv(job_id, state_dir, command),
            cwd=str(workdir),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
            pass_fds=pass_fds,
        )
    finally:
        handle.close()


def _spawn_with_gpu_lock(
    state_dir: Path, job_id: str, spec: dict[str, Any], exclusive_gpu: bool
) -> subprocess.Popen[bytes]:
    """按需抢占 gpu.lock、前置校验 gpu.owner 非软链、拉起子进程并登记 _PROCS/owner。"""
    # 必须在以 "wb" 打开 log_path 之前抢占 gpu.lock，确保被拒 409 不截断既有日志。
    lock_fd = _acquire_gpu_lock(state_dir, job_id) if exclusive_gpu else None
    try:
        if lock_fd is not None:
            with _STATE_LOCK:
                _JOB_LOCK_FDS[job_id] = lock_fd
            if not _assert_no_symlink_segments(_gpu_owner_path(state_dir), state_dir):
                raise ValueError("gpu.owner 包含符号链接")
        process = _spawn_job_process(state_dir, job_id, spec, lock_fd)
        # 在释放 _JOB_LOCK_FDS 之前登记 _PROCS，消除空闲关机检查的 TOCTOU 窗口。
        with _STATE_LOCK:
            _PROCS[job_id] = process
        if lock_fd is not None:
            try:
                _write_gpu_owner_atomic(state_dir, job_id, process.pid)
            except BaseException:
                _terminate_orphan_process(process)
                with _STATE_LOCK:
                    if _PROCS.get(job_id) is process:
                        _PROCS.pop(job_id, None)
                raise
        return process
    finally:
        if lock_fd is not None:
            _close_job_lock_fd(job_id)


def _start_finops_watcher(
    state_dir: Path,
    job_id: str,
    process: _PollableProcess,
    policy: dict[str, Any],
) -> None:
    if (
        policy["max_runtime_minutes"] is None
        and policy["post_job_action"] != "shutdown_after_idle"
    ):
        return
    threading.Thread(
        target=_watch_finops,
        args=(state_dir, job_id, process, policy),
        daemon=True,
        name=f"finops-{job_id}",
    ).start()


def start_job(state_dir: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """起一个任务：独立进程组，日志落盘，状态记在 jobs/<id>.json。"""
    job_id = str(spec.get("id") or "").strip()
    command = spec.get("command")
    if not job_id or not isinstance(command, list) or not command:
        raise ValueError("任务需要 id 与 command")
    _validate_job_id(job_id)
    # 策略校验必须在抢占 GPU 锁、创建目录和截断日志之前 fail-fast。
    policy = parse_finops_policy(spec)
    workdir = Path(str(spec.get("workdir") or ".")).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    # 仅显式 False 关闭 GPU 独占锁，缺失或 null 均保持 fail-safe 加锁。
    exclusive_gpu = spec.get("exclusive_gpu") is not False
    process = _spawn_with_gpu_lock(state_dir, job_id, spec, exclusive_gpu)
    # GPU 任务的显存采样：spec 带 run_dir（相对 workdir）才起线程；
    # 逐段拒绝 symlink 且越出 workdir 直接不采（§2.4 #4）。
    run_relative = str(spec.get("run_dir") or "")
    safe_run_dir = _safe_run_dir(workdir, run_relative) if run_relative else None
    payload = {
        "id": job_id,
        "kind": str(spec.get("kind") or ""),
        "workdir": str(workdir),
        "run_dir": safe_run_dir.as_posix() if safe_run_dir is not None else "",
        "command": [str(part) for part in command],
        "artifacts": [str(item) for item in (spec.get("artifacts") or [])],
        "pid": process.pid,
        "status": "running",
        "exit_code": None,
        "started_at": _now(),
        "finished_at": None,
        "finops": policy,
    }
    # 先落盘 jobs/<id>.json，确保 FinOps 监控线程写入事件或超时停任务时能读到记录。
    _write_job(state_dir, job_id, payload)
    if safe_run_dir is not None:
        threading.Thread(
            target=_watch_vram,
            args=(process, workdir / safe_run_dir),
            daemon=True,
            name=f"vram-{job_id}",
        ).start()
    _start_finops_watcher(state_dir, job_id, process, policy)
    return payload


def _terminal_updates(code: int, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "succeeded" if code == 0 else "failed",
        "exit_code": code,
        "finished_at": payload.get("finished_at") or _now(),
    }


def job_status(state_dir: Path, job_id: str) -> dict[str, Any]:
    """任务状态：退出码只有 agent 自己拉起的任务才拿得到。"""
    payload = read_job(state_dir, job_id)
    if not payload:
        return {}
    with _STATE_LOCK:
        process = _PROCS.get(job_id)
    pid = int(payload.get("pid") or 0)
    if process is not None:
        code = process.poll()
        if code is None:
            payload["status"] = "running"
            payload["exit_code"] = None
        else:
            updates = _terminal_updates(code, payload)
            payload = _update_job_fields(state_dir, job_id, updates) or {**payload, **updates}
            _cleanup_gpu_owner(state_dir, job_id, pid)
            with _STATE_LOCK:
                if _PROCS.get(job_id) is process:
                    _PROCS.pop(job_id, None)
        return payload
    # agent 重启过：进程还在就还在；退出了就按落盘的退出码算终态。
    if payload.get("status") == "running":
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
                updates = _terminal_updates(code, payload)
                payload = _update_job_fields(state_dir, job_id, updates) or {**payload, **updates}
            _cleanup_gpu_owner(state_dir, job_id, pid)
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


def _container_invocation(command: Any) -> tuple[str, str] | None:
    """若命令是 podman/docker run 且带 --name，返回 (binary, name)；否则 None。"""
    if not isinstance(command, list) or len(command) < 2:
        return None
    binary = Path(str(command[0])).name
    if binary not in CONTAINER_BINARIES or str(command[1]) != "run":
        return None
    for index, token in enumerate(command[2:], start=2):
        text = str(token)
        if text == "--name" and index + 1 < len(command):
            name = str(command[index + 1])
            return (binary, name) if name else None
        if text.startswith("--name="):
            name = text.split("=", 1)[1]
            return (binary, name) if name else None
    return None


def _container_name(command: Any) -> str | None:
    """若命令是 podman/docker run 且带 --name，返回容器名；否则 None。"""
    found = _container_invocation(command)
    return found[1] if found is not None else None


def _stop_container(command: Any, timeout: int = STOP_GRACE_S) -> None:
    """尽力停止 podman/docker run 起来的具名容器；不可用或已退出时静默跳过。"""
    found = _container_invocation(command)
    if found is None:
        return
    binary, name = found
    wait_s = max(1, int(timeout))
    try:
        subprocess.run(
            [binary, "stop", "-t", str(wait_s), name],
            capture_output=True,
            text=True,
            timeout=max(5, wait_s + 5),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return


_podman_container_name = _container_name
_stop_podman_container = _stop_container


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
    若命令为 `podman/docker run` 且带容器名，一并触发 `<binary> stop`。
    """
    payload = read_job(state_dir, job_id)
    if not payload:
        return {}
    with _STATE_LOCK:
        process = _PROCS.get(job_id)
    pid = int(payload.get("pid") or 0)
    command = payload.get("command")
    if process is not None and process.poll() is None:
        _stop_container(command)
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
        _stop_container(command)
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
                updates = _terminal_updates(code, payload)
                payload = _update_job_fields(state_dir, job_id, updates) or {**payload, **updates}
                _cleanup_gpu_owner(state_dir, job_id, pid)
                return payload
    return job_status(state_dir, job_id) or payload


def _clamp_max_bytes(value: int) -> int:
    return max(1, min(int(value), LOG_TAIL_LIMIT))


def _trim_incomplete_utf8(data: bytes) -> bytes:
    """镜像 core/logs.py 的纯标准库实现：截掉末尾未闭合的多字节 UTF-8 序列。"""
    if not data:
        return data
    length = len(data)
    start = max(0, length - 4)
    idx = length - 1
    while idx >= start and (data[idx] & 0xC0) == 0x80:
        idx -= 1
    if idx < start:
        return data
    lead = data[idx]
    if lead < 0x80:
        return data
    if (lead & 0xE0) == 0xC0:
        needed = 2
    elif (lead & 0xF0) == 0xE0:
        needed = 3
    elif (lead & 0xF8) == 0xF0:
        needed = 4
    else:
        return data
    return data[:idx] if (length - idx) < needed else data


def _empty_chunk() -> dict[str, Any]:
    return {"text": "", "next_offset": 0, "size": 0, "truncated": False}


def _trim_jsonl_chunk(
    data: bytes, raw_len: int, at_eof: bool, limit: int
) -> tuple[bytes, bool]:
    """JSONL 行边界裁剪：不输出残缺行；单行超 limit（无换行）标记 line_too_long。"""
    if not data or (at_eof and data.endswith(b"\n")):
        return data, False
    newline = data.rfind(b"\n")
    if newline >= 0:
        return data[: newline + 1], False
    return b"", (not at_eof or raw_len >= limit)


def read_file_chunk(
    path: Path,
    workdir: Path,
    *,
    offset: int = 0,
    max_bytes: int = LOG_TAIL_LIMIT,
    line_mode: bool = False,
) -> dict[str, Any]:
    """按字节偏移增量读取文件（含归属与逐段 symlink 校验、UTF-8/JSONL 边界裁剪）。"""
    limit = _clamp_max_bytes(max_bytes)
    start = max(0, int(offset))
    if not _assert_no_symlink_segments(path, workdir) or not path.is_file():
        return _empty_chunk()
    try:
        with _open_read_nofollow(path) as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            truncated = size < start
            read_from = 0 if truncated else start
            handle.seek(read_from)
            data = handle.read(limit)
    except OSError:
        return _empty_chunk()
    raw_len = len(data)
    if raw_len == limit and read_from + raw_len < size:
        data = _trim_incomplete_utf8(data)
    line_too_long = False
    if line_mode:
        at_eof = read_from + len(data) >= size
        data, line_too_long = _trim_jsonl_chunk(data, raw_len, at_eof, limit)
    result: dict[str, Any] = {
        "text": data.decode("utf-8", "replace"),
        "next_offset": read_from + len(data),
        "size": size,
        "truncated": truncated,
    }
    if line_too_long:
        result["line_too_long"] = True
    return result


def read_log_chunk(
    state_dir: Path,
    job_id: str,
    *,
    offset: int = 0,
    max_bytes: int = LOG_TAIL_LIMIT,
) -> dict[str, Any]:
    """按字节偏移增量读取任务日志。"""
    return read_file_chunk(
        _log_file(state_dir, job_id),
        state_dir,
        offset=offset,
        max_bytes=max_bytes,
        line_mode=False,
    )


def _read_vram_json(workdir: Path, safe_run_dir: Path | None) -> dict[str, Any] | None:
    """读取 run_dir/vram.json：容忍非原子写入、限制 65536 字节并逐段拒 symlink。"""
    if safe_run_dir is None:
        return None
    path = workdir / safe_run_dir / VRAM_FILE_NAME
    if not _assert_no_symlink_segments(path, workdir) or not path.is_file():
        return None
    try:
        with _open_read_nofollow(path) as handle:
            raw = handle.read(VRAM_JSON_MAX_BYTES + 1)
        if len(raw) > VRAM_JSON_MAX_BYTES:
            return None
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def job_telemetry(
    state_dir: Path,
    job_id: str,
    *,
    log_offset: int = 0,
    vram_offset: int = 0,
    max_bytes: int = LOG_TAIL_LIMIT,
) -> dict[str, Any]:
    """聚合任务状态、增量日志、当前 vram.json 与增量 vram_samples.jsonl。"""
    status = job_status(state_dir, job_id)
    if not status:
        return {}
    limit = _clamp_max_bytes(max_bytes)
    log_chunk = read_log_chunk(state_dir, job_id, offset=log_offset, max_bytes=limit)
    workdir = Path(str(status.get("workdir") or ".")).expanduser()
    raw_run_dir = str(status.get("run_dir") or "").strip()
    safe_run_dir = _safe_run_dir(workdir, raw_run_dir) if raw_run_dir else None
    vram_data = _read_vram_json(workdir, safe_run_dir)
    if safe_run_dir is not None:
        samples_chunk = read_file_chunk(
            workdir / safe_run_dir / VRAM_SAMPLES_FILE_NAME,
            workdir,
            offset=vram_offset,
            max_bytes=limit,
            line_mode=True,
        )
    else:
        samples_chunk = _empty_chunk()
    return {
        "job": status,
        "log": log_chunk,
        "vram": vram_data,
        "vram_samples": samples_chunk,
    }


def read_log(state_dir: Path, job_id: str, tail: int = LOG_TAIL_LIMIT) -> str:
    """日志尾巴；读不到就空串。"""
    path = _log_file(state_dir, job_id)
    if not _assert_no_symlink_segments(path, state_dir) or not path.is_file():
        return ""
    try:
        with _open_read_nofollow(path) as handle:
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


def _is_job_busy_locked(job: dict[str, Any], job_id: str) -> bool:
    """在持有 _STATE_LOCK 时判定任务是否仍活跃（R1：在跑任务拒绝清理）。"""
    if job_id in _JOB_LOCK_FDS:
        return True
    proc = _PROCS.get(job_id)
    if proc is not None:
        try:
            if proc.poll() is None:
                return True
        except Exception:
            return True
    if job.get("status") == "running":
        try:
            pid = int(job.get("pid") or 0)
        except (ValueError, TypeError):
            return True
        return _pid_alive(pid)
    return False


def _validate_cleanup_target(state_dir: Path, job_id: str, job: dict[str, Any]) -> Path:
    """严格限域清理路径至 <state_dir.parent>/runs/<job_id>，拒绝软链与越界 workdir。"""
    parent = state_dir.parent
    if state_dir.is_symlink() or parent.is_symlink():
        raise ValueError("agent 状态目录或其父目录不能是符号链接")
    runs_dir = parent / RUNS_DIR
    if runs_dir.is_symlink():
        raise ValueError("runs 目录不能是符号链接")
    candidate = runs_dir / job_id
    if candidate.is_symlink():
        raise ValueError("任务运行目录不能是符号链接")
    runs_root = runs_dir.resolve()
    resolved = candidate.resolve()
    if not resolved.is_relative_to(runs_root) or resolved == runs_root:
        raise ValueError(f"任务运行目录越界：{candidate}")
    raw_workdir = str(job.get("workdir") or "").strip()
    if raw_workdir:
        wd_path = Path(raw_workdir).expanduser()
        if ".." in wd_path.parts or wd_path.is_symlink():
            raise ValueError(f"任务 workdir 非法或包含符号链接：{raw_workdir}")
        try:
            wd_resolved = wd_path.resolve()
        except OSError as exc:
            raise ValueError(f"任务 workdir 无法解析：{raw_workdir}") from exc
        if wd_resolved != resolved:
            raise ValueError(f"任务 workdir 与预期运行目录不匹配：{raw_workdir}")
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"任务运行路径不是目录：{resolved}")
    return resolved


def _collect_cleanup_stats(
    resolved: Path, max_paths: int = CLEANUP_MAX_PATHS
) -> tuple[list[str], int]:
    """不跟随符号链接遍历待清理目录，累计普通文件字节并收集有限相对路径。"""
    removed_paths: list[str] = []
    freed_bytes = 0
    for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
        current = Path(dirpath)
        rel_dir = current.relative_to(resolved)
        dirnames.sort()
        for fname in sorted(filenames):
            fpath = current / fname
            rel = (rel_dir / fname).as_posix() if rel_dir.parts else fname
            try:
                st = fpath.lstat()
                if stat.S_ISREG(st.st_mode):
                    freed_bytes += st.st_size
            except OSError:
                pass
            if len(removed_paths) < max_paths:
                removed_paths.append(rel)
    return removed_paths, freed_bytes


def cleanup_job_artifacts(state_dir: Path, job_id: str) -> dict[str, Any]:
    """清理已结束远端任务的运行目录（R1 活跃拒绝、严格 runs 限域、幂等）。"""
    safe_id = _validate_job_id(job_id)
    with _STATE_LOCK:
        job = read_job(state_dir, safe_id)
        if not job:
            raise FileNotFoundError(f"job 不存在：{safe_id}")
        if _is_job_busy_locked(job, safe_id):
            raise JobBusyError(f"任务仍在运行，拒绝清理：{safe_id}")
    resolved = _validate_cleanup_target(state_dir, safe_id, job)
    if not resolved.exists():
        removed_paths: list[str] = []
        freed_bytes = 0
        updates: dict[str, Any] = {
            "cleaned": True,
            "cleaned_at": job.get("cleaned_at") or _now(),
            "cleaned_freed_bytes": int(job.get("cleaned_freed_bytes") or 0),
        }
    else:
        removed_paths, freed_bytes = _collect_cleanup_stats(resolved)
        shutil.rmtree(resolved)
        updates = {
            "cleaned": True,
            "cleaned_at": _now(),
            "cleaned_freed_bytes": freed_bytes,
        }
    _update_job_fields(state_dir, safe_id, updates)
    return {
        "ok": True,
        "job_id": safe_id,
        "cleaned": True,
        "removed_paths": removed_paths,
        "freed_bytes": freed_bytes,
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
        self.build = build_hash(Path(__file__).resolve())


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

    def _handle_job_get(self, state_dir: Path, parts: list[str], query: str) -> None:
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
            if _has_query_param(query, "offset"):
                offset = _query_int(query, "offset", 0)
                max_bytes = _clamp_max_bytes(_query_int(query, "max_bytes", LOG_TAIL_LIMIT))
                chunk = read_log_chunk(state_dir, job_id, offset=offset, max_bytes=max_bytes)
                self._send(200, {"log": chunk["text"], **chunk})
                return
            tail = _query_int(query, "tail", LOG_TAIL_LIMIT)
            self._send(200, {"log": read_log(state_dir, job_id, tail)})
            return
        if len(parts) == 3 and parts[2] == "telemetry":
            log_offset = _query_int(query, "log_offset", 0)
            vram_offset = _query_int(query, "vram_offset", 0)
            max_bytes = _clamp_max_bytes(_query_int(query, "max_bytes", LOG_TAIL_LIMIT))
            telemetry = job_telemetry(
                state_dir,
                job_id,
                log_offset=log_offset,
                vram_offset=vram_offset,
                max_bytes=max_bytes,
            )
            self._send(200 if telemetry else 404, telemetry or {"error": "job 不存在"})
            return
        if len(parts) == 3 and parts[2] == "manifest":
            self._send(200, {"files": job_manifest(state_dir, job_id)})
            return
        self._send(404, {"error": "not found"})

    def _check_request(self, path: str) -> bool:
        hosts = self.headers.get_all("Host")
        if hosts and (len(hosts) != 1 or _extract_host(hosts[0]) not in ALLOWED_HOSTS):
            self._send(403, {"error": "forbidden host"})
            return False
        words = (self.requestline or "").split()
        raw_path = (words[1] if len(words) >= 2 else path).partition("?")[0]
        if not _is_normalized_path(raw_path) or not _is_normalized_path(path):
            self._send(400, {"error": "invalid path"})
            return False
        return True

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
        path, _, query = self.path.partition("?")
        if not self._check_request(path):
            return
        state_dir = self.server.state_dir  # type: ignore[attr-defined]
        if path == "/health":
            build = getattr(self.server, "build", None) or build_hash(Path(__file__).resolve())
            payload = version_payload()
            payload.update({
                "ok": True,
                "pid": os.getpid(),
                "time": _now(),
                "build": build,
                "running_jobs": _running_jobs_count(state_dir),
            })
            self._send(200, payload)
            return
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        if path == "/jobs":
            self._send(200, {"jobs": list_jobs(state_dir)})
            return
        parts = path.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == "jobs":
            self._handle_job_get(state_dir, parts, query)
            return
        self._send(404, {"error": "not found"})

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None or raw_length == "":
            length = 0
        elif raw_length.isascii() and raw_length.isdigit():
            length = int(raw_length)
        else:
            self._send(400, {"error": "Content-Length 非法"})
            return None
        if length > MAX_BODY_BYTES:
            self._send(413, {"error": "请求体过大"})
            return None
        if length > 0 and not _is_json_content_type(self.headers.get("Content-Type") or ""):
            self._send(415, {"error": "Content-Type 必须为 application/json"})
            return None
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            self._send(400, {"error": "body 不是 JSON"})
            return None
        if not isinstance(payload, dict):
            self._send(400, {"error": "body 必须是对象"})
            return None
        return payload

    def _handle_job_post(self, state_dir: Path, parts: list[str]) -> None:
        try:
            job_id = _validate_job_id(parts[1])
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
            return
        if parts[2] == "stop":
            self._send(200, stop_job(state_dir, job_id))
            return
        if parts[2] == "cleanup":
            try:
                result = cleanup_job_artifacts(state_dir, job_id)
            except FileNotFoundError as exc:
                self._send(404, {"error": str(exc)})
                return
            except JobBusyError as exc:
                self._send(409, {"error": str(exc), "code": GPU_BUSY_EXIT_CODE})
                return
            except (ValueError, OSError) as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(200, result)
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
        path = self.path.partition("?")[0]
        if not self._check_request(path):
            return
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        state_dir = self.server.state_dir  # type: ignore[attr-defined]
        payload = self._read_json_body()
        if payload is None:
            return
        if path == "/jobs":
            try:
                job = start_job(state_dir, payload)
            except GpuBusyError as exc:
                self._send(409, {
                    "error": str(exc),
                    "code": GPU_BUSY_EXIT_CODE,
                    "blocking_job_id": exc.blocking_job_id,
                })
                return
            except (ValueError, OSError) as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(202, job)
            return
        parts = path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "jobs":
            self._handle_job_post(state_dir, parts)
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


def _has_query_param(query: str, key: str) -> bool:
    for item in query.split("&"):
        if not item:
            continue
        name, _, _ = item.partition("=")
        if name == key:
            return True
    return False


def _query_int(query: str, key: str, default: int) -> int:
    for item in query.split("&"):
        name, _, value = item.partition("=")
        if name == key and value.isascii() and value.isdigit():
            return int(value)
    return default


def _extract_host(raw: str) -> str:
    value = raw.strip().lower()
    if value.startswith("["):
        end = value.find("]")
        if end == -1:
            return ""
        rest = value[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isascii() and rest[1:].isdigit()):
            return ""
        return value[: end + 1]
    host, sep, port = value.partition(":")
    if sep and (not port.isascii() or not port.isdigit()):
        return ""
    return host


def _is_normalized_path(path: str) -> bool:
    lowered = path.lower()
    return (
        path.startswith("/")
        and "//" not in path
        and ".." not in path
        and "\\" not in path
        and "%2e" not in lowered
        and "%2f" not in lowered
        and "%5c" not in lowered
    )


def _is_json_content_type(header: str) -> bool:
    return header.split(";", 1)[0].strip().lower() == "application/json"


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
        "build": server.build,
        "started_at": _now(),
    })

    def _stop(signum: int, frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        _close_all_job_lock_fds()
        # 不得在此清理 locks/gpu.owner：经 pass_fds 继承 gpu.lock 的子进程可能仍存活。
        if read_state(state_dir).get("pid") == os.getpid():
            for path in (_state_path(state_dir), _token_path(state_dir)):
                path.unlink(missing_ok=True)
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
