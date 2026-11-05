"""后台任务启动与回收（host 模式）。

R1：不自发杀进程。worker 被杀时训练子进程可能还活着（孤儿），
这种情况只记事件、保持任务 running，绝不把还活着的训练标成失败，更不杀它。
唯一的例外是**人工显式命令** `ftflow stop`——那是人明确要求停，走
`stop_job`，与平台自发杀进程是两回事。

进程组探针用 os.killpg(pgid, 0)：信号 0 只探测不杀（POSIX）。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftflow.core import jobs, locks, runner
from ftflow.core.errors import FtwError

PID_DIR = "state/jobs"
HEARTBEAT_DIR = "state/heartbeat"
INTERNAL_EXIT = 9
WORKER_MODULE = "ftflow.supervisor.worker"
PS_TIMEOUT = 5
# 人工停止的宽限期：先 SIGTERM 让它自己收尾（存 checkpoint），超时才升级。
STOP_GRACE_S = 10
STOP_POLL_S = 0.2


@dataclass(frozen=True)
class PidInfo:
    """pid 文件里的一条记录：worker 进程与它所在的进程组。"""

    pid: int
    pgid: int | None = None


def pid_path(root: Path, job_id: str) -> Path:
    return root / PID_DIR / f"{job_id}.pid"


def heartbeat_path(root: Path, job_id: str) -> Path:
    return root / HEARTBEAT_DIR / f"{job_id}.json"


def alive(pid: int) -> bool:
    """os.kill(pid, 0)：进程在则 True；无权限也按存活算。"""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def group_alive(pgid: int) -> bool:
    """进程组里还有活进程吗？信号 0 只探测，不杀任何进程（AGENTS R1）。"""
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def read_pid_file(root: Path, job_id: str) -> PidInfo | None:
    """读 pid 文件；解析不出来返回 None（宁可不动，也不误杀活着的任务）。"""
    path = pid_path(root, job_id)
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        pid = payload.get("pid")
        pgid = payload.get("pgid")
        if not isinstance(pid, int):
            return None
        return PidInfo(pid=pid, pgid=pgid if isinstance(pgid, int) else None)
    try:
        return PidInfo(pid=int(text))
    except ValueError:
        return None


def write_pid_file(root: Path, job_id: str, pid: int, pgid: int | None) -> None:
    """原子写 pid 文件：先写临时文件再 replace，避免半截文件被当成 pid=0。"""
    path = pid_path(root, job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pid": pid, "pgid": pgid, "job_id": job_id, "written_at": runner.timestamp()}
    temp = path.with_suffix(".pid.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def _child_pgid(child: subprocess.Popen[bytes]) -> int:
    """worker 的进程组 id；start_new_session 让它自己当组长，pgid == pid。"""
    try:
        return os.getpgid(child.pid)
    except (ProcessLookupError, OSError):
        return child.pid


def start_detached(
    root: Path,
    name: str,
    kind: str,
    command: str,
    *,
    argv: list[str] | None = None,
    port: int | None = None,
    options: runner.RunOptions | None = None,
) -> jobs.Job:
    """起一个独立会话的后台 Worker；立即返回 running 的 Job。

    锁在这里拿，fd 传给 Worker 与它的子进程：
    锁随训练进程存活而保持，Worker 被杀也不会让 GPU 提前放空（AGENTS R6）。
    """
    project_dir = root / "projects" / name
    settings = runner.runtime_settings(project_dir)
    resources = runner.lock_resources(kind, name, settings.gpu)
    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    with locks.acquire(root, resources) as held:
        runner.reject_concurrent(root, name)
        base_argv = argv if argv is not None else list(
            runner.describe_for_kind(project_dir, kind)[2]
        )
        base_argv = name_container(base_argv, job_id)
        port_value = port if port is not None else runner.port_from_command(command)
        if kind == runner.KIND_SERVE and port_value is not None:
            base_argv = runner.serve_argv(project_dir, port_value)
        run = runner.prepare_run(project_dir, kind, base_argv, settings, options=options)
        jobs.create_job(
            root,
            job_id,
            name,
            kind,
            f"{command}（detached）",
            log_relative,
            argv=run.argv,
            port=port_value if port_value is not None else runner.port_from_argv(run.argv),
            run_dir=runner.relative_path(run.run_dir, project_dir),
        )
        runner.write_credentials(project_dir, run, job_id, log_relative, attempt=1)
        runner.write_run_state(run.run_dir, job_id, "running", "starting")
        jobs.mark_running(root, job_id)
        child = _spawn_worker(root, job_id, held.fds())
        write_pid_file(root, job_id, child.pid, _child_pgid(child))
    return jobs.get_job(root, job_id)


def name_container(argv: list[str], job_id: str) -> list[str]:
    """给 podman run 加上确定性容器名：daemon status 靠它把任务对到容器 ID。"""
    if not argv or "podman" not in Path(argv[0]).name or "--name" in argv:
        return argv
    index = argv.index("run") if "run" in argv else 0
    return argv[: index + 1] + ["--name", runner.container_name(job_id)] + argv[index + 1 :]


def _spawn_worker(root: Path, job_id: str, fds: tuple[int, ...]) -> subprocess.Popen[bytes]:
    """起后台 Worker；失败时把任务标失败并抛出可读错误。"""
    argv = [sys.executable, "-m", WORKER_MODULE, str(root), job_id]
    env = dict(os.environ)
    env["FTFLOW_LOCK_FDS"] = ",".join(str(fd) for fd in fds)
    try:
        return subprocess.Popen(
            argv,
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
            pass_fds=fds,
            env=env,
        )
    except OSError as exc:
        jobs.mark_finished(root, job_id, INTERNAL_EXIT)
        raise FtwError(f"后台任务启动失败：{exc}", hint="检查 venv 里的 ftflow 是否可用") from exc


def _note_orphan(root: Path, job: jobs.Job, info: PidInfo) -> None:
    """worker 没了但训练进程组还活着：记事件、保持 running，并给出可查的提示。

    不杀孤儿（AGENTS R1），也不把任务标失败：训练还在跑，状态必须如实。
    """
    reason = (
        f"worker 进程 {info.pid} 已消失，但训练进程组 pgid={info.pgid} 仍在运行；"
        "按 R1 不杀进程，等待其自然结束"
    )
    last = jobs.last_event(root, job.id)
    if last is not None and last.get("reason") == reason:
        return
    jobs.append_event(
        root,
        jobs.Event(
            job.id,
            job.status,
            job.status,
            jobs.ACTOR_SYSTEM,
            reason,
            {"pid": info.pid, "pgid": info.pgid},
        ),
    )
    print(
        f"警告：任务 {job.id} 的 worker 已退出，但训练进程组 pgid={info.pgid} 还在跑；"
        f"用 `ps -o pid,ppid,pgid,stat,command -g {info.pgid}` 查看，平台不会主动杀它。",
        file=sys.stderr,
    )


def reap(root: Path) -> list[jobs.Job]:
    """把「进程已消失但仍是 running」的任务标 failed；顺带清理已结束任务的 pid 文件。

    worker 没了但训练进程组还在时，任务保持 running（只记事件）：
    训练还活着就不能说它失败，更不能杀它（AGENTS R1）。
    """
    reaped: list[jobs.Job] = []
    for job in jobs.list_jobs(root, limit=100):
        path = pid_path(root, job.id)
        if job.status != "running":
            path.unlink(missing_ok=True)
            continue
        if not path.is_file():
            continue
        info = read_pid_file(root, job.id)
        if info is None:
            continue
        worker_alive = alive(info.pid)
        group_alive_flag = group_alive(info.pgid) if info.pgid else False
        if group_alive_flag and not worker_alive:
            _note_orphan(root, job, info)
            continue
        if worker_alive or group_alive_flag:
            continue
        log_path = root / job.log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n[reap] 进程已消失但任务未收尾，标记 failed\n")
        try:
            jobs.mark_finished(root, job.id, INTERNAL_EXIT)
        except FtwError:
            continue  # worker 刚好自己收尾了，状态已经落地
        path.unlink(missing_ok=True)
        reaped.append(jobs.get_job(root, job.id))
    return reaped


def group_members(pgid: int) -> list[int]:
    """进程组里的 pid 列表；ps 不可用时返回空列表（拿不到就当没有别的成员）。"""
    if pgid <= 0:
        return []
    try:
        completed = subprocess.run(
            ["ps", "-eo", "pid=,pgid="],
            capture_output=True,
            text=True,
            timeout=PS_TIMEOUT,
            check=False,
            start_new_session=True,  # ps 自己不要落进被查的进程组
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    members: list[int] = []
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        if int(parts[1]) == pgid:
            members.append(int(parts[0]))
    return members


def stop_job(root: Path, job_id: str, grace_s: int = STOP_GRACE_S) -> dict[str, Any]:
    """人工停一个后台任务：SIGTERM 进程组，宽限期后 SIGKILL，状态记 cancelled。

    这是**显式的人工命令**（`ftflow stop`），与 R1 不冲突：R1 禁止的是
    平台自发去杀在跑的训练；这里正是人明确要求停。

    宽限期内进程自己退掉就不升级到 SIGKILL，尽量让它保存 checkpoint。
    """
    job = jobs.get_job(root, job_id)
    if job.status not in {"running", "queued"}:
        raise FtwError(
            f"任务不在跑，无法停止：{job.status}",
            hint="用 ftflow status 看任务状态",
        )
    info = read_pid_file(root, job_id)
    if info is None:
        raise FtwError(
            f"找不到任务 {job_id} 的进程记录",
            hint="任务可能已结束；用 ftflow status 确认",
        )
    pgid = info.pgid or info.pid
    signalled = False
    if group_alive(pgid):
        _signal_group(pgid, signal.SIGTERM)
        signalled = True
        deadline = time.monotonic() + max(0, grace_s)
        while time.monotonic() < deadline and group_alive(pgid):
            time.sleep(STOP_POLL_S)
    forced = False
    if group_alive(pgid):
        _signal_group(pgid, signal.SIGKILL)
        forced = True
    jobs.cancel(root, job_id, "人工停止（ftflow stop）")
    pid_path(root, job_id).unlink(missing_ok=True)
    _mark_run_cancelled(root, job)
    return {
        "job_id": job_id,
        "pgid": pgid,
        "signalled": signalled,
        "forced": forced,
        "status": "cancelled",
    }


def _mark_run_cancelled(root: Path, job: jobs.Job) -> None:
    """把运行目录的状态改成 cancelled：worker 被 SIGTERM 打断，收不了尾。

    PRD US-MGR-002 要求 stop 后 status.json 落 cancelled；worker 的
    finally 跑不到，只能由这里补。
    """
    if not job.run_dir:
        return
    run_dir = root / "projects" / job.project / job.run_dir
    if not run_dir.is_dir():
        return
    runner.write_run_state(run_dir, job.id, "cancelled", "stopped")
    summary_path = run_dir / "summary.json"
    payload: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            payload = loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            payload = {}
    payload.update({"job_id": job.id, "status": "cancelled", "exit_code": None})
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _signal_group(pgid: int, sig: signal.Signals) -> None:
    """给整个进程组发信号；组已消失不算错误。"""
    if pgid <= 0:
        return
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def read_heartbeat(root: Path, job_id: str) -> dict[str, Any] | None:
    """读一个任务的心跳；没有文件或文件坏了返回 None。"""
    path = heartbeat_path(root, job_id)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def list_heartbeats(root: Path) -> list[dict[str, Any]]:
    """列出所有心跳（daemon status 用）。"""
    base = root / HEARTBEAT_DIR
    if not base.is_dir():
        return []
    beats: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            beats.append(payload)
    return beats
