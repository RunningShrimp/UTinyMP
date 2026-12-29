"""后台任务启动与回收（host 模式）。

R1：不自发杀进程。worker 被杀时训练子进程可能还活着（孤儿），
这种情况只记事件、保持任务 running，绝不把还活着的训练标成失败，更不杀它。
唯一的例外是**人工显式命令** `ftflow stop`——那是人明确要求停，走
`stop_job`，与平台自发杀进程是两回事。

进程组探针用 os.killpg(pgid, 0)：信号 0 只探测不杀（POSIX）。
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ftflow.adapters import container
from ftflow.core import chat, jobs, locks, runner
from ftflow.core.errors import EXIT_INTERNAL, FtwError
from ftflow.deploy import remote_playground

PID_DIR = "state/jobs"
HEARTBEAT_DIR = "state/heartbeat"
INTERNAL_EXIT = EXIT_INTERNAL
WORKER_MODULE = "ftflow.supervisor.worker"
PS_TIMEOUT = 5
# 人工停止的宽限期：先 SIGTERM 让它自己收尾（存 checkpoint），超时才升级。
STOP_GRACE_S = 10
NO_PID_GRACE_S = 60.0
STOP_POLL_S = 0.2
# 心跳超过这个年龄就当 worker 已死（worker 每 5 秒刷新，NFR-13 ≤10 秒）。
HEARTBEAT_STALE_S = 120
# 容器 stop 的客户端超时 = 优雅期 + 缓冲：别把容器运行时客户端掐死在半路。
CONTAINER_STOP_EXTRA_TIMEOUT_S = 30
# 远端派发任务的 kind 后缀（deploy.dispatch.REMOTE_KIND = "train.remote"）：
# 进程在远端容器里，本地没有 pid 文件是设计而非异常。
REMOTE_KIND_SUFFIX = ".remote"


def is_remote_job(job: Any) -> bool:
    """远端派发的任务：存活由 dispatch 的失联判定管（60s 无联系标 lost），
    本地 reap 不看 pid 文件，更不能按「无 pid」判失败——2026-11-16 真实数据
    全流程实测抓出：ftflow status 的 reap 在远端训练进行到 63s 时把任务标
    failed/9（远端实际 succeeded），就是这里的分支缺了远端豁免。"""
    return job.kind.endswith(REMOTE_KIND_SUFFIX)


@dataclass(frozen=True)
class PidInfo:
    """pid 文件里的一条记录：worker 进程与它所在的进程组。"""

    pid: int
    pgid: int | None = None


def pid_path(root: Path, job_id: str) -> Path:
    return root / PID_DIR / f"{job_id}.pid"


def heartbeat_path(root: Path, job_id: str) -> Path:
    return root / HEARTBEAT_DIR / f"{job_id}.json"


def _is_zombie(pid: int) -> bool:
    """探测 pid 是否为 zombie（STAT 以 Z 开头）；ps 不可用时保守返回 False。"""
    try:
        completed = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=PS_TIMEOUT,
            check=False,
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if completed.returncode != 0:
        return False
    stat_text = completed.stdout.strip()
    return bool(stat_text) and stat_text.startswith("Z")


def alive(pid: int) -> bool:
    """os.kill(pid, 0) 并排除 zombie：进程在且非 Z 则 True；无权限也按存活算。"""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return not _is_zombie(pid)


def _group_only_zombies(pgid: int) -> bool:
    """仅当 ps 明确查到组成员且全部为 Z 态时返回 True（其余保守返回 False）。"""
    try:
        completed = subprocess.run(
            ["ps", "-eo", "pgid=,stat="],
            capture_output=True,
            text=True,
            timeout=PS_TIMEOUT,
            check=False,
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if completed.returncode != 0:
        return False
    saw_member = False
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        if int(parts[0]) != pgid:
            continue
        saw_member = True
        if not parts[1].startswith("Z"):
            return False
    return saw_member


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
    return not _group_only_zombies(pgid)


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


def terminal_refs(job: jobs.Job, status: str) -> list[str]:
    """终态回填的证据路径（相对工作区）：run 目录五件套优先，日志兜底。"""
    refs: list[str] = []
    if job.run_dir:
        base = f"projects/{job.project}/{job.run_dir}"
        refs.append(f"{base}/summary.json")
        if status == "failed":
            refs.append(f"{base}/error.json")
    if job.log_path:
        refs.append(job.log_path)
    return refs


# 兼容旧调用方（api/cli/tests 中的 service._terminal_refs）。
_terminal_refs = terminal_refs


def notify_job_terminal(
    root: Path,
    job_id: str,
    status: str | None = None,
    summary: str = "",
    refs: list[str] | None = None,
) -> None:
    """supervisor → 会话域的终态回填钩子（唯一出口，T-M1-13）。

    supervisor→core 是合法方向（§3.1）；钩子异常一律吞掉并记警告——
    Job 状态迁移已落库，会话回填失败不能反过来影响它（§3.4 #3）。
    只传值类型与路径，不传连接与大对象。status/refs 缺省时自动按库中终态补齐。
    """
    try:
        resolved_status = status
        resolved_refs = refs
        if resolved_status is None or resolved_refs is None:
            job = jobs.get_job(root, job_id)
            if resolved_status is None:
                resolved_status = job.status
            if resolved_refs is None:
                resolved_refs = terminal_refs(job, resolved_status)
        chat.on_job_terminal(
            root,
            job_id=job_id,
            status=resolved_status,
            summary=summary,
            refs=resolved_refs,
        )
    except Exception as exc:  # 会话域故障（库损坏等）不影响 Job 终态本身
        print(f"警告：任务 {job_id} 的会话终态回填失败：{exc}", file=sys.stderr)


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
        if kind == runner.KIND_SERVE and argv is None and port_value is not None:
            base_argv = runner.serve_argv(project_dir, port_value)
        if kind in (runner.KIND_MODEL_EXPORT, runner.KIND_DISTILL, runner.KIND_MODEL_PULL):
            needs_job_id = (
                kind == runner.KIND_MODEL_EXPORT
                and "ftflow.runtime.model_export_cli" in base_argv
                and "--job-id" not in base_argv
            ) or (
                kind == runner.KIND_MODEL_PULL
                and "ftflow.runtime.model_pull_cli" in base_argv
                and "--job-id" not in base_argv
            )
            if needs_job_id:
                base_argv = [*base_argv, "--job-id", job_id]
            jobs.create_job(
                root,
                job_id,
                name,
                kind,
                f"{command}（detached）",
                log_relative,
                argv=base_argv,
                port=port_value,
                run_dir=None,
            )
        else:
            run_opts = replace(options or runner.RunOptions(), job_id=job_id)
            run = runner.prepare_run(project_dir, kind, base_argv, settings, options=run_opts)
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
        if callable(getattr(child, "wait", None)):
            threading.Thread(
                target=_reap_child,
                args=(child,),
                name=f"ftflow-reap-{job_id}",
                daemon=True,
            ).start()
        try:
            write_pid_file(root, job_id, child.pid, _child_pgid(child))
        except OSError as exc:
            # worker 已起但 pid 落不了盘：杀掉并落失败，别留一个无法 reap/stop 的 running。
            with contextlib.suppress(OSError):
                _signal_group(_child_pgid(child), signal.SIGKILL)
            jobs.mark_finished(
                root, job_id, runner.INTERNAL_EXIT, reason=f"写 pid 文件失败：{exc}"
            )
            raise FtwError(
                f"写 pid 文件失败：{exc}",
                code=runner.INTERNAL_EXIT,
                hint="检查 state/pids 目录权限与磁盘空间",
            ) from exc
    return jobs.get_job(root, job_id)


def name_container(argv: list[str], job_id: str) -> list[str]:
    """给 podman/docker run 加上确定性容器名：daemon status 靠它把任务对到容器 ID。"""
    if (
        not argv
        or not any(tok in Path(argv[0]).name for tok in container.ENGINE_ORDER)
        or "--name" in argv
    ):
        return argv
    index = argv.index("run") if "run" in argv else 0
    return argv[: index + 1] + ["--name", runner.container_name(job_id)] + argv[index + 1 :]


def _reap_child(child: Any) -> None:
    """守护线程等待 detached worker 退出，及时回收避免在常驻进程下滞留僵尸进程。"""
    with contextlib.suppress(OSError, ValueError):
        child.wait()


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


def _file_age_s(path: Path) -> int | None:
    """文件距今多少秒；拿不到 mtime 返回 None（不假装新鲜）。

    用 mtime 不用心跳 JSON 里的 at 字段：mtime 由内核在写入时落定，不依赖
    文件内容可解析（坏文件也能算年龄），同机读写也没有时钟偏差问题。
    """
    try:
        return max(0, int(time.time() - path.stat().st_mtime))
    except OSError:
        return None


def _heartbeat_says_dead(root: Path, job_id: str, info: PidInfo) -> bool:
    """pid 复用探测：pid 文件说活、心跳说死时信心跳。

    worker 每 5 秒刷新心跳（NFR-13）；两信号任一命中即按 worker 已死处理：
    - 心跳里的 pid 与 pid 文件不一致 → pid 已被别的进程复用，旧 worker 没了；
    - 心跳年龄超过 HEARTBEAT_STALE_S → worker 早就不该静默这么久。
    心跳缺失但 pid 文件还新鲜时可能是启动竞态（pid 文件先落、首个心跳未写），
    只有 pid 文件自己也超过容忍期才判死，保守不误杀刚起的任务。
    """
    beat = read_heartbeat(root, job_id)
    if beat is None:
        pid_file_age = _file_age_s(pid_path(root, job_id))
        return pid_file_age is not None and pid_file_age > HEARTBEAT_STALE_S
    beat_pid = beat.get("pid")
    if isinstance(beat_pid, int) and beat_pid != info.pid:
        return True
    age = _file_age_s(heartbeat_path(root, job_id))
    return age is not None and age > HEARTBEAT_STALE_S


def _note_orphan(root: Path, job: jobs.Job, info: PidInfo, pgid: int) -> None:
    """worker 没了但训练进程组还活着：记事件、保持 running，并给出可查的提示。

    不杀孤儿（AGENTS R1），也不把任务标失败：训练还在跑，状态必须如实。
    """
    reason = (
        f"worker 进程 {info.pid} 已消失，但训练进程组 pgid={pgid} 仍在运行；"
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
            {"pid": info.pid, "pgid": pgid},
        ),
    )
    print(
        f"警告：任务 {job.id} 的 worker 已退出，但训练进程组 pgid={pgid} 还在跑；"
        f"用 `ps -o pid,ppid,pgid,stat,command -g {pgid}` 查看，平台不会主动杀它。",
        file=sys.stderr,
    )


def _mark_reaped_failed(root: Path, job: jobs.Job, pid_file: Path) -> jobs.Job | None:
    log_path = root / job.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n[reap] worker 失联且进程组已结束：终态 failed，退出码未知（不能确认成功）\n")
    reason = "worker 已失联，进程组自行结束，退出码未知（不能确认成功）"
    try:
        # 9 只是 mark_finished 必填的占位值，语义以事件文案为准：退出码未知。
        jobs.mark_finished(root, job.id, INTERNAL_EXIT, reason=reason)
    except FtwError:
        return None  # worker 刚好自己收尾了，状态已经落地
    pid_file.unlink(missing_ok=True)
    finished = jobs.get_job(root, job.id)
    notify_job_terminal(
        root,
        job.id,
        finished.status,
        summary=reason,
        refs=terminal_refs(finished, finished.status),
    )
    return finished


def _reap_one(root: Path, job: jobs.Job) -> jobs.Job | None:
    """检查单个 running 本地任务；若 worker 与进程组均已消失则判 failed。"""
    path = pid_path(root, job.id)
    if not path.is_file():
        # mark_running 之后、写 pid 之前崩溃会留下「running 但无 pid」；
        # 超过宽限仍无 pid 就判失败，否则同工程会一直被并发锁挡在 17。
        if runner.elapsed_seconds(job.started_at) > NO_PID_GRACE_S:
            try:
                jobs.mark_finished(
                    root,
                    job.id,
                    runner.INTERNAL_EXIT,
                    reason="running 但 pid 文件缺失，超过宽限判失败",
                )
            except FtwError:
                return None  # worker 刚好自己收尾了，状态已经落地
            return jobs.get_job(root, job.id)
        return None
    info = read_pid_file(root, job.id)
    if info is None:
        return None
    # 旧格式 pid 文件只有 pid：worker 是组长（start_new_session），按 pgid=pid 探测。
    pgid = info.pgid if info.pgid is not None else info.pid
    worker_alive = alive(info.pid) and not _heartbeat_says_dead(root, job.id, info)
    group_alive_flag = group_alive(pgid)
    if group_alive_flag and not worker_alive:
        _note_orphan(root, job, info, pgid)
        return None
    if worker_alive or group_alive_flag:
        return None
    return _mark_reaped_failed(root, job, path)


def _sweep_stale_pids(root: Path, active_ids: set[str]) -> None:
    """清理已终态或记录已不存在的残留 .pid；绝不误删仍在跑的新任务 pid。"""
    pid_dir = root / PID_DIR
    if not pid_dir.is_dir() or not jobs.store_path(root).is_file():
        return
    for path in pid_dir.glob("*.pid"):
        job_id = path.stem
        if job_id in active_ids:
            continue
        try:
            job = jobs.get_job(root, job_id)
        except FtwError as exc:
            if "不存在" in exc.message:
                path.unlink(missing_ok=True)
            continue
        if job.status in jobs.TERMINAL_STATUSES:
            path.unlink(missing_ok=True)


def _is_remote_playground_job(root: Path, job: jobs.Job) -> bool:
    """远端 GPU Playground 仍使用 serve.http，靠元数据文件区分以免被本地 reap 误判死亡。"""
    if job.kind != runner.KIND_SERVE:
        return False
    try:
        return remote_playground.read_remote_meta(root, job.id) is not None
    except FtwError:
        # 元数据路径异常（如符号链接）时保守跳过，避免单条异常阻断全局 reap 或误杀。
        return True


def reap(root: Path) -> list[jobs.Job]:
    """把「进程已消失但仍是 running」的任务标 failed；顺带清理已结束任务的 pid 文件。

    worker 没了但训练进程组还在时，任务保持 running（只记事件）：
    训练还活着就不能说它失败，更不能杀它（AGENTS R1）。
    拿不到真实退出码就不许说成功：终态 failed，但事件如实写「退出码未知」。
    """
    active = jobs.active_jobs(root)
    active_ids = {job.id for job in active}
    reaped: list[jobs.Job] = []
    for job in active:
        if job.status != "running" or is_remote_job(job) or _is_remote_playground_job(root, job):
            # lost 或远端任务本地无 pid 文件属设计：reap 不越权（R1 同理）。
            continue
        finished = _reap_one(root, job)
        if finished is not None:
            reaped.append(finished)
    _sweep_stale_pids(root, active_ids)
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


def _detect_job_container_engine(job: jobs.Job) -> container.ContainerEngine:
    """从任务 argv[0] 推导容器引擎；缺失或非容器命令时回退 detect_engine()。"""
    if job.argv:
        name = Path(job.argv[0]).name
        if "docker" in name:
            return "docker"
        if "podman" in name:
            return "podman"
    return container.detect_engine()


def _run_container_stop(
    engine: container.ContainerEngine, binary: str, job_id: str, grace_s: int
) -> str | None:
    """调一次容器 stop（podman --timeout / docker --time）；返回失败原因，None 表示成功。

    宽限参数给容器内进程优雅收尾；客户端超时再加缓冲，别把运行时客户端掐死在半路。
    容器名确定性来自 runner.container_name（与 run 时 --name 一致）。
    """
    args = container.stop_args(engine, runner.container_name(job_id), grace_s)
    try:
        completed = subprocess.run(
            [binary, *args],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=max(1, grace_s) + CONTAINER_STOP_EXTRA_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{engine} stop 失败：{exc}"
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "").strip()[:200]
        return f"{engine} stop 退出码 {completed.returncode}：{tail}"
    return None


def _stop_container_gracefully(root: Path, job: jobs.Job, grace_s: int) -> None:
    """容器任务在发组信号前先让容器运行时优雅停：SIGTERM 由运行时代理给容器内进程。

    不先停容器的话，SIGKILL 只能杀掉运行时客户端，容器里的训练还活着而锁已放。
    失败不阻断后面的组杀兜底（那仍是最后一道），只留警告事件与日志。
    真实容器运行时行为（SIGTERM 代理、conmon/containerd 托管）需目标机验证，本机只保证调用序。
    """
    if not job.kind.endswith(".container"):
        return

    failure: str | None
    try:
        engine = _detect_job_container_engine(job)
        binary = container.runtime_binary(engine)
    except FtwError as exc:
        failure = f"容器运行时不可用：{exc.message}"
    else:
        failure = _run_container_stop(engine, binary, job.id, grace_s)
    if failure is None:
        return
    jobs.append_event(
        root,
        jobs.Event(
            job.id,
            job.status,
            job.status,
            jobs.ACTOR_SYSTEM,
            f"容器优雅停止失败，继续组杀兜底：{failure}",
        ),
    )
    print(f"警告：任务 {job.id} 的容器优雅停止失败：{failure}", file=sys.stderr)


def stop_job(root: Path, job_id: str, grace_s: int = STOP_GRACE_S) -> dict[str, Any]:
    """人工停一个后台任务：容器先优雅停，再 SIGTERM 进程组，宽限期后 SIGKILL。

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
    _stop_container_gracefully(root, job, grace_s)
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
    # 宽限期内 worker 可能已抢先 mark_finished：cancel 只对未终态的任务做，
    # 撞上终态时如实注明 already_finished，status 回填库里真实终态（别让 CLI 报「已取消」）。
    final_status = jobs.get_job(root, job_id).status
    if final_status not in {"queued", "running", "lost"}:
        # worker 已自己收尾（写了 summary/状态），不能再盖一层 cancelled。
        pid_path(root, job_id).unlink(missing_ok=True)
        finished = jobs.get_job(root, job_id)
        notify_job_terminal(
            root,
            job_id,
            final_status,
            summary=f"人工停止到达时任务已自行结束（{final_status}）",
            refs=terminal_refs(finished, final_status),
        )
        return {
            "job_id": job_id,
            "pgid": pgid,
            "signalled": signalled,
            "forced": forced,
            "already_finished": True,
            "status": final_status,
        }
    jobs.cancel(root, job_id, "人工停止（ftflow stop）")
    pid_path(root, job_id).unlink(missing_ok=True)
    _mark_run_cancelled(root, job)
    notify_job_terminal(
        root,
        job_id,
        "cancelled",
        summary="人工停止（ftflow stop）：进程已按宽限策略终止",
        refs=terminal_refs(job, "cancelled"),
    )
    return {
        "job_id": job_id,
        "pgid": pgid,
        "signalled": signalled,
        "forced": forced,
        "already_finished": False,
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
