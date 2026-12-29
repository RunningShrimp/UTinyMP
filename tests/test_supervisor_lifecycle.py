"""后台托管的生命周期：心跳、有限重启、进程组存活与孤儿训练。"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from ftflow.core import jobs, runner
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project
from ftflow.supervisor import monitor, service, worker
from ftflow.supervisor.worker import _should_retry


def prepare(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    return root, project


def set_restart_policy(project: Path, maximum: int, backoff: list[int]) -> None:
    """在工程 Spec 里写重启策略（runtime 段是唯一的声明处）。"""
    path = project / "project.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "host", "restart": {"max": maximum, "backoff_s": backoff}}
    path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")


def wait_for(predicate, timeout: float = 20.0) -> bool:  # type: ignore[no-untyped-def]
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def wait_finished(root: Path, job_id: str, timeout: float = 20.0) -> jobs.Job:
    wait_for(lambda: jobs.get_job(root, job_id).status != "running", timeout)
    return jobs.get_job(root, job_id)


def test_heartbeat_is_written_while_job_runs(tmp_path: Path) -> None:
    """后台任务运行期间心跳每几秒刷新一次（NFR-13）。"""
    root, project = prepare(tmp_path)
    (project / "build_data.py").write_text(
        "import time\ntime.sleep(3)\nprint('slow build done')\n", encoding="utf-8"
    )
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")

    assert wait_for(lambda: service.heartbeat_path(root, job.id).is_file())
    beat = service.read_heartbeat(root, job.id)
    assert beat is not None
    assert beat["job_id"] == job.id
    assert beat["pgid"] > 0
    assert beat["phase"] in {"starting", "running"}
    assert service.list_heartbeats(root)

    finished = wait_finished(root, job.id)
    assert finished.status == "succeeded"
    assert wait_for(lambda: not service.heartbeat_path(root, job.id).exists(), timeout=5.0)


def test_restart_policy_retries_with_backoff(tmp_path: Path) -> None:
    """可重试的退出码（内部错误 9）按 runtime.restart 上限重启，退避后仍失败才终态（NFR-14）。"""
    root, project = prepare(tmp_path)
    set_restart_policy(project, maximum=1, backoff=[0])
    counter = project / "runs.txt"
    (project / "build_data.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(counter)!r}).open('a').write('run\\n')\n"
        "raise SystemExit(9)\n",
        encoding="utf-8",
    )
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")

    finished = wait_finished(root, job.id)
    assert finished.status == "failed"
    assert counter.read_text(encoding="utf-8").count("run") == 2  # 首次 + 1 次重启

    events = jobs.list_events(root, job.id)
    restarts = [event for event in events if event["actor"] == jobs.ACTOR_SUPERVISOR]
    assert any("重启" in (event["reason"] or "") for event in restarts)
    assert any(event["detail"].get("backoff_s") == 0 for event in restarts if event["detail"])

    # ADR-0021 §2：重试退避调度点发射 train.retry.scheduled 信号并落盘
    signals = monitor.read_signals(root, job.id)
    retry_signals = [row for row in signals if row["event"] == monitor.EVENT_RETRY]
    assert len(retry_signals) == 1
    retry_sig = monitor.validate_signal(retry_signals[0])
    assert retry_sig["project"] == "demo"
    assert retry_sig["attempt"] == 1
    assert retry_sig["delay_s"] == 0
    assert "9" in retry_sig["reason"]


def test_input_error_fails_without_restart(tmp_path: Path) -> None:
    """缺数据源（退出码 4）不在可重试白名单内：不重启，立即终态 failed。"""
    root, project = prepare(tmp_path)
    set_restart_policy(project, maximum=3, backoff=[0, 0, 0])
    counter = project / "runs.txt"
    (project / "build_data.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(counter)!r}).open('a').write('run\\n')\n"
        "raise SystemExit(4)\n",
        encoding="utf-8",
    )
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")

    finished = wait_finished(root, job.id)
    assert finished.status == "failed"
    assert counter.read_text(encoding="utf-8").count("run") == 1

    events = jobs.list_events(root, job.id)
    supervisor = [event for event in events if event["actor"] == jobs.ACTOR_SUPERVISOR]
    assert not any("次重启" in (event["reason"] or "") for event in supervisor)
    assert wait_for(lambda: any(root.rglob("diagnosis.md")))
    diagnosis = next(root.rglob("diagnosis.md")).read_text(encoding="utf-8")
    assert "不在可重试白名单" in diagnosis


def test_exit_1_without_evidence_fails_without_restart(tmp_path: Path) -> None:
    """退出码 1 且日志没有 OOM 证据：救不了也不值得重试，一次都不重启。"""
    root, project = prepare(tmp_path)
    set_restart_policy(project, maximum=3, backoff=[0, 0, 0])
    counter = project / "runs.txt"
    (project / "build_data.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(counter)!r}).open('a').write('run\\n')\n"
        "print('some ordinary failure')\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")

    finished = wait_finished(root, job.id)
    assert finished.status == "failed"
    assert counter.read_text(encoding="utf-8").count("run") == 1

    assert wait_for(lambda: any(root.rglob("diagnosis.md")))
    diagnosis = next(root.rglob("diagnosis.md")).read_text(encoding="utf-8")
    assert "不在可重试白名单" in diagnosis
    payload = json.loads(
        (project / str(job.run_dir) / "recovery.json").read_text(encoding="utf-8")
    )
    assert [item["action"] for item in payload["attempts"]] == ["no_retry"]


def test_negative_signal_retried(tmp_path: Path) -> None:
    """SIGKILL（宿主返回 -9）按瞬时故障重试：不是蓄意停机，按上限重启。"""
    root, project = prepare(tmp_path)
    set_restart_policy(project, maximum=1, backoff=[0])
    counter = project / "runs.txt"
    (project / "build_data.py").write_text(
        "import os\n"
        "import signal\n"
        "from pathlib import Path\n"
        f"Path({str(counter)!r}).open('a').write('run\\n')\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n",
        encoding="utf-8",
    )
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")

    finished = wait_finished(root, job.id)
    assert finished.status == "failed"
    assert counter.read_text(encoding="utf-8").count("run") == 2  # 首次 + 1 次重启


def test_sigterm_not_retried(tmp_path: Path) -> None:
    """SIGTERM 是蓄意停机：自动重启等于复活被杀的任务，只跑一次。"""
    root, project = prepare(tmp_path)
    set_restart_policy(project, maximum=3, backoff=[0, 0, 0])
    counter = project / "runs.txt"
    (project / "build_data.py").write_text(
        "import os\n"
        "import signal\n"
        "from pathlib import Path\n"
        f"Path({str(counter)!r}).open('a').write('run\\n')\n"
        "os.kill(os.getpid(), signal.SIGTERM)\n",
        encoding="utf-8",
    )
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")

    finished = wait_finished(root, job.id)
    assert finished.status == "failed"
    assert counter.read_text(encoding="utf-8").count("run") == 1


def test_should_retry_truth_table() -> None:
    """只有信号死亡与白名单瞬时码重试；蓄意信号、timeout 与普通失败不复活。"""
    assert _should_retry(9)  # 平台内部错误
    assert _should_retry(125)  # 容器运行时瞬时错误
    assert not _should_retry(1)
    assert not _should_retry(3)
    assert not _should_retry(4)
    assert not _should_retry(124)  # timeout 平台从不构造，不收
    assert _should_retry(-1)
    assert _should_retry(-9)
    assert _should_retry(-11)
    assert not _should_retry(-2)  # SIGINT 蓄意停机
    assert not _should_retry(-15)  # SIGTERM 蓄意停机
    assert _should_retry(137)  # 容器 128+SIGKILL
    assert _should_retry(139)  # 容器 128+SIGSEGV
    assert _should_retry(134)  # 容器 128+SIGABRT
    assert not _should_retry(130)  # 128+SIGINT
    assert not _should_retry(143)  # 128+SIGTERM
    assert not _should_retry(128)  # 信号段不含 128 本身
    assert _should_retry(159)  # 128+31 是信号段上界（SIGSYS）
    assert not _should_retry(160)  # 信号段之外
    assert not _should_retry(200)  # 信号段之外且不在白名单


def write_heartbeat(
    root: Path, job_id: str, pid: int, pgid: int, age_s: float | None = None
) -> None:
    """造一份 worker 心跳；age_s 给了就把 mtime 拨老（模拟失联）。"""
    path = service.heartbeat_path(root, job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "pid": pid,
                "pgid": pgid,
                "phase": "running",
                "at": runner.timestamp(),
            }
        ),
        encoding="utf-8",
    )
    if age_s is not None:
        stamp = time.time() - age_s
        os.utime(path, (stamp, stamp))


def test_orphan_training_keeps_job_running(tmp_path: Path) -> None:
    """worker 没了但训练进程组还活着：任务保持 running，不标失败也不杀进程（AGENTS R1）。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.llamafactory", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)

    orphan = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        service.write_pid_file(root, job_id, pid=999999, pgid=orphan.pid)
        reaped = service.reap(root)
        assert reaped == []
        assert jobs.get_job(root, job_id).status == "running"
        events = jobs.list_events(root, job_id)
        assert any("进程组" in (event["reason"] or "") for event in events)
    finally:
        orphan.terminate()
        orphan.wait(timeout=10)

    assert wait_for(lambda: not service.group_alive(orphan.pid))
    reaped = service.reap(root)
    assert [job.id for job in reaped] == [job_id]
    assert jobs.get_job(root, job_id).status == "failed"


def test_reap_records_unknown_exit_when_orphan_group_ends(tmp_path: Path) -> None:
    """worker 失联后组自行结束：终态仍是 failed，但事件如实写「退出码未知」。

    没有真实退出码就不许说成功，也不许伪装成内部错误 9 的语义。
    """
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.llamafactory", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)
    service.write_pid_file(root, job_id, pid=999999, pgid=999999)

    reaped = service.reap(root)

    assert [job.id for job in reaped] == [job_id]
    assert jobs.get_job(root, job_id).status == "failed"
    events = jobs.list_events(root, job_id)
    assert "退出码未知" in (events[-1]["reason"] or "")


def test_reap_uses_heartbeat_to_detect_pid_reuse(tmp_path: Path) -> None:
    """pid 复用（心跳 pid 与 pid 文件不一致）按 worker 已死处理；组还活着走孤儿路径。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.llamafactory", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        service.write_pid_file(root, job_id, pid=child.pid, pgid=child.pid)
        # 心跳是旧 worker 写的：pid 对不上 → pid 文件里的 pid 已被复用。
        write_heartbeat(root, job_id, pid=child.pid + 1, pgid=child.pid)
        reaped = service.reap(root)
        assert reaped == []
        assert jobs.get_job(root, job_id).status == "running"  # 组活着：不误标失败也不杀
        events = jobs.list_events(root, job_id)
        assert any("进程组" in (event["reason"] or "") for event in events)
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_reap_treats_stale_heartbeat_as_dead_and_reaps(tmp_path: Path) -> None:
    """心跳超龄（>120s）即算 worker 已死：pid 活着（被复用）也能进收尾流程。

    没有这个交叉核对，复用 pid 的进程会让 reap 永远跳过，任务卡在 running。
    """
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.llamafactory", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        # pid 文件指向被复用后仍活着的 pid；旧 worker 的进程组已不存在。
        service.write_pid_file(root, job_id, pid=child.pid, pgid=999999)
        write_heartbeat(root, job_id, pid=child.pid, pgid=999999, age_s=200)
        reaped = service.reap(root)
        assert [job.id for job in reaped] == [job_id]
        assert jobs.get_job(root, job_id).status == "failed"
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_reap_keeps_job_with_fresh_matching_heartbeat_running(tmp_path: Path) -> None:
    """心跳新鲜且 pid 一致：维持现行为，任务不动（保守：不误杀活着的任务）。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.llamafactory", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        service.write_pid_file(root, job_id, pid=child.pid, pgid=child.pid)
        write_heartbeat(root, job_id, pid=child.pid, pgid=child.pid)
        assert service.reap(root) == []
        assert jobs.get_job(root, job_id).status == "running"
        events = jobs.list_events(root, job_id)
        assert not any("进程组" in (event["reason"] or "") for event in events)
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_reap_falls_back_to_pid_as_group_for_legacy_pid_files(tmp_path: Path) -> None:
    """旧格式 pid 文件没有 pgid：按 pgid=pid 探测（旧 worker 是组长），组活走孤儿路径。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.llamafactory", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)
    # 组长先退（模拟旧 worker 死），组里留下还在跑的训练进程。
    leader = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "time.sleep(2)\n",
        ],
        start_new_session=True,
    )
    try:
        assert wait_for(lambda: leader.poll() is not None, timeout=10)
        # 旧格式：pid 文件只有一行纯文本 pid，没有 pgid 字段。
        legacy_path = service.pid_path(root, job_id)
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_path.write_text(str(leader.pid), encoding="utf-8")
        reaped = service.reap(root)
        assert reaped == []
        assert jobs.get_job(root, job_id).status == "running"
        events = jobs.list_events(root, job_id)
        assert any(f"pgid={leader.pid}" in (event["reason"] or "") for event in events)

        os.killpg(leader.pid, signal.SIGTERM)
        assert wait_for(lambda: not service.group_alive(leader.pid))
        reaped = service.reap(root)
        assert [job.id for job in reaped] == [job_id]
        assert jobs.get_job(root, job_id).status == "failed"
    finally:
        try:
            os.killpg(leader.pid, signal.SIGTERM)
        except OSError:
            pass


def test_stop_job_terminates_group_and_records_cancellation(tmp_path: Path) -> None:
    """人工停止：SIGTERM 进程组，进程退出，任务记 cancelled 并留审计（US-MGR-002）。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.llamafactory", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    service.write_pid_file(root, job_id, pid=child.pid, pgid=child.pid)
    result = service.stop_job(root, job_id, grace_s=10)

    assert result["status"] == "cancelled"
    assert result["pgid"] == child.pid
    child.wait(timeout=10)
    assert not service.group_alive(child.pid)
    assert jobs.get_job(root, job_id).status == "cancelled"
    events = jobs.list_events(root, job_id)
    assert any(event["actor"] == "human" and "停止" in (event["reason"] or "") for event in events)


def test_stop_refuses_job_that_is_not_running(tmp_path: Path) -> None:
    """不在跑的任务不假装停：报状态错，退出码 2。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "data.build", "x", "state/logs/x.log")
    with pytest.raises(FtwError) as exc:
        service.stop_job(root, job_id)
    assert exc.value.code == 2


def test_stop_job_notes_already_finished_when_worker_wins_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """宽限期内 worker 抢先 mark_finished：stop 不抛错，结果注明 already_finished。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "data.build", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)
    service.write_pid_file(root, job_id, pid=999999, pgid=999999)

    calls = {"n": 0}

    def finish_then_gone(pgid: int) -> bool:
        # 模拟宽限期内 worker 抢先收尾成功，进程组随之消失；只在第一次翻状态。
        if calls["n"] == 0:
            jobs.mark_finished(root, job_id, 0)
            calls["n"] += 1
        return False

    monkeypatch.setattr(service, "group_alive", finish_then_gone)
    result = service.stop_job(root, job_id)

    assert result["already_finished"] is True
    assert result["status"] == "succeeded"  # 回填库里真实终态，别谎报 cancelled
    assert jobs.get_job(root, job_id).status == "succeeded"  # worker 的终态没被 cancel 覆盖
    events = jobs.list_events(root, job_id)
    assert not any(event["actor"] == jobs.ACTOR_HUMAN for event in events)  # 没有 cancel 事件


def test_stop_job_stops_container_before_signalling_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """容器任务 stop：先 podman stop（容器内先优雅停），SIGTERM 组只是兜底。

    真实 podman 行为（SIGTERM 代理、conmon 托管）需目标机验证；这里用假 podman
    断言调用序与参数。podman 调用与容器内进程的 SIGTERM 处理器写同一份日志，
    podman 行在前 = 先停容器再发组信号。
    """
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "data.build.container", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)

    trace = tmp_path / "trace.log"
    ready = tmp_path / "ready"
    script = (
        "import os, pathlib, signal, sys, time\n"
        "def on_term(*_):\n"
        "    with open(sys.argv[1], 'a') as fh:\n"
        "        fh.write('sigterm\\n')\n"
        "        fh.flush()\n"
        "    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        "tmp = pathlib.Path(sys.argv[2] + '.tmp')\n"
        "tmp.write_text('ok', encoding='utf-8')\n"
        "os.replace(tmp, sys.argv[2])\n"
        "time.sleep(60)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(trace), str(ready)], start_new_session=True
    )
    assert wait_for(ready.is_file, timeout=10)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "podman"
    fake.write_text(
        '#!/bin/sh\nprintf \'podman %s\\n\' "$*" >> "$FTFLOW_TEST_PODMAN_LOG"\nexit 0\n',
        encoding="utf-8",
    )
    os.chmod(fake, 0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FTFLOW_TEST_PODMAN_LOG", str(trace))
    service.write_pid_file(root, job_id, pid=child.pid, pgid=child.pid)

    result = service.stop_job(root, job_id, grace_s=5)

    assert result["status"] == "cancelled"
    child.wait(timeout=10)
    lines = trace.read_text(encoding="utf-8").splitlines()
    assert lines[0] == f"podman stop --timeout 5 {runner.container_name(job_id)}"
    assert lines[1] == "sigterm"
    assert jobs.get_job(root, job_id).status == "cancelled"


def test_pid_file_roundtrip_and_corruption(tmp_path: Path) -> None:
    """pid 文件原子写；半截文件读不出来时不动任务（避免误判活着的任务失败）。"""
    root, _ = prepare(tmp_path)
    service.write_pid_file(root, "job-x", pid=123, pgid=123)
    info = service.read_pid_file(root, "job-x")
    assert info is not None
    assert info.pid == 123
    assert info.pgid == 123
    payload = json.loads(service.pid_path(root, "job-x").read_text(encoding="utf-8"))
    assert payload["job_id"] == "job-x"

    service.pid_path(root, "job-y").write_text("{半截", encoding="utf-8")
    assert service.read_pid_file(root, "job-y") is None


def test_group_members_lists_same_group(tmp_path: Path) -> None:
    """进程组探针能列出同组进程：重启前的安全检查靠它（AGENTS R1）。"""
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(5)"], start_new_session=True
    )
    try:
        members = service.group_members(child.pid)
        assert child.pid in members
    finally:
        child.terminate()
        child.wait(timeout=10)


# --- 0898a4e：pid 写失败 + 无 pid 宽限（此前没有任何回归测试） -----------------


def test_pid_write_failure_fails_job_with_internal_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """worker 已起但 pid 落不了盘：杀掉并落 failed，退出码 INTERNAL_EXIT。

    不起真进程：_spawn_worker/_signal_group 都打桩。回退 0898a4e 后
    OSError 会直接冒泡、任务永远卡在 running，断言 FtwError 会红。
    """
    root, _ = prepare(tmp_path)

    class FakeChild:
        pid = 999999

    monkeypatch.setattr(service, "_spawn_worker", lambda *args: FakeChild())
    monkeypatch.setattr(service, "_signal_group", lambda pgid, sig: None)

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(service, "write_pid_file", boom)

    with pytest.raises(FtwError) as caught:
        service.start_detached(root, "demo", "data.build", "python build_data.py")
    assert caught.value.code == runner.INTERNAL_EXIT

    rows = jobs.list_jobs(root)
    assert len(rows) == 1
    job = rows[0]
    assert job.status == "failed"
    assert job.exit_code == runner.INTERNAL_EXIT
    assert not service.pid_path(root, job.id).exists()
    assert "写 pid 文件失败" in str(caught.value.message)


def test_reap_fails_running_job_without_pid_after_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """running 但无 pid 文件：宽限内不动，超过 NO_PID_GRACE_S 判 failed。

    回退 0898a4e 后 reap 没有这个分支，任务会一直卡在 running，红。
    """
    root, _ = prepare(tmp_path)
    job_id = "job-no-pid"
    jobs.create_job(
        root, job_id, "demo", "data.build", "cmd", f"state/logs/{job_id}.log"
    )
    jobs.mark_running(root, job_id)
    assert not service.pid_path(root, job_id).exists()

    # 宽限内：保持 running，不误杀刚起的任务。
    monkeypatch.setattr(runner, "elapsed_seconds", lambda started_at: 10.0)
    assert service.reap(root) == []
    assert jobs.get_job(root, job_id).status == "running"

    # 超过 60 秒宽限：落 failed，退出码 INTERNAL_EXIT。
    monkeypatch.setattr(runner, "elapsed_seconds", lambda started_at: 999.0)
    reaped = service.reap(root)

    assert [item.id for item in reaped] == [job_id]
    job = jobs.get_job(root, job_id)
    assert job.status == "failed"
    assert job.exit_code == runner.INTERNAL_EXIT


def test_reap_no_pid_ignores_mark_finished_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """无 pid 超宽限落盘时若 worker 刚好收尾（mark_finished 抛 FtwError），reap 应安静跳过。"""
    root, _ = prepare(tmp_path)
    job_id = "job-no-pid-race"
    jobs.create_job(
        root, job_id, "demo", "data.build", "cmd", f"state/logs/{job_id}.log"
    )
    jobs.mark_running(root, job_id)
    monkeypatch.setattr(runner, "elapsed_seconds", lambda started_at: 999.0)

    def race_finish(*_args: object, **_kwargs: object) -> object:
        raise FtwError("任务已结束")

    monkeypatch.setattr(jobs, "mark_finished", race_finish)
    assert service.reap(root) == []


def test_reap_leaves_running_remote_job_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端派发任务（kind=train.remote）本地没有 pid 文件属设计，reap 不得判失败。

    2026-11-16 真实数据全流程实测抓出：远端容器训练进行到 63s 时，
    另开 ftflow status 的 reap 把它标 failed/9（远端实际 succeeded）。
    远端任务的存活由 dispatch 的失联判定（60s 无联系标 lost）管，不归本地 reap。
    """
    root, _ = prepare(tmp_path)
    job_id = "job-remote-1"
    jobs.create_job(
        root, job_id, "demo", runner.KIND_TRAIN_REMOTE, "cmd", f"state/logs/{job_id}.log"
    )
    jobs.mark_running(root, job_id)
    assert not service.pid_path(root, job_id).exists()

    # 超过宽限：本地任务该判失败，远端任务必须保持 running。
    monkeypatch.setattr(runner, "elapsed_seconds", lambda started_at: 999.0)
    assert service.reap(root) == []
    assert jobs.get_job(root, job_id).status == "running"


def test_detached_worker_writes_error_json_on_failure(tmp_path: Path) -> None:
    """PERF-05：detached 任务非零退出时落盘 error.json，便于失败诊断。"""
    root, project = prepare(tmp_path)
    set_restart_policy(project, maximum=0, backoff=[0])
    (project / "build_data.py").write_text(
        "print('RuntimeError: synthetic detached failure')\nraise SystemExit(1)\n",
        encoding="utf-8",
    )
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")
    finished = wait_finished(root, job.id)
    assert finished.status == "failed"
    error_path = project / str(job.run_dir) / "error.json"
    assert wait_for(error_path.is_file)
    report = json.loads(error_path.read_text(encoding="utf-8"))
    assert report["exit_code"] == 1
    assert "synthetic detached failure" in report["log_tail"]
    assert service.terminal_refs(finished, finished.status) == service._terminal_refs(
        finished, finished.status
    )


def test_worker_does_not_overwrite_cancelled_summary(tmp_path: Path) -> None:
    """SEC-13：任务在 worker 结束前被 cancel 后，worker finally 不得覆盖已取消摘要。"""
    root, project = prepare(tmp_path)
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    job_id = jobs.next_id()
    jobs.create_job(
        root,
        job_id,
        "demo",
        "data.build",
        "python build_data.py",
        f"state/logs/{job_id}.log",
        argv=[sys.executable, "-c", "print('done')"],
        run_dir="experiments/exp-001",
    )
    jobs.mark_running(root, job_id)
    jobs.cancel(root, job_id, "人工取消")
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps({"job_id": job_id, "status": "cancelled"}), encoding="utf-8")

    worker.main([str(root), job_id])

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "cancelled"
    assert jobs.get_job(root, job_id).status == "cancelled"


def test_reap_uses_active_jobs_and_sweeps_only_terminal_or_missing_pids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reap() 走 active_jobs 无截断，扫 pid 文件时绝不误删仍在跑任务的 pid。"""
    root, _ = prepare(tmp_path)
    dead_id = "job-dead-old"
    jobs.create_job(root, dead_id, "demo", "data.build", "cmd", f"state/logs/{dead_id}.log")
    jobs.mark_running(root, dead_id)
    service.write_pid_file(root, dead_id, 999999, 999999)

    race_live_id = "job-race-live"
    jobs.create_job(
        root, race_live_id, "demo", "data.build", "cmd", f"state/logs/{race_live_id}.log"
    )
    jobs.mark_running(root, race_live_id)
    service.write_pid_file(root, race_live_id, os.getpid(), os.getpgrp())

    stale_term_id = "job-term-000"
    for idx in range(105):
        jid = f"job-term-{idx:03d}"
        jobs.create_job(root, jid, "demo", "data.build", "cmd", f"state/logs/{jid}.log")
        jobs.mark_running(root, jid)
        jobs.mark_finished(root, jid, 0)
    service.write_pid_file(root, stale_term_id, 888888, 888888)
    orphan_pid = service.pid_path(root, "job-missing-row")
    orphan_pid.parent.mkdir(parents=True, exist_ok=True)
    orphan_pid.write_text("777777\n", encoding="utf-8")

    # 模拟竞态：active_jobs 返回列表尚未包含刚变成 running 的 race_live_id。
    real_active = jobs.active_jobs
    monkeypatch.setattr(
        jobs,
        "active_jobs",
        lambda ws: [j for j in real_active(ws) if j.id != race_live_id],
    )
    monkeypatch.setattr(service, "alive", lambda pid: False)
    monkeypatch.setattr(service, "group_alive", lambda pgid: False)

    reaped = service.reap(root)
    assert [j.id for j in reaped] == [dead_id]
    assert jobs.get_job(root, dead_id).status == "failed"
    assert not service.pid_path(root, stale_term_id).exists()
    assert not orphan_pid.exists()
    assert service.pid_path(root, race_live_id).exists()


def test_worker_post_loop_oom_approval_skips_when_group_still_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """进程组仍有存活进程（group_still_alive=True）时，退出循环后不得误触 OOM 审批。"""
    import io

    from ftflow.supervisor import recovery

    root, project = prepare(tmp_path)
    set_restart_policy(project, maximum=2, backoff=[0])
    log_path = root / "state" / "logs" / "job-live-grp.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("CUDA out of memory\n", encoding="utf-8")
    run_dir = project / "experiments" / "exp-live-grp"
    run_dir.mkdir(parents=True, exist_ok=True)
    job = jobs.create_job(
        root, "job-live-grp", "demo", "train.llamafactory", "cmd",
        "state/logs/job-live-grp.log", run_dir="experiments/exp-live-grp",
    )
    jobs.mark_running(root, job.id)
    # 预置 2 次自愈记录，使 loop 触发时已达上限
    for _ in range(2):
        recovery.record_attempt(run_dir, job.id, {"exit_code": 1, "action": "heal", "fixes": []})

    monkeypatch.setattr(worker, "_run_child", lambda *a, **kw: 1)
    monkeypatch.setattr(worker, "_others_in_group", lambda: [99999])
    hb = worker._Heartbeat(root, job.id, os.getpid(), os.getpgrp())
    buf = io.StringIO()
    exit_code, _ = worker._run_with_restart(root, job, ["fake"], buf, hb)
    assert exit_code == 1
    assert recovery.pending_approval(run_dir) is None
    assert monitor.read_signals(root, job.id) == []

    # 进程组空（group_still_alive=False）且已达 2 次自愈、restart_max=2 时，退出循环后应转审批
    jobs.append_event(
        root, jobs.Event(job.id, "running", "running", jobs.ACTOR_SUPERVISOR, "第 1/2 次重启")
    )
    jobs.append_event(
        root, jobs.Event(job.id, "running", "running", jobs.ACTOR_SUPERVISOR, "第 2/2 次重启")
    )
    monkeypatch.setattr(worker, "_others_in_group", lambda: [])
    exit_code2, _ = worker._run_with_restart(root, job, ["fake"], buf, hb)
    assert exit_code2 == recovery.EXIT_APPROVAL
    assert recovery.pending_approval(run_dir) is not None
    assert [r["event"] for r in monitor.read_signals(root, job.id)] == [
        monitor.EVENT_HEAL_APPROVAL
    ]


def test_stop_job_stops_docker_container_with_time_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Docker argv 容器任务 stop：即使 PATH 上同时有 podman，也优先调 docker stop --time。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    jobs.create_job(
        root, job_id, "demo", "data.build.container", "x", "state/logs/x.log",
        argv=["/usr/bin/docker", "run", "--rm", "ftflow-runtime:0.1"],
    )
    jobs.mark_running(root, job_id)
    trace = tmp_path / "docker-trace.log"
    ready = tmp_path / "docker-ready"
    script = (
        "import pathlib, signal, sys, time\n"
        "def on_term(*_):\n"
        "    with open(sys.argv[1], 'a') as fh: fh.write('sigterm\\n')\n"
        "    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        "pathlib.Path(sys.argv[2]).write_text('ok')\n"
        "time.sleep(60)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(trace), str(ready)], start_new_session=True
    )
    assert wait_for(ready.is_file, timeout=5)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for tool in ("podman", "docker"):
        fake = fake_bin / tool
        fake.write_text(
            f'#!/bin/sh\nprintf \'{tool} %s\\n\' "$*" >> "$FTFLOW_TEST_CONTAINER_LOG"\nexit 0\n',
            encoding="utf-8",
        )
        os.chmod(fake, 0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FTFLOW_TEST_CONTAINER_LOG", str(trace))
    service.write_pid_file(root, job_id, pid=child.pid, pgid=child.pid)
    result = service.stop_job(root, job_id, grace_s=5)
    assert result["status"] == "cancelled"
    child.wait(timeout=10)
    lines = trace.read_text(encoding="utf-8").splitlines()
    assert lines[0] == f"docker stop --time 5 {runner.container_name(job_id)}"
    assert lines[1] == "sigterm"
    assert jobs.get_job(root, job_id).status == "cancelled"


def test_zombie_detection_and_detached_worker_reaped(tmp_path: Path) -> None:
    """僵尸进程不被 alive()/group_alive() 误判为存活；start_detached 自动回收退出的 worker。"""
    # 1. 未 wait 的已退出子进程（Z 态）：alive 与 group_alive 均应返回 False
    zombie = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    try:
        assert wait_for(lambda: service._is_zombie(zombie.pid), timeout=5)
        assert service.alive(zombie.pid) is False
        assert service.group_alive(zombie.pid) is False
    finally:
        zombie.wait(timeout=5)

    # 2. start_detached 退出的 worker 被后台守护线程 wait 回收，不滞留僵尸进程
    root, project = prepare(tmp_path)
    (project / "build_data.py").write_text("print('fast ok')\n", encoding="utf-8")
    job = service.start_detached(root, "demo", "data.build", "python build_data.py")
    info = service.read_pid_file(root, job.id)
    assert info is not None
    finished = wait_finished(root, job.id)
    assert finished.status == "succeeded"
    assert wait_for(lambda: not service.alive(info.pid), timeout=5)
    assert not service._is_zombie(info.pid)
    if Path("/proc").is_dir():
        # Double-check kernel proc table no longer has the pid at all (wait() reaped it).
        assert wait_for(lambda: not Path(f"/proc/{info.pid}").exists(), timeout=5)


def test_heartbeat_stop_without_unlink_keeps_file_until_unlink(tmp_path: Path) -> None:
    """stop(unlink=False) 仅停止并回收心跳线程，保留文件直到显式 unlink()。"""
    root, _ = prepare(tmp_path)
    job_id = jobs.next_id()
    hb = worker._Heartbeat(root, job_id, os.getpid(), os.getpgrp())
    path = service.heartbeat_path(root, job_id)
    hb.start()
    try:
        assert wait_for(path.is_file, timeout=5.0)
        hb.stop(unlink=False)
        assert not hb._thread.is_alive()
        assert path.is_file()
    finally:
        hb.unlink()
    assert not path.exists()
    hb.unlink()  # 重复 unlink 应幂等
