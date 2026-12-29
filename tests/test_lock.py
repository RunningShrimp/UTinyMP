"""执行面：资源锁与并发拒绝、运行目录、命令凭证、超时口径与续训兼容性。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ftflow.core import jobs, locks, runner
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project


def make_project(root: Path, name: str = "demo") -> Path:
    init_workspace(root, "ws")
    return new_project(root, name, "客服售后", None)


def write_rows(project: Path, count: int = 20) -> None:
    """写可用的原始数据；数据构建要有输入才能跑通。"""
    target = project / "datasets" / "source" / "raw.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"question": f"订单 {1000 + index} 什么时候到？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(count)
    ]
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def fake_engine(tmp_path: Path, exit_code: int = 0) -> Path:
    """假的 llamafactory-cli：打印参数后按约定退出。"""
    path = tmp_path / "llamafactory-cli"
    path.write_text(f'#!/bin/sh\necho "fake-train $@"\nexit {exit_code}\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def test_same_project_second_run_is_rejected(tmp_path: Path) -> None:
    """同工程已有 run 在跑时拒绝，退出码 17（PRD §12）。"""
    root = tmp_path / "ws"
    project = make_project(root)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "data.build", "x", "state/logs/x.log")
    jobs.mark_running(root, job_id)

    with pytest.raises(FtwError) as caught:
        runner.run_build(root, project, "demo")
    assert caught.value.code == 17
    assert "同工程已有 run 在跑" in caught.value.message


def test_gpu_lock_is_exclusive(tmp_path: Path) -> None:
    """GPU 类任务同一时刻只允许一个；数据构建是 CPU 任务，不占 GPU 锁。"""
    root = tmp_path / "ws"
    make_project(root)
    assert runner.lock_resources(runner.KIND_TRAIN, "demo", "all") == ("project-demo", "gpu-all")
    assert runner.lock_resources(runner.KIND_BUILD, "demo", "all") == ("project-demo",)

    with locks.acquire(root, ("gpu-all",)):
        with pytest.raises(FtwError) as caught:
            with locks.acquire(root, ("gpu-all",)):
                pass
        assert caught.value.code == 17
        assert "gpu-all" in caught.value.message


def test_lock_is_released_after_run(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    project = make_project(root)
    write_rows(project)
    first = runner.run_build(root, project, "demo")
    assert first.status == "succeeded"
    second = runner.run_build(root, project, "demo")
    assert second.status == "succeeded"


def test_run_dir_numbers_are_monotonic(tmp_path: Path) -> None:
    """每次运行一个 experiments/exp-<NNN>/，编号不复用（AGENTS §6.7 #1）。"""
    root = tmp_path / "ws"
    project = make_project(root)
    write_rows(project)
    runner.run_build(root, project, "demo")
    runner.run_build(root, project, "demo")
    dirs = sorted(path.name for path in (project / "experiments").iterdir())
    assert dirs == ["exp-001", "exp-002"]


def test_run_dir_holds_command_credentials(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    project = make_project(root)
    write_rows(project)
    job = runner.run_build(root, project, "demo")
    run_dir = project / "experiments" / "exp-001"
    credentials = json.loads((run_dir / "cmd.json").read_text(encoding="utf-8"))
    assert credentials["job_id"] == job.id
    assert credentials["argv"]
    assert credentials["git"]["head"]
    assert credentials["kind"] == runner.KIND_BUILD
    assert credentials["dataset"]["sources"]["raw"]["path"] == "datasets/source/raw.jsonl"

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["exit_code"] == 0
    assert summary["status"] == "succeeded"
    assert summary["log_path"] == job.log_path
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["job_id"] == job.id


def test_training_uses_run_scoped_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """训练配方按运行目录改写 output_dir，第二次训练不会覆盖第一次的 adapter。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path)))
    job = runner.run_train(root, project, "demo")
    assert job.status == "succeeded"

    recipe = yaml.safe_load(
        (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    )
    assert recipe["output_dir"] == "artifacts/adapters/exp-001"
    original = yaml.safe_load(
        (project / "recipes" / "llamafactory_sft.yaml").read_text(encoding="utf-8")
    )
    assert original["output_dir"] == "artifacts/adapters"

    credentials = json.loads(
        (project / "experiments" / "exp-001" / "cmd.json").read_text(encoding="utf-8")
    )
    assert credentials["engine"]["name"] == "llamafactory"
    assert credentials["hyperparameters"]
    assert credentials["recipe"]["output_dir"] == "artifacts/adapters/exp-001"


def test_timeout_is_per_kind() -> None:
    """训练没有墙钟上限；便宜的任务有上限，免得卡死一直占锁。"""
    assert runner.timeout_for_kind(runner.KIND_TRAIN) is None
    assert runner.timeout_for_kind(runner.KIND_SERVE) is None
    assert runner.timeout_for_kind(runner.KIND_BUILD) == 3600
    assert runner.timeout_for_kind(runner.KIND_EVAL) == 7200


def test_resume_refuses_incompatible_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """断点与配置不兼容时拒绝续训，退出码 7（PRD §12、AGENTS R8）。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    assert failed.status == "failed"

    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    recipe["learning_rate"] = 0.005
    recipe_path.write_text(yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8")

    with pytest.raises(FtwError) as caught:
        runner.resume_job(root, project, failed.id)
    assert caught.value.code == 7
    assert "learning_rate" in caught.value.message


def snapshot_dir(cache: Path) -> Path:
    """在缓存里造一份模型快照。"""
    path = cache / "models" / "Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "master"
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path


def test_resume_accepts_model_resolved_to_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """模型解析成本地快照后不该判「配置不兼容」：id 没变，只是路径换了。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "ms"))
    snapshot_dir(tmp_path / "ms")
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    assert failed.status == "failed"

    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=0)))
    again = runner.resume_job(root, project, failed.id)

    assert again.status == "succeeded"


def test_resume_refuses_changed_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """真换了模型 id 仍要拒：换了权重还从旧断点续，结果不可复现。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "ms"))
    snapshot_dir(tmp_path / "ms")
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    assert failed.status == "failed"

    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    recipe["model_name_or_path"] = "other/Model-1B"
    recipe_path.write_text(yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8")

    with pytest.raises(FtwError) as caught:
        runner.resume_job(root, project, failed.id)
    assert caught.value.code == 7
    assert "model_name_or_path" in caught.value.message


def test_resume_starts_from_latest_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超参没变就从最近的 checkpoint 续，并记进审计（AGENTS R8）。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    assert failed.status == "failed"

    checkpoint = project / "artifacts" / "adapters" / "exp-001" / "checkpoint-120"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_text("x", encoding="utf-8")

    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=0)))
    again = runner.resume_job(root, project, failed.id)
    assert again.status == "succeeded"

    recipe = yaml.safe_load(
        (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    )
    assert recipe["resume_from_checkpoint"] == "artifacts/adapters/exp-001/checkpoint-120"
    events = jobs.list_events(root, failed.id)
    retry_event = [event for event in events if event["to_status"] == "queued"][-1]
    assert retry_event["actor"] == "human"
    assert retry_event["detail"]["resumed_from"] == "artifacts/adapters/exp-001/checkpoint-120"


def test_retry_uses_recorded_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """重试沿用任务记录里的结构化 argv，不再从展示字符串里抠命令。"""
    root = tmp_path / "ws"
    project = make_project(root)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=1)))
    failed = runner.run_train(root, project, "demo")
    recorded = jobs.get_job(root, failed.id).argv
    assert recorded and recorded[-1].endswith("experiments/exp-001/recipe.yaml")

    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine(tmp_path, exit_code=0)))
    again = runner.resume_job(root, project, failed.id)
    assert again.status == "succeeded"
    assert jobs.get_job(root, failed.id).argv == recorded


def test_lock_follows_child_process(tmp_path: Path) -> None:
    """锁跟着子进程走：子进程活着就还占着，退出后内核自动释放。"""
    import subprocess
    import sys
    import time

    root = tmp_path / "ws"
    with locks.acquire(root, ("gpu-all",)) as held:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(2)"], pass_fds=held.fds()
        )
    with pytest.raises(FtwError):
        with locks.acquire(root, ("gpu-all",)):
            pass
    child.wait(timeout=10)

    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            with locks.acquire(root, ("gpu-all",)):
                break
        except FtwError:
            time.sleep(0.05)
    else:
        raise AssertionError("子进程退出后锁没有被释放")


def test_gpu_lock_matrix_and_locks_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6 锁矩阵：all 冲突 0/0,1；0,1 冲突 1；0 与 1 可并行；none 无 GPU 锁；异常路径释放 fd。"""
    import errno
    import fcntl

    from ftflow.core.errors import EXIT_CONCURRENT, EXIT_CONFIG, EXIT_RUNTIME

    root = tmp_path / "ws"
    make_project(root)
    assert runner.lock_resources(runner.KIND_TRAIN, "demo", "all") == ("project-demo", "gpu-all")
    assert runner.lock_resources(runner.KIND_TRAIN, "demo", "0") == (
        "project-demo",
        "shared:gpu-all",
        "gpu-0",
    )
    assert runner.lock_resources(runner.KIND_TRAIN, "demo", "1,0,1") == (
        "project-demo",
        "shared:gpu-all",
        "gpu-0",
        "gpu-1",
    )
    assert runner.lock_resources(runner.KIND_TRAIN, "demo", "none") == ("project-demo",)
    assert runner.lock_resources(runner.KIND_TRAIN, "demo", "") == ("project-demo",)

    # all 与 0 / 0,1 冲突
    with locks.acquire(root, ("gpu-all",)):
        for spec in (("shared:gpu-all", "gpu-0"), ("shared:gpu-all", "gpu-0", "gpu-1")):
            with pytest.raises(FtwError) as caught:
                with locks.acquire(root, spec):
                    pass
            assert caught.value.code == EXIT_CONCURRENT

    # 0 与 1 可并行；0,1 与 1 冲突；重复资源同时请求共享与独占时保留独占
    with locks.acquire(root, ("shared:gpu-all", "gpu-0")):
        with locks.acquire(root, ("shared:gpu-all", "gpu-1")):
            with pytest.raises(FtwError) as caught_overlap:
                with locks.acquire(root, ("shared:gpu-all", "gpu-0", "gpu-1")):
                    pass
            assert caught_overlap.value.code == EXIT_CONCURRENT

    with locks.acquire(root, ("gpu-0", "shared:gpu-0")):
        with pytest.raises(FtwError) as caught_ex:
            with locks.acquire(root, ("shared:gpu-0",)):
                pass
        assert caught_ex.value.code == EXIT_CONCURRENT

    # 非法锁资源名抛 EXIT_CONFIG
    for bad in ("", ".", "..", "../x", "a/b", "a\\b", "bad\x00name", "shared:../x"):
        with pytest.raises(FtwError) as caught_bad:
            locks.lock_path(root, bad)
        assert caught_bad.value.code == EXIT_CONFIG

    # 部分拿锁后遇到非 EAGAIN OSError：抛 EXIT_RUNTIME，关闭已拿 fd 且不留假占用
    real_flock = fcntl.flock
    calls = {"n": 0}

    def fail_second_flock(fd: int, op: int) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(errno.EIO, "synthetic io error")
        real_flock(fd, op)

    monkeypatch.setattr(fcntl, "flock", fail_second_flock)
    lock_obj = locks.ResourceLock(root=root, resources=("bbb", "aaa"))
    with pytest.raises(FtwError) as caught_io:
        lock_obj.acquire()
    assert caught_io.value.code == EXIT_RUNTIME
    assert lock_obj.fds() == ()
    monkeypatch.setattr(fcntl, "flock", real_flock)
    with locks.acquire(root, ("aaa", "bbb")):
        pass


def test_execute_and_resume_mark_failed_on_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mark_running 后若遇异常或 KeyboardInterrupt，任务与状态必须落 failed，不留僵尸 running。"""
    root = tmp_path / "ws"
    project = make_project(root)
    write_rows(project)

    def boom_stream(*_args: object, **_kwargs: object) -> tuple[str, int]:
        raise KeyboardInterrupt("simulated ctrl-c")

    monkeypatch.setattr(runner, "_stream_to_log", boom_stream)
    with pytest.raises(KeyboardInterrupt):
        runner.run_build(root, project, "demo")
    job = jobs.list_jobs(root)[0]
    assert job.status == "failed"
    assert job.exit_code == runner.INTERNAL_EXIT
    status = json.loads((project / str(job.run_dir) / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "failed"

    def boom_resume(*_args: object, **_kwargs: object) -> tuple[str, int]:
        raise RuntimeError("boom in resume")

    monkeypatch.setattr(runner, "_stream_to_log", boom_resume)
    with pytest.raises(RuntimeError):
        runner.resume_job(root, project, job.id)
    assert jobs.get_job(root, job.id).status == "failed"


def _pid_gone_or_zombie(pid: int) -> bool:
    """进程不存在或已进入 zombie 态（无 init 回收的容器内 os.kill(pid, 0) 仍会成功）。"""
    import os
    import subprocess

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    status_file = Path(f"/proc/{pid}/status")
    if status_file.is_file():
        try:
            content = status_file.read_text(encoding="utf-8")
        except FileNotFoundError:
            return True
        for line in content.splitlines():
            if line.startswith("State:"):
                return "Z" in line.split(":", 1)[1]
        return False
    proc = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip().startswith("Z")


def test_stream_to_log_kills_process_group_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_stream_to_log 在独立会话起子进程，超时时 SIGKILL 整个进程组（含孙进程）。"""
    import time

    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(runner, "timeout_for_kind", lambda _kind: 1)
    log_path = tmp_path / "timeout.log"
    tail, code = runner._stream_to_log(
        [__import__("sys").executable, "-c", script, str(pid_file)],
        tmp_path,
        runner.KIND_BUILD,
        log_path,
    )
    assert code == runner.INTERNAL_EXIT
    assert "超时" in tail
    grandchild_pid = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.time() + 5.0
    while time.time() < deadline:
        if _pid_gone_or_zombie(grandchild_pid):
            break
        time.sleep(0.05)
    else:
        raise AssertionError(f"孙进程 {grandchild_pid} 未被进程组清理")


def test_pid_gone_or_zombie_handles_live_zombie_and_gone() -> None:
    """_pid_gone_or_zombie 区分存活、zombie 未回收与已退出三种状态。"""
    import subprocess
    import sys
    import time

    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert _pid_gone_or_zombie(live.pid) is False
    finally:
        live.kill()
        live.wait(timeout=5)
    assert _pid_gone_or_zombie(live.pid) is True

    exited = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        deadline = time.time() + 5.0
        while time.time() < deadline and not _pid_gone_or_zombie(exited.pid):
            time.sleep(0.05)
        assert _pid_gone_or_zombie(exited.pid) is True
    finally:
        exited.wait(timeout=5)
    assert _pid_gone_or_zombie(exited.pid) is True


def test_execute_scrubs_credentials_jobs_db_and_error_input_summary(tmp_path: Path) -> None:
    """write_credentials、jobs.db 与 error.json(含 input_summary) 均不得残留机密明文。"""
    from ftflow.core import settings as ws_settings

    root = tmp_path / "ws"
    project = make_project(root)
    secret = "super-secret-value-xyz-123"
    ws_settings.update_settings(
        root,
        ws_settings.SettingsPatch(hub=ws_settings.HubPatch(hf_token=secret)),
    )
    job = runner.execute(
        root,
        project,
        "demo",
        runner.KIND_BUILD,
        f"cmd {secret}",
        [__import__("sys").executable, "-c", f"import sys; print('{secret}'); sys.exit(1)"],
    )
    assert job.status == "failed"
    run_dir = project / str(job.run_dir)
    for path in (
        run_dir / "cmd.json",
        run_dir / "cmd-attempt-1.json",
        run_dir / "error.json",
        root / "state" / "jobs.db",
    ):
        assert secret.encode("utf-8") not in path.read_bytes(), path.name


def test_locks_module_has_no_top_level_fcntl_import() -> None:
    """locks.py 须经 platform_ops.lock_fd 加锁，自身不持有顶层 fcntl 绑定。"""
    assert "fcntl" not in vars(locks)

