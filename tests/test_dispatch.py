"""远端派发与回收：同步、派发、轮询、拉产物与本地 JobStore（US-DEPLOY-003）。

不碰真 ssh：远端那一侧用假实现替掉，断言平台这一侧做了什么。
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

import ftflow
from ftflow.core import jobs, locks, runner
from ftflow.core.errors import FtwError
from ftflow.core.workspace import new_project
from ftflow.deploy import dispatch, remote


class FakeRemote:
    """假远端：按剧本回状态与产物，并记录平台发了什么。"""

    def __init__(self, job_state: str = "succeeded", exit_code: int = 0) -> None:
        self.job_state = job_state
        self.exit_code = exit_code
        self.running = True
        self.reachable = True
        self.version = ftflow.__version__
        # 远端 agent 自报的代码指纹：默认与本机一致，改了就代表远端跑的是旧代码。
        self.build = remote.local_build()
        self.synced: list[str] = []
        self.specs: list[dict[str, Any]] = []
        self.log = "[train] fake\n{'loss': 0.5}\n"
        self.files: list[dict[str, Any]] = []
        self.fetched: list[dict[str, Any]] = []
        self.sync_error: Exception | None = None
        self.stopped: list[str] = []
        self.stop_status: str = "failed"
        self.fetch_status: str = "ok"
        self.host_key_checked: list[tuple[str, bool]] = []
        self.host_key_error: Exception | None = None
        self.image = ""
        self.engine = ""
        self.build_args: dict[str, str] | None = None
        self.gpu_checked: tuple[str, str] = ("", "")
        self.gpu_engine = ""
        self.cache_ensured = False
        self.venv_calls: list[tuple[Any, int | None]] = []
        self.env: Any | None = None

    def probe_environment(self, root: Path, alias: str) -> Any:
        from ftflow.core import runtime_plan

        if self.env is not None:
            return self.env
        return runtime_plan.TargetEnvironment(
            os_name="Linux",
            arch="x86_64",
            accelerator="cuda",
            driver_version="550.54.14",
            cuda_max_version="12.4",
            gpu_name="RTX 4090",
            gpu_count=1,
            compute_capability=8.9,
            uid_gid="1000:1000",
            podman_available=True,
            podman_working=True,
            docker_available=False,
            docker_working=False,
            python_executable="/usr/bin/python3",
            disk_free_gb=100,
            source="remote",
        )

    def ensure_remote_managed_venv(
        self, target: dict[str, Any], plan: Any, *, disk_free_gb: int | None = None
    ) -> str:
        self.venv_calls.append((plan, disk_free_gb))
        py_path = plan.python_executable or ".ftflow/venv/bin/python"
        if str(py_path).startswith("/"):
            return str(py_path)
        return f"/home/rs/{py_path}"

    def ensure_host_key(self, root: Path, alias: str, accept_new: bool = False) -> str:
        self.host_key_checked.append((alias, accept_new))
        if self.host_key_error is not None:
            raise self.host_key_error
        return "SHA256:fakehostkey"

    def get_remote(self, root: Path, alias: str) -> dict[str, Any]:
        return {"host": "10.0.0.5", "user": "rs", "port": 22, "key": None,
                "agent_port": 41000, "python": "python3"}

    def ensure_remote_image(
        self,
        target: dict[str, Any],
        image: str,
        pinned_digest: str = "",
        *,
        engine: str = "podman",
        build_args: Any | None = None,
    ) -> str:
        self.image = image
        self.engine = engine
        self.build_args = dict(build_args) if build_args else {}
        return pinned_digest or "sha256:test"

    def remote_home(self, target: dict[str, Any]) -> str:
        return "/home/rs"

    def remote_system(self, target: dict[str, Any]) -> str:
        return "Linux"

    def ensure_remote_cache(self, target: dict[str, Any]) -> str:
        self.cache_ensured = True
        return "/home/rs/.ftflow/cache"

    def gpu_plan(
        self, target: dict[str, Any], image: str, gpu: str, *, engine: str = "podman"
    ) -> list[str]:
        self.gpu_checked = (image, gpu)
        self.gpu_engine = engine
        if engine == "docker":
            return ["--gpus", "all"] if gpu == "all" else ["--gpus", f"device={gpu}"]
        return ["--device", "nvidia.com/gpu=all"]

    def status(self, root: Path, alias: str) -> dict[str, Any]:
        return {"running": self.running, "pid": 4321, "port": 41000,
                "version": self.version, "build": self.build}

    def sync_project(self, target: dict[str, Any], project_dir: Path, job_id: str,
                     extra: tuple[str, ...] = ()) -> list[str]:
        if self.sync_error is not None:
            raise self.sync_error
        self.synced = [*remote.SYNC_PATHS, *extra]
        return self.synced

    def dispatch_job(self, target: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
        self.specs.append(spec)
        return spec

    def job_status(self, target: dict[str, Any], job_id: str) -> dict[str, Any]:
        if not self.reachable:
            raise FtwError("远端 agent 调用失败：ssh: connect refused",
                           code=remote.EXIT_REMOTE_UNREACHABLE)
        return {"id": job_id, "status": self.job_state, "exit_code": self.exit_code}

    def job_log(self, target: dict[str, Any], job_id: str, tail: int = 0) -> str:
        if not self.reachable:
            raise FtwError("远端 agent 调用失败：ssh: connect refused",
                           code=remote.EXIT_REMOTE_UNREACHABLE)
        return self.log

    def job_manifest(self, target: dict[str, Any], job_id: str) -> list[dict[str, Any]]:
        return self.files

    def fetch_artifacts(self, target: dict[str, Any], job_id: str, project_dir: Path,
                        files: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.fetched = files
        return [{"path": row["path"], "status": self.fetch_status} for row in files]

    def stop_remote_job(self, target: dict[str, Any], job_id: str) -> dict[str, Any]:
        if not self.reachable:
            raise FtwError("远端 agent 调用失败：ssh: connect refused",
                           code=remote.EXIT_REMOTE_UNREACHABLE)
        self.stopped.append(job_id)
        return {"id": job_id, "status": self.stop_status}


def _patch(monkeypatch: pytest.MonkeyPatch, fake: FakeRemote) -> None:
    for name in ("ensure_host_key", "get_remote", "status", "sync_project", "dispatch_job",
                 "job_status", "job_log", "job_manifest", "fetch_artifacts", "stop_remote_job",
                 "ensure_remote_image", "remote_home", "remote_system", "gpu_plan",
                 "ensure_remote_cache", "probe_environment", "ensure_remote_managed_venv"):
        monkeypatch.setattr(remote, name, getattr(fake, name))


@pytest.fixture()
def project(workspace: Path) -> Path:
    return new_project(workspace, "demo", "客服售后", None)


def test_dispatch_syncs_dispatches_and_collects(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRemote()
    _patch(monkeypatch, fake)

    job = dispatch.dispatch_train(workspace, project, "demo", "gpu")

    assert job.status == "succeeded" and job.exit_code == 0
    # 同步：代码、数据版本与本次运行目录都要上远端。
    assert "datasets/validated" in fake.synced
    assert "experiments/exp-001" in fake.synced
    # 默认未显式指定 runtime.mode：auto 规划到 Linux CUDA 12.4 + podman 容器。
    spec = fake.specs[0]
    assert spec["command"][0:2] == ["podman", "run"]
    assert "/work/experiments/exp-001/recipe.yaml" in spec["command"]
    assert spec["exclusive_gpu"] is True
    assert spec["workdir"].endswith(spec["id"])
    # run_dir 让 agent 知道 vram.json 落哪；vram.json 与采样序列都进产物
    # 清单（没采样出来时 manifest 文件级判断自然不含它们）。
    assert spec["run_dir"] == "experiments/exp-001"
    assert spec["artifacts"] == [
        "artifacts/adapters/exp-001",
        "experiments/exp-001/vram.json",
        "experiments/exp-001/vram_samples.jsonl",
    ]
    # 回收：日志落到本地约定位置，远端上下文也留了痕并持久化 execution_plan。
    log = (workspace / "state" / "logs" / f"{job.id}.log").read_text(encoding="utf-8")
    assert "fake" in log
    note = json.loads((project / "experiments" / "exp-001" / "remote.json").read_text(
        encoding="utf-8"))
    assert note["alias"] == "gpu" and note["remote_job_id"] == job.id
    assert note["execution_plan"]["mode"] == "container"
    assert note["execution_plan"]["engine"] == "podman"
    summary = json.loads((project / "experiments" / "exp-001" / "summary.json").read_text(
        encoding="utf-8"))
    assert summary["status"] == "succeeded"


def test_remote_recipe_keeps_model_id_not_local_snapshot(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """本机快照路径远端没有：配方里留模型 id，远端自己解析。"""
    fake = FakeRemote()
    _patch(monkeypatch, fake)

    dispatch.dispatch_train(workspace, project, "demo", "gpu")

    recipe = (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    assert "model_name_or_path" in recipe
    assert str(workspace) not in recipe


def test_failed_remote_job_marks_local_job_failed(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRemote(job_state="failed", exit_code=3)
    _patch(monkeypatch, fake)

    job = dispatch.dispatch_train(workspace, project, "demo", "gpu")

    assert job.status == "failed" and job.exit_code == 3
    error = json.loads((project / "experiments" / "exp-001" / "error.json").read_text(
        encoding="utf-8"))
    assert error["exit_code"] == 3


def test_sync_failure_does_not_leave_a_stuck_job(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """派不出去就别留一个永远 running 的任务：状态要如实。"""
    fake = FakeRemote()
    fake.sync_error = FtwError("scp 失败", code=13)
    _patch(monkeypatch, fake)

    with pytest.raises(FtwError):
        dispatch.dispatch_train(workspace, project, "demo", "gpu")

    assert all(job.status != "running" for job in jobs.list_jobs(workspace))


def test_agent_not_running_is_refused(workspace: Path, project: Path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeRemote()
    fake.running = False
    _patch(monkeypatch, fake)

    with pytest.raises(FtwError) as caught:
        dispatch.dispatch_train(workspace, project, "demo", "gpu")

    assert caught.value.code == 13
    assert "deploy" in (caught.value.hint or "")


def test_version_mismatch_is_refused(workspace: Path, project: Path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """协议不兼容就早失败，别把任务派过去。"""
    fake = FakeRemote()
    fake.version = "9.9.9"
    _patch(monkeypatch, fake)

    with pytest.raises(FtwError) as caught:
        dispatch.dispatch_train(workspace, project, "demo", "gpu")

    assert caught.value.code == 18


def test_stale_agent_code_is_refused_before_dispatch(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """版本号一样但代码不同：远端 agent 是旧的，协议会错配，派发前就挡住。

    真机实测踩到的：老 agent 没有任务接口，POST 直接 501，错误信息还是一段 HTML。
    """
    fake = FakeRemote()
    fake.build = "0000000000000000"  # 远端跑的是另一份代码
    _patch(monkeypatch, fake)

    with pytest.raises(FtwError) as caught:
        dispatch.dispatch_train(workspace, project, "demo", "gpu")

    assert caught.value.code == 18
    assert "不是一份" in caught.value.message
    assert "deploy" in (caught.value.hint or "")


def test_container_mode_dispatches_a_podman_command(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """runtime.mode=container 时派的是 podman 命令：挂远端运行目录、GPU 按远端给。

    GPU 参数按远端算，不是按控制面这台（本机是 macOS，按本机算就什么都不给）。
    """
    import yaml

    spec_path = project / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "container", "image": "ftflow-runtime:0.1", "gpu": "all"}
    spec_path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False),
                         encoding="utf-8")

    fake = FakeRemote()
    _patch(monkeypatch, fake)
    dispatch.dispatch_train(workspace, project, "demo", "gpu")

    argv = fake.specs[0]["command"]
    assert argv[0] == "podman" and argv[1] == "run"
    assert "/home/rs/.ftflow/runs/" in " ".join(argv)
    assert "nvidia.com/gpu=all" in argv
    # 模型从 ModelScope 拉：目标机连不上 huggingface.co。
    assert "USE_MODELSCOPE_HUB=1" in argv
    assert fake.image == "ftflow-runtime:0.1"
    # GPU 映射要在派发前验：映射不通就退 10，不静悄悄退回 CPU。
    assert fake.gpu_checked == ("ftflow-runtime:0.1", "all")


def test_detach_returns_immediately_and_collect_finishes(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRemote()
    fake.files = [{"path": "artifacts/adapters/exp-001/adapter_model.safetensors",
                   "sha256": "abc", "size": 3}]
    _patch(monkeypatch, fake)

    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)

    assert job.status == "running"
    assert fake.specs and fake.specs[0]["id"] == job.id
    # 还没收：远端产物没动过。
    assert fake.fetched == []

    fake.job_state = "succeeded"
    result = dispatch.collect(workspace, "gpu", job.id)

    assert result["status"] == "succeeded" and result["exit_code"] == 0
    assert jobs.get_job(workspace, job.id).status == "succeeded"
    assert fake.fetched[0]["path"].startswith("artifacts/adapters/")
    # 日志也要拉回来：本地指标与折线都从它算。
    log = (workspace / "state" / "logs" / f"{job.id}.log").read_text(encoding="utf-8")
    assert "fake" in log


def test_collect_while_running_keeps_job_running(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRemote(job_state="running")
    _patch(monkeypatch, fake)

    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)
    result = dispatch.collect(workspace, "gpu", job.id)

    assert result["status"] == "running"
    assert jobs.get_job(workspace, job.id).status == "running"


def test_collect_fetches_missing_artifacts_only(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缺的重传、有的不覆盖（AGENTS §2.3 #1）。"""
    fake = FakeRemote()
    _patch(monkeypatch, fake)
    adapter = project / "artifacts" / "adapters" / "exp-001" / "adapter_model.safetensors"
    adapter.parent.mkdir(parents=True, exist_ok=True)
    adapter.write_text("old", encoding="utf-8")

    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)
    fake.job_state = "succeeded"
    fake.files = [{"path": "artifacts/adapters/exp-001/adapter_model.safetensors",
                   "sha256": "deadbeef", "size": 3}]
    dispatch.collect(workspace, "gpu", job.id)

    # 本地已有的没被动过：不覆盖已有产物。
    assert adapter.read_text(encoding="utf-8") == "old"


def test_cli_train_target_dispatches(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    """一条命令派到远端：ftflow train <name> --target <alias>。"""
    from ftflow.cli.main import main

    fake = FakeRemote()
    _patch(monkeypatch, fake)

    assert main(["train", "demo", "--target", "gpu"]) == 0

    out = capsys.readouterr().out
    assert "远端" in out and "succeeded" in out
    assert fake.specs and fake.specs[0]["kind"] == "train"


def test_cli_train_target_reports_remote_failure(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    """远端失败要把退出码带回来，不要一律报成功。"""
    from ftflow.cli.main import main

    fake = FakeRemote(job_state="failed", exit_code=1)
    _patch(monkeypatch, fake)

    assert main(["train", "demo", "--target", "gpu"]) == 1
    assert "failed" in capsys.readouterr().out


def test_cli_target_collect(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    from ftflow.cli.main import main

    fake = FakeRemote()
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)
    fake.job_state = "succeeded"

    assert main(["target", "collect", "gpu", job.id]) == 0

    assert "succeeded" in capsys.readouterr().out


def test_remote_job_cannot_be_retried_locally(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端任务不在本机重试：进程在目标机上，重试要重新派发。"""
    fake = FakeRemote(job_state="failed", exit_code=1)
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu")

    with pytest.raises(FtwError) as caught:
        runner.resume_job(workspace, project, job.id)

    assert "远端" in caught.value.message


# ---------------------------------------------------------------------------
# 远端失联与恢复（US-REMOTE-002）
# ---------------------------------------------------------------------------


def test_lost_after_heartbeat_timeout(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """联系不上远端：60 秒后标 lost，既不算成功也不算失败。"""
    monkeypatch.setattr(dispatch, "LOST_AFTER_S", 0.0)
    monkeypatch.setattr(dispatch, "POLL_INTERVAL_S", 0.01)
    fake = FakeRemote()
    fake.reachable = False
    _patch(monkeypatch, fake)

    with pytest.raises(FtwError) as caught:
        dispatch.dispatch_train(workspace, project, "demo", "gpu")

    assert caught.value.code == remote.EXIT_REMOTE_UNREACHABLE
    assert "lost" in caught.value.message
    job = jobs.list_jobs(workspace)[0]
    assert job.status == "lost"
    # 远端可能还在跑：同工程不该再起一个。
    with pytest.raises(FtwError) as blocked:
        dispatch.dispatch_train(workspace, project, "demo", "gpu")
    assert blocked.value.code == 17


def test_collect_marks_lost_when_unreachable(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """重连时还联系不上：断超过 60 秒就标 lost，本机保留最后日志。"""
    monkeypatch.setattr(dispatch, "LOST_AFTER_S", 0.0)
    fake = FakeRemote()
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)
    log_before = (workspace / "state" / "logs" / f"{job.id}.log").exists()

    fake.reachable = False
    result = dispatch.collect(workspace, "gpu", job.id)

    assert result["status"] == "lost"
    assert result["exit_code"] == remote.EXIT_REMOTE_UNREACHABLE
    assert jobs.get_job(workspace, job.id).status == "lost"
    assert log_before is False  # detach 时还没拉过日志


def test_collect_recovers_a_lost_job(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """失联后重连：远端跑完了就把产物收回来，状态落终态。"""
    monkeypatch.setattr(dispatch, "LOST_AFTER_S", 0.0)
    fake = FakeRemote()
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)
    fake.reachable = False
    dispatch.collect(workspace, "gpu", job.id)
    assert jobs.get_job(workspace, job.id).status == "lost"

    fake.reachable = True
    fake.job_state = "succeeded"
    result = dispatch.collect(workspace, "gpu", job.id)

    assert result["status"] == "succeeded"
    assert jobs.get_job(workspace, job.id).status == "succeeded"


def test_stop_remote_marks_lost_when_unreachable(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-07：远端联系不上时标 lost（保持 R6 同卡独占封锁），不标 cancelled。"""
    fake = FakeRemote()
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)
    fake.reachable = False

    with pytest.raises(FtwError) as caught:
        dispatch.stop_remote(workspace, "gpu", job.id)

    assert caught.value.code == remote.EXIT_REMOTE_UNREACHABLE
    assert "lost" in caught.value.message and "可能还在跑" in caught.value.message
    assert jobs.get_job(workspace, job.id).status == "lost"
    # R6：lost 仍封锁同一远端 GPU，第二工程不能撞卡。
    second = new_project(workspace, "demo-second", "客服售后", None)
    with pytest.raises(FtwError) as blocked:
        dispatch.dispatch_train(workspace, second, "demo-second", "gpu", detach=True)
    assert blocked.value.code == locks.CONCURRENT_EXIT


def test_stop_remote_marks_lost_when_agent_still_running(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-07：agent 仍报 running 时未确认退出，标 lost 维持 R6 封锁而非 cancelled。"""
    fake = FakeRemote()
    fake.stop_status = "running"
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)

    with pytest.raises(FtwError) as caught:
        dispatch.stop_remote(workspace, "gpu", job.id)

    assert caught.value.code == remote.EXIT_REMOTE_UNREACHABLE
    assert jobs.get_job(workspace, job.id).status == "lost"
    second = new_project(workspace, "demo-second", "客服售后", None)
    with pytest.raises(FtwError) as blocked:
        dispatch.dispatch_train(workspace, second, "demo-second", "gpu", detach=True)
    assert blocked.value.code == locks.CONCURRENT_EXIT


def test_stop_remote_stops_on_the_agent(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端停任务：让 agent 停（SIGTERM→宽限→SIGKILL），产物尽量回收。"""
    fake = FakeRemote()
    fake.files = [{"path": "artifacts/adapters/exp-001/adapter_model.safetensors",
                   "sha256": "abc", "size": 3}]
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)

    result = dispatch.stop_remote(workspace, "gpu", job.id)

    assert fake.stopped == [job.id]
    assert len(result["files"]) == 1
    assert jobs.get_job(workspace, job.id).status == "cancelled"


def test_cli_stop_remote_job(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    """ftflow stop 对远端任务走 agent，不查本机 pid 文件。"""
    from ftflow.cli.main import main

    fake = FakeRemote()
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)

    assert main(["stop", job.id]) == 0

    assert fake.stopped == [job.id]
    assert "远端任务" in capsys.readouterr().out


# --- Fix-2：remote:<alias> 锁 --------------------------------------------------


class _StopDispatch(Exception):
    """进入锁点就收手：只观测锁资源，不真派发、不连远端。"""


def test_dispatch_train_takes_remote_alias_lock_across_projects(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """两个不同工程派到同一 alias 都拿 remote:<alias>；换 alias 就是另一把锁。

    回退 Fix-2 后资源里只剩 project 锁，断言 `remote:gpu` 会红。
    """
    seen: list[tuple[str, ...]] = []

    @contextlib.contextmanager
    def recording_acquire(root: Path, resources: tuple[str, ...]):
        seen.append(tuple(resources))
        raise _StopDispatch
        yield  # pragma: no cover - 仅用于构成 contextmanager 生成器

    monkeypatch.setattr(locks, "acquire", recording_acquire)
    fake = FakeRemote()
    _patch(monkeypatch, fake)
    project2 = new_project(workspace, "demo2", "客服售后", None)

    cases = [
        (project, "demo", "gpu"),
        (project2, "demo2", "gpu"),
        (project, "demo", "gpu-b"),
    ]
    for project_dir, name, alias in cases:
        with pytest.raises(_StopDispatch):
            dispatch.dispatch_train(workspace, project_dir, name, alias, detach=True)

    assert len(seen) == 3
    first, second, third = seen
    # 同 alias：两把工程锁不同，但都带同一把远端锁。
    assert runner.project_lock("demo") in first
    assert runner.project_lock("demo2") in second
    assert first[0] != second[0]
    assert "remote:gpu" in first and "remote:gpu" in second
    # 不同 alias：资源集合不同，gpu-b 不会撞上 gpu。
    assert "remote:gpu-b" in third
    assert "remote:gpu" not in third
    assert fake.specs == []  # 没真派发


# --- B1：last_contact 落盘 + 跨次累计失联时长（0898a4e 无回归测试） ------------


def test_last_contact_file_tracks_cumulative_offline_time(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-08：分离 last_contact 与 first_offline，消除 detached 首次抖动误标 lost。

    即使任务已运行很久（started_at 与 last_contact 都在很久以前），首次失联只建
    first_offline（失联 0s）保持 running；仅当连续失联超 60s 才标 lost；连通恢复后
    删除 first_offline 重新归零。
    """
    fake = FakeRemote(job_state="running")
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)
    run_dir = workspace / "projects" / job.project / job.run_dir
    contact = run_dir / "last_contact"
    first_offline = run_dir / "first_offline"
    assert contact.is_file()
    assert not first_offline.exists()

    # 把 started_at 与 last_contact 都推到很久以前：模拟 detached 跑了 10 分钟后首次抖动。
    connection = sqlite3.connect(jobs.store_path(workspace))
    connection.execute(
        "UPDATE jobs SET started_at = ? WHERE id = ?",
        ("2000-01-01T00:00:00+00:00", job.id),
    )
    connection.commit()
    connection.close()
    long_ago = time.time() - 600.0
    os.utime(contact, (long_ago, long_ago))

    # 首次连接失败：建 first_offline（此时失联 0s），保持 running，不误标 lost！
    fake.reachable = False
    with pytest.raises(FtwError) as caught:
        dispatch.collect(workspace, "gpu", job.id)
    assert "暂时联系不上" in caught.value.message
    assert jobs.get_job(workspace, job.id).status == "running"
    assert first_offline.is_file()

    # 连通恢复：清除 first_offline 并刷新 last_contact。
    fake.reachable = True
    still_running = dispatch.collect(workspace, "gpu", job.id)
    assert still_running["status"] == "running"
    assert not first_offline.exists()

    # 再次失联并累计超过 60s：标 lost。
    fake.reachable = False
    with pytest.raises(FtwError):
        dispatch.collect(workspace, "gpu", job.id)
    assert first_offline.is_file()
    past = time.time() - 120.0
    os.utime(first_offline, (past, past))
    result = dispatch.collect(workspace, "gpu", job.id)

    assert result["status"] == "lost"
    assert result["exit_code"] == remote.EXIT_REMOTE_UNREACHABLE
    assert jobs.get_job(workspace, job.id).status == "lost"


def test_require_ready_enforces_host_key_before_status(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-03：dispatch._require_ready 在查状态/派发前强制检查主机指纹。"""
    fake = FakeRemote()
    fake.host_key_error = FtwError(
        f"{remote.HOST_KEY_CONFIRM_PREFIX}：gpu = SHA256:abc",
        code=remote.EXIT_REMOTE_VERIFY,
    )
    _patch(monkeypatch, fake)

    with pytest.raises(FtwError) as caught:
        dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)

    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert fake.host_key_checked == [("gpu", False)]
    assert fake.specs == []


def test_container_probes_run_after_lock_and_busy_check(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-07：容器镜像/探卡/缓存检查必须在持锁与并发拒绝之后执行。"""
    first = new_project(workspace, "one", "客服售后", None)
    spec_path = project / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "container", "image": "ftflow-runtime:0.1", "gpu": "all"}
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    fake = FakeRemote()
    _patch(monkeypatch, fake)
    dispatch.dispatch_train(workspace, first, "one", "gpu", detach=True)
    fake.image = ""
    fake.gpu_checked = ("", "")
    fake.cache_ensured = False

    with pytest.raises(FtwError) as blocked:
        dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)

    assert blocked.value.code == locks.CONCURRENT_EXIT
    # 未过并发检查前不应触发镜像/探卡/缓存探测。
    assert fake.image == ""
    assert fake.gpu_checked == ("", "")
    assert fake.cache_ensured is False


def test_dispatch_base_exception_marks_failed_and_writes_reports(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-07：派发中途遇到 KeyboardInterrupt 等 BaseException 也收尾失败态并落报告。"""
    fake = FakeRemote()
    fake.sync_error = KeyboardInterrupt("user cancelled")
    _patch(monkeypatch, fake)

    with pytest.raises(KeyboardInterrupt):
        dispatch.dispatch_train(workspace, project, "demo", "gpu")

    recorded = jobs.list_jobs(workspace)[0]
    assert recorded.status == "failed"
    run_dir = project / recorded.run_dir
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "error.json").is_file()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"


@pytest.mark.parametrize("bad_status", ["mismatch", "conflict"])
def test_collect_refuses_succeeded_on_artifact_integrity_failure(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch, bad_status: str
) -> None:
    """SEC-08：产物拉回出现 mismatch 或 conflict 时抛 EXIT_REMOTE_VERIFY，阻止标 succeeded。"""
    fake = FakeRemote()
    fake.files = [{"path": "artifacts/adapters/exp-001/model.bin", "sha256": "abc", "size": 3}]
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)

    fake.job_state = "succeeded"
    fake.fetch_status = bad_status
    with pytest.raises(FtwError) as caught:
        dispatch.collect(workspace, "gpu", job.id)

    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert jobs.get_job(workspace, job.id).status != "succeeded"


def test_dispatch_docker_container_forwards_remote_uid_gid(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.core import runtime_plan

    fake = FakeRemote()
    fake.env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="RTX 4090",
        gpu_count=1,
        compute_capability=8.9,
        uid_gid="1001:1002",
        podman_available=False,
        podman_working=False,
        docker_available=True,
        docker_working=True,
        disk_free_gb=100,
        source="remote",
    )
    _patch(monkeypatch, fake)

    dispatch.dispatch_train(workspace, project, "demo", "dk")

    assert fake.image == "ftflow-train-gpu:0.1"
    assert fake.gpu_checked == ("ftflow-train-gpu:0.1", "all")
    assert fake.engine == "docker"
    assert fake.gpu_engine == "docker"
    assert fake.build_args is not None
    assert fake.build_args["TORCH_INDEX_URL"] == "https://download.pytorch.org/whl/cu124"
    argv = fake.specs[0]["command"]
    assert argv[0] == "docker"
    rm_idx = argv.index("--rm")
    assert argv[rm_idx + 1 : rm_idx + 3] == ["--user", "1001:1002"]
    assert "--gpus" in argv and "all" in argv
    note = json.loads(
        (project / "experiments" / "exp-001" / "remote.json").read_text(encoding="utf-8")
    )
    assert note["execution_plan"]["mode"] == "container"
    assert note["execution_plan"]["engine"] == "docker"


def test_dispatch_auto_honors_explicit_runtime_image(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = project / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["runtime"] = {"image": "ftflow-runtime:0.1"}
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    fake = FakeRemote()
    _patch(monkeypatch, fake)

    dispatch.dispatch_train(workspace, project, "demo", "gpu")

    assert fake.image == "ftflow-runtime:0.1"
    assert fake.gpu_checked == ("ftflow-runtime:0.1", "all")


def test_dispatch_managed_venv_bootstrap_and_reuse(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.core import runtime_plan

    fake = FakeRemote()
    fake.env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="A100",
        gpu_count=1,
        in_container_instance=True,
        podman_available=False,
        podman_working=False,
        docker_available=False,
        docker_working=False,
        managed_venv_exists=False,
        disk_free_gb=80,
        source="remote",
    )
    _patch(monkeypatch, fake)

    dispatch.dispatch_train(workspace, project, "demo", "cloud")

    assert len(fake.venv_calls) == 1
    boot_plan, boot_disk = fake.venv_calls[0]
    assert boot_plan.needs_venv_bootstrap is True and boot_disk == 80
    spec = fake.specs[0]
    assert spec["command"] == [
        "/home/rs/.ftflow/venv/bin/python",
        "train/train.py",
        "--recipe",
        "experiments/exp-001/recipe.yaml",
    ]
    assert spec["env"]["PATH_PREFIX"] == "/home/rs/.ftflow/venv/bin"
    assert fake.image == "" and fake.cache_ensured is False
    note = json.loads(
        (project / "experiments" / "exp-001" / "remote.json").read_text(encoding="utf-8")
    )
    assert note["execution_plan"]["mode"] == "managed_venv"
    assert note["execution_plan"]["needs_venv_bootstrap"] is True

    # 复用已有受管 venv：needs_venv_bootstrap=False，直接用既有路径并置 PATH_PREFIX。
    fake.venv_calls.clear()
    fake.specs.clear()
    fake.env = fake.env.model_copy(
        update={
            "managed_venv_exists": True,
            "managed_venv_python": "/opt/ftflow/venv/bin/python",
        }
    )
    dispatch.dispatch_train(workspace, project, "demo", "cloud")
    assert len(fake.venv_calls) == 1
    reuse_plan, _ = fake.venv_calls[0]
    assert reuse_plan.needs_venv_bootstrap is False
    reuse_spec = fake.specs[0]
    assert reuse_spec["command"][0] == "/opt/ftflow/venv/bin/python"
    assert reuse_spec["env"]["PATH_PREFIX"] == "/opt/ftflow/venv/bin"


def test_dispatch_explicit_host_mode_preserves_python3_argv(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = project / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "host"}
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    fake = FakeRemote()
    _patch(monkeypatch, fake)
    dispatch.dispatch_train(workspace, project, "demo", "gpu")

    assert fake.specs[0]["command"] == [
        "python3",
        "train/train.py",
        "--recipe",
        "experiments/exp-001/recipe.yaml",
    ]
    note = json.loads(
        (project / "experiments" / "exp-001" / "remote.json").read_text(encoding="utf-8")
    )
    assert note["execution_plan"]["mode"] == "host"


def test_requested_mode_rejects_invalid_explicit_mode() -> None:
    from ftflow.core import runner
    from ftflow.core.errors import EXIT_CONFIG

    bad = runner.RuntimeSettings(mode="bogus", mode_explicit=True)
    with pytest.raises(FtwError) as caught:
        dispatch.requested_mode(bad)
    assert caught.value.code == EXIT_CONFIG
    assert "bogus" in caught.value.message


def test_collect_and_stop_remote_acquire_remote_sync_lock(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1：collect() 与 stop_remote() 必须持有 remote_sync-<job_id> 锁，避免与后台同步竞态。"""
    fake = FakeRemote(job_state="succeeded")
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)

    with locks.acquire(workspace, (f"remote_sync-{job.id}",)):
        with pytest.raises(FtwError) as collect_err:
            dispatch.collect(workspace, "gpu", job.id)
        assert collect_err.value.code == locks.CONCURRENT_EXIT
        with pytest.raises(FtwError) as stop_err:
            dispatch.stop_remote(workspace, "gpu", job.id)
        assert stop_err.value.code == locks.CONCURRENT_EXIT
    assert fake.stopped == []
    assert jobs.get_job(workspace, job.id).status == "running"


def test_collect_does_not_truncate_larger_streamed_log(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1：本地流式日志长于远端 LOG_TAIL 时 collect() 不截断；缺失或更短时正常写入。"""
    fake = FakeRemote(job_state="succeeded")
    fake.log = "TAIL_ONLY\n"
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)
    log_path = workspace / job.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    streamed = "line\n" * 100
    log_path.write_text(streamed, encoding="utf-8")

    result = dispatch.collect(workspace, "gpu", job.id)
    assert result["status"] == "succeeded"
    assert log_path.read_text(encoding="utf-8") == streamed

    # 本地为空或更短时应写入远端日志。
    log_path.write_text("short", encoding="utf-8")
    dispatch._write_collect_log(workspace, job.log_path, "longer-remote-log\n")
    assert log_path.read_text(encoding="utf-8") == "longer-remote-log\n"
    log_path.unlink()
    dispatch._write_collect_log(workspace, job.log_path, "fresh-remote-log\n")
    assert log_path.read_text(encoding="utf-8") == "fresh-remote-log\n"


def test_drain_trailing_log_fallback_preserves_larger_local_log(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix round：_drain_trailing_log 回退 LOG_TAIL 时不得用更短快照截断已有更长日志。"""
    fake = FakeRemote(job_state="succeeded")
    _patch(monkeypatch, fake)
    job = dispatch.dispatch_train(workspace, project, "demo", "gpu", detach=True)
    log_path = workspace / job.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    streamed = "streamed-line\n" * 50
    log_path.write_text(streamed, encoding="utf-8")
    monkeypatch.setattr(dispatch, "MAX_DRAIN_CHUNKS", 1)
    monkeypatch.setattr(
        remote,
        "job_telemetry",
        lambda *a, **k: {
            "log": {"text": "", "next_offset": 10, "size": 500, "truncated": False}
        },
    )
    monkeypatch.setattr(remote, "job_log", lambda *a, **k: "SHORT_TAIL\n")

    cursor = {"log_offset": 10, "vram_offset": 0}
    dispatch._drain_trailing_log(workspace, {"host": "10.0.0.5"}, job, cursor)
    assert log_path.read_text(encoding="utf-8") == streamed
    assert cursor["log_offset"] == 500


@pytest.mark.parametrize("model_source", ["modelscope", "hf", "local"])
def test_dispatch_managed_venv_env_vars_by_model_source(
    workspace: Path,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_source: str,
) -> None:
    """Fix 2：managed_venv 注入 WANDB_DISABLED/TOKENIZERS_PARALLELISM，仅 modelscope 加 hub。"""
    from ftflow.core import runtime_plan

    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["model"]["source"] = model_source
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    fake = FakeRemote()
    fake.env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="RTX 3080 Ti",
        gpu_count=1,
        in_container_instance=True,
        podman_available=False,
        podman_working=False,
        docker_available=False,
        docker_working=False,
        managed_venv_exists=True,
        managed_venv_python="/root/.ftflow/venv/bin/python",
        disk_free_gb=50,
        source="remote",
    )
    _patch(monkeypatch, fake)

    dispatch.dispatch_train(workspace, project, "demo", "cloud")

    env = fake.specs[0]["env"]
    assert env["WANDB_DISABLED"] == "true"
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PATH_PREFIX"] == "/root/.ftflow/venv/bin"
    if model_source == "modelscope":
        assert env["USE_MODELSCOPE_HUB"] == "1"
    else:
        assert "USE_MODELSCOPE_HUB" not in env


def test_build_job_spec_preserves_explicit_core_env_precedence(project: Path) -> None:
    from ftflow.core import runner

    run = runner.RunContext(
        run_dir=project / "experiments" / "exp-001",
        exp_id="exp-001",
        kind="train_remote",
        argv=["python3", "train/train.py"],
        recipe=project / "experiments" / "exp-001" / "recipe.yaml",
        adapter_dir="artifacts/adapters/exp-001",
    )
    spec = dispatch._build_job_spec(
        dispatch._JobSpecInput(
            "job-1",
            ["python3", "train/train.py"],
            run,
            "experiments/exp-001",
            "/good/bin",
            extra_env={
                "PYTHONUNBUFFERED": "0",
                "PATH_PREFIX": "/bad/bin",
                "WANDB_DISABLED": "true",
            },
        )
    )
    assert spec["env"] == {
        "WANDB_DISABLED": "true",
        "PYTHONUNBUFFERED": "1",
        "PATH_PREFIX": "/good/bin",
    }


def test_dispatch_container_mode_omits_non_container_env(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 2：container 模式不在 spec['env'] 注入非容器变量。"""
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["runtime"] = {"mode": "container", "image": "ftflow-runtime:0.1", "gpu": "all"}
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    fake = FakeRemote()
    _patch(monkeypatch, fake)

    dispatch.dispatch_train(workspace, project, "demo", "gpu")

    env = fake.specs[0]["env"]
    assert set(env) == {"PYTHONUNBUFFERED", "PATH_PREFIX"}
    assert "USE_MODELSCOPE_HUB=1" in fake.specs[0]["command"]


@pytest.mark.parametrize("model_source", ["modelscope", "hf", "local"])
def test_dispatch_host_mode_env_vars_by_model_source(
    workspace: Path,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_source: str,
) -> None:
    """Fix 2：host 模式注入 WANDB_DISABLED/TOKENIZERS_PARALLELISM，仅 modelscope 加 hub。"""
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["runtime"] = {"mode": "host"}
    spec_data["model"]["source"] = model_source
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    fake = FakeRemote()
    _patch(monkeypatch, fake)

    dispatch.dispatch_train(workspace, project, "demo", "gpu")

    env = fake.specs[0]["env"]
    assert env["WANDB_DISABLED"] == "true"
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert env["PYTHONUNBUFFERED"] == "1"
    if model_source == "modelscope":
        assert env["USE_MODELSCOPE_HUB"] == "1"
    else:
        assert "USE_MODELSCOPE_HUB" not in env


def test_build_job_spec_combines_wave1_and_non_container_env(project: Path) -> None:
    """Wave 1 字段（post_job_action/idle/max_runtime/disable_xet）与 PR #3 extra_env 叠加生效。"""
    from ftflow.core import runner, runtime_plan

    run = runner.RunContext(
        run_dir=project / "experiments" / "exp-002",
        exp_id="exp-002",
        kind="train_remote",
        argv=["python3", "train/train.py"],
        recipe=project / "experiments" / "exp-002" / "recipe.yaml",
        adapter_dir="artifacts/adapters/exp-002",
    )
    settings = runner.RuntimeSettings(model_source="modelscope")
    plan = runtime_plan.ExecutionPlan(mode="managed_venv", needs_venv_bootstrap=False)
    extra = dispatch._non_container_env(settings, plan)
    spec = dispatch._build_job_spec(
        dispatch._JobSpecInput(
            "job-w1",
            ["python3", "train/train.py"],
            run,
            "experiments/exp-002",
            "/venv/bin",
            post_job_action="shutdown_after_idle",
            idle_grace_minutes=10.0,
            max_runtime_minutes=90.0,
            disable_xet=True,
            extra_env={**extra, "PYTHONUNBUFFERED": "0", "HF_HUB_DISABLE_XET": "0"},
        )
    )
    assert spec["post_job_action"] == "shutdown_after_idle"
    assert spec["idle_grace_minutes"] == 10.0
    assert spec["max_runtime_minutes"] == 90.0
    assert spec["env"] == {
        "WANDB_DISABLED": "true",
        "TOKENIZERS_PARALLELISM": "false",
        "USE_MODELSCOPE_HUB": "1",
        "PYTHONUNBUFFERED": "1",
        "PATH_PREFIX": "/venv/bin",
        "HF_HUB_DISABLE_XET": "1",
    }


def test_dispatch_managed_venv_records_python_path(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 21-GPU：managed_venv 派发真实回写 state/remotes.json 中的 managed_venv_python。"""
    import json

    from ftflow.core import runtime_plan

    remote.add_remote(workspace, "cloud", "10.0.0.5", user="root", port=22)
    fake = FakeRemote()
    fake.env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="RTX 3080 Ti",
        gpu_count=1,
        in_container_instance=True,
        podman_available=False,
        podman_working=False,
        docker_available=False,
        docker_working=False,
        managed_venv_exists=True,
        managed_venv_python="/root/.ftflow/venv/bin/python",
        disk_free_gb=50,
        source="remote",
    )
    _patch(monkeypatch, fake)

    dispatch.dispatch_train(workspace, project, "demo", "cloud")

    remotes_data = json.loads((workspace / "state" / "remotes.json").read_text(encoding="utf-8"))
    assert remotes_data["cloud"]["managed_venv_python"] == "/root/.ftflow/venv/bin/python"


def test_dispatch_unsloth_trl_backend_env_and_engine_record(
    workspace: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import yaml

    from ftflow.adapters import unsloth_trl
    from ftflow.core import runner, runtime_plan
    from ftflow.deploy import _remote_venv

    proj_yaml = project / "project.yaml"
    proj_yaml.write_text(
        proj_yaml.read_text(encoding="utf-8").replace(
            "backend: llamafactory", "backend: unsloth_trl"
        ),
        encoding="utf-8",
    )
    proj_payload = yaml.safe_load(proj_yaml.read_text(encoding="utf-8"))
    recipe_path = project / "recipes" / "unsloth_trl.yaml"
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(
        unsloth_trl.render_standalone_recipe(proj_payload), encoding="utf-8"
    )
    opts = dispatch.plan_options_for_project(project)
    assert opts.training_backend == "unsloth_trl"

    settings = runner.RuntimeSettings(mode="auto", model_source="modelscope")
    unsloth_plan = runtime_plan.ExecutionPlan(
        mode="managed_venv",
        training_backend="unsloth_trl",
        needs_venv_bootstrap=False,
    )
    unsloth_py = "/root/.ftflow/venv-unsloth_trl/bin/python"
    env = dispatch._non_container_env(settings, unsloth_plan, venv_python=unsloth_py)
    assert env["FTFLOW_UNSLOTH_PYTHON"] == unsloth_py
    assert env["USE_MODELSCOPE_HUB"] == "1"

    default_plan = unsloth_plan.model_copy(update={"training_backend": "llamafactory"})
    assert "FTFLOW_UNSLOTH_PYTHON" not in dispatch._non_container_env(
        settings, default_plan, venv_python=unsloth_py
    )

    remote.add_remote(workspace, "cloud", "10.0.0.5", user="root", port=22)
    fake = FakeRemote()
    fake.env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="RTX 3080 Ti",
        gpu_count=1,
        in_container_instance=True,
        podman_available=False,
        podman_working=False,
        docker_available=False,
        docker_working=False,
        managed_venv_exists=True,
        managed_venv_python="/root/.ftflow/venv/bin/python",
        disk_free_gb=50,
        source="remote",
    )
    _patch(monkeypatch, fake)
    monkeypatch.setattr(remote, "ensure_remote_managed_venv", lambda *a, **kw: unsloth_py)
    recorded: list[tuple[str, str, str | None]] = []
    real_record = _remote_venv.record_managed_venv_python

    def spy_record(
        root: Path, alias: str, python_path: str, *, engine: str | None = None
    ) -> None:
        recorded.append((alias, python_path, engine))
        real_record(root, alias, python_path, engine=engine)

    monkeypatch.setattr(_remote_venv, "record_managed_venv_python", spy_record)

    dispatch.dispatch_train(workspace, project, "demo", "cloud")

    assert recorded == [("cloud", unsloth_py, "unsloth_trl")]
    assert fake.specs[0]["env"]["FTFLOW_UNSLOTH_PYTHON"] == unsloth_py
    remotes_data = json.loads((workspace / "state" / "remotes.json").read_text(encoding="utf-8"))
    assert remotes_data["cloud"]["managed_venv_pythons"] == {"unsloth_trl": unsloth_py}

