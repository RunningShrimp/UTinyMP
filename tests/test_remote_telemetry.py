"""detached 远端遥测增量拉取、终态排空、.part 刷新与 API 循环接线测试（ADR-0032 D3）。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ftflow.api import app as api_app
from ftflow.core import jobs, locks, pipelines, runner
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.workspace import new_project
from ftflow.deploy import dispatch, remote
from ftflow.supervisor import service


def _make_remote_job(
    workspace: Path,
    *,
    alias: str = "gpu",
    run_dir: str | None = "experiments/exp-001",
    job_id: str = "job-rem-1",
    status: str = "running",
) -> tuple[Path, jobs.Job]:
    project_dir = workspace / "projects" / "demo"
    if not (project_dir / "project.yaml").is_file():
        new_project(workspace, "demo", "遥测测试", None)
    log_rel = f"state/logs/{job_id}.log"
    if run_dir is not None and ".." not in Path(run_dir).parts and not Path(run_dir).is_absolute():
        abs_run = project_dir / run_dir
        abs_run.mkdir(parents=True, exist_ok=True)
        (abs_run / "remote.json").write_text(
            json.dumps({"alias": alias, "host": "10.0.0.5", "remote_job_id": job_id}),
            encoding="utf-8",
        )
    jobs.create_job(
        workspace,
        job_id,
        "demo",
        dispatch.REMOTE_KIND,
        f"远端 {alias}",
        log_rel,
        run_dir=run_dir,
    )
    jobs.mark_running(workspace, job_id)
    if status == "lost":
        jobs.mark_lost(workspace, job_id, "预设 lost")
    return project_dir, jobs.get_job(workspace, job_id)


def _target_stub() -> dict[str, Any]:
    return {
        "host": "10.0.0.5",
        "user": "rs",
        "port": 22,
        "key": None,
        "agent_port": 41000,
        "python": "python3",
    }


def _sha_and_size(content: bytes) -> tuple[str, int]:
    return hashlib.sha256(content).hexdigest(), len(content)


def test_job_spec_sets_exclusive_gpu_true(workspace: Path) -> None:
    project_dir = new_project(workspace, "demo", "独占GPU", None)
    run_dir = project_dir / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    run = runner.RunContext(
        run_dir=run_dir,
        exp_id="exp-001",
        kind=dispatch.REMOTE_KIND,
        argv=["python3", "train/train.py"],
        recipe=None,
        adapter_dir="artifacts/adapters/exp-001",
    )
    spec = dispatch._job_spec("job-1", run.argv, run, "experiments/exp-001", _target_stub())
    assert spec["exclusive_gpu"] is True


def test_sync_remote_job_skips_when_lock_held(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, job = _make_remote_job(workspace)
    called = False

    def _forbid(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(remote, "job_telemetry", _forbid)
    with locks.acquire(workspace, (f"remote_sync-{job.id}",)):
        result = dispatch.sync_remote_job(workspace, job)
    assert result == {"job_id": job.id, "status": "skipped_locked"}
    assert called is False


def test_sync_remote_job_rejects_path_traversal_and_symlink_escape(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    _, job = _make_remote_job(workspace)
    monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())
    monkeypatch.setattr(
        remote,
        "job_telemetry",
        lambda *a, **k: pytest.fail("越界路径不得调用远端"),
    )

    for bad_log in (str(outside / "escape.log"), "../escape.log", "."):
        bad_job = jobs.Job(**{**job.__dict__, "log_path": bad_log})
        monkeypatch.setattr(jobs, "get_job", lambda root, jid, _j=bad_job: _j)
        with pytest.raises(FtwError) as caught:
            dispatch.sync_remote_job(workspace, job)
        assert caught.value.code == EXIT_CONFIG

    for bad_run in (str(outside / "run"), "../other-project/exp-001"):
        bad_job = jobs.Job(**{**job.__dict__, "run_dir": bad_run})
        monkeypatch.setattr(jobs, "get_job", lambda root, jid, _j=bad_job: _j)
        with pytest.raises(FtwError) as caught:
            dispatch.sync_remote_job(workspace, job)
        assert caught.value.code == EXIT_CONFIG

    link_log = workspace / "state" / "logs" / "link.log"
    link_log.parent.mkdir(parents=True, exist_ok=True)
    link_log.symlink_to(outside / "target.log")
    bad_link_log = jobs.Job(**{**job.__dict__, "log_path": "state/logs/link.log"})
    monkeypatch.setattr(jobs, "get_job", lambda root, jid, _j=bad_link_log: _j)
    with pytest.raises(FtwError) as caught:
        dispatch.sync_remote_job(workspace, job)
    assert caught.value.code == EXIT_CONFIG

    link_run = workspace / "projects" / "demo" / "experiments" / "exp-link"
    link_run.symlink_to(outside)
    bad_link_run = jobs.Job(**{**job.__dict__, "run_dir": "experiments/exp-link"})
    monkeypatch.setattr(jobs, "get_job", lambda root, jid, _j=bad_link_run: _j)
    with pytest.raises(FtwError) as caught:
        dispatch.sync_remote_job(workspace, job)
    assert caught.value.code == EXIT_CONFIG
    assert list(outside.iterdir()) == []


def test_sync_remote_job_appends_deltas_and_writes_atomic_vram_json(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, job = _make_remote_job(workspace)
    run_path = project_dir / str(job.run_dir)
    seen_offsets: list[tuple[int, int, int]] = []
    chunk1 = "第一段\n"
    chunk2 = "第二段\n"
    sample1 = '{"peak_mib": 1000}\n'
    sample2 = '{"peak_mib": 1500}\n'
    responses = [
        {
            "job": {"id": job.id, "status": "running"},
            "log": {
                "text": chunk1,
                "next_offset": len(chunk1.encode("utf-8")),
                "size": len(chunk1.encode("utf-8")),
                "truncated": False,
            },
            "vram": {"peak_mib": 1000, "samples": 1},
            "vram_samples": {
                "text": sample1,
                "next_offset": len(sample1.encode("utf-8")),
                "size": len(sample1.encode("utf-8")),
                "truncated": False,
            },
        },
        {
            "job": {"id": job.id, "status": "running"},
            "log": {
                "text": chunk2,
                "next_offset": len((chunk1 + chunk2).encode("utf-8")),
                "size": len((chunk1 + chunk2).encode("utf-8")),
                "truncated": False,
            },
            "vram": {"peak_mib": 1500, "samples": 2},
            "vram_samples": {
                "text": sample2,
                "next_offset": len((sample1 + sample2).encode("utf-8")),
                "size": len((sample1 + sample2).encode("utf-8")),
                "truncated": False,
            },
        },
    ]

    def _fake_telemetry(
        target: dict[str, Any],
        job_id: str,
        *,
        log_offset: int = 0,
        vram_offset: int = 0,
        max_bytes: int = 0,
    ) -> dict[str, Any]:
        seen_offsets.append((log_offset, vram_offset, max_bytes))
        return responses.pop(0)

    monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())
    monkeypatch.setattr(remote, "job_telemetry", _fake_telemetry)

    first = dispatch.sync_remote_job(workspace, job)
    second = dispatch.sync_remote_job(workspace, job)

    assert first["status"] == "synced"
    assert second["status"] == "synced"
    assert seen_offsets == [
        (0, 0, dispatch.TELEMETRY_MAX_BYTES),
        (
            len(chunk1.encode("utf-8")),
            len(sample1.encode("utf-8")),
            dispatch.TELEMETRY_MAX_BYTES,
        ),
    ]
    assert (workspace / job.log_path).read_text(encoding="utf-8") == chunk1 + chunk2
    assert (run_path / "vram_samples.jsonl").read_text(encoding="utf-8") == sample1 + sample2
    assert json.loads((run_path / "vram.json").read_text(encoding="utf-8")) == {
        "peak_mib": 1500,
        "samples": 2,
    }
    cursor = json.loads((run_path / dispatch.TELEMETRY_CURSOR_FILE).read_text(encoding="utf-8"))
    assert cursor == {
        "log_offset": len((chunk1 + chunk2).encode("utf-8")),
        "vram_offset": len((sample1 + sample2).encode("utf-8")),
    }
    assert not list(run_path.glob("*.tmp"))


def test_sync_remote_job_handles_truncated_reset_and_corrupt_cursor(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, job = _make_remote_job(workspace)
    run_path = project_dir / str(job.run_dir)
    log_path = workspace / job.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("old long content\n", encoding="utf-8")
    (run_path / "vram_samples.jsonl").write_text('{"old": 1}\n{"old": 2}\n', encoding="utf-8")
    (run_path / dispatch.TELEMETRY_CURSOR_FILE).write_text(
        json.dumps({"log_offset": 500, "vram_offset": 500}), encoding="utf-8"
    )
    monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())
    monkeypatch.setattr(
        remote,
        "job_telemetry",
        lambda *a, **k: {
            "job": {"id": job.id, "status": "running"},
            "log": {"text": "short\n", "next_offset": 6, "size": 6, "truncated": True},
            "vram": None,
            "vram_samples": {"text": "", "next_offset": 0, "size": 0, "truncated": True},
        },
    )

    res = dispatch.sync_remote_job(workspace, job)
    assert res["status"] == "synced"
    assert log_path.read_text(encoding="utf-8") == "short\n"
    assert (run_path / "vram_samples.jsonl").read_text(encoding="utf-8") == ""
    cursor = json.loads((run_path / dispatch.TELEMETRY_CURSOR_FILE).read_text(encoding="utf-8"))
    assert cursor == {"log_offset": 6, "vram_offset": 0}

    # 损坏游标重置为 0
    (run_path / dispatch.TELEMETRY_CURSOR_FILE).write_text("{bad json", encoding="utf-8")
    seen: list[tuple[int, int]] = []
    monkeypatch.setattr(
        remote,
        "job_telemetry",
        lambda target, job_id, *, log_offset=0, vram_offset=0, max_bytes=0: (
            seen.append((log_offset, vram_offset))
            or {
                "job": {"id": job.id, "status": "running"},
                "log": {"text": "", "next_offset": 0, "size": 0, "truncated": False},
                "vram": None,
                "vram_samples": {"text": "", "next_offset": 0, "size": 0, "truncated": False},
            }
        ),
    )
    dispatch.sync_remote_job(workspace, job)
    assert seen == [(0, 0)]


def test_sync_remote_job_offline_marks_lost_after_grace_and_guards_missing_run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, job = _make_remote_job(workspace)
    run_path = project_dir / str(job.run_dir)
    monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())

    def _unreachable(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FtwError("ssh unreachable", code=remote.EXIT_REMOTE_UNREACHABLE)

    monkeypatch.setattr(remote, "job_telemetry", _unreachable)
    terminals: list[tuple[str, bool]] = []

    def _on_terminal(root: Path, jid: str) -> None:
        # 回调必须在锁外执行：此处能非阻塞拿到同一把锁
        with locks.acquire(root, (f"remote_sync-{jid}",)):
            terminals.append((jid, True))

    first = dispatch.sync_remote_job(workspace, job, on_terminal=_on_terminal)
    assert first == {"job_id": job.id, "status": "offline"}
    assert jobs.get_job(workspace, job.id).status == "running"
    assert terminals == []

    # 模拟失联满 60s
    marker = run_path / "first_offline"
    old_time = time.time() - dispatch.LOST_AFTER_S - 5.0
    os.utime(marker, (old_time, old_time))
    second = dispatch.sync_remote_job(workspace, job, on_terminal=_on_terminal)
    assert second == {"job_id": job.id, "status": "lost"}
    lost_job = jobs.get_job(workspace, job.id)
    assert lost_job.status == "lost"
    assert terminals == [(job.id, True)]
    # 再次轮询仍为 lost：不重复通知终态
    third = dispatch.sync_remote_job(workspace, lost_job, on_terminal=_on_terminal)
    assert third == {"job_id": job.id, "status": "lost"}
    assert terminals == [(job.id, True)]

    # run is None 守卫：不崩溃也能走完 offline -> lost
    _, job2 = _make_remote_job(workspace, job_id="job-rem-norun")
    monkeypatch.setattr(runner, "run_context", lambda proj, j: None)
    r1 = dispatch.sync_remote_job(workspace, job2, on_terminal=_on_terminal)
    assert r1 == {"job_id": job2.id, "status": "offline"}
    fallback_marker = workspace / "state" / "remote_sync" / f"{job2.id}.first_offline"
    assert fallback_marker.is_file()
    os.utime(fallback_marker, (old_time, old_time))
    r2 = dispatch.sync_remote_job(workspace, job2, on_terminal=_on_terminal)
    assert r2 == {"job_id": job2.id, "status": "lost"}
    assert jobs.get_job(workspace, job2.id).status == "lost"
    assert terminals[-1] == (job2.id, True)


def test_sync_remote_job_drains_trailing_log_before_collect_and_error_report(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, job = _make_remote_job(workspace)
    run_path = project_dir / str(job.run_dir)
    chunks = [
        ("chunk-1\n", 8, 28),
        ("chunk-2\n", 16, 28),
        ("CUDA out of memory\n", 28, 28),
    ]
    call_idx = 0

    def _fake_telemetry(
        target: dict[str, Any],
        job_id: str,
        *,
        log_offset: int = 0,
        vram_offset: int = 0,
        max_bytes: int = 0,
    ) -> dict[str, Any]:
        nonlocal call_idx
        text, next_off, total = chunks[call_idx]
        call_idx += 1
        return {
            "job": {"id": job.id, "status": "failed", "exit_code": 2},
            "log": {"text": text, "next_offset": next_off, "size": total, "truncated": False},
            "vram": None,
            "vram_samples": {"text": "", "next_offset": 0, "size": 0, "truncated": False},
        }

    monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())
    monkeypatch.setattr(remote, "job_telemetry", _fake_telemetry)
    monkeypatch.setattr(remote, "job_manifest", lambda target, jid: [])
    terminals: list[str] = []

    def _on_terminal(root: Path, jid: str) -> None:
        # 锁已释放
        with locks.acquire(root, (f"remote_sync-{jid}",)):
            terminals.append(jid)

    res = dispatch.sync_remote_job(workspace, job, on_terminal=_on_terminal)
    assert res["status"] == "collected"
    assert call_idx == 3
    assert "CUDA out of memory" in (workspace / job.log_path).read_text(encoding="utf-8")
    error_json = json.loads((run_path / "error.json").read_text(encoding="utf-8"))
    assert "CUDA out of memory" in json.dumps(error_json, ensure_ascii=False)
    assert jobs.get_job(workspace, job.id).status == "failed"
    assert terminals == [job.id]


def test_drain_trailing_log_falls_back_to_job_log_after_max_chunks(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, job = _make_remote_job(workspace)
    monkeypatch.setattr(dispatch, "MAX_DRAIN_CHUNKS", 2)
    offsets = iter([(10, 100), (20, 100)])

    def _fake_telemetry(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nxt, size = next(offsets)
        return {
            "job": {"id": job.id, "status": "succeeded", "exit_code": 0},
            "log": {"text": "0123456789", "next_offset": nxt, "size": size, "truncated": False},
            "vram": None,
            "vram_samples": {"text": "", "next_offset": 0, "size": 0, "truncated": False},
        }

    tail_calls: list[int] = []

    def _fake_job_log(target: dict[str, Any], job_id: str, tail: int = 0) -> str:
        tail_calls.append(tail)
        return "FULL_TAIL_LOG_0123456789\n"

    monkeypatch.setattr(remote, "job_telemetry", _fake_telemetry)
    monkeypatch.setattr(remote, "job_log", _fake_job_log)
    cursor = {"log_offset": 0, "vram_offset": 0}
    dispatch._drain_trailing_log(workspace, _target_stub(), job, cursor)
    assert tail_calls == [dispatch.LOG_TAIL]
    assert (workspace / job.log_path).read_text(encoding="utf-8") == "FULL_TAIL_LOG_0123456789\n"
    assert cursor["log_offset"] == 100


def test_collect_refreshes_live_telemetry_artifacts_and_preserves_adapter_conflict(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, job = _make_remote_job(workspace)
    run_path = project_dir / str(job.run_dir)
    run = runner.run_context(project_dir, job)
    assert run is not None

    # 本地存在旧的增量副本
    (run_path / "vram.json").write_text('{"peak_mib": 1}', encoding="utf-8")
    (run_path / "vram_samples.jsonl").write_text('{"peak_mib": 1}\n', encoding="utf-8")

    new_vram = b'{"peak_mib": 4096}\n'
    new_samples = b'{"peak_mib": 1000}\n{"peak_mib": 4096}\n'
    vram_sha, vram_size = _sha_and_size(new_vram)
    samples_sha, samples_size = _sha_and_size(new_samples)
    manifest = [
        {"path": "experiments/exp-001/vram.json", "sha256": vram_sha, "size": vram_size},
        {
            "path": "experiments/exp-001/vram_samples.jsonl",
            "sha256": samples_sha,
            "size": samples_size,
        },
    ]
    payload_by_name = {
        "vram.json": new_vram,
        "vram_samples.jsonl": new_samples,
    }

    def _fake_scp(argv: list[str], timeout: int = 0) -> subprocess.CompletedProcess[str]:
        remote_src, local_dst = argv[-2], Path(argv[-1])
        assert local_dst.name.endswith(".part")
        name = Path(remote_src.split(":", 1)[1]).name
        local_dst.write_bytes(payload_by_name[name])
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(remote, "job_manifest", lambda target, jid: manifest)
    monkeypatch.setattr(remote, "_run", _fake_scp)

    fetched = dispatch._collect(
        workspace, project_dir, _target_stub(), job.id, run, job.log_path, 0, 1.0
    )
    assert (run_path / "vram.json").read_bytes() == new_vram
    assert (run_path / "vram_samples.jsonl").read_bytes() == new_samples
    assert not list(run_path.glob("*.part"))
    assert all(row["status"] == "skipped" for row in fetched)

    # sha256 不匹配：拒绝并清理 .part，保留旧文件
    bad_vram = b'{"peak_mib": 9999}'
    (run_path / "vram.json").write_bytes(b'{"peak_mib": 1}')
    payload_by_name["vram.json"] = bad_vram
    with pytest.raises(FtwError) as caught:
        dispatch._refresh_live_telemetry_artifacts(
            _target_stub(),
            job.id,
            project_dir,
            [{"path": "experiments/exp-001/vram.json", "sha256": vram_sha, "size": vram_size}],
        )
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert (run_path / "vram.json").read_bytes() == b'{"peak_mib": 1}'
    assert not list(run_path.glob("*.part"))

    # size 不匹配：即使未改内容，manifest size 错误也要退 18
    payload_by_name["vram.json"] = new_vram
    with pytest.raises(FtwError) as caught:
        dispatch._refresh_live_telemetry_artifacts(
            _target_stub(),
            job.id,
            project_dir,
            [{"path": "experiments/exp-001/vram.json", "sha256": vram_sha, "size": vram_size + 1}],
        )
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert not list(run_path.glob("*.part"))

    # adapter 冲突仍严格退 18（不被预刷新覆盖）
    adapter_path = project_dir / "artifacts" / "adapters" / "exp-001" / "adapter.bin"
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    adapter_path.write_bytes(b"local-old")
    adapter_manifest = [
        {
            "path": "artifacts/adapters/exp-001/adapter.bin",
            "sha256": _sha_and_size(b"remote-new")[0],
            "size": 10,
        }
    ]
    monkeypatch.setattr(remote, "job_manifest", lambda target, jid: adapter_manifest)
    with pytest.raises(FtwError) as caught:
        dispatch._collect(
            workspace, project_dir, _target_stub(), job.id, run, job.log_path, 0, 1.0
        )
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert adapter_path.read_bytes() == b"local-old"


def test_sync_remote_jobs_aggregates_counts_and_isolates_errors(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, job_ok = _make_remote_job(workspace, job_id="job-sync-ok")
    _, job_lock = _make_remote_job(workspace, job_id="job-sync-lock")
    _, job_err = _make_remote_job(workspace, job_id="job-sync-err")
    # 本地任务应被忽略
    jobs.create_job(workspace, "job-local", "demo", "train", "cmd", "state/logs/job-local.log")
    jobs.mark_running(workspace, "job-local")

    def _fake_sync(
        root: Path, job: jobs.Job, *, on_terminal: Any = None
    ) -> dict[str, Any]:
        if job.id == job_ok.id:
            return {"job_id": job.id, "status": "synced"}
        if job.id == job_lock.id:
            return {"job_id": job.id, "status": "skipped_locked"}
        if job.id == job_err.id:
            raise RuntimeError("boom")
        raise AssertionError(f"意外任务：{job.id}")

    monkeypatch.setattr(dispatch, "sync_remote_job", _fake_sync)
    counts = dispatch.sync_remote_jobs(workspace)
    assert counts == {
        "synced": 1,
        "skipped_locked": 1,
        "offline": 0,
        "lost": 0,
        "collected": 0,
        "errors": 1,
    }


def test_api_pipeline_loop_invokes_sync_remote_jobs_safely(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs.store_path(workspace).parent.mkdir(parents=True, exist_ok=True)
    jobs.create_job(workspace, "job-api-1", "demo", "train", "cmd", "state/logs/job-api-1.log")
    order: list[tuple[str, Any]] = []
    sleeps = 0

    async def _fake_sleep(seconds: float) -> None:
        nonlocal sleeps
        sleeps += 1
        if sleeps >= 2:
            raise asyncio.CancelledError

    def _fake_sync(root: Path, *, on_terminal: Any = None) -> dict[str, int]:
        order.append(("sync", on_terminal))
        raise RuntimeError("sync boom")

    def _fake_advance(root: Path, pipe_exec: Any, *, owner: str = "") -> None:
        order.append(("advance", owner))

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)
    monkeypatch.setattr(dispatch, "sync_remote_jobs", _fake_sync)
    monkeypatch.setattr(pipelines, "advance_pipelines", _fake_advance)
    fake_app = SimpleNamespace(state=SimpleNamespace(pipeline_worker_enabled=True))
    pipe_exec = SimpleNamespace()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(api_app._pipeline_loop(fake_app, workspace, pipe_exec))  # type: ignore[arg-type]

    assert order == [
        ("sync", service.notify_job_terminal),
        ("advance", "web"),
    ]


def test_sync_remote_jobs_propagates_non_unreachable_ftw_errors(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_paths: list[tuple[str, Path]] = []
    for idx, code in enumerate((remote.EXIT_REMOTE_VERIFY, EXIT_CONFIG), start=1):
        project_dir, job = _make_remote_job(
            workspace, job_id=f"job-err-{idx}", run_dir=f"experiments/exp-err-{idx}"
        )
        run_path = project_dir / str(job.run_dir)
        run_paths.append((job.id, run_path))
        monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())

        def _raise(*args: Any, _code: int = code, **kwargs: Any) -> dict[str, Any]:
            raise FtwError("non-unreachable error", code=_code)

        monkeypatch.setattr(remote, "job_telemetry", _raise)
        with pytest.raises(FtwError) as caught:
            dispatch.sync_remote_job(workspace, job)
        assert caught.value.code == code
        assert not (run_path / "first_offline").exists()
        assert jobs.get_job(workspace, job.id).status == "running"

    # 通过 sync_remote_jobs 聚合：进入 errors 且不写 first_offline、保持 running
    counts = dispatch.sync_remote_jobs(workspace)
    assert counts["errors"] == 2
    assert counts["offline"] == 0
    assert counts["lost"] == 0
    for jid, run_path in run_paths:
        assert jobs.get_job(workspace, jid).status == "running"
        assert not (run_path / "first_offline").exists()


def test_sync_locked_rereads_job_status_from_store(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (a) DB 已终态 succeeded：跳过 RPC 与文件写入
    project_dir, stale_done = _make_remote_job(workspace, job_id="job-stale-done")
    jobs.mark_finished(workspace, stale_done.id, 0)
    monkeypatch.setattr(remote, "get_remote", lambda root, alias: pytest.fail("终态不得读 target"))
    monkeypatch.setattr(
        remote, "job_telemetry", lambda *a, **k: pytest.fail("终态不得调用 job_telemetry")
    )
    terminals: list[str] = []
    res_done = dispatch.sync_remote_job(
        workspace, stale_done, on_terminal=lambda root, jid: terminals.append(jid)
    )
    assert res_done == {"job_id": stale_done.id, "status": "skipped_terminal"}
    assert terminals == []

    # (b) 调用方持旧 running 快照，但 DB 已为 lost：失联 >= 60s 不得重复触发 on_terminal
    project_dir, stale_lost = _make_remote_job(
        workspace, job_id="job-stale-lost", run_dir="experiments/exp-lost"
    )
    assert stale_lost.status == "running"
    jobs.mark_lost(workspace, stale_lost.id, "并发先标 lost")
    marker = project_dir / str(stale_lost.run_dir) / "first_offline"
    marker.write_text("2026-01-01T00:00:00+00:00", encoding="utf-8")
    old_time = time.time() - dispatch.LOST_AFTER_S - 5.0
    os.utime(marker, (old_time, old_time))
    monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())

    def _unreachable(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FtwError("ssh down", code=remote.EXIT_REMOTE_UNREACHABLE)

    monkeypatch.setattr(remote, "job_telemetry", _unreachable)
    res_lost = dispatch.sync_remote_job(
        workspace, stale_lost, on_terminal=lambda root, jid: terminals.append(jid)
    )
    assert res_lost == {"job_id": stale_lost.id, "status": "lost"}
    assert terminals == []


def test_refresh_live_telemetry_rejects_non_ascii_sha_and_scopes_paths(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, job = _make_remote_job(workspace)
    run_path = project_dir / str(job.run_dir)
    (run_path / "vram.json").write_bytes(b'{"peak_mib": 1}')
    other_dir = project_dir / "other"
    other_dir.mkdir(parents=True, exist_ok=True)
    other_vram = other_dir / "vram.json"
    other_vram.write_bytes(b'{"keep": true}')
    logs_dir = project_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logs_vram = logs_dir / "vram.json"
    logs_vram.write_bytes(b'{"logs": true}')

    monkeypatch.setattr(
        remote, "_run", lambda *a, **k: pytest.fail("非法 sha256 不得发起 scp")
    )
    with pytest.raises(FtwError) as caught:
        dispatch._refresh_live_telemetry_artifacts(
            _target_stub(),
            job.id,
            project_dir,
            [{"path": "experiments/exp-001/vram.json", "sha256": "你好", "size": 15}],
            run_path,
        )
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert (run_path / "vram.json").read_bytes() == b'{"peak_mib": 1}'
    assert not list(run_path.glob("*.part"))

    # logs/ 与 run_dir 外同名文件均被跳过，不得覆盖
    new_bytes = b'{"peak_mib": 99}'
    new_sha, new_size = _sha_and_size(new_bytes)
    monkeypatch.setattr(
        remote, "_run", lambda *a, **k: pytest.fail("不得刷新 logs/ 或 run_dir 外文件")
    )
    dispatch._refresh_live_telemetry_artifacts(
        _target_stub(),
        job.id,
        project_dir,
        [
            {"path": "logs/vram.json", "sha256": new_sha, "size": new_size},
            {"path": "other/vram.json", "sha256": new_sha, "size": new_size},
        ],
        run_path,
    )
    assert other_vram.read_bytes() == b'{"keep": true}'
    assert logs_vram.read_bytes() == b'{"logs": true}'

    # 若远端 scp 将 .part 写成目录，校验失败退 18 并 rmtree 清理
    def _dir_scp(argv: list[str], timeout: int = 0) -> subprocess.CompletedProcess[str]:
        local_dst = Path(argv[-1])
        local_dst.unlink(missing_ok=True)
        local_dst.mkdir()
        (local_dst / "nested").write_text("x", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(remote, "_run", _dir_scp)
    with pytest.raises(FtwError) as caught:
        dispatch._refresh_live_telemetry_artifacts(
            _target_stub(),
            job.id,
            project_dir,
            [{"path": "experiments/exp-001/vram.json", "sha256": new_sha, "size": new_size}],
            run_path,
        )
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert not list(run_path.glob("*.part"))

    # telemetry_cursor.json symlink 逃逸在读取前被拒绝
    outside = tmp_path / "ext_cursor.json"
    outside.write_text('{"log_offset": 12}', encoding="utf-8")
    (run_path / dispatch.TELEMETRY_CURSOR_FILE).symlink_to(outside)
    with pytest.raises(FtwError) as caught:
        dispatch._load_telemetry_cursor(run_path)
    assert caught.value.code == EXIT_CONFIG


def test_matches_manifest_rejects_symlink_target(tmp_path: Path) -> None:
    content = b'{"peak_mib": 1}\n'
    sha, size = _sha_and_size(content)
    real = tmp_path / "vram.json"
    real.write_bytes(content)
    link = tmp_path / "vram-link.json"
    link.symlink_to(real)
    assert dispatch._matches_manifest(real, sha, size) is True
    assert dispatch._matches_manifest(link, sha, size) is False


def test_sync_locked_propagates_host_key_mismatch_exit_18(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, job = _make_remote_job(workspace, job_id="job-hk-18")
    run_path = project_dir / str(job.run_dir)
    monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())
    monkeypatch.setattr(
        remote,
        "_run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=255,
            stdout="",
            stderr="REMOTE HOST IDENTIFICATION HAS CHANGED!\n",
        ),
    )
    with pytest.raises(FtwError) as caught:
        dispatch._sync_locked(workspace, job)
    assert caught.value.code == remote.EXIT_REMOTE_VERIFY
    assert not (run_path / "first_offline").exists()
    assert jobs.get_job(workspace, job.id).status == "running"


def test_mark_lost_preserves_prior_stop_unconfirmed_phase(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, job = _make_remote_job(workspace, job_id="job-lost-phase", status="lost")
    run_path = project_dir / str(job.run_dir)
    runner.write_run_state(run_path, job.id, "lost", "stop_unconfirmed")
    marker = run_path / "first_offline"
    marker.write_text("2026-01-01T00:00:00+00:00", encoding="utf-8")
    old_time = time.time() - dispatch.LOST_AFTER_S - 5.0
    os.utime(marker, (old_time, old_time))
    monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())
    monkeypatch.setattr(
        remote,
        "job_telemetry",
        lambda *a, **k: (_ for _ in ()).throw(
            FtwError("ssh unreachable", code=remote.EXIT_REMOTE_UNREACHABLE)
        ),
    )
    res = dispatch.sync_remote_job(workspace, job)
    assert res == {"job_id": job.id, "status": "lost"}
    status_data = json.loads((run_path / "status.json").read_text(encoding="utf-8"))
    assert status_data["status"] == "lost"
    assert status_data["phase"] == "stop_unconfirmed"


def test_mark_lost_preserves_stop_unconfirmed_when_prev_status_running(workspace: Path) -> None:
    project_dir, job = _make_remote_job(
        workspace, job_id="job-lost-race", run_dir="experiments/exp-race", status="running"
    )
    run = runner.run_context(project_dir, job)
    assert run is not None
    runner.write_run_state(run.run_dir, job.id, "lost", "stop_unconfirmed")

    dispatch._mark_lost(workspace, run, job.id, offline_s=65.0)

    assert jobs.get_job(workspace, job.id).status == "lost"
    status_data = json.loads((run.run_dir / "status.json").read_text(encoding="utf-8"))
    assert status_data["status"] == "lost"
    assert status_data["phase"] == "stop_unconfirmed"


def test_dead_agent_code_13_triggers_offline_and_lost(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1：远端 agent 挂掉返回 JSON code=13 时，sync_remote_job 计失联并在 60s 后标 lost。"""
    project_dir, job = _make_remote_job(
        workspace, job_id="job-dead-agent", run_dir="experiments/exp-dead", status="running"
    )
    run_path = project_dir / str(job.run_dir)
    monkeypatch.setattr(remote, "get_remote", lambda root, alias: _target_stub())
    monkeypatch.setattr(
        remote,
        "_run",
        lambda argv, timeout=None: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"error": "Connection refused", "code": 13}),
            stderr="",
        ),
    )

    first = dispatch.sync_remote_job(workspace, job)
    assert first == {"job_id": job.id, "status": "offline"}
    marker = run_path / "first_offline"
    assert marker.is_file()
    old_time = time.time() - dispatch.LOST_AFTER_S - 5.0
    os.utime(marker, (old_time, old_time))

    second = dispatch.sync_remote_job(workspace, job)
    assert second == {"job_id": job.id, "status": "lost"}
    assert jobs.get_job(workspace, job.id).status == "lost"
