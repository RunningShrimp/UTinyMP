"""远端模型导出、SHA-256 回收与 R4 清理单测（REQ-CLOUD-004）。"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

import ftflow
from ftflow.api.app import create_app
from ftflow.core import jobs, model_export, models, ports
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_EXPORT,
    EXIT_REMOTE_VERIFY,
    FtwError,
)
from ftflow.core.workspace import init_workspace, new_project
from ftflow.deploy import remote, remote_export
from ftflow.deploy import remote_agent as agent


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wait_for(predicate: Any, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def _http_call(
    port: int,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    token: str | None = None,
    method: str | None = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    verb = method or ("POST" if body is not None else "GET")
    try:
        conn.request(verb, path, body=body, headers=headers)
        resp = conn.getresponse()
        status, raw = resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()
    return status, json.loads(raw)


@pytest.fixture()
def agent_server(tmp_path: Path):
    state_dir = tmp_path / "agent"
    state_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ftflow.__file__).resolve().parents[1])
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ftflow.deploy.remote_agent",
            "--state",
            str(state_dir),
            "--serve",
            "--port",
            "0",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    state_file = state_dir / "agent.json"
    token_file = state_dir / "agent.token"
    assert _wait_for(lambda: state_file.is_file() and token_file.is_file())
    state = json.loads(state_file.read_text(encoding="utf-8"))
    token = token_file.read_text(encoding="utf-8").strip()
    try:
        yield state_dir, int(state["port"]), token
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path, TestClient]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "远端导出测试", None)
    adapter = project / "artifacts" / "adapters" / "exp-001"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 8}), encoding="utf-8"
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter-weights")
    remote.add_remote(root, "gpu-1", "198.51.100.10", user="root", port=22)
    app = create_app(root, token="secret-tok")
    client = TestClient(app)
    client.headers.update({"Authorization": "Bearer secret-tok"})
    return root, project, client


def _stub_verified_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "ensure_host_key", lambda _r, _a, accept_new=False: "SHA256:ok")


# ---------------------------------------------------------------------------
# 1. remote_agent.cleanup_job_artifacts & POST /jobs/<id>/cleanup
# ---------------------------------------------------------------------------


def test_agent_cleanup_job_artifacts_success_symlink_safety_and_idempotency(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "agent"
    runs_dir = tmp_path / "runs"
    workdir = runs_dir / "job-clean-1"
    sub = workdir / "artifacts" / "exports" / "exp-001-merged"
    sub.mkdir(parents=True)
    (sub / "model.bin").write_bytes(b"0123456789")
    outside = tmp_path / "outside-secret.bin"
    outside.write_bytes(b"X" * 500)
    (sub / "ext_link.bin").symlink_to(outside)

    agent._write_job(
        state_dir,
        "job-clean-1",
        {
            "id": "job-clean-1",
            "workdir": str(workdir),
            "status": "succeeded",
            "pid": 0,
            "exit_code": 0,
            "started_at": "2026-12-29T00:00:00+0000",
            "finished_at": "2026-12-29T00:01:00+0000",
        },
    )

    res = agent.cleanup_job_artifacts(state_dir, "job-clean-1")
    assert res["ok"] is True
    assert res["job_id"] == "job-clean-1"
    assert res["cleaned"] is True
    # 软链目标字节绝不计入 freed_bytes，且外部文件绝不被删除。
    assert res["freed_bytes"] == 10
    assert "artifacts/exports/exp-001-merged/model.bin" in res["removed_paths"]
    assert not workdir.exists()
    assert outside.read_bytes() == b"X" * 500

    persisted = agent.read_job(state_dir, "job-clean-1")
    assert persisted["cleaned"] is True
    assert persisted["cleaned_freed_bytes"] == 10
    first_at = persisted["cleaned_at"]

    # 幂等重调：目录已不存在时返回空列表与 0 字节，保留首次 cleaned_at。
    again = agent.cleanup_job_artifacts(state_dir, "job-clean-1")
    assert again == {
        "ok": True,
        "job_id": "job-clean-1",
        "cleaned": True,
        "removed_paths": [],
        "freed_bytes": 0,
    }
    assert agent.read_job(state_dir, "job-clean-1")["cleaned_at"] == first_at


def test_agent_cleanup_caps_removed_paths_at_200(tmp_path: Path) -> None:
    state_dir = tmp_path / "agent"
    workdir = tmp_path / "runs" / "job-many"
    workdir.mkdir(parents=True)
    for idx in range(215):
        (workdir / f"f-{idx:03d}.txt").write_bytes(b"a")
    agent._write_job(
        state_dir,
        "job-many",
        {"id": "job-many", "workdir": str(workdir), "status": "succeeded", "pid": 0},
    )
    res = agent.cleanup_job_artifacts(state_dir, "job-many")
    assert len(res["removed_paths"]) == agent.CLEANUP_MAX_PATHS
    assert res["freed_bytes"] == 215


def test_agent_cleanup_rejects_busy_missing_and_escaping_paths(tmp_path: Path) -> None:
    state_dir = tmp_path / "agent"
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)

    # 不存在任务 -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        agent.cleanup_job_artifacts(state_dir, "job-missing")

    # 非法 job_id -> ValueError
    with pytest.raises(ValueError):
        agent.cleanup_job_artifacts(state_dir, "../escape")

    # 活跃任务（persisted running + alive pid） -> JobBusyError
    busy_dir = runs_dir / "job-busy"
    busy_dir.mkdir()
    agent._write_job(
        state_dir,
        "job-busy",
        {
            "id": "job-busy",
            "workdir": str(busy_dir),
            "status": "running",
            "pid": os.getpid(),
        },
    )
    with pytest.raises(agent.JobBusyError):
        agent.cleanup_job_artifacts(state_dir, "job-busy")
    assert busy_dir.is_dir()

    # 活跃任务但 pid 损坏不可解析 -> fail-closed 拒绝清理
    corrupt_dir = runs_dir / "job-corrupt-pid"
    corrupt_dir.mkdir()
    agent._write_job(
        state_dir,
        "job-corrupt-pid",
        {
            "id": "job-corrupt-pid",
            "workdir": str(corrupt_dir),
            "status": "running",
            "pid": "not-a-pid",
        },
    )
    with pytest.raises(agent.JobBusyError):
        agent.cleanup_job_artifacts(state_dir, "job-corrupt-pid")
    assert corrupt_dir.is_dir()

    # workdir 越界或不匹配 -> ValueError
    outside = tmp_path / "outside"
    outside.mkdir()
    agent._write_job(
        state_dir,
        "job-escape",
        {"id": "job-escape", "workdir": str(outside), "status": "succeeded", "pid": 0},
    )
    with pytest.raises(ValueError):
        agent.cleanup_job_artifacts(state_dir, "job-escape")
    assert outside.is_dir()

    # candidate 本身为符号链接 -> ValueError
    sym_job = runs_dir / "job-sym"
    sym_job.symlink_to(outside)
    agent._write_job(
        state_dir,
        "job-sym",
        {"id": "job-sym", "workdir": str(sym_job), "status": "succeeded", "pid": 0},
    )
    with pytest.raises(ValueError):
        agent.cleanup_job_artifacts(state_dir, "job-sym")
    assert outside.is_dir()

    # runs 目录本身为符号链接 -> ValueError
    other_state = tmp_path / "other_parent" / "agent"
    other_state.mkdir(parents=True)
    (other_state.parent / "runs").symlink_to(outside)
    agent._write_job(
        other_state,
        "job-runs-sym",
        {"id": "job-runs-sym", "status": "succeeded", "pid": 0},
    )
    with pytest.raises(ValueError):
        agent.cleanup_job_artifacts(other_state, "job-runs-sym")


def test_http_cleanup_route_round_trip(
    agent_server: tuple[Path, int, str], tmp_path: Path
) -> None:
    state_dir, port, token = agent_server
    workdir = tmp_path / "runs" / "job-http-clean"
    workdir.mkdir(parents=True)

    # 未鉴权 -> 401
    code, body = _http_call(port, "/jobs/job-http-clean/cleanup", {}, token=None)
    assert code == 401 and body == {"error": "unauthorized"}

    # 非法 job_id -> 400
    code, _ = _http_call(port, "/jobs/bad$id/cleanup", {}, token=token)
    assert code == 400

    # 任务不存在 -> 404
    code, _ = _http_call(port, "/jobs/job-nope/cleanup", {}, token=token)
    assert code == 404

    # 在跑任务 -> 409 / code=17
    code, _ = _http_call(
        port,
        "/jobs",
        {
            "id": "job-http-clean",
            "command": [sys.executable, "-c", "import time; time.sleep(30)"],
            "workdir": str(workdir),
            "exclusive_gpu": False,
        },
        token=token,
    )
    assert code == 202
    code, busy = _http_call(port, "/jobs/job-http-clean/cleanup", {}, token=token)
    assert code == 409 and busy["code"] == 17

    # 停止后清理 -> 200
    code, _ = _http_call(port, "/jobs/job-http-clean/stop", {}, token=token)
    assert code == 200
    (workdir / "weight.bin").write_bytes(b"12345")
    code, cleaned = _http_call(port, "/jobs/job-http-clean/cleanup", {}, token=token)
    assert code == 200
    assert cleaned["ok"] is True
    assert cleaned["cleaned"] is True
    assert cleaned["freed_bytes"] == 5
    assert cleaned["removed_paths"] == ["weight.bin"]
    assert not workdir.exists()
    assert agent.read_job(state_dir, "job-http-clean")["cleaned"] is True

    # 越界 workdir -> 400
    outside = tmp_path / "ext"
    outside.mkdir()
    agent._write_job(
        state_dir,
        "job-http-bad",
        {"id": "job-http-bad", "workdir": str(outside), "status": "succeeded", "pid": 0},
    )
    code, _ = _http_call(port, "/jobs/job-http-bad/cleanup", {}, token=token)
    assert code == 400


# ---------------------------------------------------------------------------
# 2. remote_export 单元测试
# ---------------------------------------------------------------------------


def test_remote_export_preview_strips_local_snapshot_and_blocks_quantized_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    fake_snap = tmp_path / "local-host-snapshot"
    fake_snap.mkdir()
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: fake_snap)

    opts = remote_export.RemoteExportOptions(fmt="ollama", quant="q4_k_m", dry_run=True)
    preview = remote_export.preview_remote_export(root, "demo", "gpu-1", opts)
    assert preview["ok"] is True
    assert preview["target"] == "gpu-1"
    assert preview["export_id"] == "exp-001-ollama-q4_k_m"
    assert "--target gpu-1" in preview["cli"]
    assert str(fake_snap) not in json.dumps(preview)
    assert str(project) not in json.dumps(preview)

    # 非法别名拒退 EXIT_CONFIG
    with pytest.raises(FtwError) as bad_alias:
        remote_export.validate_target_alias("bad;rm")
    assert bad_alias.value.code == EXIT_CONFIG

    # 量化态配方强制拒退 EXIT_EXPORT (8)
    class _QuantAdapter:
        BINARY = "llamafactory-cli"

        def render_export_recipe(self, **_kw: Any) -> dict[str, Any]:
            return {"model_name_or_path": "m", "quantization_bit": 4}

    monkeypatch.setattr(ports, "get_engine_adapter", lambda: _QuantAdapter())
    with pytest.raises(FtwError) as quant_err:
        remote_export.preview_remote_export(root, "demo", "gpu-1", opts)
    assert quant_err.value.code == EXIT_EXPORT


def test_remote_export_dispatch_tracks_job_exclusive_gpu_and_handles_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    fake_snap = tmp_path / "should-not-leak-snap"
    fake_snap.mkdir()
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: fake_snap)

    seen: dict[str, Any] = {}

    def _fake_sync(
        target: dict[str, Any], proj_dir: Path, job_id: str, extra: tuple[str, ...] = ()
    ) -> list[str]:
        seen["sync"] = (target["host"], proj_dir, job_id, extra)
        recipe_rel = next(p for p in extra if p.endswith(model_export.RECIPE_NAME))
        recipe_data = yaml.safe_load((proj_dir / recipe_rel).read_text(encoding="utf-8"))
        seen["recipe"] = recipe_data
        return list(extra)

    def _fake_agent_call(
        _target: dict[str, Any], method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        seen["call"] = (method, path, payload)
        return {"id": payload["id"] if payload else "x", "status": "running"}

    monkeypatch.setattr(remote, "sync_project", _fake_sync)
    monkeypatch.setattr(remote, "agent_call", _fake_agent_call)

    opts = remote_export.RemoteExportOptions(fmt="merged")
    job, preview = remote_export.dispatch_remote_export(root, "demo", "gpu-1", opts)
    assert job.kind == "model.export.remote"
    assert job.status == "running"
    assert preview["target"] == "gpu-1"
    assert str(fake_snap) not in json.dumps(seen["recipe"])
    assert not Path(str(seen["recipe"]["model_name_or_path"])).is_absolute()

    method, path, spec = seen["call"]
    assert method == "POST" and path == "/jobs"
    assert spec["exclusive_gpu"] is True
    assert spec["kind"] == "model.export"
    assert spec["artifacts"] == ["artifacts/exports/exp-001-merged"]
    assert isinstance(spec["command"], list)

    remote_note = json.loads((project / str(job.run_dir) / "remote.json").read_text("utf-8"))
    assert remote_note["alias"] == "gpu-1"
    assert remote_note["remote_job_id"] == job.id

    # 派发失败时必须将本地 Job 标记为 failed，不得遗留 running 状态。
    def _boom(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise FtwError("agent down", code=13)

    monkeypatch.setattr(remote, "agent_call", _boom)
    with pytest.raises(FtwError) as err:
        remote_export.dispatch_remote_export(root, "demo", "gpu-1", opts)
    assert err.value.code == 13
    all_jobs = jobs.list_project_jobs(root, "demo", limit=5)
    failed_jobs = [item for item in all_jobs if item.id != job.id]
    assert len(failed_jobs) == 1
    assert failed_jobs[0].status == "failed"
    assert failed_jobs[0].exit_code == 13


def test_remote_export_collect_verifies_sha256_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "model.export.remote", "cmd", f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)

    rel_weight = "artifacts/exports/exp-001-merged/model.safetensors"
    rel_manifest = "artifacts/exports/exp-001-merged/export_manifest.json"
    weight_bytes = b"merged-weights-ok"
    manifest_bytes = json.dumps(
        {
            "format": "merged",
            "cleaned_intermediate": [],
            "files": [
                {
                    "path": "model.safetensors",
                    "size": len(weight_bytes),
                    "sha256": _sha256(weight_bytes),
                }
            ],
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")
    w_digest = _sha256(weight_bytes)
    m_digest = _sha256(manifest_bytes)
    remote_files = {rel_weight: weight_bytes, rel_manifest: manifest_bytes}

    def _fake_agent_call(
        _t: dict[str, Any], method: str, path: str
    ) -> dict[str, Any]:
        if (method, path) == ("GET", f"/jobs/{job_id}"):
            return {"id": job_id, "status": "succeeded", "exit_code": 0}
        if (method, path) == ("GET", f"/jobs/{job_id}/manifest"):
            return {
                "files": [
                    {"path": "logs/job.log", "sha256": "0" * 64, "size": 1},
                    {"path": rel_weight, "sha256": w_digest, "size": len(weight_bytes)},
                    {"path": rel_manifest, "sha256": m_digest, "size": len(manifest_bytes)},
                ]
            }
        return {}

    def _fake_fetch_ok(
        _t: dict[str, Any], _jid: str, proj_dir: Path, files: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for row in files:
            rel = str(row["path"])
            data = remote_files[rel]
            expected = str(row["sha256"])
            dst = proj_dir / rel
            if dst.is_file():
                actual = _sha256(dst.read_bytes())
                status = "skipped" if actual == expected else "conflict"
                rows.append({"path": rel, "status": status, "sha256": actual})
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            rows.append({"path": rel, "status": "ok", "sha256": _sha256(data)})
        return rows

    monkeypatch.setattr(remote, "agent_call", _fake_agent_call)
    monkeypatch.setattr(remote, "fetch_artifacts", _fake_fetch_ok)
    res = remote_export.collect_remote_export(root, "demo", job_id, "gpu-1", "exp-001-merged")
    assert res["ok"] is True
    assert res["remote_target"] == "gpu-1"
    assert res["remote_job_id"] == job_id
    assert res["remote_cleaned"] is False
    assert jobs.get_job(root, job_id).status == "succeeded"

    # 远端生成的 export_manifest.json 绝不被原地篡改，状态落在 sidecar 中。
    exp_dir = project / "artifacts" / "exports" / "exp-001-merged"
    assert (exp_dir / model_export.MANIFEST_NAME).read_bytes() == manifest_bytes
    sidecar = json.loads((exp_dir / remote_export.REMOTE_EXPORT_STATE_FILENAME).read_text("utf-8"))
    assert sidecar["remote_target"] == "gpu-1"
    assert sidecar["remote_job_id"] == job_id
    assert sidecar["remote_cleaned"] is False

    # 重复 collect 幂等无 SHA-256 冲突（全部 skipped）。
    repeat = remote_export.collect_remote_export(root, "demo", job_id, "gpu-1", "exp-001-merged")
    assert repeat["ok"] is True
    assert all(row["status"] == "skipped" for row in repeat["fetched"])
    assert (exp_dir / model_export.MANIFEST_NAME).read_bytes() == manifest_bytes

    # mismatch/conflict 必须 fail-closed 退 18，且不落盘 manifest/sidecar。
    bad_export = "exp-001-bad"
    bad_rel = f"artifacts/exports/{bad_export}/model.safetensors"
    monkeypatch.setattr(
        remote,
        "agent_call",
        lambda _t, m, p: {"id": job_id, "status": "succeeded", "exit_code": 0}
        if (m, p) == ("GET", f"/jobs/{job_id}")
        else {"files": [{"path": bad_rel, "sha256": w_digest, "size": len(weight_bytes)}]},
    )
    for bad_status in ("mismatch", "conflict"):
        monkeypatch.setattr(
            remote,
            "fetch_artifacts",
            lambda *_a, st=bad_status: [{"path": bad_rel, "status": st, "sha256": "deadbeef"}],
        )
        with pytest.raises(FtwError) as err:
            remote_export.collect_remote_export(root, "demo", job_id, "gpu-1", bad_export)
        assert err.value.code == EXIT_REMOTE_VERIFY
        bad_dir = project / "artifacts" / "exports" / bad_export
        assert not (bad_dir / model_export.MANIFEST_NAME).exists()
        assert not (bad_dir / remote_export.REMOTE_EXPORT_STATE_FILENAME).exists()


def test_remote_export_collect_rejects_non_succeeded_empty_and_out_of_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    job_id = jobs.next_id()
    run_rel = f"experiments/{job_id}"
    jobs.create_job(
        root,
        job_id,
        "demo",
        "model.export.remote",
        "cmd",
        f"state/logs/{job_id}.log",
        run_dir=run_rel,
    )
    jobs.mark_running(root, job_id)
    run_dir = project / run_rel
    run_dir.mkdir(parents=True, exist_ok=True)
    # remote.json 中记录不同的 remote_job_id 时，collect 必须使用它。
    remote_jid = "job-remote-alias-99"
    (run_dir / remote_export.REMOTE_NOTE_FILENAME).write_text(
        json.dumps(
            {
                "alias": "gpu-1",
                "remote_job_id": remote_jid,
                "export_id": "exp-001-merged",
            }
        ),
        encoding="utf-8",
    )
    fetch_called = False

    def _forbid_fetch(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        nonlocal fetch_called
        fetch_called = True
        return []

    monkeypatch.setattr(remote, "fetch_artifacts", _forbid_fetch)

    # 1) running -> EXIT_CONCURRENT (17)，不标成功、不写 manifest
    monkeypatch.setattr(
        remote,
        "agent_call",
        lambda _t, m, p: {"id": remote_jid, "status": "running", "exit_code": None}
        if (m, p) == ("GET", f"/jobs/{remote_jid}")
        else {},
    )
    with pytest.raises(FtwError) as run_err:
        remote_export.collect_remote_export(root, "demo", job_id, "gpu-1", "exp-001-merged")
    assert run_err.value.code == EXIT_CONCURRENT
    assert jobs.get_job(root, job_id).status == "running"

    # 2) failed / non-zero exit -> EXIT_EXPORT (8)，不标成功、不写 manifest
    monkeypatch.setattr(
        remote,
        "agent_call",
        lambda _t, m, p: {"id": remote_jid, "status": "failed", "exit_code": 2}
        if (m, p) == ("GET", f"/jobs/{remote_jid}")
        else {},
    )
    with pytest.raises(FtwError) as fail_err:
        remote_export.collect_remote_export(root, "demo", job_id, "gpu-1", "exp-001-merged")
    assert fail_err.value.code == EXIT_EXPORT
    assert jobs.get_job(root, job_id).status == "running"

    # 3) 仅含 logs/ 的空清单 -> EXIT_REMOTE_VERIFY (18)
    monkeypatch.setattr(
        remote,
        "agent_call",
        lambda _t, m, p: {"id": remote_jid, "status": "succeeded", "exit_code": 0}
        if (m, p) == ("GET", f"/jobs/{remote_jid}")
        else {"files": [{"path": "logs/job.log", "sha256": "a" * 64, "size": 3}]},
    )
    with pytest.raises(FtwError) as empty_err:
        remote_export.collect_remote_export(root, "demo", job_id, "gpu-1", "exp-001-merged")
    assert empty_err.value.code == EXIT_REMOTE_VERIFY

    # 4) 越界 manifest 路径在 fetch_artifacts 之前即被拒绝（EXIT_REMOTE_VERIFY=18）
    for bad_path in (
        "artifacts/exports/other-exp/model.bin",
        "artifacts/adapters/exp-001/adapter_model.safetensors",
        "artifacts/exports/exp-001-merged/../other/x.bin",
        "/etc/passwd",
        "artifacts/exports/exp-001-merged/./model.bin",
        "artifacts/exports/exp-001-merged//model.bin",
        "artifacts/exports/exp-001-merged\\model.bin",
    ):
        monkeypatch.setattr(
            remote,
            "agent_call",
            lambda _t, m, p, bp=bad_path: {
                "id": remote_jid,
                "status": "succeeded",
                "exit_code": 0,
            }
            if (m, p) == ("GET", f"/jobs/{remote_jid}")
            else {"files": [{"path": bp, "sha256": "a" * 64, "size": 3}]},
        )
        with pytest.raises(FtwError) as scope_err:
            remote_export.collect_remote_export(root, "demo", job_id, "gpu-1", "exp-001-merged")
        assert scope_err.value.code == EXIT_REMOTE_VERIFY, bad_path

    assert fetch_called is False
    exp_dir = project / "artifacts" / "exports" / "exp-001-merged"
    assert not (exp_dir / model_export.MANIFEST_NAME).exists()
    assert not (exp_dir / remote_export.REMOTE_EXPORT_STATE_FILENAME).exists()


def test_remote_export_cleanup_enforces_r4_updates_sidecar_and_audits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    exp_dir = project / "artifacts" / "exports" / "exp-001-merged"
    exp_dir.mkdir(parents=True)
    manifest_path = exp_dir / model_export.MANIFEST_NAME
    original_manifest = json.dumps({"format": "merged", "files": []})
    manifest_path.write_text(original_manifest, encoding="utf-8")
    state_path = exp_dir / remote_export.REMOTE_EXPORT_STATE_FILENAME
    state_path.write_text(
        json.dumps(
            {
                "export_id": "exp-001-merged",
                "remote_target": "gpu-1",
                "remote_job_id": "job-r1",
                "remote_cleaned": False,
            }
        ),
        encoding="utf-8",
    )

    called: list[tuple[str, str]] = []

    def _fake_call(
        _t: dict[str, Any], method: str, path: str, _payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        called.append((method, path))
        return {
            "ok": True,
            "removed_paths": ["artifacts/exports/exp-001-merged/w.bin"],
            "freed_bytes": 42,
        }

    monkeypatch.setattr(remote, "agent_call", _fake_call)

    with pytest.raises(FtwError) as deny:
        remote_export.cleanup_remote_export(root, "demo", "exp-001-merged", confirm=False)
    assert deny.value.code == EXIT_APPROVAL
    assert called == []

    res = remote_export.cleanup_remote_export(root, "demo", "exp-001-merged", confirm=True)
    assert called == [("POST", "/jobs/job-r1/cleanup")]
    assert res["ok"] is True
    assert res["cleaned"] is True
    assert res["freed_bytes"] == 42
    assert res["audit_ref"] == "agent/audit/demo.jsonl"

    # sidecar 已更新，export_manifest.json 原样未变。
    assert manifest_path.read_text(encoding="utf-8") == original_manifest
    updated_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert updated_state["remote_cleaned"] is True
    audit_lines = (root / "agent" / "audit" / "demo.jsonl").read_text("utf-8").splitlines()
    assert len(audit_lines) == 1
    assert json.loads(audit_lines[0])["action"] == "model_export.remote_cleanup"


# ---------------------------------------------------------------------------
# 3. FastAPI HTTP 契约测试
# ---------------------------------------------------------------------------


def test_api_remote_export_dry_run_dispatch_replay_list_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)

    # 1) dry_run=True 返回 200 并包含 target 与 cli，且脱敏工作区路径
    dry = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged", "target": "gpu-1", "dry_run": True},
    )
    assert dry.status_code == 200
    dry_body = dry.json()
    assert dry_body["target"] == "gpu-1"
    assert "--target gpu-1" in dry_body["cli"]
    assert str(root) not in dry.text

    # 2) dry_run=False 缺 Idempotency-Key -> 400
    missing_key = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged", "target": "gpu-1"},
    )
    assert missing_key.status_code == 400

    # 3) 派发 202 + 同键重放 200
    calls = 0

    def _fake_dispatch(
        ws_root: Path,
        name: str,
        target_alias: str,
        _opts: remote_export.RemoteExportOptions,
    ) -> tuple[jobs.Job, dict[str, Any]]:
        nonlocal calls
        calls += 1
        jid = jobs.next_id()
        jobs.create_job(
            ws_root,
            jid,
            name,
            "model.export.remote",
            "ftflow model export",
            f"state/logs/{jid}.log",
        )
        jobs.mark_running(ws_root, jid)
        return jobs.get_job(ws_root, jid), {
            "export_id": "exp-001-merged",
            "output_dir": "artifacts/exports/exp-001-merged",
            "template": "qwen",
            "template_warning": None,
            "cli": f"ftflow model export demo --format merged --target {target_alias}",
            "target": target_alias,
        }

    monkeypatch.setattr(remote_export, "dispatch_remote_export", _fake_dispatch)
    dispatched = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged", "target": "gpu-1"},
        headers={"Idempotency-Key": "rem-exp-1"},
    )
    assert dispatched.status_code == 202
    d_body = dispatched.json()
    assert set(d_body.keys()) == {
        "job",
        "replayed",
        "command",
        "export_id",
        "output_dir",
        "template",
        "template_warning",
        "cli",
        "target",
    }
    assert d_body["replayed"] is False
    assert d_body["target"] == "gpu-1"

    replay = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged", "target": "gpu-1"},
        headers={"Idempotency-Key": "rem-exp-1"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["job"]["id"] == d_body["job"]["id"]
    assert calls == 1

    # 4) GET /model/exports 从独立 sidecar 合并读取 remote_* 字段
    local_dir = project / "artifacts" / "exports" / "exp-000-local"
    local_dir.mkdir(parents=True)
    (local_dir / model_export.MANIFEST_NAME).write_text(
        json.dumps({"format": "merged", "created_at": "2026-12-28T00:00:00+00:00", "files": []}),
        encoding="utf-8",
    )
    rem_dir = project / "artifacts" / "exports" / "exp-001-merged"
    rem_dir.mkdir(parents=True)
    (rem_dir / model_export.MANIFEST_NAME).write_text(
        json.dumps({"format": "merged", "created_at": "2026-12-29T00:00:00+00:00", "files": []}),
        encoding="utf-8",
    )
    (rem_dir / remote_export.REMOTE_EXPORT_STATE_FILENAME).write_text(
        json.dumps(
            {
                "export_id": "exp-001-merged",
                "remote_target": "gpu-1",
                "remote_job_id": "job-r9",
                "remote_cleaned": False,
            }
        ),
        encoding="utf-8",
    )
    listed = client.get("/api/projects/demo/model/exports")
    assert listed.status_code == 200
    by_id = {item["export_id"]: item for item in listed.json()["exports"]}
    assert by_id["exp-000-local"]["remote_target"] is None
    assert by_id["exp-000-local"]["remote_job_id"] is None
    assert by_id["exp-000-local"]["remote_cleaned"] is False
    assert by_id["exp-001-merged"]["remote_target"] == "gpu-1"
    assert by_id["exp-001-merged"]["remote_job_id"] == "job-r9"
    assert by_id["exp-001-merged"]["remote_cleaned"] is False

    # 5) remote-cleanup 路由：401/422/409(code=6)/200 与幂等重放
    anon = TestClient(create_app(root, token="secret-tok"))
    cleanup_url = "/api/projects/demo/model/exports/exp-001-merged/remote-cleanup"
    assert anon.post(cleanup_url, json={}).status_code == 401
    assert (
        client.post(
            "/api/projects/demo/model/exports/exp-001-merged/remote-cleanup",
            json={"confirm": True, "extra": 1},
            headers={"Idempotency-Key": "cln-extra"},
        ).status_code
        == 422
    )
    denied = client.post(
        "/api/projects/demo/model/exports/exp-001-merged/remote-cleanup",
        json={"confirm": False},
        headers={"Idempotency-Key": "cln-deny"},
    )
    assert denied.status_code == 409
    assert denied.json()["code"] == EXIT_APPROVAL

    cleanup_calls = 0

    def _fake_agent_cleanup(
        _t: dict[str, Any], _m: str, _p: str, _body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        nonlocal cleanup_calls
        cleanup_calls += 1
        return {"ok": True, "removed_paths": ["w.bin"], "freed_bytes": 128}

    monkeypatch.setattr(remote, "agent_call", _fake_agent_cleanup)
    ok_resp = client.post(
        "/api/projects/demo/model/exports/exp-001-merged/remote-cleanup",
        json={"confirm": True},
        headers={"Idempotency-Key": "cln-ok"},
    )
    assert ok_resp.status_code == 200
    ok_body = ok_resp.json()
    assert ok_body["ok"] is True
    assert ok_body["export_id"] == "exp-001-merged"
    assert ok_body["target"] == "gpu-1"
    assert ok_body["remote_job_id"] == "job-r9"
    assert ok_body["cleaned"] is True
    assert ok_body["removed_paths"] == ["w.bin"]
    assert ok_body["freed_bytes"] == 128
    assert ok_body["audit_ref"] == "agent/audit/demo.jsonl"

    ok_replay = client.post(
        "/api/projects/demo/model/exports/exp-001-merged/remote-cleanup",
        json={"confirm": True},
        headers={"Idempotency-Key": "cln-ok"},
    )
    assert ok_replay.status_code == 200
    assert ok_replay.json()["replayed"] is True
    assert ok_replay.json()["freed_bytes"] == 128
    assert cleanup_calls == 1


def test_api_remote_export_collect_route_and_remote_not_found_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)

    # 1) 未登记远端目标 RemoteNotFound -> HTTP 404（dry_run / dispatch / collect）
    dry_404 = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged", "target": "no-such-host", "dry_run": True},
    )
    assert dry_404.status_code == 404
    disp_404 = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged", "target": "no-such-host"},
        headers={"Idempotency-Key": "nf-disp"},
    )
    assert disp_404.status_code == 404

    # 2) POST .../collect 路由：未鉴权 401、缺幂等键 400、成功 200 + 幂等重放
    job_id = jobs.next_id()
    run_rel = f"experiments/{job_id}"
    jobs.create_job(
        root,
        job_id,
        "demo",
        "model.export.remote",
        "cmd",
        f"state/logs/{job_id}.log",
        run_dir=run_rel,
    )
    jobs.mark_running(root, job_id)
    run_dir = project / run_rel
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / remote_export.REMOTE_NOTE_FILENAME).write_text(
        json.dumps(
            {
                "alias": "gpu-1",
                "remote_job_id": job_id,
                "export_id": "exp-001-merged",
            }
        ),
        encoding="utf-8",
    )

    collect_url = f"/api/projects/demo/model/exports/{job_id}/collect"
    anon = TestClient(create_app(root, token="secret-tok"))
    assert anon.post(collect_url, json={}).status_code == 401
    assert client.post(collect_url, json={}).status_code == 400

    collect_404 = client.post(
        collect_url,
        json={"target": "no-such-host", "export_id": "exp-001-merged"},
        headers={"Idempotency-Key": "nf-collect"},
    )
    assert collect_404.status_code == 404

    rel_weight = "artifacts/exports/exp-001-merged/model.safetensors"
    payload = b"collected-via-api"
    digest = _sha256(payload)
    call_count = 0

    def _fake_agent_call(_t: dict[str, Any], method: str, path: str) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        if (method, path) == ("GET", f"/jobs/{job_id}"):
            return {"id": job_id, "status": "succeeded", "exit_code": 0}
        if (method, path) == ("GET", f"/jobs/{job_id}/manifest"):
            return {"files": [{"path": rel_weight, "sha256": digest, "size": len(payload)}]}
        return {}

    def _fake_fetch(
        _t: dict[str, Any], _jid: str, proj_dir: Path, _files: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        dst = proj_dir / rel_weight
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)
        return [{"path": rel_weight, "status": "ok", "sha256": digest}]

    monkeypatch.setattr(remote, "agent_call", _fake_agent_call)
    monkeypatch.setattr(remote, "fetch_artifacts", _fake_fetch)

    collected = client.post(
        collect_url, json={}, headers={"Idempotency-Key": "col-ok-1"}
    )
    assert collected.status_code == 200
    body = collected.json()
    assert body["ok"] is True
    assert body["replayed"] is False
    assert body["export_id"] == "exp-001-merged"
    assert body["remote_target"] == "gpu-1"
    assert jobs.get_job(root, job_id).status == "succeeded"

    replayed = client.post(
        collect_url, json={}, headers={"Idempotency-Key": "col-ok-1"}
    )
    assert replayed.status_code == 200
    assert replayed.json()["replayed"] is True
    assert call_count == 2


def test_remote_export_recollect_preserves_cleaned_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    exp_dir = project / "artifacts" / "exports" / "exp-001-merged"
    exp_dir.mkdir(parents=True)
    (exp_dir / model_export.MANIFEST_NAME).write_text(
        json.dumps({"format": "merged", "files": []}), encoding="utf-8"
    )
    state_path = exp_dir / remote_export.REMOTE_EXPORT_STATE_FILENAME
    state_path.write_text(
        json.dumps(
            {
                "export_id": "exp-001-merged",
                "remote_target": "gpu-1",
                "remote_job_id": "job-r1",
                "remote_cleaned": False,
            }
        ),
        encoding="utf-8",
    )
    rel_weight = "artifacts/exports/exp-001-merged/model.safetensors"

    def _fake_agent(
        _t: dict[str, Any], method: str, path: str, _p: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if (method, path) == ("POST", "/jobs/job-r1/cleanup"):
            return {"ok": True, "removed_paths": [rel_weight], "freed_bytes": 12}
        if (method, path) == ("GET", "/jobs/job-r1"):
            return {"id": "job-r1", "status": "succeeded", "exit_code": 0}
        if (method, path) == ("GET", "/jobs/job-r1/manifest"):
            return {"files": [{"path": rel_weight, "sha256": _sha256(b"x"), "size": 1}]}
        return {}

    monkeypatch.setattr(remote, "agent_call", _fake_agent)
    monkeypatch.setattr(
        remote,
        "fetch_artifacts",
        lambda *_a: [{"path": rel_weight, "status": "skipped", "sha256": _sha256(b"x")}],
    )
    remote_export.cleanup_remote_export(root, "demo", "exp-001-merged", confirm=True)
    original_cleaned_at = json.loads(state_path.read_text("utf-8"))["cleaned_at"]
    assert original_cleaned_at

    res = remote_export.collect_remote_export(root, "demo", "job-r1", "gpu-1", "exp-001-merged")
    assert res["remote_cleaned"] is True
    updated = json.loads(state_path.read_text("utf-8"))
    assert updated["remote_cleaned"] is True
    assert updated["cleaned_at"] == original_cleaned_at


def test_remote_export_collect_rejects_bool_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "model.export.remote", "cmd", f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)
    monkeypatch.setattr(
        remote,
        "agent_call",
        lambda *_a, **_kw: {"id": job_id, "status": "succeeded", "exit_code": True},
    )
    fetch_called = False

    def _forbid_fetch(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        nonlocal fetch_called
        fetch_called = True
        return []

    monkeypatch.setattr(remote, "fetch_artifacts", _forbid_fetch)
    with pytest.raises(FtwError) as err:
        remote_export.collect_remote_export(root, "demo", job_id, "gpu-1", "exp-001-merged")
    assert err.value.code == EXIT_REMOTE_VERIFY
    assert fetch_called is False
    assert jobs.get_job(root, job_id).status == "running"


def test_api_export_idempotency_conflict_remote_and_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root, _project, client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    calls = 0

    def _fake_dispatch(
        ws_root: Path,
        name: str,
        target_alias: str,
        _opts: remote_export.RemoteExportOptions,
    ) -> tuple[jobs.Job, dict[str, Any]]:
        nonlocal calls
        calls += 1
        jid = jobs.next_id()
        jobs.create_job(
            ws_root, jid, name, "model.export.remote", "cmd", f"state/logs/{jid}.log"
        )
        jobs.mark_running(ws_root, jid)
        return jobs.get_job(ws_root, jid), {
            "export_id": "exp-001-merged",
            "output_dir": "artifacts/exports/exp-001-merged",
            "template": "qwen",
            "template_warning": None,
            "cli": f"ftflow model export demo --format merged --target {target_alias}",
            "target": target_alias,
        }

    monkeypatch.setattr(remote_export, "dispatch_remote_export", _fake_dispatch)
    headers = {"Idempotency-Key": "shared-exp-key"}
    first = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged", "target": "gpu-1"},
        headers=headers,
    )
    assert first.status_code == 202
    local_conflict = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged"},
        headers=headers,
    )
    assert local_conflict.status_code == 409
    remote_conflict = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "gguf", "target": "gpu-1"},
        headers=headers,
    )
    assert remote_conflict.status_code == 409
    assert calls == 1


def test_remote_export_prefers_managed_venv_python_and_modelscope_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["model"]["source"] = "modelscope"
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    venv_py = "/root/.ftflow/venv/bin/python"
    monkeypatch.setattr(
        remote,
        "get_remote",
        lambda _r, _a: {
            "host": "198.51.100.10",
            "user": "root",
            "port": 22,
            "python": "/opt/system/bin/python3",
            "managed_venv_python": venv_py,
        },
    )
    plan = remote_export._build_remote_plan(
        root, "demo", "gpu-1", remote_export.RemoteExportOptions(fmt="merged")
    )
    cmd = remote_export._build_remote_command(plan, "experiments/exp-001", "")
    spec = remote_export._build_remote_job_spec(plan, "job-exp-venv", cmd)
    assert cmd[0] == venv_py
    assert spec["env"] == {
        "PYTHONUNBUFFERED": "1",
        "WANDB_DISABLED": "true",
        "TOKENIZERS_PARALLELISM": "false",
        "USE_MODELSCOPE_HUB": "1",
        "PATH_PREFIX": "/root/.ftflow/venv/bin",
    }
    monkeypatch.setattr(
        remote,
        "get_remote",
        lambda _r, _a: {
            "host": "198.51.100.10",
            "user": "root",
            "port": 22,
            "python": "/opt/system/bin/python3",
            "managed_venv_python": "   ",
        },
    )
    ws_plan = remote_export._build_remote_plan(
        root, "demo", "gpu-1", remote_export.RemoteExportOptions(fmt="merged")
    )
    ws_cmd = remote_export._build_remote_command(ws_plan, "experiments/exp-001", "")
    ws_spec = remote_export._build_remote_job_spec(ws_plan, "job-exp-ws", ws_cmd)
    assert ws_cmd[0] == "/opt/system/bin/python3"
    assert ws_spec["env"]["PATH_PREFIX"] == "/opt/system/bin"


def test_remote_export_python_engine_preview_script_and_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非默认 python 引擎应切到 peft FP16 合并预览与脚本分支，并保留 0 参 monkeypatch 兼容。"""
    import ast
    import importlib
    import subprocess
    import sys
    import types

    root, project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    ast.parse(remote_export._REMOTE_EXPORT_SCRIPT)

    cmds = remote_export._build_preview_commands(
        "python", "merged", "f16", "artifacts/exports/exp-001-merged", ""
    )
    expected_cmd = (
        "python3 -c '<peft_fp16_merge>' artifacts/exports/exp-001-merged/export_recipe.yaml"
    )
    assert cmds == [expected_cmd]

    # 模拟 unsloth_trl 项目验证 backend 路由。
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "unsloth_trl"
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    calls: list[str | None] = []
    real_get = ports.get_engine_adapter

    def _spy_get(backend: str | None = None) -> Any:
        calls.append(backend)
        return real_get(backend)

    monkeypatch.setattr(ports, "get_engine_adapter", _spy_get)
    plan = remote_export._build_remote_plan(
        root, "demo", "gpu-1", remote_export.RemoteExportOptions(fmt="merged")
    )
    assert calls == ["unsloth_trl"]
    assert plan.engine_binary == "python"
    assert "<peft_fp16_merge>" in plan.commands[0]

    # 在进程内执行 _REMOTE_EXPORT_SCRIPT 的 engine_bin=='python' 分支（桩化依赖）。
    work = tmp_path / "run_exec"
    adapter_dir = work / "adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    recipe_file = work / "export_recipe.yaml"
    recipe_file.write_text(
        yaml.safe_dump(
            {
                "model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
                "adapter_name_or_path": str(adapter_dir),
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    meta_file = work / "export_meta.json"
    meta_file.write_text(json.dumps({"base_model": "m"}), encoding="utf-8")
    out_dir = work / "out"
    saved: dict[str, Any] = {}

    class _FakeModel:
        def merge_and_unload(self) -> _FakeModel:
            return self

        def save_pretrained(self, dst: str, *, safe_serialization: bool) -> None:
            saved["model_dst"] = (dst, safe_serialization)
            Path(dst, "model.safetensors").write_bytes(b"ok")

    class _FakeTok:
        def save_pretrained(self, dst: str) -> None:
            saved["tok_dst"] = dst
            Path(dst, "tokenizer.json").write_text("{}", encoding="utf-8")

    fake_modules = {
        "modelscope": types.SimpleNamespace(snapshot_download=lambda mid: f"/ms/{mid}"),
        "torch": types.SimpleNamespace(float16="fp16"),
        "transformers": types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(
                from_pretrained=lambda mid, **_kw: (
                    saved.setdefault("loaded_model", mid) and _FakeModel()
                )
            ),
            AutoTokenizer=types.SimpleNamespace(
                from_pretrained=lambda src: saved.setdefault("loaded_tok", src) and _FakeTok()
            ),
        ),
        "peft": types.SimpleNamespace(
            PeftModel=types.SimpleNamespace(from_pretrained=lambda _b, _a: _FakeModel())
        ),
    }
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: fake_modules[name] if name in fake_modules else importlib.__import__(name),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not call subprocess.run")),
    )
    monkeypatch.setenv("USE_MODELSCOPE_HUB", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export",
            str(recipe_file),
            "python",
            "merged",
            "f16",
            str(out_dir),
            str(out_dir),
            "",
            "0",
            "",
            str(meta_file),
        ],
    )
    exec(compile(remote_export._REMOTE_EXPORT_SCRIPT, "<remote_export>", "exec"), {})
    assert saved["loaded_model"] == "/ms/Qwen/Qwen2.5-0.5B-Instruct"
    assert saved["loaded_tok"] == str(adapter_dir)
    assert saved["model_dst"] == (str(out_dir), True)
    manifest = json.loads((out_dir / "export_manifest.json").read_text(encoding="utf-8"))
    assert {row["path"] for row in manifest["files"]} == {"model.safetensors", "tokenizer.json"}


def test_remote_export_selects_engine_specific_venv_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _setup_workspace(tmp_path)
    _stub_verified_remote(monkeypatch)
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "unsloth_trl"
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    unsloth_py = "/root/.ftflow/venv-unsloth_trl/bin/python"
    monkeypatch.setattr(
        remote,
        "get_remote",
        lambda _r, _a: {
            "host": "198.51.100.10",
            "user": "root",
            "port": 22,
            "python": "/opt/system/bin/python3",
            "managed_venv_python": "/root/.ftflow/venv/bin/python",
            "managed_venv_pythons": {"unsloth_trl": unsloth_py},
        },
    )
    plan = remote_export._build_remote_plan(
        root, "demo", "gpu-1", remote_export.RemoteExportOptions(fmt="merged")
    )
    assert plan.training_backend == "unsloth_trl"
    cmd = remote_export._build_remote_command(plan, "experiments/exp-001", "")
    spec = remote_export._build_remote_job_spec(plan, "job-exp-unsloth", cmd)
    assert cmd[0] == unsloth_py
    assert spec["env"]["PATH_PREFIX"] == "/root/.ftflow/venv-unsloth_trl/bin"

