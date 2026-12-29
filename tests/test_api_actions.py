"""Web 写操作：一键启动、停止与 Idempotency-Key 语义。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api import routes_projects
from ftflow.api.app import create_app
from ftflow.core import jobs
from ftflow.core.logs import TAIL_BYTES
from ftflow.core.workspace import init_workspace, new_project


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服", None)
    return tmp_path


def _fake_start(root: Path, name: str, kind: str, command: str, **kwargs: object) -> jobs.Job:
    """不起真进程：只落一条 running 的 Job，避免测试拉起 build_data.py。"""
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, name, kind, command, f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)
    return jobs.get_job(root, job_id)


def test_run_requires_idempotency_key(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    resp = client.post("/api/projects/demo/runs", json={"kind": "data.build"})
    assert resp.status_code == 400
    assert resp.json()["type"] == "urn:ftflow:error:bad-request"


def test_run_replays_same_key(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "k-1"}
    body = {"kind": "data.build"}

    first = client.post("/api/projects/demo/runs", json=body, headers=headers)
    assert first.status_code == 202
    job_id = first.json()["job"]["id"]
    assert first.json()["replayed"] is False

    second = client.post("/api/projects/demo/runs", json=body, headers=headers)
    assert second.status_code == 200
    assert second.json()["replayed"] is True
    assert second.json()["job"]["id"] == job_id
    assert len(jobs.list_jobs(workspace)) == 1


def test_run_rejects_unknown_kind(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    resp = client.post(
        "/api/projects/demo/runs", json={"kind": "serve"}, headers={"Idempotency-Key": "k-2"}
    )
    assert resp.status_code == 422
    assert resp.json()["type"] == "urn:ftflow:error:validation"


def test_run_unknown_project_404(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    resp = client.post(
        "/api/projects/nope/runs", json={"kind": "data.build"}, headers={"Idempotency-Key": "k-3"}
    )
    assert resp.status_code == 404


def test_stop_unknown_job_404(workspace: Path) -> None:
    """未知任务先 404，再轮到幂等键检查。"""
    client = TestClient(create_app(workspace))
    resp = client.post("/api/projects/demo/jobs/job-nope/stop")
    assert resp.status_code == 404


def test_stop_requires_idempotency_key(workspace: Path) -> None:
    """停止与其他写口同一契约：缺键 400，不给「重试即再杀一次」的语义。"""
    jobs.create_job(
        workspace, "job-k", "demo", "data.build", "python build_data.py", "state/logs/k.log"
    )
    jobs.mark_running(workspace, "job-k")
    client = TestClient(create_app(workspace))
    resp = client.post("/api/projects/demo/jobs/job-k/stop")
    assert resp.status_code == 400
    assert resp.json()["type"] == "urn:ftflow:error:bad-request"


def test_stop_without_process_conflicts(workspace: Path) -> None:
    """无进程记录时 service.stop_job 抛 EXIT_CONFIG(2)，按 ADR-0021 统一映射 422 + code=2。"""
    jobs.create_job(
        workspace, "job-x", "demo", "data.build", "python build_data.py", "state/logs/x.log"
    )
    jobs.mark_running(workspace, "job-x")
    client = TestClient(create_app(workspace))
    resp = client.post(
        "/api/projects/demo/jobs/job-x/stop",
        params={"grace": 0},
        headers={"Idempotency-Key": "stop-x"},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["type"] == "urn:ftflow:error:validation"
    assert body["code"] == 2


def _fake_describe_train(project_dir: Path) -> tuple[str, str, list[str]]:
    """打桩训练命令：裸工作区里没有引擎，真实 describe_train 会报错。"""
    return "train", "fake-train", ["fake-train"]


def test_detail_exposes_cli_previews(workspace: Path) -> None:
    """US-UI-006：命令预览由后端给，前端不自己拼 CLI 字符串。"""
    client = TestClient(create_app(workspace))
    resp = client.get("/api/projects/demo")
    assert resp.status_code == 200
    actions = {item["id"]: item["cli"] for item in resp.json()["actions"]}
    assert actions == {"data.build": "ftflow run demo", "train": "ftflow train demo"}


def test_run_response_includes_cli(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    monkeypatch.setattr(app_module.runner, "describe_train", _fake_describe_train)
    client = TestClient(create_app(workspace))
    resp = client.post(
        "/api/projects/demo/runs", json={"kind": "train"}, headers={"Idempotency-Key": "k-cli"}
    )
    assert resp.status_code == 202
    assert resp.json()["cli"] == "ftflow train demo"


def test_same_key_different_kind_is_not_replayed(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """幂等作用域带 kind：同一个键换一种动作不能回放成另一种任务。"""
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    monkeypatch.setattr(app_module.runner, "describe_train", _fake_describe_train)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "k-same"}
    first = client.post("/api/projects/demo/runs", json={"kind": "data.build"}, headers=headers)
    second = client.post("/api/projects/demo/runs", json={"kind": "train"}, headers=headers)
    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["job"]["id"] != second.json()["job"]["id"]
    assert len(jobs.list_jobs(workspace)) == 2


def test_stop_response_includes_cli(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_stop(root: Path, job_id: str, grace_s: int = 10) -> dict[str, object]:
        return {"job_id": job_id, "status": "cancelled"}

    jobs.create_job(
        workspace, "job-s", "demo", "data.build", "python build_data.py", "state/logs/s.log"
    )
    monkeypatch.setattr(app_module.service, "stop_job", fake_stop)
    client = TestClient(create_app(workspace))
    resp = client.post(
        "/api/projects/demo/jobs/job-s/stop", headers={"Idempotency-Key": "stop-cli"}
    )
    assert resp.status_code == 200
    assert resp.json()["cli"] == "ftflow stop job-s"


def test_stop_replays_first_result(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """同键重放返回首次结果：service 只执行一次，双击不会杀两次进程组。"""
    calls: list[str] = []

    def fake_stop(root: Path, job_id: str, grace_s: int = 10) -> dict[str, object]:
        calls.append(job_id)
        # 与真实 service.stop_job 一样把任务落成 cancelled：重放读库才对得上。
        jobs.cancel(root, job_id, "人工停止（测试）")
        return {
            "job_id": job_id, "pgid": 4321, "signalled": True,
            "forced": False, "status": "cancelled",
        }

    jobs.create_job(
        workspace, "job-r", "demo", "data.build", "python build_data.py", "state/logs/r.log"
    )
    jobs.mark_running(workspace, "job-r")
    monkeypatch.setattr(app_module.service, "stop_job", fake_stop)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "stop-replay"}

    first = client.post("/api/projects/demo/jobs/job-r/stop", headers=headers)
    assert first.status_code == 200
    assert first.json()["replayed"] is False
    assert first.json()["job_id"] == "job-r"
    assert first.json()["status"] == "cancelled"

    second = client.post("/api/projects/demo/jobs/job-r/stop", headers=headers)
    assert second.status_code == 200
    assert second.json()["replayed"] is True
    assert second.json()["job_id"] == "job-r"
    assert second.json()["status"] == "cancelled"
    assert calls == ["job-r"]


def test_logs_stream_sends_tail_then_done(workspace: Path) -> None:
    """US-UI-004：SSE 先补历史尾巴，任务终态后收流。"""
    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(workspace, job_id, "demo", "data.build", "python build_data.py", log_relative)
    jobs.mark_running(workspace, job_id)
    log_path = workspace / log_relative
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("hello log\n", encoding="utf-8")
    jobs.mark_finished(workspace, job_id, 0)

    client = TestClient(create_app(workspace))
    with client.stream("GET", f"/api/projects/demo/jobs/{job_id}/logs") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())
    assert "hello log" in body
    assert '"type": "done"' in body


def test_logs_unknown_job_404(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    resp = client.get("/api/projects/demo/jobs/job-nope/logs")
    assert resp.status_code == 404


def _frame(raw: str) -> dict[str, object]:
    """SSE 帧文本 → JSON 载荷。"""
    assert raw.startswith("data: ")
    return json.loads(raw[len("data: "):].strip())


def test_logs_stream_resets_after_truncation(workspace: Path) -> None:
    """日志被截断（清理/轮转）后：位置重置、从头跟随，不再在错位字节上读。

    直接驱动流生成器：文件先写超过 TAIL_BYTES 才有非零起始位置，
    truncate + 重写后依次应看到 note 帧（截断提示）与新内容的 log 帧。
    """
    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(workspace, job_id, "demo", "data.build", "python build_data.py", log_relative)
    jobs.mark_running(workspace, job_id)
    log_path = workspace / log_relative
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("x" * (TAIL_BYTES + 64) + "\n", encoding="utf-8")

    async def collect() -> list[dict[str, object]]:
        frames: list[dict[str, object]] = []
        agen = routes_projects.stream_log(workspace, job_id, log_path)
        try:
            frames.append(_frame(await agen.__anext__()))  # 历史尾巴
            log_path.write_text("new content\n", encoding="utf-8")  # truncate + 重写
            frames.append(_frame(await agen.__anext__()))  # 截断提示
            frames.append(_frame(await agen.__anext__()))  # 从头读到的新内容
        finally:
            await agen.aclose()
        return frames

    frames = asyncio.run(collect())
    assert frames[0]["type"] == "log"
    assert frames[1] == {"type": "note", "message": "日志被截断，从头跟随"}
    assert frames[2] == {"type": "log", "text": "new content\n"}


def test_logs_stream_emits_error_frame_on_read_failure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """读日志抛 OSError 时发 error 帧后收流，不让连接无声死掉。"""

    def boom(path: Path, position: int) -> tuple[str, int]:
        raise OSError("disk gone")

    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(workspace, job_id, "demo", "data.build", "python build_data.py", log_relative)
    jobs.mark_running(workspace, job_id)
    log_path = workspace / log_relative
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("hello\n", encoding="utf-8")
    monkeypatch.setattr(app_module.logs, "read_new", boom)

    async def collect() -> tuple[dict[str, object], bool]:
        agen = routes_projects.stream_log(workspace, job_id, log_path)
        try:
            frame = _frame(await agen.__anext__())
            with pytest.raises(StopAsyncIteration):
                await agen.__anext__()
            return frame, True
        finally:
            await agen.aclose()

    frame, ended = asyncio.run(collect())
    assert ended
    assert frame["type"] == "error"
    assert "disk gone" in str(frame["message"])


# --- Fix-3：幂等键绑定请求指纹（同键异体 409，不静默回放） ---------------------


def test_run_same_key_different_body_is_409_without_second_job(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同键改 container：409 + 没有第二个 job；同键同体仍回放首次 job。

    回退 Fix-3 后第二次请求会静默回放第一次的 job（200），断言 409 会红。
    """
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "k-fingerprint"}
    body = {"kind": "data.build", "container": False}

    first = client.post("/api/projects/demo/runs", json=body, headers=headers)
    assert first.status_code == 202
    assert first.json()["replayed"] is False
    job_id = first.json()["job"]["id"]

    # 同键同体：200 + 同一个 job id。
    replay = client.post("/api/projects/demo/runs", json=body, headers=headers)
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["job"]["id"] == job_id

    # 同键异体：409，且不起第二个任务、也没执行第二次 start_detached。
    different = dict(body, container=True)
    conflict = client.post("/api/projects/demo/runs", json=different, headers=headers)
    assert conflict.status_code == 409
    assert len(jobs.list_jobs(workspace)) == 1
    assert jobs.get_job(workspace, job_id).status == "running"

    # 冲突请求不污染原键：再次同键同体仍能回放。
    after = client.post("/api/projects/demo/runs", json=body, headers=headers)
    assert after.status_code == 200
    assert after.json()["job"]["id"] == job_id


def test_stop_same_key_different_grace_is_409(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """stop 的指纹含 grace：同键换宽限时间不回放，也不会真停第二次。"""
    calls: list[int] = []

    def fake_stop(root: Path, job_id: str, grace_s: int = 10) -> dict[str, object]:
        calls.append(grace_s)
        jobs.cancel(root, job_id, "人工停止（测试）")
        return {"job_id": job_id, "status": "cancelled"}

    jobs.create_job(
        workspace, "job-g", "demo", "data.build", "python build_data.py", "state/logs/g.log"
    )
    jobs.mark_running(workspace, "job-g")
    monkeypatch.setattr(app_module.service, "stop_job", fake_stop)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "stop-fingerprint"}
    url = "/api/projects/demo/jobs/job-g/stop"

    first = client.post(url, params={"grace": 5}, headers=headers)
    assert first.status_code == 200
    assert first.json()["replayed"] is False

    second = client.post(url, params={"grace": 9}, headers=headers)
    assert second.status_code == 409
    assert calls == [5]

    # 同键同体仍回放。
    replay = client.post(url, params={"grace": 5}, headers=headers)
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert calls == [5]


def test_distill_run_same_key_different_body_is_409(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """distill/run 同样绑定载荷指纹：改 limit 的同键请求不能回放旧任务。"""
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "distill-fingerprint"}
    body = {"limit": 3, "concurrency": 1}
    url = "/api/projects/demo/distill/run"

    first = client.post(url, json=body, headers=headers)
    assert first.status_code == 202
    job_id = first.json()["job"]["id"]

    conflict = client.post(url, json=dict(body, limit=4), headers=headers)
    assert conflict.status_code == 409
    assert len(jobs.list_jobs(workspace)) == 1

    replay = client.post(url, json=body, headers=headers)
    assert replay.status_code == 200
    assert replay.json()["job"]["id"] == job_id


def test_stop_remote_job_routes_to_dispatch_stop(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端任务经 POST /jobs/{id}/stop 分流到 dispatch.stop_remote，不误调本地 stop_job。"""
    from ftflow.deploy import dispatch

    run_dir = workspace / "projects" / "demo" / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "remote.json").write_text(
        json.dumps({"alias": "gpu-lab"}), encoding="utf-8"
    )
    jobs.create_job(
        workspace,
        "job-rem-1",
        "demo",
        "train.remote",
        "remote train",
        "state/logs/job-rem-1.log",
        run_dir="experiments/exp-001",
    )
    jobs.mark_running(workspace, "job-rem-1")
    seen: list[tuple[str, str]] = []

    def fake_stop_remote(root: Path, alias: str, job_id: str) -> dict[str, object]:
        seen.append((alias, job_id))
        jobs.cancel(root, job_id, "远端停止（测试）")
        return {"job_id": job_id, "remote": {"status": "cancelled"}, "files": []}

    def fail_local(*args: object, **kwargs: object) -> dict[str, object]:
        raise AssertionError("远端任务不应调本地 service.stop_job")

    monkeypatch.setattr(dispatch, "stop_remote", fake_stop_remote)
    monkeypatch.setattr(app_module.service, "stop_job", fail_local)

    client = TestClient(create_app(workspace))
    resp = client.post(
        "/api/projects/demo/jobs/job-rem-1/stop",
        headers={"Idempotency-Key": "stop-remote-1"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True and body["status"] == "cancelled"
    assert seen == [("gpu-lab", "job-rem-1")]


def test_api_logs_allows_valid_sweep_log_and_rejects_cross_project_or_symlink(
    workspace: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    new_project(workspace, "other", "其他", None)
    client = TestClient(create_app(workspace))

    ok_rel = "projects/demo/experiments/sweeps/0123abcd/exp-001/train.log"
    ok_path = workspace / ok_rel
    ok_path.parent.mkdir(parents=True, exist_ok=True)
    ok_path.write_text("sweep line\n", encoding="utf-8")
    jobs.create_job(workspace, "job-api-sw-ok", "demo", "sweep", "cmd", ok_rel)
    jobs.mark_running(workspace, "job-api-sw-ok")
    jobs.mark_finished(workspace, "job-api-sw-ok", 0)

    with client.stream("GET", "/api/projects/demo/jobs/job-api-sw-ok/logs") as resp:
        assert resp.status_code == 200
        assert "sweep line" in "".join(resp.iter_text())
    dl = client.get("/api/projects/demo/jobs/job-api-sw-ok/logs/download")
    assert dl.status_code == 200
    assert "sweep line" in dl.text

    other_rel = "projects/other/experiments/sweeps/0123abcd/exp-001/train.log"
    other_path = workspace / other_rel
    other_path.parent.mkdir(parents=True, exist_ok=True)
    other_path.write_text("other secret\n", encoding="utf-8")
    jobs.create_job(workspace, "job-api-sw-cross", "demo", "sweep", "cmd", other_rel)
    assert client.get("/api/projects/demo/jobs/job-api-sw-cross/logs").status_code == 404
    assert client.get("/api/projects/demo/jobs/job-api-sw-cross/logs/download").status_code == 404

    outside = tmp_path_factory.mktemp("outside-api-sw") / "leak.log"
    outside.write_text("outside secret\n", encoding="utf-8")
    sym_rel = "projects/demo/experiments/sweeps/0123abcd/exp-002/train.log"
    sym_path = workspace / sym_rel
    sym_path.parent.mkdir(parents=True, exist_ok=True)
    sym_path.symlink_to(outside)
    jobs.create_job(workspace, "job-api-sw-sym", "demo", "sweep", "cmd", sym_rel)
    assert client.get("/api/projects/demo/jobs/job-api-sw-sym/logs").status_code == 404
    assert client.get("/api/projects/demo/jobs/job-api-sw-sym/logs/download").status_code == 404

