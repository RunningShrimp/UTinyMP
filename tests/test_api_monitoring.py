"""M1-D Task 2 API 监控详情、健康解读、远端硬件解析与鉴权脱敏日志下载测试。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ftflow.api import routes_projects
from ftflow.api.app import create_app
from ftflow.core import hardware, jobs, runner, settings
from ftflow.core.workspace import init_workspace, new_project


def _prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    fake_home = tmp_path / "home"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    return root, project


def _make_job(
    root: Path,
    job_id: str,
    *,
    kind: str = "train.llamafactory",
    run_dir: str = "experiments/exp-001",
    log_text: str = "",
) -> jobs.Job:
    rel_log = f"state/logs/{job_id}.log"
    abs_log = root / rel_log
    abs_log.parent.mkdir(parents=True, exist_ok=True)
    abs_log.write_text(log_text, encoding="utf-8")
    job = jobs.create_job(root, job_id, "demo", kind, "cmd", rel_log, run_dir=run_dir)
    jobs.mark_running(root, job_id)
    return job


def _make_client(root: Path, *, token: str | None = None) -> TestClient:
    app = create_app(root, token=token)
    app.state.pipeline_worker_enabled = False
    return TestClient(app)


def _save_cuda_cache(target: str, vram_mib: int) -> None:
    hardware.save_cache(
        hardware.HardwareProfile(
            target=target,
            accelerator="cuda",
            gpu_name=f"GPU-{target}",
            vram_total_mib=vram_mib,
            collected_at="2026-12-26T00:00:00+00:00",
        )
    )


def test_job_detail_health_total_epochs_remote_vram_nan_safe_and_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """详情接口返回 health、total_epochs、按目标解析的 vram_total_mib、NaN 安全与脱敏报告。"""
    root, project = _prepare(tmp_path, monkeypatch)
    _save_cuda_cache("local", 8192)
    _save_cuda_cache("gpu1", 24576)

    # 1) 健康下降（ok）+ pending_approval + error_report 脱敏
    secret = "sk-test-secret-monitoring-123456"
    settings.update_settings(
        root, settings.SettingsPatch(chat_llm=settings.LlmSlotPatch(api_key=secret))
    )
    job_ok = _make_job(
        root,
        "job-ok",
        run_dir="experiments/exp-ok",
        log_text=(
            "{'loss': '1.8', 'epoch': '0.2'}\n"
            "{'loss': '1.1', 'epoch': '0.5'}\n"
            "{'eval_loss': '1.0', 'epoch': '0.5'}\n"
        ),
    )
    run_ok = project / str(job_ok.run_dir)
    run_ok.mkdir(parents=True, exist_ok=True)
    (run_ok / "error.json").write_text(
        json.dumps({"exit_code": 1, "log_tail": f"path={root}/x key={secret}"}),
        encoding="utf-8",
    )
    (run_ok / "recovery.json").write_text(
        json.dumps(
            {
                "attempts": [
                    {
                        "action": "requires_approval",
                        "reason": f"need approval at {root} {secret}",
                        "options": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 2) NaN/Inf 不导致 HTTP 500，health 为 error
    job_nan = _make_job(
        root,
        "job-nan",
        run_dir="experiments/exp-nan",
        log_text=(
            "{'loss': '1.0', 'epoch': '0.2'}\n"
            "{'loss': 'nan', 'grad_norm': 'inf', 'epoch': 'inf'}\n"
        ),
    )

    # 3) 显存预警 warn（本地 8192 MiB，峰值 7800 MiB）
    job_warn = _make_job(
        root,
        "job-warn",
        run_dir="experiments/exp-warn",
        log_text="{'loss': '1.2', 'epoch': '0.4'}\n",
    )
    run_warn = project / str(job_warn.run_dir)
    run_warn.mkdir(parents=True, exist_ok=True)
    (run_warn / "vram.json").write_text(json.dumps({"peak_mib": 7800}), encoding="utf-8")

    # 4) 无指标点 unknown
    job_empty = _make_job(root, "job-empty", run_dir="experiments/exp-empty", log_text="")

    # 5) 远端任务：已解析 gpu1 使用 24576；无法解析绝不回退 local 8192
    job_remote_ok = _make_job(
        root,
        "job-rem-ok",
        kind=runner.KIND_TRAIN_REMOTE,
        run_dir="experiments/exp-rem-ok",
        log_text="{'loss': '1.2', 'epoch': '0.3'}\n",
    )
    run_rem_ok = project / str(job_remote_ok.run_dir)
    run_rem_ok.mkdir(parents=True, exist_ok=True)
    (run_rem_ok / "remote.json").write_text(json.dumps({"alias": "gpu1"}), encoding="utf-8")

    job_remote_missing = _make_job(
        root,
        "job-rem-miss",
        kind=runner.KIND_TRAIN_REMOTE,
        run_dir="experiments/exp-rem-miss",
        log_text="{'loss': '1.2', 'epoch': '0.3'}\n",
    )
    (project / str(job_remote_missing.run_dir)).mkdir(parents=True, exist_ok=True)

    client = _make_client(root)

    res_ok = client.get(f"/api/projects/demo/jobs/{job_ok.id}")
    assert res_ok.status_code == 200
    body_ok = res_ok.json()
    assert body_ok["metrics"]["total_epochs"] >= 1
    assert body_ok["metrics"]["vram_total_mib"] == pytest.approx(8192.0)
    assert body_ok["health"]["status"] == "ok"
    assert body_ok["health"]["summary"] == "损失稳步下降，训练正常"
    assert body_ok["series"]["eval_loss"] == [
        {"x": 2, "y": pytest.approx(1.0), "epoch": pytest.approx(0.5)}
    ]
    assert secret not in json.dumps(body_ok["error_report"])
    assert str(root) not in json.dumps(body_ok["error_report"])
    assert secret not in json.dumps(body_ok["pending_approval"])
    assert str(root) not in json.dumps(body_ok["pending_approval"])

    res_nan = client.get(f"/api/projects/demo/jobs/{job_nan.id}")
    assert res_nan.status_code == 200
    body_nan = res_nan.json()
    assert body_nan["metrics"]["loss"] is None
    assert body_nan["metrics"]["epoch"] is None
    assert body_nan["health"]["status"] == "error"
    assert body_nan["health"]["alerts"]

    res_warn = client.get(f"/api/projects/demo/jobs/{job_warn.id}")
    assert res_warn.status_code == 200
    assert res_warn.json()["health"]["status"] == "warn"

    res_empty = client.get(f"/api/projects/demo/jobs/{job_empty.id}")
    assert res_empty.status_code == 200
    assert res_empty.json()["health"]["status"] == "unknown"
    assert res_empty.json()["health"]["summary"] == "暂无指标采样"

    res_rem_ok = client.get(f"/api/projects/demo/jobs/{job_remote_ok.id}")
    assert res_rem_ok.status_code == 200
    assert res_rem_ok.json()["metrics"]["vram_total_mib"] == pytest.approx(24576.0)

    res_rem_miss = client.get(f"/api/projects/demo/jobs/{job_remote_missing.id}")
    assert res_rem_miss.status_code == 200
    assert res_rem_miss.json()["metrics"].get("vram_total_mib") is None


def test_log_download_guarded_symlink_order_abs_reject_scrub_and_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """logs/download 鉴权、先拒绝对路径与软链再 resolve、流式脱敏、断连关 fd 与安全文件名。"""
    root, _ = _prepare(tmp_path, monkeypatch)
    secret = "sk-download-secret-987654"
    settings.update_settings(
        root, settings.SettingsPatch(chat_llm=settings.LlmSlotPatch(api_key=secret))
    )

    giant_line = "A" * (routes_projects.MAX_LOG_LINE_CHARS + 128)
    job = _make_job(
        root,
        "job-dl-1",
        log_text=f"start at {root}/dir token={secret}\n{giant_line}\ndone\n",
    )
    outside = tmp_path / "outside.log"
    outside.write_text("TOP SECRET OUTSIDE", encoding="utf-8")

    token = "bearer-tok-xyz"
    client = _make_client(root, token=token)
    headers = {"Authorization": f"Bearer {token}"}

    # 1) 未鉴权 401
    unauth = client.get(f"/api/projects/demo/jobs/{job.id}/logs/download")
    assert unauth.status_code == 401

    # 2) 正常脱敏下载 + 超长单行分块不崩 + 安全响应头
    resp = client.get(f"/api/projects/demo/jobs/{job.id}/logs/download", headers=headers)
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"
    assert resp.headers["content-disposition"] == 'attachment; filename="job-dl-1.log"'
    assert secret not in resp.text
    assert str(root) not in resp.text
    assert "done" in resp.text

    # 3) 绝对路径直接 404
    jobs.create_job(root, "job-abs", "demo", "train", "cmd", str(outside))
    abs_resp = client.get("/api/projects/demo/jobs/job-abs/logs/download", headers=headers)
    assert abs_resp.status_code == 404

    # 4) 软链逃逸在 .resolve() 前被拒（返回 404，绝不泄露 outside 内容；工作区内软链同样被拒）
    link_rel = "state/logs/job-sym.log"
    os.symlink(outside, root / link_rel)
    jobs.create_job(root, "job-sym", "demo", "train", "cmd", link_rel)
    sym_resp = client.get("/api/projects/demo/jobs/job-sym/logs/download", headers=headers)
    assert sym_resp.status_code == 404
    assert "TOP SECRET" not in sym_resp.text

    in_ws_link = "state/logs/job-insym.log"
    os.symlink(root / job.log_path, root / in_ws_link)
    jobs.create_job(root, "job-insym", "demo", "train", "cmd", in_ws_link)
    insym_resp = client.get("/api/projects/demo/jobs/job-insym/logs/download", headers=headers)
    assert insym_resp.status_code == 404

    # 5) 日志缺失 404
    jobs.create_job(root, "job-missing", "demo", "train", "cmd", "state/logs/no-such.log")
    assert (
        client.get("/api/projects/demo/jobs/job-missing/logs/download", headers=headers).status_code
        == 404
    )

    # 6) 目录穿越与 state/logs 之外文件（如 state/secrets.json）均 404
    jobs.create_job(root, "job-trav", "demo", "train", "cmd", "state/logs/../../outside.log")
    assert (
        client.get("/api/projects/demo/jobs/job-trav/logs/download", headers=headers).status_code
        == 404
    )
    secrets_file = root / "state" / "secrets.json"
    secrets_file.write_text('{"api_key": "super-secret"}', encoding="utf-8")
    jobs.create_job(root, "job-sec", "demo", "train", "cmd", "state/secrets.json")
    sec_resp = client.get("/api/projects/demo/jobs/job-sec/logs/download", headers=headers)
    assert sec_resp.status_code == 404
    assert "super-secret" not in sec_resp.text

    # 7) 跨工程任务下载 404
    new_project(root, "proj-b", "另一工程", None)
    b_log = "state/logs/job-b-dl.log"
    (root / b_log).write_text("PROJ B LOG", encoding="utf-8")
    jobs.create_job(root, "job-b-dl", "proj-b", "train", "cmd", b_log)
    cross_resp = client.get("/api/projects/demo/jobs/job-b-dl/logs/download", headers=headers)
    assert cross_resp.status_code == 404
    assert "PROJ B LOG" not in cross_resp.text

    # 8) 文件名清洗兜底
    assert routes_projects._safe_download_filename("///") == "job.log"
    assert routes_projects._safe_download_filename('job\r\n"bad') == "job_bad.log"

    # 9) 生成器提前关闭时立即释放 fd（不泄露句柄）
    gen = routes_projects._iter_scrubbed_log(root, root / job.log_path)
    first_chunk = next(gen)
    assert b"start at" in first_chunk
    gen.close()


def test_job_detail_blocks_cross_project_run_dir_leaf_symlinks_and_sanitizes_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_dir 跨工程逃逸与叶子软链不泄露内容；非有限浮点不引发 500；终态文案准确。"""
    root, project_a = _prepare(tmp_path, monkeypatch)
    project_b = new_project(root, "proj-b", "目标工程", None)
    _save_cuda_cache("local", 8192)

    # proj-b 放置敏感报告与触发 warn 的显存峰值
    run_b = project_b / "experiments" / "exp-001"
    run_b.mkdir(parents=True, exist_ok=True)
    (run_b / "error.json").write_text(
        json.dumps({"exit_code": 9, "msg": "B_ERR"}), encoding="utf-8"
    )
    (run_b / "recovery.json").write_text(
        json.dumps({"attempts": [{"action": "requires_approval", "reason": "B_APPROVAL"}]}),
        encoding="utf-8",
    )
    (run_b / "vram.json").write_text(json.dumps({"peak_mib": 7800}), encoding="utf-8")

    # 1) proj-a 任务 run_dir 尝试 ../proj-b/...
    job_escape = _make_job(
        root,
        "job-escape",
        run_dir="../proj-b/experiments/exp-001",
        log_text="{'loss': '1.0', 'epoch': '0.5'}\n",
    )

    # 2) proj-a 合法 run_dir 下的叶子软链指向工作区外
    outside_err = tmp_path / "outside-error.json"
    outside_err.write_text(json.dumps({"msg": "OUTSIDE_ERR"}), encoding="utf-8")
    outside_rec = tmp_path / "outside-recovery.json"
    outside_rec.write_text(
        json.dumps({"attempts": [{"action": "requires_approval", "reason": "OUTSIDE_REC"}]}),
        encoding="utf-8",
    )
    outside_vram = tmp_path / "outside-vram.json"
    outside_vram.write_text(json.dumps({"peak_mib": 7900}), encoding="utf-8")
    job_sym = _make_job(
        root,
        "job-leaf-sym",
        run_dir="experiments/exp-sym",
        log_text="{'loss': '1.0', 'epoch': '0.5'}\n",
    )
    run_sym = project_a / str(job_sym.run_dir)
    run_sym.mkdir(parents=True, exist_ok=True)
    os.symlink(outside_err, run_sym / "error.json")
    os.symlink(outside_rec, run_sym / "recovery.json")
    os.symlink(outside_vram, run_sym / "vram.json")

    # 3) error.json / recovery.json 含裸 NaN/Infinity 且任务已终态（succeeded/failed/cancelled）
    job_done = _make_job(
        root,
        "job-done-nan",
        run_dir="experiments/exp-done",
        log_text="{'loss': '1.8', 'epoch': '0.2'}\n{'loss': '1.1', 'epoch': '0.8'}\n",
    )
    run_done = project_a / str(job_done.run_dir)
    run_done.mkdir(parents=True, exist_ok=True)
    (run_done / "error.json").write_text('{"score": NaN, "ratio": Infinity}', encoding="utf-8")
    (run_done / "recovery.json").write_text(
        '{"attempts": [{"action": "requires_approval", "val": -Infinity}]}', encoding="utf-8"
    )
    jobs.mark_finished(root, job_done.id, 0)

    client = _make_client(root)

    res_escape = client.get(f"/api/projects/demo/jobs/{job_escape.id}")
    assert res_escape.status_code == 200
    body_escape = res_escape.json()
    assert body_escape["error_report"] is None
    assert body_escape["pending_approval"] is None
    assert body_escape["health"]["status"] == "ok"
    assert body_escape["health"]["alerts"] == []

    res_sym = client.get(f"/api/projects/demo/jobs/{job_sym.id}")
    assert res_sym.status_code == 200
    body_sym = res_sym.json()
    assert body_sym["error_report"] is None
    assert body_sym["pending_approval"] is None
    assert body_sym["health"]["status"] == "ok"
    assert body_sym["health"]["alerts"] == []

    res_done = client.get(f"/api/projects/demo/jobs/{job_done.id}")
    assert res_done.status_code == 200
    body_done = res_done.json()
    assert body_done["error_report"] == {"score": None, "ratio": None}
    assert body_done["pending_approval"] == {"action": "requires_approval", "val": None}
    assert body_done["health"]["status"] == "ok"
    assert body_done["health"]["summary"] == "任务已结束，未发现指标异常"

    for ended in ("failed", "cancelled"):
        assert routes_projects._health_status_summary([{"loss": 1.0}], [], ended) == (
            "ok",
            "任务已结束，未发现指标异常",
        )


def test_sse_logs_path_confinement_scrubbing_and_disconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SSE /logs 拒绝越界/软链/绝对路径；流输出与报错脱敏；断连时立即退出。"""
    import asyncio

    root, _ = _prepare(tmp_path, monkeypatch)
    secret = "sk-sse-secret-value-112233"
    settings.update_settings(
        root, settings.SettingsPatch(chat_llm=settings.LlmSlotPatch(api_key=secret))
    )
    job = _make_job(
        root,
        "job-sse-scrub",
        log_text=f"root={root} token={secret}\n",
    )
    jobs.mark_finished(root, job.id, 0)

    outside = tmp_path / "outside-sse.log"
    outside.write_text("OUTSIDE SECRET", encoding="utf-8")
    jobs.create_job(root, "job-sse-abs", "demo", "train", "cmd", str(outside))
    os.symlink(outside, root / "state" / "logs" / "job-sse-sym.log")
    jobs.create_job(
        root, "job-sse-sym", "demo", "train", "cmd", "state/logs/job-sse-sym.log"
    )
    (root / "state" / "secrets.json").parent.mkdir(parents=True, exist_ok=True)
    jobs.create_job(root, "job-sse-sec", "demo", "train", "cmd", "state/secrets.json")

    client = _make_client(root)
    with client.stream("GET", f"/api/projects/demo/jobs/{job.id}/logs") as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert secret not in body
    assert str(root) not in body
    assert str(root.resolve()) not in body
    assert '"type": "done"' in body

    for bad_id in ("job-sse-abs", "job-sse-sym", "job-sse-sec"):
        assert client.get(f"/api/projects/demo/jobs/{bad_id}/logs").status_code == 404

    # OSError 错误帧也必须脱敏
    live = _make_job(root, "job-sse-err", log_text="ok\n")

    def boom(_path: Path, _pos: int) -> tuple[str, int]:
        raise OSError(f"boom at {root} key={secret}")

    monkeypatch.setattr(routes_projects.logs, "read_new", boom)

    async def collect_err() -> list[str]:
        agen = routes_projects.stream_log(root, live.id, root / live.log_path)
        try:
            return [item async for item in agen]
        finally:
            await agen.aclose()

    err_frames = asyncio.run(collect_err())
    assert len(err_frames) == 1
    assert secret not in err_frames[0]
    assert str(root) not in err_frames[0]

    # 客户端已断开时不再读取日志，立即结束流
    class _DisconnectedReq:
        async def is_disconnected(self) -> bool:
            return True

    async def collect_disconnected() -> list[str]:
        agen = routes_projects.stream_log(
            root, live.id, root / live.log_path, request=_DisconnectedReq()  # type: ignore[arg-type]
        )
        try:
            return [item async for item in agen]
        finally:
            await agen.aclose()

    assert asyncio.run(collect_disconnected()) == []


def test_job_metrics_fast_handles_truncated_log_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超过 64 KiB 截断日志时，不把尾窗点数当总 steps，也不算倒退 epoch_index/ETA。"""
    from ftflow.api import common

    root, _ = _prepare(tmp_path, monkeypatch)
    pad = "x" * 1024
    # 构造 >64 KiB 日志：前部含多轮 epoch，尾部只留最后几条
    lines = [f"{pad} {{'loss': '2.0', 'epoch': '0.9'}}\n" for _ in range(70)]
    lines.append("{'loss': '0.8', 'epoch': '0.2'}\n")
    job = _make_job(root, "job-trunc", log_text="".join(lines))

    metrics = common.job_metrics_fast(root, "demo", job, total_epochs=3)
    assert metrics["metrics_truncated"] is True
    assert "steps" not in metrics
    assert "epoch_index" not in metrics
    assert metrics["eta_s"] is None
    assert metrics["loss"] == pytest.approx(0.8)
    assert metrics["epoch"] == pytest.approx(0.2)
    assert "elapsed_s" in metrics

