"""执行域 API（11d 接线层）：Job 事件流 / heal 决策 / 部署编排（05-ops §2-§4）。

验收面（00-overview §4.3 执行域、05 §2/§4）：
- 事件流：帧三行 event:/id:/data:（id=signals seq）、Last-Event-ID 补发缺口、
  终态事件（job.finished/failed/lost）发出即收流、未知任务 404；
- heal/decision：批准 → 按落盘计划重建 apply_plan（Spec 落 batch_size=4）
  并留痕 heal_approved；驳回 → 只留痕不改 Spec；无待审批 → 422（EXIT_CONFIG
  经 _data_problem，语义差异：HTTP 不给 409，见报告）；
- 部署编排：预检不过 → 422 + checks[]；同键重放 → 202 replayed=true 同 job
  （REQ-OPS-005 的 HTTP 面）。

apply 的重派不在本批：改动只对下次启动生效（R7），重派由对话流或用户发起。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api.app import create_app
from ftflow.core import jobs
from ftflow.supervisor import monitor

JOB_ID = "job-ops-1"


def _make_running_job(root: Path, project: str = "demo") -> jobs.Job:
    log_path = f"state/logs/{JOB_ID}.log"
    abs_log = root / log_path
    abs_log.parent.mkdir(parents=True, exist_ok=True)
    abs_log.write_text("", encoding="utf-8")
    job = jobs.create_job(
        root, JOB_ID, project, "train", "cmd", log_path,
        run_dir="experiments/exp-001",
    )
    jobs.mark_running(root, JOB_ID)
    return job


def _craft_recovery(
    project_dir: Path, *, reason: str = "白名单用尽", plan: list[dict[str, Any]] | None = None
) -> None:
    """造一条待审批记录（含计划本身——worker._note_approval 的落盘口径）。"""
    run_dir = project_dir / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "apiVersion": "ftflow.dev/v1",
        "kind": "RecoveryRecord",
        "job_id": JOB_ID,
        "attempts": [
            {
                "exit_code": 6,
                "action": "requires_approval",
                "reason": reason,
                "evidence": ["CUDA out of memory"],
                "plan": plan
                or [{"field": "batch_size", "before": 8, "after": 4, "reason": reason}],
            }
        ],
    }
    (run_dir / "recovery.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _run_frames(root: Path, job_id: str, last_id: int) -> tuple[list[tuple[str, int, dict]], bool]:
    """驱动事件流生成器到自然结束（终态帧或任务消失），返回解析后的帧。"""
    generator = app_module._stream_job_signals(root, "demo", job_id, last_id)

    async def _collect() -> str:
        return "".join([chunk async for chunk in generator])

    raw = asyncio.run(_collect())
    frames: list[tuple[str, int, dict[str, Any]]] = []
    for block in raw.split("\n\n"):
        if not block.strip() or block.lstrip().startswith(":"):
            continue
        event = frame_id = None
        data: dict[str, Any] | None = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("id: "):
                frame_id = int(line[len("id: "):])
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        assert event is not None and frame_id is not None and data is not None
        frames.append((event, frame_id, data))
    return frames, raw.strip() != ""


# --- 事件流（GET /jobs/{job_id}/events） ----------------------------------------


def test_job_events_frames_and_terminal_close(demo: Path) -> None:
    root = demo.parent.parent
    _make_running_job(root)
    monitor.append_signal(root, JOB_ID, monitor.EVENT_ALERT,
                          {"signal": "loss_swing", "severity": "warn"},
                          dedup_key="loss_swing")
    monitor.append_signal(
        root, JOB_ID, monitor.EVENT_JOB_FINISHED,
        {"status": "succeeded", "summary_ref": "experiments/exp-001/summary.json"},
    )
    frames, produced = _run_frames(root, JOB_ID, 0)
    assert produced
    assert [f[0] for f in frames] == [monitor.EVENT_ALERT, monitor.EVENT_JOB_FINISHED]
    assert [f[1] for f in frames] == [1, 2]
    assert frames[1][2]["status"] == "succeeded"


def test_job_events_reconnect_backfills_only_gap(demo: Path) -> None:
    root = demo.parent.parent
    _make_running_job(root)
    monitor.append_signal(root, JOB_ID, monitor.EVENT_ALERT,
                          {"signal": "loss_swing"}, dedup_key="loss_swing")
    monitor.append_signal(root, JOB_ID, monitor.EVENT_JOB_FINISHED, {"status": "succeeded"})
    # 游标停在 seq=1：重连只补终态那一帧（缺口恰好，无重复）
    frames, _ = _run_frames(root, JOB_ID, 1)
    assert [(f[0], f[1]) for f in frames] == [(monitor.EVENT_JOB_FINISHED, 2)]


def test_job_events_unknown_job_404(demo: Path) -> None:
    root = demo.parent.parent
    client = TestClient(create_app(root))
    response = client.get("/api/projects/demo/jobs/job-nope/events")
    assert response.status_code == 404


# --- heal/decision（POST /jobs/{job_id}/heal/decision；REQ-OPS-002） --------------


def test_heal_decision_approved_applies_plan_and_records(demo: Path) -> None:
    root = demo.parent.parent
    _make_running_job(root)
    _craft_recovery(demo)
    client = TestClient(create_app(root))
    first = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-1"}, json={"approved": True},
    )
    assert first.status_code == 200
    body = first.json()
    assert body["action"] == "heal_approved"
    assert any(fix["field"] == "batch_size" for fix in body["applied"])
    # Spec 落盘：batch_size 8 → 4（R7：对下次启动生效）
    spec = yaml.safe_load((demo / "project.yaml").read_text(encoding="utf-8"))
    assert spec["training"]["hyperparameters"]["batch_size"] == 4
    # 留痕：recovery.json 最近动作 = heal_approved
    record = json.loads(
        (demo / "experiments" / "exp-001" / "recovery.json").read_text(encoding="utf-8")
    )
    assert record["attempts"][-1]["action"] == "heal_approved"
    # 再决策：已无待审批 → 422（EXIT_CONFIG 经 _data_problem）
    second = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-2"}, json={"approved": True},
    )
    assert second.status_code == 422


def test_heal_decision_rejected_only_records(demo: Path) -> None:
    root = demo.parent.parent
    _make_running_job(root)
    _craft_recovery(demo)
    client = TestClient(create_app(root))
    spec_path = demo / "project.yaml"
    before = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    response = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-1"}, json={"approved": False},
    )
    assert response.status_code == 200
    assert response.json()["action"] == "heal_rejected"
    after = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert after == before  # 驳回不动 Spec
    record = json.loads(
        (demo / "experiments" / "exp-001" / "recovery.json").read_text(encoding="utf-8")
    )
    assert record["attempts"][-1]["action"] == "heal_rejected"


def test_heal_decision_without_pending_is_422(demo: Path) -> None:
    root = demo.parent.parent
    client = TestClient(create_app(root))
    _make_running_job(root)
    response = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-1"}, json={"approved": True},
    )
    assert response.status_code == 422


# --- 部署编排（POST /deploy；05 §2） ---------------------------------------------


def test_deploy_preflight_fail_422_with_checks(demo: Path) -> None:
    """validated 分片缺失 → 422 + checks[]（DATASET 项 ok=false，字段级可修复）。"""
    root = demo.parent.parent
    client = TestClient(create_app(root))
    response = client.post(
        "/api/projects/demo/deploy",
        headers={"Idempotency-Key": "deploy-1"}, json={"target": "local"},
    )
    assert response.status_code == 422
    body = response.json()
    assert isinstance(body.get("checks"), list) and body["checks"]
    assert any(check["ok"] is False for check in body["checks"])


def test_deploy_same_key_replays_same_job(demo: Path) -> None:
    """REQ-OPS-005 的 HTTP 面：同键重放 202 + replayed=true + 同 job_id。"""
    root = demo.parent.parent
    jobs.create_job(root, "job-dep-1", "demo", "train", "cmd", "state/logs/job-dep-1.log")
    scope = "deploy:demo:local"
    fingerprint = jobs.request_fingerprint({"name": "demo", "target": "local"})
    assert jobs.idempotency_claim(root, scope, "deploy-replay-1", fingerprint=fingerprint)
    jobs.idempotency_bind(root, scope, "deploy-replay-1", "job-dep-1")
    client = TestClient(create_app(root))
    response = client.post(
        "/api/projects/demo/deploy",
        headers={"Idempotency-Key": "deploy-replay-1"}, json={"target": "local"},
    )
    assert response.status_code == 202
    body = response.json()
    assert body["replayed"] is True and body["job_id"] == "job-dep-1"


def test_model_probe_script_uses_https_connection() -> None:
    """探针对 https 模型源必须用 HTTPSConnection：明文 HTTPConnection 对 TLS
    端口发明文会被负载均衡回 400，探测永远误报不可达（GUI 远端派发实测抓出：
    远端容器能拉模型，预检却总报 MODEL_REACHABLE 400）。"""
    from ftflow.deploy import orchestrate

    script = orchestrate._model_probe_script("python3", "https://modelscope.cn")
    assert "HTTPSConnection(" in script
    assert "HTTPConnection(" not in script
    # 重定向跟随语义保留（302 → 跟随至多 2 次）
    assert "location" in script


def test_job_events_terminal_job_closes_immediately_and_header_last_event_id(
    demo: Path,
) -> None:
    """PERF-01 / EXT-01：终态任务无终态信号时立即收流；Last-Event-ID 头优先于 query。"""
    root = demo.parent.parent
    _make_running_job(root)
    monitor.append_signal(
        root, JOB_ID, monitor.EVENT_ALERT, {"signal": "loss_swing"}, dedup_key="loss_swing"
    )
    monitor.append_signal(
        root, JOB_ID, monitor.EVENT_ALERT, {"signal": "vram_high"}, dedup_key="vram_high"
    )
    jobs.mark_finished(root, JOB_ID, 0)
    # 游标已到末尾且任务已终态（无终态事件帧）→ 立即收流不挂死
    frames, produced = _run_frames(root, JOB_ID, 2)
    assert frames == [] and not produced
    # HTTP Last-Event-ID 头优先于 query last_event_id=0：只补 seq=2 一帧后立即收流
    client = TestClient(create_app(root))
    with client.stream(
        "GET",
        f"/api/projects/demo/jobs/{JOB_ID}/events?last_event_id=0",
        headers={"Last-Event-ID": "1"},
    ) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    assert "id: 2\n" in text
    assert "id: 1\n" not in text


def test_heal_decision_idempotency_conflict_409_and_404_release(demo: Path) -> None:
    """EXT-02 / SEC-10：heal/decision 校验工程边界、同键异体 409、404 释放键、成功绑定重放。"""
    root = demo.parent.parent
    _make_running_job(root)
    _craft_recovery(demo)
    client = TestClient(create_app(root))

    # 未知工程 → 404
    missing_proj = client.post(
        f"/api/projects/nope/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-missing-proj"},
        json={"approved": True},
    )
    assert missing_proj.status_code == 404

    # 未知 job → 404 且释放幂等键（不污染后续同键）
    missing_job = client.post(
        "/api/projects/demo/jobs/job-nope/heal/decision",
        headers={"Idempotency-Key": "heal-missing-job"},
        json={"approved": True},
    )
    assert missing_job.status_code == 404
    found_after_404, _ = jobs.idempotency_lookup(root, "heal:job-nope", "heal-missing-job")
    assert found_after_404 is False

    # 在途未绑定键 → 409 处理中，不能假装 replayed=True
    inflight_fp = jobs.request_fingerprint({"job_id": JOB_ID, "approved": True})
    assert jobs.idempotency_claim(root, f"heal:{JOB_ID}", "heal-inflight", fingerprint=inflight_fp)
    inflight = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-inflight"},
        json={"approved": True},
    )
    assert inflight.status_code == 409

    # 正常决策绑定后：同键同体返回 replayed=True，同键异体（approved 翻转）返回 409
    first = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-ok"},
        json={"approved": False},
    )
    assert first.status_code == 200
    replay = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-ok"},
        json={"approved": False},
    )
    assert replay.status_code == 200 and replay.json()["replayed"] is True
    conflict = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-ok"},
        json={"approved": True},
    )
    assert conflict.status_code == 409


def test_deploy_preflight_fail_does_not_rerun_preflight_deploy(
    demo: Path, monkeypatch: Any
) -> None:
    """PERF-10：deploy 捕获 PreflightFailedError 直接取 exc.checks，不再重跑第二遍预检。"""
    from ftflow.deploy import orchestrate

    root = demo.parent.parent
    real_preflight = orchestrate.preflight_deploy
    calls = 0

    def counting_preflight(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_preflight(*args, **kwargs)

    monkeypatch.setattr(orchestrate, "preflight_deploy", counting_preflight)
    client = TestClient(create_app(root))
    assert (
        client.post(
            "/api/projects/nope/deploy",
            headers={"Idempotency-Key": "deploy-nope"},
            json={"target": "local"},
        ).status_code
        == 404
    )
    response = client.post(
        "/api/projects/demo/deploy",
        headers={"Idempotency-Key": "deploy-once"},
        json={"target": "local"},
    )
    assert response.status_code == 422
    assert calls == 1
    assert response.json()["checks"]


def _seed_heal_approval_options(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    options = [
        {
            "id": "precision_fp16",
            "label": "精度改为 fp16",
            "description": "bf16 -> fp16",
            "fixes": [
                {"field": "precision", "before": "bf16", "after": "fp16", "reason": "降显存"}
            ],
            "requires_new_run": True,
        },
        {
            "id": "reduce_cutoff",
            "label": "cutoff 降至 128",
            "description": "256 -> 128",
            "fixes": [{"field": "cutoff_len", "before": 256, "after": 128, "reason": "极限压缩"}],
            "requires_new_run": True,
        },
    ]
    record = {
        "apiVersion": "ftflow.dev/v1",
        "kind": "RecoveryRecord",
        "job_id": JOB_ID,
        "attempts": [
            {
                "exit_code": 6,
                "action": "requires_approval",
                "reason": "白名单用尽",
                "evidence": ["CUDA out of memory"],
                "plan": options[0]["fixes"],
                "options": options,
            }
        ],
    }
    (run_dir / "recovery.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def test_heal_decision_option_id_fingerprint_compat(demo: Path) -> None:
    """REQ-FIX-006：无 option_id 时指纹兼容旧口径；传 option_id 选中对应方案，未知退 422。"""
    root = demo.parent.parent
    _make_running_job(root)
    run_dir = demo / "experiments" / "exp-001"
    _seed_heal_approval_options(run_dir)
    client = TestClient(create_app(root))

    legacy_fp = jobs.request_fingerprint({"job_id": JOB_ID, "approved": True})
    assert jobs.idempotency_claim(root, f"heal:{JOB_ID}", "heal-legacy-fp", fingerprint=legacy_fp)
    inflight = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-legacy-fp"},
        json={"approved": True},
    )
    assert inflight.status_code == 409

    unknown = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-opt-bad"},
        json={"approved": True, "option_id": "nope"},
    )
    assert unknown.status_code == 422
    found_bad, _ = jobs.idempotency_lookup(root, f"heal:{JOB_ID}", "heal-opt-bad")
    assert found_bad is False

    chosen = client.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-opt-ok"},
        json={"approved": True, "option_id": "reduce_cutoff"},
    )
    assert chosen.status_code == 200
    body = chosen.json()
    assert body["action"] == "heal_approved" and body["requires_new_run"] is True
    assert body["applied"][0]["field"] == "cutoff_len" and body["applied"][0]["after"] == 128
    spec = yaml.safe_load((demo / "project.yaml").read_text(encoding="utf-8"))
    assert spec["training"]["backend_options"]["cutoff_len"] == 128
    for rel in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        assert yaml.safe_load((demo / rel).read_text(encoding="utf-8"))["cutoff_len"] == 128
    saved = json.loads((run_dir / "recovery.json").read_text(encoding="utf-8"))
    assert saved["attempts"][-1]["action"] == "heal_approved"
    assert saved["attempts"][-1]["option_id"] == "reduce_cutoff"
    assert saved["attempts"][-1]["requires_new_run"] is True


# --- M1-D Task 3 (REQ-RUN-103): GET /recovery、边界防护、NaN 清洗与 rerun -------


def _make_ops_client(root: Path, *, executors: Any = None) -> TestClient:
    app = create_app(root, executors=executors)
    app.state.pipeline_worker_enabled = False
    return TestClient(app)


def test_get_job_recovery_state_remote_accelerator_and_unknown_404(
    demo: Path, monkeypatch: Any
) -> None:
    """GET /recovery 返回状态、真实目标 accelerator（绝不回退 local）及 404。"""
    import os

    from ftflow.core import hardware, runner, settings

    root = demo.parent.parent
    fake_home = root.parent / "fake-home-ops"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    hardware.save_cache(
        hardware.HardwareProfile(target="local", accelerator="mps", memory_gb=24)
    )
    hardware.save_cache(
        hardware.HardwareProfile(target="gpu1", accelerator="cuda", vram_total_mib=24576)
    )
    secret = "sk-recovery-secret-123456"
    settings.update_settings(
        root, settings.SettingsPatch(chat_llm=settings.LlmSlotPatch(api_key=secret))
    )

    _make_running_job(root)
    _craft_recovery(demo, reason=f"need approval at {root}/x key={secret}")

    remote_id = "job-rem-gpu1"
    (root / "state" / "logs" / f"{remote_id}.log").write_text("", encoding="utf-8")
    jobs.create_job(
        root, remote_id, "demo", runner.KIND_TRAIN_REMOTE, "cmd",
        f"state/logs/{remote_id}.log", run_dir="experiments/exp-rem-1",
    )
    rem_dir = demo / "experiments" / "exp-rem-1"
    rem_dir.mkdir(parents=True, exist_ok=True)
    (rem_dir / "remote.json").write_text(json.dumps({"alias": "gpu1"}), encoding="utf-8")

    remote_miss_id = "job-rem-miss"
    (root / "state" / "logs" / f"{remote_miss_id}.log").write_text("", encoding="utf-8")
    jobs.create_job(
        root, remote_miss_id, "demo", runner.KIND_TRAIN_REMOTE, "cmd",
        f"state/logs/{remote_miss_id}.log", run_dir="experiments/exp-rem-miss",
    )
    (demo / "experiments" / "exp-rem-miss").mkdir(parents=True, exist_ok=True)

    assert os.environ.get("HOME") == str(fake_home)
    client = _make_ops_client(root)

    res_local = client.get(f"/api/projects/demo/jobs/{JOB_ID}/recovery")
    assert res_local.status_code == 200
    body_local = res_local.json()
    assert body_local["job_id"] == JOB_ID
    assert body_local["accelerator"] == "mps"
    assert body_local["max_oom_heals"] == 2
    assert body_local["oom_heal_count"] == 0
    assert body_local["pending"] is not None
    assert secret not in json.dumps(body_local, ensure_ascii=False)
    assert str(root) not in json.dumps(body_local, ensure_ascii=False)

    res_rem = client.get(f"/api/projects/demo/jobs/{remote_id}/recovery")
    assert res_rem.status_code == 200
    assert res_rem.json()["accelerator"] == "cuda"

    res_miss = client.get(f"/api/projects/demo/jobs/{remote_miss_id}/recovery")
    assert res_miss.status_code == 200
    assert res_miss.json()["accelerator"] is None

    assert client.get("/api/projects/nope/jobs/job-1/recovery").status_code == 404
    assert client.get("/api/projects/demo/jobs/job-nope/recovery").status_code == 404


def test_get_recovery_and_heal_decision_block_traversal_symlinks_and_sanitize_nan(
    demo: Path,
) -> None:
    """run_dir 跨工程逃逸/绝对路径与 recovery.json 叶子软链均被拦截；NaN/Inf 转 null。"""
    import os

    from ftflow.core.workspace import new_project

    root = demo.parent.parent
    proj_b = new_project(root, "proj-b", "他工程", None)
    run_b = proj_b / "experiments" / "exp-001"
    run_b.mkdir(parents=True, exist_ok=True)
    (run_b / "recovery.json").write_text(
        json.dumps(
            {
                "attempts": [
                    {
                        "action": "requires_approval",
                        "reason": "SECRET_B_APPROVAL",
                        "plan": [
                            {"field": "batch_size", "before": 8, "after": 4, "reason": "b"}
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    outside_rec = root.parent / "outside-ops-recovery.json"
    outside_rec.write_text(
        json.dumps(
            {
                "attempts": [
                    {
                        "action": "requires_approval",
                        "reason": "OUTSIDE_SECRET",
                        "plan": [
                            {"field": "batch_size", "before": 8, "after": 4, "reason": "out"}
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 1) 跨工程 ../proj-b/...
    esc_id = "job-esc-dir"
    jobs.create_job(
        root, esc_id, "demo", "train", "cmd", f"state/logs/{esc_id}.log",
        run_dir="../proj-b/experiments/exp-001",
    )
    # 2) 绝对路径
    abs_id = "job-abs-dir"
    jobs.create_job(
        root, abs_id, "demo", "train", "cmd", f"state/logs/{abs_id}.log",
        run_dir=str(run_b),
    )
    # 3) 叶子软链指向工作区外
    sym_id = "job-sym-rec"
    jobs.create_job(
        root, sym_id, "demo", "train", "cmd", f"state/logs/{sym_id}.log",
        run_dir="experiments/exp-sym-rec",
    )
    sym_dir = demo / "experiments" / "exp-sym-rec"
    sym_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(outside_rec, sym_dir / "recovery.json")

    # 4) recovery.json 含裸 NaN/Infinity/-Infinity
    nan_id = "job-nan-rec"
    jobs.create_job(
        root, nan_id, "demo", "train", "cmd", f"state/logs/{nan_id}.log",
        run_dir="experiments/exp-nan-rec",
    )
    nan_dir = demo / "experiments" / "exp-nan-rec"
    nan_dir.mkdir(parents=True, exist_ok=True)
    (nan_dir / "recovery.json").write_text(
        '{"attempts": [{"action": "requires_approval", "a": NaN, "b": Infinity, "c": -Infinity}]}',
        encoding="utf-8",
    )

    client = _make_ops_client(root)

    for bad_id in (esc_id, abs_id, sym_id):
        res_get = client.get(f"/api/projects/demo/jobs/{bad_id}/recovery")
        assert res_get.status_code == 200
        text = res_get.text
        assert "SECRET_B_APPROVAL" not in text
        assert "OUTSIDE_SECRET" not in text
        assert res_get.json()["pending"] is None
        assert res_get.json()["attempts"] == []

        res_post = client.post(
            f"/api/projects/demo/jobs/{bad_id}/heal/decision",
            headers={"Idempotency-Key": f"bad-{bad_id}"},
            json={"approved": True},
        )
        assert res_post.status_code == 422
        found, _ = jobs.idempotency_lookup(root, f"heal:{bad_id}", f"bad-{bad_id}")
        assert found is False

    res_nan = client.get(f"/api/projects/demo/jobs/{nan_id}/recovery")
    assert res_nan.status_code == 200
    pending_nan = res_nan.json()["pending"]
    assert pending_nan == {"action": "requires_approval", "a": None, "b": None, "c": None}


def test_heal_decision_rerun_guards_local_remote_and_r6_error_keeps_applied(
    demo: Path, monkeypatch: Any
) -> None:
    """heal/decision 覆盖 422 拒组合、None 执行体、本机/远端重跑、R6 保持 applied 与 MPS 拦截。"""
    from ftflow.agent import planner
    from ftflow.core import hardware, runner
    from ftflow.core.errors import EXIT_CONCURRENT, FtwError

    root = demo.parent.parent
    fake_home = root.parent / "fake-home-rerun"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    hardware.save_cache(hardware.HardwareProfile(target="local", accelerator="mps", memory_gb=24))
    hardware.save_cache(
        hardware.HardwareProfile(target="gpu1", accelerator="cuda", vram_total_mib=24576)
    )

    _make_running_job(root)
    _craft_recovery(demo)
    spec_path = demo / "project.yaml"
    spec_before = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    # 1) approved=False, rerun=True -> 422 且不认领幂等键
    client_none = _make_ops_client(root, executors=planner.Executors(root=root))
    bad = client_none.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-bad-combo"},
        json={"approved": False, "rerun": True},
    )
    assert bad.status_code == 422
    found_bad, _ = jobs.idempotency_lookup(root, f"heal:{JOB_ID}", "heal-bad-combo")
    assert found_bad is False
    assert yaml.safe_load(spec_path.read_text(encoding="utf-8")) == spec_before

    # 2) start_detached=None -> HTTP 200 + applied + rerun_job=None + rerun_error（不 500）
    res_none = client_none.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-none-exec"},
        json={"approved": True, "rerun": True},
    )
    assert res_none.status_code == 200
    body_none = res_none.json()
    assert body_none["action"] == "heal_approved"
    assert body_none["applied"]
    assert body_none["rerun_job"] is None
    assert body_none["rerun_error"]["code"]

    # 3) 本机成功 rerun（mock start_detached）
    monkeypatch.setattr(
        runner, "describe_train", lambda proj_dir: ("train.llamafactory", "cmd", ["echo"])
    )
    spawned = jobs.create_job(
        root, "job-rerun-local", "demo", "train.llamafactory", "cmd", "state/logs/r1.log"
    )
    _craft_recovery(demo, plan=[{"field": "batch_size", "before": 4, "after": 2, "reason": "r"}])

    def _start(*args: Any, **kwargs: Any) -> jobs.Job:
        return spawned

    client_local = _make_ops_client(
        root, executors=planner.Executors(root=root, start_detached=_start)
    )
    res_ok = client_local.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-rerun-ok"},
        json={"approved": True, "rerun": True},
    )
    assert res_ok.status_code == 200
    body_ok = res_ok.json()
    assert body_ok["rerun_job"]["id"] == "job-rerun-local"
    assert body_ok["rerun_error"] is None

    # 4) R6 EXIT_CONCURRENT (17)：保留 applied 配置与幂等绑定，返 HTTP 200 + rerun_error
    _craft_recovery(demo, plan=[{"field": "batch_size", "before": 2, "after": 1, "reason": "r6"}])

    def _busy(*args: Any, **kwargs: Any) -> jobs.Job:
        raise FtwError("同工程已有 run 在跑", code=EXIT_CONCURRENT, hint="先 stop")

    client_r6 = _make_ops_client(
        root, executors=planner.Executors(root=root, start_detached=_busy)
    )
    res_r6 = client_r6.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-rerun-r6"},
        json={"approved": True, "rerun": True},
    )
    assert res_r6.status_code == 200
    body_r6 = res_r6.json()
    assert body_r6["action"] == "heal_approved"
    assert body_r6["rerun_job"] is None
    assert body_r6["rerun_error"]["code"] == EXIT_CONCURRENT
    assert yaml.safe_load(spec_path.read_text(encoding="utf-8"))["training"]["hyperparameters"][
        "batch_size"
    ] == 1
    replay_r6 = client_r6.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-rerun-r6"},
        json={"approved": True, "rerun": True},
    )
    assert replay_r6.status_code == 200 and replay_r6.json()["replayed"] is True

    # 5) 远端任务：从 MPS 本机监控 CUDA 远端允许批准 method_qlora 并走 dispatch_train(detach=True)
    rem_job_id = "job-rem-heal"
    jobs.create_job(
        root, rem_job_id, "demo", runner.KIND_TRAIN_REMOTE, "cmd",
        f"state/logs/{rem_job_id}.log", run_dir="experiments/exp-rem-heal",
    )
    rem_dir = demo / "experiments" / "exp-rem-heal"
    rem_dir.mkdir(parents=True, exist_ok=True)
    (rem_dir / "remote.json").write_text(json.dumps({"alias": "gpu1"}), encoding="utf-8")
    raw_spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    raw_spec["training"]["steps"][0]["method"] = "lora"
    spec_path.write_text(
        yaml.safe_dump(raw_spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (rem_dir / "recovery.json").write_text(
        json.dumps(
            {
                "attempts": [
                    {
                        "action": "requires_approval",
                        "reason": "白名单用尽",
                        "evidence": ["oom"],
                        "options": [
                            {
                                "id": "method_qlora",
                                "label": "QLoRA",
                                "description": "4-bit",
                                "fixes": [
                                    {
                                        "field": "method",
                                        "before": "lora",
                                        "after": "qlora",
                                        "reason": "r",
                                    }
                                ],
                                "requires_new_run": True,
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rem_spawned = jobs.create_job(
        root, "job-rerun-rem", "demo", runner.KIND_TRAIN_REMOTE, "cmd", "state/logs/rr.log"
    )
    seen_detach: list[bool] = []

    def _dispatch(*args: Any, **kwargs: Any) -> jobs.Job:
        seen_detach.append(bool(kwargs.get("detach")))
        return rem_spawned

    # 先验证 dispatch_train=None 不 500
    client_rem_none = _make_ops_client(root, executors=planner.Executors(root=root))
    res_rem_none = client_rem_none.post(
        f"/api/projects/demo/jobs/{rem_job_id}/heal/decision",
        headers={"Idempotency-Key": "heal-rem-none"},
        json={"approved": True, "option_id": "method_qlora", "rerun": True},
    )
    assert res_rem_none.status_code == 200
    assert res_rem_none.json()["rerun_job"] is None
    assert res_rem_none.json()["rerun_error"]["code"]

    # 再重置待审与 method=lora 验证 dispatch_train(detach=True)
    raw_spec["training"]["steps"][0]["method"] = "lora"
    spec_path.write_text(
        yaml.safe_dump(raw_spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    from ftflow.supervisor import recovery

    recovery.record_attempt(
        rem_dir,
        rem_job_id,
        {
            "action": "requires_approval",
            "reason": "白名单用尽",
            "evidence": ["oom"],
            "options": [
                {
                    "id": "method_qlora",
                    "label": "QLoRA",
                    "description": "4-bit",
                    "fixes": [
                        {"field": "method", "before": "lora", "after": "qlora", "reason": "r"}
                    ],
                    "requires_new_run": True,
                }
            ],
        },
    )
    client_rem = _make_ops_client(
        root, executors=planner.Executors(root=root, dispatch_train=_dispatch)
    )
    res_rem_ok = client_rem.post(
        f"/api/projects/demo/jobs/{rem_job_id}/heal/decision",
        headers={"Idempotency-Key": "heal-rem-ok"},
        json={"approved": True, "option_id": "method_qlora", "rerun": True},
    )
    assert res_rem_ok.status_code == 200
    assert res_rem_ok.json()["rerun_job"]["id"] == "job-rerun-rem"
    assert res_rem_ok.json()["rerun_error"] is None
    assert seen_detach == [True]

    # 6) 本机 MPS 拒绝 method_qlora（422）
    local_dir = demo / "experiments" / "exp-001"
    raw_spec["training"]["steps"][0]["method"] = "lora"
    spec_path.write_text(
        yaml.safe_dump(raw_spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    recovery.record_attempt(
        local_dir,
        JOB_ID,
        {
            "action": "requires_approval",
            "reason": "白名单用尽",
            "evidence": ["oom"],
            "options": [
                {
                    "id": "method_qlora",
                    "label": "QLoRA",
                    "description": "4-bit",
                    "fixes": [
                        {"field": "method", "before": "lora", "after": "qlora", "reason": "r"}
                    ],
                    "requires_new_run": True,
                }
            ],
        },
    )
    res_mps_ban = client_local.post(
        f"/api/projects/demo/jobs/{JOB_ID}/heal/decision",
        headers={"Idempotency-Key": "heal-mps-ban"},
        json={"approved": True, "option_id": "method_qlora"},
    )
    assert res_mps_ban.status_code == 422


def test_remote_job_blocks_remote_json_traversal_and_symlink_escape(
    demo: Path, monkeypatch: Any
) -> None:
    """远端任务 run_dir 越界与 remote.json 叶子软链在 GET /recovery 与 heal/decision 均被拦截。"""
    import os

    from ftflow.agent import planner
    from ftflow.core import hardware, runner
    from ftflow.core.workspace import new_project

    root = demo.parent.parent
    fake_home = root.parent / "fake-home-rem-sec"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    hardware.save_cache(
        hardware.HardwareProfile(target="gpu-secret", accelerator="cuda", vram_total_mib=24576)
    )
    hardware.save_cache(
        hardware.HardwareProfile(target="gpu-out", accelerator="cuda", vram_total_mib=24576)
    )

    proj_b = new_project(root, "proj-b", "他工程", None)
    run_b = proj_b / "experiments" / "exp-001"
    run_b.mkdir(parents=True, exist_ok=True)
    (run_b / "remote.json").write_text(json.dumps({"alias": "gpu-secret"}), encoding="utf-8")

    outside_remote = root.parent / "outside-remote.json"
    outside_remote.write_text(json.dumps({"alias": "gpu-out"}), encoding="utf-8")

    esc_id = "job-rem-esc"
    (root / "state" / "logs").mkdir(parents=True, exist_ok=True)
    (root / "state" / "logs" / f"{esc_id}.log").write_text("", encoding="utf-8")
    jobs.create_job(
        root, esc_id, "demo", runner.KIND_TRAIN_REMOTE, "cmd",
        f"state/logs/{esc_id}.log", run_dir="../proj-b/experiments/exp-001",
    )

    sym_id = "job-rem-sym"
    (root / "state" / "logs" / f"{sym_id}.log").write_text("", encoding="utf-8")
    jobs.create_job(
        root, sym_id, "demo", runner.KIND_TRAIN_REMOTE, "cmd",
        f"state/logs/{sym_id}.log", run_dir="experiments/exp-rem-sym",
    )
    sym_dir = demo / "experiments" / "exp-rem-sym"
    sym_dir.mkdir(parents=True, exist_ok=True)
    (sym_dir / "recovery.json").write_text(
        json.dumps(
            {
                "attempts": [
                    {
                        "action": "requires_approval",
                        "reason": "白名单用尽",
                        "evidence": ["oom"],
                        "plan": [
                            {"field": "batch_size", "before": 8, "after": 4, "reason": "r"}
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    os.symlink(outside_remote, sym_dir / "remote.json")

    dispatched: list[str] = []

    def _dispatch(*args: Any, **kwargs: Any) -> jobs.Job:
        dispatched.append(str(args[3]))
        raise AssertionError("unsafe remote.json must never dispatch")

    client = _make_ops_client(
        root, executors=planner.Executors(root=root, dispatch_train=_dispatch)
    )

    # 1) 越界 run_dir：GET /recovery 不得泄露 proj-b 的 accelerator
    res_esc = client.get(f"/api/projects/demo/jobs/{esc_id}/recovery")
    assert res_esc.status_code == 200
    assert res_esc.json()["accelerator"] is None

    # 2) 软链 remote.json：GET /recovery 返回 accelerator=None
    res_sym_get = client.get(f"/api/projects/demo/jobs/{sym_id}/recovery")
    assert res_sym_get.status_code == 200
    assert res_sym_get.json()["accelerator"] is None

    # 3) 软链 remote.json：POST /heal/decision (rerun=True) 退 422、释放幂等键、不触发派发
    res_sym_post = client.post(
        f"/api/projects/demo/jobs/{sym_id}/heal/decision",
        headers={"Idempotency-Key": "heal-rem-sym"},
        json={"approved": True, "rerun": True},
    )
    assert res_sym_post.status_code == 422
    found, _ = jobs.idempotency_lookup(root, f"heal:{sym_id}", "heal-rem-sym")
    assert found is False
    assert dispatched == []


def test_stream_job_signals_stops_when_disconnected(demo: Path) -> None:
    root = demo.parent.parent
    _make_running_job(root)

    class _DisconnectedReq:
        async def is_disconnected(self) -> bool:
            return True

    async def collect() -> list[str]:
        agen = app_module._stream_job_signals(
            root, "demo", JOB_ID, 0, request=_DisconnectedReq()  # type: ignore[arg-type]
        )
        try:
            return [chunk async for chunk in agen]
        finally:
            await agen.aclose()

    assert asyncio.run(collect()) == []

