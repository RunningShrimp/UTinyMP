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
