"""数据工作台 REST API 测试（REQ-DATA-202, REQ-DATA-203 / ADR-0026 决策 3）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import importer, jobs, runner
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONCURRENT, FtwError


def _client(root: Path) -> TestClient:
    return TestClient(create_app(root))


def _chat_row(user: str, assistant: str = "好的，我来为您处理。") -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def _import_rows(demo: Path, rows: list[dict[str, Any]]) -> None:
    src = demo.parent.parent / "seed.jsonl"
    src.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    importer.run_import(demo, src)


def test_reports_readiness_reflects_live_raw_after_delete_not_stale_import_json(
    demo: Path,
) -> None:
    """导入 20 条再删去 18 条至 2 条，/reports 实时返回 blocked/rows=2，而非旧 import.json=20。"""
    rows = [_chat_row(f"独立的客服咨询问题编号 {i:02d}") for i in range(20)]
    _import_rows(demo, rows)
    client = _client(demo.parent.parent)

    before = client.get("/api/projects/demo/reports")
    assert before.status_code == 200
    before_body = before.json()
    assert "leakage" in before_body and "evaluation" in before_body
    assert before_body["readiness"]["status"] == "ready"
    assert before_body["readiness"]["rows"] == 20

    deleted = client.post(
        "/api/projects/demo/data/samples/delete",
        headers={"Idempotency-Key": "del-18"},
        json={"row_indices": list(range(3, 21)), "confirm": True, "rebuild": False},
    )
    assert deleted.status_code == 200
    assert deleted.json()["removed_count"] == 18
    assert deleted.json()["rows"] == 2
    assert deleted.json()["readiness"]["status"] == "blocked"
    assert deleted.json()["rebuilt"] is False

    import_json = json.loads(
        (demo / "datasets" / "source" / "import.json").read_text(encoding="utf-8")
    )
    assert import_json["rows"] == 20

    after = client.get("/api/projects/demo/reports")
    assert after.status_code == 200
    after_body = after.json()
    assert after_body["import_report"]["rows"] == 20
    assert after_body["readiness"]["status"] == "blocked"
    assert after_body["readiness"]["rows"] == 2
    assert after_body["profile"]["rows"] == 2
    assert str(demo.parent.parent) not in json.dumps(after_body, ensure_ascii=False)


def test_workbench_read_endpoints_samples_rejects_and_overlaps_gt_50(demo: Path) -> None:
    """校验 /samples 分页检索、缺 validated 空列表、/rejects 与全量 /overlaps (>50) + raw_rows。"""
    shared = [f"关于编号 {i:03d} 的商品退货退款流程怎么办理" for i in range(55)]
    _import_rows(demo, [_chat_row(p) for p in shared])
    # 模拟 import.json 坏行 + build rejects.jsonl
    import_path = demo / "datasets" / "source" / "import.json"
    import_report = json.loads(import_path.read_text(encoding="utf-8"))
    import_report["rejected"] = 1
    import_report["rejected_samples"] = [{"line": 9, "reason": "缺 assistant", "raw": "{}"}]
    import_path.write_text(json.dumps(import_report, ensure_ascii=False), encoding="utf-8")
    (demo / "datasets" / "source" / "rejects.jsonl").write_text(
        json.dumps({"line": 2, "reason": "太短", "row": {}}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    client = _client(demo.parent.parent)
    samples = client.get("/api/projects/demo/data/samples?offset=0&limit=5&query=003")
    assert samples.status_code == 200
    assert samples.json()["readonly"] is False
    assert samples.json()["total"] == 1
    assert samples.json()["items"][0]["row_index"] == 4

    absent_split = client.get("/api/projects/demo/data/samples?split=valid")
    assert absent_split.status_code == 200
    assert absent_split.json()["readonly"] is True
    assert absent_split.json()["items"] == []

    bad_limit = client.get("/api/projects/demo/data/samples?limit=101")
    assert bad_limit.status_code == 422

    rejects = client.get("/api/projects/demo/data/rejects")
    assert rejects.status_code == 200
    rej_body = rejects.json()
    assert rej_body["import_rejected_count"] == 1
    assert rej_body["build_rejects_count"] == 1
    assert client.get("/api/projects/demo/reports").json()["rejects_count"] == 2

    # 写入 55 处 train/test 重叠，验证 /overlaps 不截断于 50 且反查 raw_rows。
    validated = demo / "datasets" / "validated"
    validated.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "test"):
        (validated / f"{split_name}.jsonl").write_text(
            "".join(json.dumps(_chat_row(p), ensure_ascii=False) + "\n" for p in shared),
            encoding="utf-8",
        )
    (validated / "valid.jsonl").write_text(
        json.dumps(_chat_row("单独的验证问题"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    overlaps = client.get("/api/projects/demo/data/overlaps?limit=200")
    assert overlaps.status_code == 200
    ov_body = overlaps.json()
    assert ov_body["total"] == 55
    assert ov_body["truncated"] is False
    assert len(ov_body["overlaps"]) == 55
    assert ov_body["overlaps"][0]["raw_rows"] == [1]


def test_workbench_edit_delete_dedupe_http_contracts_and_idempotency_release(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """校验 422 非法输入/布尔值、409 R4/并发释放幂等键、阶段 2 失败透传与成功重放。"""
    root = demo.parent.parent
    base = "请问订单已经发货三天没有收到货应该怎么联系客服查询物流"
    _import_rows(
        demo,
        [
            _chat_row(base),
            _chat_row(base + "，谢谢"),
            _chat_row("发票可以重开电子版吗"),
            _chat_row("收货地址填错了怎么修改"),
        ],
    )
    client = _client(root)

    # 非法 edit 消息 -> 422 并释放幂等键
    bad_edit = client.patch(
        "/api/projects/demo/data/samples/1",
        headers={"Idempotency-Key": "edit-k1"},
        json={
            "messages": [
                {"role": "user", "content": "   "},
                {"role": "assistant", "content": "答"},
            ]
        },
    )
    assert bad_edit.status_code == 422

    # 布尔 row_indices -> 422（不能被 Pydantic 静默转成 1）
    bad_bool = client.post(
        "/api/projects/demo/data/samples/delete",
        headers={"Idempotency-Key": "del-bool"},
        json={"row_indices": [True], "confirm": True},
    )
    assert bad_bool.status_code == 422

    # R4 未确认 -> 409 approval-required (code=6) 并释放幂等键
    denied = client.post(
        "/api/projects/demo/data/dedupe",
        headers={"Idempotency-Key": "dedupe-k1"},
        json={"confirm": False, "rebuild": False},
    )
    assert denied.status_code == 409
    assert denied.json()["type"] == "urn:ftflow:error:approval-required"
    assert denied.json()["code"] == EXIT_APPROVAL

    # 模拟活跃任务 -> 409 code=17 并释放幂等键
    fake_job = jobs.Job(
        id="job-active",
        project="demo",
        kind="train.lora",
        command="train",
        status="running",
        exit_code=None,
        log_path="state/logs/job-active.log",
        created_at="2026-12-26T00:00:00+00:00",
        started_at="2026-12-26T00:00:00+00:00",
        finished_at=None,
    )
    monkeypatch.setattr(jobs, "active_project_jobs", lambda _r, _n: [fake_job])
    busy = client.post(
        "/api/projects/demo/data/dedupe",
        headers={"Idempotency-Key": "dedupe-k1"},
        json={"confirm": True, "rebuild": True},
    )
    assert busy.status_code == 409
    assert busy.json()["code"] == EXIT_CONCURRENT

    # 活跃任务结束后复用同一 Idempotency-Key 成功执行（证明前两次都已释放）
    monkeypatch.setattr(jobs, "active_project_jobs", lambda _r, _n: [])

    def fail_phase2(*_args: Any, **_kwargs: Any) -> jobs.Job:
        raise FtwError(f"锁冲突于 {root}", code=EXIT_CONCURRENT)

    monkeypatch.setattr(runner, "execute", fail_phase2)
    deduped = client.post(
        "/api/projects/demo/data/dedupe",
        headers={"Idempotency-Key": "dedupe-k1"},
        json={"confirm": True, "rebuild": True},
    )
    assert deduped.status_code == 200
    body = deduped.json()
    assert body["ok"] is True
    assert body["removed_count"] == 1
    assert body["cluster_count"] == 1
    assert body["kept_rows"] == [1, 3, 4]
    assert body["rebuilt"] is False
    assert body["rebuild_error"]["code"] == EXIT_CONCURRENT
    assert str(root) not in json.dumps(body, ensure_ascii=False)

    # 同键重放返回缓存结果且不二次修改数据
    replay = client.post(
        "/api/projects/demo/data/dedupe",
        headers={"Idempotency-Key": "dedupe-k1"},
        json={"confirm": True, "rebuild": True},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["snapshot"] == body["snapshot"]

    # 复用 422 后的 edit-k1 做合法 PATCH，验证释放、落盘与重放。
    updated_msgs = [
        {"role": "user", "content": "已通过接口修改的第一条客服物流咨询"},
        {"role": "assistant", "content": "已为您登记加急物流查询。"},
    ]
    edited = client.patch(
        "/api/projects/demo/data/samples/1",
        headers={"Idempotency-Key": "edit-k1"},
        json={"messages": updated_msgs, "rebuild": False},
    )
    assert edited.status_code == 200
    edited_body = edited.json()
    assert edited_body["ok"] is True
    assert edited_body["profile_warning"] is None
    assert edited_body["snapshot"] == "datasets/source/v003/raw.jsonl"
    edited_replay = client.patch(
        "/api/projects/demo/data/samples/1",
        headers={"Idempotency-Key": "edit-k1"},
        json={"messages": updated_msgs, "rebuild": False},
    )
    assert edited_replay.status_code == 200
    assert edited_replay.json()["replayed"] is True
    row1 = client.get("/api/projects/demo/data/samples?offset=0&limit=1").json()["items"][0]
    assert row1["messages"] == updated_msgs

    # 复用 422 后的 del-bool 做合法删除，验证释放。
    del_ok = client.post(
        "/api/projects/demo/data/samples/delete",
        headers={"Idempotency-Key": "del-bool"},
        json={"row_indices": [3], "confirm": True, "rebuild": False},
    )
    assert del_ok.status_code == 200
    assert del_ok.json()["removed_count"] == 1
    assert del_ok.json()["rows"] == 2

