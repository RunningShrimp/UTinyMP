"""ADR-0022 Web 零代码新建、零依赖流式上传导入、评测与 Playground 集成单测。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api import routes_playground
from ftflow.api.app import create_app
from ftflow.core import jobs, verify
from ftflow.core.errors import EXIT_CONCURRENT, EXIT_CONFIG, EXIT_LEAK, EXIT_PARSE
from ftflow.core.workspace import init_workspace, new_project


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return tmp_path


def _fake_start(
    root: Path,
    name: str,
    kind: str,
    command: str,
    *,
    argv: list[str] | None = None,
    port: int | None = None,
    options: object = None,
) -> jobs.Job:
    job_id = jobs.next_id()
    jobs.create_job(
        root,
        job_id,
        name,
        kind,
        command,
        f"state/logs/{job_id}.log",
        argv=argv,
        port=port,
    )
    jobs.mark_running(root, job_id)
    return jobs.get_job(root, job_id)


def _write_clean_splits(proj_dir: Path) -> None:
    validated = proj_dir / "datasets" / "validated"
    validated.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": [
            {
                "messages": [
                    {"role": "user", "content": "如何退换货？"},
                    {"role": "assistant", "content": "订单页申请"},
                ]
            }
        ],
        "valid": [
            {
                "messages": [
                    {"role": "user", "content": "运费怎么算？"},
                    {"role": "assistant", "content": "满 99 包邮"},
                ]
            }
        ],
        "test": [
            {
                "messages": [
                    {"role": "user", "content": "发票哪里开？"},
                    {"role": "assistant", "content": "个人中心开具"},
                ]
            }
        ],
    }
    for split_name, rows in splits.items():
        (validated / f"{split_name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )


# ------------------------------------------------------------------ POST /api/projects


def test_req_ux_001_create_project_201_replay_conflict_and_validation(
    workspace: Path,
) -> None:
    """POST /api/projects：201 生成合法骨架、幂等重放、重名 409 与非法名 422。"""
    client = TestClient(create_app(workspace))

    # 缺 Idempotency-Key → 400
    assert client.post("/api/projects", json={"name": "shop-bot"}).status_code == 400

    # 非法工程名 → 422
    bad_name = client.post(
        "/api/projects",
        json={"name": "Bad_Name"},
        headers={"Idempotency-Key": "create-bad"},
    )
    assert bad_name.status_code == 422

    # 正常新建 → 201 + ProjectDetail + 通过 ftflow verify
    body = {"name": "shop-bot", "goal": "电商售后问答", "method": "lora"}
    created = client.post(
        "/api/projects",
        json=body,
        headers={"Idempotency-Key": "create-shop-1"},
    )
    assert created.status_code == 201
    payload = created.json()
    assert payload["replayed"] is False
    assert payload["cli"] == "ftflow new shop-bot"
    assert payload["project"]["name"] == "shop-bot"
    assert payload["project"]["valid"] is True
    assert payload["project"]["spec"]["training"]["steps"][0]["method"] == "lora"
    proj_dir = workspace / "projects" / "shop-bot"
    assert (proj_dir / ".git").exists()
    issues, _notes = verify.split_notes(verify.verify_project(proj_dir))
    assert [i for i in issues if i.check in {"SPEC", "G1", "G2", "G4"}] == []

    # 同键同体 → 201 replayed=True
    replayed = client.post(
        "/api/projects",
        json=body,
        headers={"Idempotency-Key": "create-shop-1"},
    )
    assert replayed.status_code == 201
    assert replayed.json()["replayed"] is True
    assert replayed.json()["project"]["name"] == "shop-bot"

    # 同键异体 → 409 + code=2（ADR-0021）
    mismatch = client.post(
        "/api/projects",
        json={**body, "goal": "换一个目标"},
        headers={"Idempotency-Key": "create-shop-1"},
    )
    assert mismatch.status_code == 409
    assert mismatch.json()["code"] == EXIT_CONFIG

    # 换新键创建已存在工程 → 409 (code=17)
    dup = client.post(
        "/api/projects",
        json=body,
        headers={"Idempotency-Key": "create-shop-2"},
    )
    assert dup.status_code == 409
    assert dup.json()["code"] == EXIT_CONCURRENT


# ------------------------------------------------------------------ Upload & Import


def test_req_ux_001_stream_upload_csv_preview_and_security_guards(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """流式上传预览：中文 CSV 成功预览；路径穿越 400、非法后缀 422、超限 413、空文件 422。"""
    new_project(workspace, "demo", "客服", None)
    app = create_app(workspace)
    client = TestClient(app)

    # 先放一个超过 24 小时的旧暂存目录，确认上传时顺手清理
    stale_dir = workspace / "agent" / "uploads" / "demo" / "upl-000000000001"
    stale_dir.mkdir(parents=True)
    old_mtime = time.time() - 90000
    os.utime(stale_dir, (old_mtime, old_mtime))

    csv_bytes = (
        "客户问题,标准回复,备注\n"
        "怎么申请退款？,打开订单详情页点击申请售后即可。,常规\n"
        "几天内发货？,付款后 48 小时内发出。,常规\n"
    ).encode()
    encoded_name = quote("客服问答.csv")
    uploaded = client.post(
        "/api/projects/demo/data/upload",
        content=csv_bytes,
        headers={
            "Content-Type": "application/octet-stream",
            "X-Filename": encoded_name,
        },
    )
    assert uploaded.status_code == 200
    body = uploaded.json()
    assert body["upload_id"].startswith("upl-")
    assert body["filename"] == "客服问答.csv"
    assert body["format"] == "csv"
    assert body["detected_format"] == "tabular"
    assert body["columns"] == ["客户问题", "标准回复", "备注"]
    assert body["sample_count"] == 2
    assert len(body["preview_rows"]) == 2
    # 未确认导入前绝不触碰 datasets/source/raw.jsonl
    assert not (workspace / "projects" / "demo" / "datasets" / "source" / "raw.jsonl").exists()
    # 陈旧暂存已被清理
    assert not stale_dir.exists()

    # 路径穿越（原始及 URL 编码）→ 400
    for evil in ("../evil.jsonl", "%2e%2e%2fevil.jsonl", "sub/a.csv", r"sub\a.csv"):
        resp = client.post(
            "/api/projects/demo/data/upload",
            content=b'{"prompt":"q","response":"a"}\n',
            headers={"X-Filename": evil},
        )
        assert resp.status_code == 400, evil

    # 非白名单扩展名 → 422
    bad_ext = client.post(
        "/api/projects/demo/data/upload",
        content=b"hello",
        headers={"X-Filename": "malware.exe"},
    )
    assert bad_ext.status_code == 422

    # 空文件 → 422 (code=3)
    empty = client.post(
        "/api/projects/demo/data/upload",
        content=b"",
        headers={"X-Filename": "empty.jsonl"},
    )
    assert empty.status_code == 422
    assert empty.json()["code"] == EXIT_PARSE

    # 超上限 → 413 Payload Too Large 且不留残留暂存目录
    monkeypatch.setenv("FTFLOW_MAX_UPLOAD_BYTES", "64")
    before_dirs = set((workspace / "agent" / "uploads" / "demo").iterdir())
    oversized = client.post(
        "/api/projects/demo/data/upload",
        content=b"x" * 128,
        headers={"X-Filename": "huge.csv"},
    )
    assert oversized.status_code == 413
    assert oversized.json()["type"] == "urn:ftflow:error:payload-too-large"
    after_dirs = set((workspace / "agent" / "uploads" / "demo").iterdir())
    assert after_dirs == before_dirs


def test_req_ux_001_data_import_with_chinese_column_mapping_and_snapshot(
    workspace: Path,
) -> None:
    """POST /data/import：中文列映射落盘、自动画像、清理暂存、幂等重放与二次导入快照。"""
    proj_dir = new_project(workspace, "demo", "客服", None)
    client = TestClient(create_app(workspace))

    csv1 = (
        "客户提问,客服解答\n"
        "订单怎么取消？,未发货前在订单页直接取消。\n"
        "支持开发票吗？,支持电子普通发票和专票。\n"
    ).encode()
    up1 = client.post(
        "/api/projects/demo/data/upload",
        content=csv1,
        headers={"X-Filename": "batch1.csv"},
    ).json()
    upload_id = up1["upload_id"]
    staging_dir = workspace / "agent" / "uploads" / "demo" / upload_id
    assert staging_dir.is_dir()

    imp1 = client.post(
        "/api/projects/demo/data/import",
        json={
            "upload_id": upload_id,
            "format": "csv",
            "mapping": {"prompt": "客户提问", "response": "客服解答", "system": None},
        },
        headers={"Idempotency-Key": "imp-1"},
    )
    assert imp1.status_code == 200
    body = imp1.json()
    assert body["ok"] is True
    assert body["rows"] == 2
    assert body["bad_rows"] == 0
    assert body["format"] == "csv"
    assert body["sha256"]
    assert body["snapshot"] is None
    assert body["replayed"] is False
    assert "ftflow import demo --source" in body["cli"]
    assert (proj_dir / "datasets" / "source" / "raw.jsonl").is_file()
    assert (proj_dir / "datasets" / "source" / "sources.lock").is_file()
    assert (proj_dir / "reports" / "profile.json").is_file()
    assert not staging_dir.exists()

    # 同键重放 → 200 replayed=True（即使暂存已被删除）
    replay = client.post(
        "/api/projects/demo/data/import",
        json={
            "upload_id": upload_id,
            "format": "csv",
            "mapping": {"prompt": "客户提问", "response": "客服解答", "system": None},
        },
        headers={"Idempotency-Key": "imp-1"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["rows"] == 2

    # 二次上传不同内容并导入 → 自动生成旧版快照 v001
    csv2 = "客户提问,客服解答\n退货运费谁出？,质量问题商家承担。\n".encode()
    up2 = client.post(
        "/api/projects/demo/data/upload",
        content=csv2,
        headers={"X-Filename": "batch2.csv"},
    ).json()
    imp2 = client.post(
        "/api/projects/demo/data/import",
        json={
            "upload_id": up2["upload_id"],
            "mapping": {"prompt": "客户提问", "response": "客服解答"},
        },
        headers={"Idempotency-Key": "imp-2"},
    )
    assert imp2.status_code == 200
    assert imp2.json()["snapshot"] == "datasets/source/v001/raw.jsonl"
    assert (proj_dir / "datasets" / "source" / "v001" / "raw.jsonl").is_file()

    # 非法 upload_id 拒绝 400
    bad_id = client.post(
        "/api/projects/demo/data/import",
        json={"upload_id": "../escape"},
        headers={"Idempotency-Key": "imp-bad"},
    )
    assert bad_id.status_code == 400


# ------------------------------------------------------------------ POST /eval


def test_req_ux_002_eval_enforces_r2_leakage_audit_and_starts_job(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /eval：缺分片 R2 拦 409 (code=11)；分片干净 202 起任务且同键重放。"""
    proj_dir = new_project(workspace, "demo", "客服", None)
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    client = TestClient(create_app(workspace))

    # 1) 缺分片 → 409 code=11，不启动任务
    blocked = client.post(
        "/api/projects/demo/eval",
        json={},
        headers={"Idempotency-Key": "eval-blocked"},
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == EXIT_LEAK
    assert jobs.list_project_jobs(workspace, "demo") == []

    # 2) 写干净分片 → 202 起任务
    _write_clean_splits(proj_dir)
    started = client.post(
        "/api/projects/demo/eval",
        json={"adapter": ""},
        headers={"Idempotency-Key": "eval-ok"},
    )
    assert started.status_code == 202
    body = started.json()
    assert body["replayed"] is False
    assert body["job"]["kind"] == "eval.compare"
    assert body["cli"] == "ftflow eval demo"

    # 同键重放 → 200 replayed=True
    replay = client.post(
        "/api/projects/demo/eval",
        json={"adapter": ""},
        headers={"Idempotency-Key": "eval-ok"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["job"]["id"] == body["job"]["id"]


# ------------------------------------------------------------------ Playground


class _FakeServeClient:
    """模拟本地回环 serve/app.py 的 httpx.Client：按 use_adapter 分别返回基座/微调回答。"""

    def __init__(self, *, has_adapter: bool = True, calls: list[dict[str, Any]]) -> None:
        self.has_adapter = has_adapter
        self.calls = calls

    def __enter__(self) -> _FakeServeClient:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def get(self, url: str, timeout: float = 2.0) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "adapter": self.has_adapter,
                "adapter_path": "artifacts/adapters/exp-001" if self.has_adapter else None,
                "device": "mps",
                "idle_timeout_s": 900,
            },
        )

    def post(self, url: str, json: dict[str, Any]) -> httpx.Response:
        self.calls.append(dict(json))
        use_adapter = bool(json.get("use_adapter", True))
        mode = "finetuned" if (use_adapter and self.has_adapter) else "base"
        content = (
            "微调后回答：请到订单页点退货。"
            if mode == "finetuned"
            else "基座回答：你可以联系客服。"
        )
        return httpx.Response(
            200,
            json={
                "model": "ftflow-serve",
                "mode": mode,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}}
                ],
            },
        )


def test_req_ux_002_playground_lifecycle_compare_and_r6_mutex(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Playground：启动/探活/同屏 base+finetuned 对比/停止，以及训练中 R6 互斥返 409 (17)。"""
    proj_dir = new_project(workspace, "demo", "客服", None)
    adapter_dir = proj_dir / "artifacts" / "adapters" / "exp-001"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")

    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    stopped_ids: list[str] = []

    def _fake_stop(root: Path, job_id: str, grace_s: int = 10) -> dict[str, Any]:
        stopped_ids.append(job_id)
        jobs.cancel(root, job_id, "停止 Playground（测试）")
        return {"job_id": job_id, "status": "cancelled"}

    monkeypatch.setattr(app_module.service, "stop_job", _fake_stop)
    client = TestClient(create_app(workspace))

    # 1) 未启动时：/status running=False，/compare 返 409
    st0 = client.get("/api/projects/demo/playground/status").json()
    assert st0["running"] is False
    assert st0["job_id"] is None
    not_started = client.post("/api/projects/demo/playground/compare", json={"prompt": "你好"})
    assert not_started.status_code == 409

    # 2) idle_timeout_s 越界校验 → 422
    bad_timeout = client.post(
        "/api/projects/demo/playground/start",
        json={"idle_timeout_s": 10},
        headers={"Idempotency-Key": "pg-bad"},
    )
    assert bad_timeout.status_code == 422

    # 3) 正常启动 → 202
    started = client.post(
        "/api/projects/demo/playground/start",
        json={"idle_timeout_s": 600},
        headers={"Idempotency-Key": "pg-start-1"},
    )
    assert started.status_code == 202
    start_body = started.json()
    assert start_body["running"] is True
    assert start_body["port"] > 0
    assert start_body["idle_timeout_s"] == 600
    assert start_body["adapter_path"] == "artifacts/adapters/exp-001"
    pg_job_id = start_body["job_id"]

    # 4) /status 探测 /health：连接失败时不 500；就绪时回传模型与设备信息
    def _connect_fail(*args: object, **kwargs: object) -> httpx.Response:
        raise httpx.ConnectError("starting")

    monkeypatch.setattr(routes_playground.httpx, "get", _connect_fail)
    warming = client.get("/api/projects/demo/playground/status")
    assert warming.status_code == 200
    assert warming.json()["running"] is True
    assert warming.json()["ready"] is False
    assert warming.json()["model"] is None

    monkeypatch.setattr(
        routes_playground.httpx,
        "get",
        lambda url, timeout=2.0, **kwargs: httpx.Response(
            200,
            json={
                "status": "ok",
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "adapter": True,
                "adapter_path": "artifacts/adapters/exp-001",
                "device": "mps",
                "idle_timeout_s": 600,
            },
        ),
    )
    ready = client.get("/api/projects/demo/playground/status").json()
    assert ready["running"] is True
    assert ready["ready"] is True
    assert ready["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert ready["adapter"] is True
    assert ready["device"] == "mps"

    # 5) /compare：先后调用 use_adapter=False 与 use_adapter=True，返回同屏对比
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        routes_playground.httpx,
        "Client",
        lambda timeout=60.0, **kwargs: _FakeServeClient(has_adapter=True, calls=calls),
    )
    compared = client.post(
        "/api/projects/demo/playground/compare",
        json={"prompt": "怎么退货？", "system": "你是客服助手"},
    )
    assert compared.status_code == 200
    cmp_body = compared.json()
    assert cmp_body["has_adapter"] is True
    assert cmp_body["device"] == "mps"
    assert cmp_body["base"]["mode"] == "base"
    assert "基座回答" in cmp_body["base"]["answer"]
    assert cmp_body["finetuned"]["mode"] == "finetuned"
    assert "微调后回答" in cmp_body["finetuned"]["answer"]
    assert [c["use_adapter"] for c in calls] == [False, True]

    # 5b) 无 adapter 时 /compare 只调基座一次且 finetuned=None
    base_only_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        routes_playground.httpx,
        "Client",
        lambda timeout=60.0, **kwargs: _FakeServeClient(has_adapter=False, calls=base_only_calls),
    )
    base_only = client.post(
        "/api/projects/demo/playground/compare",
        json={"prompt": "怎么退货？"},
    )
    assert base_only.status_code == 200
    assert base_only.json()["has_adapter"] is False
    assert base_only.json()["finetuned"] is None
    assert [c["use_adapter"] for c in base_only_calls] == [False]

    # 6) /stop 优雅停服释放显存
    stopped = client.post("/api/projects/demo/playground/stop")
    assert stopped.status_code == 200
    assert stopped.json()["stopped"] is True
    assert stopped.json()["job_id"] == pg_job_id
    assert stopped_ids == [pg_job_id]
    assert client.post("/api/projects/demo/playground/stop").json()["stopped"] is False

    # 7) R6 互斥：训练任务运行中调 /playground/start 返 409 (code=17)，绝不杀在跑训练
    train_id = jobs.next_id()
    jobs.create_job(
        workspace, train_id, "demo", "train.llamafactory", "train", f"state/logs/{train_id}.log"
    )
    jobs.mark_running(workspace, train_id)

    blocked = client.post(
        "/api/projects/demo/playground/start",
        json={},
        headers={"Idempotency-Key": "pg-during-train"},
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == EXIT_CONCURRENT
    assert jobs.get_job(workspace, train_id).status == "running"
