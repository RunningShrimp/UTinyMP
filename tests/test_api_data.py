"""数据域 API（11b 接线层）：计划 / 搜索 / 收集 / 划分 / 版本 / 审计路由。

验收面（00-overview §4.3 计划与数据清单、02-data §6）：
- 计划域：create 202 + Idempotency-Key 重放同计划、列表/详情/confirm（重放
  replayed=true、已被取代 409）；
- 搜索/选择/收集：候选 requires_confirm 透传、collect.yaml 落盘、阈值未批
  409 approval-required（reason + total_est_bytes）、带 yes 放行、重放不重拉；
- 划分/版本/审计：提案只写 proposals/、版本 split 摘要、审计不 ok → 409
  （09 §7：11 是 CLI 退出码，HTTP 用 409）、解析失败 422；
- G-CHAT-004 三场景（11-chat.md M1 验收表移 11b 落定）：
  A 提案冻结 datasets/ 与审计；B 确认执行后审计含提案 id 与产物 sha256、
  新版本在位；C 重叠注入 fail-closed（码 11 / HTTP 409 语义）。

apply 的执行入口说明：冻结契约（00 §4.3 / 02-data §6）的数据域路由清单不含
apply 路由（执行经会话审批流或 CLI），故场景 B/C 经 agent/tools 注册表入口
run_tool("data.apply") 驱动（批准卡 + yes 双保险），落盘与审计断言一致。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from ftflow.agent import planner, proposals
from ftflow.agent.tools import run_tool
from ftflow.api.app import create_app
from ftflow.core.errors import FtwError

CID = "conv-20261113-100000-abcd"
BRIEF = {
    "background": "客服工单",
    "goal": "exact-match >= 0.6",
    "non_goals": ["多语言"],
    "acceptance": [{"criterion": "exact-match >= 0.6", "how_to_verify": "看 summary.json"}],
}
SPLIT_BODY = {"strategy": "random", "ratios": {"train": 0.8, "valid": 0.1, "test": 0.1}}
KEY_HEADERS = {"Idempotency-Key": "data-key-1"}


def _client(root: Path) -> TestClient:
    return TestClient(create_app(root))


def _audit_lines(root: Path, name: str) -> list[dict[str, Any]]:
    path = root / "agent" / "audit" / f"{name}.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _hash_tree(base: Path) -> list[tuple[str, str]]:
    """递归采样：相对路径 + 内容 sha256（G-CHAT-004 场景 A 的冻结断言）。"""
    out: list[tuple[str, str]] = []
    for path in sorted(base.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            out.append((path.relative_to(base).as_posix(), digest))
    return out


def _write_source(tmp_path: Path, name: str = "flow.jsonl", size_hint: str = "a") -> Path:
    source = tmp_path / name
    source.write_text('{"question": "q", "answer": "' + size_hint * 8 + '"}\n', encoding="utf-8")
    return source


def _search_local(client: TestClient, source: Path) -> dict[str, Any]:
    response = client.post(
        "/api/projects/demo/datasets/searches",
        headers=KEY_HEADERS,
        json={"query": str(source), "source": "local"},
    )
    assert response.status_code == 202
    return response.json()


# --- 计划域（POST/GET /plans、confirm；02-data §2） ------------------------------


def test_plan_create_202_and_same_key_replays_same_plan(demo: Path) -> None:
    """create 202 返回 plan_id/path/stages；同键重放 200 + replayed=true 同计划。"""
    root = demo.parent.parent
    client = _client(root)
    body = {"conversation_id": CID, "brief": BRIEF}
    first = client.post("/api/projects/demo/plans", headers=KEY_HEADERS, json=body)
    assert first.status_code == 202
    payload = first.json()
    assert payload["plan_id"] == "plan-v001"
    assert payload["replayed"] is False
    assert payload["stages"] == ["clarify", "data", "profile", "split-audit", "ready"]
    assert payload["diff"] is None
    plan_path = root / payload["path"]
    assert plan_path.is_file()
    on_disk = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    assert on_disk["kind"] == "TaskPlan" and on_disk["status"] == "draft"
    assert any(row["action"] == "plan.create" for row in _audit_lines(root, "demo"))
    replay = client.post("/api/projects/demo/plans", headers=KEY_HEADERS, json=body)
    assert replay.status_code == 200
    replayed = replay.json()
    assert replayed["replayed"] is True
    assert replayed["plan_id"] == payload["plan_id"]
    assert replayed["stages"] == payload["stages"]


def test_plan_create_requires_key_project_and_goal(demo: Path) -> None:
    """缺幂等键 400；工程不存在 404；简报缺 goal → 422（码 2 的 validation 语义）。"""
    client = _client(demo.parent.parent)
    assert (
        client.post("/api/projects/demo/plans", json={"conversation_id": CID, "brief": BRIEF})
        .status_code
        == 400
    )
    missing = client.post(
        "/api/projects/nope/plans",
        headers=KEY_HEADERS,
        json={"conversation_id": CID, "brief": BRIEF},
    )
    assert missing.status_code == 404
    no_goal = client.post(
        "/api/projects/demo/plans",
        headers=KEY_HEADERS,
        json={"conversation_id": CID, "brief": {"background": "没有目标"}},
    )
    assert no_goal.status_code == 422
    assert "goal" in no_goal.json()["detail"]


def test_plan_list_and_detail(demo: Path) -> None:
    """列表给 id/status/created 摘要；详情给全文；不存在 404（含形状非法 id）。"""
    client = _client(demo.parent.parent)
    created = client.post(
        "/api/projects/demo/plans",
        headers=KEY_HEADERS,
        json={"conversation_id": CID, "brief": BRIEF},
    )
    plan_id = created.json()["plan_id"]
    listing = client.get("/api/projects/demo/plans").json()
    assert listing["count"] == 1
    assert listing["plans"][0]["plan_id"] == plan_id
    assert listing["plans"][0]["status"] == "draft"
    assert listing["plans"][0]["created_at"]
    detail = client.get(f"/api/projects/demo/plans/{plan_id}")
    assert detail.status_code == 200
    assert detail.json()["kind"] == "TaskPlan"
    assert len(detail.json()["stages"]) == 5
    for stage in detail.json()["stages"]:
        assert stage["req_id"] and stage["acceptance"].startswith("Given")
    assert client.get("/api/projects/demo/plans/plan-v999").status_code == 404
    assert client.get("/api/projects/demo/plans/not-a-plan").status_code == 404


def test_plan_confirm_replay_and_superseded_conflict(demo: Path) -> None:
    """confirm 200 active；同键重放 replayed=true（planner 内建）；已被取代 409。"""
    root = demo.parent.parent
    client = _client(root)
    headers = {"Idempotency-Key": "confirm-1"}
    first = client.post(
        "/api/projects/demo/plans",
        headers=KEY_HEADERS,
        json={"conversation_id": CID, "brief": BRIEF},
    ).json()
    confirmed = client.post(f"/api/projects/demo/plans/{first['plan_id']}/confirm", headers=headers)
    assert confirmed.status_code == 200
    assert confirmed.json() == {"plan_id": "plan-v001", "active": True, "replayed": False}
    assert planner.active_plan(root, "demo")["plan_id"] == "plan-v001"
    replay = client.post(f"/api/projects/demo/plans/{first['plan_id']}/confirm", headers=headers)
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    # 再建一份并确认：active 交接，v1 让位 superseded；再确认 v1 → 409
    second = client.post(
        "/api/projects/demo/plans",
        headers={"Idempotency-Key": "plan-key-2"},
        json={"conversation_id": CID, "brief": BRIEF},
    ).json()
    assert second["plan_id"] == "plan-v002"
    confirmed_v2 = client.post(
        "/api/projects/demo/plans/plan-v002/confirm", headers={"Idempotency-Key": "confirm-2"}
    )
    assert confirmed_v2.status_code == 200
    assert planner.active_plan(root, "demo")["plan_id"] == "plan-v002"
    stale = client.post(
        "/api/projects/demo/plans/plan-v001/confirm", headers={"Idempotency-Key": "confirm-3"}
    )
    assert stale.status_code == 409
    assert stale.json()["type"] == "urn:ftflow:error:conflict"
    assert client.post(
        "/api/projects/demo/plans/plan-v042/confirm", headers={"Idempotency-Key": "confirm-4"}
    ).status_code == 404


# --- 搜索 / 选择 / 收集（02-data §3；REQ-DATA-101） -------------------------------


def test_dataset_search_local_202_replay_and_detail(demo: Path, tmp_path: Path) -> None:
    """local 搜索：候选卡 requires_confirm 透传（license unknown 强确认）；同键重放
    200 同 search_id；详情从落盘清单回读；形状非法 id 404。"""
    source = _write_source(tmp_path)
    client = _client(demo.parent.parent)
    first = client.post(
        "/api/projects/demo/datasets/searches",
        headers=KEY_HEADERS,
        json={"query": str(source), "source": "local"},
    )
    assert first.status_code == 202
    payload = first.json()
    assert payload["source"] == "local"
    card = payload["candidates"][0]
    assert card["requires_confirm"] is True
    assert card["license"] == "unknown"
    assert card["est_bytes"] == source.stat().st_size
    assert "replayed" not in payload  # 202 是首次执行，重放才是 200 + replayed=true
    replay = client.post(
        "/api/projects/demo/datasets/searches",
        headers=KEY_HEADERS,
        json={"query": str(source), "source": "local"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["search_id"] == payload["search_id"]
    assert replay.json()["candidates"] == payload["candidates"]
    detail = client.get(f"/api/projects/demo/datasets/searches/{payload['search_id']}")
    assert detail.status_code == 200
    assert detail.json()["candidates"] == payload["candidates"]
    ghost = client.get("/api/projects/demo/datasets/searches/candidates-19700101-000000-dead")
    assert ghost.status_code == 404
    assert client.get("/api/projects/demo/datasets/searches/%2e%2e").status_code == 404


def test_dataset_search_validations(demo: Path) -> None:
    """缺键 400；工程不存在 404；limit=0 与未知来源 → 422（注册表 schema 收口）。"""
    client = _client(demo.parent.parent)
    assert client.post(
        "/api/projects/demo/datasets/searches", json={"query": "x", "source": "local"}
    ).status_code == 400
    assert client.post(
        "/api/projects/nope/datasets/searches",
        headers=KEY_HEADERS,
        json={"query": "x", "source": "local"},
    ).status_code == 404
    bad_limit = client.post(
        "/api/projects/demo/datasets/searches",
        headers=KEY_HEADERS,
        json={"query": "x", "source": "local", "limit": 0},
    )
    assert bad_limit.status_code == 422
    assert "limit" in bad_limit.json()["detail"]
    bad_source = client.post(
        "/api/projects/demo/datasets/searches",
        headers=KEY_HEADERS,
        json={"query": "x", "source": "huggingface"},
    )
    assert bad_source.status_code == 422


def test_selection_writes_collect_manifest(demo: Path, tmp_path: Path) -> None:
    """勾选 → datasets/source/collect.yaml（现有收集清单格式）；未知候选 422。

    来源放工程内：工程外来源现在会被显式标 external 并触发审批，与本用例
    「无需审批」的断言无关，所以沿用信任边界内的来源。
    """
    seed = demo / "datasets" / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    source = _write_source(seed)
    client = _client(demo.parent.parent)
    found = _search_local(client, source)
    candidate_id = found["candidates"][0]["id"]
    selected = client.post(
        f"/api/projects/demo/datasets/searches/{found['search_id']}/selections",
        json={"candidate_ids": [candidate_id]},
    )
    assert selected.status_code == 200
    body = selected.json()
    assert body["collect_ref"] == "datasets/source/collect.yaml"
    assert body["requires_approval"] is False
    assert body["reason"] is None
    manifest_path = demo / "datasets" / "source" / "collect.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert manifest["search_id"] == found["search_id"]
    assert manifest["sources"][0]["type"] == "local"
    missing = client.post(
        f"/api/projects/demo/datasets/searches/{found['search_id']}/selections",
        json={"candidate_ids": ["no-such-candidate"]},
    )
    assert missing.status_code == 422
    assert client.post(
        "/api/projects/demo/datasets/searches/candidates-19700101-000000-dead/selections",
        json={"candidate_ids": ["x"]},
    ).status_code == 404


def test_collect_runs_sync_replay_and_409_approval(demo: Path) -> None:
    """收集：≤阈值同步执行（M1 口径）返回 collected 与审计引用；同键重放不重拉；
    收紧阈值未带 yes → 409 approval-required + reason + total_est_bytes，未落一字节。

    来源放工程内（`datasets/source/`，相对路径引用）：遗留加固（§2.4 #4）之后，
    工程外本地来源在预检即被 422 拒绝，审批阈值语义用工程内来源验证。
    """
    client = _client(demo.parent.parent)
    source = demo / "datasets" / "source" / "flow.jsonl"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text('{"question": "q", "answer": "aaaaaaaa"}\n', encoding="utf-8")
    found = _search_local(client, source)
    selected = client.post(
        f"/api/projects/demo/datasets/searches/{found['search_id']}/selections",
        json={"candidate_ids": [found["candidates"][0]["id"]]},
    ).json()
    assert selected["total_est_bytes"] == source.stat().st_size
    denied = client.post(
        "/api/projects/demo/datasets/collect",
        headers={"Idempotency-Key": "collect-denied"},
        json={"manifest_ref": "datasets/source/collect.yaml", "max_bytes": 1},
    )
    assert denied.status_code == 409
    body = denied.json()
    assert body["type"] == "urn:ftflow:error:approval-required"
    assert "超过" in body["reason"]
    assert body["total_est_bytes"] == source.stat().st_size
    source_dirs = [p for p in (demo / "datasets" / "source").iterdir() if p.is_dir()]
    assert source_dirs == []  # 审批拒绝：一个字节都没落地
    before = len(_audit_lines(demo.parent.parent, "demo"))
    allowed = client.post(
        "/api/projects/demo/datasets/collect",
        headers=KEY_HEADERS,
        json={"manifest_ref": "datasets/source/collect.yaml", "yes": True, "max_bytes": 1},
    )
    assert allowed.status_code == 202
    collected = allowed.json()
    assert len(collected["collected"]) == 1
    assert collected["audit_ref"] == "agent/audit/demo.jsonl"
    target = demo / "datasets" / "source" / collected["collected"][0]
    assert (target / source.name).is_file()
    audit_rows = _audit_lines(demo.parent.parent, "demo")
    assert len(audit_rows) == before + 1  # 收集审计只增一行（勾选已先行审计）
    assert audit_rows[-1]["action"] == "collect"
    assert [item["id"] for item in audit_rows[-1]["sources"]] == collected["collected"]
    replay = client.post(
        "/api/projects/demo/datasets/collect",
        headers=KEY_HEADERS,
        json={"manifest_ref": "datasets/source/collect.yaml", "yes": True, "max_bytes": 1},
    )
    assert replay.status_code == 202
    assert replay.json()["collected"] == collected["collected"]
    source_dirs = [p for p in (demo / "datasets" / "source").iterdir() if p.is_dir()]
    assert source_dirs == [target]  # 重放没有第二个来源目录


def test_collect_paid_source_needs_approval_and_guard(demo: Path) -> None:
    """付费来源未批 → 409（reason 含付费）；manifest_ref 绝对路径/越界/缺失 → 422。

    来源放工程内相对路径（§2.4 #4 加固后工程外本地来源 422，付费语义用工程内验）。
    """
    source = demo / "datasets" / "source" / "paid.jsonl"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text('{"question": "q", "answer": "aaaaaaaa"}\n', encoding="utf-8")
    manifest = demo / "datasets" / "source" / "collect.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {"sources": [{"id": "paid", "type": "local", "path": "datasets/source/paid.jsonl",
                          "paid": True}]},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    client = _client(demo.parent.parent)
    denied = client.post(
        "/api/projects/demo/datasets/collect",
        headers=KEY_HEADERS,
        json={"manifest_ref": "datasets/source/collect.yaml"},
    )
    assert denied.status_code == 409
    assert "付费" in denied.json()["reason"]
    assert denied.json()["total_est_bytes"] == source.stat().st_size
    for bad_ref in (str(demo / "datasets" / "source" / "collect.yaml"),
                    "../../outside.yaml", "datasets/source/missing.yaml"):
        response = client.post(
            "/api/projects/demo/datasets/collect",
            headers=KEY_HEADERS,
            json={"manifest_ref": bad_ref, "yes": True},
        )
        assert response.status_code == 422, bad_ref
    assert [p for p in (demo / "datasets" / "source").iterdir() if p.is_dir()] == []


# --- 划分 / 版本 / 审计（02-data §4~§5；REQ-DATA-104） ----------------------------


def test_split_propose_route_writes_proposal_only(demo: Path) -> None:
    """划分提案 200：proposal_id/diff/preview_counts 齐全，只写 proposals/。"""
    client = _client(demo.parent.parent)
    created = client.post("/api/projects/demo/datasets/splits", json=SPLIT_BODY)
    assert created.status_code == 200
    body = created.json()
    assert body["requires_approval"] is True
    assert body["preview_counts"]["train"] > 0
    assert sum(body["preview_counts"].values()) > 0
    proposal = yaml.safe_load((demo.parent.parent / body["path"]).read_text(encoding="utf-8"))
    assert proposal["kind"] == "SplitProposal"
    assert proposal["proposal_id"] == body["proposal_id"]
    assert body["diff"].startswith("---")
    assert "pipelines/data_pipeline.yaml" in body["diff"]
    bad_ratios = client.post(
        "/api/projects/demo/datasets/splits",
        json={"strategy": "random", "ratios": {"train": 0.5, "valid": 0.5, "test": 0.5}},
    )
    assert bad_ratios.status_code == 422
    need_key = client.post(
        "/api/projects/demo/datasets/splits",
        json={"strategy": "temporal", "ratios": {"train": 0.8, "valid": 0.1, "test": 0.1}},
    )
    assert need_key.status_code == 422
    assert "key_field" in need_key.json()["detail"]
    assert client.post("/api/projects/nope/datasets/splits", json=SPLIT_BODY).status_code == 404


def test_dataset_versions_lists_split_summary(demo: Path) -> None:
    """版本清单：processed/ 下 vNNN + dataset.yaml 的 split 段；current 取质量报告。"""
    processed = demo / "datasets" / "processed" / "v001"
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "version": "v001",
                "parent": None,
                "seed": 42,
                "split": {
                    "strategy": "random",
                    "ratios": {"train": 0.8, "valid": 0.1, "test": 0.1},
                },
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    client = _client(demo.parent.parent)
    body = client.get("/api/projects/demo/datasets/versions").json()
    assert [row["version"] for row in body["versions"]] == ["v001"]
    assert body["versions"][0]["split"]["strategy"] == "random"
    assert body["current"] is None  # 质量报告不在时不猜
    quality = demo / "reports" / "data_quality.json"
    quality.parent.mkdir(parents=True, exist_ok=True)
    quality.write_text(json.dumps({"version": "v001"}), encoding="utf-8")
    assert client.get("/api/projects/demo/datasets/versions").json()["current"] == "v001"
    assert client.get("/api/projects/nope/datasets/versions").status_code == 404


def test_audit_route_missing_splits_fails_closed(demo: Path) -> None:
    """缺分片 + require_splits → 409 conflict（09 §7：码 11 的 HTTP 口径），
    报告落盘 ok=false 且理由写明缺分片；require_splits=false → 202 放行。"""
    client = _client(demo.parent.parent)
    denied = client.post("/api/projects/demo/audits", json={"require_splits": True})
    assert denied.status_code == 409
    assert denied.json()["type"] == "urn:ftflow:error:conflict"
    report = json.loads((demo / "reports" / "leakage.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert any("缺少测试集" in reason for reason in report["reasons"])
    relaxed = client.post("/api/projects/demo/audits", json={"require_splits": False})
    assert relaxed.status_code == 202
    assert relaxed.json()["ok"] is True
    assert relaxed.json()["report_ref"] == "reports/leakage.json"
    assert client.post("/api/projects/nope/audits", json={}).status_code == 404


def test_reports_endpoint_aggregates_readonly_panels(demo: Path) -> None:
    """GET /reports 聚合 leakage + evaluation（GUI 数据与报告面板的数据源）。

    reports/ 在 FORBIDDEN_FILES（禁改文件不可读写），面板不走 /files 读口；
    本端点点名读这两个文件，缺失给 null 不猜。本工程无评测产物，evaluation
    按缺失口径校验（null）；leakage 由上一条审计用例落盘后可读。
    """
    client = _client(demo.parent.parent)
    client.post("/api/projects/demo/audits", json={"require_splits": False})
    body = client.get("/api/projects/demo/reports").json()
    assert body["leakage"]["ok"] is True
    assert body["evaluation"] is None
    assert client.get("/api/projects/nope/reports").status_code == 404


def test_audit_route_overlap_conflict_and_parse_422(demo: Path) -> None:
    """有重叠 → 409 且 leakage.overlaps 非空；分片有坏行 → 422（码 3 解析失败）。"""
    validated = demo / "datasets" / "validated"
    validated.mkdir(parents=True, exist_ok=True)
    def _chat_row(prompt: str, answer: str) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
        }

    row = _chat_row("怎么退货？", "去订单页发起售后")
    overlap_prompt = _chat_row("发票在哪开？", "个人中心开票")
    def _write_split(name: str, *rows: dict[str, Any]) -> None:
        payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows)
        (validated / f"{name}.jsonl").write_text(payload, encoding="utf-8")

    _write_split("train", row, overlap_prompt)
    _write_split("valid", row)
    _write_split("test", overlap_prompt)
    client = _client(demo.parent.parent)
    conflict = client.post("/api/projects/demo/audits", json={})
    assert conflict.status_code == 409
    assert "重叠" in conflict.json()["detail"]
    report = json.loads((demo / "reports" / "leakage.json").read_text(encoding="utf-8"))
    assert len(report["overlaps"]) >= 1
    (validated / "test.jsonl").write_text("{broken json\n", encoding="utf-8")
    broken = client.post("/api/projects/demo/audits", json={})
    assert broken.status_code == 422
    assert "解析" in broken.json()["detail"] or "无法核查" in broken.json()["detail"]


# --- G-CHAT-004（11-chat.md M1 验收表，11b 落定） ---------------------------------


def test_g_chat_004_split_proposal_freezes_datasets_and_audit(demo: Path) -> None:
    """场景 A：提案创建后 datasets/ 逐字节不变，agent/audit/<name>.jsonl 无新增行。"""
    root = demo.parent.parent
    client = _client(root)
    before_files = _hash_tree(demo / "datasets")
    audit = root / "agent" / "audit" / "demo.jsonl"
    before_audit = audit.read_text(encoding="utf-8") if audit.is_file() else ""
    created = client.post("/api/projects/demo/datasets/splits", json=SPLIT_BODY)
    assert created.status_code == 200
    assert _hash_tree(demo / "datasets") == before_files
    after_audit = audit.read_text(encoding="utf-8") if audit.is_file() else ""
    assert after_audit == before_audit


def test_g_chat_004_confirmed_split_applies_and_audits(demo: Path) -> None:
    """场景 B：确认执行（apply 同步跑完）→ 审计新增一行含提案 id 与产物 sha256，
    新 processed/vNNN 在位、validated 同步、泄漏审计通过。"""
    root = demo.parent.parent
    client = _client(root)
    created = client.post("/api/projects/demo/datasets/splits", json=SPLIT_BODY)
    assert created.status_code == 200
    proposal_id = created.json()["proposal_id"]
    before = _audit_lines(root, "demo")
    result = run_tool(
        "data.apply",
        {
            "proposal_id": proposals.SPLIT_PROPOSAL,
            "project": "demo",
            "yes": True,
            "idempotency_key": f"apply-{proposal_id}",
        },
        approval={
            "status": "approved",
            "kind": "split",
            "payload": {"project": "demo", "proposal_id": proposals.SPLIT_PROPOSAL},
        },
        executors={"root": root},
    )
    assert result["leakage"]["ok"] is True
    assert result["version"] == "v001"
    records = _audit_lines(root, "demo")
    assert len(records) == len(before) + 1
    record = records[-1]
    assert record["action"] == "approved"
    assert record["proposal_id"] == proposal_id
    artifacts = [
        item for item in record["artifacts"] if item["path"].startswith("datasets/validated/")
    ]
    assert artifacts and all(item["sha256"] for item in artifacts)
    assert (demo / "datasets" / "processed" / "v001" / "dataset.yaml").is_file()
    meta_path = demo / "datasets" / "processed" / "v001" / "dataset.yaml"
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    assert meta["split"]["ratios"] == SPLIT_BODY["ratios"]
    assert (demo / "datasets" / "validated" / "test.jsonl").is_file()


def test_g_chat_004_overlap_injection_fails_closed(demo: Path) -> None:
    """场景 C：注入重叠样本（同 prompt 多行，整行哈希不同去重不掉）→
    apply 码 11（HTTP 409 语义）、执行标 failed、leakage.overlaps 非空、快照可回退。"""
    root = demo.parent.parent
    rows = [
        {"question": "怎么退货？", "answer": f"这是第 {index} 号答案，流程略有差异。"}
        for index in range(12)
    ]
    raw = root / "dup.jsonl"
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    from ftflow.cli.main import main as cli_main

    assert cli_main(["new", "dup", "--goal", "重叠注入", "--data", str(raw)]) == 0
    dup = root / "projects" / "dup"
    proposals.split_proposal(
        dup, strategy="random", ratios={"train": 0.8, "valid": 0.1, "test": 0.1}
    )
    with pytest.raises(FtwError) as caught:
        run_tool(
            "data.apply",
            {
                "proposal_id": proposals.SPLIT_PROPOSAL,
                "project": "dup",
                "yes": True,
                "idempotency_key": "apply-overlap",
            },
            approval={
                "status": "approved",
                "kind": "split",
                "payload": {"project": "dup", "proposal_id": proposals.SPLIT_PROPOSAL},
            },
            executors={"root": root},
        )
    assert caught.value.code == 11  # fail-closed：HTTP 侧映射 409 conflict（09 §7）
    leakage = json.loads((dup / "reports" / "leakage.json").read_text(encoding="utf-8"))
    assert leakage["ok"] is False
    assert len(leakage["overlaps"]) >= 1
    record = _audit_lines(root, "dup")[-1]
    assert record["exit_code"] == 11
    assert record["leakage"]["overlaps"] >= 1
    assert record["leakage"]["suggestions"]  # 去重/换 seed/调 ratios 建议回填
    snapshot = Path(record["snapshot"])
    assert (snapshot / "project.yaml").is_file()  # 旧 Spec 可回退


# --- M2-B Task 4：公开数据集适配器列表、预览与防死锁一键导入 API --------------------


def _jsonl_rows(count: int = 10) -> bytes:
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"如何处理工单编号 {idx}？"},
                {"role": "assistant", "content": f"请前往订单页核查工单 {idx} 状态。"},
            ]
        }
        for idx in range(1, count + 1)
    ]
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def _make_fake_hub_adapter(
    monkeypatch: pytest.MonkeyPatch,
    *,
    license_value: str = "MIT",
    dl_license: str | None = None,
    primary_file: str = "train.jsonl",
    content: bytes | None = None,
    calls: list[str] | None = None,
) -> Any:
    from ftflow.agent import dataset_hub

    payload = content if content is not None else _jsonl_rows(10)
    log = calls if calls is not None else []

    class _FakeAdapter:
        id = "hf"
        display_name = "HuggingFace"
        available = True
        requires_token = False
        note = "fake"

        def search(self, query: str, options: Any) -> list[dict[str, Any]]:
            return []

        def preview(self, dataset_id: str, options: Any) -> dict[str, Any]:
            log.append(f"preview:{dataset_id}")
            rows = [{"messages": [{"role": "user", "content": f"q{i}"}]} for i in range(25)]
            limit = max(1, min(options.limit, 20))
            return {
                "source": "hf",
                "dataset_id": dataset_id,
                "revision": options.revision or "rev1",
                "columns": ["messages"],
                "rows": rows[:limit],
                "row_count": len(rows[:limit]),
                "truncated": True,
                "license": license_value,
            }

        def download(self, dataset_id: str, dest_dir: Path, options: Any) -> dict[str, Any]:
            log.append(f"download:{dataset_id}:{dest_dir}")
            dest_dir.mkdir(parents=True, exist_ok=True)
            out = dest_dir / primary_file
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(payload)
            return {
                "source": "hf",
                "dataset_id": dataset_id,
                "revision": options.revision or "rev1",
                "files": [primary_file],
                "primary_file": primary_file,
                "bytes": len(payload),
                "format": "jsonl",
                "mode": "raw",
                "truncated": False,
                "license": dl_license if dl_license is not None else license_value,
            }

    adapter = _FakeAdapter()
    monkeypatch.setattr(dataset_hub, "get_adapter", lambda sid: adapter)
    return adapter


def test_hub_adapters_lists_four_entries(demo: Path) -> None:
    """GET /api/datasets/hub/adapters 返回 2 个已实现适配器（占位槽已移除）。"""
    client = _client(demo.parent.parent)
    resp = client.get("/api/datasets/hub/adapters")
    assert resp.status_code == 200
    adapters = resp.json()["adapters"]
    assert len(adapters) == 2
    by_id = {item["id"]: item for item in adapters}
    assert set(by_id) == {"modelscope", "hf"}
    assert by_id["modelscope"]["available"] is True
    assert by_id["hf"]["available"] is True


def test_hub_preview_validations_and_license_denied(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """预览校验 limit/source/dataset_id/revision，限 20 行并标 license_denied/denied_reasons。"""
    client = _client(demo.parent.parent)
    _make_fake_hub_adapter(monkeypatch, license_value="CC BY-NC 4.0")

    assert (
        client.get(
            "/api/projects/demo/datasets/hub/preview",
            params={"source": "hf", "dataset_id": "owner/ds", "limit": 21},
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/projects/demo/datasets/hub/preview",
            params={"source": "huggingface", "dataset_id": "owner/ds"},
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/projects/demo/datasets/hub/preview",
            params={"source": "opendatalab", "dataset_id": "owner/ds"},
        ).status_code
        == 422
    )
    for bad_id in ("../bad", "a?b", "a/b/c"):
        assert (
            client.get(
                "/api/projects/demo/datasets/hub/preview",
                params={"source": "hf", "dataset_id": bad_id},
            ).status_code
            == 422
        )
    assert (
        client.get(
            "/api/projects/demo/datasets/hub/preview",
            params={"source": "hf", "dataset_id": "owner/ds", "revision": "../main"},
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/projects/nope/datasets/hub/preview",
            params={"source": "hf", "dataset_id": "owner/ds"},
        ).status_code
        == 404
    )

    ok = client.get(
        "/api/projects/demo/datasets/hub/preview",
        params={"source": "hf", "dataset_id": "owner/ds", "limit": 20},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert len(body["rows"]) <= 20
    assert body["license_denied"] is True
    assert "cc-by-nc-4.0" in body["denied_reasons"]


def test_hub_import_guards_missing_key_confirm_license_and_busy_before_download(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """导入守卫：缺键 400、confirm=False 409、非法源/id/rev 422、禁许 422、忙碌先拒不下载。"""
    from ftflow.core import jobs

    root = demo.parent.parent
    client = _client(root)
    url = "/api/projects/demo/datasets/hub/import"

    assert (
        client.post(url, json={"source": "hf", "dataset_id": "owner/ds", "confirm": True})
        .status_code
        == 400
    )
    unconfirmed = client.post(
        url,
        headers={"Idempotency-Key": "hub-unconf"},
        json={"source": "hf", "dataset_id": "owner/ds", "confirm": False},
    )
    assert unconfirmed.status_code == 409
    assert unconfirmed.json()["type"] == "urn:ftflow:error:approval-required"

    assert (
        client.post(
            url,
            headers={"Idempotency-Key": "hub-bad-src"},
            json={"source": "huggingface", "dataset_id": "owner/ds", "confirm": True},
        ).status_code
        == 422
    )
    assert (
        client.post(
            url,
            headers={"Idempotency-Key": "hub-bad-rev"},
            json={
                "source": "hf",
                "dataset_id": "owner/ds",
                "revision": "../main",
                "confirm": True,
            },
        ).status_code
        == 422
    )

    calls: list[str] = []
    _make_fake_hub_adapter(monkeypatch, license_value="MIT AND GPL-3.0", calls=calls)
    before_raw = (demo / "datasets" / "source" / "raw.jsonl").read_bytes()
    denied = client.post(
        url,
        headers={"Idempotency-Key": "hub-deny"},
        json={"source": "hf", "dataset_id": "owner/ds", "confirm": True},
    )
    assert denied.status_code == 422
    assert not any(entry.startswith("download:") for entry in calls)
    assert (demo / "datasets" / "source" / "raw.jsonl").read_bytes() == before_raw

    calls.clear()
    _make_fake_hub_adapter(
        monkeypatch, license_value="MIT", dl_license="AGPL-3.0-only", calls=calls
    )
    post_denied = client.post(
        url,
        headers={"Idempotency-Key": "hub-deny-dl"},
        json={"source": "hf", "dataset_id": "owner/ds", "confirm": True},
    )
    assert post_denied.status_code == 422
    assert (demo / "datasets" / "source" / "raw.jsonl").read_bytes() == before_raw

    calls.clear()
    _make_fake_hub_adapter(monkeypatch, license_value="MIT", calls=calls)
    busy_job = jobs.create_job(
        root, "job-busy-1", "demo", "train", "fake", str(root / "logs" / "busy.log")
    )
    jobs.mark_running(root, busy_job.id)
    busy = client.post(
        url,
        headers={"Idempotency-Key": "hub-busy"},
        json={"source": "hf", "dataset_id": "owner/ds", "confirm": True},
    )
    assert busy.status_code == 409
    assert busy.json()["code"] == 17
    assert calls == []


def test_hub_import_success_releases_lock_before_phase2_and_audits(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """confirm=true 完成导入、快照、画像、锁外 Phase 2 重建、删临时目录、R4 审计与幂等重放。"""
    from ftflow.core import data_workbench, locks, runner

    root = demo.parent.parent
    client = _client(root)
    calls: list[str] = []
    _make_fake_hub_adapter(monkeypatch, license_value="MIT", content=_jsonl_rows(12), calls=calls)

    phase2_state: dict[str, Any] = {}
    real_phase2 = data_workbench._run_phase2_rebuild

    def _spy_phase2(ws_root: Path, proj_dir: Path, name: str, row_count: int) -> dict[str, Any]:
        dl_entries = [entry for entry in calls if entry.startswith("download:")]
        dl_path = Path(dl_entries[0].split(":", 2)[2])
        phase2_state["staging_exists"] = dl_path.exists()
        with locks.acquire(ws_root, (runner.project_lock(name), f"edit:{name}")):
            phase2_state["lock_free"] = True
        return real_phase2(ws_root, proj_dir, name, row_count)

    monkeypatch.setattr(data_workbench, "_run_phase2_rebuild", _spy_phase2)
    req_body = {"source": "hf", "dataset_id": "owner/ds", "confirm": True}
    resp = client.post(
        "/api/projects/demo/datasets/hub/import",
        headers={"Idempotency-Key": "hub-ok-1"},
        json=req_body,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["rows"] == 12
    assert body["snapshot"]
    assert body["rebuilt"] is True
    assert body["leakage"] is not None
    assert body["rebuild_error"] is None
    assert body["audit_ref"] == "agent/audit/demo.jsonl"
    assert body["replayed"] is False
    assert phase2_state == {"staging_exists": False, "lock_free": True}

    audit_rows = _audit_lines(root, "demo")
    assert audit_rows[-1]["action"] == "data.hub_import"
    assert audit_rows[-1]["confirmed"] is True
    assert audit_rows[-1]["source"] == "hf"
    assert audit_rows[-1]["dataset_id"] == "owner/ds"

    replay = client.post(
        "/api/projects/demo/datasets/hub/import",
        headers={"Idempotency-Key": "hub-ok-1"},
        json=req_body,
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["rows"] == 12


def test_hub_import_decompresses_jsonl_gz_and_rejects_unsupported(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """支持有界解压 .jsonl.gz 并拒不支持的扩展名（如 .parquet）。"""
    import gzip

    root = demo.parent.parent
    client = _client(root)
    gz_content = gzip.compress(_jsonl_rows(4))
    _make_fake_hub_adapter(
        monkeypatch, license_value="MIT", primary_file="train.jsonl.gz", content=gz_content
    )
    ok = client.post(
        "/api/projects/demo/datasets/hub/import",
        headers={"Idempotency-Key": "hub-gz"},
        json={"source": "hf", "dataset_id": "owner/gz-ds", "confirm": True},
    )
    assert ok.status_code == 200
    assert ok.json()["rows"] == 4

    _make_fake_hub_adapter(
        monkeypatch, license_value="MIT", primary_file="train.parquet", content=b"PAR1"
    )
    bad = client.post(
        "/api/projects/demo/datasets/hub/import",
        headers={"Idempotency-Key": "hub-pq"},
        json={"source": "hf", "dataset_id": "owner/pq-ds", "confirm": True},
    )
    assert bad.status_code == 422


@pytest.mark.parametrize(
    "rel_target",
    ["datasets/source/raw.jsonl", "project.yaml", "project.yaml.tmp", "reports/profile.json"],
)
def test_hub_import_rejects_project_target_symlinks_and_releases_key(
    demo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel_target: str
) -> None:
    """工程目标文件为软链时拒 422、不穿透写入外部文件，且释放幂等键允许修复后重试。"""
    root = demo.parent.parent
    client = _client(root)
    _make_fake_hub_adapter(monkeypatch, license_value="MIT", content=_jsonl_rows(10))

    target = demo / rel_target
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = target.read_bytes() if target.is_file() else None
    outside = tmp_path / f"outside-{target.name}"
    outside.write_bytes(backup if backup is not None else b"SENTINEL")
    target.unlink(missing_ok=True)
    target.symlink_to(outside)
    before_outside = outside.read_bytes()

    url = "/api/projects/demo/datasets/hub/import"
    headers = {"Idempotency-Key": f"hub-sym-{target.name}"}
    body = {"source": "hf", "dataset_id": "owner/sym-ds", "confirm": True}
    rejected = client.post(url, headers=headers, json=body)
    assert rejected.status_code == 422
    assert outside.read_bytes() == before_outside
    if rel_target != "project.yaml":
        assert not (demo / "project.yaml").is_symlink()

    target.unlink()
    if backup is not None:
        target.write_bytes(backup)
    retried = client.post(url, headers=headers, json=body)
    assert retried.status_code == 200
    assert retried.json()["replayed"] is False


def test_hub_import_normalizes_mapping_before_idempotency_and_rejects_invalid(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mapping=None/{}/{"system": ""} 同指纹重放命中 200；非法 mapping 在下载和认领前 422。"""
    root = demo.parent.parent
    client = _client(root)
    calls: list[str] = []
    _make_fake_hub_adapter(monkeypatch, license_value="MIT", content=_jsonl_rows(5), calls=calls)
    url = "/api/projects/demo/datasets/hub/import"
    base_body: dict[str, Any] = {"source": "hf", "dataset_id": "owner/ds", "confirm": True}

    for bad_mapping in ({"extra": "x"}, {"prompt": "q"}):
        bad = client.post(
            url,
            headers={"Idempotency-Key": "hub-map-bad"},
            json={**base_body, "mapping": bad_mapping},
        )
        assert bad.status_code == 422
        assert calls == []

    headers = {"Idempotency-Key": "hub-map-norm"}
    first = client.post(url, headers=headers, json=base_body)
    assert first.status_code == 200
    assert first.json()["replayed"] is False

    for mapping_val in ({}, {"system": ""}):
        replay = client.post(url, headers=headers, json={**base_body, "mapping": mapping_val})
        assert replay.status_code == 200
        assert replay.json()["replayed"] is True


def test_hub_import_rejects_gzip_ratio_bomb(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """高压缩比 .jsonl.gz 超过 100:1（且解压超过 4096 字节）被拒绝且不改动 raw.jsonl。"""
    import gzip

    root = demo.parent.parent
    client = _client(root)
    before_raw = (demo / "datasets" / "source" / "raw.jsonl").read_bytes()
    bomb = gzip.compress(b"0" * 50_000)
    assert 50_000 > max(len(bomb), 1) * 100
    _make_fake_hub_adapter(
        monkeypatch, license_value="MIT", primary_file="bomb.jsonl.gz", content=bomb
    )
    resp = client.post(
        "/api/projects/demo/datasets/hub/import",
        headers={"Idempotency-Key": "hub-gz-bomb"},
        json={"source": "hf", "dataset_id": "owner/bomb-ds", "confirm": True},
    )
    assert resp.status_code == 502
    assert "压缩比" in resp.json()["detail"]
    assert (demo / "datasets" / "source" / "raw.jsonl").read_bytes() == before_raw


def test_hub_import_multifile_warning_and_audit_fields(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多文件下载时 warnings 含中文提示，响应与审计均记录 license 与 imported_file。"""
    from ftflow.agent import dataset_hub

    root = demo.parent.parent
    client = _client(root)
    payload = _jsonl_rows(4)

    class _MultiFileAdapter:
        id, display_name, available, requires_token, note = "hf", "HuggingFace", True, False, "fake"

        def preview(self, dataset_id: str, options: Any) -> dict[str, Any]:
            return {"source": "hf", "dataset_id": dataset_id, "license": "MIT", "rows": []}

        def download(self, dataset_id: str, dest_dir: Path, options: Any) -> dict[str, Any]:
            dest_dir.mkdir(parents=True, exist_ok=True)
            (dest_dir / "train.jsonl").write_bytes(payload)
            (dest_dir / "extra.jsonl").write_bytes(payload)
            return {
                "source": "hf",
                "dataset_id": dataset_id,
                "revision": "rev-multi",
                "files": ["train.jsonl", "extra.jsonl"],
                "primary_file": "train.jsonl",
                "bytes": len(payload) * 2,
                "format": "jsonl",
                "mode": "raw",
                "truncated": False,
                "license": "MIT",
            }

    monkeypatch.setattr(dataset_hub, "get_adapter", lambda sid: _MultiFileAdapter())
    resp = client.post(
        "/api/projects/demo/datasets/hub/import",
        headers={"Idempotency-Key": "hub-multi"},
        json={"source": "hf", "dataset_id": "owner/multi-ds", "confirm": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["license"] == "MIT" and body["imported_file"] == "train.jsonl"
    assert any("其余 1 个文件未导入" in item for item in body["warnings"])
    audit_row = _audit_lines(root, "demo")[-1]
    assert audit_row["action"] == "data.hub_import"
    assert audit_row["license"] == "MIT" and audit_row["imported_file"] == "train.jsonl"


def test_data_upload_rejects_symlink_root_control_chars_overlong_and_skips_stale_symlink(
    demo: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    import os
    import time

    from ftflow.api import routes_data

    root = demo.parent.parent
    client = _client(root)
    outside = tmp_path_factory.mktemp("outside-data-upload")

    upload_root = root / "agent" / "uploads" / "demo"
    upload_root.parent.mkdir(parents=True, exist_ok=True)
    upload_root.symlink_to(outside)

    sym_resp = client.post(
        "/api/projects/demo/data/upload",
        content=b'{"prompt":"q","response":"a"}\n',
        headers={"X-Filename": "a.jsonl"},
    )
    assert sym_resp.status_code == 422
    assert list(outside.iterdir()) == []

    upload_root.unlink()
    upload_root.mkdir(parents=True)

    # _cleanup_stale_uploads 跳过软链目录，不删外部目标
    sentinel = outside / "keep.txt"
    sentinel.write_text("alive", encoding="utf-8")
    stale_sym = upload_root / "upl-000000000099"
    stale_sym.symlink_to(outside)
    old_ts = time.time() - 25 * 3600
    os.utime(outside, (old_ts, old_ts))
    routes_data._cleanup_stale_uploads(upload_root)
    assert stale_sym.is_symlink()
    assert sentinel.is_file()

    # 控制字符（原始 URL 编码）与 >255 字符文件名 → 400
    for evil in ("bad%07.jsonl", "bad%7f.jsonl", ("a" * 252) + ".jsonl"):
        resp = client.post(
            "/api/projects/demo/data/upload",
            content=b'{"prompt":"q","response":"a"}\n',
            headers={"X-Filename": evil},
        )
        assert resp.status_code == 400, evil

