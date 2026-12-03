"""会话五条路由（T-M1-14）：幂等、G-CHAT-002、approve 成功流与 30/32 错误映射。

对照基准：docs/design/agent-workflow/09-contracts.md §3/§5/§7/§8、
docs/design/agent-workflow/01-conversation.md §5（G-CHAT-001/002）。
staging 链用 stub executors 注入 create_app（不打真实训练，链的 core 步骤
真跑：工程生成/导入/画像/审计；起构建 Job 落真实 Job 行）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ftflow.agent.planner import Executors
from ftflow.api.app import create_app
from ftflow.core import chat, jobs, runner
from ftflow.core.workspace import init_workspace

VALID_BRIEF: dict[str, Any] = {
    "background": "客服工单分类",
    "goal": "用 raw.jsonl 微调 Qwen2.5-0.5B，验收 loss<2.0",
    "non_goals": ["不做多语言"],
    "acceptance": [{"criterion": "eval loss < 2.0", "how_to_verify": "看 summary.json"}],
}
MISSING_GOAL_BRIEF = {key: value for key, value in VALID_BRIEF.items() if key != "goal"}


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return tmp_path


@dataclass
class StubRunner:
    """注入桩：记录调用并落真实 Job 行（staging 链第⑤步经它）。"""

    jobs: list[jobs.Job] = field(default_factory=list)

    def start_detached(
        self,
        root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
        port: int | None = None,
        options: Any | None = None,
    ) -> jobs.Job:
        job_id = jobs.next_id()
        jobs.create_job(
            root, job_id, name, kind, f"{command}（stub detached）",
            f"state/logs/{job_id}.log", argv=list(argv or []),
        )
        jobs.mark_running(root, job_id)
        job = jobs.get_job(root, job_id)
        self.jobs.append(job)
        return job


def _to_briefing(
    root: Path, brief: dict[str, Any], slots: dict[str, Any] | None = None
) -> tuple[str, chat.ApprovalRecord]:
    """直造一个 briefing 会话（09 §8 #2→#3 迁移边代置）+ pending brief 卡。"""
    conversation, _ = chat.create(root, "工单分类", "把客服工单分类微调到 exact-match 0.6 以上")
    cid = conversation.id
    chat.transition(root, cid, "clarifying", actor="planner", reason="测试直达")
    chat.transition(root, cid, "briefing", actor="planner", reason="测试直达")
    chat.set_brief(root, cid, brief)
    if slots is not None:
        path = root / "agent" / "chat" / cid / "planner-state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"slots": slots, "assistant_intents": [], "approval_id": None},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    card = chat.create_approval(
        root,
        cid,
        "brief",
        {"brief": brief, "project_name": None, "spec_ref": f"agent/chat/{cid}/brief-v1.yaml"},
        summary="测试简报卡片",
        expires_at="2099-01-01T00:00:00+00:00",
    )
    return cid, card


# --- ① G-CHAT-002：briefing 缺 goal 确认 → 422 且状态不变 -----------------------


def test_g_chat_002_missing_goal_422(workspace: Path) -> None:
    cid, card = _to_briefing(workspace, MISSING_GOAL_BRIEF)
    client = TestClient(create_app(workspace))
    resp = client.post(
        f"/api/conversations/{cid}/approvals/{card.approval_id}",
        json={"decision": "approve"},
        headers={"Idempotency-Key": "apr-approve-01"},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["type"] == "urn:ftflow:error:validation"
    assert body["status"] == 422
    assert body["detail"].startswith("/task/brief/goal: ")
    assert body["instance"] == f"/api/conversations/{cid}/approvals/{card.approval_id}"
    # G-CHAT-002：approvals 不落 approved、会话状态不变
    assert chat.get_conversation(workspace, cid).state == "briefing"
    assert chat.get_approval(workspace, cid, card.approval_id) is not None
    assert chat.get_approval(workspace, cid, card.approval_id).status == "pending"


# --- ② Idempotency-Key 同键重放：conversations 与 messages 各一 -----------------


def test_conversation_detail_lists_pending_approval_status(workspace: Path) -> None:
    """详情带审批状态表：pending 原样返回（GUI 据此渲染可决策卡片）。"""
    cid, card = _to_briefing(workspace, VALID_BRIEF)
    client = TestClient(create_app(workspace))
    body = client.get(f"/api/conversations/{cid}").json()
    assert body["approvals"] == {card.approval_id: "pending"}


def test_create_conversation_runs_first_planner_turn(workspace: Path) -> None:
    """G-CHAT-001：建会话后 3 秒内应有澄清回复，而不是停在 drafting 干等。"""
    client = TestClient(create_app(workspace))
    response = client.post(
        "/api/conversations",
        json={"title": "工单分类", "input": "把客服工单分类微调一下"},
        headers={"Idempotency-Key": "k-first-turn"},
    )
    assert response.status_code == 201
    cid = response.json()["conversation"]["id"]
    detail = client.get(f"/api/conversations/{cid}").json()
    assert detail["conversation"]["state"] != "drafting"
    assert any(item["role"] == "assistant" for item in detail["messages"])


def test_create_conversation_replay_same_body(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    payload = {"input": "把客服工单分类微调到 exact-match 0.6 以上", "title": "工单分类"}
    headers = {"Idempotency-Key": "chat-new-01"}
    first = client.post("/api/conversations", json=payload, headers=headers)
    assert first.status_code == 201
    second = client.post("/api/conversations", json=payload, headers=headers)
    assert second.status_code == 201
    assert first.json() == second.json()  # 同键重放返回首次响应（同一 cid 与首条消息）
    other = client.post("/api/conversations", json=payload, headers={"Idempotency-Key": "k2"})
    assert other.status_code == 201
    assert other.json()["conversation"]["id"] != first.json()["conversation"]["id"]


def test_create_conversation_same_key_different_body_409(workspace: Path) -> None:
    """同键不同请求体必须拒绝，不能回放旧会话。"""
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "chat-new-fingerprint"}
    first = client.post(
        "/api/conversations", json={"title": "工单分类", "input": "先做分类"}, headers=headers
    )
    assert first.status_code == 201
    second = client.post(
        "/api/conversations", json={"title": "工单分类", "input": "换成抽取"}, headers=headers
    )
    assert second.status_code == 409
    assert "不同的请求内容" in second.text


def test_post_message_to_terminal_conversation_409(workspace: Path) -> None:
    """终态会话不再执行整回合（review-api P1）。"""
    conversation, _ = chat.create(workspace, "工单分类", "把客服工单分类微调")
    cid = conversation.id
    chat.transition(workspace, cid, "clarifying", actor="planner")
    chat.transition(workspace, cid, "cancelled", actor="human", reason="放弃")
    client = TestClient(create_app(workspace))
    response = client.post(
        f"/api/conversations/{cid}/messages",
        json={"content": "再试一次"},
        headers={"Idempotency-Key": "terminal-msg-01"},
    )
    assert response.status_code == 409
    assert "终态" in response.json()["detail"]


def test_post_message_replay_same_seq(workspace: Path) -> None:
    conversation, _ = chat.create(workspace, "工单分类", "把客服工单分类微调")
    cid = conversation.id
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "chat-msg-01"}
    first = client.post(
        f"/api/conversations/{cid}/messages", json={"content": "数据在 raw.jsonl"}, headers=headers
    )
    assert first.status_code == 202
    body = first.json()
    assert body["accepted"] is True
    assert body["replayed"] is False
    assert isinstance(body["seq"], int) and body["seq"] > 0
    second = client.post(
        f"/api/conversations/{cid}/messages", json={"content": "数据在 raw.jsonl"}, headers=headers
    )
    assert second.status_code == 202
    assert second.json() == {"accepted": True, "seq": body["seq"], "replayed": True}


# --- ③ approve 成功流：200 approved → staging 链（stub 注入 app）----------------


def test_approve_brief_runs_staging_chain_with_stub(
    workspace: Path, raw_file: Path
) -> None:
    slots = {
        "data_path": str(raw_file),
        "acceptance": "loss<2.0",
        "base_model": "Qwen2.5-0.5B",
        "constraint": "本机跑 1 小时内",
        "non_goal": ["不做多语言"],
    }
    cid, card = _to_briefing(workspace, VALID_BRIEF, slots=slots)
    stub = StubRunner()
    client = TestClient(
        create_app(
            workspace,
            executors=Executors(root=workspace, start_detached=stub.start_detached),
        )
    )
    resp = client.post(
        f"/api/conversations/{cid}/approvals/{card.approval_id}",
        json={"decision": "approve", "note": "验收就按这个"},
        headers={"Idempotency-Key": "apr-approve-ok"},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "approval_id": card.approval_id,
        "status": "approved",
        "replayed": False,
    }
    detail = client.get(f"/api/conversations/{cid}").json()
    conversation = detail["conversation"]
    assert conversation["state"] == "staging"  # 09 §8 #6：approved→staging 由链触发
    assert conversation["project"] is not None
    assert conversation["job_id"] is not None
    # 卡片当前状态表随详情返回（GUI 恢复历史会话据此渲染「已批准」，
    # 不再把已决卡显示成「待决策」——GUI 真机点验抓出）
    assert detail["approvals"][card.approval_id] == "approved"
    assert len(stub.jobs) == 1
    assert stub.jobs[0].kind == runner.KIND_BUILD
    assert jobs.get_job(workspace, stub.jobs[0].id).kind == runner.KIND_BUILD
    # 审批落痕：卡片 approved，备注并入 payload（09 §1 decision_note），API 标记 decided_by=gui
    decided = chat.get_approval(workspace, cid, card.approval_id)
    assert decided is not None and decided.status == "approved"
    assert decided.decided_by == "gui"
    assert decided.payload.get("decision_note") == "验收就按这个"


# --- ④ 已决卡再 decide → 409 码 32；同键重放返回首次结果 ------------------------


def test_decided_approval_conflict_409(workspace: Path) -> None:
    cid, card = _to_briefing(workspace, MISSING_GOAL_BRIEF)
    client = TestClient(create_app(workspace))
    url = f"/api/conversations/{cid}/approvals/{card.approval_id}"
    first = client.post(url, json={"decision": "reject"}, headers={"Idempotency-Key": "apr-rej-01"})
    assert first.status_code == 200
    assert first.json()["status"] == "rejected"
    # 09 §8 #4：reject → briefing→clarifying
    assert chat.get_conversation(workspace, cid).state == "clarifying"
    replay = client.post(
        url, json={"decision": "reject"}, headers={"Idempotency-Key": "apr-rej-01"}
    )
    assert replay.status_code == 200
    assert replay.json() == {
        "approval_id": card.approval_id, "status": "rejected", "replayed": True,
    }
    # 换一把键再决策：已决 → 409 码 32（urn:ftflow:error:approval-decided）
    second = client.post(
        url, json={"decision": "approve"}, headers={"Idempotency-Key": "apr-rej-02"}
    )
    assert second.status_code == 409
    body = second.json()
    assert body["type"] == "urn:ftflow:error:approval-decided"
    assert body["status"] == 409


# --- ⑤ 不存在资源 → 404 码 30（urn:ftflow:error:conversation-not-found）---------


def test_missing_conversation_404_code_30(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    missing = "conv-20990101-000000-0000"
    resp = client.post(
        f"/api/conversations/{missing}/messages",
        json={"content": "数据在 raw.jsonl"},
        headers={"Idempotency-Key": "msg-missing"},
    )
    assert resp.status_code == 404
    assert resp.json()["type"] == "urn:ftflow:error:conversation-not-found"
    assert client.get(f"/api/conversations/{missing}").status_code == 404
    assert client.get(f"/api/conversations/{missing}/events").status_code == 404
    # 会话存在但审批不存在：同样 404 码 30
    conversation, _ = chat.create(workspace, "工单分类", "把客服工单分类微调")
    resp = client.post(
        f"/api/conversations/{conversation.id}/approvals/apr-00000000",
        json={"decision": "approve"},
        headers={"Idempotency-Key": "apr-missing"},
    )
    assert resp.status_code == 404
    assert resp.json()["type"] == "urn:ftflow:error:conversation-not-found"


# --- ⑥ messages 触发 handle_user_message：首条 → clarifying + assistant 消息 ----


def test_message_triggers_planner_turn(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    created = client.post(
        "/api/conversations",
        json={"input": "把客服工单分类微调到 exact-match 0.6 以上"},
        headers={"Idempotency-Key": "chat-new-g001"},
    )
    assert created.status_code == 201
    cid = created.json()["conversation"]["id"]
    # 空会话首条消息：M1 请求内同步执行（08 §0 R4），G-CHAT-001 的 3 秒口径同步满足
    posted = client.post(
        f"/api/conversations/{cid}/messages",
        json={"content": "数据在 raw.jsonl"},
        headers={"Idempotency-Key": "chat-msg-g001"},
    )
    assert posted.status_code == 202
    detail = client.get(f"/api/conversations/{cid}").json()
    assert detail["conversation"]["state"] == "clarifying"
    assistants = [
        message for message in detail["messages"]
        if message["role"] == "assistant" and message["type"] == "text"
    ]
    assert len(assistants) >= 1


# --- 列表与详情：摘要形状、cursor 分页、since_seq --------------------------------


def test_conversations_list_summary_and_pagination(workspace: Path) -> None:
    for index in range(3):
        chat.create(workspace, f"会话{index}", f"诉求{index}")
    client = TestClient(create_app(workspace))
    body = client.get("/api/conversations").json()
    assert body["total"] == 3
    assert set(body["conversations"][0]) == {
        "id", "title", "state", "stage", "project", "job_id", "updated_at",
    }
    page = client.get("/api/conversations?limit=2&sort=updated_at").json()
    assert page["count"] == 2 and page["next_cursor"]
    rest = client.get(
        f"/api/conversations?limit=2&sort=updated_at&cursor={page['next_cursor']}"
    ).json()
    assert rest["count"] == 1 and rest["next_cursor"] is None
    assert {item["id"] for item in page["conversations"]}.isdisjoint(
        {item["id"] for item in rest["conversations"]}
    )
    assert client.get("/api/conversations?sort=title").status_code == 400


def test_conversation_detail_since_seq(workspace: Path) -> None:
    conversation, _ = chat.create(workspace, "工单分类", "把客服工单分类微调")
    chat.append_message(workspace, conversation.id, "assistant", "text", {"text": "第一条"})
    chat.append_message(workspace, conversation.id, "assistant", "text", {"text": "第二条"})
    client = TestClient(create_app(workspace))
    body = client.get(f"/api/conversations/{conversation.id}").json()
    assert body["conversation"]["id"] == conversation.id
    assert [message["seq"] for message in body["messages"]] == [1, 2, 3]
    tail = client.get(
        f"/api/conversations/{conversation.id}?since_seq=2"
    ).json()
    assert [message["seq"] for message in tail["messages"]] == [3]
    assert tail["messages"][0]["content"] == {"text": "第二条"}


def test_post_message_allows_failed_conversation_reenter_clarifying(workspace: Path) -> None:
    """09 §8 #13：failed 会话允许补输入继续澄清（202），不再被终态守卫误拦 409。"""
    conversation, _ = chat.create(workspace, "工单分类", "把客服工单分类微调")
    cid = conversation.id
    for step in ("clarifying", "briefing", "approved", "staging", "running", "failed"):
        chat.transition(workspace, cid, step, actor="planner", reason="走到失败态")
    client = TestClient(create_app(workspace))
    resp = client.post(
        f"/api/conversations/{cid}/messages",
        json={"content": "数据在 raw.jsonl，换个基座重试"},
        headers={"Idempotency-Key": "failed-retry-01"},
    )
    assert resp.status_code == 202
    assert chat.get_conversation(workspace, cid).state == "clarifying"


def test_approve_code_card_applies_immediately_via_api(workspace: Path) -> None:
    """EXT-09：API 批准 kind=code 审批卡后同回合立即调用 code.apply 落盘。"""
    from ftflow.agent import code_proposals
    from ftflow.core import edits
    from ftflow.core.workspace import new_project

    new_project(workspace, "demo", "客服售后", None)
    edits.baseline_init(workspace / "projects" / "demo")
    project_dir = workspace / "projects" / "demo"
    original = (project_dir / "README.md").read_text(encoding="utf-8")
    proposal = code_proposals.propose_code_change(
        workspace,
        "demo",
        "加一段说明",
        files=["README.md"],
        new_contents={"README.md": original + "\n<!-- api-approved -->\n"},
    )
    conversation, _ = chat.create(workspace, "改码", "改 README")
    cid = conversation.id
    chat.transition(workspace, cid, "clarifying", actor="planner", project="demo")
    card = chat.create_approval(
        workspace,
        cid,
        chat.ApprovalKind.CODE.value,
        {
            "proposal_id": proposal["proposal_id"],
            "project": "demo",
            "files": proposal["files"],
            "diff_ref": proposal["diff_ref"],
            "verify_before": True,
        },
        summary="修改 README.md",
        expires_at="2099-01-01T00:00:00+00:00",
        diff_ref=proposal["diff_ref"],
    )
    client = TestClient(create_app(workspace))
    resp = client.post(
        f"/api/conversations/{cid}/approvals/{card.approval_id}",
        json={"decision": "approve"},
        headers={"Idempotency-Key": "apr-code-apply-1"},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "approved"
    assert "<!-- api-approved -->" in (project_dir / "README.md").read_text(encoding="utf-8")
    decided = chat.get_approval(workspace, cid, card.approval_id)
    assert decided is not None and decided.decided_by == "gui"
