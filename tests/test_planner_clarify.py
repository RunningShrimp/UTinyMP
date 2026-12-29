"""rule planner 编排（T-M1-11）：澄清 / 槽位 / 简报 / 确认编译。

对照基准：docs/design/agent-workflow/08-m1-scope.md §1/§2、
docs/design/agent-workflow/09-contracts.md §2/§3/§8。
验收 ID：G-CHAT-001、REQ-M1-004。同步执行（08 §0 R4）——测试不做真实计时，
handle_user_message 同步返回即满足「3 秒内」口径。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import yaml

from ftflow.agent.planner import (
    RuleChatBackend,
    draft_spec_mapping,
    extract_slots,
    handle_user_message,
)
from ftflow.core import chat
from ftflow.core.spec import validate_mapping

VAGUE = "帮我微调一个自己的模型"
ALL_FIVE = (
    "数据在 ~/data/qa_200.jsonl，基座 Qwen2.5-0.5B，验收 loss<2.0，"
    "本机跑 1 小时内，不做多语言"
)
REQUIRED_THREE = "数据在 ~/Desktop/service_qa_200.jsonl，验收 exact-match>=0.6，基座 Qwen2.5-0.5B"
OFF_TOPIC = "今天天气怎么样"


def _new_conversation(root: Path, text: str) -> str:
    conversation, _ = chat.create(root, text[:20], text)
    return conversation.id


def _handle(root: Path, cid: str, text: str) -> None:
    handle_user_message(root, cid, text, backend=RuleChatBackend())


def _messages(root: Path, cid: str) -> list[dict[str, Any]]:
    return chat.messages_after(root, cid, 0)


def _assistant_texts(root: Path, cid: str) -> list[str]:
    return [
        str(message["content"]["text"])
        for message in _messages(root, cid)
        if message["role"] == "assistant"
    ]


def _approval_rows(root: Path, cid: str) -> list[dict[str, Any]]:
    connection = sqlite3.connect(chat.store_path(root))
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT * FROM approvals WHERE conversation_id = ?", (cid,)
        ).fetchall()
    finally:
        connection.close()
    return [dict(row) for row in rows]


# --- G-CHAT-001：空会话首条诉求 → clarifying 且含缺口问题 -----------------------


def test_g_chat_001_first_request_clarifies(workspace: Path) -> None:
    cid = _new_conversation(workspace, VAGUE)
    _handle(workspace, cid, VAGUE)  # 同步返回即满足 3 秒口径
    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "clarifying"
    replies = _assistant_texts(workspace, cid)
    assert replies, "至少一条 assistant 消息"
    reply = replies[0]
    assert "数据" in reply or "验收" in reply
    assert reply.count("？") <= 3  # 一次 ≤3 问（08 §2）
    # task.analyze 工具对成对落库，call_id 一致（09 §2）
    calls = [m for m in _messages(workspace, cid) if m["type"] == "tool_call"]
    results = [m for m in _messages(workspace, cid) if m["type"] == "tool_result"]
    assert calls and results
    assert calls[0]["content"]["call_id"] == results[0]["content"]["call_id"]
    assert calls[0]["content"]["name"] == "task.analyze"


def test_g_chat_001_clarify_rounds_fill_required_slots(workspace: Path) -> None:
    cid = _new_conversation(workspace, VAGUE)
    _handle(workspace, cid, VAGUE)
    _handle(workspace, cid, REQUIRED_THREE)
    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "clarifying"  # 必答三项已齐，还差约束/非目标
    reply = _assistant_texts(workspace, cid)[-1]
    assert "非目标" in reply


# --- REQ-M1-004：连续两轮未闭合 → escalate，状态停留 ---------------------------


def test_req_m1_004_two_rounds_open_escalate(workspace: Path) -> None:
    cid = _new_conversation(workspace, OFF_TOPIC)
    _handle(workspace, cid, OFF_TOPIC)
    assert chat.get_conversation(workspace, cid).state == "clarifying"  # 第一轮已入澄清
    _handle(workspace, cid, OFF_TOPIC)
    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "clarifying"  # 状态停留，不误推进
    reply = _assistant_texts(workspace, cid)[-1]
    assert "转人工" in reply


# --- 一次给全五项 → briefing（#2b）：yaml 落盘 + 卡片 + brief_json 同步 ---------


def test_req_m1_004_all_five_direct_to_briefing(workspace: Path) -> None:
    cid = _new_conversation(workspace, ALL_FIVE)
    _handle(workspace, cid, ALL_FIVE)
    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "briefing"
    brief_yaml = workspace / f"agent/chat/{cid}/brief-v1.yaml"
    assert brief_yaml.is_file()
    loaded = yaml.safe_load(brief_yaml.read_text(encoding="utf-8"))
    assert "~/data/qa_200.jsonl" in loaded["goal"]
    assert loaded["non_goals"] == ["多语言"]
    assert conversation.brief == loaded  # conversations.brief_json 同步
    rows = _approval_rows(workspace, cid)
    assert len(rows) == 1
    assert rows[0]["kind"] == "brief" and rows[0]["status"] == "pending"
    payload = json.loads(str(rows[0]["payload_json"]))
    assert payload["spec_ref"] == f"agent/chat/{cid}/brief-v1.yaml"


# --- confirm → approved：先编译校验再落审批（09 §8 #5） ------------------------


def test_req_m1_004_confirm_brief_to_approved(workspace: Path) -> None:
    cid = _new_conversation(workspace, ALL_FIVE)
    _handle(workspace, cid, ALL_FIVE)
    _handle(workspace, cid, "确认")
    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "approved"
    rows = _approval_rows(workspace, cid)
    assert rows[0]["status"] == "approved"
    # 编译对象 = 即将创建工程的 Spec 草稿映射（09 §8 #5 前置）：0 错才落 approved
    draft = draft_spec_mapping(conversation.brief or {}, extract_slots(ALL_FIVE))
    assert validate_mapping(draft) == []
    assert draft["metadata"]["goal"]  # R2'：goal 同步 metadata.goal
    assert draft["model"]["id"] == "Qwen2.5-0.5B"  # R2'：基座同步 model.id


def test_req_m1_004_confirm_invalid_brief_stays_briefing(workspace: Path) -> None:
    """简报损坏（goal 空）→ 编译失败：审批不落 approved、状态仍 briefing（G-CHAT-002）。"""
    cid = _new_conversation(workspace, ALL_FIVE)
    _handle(workspace, cid, ALL_FIVE)
    broken = {**(chat.get_conversation(workspace, cid).brief or {}), "goal": ""}
    chat.set_brief(workspace, cid, broken)
    brief_yaml = workspace / f"agent/chat/{cid}/brief-v1.yaml"
    brief_yaml.write_text(yaml.safe_dump(broken, allow_unicode=True), encoding="utf-8")
    _handle(workspace, cid, "确认")
    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "briefing"
    rows = _approval_rows(workspace, cid)
    assert rows[0]["status"] == "pending"
    assert "/task/brief/goal" in _assistant_texts(workspace, cid)[-1]


# --- 改需求：briefing→clarifying 且旧卡片撤销（09 §8 #4） ----------------------


def test_req_m1_004_revise_reopens_clarify_and_revokes_card(workspace: Path) -> None:
    cid = _new_conversation(workspace, ALL_FIVE)
    _handle(workspace, cid, ALL_FIVE)
    _handle(workspace, cid, "不对，基座换一个")
    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "clarifying"
    rows = _approval_rows(workspace, cid)
    assert rows[0]["status"] == "rejected"


def test_req_m1_004_revise_with_full_slots_reissues_card(workspace: Path) -> None:
    """briefing 态改参数但五项仍齐 → 重出简报：旧卡 rejected、新卡 pending。"""
    cid = _new_conversation(workspace, ALL_FIVE)
    _handle(workspace, cid, ALL_FIVE)
    _handle(workspace, cid, "验收改成 loss < 1.5")
    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "briefing"
    rows = _approval_rows(workspace, cid)
    statuses = sorted(row["status"] for row in rows)
    assert statuses == ["pending", "rejected"]
    loaded = yaml.safe_load(
        (workspace / f"agent/chat/{cid}/brief-v1.yaml").read_text(encoding="utf-8")
    )
    assert "loss < 1.5" in loaded["goal"]
    assert conversation.brief == loaded


def test_wave1_briefing_question_does_not_self_approve(workspace: Path) -> None:
    cid = _new_conversation(workspace, ALL_FIVE)
    _handle(workspace, cid, ALL_FIVE)
    _handle(workspace, cid, "这样可以确认吗？")
    assert chat.get_conversation(workspace, cid).state == "briefing"
    assert _approval_rows(workspace, cid)[0]["status"] == "pending"

    _handle(workspace, cid, "确认简报")
    assert chat.get_conversation(workspace, cid).state == "approved"
    assert _approval_rows(workspace, cid)[0]["status"] == "approved"


def test_wave1_plans_dir_state_save_and_resolve_source(workspace: Path, tmp_path: Path) -> None:
    import pytest

    from ftflow.agent import planner
    from ftflow.core.errors import EXIT_CONFIG, FtwError

    for bad_project in ("../etc", "BadName", "a/b"):
        with pytest.raises(FtwError) as caught:
            planner.plans_dir(workspace, bad_project)
        assert caught.value.code == EXIT_CONFIG

    cid = _new_conversation(workspace, ALL_FIVE)
    planner._save_planner_state(workspace, cid, {"slots": {"base_model": "Qwen2.5-0.5B"}})
    state_file = workspace / "agent" / "chat" / cid / planner.PLANNER_STATE_NAME
    assert json.loads(state_file.read_text(encoding="utf-8"))["slots"]["base_model"] == (
        "Qwen2.5-0.5B"
    )
    assert list(state_file.parent.glob(".*.tmp")) == []

    outside = tmp_path / "ext.jsonl"
    outside.write_text('{"a": 1}\n', encoding="utf-8")
    link = workspace / "data-link.jsonl"
    link.symlink_to(outside)
    for bad_path in ("data-link.jsonl", "../escape.jsonl", str(link)):
        with pytest.raises(FtwError) as src_err:
            planner._resolve_source(workspace, bad_path)
        assert src_err.value.code == EXIT_CONFIG

