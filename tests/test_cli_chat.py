"""ftflow chat CLI（T-M1-16，REQ-M1-006）：REPL、send、list、信封与退出码。

对照基准：docs/design/agent-workflow/09-contracts.md §5/§7（数据源口径与
30/31/32 码）、docs/design/agent-workflow/01-conversation.md §5 CLI 段。
夹具与调用方式同 tests/test_cli.py（直接调 main()）；REPL 用 StringIO 喂 stdin。
briefing 会话造卡路径同 tests/test_api_chat.py::_to_briefing（迁移边代置）。
"""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ftflow.cli.main import main
from ftflow.core import chat, jobs, runner

REPO_ROOT = Path(__file__).resolve().parents[1]

VALID_BRIEF: dict[str, Any] = {
    "background": "客服工单分类",
    "goal": "用 raw.jsonl 微调 Qwen2.5-0.5B，验收 loss<2.0",
    "non_goals": ["不做多语言"],
    "acceptance": [{"criterion": "eval loss < 2.0", "how_to_verify": "看 summary.json"}],
}


def _to_briefing_with_card(
    root: Path, brief: dict[str, Any], slots: dict[str, Any] | None = None
) -> tuple[str, chat.ApprovalRecord]:
    """直造 briefing 会话 + pending brief 卡（09 §8 #2→#3 迁移边代置，同 test_api_chat）。"""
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


def _repl(
    monkeypatch: pytest.MonkeyPatch, lines: list[str], cid: str | None = None
) -> int:
    """喂 stdin 跑一次 REPL（逐行读 sys.stdin），返回退出码。"""
    argv = ["chat"]
    if cid:
        argv += ["--cid", cid]
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(line + "\n" for line in lines)))
    return main(argv)


def _latest_conversation(root: Path) -> sqlite3.Row:
    connection = sqlite3.connect(chat.store_path(root))
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute(
            "SELECT * FROM conversations ORDER BY created_at DESC, id DESC LIMIT 1"
        ).fetchone()
    finally:
        connection.close()


# --- ① send：首条与非交互补发 → 退出码 0，信封 data 含 seq 与 state=clarifying --


def test_req_m1_006_chat_send_json_exit0(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """验收①：chat send（--new 首条消息）退出码 0，data 含 seq。"""
    assert main(["--json", "chat", "send", "--new", "数据在 raw.jsonl，帮我微调一个模型"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["code"] == 0
    data = payload["data"]
    assert isinstance(data["seq"], int) and data["seq"] >= 1
    assert data["state"] == "clarifying"
    assert isinstance(data["replies"], list) and data["replies"]  # 本轮有 assistant 回复


def test_req_m1_006_send_existing_cid_json_seq_state(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    conversation, _ = chat.create(workspace, "工单分类", "把客服工单分类微调")
    cid = conversation.id
    capsys.readouterr()
    assert main(["--json", "chat", "send", cid, "数据在 raw.jsonl"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["code"] == 0
    assert payload["data"]["state"] == "clarifying"
    assert payload["data"]["seq"] >= 1


def test_req_m1_006_send_missing_cid_exit_30(workspace: Path) -> None:
    """验收：会话不存在退 30。"""
    assert main(["chat", "send", "conv-not-exist", "hello"]) == 30


def test_req_m1_006_send_missing_cid_json_envelope(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--json", "chat", "send", "conv-not-exist", "hello"]) == 30
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["code"] == 30
    assert "会话不存在" in payload["message"]


# --- ② REPL：/approve 落 approved；编译失败保 pending；重复决策打 32 -------------


def test_req_m1_006_repl_approve_card_approved(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """验收②：REPL 输入流模拟 /approve → approvals.status=approved。

    slots 的 data_path 指向不存在的文件：批准后的 staging 链在导入步失败并按
    09 §8 #7 回 briefing（不起真实构建进程），卡片状态不受影响仍为 approved。
    """
    cid, card = _to_briefing_with_card(
        workspace,
        VALID_BRIEF,
        slots={"data_path": "datasets/source/missing.jsonl", "base_model": "Qwen2.5-0.5B"},
    )
    lines = ["/state", f"/approve {card.approval_id} 验收就按这个", "/quit"]
    assert _repl(monkeypatch, lines, cid) == 0
    out = capsys.readouterr().out
    assert "/approve <aid> [note]" in out  # 进入即打印帮助
    assert card.approval_id in out  # /state 列出待审批卡片
    decided = chat.get_approval(workspace, cid, card.approval_id)
    assert decided.status == "approved"
    assert decided.decided_by == "cli"
    assert decided.payload.get("decision_note") == "验收就按这个"
    row = sqlite3.connect(chat.store_path(workspace)).execute(
        "SELECT status FROM approvals WHERE id = ?", (card.approval_id,)
    ).fetchone()
    assert row is not None and row[0] == "approved"


def test_req_m1_006_repl_approve_compile_fail_keeps_pending(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """G-CHAT-002 CLI 侧：缺 goal 的简报卡 approve → 打印 loc，卡片保持 pending。"""
    cid, card = _to_briefing_with_card(
        workspace, {key: value for key, value in VALID_BRIEF.items() if key != "goal"}
    )
    assert _repl(monkeypatch, [f"/approve {card.approval_id}", "/quit"], cid) == 0
    out = capsys.readouterr().out
    assert "/task/brief/goal" in out
    assert "保持 pending" in out
    assert chat.get_approval(workspace, cid, card.approval_id).status == "pending"
    assert chat.get_conversation(workspace, cid).state == "briefing"  # 状态不变


def test_chat_decide_compile_fail_raises_nonzero(workspace: Path) -> None:
    """CLI _chat_decide 在简报编译失败时抛非零 FtwError（与 API 422 一致）。"""
    from ftflow.cli import main as cli_module
    from ftflow.core.errors import EXIT_CONFIG, FtwError

    cid, card = _to_briefing_with_card(
        workspace, {key: value for key, value in VALID_BRIEF.items() if key != "goal"}
    )
    with pytest.raises(FtwError) as caught:
        cli_module._chat_decide(
            workspace, cid, card.approval_id, "approve", None, {"root": workspace}
        )
    assert caught.value.code == EXIT_CONFIG
    assert "/task/brief/goal" in caught.value.message
    assert chat.get_approval(workspace, cid, card.approval_id).status == "pending"


def test_req_m1_006_repl_approve_twice_prints_32(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """已决卡片再 approve：打印码 32 提示（含 hint），REPL 不退出。"""
    cid, card = _to_briefing_with_card(workspace, VALID_BRIEF, slots={})
    chat.decide_approval(workspace, cid, card.approval_id, "approve")
    assert _repl(monkeypatch, [f"/approve {card.approval_id}", "/quit"], cid) == 0
    out = capsys.readouterr().out
    assert "错误 32" in out
    assert "提示" in out  # 人读模式打印 hint


def test_req_m1_006_repl_first_input_creates_conversation(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """无 --cid 时首行非命令输入新建会话并跑首回合（drafting→clarifying）。"""
    assert _repl(monkeypatch, ["数据在 raw.jsonl，帮我微调", "/quit"]) == 0
    out = capsys.readouterr().out
    assert "已创建会话" in out
    row = _latest_conversation(workspace)
    assert row is not None and row["state"] == "clarifying"


def test_req_m1_006_repl_stop_creates_pending_stop_card(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """/stop 走 planner 停止入口：running 会话出 pending 停止卡（L3，未批不执行）。"""
    conversation, _ = chat.create(workspace, "在跑会话", "把客服工单分类微调")
    cid = conversation.id
    for step in ("clarifying", "briefing", "approved", "staging", "running"):
        chat.transition(workspace, cid, step, actor="planner", reason="测试直达")
    jobs.create_job(workspace, "job-stop-1", "demo", runner.KIND_TRAIN, "cmd", "state/logs/x.log")
    jobs.mark_running(workspace, "job-stop-1")
    chat.set_job(workspace, cid, "job-stop-1")
    assert _repl(monkeypatch, ["/stop", "/quit"], cid) == 0
    out = capsys.readouterr().out
    assert "停止卡片" in out
    pending = chat.list_approvals(workspace, cid, kind="deploy", status="pending")
    assert len(pending) == 1
    assert pending[0].payload.get("action") == "stop"
    assert pending[0].payload.get("job_id") == "job-stop-1"
    assert chat.get_conversation(workspace, cid).state == "running"  # 未批不迁移


def test_req_m1_006_repl_state_shows_pending_cards(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """/state 打印 state/stage 与待审批卡片清单（含卡片摘要）。"""
    cid, card = _to_briefing_with_card(workspace, VALID_BRIEF, slots={})
    assert _repl(monkeypatch, ["/state", "/quit"], cid) == 0
    out = capsys.readouterr().out
    assert "state=briefing" in out
    assert "stage=clarify" in out
    assert card.approval_id in out
    assert "测试简报卡片" in out


# --- ③ chat list：同源口径直读 core，--json 摘要七字段 -------------------------


def test_req_m1_006_chat_list_json_contains_created_id(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """验收：chat list --json 输出含刚建会话 id（GET /api/conversations 同口径摘要）。"""
    conversation, _ = chat.create(workspace, "工单分类", "把客服工单分类微调")
    capsys.readouterr()
    assert main(["--json", "chat", "list"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["code"] == 0
    assert conversation.id in [row["id"] for row in payload["data"]]
    assert set(payload["data"][0]) == {
        "id", "title", "state", "stage", "project", "job_id", "updated_at",
    }


def test_req_m1_006_chat_list_empty_and_limit(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["chat", "list"]) == 0
    assert "还没有会话" in capsys.readouterr().out
    for index in range(3):
        chat.create(workspace, f"会话{index}", f"诉求{index}")
    capsys.readouterr()
    assert main(["--json", "chat", "list", "--limit", "2"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["data"]) == 2  # 默认排序最近更新在前


# --- ④ 分层门禁：cli 不 import fastapi ----------------------------------------


def test_req_m1_006_cli_no_fastapi() -> None:
    """验收③：grep -rn "fastapi" src/ftflow/cli/ 为空。"""
    result = subprocess.run(
        ["grep", "-rn", "fastapi", "src/ftflow/cli/"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1  # grep 无命中
    assert result.stdout == ""


# --- ⑤ REPL 收尾与错误信封 ----------------------------------------------------


def test_req_m1_006_repl_missing_cid_exit_30(workspace: Path) -> None:
    assert main(["chat", "--cid", "conv-not-exist"]) == 30


def test_req_m1_006_repl_prints_help_and_recent_on_entry(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation, _ = chat.create(workspace, "空行会话", "把客服工单分类微调")
    assert _repl(monkeypatch, ["", "   ", "/quit"], conversation.id) == 0
    out = capsys.readouterr().out
    assert "内建命令" in out  # 进入即打印帮助
    assert conversation.id in out  # 进入即打印最近会话列表（id/title/state）
    assert conversation.title in out


def test_req_m1_006_repl_json_rejected(workspace: Path) -> None:
    """REPL 是连续输出装不进一个信封：--json + 交互 REPL 拒绝（EXIT_CONFIG=2）。"""
    assert main(["--json", "chat"]) == 2


def test_req_m1_006_repl_builtin_without_conversation_continues(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """没会话时内建命令打印提示并继续 REPL，不退出。"""
    assert _repl(monkeypatch, ["/state", "/approve apr-x", "/quit"]) == 0
    out = capsys.readouterr().out
    assert out.count("当前还没有会话") == 2


def test_req_m1_006_send_reject_note_records_decision_note(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """/reject 走同一决策口：rejected + 备注并入 payload，状态回 clarifying。"""
    cid, card = _to_briefing_with_card(workspace, VALID_BRIEF, slots={})
    assert _repl(monkeypatch, [f"/reject {card.approval_id} 验收标准要改", "/quit"], cid) == 0
    decided = chat.get_approval(workspace, cid, card.approval_id)
    assert decided.status == "rejected"
    assert decided.payload.get("decision_note") == "验收标准要改"
    assert chat.get_conversation(workspace, cid).state == "clarifying"  # 09 §8 #4
