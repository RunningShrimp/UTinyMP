"""ChatManager 与 chat.db：迁移审计、并发 seq、审批生命周期、游标补发与幂等初始化。

对照基准：docs/design/agent-workflow/09-contracts.md §1/§6/§8 与 ADR-0014。
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ftflow.core import chat
from ftflow.core.chat import ApprovalKind, ConversationStage
from ftflow.core.errors import (
    EXIT_APPROVAL_DECIDED,
    EXIT_CONFIG,
    EXIT_CONVERSATION_NOT_FOUND,
    EXIT_INVALID_STATE,
    FtwError,
)
from ftflow.core.workspace import init_workspace

# 从各自合法路径走到 from_state（09 §8 + ADR-0031）：每步各写一行事件。
PATH_TO_STATE: dict[str, list[str]] = {
    "drafting": [],
    "clarifying": ["clarifying"],
    "briefing": ["clarifying", "briefing"],
    "approved": ["clarifying", "briefing", "approved"],
    "staging": ["clarifying", "briefing", "approved", "staging"],
    "running": ["clarifying", "briefing", "approved", "staging", "running"],
    "done": ["clarifying", "briefing", "approved", "staging", "running", "done"],
    "failed": ["clarifying", "briefing", "approved", "staging", "running", "failed"],
}

BRIEF_PAYLOAD = {
    "brief": {
        "background": "客服工单人工分类慢",
        "goal": "exact-match ≥ 0.6",
        "non_goals": ["多语言"],
        "acceptance": [{"criterion": "exact-match", "how_to_verify": "≥0.6"}],
    },
    "project_name": None,
    "spec_ref": "agent/chat/conv-x/brief-v1.yaml",
}


def _walk(root: Path, cid: str, target: str) -> None:
    for step in PATH_TO_STATE[target]:
        chat.transition(root, cid, step, actor="planner", reason="走到测试起点")


def _table_count(root: Path, table: str, cid: str | None = None) -> int:
    connection = sqlite3.connect(chat.store_path(root))
    try:
        sql = f"SELECT COUNT(*) FROM {table}"
        params: tuple[str, ...] = ()
        if cid is not None:
            sql += " WHERE conversation_id = ?"
            params = (cid,)
        (total,) = connection.execute(sql, params).fetchone()
    finally:
        connection.close()
    return int(total)


def _seqs(root: Path, table: str, cid: str) -> list[int]:
    connection = sqlite3.connect(chat.store_path(root))
    try:
        rows = connection.execute(
            f"SELECT seq FROM {table} WHERE conversation_id = ? ORDER BY seq ASC", (cid,)
        ).fetchall()
    finally:
        connection.close()
    return [int(row[0]) for row in rows]


def _future_iso(minutes: int) -> str:
    return (datetime.now(UTC) + timedelta(minutes=minutes)).isoformat(timespec="seconds")


def test_cli_init_creates_chat_db(workspace: Path) -> None:
    assert (workspace / "state" / "chat.db").is_file()


def test_create_writes_conversation_message_and_first_event(workspace: Path) -> None:
    root = workspace
    user_input = "把客服工单分类从 Qwen2.5-0.5B 微调到 exact-match 0.6 以上"
    conv, message = chat.create(root, "", user_input)
    assert conv.id.startswith("conv-")
    assert (conv.state, conv.stage) == ("drafting", "clarify")
    assert conv.title == user_input[:40]  # 标题缺省截 40 字（09 §1）
    assert conv.project is None and conv.job_id is None
    assert message["seq"] == 1
    assert (message["role"], message["type"]) == ("user", "text")
    assert message["content"] == {"text": user_input}
    events = chat.events_after(root, conv.id, 0)
    assert [e["seq"] for e in events] == [1]
    assert events[0]["event"] == chat.EVENT_STATE_CHANGED
    assert (events[0]["from_state"], events[0]["to_state"]) == ("none", "drafting")
    assert events[0]["actor"] == "human"
    assert _seqs(root, "messages", conv.id) == [1]
    # 显式标题优先于截断
    named, _ = chat.create(root, "工单分类", user_input)
    assert named.title == "工单分类"


def test_create_rejects_blank_or_oversized_input_without_writing(workspace: Path) -> None:
    root = workspace
    with pytest.raises(FtwError):
        chat.create(root, "", "")
    with pytest.raises(FtwError):
        chat.create(root, "", "x" * 8001)  # 09 §2：text 1..8000
    assert _table_count(root, "conversations") == 0
    assert _table_count(root, "messages") == 0
    assert _table_count(root, "chat_events") == 0


def test_every_legal_transition_appends_exactly_one_event(workspace: Path) -> None:
    """09 §8 #2~#13 + ADR-0031 #14：每条合法迁移各 +1 行 chat_events，seq 连续无空洞。"""
    root = workspace
    for from_state, to_state in sorted(chat.LEGAL_TRANSITIONS):
        conv, _ = chat.create(root, "", f"迁移 {from_state}->{to_state}")
        _walk(root, conv.id, from_state)
        before = _seqs(root, "chat_events", conv.id)
        messages_before = _table_count(root, "messages", conv.id)
        chat.transition(root, conv.id, to_state, actor="planner", reason="测试迁移")
        after = _seqs(root, "chat_events", conv.id)
        assert len(after) == len(before) + 1
        assert after == list(range(1, len(after) + 1))
        # 迁移不写消息行（消息是调用方按各自行副作用落的，09 §8 副作用列）
        assert _table_count(root, "messages", conv.id) == messages_before
        tail = chat.events_after(root, conv.id, before[-1])
        assert len(tail) == 1
        assert tail[0]["event"] == chat.EVENT_STATE_CHANGED
        assert (tail[0]["from_state"], tail[0]["to_state"]) == (from_state, to_state)
        assert tail[0]["actor"] == "planner" and tail[0]["reason"] == "测试迁移"
        assert chat.get_conversation(root, conv.id).state == to_state


def test_illegal_transition_rejected_and_db_unchanged(workspace: Path) -> None:
    root = workspace
    conv, _ = chat.create(root, "", "非法迁移")
    events_before = _table_count(root, "chat_events", conv.id)
    messages_before = _table_count(root, "messages", conv.id)
    with pytest.raises(FtwError) as exc:
        chat.transition(root, conv.id, "running", reason="越级")
    assert exc.value.code == EXIT_INVALID_STATE
    assert "drafting" in exc.value.message and "running" in exc.value.message
    assert _table_count(root, "chat_events", conv.id) == events_before
    assert _table_count(root, "messages", conv.id) == messages_before
    assert chat.get_conversation(root, conv.id).state == "drafting"
    # done 仅允许边 #14（→ clarifying），done → running 拒绝；重开后保留历史 running → done 事件
    for step in ("clarifying", "briefing", "approved", "staging", "running", "done"):
        chat.transition(root, conv.id, step)
    with pytest.raises(FtwError) as done_exc:
        chat.transition(root, conv.id, "running")
    assert done_exc.value.code == EXIT_INVALID_STATE
    assert chat.get_conversation(root, conv.id).state == "done"
    chat.transition(root, conv.id, "clarifying", actor="human", reason="新迭代")
    assert chat.get_conversation(root, conv.id).state == "clarifying"
    assert any(
        (ev["from_state"], ev["to_state"]) == ("running", "done")
        for ev in chat.events_after(root, conv.id, 0)
    )
    # cancelled 终态无出边
    cancelled, _ = chat.create(root, "", "放弃会话")
    chat.transition(root, cancelled.id, "clarifying")
    chat.transition(root, cancelled.id, "cancelled")
    with pytest.raises(FtwError) as cancel_exc:
        chat.transition(root, cancelled.id, "clarifying")
    assert cancel_exc.value.code == EXIT_INVALID_STATE
    assert chat.get_conversation(root, cancelled.id).state == "cancelled"


def test_transition_carries_project_job_and_stage(workspace: Path) -> None:
    """09 §8 #6/#8：伴随迁移写 project/job_id/stage；参数 None 保留原值。"""
    root = workspace
    conv, _ = chat.create(root, "", "带副作用的迁移")
    _walk(root, conv.id, "approved")
    staged = chat.transition(
        root, conv.id, "staging", project="cls-addr", stage=ConversationStage.CODEGEN.value
    )
    assert (staged.project, staged.stage) == ("cls-addr", "codegen")
    running = chat.transition(
        root,
        conv.id,
        "running",
        job_id="job-20261112-100500-77c1",
        stage=ConversationStage.OPS.value,
        detail={"argv": ["ftflow", "train", "cls-addr"]},
    )
    assert (running.job_id, running.stage) == ("job-20261112-100500-77c1", "ops")
    events = chat.events_after(root, conv.id, 0)
    state_events = [e for e in events if e["event"] == chat.EVENT_STATE_CHANGED]
    assert state_events[-1]["detail"] == {"argv": ["ftflow", "train", "cls-addr"]}
    assert events[-1]["event"] == chat.EVENT_STAGE_ENTERED
    assert events[-1]["detail"] == {"from_stage": "codegen", "stage": "ops"}
    done = chat.transition(root, conv.id, "done", reason="Job succeeded")
    assert done.job_id == "job-20261112-100500-77c1" and done.project == "cls-addr"
    assert chat.events_after(root, conv.id, 0)[-1]["event"] == chat.EVENT_STATE_CHANGED
    assert chat.events_after(root, conv.id, 0)[-1]["detail"] is None


def test_missing_conversation_raises_code_30(workspace: Path) -> None:
    root = workspace
    ghost = "conv-20261112-100001-0a3f"
    with pytest.raises(FtwError) as got_exc:
        chat.get_conversation(root, ghost)
    assert got_exc.value.code == EXIT_CONVERSATION_NOT_FOUND
    with pytest.raises(FtwError) as append_exc:
        chat.append_message(root, ghost, "user", "text", {"text": "在吗"})
    assert append_exc.value.code == EXIT_CONVERSATION_NOT_FOUND
    with pytest.raises(FtwError) as trans_exc:
        chat.transition(root, ghost, "clarifying")
    assert trans_exc.value.code == EXIT_CONVERSATION_NOT_FOUND
    with pytest.raises(FtwError) as events_exc:
        chat.events_after(root, ghost, 0)
    assert events_exc.value.code == EXIT_CONVERSATION_NOT_FOUND


def test_append_message_round_trip_and_event(workspace: Path) -> None:
    root = workspace
    conv, _ = chat.create(root, "", "第一条")
    refs = ["reports/profile.json"]
    text = "还差两件事就能定简报：数据在哪？验收怎么算过？"
    message = chat.append_message(root, conv.id, "assistant", "text", {"text": text}, refs)
    assert message["seq"] == 2  # seq=1 是创建时的首条 user 消息
    stored = chat.messages_after(root, conv.id, 0)
    assert [m["seq"] for m in stored] == [1, 2]
    assert stored[1]["content"] == {"text": text}
    assert stored[1]["refs"] == refs and stored[1]["ts"] == message["ts"]
    events = chat.events_after(root, conv.id, 1)
    assert len(events) == 1
    assert events[0]["event"] == chat.EVENT_MESSAGE_APPENDED
    # 非迁移事件 from/to 填当前态（09 §6）；detail 即消息协议对象
    assert (events[0]["from_state"], events[0]["to_state"]) == ("drafting", "drafting")
    assert events[0]["detail"] == stored[1]


def test_append_message_rejects_bad_role_type_or_content(workspace: Path) -> None:
    root = workspace
    conv, _ = chat.create(root, "", "边界校验")
    messages_before = _table_count(root, "messages", conv.id)
    with pytest.raises(FtwError):
        chat.append_message(root, conv.id, "assistant", "nope", {"text": "x"})  # type 不在枚举
    with pytest.raises(FtwError):
        chat.append_message(root, conv.id, "assistant", "text", {"wrong": 1})  # content 不匹配
    with pytest.raises(FtwError):
        chat.append_message(root, conv.id, "robot", "text", {"text": "x"})  # role 不在枚举
    assert _table_count(root, "messages", conv.id) == messages_before
    assert _table_count(root, "chat_events", conv.id) == 1  # 只剩创建事件


def test_concurrent_appends_have_dense_unique_seqs(workspace: Path) -> None:
    """两线程各 append N 条：BEGIN IMMEDIATE 串行化写，seq 无重复无空洞（WAL）。"""
    root = workspace
    conv, _ = chat.create(root, "", "并发写入")
    per_thread = 25
    barrier = threading.Barrier(2)

    def worker() -> None:
        barrier.wait()
        for index in range(per_thread):
            chat.append_message(root, conv.id, "assistant", "text", {"text": f"m-{index}"})

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    stored = chat.messages_after(root, conv.id, 0)
    assert len(stored) == 1 + 2 * per_thread
    assert [m["seq"] for m in stored] == list(range(1, 2 + 2 * per_thread))
    assert stored[0]["role"] == "user"  # 创建时的首条消息仍在 seq=1
    events = chat.events_after(root, conv.id, 0)
    assert [e["seq"] for e in events] == list(range(1, 2 * per_thread + 2))
    appended = [e for e in events if e["event"] == chat.EVENT_MESSAGE_APPENDED]
    assert len(appended) == 2 * per_thread


def test_approval_lifecycle_approve_and_reject(workspace: Path) -> None:
    root = workspace
    conv, _ = chat.create(root, "", "简报审批")
    record = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.BRIEF.value,
        BRIEF_PAYLOAD,
        summary="简报已就绪：验收 exact-match≥0.6",
        expires_at=_future_iso(30),
        diff_ref="agent/chat/conv-x/brief-v1.yaml",
    )
    assert record.approval_id.startswith("apr-")
    assert record.status == "pending" and record.decided_at is None
    cards = [m for m in chat.messages_after(root, conv.id, 0) if m["type"] == "approval"]
    assert len(cards) == 1 and cards[0]["role"] == "approval"
    assert cards[0]["content"]["approval_id"] == record.approval_id
    assert cards[0]["refs"] == ["agent/chat/conv-x/brief-v1.yaml"]
    events = chat.events_after(root, conv.id, 0)
    assert events[-1]["event"] == chat.EVENT_APPROVAL_REQUESTED
    assert events[-1]["detail"]["content"]["approval_id"] == record.approval_id

    decided = chat.decide_approval(
        root, conv.id, record.approval_id, "approve", note="验收就按这个", decided_by="gui"
    )
    assert decided.status == "approved" and decided.decided_by == "gui"
    assert decided.decided_at is not None
    assert decided.payload["decision_note"] == "验收就按这个"
    assert chat.get_approval(root, conv.id, record.approval_id).status == "approved"
    with pytest.raises(FtwError) as decided_exc:
        chat.decide_approval(root, conv.id, record.approval_id, "reject")  # 二次决策
    assert decided_exc.value.code == EXIT_APPROVAL_DECIDED

    # reject 路径：pending → rejected
    second = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.COLLECT.value,
        {"sources": [], "reason": "体积未知"},
        summary="采集审批",
        expires_at=_future_iso(30),
    )
    rejected = chat.decide_approval(root, conv.id, second.approval_id, "reject")
    assert rejected.status == "rejected" and rejected.decided_by == "human"


def test_decide_missing_approval_raises_30(workspace: Path) -> None:
    root = workspace
    conv, _ = chat.create(root, "", "审批不存在")
    with pytest.raises(FtwError) as exc:
        chat.decide_approval(root, conv.id, "apr-00000000", "approve")
    assert exc.value.code == EXIT_CONVERSATION_NOT_FOUND


def test_expired_approval_decide_raises_32_and_marks_expired(workspace: Path) -> None:
    root = workspace
    conv, _ = chat.create(root, "", "过期审批")
    record = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.DEPLOY.value,
        {"project": "cls-addr", "target": "local"},
        summary="部署审批",
        expires_at=_future_iso(-1),
    )
    with pytest.raises(FtwError) as exc:
        chat.decide_approval(root, conv.id, record.approval_id, "approve")
    assert exc.value.code == EXIT_APPROVAL_DECIDED
    assert chat.get_approval(root, conv.id, record.approval_id).status == "expired"
    # 扫描接口同样置 expired，且不改会话状态（09 §8 配套规则）
    other = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.HEAL.value,
        {"job_id": "job-1", "findings": [], "plan": [], "reason": "OOM", "recovery_ref": "r"},
        summary="自愈审批",
        expires_at=_future_iso(-2),
    )
    assert chat.expire_approvals(root) == 1  # 上一张已在 decide 时置 expired
    assert chat.get_approval(root, conv.id, other.approval_id).status == "expired"
    assert chat.get_conversation(root, conv.id).state == "drafting"
    # 未过期的 pending 不受扫描影响
    live = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.SPLIT.value,
        {
            "version": "v001",
            "strategy": "random",
            "ratios": {"train": 0.8, "valid": 0.1, "test": 0.1},
        },
        summary="切分审批",
        expires_at=_future_iso(10),
    )
    chat.expire_approvals(root)
    assert chat.get_approval(root, conv.id, live.approval_id).status == "pending"


def test_unparseable_expiry_is_treated_as_expired(workspace: Path) -> None:
    """坏时间戳失败关闭：不能因为格式错误让审批永不过期。"""
    root = workspace
    conv, _ = chat.create(root, "", "坏过期时间")
    record = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.DEPLOY.value,
        {"project": "cls-addr", "target": "local"},
        summary="部署审批",
        expires_at="not-a-timestamp",
    )
    with pytest.raises(FtwError) as exc:
        chat.decide_approval(root, conv.id, record.approval_id, "approve")
    assert exc.value.code == EXIT_APPROVAL_DECIDED
    assert chat.get_approval(root, conv.id, record.approval_id).status == "expired"


def test_cursor_queries_return_only_newer_rows_ascending(workspace: Path) -> None:
    """SSE Last-Event-ID 补发语义：只回 seq > since 且升序（09 §6）。"""
    root = workspace
    conv, _ = chat.create(root, "", "游标补发")
    chat.transition(root, conv.id, "clarifying", reason="出缺口")  # 事件 seq=2
    chat.append_message(root, conv.id, "assistant", "text", {"text": "数据在哪？"})
    chat.transition(root, conv.id, "briefing", reason="必填五项齐")  # 事件 seq=4
    assert [e["seq"] for e in chat.events_after(root, conv.id, 0)] == [1, 2, 3, 4]
    assert [e["seq"] for e in chat.events_after(root, conv.id, 2)] == [3, 4]
    assert chat.events_after(root, conv.id, 4) == []
    assert [m["seq"] for m in chat.messages_after(root, conv.id, 0)] == [1, 2]
    assert [m["seq"] for m in chat.messages_after(root, conv.id, 1)] == [2]


def test_workspace_init_creates_chat_db_and_is_idempotent(tmp_path: Path) -> None:
    root, _ = init_workspace(tmp_path, "chatws")
    db = root / "state" / "chat.db"
    assert db.is_file()
    conv, _ = chat.create(root, "幂等", "第一次 init 后写入")

    init_workspace(root, "chatws", force=True)  # 二次 init：不重建、不清数据
    connection = sqlite3.connect(db)
    try:
        tables = {
            name
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        indexes = {
            name
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
            )
        }
        mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        connection.close()
    assert {"conversations", "messages", "approvals", "chat_events"} <= tables
    assert {
        "idx_messages_conv_seq",
        "idx_approvals_conv_status",
        "idx_chat_events_conv_seq",
        "idx_conversations_job_id",
        "idx_conversations_updated_at",
    } <= indexes
    assert mode == "wal"
    got = chat.get_conversation(root, conv.id)
    assert (got.title, got.state) == ("幂等", "drafting")
    assert [e["seq"] for e in chat.events_after(root, conv.id, 0)] == [1]


def test_list_conversations_foreign_keys_and_db_rebuild(tmp_path: Path) -> None:
    """ARCH-02 + PERF-07：list_conversations 只读查询、PRAGMA foreign_keys=ON 与删库重建。"""
    assert chat.list_conversations(tmp_path) == []
    assert not chat.store_path(tmp_path).exists()

    first, _ = chat.create(tmp_path, "会话一", "第一条输入")
    second, _ = chat.create(tmp_path, "会话二", "第二条输入")
    listed = chat.list_conversations(tmp_path, limit=10)
    assert {item.id for item in listed} == {first.id, second.id}
    assert len(chat.list_conversations(tmp_path, limit=1)) == 1

    # PRAGMA foreign_keys=ON 必须生效
    connection = chat.connect(tmp_path)
    try:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        connection.close()

    # 删库后自动重建
    chat.store_path(tmp_path).unlink()
    rebuilt, _ = chat.create(tmp_path, "重建", "删库后再创建")
    assert chat.get_conversation(tmp_path, rebuilt.id).title == "重建"


def test_latest_event_seq_empty_and_after_events(workspace: Path) -> None:
    root = workspace
    with pytest.raises(FtwError) as missing_exc:
        chat.latest_event_seq(root, "conv-20261112-100001-0a3f")
    assert missing_exc.value.code == EXIT_CONVERSATION_NOT_FOUND

    conv, _ = chat.create(root, "", "事件序号")
    assert chat.latest_event_seq(root, conv.id) == 1
    chat.transition(root, conv.id, "clarifying", reason="出缺口")
    chat.append_message(root, conv.id, "assistant", "text", {"text": "请补充信息"})
    assert chat.latest_event_seq(root, conv.id) == 3

    connection = sqlite3.connect(chat.store_path(root))
    try:
        connection.execute("DELETE FROM chat_events WHERE conversation_id = ?", (conv.id,))
        connection.commit()
    finally:
        connection.close()
    assert chat.latest_event_seq(root, conv.id) == 0


def test_decide_approval_atomic_payload_updates(workspace: Path) -> None:
    root = workspace
    conv, _ = chat.create(root, "", "审批原子合并")
    card = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.DEPLOY.value,
        {"project": "demo", "target": "local", "scope_key": "deploy:demo:local"},
        summary="部署审批",
        expires_at=_future_iso(30),
    )

    # 非法 JSON 载荷（NaN）回滚且保持 pending 与原 payload
    with pytest.raises(FtwError):
        chat.decide_approval(
            root, conv.id, card.approval_id, "approve", payload_updates={"bad": float("nan")}
        )
    still_pending = chat.get_approval(root, conv.id, card.approval_id)
    assert still_pending is not None and still_pending.status == "pending"
    assert still_pending.payload == {
        "project": "demo",
        "target": "local",
        "scope_key": "deploy:demo:local",
    }

    # 显式 note 覆盖 payload_updates 中的保留键 decision_note
    checks = [{"code": "REMOTE_PREFLIGHT", "ok": True, "message": "ok", "hint": ""}]
    decided = chat.decide_approval(
        root,
        conv.id,
        card.approval_id,
        "approve",
        note="真实备注",
        decided_by="gui",
        payload_updates={
            "target": "gpu198",
            "scope_key": "deploy:demo:gpu198",
            "preflight": checks,
            "decision_note": "不应覆盖",
        },
    )
    assert decided.status == "approved"
    assert decided.payload["target"] == "gpu198"
    assert decided.payload["scope_key"] == "deploy:demo:gpu198"
    assert decided.payload["preflight"] == checks
    assert decided.payload["decision_note"] == "真实备注"
    reloaded = chat.get_approval(root, conv.id, card.approval_id)
    assert reloaded is not None and reloaded.payload == decided.payload

    # 已批准 / 已拒绝 / 已过期卡片均抛 32 且 payload 不变
    with pytest.raises(FtwError) as approved_exc:
        chat.decide_approval(
            root, conv.id, card.approval_id, "approve", payload_updates={"target": "gpu999"}
        )
    assert approved_exc.value.code == EXIT_APPROVAL_DECIDED
    approved_after = chat.get_approval(root, conv.id, card.approval_id)
    assert approved_after is not None and approved_after.payload["target"] == "gpu198"

    spoof_card = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.DEPLOY.value,
        {"project": "demo", "target": "local"},
        summary="防伪造备注",
        expires_at=_future_iso(30),
    )
    rejected = chat.decide_approval(
        root, conv.id, spoof_card.approval_id, "reject", payload_updates={"decision_note": "伪造"}
    )
    assert rejected.status == "rejected"
    assert "decision_note" not in rejected.payload
    with pytest.raises(FtwError) as rejected_exc:
        chat.decide_approval(
            root, conv.id, spoof_card.approval_id, "approve", payload_updates={"target": "gpu2"}
        )
    assert rejected_exc.value.code == EXIT_APPROVAL_DECIDED
    rejected_after = chat.get_approval(root, conv.id, spoof_card.approval_id)
    assert rejected_after is not None and rejected_after.payload["target"] == "local"

    expired = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.DEPLOY.value,
        {"project": "demo", "target": "local"},
        summary="过期不改载荷",
        expires_at=_future_iso(-1),
    )
    with pytest.raises(FtwError) as expired_exc:
        chat.decide_approval(
            root, conv.id, expired.approval_id, "approve", payload_updates={"target": "gpu3"}
        )
    assert expired_exc.value.code == EXIT_APPROVAL_DECIDED
    expired_after = chat.get_approval(root, conv.id, expired.approval_id)
    assert expired_after is not None and expired_after.status == "expired"
    assert expired_after.payload["target"] == "local"


def test_workspace_new_project_target_option(workspace: Path) -> None:
    import yaml

    from ftflow.core.workspace import NewProjectOptions, new_project

    gpu_proj = new_project(
        workspace, "gpu-demo", "远端测试", None, options=NewProjectOptions(target=" gpu198 ")
    )
    gpu_spec = yaml.safe_load((gpu_proj / "project.yaml").read_text(encoding="utf-8"))
    assert gpu_spec["training"]["target"] == "gpu198"

    default_proj = new_project(
        workspace, "local-demo", "默认测试", None, options=NewProjectOptions(target="   ")
    )
    default_spec = yaml.safe_load((default_proj / "project.yaml").read_text(encoding="utf-8"))
    assert "target" not in default_spec["training"]

    none_proj = new_project(workspace, "none-demo", "缺省测试", None)
    none_spec = yaml.safe_load((none_proj / "project.yaml").read_text(encoding="utf-8"))
    assert "target" not in none_spec["training"]


def test_decide_approval_preserves_none_note_and_rejects_non_string_keys(
    workspace: Path,
) -> None:
    root = workspace
    conv, _ = chat.create(root, "", "保留空备注与非字符串键")
    initial_payload = {"project": "demo", "target": "local", "decision_note": None}
    card = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.DEPLOY.value,
        initial_payload,
        summary="空备注保护",
        expires_at=_future_iso(30),
    )

    with pytest.raises(FtwError) as bad_key_exc:
        chat.decide_approval(
            root,
            conv.id,
            card.approval_id,
            "approve",
            payload_updates={1: "bad"},  # type: ignore[dict-item]
        )
    assert bad_key_exc.value.code == EXIT_CONFIG
    still_pending = chat.get_approval(root, conv.id, card.approval_id)
    assert still_pending is not None and still_pending.status == "pending"
    assert still_pending.payload == initial_payload

    rejected = chat.decide_approval(
        root,
        conv.id,
        card.approval_id,
        "reject",
        payload_updates={"decision_note": "spoof"},
    )
    assert rejected.status == "rejected"
    assert "decision_note" in rejected.payload
    assert rejected.payload["decision_note"] is None
    reloaded = chat.get_approval(root, conv.id, card.approval_id)
    assert reloaded is not None
    assert "decision_note" in reloaded.payload
    assert reloaded.payload["decision_note"] is None


def test_conversation_snapshot_consistent_and_missing_cid(workspace: Path) -> None:
    root = workspace
    with pytest.raises(FtwError) as missing_exc:
        chat.conversation_snapshot(root, "conv-20261112-100001-0a3f")
    assert missing_exc.value.code == EXIT_CONVERSATION_NOT_FOUND

    conv, _ = chat.create(root, "快照", "首条消息")
    chat.append_message(root, conv.id, "assistant", "text", {"text": "第二条消息"})
    card = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.DEPLOY.value,
        {"project": "demo", "target": "local"},
        summary="部署卡",
        expires_at=_future_iso(30),
    )
    snap_conv, messages, approvals, latest_seq = chat.conversation_snapshot(root, conv.id, 1)
    assert snap_conv.id == conv.id
    assert [m["seq"] for m in messages] == [2, 3]
    assert [a.approval_id for a in approvals] == [card.approval_id]
    assert latest_seq == chat.latest_event_seq(root, conv.id)
    assert latest_seq >= 3


def test_chat_indexes_updated_at_listener_dedup_and_deploy_card_race(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = workspace
    conv, _ = chat.create(root, "活跃度", "首条消息")
    conn = chat.connect(root)
    try:
        indexes = {
            name
            for (name,) in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
            )
        }
        conn.execute(
            "UPDATE conversations SET updated_at = '2026-01-01T00:00:00+00:00' WHERE id = ?",
            (conv.id,),
        )
    finally:
        conn.close()
    assert "idx_approvals_status_expires" in indexes

    chat.append_message(root, conv.id, "assistant", "text", {"text": "回复"})
    assert chat.get_conversation(root, conv.id).updated_at != "2026-01-01T00:00:00+00:00"

    conn = chat.connect(root)
    conn.execute(
        "UPDATE conversations SET updated_at = '2026-01-02T00:00:00+00:00' WHERE id = ?",
        (conv.id,),
    )
    conn.close()
    card = chat.create_approval(
        root,
        conv.id,
        ApprovalKind.DEPLOY.value,
        {"project": "demo", "target": "local"},
        summary="部署卡",
        expires_at=_future_iso(30),
    )
    assert chat.get_conversation(root, conv.id).updated_at != "2026-01-02T00:00:00+00:00"

    conn = chat.connect(root)
    conn.execute(
        "UPDATE conversations SET updated_at = '2026-01-03T00:00:00+00:00' WHERE id = ?",
        (conv.id,),
    )
    conn.close()
    chat.decide_approval(root, conv.id, card.approval_id, "approve")
    assert chat.get_conversation(root, conv.id).updated_at != "2026-01-03T00:00:00+00:00"

    # Listener dedup
    def _dummy_listener(r: Path, c: str, j: str, s: str) -> None:
        return None

    before_len = len(chat._JOB_LISTENERS)
    chat.register_job_listener(_dummy_listener)
    chat.register_job_listener(_dummy_listener)
    try:
        assert len(chat._JOB_LISTENERS) == before_len + 1
    finally:
        chat._JOB_LISTENERS.remove(_dummy_listener)

    # Concurrent _create_deploy_card produces exactly one card
    barrier = threading.Barrier(2)
    monkeypatch.setattr(chat, "deploy_preflight_payload", lambda r, p: [])
    results: list[str] = []

    def _create() -> None:
        barrier.wait()
        rec = chat._create_deploy_card(root, conv.id, "demo-race")
        results.append(rec.approval_id)

    t1 = threading.Thread(target=_create)
    t2 = threading.Thread(target=_create)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert len(results) == 2 and results[0] == results[1]
    assert len(chat.list_approvals(root, conv.id, kind=ApprovalKind.DEPLOY.value)) == 2


def test_list_conversations_keyset_cursor_both_directions_and_invalid(workspace: Path) -> None:
    from ftflow.core import sqlite_store

    root = workspace
    created = [chat.create(root, f"c{idx}", f"诉求{idx}")[0] for idx in range(4)]
    ids_sorted = sorted(item.id for item in created)
    conn = chat.connect(root)
    try:
        # 前三条故意同秒 updated_at，验证 (updated_at, id) 复合游标无漏无重
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id IN (?, ?, ?)",
            ("2026-12-28T01:00:00+00:00", ids_sorted[0], ids_sorted[1], ids_sorted[2]),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            ("2026-12-28T02:00:00+00:00", ids_sorted[3]),
        )
    finally:
        conn.close()

    expected_desc = [ids_sorted[3], ids_sorted[2], ids_sorted[1], ids_sorted[0]]
    p1_desc = chat.list_conversations(root, limit=2, ascending=False)
    assert [c.id for c in p1_desc] == expected_desc[:2]
    cur_desc = sqlite_store.encode_cursor(
        {"updated_at": p1_desc[-1].updated_at, "id": p1_desc[-1].id}
    )
    p2_desc = chat.list_conversations(root, limit=2, ascending=False, cursor=cur_desc)
    assert [c.id for c in p2_desc] == expected_desc[2:]

    expected_asc = list(reversed(expected_desc))
    p1_asc = chat.list_conversations(root, limit=2, ascending=True)
    assert [c.id for c in p1_asc] == expected_asc[:2]
    cur_asc = sqlite_store.encode_cursor(
        {"updated_at": p1_asc[-1].updated_at, "id": p1_asc[-1].id}
    )
    p2_asc = chat.list_conversations(root, limit=2, ascending=True, cursor=cur_asc)
    assert [c.id for c in p2_asc] == expected_asc[2:]

    assert chat.count_conversations(root) == 4
    for bad_cursor in ("", "not-valid-cursor!", sqlite_store.encode_cursor({"id": "only-id"})):
        with pytest.raises(FtwError) as exc:
            chat.list_conversations(root, cursor=bad_cursor)
        assert exc.value.code == EXIT_CONFIG


def test_expire_approvals_bumps_updated_at(workspace: Path) -> None:
    """expire_approvals 仅推进受影响会话的 updated_at，不改会话状态。"""
    root = workspace
    affected, _ = chat.create(root, "过期审批", "首条消息")
    untouched, _ = chat.create(root, "未受影响", "首条消息")
    past = (datetime.now(UTC) - timedelta(minutes=5)).isoformat(timespec="seconds")
    for name in ("demo", "demo-2"):
        chat.create_approval(
            root,
            affected.id,
            ApprovalKind.DEPLOY.value,
            {"project": name, "target": "local"},
            summary=f"即将过期 {name}",
            expires_at=past,
        )
    chat.create_approval(
        root,
        untouched.id,
        ApprovalKind.DEPLOY.value,
        {"project": "demo-3", "target": "local"},
        summary="未过期",
        expires_at=_future_iso(30),
    )

    conn = chat.connect(root)
    try:
        conn.execute(
            "UPDATE conversations SET updated_at = '2026-01-01T00:00:00+00:00' WHERE id IN (?, ?)",
            (affected.id, untouched.id),
        )
    finally:
        conn.close()

    assert chat.expire_approvals(root) == 2
    affected_after = chat.get_conversation(root, affected.id)
    assert affected_after.updated_at != "2026-01-01T00:00:00+00:00"
    assert affected_after.state == "drafting"
    assert chat.get_conversation(root, untouched.id).updated_at == "2026-01-01T00:00:00+00:00"


def test_on_job_terminal_bumps_updated_at(workspace: Path) -> None:
    """on_job_terminal 首次写入 stage 消息时推进 updated_at；幂等重放不改 updated_at。"""
    root = workspace
    terminal, _ = chat.create(root, "终态回填", "首条消息")
    _walk(root, terminal.id, "running")
    job_id = "job-20261228-120000-aa01"
    chat.set_job(root, terminal.id, job_id)

    conn = chat.connect(root)
    try:
        conn.execute(
            "UPDATE conversations SET updated_at = '2026-01-02T00:00:00+00:00' WHERE id = ?",
            (terminal.id,),
        )
    finally:
        conn.close()

    assert chat.on_job_terminal(root, job_id, "succeeded", summary="done") is not None
    assert chat.get_conversation(root, terminal.id).updated_at != "2026-01-02T00:00:00+00:00"

    conn = chat.connect(root)
    try:
        conn.execute(
            "UPDATE conversations SET updated_at = '2026-01-03T00:00:00+00:00' WHERE id = ?",
            (terminal.id,),
        )
    finally:
        conn.close()

    assert chat.on_job_terminal(root, job_id, "succeeded", summary="done") is None
    assert chat.get_conversation(root, terminal.id).updated_at == "2026-01-03T00:00:00+00:00"

