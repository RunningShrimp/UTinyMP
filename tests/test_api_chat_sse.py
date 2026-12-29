"""会话 SSE 事件流（T-M1-15）：补发、增量、终态收流与心跳（G-CHAT-006 前三步）。

对照基准：docs/design/agent-workflow/09-contracts.md §6（帧格式 event:/id:/data:
与 Last-Event-ID 补发语义）。非终态流会一直增量轮询，所以除终态用 TestClient
自然收流外，其余直接驱动 `_stream_chat_events` 生成器（与 test_api_actions.py
的日志流测试同法），早退由 aclose 完成。
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api import routes_chat
from ftflow.api.app import create_app
from ftflow.core import chat
from ftflow.core.workspace import init_workspace

# 09 §6 的 state.changed data 字段表（合成口径的唯一断言处）。
STATE_CHANGED_KEYS = {"conversation_id", "seq", "from_state", "to_state", "stage", "actor", "at"}


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return tmp_path


def _frames(raw: str) -> list[tuple[str, int, dict[str, Any]]]:
    """SSE 文本 → [(event, id, data)]；帧以空行分隔，: 开头的注释帧跳过。"""
    frames: list[tuple[str, int, dict[str, Any]]] = []
    for block in raw.split("\n\n"):
        if not block.strip() or block.lstrip().startswith(":"):
            continue
        event: str | None = None
        frame_id: int | None = None
        data: dict[str, Any] | None = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("id: "):
                frame_id = int(line[len("id: "):])
            elif line.startswith("data: "):
                loaded = json.loads(line[len("data: "):])
                assert isinstance(loaded, dict)
                data = loaded
        assert event is not None and frame_id is not None and data is not None
        frames.append((event, frame_id, data))
    return frames


def _conversation_with_messages(root: Path) -> str:
    """一个带 1 条 user 消息 + 3 条 assistant 消息的会话（4 个事件的素材）。"""
    conversation, _ = chat.create(root, "工单分类", "把客服工单分类微调到 exact-match 0.6 以上")
    for index in range(3):
        chat.append_message(
            root, conversation.id, "assistant", "text", {"text": f"澄清回复 {index}"}
        )
    return conversation.id


def _conversation_to_done(root: Path) -> str:
    """沿 09 §8 合法迁移边走到 done（终态收流素材）。"""
    conversation, _ = chat.create(root, "工单分类", "把客服工单分类微调到 exact-match 0.6 以上")
    for step in ("clarifying", "briefing", "approved", "staging", "running", "done"):
        chat.transition(root, conversation.id, step, actor="planner", reason="测试直达")
    return conversation.id


def _collect_first_chunks(agen: Any, count: int) -> list[str]:
    async def collect() -> list[str]:
        chunks: list[str] = []
        try:
            for _ in range(count):
                chunks.append(await agen.__anext__())
        finally:
            await agen.aclose()
        return chunks

    return asyncio.run(collect())


# --- ① 连接收到 3 帧 chat.message.appended，data.seq 升序不重复 -----------------


def test_stream_replays_appended_frames_in_seq_order(workspace: Path) -> None:
    cid = _conversation_with_messages(workspace)
    chunks = _collect_first_chunks(routes_chat.stream_chat_events(workspace, cid, 0), 1)
    frames = _frames(chunks[0])  # 全量重放一次性补完：一个 chunk 装下全部历史帧
    appended = [data for name, _, data in frames if name == "chat.message.appended"]
    assert len(appended) == 3
    seqs = [data["seq"] for data in appended]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == 3
    # 帧 id（chat_events.seq）与消息 data.seq（messages.seq）是两个独立计数器，
    # 各自升序且不重复（09 §6 注意项）。
    ids = [frame_id for name, frame_id, _ in frames if name == "chat.message.appended"]
    assert ids == sorted(set(ids))
    # 消息帧的 data 是完整消息协议对象（09 §2）
    assert set(appended[0]) == {"seq", "role", "type", "content", "refs", "ts"}


# --- ② 带 Last-Event-ID 重连只补缺口，无重复 -----------------------------------


def test_stream_resumes_after_last_event_id_without_duplicates(workspace: Path) -> None:
    cid = _conversation_with_messages(workspace)
    chunks = _collect_first_chunks(routes_chat.stream_chat_events(workspace, cid, 0), 1)
    seen_ids = [frame_id for _, frame_id, _ in _frames(chunks[0])]
    cursor = 2  # 客户端已收到前两个事件（G-CHAT-006 断线场景代置）
    chunks = _collect_first_chunks(routes_chat.stream_chat_events(workspace, cid, cursor), 1)
    resumed_ids = [frame_id for _, frame_id, _ in _frames(chunks[0])]
    # 只补缺口：恰好是游标之后的那段，升序不重复、不与已收区间重叠
    assert resumed_ids == [frame_id for frame_id in seen_ids if frame_id > cursor]
    assert resumed_ids == sorted(set(resumed_ids))


# --- ③ 终态会话：终态帧发出即收流（连接关闭）+ 响应头三件套 ---------------------


def test_terminal_conversation_stream_closes(workspace: Path) -> None:
    cid = _conversation_to_done(workspace)
    client = TestClient(create_app(workspace))
    with client.stream("GET", f"/api/conversations/{cid}/events") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["cache-control"] == "no-store"
        assert resp.headers["x-accel-buffering"] == "no"
        body = "".join(resp.iter_text())  # 终态帧后生成器返回，iter_text 自然结束
    frames = _frames(body)
    assert frames, "终态会话应有事件帧"
    terminal = frames[-1]
    assert terminal[0] == "chat.state.changed"
    assert terminal[2]["to_state"] == "done"
    assert set(terminal[2]) == STATE_CHANGED_KEYS
    terminal_seq = terminal[1]
    # 游标越过终态帧的重连：无增量可补，立即收流
    with client.stream(
        "GET", f"/api/conversations/{cid}/events", headers={"Last-Event-ID": str(terminal_seq)}
    ) as resp:
        assert "".join(resp.iter_text()) == ""
    # ?last_event_id= 兜底：只补最后一帧缺口
    with client.stream(
        "GET", f"/api/conversations/{cid}/events?last_event_id={terminal_seq - 1}"
    ) as resp:
        gap = _frames("".join(resp.iter_text()))
    assert [frame_id for _, frame_id, _ in gap] == [terminal_seq]


# --- ④ 心跳：空闲超过间隔发 : ping 注释帧 ---------------------------------------


def test_stream_emits_ping_heartbeat(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module, "LOG_PING_SECONDS", 0.2)  # 心跳间隔可按模块常量缩紧
    cid = _conversation_with_messages(workspace)
    chunks = _collect_first_chunks(routes_chat.stream_chat_events(workspace, cid, 0), 2)
    assert _frames(chunks[0])  # 第一段是历史补发
    assert chunks[1] == ": ping\n\n"  # 空闲超过间隔后的心跳注释帧


# --- ⑤ 断线重连全链路（G-CHAT-006）：补缺口 → 升序无重复 → 补完转增量 -----------
# G-CHAT-006 原文的「断开 30 秒」是用户行为口径（人离开多久），服务端语义只有
# Last-Event-ID 游标；测试用 50ms 短间隔代置 30 秒，以游标补发语义等价覆盖。


def test_stream_reconnect_last_event_id_backfills_gap_then_resumes_increment(
    workspace: Path,
) -> None:
    cid = _conversation_with_messages(workspace)
    # 第一段连接：读完全量重放后客户端主动断开（aclose），记下已读最大帧 id
    chunks = _collect_first_chunks(routes_chat.stream_chat_events(workspace, cid, 0), 1)
    seen_ids = [frame_id for _, frame_id, _ in _frames(chunks[0])]
    assert seen_ids
    cursor = max(seen_ids)
    time.sleep(0.05)  # 断线间隔（代置原文的 30 秒，见节首注释）；期间服务端照常落事件
    chat.append_message(workspace, cid, "assistant", "text", {"text": "断线期间落库的消息"})

    async def reconnect() -> tuple[str, str]:
        agen = routes_chat.stream_chat_events(workspace, cid, cursor)
        try:
            gap_chunk = await agen.__anext__()
            # 补发已到位，此刻在连接存活期间再落一条 → 应从增量轮询收到（补完转增量）
            chat.append_message(
                workspace, cid, "assistant", "text", {"text": "重连后的增量消息"}
            )
            inc_chunk = await agen.__anext__()
            return gap_chunk, inc_chunk
        finally:
            await agen.aclose()

    gap_chunk, inc_chunk = asyncio.run(reconnect())
    gap_ids = [frame_id for _, frame_id, _ in _frames(gap_chunk)]
    assert gap_ids, "断线期间的事件应补发"
    assert gap_ids == sorted(set(gap_ids))  # 升序不重复
    assert all(frame_id > cursor for frame_id in gap_ids)  # 只补缺口：不与已收区间重叠
    assert len(gap_ids) == 1  # 断线期间只落了一条消息事件
    inc_frames = _frames(inc_chunk)
    inc_ids = [frame_id for _, frame_id, _ in inc_frames]
    assert inc_ids == sorted(set(inc_ids))
    assert all(frame_id > gap_ids[-1] for frame_id in inc_ids)  # 增量在补发游标之后
    appended = [data for name, _, data in inc_frames if name == "chat.message.appended"]
    assert [data["content"]["text"] for data in appended] == ["重连后的增量消息"]


# --- ⑥ 重开会话（done -> clarifying）：历史终态事件不得提前收流 ------------------


def test_reopened_conversation_replays_done_event_without_closing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.api import routes_chat

    monkeypatch.setattr(routes_chat, "LOG_PING_SECONDS", 0.2)
    cid = _conversation_to_done(workspace)
    chat.transition(workspace, cid, "clarifying", actor="human", reason="重开新回合")
    _, terminal, cursor = routes_chat._collect_chat_events(workspace, cid, 0)
    assert terminal is False
    assert cursor > 0
    chunks = _collect_first_chunks(routes_chat.stream_chat_events(workspace, cid, 0), 2)
    replayed = _frames(chunks[0])
    assert any(
        name == "chat.state.changed" and data["to_state"] == "done"
        for name, _, data in replayed
    )
    assert replayed[-1][0] == "chat.state.changed"
    assert replayed[-1][2]["to_state"] == "clarifying"
    assert chunks[1] == ": ping\n\n"


def test_sse_message_appended_scrubs_secrets(workspace: Path) -> None:
    from ftflow.api import routes_chat

    secret = "sk-aabbccddeeff00112233445566"
    conv, _ = chat.create(workspace, "SSE脱敏", "测试")
    cid = conv.id
    chat.append_message(workspace, cid, "assistant", "text", {"text": f"泄露测试 {secret}"})
    text, _, _ = routes_chat._collect_chat_events(workspace, cid, 0)
    assert secret not in text
    appended = [
        data for name, _, data in _frames(text) if name == "chat.message.appended"
    ]
    assert appended and "sk-" in appended[-1]["content"]["text"]


def test_stream_chat_events_stops_when_disconnected(workspace: Path) -> None:
    cid = _conversation_with_messages(workspace)

    class _DisconnectedReq:
        async def is_disconnected(self) -> bool:
            return True

    async def collect() -> list[str]:
        agen = routes_chat.stream_chat_events(
            workspace, cid, 0, request=_DisconnectedReq()  # type: ignore[arg-type]
        )
        try:
            return [chunk async for chunk in agen]
        finally:
            await agen.aclose()

    assert asyncio.run(collect()) == []


def test_api_conversations_keyset_cursor_pagination(workspace: Path) -> None:
    created = [chat.create(workspace, f"api-{idx}", f"诉求{idx}")[0] for idx in range(4)]
    ids_sorted = sorted(item.id for item in created)
    conn = chat.connect(workspace)
    try:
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

    client = TestClient(create_app(workspace))
    expected_desc = [ids_sorted[3], ids_sorted[2], ids_sorted[1], ids_sorted[0]]
    first = client.get("/api/conversations?limit=2&sort=-updated_at")
    assert first.status_code == 200
    body1 = first.json()
    assert body1["total"] == 4 and body1["count"] == 2 and body1["next_cursor"]
    assert [row["id"] for row in body1["conversations"]] == expected_desc[:2]

    second = client.get(
        f"/api/conversations?limit=2&sort=-updated_at&cursor={body1['next_cursor']}"
    )
    assert second.status_code == 200
    body2 = second.json()
    assert body2["total"] == 4 and body2["count"] == 2 and body2["next_cursor"] is None
    assert [row["id"] for row in body2["conversations"]] == expected_desc[2:]

    expected_asc = list(reversed(expected_desc))
    asc1 = client.get("/api/conversations?limit=2&sort=updated_at").json()
    asc2 = client.get(
        f"/api/conversations?limit=2&sort=updated_at&cursor={asc1['next_cursor']}"
    ).json()
    assert [row["id"] for row in asc1["conversations"]] == expected_asc[:2]
    assert [row["id"] for row in asc2["conversations"]] == expected_asc[2:]
    assert asc2["next_cursor"] is None

    bad = client.get("/api/conversations?cursor=not-valid-base64!")
    assert bad.status_code == 422
    assert "application/problem+json" in bad.headers["content-type"]
