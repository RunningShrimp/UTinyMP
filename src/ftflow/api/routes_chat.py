"""会话域子路由（T-M1-14/15）：五条冻结路由 + SSE 事件流。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ftflow.agent import planner
from ftflow.api.common import (
    API_PREFIX,
    CHAT_TERMINAL_STATES,
    CONVERSATION_SORT_FIELDS,
    DEFAULT_PAGE_SIZE,
    LOG_PING_SECONDS,
    LOG_POLL_SECONDS,
    MAX_PAGE_SIZE,
    AppContext,
    cap_bytes,
    decode_cursor,
    encode_cursor,
    idempotency_key,
    idempotent_lookup,
    problem_response,
    scrub,
    sse_frame,
    terminal_refs_for_planner,
)
from ftflow.core import chat, jobs
from ftflow.core.chat import (
    EVENT_APPROVAL_REQUESTED,
    EVENT_MESSAGE_APPENDED,
    EVENT_STAGE_ENTERED,
    EVENT_STATE_CHANGED,
)
from ftflow.core.errors import EXIT_CONVERSATION_NOT_FOUND, FtwError

# 会话列表扫描上限：core.chat.list_conversations 走 SQL LIMIT，此处给分页足够窗口。
MAX_CONVERSATIONS_SCAN = 1000


class ConversationCreateRequest(BaseModel):
    """新建会话（09 §5）：input 是首条用户诉求原文，title 可选。"""

    input: str = Field(min_length=1, max_length=8000)
    title: str | None = Field(default=None, max_length=80)


class ChatMessageRequest(BaseModel):
    """追加用户消息（09 §5）：content 长度与 09 §2 text 同源。"""

    content: str = Field(min_length=1, max_length=8000)


class ApprovalDecisionRequest(BaseModel):
    """审批决策（09 §3）：decision 只接受 approve/reject，note ≤500 字。"""

    decision: Literal["approve", "reject"]
    note: str | None = Field(default=None, max_length=500)


def _conversation_summary(conversation: chat.Conversation) -> dict[str, Any]:
    """列表摘要（T-M1-14）：七字段；brief 全文走详情接口。"""
    return {
        "id": conversation.id,
        "title": conversation.title,
        "state": conversation.state,
        "stage": conversation.stage,
        "project": conversation.project,
        "job_id": conversation.job_id,
        "updated_at": conversation.updated_at,
    }


def backfill_job_terminal(root: Path, conversation: chat.Conversation) -> None:
    """跨进程 Job 终态兜底：委托 planner.backfill_job_terminal + service.terminal_refs。"""
    planner.backfill_job_terminal(
        root, conversation, terminal_refs_fn=terminal_refs_for_planner
    )


def _chat_frame(event_name: str, seq: int, data: Mapping[str, Any]) -> str:
    """会话 SSE 帧（09 修订 #3）：event:/id:/data: 三行，id = chat_events.seq。"""
    return (
        f"event: {event_name}\nid: {seq}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )


def _event_frame_text(row: Mapping[str, Any], stage: str) -> str:
    """chat_events 行 → 一帧文本（09 §6 data 形状表）。"""
    name = str(row["event"])
    seq = int(row["seq"])
    detail = row.get("detail")
    if name in (EVENT_MESSAGE_APPENDED, EVENT_APPROVAL_REQUESTED) and isinstance(detail, dict):
        return _chat_frame(name, seq, detail)
    base: dict[str, Any] = {
        "conversation_id": str(row["conversation_id"]),
        "seq": seq,
        "from_state": str(row["from_state"]),
        "to_state": str(row["to_state"]),
        "stage": stage,
        "actor": str(row["actor"]),
        "at": str(row["at"]),
    }
    if name == EVENT_STAGE_ENTERED:
        event_stage = str(detail.get("stage") or stage) if isinstance(detail, dict) else stage
        base["stage"] = event_stage
        subset = ("conversation_id", "seq", "stage", "from_state", "to_state", "at")
        return _chat_frame(name, seq, {key: base[key] for key in subset})
    return _chat_frame(name, seq, base)


def _collect_chat_events(root: Path, cid: str, last_id: int) -> tuple[str, bool, int]:
    """读一批事件并合成帧文本；返回 (帧文本, 是否含终态帧, 新游标)。"""
    rows = chat.events_after(root, cid, last_id)
    if not rows:
        return "", False, last_id
    stage = chat.get_conversation(root, cid).stage
    text = "".join(_event_frame_text(row, stage) for row in rows)
    terminal = any(
        str(row["event"]) == EVENT_STATE_CHANGED
        and str(row["to_state"]) in CHAT_TERMINAL_STATES
        for row in rows
    )
    return text, terminal, int(rows[-1]["seq"])


async def stream_chat_events(root: Path, cid: str, last_id: int) -> AsyncIterator[str]:
    """会话事件流（T-M1-15）：先补历史 → 0.5s 增量 → 15s ping → 终态收流。"""
    last_ping = time.monotonic()
    while True:
        try:
            text, terminal, last_id = await asyncio.to_thread(
                _collect_chat_events, root, cid, last_id
            )
        except Exception as exc:  # 读取失败也要让前端看见，不能无声断流
            yield sse_frame({"type": "error", "message": scrub(root, str(exc))})
            return
        if text:
            yield text
            last_ping = time.monotonic()
            if terminal:
                return
            continue
        try:
            conversation = await asyncio.to_thread(chat.get_conversation, root, cid)
        except FtwError:
            return  # 会话已不存在：直接收流
        if conversation.state in CHAT_TERMINAL_STATES:
            return  # 游标越过终态帧的重连：会话已终态，无增量可等
        await asyncio.to_thread(backfill_job_terminal, root, conversation)
        if time.monotonic() - last_ping >= LOG_PING_SECONDS:
            yield ": ping\n\n"
            last_ping = time.monotonic()
        await asyncio.sleep(LOG_POLL_SECONDS)


def _resolve_chat_backend(ctx: AppContext) -> planner.ChatBackend:
    """显式注入优先；否则每回合按工作区设置热重载（空设置回退 env）。"""
    if ctx.chat_backend_explicit:
        return ctx.chat_backend
    return planner.build_backend_for_workspace(ctx.root)


def build_router(ctx: AppContext) -> APIRouter:
    """装配会话域五条冻结路由（docs/spec/modules/11-chat.md）。"""
    root = ctx.root
    router = APIRouter()

    def _scrub_text(text: str) -> str:
        return scrub(root, text)

    @router.post(f"{API_PREFIX}/conversations", status_code=201)
    def create_conversation(
        payload: ConversationCreateRequest, request: Request
    ) -> JSONResponse:
        """新建会话（09 §5 201）：落库后同请求跑首轮 planner，再返回。"""
        key = idempotency_key(request)
        scope = "chat:create"
        fingerprint = jobs.request_fingerprint(
            {"title": payload.title or "", "input": payload.input}
        )
        found, cid = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and cid is not None:
            conversation = chat.get_conversation(root, cid)
            message = chat.messages_after(root, cid, 0)[0]
            return JSONResponse(
                status_code=201,
                content={"conversation": conversation.to_dict(), "message": message},
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            conversation, message = chat.create(root, payload.title or "", payload.input)
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, conversation.id)
        planner.run_planner_turn(
            root,
            conversation.id,
            payload.input,
            backend=_resolve_chat_backend(ctx),
            executors=ctx.executors_map,
            scrub_fn=_scrub_text,
            reraise_ftw=False,
        )
        conversation = chat.get_conversation(root, conversation.id)
        return JSONResponse(
            status_code=201,
            content={"conversation": conversation.to_dict(), "message": message},
        )

    @router.get(f"{API_PREFIX}/conversations")
    def list_conversations(
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
        cursor: str | None = None,
        sort: str = "-updated_at",
    ) -> dict[str, Any]:
        """会话摘要列表（T-M1-14）：走 core.chat.list_conversations，cursor 分页。"""
        if sort not in CONVERSATION_SORT_FIELDS:
            raise HTTPException(status_code=400, detail=f"不支持的排序字段：{sort}")
        rows = chat.list_conversations(
            root, limit=MAX_CONVERSATIONS_SCAN, ascending=(sort == "updated_at")
        )
        ids = [item.id for item in rows]
        start = 0
        if cursor:
            anchor = decode_cursor(cursor)
            if anchor not in ids:
                raise HTTPException(status_code=400, detail="cursor 无效或已过期")
            start = ids.index(anchor) + 1
        window = rows[start : start + limit]
        summaries = cap_bytes([_conversation_summary(item) for item in window])
        more = len(summaries) < len(window) or start + len(window) < len(rows)
        next_cursor = encode_cursor(window[len(summaries) - 1].id) if summaries and more else None
        return {
            "conversations": summaries,
            "count": len(summaries),
            "total": len(rows),
            "next_cursor": next_cursor,
        }

    @router.get(f"{API_PREFIX}/conversations/{{cid}}")
    def conversation_detail(
        cid: str, since_seq: Annotated[int, Query(ge=0)] = 0
    ) -> dict[str, Any]:
        """会话详情（T-M1-14）：会话行 + since_seq 之后的消息协议对象 + 审批状态表。"""
        conversation = chat.get_conversation(root, cid)
        backfill_job_terminal(root, conversation)
        conversation = chat.get_conversation(root, cid)
        messages = cap_bytes(chat.messages_after(root, cid, since_seq))
        approvals = {
            record.approval_id: record.status for record in chat.list_approvals(root, cid)
        }
        return {
            "conversation": conversation.to_dict(),
            "messages": messages,
            "approvals": approvals,
        }

    @router.post(f"{API_PREFIX}/conversations/{{cid}}/messages", status_code=202)
    def post_conversation_message(
        cid: str, payload: ChatMessageRequest, request: Request
    ) -> JSONResponse:
        """用户消息（09 §5 202）：放行 FAILED→CLARIFYING，只拦 DONE/CANCELLED。"""
        conversation = chat.get_conversation(root, cid)
        chat.ensure_message_open(conversation)
        key = idempotency_key(request)
        scope = f"chat-msg:{cid}"
        fingerprint = jobs.request_fingerprint({"content": payload.content})
        found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and bound is not None:
            return JSONResponse(
                status_code=202,
                content={"accepted": True, "seq": int(bound), "replayed": True},
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            planner.run_planner_turn(
                root,
                cid,
                payload.content,
                backend=_resolve_chat_backend(ctx),
                executors=ctx.executors_map,
                scrub_fn=_scrub_text,
                reraise_ftw=False,
            )
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        seq = planner.user_message_seq(root, cid, payload.content)
        jobs.idempotency_bind(root, scope, key, str(seq))
        return JSONResponse(
            status_code=202,
            content={"accepted": True, "seq": seq, "replayed": False},
        )

    @router.post(f"{API_PREFIX}/conversations/{{cid}}/approvals/{{aid}}")
    def decide_conversation_approval(
        cid: str, aid: str, payload: ApprovalDecisionRequest, request: Request
    ) -> JSONResponse:
        """审批决策（09 §3 200）：GUI 标记 decided_by=gui，批准后同回合触发后续动作。"""
        chat.get_conversation(root, cid)
        record = chat.get_approval(root, cid, aid)
        if record is None:
            raise FtwError(
                f"审批不存在：{aid}",
                code=EXIT_CONVERSATION_NOT_FOUND,
                hint="核对卡片 id，或用 ftflow chat list 找会话",
            )
        key = idempotency_key(request)
        scope = f"approval:{aid}"
        fingerprint = jobs.request_fingerprint(
            {"decision": payload.decision, "note": payload.note}
        )
        found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and bound is not None:
            return JSONResponse(
                status_code=200,
                content={"approval_id": aid, "status": bound, "replayed": True},
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        if (
            payload.decision == "approve"
            and record.status == "pending"
            and record.kind == chat.ApprovalKind.BRIEF
        ):
            errors = planner.brief_compile_errors(root, cid, record)
            if errors:
                jobs.idempotency_release(root, scope, key)
                detail = "；".join(f"{error['loc']}: {error['message']}" for error in errors)
                return problem_response(request, 422, detail)
        try:
            decided = chat.decide_approval(
                root, cid, aid, payload.decision, note=payload.note, decided_by="gui"
            )
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, decided.status)
        planner.run_decision_consequences(
            root,
            cid,
            record,
            payload.decision,
            executors=ctx.executors_map,
            scrub_fn=_scrub_text,
        )
        return JSONResponse(
            status_code=200,
            content={"approval_id": aid, "status": decided.status, "replayed": False},
        )

    @router.get(f"{API_PREFIX}/conversations/{{cid}}/events")
    def conversation_events(
        cid: str, request: Request, last_event_id: Annotated[str, Query(pattern=r"^\d*$")] = ""
    ) -> StreamingResponse:
        """会话事件流（T-M1-15）：Last-Event-ID 头优先，其次 query 参数。"""
        conversation = chat.get_conversation(root, cid)
        backfill_job_terminal(root, conversation)
        header = request.headers.get("last-event-id", "").strip()
        raw = header or last_event_id.strip()
        try:
            last_id = int(raw) if raw else 0
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Last-Event-ID 必须是数字") from exc
        return StreamingResponse(
            stream_chat_events(root, cid, last_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return router
