"""会话域子路由（T-M1-14/15）：五条冻结路由 + SSE 事件流。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ftflow.agent import planner
from ftflow.agent.tools import EXEC_LIST_TARGETS, EXEC_PREFLIGHT_REMOTE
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
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    problem_response,
    scrub,
    scrub_obj,
    sse_frame,
    terminal_refs_for_planner,
)
from ftflow.api.routes_data import (
    ALLOWED_UPLOAD_EXTENSIONS,
    UPLOAD_ID_PATTERN,
    UPLOAD_META_FILE,
    UPLOAD_TTL_SECONDS,
    _effective_max_upload_bytes,
)
from ftflow.core import chat, importer, jobs, paths, settings
from ftflow.core.chat import (
    EVENT_APPROVAL_REQUESTED,
    EVENT_MESSAGE_APPENDED,
    EVENT_STAGE_ENTERED,
)
from ftflow.core.errors import (
    EXIT_CONVERSATION_NOT_FOUND,
    EXIT_INVALID_STATE,
    EXIT_PARSE,
    EXIT_PREFLIGHT,
    FtwError,
)

logger = logging.getLogger("ftflow.api.chat")

# 会话列表扫描上限：core.chat.list_conversations 走 SQL LIMIT，此处给分页足够窗口。
MAX_CONVERSATIONS_SCAN = 1000
MAX_UPLOAD_FILENAME_CHARS = 255
_CID_RE = re.compile(chat.CID_PATTERN, re.ASCII)
_LOCAL_TARGET: dict[str, Any] = {"alias": "local", "label": "本机", "kind": "local"}
_TRAIN_DEPLOY_ACTIONS = (None, "", "train")


class ConversationCreateRequest(BaseModel):
    """新建会话（09 §5）：input 是首条用户诉求原文，title 可选。"""

    input: str = Field(min_length=1, max_length=8000)
    title: str | None = Field(default=None, max_length=80)


class ChatMessageRequest(BaseModel):
    """追加用户消息（09 §5）：content 长度与 09 §2 text 同源。"""

    content: str = Field(min_length=1, max_length=8000)


class ApprovalDecisionRequest(BaseModel):
    """审批决策（09 §3）：decision 只接受 approve/reject，note ≤500 字，target 可选覆写。"""

    decision: Literal["approve", "reject"]
    note: str | None = Field(default=None, max_length=500)
    target: str | None = Field(default=None, max_length=64)


def _scrub_secrets_with_values(value: Any, extra: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return settings.scrub_secrets(value, extra)
    if isinstance(value, dict):
        return {key: _scrub_secrets_with_values(item, extra) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_secrets_with_values(item, extra) for item in value]
    return value


def _scrub_secrets_obj(root: Path, value: Any) -> Any:
    """递归擦除已知机密，保留工作区路径以便消息与证据展示。"""
    return _scrub_secrets_with_values(value, settings.secret_values_for_scrub(root))


def _public_target_entry(record: Mapping[str, Any], alias: str | None = None) -> dict[str, Any]:
    row = dict(record)
    row.pop("key", None)
    hw = row.get("hardware")
    if isinstance(hw, Mapping):
        hw_copy = dict(hw)
        hw_copy.pop("key", None)
        row["hardware"] = hw_copy
    if alias is not None:
        row["alias"] = alias
    return row


def _list_public_targets(root: Path, executors_map: Mapping[str, Any]) -> list[dict[str, Any]]:
    """枚举公开执行目标（local 置顶、去重、剥离 SSH key 与脱敏）。"""
    rows: list[dict[str, Any]] = [dict(_LOCAL_TARGET)]
    list_fn = executors_map.get(EXEC_LIST_TARGETS)
    if list_fn is None:
        return rows
    try:
        raw_targets = list_fn(root)
    except Exception as exc:
        logger.warning("枚举执行目标失败：%s", scrub(root, str(exc)))
        return rows
    if isinstance(raw_targets, Mapping):
        for alias, record in sorted(raw_targets.items()):
            alias_str = str(alias)
            if not isinstance(record, Mapping) or alias_str == "local":
                continue
            rows.append(_public_target_entry(record, alias=alias_str))
    elif isinstance(raw_targets, list):
        for record in raw_targets:
            if not isinstance(record, Mapping) or record.get("alias") == "local":
                continue
            rows.append(_public_target_entry(record))
    scrubbed: list[dict[str, Any]] = scrub_obj(root, rows)
    return scrubbed


def _validate_override_target(
    raw_target: str, root: Path, executors_map: Mapping[str, Any]
) -> str | None:
    """校验部署覆写目标：拒非法字符/越界/未登记别名。"""
    target = raw_target.strip()
    if (
        not target
        or target in {".", ".."}
        or ".." in target
        or "/" in target
        or "\\" in target
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in target)
        or not chat.TARGET_ALIAS_RE.fullmatch(target)
    ):
        return None
    allowed = {
        item["alias"]
        for item in _list_public_targets(root, executors_map)
        if isinstance(item.get("alias"), str)
    }
    return target if target in allowed else None


def _run_deploy_override_preflight(
    ctx: AppContext, project: str, target: str, request: Request
) -> tuple[list[dict[str, Any]] | None, JSONResponse | None]:
    """在批准落库前执行本机/远端预检；失败返回 Problem 响应且不写库。"""
    if target == "local":
        checks = chat.deploy_preflight_payload(ctx.root, project)
    else:
        preflight_fn = ctx.executors_map.get(EXEC_PREFLIGHT_REMOTE)
        if preflight_fn is None:
            return None, problem_response(request, 502, "未注册远端预检执行器")
        try:
            checks = list(preflight_fn(ctx.root, project, target))
        except FtwError as exc:
            return None, ftw_problem_response(ctx.root, request, exc)
    failed = [item for item in checks if isinstance(item, Mapping) and item.get("ok") is False]
    if failed:
        detail = "；".join(
            f"{item.get('code') or 'PREFLIGHT'}: {item.get('message') or '预检未通过'}"
            for item in failed
        )
        return None, problem_response(request, 422, scrub(ctx.root, detail), code=EXIT_PREFLIGHT)
    return checks, None


def _prepare_deploy_target_override(
    ctx: AppContext,
    cid: str,
    record: chat.ApprovalRecord,
    raw_target: str,
    request: Request,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    target = _validate_override_target(raw_target, ctx.root, ctx.executors_map)
    if target is None:
        return None, problem_response(request, 422, f"无效或未登记的训练目标：{raw_target}")
    conversation = chat.get_conversation(ctx.root, cid)
    project = str(record.payload.get("project") or conversation.project or "")
    if not paths.PROJECT_NAME_PATTERN.fullmatch(project):
        return None, problem_response(request, 422, f"审批卡关联的工程名不合法：{project or '空'}")
    checks, err = _run_deploy_override_preflight(ctx, project, target, request)
    if err is not None:
        return None, err
    return {
        "target": target,
        "scope_key": f"deploy:{project}:{target}",
        "preflight": checks,
    }, None


def _prepare_approval_updates(
    ctx: AppContext,
    cid: str,
    record: chat.ApprovalRecord,
    payload: ApprovalDecisionRequest,
    request: Request,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """审批落库前的校验与 payload 增量构造（brief 编译校验 / deploy 目标覆写预检）。"""
    if payload.decision != "approve" or record.status != "pending":
        return None, None
    if record.kind == chat.ApprovalKind.BRIEF:
        errors = planner.brief_compile_errors(ctx.root, cid, record)
        if errors:
            detail = "；".join(f"{error['loc']}: {error['message']}" for error in errors)
            return None, problem_response(request, 422, detail)
        return None, None
    if (
        record.kind == chat.ApprovalKind.DEPLOY
        and payload.target is not None
        and record.payload.get("action") in _TRAIN_DEPLOY_ACTIONS
    ):
        return _prepare_deploy_target_override(ctx, cid, record, payload.target, request)
    return None, None


def _cleanup_stale_chat_uploads(upload_root: Path) -> None:
    """清理超过 24 小时未确认的会话上传暂存目录（跳过符号链接与非 upl-* 目录）。"""
    if upload_root.is_symlink() or not upload_root.is_dir():
        return
    cutoff = time.time() - UPLOAD_TTL_SECONDS
    try:
        entries = list(upload_root.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.is_symlink() or not entry.is_dir() or not UPLOAD_ID_PATTERN.fullmatch(entry.name):
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def _validate_chat_upload_filename(request: Request) -> tuple[str, str]:
    """校验 X-Filename（原始与 unquote）：拒穿越/控制字符（400）与非法扩展名（422）。"""
    raw_full = request.headers.get("x-filename", "")
    raw_header = raw_full.strip()
    if not raw_header:
        raise HTTPException(status_code=400, detail="上传文件必须提供 X-Filename 请求头")
    decoded_full = unquote(raw_full)
    for text in (raw_full, decoded_full):
        if (
            ".." in text
            or "/" in text
            or "\\" in text
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)
        ):
            raise HTTPException(status_code=400, detail="X-Filename 包含非法字符")
    safe_name = Path(decoded_full.strip()).name
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="X-Filename 不合法")
    if len(safe_name) > MAX_UPLOAD_FILENAME_CHARS:
        raise HTTPException(
            status_code=400, detail="X-Filename 文件名过长（最多 255 个字符）"
        )
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"不支持的文件扩展名：{ext or '无后缀'}（仅支持 .jsonl / .json / .csv / .xlsx）",
        )
    return safe_name, ext


def _prepare_chat_upload_root(root: Path, cid: str) -> Path:
    """逐级校验会话上传目录无符号链接后执行过期清理（禁止在校验前 resolve）。"""
    agent_dir = root / "agent"
    chat_dir = agent_dir / "chat"
    cid_dir = chat_dir / cid
    upload_root = cid_dir / "uploads"
    for path in (agent_dir, chat_dir, cid_dir, upload_root):
        paths.assert_no_symlink_chain(path, root)
    _cleanup_stale_chat_uploads(upload_root)
    return upload_root


async def _stream_upload_to_file(
    request: Request, staging_dir: Path, dest_path: Path, max_bytes: int
) -> tuple[int, JSONResponse | None]:
    """流式落盘上传字节流：超限返 413、空体返 422，任何失败均清理 staging_dir。"""
    staging_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    try:
        with dest_path.open("wb") as handle:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    handle.close()
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    return total_bytes, problem_response(
                        request, 413, f"上传文件超过上限（{max_bytes} 字节）"
                    )
                handle.write(chunk)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    if total_bytes == 0:
        shutil.rmtree(staging_dir, ignore_errors=True)
        return 0, problem_response(request, 422, "上传文件不能为空", code=EXIT_PARSE)
    return total_bytes, None


async def _finalize_chat_upload(
    root: Path,
    staging_dir: Path,
    dest_path: Path,
    safe_name: str,
    request: Request,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """预览上传数据并写 meta.json；任何异常均删除 staging_dir。"""
    try:
        preview = await asyncio.to_thread(importer.preview_upload, dest_path)
        (staging_dir / UPLOAD_META_FILE).write_text(
            json.dumps({"filename": safe_name}, ensure_ascii=False), encoding="utf-8"
        )
    except FtwError as exc:
        shutil.rmtree(staging_dir, ignore_errors=True)
        return None, ftw_problem_response(root, request, exc)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return preview, None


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


def _event_frame_text(
    root: Path,
    row: Mapping[str, Any],
    stage: str,
    *,
    secret_values: tuple[str, ...] | None = None,
) -> str:
    """chat_events 行 → 一帧文本（09 §6 data 形状表）。"""
    name = str(row["event"])
    seq = int(row["seq"])
    detail = row.get("detail")
    if name in (EVENT_MESSAGE_APPENDED, EVENT_APPROVAL_REQUESTED) and isinstance(detail, dict):
        scrubbed_detail = (
            _scrub_secrets_obj(root, detail)
            if secret_values is None
            else _scrub_secrets_with_values(detail, secret_values)
        )
        return _chat_frame(name, seq, scrubbed_detail)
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
    """读一批事件并合成帧文本；返回 (帧文本, 当前会话是否终态, 新游标)。"""
    rows = chat.events_after(root, cid, last_id)
    if not rows:
        return "", False, last_id
    conversation = chat.get_conversation(root, cid)
    secret_values = settings.secret_values_for_scrub(root)
    text = "".join(
        _event_frame_text(root, row, conversation.stage, secret_values=secret_values)
        for row in rows
    )
    terminal = conversation.state in CHAT_TERMINAL_STATES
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
        """会话详情（T-M1-14）：会话行 + 消息 + 审批状态/详情 + 公开目标 + 最新事件游标。"""
        conversation = chat.get_conversation(root, cid)
        backfill_job_terminal(root, conversation)
        conversation, raw_messages, approval_records, latest_seq = chat.conversation_snapshot(
            root, cid, since_seq
        )
        messages = cap_bytes(_scrub_secrets_obj(root, raw_messages))
        approvals = {record.approval_id: record.status for record in approval_records}
        approval_details = {
            record.approval_id: scrub_obj(root, record.model_dump(mode="json"))
            for record in approval_records
        }
        return {
            "conversation": conversation.to_dict(),
            "messages": messages,
            "approvals": approvals,
            "approval_details": approval_details,
            "targets": _list_public_targets(root, ctx.executors_map),
            "last_event_seq": latest_seq,
        }

    @router.post(f"{API_PREFIX}/conversations/{{cid}}/messages", status_code=202)
    def post_conversation_message(
        cid: str, payload: ChatMessageRequest, request: Request
    ) -> JSONResponse:
        """用户消息（09 §5 202）：放行 DONE/FAILED，只拦 CANCELLED。"""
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
            {"decision": payload.decision, "note": payload.note, "target": payload.target}
        )
        found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
        if found and bound is not None:
            return JSONResponse(
                status_code=200,
                content={"approval_id": aid, "status": bound, "replayed": True},
            )
        if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
            return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
        try:
            updates, err = _prepare_approval_updates(ctx, cid, record, payload, request)
            if err is not None:
                jobs.idempotency_release(root, scope, key)
                return err
            decided = chat.decide_approval(
                root, cid, aid, payload.decision,
                note=payload.note, decided_by="gui", payload_updates=updates,
            )
        except BaseException:
            jobs.idempotency_release(root, scope, key)
            raise
        jobs.idempotency_bind(root, scope, key, decided.status)
        planner.run_decision_consequences(
            root, cid, decided, payload.decision,
            executors=ctx.executors_map, scrub_fn=_scrub_text,
        )
        return JSONResponse(
            status_code=200,
            content={"approval_id": aid, "status": decided.status, "replayed": False},
        )

    @router.post(f"{API_PREFIX}/conversations/{{cid}}/uploads", status_code=201)
    async def upload_conversation_data(cid: str, request: Request) -> JSONResponse:
        """建工程前会话级原始流式上传（零新依赖，免 Idempotency-Key）。"""
        if not _CID_RE.fullmatch(cid):
            return problem_response(request, 400, f"会话 ID 不合法：{cid}")
        conversation = chat.get_conversation(root, cid)
        if conversation.state == chat.ConversationState.CANCELLED.value:
            return problem_response(
                request, 409, "会话已取消，不能上传数据", code=EXIT_INVALID_STATE
            )
        safe_name, ext = _validate_chat_upload_filename(request)
        try:
            upload_root = _prepare_chat_upload_root(root, cid)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        max_bytes = _effective_max_upload_bytes(request)
        content_length = request.headers.get("content-length", "").strip()
        if (
            content_length.isascii()
            and content_length.isdigit()
            and int(content_length) > max_bytes
        ):
            return problem_response(request, 413, f"上传文件超过上限（{max_bytes} 字节）")
        upload_id = f"upl-{uuid.uuid4().hex[:12]}"
        staging_dir = upload_root / upload_id
        dest_path = staging_dir / f"source{ext}"
        try:
            paths.assert_no_symlink_chain(staging_dir, root)
            paths.assert_no_symlink_chain(dest_path, root)
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        total_bytes, stream_err = await _stream_upload_to_file(
            request, staging_dir, dest_path, max_bytes
        )
        if stream_err is not None:
            return stream_err
        preview, fin_err = await _finalize_chat_upload(
            root, staging_dir, dest_path, safe_name, request
        )
        if fin_err is not None:
            return fin_err
        body = {
            "upload_id": upload_id,
            "staging_path": f"agent/chat/{cid}/uploads/{upload_id}/source{ext}",
            "filename": safe_name,
            "size_bytes": total_bytes,
            "preview": preview,
        }
        return JSONResponse(status_code=201, content=scrub_obj(root, body))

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
