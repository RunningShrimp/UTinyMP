"""ftflow CLI 会话域（chat）：REPL、非交互 send、list 与审批决策。

编排全部委托 core.chat 与 agent.planner 公共 API（ARCH-03 / EXT-09），
不经 HTTP 层、不直连 SQLite、不调用跨模块私有符号。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ftflow.agent import planner, tools
from ftflow.core import chat, hardware, jobs
from ftflow.core.errors import EXIT_CONFIG, EXIT_CONVERSATION_NOT_FOUND, EXIT_OK, FtwError
from ftflow.deploy import dispatch, orchestrate, remote
from ftflow.supervisor import service

if TYPE_CHECKING:
    from .main import CliContext

# 会话域（09 §5）：REPL 进入时的最近会话预览条数。
CHAT_REPL_PREVIEW = 5
_CHAT_JOB_LISTENER_REGISTERED = False

CHAT_HELP_LINES = (
    "内建命令：/state 看状态与待审批卡片；/approve <aid> [note] 批准；",
    "/reject <aid> [note] 拒绝；/stop 停止在跑训练；/quit 退出。",
    "其余文本都作为用户消息发送；空行跳过。",
)


def _register_chat_job_listener() -> None:
    """组合根装配（T-M1-12）：把 planner.on_job_terminal 注册为 Job 终态回调。"""
    global _CHAT_JOB_LISTENER_REGISTERED
    if _CHAT_JOB_LISTENER_REGISTERED:
        return
    chat.register_job_listener(planner.on_job_terminal)
    _CHAT_JOB_LISTENER_REGISTERED = True


def _terminal_refs_for_planner(_root: Path, job: jobs.Job) -> list[str]:
    """组合根传给 planner.backfill_job_terminal 的终态证据路径回调。"""
    return service.terminal_refs(job, job.status)


def _hardware_summary(alias: str) -> dict[str, Any] | None:
    try:
        cached = hardware.load_cached(alias)
    except Exception:
        return None
    if cached is None:
        return None
    return {
        "accelerator": cached.accelerator,
        "gpu_name": cached.gpu_name,
        "gpu_count": cached.gpu_count,
        "vram_total_mib": cached.vram_total_mib,
        "memory_gb": cached.memory_gb,
        "stale": cached.stale,
    }


def _list_targets_for_tools(ws_root: Path) -> list[dict[str, Any]]:
    """枚举远端目标（剥离私钥路径 key，并附带缓存硬件摘要）。"""
    rows: list[dict[str, Any]] = []
    for alias, record in sorted(remote.list_remotes(ws_root).items()):
        public = dict(record)
        public.pop("key", None)
        entry: dict[str, Any] = {"alias": alias, "kind": "remote", **public}
        hw = _hardware_summary(alias)
        if hw is not None:
            entry["hardware"] = hw
        rows.append(entry)
    return rows


def _remote_preflight_adapter(
    ws_root: Path, project: str, target: str
) -> list[dict[str, Any]]:
    """远端部署预检适配器：把 Check 对象序列化为字典列表。"""
    return [
        {"code": check.code, "ok": check.ok, "message": check.message, "hint": check.hint}
        for check in orchestrate.preflight_deploy(ws_root, project, target)
    ]


def _chat_runtime(root: Path) -> tuple[planner.ChatBackend, dict[str, Any]]:
    """chat 域组合根：真 Executors + 按环境构建 backend + 终态监听器 once-guard。"""
    orchestrate.register_local_executor(service.start_detached)
    executors = planner.Executors(
        root=root,
        start_detached=service.start_detached,
        stop_job=service.stop_job,
        dispatch_train=dispatch.dispatch_train,
        dispatch_stop=dispatch.stop_remote,
    )
    executors_map = dict(executors.as_mapping())
    executors_map.setdefault(tools.EXEC_LIST_TARGETS, _list_targets_for_tools)
    executors_map.setdefault(tools.EXEC_PREFLIGHT_REMOTE, _remote_preflight_adapter)
    executors_map.setdefault(tools.EXEC_RUNTIME_PLAN, dispatch.runtime_plan_for_target)
    chat.register_remote_deploy_preflight(_remote_preflight_adapter)
    _register_chat_job_listener()
    return planner.build_backend_for_workspace(root), executors_map


def _conversation_summary(conversation: chat.Conversation) -> dict[str, Any]:
    """会话摘要七字段（GET /api/conversations 同口径；brief 全文走详情）。"""
    return {
        "id": conversation.id,
        "title": conversation.title,
        "state": conversation.state,
        "stage": conversation.stage,
        "project": conversation.project,
        "job_id": conversation.job_id,
        "updated_at": conversation.updated_at,
    }


def _approval_summaries(root: Path, cid: str) -> dict[str, str]:
    """approval_id → 卡片摘要（摘要存在 approval 消息 content 里，approvals 行没有）。"""
    summaries: dict[str, str] = {}
    for message in chat.messages_after(root, cid, 0):
        content = message.get("content")
        if message.get("type") == chat.MessageType.APPROVAL.value and isinstance(content, dict):
            approval_id = content.get("approval_id")
            if approval_id:
                summaries[str(approval_id)] = str(content.get("summary") or "")
    return summaries


def _chat_state_lines(root: Path, cid: str) -> list[str]:
    """/state 输出：state/stage/project/job_id + pending 审批卡片（读取路径先做终态兜底）。"""
    conversation = chat.get_conversation(root, cid)
    planner.backfill_job_terminal(root, conversation, terminal_refs_fn=_terminal_refs_for_planner)
    conversation = chat.get_conversation(root, cid)  # 兜底可能推进了状态，重读
    pending = chat.list_approvals(root, cid, status="pending")
    summaries = _approval_summaries(root, cid)
    lines = [
        f"会话 {conversation.id}",
        f"state={conversation.state}  stage={conversation.stage}",
        f"project={conversation.project or '-'}  job_id={conversation.job_id or '-'}",
    ]
    if pending:
        lines.append(f"待审批卡片 {len(pending)} 张：")
        lines.extend(
            f"  {record.approval_id}  {record.kind.value}  {record.status}  "
            f"{summaries.get(record.approval_id, '')}"
            for record in pending
        )
    else:
        lines.append("待审批卡片：无")
    return lines


def _chat_turn(
    root: Path,
    cid: str,
    content: str,
    backend: planner.ChatBackend,
    executors_map: dict[str, Any],
) -> tuple[int, list[str]]:
    """发一条用户消息并同步跑一回合；返回 (user seq, 本轮新增 assistant 文本)。"""
    conversation = chat.get_conversation(root, cid)
    planner.backfill_job_terminal(root, conversation, terminal_refs_fn=_terminal_refs_for_planner)
    conversation = chat.get_conversation(root, cid)
    chat.ensure_message_open(conversation)
    before = chat.messages_after(root, cid, 0)
    since_seq = int(before[-1]["seq"]) if before else 0
    planner.run_planner_turn(
        root, cid, content, backend=backend, executors=executors_map, reraise_ftw=True
    )
    replies = [
        str(message["content"].get("text") or "")
        for message in chat.messages_after(root, cid, since_seq)
        if message.get("role") == chat.MessageRole.ASSISTANT.value
        and message.get("type") == chat.MessageType.TEXT.value
    ]
    conversation = chat.get_conversation(root, cid)
    if conversation.state == chat.ConversationState.STAGING.value:
        pending = chat.list_approvals(root, cid, status="pending")
        if pending:
            record = pending[-1]
            replies.append(
                f"待批准起训卡 {record.approval_id}（REPL：/approve {record.approval_id} approve）"
            )
    return planner.user_message_seq(root, cid, content), replies


def _chat_decide(
    root: Path,
    cid: str,
    aid: str,
    decision: str,
    note: str | None,
    executors_map: dict[str, Any],
) -> list[str]:
    """审批决策（decided_by=cli；简报编译未过抛非零退出码 FtwError，与 API 422 一致）。"""
    chat.get_conversation(root, cid)  # 会话不存在 → 码 30
    record = chat.get_approval(root, cid, aid)
    if record is None:
        raise FtwError(
            f"审批不存在：{aid}",
            code=EXIT_CONVERSATION_NOT_FOUND,
            hint="核对卡片 id，或用 /state 看当前待审批卡片",
        )
    if (
        decision == "approve"
        and record.status == "pending"
        and record.kind == chat.ApprovalKind.BRIEF
    ):
        errors = planner.brief_compile_errors(root, cid, record)
        if errors:
            detail = "；".join(f"{error['loc']}: {error['message']}" for error in errors)
            raise FtwError(
                f"简报编译未过（422 语义），卡片保持 pending、状态不变：{detail}",
                code=EXIT_CONFIG,
                hint="补齐简报必填字段后重新审批",
            )
    decided = chat.decide_approval(
        root, cid, aid, decision, note=note, decided_by="cli"
    )
    planner.run_decision_consequences(root, cid, record, decision, executors=executors_map)
    conversation = chat.get_conversation(root, cid)  # 链/兜底可能推进状态，重读
    return [f"审批 {aid} → {decided.status}", f"会话状态：{conversation.state}"]


def _chat_require_cid(cid: str) -> bool:
    """REPL 内建命令的会话前置：没有会话就提示继续，不把人踢出 REPL。"""
    if cid:
        return True
    print("当前还没有会话：先发一条诉求新建，或退出后用 ftflow chat --cid <cid> 接管")
    return False


def _cmd_chat_send(args: argparse.Namespace, ctx: CliContext) -> int:
    """非交互补发消息（09 §5）：--new 先建会话再发首条；退出码 0/30/31/其他按 FtwError。"""
    root = ctx.project_root()
    rest = list(args.rest)
    if args.new:
        if len(rest) != 1:
            raise FtwError(
                "send --new 需要〈text〉一个参数",
                hint='ftflow chat send --new "你的训练诉求"',
            )
        text = rest[0]
        conversation, _ = chat.create(root, args.title, text)  # POST /conversations 等价
        cid = conversation.id
        created = True
    else:
        if len(rest) != 2:
            raise FtwError(
                "send 需要〈cid〉〈text〉两个参数",
                hint='ftflow chat send <cid> "<text>"；新建会话用 ftflow chat send --new "<text>"',
            )
        cid, text = rest
        created = False
    backend, executors_map = _chat_runtime(root)
    chat.get_conversation(root, cid)  # 不存在 → 码 30，先于回合
    seq, replies = _chat_turn(root, cid, text, backend, executors_map)
    conversation = chat.get_conversation(root, cid)
    lines = []
    if created:
        lines.append(f"已创建会话 {cid}")
    lines.extend(replies)
    lines.append(f"会话 {cid}：state={conversation.state}")
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"消息已送达会话 {cid}" if not created else f"已创建会话 {cid} 并送达首条消息",
        data={
            "conversation_id": cid,
            "seq": seq,
            "state": conversation.state,
            "replies": replies,
        },
        lines=lines,
    )
    return EXIT_OK


def _cmd_chat_list(args: argparse.Namespace, ctx: CliContext) -> int:
    """会话列表（GET /api/conversations 数据源口径：同表同排序，直读 core.chat）。"""
    rows = chat.list_conversations(ctx.project_root(), limit=max(1, int(args.limit)))
    summaries = [_conversation_summary(row) for row in rows]
    if not rows:
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="还没有会话",
            data=[],
            lines=["还没有会话；ftflow chat 输入诉求新建，或 ftflow chat send --new"],
        )
        return EXIT_OK
    lines = [f"{'ID':<26}{'STATE':<12}{'STAGE':<9}TITLE"]
    lines.extend(
        f"{row['id']:<26}{row['state']:<12}{row['stage']:<9}{row['title']}"
        for row in summaries
    )
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"{len(rows)} 个会话",
        data=summaries,
        lines=lines,
    )
    return EXIT_OK


def _cmd_chat_repl(args: argparse.Namespace, ctx: CliContext) -> int:
    """交互式 REPL（01-conversation §5）：逐行读 stdin，内建命令 + 普通消息。"""
    is_compact = bool(getattr(args, "compact", False))
    if args.as_json or is_compact:
        flag = "--compact" if is_compact else "--json"
        raise FtwError(
            f"{flag} 不能与交互 REPL 同用：REPL 是连续输出，没法装进一个信封",
            code=EXIT_CONFIG,
        )
    root = ctx.project_root()
    backend, executors_map = _chat_runtime(root)
    cid = str(args.cid or "")
    if cid:
        chat.get_conversation(root, cid)  # 不存在 → 码 30
    lines = [f"ftflow chat（{cid or '未选会话'}）", *CHAT_HELP_LINES]
    recent = chat.list_conversations(root, limit=CHAT_REPL_PREVIEW)
    if recent:
        lines.append(f"最近 {len(recent)} 条会话（id / title / state）：")
        lines.extend(f"  {row.id}  {row.title}  {row.state}" for row in recent)
    else:
        lines.append("还没有会话：直接输入你的训练诉求即可新建。")
    print("\n".join(lines))
    while True:
        try:
            raw = input("chat> ")
        except (EOFError, KeyboardInterrupt):
            return EXIT_OK
        text = raw.strip()
        if not text:
            continue
        if text == "/quit":
            return EXIT_OK
        if text == "/state":
            if not _chat_require_cid(cid):
                continue
            print("\n".join(_chat_state_lines(root, cid)))
            continue
        if text.startswith("/approve") or text.startswith("/reject"):
            if not _chat_require_cid(cid):
                continue
            parts = text.split(maxsplit=2)
            if len(parts) < 2:
                print("用法：/approve <aid> [note]（/state 看卡片 id）")
                continue
            decision = "approve" if parts[0] == "/approve" else "reject"
            note = parts[2] if len(parts) > 2 else None
            try:
                print("\n".join(_chat_decide(root, cid, parts[1], decision, note, executors_map)))
            except FtwError as exc:
                # 已决（32）/不存在（30）等：打印信封语义后 REPL 继续。
                print(f"错误 {exc.code}：{exc.message}")
                if exc.hint:
                    print(f"提示：{exc.hint}")
            continue
        if text == "/stop":
            if not _chat_require_cid(cid):
                continue
            conversation = chat.get_conversation(root, cid)
            if conversation.state != chat.ConversationState.RUNNING.value:
                print(f"会话不在 running（当前 {conversation.state}），无需停止")
                continue
            # planner 停止入口（08 §1 第 7 轮）：出停止卡片（L3），/approve 后执行。
            _, replies = _chat_turn(root, cid, "停止训练", backend, executors_map)
            print("\n".join(replies))
            continue
        # 普通消息：无会话时首条输入新建会话（POST /conversations 等价）再跑回合。
        if not cid:
            conversation, _ = chat.create(root, "", text)
            cid = conversation.id
            print(f"已创建会话 {cid}")
        try:
            _, replies = _chat_turn(root, cid, text, backend, executors_map)
        except FtwError as exc:
            print(f"错误 {exc.code}：{exc.message}")
            if exc.hint:
                print(f"提示：{exc.hint}")
            continue
        for reply in replies:
            print(reply)
        conversation = chat.get_conversation(root, cid)
        print(f"[{conversation.state} · {conversation.stage}]")


def cmd_chat(args: argparse.Namespace, ctx: CliContext) -> int:
    if args.chat_command == "send":
        return _cmd_chat_send(args, ctx)
    if args.chat_command == "list":
        return _cmd_chat_list(args, ctx)
    return _cmd_chat_repl(args, ctx)
