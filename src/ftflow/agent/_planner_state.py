"""planner 会话工作态、工具对/链辅助、审批卡生命周期、简报落盘与终态报告/卡片构建。

保留 ``locks.acquire`` + ``fs.atomic_write_json`` 与路径软链/脱敏守卫。
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from ftflow.agent import tools
from ftflow.agent._planner_types import (
    ACTION_STOP,
    APPROVAL_SUMMARY_MAX,
    BRIEF_EXPIRES_MINUTES,
    BRIEF_YAML_NAME,
    CARD_SUMMARY_MAX,
    CHAIN_AUDIT,
    CHAIN_BUILD,
    CHAIN_IMPORT,
    CHAIN_PROFILE,
    DATA_STRATEGY_SEARCH,
    DATA_STRATEGY_SYNTH,
    DATA_STRATEGY_UPLOAD,
    DEFAULT_EVAL_MAX_NEW_TOKENS,
    DEFAULT_EXPORT_FMT,
    DEFAULT_EXPORT_QUANT,
    INTENT_ACTION,
    PLANNER_STATE_NAME,
    SLOT_DATA_STRATEGY,
    SLOT_TARGET,
    SLUG_FALLBACK,
    SLUG_MAX,
    ChatState,
)
from ftflow.agent.tools import (
    EXEC_START_DETACHED,
    TOOL_CODE_APPLY,
    TOOL_CODE_GENERATE,
    TOOL_CODE_PROPOSE,
    TOOL_EVAL_RUN,
    TOOL_JOB_LOGS,
    TOOL_MODEL_EXPORT,
    TOOL_PLAYGROUND_STATUS,
    TOOL_SELECTOR_RECOMMEND,
    TOOL_TARGET_LIST,
    TOOL_TASK_ANALYZE,
    TOOL_TRAIN_DEPLOY,
    TOOL_TRAIN_DIAGNOSE,
    TOOL_TRAIN_STOP,
    run_tool,
)
from ftflow.core import audit, chat, fs, jobs, locks, paths, runner, vram, workspace
from ftflow.core.chat import (
    ApprovalKind,
    CardAction,
    ChatCard,
    DeepLink,
    MessageRole,
    MessageType,
    TextContent,
    TrainReportContent,
)
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_INVALID_STATE, FtwError


def _chat_dir(root: Path, cid: str) -> Path:
    return root / "agent" / "chat" / cid


def _brief_ref(cid: str) -> str:
    return f"agent/chat/{cid}/{BRIEF_YAML_NAME}"


def _load_planner_state(root: Path, cid: str) -> dict[str, Any]:
    """读会话工作态；坏了 fail-closed（与 chat.db 同口径，不静默重建）。"""
    path = _chat_dir(root, cid) / PLANNER_STATE_NAME
    if not path.is_file():
        return {
            "slots": {},
            "assistant_intents": [],
            "approval_id": None,
            "code_applied": [],
            "deploy_failed": [],
            "retired_approvals": [],
            "stop_approval_id": None,
            "scaffold_project": None,
            SLOT_DATA_STRATEGY: None,
            SLOT_TARGET: None,
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FtwError(
            f"planner 工作态损坏：{path}",
            hint="删除该文件可由消息与工具记录重建槽位（草稿文件非事实源）",
        ) from exc
    if not isinstance(payload, dict):
        raise FtwError(f"planner 工作态必须是对象：{path}", hint="删除后重试")
    return {
        "slots": payload.get("slots") or {},
        "assistant_intents": payload.get("assistant_intents") or [],
        "approval_id": payload.get("approval_id"),
        # 已消费的 kind=code 审批 id 列表（11c）：防止旧卡在后续每条消息重复触发落盘。
        "code_applied": payload.get("code_applied") or [],
        "deploy_failed": payload.get("deploy_failed") or [],
        "retired_approvals": list(payload.get("retired_approvals") or []),
        "stop_approval_id": payload.get("stop_approval_id"),
        "scaffold_project": payload.get("scaffold_project"),
        SLOT_DATA_STRATEGY: payload.get(SLOT_DATA_STRATEGY),
        SLOT_TARGET: payload.get(SLOT_TARGET),
    }


def _save_planner_state(root: Path, cid: str, state: Mapping[str, Any]) -> None:
    path = _chat_dir(root, cid) / PLANNER_STATE_NAME
    with locks.acquire(root, (f"planner-{cid}",)):
        fs.atomic_write_json(path, dict(state))


def _build_history(
    messages: list[dict[str, Any]], intents: list[str]
) -> list[dict[str, Any]]:
    """消息协议视图 → backend history：assistant 条目带 intent 键（批次 2 契约）。

    intents 与 assistant 消息按顺序对齐（_append_assistant 保证同增）；多余意图
    忽略，缺失意图不带键（老会话兼容，escalate 判数只依赖尾部）。
    """
    history: list[dict[str, Any]] = []
    intent_index = 0
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        text = content.get("text") if isinstance(content, dict) else None
        if not isinstance(text, str) or not text:
            continue
        if role == MessageRole.USER.value:
            history.append({"role": "user", "content": text})
        elif role == MessageRole.ASSISTANT.value:
            entry: dict[str, Any] = {"role": "assistant", "content": text}
            if intent_index < len(intents):
                entry["intent"] = intents[intent_index]
                intent_index += 1
            history.append(entry)
    return history


def _ensure_user_message(
    root: Path, cid: str, messages: list[dict[str, Any]], user_input: str
) -> bool:
    """user 消息补齐（调用方 create/API 路由已写则跳过）：尾条同文本 user 即视为已落。"""
    if messages:
        last = messages[-1]
        content = last.get("content")
        if (
            last.get("role") == MessageRole.USER.value
            and isinstance(content, dict)
            and content.get("text") == user_input
        ):
            return False
    chat.append_message(
        root, cid, MessageRole.USER.value, MessageType.TEXT.value, {"text": user_input}
    )
    return True


def _run_task_analyze(
    root: Path,
    cid: str,
    conversation: chat.Conversation,
    user_input: str,
    executors: Mapping[str, Any] | None,
) -> list[str]:
    """task.analyze 工具对落库（09 §2 成对出现）；返回证据路径供回复消息 refs。"""
    params: dict[str, Any] = {
        "conversation_id": cid,
        "user_input": user_input,
        "project": conversation.project,
        "include_jobs": True,
    }
    call_id = f"call-{uuid.uuid4().hex[:8]}"
    chat.append_message(
        root,
        cid,
        MessageRole.TOOL_CALL.value,
        MessageType.TOOL_CALL.value,
        {"call_id": call_id, "name": TOOL_TASK_ANALYZE, "params": params},
    )
    try:
        result = run_tool(
            TOOL_TASK_ANALYZE, params, executors={**dict(executors or {}), "root": root}
        )
    except FtwError as exc:
        chat.append_message(
            root,
            cid,
            MessageRole.TOOL_RESULT.value,
            MessageType.TOOL_RESULT.value,
            {"call_id": call_id, "ok": False, "summary": str(exc)[:500]},
        )
        return []
    gaps = result.get("gaps") or []
    evidence_refs = result.get("evidence_refs") or []
    summary = f"缺口 {len(gaps)} 项；证据 {len(evidence_refs)} 条"
    chat.append_message(
        root,
        cid,
        MessageRole.TOOL_RESULT.value,
        MessageType.TOOL_RESULT.value,
        {"call_id": call_id, "ok": True, "summary": summary},
    )
    return [str(item) for item in evidence_refs]


@dataclass(frozen=True)
class _AssistantReply:
    intent: str
    text: str
    refs: list[str] = field(default_factory=list)
    cards: list[ChatCard] | None = None
    links: list[DeepLink] | None = None


def _save_assistant(
    root: Path, cid: str, reply: _AssistantReply, state: dict[str, Any]
) -> None:
    """assistant 回复落库（校验 cards/links 且 None 省略）+ 意图序列同增 + 工作态落盘。"""
    content = TextContent(text=reply.text, cards=reply.cards, links=reply.links).model_dump(
        mode="json"
    )
    chat.append_message(
        root, cid, MessageRole.ASSISTANT.value, MessageType.TEXT.value, content, reply.refs
    )
    state["assistant_intents"] = [*(state.get("assistant_intents") or []), reply.intent]
    _save_planner_state(root, cid, state)


def _append_assistant(
    root: Path, cid: str, intent: str, reply: str, refs: list[str], state: dict[str, Any]
) -> None:
    """assistant 回复落库（带证据 refs）+ 意图序列同增 + 工作态一次落盘。"""
    _save_assistant(root, cid, _AssistantReply(intent=intent, text=reply, refs=refs), state)


def slug_project_name(title: str) -> str:
    """标题 → 合法工程名：非 [a-z0-9] 折成连字符；不以字母开头或过短时补前缀。"""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if not slug or not slug[0].isalpha():
        slug = f"{SLUG_FALLBACK}-{slug}" if slug else SLUG_FALLBACK
    return slug[:SLUG_MAX].strip("-") or SLUG_FALLBACK


def next_project_name(root: Path, title: str) -> str:
    """slug + 冲突递增序号（-2、-3…）：符合 PROJECT_NAME_PATTERN 且不撞已有工程。"""
    base = slug_project_name(title)
    if not workspace.PROJECT_NAME_PATTERN.fullmatch(base):
        base = SLUG_FALLBACK
    name = base
    number = 1
    while (root / "projects" / name).exists():
        number += 1
        name = f"{base}-{number}"
    return name


def _tool_pair(
    root: Path,
    cid: str,
    name: str,
    params: dict[str, Any],
    action: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """工具对落库（09 §2 成对出现）：call/result 各一条；失败落 ok=False 后原样抛出。"""
    call_id = f"call-{uuid.uuid4().hex[:8]}"
    chat.append_message(
        root,
        cid,
        MessageRole.TOOL_CALL.value,
        MessageType.TOOL_CALL.value,
        {"call_id": call_id, "name": name, "params": params},
    )
    try:
        result = action()
    except FtwError as exc:
        chat.append_message(
            root,
            cid,
            MessageRole.TOOL_RESULT.value,
            MessageType.TOOL_RESULT.value,
            {"call_id": call_id, "ok": False, "summary": str(exc.message)[:500]},
        )
        raise
    payload: dict[str, Any] = {
        "call_id": call_id,
        "ok": True,
        "summary": _tool_summary(name, result),
    }
    job_id = result.get("job_id")
    if isinstance(job_id, str) and job_id:
        payload["job_id"] = job_id  # 09 §2 tool_result：起训/停止回执带 job_id
    chat.append_message(
        root,
        cid,
        MessageRole.TOOL_RESULT.value,
        MessageType.TOOL_RESULT.value,
        payload,
    )
    return result


def _tool_summary(name: str, result: Mapping[str, Any]) -> str:
    """tool_result 的 ≤500 字摘要（09 §2）。"""
    if name == TOOL_CODE_GENERATE:
        added = len(result.get("added") or [])
        return f"工程生成 created={result.get('created')}，新增 {added} 个文件"
    if name == CHAIN_IMPORT:
        return f"导入 {result.get('rows', 0)} 行（拒 {result.get('rejected', 0)} 行）"
    if name == CHAIN_PROFILE:
        return f"画像 {result.get('rows', 0)} 行、{len(result.get('fields') or [])} 个字段"
    if name == CHAIN_AUDIT:
        return str(result.get("message") or "重叠审计完成")
    if name == CHAIN_BUILD:
        return f"构建 Job {result.get('job_id', '')} 已起（detached，不等待）"
    if name == TOOL_TRAIN_DEPLOY:
        return f"已起训 {result.get('job_id')}（target={result.get('target')}）"
    if name == TOOL_TRAIN_STOP:
        return f"停止完成：status={result.get('status')}，signalled={result.get('signalled')}"
    if name == TOOL_TRAIN_DIAGNOSE:
        return f"只读诊断 findings {len(result.get('findings') or [])} 条"
    if name == TOOL_CODE_PROPOSE:
        preflight = result.get("preflight") or {}
        verdict = "通过" if preflight.get("verify_ok") else "未过"
        return f"提案 {result.get('proposal_id')} 预检{verdict}"
    if name == TOOL_CODE_APPLY:
        if result.get("rolled_back"):
            return "落盘失败，已整体回滚（verify 未过）"
        return f"已落盘 {len(result.get('applied') or [])} 个文件，verify 通过"
    if name == TOOL_JOB_LOGS:
        lines = len(str(result.get("text") or "").splitlines())
        return f"读取日志 {lines} 行（status={result.get('status')}）"
    if name == TOOL_SELECTOR_RECOMMEND:
        return f"选型 feasible={result.get('feasible')}，applied={result.get('applied')}"
    if name == TOOL_TARGET_LIST:
        return f"枚举可用目标 {result.get('count', 0)} 个"
    if name == TOOL_EVAL_RUN:
        return f"已起评测 {result.get('job_id', '')}"
    if name == TOOL_MODEL_EXPORT:
        if result.get("dry_run"):
            return "导出预览就绪"
        return f"已起导出 {result.get('job_id', '')}"
    if name == TOOL_PLAYGROUND_STATUS:
        return f"试聊就绪={result.get('ready')}（adapter {len(result.get('adapters') or [])} 个）"
    return "完成"


class _ChainStepError(Exception):
    """staging 链某步失败：携带错误码与提示，由链收口转 error 消息 + 回 briefing。"""

    def __init__(self, code: int, message: str, hint: str | None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


def _run_chain_step(
    root: Path,
    cid: str,
    name: str,
    params: dict[str, Any],
    action: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """链的一步：工具对落库 + FtwError 收口为 _ChainStepError（失败不中断落库）。"""
    try:
        return _tool_pair(root, cid, name, params, action)
    except FtwError as exc:
        raise _ChainStepError(exc.code, exc.message, exc.hint) from exc


def _append_error(root: Path, cid: str, exc: FtwError, *, retryable: bool) -> None:
    """error 消息（09 §2 error 形状）：code/message/retryable/hint。"""
    chat.append_message(
        root,
        cid,
        MessageRole.SYSTEM.value,
        MessageType.ERROR.value,
        {
            "code": exc.code,
            "message": exc.message[:500],
            "retryable": retryable,
            "hint": exc.hint,
        },
    )


def _transition_tolerant(root: Path, cid: str, to_state: str, *, reason: str) -> None:
    """迁移失败（31）按「已被抢先迁移」处理：真实链路里 supervisor 钩子可能已落终态。"""
    try:
        chat.transition(root, cid, to_state, actor="planner", reason=reason)
    except FtwError as exc:
        if exc.code != EXIT_INVALID_STATE:
            raise


def _resolve_source(root: Path, data_path: str) -> Path:
    """数据槽位 → 实际路径：~ 展开，相对路径按 workspace 根解释并拒软链/穿越。"""
    if "\x00" in data_path:
        raise FtwError(f"非法的数据路径：{data_path}", code=EXIT_CONFIG)
    raw = Path(data_path).expanduser()
    if raw.is_absolute():
        if raw.is_symlink() or ".." in raw.parts:
            raise FtwError(f"拒绝不安全的数据路径：{data_path}", code=EXIT_CONFIG)
        if raw.is_relative_to(root):
            return paths.assert_no_symlink_chain(raw, root)
        return raw.resolve()
    return paths.assert_no_symlink_chain(root / raw, root)


def _start_build_job(root: Path, name: str, exec_map: Mapping[str, Any]) -> dict[str, Any]:
    """链第⑤步：KIND_BUILD 构建 Job（detached，不等待）；执行体必须已注入。"""
    start = exec_map.get(EXEC_START_DETACHED)
    if start is None:
        raise FtwError(
            "执行器未注入：start_detached（构建 Job 起跑；Executors 装配归批次 4/5）",
            code=EXIT_CONFIG,
        )
    kind, command, argv = runner.describe_build(root / "projects" / name, use_container=False)
    job = start(root, name, kind, command, argv=argv)
    return {"job_id": str(getattr(job, "id", "")), "status": str(getattr(job, "status", ""))}


def _run_audit_step(project_dir: Path) -> dict[str, Any]:
    """链第④步：只读重叠审计（08 §5 #2：M1 不过不阻断），报告落 reports/leakage.json。"""
    result = audit.audit_overlaps(project_dir, require_splits=False)
    report = project_dir / "reports" / "leakage.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _recover_chain_failure(
    root: Path, cid: str, failure: _ChainStepError, state: dict[str, Any]
) -> None:
    """链失败收口（09 §8 #7，阶段产物被拒）：error 消息 + 回 briefing + 重出简报卡。"""
    _append_error(
        root,
        cid,
        FtwError(failure.message, code=failure.code, hint=failure.hint),
        retryable=True,
    )
    chat.transition(
        root, cid, ChatState.BRIEFING.value, actor="planner",
        reason="staging 链失败，阶段产物被拒（09 §8 #7）",
    )
    brief = chat.get_conversation(root, cid).brief or _load_brief_yaml(root, cid) or {}
    _enter_briefing(root, cid, brief, state)  # 新 pending 卡：确认后重走链（新工程名）
    _save_planner_state(root, cid, state)  # approval_id 已换新卡，立即落盘（下次回合要读）


_DATA_STRATEGY_CARDS: dict[str, tuple[str, str, str, str, str]] = {
    DATA_STRATEGY_UPLOAD: (
        "data_lab", "upload_data", "上传训练数据",
        "支持拖拽或选择 jsonl/json/csv/xlsx 文件，上传后自动预览并回填 data_path。",
        "去数据工坊上传",
    ),
    DATA_STRATEGY_SEARCH: (
        "public_hub", "data_branch", "搜索公开数据集",
        "已记录数据策略为公开数据集检索（search），可前往公开数据集面板选择并拉取。",
        "搜索公开数据集",
    ),
    DATA_STRATEGY_SYNTH: (
        "synth", "data_branch", "没有数据？可先合成/蒸馏数据",
        "已记录数据策略为合成数据（synth），可前往合成数据向导，或先上传本地样例。",
        "打开合成数据向导",
    ),
}


def _data_strategy_card_and_link(
    strategy: str, project: str | None = None
) -> tuple[ChatCard, DeepLink]:
    key = strategy if strategy in _DATA_STRATEGY_CARDS else DATA_STRATEGY_SYNTH
    subview, kind, title, summary, link_label = _DATA_STRATEGY_CARDS[key]
    link = DeepLink(
        view="workspace", project=project, step="step-1",
        subview=subview, label=link_label,  # type: ignore[arg-type]
    )
    if key == DATA_STRATEGY_UPLOAD:
        actions = [
            CardAction(id="open-upload", label="上传数据文件", kind="open_upload"),
            CardAction(id="open-data-lab", label="打开数据工坊", kind="deep_link", link=link),
        ]
    else:
        btn_id = "open-hub" if key == DATA_STRATEGY_SEARCH else "open-synth"
        btn_label = "去搜公开数据" if key == DATA_STRATEGY_SEARCH else "去合成数据"
        actions = [
            CardAction(id=btn_id, label=btn_label, kind="deep_link", link=link),
            CardAction(id="open-upload", label="改为上传数据", kind="open_upload"),
        ]
    card = ChatCard(
        kind=kind, title=title, summary=summary,  # type: ignore[arg-type]
        payload={"strategy": key}, actions=actions, links=[link],
    )
    return card, link


def _retire_approval_id(state: dict[str, Any], approval_id: str) -> None:
    """将已消费或跨轮次隔离的审批 ID 记入 retired_approvals（去重，重开不清）。"""
    retired = list(state.get("retired_approvals") or [])
    if approval_id and approval_id not in retired:
        retired.append(approval_id)
    state["retired_approvals"] = retired


@dataclass(frozen=True)
class _CardScope:
    """审批卡筛选边界：按工程、任务与排除集隔离跨轮次卡片。"""

    project: str | None = None
    job_id: str | None = None
    exclude_ids: frozenset[str] = frozenset()


def _approved_card(
    root: Path,
    cid: str,
    *,
    action: str | None,
    scope: _CardScope | None = None,
) -> chat.ApprovalRecord | None:
    """最新一张 approved 的 kind=deploy 卡，严格按 payload.action、绑定与排除集匹配。"""
    bound = scope or _CardScope()
    for record in reversed(
        chat.list_approvals(root, cid, kind=ApprovalKind.DEPLOY.value, status="approved")
    ):
        if record.approval_id in bound.exclude_ids:
            continue
        payload_action = record.payload.get("action")
        if action is None:
            if payload_action not in (None, "", "train"):
                continue
            if bound.project is not None and record.payload.get("project") != bound.project:
                continue
            return record
        if payload_action == action:
            if (
                action == ACTION_STOP
                and bound.job_id is not None
                and record.payload.get("job_id") != bound.job_id
            ):
                continue
            return record
    return None


def _no_project_reply(root: Path, cid: str, intent: str, state: dict[str, Any]) -> None:
    _append_assistant(
        root,
        cid,
        intent,
        "当前会话还没有关联工程：先确认简报并完成工程生成，再改配置或代码。",
        [],
        state,
    )


def _approved_code_card(root: Path, cid: str) -> chat.ApprovalRecord | None:
    """最新一张 approved 的 kind=code 卡（卡片批准发生在 api/cli 侧）。"""
    cards = chat.list_approvals(root, cid, kind=ApprovalKind.CODE.value, status="approved")
    return cards[-1] if cards else None


def _existing_refs(root: Path, candidates: list[str]) -> list[str]:
    """候选证据路径里真实存在的（去重保序）：refs 不放不存在的路径。"""
    seen: list[str] = []
    for item in candidates:
        if item and item not in seen and (root / item).exists():
            seen.append(item)
    return seen


def _read_json(path: Path) -> dict[str, Any] | None:
    """只读解析 JSON 文件；坏文件按无材料处理（tools 同款口径，只读不写）。"""
    return tools.read_json_file(path)


def _success_report_links(job: jobs.Job) -> list[DeepLink]:
    if not job.project:
        return []
    return [
        DeepLink(
            view="workspace", project=job.project, step="step-3",
            subview="logs", job_id=job.id, label="查看日志",
        ),
        DeepLink(
            view="workspace", project=job.project, step="step-3",
            subview="series", job_id=job.id, label="查看曲线",
        ),
        DeepLink(
            view="workspace", project=job.project, step="step-4",
            subview="eval", job_id=job.id, label="查看评测",
        ),
        DeepLink(view="playground", project=job.project, label="打开试聊"),
        DeepLink(
            view="workspace", project=job.project, step="step-5",
            subview="export", label="导出模型",
        ),
    ]


def _report_success(root: Path, cid: str, job_id: str) -> None:
    """running→done 的回话（09 §8 #9）：关键数字 + 证据 + 深链 + 按钮。"""
    job = jobs.get_job(root, job_id)
    run_rel = f"projects/{job.project}/{job.run_dir}" if job.run_dir else ""
    run_dir = root / run_rel if run_rel else None
    metrics = runner.job_metrics(root, runner.MetricSource.of(job))
    summary = _read_json(run_dir / "summary.json") if run_dir else None
    peak = vram.read_peak(run_dir / vram.FILE_NAME) if run_dir else None
    duration = summary.get("duration_s") if isinstance(summary, Mapping) else None
    loss = metrics.get("loss")
    epoch = metrics.get("epoch")
    report = TrainReportContent(
        status="succeeded",
        elapsed_s=round(float(duration), 1) if isinstance(duration, (int, float)) else None,
        epochs=int(epoch) if isinstance(epoch, (int, float)) else None,
        final_loss=float(loss) if isinstance(loss, (int, float)) else None,
        eval_loss=(
            float(value)
            if isinstance(value := metrics.get("eval_loss"), (int, float))
            else None
        ),
        vram_peak_mib=peak,
        evidence=_existing_refs(root, [
            f"{run_rel}/summary.json" if run_rel else "",
            f"{run_rel}/{vram.FILE_NAME}" if run_rel else "",
            job.log_path,
        ]),
        buttons=["查看评测", "打开试聊", "导出模型", "查看日志"],
        links=_success_report_links(job) or None,
    )
    chat.append_message(
        root, cid, MessageRole.ASSISTANT.value, MessageType.TRAIN_REPORT.value,
        report.model_dump(mode="json"),
        report.evidence,
    )
    _transition_tolerant(
        root, cid, ChatState.DONE.value, reason="Job succeeded，报告已回话（09 §8 #9）"
    )


def _diagnose_and_report(root: Path, cid: str, job_id: str) -> None:
    """running+failed 的回话（09 §8 #10）：只读诊断 → train_report(失败) → failed。

    M1 单次 attempt，无真实退避（08 §0 R3：150s 时限随重试回路延后）。
    """
    params = {"job_id": job_id, "attempt": 0, "auto_heal": False}
    try:
        result = _tool_pair(
            root, cid, TOOL_TRAIN_DIAGNOSE, params,
            lambda: run_tool(TOOL_TRAIN_DIAGNOSE, params, executors={"root": root}),
        )
    except FtwError as exc:
        _append_error(root, cid, exc, retryable=False)
        _transition_tolerant(root, cid, ChatState.FAILED.value, reason="诊断失败仍按 #10 落 failed")
        return
    job = jobs.get_job(root, job_id)
    run_rel = f"projects/{job.project}/{job.run_dir}" if job.run_dir else ""
    evidence = _existing_refs(root, [
        f"{run_rel}/error.json" if run_rel else "",
        f"{run_rel}/recovery.json" if run_rel else "",
        job.log_path,
    ])
    buttons = ["需要人工评估", "查看日志"] if result.get("requires_approval") else ["查看日志"]
    report = TrainReportContent(
        status="failed",
        findings=list(result.get("findings") or []),
        evidence=evidence,
        buttons=buttons,
    )
    chat.append_message(
        root, cid, MessageRole.ASSISTANT.value, MessageType.TRAIN_REPORT.value,
        report.model_dump(mode="json"), evidence,
    )
    _transition_tolerant(root, cid, ChatState.FAILED.value, reason="诊断结论已回话（09 §8 #10）")


def on_job_terminal(root: Path, cid: str, job_id: str, status: str) -> None:
    """组合根注册的 Job 终态回调（chat.register_job_listener 的实现，T-M1-13）。

    策略：staging+succeeded → assistant 摘要（deploy 卡片已由 core 策略创建）；
    running+succeeded → train_report 成功 → running→done；running+failed →
    只读诊断回话后 running→failed（09 §8 #10：诊断结论先回话）；running+cancelled
    → running→cancelled。非会话当前主 Job 的事件不回话（旧构建 Job 的迟到事件）。
    """
    conversation = chat.get_conversation(root, cid)
    if conversation.job_id != job_id:
        return
    if status == "succeeded" and conversation.state == ChatState.STAGING.value:
        target = (
            chat.read_project_target(root, conversation.project)
            if conversation.project
            else "local"
        )
        where = "本机" if target == "local" else f"远端 {target} "
        _append_assistant(
            root, cid, INTENT_ACTION,
            f"构建 Job {job_id} 成功，起训卡片已就绪：批准后在{where}起训。",
            [], _load_planner_state(root, cid),
        )
        return
    if status == "succeeded" and conversation.state == ChatState.RUNNING.value:
        _report_success(root, cid, job_id)
        return
    if status == "failed" and conversation.state == ChatState.RUNNING.value:
        _diagnose_and_report(root, cid, job_id)
        return
    if status == "cancelled" and conversation.state == ChatState.RUNNING.value:
        _transition_tolerant(
            root, cid, ChatState.CANCELLED.value, reason="Job cancelled（09 §8 #11）"
        )


def _load_brief_yaml(root: Path, cid: str) -> dict[str, Any] | None:
    """brief yaml 是简报的文件事实源（08 §7 #2）：崩溃恢复时兜底回读。"""
    path = root / _brief_ref(cid)
    if not path.is_file():
        return None
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _reject_pending_brief(root: Path, cid: str, state: dict[str, Any], reason: str) -> None:
    """撤销 pending 简报卡片（09 §8 #4：改需求/重出简报时旧卡 rejected，可重新发起）。"""
    approval_id = state.get("approval_id")
    if not approval_id:
        return
    record = chat.get_approval(root, cid, str(approval_id))
    if record is not None and record.kind == ApprovalKind.BRIEF and record.status == "pending":
        chat.decide_approval(root, cid, str(approval_id), "reject", note=reason)
    state["approval_id"] = None


def _enter_briefing(
    root: Path, cid: str, brief: Mapping[str, Any], state: dict[str, Any]
) -> list[str]:
    """进 briefing 三件套（09 §8 #2b/#3 副作用）：brief yaml 落盘 + brief_json
    同步 + pending kind=brief 卡片；返回消息 refs（简报路径）。"""
    _reject_pending_brief(root, cid, state, "生成新简报，撤销旧卡片")
    ref = _brief_ref(cid)
    path = root / ref
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(dict(brief), allow_unicode=True, sort_keys=False)
    path.write_text(payload, encoding="utf-8")
    chat.set_brief(root, cid, brief)
    summary = f"简报已就绪：{brief.get('goal') or ''}；确认后写入 /task/brief"
    expires_at = (datetime.now(UTC) + timedelta(minutes=BRIEF_EXPIRES_MINUTES)).isoformat(
        timespec="seconds"
    )
    record = chat.create_approval(
        root,
        cid,
        ApprovalKind.BRIEF.value,
        {"brief": dict(brief), "project_name": None, "spec_ref": ref},
        summary=summary[:APPROVAL_SUMMARY_MAX],
        expires_at=expires_at,
        diff_ref=ref,
    )
    state["approval_id"] = record.approval_id
    return [ref]


@dataclass(frozen=True)
class _TurnExecCtx:
    root: Path
    cid: str
    conversation: chat.Conversation
    current: ChatState
    user_input: str
    tool_refs: list[str]
    exec_map: Mapping[str, Any] | None

    def tool_exec(self) -> dict[str, Any]:
        return {**dict(self.exec_map or {}), "root": self.root}


def _expiry_iso() -> str:
    return (datetime.now(UTC) + timedelta(minutes=BRIEF_EXPIRES_MINUTES)).isoformat(
        timespec="seconds"
    )


def _parse_export_options(user_input: str) -> tuple[str, str]:
    lower = user_input.lower()
    fmt = "ollama" if "ollama" in lower else ("gguf" if "gguf" in lower else DEFAULT_EXPORT_FMT)
    quant = "q8_0" if "q8_0" in lower else ("f16" if "f16" in lower else DEFAULT_EXPORT_QUANT)
    return fmt, quant


def _parse_target_alias_choice(user_input: str, targets: list[dict[str, Any]]) -> str | None:
    remote_aliases = sorted(
        (str(row["alias"]) for row in targets if row.get("alias") and row["alias"] != "local"),
        key=len,
        reverse=True,
    )
    lower = user_input.lower()
    for alias in remote_aliases:
        pattern = rf"(?<![A-Za-z0-9._-]){re.escape(alias.lower())}(?![A-Za-z0-9._-])"
        if re.search(pattern, lower):
            return alias
    if "本机" in user_input or re.search(r"(?<![A-Za-z0-9_])local(?![A-Za-z0-9_])", lower):
        return "local"
    return None


def _sanitize_target_row(row: Mapping[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in row.items():
        if key == "key":
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            clean[key] = value
        elif key == "hardware" and isinstance(value, Mapping):
            clean[key] = {
                hk: hv for hk, hv in value.items()
                if hk != "key" and (isinstance(hv, (str, int, float, bool)) or hv is None)
            }
    return clean


def _ensure_pending_deploy_card(
    root: Path, cid: str, payload: dict[str, Any], summary: str
) -> bool:
    """幂等创建 pending kind=deploy 卡；已存在完全一致载荷时返回 False。"""
    pending = chat.list_approvals(root, cid, kind=ApprovalKind.DEPLOY.value, status="pending")
    if any(r.payload == payload for r in pending):
        return False
    chat.create_approval(
        root, cid, ApprovalKind.DEPLOY.value, payload,
        summary=summary[:APPROVAL_SUMMARY_MAX],
        expires_at=_expiry_iso(),
    )
    return True


def _build_export_preview_card(
    project: str, fmt: str, quant: str, preview: Mapping[str, Any]
) -> tuple[ChatCard, DeepLink]:
    link = DeepLink(
        view="workspace", project=project, step="step-5", subview="export", label="打开导出页"
    )
    card = ChatCard(
        kind="export_summary",
        title=f"导出预览：{project}（{fmt}/{quant}）",
        summary=(
            f"输出目录：{preview.get('output_dir') or '待生成'}；批准后后台执行 model.export。"
        )[:CARD_SUMMARY_MAX],
        payload={
            "project": project, "fmt": fmt, "quant": quant, "dry_run": True,
            "export_id": str(preview.get("export_id") or ""),
            "output_dir": str(preview.get("output_dir") or ""),
        },
        actions=[CardAction(id="open-export", label="打开导出页", kind="deep_link", link=link)],
        links=[link],
    )
    return card, link


def _default_terminal_refs(root: Path, job: jobs.Job) -> list[str]:
    """未注入 supervisor.service.terminal_refs 时的轻量兜底，不破坏 agent 分层。"""
    candidates: list[str] = []
    if job.run_dir:
        base = f"projects/{job.project}/{job.run_dir}"
        candidates.append(f"{base}/summary.json")
        if job.status == "failed":
            candidates.append(f"{base}/error.json")
    if job.log_path:
        candidates.append(job.log_path)
    return _existing_refs(root, candidates)


def backfill_job_terminal(
    root: Path,
    conversation: chat.Conversation,
    *,
    terminal_refs_fn: Callable[[Path, jobs.Job], list[str]] | None = None,
) -> None:
    """跨进程 Job 终态兜底（09 §8 #9/#10/#11）：读取/回合路径上按 (job_id, status) 幂等补发。"""
    job_id = conversation.job_id
    if not job_id:
        return
    try:
        job = jobs.get_job(root, job_id)
    except FtwError:
        return
    if job.status not in jobs.TERMINAL_STATUSES:
        return
    refs = (
        terminal_refs_fn(root, job)
        if terminal_refs_fn is not None
        else _default_terminal_refs(root, job)
    )
    try:
        chat.on_job_terminal(
            root, job_id=job_id, status=job.status, summary="", refs=refs
        )
    except FtwError:
        return  # 会话域故障不阻塞读取路径


def _load_approved_deploy_card(
    root: Path, cid: str, approval: chat.ApprovalRecord, action: str
) -> chat.ApprovalRecord | None:
    """重读 DB 终态审批卡（API/CLI 可能传入决策前 pending 卡），拒绝未批或动作不符的卡片。"""
    fresh = chat.get_approval(root, cid, approval.approval_id)
    if (
        fresh is not None
        and fresh.kind == ApprovalKind.DEPLOY
        and fresh.status == "approved"
        and fresh.payload.get("action") == action
    ):
        return fresh
    _append_error(
        root,
        cid,
        FtwError(
            f"审批卡 {approval.approval_id} 未处于已批准的 deploy/{action} 状态，拒绝执行",
            code=EXIT_APPROVAL,
            hint="请先批准对应审批卡片后重试",
        ),
        retryable=False,
    )
    return None


def _parse_eval_max_new_tokens(raw: Any) -> int:
    """校验审批卡 max_new_tokens：仅接受 None（默认）或正整数，拒绝 bool/非整数。"""
    if raw is None:
        return DEFAULT_EVAL_MAX_NEW_TOKENS
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise FtwError(
            f"审批卡 max_new_tokens 不合法：{raw!r}",
            code=EXIT_APPROVAL,
            hint="max_new_tokens 必须为正整数",
        )
    return raw


def _reply_eval_started(
    root: Path,
    cid: str,
    result: Mapping[str, Any],
    params: Mapping[str, Any],
    state: dict[str, Any],
) -> None:
    project = str(params["project"])
    job_id = str(result.get("job_id") or "")
    report_ref = str(result.get("report_ref") or "")
    link = DeepLink(
        view="workspace", project=project or None, step="step-4", subview="eval",
        job_id=job_id or None, report_ref=report_ref or None, label="打开评测结果",
    )
    card = ChatCard(
        kind="eval_summary",
        title=f"评测已启动：{project}",
        summary=f"任务 {job_id} 正在后台执行（不覆盖主训练 job_id）。",
        payload={
            "project": project, "job_id": job_id, "status": "running",
            "max_new_tokens": params["max_new_tokens"], "report_ref": report_ref,
        },
        actions=[CardAction(id="open-eval-run", label="查看评测页", kind="deep_link", link=link)],
        links=[link],
    )
    _save_assistant(
        root, cid,
        _AssistantReply(
            intent=INTENT_ACTION, text=f"已启动评测 {job_id}。", cards=[card], links=[link]
        ),
        state,
    )


def _reply_export_started(
    root: Path,
    cid: str,
    result: Mapping[str, Any],
    params: Mapping[str, Any],
    state: dict[str, Any],
) -> None:
    project = str(params["project"])
    job_id = str(result.get("job_id") or "")
    link = DeepLink(
        view="workspace", project=project or None, step="step-5", subview="export",
        job_id=job_id or None, label="打开导出页",
    )
    card = ChatCard(
        kind="export_summary",
        title=f"导出已启动：{project}（{params['fmt']}/{params['quant']}）",
        summary=f"任务 {job_id} 正在后台执行（不覆盖主训练 job_id）。",
        payload={
            "project": project, "fmt": params["fmt"], "quant": params["quant"],
            "job_id": job_id, "dry_run": False,
            "export_id": str(result.get("export_id") or ""),
            "output_dir": str(result.get("output_dir") or ""),
        },
        actions=[CardAction(id="open-export-run", label="查看导出页", kind="deep_link", link=link)],
        links=[link],
    )
    _save_assistant(
        root, cid,
        _AssistantReply(
            intent=INTENT_ACTION, text=f"已启动导出 {job_id}。", cards=[card], links=[link]
        ),
        state,
    )
