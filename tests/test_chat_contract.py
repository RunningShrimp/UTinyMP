"""会话域契约骨架：迁移表、错误码/URN、7 种 content 形状与协议视图（REQ-M1-001/009）。

对照基准是 docs/design/agent-workflow/09-contracts.md §1/§2/§7/§8 与 05-ops.md §4。
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from ftflow.core import chat
from ftflow.core.chat import (
    ActionTaken,
    ApprovalContent,
    ApprovalKind,
    ApprovalRecord,
    ConversationStage,
    ConversationState,
    ErrorContent,
    Finding,
    FindingEvidence,
    MessageRole,
    MessageType,
    MessageView,
    StageContent,
    TextContent,
    ToolCallContent,
    ToolResultContent,
    TrainReportContent,
    validate_transition,
)
from ftflow.core.errors import (
    ERROR_APPROVAL_DECIDED,
    ERROR_APPROVAL_REQUIRED,
    ERROR_CONVERSATION_NOT_FOUND,
    ERROR_INVALID_STATE,
    EXIT_APPROVAL_DECIDED,
    EXIT_BUDGET,
    EXIT_CONCURRENT,
    EXIT_CONVERSATION_NOT_FOUND,
    EXIT_INTERNAL,
    EXIT_INVALID_STATE,
    EXIT_LEAK,
    EXIT_NO_RUNTIME,
    EXIT_PREFLIGHT,
    EXIT_REMOTE_UNREACHABLE,
    EXIT_REMOTE_VERIFY,
    EXIT_TEACHER,
    EXIT_VERIFY,
    FtwError,
)

# 09 §8 #2~#13 的 12 条非创建迁移（∅ → drafting 属创建，归 ChatManager，不在表内）。
CONTRACT_TRANSITIONS = [
    ("drafting", "clarifying"),
    ("drafting", "briefing"),   # 09 §8 #2b：一次给全五项直达 briefing（08 §2 边界）
    ("clarifying", "briefing"),
    ("briefing", "clarifying"),
    ("briefing", "approved"),
    ("approved", "staging"),
    ("staging", "briefing"),
    ("staging", "running"),
    ("running", "done"),
    ("running", "failed"),
    ("running", "cancelled"),
    ("clarifying", "cancelled"),
    ("failed", "clarifying"),
]


def test_req_m1_001_invalid_transition_rejected() -> None:
    with pytest.raises(FtwError) as exc:
        validate_transition("drafting", "running")
    assert exc.value.code == 31
    assert "drafting" in exc.value.message
    assert "running" in exc.value.message
    assert "状态机" in (exc.value.hint or "")

    # 13 条合法迁移逐条对照 09 §8，validate 全部通过（StrEnum 成员与裸字符串都可）。
    validate_transition(ConversationState.DRAFTING, ConversationState.CLARIFYING)
    for from_state, to_state in CONTRACT_TRANSITIONS:
        validate_transition(from_state, to_state)

    # 表与 09 §8 完全一致：无多余迁移、无遗漏。
    assert chat.LEGAL_TRANSITIONS == frozenset(CONTRACT_TRANSITIONS)

    # 终态无出边（done 不可再迁移），跨分支直连（briefing→running）同样拒绝。
    with pytest.raises(FtwError) as done_exc:
        validate_transition("done", "running")
    assert done_exc.value.code == 31
    with pytest.raises(FtwError) as branch_exc:
        validate_transition("briefing", "running")
    assert branch_exc.value.code == 31


def test_req_m1_009_enum_sets_match_ddl_check() -> None:
    # 五个枚举与 09 §1 DDL CHECK 逐字一致。
    assert {s.value for s in ConversationState} == {
        "drafting",
        "clarifying",
        "briefing",
        "approved",
        "staging",
        "running",
        "done",
        "failed",
        "cancelled",
    }
    assert {s.value for s in ConversationStage} == {
        "clarify",
        "data",
        "select",
        "codegen",
        "ops",
    }
    assert {r.value for r in MessageRole} == {
        "user",
        "assistant",
        "tool_call",
        "tool_result",
        "system",
        "approval",
    }
    assert {t.value for t in MessageType} == {
        "text",
        "tool_call",
        "tool_result",
        "approval",
        "stage",
        "error",
        "train_report",
    }
    assert {k.value for k in ApprovalKind} == {
        "brief",
        "collect",
        "split",
        "deploy",
        "code",
        "heal",
    }
    # 四个 SSE 事件名与 09 §1 chat_events.event CHECK 逐字一致。
    assert {
        chat.EVENT_STATE_CHANGED,
        chat.EVENT_MESSAGE_APPENDED,
        chat.EVENT_APPROVAL_REQUESTED,
        chat.EVENT_STAGE_ENTERED,
    } == {
        "chat.state.changed",
        "chat.message.appended",
        "chat.approval.requested",
        "chat.stage.entered",
    }


def test_req_m1_009_session_error_codes_and_urns() -> None:
    # 09 §7：码 30/31/32 配三个专用 URN（仿 host-key 先例）。
    assert EXIT_CONVERSATION_NOT_FOUND == 30
    assert EXIT_INVALID_STATE == 31
    assert EXIT_APPROVAL_DECIDED == 32
    assert ERROR_CONVERSATION_NOT_FOUND == "urn:ftflow:error:conversation-not-found"
    assert ERROR_INVALID_STATE == "urn:ftflow:error:invalid-state"
    assert ERROR_APPROVAL_DECIDED == "urn:ftflow:error:approval-decided"


def _round_trip(model: BaseModel) -> BaseModel:
    """model_dump(json) → validate 回来，往返相等（枚举落成字符串仍可校验）。"""
    dumped = model.model_dump(mode="json")
    return type(model).model_validate(dumped)


def test_req_m1_009_text_content_round_trip() -> None:
    content = TextContent(text="还差两件事就能定简报：数据在哪？验收怎么算过？")
    assert content == _round_trip(content)
    assert content.model_dump(mode="json") == {
        "text": "还差两件事就能定简报：数据在哪？验收怎么算过？",
    }


def test_req_m1_009_tool_call_content_round_trip() -> None:
    content = ToolCallContent(
        call_id="call-001",
        name="task.analyze",
        params={"conversation_id": "conv-20261112-100001-0a3f", "user_input": "工单分类"},
    )
    assert content == _round_trip(content)
    assert content.model_dump(mode="json")["name"] == "task.analyze"


def test_req_m1_009_tool_result_content_round_trip() -> None:
    content = ToolResultContent(
        call_id="call-001",
        ok=True,
        summary="缺口 2 项：数据位置与形态、验收判据",
        job_id="job-20261112-100001-77c1",
        exit_code=0,
    )
    assert content == _round_trip(content)
    assert content.model_dump(mode="json")["ok"] is True


def test_req_m1_009_approval_content_round_trip() -> None:
    # 09 §2 示例二：审批卡片。
    content = ApprovalContent(
        approval_id="apr-9f3c21ab",
        kind=ApprovalKind.BRIEF,
        summary="简报已就绪：Qwen2.5-0.5B LoRA 微调工单分类，验收 exact-match≥0.6",
        diff_ref="agent/chat/conv-20261112-100001-0a3f/brief-v1.yaml",
        expires_at="2026-11-12T10:35:00+08:00",
    )
    assert content == _round_trip(content)
    assert content.model_dump(mode="json")["kind"] == "brief"


def test_req_m1_009_stage_content_round_trip() -> None:
    content = StageContent(
        stage=ConversationStage.OPS,
        from_state=ConversationState.STAGING,
        to_state=ConversationState.RUNNING,
        note="train.deploy 起 Job 成功",
    )
    assert content == _round_trip(content)
    assert content.model_dump(mode="json")["stage"] == "ops"


def test_req_m1_009_error_content_round_trip() -> None:
    content = ErrorContent(
        code=17,
        message="工程 cls-addr 已有在跑任务（running），GPU 训练独占",
        retryable=False,
        hint="先 stop 或等终态",
    )
    assert content == _round_trip(content)
    assert content.model_dump(mode="json")["code"] == 17


def test_req_m1_009_train_report_content_round_trip() -> None:
    finding = Finding(
        id="F-001",
        signal="oom",
        severity="error",
        evidence=[
            FindingEvidence(
                path="state/logs/job-xxx.log",
                line=1204,
                text="CUDA out of memory...",
            )
        ],
        conclusion="batch_size=8 超出显存",
        action_taken=[ActionTaken(field="batch_size", before=8, after=4)],
        suggestion="若再次 OOM 需人工评估 seq 并行",
        at="2026-11-12T10:00:00+08:00",
    )
    content = TrainReportContent(
        status="failed",
        elapsed_s=182.5,
        epochs=3,
        final_loss=1.24,
        eval_loss=1.31,
        vram_peak_mib=11229,
        tokens_per_s=820.4,
        findings=[finding],
        evidence=["experiments/exp-001/summary.json", "experiments/exp-001/findings.json"],
        buttons=["回到简报改参数", "补数据提案"],
    )
    assert content == _round_trip(content)
    dumped = content.model_dump(mode="json")
    assert dumped["status"] == "failed"
    assert dumped["findings"][0]["evidence"][0]["line"] == 1204
    assert dumped["findings"][0]["action_taken"][0] == {
        "field": "batch_size",
        "before": 8,
        "after": 4,
    }


def test_req_m1_009_content_missing_required_rejected() -> None:
    # 每个 content 至少缺一个必填字段，Pydantic 拒绝（09 §2「必填」列）。
    with pytest.raises(ValidationError):
        TextContent()  # 缺 text
    with pytest.raises(ValidationError):
        ToolCallContent(call_id="call-001", name="task.analyze")  # 缺 params
    with pytest.raises(ValidationError):
        ToolResultContent(call_id="call-001", ok=True)  # 缺 summary
    with pytest.raises(ValidationError):
        ApprovalContent(  # 缺 expires_at
            approval_id="apr-9f3c21ab", kind=ApprovalKind.BRIEF, summary="简报"
        )
    with pytest.raises(ValidationError):
        StageContent(stage=ConversationStage.OPS)  # 缺 to_state
    with pytest.raises(ValidationError):
        ErrorContent(code=17, message="失败")  # 缺 retryable
    with pytest.raises(ValidationError):
        TrainReportContent(status="succeeded", evidence=["reports/summary.json"])  # 缺 buttons
    # 超长约束（09 §2 括号内限长）：text 8000、summary 500、按钮 20。
    with pytest.raises(ValidationError):
        TextContent(text="x" * 8001)
    with pytest.raises(ValidationError):
        ToolResultContent(call_id="c", ok=True, summary="x" * 501)
    with pytest.raises(ValidationError):
        TrainReportContent(status="failed", evidence=[], buttons=["x" * 21])
    # findings 无证据不出（§3.5 #5）：Finding 的 evidence 必填。
    with pytest.raises(ValidationError):
        Finding(id="F-001", signal="oom", severity="error", conclusion="超显存", at="2026-11-12")


def test_req_m1_009_message_view_type_content_mismatch_rejected() -> None:
    view = MessageView(
        seq=7,
        role=MessageRole.ASSISTANT,
        type=MessageType.TEXT,
        content=TextContent(text="还差两件事…"),
        refs=[],
        ts="2026-11-12T10:02:11+08:00",
    )
    assert view == _round_trip(view)
    # type 与 content 形状不符（type=text 配 tool_call 载荷）在模型层被拒。
    with pytest.raises(ValidationError):
        MessageView(
            seq=8,
            role=MessageRole.TOOL_CALL,
            type=MessageType.TEXT,
            content=ToolCallContent(call_id="c", name="task.analyze", params={}),
            refs=[],
            ts="2026-11-12T10:02:12+08:00",
        )


def test_req_m1_009_approval_record_round_trip() -> None:
    record = ApprovalRecord(
        approval_id="apr-9f3c21ab",
        conversation_id="conv-20261112-100001-0a3f",
        kind=ApprovalKind.BRIEF,
        payload={
            "brief": {
                "background": "客服工单人工分类慢",
                "goal": "exact-match ≥ 0.6",
                "non_goals": ["多语言"],
                "acceptance": [{"criterion": "exact-match", "how_to_verify": "≥0.6"}],
            },
            "project_name": None,
            "spec_ref": "agent/chat/conv-20261112-100001-0a3f/brief-v1.yaml",
        },
        status="approved",
        expires_at="2026-11-12T10:35:00+08:00",
        created_at="2026-11-12T10:05:00+08:00",
        decided_at="2026-11-12T10:06:00+08:00",
        decided_by="gui",
    )
    assert record == _round_trip(record)
    # 默认值照 DDL：status=pending、decided_by=human、decided_at/expires_at 可空。
    payload = {"job_id": "job-1", "findings": [], "plan": [], "reason": "NaN", "recovery_ref": "r"}
    pending = ApprovalRecord(
        approval_id="apr-00000000",
        conversation_id="conv-20261112-100001-0a3f",
        kind=ApprovalKind.HEAL,
        payload=payload,
        created_at="2026-11-12T10:05:00+08:00",
    )
    assert pending.status == "pending"
    assert pending.decided_by == "human"
    assert pending.decided_at is None


def test_message_closed_states_allows_failed_recovery_and_exit_constants() -> None:
    """EXT-02 + EXT-03：MESSAGE_CLOSED_STATES 放行 failed（09 §8 #13），EXIT_* 常量单一来源。"""
    assert chat.MESSAGE_CLOSED_STATES == frozenset(
        {ConversationState.DONE, ConversationState.CANCELLED}
    )
    assert chat.STREAM_TERMINAL_STATES == chat.TERMINAL_STATES
    assert ConversationState.FAILED in chat.STREAM_TERMINAL_STATES
    assert ConversationState.FAILED not in chat.MESSAGE_CLOSED_STATES

    def _conv(state: str) -> chat.Conversation:
        return chat.Conversation(
            id="conv-1",
            title="t",
            state=state,
            stage="clarify",
            project=None,
            job_id=None,
            brief=None,
            created_at="2026-11-12T00:00:00+00:00",
            updated_at="2026-11-12T00:00:00+00:00",
        )

    chat.ensure_message_open(_conv("failed"))
    chat.ensure_message_open(_conv("clarifying"))
    for closed in ("done", "cancelled"):
        with pytest.raises(FtwError) as caught:
            chat.ensure_message_open(_conv(closed))
        assert caught.value.code == EXIT_INVALID_STATE

    assert (
        EXIT_INTERNAL,
        EXIT_PREFLIGHT,
        EXIT_LEAK,
        EXIT_VERIFY,
        EXIT_REMOTE_UNREACHABLE,
        EXIT_BUDGET,
        EXIT_TEACHER,
        EXIT_NO_RUNTIME,
        EXIT_CONCURRENT,
        EXIT_REMOTE_VERIFY,
    ) == (9, 10, 11, 12, 13, 14, 15, 16, 17, 18)
    assert ERROR_APPROVAL_REQUIRED == "urn:ftflow:error:approval-required"
    assert not hasattr(chat, "append_job_stage")
