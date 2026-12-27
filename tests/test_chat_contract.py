"""会话域契约骨架：迁移表、错误码/URN、7 种 content 形状与协议视图（REQ-M1-001/009）。

对照基准是 docs/design/agent-workflow/09-contracts.md §1/§2/§7/§8 与 05-ops.md §4。
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from ftflow.core import chat
from ftflow.core.chat import (
    CID_PATTERN,
    ActionTaken,
    ApprovalContent,
    ApprovalKind,
    ApprovalRecord,
    CardAction,
    ChatCard,
    ConversationStage,
    ConversationState,
    DeepLink,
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

# 09 §8 #2~#13 + ADR-0031 #14 共 14 条非创建迁移（∅ → drafting 属创建，归 ChatManager）。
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
    ("done", "clarifying"),     # ADR-0031 #14：显式重开新迭代
]


def test_req_m1_001_invalid_transition_rejected() -> None:
    with pytest.raises(FtwError) as exc:
        validate_transition("drafting", "running")
    assert exc.value.code == 31
    assert "drafting" in exc.value.message
    assert "running" in exc.value.message
    assert "状态机" in (exc.value.hint or "")

    # 14 条合法迁移逐条对照 09 §8 与 ADR-0031，validate 全部通过（StrEnum 成员与裸字符串都可）。
    validate_transition(ConversationState.DRAFTING, ConversationState.CLARIFYING)
    for from_state, to_state in CONTRACT_TRANSITIONS:
        validate_transition(from_state, to_state)

    # 表与 09 §8 + ADR-0031 完全一致：无多余迁移、无遗漏。
    assert chat.LEGAL_TRANSITIONS == frozenset(CONTRACT_TRANSITIONS)

    # 非法边：done→running、briefing→running、cancelled→clarifying 均拒绝（码 31）。
    for from_state, to_state in (
        ("done", "running"),
        ("briefing", "running"),
        ("cancelled", "clarifying"),
    ):
        with pytest.raises(FtwError) as bad_exc:
            validate_transition(from_state, to_state)
        assert bad_exc.value.code == 31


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
    """ADR-0031：MESSAGE_CLOSED_STATES 仅含 cancelled，放行 done/failed（#14/#13）。"""
    assert chat.MESSAGE_CLOSED_STATES == frozenset({ConversationState.CANCELLED})
    assert chat.STREAM_TERMINAL_STATES == chat.TERMINAL_STATES
    assert ConversationState.DONE in chat.STREAM_TERMINAL_STATES
    assert ConversationState.FAILED in chat.STREAM_TERMINAL_STATES
    assert ConversationState.DONE not in chat.MESSAGE_CLOSED_STATES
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

    for open_state in ("done", "failed", "clarifying"):
        chat.ensure_message_open(_conv(open_state))
    with pytest.raises(FtwError) as caught:
        chat.ensure_message_open(_conv("cancelled"))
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


def test_cid_pattern_matches_generated_and_rejects_bad_ids() -> None:
    import re

    assert re.fullmatch(CID_PATTERN, chat.next_conversation_id())
    assert re.fullmatch(CID_PATTERN, "conv-20261112-100001-0a3f")
    for bad in (
        "conv-../escape",
        "conv-20261112-100001-0A3F",
        "conv-20261112-100001-0a3f\n",
        "conv-20261112-100001-0a3",
    ):
        assert re.fullmatch(CID_PATTERN, bad) is None, bad


def _sample_card() -> ChatCard:
    link = DeepLink(
        view="workspace",
        project="cls-addr",
        step="step-1",
        subview="synth",
        job_id="job-20261227-100001-a1b2",
        report_ref="reports/summary.json",
        label="打开合成向导",
    )
    return ChatCard(
        kind="data_branch",
        title="暂无本地数据",
        summary="可以选择上传、搜索公开数据集或合成蒸馏。",
        payload={"strategy": "synth", "nested": {"counts": [1, 2, 3]}},
        actions=[
            CardAction(id="act-upload", label="上传数据", kind="open_upload"),
            CardAction(id="act-msg", label="合成数据", kind="send_message", text="帮我造数据"),
            CardAction(id="act-link", label="去工作台", kind="deep_link", link=link),
        ],
        links=[link],
    )


def test_text_and_train_report_none_omission_and_round_trip() -> None:
    plain = TextContent(text="x")
    assert plain.model_dump() == {"text": "x"}
    assert plain.model_dump(mode="json") == {"text": "x"}
    assert plain == _round_trip(plain)

    with_empty = TextContent(text="x", cards=[], links=[])
    assert with_empty.model_dump(mode="json") == {"text": "x", "cards": [], "links": []}

    card = _sample_card()
    rich = TextContent(text="已生成卡片", cards=[card], links=card.links)
    assert rich == _round_trip(rich)
    view = MessageView(
        seq=1,
        role=MessageRole.ASSISTANT,
        type=MessageType.TEXT,
        content=rich,
        refs=[],
        ts="2026-12-27T10:00:00+00:00",
    )
    assert view == _round_trip(view)
    assert set(view.model_dump(mode="json").keys()) == {
        "seq",
        "role",
        "type",
        "content",
        "refs",
        "ts",
    }

    report_no_links = TrainReportContent(
        status="succeeded", evidence=["reports/summary.json"], buttons=["查看日志"]
    )
    dumped_no_links = report_no_links.model_dump(mode="json")
    assert "links" not in dumped_no_links
    assert "elapsed_s" in dumped_no_links and dumped_no_links["elapsed_s"] is None
    assert "final_loss" in dumped_no_links and dumped_no_links["final_loss"] is None
    assert report_no_links == _round_trip(report_no_links)

    report_with_links = TrainReportContent(
        status="succeeded",
        evidence=["reports/summary.json"],
        buttons=["去评测"],
        links=card.links,
    )
    dumped_with_links = report_with_links.model_dump(mode="json")
    assert dumped_with_links["links"] == [link.model_dump(mode="json") for link in card.links]
    assert report_with_links == _round_trip(report_with_links)


def test_deep_link_strict_validation() -> None:
    ok = DeepLink(
        view="workspace",
        project="demo-app",
        step="step-5",
        subview="logs",
        job_id="job_01.a-b",
        report_ref="experiments/exp-001/summary.json",
        label="查看日志",
    )
    assert ok == _round_trip(ok)
    assert DeepLink(view="home", report_ref="a..b/c.d").report_ref == "a..b/c.d"

    for bad_kwargs in (
        {"view": "external"},
        {"view": "workspace", "extra_field": 1},
        {"view": "workspace", "project": "Demo"},
        {"view": "workspace", "project": "../evil"},
        {"view": "workspace", "project": "a/b"},
        {"view": "workspace", "step": "step-6"},
        {"view": "workspace", "subview": "unknown"},
        {"view": "workspace", "job_id": "job/1"},
        {"view": "workspace", "job_id": "job 1"},
        {"view": "workspace", "job_id": ""},
        {"view": "workspace", "job_id": "j" * 65},
        {"view": "workspace", "job_id": "job-1\n"},
    ):
        with pytest.raises(ValidationError):
            DeepLink.model_validate(bad_kwargs)

    for bad_ref in (
        "..",
        ".",
        "a/../b",
        "a/./b",
        "/abs/path",
        "a/b/",
        "a//b",
        "%2e%2e/secret",
        "http://evil",
        "a\\b",
        "a b",
        "a\x00b",
        "a/b\n",
        "x" * 257,
    ):
        with pytest.raises(ValidationError, match="."):
            DeepLink(view="workspace", report_ref=bad_ref)


def test_card_action_and_chat_card_bounds() -> None:
    link = DeepLink(view="playground", project="demo-app")
    assert CardAction(id="re", label="重开", kind="reopen").kind == "reopen"
    assert CardAction(id="up", label="上传", kind="open_upload").kind == "open_upload"

    for bad_action in (
        {"id": "m", "label": "发", "kind": "send_message"},
        {"id": "m", "label": "发", "kind": "send_message", "text": "   "},
        {"id": "l", "label": "跳", "kind": "deep_link"},
        {"id": "x" * 49, "label": "重开", "kind": "reopen"},
        {"id": "", "label": "重开", "kind": "reopen"},
        {"id": "r", "label": "x" * 25, "kind": "reopen"},
        {"id": "r", "label": "", "kind": "reopen"},
        {"id": "m", "label": "发", "kind": "send_message", "text": "x" * 501},
    ):
        with pytest.raises(ValidationError):
            CardAction.model_validate(bad_action)

    # 32 键、depth=4 允许；超键数/超深度/超字节/NaN/非 JSON 值拒绝
    ok_payload: dict[str, object] = {f"k{i}": i for i in range(32)}
    assert ChatCard(kind="post_train", title="t", payload=ok_payload).payload == ok_payload
    depth4 = {"a": {"b": {"c": {"d": 1}}}}
    assert ChatCard(kind="post_train", title="t", payload=depth4).payload == depth4

    for bad_payload in (
        {f"k{i}": i for i in range(33)},
        {"nested": {f"k{i}": i for i in range(33)}},
        {"a": {"b": {"c": {"d": {"e": 1}}}}},
        {"a": [[[{"x": 1}]]]},
        {"a": (((("x",),),),)},
        {"big": "中" * 5500},
        {"nan": float("nan")},
        {"inf": float("inf")},
        {"obj": object()},
    ):
        with pytest.raises(ValidationError):
            ChatCard(kind="post_train", title="t", payload=bad_payload)  # type: ignore[arg-type]

    for bad_card in (
        {"kind": "unknown", "title": "t"},
        {"kind": "post_train", "title": ""},
        {"kind": "post_train", "title": "x" * 81},
        {"kind": "post_train", "title": "t", "summary": "x" * 301},
        {
            "kind": "post_train",
            "title": "t",
            "actions": [CardAction(id=f"a{i}", label="重开", kind="reopen") for i in range(9)],
        },
        {"kind": "post_train", "title": "t", "links": [link] * 9},
    ):
        with pytest.raises(ValidationError):
            ChatCard.model_validate(bad_card)

    card = _sample_card()
    with pytest.raises(ValidationError):
        TextContent(text="x", cards=[card] * 9)
    with pytest.raises(ValidationError):
        TextContent(text="x", links=[link] * 13)
    with pytest.raises(ValidationError):
        TrainReportContent(status="succeeded", evidence=[], buttons=[], links=[link] * 13)


def test_chat_card_payload_nested_keys_cycles_exact_bytes_and_dag_cap() -> None:
    import json

    for bad_keys in (
        {"nested": {1: "int", "1": "str"}},
        {"nested": {None: 1}},
        {"nested": {True: 1}},
        {"nested": {1.5: 1}},
        {"nested": [{1: "in-list"}]},
        {"nested": ({1: "in-tuple"},)},
    ):
        with pytest.raises(ValidationError, match="字符串"):
            ChatCard(kind="post_train", title="t", payload=bad_keys)  # type: ignore[arg-type]

    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict
    cyclic_list: list[object] = []
    cyclic_list.append(cyclic_list)
    for cyclic in (cyclic_dict, {"c": cyclic_list}):
        with pytest.raises(ValidationError):
            ChatCard(kind="post_train", title="t", payload=cyclic)

    overhead = len(json.dumps({"big": ""}, ensure_ascii=False).encode("utf-8"))
    exact_ok = {"big": "a" * (chat.CARD_PAYLOAD_MAX_BYTES - overhead)}
    assert len(json.dumps(exact_ok, ensure_ascii=False).encode("utf-8")) == 16_384
    assert ChatCard(kind="post_train", title="t", payload=exact_ok).payload == exact_ok

    exact_over = {"big": "a" * (chat.CARD_PAYLOAD_MAX_BYTES - overhead + 1)}
    assert len(json.dumps(exact_over, ensure_ascii=False).encode("utf-8")) == 16_385
    with pytest.raises(ValidationError):
        ChatCard(kind="post_train", title="t", payload=exact_over)

    # depth=4 共享引用 DAG：总节点数超 CARD_PAYLOAD_MAX_NODES 时在 json.dumps 前拒绝
    leaf = [1, 2, 3, 4]
    lvl3 = [leaf] * 10
    lvl2 = [lvl3] * 10
    with pytest.raises(ValidationError, match=str(chat.CARD_PAYLOAD_MAX_NODES)):
        ChatCard(kind="post_train", title="t", payload={"dag": lvl2})
