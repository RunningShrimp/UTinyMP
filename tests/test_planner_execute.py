"""L3 执行链与 staging 自动链（T-M1-12，REQ-M1-008）。

对照基准：docs/design/agent-workflow/08-m1-scope.md §1（第 4/5 轮）、
docs/design/agent-workflow/09-contracts.md §3/§4/§8（#6/#7/#8 迁移）。
执行体一律注入 stub（Executors 组合根装配归批次 4/5）；链的 core 步骤
（new_project / run_import / 画像 / 只读审计）在 tmp workspace 真跑。
预检需要引擎在位：用 conftest 的 fake_engine 假 CLI（预检不拦）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from ftflow.agent.planner import Executors, RuleChatBackend, handle_user_message
from ftflow.agent.tools import TOOL_TRAIN_DEPLOY, TOOL_TRAIN_STOP, run_tool
from ftflow.core import chat, jobs, runner
from ftflow.core.errors import EXIT_APPROVAL, EXIT_SOURCE, FtwError
from ftflow.core.workspace import new_project

ALL_FIVE = "数据在 {data}，基座 Qwen2.5-0.5B，验收 loss<2.0，本机跑 1 小时内，不做多语言"


@dataclass
class StubRunner:
    """注入桩：记录调用并落真实 Job 行（链与 deploy/stop 都经它）。"""

    jobs: list[jobs.Job] = field(default_factory=list)
    stops: list[str] = field(default_factory=list)
    dispatches: list[tuple[str, str]] = field(default_factory=list)

    def start_detached(
        self,
        root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
        port: int | None = None,
        options: Any | None = None,
    ) -> jobs.Job:
        job_id = jobs.next_id()
        jobs.create_job(
            root, job_id, name, kind, f"{command}（stub detached）",
            f"state/logs/{job_id}.log", argv=list(argv or []),
        )
        jobs.mark_running(root, job_id)
        job = jobs.get_job(root, job_id)
        self.jobs.append(job)
        return job

    def stop_job(self, root: Path, job_id: str, grace_s: int = 10) -> dict[str, Any]:
        self.stops.append(job_id)
        jobs.cancel(root, job_id, "stub 人工停止")
        return {"job_id": job_id, "signalled": True, "forced": False}

    def dispatch_train(
        self,
        root: Path,
        project_dir: Path,
        name: str,
        alias: str,
        *,
        method: str | None = None,
        detach: bool = False,
    ) -> jobs.Job:
        self.dispatches.append((name, alias))
        return self.start_detached(root, name, runner.KIND_TRAIN_REMOTE, "remote stub")

    def dispatch_stop(self, root: Path, alias: str, job_id: str) -> dict[str, Any]:
        self.stops.append(job_id)
        jobs.cancel(root, job_id, "stub 远端停止")
        return {"job_id": job_id, "signalled": True, "forced": False}

    def executors(self, root: Path) -> dict[str, Any]:
        return Executors(
            root=root,
            start_detached=self.start_detached,
            stop_job=self.stop_job,
            dispatch_train=self.dispatch_train,
            dispatch_stop=self.dispatch_stop,
        ).as_mapping()


def _new_conversation(root: Path, text: str) -> str:
    conversation, _ = chat.create(root, text[:20], text)
    return conversation.id


def _handle(root: Path, cid: str, text: str, executors: dict[str, Any] | None = None) -> None:
    handle_user_message(root, cid, text, backend=RuleChatBackend(), executors=executors)


def _messages(root: Path, cid: str) -> list[dict[str, Any]]:
    return chat.messages_after(root, cid, 0)


def _to_staging_with_card(root: Path, cid: str, project: str) -> chat.ApprovalRecord:
    """直走到 staging 并挂一张 pending 起训卡（09 §8 路径迁移，#6 的产物由本测试代置）。"""
    for step in ("clarifying", "briefing", "approved", "staging"):
        chat.transition(root, cid, step, actor="planner", reason="走到测试起点")
    return chat.create_approval(
        root, cid, "deploy",
        {
            "project": project,
            "target": "local",
            "preflight": [],
            "scope_key": f"deploy:{project}:local",
        },
        summary="测试起训卡片",
        expires_at=(datetime.now(UTC) + timedelta(days=1)).isoformat(),
    )


# --- ① deploy：有 approved 卡才执行；无卡被拒（码 6）；stub 收到正确参数 --------


def test_deploy_without_approved_card_rejected(workspace: Path) -> None:
    new_project(workspace, "demo", "客服问答", None)
    stub = StubRunner()
    with pytest.raises(FtwError) as denied:
        run_tool(
            TOOL_TRAIN_DEPLOY,
            {"project": "demo", "target": "local", "idempotency_key": "deploy-01"},
            executors=stub.executors(workspace),
        )
    assert denied.value.code == EXIT_APPROVAL
    assert stub.jobs == []  # 被拒不触达执行体


def test_deploy_with_approved_card_calls_stub(
    workspace: Path, fake_engine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine))
    new_project(workspace, "demo", "客服问答", None)
    stub = StubRunner()
    cid = _new_conversation(workspace, "微调 demo 工程分类")
    card = _to_staging_with_card(workspace, cid, project="demo")
    chat.decide_approval(workspace, cid, card.approval_id, "approve")
    _handle(workspace, cid, "开始训练", stub.executors(workspace))

    assert len(stub.jobs) == 1
    assert stub.jobs[0].project == "demo"
    assert stub.jobs[0].kind == runner.KIND_TRAIN
    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "running"
    assert conversation.job_id == stub.jobs[0].id
    calls = [m for m in _messages(workspace, cid) if m["type"] == "tool_call"]
    results = [m for m in _messages(workspace, cid) if m["type"] == "tool_result"]
    assert calls[-1]["content"]["name"] == "train.deploy"
    assert calls[-1]["content"]["params"]["project"] == "demo"
    assert calls[-1]["content"]["params"]["target"] == "local"
    assert results[-1]["content"]["ok"] is True
    assert results[-1]["content"]["job_id"] == stub.jobs[0].id
    replies = [
        m["content"]["text"]
        for m in _messages(workspace, cid)
        if m["role"] == "assistant" and m["type"] == "text"
    ]
    assert any(f"已起训 {stub.jobs[0].id}" in text for text in replies)


def test_train_deploy_replays_same_job(
    workspace: Path, fake_engine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-OPS-005：同幂等键重放回同一 job_id，不起第二个训练。"""
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine))
    new_project(workspace, "demo", "客服问答", None)
    stub = StubRunner()
    params = {"project": "demo", "target": "local", "idempotency_key": "deploy-01"}
    approval = {
        "status": "approved",
        "kind": "deploy",
        "payload": {"project": "demo", "target": "local"},
    }
    first = run_tool(
        TOOL_TRAIN_DEPLOY, dict(params), approval=approval, executors=stub.executors(workspace)
    )
    second = run_tool(
        TOOL_TRAIN_DEPLOY, dict(params), approval=approval, executors=stub.executors(workspace)
    )
    assert first["replayed"] is False and second["replayed"] is True
    assert first["job_id"] == second["job_id"]
    assert len(stub.jobs) == 1


# --- ② staging 链在 tmp workspace 真跑 ------------------------------------------


def test_staging_chain_runs_real_steps(workspace: Path, raw_file: Path) -> None:
    stub = StubRunner()
    cid = _new_conversation(workspace, ALL_FIVE.format(data=raw_file))
    _handle(workspace, cid, ALL_FIVE.format(data=raw_file))
    assert chat.get_conversation(workspace, cid).state == "briefing"
    # 确认回合直接传 Executors dataclass：覆盖组合根的 as_mapping 注入路径
    _handle(
        workspace,
        cid,
        "确认",
        Executors(root=workspace, start_detached=stub.start_detached),
    )

    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "staging"
    assert conversation.project is not None
    project_dir = workspace / "projects" / str(conversation.project)
    assert (project_dir / "project.yaml").is_file()
    assert (project_dir / "datasets" / "source" / "raw.jsonl").is_file()
    assert (project_dir / "reports" / "profile.json").is_file()
    assert (project_dir / "reports" / "leakage.json").is_file()
    # KIND_BUILD stub 被调，job_id 落库且真实存在
    assert len(stub.jobs) == 1
    assert stub.jobs[0].kind == runner.KIND_BUILD
    assert conversation.job_id == stub.jobs[0].id
    assert jobs.get_job(workspace, stub.jobs[0].id).kind == runner.KIND_BUILD
    # 链五步 tool_call/tool_result 成对落库（每回合另有 task.analyze 对，滤掉）
    chain_names = {"code.generate", "data.import", "data.profile", "audit.run", "job.start"}
    calls = [
        m for m in _messages(workspace, cid)
        if m["type"] == "tool_call" and m["content"]["name"] in chain_names
    ]
    call_ids = {c["content"]["call_id"] for c in calls}
    results = [
        m for m in _messages(workspace, cid)
        if m["type"] == "tool_result" and m["content"]["call_id"] in call_ids
    ]
    assert [m["content"]["name"] for m in calls] == [
        "code.generate", "data.import", "data.profile", "audit.run", "job.start",
    ]
    assert len(results) == len(calls)
    assert all(item["content"]["ok"] is True for item in results)
    # staging 摘要 assistant 消息带证据 refs
    summaries = [
        m for m in _messages(workspace, cid)
        if m["role"] == "assistant" and "staging 完成" in str(m["content"].get("text"))
    ]
    assert len(summaries) == 1
    assert f"projects/{conversation.project}/reports/leakage.json" in summaries[0]["refs"]


# --- ③ 链中某步失败（数据文件不存在）→ error 消息 + 回 briefing -----------------


def test_staging_chain_failure_returns_to_briefing(workspace: Path) -> None:
    missing = workspace / "no-such-data.jsonl"
    stub = StubRunner()
    text = ALL_FIVE.format(data=missing)
    cid = _new_conversation(workspace, text)
    _handle(workspace, cid, text)
    _handle(workspace, cid, "确认", stub.executors(workspace))

    conversation = chat.get_conversation(workspace, cid)
    assert conversation.state == "briefing"  # 09 §8 #7：阶段产物被拒
    assert stub.jobs == []  # 链在导入步断掉，构建 Job 没起
    errors = [m for m in _messages(workspace, cid) if m["type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["content"]["code"] == EXIT_SOURCE
    assert errors[0]["content"]["retryable"] is True
    failed = [m for m in _messages(workspace, cid) if m["type"] == "tool_result"]
    assert failed[-1]["content"]["ok"] is False
    # 回 briefing 后重出 pending 简报卡：确认可重走链（工程名冲突递增）
    rows = [
        record for record in chat.list_approvals(workspace, cid)
        if record.kind.value == "brief"
    ]
    assert rows[-1].status == "pending"
    first_project = conversation.project
    assert first_project is not None  # 链第①步已生成的工程留在原地（文件即事实源）
    _handle(workspace, cid, "确认", stub.executors(workspace))
    retried = chat.get_conversation(workspace, cid)
    assert retried.project is not None and retried.project != first_project
    assert retried.project == f"{first_project}-2"


# --- ④ train.stop 经注入 stub；重复调用不二次发信号 ------------------------------


def test_train_stop_idempotent_replay(workspace: Path) -> None:
    stub = StubRunner()
    jobs.create_job(workspace, "job-20261113-100000-stop", "demo", "train.llamafactory",
                    "echo train", "runs/demo/train.log")
    jobs.mark_running(workspace, "job-20261113-100000-stop")
    params = {"job_id": "job-20261113-100000-stop", "idempotency_key": "stop-01"}
    approval = {
        "status": "approved",
        "kind": "deploy",
        "payload": {
            "action": "stop",
            "job_id": "job-20261113-100000-stop",
            "project": "demo",
        },
    }
    first = run_tool(
        TOOL_TRAIN_STOP, dict(params), approval=approval, executors=stub.executors(workspace)
    )
    second = run_tool(
        TOOL_TRAIN_STOP, dict(params), approval=approval, executors=stub.executors(workspace)
    )
    assert first["signalled"] is True and first["status"] == "cancelled"
    assert second["signalled"] is False  # 重放不二次发信号（09 §4 stop 行）
    assert second["status"] == "cancelled"
    assert stub.stops == ["job-20261113-100000-stop"]


def test_code_edit_awaiting_edit_does_not_issue_empty_card(workspace: Path) -> None:
    """EXT-10：规则模式 awaiting_edit=True 时输出友好提示，不发空白 kind=code 审批卡。"""
    from ftflow.core import edits

    new_project(workspace, "demo", "客服售后", None)
    edits.baseline_init(workspace / "projects" / "demo")
    conv, _ = chat.create(workspace, "改码", "改评测脚本")
    cid = conv.id
    chat.transition(workspace, cid, "clarifying", actor="planner", project="demo")
    handle_user_message(workspace, cid, "给 eval.py 加 per-class 指标", backend=RuleChatBackend())
    cards = chat.list_approvals(workspace, cid, kind=chat.ApprovalKind.CODE.value)
    assert cards == []
    replies = [
        m["content"]["text"]
        for m in _messages(workspace, cid)
        if m["role"] == "assistant" and m["type"] == "text"
    ]
    assert any("规则模式" in text and "不发放空内容审批卡片" in text for text in replies)


def test_code_edit_real_proposal_issues_card_with_proposal_id_and_decision_applies(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EXT-10 + EXT-09：非 awaiting 提案发卡写 proposal_id；批准后同回合立即落盘。"""
    from ftflow.agent import code_proposals, planner
    from ftflow.core import edits

    new_project(workspace, "demo", "客服售后", None)
    edits.baseline_init(workspace / "projects" / "demo")
    project_dir = workspace / "projects" / "demo"
    readme_orig = (project_dir / "README.md").read_text(encoding="utf-8")
    real_prop = code_proposals.propose_code_change(
        workspace,
        "demo",
        "给 README.md 加说明",
        files=["README.md"],
        new_contents={"README.md": readme_orig + "\n<!-- external-agent -->\n"},
    )
    assert real_prop["awaiting_edit"] is False

    conv, _ = chat.create(workspace, "改码", "改 README")
    cid = conv.id
    chat.transition(workspace, cid, "clarifying", actor="planner", project="demo")

    monkeypatch.setattr(
        code_proposals,
        "propose_code_change",
        lambda *a, **kw: real_prop,
    )
    handle_user_message(workspace, cid, "给 README.md 加一行说明", backend=RuleChatBackend())
    cards = chat.list_approvals(workspace, cid, kind=chat.ApprovalKind.CODE.value)
    assert len(cards) == 1
    card = cards[0]
    assert card.payload["proposal_id"] == real_prop["proposal_id"]

    # 批准后经 run_decision_consequences 立即落盘，无需等下一条用户消息
    decided = chat.decide_approval(workspace, cid, card.approval_id, "approve", decided_by="gui")
    planner.run_decision_consequences(
        workspace, cid, decided, "approve", executors={"root": workspace}
    )
    assert "<!-- external-agent -->" in (project_dir / "README.md").read_text(encoding="utf-8")
    apply_calls = [
        m
        for m in _messages(workspace, cid)
        if m["type"] == "tool_call" and m["content"]["name"] == "code.apply"
    ]
    assert len(apply_calls) == 1
    # 下一条用户消息正常走澄清/对话，不会被旧 code 卡吞掉
    handle_user_message(workspace, cid, "当前进展如何", backend=RuleChatBackend())
    apply_calls_after = [
        m
        for m in _messages(workspace, cid)
        if m["type"] == "tool_call" and m["content"]["name"] == "code.apply"
    ]
    assert len(apply_calls_after) == 1


def test_request_stop_card_binds_job_id_and_project(workspace: Path) -> None:
    from ftflow.agent import planner

    conv, _ = chat.create(workspace, "停止", "停止任务")
    cid = conv.id
    chat.transition(workspace, cid, "clarifying", actor="planner", project="demo")
    chat.transition(workspace, cid, "briefing", actor="planner")
    chat.transition(workspace, cid, "approved", actor="human")
    chat.transition(workspace, cid, "staging", actor="planner")
    chat.transition(workspace, cid, "running", actor="planner")
    job_id = "job-20261113-100000-run1"
    jobs.create_job(workspace, job_id, "demo", "train", "echo", f"state/logs/{job_id}.log")
    chat.set_job(workspace, cid, job_id)
    conversation = chat.get_conversation(workspace, cid)
    planner._request_stop(workspace, cid, conversation, planner._load_planner_state(workspace, cid))
    cards = chat.list_approvals(workspace, cid, kind=chat.ApprovalKind.DEPLOY.value)
    assert len(cards) == 1
    assert cards[0].payload["job_id"] == job_id
    assert cards[0].payload["project"] == "demo"


def test_request_stop_derives_project_from_job_and_rejects_missing(workspace: Path) -> None:
    from ftflow.agent import planner

    conv, _ = chat.create(workspace, "停止无工程", "派生工程")
    cid = conv.id
    chat.transition(workspace, cid, "clarifying", actor="planner")
    chat.transition(workspace, cid, "briefing", actor="planner")
    chat.transition(workspace, cid, "approved", actor="human")
    chat.transition(workspace, cid, "staging", actor="planner")
    chat.transition(workspace, cid, "running", actor="planner")
    job_id = "job-20261113-100000-drv1"
    jobs.create_job(workspace, job_id, "derived", "train", "echo", f"state/logs/{job_id}.log")
    chat.set_job(workspace, cid, job_id)
    conversation = chat.get_conversation(workspace, cid)
    assert not conversation.project
    planner._request_stop(workspace, cid, conversation, planner._load_planner_state(workspace, cid))
    cards = chat.list_approvals(workspace, cid, kind=chat.ApprovalKind.DEPLOY.value)
    assert len(cards) == 1
    assert cards[0].payload["project"] == "derived"

    conv2, _ = chat.create(workspace, "停止缺任务", "拒绝签发")
    cid2 = conv2.id
    chat.transition(workspace, cid2, "clarifying", actor="planner")
    chat.transition(workspace, cid2, "briefing", actor="planner")
    chat.transition(workspace, cid2, "approved", actor="human")
    chat.transition(workspace, cid2, "staging", actor="planner")
    chat.transition(workspace, cid2, "running", actor="planner")
    chat.set_job(workspace, cid2, "job-missing-0001")
    conversation2 = chat.get_conversation(workspace, cid2)
    planner._request_stop(
        workspace, cid2, conversation2, planner._load_planner_state(workspace, cid2)
    )
    assert chat.list_approvals(workspace, cid2, kind=chat.ApprovalKind.DEPLOY.value) == []
