"""Job 终态回填与会话报告（T-M1-13）。

对照基准：docs/design/agent-workflow/05-ops.md §5（train_report 最简版）、
docs/design/agent-workflow/09-contracts.md §2（stage/train_report 形状）、
§8 #9/#10/#11（终态迁移：succeeded→done、failed 要诊断先回话、cancelled）。
supervisor 钩子走 service.notify_job_terminal（stop_job 终态落点）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ftflow.agent.planner import on_job_terminal as planner_on_job_terminal
from ftflow.core import chat, jobs, vram
from ftflow.core.workspace import init_workspace
from ftflow.supervisor import service

JID = "job-20261113-100000-rept"
BUILD_JID = "job-20261113-090000-bld"
RUN_DIR = "experiments/exp-001"
LOG_REL = "runs/demo/train.log"

PATH_TO_STATE: dict[str, list[str]] = {
    "staging": ["clarifying", "briefing", "approved", "staging"],
    "running": ["clarifying", "briefing", "approved", "staging", "running"],
}


@pytest.fixture(autouse=True)
def _clean_listeners() -> Any:
    """监听器与远端预检钩子是进程级注册表：每个用例前后清空，防串场。"""
    chat._JOB_LISTENERS.clear()
    chat.register_remote_deploy_preflight(None)
    try:
        yield
    finally:
        chat._JOB_LISTENERS.clear()
        chat.register_remote_deploy_preflight(None)


def _walk(root: Path, cid: str, target: str, job_id: str | None = None) -> None:
    for step in PATH_TO_STATE[target]:
        chat.transition(
            root, cid, step, actor="planner", reason="走到测试起点",
            project="demo" if step == "staging" else None,
            job_id=job_id if step in ("staging", "running") else None,
            stage="codegen" if step == "staging" else ("ops" if step == "running" else None),
        )


def _fake_project(root: Path) -> str:
    from ftflow.core.workspace import new_project

    new_project(root, "demo", "客服问答", None)
    return "demo"


def _fake_run_artifacts(root: Path, *, failed: bool) -> None:
    """伪五件套：summary.json / vram.json / 日志（含一行引擎指标）。"""
    base = root / "projects" / "demo" / RUN_DIR
    base.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "job_id": JID, "status": "failed" if failed else "succeeded",
        "exit_code": 1 if failed else 0, "duration_s": 12.5, "run_dir": RUN_DIR,
    }
    (base / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False), encoding="utf-8"
    )
    (base / vram.FILE_NAME).write_text(json.dumps({"peak_mib": 9037}), encoding="utf-8")
    if failed:
        (base / "error.json").write_text(
            json.dumps({"code": "OOM", "message": "CUDA out of memory", "exit_code": 1},
                       ensure_ascii=False),
            encoding="utf-8",
        )
        (base / "recovery.json").write_text(
            json.dumps({"attempts": [{"exit_code": 1, "action": "no_retry"}]}), encoding="utf-8"
        )
    log_path = root / LOG_REL
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "train start\n"
        "{'loss': 1.234, 'epoch': 1.0, 'learning_rate': 0.0001, 'grad_norm': 1.0}\n"
        "exit=1\n" if failed else
        "train start\n"
        "{'loss': 1.234, 'epoch': 1.0, 'learning_rate': 0.0001, 'grad_norm': 1.0}\n"
        "exit=0\n",
        encoding="utf-8",
    )


def _fabricate_job(root: Path, project: str) -> None:
    jobs.create_job(
        root, JID, project, "train.llamafactory", "echo train", LOG_REL, run_dir=RUN_DIR
    )
    jobs.mark_running(root, JID)


def _messages(root: Path, cid: str) -> list[dict[str, Any]]:
    return chat.messages_after(root, cid, 0)


# --- ① running + succeeded：stage 消息 refs 落地 + train_report 成功 + done -----


def test_terminal_success_reports_and_marks_done(tmp_path: Path) -> None:
    root = tmp_path
    init_workspace(root, "ws")
    _fake_project(root)
    _fake_run_artifacts(root, failed=False)
    _fabricate_job(root, "demo")
    conversation, _ = chat.create(root, "客服问答微调", "用 demo 数据微调")
    cid = conversation.id
    _walk(root, cid, "running", job_id=JID)
    chat.register_job_listener(planner_on_job_terminal)

    refs = [
        f"projects/demo/{RUN_DIR}/summary.json",
        LOG_REL,
    ]
    message = chat.on_job_terminal(root, JID, "succeeded", summary="训练完成", refs=refs)
    assert message is not None
    for item in message["refs"]:
        assert (root / item).is_file()

    stages = [m for m in _messages(root, cid) if m["type"] == "stage"]
    assert len(stages) == 1
    assert stages[0]["content"]["note"].startswith(f"{JID} succeeded")
    reports = [m for m in _messages(root, cid) if m["type"] == "train_report"]
    assert len(reports) == 1
    report = reports[0]["content"]
    assert report["status"] == "succeeded"
    assert report["final_loss"] == 1.234  # 日志指标行解析
    assert report["elapsed_s"] == 12.5  # summary.json
    assert report["vram_peak_mib"] == 9037  # vram.json
    assert report["evidence"] and all((root / item).is_file() for item in report["evidence"])
    assert chat.get_conversation(root, cid).state == "done"  # 09 §8 #9


# --- ② running + failed：core 不迁移；listener 被调；诊断回话后 failed ----------


def test_terminal_failure_waits_for_diagnosis_then_fails(tmp_path: Path) -> None:
    root = tmp_path
    init_workspace(root, "ws")
    _fake_project(root)
    _fake_run_artifacts(root, failed=True)
    _fabricate_job(root, "demo")
    conversation, _ = chat.create(root, "客服问答微调", "用 demo 数据微调")
    cid = conversation.id
    _walk(root, cid, "running", job_id=JID)

    calls: list[tuple[str, str, str]] = []
    chat.register_job_listener(lambda r, c, j, s: calls.append((c, j, s)))
    chat.on_job_terminal(root, JID, "failed", summary="exit 1",
                         refs=[f"projects/demo/{RUN_DIR}/error.json", LOG_REL])

    assert calls == [(cid, JID, "failed")]  # listener 被调
    stages = [m for m in _messages(root, cid) if m["type"] == "stage"]
    assert len(stages) == 1
    assert "needs_diagnose" in stages[0]["content"]["note"]
    # core 策略不迁移（09 §8 #10：诊断结论先回话）
    assert chat.get_conversation(root, cid).state == "running"
    assert not [m for m in _messages(root, cid) if m["type"] == "train_report"]

    # planner 回调：只读诊断 → train_report(失败) → failed
    recovery_before = (root / "projects" / "demo" / RUN_DIR / "recovery.json").read_text(
        encoding="utf-8"
    )
    planner_on_job_terminal(root, cid, JID, "failed")

    reports = [m for m in _messages(root, cid) if m["type"] == "train_report"]
    assert len(reports) == 1
    report = reports[0]["content"]
    assert report["status"] == "failed"
    assert report["findings"], "诊断 findings 非空"
    evidence_paths = set(report["evidence"]) | {
        item["path"] for item in report["findings"][0]["evidence"]
    }
    assert f"projects/demo/{RUN_DIR}/error.json" in evidence_paths
    assert LOG_REL in evidence_paths  # G-CHAT-005：refs 含日志路径
    # 只读诊断不落任何白名单外参数 diff：recovery.json 无 before/after 之外的键且文件不动
    attempts = json.loads(recovery_before)["attempts"]
    assert all(
        not {"before", "after", "fixes"} & set(entry) for entry in attempts
    )
    assert (
        root / "projects" / "demo" / RUN_DIR / "recovery.json"
    ).read_text(encoding="utf-8") == recovery_before
    assert chat.get_conversation(root, cid).state == "failed"  # 09 §8 #10 迁移完成


def test_terminal_failure_leaves_spec_untouched(tmp_path: Path) -> None:
    """白名单外参数 diff 为空的强断言：诊断前后 project.yaml 字节一致。"""
    root = tmp_path
    init_workspace(root, "ws")
    _fake_project(root)
    _fake_run_artifacts(root, failed=True)
    _fabricate_job(root, "demo")
    conversation, _ = chat.create(root, "客服问答微调", "用 demo 数据微调")
    cid = conversation.id
    _walk(root, cid, "running", job_id=JID)
    spec_before = (root / "projects" / "demo" / "project.yaml").read_bytes()
    chat.on_job_terminal(root, JID, "failed", summary="exit 1", refs=[LOG_REL])
    planner_on_job_terminal(root, cid, JID, "failed")
    assert (root / "projects" / "demo" / "project.yaml").read_bytes() == spec_before


# --- ③ staging + succeeded：kind=deploy pending 卡自动创建（M1 确定性规则）-------


def test_build_success_creates_deploy_card_once(tmp_path: Path) -> None:
    root = tmp_path
    init_workspace(root, "ws")
    _fake_project(root)
    jobs.create_job(
        root, BUILD_JID, "demo", "data.build", "echo build", "runs/demo/build.log",
        run_dir=RUN_DIR,
    )
    jobs.mark_running(root, BUILD_JID)
    conversation, _ = chat.create(root, "客服问答微调", "用 demo 数据微调")
    cid = conversation.id
    _walk(root, cid, "staging", job_id=BUILD_JID)

    chat.on_job_terminal(root, BUILD_JID, "succeeded", summary="构建完成",
                         refs=[LOG_REL])
    cards = [
        record for record in chat.list_approvals(root, cid)
        if record.kind.value == "deploy"
    ]
    assert len(cards) == 1
    assert cards[0].status == "pending"
    assert cards[0].payload["project"] == "demo"
    assert cards[0].payload["target"] == "local"
    codes = {check["code"] for check in cards[0].payload["preflight"]}
    assert "METHOD" in codes  # M1 至少 METHOD/ENGINE 两项真实检查
    assert any(code.startswith("ENGINE") or code == "NO_ENGINE" for code in codes)
    assert any(check["ok"] is None for check in cards[0].payload["preflight"])  # n/a 项

    # 幂等：同 (job_id, status) 重放不重复落消息、不重复建卡
    chat.on_job_terminal(root, BUILD_JID, "succeeded", summary="构建完成", refs=[LOG_REL])
    assert len([r for r in chat.list_approvals(root, cid) if r.kind.value == "deploy"]) == 1
    assert len([m for m in _messages(root, cid) if m["type"] == "stage"]) == 1

    # 崩溃窗口：stage 消息已提交、deploy 卡未建 → 重试补建卡片，消息仍只有一条
    connection = chat._connect(root)
    try:
        connection.execute("DELETE FROM approvals")
        connection.commit()
    finally:
        connection.close()
    chat.on_job_terminal(root, BUILD_JID, "succeeded", summary="构建完成", refs=[LOG_REL])
    repaired = [r for r in chat.list_approvals(root, cid) if r.kind.value == "deploy"]
    assert len(repaired) == 1
    assert repaired[0].payload["scope_key"] == "deploy:demo:local"
    assert len([m for m in _messages(root, cid) if m["type"] == "stage"]) == 1


# --- ④ supervisor 钩子异常不影响 Job 状态 --------------------------------------


def test_supervisor_hook_survives_listener_exception(tmp_path: Path) -> None:
    root = tmp_path
    init_workspace(root, "ws")
    _fake_project(root)
    _fabricate_job(root, "demo")
    conversation, _ = chat.create(root, "客服问答微调", "用 demo 数据微调")
    cid = conversation.id
    _walk(root, cid, "running", job_id=JID)

    def _raisefn(r: Path, c: str, j: str, s: str) -> None:
        raise RuntimeError("listener 故障")

    chat.register_job_listener(_raisefn)
    # 伪 pid 文件：目标进程/进程组不存在，stop 只落状态不发真信号
    service.write_pid_file(root, JID, 999999, 999999)
    result = service.stop_job(root, JID)  # 钩子异常不得外泄

    assert result["status"] == "cancelled"
    assert jobs.get_job(root, JID).status == "cancelled"  # 终态照落
    stages = [m for m in _messages(root, cid) if m["type"] == "stage"]
    assert len(stages) == 1  # 钩子挂了监听器，stage 行照常落库


def test_build_success_remote_target_uses_single_slot_hook_and_catches_ftw_error(
    tmp_path: Path,
) -> None:
    import yaml

    from ftflow.core.errors import FtwError
    from ftflow.core.workspace import NewProjectOptions, new_project

    root = tmp_path
    init_workspace(root, "ws")
    new_project(root, "demo", "远端问答", None, options=NewProjectOptions(target="gpu198"))
    jobs.create_job(root, BUILD_JID, "demo", "data.build", "echo build", "runs/demo/build.log")
    jobs.mark_running(root, BUILD_JID)
    conv, _ = chat.create(root, "远端", "用 demo 远端微调")
    _walk(root, conv.id, "staging", job_id=BUILD_JID)

    # 1) 未注册远端预检器时回退 n/a (ok=None)，不报错
    card_unregistered = chat._create_deploy_card(root, conv.id, "demo")
    assert card_unregistered.payload["target"] == "gpu198"
    assert card_unregistered.payload["scope_key"] == "deploy:demo:gpu198"
    assert card_unregistered.payload["preflight"][0]["ok"] is None
    msgs = [m for m in _messages(root, conv.id) if m["type"] == "approval"]
    assert "target=gpu198" in msgs[-1]["content"]["summary"]

    # 2) 单槽位覆写：只调用最后注册的预检器
    calls: list[str] = []

    def _first(r: Path, p: str, t: str) -> list[dict[str, Any]]:
        calls.append("first")
        return []

    def _second(r: Path, p: str, t: str) -> list[dict[str, Any]]:
        calls.append(f"second:{p}:{t}")
        return [{"code": "REMOTE_PREFLIGHT", "ok": True, "message": "ok", "hint": ""}]

    chat.register_remote_deploy_preflight(_first)
    chat.register_remote_deploy_preflight(_second)
    conv2, _ = chat.create(root, "远端2", "用 demo 远端微调")
    _walk(root, conv2.id, "staging", job_id=BUILD_JID)
    card_hook = chat._create_deploy_card(root, conv2.id, "demo")
    assert calls == ["second:demo:gpu198"]
    assert card_hook.payload["preflight"][0]["ok"] is True

    # 3) 钩子抛 FtwError 时不中断 on_job_terminal，落 ok=False 检查项
    def _boom(r: Path, p: str, t: str) -> list[dict[str, Any]]:
        raise FtwError("SSH 不可达", code=13, hint="检查隧道")

    chat.register_remote_deploy_preflight(_boom)
    boom_jid = f"{BUILD_JID}-boom"
    jobs.create_job(root, boom_jid, "demo", "data.build", "echo build", "runs/demo/build.log")
    jobs.mark_running(root, boom_jid)
    conv3, _ = chat.create(root, "远端3", "用 demo 远端微调")
    _walk(root, conv3.id, "staging", job_id=boom_jid)
    chat.on_job_terminal(root, boom_jid, "succeeded", summary="构建完成", refs=[])
    cards3 = [r for r in chat.list_approvals(root, conv3.id) if r.kind.value == "deploy"]
    assert len(cards3) == 1
    assert cards3[0].payload["preflight"] == [
        {"code": "REMOTE_PREFLIGHT", "ok": False, "message": "SSH 不可达", "hint": "检查隧道"}
    ]

    # 4) 坏 YAML / 非 dict / 非法 target / 缺失文件一律回退 local
    manifest = root / "projects" / "demo" / "project.yaml"
    for content in (
        ":::not-yaml",
        "- a\n- b\n",
        yaml.safe_dump({"training": {"target": "../evil"}}),
        yaml.safe_dump({"training": {"target": "a/b"}}),
        yaml.safe_dump({"training": {"target": "a\\b"}}),
        yaml.safe_dump({"training": {"target": 123}}),
        None,
    ):
        if content is None:
            manifest.unlink(missing_ok=True)
        else:
            manifest.write_text(content, encoding="utf-8")
        assert chat._read_project_target(root, "demo") == "local"


def test_read_project_target_rejects_traversal_symlink_and_bad_targets(tmp_path: Path) -> None:
    import yaml

    from ftflow.core.workspace import NewProjectOptions, new_project

    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "常规", None)
    new_project(
        tmp_path, "target-proj", "远端", None, options=NewProjectOptions(target="gpu198")
    )
    assert chat._read_project_target(tmp_path, "target-proj") == "gpu198"
    assert chat._read_project_target(tmp_path, "a/../target-proj") == "local"
    assert chat._read_project_target(tmp_path, "a/../b") == "local"

    manifest = tmp_path / "projects" / "demo" / "project.yaml"
    for bad_target in ("..", "gpu\n198"):
        manifest.write_text(
            yaml.safe_dump({"training": {"target": bad_target}}), encoding="utf-8"
        )
        assert chat._read_project_target(tmp_path, "demo") == "local"

    outside = tmp_path / "target.yaml"
    outside.write_text(yaml.safe_dump({"training": {"target": "gpu198"}}), encoding="utf-8")
    manifest.unlink()
    manifest.symlink_to(outside)
    assert chat._read_project_target(tmp_path, "demo") == "local"


# --- M2-C Task 3：staging 选型/无数据脚手架/严格审批匹配/DONE 后训练动作 --------


class _M2cStubRunner:
    def __init__(self) -> None:
        self.jobs: list[jobs.Job] = []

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
            root, job_id, name, kind, f"{command} (stub)", f"state/logs/{job_id}.log",
            argv=list(argv or []),
        )
        jobs.mark_running(root, job_id)
        job = jobs.get_job(root, job_id)
        self.jobs.append(job)
        return job


def _walk_done(root: Path, cid: str, job_id: str) -> None:
    _walk(root, cid, "running", job_id=job_id)
    chat.transition(root, cid, "done", actor="planner", reason="训练完成")


def _write_clean_splits(root: Path, project: str) -> None:
    splits = root / "projects" / project / "datasets" / "validated"
    splits.mkdir(parents=True, exist_ok=True)
    (splits / "train.jsonl").write_text(
        json.dumps({"prompt": "你好请问有什么可以帮您", "response": "你好！"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    (splits / "valid.jsonl").write_text(
        json.dumps({"prompt": "退货流程怎么办理请问", "response": "请提供单号"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    (splits / "test.jsonl").write_text(
        json.dumps({"prompt": "配送时间一般要多久呢", "response": "48小时内"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )


def test_terminal_success_report_includes_links_and_short_buttons(tmp_path: Path) -> None:
    root = tmp_path
    init_workspace(root, "ws")
    _fake_project(root)
    _fake_run_artifacts(root, failed=False)
    _fabricate_job(root, "demo")
    conv, _ = chat.create(root, "链接检查", "微调")
    _walk(root, conv.id, "running", job_id=JID)
    chat.register_job_listener(planner_on_job_terminal)
    chat.on_job_terminal(root, JID, "succeeded", summary="完成", refs=[LOG_REL])
    report = [m for m in _messages(root, conv.id) if m["type"] == "train_report"][-1]["content"]
    assert all(len(btn) <= 20 for btn in report["buttons"])
    links = report.get("links") or []
    keys = {(item["view"], item.get("subview")) for item in links}
    assert ("workspace", "logs") in keys
    assert ("workspace", "series") in keys
    assert ("workspace", "eval") in keys
    assert ("playground", None) in keys
    assert ("workspace", "export") in keys


def test_executors_exposes_optional_target_and_preflight_preserving_setdefault(
    tmp_path: Path,
) -> None:
    from ftflow.agent.planner import Executors
    from ftflow.agent.tools import EXEC_LIST_TARGETS, EXEC_PREFLIGHT_REMOTE

    empty_map = Executors(root=tmp_path).as_mapping()
    assert EXEC_LIST_TARGETS not in empty_map
    assert EXEC_PREFLIGHT_REMOTE not in empty_map
    empty_map.setdefault(EXEC_LIST_TARGETS, lambda _r: [])
    empty_map.setdefault(EXEC_PREFLIGHT_REMOTE, lambda _r, _p, _t: [])
    assert callable(empty_map[EXEC_LIST_TARGETS])
    assert callable(empty_map[EXEC_PREFLIGHT_REMOTE])

    def list_fn(_r: Path) -> list[dict[str, Any]]:
        return [{"alias": "gpu198"}]

    def preflight_fn(_r: Path, _p: str, _t: str) -> list[dict[str, Any]]:
        return []

    full_map = Executors(
        root=tmp_path, list_targets=list_fn, preflight_remote=preflight_fn
    ).as_mapping()
    assert full_map[EXEC_LIST_TARGETS] is list_fn
    assert full_map[EXEC_PREFLIGHT_REMOTE] is preflight_fn


def test_approved_card_strict_action_match(tmp_path: Path) -> None:
    from ftflow.agent.planner import _approved_card

    init_workspace(tmp_path, "ws")
    conv, _ = chat.create(tmp_path, "卡匹配", "测试")
    cid = conv.id
    for payload in (
        {"project": "demo"},
        {"project": "demo", "action": ""},
        {"project": "demo", "action": "train"},
        {"project": "demo", "action": "eval"},
        {"project": "demo", "action": "export"},
        {"project": "demo", "action": "stop"},
    ):
        card = chat.create_approval(
            tmp_path, cid, "deploy", payload,
            summary="test", expires_at="2099-01-01T00:00:00+00:00",
        )
        chat.decide_approval(tmp_path, cid, card.approval_id, "approve")

    train_card = _approved_card(tmp_path, cid, action=None)
    assert train_card is not None and train_card.payload.get("action") == "train"
    assert _approved_card(tmp_path, cid, action="eval").payload["action"] == "eval"  # type: ignore[union-attr]
    assert _approved_card(tmp_path, cid, action="export").payload["action"] == "export"  # type: ignore[union-attr]
    assert _approved_card(tmp_path, cid, action="stop").payload["action"] == "stop"  # type: ignore[union-attr]
    assert _approved_card(tmp_path, cid, action="unknown") is None


def test_staging_selector_and_no_data_scaffold(tmp_path: Path) -> None:
    import yaml

    from ftflow.agent.planner import (
        SLOT_DATA_STRATEGY,
        SLOT_TARGET,
        RuleChatBackend,
        handle_user_message,
    )

    init_workspace(tmp_path, "ws")
    stub = _M2cStubRunner()
    executors = {"root": tmp_path, "start_detached": stub.start_detached}

    # 1) 无数据 synth 脚手架：跳过导入/构建，发 data_branch 卡并回 CLARIFYING（无 pending 卡）
    conv, _ = chat.create(tmp_path, "synth-demo", "我想做客服微调")
    cid = conv.id
    handle_user_message(
        tmp_path, cid, "没有数据，想造数据，基座 auto",
        backend=RuleChatBackend(), executors=executors,
    )
    state_file = tmp_path / "agent" / "chat" / cid / "planner-state.json"
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved[SLOT_DATA_STRATEGY] == "synth"
    assert SLOT_DATA_STRATEGY not in saved["slots"]
    first_cards = [
        c for m in _messages(tmp_path, cid)
        if m["role"] == "assistant" and m["type"] == "text"
        for c in (m["content"].get("cards") or [])
    ]
    assert any(card["kind"] == "data_branch" for card in first_cards)

    handle_user_message(tmp_path, cid, "跳过", backend=RuleChatBackend(), executors=executors)
    handle_user_message(tmp_path, cid, "跳过", backend=RuleChatBackend(), executors=executors)
    assert chat.get_conversation(tmp_path, cid).state == "briefing"
    handle_user_message(tmp_path, cid, "确认", backend=RuleChatBackend(), executors=executors)
    after = chat.get_conversation(tmp_path, cid)
    assert after.state == "clarifying"
    assert after.project is not None
    assert chat.list_approvals(tmp_path, cid, kind="brief", status="pending") == []
    assert json.loads(state_file.read_text(encoding="utf-8"))["scaffold_project"] == after.project
    assert stub.jobs == []  # 跳过 KIND_BUILD
    tool_names = [
        m["content"]["name"] for m in _messages(tmp_path, cid) if m["type"] == "tool_call"
    ]
    assert "code.generate" in tool_names
    assert "selector.recommend" in tool_names
    assert "data.import" not in tool_names
    assert "data.profile" not in tool_names
    assert "audit.run" not in tool_names
    assistant_links = [
        lnk for m in _messages(tmp_path, cid)
        if m["role"] == "assistant" and m["type"] == "text"
        for lnk in (m["content"].get("links") or [])
    ]
    assert any(
        lnk.get("subview") == "synth" and lnk.get("project") == after.project
        for lnk in assistant_links
    )

    # 2) 远端 target + 真数据：selector.recommend 仅记 warning 不改写 project.yaml
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"instruction":"hi","output":"hello"}\n', encoding="utf-8")
    conv2, _ = chat.create(tmp_path, "remote-demo", "远端微调")
    cid2 = conv2.id
    handle_user_message(
        tmp_path, cid2,
        f"数据在 {raw}，基座 Qwen2.5-0.5B，验收 loss<2.0，本机 1 小时，不做多语言",
        backend=RuleChatBackend(), executors=executors,
    )
    st2_path = tmp_path / "agent" / "chat" / cid2 / "planner-state.json"
    st2 = json.loads(st2_path.read_text(encoding="utf-8"))
    st2[SLOT_TARGET] = "gpu198"
    st2_path.write_text(json.dumps(st2, ensure_ascii=False), encoding="utf-8")
    handle_user_message(tmp_path, cid2, "确认", backend=RuleChatBackend(), executors=executors)
    after2 = chat.get_conversation(tmp_path, cid2)
    assert after2.state == "staging" and after2.project is not None
    spec_data = yaml.safe_load(
        (tmp_path / "projects" / after2.project / "project.yaml").read_text(encoding="utf-8")
    )
    assert spec_data["training"]["target"] == "gpu198"
    calls2 = [m["content"]["name"] for m in _messages(tmp_path, cid2) if m["type"] == "tool_call"]
    assert "selector.recommend" in calls2


def test_done_post_train_actions_and_reopen_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.agent import planner
    from ftflow.agent.planner import (
        SLOT_DATA_STRATEGY,
        SLOT_TARGET,
        Executors,
        RuleChatBackend,
        handle_user_message,
        run_decision_consequences,
    )
    from ftflow.core.errors import EXIT_INVALID_STATE, FtwError

    root = tmp_path
    init_workspace(root, "ws")
    _fake_project(root)
    _fake_run_artifacts(root, failed=False)
    _write_clean_splits(root, "demo")
    _fabricate_job(root, "demo")
    stub = _M2cStubRunner()
    executors = Executors(
        root=root,
        start_detached=stub.start_detached,
        list_targets=lambda _r: {"gpu198": {"host": "10.0.0.1", "key": "/secret/id_rsa"}},
    ).as_mapping()

    conv, _ = chat.create(root, "done-demo", "客服问答微调")
    cid = conv.id
    _walk_done(root, cid, job_id=JID)
    state_path = root / "agent" / "chat" / cid / "planner-state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps({
            "slots": {"base_model": "Qwen2.5-0.5B"},
            "assistant_intents": [],
            "approval_id": "apr-old",
            "deploy_failed": ["apr-fail"],
            "stop_approval_id": "apr-stop",
            "scaffold_project": "demo-scaffold",
            "code_applied": ["apr-code"],
            SLOT_DATA_STRATEGY: "synth",
        }),
        encoding="utf-8",
    )

    # targets：剥离 key，local 在前，并能绑定远端别名
    handle_user_message(
        root, cid, "查看目标 gpu198", backend=RuleChatBackend(), executors=executors
    )
    target_cards = [
        c for m in _messages(root, cid)
        if m["role"] == "assistant" and m["type"] == "text"
        for c in (m["content"].get("cards") or [])
        if c["kind"] == "target_picker"
    ]
    assert target_cards
    t_rows = target_cards[-1]["payload"]["targets"]
    assert t_rows[0]["alias"] == "local"
    assert all("key" not in row for row in t_rows)
    assert json.loads(state_path.read_text(encoding="utf-8"))[SLOT_TARGET] == "gpu198"

    # logs / diagnose / playground
    handle_user_message(root, cid, "查看日志", backend=RuleChatBackend(), executors=executors)
    handle_user_message(root, cid, "诊断一下", backend=RuleChatBackend(), executors=executors)
    handle_user_message(root, cid, "打开试聊", backend=RuleChatBackend(), executors=executors)
    card_kinds = {
        c["kind"] for m in _messages(root, cid)
        if m["role"] == "assistant" and m["type"] == "text"
        for c in (m["content"].get("cards") or [])
    }
    assert {"logs_excerpt", "diagnose_summary", "playground_status"} <= card_kinds

    # eval：精确载荷 + 传决策前 pending 卡（匹配 API/CLI）仍重读 DB 终态且不覆盖主 job_id
    handle_user_message(root, cid, "开始评测", backend=RuleChatBackend(), executors=executors)
    eval_card = [
        a for a in chat.list_approvals(root, cid, kind="deploy", status="pending")
        if a.payload.get("action") == "eval"
    ][-1]
    assert eval_card.payload == {
        "action": "eval", "project": "demo", "adapter": "", "max_new_tokens": 256,
    }
    chat.decide_approval(root, cid, eval_card.approval_id, "approve")
    run_decision_consequences(root, cid, eval_card, "approve", executors=executors)
    assert chat.get_conversation(root, cid).job_id == JID  # 绝不覆盖主训练 job_id
    assert any(job.kind.startswith("eval") for job in stub.jobs)

    # export：dry_run 预览 + 精确载荷 + 传决策前 pending 卡（匹配 API/CLI）不覆盖主 job_id
    monkeypatch.setattr(
        planner.tools.model_export,
        "describe_model_export",
        lambda _r, _p, options=None: (
            "model.export",
            "echo export",
            ["echo", "export"],
            {
                "export_id": "exp-001",
                "output_dir": "exports/exp-001",
                "dry_run": bool(getattr(options, "dry_run", False)),
            },
        ),
    )
    handle_user_message(root, cid, "导出 gguf q8_0", backend=RuleChatBackend(), executors=executors)
    export_card = [
        a for a in chat.list_approvals(root, cid, kind="deploy", status="pending")
        if a.payload.get("action") == "export"
    ][-1]
    assert export_card.payload == {
        "action": "export", "project": "demo", "fmt": "gguf", "quant": "q8_0", "adapter": "",
    }
    chat.decide_approval(root, cid, export_card.approval_id, "approve")
    run_decision_consequences(root, cid, export_card, "approve", executors=executors)
    assert chat.get_conversation(root, cid).job_id == JID  # 绝不覆盖主训练 job_id
    assert any(job.kind == "model.export" for job in stub.jobs)

    # reopen：DONE → CLARIFYING（保留 running→done），清相关键，保留 job_id/project/code_applied
    handle_user_message(root, cid, "开始新回合", backend=RuleChatBackend(), executors=executors)
    reopened = chat.get_conversation(root, cid)
    assert reopened.state == "clarifying"
    assert reopened.job_id == JID
    assert reopened.project == "demo"
    cleared = json.loads(state_path.read_text(encoding="utf-8"))
    assert cleared["slots"] == {}
    assert cleared[SLOT_DATA_STRATEGY] is None
    assert cleared["approval_id"] is None
    assert cleared["deploy_failed"] == []
    assert "stop_approval_id" not in cleared
    assert "scaffold_project" not in cleared
    assert cleared["code_applied"] == ["apr-code"]
    events = chat.events_after(root, cid, 0)
    assert any(e["from_state"] == "running" and e["to_state"] == "done" for e in events)
    assert any(e["from_state"] == "done" and e["to_state"] == "clarifying" for e in events)

    # reopen 守卫：非 DONE 态（含 FAILED / CLARIFYING）一律抛 EXIT_INVALID_STATE (31)
    with pytest.raises(FtwError) as caught:
        handle_user_message(root, cid, "开始新回合", backend=RuleChatBackend(), executors=executors)
    assert caught.value.code == EXIT_INVALID_STATE
    conv_fail, _ = chat.create(root, "fail-demo", "失败会话")
    for step in ("clarifying", "briefing", "approved", "staging", "running", "failed"):
        chat.transition(root, conv_fail.id, step, actor="planner", reason="走到 failed")
    with pytest.raises(FtwError) as caught_fail:
        handle_user_message(
            root, conv_fail.id, "开始新回合", backend=RuleChatBackend(), executors=executors
        )
    assert caught_fail.value.code == EXIT_INVALID_STATE


def test_approved_eval_rejects_pending_and_tampered_max_tokens(tmp_path: Path) -> None:
    from ftflow.agent.planner import _parse_eval_max_new_tokens, run_decision_consequences
    from ftflow.core.errors import EXIT_APPROVAL, FtwError

    init_workspace(tmp_path, "ws")
    _fake_project(tmp_path)
    conv, _ = chat.create(tmp_path, "eval-tamper", "评测校验")
    cid = conv.id
    stub = _M2cStubRunner()
    executors = {"root": tmp_path, "start_detached": stub.start_detached}

    pending_card = chat.create_approval(
        tmp_path, cid, "deploy",
        {"action": "eval", "project": "demo", "adapter": "", "max_new_tokens": 128},
        summary="pending eval", expires_at="2099-01-01T00:00:00+00:00",
    )
    run_decision_consequences(tmp_path, cid, pending_card, "approve", executors=executors)
    errors = [m for m in _messages(tmp_path, cid) if m["type"] == "error"]
    assert errors and errors[-1]["content"]["code"] == EXIT_APPROVAL
    assert stub.jobs == []

    bad_card = chat.create_approval(
        tmp_path, cid, "deploy",
        {"action": "eval", "project": "demo", "adapter": "", "max_new_tokens": "bad"},
        summary="bad tokens", expires_at="2099-01-01T00:00:00+00:00",
    )
    chat.decide_approval(tmp_path, cid, bad_card.approval_id, "approve")
    run_decision_consequences(tmp_path, cid, bad_card, "approve", executors=executors)
    errors = [m for m in _messages(tmp_path, cid) if m["type"] == "error"]
    assert len(errors) == 2 and errors[-1]["content"]["code"] == EXIT_APPROVAL
    assert stub.jobs == []

    for bad_value in ("bad", True, False, 0, -4, 3.5):
        with pytest.raises(FtwError) as caught:
            _parse_eval_max_new_tokens(bad_value)
        assert caught.value.code == EXIT_APPROVAL


def test_no_data_scaffold_without_runner_and_reuses_project(tmp_path: Path) -> None:
    from ftflow.agent.planner import RuleChatBackend, handle_user_message

    init_workspace(tmp_path, "ws")
    conv, _ = chat.create(tmp_path, "search-reuse", "找公开数据微调")
    cid = conv.id
    backend = RuleChatBackend()
    no_runner: dict[str, Any] = {"root": tmp_path}
    for text in ("搜公开数据集，基座 auto", "跳过", "跳过", "确认"):
        handle_user_message(tmp_path, cid, text, backend=backend, executors=no_runner)
    after = chat.get_conversation(tmp_path, cid)
    assert after.state == "clarifying"
    assert after.project is not None
    assert chat.list_approvals(tmp_path, cid, kind="brief", status="pending") == []
    state_file = tmp_path / "agent" / "chat" / cid / "planner-state.json"
    assert json.loads(state_file.read_text(encoding="utf-8"))["scaffold_project"] == after.project
    first_proj = after.project

    raw = tmp_path / "prepared.jsonl"
    raw.write_text('{"instruction":"hi","output":"hello"}\n', encoding="utf-8")
    stub = _M2cStubRunner()
    with_runner = {"root": tmp_path, "start_detached": stub.start_detached}
    handle_user_message(tmp_path, cid, f"数据在 {raw}", backend=backend, executors=with_runner)
    assert chat.get_conversation(tmp_path, cid).state == "briefing"
    handle_user_message(tmp_path, cid, "确认", backend=backend, executors=with_runner)
    reused = chat.get_conversation(tmp_path, cid)
    assert reused.state == "staging"
    assert reused.project == first_proj
    assert not (tmp_path / "projects" / f"{first_proj}-2").exists()
    assert json.loads(state_file.read_text(encoding="utf-8"))["scaffold_project"] is None
    codegen_calls = [
        m for m in _messages(tmp_path, cid)
        if m["type"] == "tool_call" and m["content"]["name"] == "code.generate"
    ]
    assert len(codegen_calls) == 1
    assert any(job.project == first_proj for job in stub.jobs)


def test_targets_reject_invalid_alias_and_strip_nested_hardware_key(tmp_path: Path) -> None:
    from ftflow.agent.planner import (
        SLOT_TARGET,
        RuleChatBackend,
        _sanitize_target_row,
        handle_user_message,
    )

    clean = _sanitize_target_row({
        "alias": "gpu198",
        "key": "/secret/top",
        "hardware": {"gpu": "L40", "key": "/secret/nested", "vram_gb": 48},
    })
    assert "key" not in clean
    assert "key" not in clean["hardware"]
    assert clean["hardware"]["gpu"] == "L40"

    init_workspace(tmp_path, "ws")
    conv, _ = chat.create(tmp_path, "bad-target", "目标校验")
    cid = conv.id
    _walk_done(tmp_path, cid, job_id=JID)
    executors = {
        "root": tmp_path,
        "list_targets": lambda _r: [{"alias": "../bad", "label": "bad", "host": "10.0.0.2"}],
    }
    handle_user_message(
        tmp_path, cid, "切换目标 ../bad", backend=RuleChatBackend(), executors=executors
    )
    state_file = tmp_path / "agent" / "chat" / cid / "planner-state.json"
    assert json.loads(state_file.read_text(encoding="utf-8"))[SLOT_TARGET] is None
    target_cards = [
        card for msg in _messages(tmp_path, cid)
        if msg["role"] == "assistant" and msg["type"] == "text"
        for card in (msg["content"].get("cards") or [])
        if card["kind"] == "target_picker"
    ]
    assert target_cards[-1]["payload"]["selected"] == "local"


def test_first_path_prefers_explicit_staging_and_agent_chat_path() -> None:
    from ftflow.agent.planner import _first_path

    staging = "agent/chat/conv-20261227-120000-abcd/uploads/upl-1234567890ab/source.jsonl"
    text = f"我上传了 train.jsonl，暂存路径为：{staging}，请继续"
    assert _first_path(text) == staging

    no_label = f"刚才上传了 train.jsonl，文件在 {staging} 里。"
    assert _first_path(no_label) == staging


def test_reopen_isolates_round1_approved_deploy_and_stop_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.agent import planner
    from ftflow.agent.planner import RuleChatBackend, handle_user_message

    init_workspace(tmp_path, "ws")
    _fake_project(tmp_path)
    conv, _ = chat.create(tmp_path, "reopen-iso", "两轮隔离")
    cid = conv.id
    _walk_done(tmp_path, cid, job_id=JID)
    deploy_r1 = chat.create_approval(
        tmp_path,
        cid,
        "deploy",
        {"project": "demo", "target": "local", "scope_key": "deploy:demo:local"},
        summary="round1 deploy",
        expires_at="2099-01-01T00:00:00+00:00",
    )
    chat.decide_approval(tmp_path, cid, deploy_r1.approval_id, "approve")
    stop_r1 = chat.create_approval(
        tmp_path,
        cid,
        "deploy",
        {"action": "stop", "job_id": JID, "project": "demo"},
        summary="round1 stop",
        expires_at="2099-01-01T00:00:00+00:00",
    )
    chat.decide_approval(tmp_path, cid, stop_r1.approval_id, "approve")

    deploy_calls: list[str] = []
    stop_calls: list[str] = []
    monkeypatch.setattr(
        planner, "_run_deploy", lambda _r, _c, _s, _e, card=None: deploy_calls.append(str(card))
    )
    monkeypatch.setattr(
        planner, "_run_stop", lambda _r, _c, _s, _e, card=None: stop_calls.append(str(card))
    )
    handle_user_message(
        tmp_path, cid, "开始新回合", backend=RuleChatBackend(), executors={"root": tmp_path}
    )
    assert chat.get_conversation(tmp_path, cid).state == "clarifying"
    state_file = tmp_path / "agent" / "chat" / cid / "planner-state.json"
    retired = set(json.loads(state_file.read_text(encoding="utf-8"))["retired_approvals"])
    assert deploy_r1.approval_id in retired
    assert stop_r1.approval_id in retired

    # Round 2 enters staging then running: Round-1 approved deploy/stop MUST NOT replay.
    chat.transition(tmp_path, cid, "briefing", actor="planner")
    chat.transition(tmp_path, cid, "approved", actor="human")
    chat.transition(tmp_path, cid, "staging", actor="planner", project="demo")
    handle_user_message(
        tmp_path, cid, "看看状态", backend=RuleChatBackend(), executors={"root": tmp_path}
    )
    assert deploy_calls == []
    chat.transition(tmp_path, cid, "running", actor="planner", job_id="job-round2-0001")
    handle_user_message(
        tmp_path, cid, "看看状态", backend=RuleChatBackend(), executors={"root": tmp_path}
    )
    assert stop_calls == []


def test_handle_deploy_decision_rejects_unknown_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.agent import planner
    from ftflow.agent.planner import _handle_deploy_decision, _load_planner_state
    from ftflow.core.errors import EXIT_APPROVAL

    init_workspace(tmp_path, "ws")
    conv, _ = chat.create(tmp_path, "bad-action", "未知动作")
    cid = conv.id
    card = chat.create_approval(
        tmp_path,
        cid,
        "deploy",
        {"action": "bogus", "project": "demo"},
        summary="bad",
        expires_at="2099-01-01T00:00:00+00:00",
    )
    chat.decide_approval(tmp_path, cid, card.approval_id, "approve")
    called = False

    def _forbid_deploy(*_a: Any, **_kw: Any) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(planner, "_run_deploy", _forbid_deploy)
    _handle_deploy_decision(tmp_path, cid, card, _load_planner_state(tmp_path, cid), {})
    assert called is False
    errors = [m for m in _messages(tmp_path, cid) if m["type"] == "error"]
    assert errors and errors[-1]["content"]["code"] == EXIT_APPROVAL


def test_action_logs_scrubs_secrets_and_paths_in_persisted_card(tmp_path: Path) -> None:
    from ftflow.agent.planner import RuleChatBackend, handle_user_message

    init_workspace(tmp_path, "ws")
    _fake_project(tmp_path)
    secret = "sk-9876543210abcdefghijklmnop"
    log_path = tmp_path / LOG_REL
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"dir={tmp_path}/projects/demo token={secret}\n", encoding="utf-8")
    jobs.create_job(tmp_path, JID, "demo", "train", "echo hi", LOG_REL)
    conv, _ = chat.create(tmp_path, "logs-scrub", "日志脱敏")
    cid = conv.id
    _walk(tmp_path, cid, "running", job_id=JID)
    handle_user_message(
        tmp_path, cid, "查看日志", backend=RuleChatBackend(), executors={"root": tmp_path}
    )
    cards = [
        card
        for msg in _messages(tmp_path, cid)
        if msg["role"] == "assistant" and msg["type"] == "text"
        for card in (msg["content"].get("cards") or [])
        if card["kind"] == "logs_excerpt"
    ]
    assert cards
    excerpt = cards[-1]["payload"]["text"]
    assert secret not in excerpt
    assert str(tmp_path) not in excerpt


def test_detect_actions_avoids_goal_false_positive() -> None:
    from ftflow.agent.planner import ACTION_TARGETS, _detect_actions

    assert ACTION_TARGETS not in _detect_actions("我的目标是做一个客服助手")
    assert ACTION_TARGETS in _detect_actions("查看目标 gpu198")
    assert ACTION_TARGETS in _detect_actions("切换目标 ../bad")


def test_reusable_scaffold_project_allows_upload_and_rejects_symlink(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    from ftflow.agent.planner import _reusable_scaffold_project

    init_workspace(tmp_path, "ws")
    _fake_project(tmp_path)
    state = {"scaffold_project": "demo", "data_strategy": "upload"}
    assert _reusable_scaffold_project(tmp_path, state) == "demo"

    outside = tmp_path_factory.mktemp("outside")
    external_yaml = outside / "project.yaml"
    external_yaml.write_text("metadata:\n  name: demo\n", encoding="utf-8")
    manifest = tmp_path / "projects" / "demo" / "project.yaml"
    manifest.unlink()
    manifest.symlink_to(external_yaml)
    assert _reusable_scaffold_project(tmp_path, state) is None


def test_on_job_terminal_reports_remote_target_label(tmp_path: Path) -> None:
    import yaml

    init_workspace(tmp_path, "ws")
    _fake_project(tmp_path)
    manifest = tmp_path / "projects" / "demo" / "project.yaml"
    spec = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    spec.setdefault("training", {})["target"] = "gpu198"
    manifest.write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")

    conv, _ = chat.create(tmp_path, "remote-term", "远端起训文案")
    cid = conv.id
    _walk(tmp_path, cid, "staging", job_id=BUILD_JID)
    planner_on_job_terminal(tmp_path, cid, BUILD_JID, "succeeded")
    replies = [
        m["content"]["text"]
        for m in _messages(tmp_path, cid)
        if m["role"] == "assistant" and m["type"] == "text"
    ]
    assert replies and "远端 gpu198 " in replies[-1]
