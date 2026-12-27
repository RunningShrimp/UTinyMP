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
