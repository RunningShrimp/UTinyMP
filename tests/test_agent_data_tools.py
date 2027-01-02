"""11b 数据阶段工具（agent/tools.py 新增的 plan.*/data.*/audit.run，09 §4）。

验收面：
- plan.create/revise/confirm 生命周期：五阶段骨架、REQ-ID 与 GWT 判据、draft→
  superseded 交接、diff 落盘、未经确认的新计划不替换 active（02-data §2）；
- data.select → collect.yaml；data.collect 阈值审批（>阈值未批 → 码 6，未落一字节）；
- data.apply 未确认 → 码 6；audit.run 缺分片 → 码 11 且理由写明缺分片（REQ-DATA-104）。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.agent import planner, proposals
from ftflow.agent.tools import run_tool
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, FtwError

CID = "conv-20261113-100000-abcd"
BRIEF = {
    "background": "客服工单",
    "goal": "exact-match >= 0.6",
    "non_goals": ["多语言"],
    "acceptance": [{"criterion": "exact-match >= 0.6", "how_to_verify": "看 summary.json"}],
}


def _audit_actions(root: Path, project: str | None) -> list[dict[str, Any]]:
    name = project or "workspace"
    path = root / "agent" / "audit" / f"{name}.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_manifest(project: Path, sources: list[dict[str, Any]]) -> Path:
    manifest = project / "datasets" / "source" / "collect.yaml"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        yaml.safe_dump({"sources": sources}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return manifest


def _project_source(project: Path, name: str, text: str) -> Path:
    """Fix-1 之后本地来源必须归属工程根：在工程内造一个来源文件。

    旧用例把来源放在 workspace 根（工程外），collect_sources 现在按
    AGENTS §2.4 #4 明确拒绝，改成工程内绝对路径后审批/收集语义不变。
    """
    path = project / "seed" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# --- plan 生命周期（REQ-TASK-001 / 02-data §2） ---------------------------------


def test_plan_create_writes_five_stage_plan(demo: Path) -> None:
    """plan.create：五阶段齐全、每阶段有 REQ-ID 与 GWT 判据，审计落盘。"""
    root = demo.parent.parent
    result = run_tool(
        "plan.create",
        {"conversation_id": CID, "project": "demo", "brief": BRIEF},
        executors={"root": root},
    )
    assert result["plan_id"] == "plan-v001"
    path = root / result["path"]
    assert path.is_file()
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert payload["kind"] == "TaskPlan"
    assert payload["mode"] == "rule"
    assert payload["status"] == "draft"
    assert result["steps"] == [stage["id"] for stage in payload["stages"]]
    assert [stage["id"] for stage in payload["stages"]] == [
        "clarify",
        "data",
        "profile",
        "split-audit",
        "ready",
    ]
    req_ids = [stage["req_id"] for stage in payload["stages"]]
    assert "REQ-TASK-001" in req_ids and "REQ-DATA-103" in req_ids
    for stage in payload["stages"]:
        assert stage["acceptance"].startswith("Given")
    assert {stage["id"]: stage["depends_on"] for stage in payload["stages"]} == {
        "clarify": [],
        "data": ["clarify"],
        "profile": ["data"],
        "split-audit": ["profile"],
        "ready": ["split-audit"],
    }
    assert payload["metadata"]["goal"] == BRIEF["goal"]
    actions = [row["action"] for row in _audit_actions(root, "demo")]
    assert "plan.create" in actions


def test_plan_revise_supersedes_draft_and_writes_diff(demo: Path) -> None:
    """revise：draft 旧版标 superseded，新版 + unified diff 落盘，审计记录换版。"""
    root = demo.parent.parent
    created = run_tool(
        "plan.create",
        {"conversation_id": CID, "project": "demo", "brief": BRIEF},
        executors={"root": root},
    )
    revised = run_tool(
        "plan.revise",
        {"plan_id": created["plan_id"], "instruction": "数据来源改成两个来源，划分改 by_source"},
        executors={"root": root},
    )
    assert revised["new_plan_id"] == "plan-v002"
    old = yaml.safe_load(
        (root / created["path"]).read_text(encoding="utf-8")
    )
    assert old["status"] == "superseded"
    new_path = root / "agent" / "demo" / "plans" / "plan-v002.yaml"
    new_payload = yaml.safe_load(new_path.read_text(encoding="utf-8"))
    assert new_payload["status"] == "draft"
    assert new_payload["metadata"]["revise_of"] == "plan-v001"
    assert "by_source" in new_payload["metadata"]["instruction"]
    diff_path = new_path.with_suffix(".diff")
    diff = diff_path.read_text(encoding="utf-8")
    assert diff.startswith("--- plan-v001")
    assert "+++ plan-v002" in diff
    assert any(line.startswith(("+", "-")) for line in diff.splitlines()[2:])
    revise_rows = [
        row for row in _audit_actions(root, "demo") if row["action"] == "plan.revise"
    ]
    assert revise_rows and revise_rows[0]["superseded"] == "plan-v001"


def test_plan_confirm_activates_and_retires_previous(demo: Path) -> None:
    """confirm：新版生效为 active、旧 confirmed 让位；未经确认的新计划不替换 active。"""
    root = demo.parent.parent
    first = run_tool(
        "plan.create",
        {"conversation_id": CID, "project": "demo", "brief": BRIEF},
        executors={"root": root},
    )
    confirmed = run_tool(
        "plan.confirm",
        {"plan_id": first["plan_id"], "idempotency_key": "plan-confirm-1"},
        executors={"root": root},
    )
    assert confirmed == {"plan_id": "plan-v001", "active": True}
    assert planner.active_plan(root, "demo")["plan_id"] == "plan-v001"
    # 改诉求 → revise 出新 draft：active 仍是已确认的 v1（未经确认不替换）
    second = run_tool(
        "plan.revise",
        {"plan_id": "plan-v001", "instruction": "换验收阈值"},
        executors={"root": root},
    )
    assert planner.active_plan(root, "demo")["plan_id"] == "plan-v001"
    assert planner.active_plan(root, "demo")["status"] == "confirmed"
    # 幂等重放：同键再确认返回同一结果
    replay = run_tool(
        "plan.confirm",
        {"plan_id": "plan-v001", "idempotency_key": "plan-confirm-1"},
        executors={"root": root},
    )
    assert replay["active"] is True
    # 确认 v2：active 交接，v1 让位 superseded
    run_tool(
        "plan.confirm",
        {"plan_id": second["new_plan_id"], "idempotency_key": "plan-confirm-2"},
        executors={"root": root},
    )
    assert planner.active_plan(root, "demo")["plan_id"] == "plan-v002"
    v1 = yaml.safe_load((root / first["path"]).read_text(encoding="utf-8"))
    assert v1["status"] == "superseded"
    confirm_rows = [
        row for row in _audit_actions(root, "demo") if row["action"] == "plan.confirm"
    ]
    assert len(confirm_rows) == 2 and all(row["approved_at"] for row in confirm_rows)


def test_plan_without_project_goes_to_workspace_dir(demo: Path) -> None:
    """project 缺省（工程未定）→ 计划落 agent/plans/，审计落 workspace.jsonl。"""
    root = demo.parent.parent
    result = run_tool(
        "plan.create",
        {"conversation_id": CID, "brief": BRIEF},
        executors={"root": root},
    )
    assert (root / result["path"]).is_file()
    assert result["path"] == f"agent/plans/{result['plan_id']}.yaml"
    actions = [row["action"] for row in _audit_actions(root, None)]
    assert "plan.create" in actions


# --- data.select / data.collect（REQ-DATA-101） ---------------------------------


def test_data_select_and_collect_flow(demo: Path, tmp_path: Path) -> None:
    """勾选 → collect.yaml → data.collect 收进工程（≤阈值自动放行）。"""
    root = demo.parent.parent
    source = _project_source(demo, "flow.jsonl", '{"question": "q", "answer": "a"}\n')
    found = run_tool(
        "data.search",
        {"query": str(source), "source": "local"},
        executors={"root": root},
    )
    selected = run_tool(
        "data.select",
        {
            "search_id": found["search_id"],
            "candidate_ids": [found["candidates"][0]["id"]],
            "project": "demo",
        },
        executors={"root": root},
    )
    assert selected["requires_approval"] is False
    collected = run_tool(
        "data.collect",
        {
            "project": "demo",
            "manifest_ref": "datasets/source/collect.yaml",
            "idempotency_key": "collect-1",
            "yes": True,
        },
        executors={"root": root},
    )
    assert collected["exit_code"] == 0
    assert len(collected["collected"]) == 1
    target = demo / "datasets" / "source" / collected["collected"][0]
    assert (target / "flow.jsonl").is_file()
    # 幂等重放：同键不重复拉取
    replay = run_tool(
        "data.collect",
        {
            "project": "demo",
            "manifest_ref": "datasets/source/collect.yaml",
            "idempotency_key": "collect-1",
            "yes": True,
        },
        executors={"root": root},
    )
    assert replay["collected"] == collected["collected"]


def test_data_collect_requires_approval_above_threshold(demo: Path, tmp_path: Path) -> None:
    """阈值未批 → 码 6，datasets/source/ 无新目录；max_bytes 只许收紧阈值。"""
    source = _project_source(
        demo, "big.jsonl", '{"question": "q", "answer": "' + "x" * 64 + '"}\n'
    )
    manifest = _write_manifest(
        demo,
        [{"id": "heavy", "type": "local", "path": str(source), "license": "MIT"}],
    )
    del manifest
    with pytest.raises(FtwError) as caught:
        run_tool(
            "data.collect",
            {
                "project": "demo",
                "manifest_ref": "datasets/source/collect.yaml",
                "idempotency_key": "collect-heavy",
                "max_bytes": 1,  # 收紧阈值：任何非空来源都要审批
            },
            executors={"root": demo.parent.parent},
        )
    assert caught.value.code == EXIT_APPROVAL
    assert "审批" in caught.value.message
    assert not (demo / "datasets" / "source" / "heavy").exists()  # 未落一字节
    # 批准后同键重跑放行
    ok = run_tool(
        "data.collect",
        {
            "project": "demo",
            "manifest_ref": "datasets/source/collect.yaml",
            "idempotency_key": "collect-heavy",
            "yes": True,
            "max_bytes": 1,
        },
        executors={"root": demo.parent.parent},
    )
    assert ok["exit_code"] == 0


def test_data_collect_paid_source_needs_approval(demo: Path, tmp_path: Path) -> None:
    """付费来源未批 → 码 6（审批口径与 collect 既有逻辑一致）。"""
    source = _project_source(demo, "paid.jsonl", '{"question": "q", "answer": "a"}\n')
    _write_manifest(
        demo,
        [{"id": "paid", "type": "local", "path": str(source), "license": "MIT", "paid": True}],
    )
    with pytest.raises(FtwError) as caught:
        run_tool(
            "data.collect",
            {
                "project": "demo",
                "manifest_ref": "datasets/source/collect.yaml",
                "idempotency_key": "collect-paid",
            },
            executors={"root": demo.parent.parent},
        )
    assert caught.value.code == EXIT_APPROVAL
    assert "付费" in caught.value.message

    # EXT-04：传了错误种类或未批准的 approval 卡即便带 yes=True 也必须退码 6
    for bad_card in (
        {"status": "approved", "kind": "brief"},
        {"status": "pending", "kind": "collect"},
    ):
        with pytest.raises(FtwError) as denied:
            run_tool(
                "data.collect",
                {
                    "project": "demo",
                    "manifest_ref": "datasets/source/collect.yaml",
                    "idempotency_key": "collect-paid-bad-card",
                    "yes": True,
                },
                approval=bad_card,
                executors={"root": demo.parent.parent},
            )
        assert denied.value.code == EXIT_APPROVAL

    # 合法 kind=collect 且 approved 卡放行收集（无需重复传 yes=True）
    ok = run_tool(
        "data.collect",
        {
            "project": "demo",
            "manifest_ref": "datasets/source/collect.yaml",
            "idempotency_key": "collect-paid-card-ok",
        },
        approval={
            "status": "approved",
            "kind": "collect",
            "payload": {"project": "demo", "manifest_ref": "datasets/source/collect.yaml"},
        },
        executors={"root": demo.parent.parent},
    )
    assert ok["exit_code"] == 0


def test_plan_revise_and_confirm_accept_explicit_project(demo: Path) -> None:
    """EXT-10：plan.revise 与 plan.confirm 支持显式 project 参数消歧。"""
    from ftflow.core.workspace import new_project

    root = demo.parent.parent
    new_project(root, "other", "另一工程", None)
    run_tool(
        "plan.create",
        {"conversation_id": CID, "project": "demo", "brief": BRIEF},
        executors={"root": root},
    )
    run_tool(
        "plan.create",
        {"conversation_id": CID, "project": "other", "brief": BRIEF},
        executors={"root": root},
    )
    revised = run_tool(
        "plan.revise",
        {"plan_id": "plan-v001", "instruction": "只改 demo", "project": "demo"},
        executors={"root": root},
    )
    assert revised["new_plan_id"] == "plan-v002"
    confirmed = run_tool(
        "plan.confirm",
        {"plan_id": "plan-v002", "idempotency_key": "k-demo-proj", "project": "demo"},
        executors={"root": root},
    )
    assert confirmed == {"plan_id": "plan-v002", "active": True}
    # 另一工程的 plan-v001 用相同 idempotency_key 不会碰撞（scope 带 project）
    other_confirmed = run_tool(
        "plan.confirm",
        {"plan_id": "plan-v001", "idempotency_key": "k-demo-proj", "project": "other"},
        executors={"root": root},
    )
    assert other_confirmed == {"plan_id": "plan-v001", "active": True}


# --- data.profile / data.split.propose ------------------------------------------


def test_data_profile_wraps_generate_profile(demo: Path) -> None:
    """data.profile：幂等覆盖，返回 path/rows/fields；参数化占位显式拒绝。"""
    root = demo.parent.parent
    result = run_tool(
        "data.profile",
        {"project": "demo"},
        executors={"root": root},
    )
    assert result["path"] == "reports/profile.json"
    assert result["rows"] > 0
    assert "messages[].role" in result["fields"]  # 画像字段名透传（demo 数据是 chat 形态）
    with pytest.raises(FtwError) as caught:
        run_tool(
            "data.profile",
            {"project": "demo", "max_depth": 2},
            executors={"root": root},
        )
    assert caught.value.code == 2  # 占位参数显式拒绝，不静默忽略


def test_data_split_propose_writes_proposal_and_preview(demo: Path) -> None:
    """data.split.propose：只写 proposals/，steps 只含 split 参数，预览计数齐全。"""
    root = demo.parent.parent
    result = run_tool(
        "data.split.propose",
        {
            "project": "demo",
            "strategy": "stratified",
            "ratios": {"train": 0.9, "valid": 0.05, "test": 0.05},
            "key_field": "instruction",
        },
        executors={"root": root},
    )
    proposal = yaml.safe_load((root / result["path"]).read_text(encoding="utf-8"))
    assert proposal["kind"] == "SplitProposal"
    assert proposal["requires_approval"] is True
    assert [step["id"] for step in proposal["steps"]] == ["split"]
    assert proposal["steps"][0]["params"]["strategy"] == "stratified"
    assert proposal["steps"][0]["params"]["key_field"] == "instruction"
    diff_path = (root / result["path"]).with_suffix(".diff")
    assert diff_path.is_file()
    assert result["preview_counts"]["train"] > 0
    assert sum(result["preview_counts"].values()) > 0
    # ratios 和≠1 → 422 语义（字段级错误，ToolParamError.errors 带 loc）
    from ftflow.agent.tools import ToolParamError

    with pytest.raises(ToolParamError) as caught:
        run_tool(
            "data.split.propose",
            {
                "project": "demo",
                "strategy": "random",
                "ratios": {"train": 0.5, "valid": 0.5, "test": 0.5},
            },
            executors={"root": root},
        )
    assert caught.value.errors == [{"loc": "/ratios", "message": "train+valid+test 必须等于 1"}]
    # 非 random 缺 key_field → 配置错误
    with pytest.raises(FtwError) as missing:
        run_tool(
            "data.split.propose",
            {
                "project": "demo",
                "strategy": "temporal",
                "ratios": {"train": 0.9, "valid": 0.05, "test": 0.05},
            },
            executors={"root": root},
        )
    assert "key_field" in missing.value.message
    assert proposals.SPLIT_PROPOSAL == "split-v1.yaml"


# --- data.apply 未确认 → 码 6；audit.run 缺分片 → 码 11（REQ-DATA-104） ----------


def test_data_apply_without_yes_is_rejected_with_code_6(demo: Path) -> None:
    """L3 门禁：有已批准的 kind=split 卡但未带 yes → 码 6，不执行。"""
    root = demo.parent.parent
    proposals.split_proposal(
        demo, strategy="random", ratios={"train": 0.8, "valid": 0.1, "test": 0.1}
    )
    proposal = proposals.proposal_dir(demo) / proposals.SPLIT_PROPOSAL
    payload = yaml.safe_load(proposal.read_text(encoding="utf-8"))
    approved = {
        "status": "approved",
        "kind": "split",
        "payload": {"project": "demo", "proposal_id": proposals.SPLIT_PROPOSAL},
    }
    with pytest.raises(FtwError) as caught:
        run_tool(
            "data.apply",
            {
                "proposal_id": proposals.SPLIT_PROPOSAL,
                "project": "demo",
                "yes": False,
                "idempotency_key": f"apply-{payload['proposal_id']}",
            },
            approval=approved,
            executors={"root": root},
        )
    assert caught.value.code == EXIT_APPROVAL
    # 无 L3 审批卡也一样被注册表门禁拦在前面
    with pytest.raises(FtwError) as gated:
        run_tool(
            "data.apply",
            {
                "proposal_id": proposals.SPLIT_PROPOSAL,
                "project": "demo",
                "yes": True,
                "idempotency_key": "apply-2",
            },
            executors={"root": root},
        )
    assert gated.value.code == EXIT_APPROVAL


def test_audit_run_missing_test_split_fails_closed(demo: Path) -> None:
    """REQ-DATA-104：test 分片缺失 → ok=False、码 11、理由写明缺分片，不许说「没有重叠」。"""
    root = demo.parent.parent
    report = demo / "reports" / "leakage.json"
    with pytest.raises(FtwError) as caught:
        run_tool(
            "audit.run",
            {"project": "demo", "require_splits": True},
            executors={"root": root},
        )
    assert caught.value.code == 11
    leakage = json.loads(report.read_text(encoding="utf-8"))
    assert leakage["ok"] is False
    assert any("缺少测试集" in reason for reason in leakage["reasons"])
    assert caught.value.message.startswith("无法核查")
    # require_splits=False：缺分片只记原因不阻断（给数据未建好的调用方）
    relaxed = run_tool(
        "audit.run",
        {"project": "demo", "require_splits": False},
        executors={"root": root},
    )
    assert relaxed["report_ref"] == "reports/leakage.json"
    # 非默认阈值显式拒绝（未参数化，不静默用默认）
    with pytest.raises(FtwError) as threshold:
        run_tool(
            "audit.run",
            {"project": "demo", "threshold": 0.5},
            executors={"root": root},
        )
    assert threshold.value.code == 2


def test_audit_run_rejects_symlink_report_without_overwriting_target(
    demo: Path, tmp_path: Path
) -> None:
    """audit.run 必须拒绝软链报告文件与软链 reports 目录，且不得覆盖目标文件。"""
    root = demo.parent.parent
    outside_file = tmp_path / "outside.json"
    outside_file.write_text("KEEP_ME", encoding="utf-8")
    report = demo / "reports" / "leakage.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.symlink_to(outside_file)

    with pytest.raises(FtwError) as file_exc:
        run_tool(
            "audit.run",
            {"project": "demo", "require_splits": False},
            executors={"root": root},
        )
    assert file_exc.value.code == EXIT_CONFIG
    assert outside_file.read_text(encoding="utf-8") == "KEEP_ME"

    report.unlink()
    shutil.rmtree(report.parent)
    outside_dir = tmp_path / "outside_reports"
    outside_dir.mkdir()
    outside_dir_file = outside_dir / "leakage.json"
    outside_dir_file.write_text("KEEP_DIR_TARGET", encoding="utf-8")
    report.parent.symlink_to(outside_dir)

    with pytest.raises(FtwError) as dir_exc:
        run_tool(
            "audit.run",
            {"project": "demo", "require_splits": False},
            executors={"root": root},
        )
    assert dir_exc.value.code == EXIT_CONFIG
    assert outside_dir_file.read_text(encoding="utf-8") == "KEEP_DIR_TARGET"


def test_sync_recipes_after_apply_unsloth_trl_and_skip_hand_edited(demo: Path) -> None:
    """_sync_recipes_after_apply 应按 backend 重渲染 recipes/unsloth_trl.yaml，手改时跳过。"""
    from ftflow.agent import _tools_extensions
    from ftflow.core import edits, generator, spec

    spec_path = demo / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "unsloth_trl"
    spec_data["training"]["steps"][0]["method"] = "lora"
    spec_data["training"]["steps"][0]["precision"] = "bf16"
    spec_path.write_text(yaml.safe_dump(spec_data, allow_unicode=True), encoding="utf-8")
    loaded, errs = spec.load_project(spec_path)
    assert not errs
    expected = generator.render_files(loaded)["recipes/unsloth_trl.yaml"]

    skipped = _tools_extensions._sync_recipes_after_apply(demo, {}, set())
    assert skipped == []
    unsloth_path = demo / "recipes" / "unsloth_trl.yaml"
    assert unsloth_path.read_text(encoding="utf-8") == expected

    hand_text = "# hand edited\n"
    unsloth_path.write_text(hand_text, encoding="utf-8")
    hand_state = next(iter(edits.HAND_EDITED_STATES))
    skipped_hand = _tools_extensions._sync_recipes_after_apply(
        demo, {"recipes/unsloth_trl.yaml": hand_state}, set()
    )
    assert "recipes/unsloth_trl.yaml" in skipped_hand
    assert unsloth_path.read_text(encoding="utf-8") == hand_text


def test_runtime_plan_options_propagates_training_backend(demo: Path) -> None:
    """_runtime_plan_options 应将首步 backend 透传给 runtime_plan.PlanOptions。"""
    from ftflow.agent import _tools_extensions

    root = demo.parent.parent
    spec_path = demo / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "unsloth_trl"
    spec_data["training"]["steps"][0]["method"] = "lora"
    spec_data["training"]["steps"][0]["precision"] = "bf16"
    spec_path.write_text(yaml.safe_dump(spec_data, allow_unicode=True), encoding="utf-8")

    opts = _tools_extensions._runtime_plan_options(root, "demo")
    assert opts.training_backend == "unsloth_trl"
