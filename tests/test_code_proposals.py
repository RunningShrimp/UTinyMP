"""code_proposals：路由、提案预检、spec_field 执行与对话改码集成（ADR-0017）。

验收锚点（04-codegen §8）：
- REQ-EDIT-002：预检 error 级 → 提案不入确认队列、无落盘记录；
- REQ-EDIT-004：ftflow.lock / datasets/validated 诉求被拒（白名单 + 禁改双闸）；
- REQ-EDIT-006：「epochs 改 5」走 spec_field 且双 recipe 同步，无一处在代码侧直改；
- REQ-EDIT-003：落盘后 verify 失败 → 回滚 + 审计 verify_passed=false；
- REQ-EDIT-001：regenerate 不覆盖手改（generator 既有行为 + 分类断言）。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.agent import code_proposals
from ftflow.agent.planner import RuleChatBackend, handle_user_message
from ftflow.agent.tools import TOOL_CODE_APPLY, TOOL_CODE_PROPOSE, run_tool
from ftflow.core import chat, edits
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, FtwError
from ftflow.core.generator import plan_regeneration
from ftflow.core.spec import load_project
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    project = new_project(tmp_path, "demo", "客服售后", None)
    edits.baseline_init(project)
    return tmp_path, project


def load_spec(project: Path):
    project_model, errors = load_project(project / "project.yaml")
    assert not errors
    return project_model


def audit_rows(root: Path) -> list[dict]:
    path = root / "agent" / "edits" / "demo.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def proposal_yaml(root: Path, result: dict[str, Any]) -> dict[str, Any]:
    return yaml.safe_load((root / str(result["path"])).read_text(encoding="utf-8"))


# --- 路由 ----------------------------------------------------------------------


def test_route_intent_spec_field_and_file_edit(tmp_path: Path) -> None:
    route = code_proposals.route_intent("把 epochs 改成 5")
    assert route.route == "spec_field" and route.matched
    assert route.pointer == "/training/hyperparameters/epochs"
    assert route.patch == {"training": {"hyperparameters": {"epochs": 5}}}
    lr = code_proposals.route_intent("lr 调 2e-5")
    assert lr.pointer == "/training/hyperparameters/lr" and lr.value == 2e-05
    cutoff = code_proposals.route_intent("把 cutoff_len 设为 2048")
    assert cutoff.pointer == "/training/backend_options/cutoff_len" and cutoff.value == 2048
    # #14 裁决：评测指标不进 spec_field，走 file_edit
    metrics = code_proposals.route_intent("给 eval.py 加 per-class 指标")
    assert metrics.route == "file_edit" and metrics.file == "eval.py"
    # 未命中不硬凑（宁缺毋滥）
    assert not code_proposals.route_intent("今天天气怎么样").matched
    assert not code_proposals.route_intent("帮我微调一个自己的模型").matched


def test_route_intent_model_and_teacher(tmp_path: Path) -> None:
    base = code_proposals.route_intent("把基座换成 Qwen2.5-0.5B")
    assert base.route == "spec_field" and base.pointer == "/model/id"
    teacher = code_proposals.route_intent("教师模型改为 deepseek-v4-flash")
    assert teacher.route == "spec_field" and teacher.pointer == "/distill/teacher/model"


# --- REQ-EDIT-002：预检不过不入确认队列 ------------------------------------------


def test_preflight_failure_proposal_not_queued(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    original = (project / "eval.py").read_text(encoding="utf-8")
    bad_eval = original + "\nimport ftflow\n"  # G1：生成物引用平台包
    result = code_proposals.propose_code_change(
        root, "demo", "改 eval.py", files=["eval.py"],
        new_contents={"eval.py": bad_eval},
    )
    assert result["preflight"]["verify_ok"] is False
    assert result["queued"] is False
    assert any(issue["check"] == "G1" for issue in result["preflight"]["issues"])
    payload = proposal_yaml(root, result)
    assert payload["status"] == "preflight_failed"
    # 不落盘：磁盘与审计都无痕（REQ-EDIT-002）
    assert (project / "eval.py").read_text(encoding="utf-8") == original
    assert audit_rows(root) == []


# --- REQ-EDIT-004：禁改清单与白名单 ----------------------------------------------


def test_forbidden_and_out_of_whitelist_rejected(tmp_path: Path) -> None:
    root, _project = make(tmp_path)
    for target, message_part in (
        ("ftflow.lock", "禁改"),
        ("datasets/validated/train.jsonl", "禁改"),
        (".git/config", "禁改"),
        ("project.yaml", "白名单"),
    ):
        with pytest.raises(FtwError) as denied:
            code_proposals.propose_code_change(
                root, "demo", f"改 {target}", files=[target],
                new_contents={target: "x"},
            )
        assert denied.value.code == EXIT_CONFIG
        assert message_part in denied.value.message


# --- REQ-EDIT-006：spec_field 全链（双 recipe 同步，无代码侧直改）-----------------


def test_req_edit_006_spec_field_updates_both_recipes(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    route = code_proposals.route_intent("把 epochs 改成 5")
    result = code_proposals.apply_spec_field(
        root, "demo", route.patch, actor="tester"
    )
    assert result["verify_passed"]
    assert result["pending"] == []
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        assert "num_train_epochs: 5" in (project / relative).read_text(encoding="utf-8")
    loaded = load_spec(project)
    assert loaded.training.hyperparameters["epochs"] == 5
    states = edits.classify_files(project, loaded)
    assert states["train/recipe.yaml"] == edits.FileState.GENERATED_CLEAN
    rows = [row for row in audit_rows(root) if row["action"] == "regenerate"]
    assert rows, "spec_field 落盘要有审计行"
    # 无一处代码侧直改：内容与 render_files 输出逐字一致
    from ftflow.core.generator import render_files
    rendered = render_files(loaded)
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        assert (project / relative).read_text(encoding="utf-8") == rendered[relative]


def test_req_edit_001_spec_field_protects_hand_edits(tmp_path: Path) -> None:
    """手改的生成物不覆盖，出 .ftflow-new（REQ-EDIT-001 的分类层断言）。"""
    root, project = make(tmp_path)
    hand_edit = (project / "train" / "recipe.yaml").read_text(encoding="utf-8").replace(
        "num_train_epochs: 1", "num_train_epochs: 7"
    )
    (project / "train" / "recipe.yaml").write_text(hand_edit, encoding="utf-8")
    route = code_proposals.route_intent("把 epochs 改成 5")
    result = code_proposals.apply_spec_field(root, "demo", route.patch, actor="tester")
    assert result["pending"] == ["train/recipe.yaml"]
    assert (project / "train" / "recipe.yaml.ftflow-new").is_file()
    # 手改内容原样保留
    assert "num_train_epochs: 7" in (project / "train" / "recipe.yaml").read_text(encoding="utf-8")
    # Spec 与未手改的另一处同步
    assert load_spec(project).training.hyperparameters["epochs"] == 5
    assert "num_train_epochs: 5" in (
        project / "recipes" / "llamafactory_sft.yaml"
    ).read_text(encoding="utf-8")


def test_req_edit_001_regenerate_keeps_hand_edit(tmp_path: Path) -> None:
    """generator 既有行为补断言：plan_regeneration 只出 diff，磁盘不被动。"""
    _root, project = make(tmp_path)
    original = (project / "eval.py").read_text(encoding="utf-8")
    (project / "eval.py").write_text(original + "\n# 手改\n", encoding="utf-8")
    spec = load_spec(project)
    plan = plan_regeneration(project, spec)
    assert "eval.py" in plan.changed
    assert (project / "eval.py").read_text(encoding="utf-8") == original + "\n# 手改\n"
    states = edits.classify_files(project, spec)
    assert states["eval.py"] == edits.FileState.GENERATED_MODIFIED


# --- 提案与落盘（REQ-EDIT-003）--------------------------------------------------


def test_awaiting_edit_proposal_for_rule_mode(tmp_path: Path) -> None:
    """规则模式不编造代码：file_edit 诉求无外部内容 → awaiting_edit 提案。"""
    root, project = make(tmp_path)
    result = code_proposals.propose_code_change(root, "demo", "给 eval.py 加 per-class 指标")
    assert result["awaiting_edit"] is True and result["queued"] is True
    payload = proposal_yaml(root, result)
    assert payload["status"] == "awaiting_edit"
    assert payload["contents"]["eval.py"] == (project / "eval.py").read_text(encoding="utf-8")
    diff_text = (root / result["diff_ref"]).read_text(encoding="utf-8")
    assert "规则模式未生成代码" in diff_text


def test_propose_and_apply_happy_path(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    original = (project / "eval.py").read_text(encoding="utf-8")
    result = code_proposals.propose_code_change(
        root, "demo", "改 eval.py", files=["eval.py"],
        new_contents={"eval.py": original + "\n# 注释行\n"},
    )
    assert result["queued"] is True
    assert result["preflight"]["verify_ok"] is True
    applied = code_proposals.apply_proposal(root, "demo", result["proposal_id"], actor="tester")
    assert applied["verify"]["ok"] is True and not applied["rolled_back"]
    assert applied["applied"] == [{"path": "eval.py", "action": "modify"}]
    assert (project / "eval.py").read_text(encoding="utf-8") == original + "\n# 注释行\n"
    rows = [row for row in audit_rows(root) if row["action"] == "apply"]
    assert rows and rows[-1]["verify_passed"] is True


def test_req_edit_003_apply_rolls_back_when_verify_fails_after_preflight(
    tmp_path: Path,
) -> None:
    """REQ-EDIT-003：预检过了、落盘时 verify 失败 → 整体回滚 + 审计 false。"""
    root, project = make(tmp_path)
    original = (project / "eval.py").read_text(encoding="utf-8")
    proposal = code_proposals.propose_code_change(
        root, "demo", "改 eval.py", files=["eval.py"],
        new_contents={"eval.py": original + "\n# 注释行\n"},
    )
    assert proposal["preflight"]["verify_ok"] is True
    # 提案之后有人搞坏了 requirements（G4：未钉版本）——预检时它还是好的
    requirements = project / "requirements.txt"
    requirements.write_text(
        requirements.read_text(encoding="utf-8") + "flask\n", encoding="utf-8"
    )
    result = code_proposals.apply_proposal(
        root, "demo", proposal["proposal_id"], actor="tester"
    )
    assert result["rolled_back"] is True
    assert result["verify"]["ok"] is False
    assert (project / "eval.py").read_text(encoding="utf-8") == original
    rows = audit_rows(root)
    assert any(row["action"] == "apply" and row["verify_passed"] is False for row in rows)
    assert any(row["action"] == "revert" for row in rows)


def test_apply_preflight_failed_proposal_rejected(tmp_path: Path) -> None:
    root, _project = make(tmp_path)
    result = code_proposals.propose_code_change(
        root, "demo", "改 eval.py", files=["eval.py"],
        new_contents={"eval.py": "import ftflow\n"},  # 预检必挂
    )
    with pytest.raises(FtwError) as denied:
        code_proposals.apply_proposal(root, "demo", result["proposal_id"], actor="tester")
    assert denied.value.code == EXIT_CONFIG


# --- 工具层（09 §4 签名）--------------------------------------------------------


def test_code_propose_tool_signature(tmp_path: Path) -> None:
    root, _project = make(tmp_path)
    result = run_tool(
        TOOL_CODE_PROPOSE,
        {"project": "demo", "instruction": "给 eval.py 加 per-class 指标"},
        executors={"root": root},
    )
    assert set(result) == {
        "proposal_id",
        "files",
        "diff_ref",
        "preflight",
        "awaiting_edit",
        "status",
    }
    assert result["preflight"]["verify_ok"] is True
    assert result["files"] == [{"path": "eval.py", "action": "modify"}]


def test_code_apply_requires_yes(tmp_path: Path) -> None:
    root, _project = make(tmp_path)
    with pytest.raises(FtwError) as denied:
        run_tool(
            TOOL_CODE_APPLY,
            {
                "proposal_id": "code-v1-" + "0" * 16,
                "project": "demo",
                "yes": False,
                "idempotency_key": "k1",
            },
            approval={
                "status": "approved",
                "kind": "code",
                "payload": {"project": "demo", "proposal_id": "code-v1-" + "0" * 16},
            },
            executors={"root": root},
        )
    assert denied.value.code == EXIT_APPROVAL


def test_code_apply_requires_approved_code_card(tmp_path: Path) -> None:
    root, _project = make(tmp_path)
    with pytest.raises(FtwError) as denied:
        run_tool(
            TOOL_CODE_APPLY,
            {
                "proposal_id": "code-v1-" + "0" * 16,
                "project": "demo",
                "yes": True,
                "idempotency_key": "k1",
            },
            executors={"root": root},
        )
    assert denied.value.code == EXIT_APPROVAL


# --- planner 对话集成（2 例）-----------------------------------------------------


def _conversation_with_project(root: Path, project: str = "demo") -> str:
    conversation, _ = chat.create(root, "微调 demo", "微调 demo 工程")
    cid = conversation.id
    for step in ("clarifying", "briefing", "approved"):
        chat.transition(root, cid, step, actor="planner", reason="走到测试起点")
    chat.transition(
        root, cid, "staging", actor="planner", reason="走到测试起点", project=project
    )
    return cid


def _assistant_texts(root: Path, cid: str) -> list[str]:
    return [
        str(message["content"]["text"])
        for message in chat.messages_after(root, cid, 0)
        if message["role"] == "assistant"
    ]


def test_planner_spec_field_turn_updates_project(workspace: Path) -> None:
    """对话「把 epochs 改成 5」→ spec_field 全链（改 Spec + 再生成 + verify + 回填）。"""
    root = workspace
    new_project(root, "demo", "客服售后", None)
    edits.baseline_init(root / "projects" / "demo")
    cid = _conversation_with_project(root)
    handle_user_message(root, cid, "把 epochs 改成 5", backend=RuleChatBackend())
    project_dir = root / "projects" / "demo"
    for relative in ("train/recipe.yaml", "recipes/llamafactory_sft.yaml"):
        assert "num_train_epochs: 5" in (project_dir / relative).read_text(encoding="utf-8")
    loaded, errors = load_project(project_dir / "project.yaml")
    assert not errors and loaded.training.hyperparameters["epochs"] == 5
    replies = _assistant_texts(root, cid)
    assert any("写入" in text and "verify" in text for text in replies)
    assert (root / "agent" / "edits" / "demo.jsonl").is_file()
    # tool 对成对落库（spec_field 走 core，不是 22 工具之一，无 tool_call 行）
    calls = [
        m for m in chat.messages_after(root, cid, 0) if m["type"] == "tool_call"
    ]
    assert calls and calls[0]["content"]["name"] == "task.analyze"


def test_planner_code_edit_turn_creates_code_card(workspace: Path) -> None:
    """EXT-10：空提案（awaiting_edit）不发虚假 code 卡；有实质改动正常发卡并落盘。"""
    root = workspace
    project = new_project(root, "demo", "客服售后", None)
    edits.baseline_init(project)
    cid = _conversation_with_project(root)
    # 1. 规则模式无具体文件内容（awaiting_edit=True）→ 引导用户补代码，不发必然失败的空审批卡。
    handle_user_message(root, cid, "给 eval.py 加 per-class 指标", backend=RuleChatBackend())
    assert chat.list_approvals(root, cid, kind=chat.ApprovalKind.CODE.value) == []
    replies = _assistant_texts(root, cid)
    assert any("eval.py" in text or "编辑" in text or "提案" in text for text in replies)

    # 2. 有实质改动的提案 → 创建带 proposal_id 的 kind=code 卡，批准后触发 code.apply 落盘成功。
    eval_orig = (project / "eval.py").read_text(encoding="utf-8")
    proposal = code_proposals.propose_code_change(
        root,
        "demo",
        "给 eval.py 加注释",
        files=["eval.py"],
        new_contents={"eval.py": eval_orig + "\n# per-class metric hook\n"},
    )
    assert proposal["awaiting_edit"] is False
    card = chat.create_approval(
        root,
        cid,
        chat.ApprovalKind.CODE.value,
        {
            "project": "demo",
            "proposal_id": proposal["proposal_id"],
            "files": [{"path": "eval.py", "action": "modify"}],
            "diff_ref": proposal["diff_ref"],
            "verify_before": True,
        },
        summary="改 eval.py",
        expires_at="2099-01-01T00:00:00+00:00",
    )
    chat.decide_approval(root, cid, card.approval_id, "approve")
    handle_user_message(root, cid, "可以，落盘", backend=RuleChatBackend())
    apply_calls = [
        m
        for m in chat.messages_after(root, cid, 0)
        if m["type"] == "tool_call" and m["content"]["name"] == "code.apply"
    ]
    assert len(apply_calls) == 1
    assert "# per-class metric hook" in (project / "eval.py").read_text(encoding="utf-8")
    # 已消费的卡不再重复触发
    handle_user_message(root, cid, "继续", backend=RuleChatBackend())
    apply_calls = [
        m
        for m in chat.messages_after(root, cid, 0)
        if m["type"] == "tool_call" and m["content"]["name"] == "code.apply"
    ]
    assert len(apply_calls) == 1


def test_apply_proposal_multi_file_atomic_commit_and_rollback(tmp_path: Path) -> None:
    """SEC-12：多文件提案单提交成功；verify 失败全回滚且不留半改 feat 提交。"""
    root, project = make(tmp_path)
    eval_orig = (project / "eval.py").read_text(encoding="utf-8")
    readme_orig = (project / "README.md").read_text(encoding="utf-8")

    # 场景 1：双文件合法修改 → 单次 commit 落盘
    ok_prop = code_proposals.propose_code_change(
        root,
        "demo",
        "改 eval.py 和 README.md",
        files=["eval.py", "README.md"],
        new_contents={
            "eval.py": eval_orig + "\n# batch-ok\n",
            "README.md": readme_orig + "\n<!-- batch-ok -->\n",
        },
    )
    assert ok_prop["queued"] is True
    commits_before = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"],
        cwd=project,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    applied = code_proposals.apply_proposal(root, "demo", ok_prop["proposal_id"], actor="tester")
    assert applied["verify"]["ok"] is True and not applied["rolled_back"]
    assert {item["path"] for item in applied["applied"]} == {"eval.py", "README.md"}
    commits_after = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"],
        cwd=project,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert int(commits_after) == int(commits_before) + 1  # 仅单次 commit

    # 场景 2：双文件提案中一份在落盘时撞上 verify 失败 → 全回滚，不留半改 feat 提交
    eval_mid = (project / "eval.py").read_text(encoding="utf-8")
    readme_mid = (project / "README.md").read_text(encoding="utf-8")
    second_prop = code_proposals.propose_code_change(
        root,
        "demo",
        "再改 eval.py 和 README.md",
        files=["eval.py", "README.md"],
        new_contents={
            "eval.py": eval_mid + "\n# batch-fail\n",
            "README.md": readme_mid + "\n<!-- batch-fail -->\n",
        },
    )
    (project / "requirements.txt").write_text(
        (project / "requirements.txt").read_text(encoding="utf-8") + "unpinnedpkg\n",
        encoding="utf-8",
    )
    res = code_proposals.apply_proposal(root, "demo", second_prop["proposal_id"], actor="tester")
    assert res["verify"]["ok"] is False and res["rolled_back"] is True
    assert res["applied"] == []
    assert (project / "eval.py").read_text(encoding="utf-8") == eval_mid
    assert (project / "README.md").read_text(encoding="utf-8") == readme_mid
    log_out = subprocess.run(
        ["git", "log", "-n", "1", "--pretty=%s"],
        cwd=project,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert not log_out.startswith("feat: apply（" + second_prop["proposal_id"])


def test_code_proposals_rejects_bad_project_slug_and_symlinks(tmp_path: Path) -> None:
    root, project = make(tmp_path)
    for bad_name in ("../escape", "BadCase", "a/b", "."):
        with pytest.raises(FtwError) as slug_err:
            code_proposals.proposal_dir(root, bad_name)
        assert slug_err.value.code == EXIT_CONFIG
        with pytest.raises(FtwError) as req_err:
            code_proposals._require_project_dir(root, bad_name)
        assert req_err.value.code == EXIT_CONFIG

    outside = tmp_path / "outside.py"
    outside.write_text("# secret\n", encoding="utf-8")
    eval_path = project / "eval.py"
    eval_path.unlink()
    eval_path.symlink_to(outside)
    with pytest.raises(FtwError) as sym_err:
        code_proposals.propose_code_change(root, "demo", "给 eval.py 加指标", files=["eval.py"])
    assert sym_err.value.code == EXIT_CONFIG

    sym_proj = root / "projects" / "sym-proj"
    sym_proj.symlink_to(project)
    with pytest.raises(FtwError) as proj_err:
        code_proposals._require_project_dir(root, "sym-proj")
    assert proj_err.value.code == EXIT_CONFIG

