"""agent/tools.py：注册表、档位门禁与 L1 只读子集（REQ-M1-005，T-M1-10）。

对照基准：docs/design/agent-workflow/09-contracts.md §4（签名表）/§7（错误码）
与 docs/design/agent-workflow/00-overview.md §4.2/§4.6（档位与权限矩阵）。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from ftflow.agent import planner
from ftflow.agent.tools import (
    EXEC_LIST_TARGETS,
    EXEC_PREFLIGHT_REMOTE,
    EXEC_RUNTIME_PLAN,
    EXEC_START_DETACHED,
    EXECUTOR_KEYS,
    TOOL_CODE_GENERATE,
    TOOL_EVAL_RUN,
    TOOL_JOB_LOGS,
    TOOL_JOB_STATUS,
    TOOL_MODEL_EXPORT,
    TOOL_PLAYGROUND_STATUS,
    TOOL_REGISTRY,
    TOOL_RUNTIME_PLAN,
    TOOL_SELECTOR_RECOMMEND,
    TOOL_SPEC_VALIDATE,
    TOOL_TARGET_LIST,
    TOOL_TASK_ANALYZE,
    TOOL_TRAIN_DEPLOY,
    TOOL_TRAIN_DIAGNOSE,
    TOOL_TRAIN_STOP,
    ToolParamError,
    run_tool,
)
from ftflow.core import (
    audit,
    chat,
    generator,
    hardware,
    jobs,
    llama_cpp,
    model_export,
    runner,
    runtime_plan,
    selector,
)
from ftflow.core import workspace as ws_module
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_LEAK,
    EXIT_PARSE,
    EXIT_RUNTIME,
    FtwError,
)
from ftflow.core.spec import load_project

CID = "conv-20261113-100000-abcd"
JOB_ID = "job-20261113-100000-test"
DEPLOY_PARAMS = {"project": "demo", "target": "local", "idempotency_key": "deploy-01"}


def _mapping() -> dict[str, Any]:
    """最小合法 Spec 映射（与 test_spec_task_brief.minimal 同构 + task.brief）。"""
    return {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": "demo"},
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": "datasets/source/raw.jsonl"}],
            "pipeline": [{"id": "inspect"}, {"id": "split", "with": {"train": 0.9}}],
        },
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct", "source": "modelscope"},
        "training": {"steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}]},
        "task": {
            "brief": {
                "background": "客服问答",
                "goal": "loss < 2.0",
                "non_goals": ["多语言"],
                "acceptance": [
                    {"criterion": "eval loss < 2.0", "how_to_verify": "看 summary.json"}
                ],
            }
        },
    }


def _fabricate_job(
    workspace: Path, project: str, run_dir: str | None, log_lines: list[str]
) -> str:
    """造一个 running Job：日志文件真实存在，供 status/logs/diagnose 读。"""
    log_rel = f"runs/{project}/test.log"
    log_path = workspace / log_rel
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    jobs.create_job(workspace, JOB_ID, project, "train", "echo train", log_rel, run_dir=run_dir)
    jobs.mark_running(workspace, JOB_ID)
    return JOB_ID


def _write_run_reports(workspace: Path, project: str, run_dir: str, attempts: int) -> Path:
    base = workspace / "projects" / project / run_dir
    base.mkdir(parents=True, exist_ok=True)
    error = {
        "code": "OOM",
        "message": "CUDA out of memory",
        "exit_code": 1,
        "peak_vram_mib": 21032,
        "suggestions": ["batch_size 8 → 4"],
        "latest_checkpoint": None,
        "created_at": "2026-11-13T10:00:00+00:00",
    }
    (base / "error.json").write_text(json.dumps(error, ensure_ascii=False), encoding="utf-8")
    recovery = {
        "attempts": [
            {"exit_code": 1, "at": f"2026-11-13T10:0{index}:00+00:00"} for index in range(attempts)
        ]
    }
    (base / "recovery.json").write_text(json.dumps(recovery), encoding="utf-8")
    return base


# --- ① 参数边界：缺字段 / 多余字段 / 未知工具 → 字段级错误 ---------------------


def test_req_m1_005_param_error_missing_field() -> None:
    with pytest.raises(ToolParamError) as caught:
        run_tool(TOOL_TASK_ANALYZE, {"user_input": "微调个模型"})
    assert "/conversation_id" in caught.value.message
    assert any(err["loc"] == "/conversation_id" for err in caught.value.errors)


def test_req_m1_005_param_error_extra_and_type() -> None:
    with pytest.raises(ToolParamError) as extra:
        run_tool(TOOL_SPEC_VALIDATE, {"project": "demo", "hacker": True})
    assert "/hacker" in extra.value.message
    with pytest.raises(ToolParamError) as wrong_type:
        run_tool(TOOL_SPEC_VALIDATE, {"spec_mapping": "not-a-dict"})
    assert "/spec_mapping" in wrong_type.value.message


def test_req_m1_005_unknown_tool_rejected() -> None:
    # 11c 已注册 code.propose/code.apply：未注册探针换一个尚不存在的名字
    with pytest.raises(FtwError) as caught:
        run_tool("code.review", {})
    assert "未注册" in caught.value.message


# --- ② 档位门禁：L3 无 approved 记录被拒（码 6 语义） --------------------------


def test_req_m1_005_l3_without_approval_rejected() -> None:
    for approval in (None, {"status": "pending"}, {"status": "rejected"}, {"kind": "deploy"}):
        with pytest.raises(FtwError) as denied:
            run_tool(TOOL_TRAIN_DEPLOY, dict(DEPLOY_PARAMS), approval=approval)
        assert denied.value.code == EXIT_APPROVAL
    for name, params in (
        (TOOL_CODE_GENERATE, {"project": "demo", "spec": {}, "idempotency_key": "c1"}),
        (TOOL_TRAIN_STOP, {"job_id": JOB_ID, "idempotency_key": "s1"}),
    ):
        with pytest.raises(FtwError) as denied:
            run_tool(name, params)
        assert denied.value.code == EXIT_APPROVAL


def test_req_m1_005_l3_with_wrong_kind_rejected() -> None:
    approved_heal = {"status": "approved", "kind": "heal"}
    with pytest.raises(FtwError) as caught:
        run_tool(TOOL_TRAIN_DEPLOY, dict(DEPLOY_PARAMS), approval=approved_heal)
    assert caught.value.code == EXIT_APPROVAL
    # EXT-04：stop 卡不能用于 deploy
    stop_card = {"status": "approved", "kind": "deploy", "payload": {"action": "stop"}}
    with pytest.raises(FtwError) as wrong_action:
        run_tool(TOOL_TRAIN_DEPLOY, dict(DEPLOY_PARAMS), approval=stop_card)
    assert wrong_action.value.code == EXIT_APPROVAL


def test_ext04_train_stop_rejects_brief_and_plain_deploy_cards() -> None:
    """EXT-04：拿 kind=brief 或普通 deploy 卡调 train.stop 必须退码 6，堵死误杀训练。"""
    stop_params = {"job_id": JOB_ID, "idempotency_key": "stop-guard-1"}
    for bad_card in (
        {"status": "approved", "kind": "brief"},
        {"status": "approved", "kind": "deploy"},
        {"status": "approved", "kind": "deploy", "payload": {"project": "demo"}},
        {"status": "pending", "kind": "deploy", "payload": {"action": "stop"}},
        {"status": "approved", "kind": "deploy", "payload": {"action": "stop", "job_id": JOB_ID}},
    ):
        with pytest.raises(FtwError) as caught:
            run_tool(TOOL_TRAIN_STOP, dict(stop_params), approval=bad_card)
        assert caught.value.code == EXIT_APPROVAL
    # 合法停止卡通过审批门到达 handler（缺 root 时按配置错返回而非码 6）
    valid_stop_card = {
        "status": "approved",
        "kind": "deploy",
        "payload": {"action": "stop", "job_id": JOB_ID, "project": "demo"},
    }
    with pytest.raises(FtwError) as reached:
        run_tool(TOOL_TRAIN_STOP, dict(stop_params), approval=valid_stop_card)
    assert reached.value.code != EXIT_APPROVAL
    assert "root" in reached.value.message


def test_ext10_code_propose_preserves_awaiting_edit_and_status(
    workspace: Path, demo: Path
) -> None:
    """EXT-10：_code_propose 保留 awaiting_edit 与 status 字段。"""
    result = run_tool(
        "code.propose",
        {"project": "demo", "instruction": "给 eval.py 加指标", "files": ["eval.py"]},
        executors={"root": workspace},
    )
    assert result["awaiting_edit"] is True
    assert result["status"] == "awaiting_edit"


def test_req_m1_005_l3_approved_reaches_handler() -> None:
    """approved 卡片放行档位门禁后落到真 handler（T-M1-12）；缺 root 时显式失败。"""
    approved_deploy = {
        "status": "approved",
        "kind": "deploy",
        "payload": {"project": "demo", "target": "local"},
    }
    with pytest.raises(FtwError) as reached:
        run_tool(TOOL_TRAIN_DEPLOY, dict(DEPLOY_PARAMS), approval=approved_deploy)
    assert reached.value.code != EXIT_APPROVAL
    assert "root" in reached.value.message  # handler 已执行，只缺 workspace 根


# --- ④ task.analyze：workspace 证据与缺口 --------------------------------------


def test_req_m1_005_task_analyze_gaps_and_evidence(workspace: Path, demo: Path) -> None:
    result = run_tool(
        TOOL_TASK_ANALYZE,
        {"conversation_id": CID, "user_input": "帮我微调个模型", "project": "demo"},
        executors={"root": workspace},
    )
    assert result["gaps"], "五项未给时应报缺口"
    first = result["gaps"][0]
    assert set(first) == {"key", "question", "priority"}
    assert first["key"] == "data_path"
    assert first["priority"] == "required"
    assert "projects/demo/reports/profile.json" in result["evidence_refs"]
    assert result["brief_draft"] is None


def test_req_m1_005_task_analyze_one_shot_brief_draft(workspace: Path) -> None:
    text = (
        "数据在 ~/data/qa_200.jsonl，基座 Qwen2.5-0.5B，验收 loss<2.0，"
        "本机跑 1 小时内，不做多语言"
    )
    result = run_tool(
        TOOL_TASK_ANALYZE,
        {"conversation_id": CID, "user_input": text, "max_questions": 3},
        executors={"root": workspace},
    )
    assert result["gaps"] == []
    brief = result["brief_draft"]
    assert brief is not None
    assert "~/data/qa_200.jsonl" in brief["goal"]
    assert brief["acceptance"][0]["criterion"] == "eval loss < 2.0"


def test_req_m1_005_task_analyze_requires_root() -> None:
    with pytest.raises(FtwError) as caught:
        run_tool(TOOL_TASK_ANALYZE, {"conversation_id": CID, "user_input": "微调"})
    assert "root" in caught.value.message


# --- spec.validate：纯函数包装 + patch 深合并 ----------------------------------


def test_req_m1_005_spec_validate_mapping_and_patch(workspace: Path) -> None:
    ok = run_tool(TOOL_SPEC_VALIDATE, {"spec_mapping": _mapping()}, executors={"root": workspace})
    assert ok == {"valid": True, "errors": []}
    patched = run_tool(
        TOOL_SPEC_VALIDATE,
        {"spec_mapping": _mapping(), "patch": {"metadata": {"goal": "客服问答"}}},
        executors={"root": workspace},
    )
    assert patched["valid"] is True
    broken = run_tool(
        TOOL_SPEC_VALIDATE,
        {"spec_mapping": _mapping(), "patch": {"data": {"sources": []}}},
        executors={"root": workspace},
    )
    assert broken["valid"] is False
    assert any(err["loc"] == "/data/sources" for err in broken["errors"])


def test_req_m1_005_spec_validate_reads_project_file(workspace: Path, demo: Path) -> None:
    result = run_tool(
        TOOL_SPEC_VALIDATE, {"project": "demo"}, executors={"root": workspace}
    )
    assert result["valid"] is True and result["errors"] == []


def test_req_m1_005_spec_validate_rejects_all_params_missing(workspace: Path) -> None:
    with pytest.raises(FtwError) as caught:
        run_tool(TOOL_SPEC_VALIDATE, {}, executors={"root": workspace})
    assert caught.value.code == EXIT_PARSE


# --- job.status / job.logs ------------------------------------------------------


def test_req_m1_005_job_status_with_metrics(workspace: Path, demo: Path) -> None:
    _fabricate_job(workspace, "demo", "experiments/exp-001", ["line-0"])
    result = run_tool(
        TOOL_JOB_STATUS,
        {"job_id": JOB_ID, "project": "demo"},
        executors={"root": workspace},
    )
    assert result["id"] == JOB_ID and result["status"] == "running"
    assert "metrics" in result
    with pytest.raises(FtwError) as mismatch:
        run_tool(
            TOOL_JOB_STATUS, {"job_id": JOB_ID, "project": "other"}, executors={"root": workspace}
        )
    assert "属于工程 demo" in mismatch.value.message


def test_req_m1_005_job_logs_tail_and_since_bytes(workspace: Path, demo: Path) -> None:
    _fabricate_job(workspace, "demo", None, [f"line-{index}" for index in range(10)])
    tailed = run_tool(
        TOOL_JOB_LOGS, {"job_id": JOB_ID, "tail_lines": 3}, executors={"root": workspace}
    )
    assert tailed["status"] == "running"
    lines = tailed["text"].splitlines()
    assert lines == ["line-7", "line-8", "line-9"]
    with (workspace / "runs/demo/test.log").open("a", encoding="utf-8") as handle:
        handle.write("line-10\n")
    incremental = run_tool(
        TOOL_JOB_LOGS,
        {"job_id": JOB_ID, "since_bytes": tailed["position"]},
        executors={"root": workspace},
    )
    assert incremental["text"].splitlines() == ["line-10"]
    assert incremental["position"] > tailed["position"]


# --- train.diagnose（只读）：error.json/recovery.json → findings ----------------


def test_req_m1_005_train_diagnose_reads_run_reports(workspace: Path, demo: Path) -> None:
    _fabricate_job(workspace, "demo", "experiments/exp-001", ["line-0"])
    jobs.mark_finished(workspace, JOB_ID, 1)
    run_dir = _write_run_reports(workspace, "demo", "experiments/exp-001", attempts=2)
    before = (run_dir / "error.json").read_text(encoding="utf-8")
    result = run_tool(
        TOOL_TRAIN_DIAGNOSE, {"job_id": JOB_ID, "auto_heal": True}, executors={"root": workspace}
    )
    assert result["requires_approval"] is True  # 2 次白名单自愈已用尽 → 码 6 语义
    assert result["heal_plan"] is None and result["retried"] is False
    finding = result["findings"][0]
    assert finding["signal"] == "OOM"
    paths = [item["path"] for item in finding["evidence"]]
    assert "projects/demo/experiments/exp-001/error.json" in paths
    assert "runs/demo/test.log" in paths  # 日志路径必在证据里（G-CHAT-005 口径）
    assert any("21032" in item["text"] for item in finding["evidence"])
    recovery = result["findings"][1]
    assert recovery["signal"] == "AUTO_HEAL_ATTEMPTS"
    assert recovery["suggestion"] is not None
    assert (run_dir / "error.json").read_text(encoding="utf-8") == before  # 只读不写


def test_req_m1_005_train_diagnose_below_limit_needs_no_approval(
    workspace: Path, demo: Path
) -> None:
    _fabricate_job(workspace, "demo", "experiments/exp-001", ["line-0"])
    jobs.mark_finished(workspace, JOB_ID, 1)
    _write_run_reports(workspace, "demo", "experiments/exp-001", attempts=1)
    result = run_tool(TOOL_TRAIN_DIAGNOSE, {"job_id": JOB_ID}, executors={"root": workspace})
    assert result["requires_approval"] is False


def test_req_m1_005_train_diagnose_without_reports_is_info(workspace: Path, demo: Path) -> None:
    _fabricate_job(workspace, "demo", None, ["line-0"])
    result = run_tool(TOOL_TRAIN_DIAGNOSE, {"job_id": JOB_ID}, executors={"root": workspace})
    assert result["requires_approval"] is False
    finding = result["findings"][0]
    assert finding["signal"] == "NO_ERROR_REPORT" and finding["severity"] == "info"
    assert finding["evidence"][0]["path"] == "runs/demo/test.log"


def test_code_generate_writes_task_brief_into_spec(workspace: Path) -> None:
    """对话流生成的工程要把确认过的简报写进 /task/brief（ADR-0015，T-M1-19 验收）。"""
    spec = _mapping()
    spec["metadata"]["goal"] = "客服答复微调，loss < 2.0"
    result = run_tool(
        TOOL_CODE_GENERATE,
        {"project": "brief-demo", "spec": spec, "idempotency_key": "c-brief-1"},
        approval={"status": "approved", "kind": "brief"},
        executors={"root": workspace},
    )
    assert result["created"] is True
    project, errors = load_project(workspace / "projects" / "brief-demo" / "project.yaml")
    assert errors == []
    brief = project.task.brief
    assert brief is not None
    assert brief.goal == "loss < 2.0"
    assert brief.non_goals == ["多语言"]
    assert brief.acceptance[0].criterion == "eval loss < 2.0"
    assert project.metadata.goal == "客服答复微调，loss < 2.0"


def test_code_generate_without_brief_keeps_spec_clean(workspace: Path) -> None:
    """无简报（CLI 直接 ftflow new 的路径）不写空 task 段，旧工程不受影响。"""
    spec = _mapping()
    del spec["task"]
    result = run_tool(
        TOOL_CODE_GENERATE,
        {"project": "no-brief", "spec": spec, "idempotency_key": "c-nobrief-1"},
        approval={"status": "approved", "kind": "brief"},
        executors={"root": workspace},
    )
    assert result["created"] is True
    body = yaml.safe_load(
        (workspace / "projects" / "no-brief" / "project.yaml").read_text(encoding="utf-8")
    )
    assert "task" not in body


def test_code_generate_same_key_different_body_raises_instead_of_replaying(
    workspace: Path,
) -> None:
    """工具层同键异体：抛 FtwError 而不是静默回放（Fix-3 的 6 处之一）。

    实测退出码/错误码：code=2（EXIT_CONFIG），
    message「同一个 Idempotency-Key 被用于不同的请求内容」。
    回退 Fix-3 后工具层不传 fingerprint，第二次会静默返回 created=False，红。
    """
    spec = _mapping()
    approval = {"status": "approved", "kind": "brief"}
    params = {"project": "fp-demo", "spec": spec, "idempotency_key": "fp-1"}

    first = run_tool(TOOL_CODE_GENERATE, params, approval=approval, executors={"root": workspace})
    assert first["created"] is True

    different = dict(spec)
    different["task"] = {
        "brief": {**spec["task"]["brief"], "goal": "换一个完全不同的目标"}
    }
    with pytest.raises(FtwError) as caught:
        run_tool(
            TOOL_CODE_GENERATE,
            {**params, "spec": different},
            approval=approval,
            executors={"root": workspace},
        )
    assert caught.value.code == EXIT_CONFIG
    assert "不同的请求内容" in caught.value.message
    assert caught.value.hint

    # 异体冲突不污染原键：同键同体仍按首次结果回放。
    replay = run_tool(
        TOOL_CODE_GENERATE, params, approval=approval, executors={"root": workspace}
    )
    assert replay["created"] is False


# --- Task 2：选型 / 目标 / 评测 / 导出 / 试聊 / 组合根接线 ---------------------


def _imported_roots(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "import_module":
                if node.args and isinstance(node.args[0], ast.Constant):
                    if isinstance(node.args[0].value, str):
                        found.add(node.args[0].value)
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                if node.args and isinstance(node.args[0], ast.Constant):
                    if isinstance(node.args[0].value, str):
                        found.add(node.args[0].value)
    return found


def test_task2_layer_guard_tools_and_cli_imports() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    tools_path = repo_root / "src" / "ftflow" / "agent" / "tools.py"
    tools_imports = _imported_roots(ast.parse(tools_path.read_text(encoding="utf-8")))
    forbidden_prefixes = ("ftflow.api", "ftflow.supervisor", "ftflow.deploy", "ftflow.runtime")
    for mod in tools_imports:
        assert not any(
            mod == prefix or mod.startswith(f"{prefix}.") for prefix in forbidden_prefixes
        ), f"agent/tools.py 不得导入 {mod}"

    cli_dir = repo_root / "src" / "ftflow" / "cli"
    for py_file in sorted(cli_dir.rglob("*.py")):
        cli_imports = _imported_roots(ast.parse(py_file.read_text(encoding="utf-8")))
        for mod in cli_imports:
            assert mod != "fastapi" and not mod.startswith("fastapi."), (
                f"{py_file} 不得导入 {mod}"
            )


def test_selector_recommend_local_cpu_only_skips_write(
    workspace: Path, demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = demo / "project.yaml"
    before = spec_path.read_text(encoding="utf-8")
    monkeypatch.setattr(
        hardware,
        "profile",
        lambda target="local", root=None, refresh=False: hardware.HardwareProfile(
            target=target, accelerator="cpu", gpu_count=0, memory_gb=16
        ),
    )
    result = run_tool(
        TOOL_SELECTOR_RECOMMEND,
        {"project": "demo", "target": "local", "apply": True},
        executors={"root": workspace},
    )
    assert result["feasible"] is False
    assert result["applied"] is False
    assert result["choices"] == []
    assert result["warning"]
    assert spec_path.read_text(encoding="utf-8") == before


def test_selector_recommend_remote_skips_preflight_and_write(
    workspace: Path, demo: Path
) -> None:
    spec_path = demo / "project.yaml"
    before = spec_path.read_text(encoding="utf-8")

    def _must_not_run(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("selector.recommend 不得把 EXEC_PREFLIGHT_REMOTE 当作硬件画像器调用")

    result = run_tool(
        TOOL_SELECTOR_RECOMMEND,
        {"project": "demo", "target": "gpu198", "apply": True},
        executors={"root": workspace, EXEC_PREFLIGHT_REMOTE: _must_not_run},
    )
    assert result["feasible"] is None
    assert result["applied"] is False
    assert result["choices"] == []
    assert result["warnings"] == []
    assert "硬件画像" in result["warning"]
    assert spec_path.read_text(encoding="utf-8") == before


def test_selector_recommend_preserve_override_and_audit(
    workspace: Path, demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = demo / "project.yaml"
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    raw["model"]["id"] = "Qwen/Qwen2.5-0.5B-Instruct"
    spec_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(
        hardware,
        "profile",
        lambda target="local", root=None, refresh=False: hardware.HardwareProfile(
            target=target,
            accelerator="cuda",
            gpu_name="RTX 4090",
            vram_total_mib=24576,
            compute_capability=8.9,
            bf16_supported=True,
            memory_gb=64,
        ),
    )
    preview = run_tool(
        TOOL_SELECTOR_RECOMMEND,
        {"project": "demo", "target": "local", "apply": False},
        executors={"root": workspace},
    )
    assert preview["feasible"] is True
    assert preview["applied"] is False
    assert preview["choices"]
    recommended_model = preview["choices"][0]["model"]
    assert recommended_model != "Qwen/Qwen2.5-0.5B-Instruct"

    preserved = run_tool(
        TOOL_SELECTOR_RECOMMEND,
        {"project": "demo", "target": "local", "apply": True, "allow_model_override": False},
        executors={"root": workspace},
    )
    assert preserved["applied"] is True
    after_preserve = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert after_preserve["model"]["id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert after_preserve["training"]["steps"][0]["precision"] == preserved["choices"][0][
        "precision"
    ]

    audit_path = workspace / "agent" / "audit" / "demo.jsonl"
    assert audit_path.is_file()
    entries = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert entries[-1]["action"] == "selector.recommend.apply"
    assert entries[-1]["model_overridden"] is False

    overridden = run_tool(
        TOOL_SELECTOR_RECOMMEND,
        {"project": "demo", "target": "local", "apply": True, "allow_model_override": True},
        executors={"root": workspace},
    )
    assert overridden["applied"] is True
    after_override = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert after_override["model"]["id"] == recommended_model
    entries = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert entries[-1]["model_overridden"] is True


def test_selector_recommend_rejects_symlink_project_yaml(
    workspace: Path, demo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = demo / "project.yaml"
    outside = tmp_path / "outside.yaml"
    outside.write_text(spec_path.read_text(encoding="utf-8"), encoding="utf-8")
    spec_path.unlink()
    spec_path.symlink_to(outside)
    monkeypatch.setattr(
        hardware,
        "profile",
        lambda target="local", root=None, refresh=False: hardware.HardwareProfile(
            target=target,
            accelerator="cuda",
            gpu_name="RTX 4090",
            vram_total_mib=24576,
            compute_capability=8.9,
            bf16_supported=True,
            memory_gb=64,
        ),
    )
    with pytest.raises(FtwError) as caught:
        run_tool(
            TOOL_SELECTOR_RECOMMEND,
            {"project": "demo", "target": "local", "apply": True},
            executors={"root": workspace},
        )
    assert caught.value.code == EXIT_CONFIG


def test_bad_target_alias_rejected_in_selector_and_codegen(workspace: Path, demo: Path) -> None:
    for bad_target in ("../evil", "gpu\n198", "a/b", "foo..bar", "a\\b"):
        with pytest.raises(ToolParamError):
            run_tool(
                TOOL_SELECTOR_RECOMMEND,
                {"project": "demo", "target": bad_target},
                executors={"root": workspace},
            )
        spec_map = _mapping()
        spec_map["training"]["target"] = bad_target
        with pytest.raises(ToolParamError):
            run_tool(
                TOOL_CODE_GENERATE,
                {"project": "bad-tgt", "spec": spec_map, "idempotency_key": "bt-1"},
                approval={"status": "approved", "kind": "brief"},
                executors={"root": workspace},
            )


def test_code_generate_forwards_method_and_target(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_explicit = _mapping()
    spec_explicit["training"]["steps"][0]["method"] = "lora"
    spec_explicit["training"]["target"] = "gpu198"
    run_tool(
        TOOL_CODE_GENERATE,
        {"project": "fwd-explicit", "spec": spec_explicit, "idempotency_key": "fwd-1"},
        approval={"status": "approved", "kind": "brief"},
        executors={"root": workspace},
    )
    body = yaml.safe_load(
        (workspace / "projects" / "fwd-explicit" / "project.yaml").read_text(encoding="utf-8")
    )
    assert body["training"]["steps"][0]["method"] == "lora"
    assert body["training"]["target"] == "gpu198"

    captured: dict[str, Any] = {}
    orig_new_project = ws_module.new_project

    def _spy(
        root: Path,
        name: str,
        goal: str | None,
        model: str | None,
        *,
        options: ws_module.NewProjectOptions | None = None,
    ) -> Path:
        captured["options"] = options
        return orig_new_project(root, name, goal, model, options=options)

    monkeypatch.setattr(ws_module, "new_project", _spy)
    spec_auto = _mapping()
    del spec_auto["training"]["steps"][0]["method"]
    run_tool(
        TOOL_CODE_GENERATE,
        {"project": "fwd-auto", "spec": spec_auto, "idempotency_key": "fwd-2"},
        approval={"status": "approved", "kind": "brief"},
        executors={"root": workspace},
    )
    opts = captured["options"]
    assert opts is not None
    assert opts.method is None
    assert opts.auto_method is True


def test_target_list_prepends_local_and_strips_ssh_key(workspace: Path) -> None:
    raw = {"gpu198": {"host": "10.0.0.1", "user": "ubuntu", "port": 22, "key": "/secret/id_rsa"}}
    listed = run_tool(
        TOOL_TARGET_LIST,
        {"include_local": True},
        executors={"root": workspace, EXEC_LIST_TARGETS: lambda _r: raw},
    )
    assert listed["targets"][0] == {"alias": "local", "label": "本机", "kind": "local"}
    assert listed["targets"][1]["alias"] == "gpu198"
    assert "key" not in listed["targets"][1]
    assert raw["gpu198"]["key"] == "/secret/id_rsa"

    remote_only = run_tool(
        TOOL_TARGET_LIST,
        {"include_local": False},
        executors={"root": workspace, EXEC_LIST_TARGETS: lambda _r: raw},
    )
    assert [row["alias"] for row in remote_only["targets"]] == ["gpu198"]

    fallback = run_tool(
        TOOL_TARGET_LIST,
        {"include_local": True},
        executors={"root": workspace},
    )
    assert fallback["targets"] == [{"alias": "local", "label": "本机", "kind": "local"}]


def test_train_deploy_rejects_eval_and_export_cards() -> None:
    for bad_action in ("eval", "export", "stop"):
        card = {"status": "approved", "kind": "deploy", "payload": {"action": bad_action}}
        with pytest.raises(FtwError) as caught:
            run_tool(TOOL_TRAIN_DEPLOY, dict(DEPLOY_PARAMS), approval=card)
        assert caught.value.code == EXIT_APPROVAL


def test_eval_run_action_guards_r2_fail_closed_and_idempotency(
    workspace: Path, demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {"project": "demo", "max_new_tokens": 128, "idempotency_key": "eval-1"}
    for bad_card in (
        None,
        {"status": "approved", "kind": "deploy"},
        {"status": "approved", "kind": "deploy", "payload": {"action": "stop"}},
        {"status": "approved", "kind": "deploy", "payload": {"action": "train"}},
        {"status": "approved", "kind": "deploy", "payload": {"action": "export"}},
    ):
        with pytest.raises(FtwError) as denied:
            run_tool(TOOL_EVAL_RUN, params, approval=bad_card, executors={"root": workspace})
        assert denied.value.code == EXIT_APPROVAL

    valid_card = {
        "status": "approved",
        "kind": "deploy",
        "payload": {"action": "eval", "project": "demo"},
    }
    calls: list[tuple[Any, ...]] = []

    def _start(root: Path, project: str, kind: str, command: str, *, argv: list[str]) -> Any:
        calls.append((project, kind, command, argv))
        jobs.create_job(root, JOB_ID, project, kind, command, f"runs/{project}/eval.log", argv=argv)
        return jobs.get_job(root, JOB_ID)

    # 缺分片时 R2 fail-closed 退 11 且释放幂等键
    with pytest.raises(FtwError) as leaked:
        run_tool(
            TOOL_EVAL_RUN,
            params,
            approval=valid_card,
            executors={"root": workspace, EXEC_START_DETACHED: _start},
        )
    assert leaked.value.code == EXIT_LEAK
    assert (demo / "reports" / "leakage.json").is_file()
    assert calls == []

    # 审计失败且 exit_code 缺失/为 0 时兜底 EXIT_LEAK
    monkeypatch.setattr(
        audit,
        "audit_overlaps",
        lambda *_a, **_kw: {"ok": False, "exit_code": 0, "overlaps": [], "message": "boom"},
    )
    with pytest.raises(FtwError) as fallback_leak:
        run_tool(
            TOOL_EVAL_RUN,
            params,
            approval=valid_card,
            executors={"root": workspace, EXEC_START_DETACHED: _start},
        )
    assert fallback_leak.value.code == EXIT_LEAK

    # 审计通过后同键可重试起跑，再次调用幂等回放
    monkeypatch.setattr(
        audit,
        "audit_overlaps",
        lambda *_a, **_kw: {"ok": True, "exit_code": 0, "overlaps": [], "checked": {"train": 1}},
    )
    first = run_tool(
        TOOL_EVAL_RUN,
        params,
        approval=valid_card,
        executors={"root": workspace, EXEC_START_DETACHED: _start},
    )
    assert first["job_id"] == JOB_ID
    assert first["replayed"] is False
    assert len(calls) == 1

    replay = run_tool(
        TOOL_EVAL_RUN,
        params,
        approval=valid_card,
        executors={"root": workspace, EXEC_START_DETACHED: _start},
    )
    assert replay["job_id"] == JOB_ID
    assert replay["replayed"] is True
    assert len(calls) == 1


def test_model_export_strict_bool_dry_run_and_approval(
    workspace: Path, demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbid_install(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("model.export 不得调用 llama_cpp.install_llama_cpp")

    monkeypatch.setattr(llama_cpp, "install_llama_cpp", _forbid_install)
    monkeypatch.setattr(
        model_export,
        "describe_model_export",
        lambda root, name, *, options: (
            "model.export",
            f"ftflow model export {name} --format {options.fmt}",
            ["python", "-m", "ftflow.runtime.model_export_cli"],
            {
                "ok": True,
                "dry_run": options.dry_run,
                "project": name,
                "export_id": "exp-001",
                "output_dir": "artifacts/exports/exp-001",
                "format": options.fmt,
                "quant": options.quant if options.fmt in ("gguf", "ollama") else None,
            },
        ),
    )

    for bad_bool in ("true", 1, 0):
        with pytest.raises(ToolParamError):
            run_tool(
                TOOL_MODEL_EXPORT,
                {"project": "demo", "dry_run": bad_bool},
                executors={"root": workspace},
            )
    with pytest.raises(ToolParamError):
        run_tool(
            TOOL_MODEL_EXPORT,
            {"project": "demo", "fmt": "gguf", "quant": "q2_k", "dry_run": True},
            executors={"root": workspace},
        )

    dry = run_tool(
        TOOL_MODEL_EXPORT,
        {"project": "demo", "fmt": "gguf", "quant": "q4_k_m", "dry_run": True},
        approval=None,
        executors={"root": workspace},
    )
    assert dry["dry_run"] is True
    assert dry["job_id"] is None

    for bad_card in (
        None,
        {"status": "approved", "kind": "deploy"},
        {"status": "approved", "kind": "deploy", "payload": {"action": "stop"}},
        {"status": "approved", "kind": "deploy", "payload": {"action": "eval"}},
    ):
        with pytest.raises(FtwError) as denied:
            run_tool(
                TOOL_MODEL_EXPORT,
                {"project": "demo", "dry_run": False, "idempotency_key": "exp-1"},
                approval=bad_card,
                executors={"root": workspace},
            )
        assert denied.value.code == EXIT_APPROVAL

    valid_card = {
        "status": "approved",
        "kind": "deploy",
        "payload": {"action": "export", "project": "demo"},
    }
    with pytest.raises(ToolParamError):
        run_tool(
            TOOL_MODEL_EXPORT,
            {"project": "demo", "dry_run": False, "idempotency_key": "   "},
            approval=valid_card,
            executors={"root": workspace},
        )

    started_calls: list[str] = []

    def _start(root: Path, project: str, kind: str, command: str, *, argv: list[str]) -> Any:
        started_calls.append(kind)
        jobs.create_job(root, JOB_ID, project, kind, command, f"runs/{project}/exp.log", argv=argv)
        return jobs.get_job(root, JOB_ID)

    real = run_tool(
        TOOL_MODEL_EXPORT,
        {"project": "demo", "fmt": "merged", "dry_run": False, "idempotency_key": "exp-1"},
        approval=valid_card,
        executors={"root": workspace, EXEC_START_DETACHED: _start},
    )
    assert real["job_id"] == JOB_ID
    assert real["replayed"] is False
    assert started_calls == ["model.export"]

    replay = run_tool(
        TOOL_MODEL_EXPORT,
        {"project": "demo", "fmt": "merged", "dry_run": False, "idempotency_key": "exp-1"},
        approval=valid_card,
        executors={"root": workspace, EXEC_START_DETACHED: _start},
    )
    assert replay["replayed"] is True
    assert len(started_calls) == 1


def test_playground_status_read_only_adapters(workspace: Path, demo: Path) -> None:
    empty = run_tool(TOOL_PLAYGROUND_STATUS, {"project": "demo"}, executors={"root": workspace})
    assert empty == {"project": "demo", "ready": False, "adapters": []}

    for exp_name in ("exp-001", "exp-002"):
        cfg = demo / "artifacts" / "adapters" / exp_name / "adapter_config.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("{}", encoding="utf-8")

    ready = run_tool(TOOL_PLAYGROUND_STATUS, {"project": "demo"}, executors={"root": workspace})
    assert ready["ready"] is True
    assert [row["exp_id"] for row in ready["adapters"]] == ["exp-002", "exp-001"]


def test_composition_roots_enrich_executors_and_preflight_hook(
    workspace: Path, demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.agent.planner import Executors
    from ftflow.api.app import create_app
    from ftflow.cli import main as cli_main
    from ftflow.deploy import orchestrate, remote

    remote.add_remote(workspace, "gpu198", "10.0.0.2", "ubuntu", 22, "/home/u/.ssh/id_rsa")
    monkeypatch.setattr(
        orchestrate,
        "preflight_deploy",
        lambda _root, _proj, target: [
            runner.Check("REMOTE", True, f"ok:{target}", "no hint")
        ],
    )
    try:
        app = create_app(
            workspace,
            executors=Executors(
                root=workspace, start_detached=lambda *_a, **_kw: SimpleNamespace()
            ),
        )
        exec_map = app.state.ctx.executors_map
        assert EXEC_LIST_TARGETS in exec_map
        assert EXEC_PREFLIGHT_REMOTE in exec_map
        targets = exec_map[EXEC_LIST_TARGETS](workspace)
        assert targets[0]["alias"] == "gpu198"
        assert "key" not in targets[0]
        checks = exec_map[EXEC_PREFLIGHT_REMOTE](workspace, "demo", "gpu198")
        assert checks == [{"code": "REMOTE", "ok": True, "message": "ok:gpu198", "hint": "no hint"}]
        assert chat._REMOTE_DEPLOY_PREFLIGHT is not None
        assert chat._REMOTE_DEPLOY_PREFLIGHT(workspace, "demo", "gpu198") == checks

        chat.register_remote_deploy_preflight(None)
        _backend, cli_map = cli_main._chat_runtime(workspace)
        assert EXEC_LIST_TARGETS in cli_map
        assert EXEC_PREFLIGHT_REMOTE in cli_map
        assert "key" not in cli_map[EXEC_LIST_TARGETS](workspace)[0]
        assert chat._REMOTE_DEPLOY_PREFLIGHT is not None
        assert chat._REMOTE_DEPLOY_PREFLIGHT(workspace, "demo", "gpu198") == checks
    finally:
        chat.register_remote_deploy_preflight(None)


def test_cross_project_and_param_binding_rejected_for_deploy_cards() -> None:
    # eval.run：跨工程、缺/空 project、adapter/max_new_tokens 不符（含 bool）全部退码 6
    eval_base = {
        "project": "proj-b",
        "adapter": "artifacts/adapters/exp-001",
        "max_new_tokens": 128,
        "idempotency_key": "ev-bind-1",
    }
    for bad_payload in (
        {"action": "eval"},
        {"action": "eval", "project": ""},
        {"action": "eval", "project": "proj-a"},
        {"action": "eval", "project": "proj-b", "adapter": "artifacts/adapters/exp-002"},
        {"action": "eval", "project": "proj-b", "adapter": ""},
        {"action": "eval", "project": "proj-b", "max_new_tokens": 256},
        {"action": "eval", "project": "proj-b", "max_new_tokens": True},
    ):
        card = {"status": "approved", "kind": "deploy", "payload": bad_payload}
        with pytest.raises(FtwError) as caught:
            run_tool(TOOL_EVAL_RUN, dict(eval_base), approval=card)
        assert caught.value.code == EXIT_APPROVAL

    valid_eval_card = {
        "status": "approved",
        "kind": "deploy",
        "payload": {
            "action": "eval",
            "project": "proj-b",
            "adapter": "artifacts/adapters/exp-001",
            "max_new_tokens": 128,
        },
    }
    with pytest.raises(FtwError) as eval_reached:
        run_tool(TOOL_EVAL_RUN, dict(eval_base), approval=valid_eval_card)
    assert eval_reached.value.code != EXIT_APPROVAL

    # model.export：跨工程、缺/空 project、fmt/quant/adapter 不符全部退码 6
    exp_base = {
        "project": "proj-b",
        "fmt": "merged",
        "quant": "q4_k_m",
        "adapter": "exp-001",
        "dry_run": False,
        "idempotency_key": "ex-bind-1",
    }
    for bad_payload in (
        {"action": "export"},
        {"action": "export", "project": ""},
        {"action": "export", "project": "proj-a", "fmt": "merged"},
        {"action": "export", "project": "proj-b", "fmt": "ollama"},
        {"action": "export", "project": "proj-b", "quant": "q8_0"},
        {"action": "export", "project": "proj-b", "adapter": "exp-002"},
    ):
        card = {"status": "approved", "kind": "deploy", "payload": bad_payload}
        with pytest.raises(FtwError) as caught:
            run_tool(TOOL_MODEL_EXPORT, dict(exp_base), approval=card)
        assert caught.value.code == EXIT_APPROVAL

    valid_exp_card = {
        "status": "approved",
        "kind": "deploy",
        "payload": {
            "action": "export",
            "project": "proj-b",
            "fmt": "merged",
            "quant": "q4_k_m",
            "adapter": "exp-001",
        },
    }
    with pytest.raises(FtwError) as exp_reached:
        run_tool(TOOL_MODEL_EXPORT, dict(exp_base), approval=valid_exp_card)
    assert exp_reached.value.code != EXIT_APPROVAL

    # train.deploy：带 project/target 的卡片拒跨工程/跨目标重放（无 payload 旧卡仍放行）
    train_card = {
        "status": "approved",
        "kind": "deploy",
        "payload": {"action": "train", "project": "proj-a", "target": "gpu198"},
    }
    for bad_params in (
        {"project": "proj-b", "target": "gpu198", "idempotency_key": "tr-1"},
        {"project": "proj-a", "target": "local", "idempotency_key": "tr-2"},
    ):
        with pytest.raises(FtwError) as caught:
            run_tool(TOOL_TRAIN_DEPLOY, bad_params, approval=train_card)
        assert caught.value.code == EXIT_APPROVAL


def test_selector_apply_pops_stale_lora_rerenders_recipe_and_warns_hand_edit(
    workspace: Path, demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = demo / "project.yaml"
    recipe_path = demo / "recipes" / "llamafactory_sft.yaml"
    train_recipe_path = demo / "train" / "recipe.yaml"

    # 初始工程强制为 qlora + lora 段，先渲染一次建立干净基线
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    raw["training"]["steps"][0]["method"] = "qlora"
    raw["training"]["steps"][0]["lora"] = {
        "rank": 16,
        "alpha": 32,
        "target_modules": "all_linear",
    }
    spec_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    initial_project, errs = load_project(spec_path)
    assert errs == []
    rendered_initial = generator.render_files(initial_project)
    recipe_path.write_text(rendered_initial["recipes/llamafactory_sft.yaml"], encoding="utf-8")
    train_recipe_path.write_text(rendered_initial["train/recipe.yaml"], encoding="utf-8")
    from ftflow.core import edits

    edits.baseline_init(demo)
    assert "quantization_bit: 4" in recipe_path.read_text(encoding="utf-8")

    # 切到 lora：配方同步去掉 quantization_bit: 4
    lora_choice = selector.Choice(
        model=initial_project.model.id,
        method="lora",
        precision="bf16",
        vram_est_gb=6.0,
        formula="test",
        hyperparams=selector.Hyperparams(rank=8, alpha=16),
    )
    monkeypatch.setattr(
        generator,
        "project_recommendation",
        lambda _dir, _hw: selector.Recommendation(choices=[lora_choice]),
    )
    res_lora = run_tool(
        TOOL_SELECTOR_RECOMMEND,
        {"project": "demo", "target": "local", "apply": True},
        executors={"root": workspace},
    )
    assert res_lora["applied"] is True
    assert "quantization_bit: 4" not in recipe_path.read_text(encoding="utf-8")
    assert "lora_rank: 8" in recipe_path.read_text(encoding="utf-8")

    # 切到 full（rank=None）：弹掉 stale lora，配方改为 finetuning_type: full 且无 lora/quant
    full_choice = selector.Choice(
        model=initial_project.model.id,
        method="full",
        precision="bf16",
        vram_est_gb=12.0,
        formula="test",
        hyperparams=selector.Hyperparams(),
    )
    monkeypatch.setattr(
        generator,
        "project_recommendation",
        lambda _dir, _hw: selector.Recommendation(choices=[full_choice]),
    )
    res_full = run_tool(
        TOOL_SELECTOR_RECOMMEND,
        {"project": "demo", "target": "local", "apply": True},
        executors={"root": workspace},
    )
    assert res_full["applied"] is True
    after_full = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert "lora" not in after_full["training"]["steps"][0]
    recipe_text = recipe_path.read_text(encoding="utf-8")
    assert "finetuning_type: full" in recipe_text
    assert "quantization_bit" not in recipe_text
    assert "lora_rank" not in recipe_text

    # 手改配方不被静默覆盖，并透出 warning
    recipe_path.write_text(recipe_text + "# hand-edited\n", encoding="utf-8")
    res_warn = run_tool(
        TOOL_SELECTOR_RECOMMEND,
        {"project": "demo", "target": "local", "apply": True},
        executors={"root": workspace},
    )
    assert "# hand-edited" in recipe_path.read_text(encoding="utf-8")
    assert res_warn["warning"] and "recipes/llamafactory_sft.yaml" in res_warn["warning"]


def test_eval_run_bounds_adapter_hardening_target_dedup_and_empty_job_id(
    workspace: Path, demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. EvalRunParams.max_new_tokens 边界在 Pydantic 层拦截，不落盘 leakage.json
    eval_card = {
        "status": "approved",
        "kind": "deploy",
        "payload": {"action": "eval", "project": "demo"},
    }
    leakage = demo / "reports" / "leakage.json"
    for bad_tokens in (1, 4096):
        with pytest.raises(ToolParamError):
            run_tool(
                TOOL_EVAL_RUN,
                {"project": "demo", "max_new_tokens": bad_tokens, "idempotency_key": "tok-1"},
                approval=eval_card,
                executors={"root": workspace},
            )
        assert not leakage.exists()

    # 2. _validate_eval_adapter 拒绝反斜杠与 "."（工程根）
    from ftflow.agent.tools import _validate_eval_adapter

    for bad_adapter in ("a\\b", "."):
        with pytest.raises(FtwError) as caught:
            _validate_eval_adapter(demo, bad_adapter)
        assert caught.value.code == EXIT_CONFIG

    # 3. _target_list 去重 alias="local"
    listed_map = run_tool(
        TOOL_TARGET_LIST,
        {"include_local": True},
        executors={
            "root": workspace,
            EXEC_LIST_TARGETS: lambda _r: {
                "local": {"host": "127.0.0.1", "key": "/secret"},
                "gpu198": {"host": "10.0.0.1"},
            },
        },
    )
    assert [row["alias"] for row in listed_map["targets"]] == ["local", "gpu198"]
    listed_list = run_tool(
        TOOL_TARGET_LIST,
        {"include_local": True},
        executors={
            "root": workspace,
            EXEC_LIST_TARGETS: lambda _r: [
                {"alias": "local", "host": "127.0.0.1"},
                {"alias": "gpu198", "host": "10.0.0.1"},
            ],
        },
    )
    assert [row["alias"] for row in listed_list["targets"]] == ["local", "gpu198"]

    # 4. start_detached 返回空 job_id：抛 EXIT_RUNTIME 且不释放幂等占位
    monkeypatch.setattr(
        audit,
        "audit_overlaps",
        lambda *_a, **_kw: {"ok": True, "exit_code": 0, "overlaps": [], "checked": {"train": 1}},
    )
    eval_calls = 0

    def _empty_eval_start(*_a: Any, **_kw: Any) -> Any:
        nonlocal eval_calls
        eval_calls += 1
        return SimpleNamespace(id="")

    with pytest.raises(FtwError) as eval_empty:
        run_tool(
            TOOL_EVAL_RUN,
            {"project": "demo", "max_new_tokens": 64, "idempotency_key": "empty-ev"},
            approval=eval_card,
            executors={"root": workspace, EXEC_START_DETACHED: _empty_eval_start},
        )
    assert eval_empty.value.code == EXIT_RUNTIME
    with pytest.raises(FtwError) as eval_busy:
        run_tool(
            TOOL_EVAL_RUN,
            {"project": "demo", "max_new_tokens": 64, "idempotency_key": "empty-ev"},
            approval=eval_card,
            executors={"root": workspace, EXEC_START_DETACHED: _empty_eval_start},
        )
    assert "正在处理" in eval_busy.value.message
    assert eval_calls == 1

    monkeypatch.setattr(
        model_export,
        "describe_model_export",
        lambda _root, name, *, options: (
            "model.export",
            f"ftflow model export {name}",
            ["python", "-m", "ftflow.runtime.model_export_cli"],
            {
                "ok": True,
                "dry_run": options.dry_run,
                "project": name,
                "export_id": "exp-001",
                "output_dir": "artifacts/exports/exp-001",
            },
        ),
    )
    export_card = {
        "status": "approved",
        "kind": "deploy",
        "payload": {"action": "export", "project": "demo"},
    }
    export_calls = 0

    def _empty_export_start(*_a: Any, **_kw: Any) -> Any:
        nonlocal export_calls
        export_calls += 1
        return SimpleNamespace(id="")

    with pytest.raises(FtwError) as exp_empty:
        run_tool(
            TOOL_MODEL_EXPORT,
            {"project": "demo", "dry_run": False, "idempotency_key": "empty-ex"},
            approval=export_card,
            executors={"root": workspace, EXEC_START_DETACHED: _empty_export_start},
        )
    assert exp_empty.value.code == EXIT_RUNTIME
    with pytest.raises(FtwError) as exp_busy:
        run_tool(
            TOOL_MODEL_EXPORT,
            {"project": "demo", "dry_run": False, "idempotency_key": "empty-ex"},
            approval=export_card,
            executors={"root": workspace, EXEC_START_DETACHED: _empty_export_start},
        )
    assert "正在处理" in exp_busy.value.message
    assert export_calls == 1


def test_approval_view_rejects_non_mapping_non_none_payload() -> None:
    from ftflow.agent.tools import _approval_view

    assert _approval_view({"status": "approved", "kind": "deploy", "payload": None}) == (
        "approved",
        "deploy",
        {},
    )
    for bad_payload in ("corrupt", 123, ["x"]):
        with pytest.raises(FtwError) as caught:
            _approval_view({"status": "approved", "kind": "deploy", "payload": bad_payload})
        assert caught.value.code == EXIT_APPROVAL


def test_job_logs_scrubs_secrets_and_root_preserving_byte_offset(
    workspace: Path, demo: Path
) -> None:
    secret = "sk-1234567890abcdefghijklmnop"
    log_rel = "runs/demo/secret.log"
    log_file = workspace / log_rel
    log_file.parent.mkdir(parents=True, exist_ok=True)
    line1 = f"path={workspace}/projects/demo key={secret}\n"
    line2 = "next line ok\n"
    log_file.write_text(line1, encoding="utf-8")
    jobs.create_job(workspace, JOB_ID, "demo", "train", "echo ok", log_rel)

    first = run_tool(
        TOOL_JOB_LOGS,
        {"job_id": JOB_ID, "since_bytes": 0},
        executors={"root": workspace},
    )
    assert secret not in first["text"]
    assert str(workspace) not in first["text"]
    assert first["position"] == len(line1.encode("utf-8"))

    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(line2)
    second = run_tool(
        TOOL_JOB_LOGS,
        {"job_id": JOB_ID, "since_bytes": first["position"]},
        executors={"root": workspace},
    )
    assert second["text"] == line2
    assert second["position"] == len((line1 + line2).encode("utf-8"))


def test_target_list_strips_nested_hardware_key_in_mapping_and_list(workspace: Path) -> None:
    mapping_raw = {
        "gpu1": {
            "host": "10.0.0.1",
            "key": "/secret/top",
            "hardware": {"gpu": "L40", "key": "/secret/nested"},
        }
    }
    res_map = run_tool(
        TOOL_TARGET_LIST,
        {"include_local": True},
        executors={"root": workspace, EXEC_LIST_TARGETS: lambda _r: mapping_raw},
    )
    assert "key" not in res_map["targets"][1]
    assert "key" not in res_map["targets"][1]["hardware"]
    assert res_map["targets"][1]["hardware"]["gpu"] == "L40"

    list_raw = [
        {
            "alias": "gpu2",
            "host": "10.0.0.2",
            "key": "/secret/top2",
            "hardware": {"gpu": "A100", "key": "/secret/nested2"},
        }
    ]
    res_list = run_tool(
        TOOL_TARGET_LIST,
        {"include_local": True},
        executors={"root": workspace, EXEC_LIST_TARGETS: lambda _r: list_raw},
    )
    assert "key" not in res_list["targets"][1]
    assert "key" not in res_list["targets"][1]["hardware"]
    assert res_list["targets"][1]["hardware"]["gpu"] == "A100"


def test_eval_run_params_max_new_tokens_strict_int() -> None:
    with pytest.raises(ToolParamError):
        run_tool(
            TOOL_EVAL_RUN,
            {"project": "demo", "max_new_tokens": "256", "idempotency_key": "k-str"},
        )


def _write_rt_project(
    workspace: Path, name: str, runtime_cfg: dict[str, object] | None = None
) -> Path:
    proj_dir = workspace / "projects" / name
    proj_dir.mkdir(parents=True, exist_ok=True)
    spec_data = _mapping()
    spec_data["metadata"] = {"name": name}
    if runtime_cfg is not None:
        spec_data["runtime"] = runtime_cfg
    (proj_dir / "project.yaml").write_text(yaml.safe_dump(spec_data), encoding="utf-8")
    return proj_dir


def test_runtime_plan_registration_params_and_layering(workspace: Path) -> None:
    assert TOOL_REGISTRY[TOOL_RUNTIME_PLAN].tier == "L1"
    assert EXEC_RUNTIME_PLAN in EXECUTOR_KEYS
    assert EXEC_RUNTIME_PLAN not in planner.Executors(root=workspace).as_mapping()
    sentinel = lambda *_a: {"environment": {}, "plan": {}}  # noqa: E731
    assert (
        planner.Executors(root=workspace, runtime_plan=sentinel).as_mapping()[EXEC_RUNTIME_PLAN]
        is sentinel
    )

    with pytest.raises(ToolParamError):
        run_tool(TOOL_RUNTIME_PLAN, {"target": "local", "extra": 1})
    for bad_alias in ("_bad", "-bad", ".bad", "../x", "a..b", "a/b", "a" * 33, "bad\n"):
        with pytest.raises(ToolParamError):
            run_tool(TOOL_RUNTIME_PLAN, {"target": bad_alias})

    tools_src = (Path(__file__).resolve().parents[1] / "src/ftflow/agent/tools.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(tools_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(
                not a.name.startswith(("ftflow.deploy", "ftflow.supervisor")) for a in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("ftflow.deploy", "ftflow.supervisor"))


def test_runtime_plan_local_default_gpu_image_explicit_and_scrub(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_rt_project(workspace, "default-proj")
    _write_rt_project(workspace, "custom-proj", {"image": "custom/train:9.9"})
    env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="13.0",
        gpu_count=1,
        podman_available=True,
        podman_working=True,
        python_executable=f"{workspace}/bin/python",
        managed_venv_python=f"{workspace}/.ftflow/venv/bin/python",
        source="local",
    )
    monkeypatch.setattr(runtime_plan, "collect_local_environment", lambda: env)

    plain = run_tool(TOOL_RUNTIME_PLAN, {}, executors={"root": workspace})
    assert plain["target"] == "local"
    assert plain["plan"]["image"] == "ftflow-train-gpu:0.1"
    assert str(workspace) not in json.dumps(plain)

    default_res = run_tool(
        TOOL_RUNTIME_PLAN, {"project": "default-proj"}, executors={"root": workspace}
    )
    assert default_res["plan"]["image"] == "ftflow-train-gpu:0.1"

    custom_res = run_tool(
        TOOL_RUNTIME_PLAN, {"project": "custom-proj"}, executors={"root": workspace}
    )
    assert custom_res["plan"]["image"] == "custom/train:9.9"

    with pytest.raises(FtwError) as no_root:
        run_tool(TOOL_RUNTIME_PLAN, {"project": "default-proj"})
    assert no_root.value.code == EXIT_CONFIG

    with pytest.raises(FtwError) as missing_proj:
        run_tool(TOOL_RUNTIME_PLAN, {"project": "missing"}, executors={"root": workspace})
    assert missing_proj.value.code == EXIT_CONFIG


def test_runtime_plan_remote_executor_missing_and_recursive_scrub(
    workspace: Path, demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.deploy import dispatch as dispatch_mod
    from ftflow.deploy import remote as remote_mod

    with pytest.raises(FtwError) as missing_exec:
        run_tool(TOOL_RUNTIME_PLAN, {"target": "gpu1"}, executors={"root": workspace})
    assert missing_exec.value.code == EXIT_CONFIG

    calls: list[tuple[Path, str, str | None]] = []

    def fake_exec(ws_root: Path, target: str, project: str | None) -> dict[str, Any]:
        calls.append((ws_root, target, project))
        return {
            "environment": {"python_executable": f"{workspace}/opt/py"},
            "plan": {"mode": "container", "reasons": [f"hint={workspace}/cfg"]},
        }

    result = run_tool(
        TOOL_RUNTIME_PLAN,
        {"target": "gpu1", "project": "demo"},
        executors={"root": workspace, EXEC_RUNTIME_PLAN: fake_exec},
    )
    assert calls == [(workspace, "gpu1", "demo")]
    assert result["target"] == "gpu1"
    assert str(workspace) not in json.dumps(result)

    _write_rt_project(workspace, "cli-proj")
    order: list[str] = []
    monkeypatch.setattr(
        remote_mod,
        "ensure_host_key",
        lambda _r, _a, accept_new=False: order.append(f"ensure:{accept_new}") or "SHA256:x",
    )
    monkeypatch.setattr(
        remote_mod,
        "probe_environment",
        lambda _r, _a: order.append("probe")
        or runtime_plan.TargetEnvironment(
            os_name="Linux",
            accelerator="cuda",
            cuda_max_version="13.0",
            gpu_count=1,
            podman_working=True,
            source="remote",
        ),
    )
    plan_res = dispatch_mod.runtime_plan_for_target(workspace, "gpu1", "cli-proj")
    assert order == ["ensure:False", "probe"]
    assert plan_res["target"] == "gpu1"
    assert plan_res["plan"]["image"] == "ftflow-train-gpu:0.1"


def _setup_symlink_cases(workspace: Path, tmp_path: Path) -> Path:
    _write_rt_project(workspace, "real-proj")
    outside_yaml = tmp_path / "outside.yaml"
    outside_yaml.write_text(
        (workspace / "projects" / "real-proj" / "project.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    sym_yaml_dir = workspace / "projects" / "sym-yaml"
    sym_yaml_dir.mkdir(parents=True)
    (sym_yaml_dir / "project.yaml").symlink_to(outside_yaml)
    (workspace / "projects" / "sym-dir").symlink_to(workspace / "projects" / "real-proj")
    sym_ws = tmp_path / "sym-ws"
    ws_module.init_workspace(sym_ws, "sym-ws")
    outside_projects = tmp_path / "outside-projects"
    ext_proj = outside_projects / "ext-proj"
    ext_proj.mkdir(parents=True)
    (ext_proj / "project.yaml").write_text(
        outside_yaml.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (sym_ws / "projects").rmdir()
    (sym_ws / "projects").symlink_to(outside_projects)
    return sym_ws


def test_runtime_plan_rejects_symlink_chains_in_tool_and_dispatch(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.deploy import dispatch as dispatch_mod

    sym_ws = _setup_symlink_cases(workspace, tmp_path)
    local_env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        accelerator="cuda",
        cuda_max_version="13.0",
        gpu_count=1,
        podman_working=True,
        source="local",
    )
    monkeypatch.setattr(runtime_plan, "collect_local_environment", lambda: local_env)
    local_plan = dispatch_mod.runtime_plan_for_target(workspace, "local", "real-proj")
    assert local_plan["target"] == "local"
    assert local_plan["plan"]["image"] == "ftflow-train-gpu:0.1"

    for root_dir, bad_proj in (
        (workspace, "sym-yaml"),
        (workspace, "sym-dir"),
        (sym_ws, "ext-proj"),
    ):
        with pytest.raises(FtwError) as tool_err:
            run_tool(TOOL_RUNTIME_PLAN, {"project": bad_proj}, executors={"root": root_dir})
        assert tool_err.value.code == EXIT_CONFIG
        with pytest.raises(FtwError) as dispatch_err:
            dispatch_mod.runtime_plan_for_target(root_dir, "local", bad_proj)
        assert dispatch_err.value.code == EXIT_CONFIG


def test_runtime_plan_scrubs_nested_tuples_and_skips_options_with_exec_fn(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.agent import tools as tools_module

    scrubbed = tools_module._scrub_recursive(
        workspace, {"items": (f"{workspace}/a", [f"{workspace}/b", (f"{workspace}/c",)])}
    )
    assert isinstance(scrubbed["items"], tuple)
    assert isinstance(scrubbed["items"][1][1], tuple)
    assert str(workspace) not in repr(scrubbed)

    def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("_runtime_plan_options 不应在注入 exec_fn 时被调用")

    monkeypatch.setattr(tools_module, "_runtime_plan_options", fail_if_called)

    def fake_exec(ws_root: Path, target: str, project: str | None) -> dict[str, Any]:
        return {
            "environment": {"notes": (f"{ws_root}/note",)},
            "plan": {"mode": "container", "target": target, "project": project},
        }

    local_res = run_tool(
        TOOL_RUNTIME_PLAN,
        {"target": "local", "project": "missing"},
        executors={"root": workspace, EXEC_RUNTIME_PLAN: fake_exec},
    )
    assert local_res["plan"]["project"] == "missing"
    assert isinstance(local_res["environment"]["notes"], tuple)
    assert str(workspace) not in repr(local_res)

    remote_res = run_tool(
        TOOL_RUNTIME_PLAN,
        {"target": "gpu1", "project": "missing"},
        executors={"root": workspace, EXEC_RUNTIME_PLAN: fake_exec},
    )
    assert remote_res["target"] == "gpu1"
    assert str(workspace) not in repr(remote_res)


def test_wave1_approval_bindings_for_all_l3_and_collect_tools(
    workspace: Path, demo: Path
) -> None:
    from ftflow.agent.tools import TOOL_CODE_APPLY, TOOL_DATA_APPLY, TOOL_DATA_COLLECT

    # train.deploy：缺 key / None / 空串 / 不符均拒
    for bad_payload in (
        {},
        {"action": "train", "project": "demo"},
        {"action": "train", "target": "local"},
        {"action": "train", "project": None, "target": "local"},
        {"action": "train", "project": "", "target": "local"},
        {"action": "train", "project": "other", "target": "local"},
        {"action": "train", "project": "demo", "target": None},
        {"action": "train", "project": "demo", "target": ""},
        {"action": "train", "project": "demo", "target": "gpu198"},
    ):
        with pytest.raises(FtwError) as caught:
            run_tool(
                TOOL_TRAIN_DEPLOY,
                {"project": "demo", "target": "local", "idempotency_key": "td-bind"},
                approval={"status": "approved", "kind": "deploy", "payload": bad_payload},
            )
        assert caught.value.code == EXIT_APPROVAL

    # code.generate：带 project 时须匹配
    with pytest.raises(FtwError) as cg_err:
        run_tool(
            TOOL_CODE_GENERATE,
            {"project": "demo", "spec": _mapping(), "idempotency_key": "cg-bind"},
            approval={"status": "approved", "kind": "brief", "payload": {"project": "other"}},
        )
    assert cg_err.value.code == EXIT_APPROVAL

    # train.stop：job_id 与 project 均必填且匹配
    _fabricate_job(workspace, "demo", None, ["running"])
    for bad_stop in (
        {"action": "stop"},
        {"action": "stop", "job_id": JOB_ID},
        {"action": "stop", "job_id": "other-job", "project": "demo"},
        {"action": "stop", "job_id": None, "project": "demo"},
        {"action": "stop", "job_id": JOB_ID, "project": "other"},
        {"action": "stop", "job_id": JOB_ID, "project": ""},
    ):
        with pytest.raises(FtwError) as stop_err:
            run_tool(
                TOOL_TRAIN_STOP,
                {"job_id": JOB_ID, "idempotency_key": "ts-bind"},
                approval={"status": "approved", "kind": "deploy", "payload": bad_stop},
                executors={"root": workspace},
            )
        assert stop_err.value.code == EXIT_APPROVAL

    # code.apply 与 data.apply：project 与 proposal_id 均必填且匹配
    prop_id = "code-v1-" + "a" * 16
    for bad_code in (
        {},
        {"project": "demo"},
        {"proposal_id": prop_id},
        {"project": "other", "proposal_id": prop_id},
        {"project": "demo", "proposal_id": "code-v1-" + "b" * 16},
        {"project": None, "proposal_id": prop_id},
    ):
        with pytest.raises(FtwError) as code_err:
            run_tool(
                TOOL_CODE_APPLY,
                {
                    "project": "demo",
                    "proposal_id": prop_id,
                    "yes": True,
                    "idempotency_key": "ca-bind",
                },
                approval={"status": "approved", "kind": "code", "payload": bad_code},
            )
        assert code_err.value.code == EXIT_APPROVAL

    for bad_split in (
        {},
        {"project": "demo"},
        {"proposal_id": "split-v1.yaml"},
        {"project": "other", "proposal_id": "split-v1.yaml"},
        {"project": "demo", "proposal_id": "split-v2.yaml"},
        {"project": "demo", "proposal_id": ""},
    ):
        with pytest.raises(FtwError) as split_err:
            run_tool(
                TOOL_DATA_APPLY,
                {
                    "project": "demo",
                    "proposal_id": "split-v1.yaml",
                    "yes": True,
                    "idempotency_key": "da-bind",
                },
                approval={"status": "approved", "kind": "split", "payload": bad_split},
            )
        assert split_err.value.code == EXIT_APPROVAL

    # data.collect：带 project/manifest_ref 的审批卡不符时退 6
    manifest = demo / "datasets" / "source" / "collect.yaml"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    seed = demo / "datasets" / "seed" / "paid.jsonl"
    seed.parent.mkdir(parents=True, exist_ok=True)
    seed.write_text('{"a": 1}\n', encoding="utf-8")
    manifest.write_text(
        yaml.safe_dump(
            {
                "sources": [
                    {
                        "id": "paid",
                        "type": "local",
                        "path": "datasets/seed/paid.jsonl",
                        "paid": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    for bad_collect in (
        {},
        {"project": "demo"},
        {"manifest_ref": "datasets/source/collect.yaml"},
        {"project": "other", "manifest_ref": "datasets/source/collect.yaml"},
        {"project": "demo", "manifest_ref": "datasets/source/other.yaml"},
    ):
        with pytest.raises(FtwError) as col_err:
            run_tool(
                TOOL_DATA_COLLECT,
                {
                    "project": "demo",
                    "manifest_ref": "datasets/source/collect.yaml",
                    "idempotency_key": "dc-bind",
                },
                approval={"status": "approved", "kind": "collect", "payload": bad_collect},
                executors={"root": workspace},
            )
        assert col_err.value.code == EXIT_APPROVAL


def test_wave1_manifest_ref_and_job_logs_path_containment(
    workspace: Path, demo: Path, tmp_path: Path
) -> None:
    from ftflow.agent.tools import TOOL_DATA_COLLECT

    outside = tmp_path / "outside.yaml"
    outside.write_text("sources: []\n", encoding="utf-8")
    sym_manifest = demo / "datasets" / "source" / "sym.yaml"
    sym_manifest.parent.mkdir(parents=True, exist_ok=True)
    sym_manifest.symlink_to(outside)

    for bad_ref in ("/etc/passwd", str(outside), "../../ftflow.yaml", "datasets/source/sym.yaml"):
        with pytest.raises(FtwError) as col_err:
            run_tool(
                TOOL_DATA_COLLECT,
                {"project": "demo", "manifest_ref": bad_ref, "idempotency_key": "dc-path"},
                executors={"root": workspace},
            )
        assert col_err.value.code == EXIT_CONFIG

    # job.logs 拒绝越界/绝对/软链路径，保留 state/logs 与 runs 合法路径
    secret = tmp_path / "host-secret.log"
    secret.write_text("secret\n", encoding="utf-8")
    sym_log = workspace / "state" / "logs" / "sym.log"
    sym_log.parent.mkdir(parents=True, exist_ok=True)
    sym_log.symlink_to(secret)
    for idx, bad_log in enumerate(
        (str(secret), "../../etc/passwd", "state/logs/../../ftflow.yaml", "state/logs/sym.log")
    ):
        jid = f"job-20261113-100000-b{idx:02d}x"
        jobs.create_job(workspace, jid, "demo", "train", "echo", bad_log)
        with pytest.raises(FtwError) as log_err:
            run_tool(TOOL_JOB_LOGS, {"job_id": jid}, executors={"root": workspace})
        assert log_err.value.code == EXIT_CONFIG

    ok_log = workspace / "state" / "logs" / "ok.log"
    ok_log.write_text("all good\n", encoding="utf-8")
    ok_jid = "job-20261113-100000-ok01"
    jobs.create_job(workspace, ok_jid, "demo", "train", "echo", "state/logs/ok.log")
    res = run_tool(TOOL_JOB_LOGS, {"job_id": ok_jid}, executors={"root": workspace})
    assert res["text"] == "all good\n"


def test_wave1_idempotency_released_on_unexpected_exception(
    workspace: Path, demo: Path, fake_engine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.agent import apply as apply_module
    from ftflow.agent import code_proposals as cp_module
    from ftflow.agent.tools import (
        EXEC_STOP_JOB,
        TOOL_CODE_APPLY,
        TOOL_DATA_APPLY,
    )

    # train.deploy
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine))

    def _boom_start(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("boom-start")

    with pytest.raises(RuntimeError, match="boom-start"):
        run_tool(
            TOOL_TRAIN_DEPLOY,
            {"project": "demo", "target": "local", "idempotency_key": "rel-td"},
            approval={
                "status": "approved",
                "kind": "deploy",
                "payload": {"project": "demo", "target": "local"},
            },
            executors={"root": workspace, EXEC_START_DETACHED: _boom_start},
        )
    assert jobs.idempotency_lookup(workspace, "deploy:demo:local", "rel-td") == (False, None)

    # train.stop
    _fabricate_job(workspace, "demo", None, ["line"])

    def _boom_stop(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("boom-stop")

    with pytest.raises(RuntimeError, match="boom-stop"):
        run_tool(
            TOOL_TRAIN_STOP,
            {"job_id": JOB_ID, "idempotency_key": "rel-ts"},
            approval={
                "status": "approved",
                "kind": "deploy",
                "payload": {"action": "stop", "job_id": JOB_ID, "project": "demo"},
            },
            executors={"root": workspace, EXEC_STOP_JOB: _boom_stop},
        )
    assert jobs.idempotency_lookup(workspace, f"stop:{JOB_ID}", "rel-ts") == (False, None)

    # code.apply
    prop_id = "code-v1-" + "c" * 16

    def _boom_code(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("boom-code")

    monkeypatch.setattr(cp_module, "apply_proposal", _boom_code)
    with pytest.raises(RuntimeError, match="boom-code"):
        run_tool(
            TOOL_CODE_APPLY,
            {"project": "demo", "proposal_id": prop_id, "yes": True, "idempotency_key": "rel-ca"},
            approval={
                "status": "approved",
                "kind": "code",
                "payload": {"project": "demo", "proposal_id": prop_id},
            },
            executors={"root": workspace},
        )
    assert jobs.idempotency_lookup(workspace, f"apply_code:demo:{prop_id}", "rel-ca") == (
        False,
        None,
    )

    # data.apply
    def _boom_data(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("boom-data")

    monkeypatch.setattr(apply_module, "plan_apply", _boom_data)
    with pytest.raises(RuntimeError, match="boom-data"):
        run_tool(
            TOOL_DATA_APPLY,
            {
                "project": "demo",
                "proposal_id": "split-v1.yaml",
                "yes": True,
                "idempotency_key": "rel-da",
            },
            approval={
                "status": "approved",
                "kind": "split",
                "payload": {"project": "demo", "proposal_id": "split-v1.yaml"},
            },
            executors={"root": workspace},
        )
    assert jobs.idempotency_lookup(workspace, "apply:demo:split-v1.yaml", "rel-da") == (False, None)

