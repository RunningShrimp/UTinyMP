"""agent/tools.py：注册表、档位门禁与 L1 只读子集（REQ-M1-005，T-M1-10）。

对照基准：docs/design/agent-workflow/09-contracts.md §4（签名表）/§7（错误码）
与 docs/design/agent-workflow/00-overview.md §4.2/§4.6（档位与权限矩阵）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.agent.tools import (
    TOOL_CODE_GENERATE,
    TOOL_JOB_LOGS,
    TOOL_JOB_STATUS,
    TOOL_SPEC_VALIDATE,
    TOOL_TASK_ANALYZE,
    TOOL_TRAIN_DEPLOY,
    TOOL_TRAIN_DIAGNOSE,
    TOOL_TRAIN_STOP,
    ToolParamError,
    run_tool,
)
from ftflow.core import jobs
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_PARSE, FtwError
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
    ):
        with pytest.raises(FtwError) as caught:
            run_tool(TOOL_TRAIN_STOP, dict(stop_params), approval=bad_card)
        assert caught.value.code == EXIT_APPROVAL
    # 合法停止卡通过审批门到达 handler（缺 root 时按配置错返回而非码 6）
    valid_stop_card = {"status": "approved", "kind": "deploy", "payload": {"action": "stop"}}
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
    approved_deploy = {"status": "approved", "kind": "deploy"}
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
