"""Safe-AutoResearch 有限预算过夜循环单元测试与 API 契约测试（Track W5-1）。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ftflow.api.app import create_app
from ftflow.core import autoresearch, jobs, workspace
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_BUDGET,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_INVALID_STATE,
    EXIT_LEAK,
    FtwError,
)


def _init_project(tmp_path: Path, name: str = "demo", *, with_splits: bool = True) -> Path:
    root = tmp_path / "ws"
    workspace.init_workspace(root, "ws")
    proj_dir = workspace.new_project(root, name, "客服问答微调", None)
    if with_splits:
        _write_clean_splits(proj_dir)
    return root


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def _write_clean_splits(proj_dir: Path) -> None:
    validated = proj_dir / "datasets" / "validated"
    _write_jsonl(
        validated / "train.jsonl",
        [
            {
                "prompt": "如何办理电子发票申请流程",
                "response": "请在订单详情页点击申请电子发票并填写抬头信息。",
            }
        ],
    )
    _write_jsonl(
        validated / "valid.jsonl",
        [
            {
                "prompt": "会员积分过期后能否补发",
                "response": "年度积分逾期清零，暂不支持人工补发或延期。",
            }
        ],
    )
    _write_jsonl(
        validated / "test.jsonl",
        [
            {
                "prompt": "海外包裹清关需要多久时间",
                "response": "一般清关周期为三至七个工作日，以海关放行为准。",
            }
        ],
    )


def _write_leaking_splits(proj_dir: Path) -> None:
    validated = proj_dir / "datasets" / "validated"
    shared = "如何办理电子发票申请流程和开票抬头修改"
    _write_jsonl(validated / "train.jsonl", [{"prompt": shared, "response": "训练回答内容A。"}])
    _write_jsonl(
        validated / "valid.jsonl",
        [{"prompt": "完全独立的验证问题说明", "response": "验证回答。"}],
    )
    _write_jsonl(validated / "test.jsonl", [{"prompt": shared, "response": "测试回答内容B。"}])


def _plan_payload(
    *,
    metric: str = "eval_loss",
    target_value: float = 0.8,
    min_delta: float = 0.05,
    max_budget: float = 0.3,
    currency: str = "CNY",
    max_rounds: int = 5,
    cost_per_round: float = 0.1,
    max_no_improve: int = 2,
    confirm: bool = False,
) -> dict[str, Any]:
    return {
        "goal": {"metric": metric, "target_value": target_value, "min_delta": min_delta},
        "budget": {
            "max_budget": max_budget,
            "currency": currency,
            "max_rounds": max_rounds,
            "cost_per_round_estimate": cost_per_round,
            "max_consecutive_no_improve": max_no_improve,
        },
        "allow_failure_driven_synth": True,
        "confirm": confirm,
        "note": "overnight run",
    }


def _make_client(root: Path) -> TestClient:
    app = create_app(root)
    app.state.pipeline_worker_enabled = False
    return TestClient(app)


def test_plan_is_dry_run_and_uses_exact_decimal_floor(tmp_path: Path) -> None:
    root = _init_project(tmp_path, with_splits=False)
    req = autoresearch.AutoResearchPlanRequest.model_validate(
        _plan_payload(max_budget=0.3, cost_per_round=0.1, max_rounds=5)
    )
    plan = autoresearch.plan_autoresearch(root, "demo", req)

    # 浮点 0.3 // 0.1 == 2.0，Decimal 必须精确算出 3 轮。
    assert plan["effective_max_rounds"] == 3
    assert plan["worst_case_cost"] == 0.3
    assert plan["worst_case_cost_decimal"] == "0.3"
    assert len(plan["round_schedule"]) == 3
    assert plan["requires_approval"] is True
    assert plan["dry_run"] is True
    assert plan["leak_audit"]["missing_splits"] == ["train", "valid", "test"]
    assert any("缺少分片" in msg for msg in plan["warnings"])
    assert not (root / "projects" / "demo" / "experiments" / "autoresearch").exists()
    assert not jobs.store_path(root).exists()

    # 预算不足 1 轮时给出 0 轮告警而不抛错。
    tiny_req = autoresearch.AutoResearchPlanRequest.model_validate(
        _plan_payload(max_budget=0.05, cost_per_round=0.1)
    )
    tiny_plan = autoresearch.plan_autoresearch(root, "demo", tiny_req)
    assert tiny_plan["effective_max_rounds"] == 0
    assert tiny_plan["worst_case_cost"] == 0.0
    assert any("无法执行" in msg for msg in tiny_plan["warnings"])


def test_plan_warns_on_active_job_and_create_rejects_concurrent(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    jobs.create_job(root, "job-active-1", "demo", "train.host", "echo hi", "state/logs/a.log")
    req = autoresearch.AutoResearchPlanRequest.model_validate(_plan_payload(confirm=True))

    plan = autoresearch.plan_autoresearch(root, "demo", req)
    assert plan["active_job_ids"] == ["job-active-1"]
    assert any("job-active-1" in msg for msg in plan["warnings"])

    with pytest.raises(FtwError) as caught:
        autoresearch.create_autoresearch_session(root, "demo", req)
    assert caught.value.code == EXIT_CONCURRENT


def test_create_enforces_r4_budget_and_r2(tmp_path: Path) -> None:
    root = _init_project(tmp_path, with_splits=False)
    proj_dir = root / "projects" / "demo"

    # R4 未确认 -> EXIT_APPROVAL
    unconfirmed = autoresearch.AutoResearchPlanRequest.model_validate(_plan_payload(confirm=False))
    with pytest.raises(FtwError) as err_r4:
        autoresearch.create_autoresearch_session(root, "demo", unconfirmed)
    assert err_r4.value.code == EXIT_APPROVAL

    # 预算不足 1 轮 -> EXIT_BUDGET
    tiny = autoresearch.AutoResearchPlanRequest.model_validate(
        _plan_payload(max_budget=0.05, cost_per_round=0.1, confirm=True)
    )
    with pytest.raises(FtwError) as err_budget:
        autoresearch.create_autoresearch_session(root, "demo", tiny)
    assert err_budget.value.code == EXIT_BUDGET

    # R2 缺失分片 -> EXIT_LEAK
    valid_req = autoresearch.AutoResearchPlanRequest.model_validate(_plan_payload(confirm=True))
    with pytest.raises(FtwError) as err_missing:
        autoresearch.create_autoresearch_session(root, "demo", valid_req)
    assert err_missing.value.code == EXIT_LEAK

    # R2 训练/测试重叠 -> EXIT_LEAK
    _write_leaking_splits(proj_dir)
    with pytest.raises(FtwError) as err_leak:
        autoresearch.create_autoresearch_session(root, "demo", valid_req)
    assert err_leak.value.code == EXIT_LEAK


def test_budget_decimal_cap_overshoot_and_currency_mismatch(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    req = autoresearch.AutoResearchPlanRequest.model_validate(
        _plan_payload(
            max_budget=0.3,
            cost_per_round=0.1,
            max_rounds=5,
            target_value=0.1,
            confirm=True,
        )
    )
    session = autoresearch.create_autoresearch_session(root, "demo", req)

    # 币种不匹配 -> EXIT_CONFIG
    bad_cur = autoresearch.RoundOutcomeInput(
        round_index=1, status="succeeded", metric_value=1.5, cost_spent=0.1, currency="USD"
    )
    with pytest.raises(FtwError) as err_cur:
        autoresearch.record_round_outcome(root, "demo", session.run_id, bad_cur)
    assert err_cur.value.code == EXIT_CONFIG

    # 0.1 + 0.2 == 0.3 精确触及上限 -> stopped_budget
    s1 = autoresearch.record_round_outcome(
        root,
        "demo",
        session.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=1, status="succeeded", metric_value=1.5, cost_spent=0.1
        ),
    )
    assert s1.status == "active"
    assert s1.total_cost == 0.1

    s2 = autoresearch.record_round_outcome(
        root,
        "demo",
        session.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=2, status="succeeded", metric_value=1.2, cost_spent=0.2
        ),
    )
    assert s2.status == "stopped_budget"
    assert s2.total_cost == 0.3
    assert s2.next_mutation == {}

    # 终态拒收新轮次 -> EXIT_INVALID_STATE
    with pytest.raises(FtwError) as err_term:
        autoresearch.record_round_outcome(
            root,
            "demo",
            session.run_id,
            autoresearch.RoundOutcomeInput(
                round_index=3, status="succeeded", metric_value=1.0, cost_spent=0.05
            ),
        )
    assert err_term.value.code == EXIT_INVALID_STATE


def test_budget_overshoot_and_round_limit_stop(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    req_over = autoresearch.AutoResearchPlanRequest.model_validate(
        _plan_payload(
            max_budget=0.3,
            cost_per_round=0.1,
            max_rounds=5,
            target_value=0.1,
            confirm=True,
        )
    )
    s_over = autoresearch.create_autoresearch_session(root, "demo", req_over)
    s_over = autoresearch.record_round_outcome(
        root,
        "demo",
        s_over.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=1, status="succeeded", metric_value=0.05, cost_spent=0.35
        ),
    )
    # 即使指标达标，超支也必须优先判定 stopped_budget。
    assert s_over.status == "stopped_budget"
    assert "超预算" in s_over.stop_reason

    req_rounds = autoresearch.AutoResearchPlanRequest.model_validate(
        _plan_payload(
            max_budget=100.0,
            cost_per_round=1.0,
            max_rounds=2,
            target_value=0.1,
            confirm=True,
        )
    )
    s_rnd = autoresearch.create_autoresearch_session(root, "demo", req_rounds)
    s_rnd = autoresearch.record_round_outcome(
        root,
        "demo",
        s_rnd.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=1, status="succeeded", metric_value=1.0, cost_spent=1.0
        ),
    )
    assert s_rnd.status == "active"
    s_rnd = autoresearch.record_round_outcome(
        root,
        "demo",
        s_rnd.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=2, status="succeeded", metric_value=0.8, cost_spent=1.0
        ),
    )
    assert s_rnd.status == "stopped_budget"
    assert "最大轮次" in s_rnd.stop_reason


def test_convergence_target_and_stagnation_for_lower_and_higher_metrics(tmp_path: Path) -> None:
    root = _init_project(tmp_path)

    # eval_loss（越低越好）：达到目标值且刚好用完预算 -> stopped_converged。
    loss_req = autoresearch.AutoResearchPlanRequest.model_validate(
        _plan_payload(
            metric="eval_loss",
            target_value=0.8,
            min_delta=0.05,
            max_budget=2.0,
            cost_per_round=1.0,
            max_rounds=2,
            max_no_improve=3,
            confirm=True,
        )
    )
    s_loss = autoresearch.create_autoresearch_session(root, "demo", loss_req)
    s_loss = autoresearch.record_round_outcome(
        root,
        "demo",
        s_loss.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=1, status="succeeded", metric_value=1.0, cost_spent=1.0
        ),
    )
    s_loss = autoresearch.record_round_outcome(
        root,
        "demo",
        s_loss.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=2, status="succeeded", metric_value=0.79, cost_spent=1.0
        ),
    )
    assert s_loss.status == "stopped_converged"
    assert s_loss.best_round == 2
    assert s_loss.best_metric_value == 0.79

    # char_f1（越高越好）：提升不足 min_delta 与失败轮累计触发提前收敛。
    f1_req = autoresearch.AutoResearchPlanRequest.model_validate(
        _plan_payload(
            metric="char_f1",
            target_value=0.95,
            min_delta=0.05,
            max_budget=10.0,
            cost_per_round=1.0,
            max_rounds=10,
            max_no_improve=2,
            confirm=True,
        )
    )
    s_f1 = autoresearch.create_autoresearch_session(root, "demo", f1_req)
    s_f1 = autoresearch.record_round_outcome(
        root,
        "demo",
        s_f1.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=1, status="succeeded", metric_value=0.60, cost_spent=1.0
        ),
    )
    assert s_f1.best_round == 1
    s_f1 = autoresearch.record_round_outcome(
        root,
        "demo",
        s_f1.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=2, status="succeeded", metric_value=0.63, cost_spent=1.0
        ),
    )
    assert s_f1.best_round == 1
    assert s_f1.consecutive_no_improve == 1
    s_f1 = autoresearch.record_round_outcome(
        root,
        "demo",
        s_f1.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=3, status="failed", metric_value=None, cost_spent=1.0, reason="OOM"
        ),
    )
    assert s_f1.status == "stopped_converged"
    assert s_f1.best_round == 1
    assert s_f1.best_metric_value == 0.60
    assert s_f1.consecutive_no_improve == 2


def test_failure_clusters_normal_malformed_oversized_and_symlink(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    proj_dir = root / "projects" / "demo"
    assert autoresearch.extract_failure_clusters(proj_dir) == []

    eval_path = proj_dir / "reports" / "evaluation.json"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    long_prompt = "JSON格式输出：" + "详情" * 100
    eval_data = {
        "base": {
            "samples": [
                {"prompt": long_prompt, "f1": 0.8},
                {"prompt": "请输出合法 JSON 订单对象 A", "f1": 0.9},
                {"prompt": "请输出合法 JSON 订单对象 B", "f1": 0.85},
                {"prompt": "正常高分样本", "f1": 0.9},
            ]
        },
        "finetuned": {
            "samples": [
                {"prompt": long_prompt, "f1": 0.4},
                {"prompt": "请输出合法 JSON 订单对象 A", "f1": 0.75},
                {"prompt": "请输出合法 JSON 订单对象 B", "f1": 0.3},
                {"prompt": "正常高分样本", "f1": 0.92},
                {"prompt": "请输出合法 JSON 订单对象 C", "f1": 0.2},
            ]
        },
    }
    eval_path.write_text(json.dumps(eval_data, ensure_ascii=False), encoding="utf-8")
    clusters = autoresearch.extract_failure_clusters(proj_dir)
    assert len(clusters) == 1
    top = clusters[0]
    assert top["cluster_id"] == "format_json"
    assert top["count"] == 4
    assert len(top["sample_prompts"]) == 3
    assert all(len(p) <= 160 for p in top["sample_prompts"])
    assert top["suggested_synth_count"] == 20

    # 损坏 JSON 与超大文件降级返回 []。
    eval_path.write_text("{not-json", encoding="utf-8")
    assert autoresearch.extract_failure_clusters(proj_dir) == []
    eval_path.write_bytes(b" " * (autoresearch.MAX_EVAL_REPORT_BYTES + 1))
    assert autoresearch.extract_failure_clusters(proj_dir) == []

    # 软链必须 fail-closed 抛 FtwError。
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    eval_path.unlink()
    eval_path.symlink_to(outside)
    with pytest.raises(FtwError) as err_link:
        autoresearch.extract_failure_clusters(proj_dir)
    assert err_link.value.code == EXIT_CONFIG


def test_mutations_whitelist_and_lora_rank_requires_fresh_exp(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    req = autoresearch.AutoResearchPlanRequest.model_validate(_plan_payload(confirm=True))
    session = autoresearch.create_autoresearch_session(root, "demo", req)

    mut1 = autoresearch.propose_next_mutation(
        session, baseline_hyper={"lr": 1e-4, "lora_rank": 16, "test.jsonl": "bad"}
    )
    assert set(mut1["changes"]).issubset(autoresearch.MUTATION_WHITELIST)
    assert "test.jsonl" not in mut1["changes"]
    assert mut1["touches_test_set"] is False
    assert mut1["requires_fresh_exp"] is False

    # 第 2 轮触发 lora_rank 变更 -> 必须标记 requires_fresh_exp=True（R9）。
    s1 = autoresearch.record_round_outcome(
        root,
        "demo",
        session.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=1, status="succeeded", metric_value=1.2, cost_spent=0.05
        ),
    )
    mut2 = autoresearch.propose_next_mutation(s1, baseline_hyper={"lora_rank": 16})
    assert "lora_rank" in mut2["changes"]
    assert mut2["changes"]["lora_rank"] == 32
    assert mut2["requires_fresh_exp"] is True
    assert set(mut2["changes"]).issubset(autoresearch.MUTATION_WHITELIST)


def test_rollback_is_non_destructive_and_writes_audit(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    proj_dir = root / "projects" / "demo"
    exp_marker = proj_dir / "experiments" / "exp-001" / "summary.json"
    exp_marker.parent.mkdir(parents=True, exist_ok=True)
    exp_marker.write_text('{"ok": true}\n', encoding="utf-8")

    req = autoresearch.AutoResearchPlanRequest.model_validate(_plan_payload(confirm=True))
    session = autoresearch.create_autoresearch_session(root, "demo", req)
    assert session.baseline_exp_id == "exp-001"

    s1 = autoresearch.record_round_outcome(
        root,
        "demo",
        session.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=1,
            status="succeeded",
            exp_id="exp-002",
            dataset_version="v001",
            metric_value=1.1,
            cost_spent=0.05,
        ),
    )

    with pytest.raises(FtwError) as err_r4:
        autoresearch.rollback_autoresearch(
            root,
            "demo",
            s1.run_id,
            autoresearch.AutoResearchRollbackRequest(target_round=1, confirm=False),
        )
    assert err_r4.value.code == EXIT_APPROVAL

    with pytest.raises(FtwError) as err_bad_round:
        autoresearch.rollback_autoresearch(
            root,
            "demo",
            s1.run_id,
            autoresearch.AutoResearchRollbackRequest(target_round=9, confirm=True),
        )
    assert err_bad_round.value.code == EXIT_CONFIG

    rolled = autoresearch.rollback_autoresearch(
        root,
        "demo",
        s1.run_id,
        autoresearch.AutoResearchRollbackRequest(target_round=1, confirm=True, note="revert"),
        actor="human",
    )
    assert rolled.status == "rolled_back"
    assert rolled.rolled_back_to_round == 1
    assert rolled.rolled_back_at is not None
    assert exp_marker.is_file()
    assert (proj_dir / "datasets" / "validated" / "train.jsonl").is_file()

    audit_log = (root / "agent" / "audit" / "demo.jsonl").read_text(encoding="utf-8")
    assert "autoresearch.create" in audit_log
    assert "autoresearch.round" in audit_log
    assert "autoresearch.rollback" in audit_log

    with pytest.raises(FtwError) as err_dup:
        autoresearch.rollback_autoresearch(
            root,
            "demo",
            s1.run_id,
            autoresearch.AutoResearchRollbackRequest(confirm=True),
        )
    assert err_dup.value.code == EXIT_INVALID_STATE


def test_validation_rejects_bool_nan_inf_extra_and_bad_paths(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        autoresearch.AutoResearchBudget.model_validate(
            {
                "max_budget": True,
                "max_rounds": 2,
                "cost_per_round_estimate": 0.1,
                "max_consecutive_no_improve": 2,
            }
        )
    with pytest.raises(ValidationError):
        autoresearch.AutoResearchBudget.model_validate(
            {
                "max_budget": 10.0,
                "max_rounds": False,
                "cost_per_round_estimate": 0.1,
                "max_consecutive_no_improve": 2,
            }
        )
    with pytest.raises(ValidationError):
        autoresearch.AutoResearchGoal.model_validate(
            {"metric": "eval_loss", "target_value": math.nan, "min_delta": 0.0}
        )
    with pytest.raises(ValidationError):
        autoresearch.AutoResearchGoal.model_validate(
            {"metric": "eval_loss", "target_value": math.inf, "min_delta": 0.0}
        )
    with pytest.raises(ValidationError):
        autoresearch.RoundOutcomeInput.model_validate(
            {"round_index": 1, "status": "succeeded", "mutation": {"test.jsonl": 1}}
        )
    with pytest.raises(ValidationError):
        autoresearch.RoundOutcomeInput.model_validate(
            {"round_index": 1, "status": "succeeded", "mutation": {"lora_rank": True}}
        )
    with pytest.raises(ValidationError):
        autoresearch.RoundOutcomeInput.model_validate(
            {"round_index": 1, "status": "succeeded", "extra_field": 1}
        )

    root = _init_project(tmp_path)
    with pytest.raises(FtwError) as err_id:
        autoresearch.get_autoresearch_session(root, "demo", "../escape")
    assert err_id.value.code == EXIT_CONFIG

    # 软链 session.json 必须被拦截。
    fake_id = "ar-0123456789ab"
    fake_dir = root / "projects" / "demo" / "experiments" / "autoresearch" / fake_id
    fake_dir.mkdir(parents=True)
    outside = tmp_path / "ext_session.json"
    outside.write_text("{}", encoding="utf-8")
    (fake_dir / "session.json").symlink_to(outside)
    with pytest.raises(FtwError) as err_sym:
        autoresearch.get_autoresearch_session(root, "demo", fake_id)
    assert err_sym.value.code == EXIT_CONFIG

    # evidence_path 越界与重复轮次。
    req = autoresearch.AutoResearchPlanRequest.model_validate(_plan_payload(confirm=True))
    session = autoresearch.create_autoresearch_session(root, "demo", req)
    with pytest.raises(FtwError) as err_ev:
        autoresearch.record_round_outcome(
            root,
            "demo",
            session.run_id,
            autoresearch.RoundOutcomeInput(
                round_index=1, status="succeeded", evidence_path="../etc/passwd"
            ),
        )
    assert err_ev.value.code == EXIT_CONFIG

    autoresearch.record_round_outcome(
        root,
        "demo",
        session.run_id,
        autoresearch.RoundOutcomeInput(round_index=1, status="succeeded", metric_value=1.0),
    )
    with pytest.raises(FtwError) as err_dup_rnd:
        autoresearch.record_round_outcome(
            root,
            "demo",
            session.run_id,
            autoresearch.RoundOutcomeInput(round_index=1, status="succeeded", metric_value=0.9),
        )
    assert err_dup_rnd.value.code == EXIT_CONFIG


def test_autoresearch_api_lifecycle_idempotency_and_guards(tmp_path: Path) -> None:
    root = _init_project(tmp_path, with_splits=False)
    proj_dir = root / "projects" / "demo"

    with _make_client(root) as client:
        # 路径穿越 -> 404
        assert client.get("/api/projects/..%2Fetc/autoresearch").status_code == 404

        # dry-run plan -> 200
        plan_resp = client.post("/api/projects/demo/autoresearch/plan", json=_plan_payload())
        assert plan_resp.status_code == 200
        assert plan_resp.json()["requires_approval"] is True
        assert str(root) not in plan_resp.text

        # 缺 Idempotency-Key -> 400
        no_key = client.post("/api/projects/demo/autoresearch", json=_plan_payload(confirm=True))
        assert no_key.status_code == 400

        # R4 未确认 -> 409 (EXIT_APPROVAL)
        r4_resp = client.post(
            "/api/projects/demo/autoresearch",
            json=_plan_payload(confirm=False),
            headers={"Idempotency-Key": "ar-c-1"},
        )
        assert r4_resp.status_code == 409
        assert r4_resp.json()["code"] == EXIT_APPROVAL

        # R2 缺分片 -> 409 (EXIT_LEAK) 并释放幂等键，允许修复后复用同一键
        r2_resp = client.post(
            "/api/projects/demo/autoresearch",
            json=_plan_payload(confirm=True),
            headers={"Idempotency-Key": "ar-c-1"},
        )
        assert r2_resp.status_code == 409
        assert r2_resp.json()["code"] == EXIT_LEAK

        _write_clean_splits(proj_dir)

        # 创建 -> 201
        created = client.post(
            "/api/projects/demo/autoresearch",
            json=_plan_payload(confirm=True),
            headers={"Idempotency-Key": "ar-c-1"},
        )
        assert created.status_code == 201
        assert created.json()["replayed"] is False
        run_id = created.json()["session"]["run_id"]
        assert autoresearch.RUN_ID_RE.fullmatch(run_id)
        assert str(root) not in created.text

        # 同键同体回放 -> 200 replayed=True
        replayed = client.post(
            "/api/projects/demo/autoresearch",
            json=_plan_payload(confirm=True),
            headers={"Idempotency-Key": "ar-c-1"},
        )
        assert replayed.status_code == 200
        assert replayed.json()["replayed"] is True
        assert replayed.json()["session"]["run_id"] == run_id

        # 同键异体 -> 409
        conflict = client.post(
            "/api/projects/demo/autoresearch",
            json=_plan_payload(confirm=True, max_budget=1.0),
            headers={"Idempotency-Key": "ar-c-1"},
        )
        assert conflict.status_code == 409

        # 列表 / 详情 / 404 / 非法 run_id -> 422
        listed = client.get("/api/projects/demo/autoresearch?limit=10")
        assert listed.status_code == 200
        assert listed.json()["count"] == 1
        assert client.get(f"/api/projects/demo/autoresearch/{run_id}").status_code == 200
        assert client.get("/api/projects/demo/autoresearch/ar-000000000000").status_code == 404
        assert client.get("/api/projects/demo/autoresearch/bad-id").status_code == 422

        # bool / extra / raw JSON NaN / Infinity -> 422
        bad_bool = client.post(
            "/api/projects/demo/autoresearch/plan",
            json=_plan_payload(max_budget=True),  # type: ignore[arg-type]
        )
        assert bad_bool.status_code == 422

        bad_extra = client.post(
            "/api/projects/demo/autoresearch/plan",
            json={**_plan_payload(), "unexpected": 1},
        )
        assert bad_extra.status_code == 422

        raw_nan = json.dumps(_plan_payload()).replace("0.8", "NaN", 1)
        bad_nan = client.post(
            "/api/projects/demo/autoresearch/plan",
            content=raw_nan,
            headers={"Content-Type": "application/json"},
        )
        assert bad_nan.status_code == 422

        raw_inf = json.dumps(_plan_payload()).replace("0.8", "Infinity", 1)
        bad_inf = client.post(
            "/api/projects/demo/autoresearch/plan",
            content=raw_inf,
            headers={"Content-Type": "application/json"},
        )
        assert bad_inf.status_code == 422

        # 极端小单价 1e-29 不触发 Decimal.DivisionImpossible / 500
        tiny_est = client.post(
            "/api/projects/demo/autoresearch/plan",
            json=_plan_payload(max_budget=10000.0, cost_per_round=1e-29, max_rounds=5),
        )
        assert tiny_est.status_code == 200
        tiny_body = tiny_est.json()
        assert tiny_body["effective_max_rounds"] == 5
        assert math.isfinite(tiny_body["worst_case_cost"])
        assert tiny_body["worst_case_cost"] == pytest.approx(5e-29)

        # 上报轮次 -> 200 & 回放 -> 200
        round_body = {
            "round_index": 1,
            "status": "succeeded",
            "metric_value": 1.1,
            "cost_spent": 0.1,
            "currency": "CNY",
        }
        r_resp = client.post(
            f"/api/projects/demo/autoresearch/{run_id}/rounds",
            json=round_body,
            headers={"Idempotency-Key": "ar-r-1"},
        )
        assert r_resp.status_code == 200
        assert r_resp.json()["session"]["total_cost"] == 0.1
        r_replay = client.post(
            f"/api/projects/demo/autoresearch/{run_id}/rounds",
            json=round_body,
            headers={"Idempotency-Key": "ar-r-1"},
        )
        assert r_replay.status_code == 200
        assert r_replay.json()["replayed"] is True

        # 币种不匹配 -> 422
        bad_cur = client.post(
            f"/api/projects/demo/autoresearch/{run_id}/rounds",
            json={**round_body, "round_index": 2, "currency": "USD"},
            headers={"Idempotency-Key": "ar-r-badcur"},
        )
        assert bad_cur.status_code == 422

        # 回滚未确认 -> 409；确认 -> 200；重放 -> 200
        rb_no = client.post(
            f"/api/projects/demo/autoresearch/{run_id}/rollback",
            json={"target_round": 1, "confirm": False},
            headers={"Idempotency-Key": "ar-rb-1"},
        )
        assert rb_no.status_code == 409
        assert rb_no.json()["code"] == EXIT_APPROVAL

        rb_ok = client.post(
            f"/api/projects/demo/autoresearch/{run_id}/rollback",
            json={"target_round": 1, "confirm": True, "note": "api revert"},
            headers={"Idempotency-Key": "ar-rb-1"},
        )
        assert rb_ok.status_code == 200
        assert rb_ok.json()["session"]["status"] == "rolled_back"
        rb_replay = client.post(
            f"/api/projects/demo/autoresearch/{run_id}/rollback",
            json={"target_round": 1, "confirm": True, "note": "api revert"},
            headers={"Idempotency-Key": "ar-rb-1"},
        )
        assert rb_replay.status_code == 200
        assert rb_replay.json()["replayed"] is True


def test_total_cost_recomputed_from_rounds_and_evidence_path_hardened(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    req = autoresearch.AutoResearchPlanRequest.model_validate(
        _plan_payload(
            max_budget=0.3,
            cost_per_round=0.1,
            max_rounds=5,
            target_value=0.1,
            max_no_improve=5,
            confirm=True,
        )
    )
    session = autoresearch.create_autoresearch_session(root, "demo", req)

    # 非法控制字符与 Windows 盘符路径必须被拒绝。
    for bad_path in (
        "reports/a\x07.json",
        "reports/a\n.json",
        "reports/a\x7f.json",
        "C:\\foo.json",
        "D:rel.json",
    ):
        with pytest.raises(FtwError) as err_ev:
            autoresearch.record_round_outcome(
                root,
                "demo",
                session.run_id,
                autoresearch.RoundOutcomeInput(
                    round_index=1, status="succeeded", evidence_path=bad_path
                ),
            )
        assert err_ev.value.code == EXIT_CONFIG

    s1 = autoresearch.record_round_outcome(
        root,
        "demo",
        session.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=1, status="succeeded", metric_value=1.5, cost_spent=0.1
        ),
    )
    # 即使落盘文件里的 total_cost 曾被旧版本漂移，下次上报也会从 rounds 精确重算。
    session_file = (
        root / "projects" / "demo" / "experiments" / "autoresearch" / s1.run_id / "session.json"
    )
    raw = json.loads(session_file.read_text(encoding="utf-8"))
    raw["total_cost"] = 0.10000000000000002
    session_file.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    s2 = autoresearch.record_round_outcome(
        root,
        "demo",
        session.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=2, status="succeeded", metric_value=1.4, cost_spent=0.1
        ),
    )
    assert s2.total_cost == 0.2
    s3 = autoresearch.record_round_outcome(
        root,
        "demo",
        session.run_id,
        autoresearch.RoundOutcomeInput(
            round_index=3, status="succeeded", metric_value=1.3, cost_spent=0.1
        ),
    )
    assert s3.total_cost == 0.3
    assert s3.status == "stopped_budget"

    # 持久化模型拒绝 bool / NaN / 非白名单 mutation。
    bad_raw = json.loads(session_file.read_text(encoding="utf-8"))
    bad_raw["total_cost"] = True
    session_file.write_text(json.dumps(bad_raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(FtwError) as err_bool:
        autoresearch.get_autoresearch_session(root, "demo", session.run_id)
    assert err_bool.value.code == EXIT_CONFIG

    bad_raw["total_cost"] = 0.3
    bad_raw["rounds"][0]["mutation"] = {"test.jsonl": 1}
    session_file.write_text(json.dumps(bad_raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(FtwError) as err_mut:
        autoresearch.get_autoresearch_session(root, "demo", session.run_id)
    assert err_mut.value.code == EXIT_CONFIG
    assert autoresearch.list_autoresearch_sessions(root, "demo") == []

    bad_raw["rounds"][0]["mutation"] = {}
    bad_raw["rounds"][0]["cost_spent"] = float("inf")
    with pytest.raises(ValidationError):
        autoresearch.AutoResearchSession.model_validate(bad_raw)

