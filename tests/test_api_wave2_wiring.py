"""Wave 2 接线测试：eval/judge dual_order、POST /api/roi/estimate 与 TEMPLATE_PREFLIGHT。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import chat, eval_report, runner, settings
from ftflow.core.workspace import init_workspace, new_project

SECRET_KEY = "sk-wave2-judge-secret-123456"


def _make_workspace(tmp_path: Path) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    proj_dir = new_project(tmp_path, "demo", "Wave2 接线测试", None)
    return tmp_path, proj_dir


def _write_evaluation(proj_dir: Path, count: int = 3) -> None:
    base_samples = [
        {
            "prompt": f"问题_{i}",
            "gold": f"答案_{i}",
            "answer": f"基座回答_{i}",
            "f1": 0.4,
            "turns": 1,
        }
        for i in range(count)
    ]
    ft_samples = [
        {
            "prompt": f"问题_{i}",
            "gold": f"答案_{i}",
            "answer": f"微调回答_{i}",
            "f1": 0.7,
            "turns": 1,
        }
        for i in range(count)
    ]
    payload = {
        "rows": count,
        "base": {"rows": count, "loss": 2.1, "ppl": 8.17, "char_f1": 0.4, "samples": base_samples},
        "finetuned": {
            "rows": count,
            "loss": 1.2,
            "ppl": 3.32,
            "char_f1": 0.7,
            "samples": ft_samples,
        },
        "delta": {"loss": -0.9, "char_f1": 0.3},
    }
    path = proj_dir / "reports" / "evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _configure_judge(root: Path) -> None:
    settings.update_settings(
        root,
        settings.SettingsPatch(
            eval_judge=settings.LlmSlotPatch(
                provider="openai",
                base_url="https://judge.example.com/v1",
                model="gpt-4o-mini",
                api_key=SECRET_KEY,
                clear_api_key=False,
            )
        ),
    )


def _stub_dual_order_report() -> dict[str, Any]:
    return {
        "version": 1,
        "status": "succeeded",
        "provider": "openai",
        "base_url": "https://judge.example.com/v1",
        "model": "gpt-4o-mini",
        "blind": True,
        "dual_order": True,
        "seed": 7,
        "requested_samples": 2,
        "judged_count": 2,
        "failed_count": 0,
        "wins": {"base": 0, "finetuned": 2, "tie": 0},
        "position_consistency_rate": 1.0,
        "inconsistent_count": 0,
        "self_preference_warning": "同家族提示",
        "stopped_reason": None,
        "created_at": "2026-12-29T00:00:00+00:00",
        "results": [],
    }


def test_eval_judge_dry_run_dual_order_doubles_estimates(tmp_path: Path) -> None:
    """dry_run=True 时 dual_order=True 返回 2 倍调用次数与 token 估算。"""
    root, proj_dir = _make_workspace(tmp_path)
    _write_evaluation(proj_dir, count=3)
    _configure_judge(root)
    client = TestClient(create_app(root))

    single = client.post(
        "/api/projects/demo/eval/judge",
        json={"dry_run": True, "max_samples": 3, "dual_order": False},
    )
    dual = client.post(
        "/api/projects/demo/eval/judge",
        json={"dry_run": True, "max_samples": 3, "dual_order": True},
    )

    assert single.status_code == 200
    assert dual.status_code == 200
    s_body = single.json()
    d_body = dual.json()
    assert s_body["dual_order"] is False
    assert s_body["estimated_calls"] == 3
    assert d_body["dual_order"] is True
    assert d_body["estimated_calls"] == 6
    assert d_body["estimated_input_tokens"] == 2 * s_body["estimated_input_tokens"]
    assert d_body["estimated_output_tokens"] == 2 * s_body["estimated_output_tokens"]
    assert d_body["estimated_total_tokens"] == 2 * s_body["estimated_total_tokens"]


def test_eval_judge_execution_forwards_dual_order_audit_and_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """执行路径透传 opts.dual_order、写入审计日志、透出紧凑字段并区分幂等指纹。"""
    root, proj_dir = _make_workspace(tmp_path)
    _write_evaluation(proj_dir, count=2)
    _configure_judge(root)
    seen_opts: list[eval_report.JudgeRunOptions] = []

    def _fake_run(
        _root: Path, _proj_dir: Path, *, opts: eval_report.JudgeRunOptions
    ) -> dict[str, Any]:
        seen_opts.append(opts)
        return _stub_dual_order_report()

    monkeypatch.setattr(eval_report, "run_eval_judge", _fake_run)
    client = TestClient(create_app(root))
    body = {"dry_run": False, "confirm": True, "max_samples": 2, "blind": True, "dual_order": True}
    headers = {"Idempotency-Key": "judge-dual-1"}
    resp = client.post("/api/projects/demo/eval/judge", json=body, headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert len(seen_opts) == 1 and seen_opts[0].dual_order is True
    assert data["dual_order"] is True and data["position_consistency_rate"] == 1.0
    assert data["inconsistent_count"] == 0 and data["replayed"] is False
    assert data["self_preference_warning"] == "同家族提示"

    audit_path = root / "agent" / "audit" / "demo.jsonl"
    audit_entry = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert audit_entry["action"] == "eval.judge" and audit_entry["dual_order"] is True

    replay = client.post("/api/projects/demo/eval/judge", json=body, headers=headers)
    assert replay.status_code == 200 and replay.json()["replayed"] is True
    assert replay.json()["dual_order"] is True
    assert replay.json()["position_consistency_rate"] == 1.0
    assert len(seen_opts) == 1

    conflict = client.post(
        "/api/projects/demo/eval/judge", json={**body, "dual_order": False}, headers=headers
    )
    assert conflict.status_code == 409 and len(seen_opts) == 1


def test_roi_estimate_dynamic_knowledge_qa(tmp_path: Path) -> None:
    """dynamic_knowledge_qa 场景优先推荐 try_prompt_rag_first。"""
    root, _ = _make_workspace(tmp_path)
    client = TestClient(create_app(root))
    resp = client.post(
        "/api/roi/estimate",
        json={
            "monthly_requests": 500_000,
            "avg_input_tokens": 1200,
            "avg_output_tokens": 400,
            "currency": "CNY",
            "api_preset": "frontier",
            "task_type": "dynamic_knowledge_qa",
            "one_time_train_cost": "300",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["currency"] == "CNY"
    assert body["recommendation"] == "try_prompt_rag_first"
    assert "RAG" in body["suggested_baseline"]
    assert body["reasons"]


@pytest.mark.parametrize("currency", ["CNY", "USD"])
def test_roi_estimate_distill_small_model_cny_and_usd(
    tmp_path: Path, currency: str
) -> None:
    """distill_small_model 在 CNY/USD 下均返回 recommend_finetune 与精确小数结果。"""
    root, _ = _make_workspace(tmp_path)
    client = TestClient(create_app(root))
    resp = client.post(
        "/api/roi/estimate",
        json={
            "monthly_requests": 1_000_000,
            "avg_input_tokens": 1000,
            "avg_output_tokens": 500,
            "currency": currency,
            "api_input_per_1m": "0.10",
            "api_output_per_1m": "0.20",
            "monthly_infra_cost": "50.00",
            "one_time_train_cost": "25.00",
            "task_type": "distill_small_model",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["currency"] == currency
    assert body["recommendation"] == "recommend_finetune"
    assert body["monthly_api_cost"] == "200.00"
    assert body["monthly_self_hosted_cost"] == "50.00"
    assert body["monthly_savings"] == "150.00"
    assert body["payback_days"] == "5.0"
    assert body["annual_net_savings"] == "1775.00"


@pytest.mark.parametrize(
    "bad_payload",
    [
        {
            "monthly_requests": 0,
            "avg_input_tokens": 100,
            "avg_output_tokens": 100,
        },
        {
            "monthly_requests": 1000,
            "avg_input_tokens": 100,
            "avg_output_tokens": 100,
            "unexpected": True,
        },
    ],
)
def test_roi_estimate_rejects_invalid_inputs_with_problem_details(
    tmp_path: Path, bad_payload: dict[str, Any]
) -> None:
    """非法输入（monthly_requests=0 或未知字段）返回 RFC 9457 422 Problem Details。"""
    root, _ = _make_workspace(tmp_path)
    client = TestClient(create_app(root))
    resp = client.post("/api/roi/estimate", json=bad_payload)
    assert resp.status_code == 422
    assert resp.headers["content-type"].startswith("application/problem+json")
    body = resp.json()
    assert body["status"] == 422
    assert "detail" in body and body["detail"]
    assert "title" in body


def test_chat_deploy_preflight_includes_template_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """deploy_preflight_payload 透出 TEMPLATE_PREFLIGHT 并保留原有过滤项。"""
    root, _ = _make_workspace(tmp_path)
    stub_checks = [
        runner.Check(code="METHOD", ok=True, message="方法可用", hint=""),
        runner.Check(code="ENGINE", ok=True, message="引擎可用", hint=""),
        runner.Check(
            code="TEMPLATE_PREFLIGHT", ok=False, message="缺少 EOS token", hint="检查模板"
        ),
        runner.Check(code="NOISE", ok=True, message="应被过滤", hint=""),
    ]
    monkeypatch.setattr(runner, "preflight", lambda _proj_dir: stub_checks)

    entries = chat.deploy_preflight_payload(root, "demo")
    by_code = {item["code"]: item for item in entries}
    assert {"SPEC", "DATA", "IMAGE", "METHOD", "ENGINE", "TEMPLATE_PREFLIGHT"} == set(by_code)
    assert "NOISE" not in by_code
    assert by_code["TEMPLATE_PREFLIGHT"] == {
        "code": "TEMPLATE_PREFLIGHT",
        "ok": False,
        "message": "缺少 EOS token",
        "hint": "检查模板",
    }
    assert by_code["METHOD"]["ok"] is True
    assert by_code["ENGINE"]["ok"] is True
    assert by_code["SPEC"]["ok"] is None
