"""Track W5-5: Distill 2.0（OPD + SDFT + RULER 组内相对评委）单测与 API 测试。"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ftflow.api.app import create_app
from ftflow.core import distill_v2 as dv2
from ftflow.core import rft_graders
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.workspace import init_workspace, new_project


def _make_client(tmp_path: Path) -> tuple[Path, TestClient]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    new_project(root, "demo", "蒸馏测试", None)
    app = create_app(root, token="distill-v2-secret")
    client = TestClient(app)
    client.headers.update({"Authorization": "Bearer distill-v2-secret"})
    return root, client


def _snapshot_tree(base: Path) -> set[str]:
    return {p.relative_to(base).as_posix() for p in base.rglob("*")}


def _valid_opd_req(**overrides: Any) -> dv2.OpdPlanRequest:
    data: dict[str, Any] = {
        "student_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "teacher_model_id": "Qwen/Qwen2.5-7B-Instruct",
        "teacher_endpoint": "http://127.0.0.1:8000/v1",
        "sample_count": 500,
        "max_seq_len": 2048,
    }
    data.update(overrides)
    return dv2.OpdPlanRequest(**data)


def _valid_sdft_req(**overrides: Any) -> dv2.SdftPlanRequest:
    data: dict[str, Any] = {
        "base_model_id": "Qwen/Qwen2.5-7B-Instruct",
        "sample_count": 400,
    }
    data.update(overrides)
    return dv2.SdftPlanRequest(**data)


def test_distill_v2_core_ast_clean() -> None:
    path = Path(__file__).resolve().parents[1] / "src" / "ftflow" / "core" / "distill_v2.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "shell":
            assert not (isinstance(node.value, ast.Constant) and node.value.value is True)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"eval", "exec"}


def test_opd_valid_local_and_ipv6_endpoints_and_query_strip() -> None:
    req = _valid_opd_req(
        teacher_endpoint="http://127.0.0.1:8000/v1?api_key=secret-value#frag",
        student_model_id="/models/local/qwen-0.5b",
        teacher_model_id="meta-llama/Llama-3.1-8B-Instruct",
    )
    plan = dv2.plan_opd_distillation(req, project_name="demo")
    assert plan["mode"] == "opd"
    assert plan["project_name"] == "demo"
    assert plan["dry_run"] is True
    assert plan["requires_external_teacher"] is True
    assert plan["requires_prefix_full_vocab_logprobs"] is True
    assert plan["teacher_endpoint"] == "http://127.0.0.1:8000/v1"
    assert "secret-value" not in json.dumps(plan)
    assert plan["student_params_b"] == 0.5
    assert plan["student_params_source"] == "parsed"
    assert plan["teacher_params_b"] == 8.0
    assert plan["teacher_params_source"] == "parsed"
    assert plan["recipe"]["execution"]["engine_agnostic"] is True

    ipv6_plan = dv2.plan_opd_distillation(
        _valid_opd_req(teacher_endpoint="http://[::1]:8080/v1")
    )
    assert ipv6_plan["teacher_endpoint"] == "http://[::1]:8080/v1"

    proxy_plan = dv2.plan_opd_distillation(
        _valid_opd_req(teacher_endpoint="https://my-openai.com/v1")
    )
    assert proxy_plan["teacher_endpoint"] == "https://my-openai.com/v1"


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://api.openai.com/v1",
        "https://api.anthropic.com/v1/messages",
        "https://generativelanguage.googleapis.com/v1beta",
        "https://EU.API.OPENAI.COM/v1",
        "https://api.openai.com./v1",
        "https://proxy.api.anthropic.com/v1",
        "https://region.generativelanguage.googleapis.com/v1",
    ],
)
def test_opd_rejects_closed_source_saas_hosts(endpoint: str) -> None:
    req = _valid_opd_req(teacher_endpoint=endpoint)
    with pytest.raises(FtwError) as exc_info:
        dv2.plan_opd_distillation(req)
    assert exc_info.value.code == EXIT_CONFIG
    assert "full-vocab logprobs" in exc_info.value.message


@pytest.mark.parametrize(
    "endpoint",
    [
        "ftp://127.0.0.1:21/v1",
        "file:///tmp/model",
        "ws://127.0.0.1:8000/v1",
        "127.0.0.1:8000/v1",
        "http://user:pass@127.0.0.1:8000/v1",
        "https://only-token@127.0.0.1:8000/v1",
        "http://:8000/v1",
        "http://127.0.0.1:99999/v1",
        "http://127.0.0.1:badport/v1",
        "http://127.0.0.1:8000/v1\nX-Inject: 1",
        "   ",
    ],
)
def test_opd_rejects_invalid_scheme_credentials_and_urls(endpoint: str) -> None:
    req = _valid_opd_req(teacher_endpoint=endpoint)
    with pytest.raises(FtwError) as exc_info:
        dv2.plan_opd_distillation(req)
    assert exc_info.value.code == EXIT_CONFIG


def test_opd_chunked_vs_full_logit_vram_savings_and_warnings() -> None:
    chunked = dv2.plan_opd_distillation(
        _valid_opd_req(max_seq_len=2048, chunked_logits=True)
    )
    full = dv2.plan_opd_distillation(
        _valid_opd_req(max_seq_len=2048, chunked_logits=False)
    )
    assert chunked["vram_estimate"]["logits_vram_gb"] < full["vram_estimate"]["logits_vram_gb"]
    assert chunked["vram_estimate"]["logits_vram_saved_gb"] > 0.0
    assert chunked["vram_estimate"]["logits_vram_saved_pct"] > 0.0
    assert (
        chunked["vram_estimate"]["estimated_total_vram_gb"]
        < full["vram_estimate"]["estimated_total_vram_gb"]
    )
    assert full["vram_estimate"]["logits_vram_saved_gb"] == 0.0
    assert any("chunked_logits" in msg for msg in full["warnings"])

    short_chunked = dv2.plan_opd_distillation(
        _valid_opd_req(max_seq_len=128, chunked_logits=True)
    )
    short_full = dv2.plan_opd_distillation(
        _valid_opd_req(max_seq_len=128, chunked_logits=False)
    )
    assert (
        short_chunked["vram_estimate"]["logits_vram_gb"]
        <= short_full["vram_estimate"]["logits_vram_gb"]
    )

    inverted = dv2.plan_opd_distillation(
        _valid_opd_req(
            student_model_id="custom/student-big",
            teacher_model_id="Qwen/Qwen2.5-0.5B-Instruct",
        )
    )
    assert inverted["student_params_source"] == "default"
    assert any("大于教师模型" in msg for msg in inverted["warnings"])


def test_sdft_plan_and_anti_forgetting_warnings() -> None:
    clean = dv2.plan_sdft_distillation(
        _valid_sdft_req(replay_ratio=0.15, kl_weight=0.1, sample_count=100),
        project_name="demo",
    )
    assert clean["mode"] == "sdft"
    assert clean["requires_external_teacher"] is False
    assert clean["warnings"] == []
    assert clean["vram_estimate"]["ema_adapter_vram_gb"] > 0.0
    assert clean["vram_estimate"]["ref_adapter_vram_gb"] > 0.0
    assert (
        clean["vram_estimate"]["shared_base_saved_gb"]
        == clean["vram_estimate"]["base_weights_gb"]
    )
    assert clean["token_budget"]["replay_samples"] == 15
    assert clean["token_budget"]["effective_total_samples"] == 115

    warned = dv2.plan_sdft_distillation(
        _valid_sdft_req(replay_ratio=0.02, kl_weight=0.0, sample_count=100)
    )
    assert len(warned["warnings"]) == 2
    assert any("replay_ratio" in msg for msg in warned["warnings"])
    assert any("kl_weight=0.0" in msg for msg in warned["warnings"])
    assert warned["token_budget"]["replay_samples"] == 2


def test_ruler_zero_mean_advantage_and_ties() -> None:
    req = dv2.RulerGroupRequest(
        prompt="解释 REST API 幂等性",
        candidates=[
            dv2.RulerCandidate(candidate_id="c1", output="幂等性 PUT DELETE"),
            dv2.RulerCandidate(candidate_id="c2", output="幂等性 PUT"),
            dv2.RulerCandidate(candidate_id="c3", output="无关内容"),
        ],
        rubric_criteria=["幂等性", "PUT", "DELETE"],
        length_penalty=0.0,
    )
    res = dv2.score_ruler_group(req)
    assert res["scoring_source"] == "deterministic"
    advs = [item["advantage"] for item in res["results"]]
    assert math.isclose(sum(advs) / len(advs), 0.0, abs_tol=1e-12)
    assert [item["rank"] for item in res["results"]] == [1, 2, 3]
    assert res["winner_ids"] == ["c1"]
    assert res["tie_detected"] is False

    # 完全并列：std == 0 -> advantages 全 0.0，tie_detected=True
    tied_req = dv2.RulerGroupRequest(
        prompt="Q",
        candidates=[
            dv2.RulerCandidate(candidate_id="a", output="same answer"),
            dv2.RulerCandidate(candidate_id="b", output="same answer"),
            dv2.RulerCandidate(candidate_id="c", output="same answer"),
        ],
        rubric_criteria=["same"],
    )
    tied = dv2.score_ruler_group(tied_req)
    assert tied["std_score"] == 0.0
    assert [item["advantage"] for item in tied["results"]] == [0.0, 0.0, 0.0]
    assert [item["rank"] for item in tied["results"]] == [1, 1, 1]
    assert tied["winner_ids"] == ["a", "b", "c"]
    assert tied["tie_detected"] is True

    # 部分并列：标准 1-1-3 竞赛排名
    partial = dv2.score_ruler_group(
        dv2.RulerGroupRequest(
            prompt="Q",
            candidates=[
                dv2.RulerCandidate(candidate_id="x1", output="a"),
                dv2.RulerCandidate(candidate_id="x2", output="b"),
                dv2.RulerCandidate(candidate_id="x3", output="c"),
            ],
            rubric_criteria=["k"],
        ),
        judge_fn=lambda _p, _c, _r: [0.9, 0.9, 0.2],
    )
    assert partial["scoring_source"] == "custom_judge"
    assert [item["rank"] for item in partial["results"]] == [1, 1, 3]
    assert partial["winner_ids"] == ["x1", "x2"]
    assert partial["tie_detected"] is True
    p_advs = [item["advantage"] for item in partial["results"]]
    assert math.isclose(sum(p_advs) / len(p_advs), 0.0, abs_tol=1e-12)


def test_ruler_length_penalty_penalizes_verbosity() -> None:
    concise = "Python 3.12 支持严格类型注解与更快解析。"
    verbose = concise + "这里补充大量重复且无信息增量的套话。" * 40
    req = dv2.RulerGroupRequest(
        prompt="介绍 Python 3.12",
        candidates=[
            dv2.RulerCandidate(candidate_id="concise", output=concise),
            dv2.RulerCandidate(candidate_id="verbose", output=verbose),
        ],
        rubric_criteria=["Python", "3.12", "严格类型注解"],
        reference=concise,
        length_penalty=0.1,
    )
    res = dv2.score_ruler_group(req)
    by_id = {item["candidate_id"]: item for item in res["results"]}
    assert by_id["concise"]["length_penalty"] == 0.0
    assert by_id["verbose"]["length_penalty"] == pytest.approx(0.1)
    assert by_id["concise"]["score"] > by_id["verbose"]["score"]
    assert res["winner_ids"] == ["concise"]


def test_ruler_grader_spec_and_sandbox_block_and_dry_run() -> None:
    grader = rft_graders.get_preset("strict_classification")
    req = dv2.RulerGroupRequest(
        prompt="情感分类",
        candidates=[
            dv2.RulerCandidate(candidate_id="ok", output="positive"),
            dv2.RulerCandidate(candidate_id="bad", output="negative"),
        ],
        rubric_criteria=["positive"],
        reference="positive",
        grader_spec=grader,
    )
    res = dv2.score_ruler_group(req)
    by_id = {item["candidate_id"]: item for item in res["results"]}
    assert by_id["ok"]["grader_score"] == 1.0
    assert by_id["ok"]["grader_passed"] is True
    assert by_id["bad"]["grader_score"] == 0.0
    assert by_id["bad"]["grader_passed"] is False

    # rubric_judge 未注入 judge_fn 时应透传 dry_run 与 warnings
    rubric_spec = rft_graders.GraderSpec(
        name="rubric_only",
        rules=[
            rft_graders.GraderRule(
                id="judge",
                kind="rubric_judge",
                params={"criteria": ["准确"], "scale_max": 5},
            )
        ],
    )
    dry_res = dv2.score_ruler_group(
        dv2.RulerGroupRequest(
            prompt="Q",
            candidates=[
                dv2.RulerCandidate(candidate_id="a", output="准确"),
                dv2.RulerCandidate(candidate_id="b", output="错误"),
            ],
            rubric_criteria=["准确"],
            grader_spec=rubric_spec,
        )
    )
    assert dry_res["dry_run"] is True
    assert dry_res["warnings"]

    # python_sandbox 必须始终被拒绝
    sandbox_spec = rft_graders.GraderSpec(
        name="evil_sandbox",
        rules=[
            rft_graders.GraderRule(
                id="py",
                kind="python_sandbox",
                params={"code": "print('{\"score\": 1.0}')"},
            )
        ],
    )
    with pytest.raises(FtwError) as exc_info:
        dv2.score_ruler_group(
            dv2.RulerGroupRequest(
                prompt="Q",
                candidates=[
                    dv2.RulerCandidate(candidate_id="a", output="x"),
                    dv2.RulerCandidate(candidate_id="b", output="y"),
                ],
                rubric_criteria=["x"],
                grader_spec=sandbox_spec,
            )
        )
    assert exc_info.value.code == EXIT_CONFIG


def test_ruler_duplicate_ids_and_bad_judge_fn() -> None:
    dup_req = dv2.RulerGroupRequest(
        prompt="Q",
        candidates=[
            dv2.RulerCandidate(candidate_id="dup", output="a"),
            dv2.RulerCandidate(candidate_id="dup", output="b"),
        ],
        rubric_criteria=["a"],
    )
    with pytest.raises(FtwError) as exc_info:
        dv2.score_ruler_group(dup_req)
    assert exc_info.value.code == EXIT_CONFIG

    valid_req = dv2.RulerGroupRequest(
        prompt="Q",
        candidates=[
            dv2.RulerCandidate(candidate_id="c1", output="a"),
            dv2.RulerCandidate(candidate_id="c2", output="b"),
        ],
        rubric_criteria=["a"],
    )
    bad_outputs: list[Any] = [
        [1.0],
        [1.0, float("nan")],
        [1.0, float("inf")],
        [True, 0.0],
        ["bad", 0.5],
        "not-a-list",
    ]
    for bad in bad_outputs:
        with pytest.raises(FtwError) as bad_exc:
            dv2.score_ruler_group(valid_req, judge_fn=lambda _p, _c, _r, out=bad: out)
        assert bad_exc.value.code == EXIT_CONFIG


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"sample_count": True},
        {"max_seq_len": False},
        {"top_k_logprobs": True},
        {"temperature": True},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"chunked_logits": 1},
        {"student_model_id": "../etc/passwd"},
        {"teacher_model_id": "bad\\model"},
        {"student_model_id": "http://evil/model"},
        {"extra_key": 123},
    ],
)
def test_opd_schema_rejects_bool_nonfinite_unsafe_id_and_extra(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _valid_opd_req(**bad_kwargs)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"sample_count": False},
        {"max_seq_len": True},
        {"replay_ratio": True},
        {"replay_ratio": float("nan")},
        {"ema_decay": float("inf")},
        {"kl_weight": False},
        {"base_model_id": "   "},
        {"base_model_id": "/models/../secret"},
        {"unknown": True},
    ],
)
def test_sdft_schema_rejects_bool_nonfinite_and_extra(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _valid_sdft_req(**bad_kwargs)


@pytest.mark.parametrize(
    "bad_length_penalty",
    [True, False, float("nan"), float("inf"), -0.1, 0.9],
)
def test_ruler_schema_rejects_bad_length_penalty(bad_length_penalty: Any) -> None:
    with pytest.raises(ValidationError):
        dv2.RulerGroupRequest(
            prompt="Q",
            candidates=[
                dv2.RulerCandidate(candidate_id="a", output="1"),
                dv2.RulerCandidate(candidate_id="b", output="2"),
            ],
            rubric_criteria=["1"],
            length_penalty=bad_length_penalty,
        )


def test_http_distill_v2_plan_endpoints_and_zero_side_effects(tmp_path: Path) -> None:
    root, client = _make_client(tmp_path)
    before = _snapshot_tree(root)

    opd_resp = client.post(
        "/api/projects/demo/distill/v2/plan",
        json={
            "mode": "opd",
            "opd": {
                "student_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "teacher_model_id": "Qwen/Qwen2.5-7B-Instruct",
                "teacher_endpoint": "http://127.0.0.1:8000/v1",
                "sample_count": 100,
                "max_seq_len": 2048,
            },
        },
    )
    assert opd_resp.status_code == 200
    assert opd_resp.json()["mode"] == "opd"

    sdft_resp = client.post(
        "/api/projects/demo/distill/v2/plan",
        json={
            "mode": "sdft",
            "sdft": {
                "base_model_id": "Qwen/Qwen2.5-7B-Instruct",
                "sample_count": 100,
                "replay_ratio": 0.01,
                "kl_weight": 0.0,
            },
        },
    )
    assert sdft_resp.status_code == 200
    assert sdft_resp.json()["requires_external_teacher"] is False
    assert len(sdft_resp.json()["warnings"]) == 2

    # 干跑规划不得落任何新文件
    assert _snapshot_tree(root) == before

    # mode 与子配置不匹配 -> 422 Problem Details
    mismatch_cases = [
        {"mode": "opd"},
        {"mode": "sdft"},
        {
            "mode": "opd",
            "opd": {
                "student_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "teacher_model_id": "Qwen/Qwen2.5-7B-Instruct",
                "teacher_endpoint": "http://127.0.0.1:8000/v1",
                "sample_count": 10,
                "max_seq_len": 512,
            },
            "sdft": {"base_model_id": "Qwen/Qwen2.5-7B-Instruct", "sample_count": 10},
        },
    ]
    for body in mismatch_cases:
        resp = client.post("/api/projects/demo/distill/v2/plan", json=body)
        assert resp.status_code == 422
        assert resp.json()["code"] == EXIT_CONFIG

    # 闭源 SaaS 主机 -> 422 Problem Details
    saas_resp = client.post(
        "/api/projects/demo/distill/v2/plan",
        json={
            "mode": "opd",
            "opd": {
                "student_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "teacher_model_id": "gpt-4o",
                "teacher_endpoint": "https://api.openai.com/v1",
                "sample_count": 10,
                "max_seq_len": 512,
            },
        },
    )
    assert saas_resp.status_code == 422
    assert saas_resp.json()["code"] == EXIT_CONFIG

    # JSON 原始体包含 Infinity / bool / extra -> 422
    inf_resp = client.post(
        "/api/projects/demo/distill/v2/plan",
        content='{"mode":"sdft","sdft":{"base_model_id":"Qwen/Qwen2.5-7B","sample_count":10,"kl_weight":Infinity}}',
        headers={"Content-Type": "application/json"},
    )
    assert inf_resp.status_code == 422

    bool_resp = client.post(
        "/api/projects/demo/distill/v2/plan",
        json={
            "mode": "sdft",
            "sdft": {"base_model_id": "Qwen/Qwen2.5-7B", "sample_count": True},
        },
    )
    assert bool_resp.status_code == 422

    # 未知工程 -> 404
    missing = client.post(
        "/api/projects/no-such-proj/distill/v2/plan",
        json={"mode": "sdft", "sdft": {"base_model_id": "Qwen/Qwen2.5-7B", "sample_count": 10}},
    )
    assert missing.status_code == 404


def test_http_ruler_score_and_sandbox_rejection(tmp_path: Path) -> None:
    _root, client = _make_client(tmp_path)

    ok_resp = client.post(
        "/api/distill/v2/ruler/score",
        json={
            "prompt": "写一段 JSON 健康检查响应",
            "candidates": [
                {"candidate_id": "c1", "output": '{"status":"ok","data":{}}'},
                {"candidate_id": "c2", "output": "sorry cannot answer"},
            ],
            "rubric_criteria": ["status", "ok"],
            "grader_spec": rft_graders.get_preset("json_api_output").model_dump(mode="json"),
        },
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["winner_ids"] == ["c1"]
    advs = [item["advantage"] for item in body["results"]]
    assert math.isclose(sum(advs) / len(advs), 0.0, abs_tol=1e-12)

    sandbox_resp = client.post(
        "/api/distill/v2/ruler/score",
        json={
            "prompt": "Q",
            "candidates": [
                {"candidate_id": "c1", "output": "a"},
                {"candidate_id": "c2", "output": "b"},
            ],
            "rubric_criteria": ["a"],
            "grader_spec": {
                "name": "sandbox_bad",
                "rules": [
                    {
                        "id": "r1",
                        "kind": "python_sandbox",
                        "params": {"code": "print('{\"score\":1.0}')"},
                    }
                ],
            },
        },
    )
    assert sandbox_resp.status_code == 422
    assert sandbox_resp.json()["code"] == EXIT_CONFIG
    assert sandbox_resp.headers["content-type"].startswith("application/problem+json")

    dup_resp = client.post(
        "/api/distill/v2/ruler/score",
        json={
            "prompt": "Q",
            "candidates": [
                {"candidate_id": "same", "output": "a"},
                {"candidate_id": "same", "output": "b"},
            ],
            "rubric_criteria": ["a"],
        },
    )
    assert dup_resp.status_code == 422
    assert dup_resp.json()["code"] == EXIT_CONFIG
