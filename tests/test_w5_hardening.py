"""Wave 6-1 (W5 加固) 单测：幂等作用域清理、有界读取、引用校验、哈希锁与数值/路径防御。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from ftflow.core import (
    audit,
    autoresearch,
    distill_v2,
    jobs,
    rft_graders,
    selector,
    trace_import,
    upgrade_regression,
    workspace,
)
from ftflow.core.errors import EXIT_CONFIG, EXIT_LEAK, EXIT_PARSE, FtwError


def _make_project(tmp_path: Path, name: str = "demo") -> tuple[Path, Path]:
    root = tmp_path / "ws"
    workspace.init_workspace(root, "ws")
    proj_dir = workspace.new_project(root, name, "加固回归测试", None)
    return root, proj_dir


def _snap(
    label: str,
    model_id: str,
    metrics: dict[str, float],
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {"label": label, "model_id": model_id, "metrics": metrics, "samples": samples or []}


def test_jobs_clear_project_idempotency_new_scopes(tmp_path: Path) -> None:
    """clear_project_idempotency 精确清理 5 个新作用域，不误伤其他工程。"""
    target_scopes = (
        "autoresearch:create:alpha",
        "upgrade_regression:alpha",
        "data:traces_import:alpha",
        "autoresearch:round:alpha:ar-0123456789ab",
        "autoresearch:rollback:alpha:ar-0123456789ab",
    )
    other_scopes = (
        "autoresearch:create:beta",
        "autoresearch:create:alpha2",
        "upgrade_regression:beta",
        "data:traces_import:beta",
        "autoresearch:round:beta:ar-0123456789ab",
        "autoresearch:rollback:alpha2:ar-0123456789ab",
    )
    for scope in (*target_scopes, *other_scopes):
        jobs.idempotency_claim(tmp_path, scope, "k1")

    assert jobs.clear_project_idempotency(tmp_path, "alpha") == len(target_scopes)
    for scope in target_scopes:
        assert jobs.idempotency_lookup(tmp_path, scope, "k1") == (False, None)
    for scope in other_scopes:
        assert jobs.idempotency_lookup(tmp_path, scope, "k1") == (True, None)


def test_audit_normalize_text_and_trace_import_test_split_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """audit.normalize_text 与 _normalize 一致；超大 test.jsonl 触发 EXIT_PARSE。"""
    sample = "Ａ\u200bB   C\t\n"
    assert audit.normalize_text(sample) == "ab c"
    assert audit.normalize_text(sample) == audit._normalize(sample)

    test_file = tmp_path / "test.jsonl"
    row = {"prompt": "这是一个用于触发长度上限检查的测试问题", "response": "回答"}
    test_file.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(trace_import, "MAX_TEST_SPLIT_BYTES", 64)
    with pytest.raises(FtwError) as exc_info:
        trace_import._load_test_split_indices(test_file)
    assert exc_info.value.code == EXIT_PARSE

    monkeypatch.setattr(trace_import, "MAX_TEST_SPLIT_BYTES", 4096)
    index, _ = trace_import._load_test_split_indices(test_file)
    assert index is not None


def test_autoresearch_baseline_rank_fallback_and_ref_id_validation(tmp_path: Path) -> None:
    """hyperparameters 缺 rank 时回退 steps[0].lora.rank；非法 exp_id/dataset_version 被拒。"""
    _, proj_dir = _make_project(tmp_path)
    manifest = proj_dir / "project.yaml"
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["training"]["hyperparameters"] = {"learning_rate": 1e-4}
    data["training"]["steps"][0]["lora"] = {
        "rank": 24,
        "alpha": 48,
        "target_modules": "all_linear",
    }
    manifest.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    assert autoresearch._baseline_hyperparameters(proj_dir)["lora_rank"] == 24

    for valid in ("exp-001", "v001", "run_1.2-a"):
        parsed = autoresearch.RoundOutcomeInput(
            round_index=1, status="succeeded", exp_id=valid, dataset_version=valid
        )
        assert parsed.exp_id == valid
        assert parsed.dataset_version == valid

    for bad in ("../evil", "a/b", "x y", "exp..1", ""):
        with pytest.raises(ValidationError):
            autoresearch.RoundOutcomeInput(round_index=1, status="succeeded", exp_id=bad)
        with pytest.raises(ValidationError):
            autoresearch.RoundOutcomeInput(
                round_index=1, status="succeeded", dataset_version=bad
            )


def test_upgrade_regression_expected_test_sha256_and_validation(tmp_path: Path) -> None:
    """expected_test_sha256 大小写归一、匹配记 True，缺失/不匹配抛 EXIT_LEAK，非法格式拒收。"""
    root, proj_dir = _make_project(tmp_path)
    base_kwargs = {
        "old_finetuned": _snap("old", "Qwen/Qwen2.5-7B-Instruct", {"char_f1": 0.7}),
        "new_base": _snap("base", "Qwen/Qwen3-4B", {"char_f1": 0.8}),
        "save": False,
    }

    skipped = upgrade_regression.compare_three_way(
        root, "demo", upgrade_regression.UpgradeCompareRequest(**base_kwargs)
    )
    assert skipped["test_sha256_verified"] is None

    with pytest.raises(FtwError) as missing_exc:
        upgrade_regression.compare_three_way(
            root,
            "demo",
            upgrade_regression.UpgradeCompareRequest(
                **base_kwargs, expected_test_sha256="A" * 64
            ),
        )
    assert missing_exc.value.code == EXIT_LEAK

    test_path = proj_dir / upgrade_regression.TEST_DATASET_REL
    test_path.parent.mkdir(parents=True, exist_ok=True)
    raw = b'{"prompt": "hi", "gold": "ok"}\n'
    test_path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()

    req_ok = upgrade_regression.UpgradeCompareRequest(
        **base_kwargs, expected_test_sha256=digest.upper()
    )
    assert req_ok.expected_test_sha256 == digest
    verified = upgrade_regression.compare_three_way(root, "demo", req_ok)
    assert verified["test_sha256_verified"] is True

    with pytest.raises(FtwError) as mismatch_exc:
        upgrade_regression.compare_three_way(
            root,
            "demo",
            upgrade_regression.UpgradeCompareRequest(
                **base_kwargs, expected_test_sha256=("0" if digest[0] != "0" else "1") + digest[1:]
            ),
        )
    assert mismatch_exc.value.code == EXIT_LEAK

    for bad_hash in ("not-hex", "a" * 63, "a" * 65, "g" * 64):
        with pytest.raises(ValidationError):
            upgrade_regression.UpgradeCompareRequest(
                **base_kwargs, expected_test_sha256=bad_hash
            )


def test_upgrade_regression_markdown_escaping() -> None:
    """Markdown 指标键转义 |；样例 prompt 使用比内部最长连续反引号更长的围栏。"""
    report = {
        "report_id": "upg-0123456789ab",
        "project": "demo",
        "created_at": "2026-12-29T00:00:00+00:00",
        "primary_metric": "char_f1",
        "direction": "higher",
        "verdict": "need_new_finetune",
        "verdict_reason": "测试转义",
        "compared_against": "new_base",
        "thresholds": {"max_regression_rate": 0.05},
        "metric_deltas": {
            "a|b": {
                "direction": "higher",
                "old_finetuned": 0.5,
                "new_base": 0.6,
                "new_finetuned": None,
                "new_base_vs_old": {"raw_delta": 0.1},
                "new_finetuned_vs_old": None,
            }
        },
        "sample_comparison": {
            "aligned_count": 1,
            "scored_count": 1,
            "improved": 0,
            "regressed": 1,
            "unchanged": 0,
            "regression_rate": 1.0,
            "top_regressions": [
                {"prompt": "x ```code``` y", "old_score": 1.0, "candidate_score": 0.0, "gain": -1.0}
            ],
            "top_wins": [
                {"prompt": "```edge```", "old_score": 0.0, "candidate_score": 1.0, "gain": 1.0}
            ],
        },
    }
    md = upgrade_regression._render_markdown(report)
    assert "| a\\|b | higher |" in md
    assert "````x ```code``` y````" in md
    assert "```` ```edge``` ````" in md


def test_distill_v2_overflow_bare_dot_and_nested_non_finite() -> None:
    """溢出分数转 EXIT_CONFIG；拒裸 '.' 保留 './local-model'；拒 params 内嵌套 NaN/Inf。"""
    req = distill_v2.RulerGroupRequest(
        prompt="计算结果",
        candidates=[
            distill_v2.RulerCandidate(candidate_id="c1", output="a"),
            distill_v2.RulerCandidate(candidate_id="c2", output="b"),
        ],
        rubric_criteria=["准确"],
    )
    with pytest.raises(FtwError) as overflow_exc:
        distill_v2.score_ruler_group(req, judge_fn=lambda _p, _c, _r: [1e308, -1e308])
    assert overflow_exc.value.code == EXIT_CONFIG

    assert distill_v2._is_safe_local_model_path(".") is False
    assert distill_v2._is_safe_local_model_path("./local-model") is True
    with pytest.raises(ValidationError):
        distill_v2.SdftPlanRequest(base_model_id=".", sample_count=10)
    ok_plan = distill_v2.SdftPlanRequest(base_model_id="./local-model", sample_count=10)
    assert ok_plan.base_model_id == "./local-model"

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        grader = rft_graders.GraderSpec(
            name="nested_bad",
            rules=[
                rft_graders.GraderRule(
                    id="r1",
                    kind="exact_match",
                    params={"nested": [{"threshold": bad_val}]},
                )
            ],
        )
        with pytest.raises(ValidationError):
            distill_v2.RulerGroupRequest(
                prompt="p",
                candidates=[
                    distill_v2.RulerCandidate(candidate_id="c1", output="a"),
                    distill_v2.RulerCandidate(candidate_id="c2", output="b"),
                ],
                rubric_criteria=["准确性"],
                grader_spec=grader,
            )


def test_selector_deepseek_r1_distill_supports_thinking() -> None:
    """MODEL_CATALOG 中所有 DeepSeek-R1-Distill-Qwen 条目标记 supports_thinking=True。"""
    r1_entries = [
        item
        for item in selector.MODEL_CATALOG
        if item.id.startswith("deepseek-ai/DeepSeek-R1-Distill-Qwen-")
    ]
    assert len(r1_entries) == 3
    assert all(item.supports_thinking is True for item in r1_entries)
