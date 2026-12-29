"""Track 5：双序 LLM Judge、位置一致性与同家族自偏好告警测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from ftflow.core import eval_report, settings
from ftflow.core.workspace import init_workspace, new_project

SECRET_KEY = "sk-dual-order-test-key-0001"


def _make_project(tmp_path: Path, *, count: int = 2) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    proj_dir = new_project(tmp_path, "demo", "双序评审测试", None)
    base_samples = [
        {
            "prompt": f"问题_{i}",
            "gold": f"参考_{i}",
            "answer": f"BASE_{i}",
            "f1": 0.3,
            "turns": 1,
        }
        for i in range(count)
    ]
    ft_samples = [
        {
            "prompt": f"问题_{i}",
            "gold": f"参考_{i}",
            "answer": f"FT_{i}",
            "f1": 0.7,
            "turns": 1,
        }
        for i in range(count)
    ]
    eval_path = proj_dir / eval_report.EVALUATION_REL_PATH
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(
        json.dumps(
            {
                "rows": count,
                "base": {"rows": count, "samples": base_samples},
                "finetuned": {"rows": count, "samples": ft_samples},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return tmp_path, proj_dir


def _configure_judge(root: Path, *, model: str = "claude-3-7-sonnet") -> None:
    settings.update_settings(
        root,
        settings.SettingsPatch(
            eval_judge=settings.LlmSlotPatch(
                provider="openai",
                base_url="https://judge.example.com/v1",
                model=model,
                api_key=SECRET_KEY,
            )
        ),
    )


def _openai_resp(content: str, status_code: int = 200) -> httpx.Response:
    body: dict[str, Any] = (
        {"choices": [{"message": {"content": content}}]}
        if status_code < 400
        else {"error": content}
    )
    return httpx.Response(
        status_code,
        json=body,
        request=httpx.Request("POST", "https://judge.example.com/v1/chat/completions"),
    )


def _candidate_a_text(kwargs: dict[str, Any]) -> str:
    content = str(kwargs["json"]["messages"][1]["content"])
    return content.split("<candidate_a>", 1)[1].split("</candidate_a>", 1)[0]


def test_dual_order_consistent_wins_and_averaged_scores(tmp_path: Path) -> None:
    """正反两序均判定微调胜出时，保持 winner=finetuned、取均值分并记录一致性 1.0。"""
    root, proj_dir = _make_project(tmp_path, count=2)
    _configure_judge(root)
    calls: list[tuple[bool, float]] = []

    def _always_finetuned(_url: str, **kwargs: Any) -> httpx.Response:
        cand_a = _candidate_a_text(kwargs)
        is_swapped = cand_a.startswith("FT_")
        calls.append((is_swapped, float(kwargs["timeout"])))
        if is_swapped:
            return _openai_resp(
                '{"winner":"A","score_a":4,"score_b":3,"reason":"反序微调更好"}'
            )
        return _openai_resp(
            '{"winner":"B","score_a":2,"score_b":5,"reason":"正序微调更好"}'
        )

    report = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(
            confirm=True,
            max_samples=2,
            blind=False,
            dual_order=True,
            http_post=_always_finetuned,
        ),
    )
    assert report["status"] == "succeeded"
    assert report["dual_order"] is True
    assert report["judged_count"] == 2
    assert report["failed_count"] == 0
    assert report["wins"] == {"base": 0, "finetuned": 2, "tie": 0}
    assert report["position_consistency_rate"] == 1.0
    assert report["inconsistent_count"] == 0
    assert [swapped for swapped, _ in calls] == [False, True, False, True]
    assert calls[0][1] == pytest.approx(eval_report.JUDGE_PER_SAMPLE_TIMEOUT_S / 2.0)

    for item in report["results"]:
        assert item["status"] == "ok"
        assert item["winner"] == "finetuned"
        assert item["raw_winner"] == "B"
        assert item["swapped"] is False
        assert item["position_consistent"] is True
        assert item["score_base"] == 2.5
        assert item["score_finetuned"] == 4.5
        assert len(item["passes"]) == 2
        assert item["passes"][0]["swapped"] is False
        assert item["passes"][1]["swapped"] is True


def test_dual_order_position_bias_downgrades_to_tie(tmp_path: Path) -> None:
    """两序均偏向原始位置 A 时，回映胜者冲突并降级为 tie。"""
    root, proj_dir = _make_project(tmp_path, count=1)
    _configure_judge(root)

    def _always_a(_url: str, **kwargs: Any) -> httpx.Response:
        return _openai_resp('{"winner":"A","score_a":5,"score_b":2,"reason":"偏好第一项"}')

    report = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(
            confirm=True,
            max_samples=1,
            dual_order=True,
            http_post=_always_a,
        ),
    )
    assert report["status"] == "succeeded"
    assert report["wins"] == {"base": 0, "finetuned": 0, "tie": 1}
    assert report["inconsistent_count"] == 1
    assert report["position_consistency_rate"] == 0.0

    item = report["results"][0]
    assert item["status"] == "ok"
    assert item["winner"] == "tie"
    assert item["raw_winner"] == "tie"
    assert item["position_consistent"] is False
    assert item["score_base"] == 3.5
    assert item["score_finetuned"] == 3.5
    assert "位置偏差" in item["reason"]
    assert len(item["passes"]) == 2
    assert item["passes"][0]["winner"] == "base"
    assert item["passes"][1]["winner"] == "finetuned"


def test_dual_order_mixed_batch_consistency_rate(tmp_path: Path) -> None:
    """混合批次：1 条一致（含平局一致）与 1 条位置冲突时一致性为 0.5。"""
    root, proj_dir = _make_project(tmp_path, count=2)
    _configure_judge(root)
    replies = iter(
        [
            '{"winner":"B","score_a":2,"score_b":4,"reason":"ft win"}',
            '{"winner":"A","score_a":4,"score_b":2,"reason":"ft win"}',
            '{"winner":"A","score_a":5,"score_b":1,"reason":"pos a"}',
            '{"winner":"A","score_a":5,"score_b":1,"reason":"pos a"}',
        ]
    )

    report = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(
            confirm=True,
            max_samples=2,
            dual_order=True,
            http_post=lambda *_a, **_kw: _openai_resp(next(replies)),
        ),
    )
    assert report["judged_count"] == 2
    assert report["inconsistent_count"] == 1
    assert report["position_consistency_rate"] == 0.5
    assert report["wins"] == {"base": 0, "finetuned": 1, "tie": 1}

    # 验证双序均为 tie 时仍视为位置一致
    tie_report = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(
            confirm=True,
            max_samples=1,
            dual_order=True,
            http_post=lambda *_a, **_kw: _openai_resp(
                '{"winner":"tie","score_a":3,"score_b":3,"reason":"持平"}'
            ),
        ),
    )
    assert tie_report["position_consistency_rate"] == 1.0
    assert tie_report["inconsistent_count"] == 0
    assert tie_report["results"][0]["position_consistent"] is True


def test_dual_order_pass1_and_pass2_errors_degrade_cleanly(tmp_path: Path) -> None:
    """首序失败不再发第二请求；次序失败保留两次记录；两者均标 error 且一致性为 None。"""
    root, proj_dir = _make_project(tmp_path, count=2)
    _configure_judge(root)
    call_count = 0

    def _fail_patterns(_url: str, **kwargs: Any) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        # 样本 0：pass 1 失败（不应触发 pass 2）
        if call_count == 1:
            return _openai_resp("upstream error", status_code=500)
        # 样本 1：pass 1 成功，pass 2 失败
        if call_count == 2:
            return _openai_resp('{"winner":"B","score_a":2,"score_b":5,"reason":"ok"}')
        return _openai_resp("timeout on pass 2", status_code=504)

    report = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(
            confirm=True,
            max_samples=2,
            dual_order=True,
            http_post=_fail_patterns,
        ),
    )
    assert call_count == 3
    assert report["status"] == "failed"
    assert report["judged_count"] == 0
    assert report["failed_count"] == 2
    assert report["position_consistency_rate"] is None
    assert report["inconsistent_count"] == 0

    first, second = report["results"]
    assert first["status"] == "error"
    assert first["position_consistent"] is None
    assert len(first["passes"]) == 1
    assert first["passes"][0]["status"] == "error"

    assert second["status"] == "error"
    assert second["position_consistent"] is None
    assert len(second["passes"]) == 2
    assert second["passes"][0]["status"] == "ok"
    assert second["passes"][1]["status"] == "error"


@pytest.mark.parametrize(
    ("judge_model", "base_model", "expected_family"),
    [
        ("qwen-max", "Qwen/Qwen2.5-7B-Instruct", "qwen"),
        ("deepseek-chat", "deepseek-ai/DeepSeek-R1", "deepseek"),
        ("deepseek-chat", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "deepseek"),
        ("llama-3.1-70b-instruct", "meta-llama/Llama-3-8B", "llama"),
        ("gemma-2-27b-it", "google/gemma-2-9b", "gemma"),
        ("glm-4-plus", "THUDM/chatglm3-6b", "glm"),
        ("claude-3-7-sonnet", "anthropic/claude-3-haiku", "claude"),
        ("gpt-4o-mini", "openai/gpt-4.1", "gpt"),
        ("mistral-large-latest", "mistralai/Mixtral-8x7B-Instruct", "mistral"),
    ],
)
def test_detect_self_preference_warning_same_family(
    judge_model: str, base_model: str, expected_family: str
) -> None:
    """同家族模型应触发带家族名与 arXiv 2410.21819 引用的中文告警。"""
    warning = eval_report.detect_self_preference_warning(judge_model, base_model)
    assert warning is not None
    assert expected_family in warning
    assert "2410.21819" in warning


def test_detect_self_preference_warning_cross_family_and_missing() -> None:
    """跨家族、未知家族或缺失模型名均返回 None。"""
    assert (
        eval_report.detect_self_preference_warning(
            "claude-3-7-sonnet", "Qwen/Qwen2.5-7B-Instruct"
        )
        is None
    )
    assert (
        eval_report.detect_self_preference_warning(
            "qwen-max", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
        )
        is None
    )
    assert eval_report.detect_self_preference_warning("qwen-max", None) is None
    assert eval_report.detect_self_preference_warning("", "Qwen/Qwen2.5-7B-Instruct") is None
    assert eval_report.detect_self_preference_warning("custom-alpha", "custom-beta") is None


def test_dual_order_timeout_budget_and_skip_pass2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pass-2 超时应扣除 pass-1 耗时；剩余预算不足最小阈值时跳过付费 pass-2 请求。"""
    root, proj_dir = _make_project(tmp_path, count=1)
    _configure_judge(root)
    timeouts: list[float] = []

    def _record_timeout(_url: str, **kwargs: Any) -> httpx.Response:
        timeouts.append(float(kwargs["timeout"]))
        return _openai_resp('{"winner":"tie","score_a":3,"score_b":3,"reason":"ok"}')

    # (a) pass-1 耗时 6.0s -> pass-2 获剩余 24.0s
    clock_a = iter([0.0, 0.0, 0.0, 6.0])
    with monkeypatch.context() as mp:
        mp.setattr(eval_report.time, "monotonic", lambda: next(clock_a))
        ok_report = eval_report.run_eval_judge(
            root,
            proj_dir,
            opts=eval_report.JudgeRunOptions(
                confirm=True, max_samples=1, dual_order=True, http_post=_record_timeout
            ),
        )
    assert ok_report["status"] == "succeeded"
    assert timeouts == [
        pytest.approx(eval_report.JUDGE_PER_SAMPLE_TIMEOUT_S / 2.0),
        pytest.approx(eval_report.JUDGE_PER_SAMPLE_TIMEOUT_S - 6.0),
    ]

    # (b) pass-1 耗尽 per_timeout -> 不发起 pass-2 请求，直接记录超时错误
    timeouts.clear()
    clock_b = iter([0.0, 0.0, 0.0, eval_report.JUDGE_PER_SAMPLE_TIMEOUT_S])
    with monkeypatch.context() as mp:
        mp.setattr(eval_report.time, "monotonic", lambda: next(clock_b))
        skip_report = eval_report.run_eval_judge(
            root,
            proj_dir,
            opts=eval_report.JudgeRunOptions(
                confirm=True, max_samples=1, dual_order=True, http_post=_record_timeout
            ),
        )
    assert len(timeouts) == 1
    assert skip_report["status"] == "failed"
    assert skip_report["position_consistency_rate"] is None
    item = skip_report["results"][0]
    assert item["status"] == "error"
    assert item["position_consistent"] is None
    assert len(item["passes"]) == 2
    assert item["passes"][0]["status"] == "ok"
    assert item["passes"][1]["status"] == "error"
    assert item["passes"][1]["swapped"] is True
    assert "超时" in item["error"]


def test_run_eval_judge_reads_project_yaml_safely_for_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_eval_judge 安全读取 project.yaml 的 model.id，超限/坏文件/缺失/软链均不崩溃。"""
    root, proj_dir = _make_project(tmp_path, count=1)
    _configure_judge(root, model="qwen-max")
    spec_path = proj_dir / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["model"]["id"] = "Qwen/Qwen2.5-7B-Instruct"
    spec_path.write_text(yaml.safe_dump(spec_data, allow_unicode=True), encoding="utf-8")

    def _ok_resp(*_a: Any, **_kw: Any) -> httpx.Response:
        return _openai_resp('{"winner":"B","score_a":2,"score_b":4,"reason":"ok"}')

    warned = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(confirm=True, max_samples=1, http_post=_ok_resp),
    )
    assert warned["self_preference_warning"] is not None
    assert "qwen" in warned["self_preference_warning"]

    # 超出大小上限 -> 静默返回 None
    with monkeypatch.context() as mp:
        mp.setattr(eval_report, "MAX_PROJECT_SPEC_BYTES", 16)
        oversized = eval_report.run_eval_judge(
            root,
            proj_dir,
            opts=eval_report.JudgeRunOptions(confirm=True, max_samples=1, http_post=_ok_resp),
        )
    assert oversized["self_preference_warning"] is None

    # 损坏 YAML -> 静默返回 None
    spec_path.write_text(":\n  - [broken", encoding="utf-8")
    corrupt = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(confirm=True, max_samples=1, http_post=_ok_resp),
    )
    assert corrupt["self_preference_warning"] is None

    # 越界软链 -> 静默返回 None
    outside = tmp_path / "outside.yaml"
    outside.write_text("model:\n  id: Qwen/Qwen2.5-7B-Instruct\n", encoding="utf-8")
    spec_path.unlink()
    spec_path.symlink_to(outside)
    symlinked = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(confirm=True, max_samples=1, http_post=_ok_resp),
    )
    assert symlinked["self_preference_warning"] is None

    # 缺失 project.yaml -> 静默返回 None
    spec_path.unlink()
    missing = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(confirm=True, max_samples=1, http_post=_ok_resp),
    )
    assert missing["self_preference_warning"] is None


def test_single_order_default_preserves_legacy_call_count(tmp_path: Path) -> None:
    """dual_order=False 默认保持每样本仅 1 次 HTTP 调用与原有结果结构。"""
    root, proj_dir = _make_project(tmp_path, count=3)
    _configure_judge(root)
    calls = 0

    def _count_calls(_url: str, **_kwargs: Any) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _openai_resp('{"winner":"A","score_a":4,"score_b":3,"reason":"ok"}')

    report = eval_report.run_eval_judge(
        root,
        proj_dir,
        opts=eval_report.JudgeRunOptions(
            confirm=True, max_samples=3, blind=False, http_post=_count_calls
        ),
    )
    assert calls == 3
    assert report["dual_order"] is False
    assert report["position_consistency_rate"] is None
    assert report["inconsistent_count"] == 0
    assert report["self_preference_warning"] is None
    for item in report["results"]:
        assert "passes" not in item
        assert "position_consistent" not in item


def test_plan_eval_judge_doubles_cost_when_dual_order(tmp_path: Path) -> None:
    """双序预估将调用次数与输入/输出/总 Token 全部翻倍，单序默认不变。"""
    root, proj_dir = _make_project(tmp_path, count=3)
    _configure_judge(root)
    single = eval_report.plan_eval_judge(root, proj_dir, max_samples=3)
    dual = eval_report.plan_eval_judge(root, proj_dir, max_samples=3, dual_order=True)

    assert single["dual_order"] is False
    assert dual["dual_order"] is True
    assert dual["estimated_calls"] == single["estimated_calls"] * 2 == 6
    assert dual["estimated_input_tokens"] == single["estimated_input_tokens"] * 2
    assert dual["estimated_output_tokens"] == single["estimated_output_tokens"] * 2
    assert dual["estimated_total_tokens"] == single["estimated_total_tokens"] * 2
