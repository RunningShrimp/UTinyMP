"""离线教师蒸馏的测试：全部走 httpx.MockTransport，不打真实网络、不用真 key。

覆盖 US-DISTILL-001…006（模块 08）。US-DISTILL-007 在线蒸馏属 M9，不在 v0.1。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from ftflow.core.errors import FtwError
from ftflow.runtime import distill

TEACHER_MODEL = "teacher-model"
JUDGE_MODEL = "judge-model"
KEY_ENV = "TEST_TEACHER_KEY"


# --- 测试脚手架 ---------------------------------------------------------------


def _spec(
    distill_section: dict[str, Any] | None = None, *, default_budget: bool = True
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "apiVersion": "ftflow/v1",
        "kind": "TrainingProject",
        "metadata": {"name": "demo", "version": "0.1.0"},
        "data": {
            "sources": [{"id": "raw", "type": "local", "path": "datasets/source/raw.jsonl"}],
            "pipeline": [{"id": "inspect"}, {"id": "split"}],
        },
        "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct"},
        "training": {"steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}]},
    }
    section = dict(distill_section) if distill_section is not None else {}
    if default_budget and "budget" not in section:
        section["budget"] = {"usd": 100.0}
    if section:
        spec["distill"] = section
    return spec


def _teacher(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "provider": "deepseek",
        "model": TEACHER_MODEL,
        "base_url": "http://teacher.invalid/v1",
        "api_key_env": KEY_ENV,
        "params": {"temperature": 0.7, "max_tokens": 128},
    }
    base.update(overrides)
    return base


def _project(
    root: Path,
    *,
    teacher: dict[str, Any] | None = None,
    distill_section: dict[str, Any] | None = None,
    seeds: list[dict[str, Any]] | None = None,
    default_budget: bool = True,
) -> Path:
    """搭一个最小工程：Spec + 教师 + 提示词 + 种子。"""
    (root / "project.yaml").write_text(
        yaml.safe_dump(
            _spec(distill_section, default_budget=default_budget),
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    prompts = root / "distill" / "prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    (prompts / "default.yaml").write_text(
        yaml.safe_dump(
            {"version": "prompt-v1", "system": "你是教师。", "template": "{input}"},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    tasks = root / "distill" / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    rows = seeds if seeds is not None else [{"id": "s1", "input": "第一个问题"}]
    (tasks / "seeds.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    if teacher is not None:
        (root / "distill" / "teacher.yaml").write_text(
            yaml.safe_dump(teacher, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
    return root


def _teacher_payload(
    *,
    content: str = "最终答案",
    reasoning: str = "先这样想，再那样想",
    finish_reason: str = "stop",
    tokens_in: int = 100,
    tokens_out: int = 200,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-fake",
        "model": TEACHER_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": reasoning,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out},
    }


def _judge_payload(score: float, reason: str = "答案不完整") -> dict[str, Any]:
    return {
        "id": "chatcmpl-judge",
        "model": JUDGE_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"score": score, "reason": reason}, ensure_ascii=False),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
    }


def _install(monkeypatch: pytest.MonkeyPatch, handler: Any) -> list[httpx.Request]:
    """装上假教师传输层，并返回调用记录列表。"""
    calls: list[httpx.Request] = []

    def wrapper(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request, len(calls))

    monkeypatch.setattr(distill, "HTTP_TRANSPORT", httpx.MockTransport(wrapper))
    return calls


def _queue(responses: list[Any]) -> Any:
    """按调用顺序回放：超过长度就重复最后一个。"""

    def handler(request: httpx.Request, attempt: int) -> httpx.Response:
        item = responses[min(attempt - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json=item)

    return handler


def _by_model(teacher: dict[str, Any], judge: dict[str, Any]) -> Any:
    """按请求里的 model 分派：教师与评委各回各的。"""

    def handler(request: httpx.Request, attempt: int) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("model") == JUDGE_MODEL:
            return httpx.Response(200, json=judge)
        return httpx.Response(200, json=teacher)

    return handler


def _rows(project: Path, name: str = "v001.jsonl") -> list[dict[str, Any]]:
    path = project / "distill" / "traces" / name
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _seeds(count: int) -> list[dict[str, Any]]:
    return [{"id": f"s{index}", "input": f"问题 {index}"} for index in range(count)]


# --- US-DISTILL-001 配置教师与预算 ---------------------------------------------


@pytest.mark.parametrize(
    ("provider", "thinking", "price_in", "price_out", "currency"),
    [
        ("deepseek", "full", 0.14, 0.28, "USD"),
        ("qwen", "full", 0.8, 8.0, "CNY"),
        ("qwen", "answer_only", 0.8, 2.0, "CNY"),
        ("openai", "full", 2.5, 10.0, "USD"),
    ],
)
def test_estimate_no_network(
    provider: str,
    thinking: str,
    price_in: float,
    price_out: float,
    currency: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plan 不发任何请求，单价与来源可见。"""
    monkeypatch.setenv(KEY_ENV, "sk-not-a-real-key")
    calls = _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(
        tmp_path,
        teacher=_teacher(provider=provider),
        distill_section={"enabled": True, "thinking": {"capture": True, "mode": thinking}},
    )
    plan = distill.estimate(project, 1200)
    assert calls == []
    assert plan.price_in == price_in
    assert plan.price_out == price_out
    assert plan.currency == currency
    assert plan.samples == 1
    assert plan.tokens_out_per_sample == 1200
    assert plan.price_source
    assert plan.price_verified_on
    assert plan.assumptions


def test_estimate_local_teacher_is_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """本地教师不产生教师账单。"""
    monkeypatch.setenv(KEY_ENV, "x")
    project = _project(tmp_path, teacher=_teacher(provider="vllm", api_key_env=None))
    plan = distill.estimate(project, 1200)
    assert plan.total_cost == 0.0
    assert plan.currency == "USD"


def test_estimate_unknown_provider_asks_for_pricing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """没有内置价格就报错要 pricing:，绝不猜价。"""
    monkeypatch.setenv(KEY_ENV, "x")
    project = _project(tmp_path, teacher=_teacher(provider="mystery"))
    with pytest.raises(FtwError) as exc:
        distill.estimate(project, 1200)
    assert exc.value.code == distill.EXIT_CONFIG == 2
    assert "pricing" in (exc.value.message + (exc.value.hint or ""))


def test_budget_exceeded_gives_three_suggestions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超预算退出码 14，并给出减样本/换便宜教师/降 max_tokens 三条建议。"""
    monkeypatch.setenv(KEY_ENV, "x")
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={
            "enabled": True,
            "tasks": {"path": "distill/tasks/seeds.jsonl", "limit": 10},
            "budget": {"usd": 0.000001, "on_exceed": "stop"},
        },
    )
    with pytest.raises(FtwError) as exc:
        distill.estimate(project, 1200)
    assert exc.value.code == distill.EXIT_BUDGET == 14
    text = exc.value.message + (exc.value.hint or "")
    assert "减样本" in text
    assert "换便宜教师" in text
    assert "降 max_tokens" in text


def test_budget_ask_requests_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """on_exceed=ask 不硬停，改为要人工审批（退出码 6）。"""
    monkeypatch.setenv(KEY_ENV, "x")
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={
            "enabled": True,
            "budget": {"usd": 0.000001, "on_exceed": "ask"},
        },
    )
    with pytest.raises(FtwError) as exc:
        distill.estimate(project, 1200)
    assert exc.value.code == distill.EXIT_APPROVAL == 6
    assert "审批" in exc.value.message


def test_missing_api_key_names_variable_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """只报缺哪个变量名，不打印密钥。"""
    monkeypatch.delenv(KEY_ENV, raising=False)
    project = _project(tmp_path, teacher=_teacher())
    with pytest.raises(FtwError) as exc:
        distill.estimate(project, 1200)
    assert exc.value.code == 2
    assert KEY_ENV in exc.value.message
    assert "sk-" not in exc.value.message


def test_run_without_credentials_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """既没有 key 也没有 fixture 就早失败（退出码 2），不空跑。"""
    monkeypatch.delenv(KEY_ENV, raising=False)
    project = _project(tmp_path, teacher=_teacher(api_key_env=None))
    with pytest.raises(FtwError) as exc:
        distill.run(project, limit=1)
    assert exc.value.code == 2


# --- US-DISTILL-002 单条冒烟 ---------------------------------------------------


def test_run_writes_traces_with_all_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--limit 3 落 3 条 trace，每条含 PRD 要求的字段。"""
    monkeypatch.setenv(KEY_ENV, "sk-test-secret")
    calls = _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={
            "enabled": True,
            "tasks": {"path": "distill/tasks/seeds.jsonl", "limit": 3},
        },
        seeds=_seeds(3),
    )
    summary = distill.run(project, limit=3)
    rows = _rows(project)
    assert len(rows) == 3
    assert summary["done"] == 3
    assert summary["failed"] == 0
    assert len(calls) == 3
    for row in rows:
        for field in distill.TRACE_REQUIRED_FIELDS:
            assert field in row, field
        assert row["trace_source"] == "raw"
        assert row["status"] == "ok"
        assert row["cost"] > 0
        assert row["prompt_version"] == "prompt-v1"
        assert row["params_hash"]
    assert calls[0].headers["Authorization"] == "Bearer sk-test-secret"


def test_secret_never_lands_in_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """密钥只出现在请求头里，不进 trace、报告与缓存。"""
    monkeypatch.setenv(KEY_ENV, "sk-super-secret-value")
    _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(1))
    distill.run(project, limit=1)
    for path in project.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".jsonl", ".yaml"}:
            assert "sk-super-secret-value" not in path.read_text(encoding="utf-8")


def test_empty_reasoning_is_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """教师不返回思考链：标 none、计入降级、不进数据集、退出码 0。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload(reasoning="")]))
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={"enabled": True, "output": {"include_reasoning": True}},
        seeds=_seeds(2),
    )
    summary = distill.run(project, limit=2)
    assert summary["failed"] == 0
    assert summary["degraded"] == 2
    assert all(row["trace_source"] == "none" for row in _rows(project))
    packaged = distill.package_dataset(project, "v001")
    assert packaged["rows"] == 0
    assert packaged["excluded"]["no_reasoning"] == 2


def test_answer_only_mode_has_no_reasoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """answer_only：不请求思考链，所有记录都是 none。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload(reasoning="不该出现的思考")]))
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={"enabled": True, "thinking": {"capture": True, "mode": "answer_only"}},
        seeds=_seeds(1),
    )
    distill.run(project, limit=1)
    assert _rows(project)[0]["trace_source"] == "none"


def test_truncated_trace_marked_and_excluded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """finish_reason=length 标 truncated，默认不入选训练集。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload(finish_reason="length")]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(1))
    summary = distill.run(project, limit=1)
    assert summary["truncated"] == 1
    assert _rows(project)[0]["truncated"] is True
    packaged = distill.package_dataset(project, "v001")
    assert packaged["rows"] == 0
    assert packaged["excluded"]["truncated"] == 1


def test_timeout_retries_then_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超时按 1/4/16 秒退避重试 3 次，失败标 failed 并继续下一条。"""
    monkeypatch.setenv(KEY_ENV, "x")
    sleeps: list[float] = []
    monkeypatch.setattr(distill, "_sleep", lambda seconds: sleeps.append(seconds))
    calls = _install(
        monkeypatch,
        _queue([httpx.ReadTimeout("boom")] * 4 + [_teacher_payload()]),
    )
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(12))
    summary = distill.run(project, limit=12, concurrency=1)
    assert sleeps == [1.0, 4.0, 16.0]
    assert len(calls) == 4 + 11
    assert summary["failed"] == 1
    assert summary["done"] == 11
    failed = [row for row in _rows(project) if row["status"] == "failed"]
    assert len(failed) == 1
    assert "超时" in str(failed[0]["error"])


def test_failure_rate_over_ten_percent_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """失败率超过 10% 中止（退出码 15）。"""
    monkeypatch.setenv(KEY_ENV, "x")
    monkeypatch.setattr(distill, "_sleep", lambda seconds: None)
    _install(monkeypatch, _queue([httpx.ReadTimeout("boom")]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(10))
    with pytest.raises(FtwError) as exc:
        distill.run(project, limit=10, concurrency=1)
    assert exc.value.code == distill.EXIT_TEACHER == 15


# --- US-DISTILL-003 批量合成与断点续跑 -----------------------------------------


def test_cache_hit_makes_no_teacher_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同样的输入重跑：零教师调用、零计费、命中率 100%。"""
    monkeypatch.setenv(KEY_ENV, "x")
    calls = _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(2))
    first = distill.run(project, limit=2)
    assert first["cached"] == 0
    calls.clear()
    second = distill.run(project, limit=2)
    assert calls == []
    assert second["cached"] == 2
    assert second["cache_hit_rate"] == 1.0
    assert second["cost"] == 0.0
    assert all(row["cache_hit"] for row in _rows(project, "v002.jsonl"))


def test_resume_does_not_rebill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """中断后重跑只补未完成的，已完成样本不重复计费。"""
    monkeypatch.setenv(KEY_ENV, "x")
    calls = _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(2))
    distill.run(project, limit=2)
    assert len(calls) == 2
    seeds = project / "distill" / "tasks" / "seeds.jsonl"
    with seeds.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "s3", "input": "问题 3"}, ensure_ascii=False) + "\n")
    calls.clear()
    summary = distill.run(project, limit=3)
    assert len(calls) == 1
    assert summary["cached"] == 2
    assert summary["done"] == 3


def test_rate_limit_long_retry_after_pauses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """429 且 Retry-After 很长：暂停报错（退出码 15），不再发请求。"""
    monkeypatch.setenv(KEY_ENV, "x")
    monkeypatch.setattr(distill, "_sleep", lambda seconds: None)
    limited = httpx.Response(429, headers={"Retry-After": "600"}, json={"error": "slow down"})
    calls = _install(monkeypatch, _queue([limited]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(3))
    with pytest.raises(FtwError) as exc:
        distill.run(project, limit=3, concurrency=1)
    assert exc.value.code == 15
    assert len(calls) == 1


def test_rate_limit_pause_stops_pending_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """暂停后其余样本不再发请求：并发跑也不能空转烧钱（PRD §12）。"""
    monkeypatch.setenv(KEY_ENV, "x")
    monkeypatch.setattr(distill, "_sleep", lambda seconds: None)
    limited = httpx.Response(429, headers={"Retry-After": "600"}, json={"error": "slow down"})
    calls = _install(monkeypatch, _queue([limited]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(6))
    with pytest.raises(FtwError) as exc:
        distill.run(project, limit=6, concurrency=4)
    assert exc.value.code == 15
    # 最多一整波并发（4 个 worker）已经过了闸门检查——发出去的请求撤不回来；
    # 闸门一置位，后续 worker 就该直接放弃。
    assert len(calls) <= 4


def test_rate_limit_short_retry_after_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """429 且 Retry-After 很短：按它等待后重试并成功。"""
    monkeypatch.setenv(KEY_ENV, "x")
    sleeps: list[float] = []
    monkeypatch.setattr(distill, "_sleep", lambda seconds: sleeps.append(seconds))
    limited = httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "slow down"})
    calls = _install(monkeypatch, _queue([limited, _teacher_payload()]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(1))
    summary = distill.run(project, limit=1)
    assert summary["done"] == 1
    assert len(calls) == 2
    assert sleeps == [2.0]


def test_traces_are_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """第二次跑写 v002.jsonl，v001 原样保留。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(1))
    distill.run(project, limit=1)
    first = (project / "distill" / "traces" / "v001.jsonl").read_text(encoding="utf-8")
    distill.run(project, limit=1)
    second_path = project / "distill" / "traces" / "v002.jsonl"
    assert second_path.is_file()
    assert (project / "distill" / "traces" / "v001.jsonl").read_text(encoding="utf-8") == first


def test_status_reports_progress_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """status 只读本地文件，不发网络请求。"""
    monkeypatch.setenv(KEY_ENV, "x")
    calls = _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(2))
    distill.run(project, limit=2)
    calls.clear()
    state = distill.status(project)
    assert calls == []
    assert state["done"] == 2
    assert state["failed"] == 0
    assert state["cached"] == 0
    assert state["spend"] > 0
    assert state["tokens_in"] == 200
    assert state["tokens_out"] == 400
    assert state["trace_file"] == "v001.jsonl"


def test_fixture_mode_runs_without_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """没有 key 时用录制的 fixture 回放，判据相同（PRD §3.1 #7）。"""
    monkeypatch.delenv(KEY_ENV, raising=False)
    fixture = tmp_path / "fixture.jsonl"
    fixture.write_text(
        json.dumps(
            {
                "model": TEACHER_MODEL,
                "content": "回放答案",
                "reasoning_content": "回放思考",
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(distill.FIXTURE_ENV, str(fixture))
    calls = _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(
        tmp_path, teacher=_teacher(api_key_env=None), seeds=_seeds(1)
    )
    plan = distill.estimate(project, 1200)
    assert plan.samples == 1
    summary = distill.run(project, limit=1)
    assert calls == []
    assert summary["done"] == 1
    assert _rows(project)[0]["content"] == "回放答案"


# --- US-DISTILL-004 思考链捕获与降级 -------------------------------------------


def test_summary_only_reasoning_is_marked_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """只拿到摘要时 trace_source=summary。"""
    monkeypatch.setenv(KEY_ENV, "x")
    payload = _teacher_payload()
    payload["choices"][0]["message"].pop("reasoning_content")
    payload["choices"][0]["message"]["reasoning_summary"] = "推理摘要"
    _install(monkeypatch, _queue([payload]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(1))
    distill.run(project, limit=1)
    assert _rows(project)[0]["trace_source"] == "summary"


# --- US-DISTILL-005 质量闸门 ---------------------------------------------------


def test_judge_same_model_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """judge 与 teacher 同模型：拒绝启用（退出码 2）。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": TEACHER_MODEL}},
        },
    )
    with pytest.raises(FtwError) as exc:
        distill.run(project, limit=1)
    assert exc.value.code == 2
    assert TEACHER_MODEL in exc.value.message


def test_quality_gate_below_min_pass_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """通过率低于门槛：退出码 5，报告按拒绝原因分组。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _by_model(_teacher_payload(), _judge_payload(0.2)))
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={
            "enabled": True,
            "verify": {
                "judge": {
                    "enabled": True,
                    "model": JUDGE_MODEL,
                    "threshold": 0.8,
                    "min_pass_rate": 0.7,
                }
            },
        },
        seeds=_seeds(2),
    )
    with pytest.raises(FtwError) as exc:
        distill.run(project, limit=2, concurrency=1)
    assert exc.value.code == distill.EXIT_QUALITY == 5
    report = json.loads((project / "reports" / "distill.json").read_text(encoding="utf-8"))
    assert report["rejected"]["judge_low_score"] == 2
    assert report["pass_rate"] == 0.0
    assert "judge_low_score" in distill.render_report(project)


def test_judge_pass_keeps_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """评委给高分：verdict=pass，样本进数据集。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _by_model(_teacher_payload(), _judge_payload(0.95, "没问题")))
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    distill.run(project, limit=1)
    row = _rows(project)[0]
    assert row["verdict"] == "pass"
    assert row["judge"]["score"] == 0.95
    assert row["judge"]["reason"] == "没问题"


def test_executable_verdict_records_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """种子自带校验命令：verdict 与证据都落盘。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload()]))
    seeds = [
        {
            "id": "s1",
            "input": "问题 1",
            "verify": {"command": ["python3", "-c", "print('checked')"]},
        }
    ]
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={"enabled": True, "verify": {"executable": {"enabled": True}}},
        seeds=seeds,
    )
    distill.run(project, limit=1)
    row = _rows(project)[0]
    assert row["verdict"] == "pass"
    assert "checked" in row["evidence"]


def test_failing_executable_does_not_crash_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """校验命令失败只记 verdict=fail，不炸未预期异常；质量门据此中止（退出码 5）。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload()]))
    seeds = [
        {
            "id": "s1",
            "input": "问题 1",
            "verify": {"command": ["python3", "-c", "raise SystemExit(3)"]},
        }
    ]
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={"enabled": True, "verify": {"executable": {"enabled": True}}},
        seeds=seeds,
    )
    with pytest.raises(FtwError) as exc:
        distill.run(project, limit=1)
    assert exc.value.code == distill.EXIT_QUALITY == 5
    assert _rows(project)[0]["verdict"] == "fail"
    assert _rows(project)[0]["status"] == "ok"


def test_near_duplicates_are_removed_and_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """近重复样本被剔除，报告给出重复率与删除条数。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload()]))
    seeds = [
        {"id": "s1", "input": "把这句话改写得更简洁一些"},
        {"id": "s2", "input": "把这句话改写得更简洁一些"},
    ]
    project = _project(tmp_path, teacher=_teacher(), seeds=seeds)
    distill.run(project, limit=2, concurrency=1)
    packaged = distill.package_dataset(project, "v001")
    assert packaged["rows"] == 1
    assert packaged["excluded"]["duplicate"] == 1


# --- US-DISTILL-006 入库与入训 -------------------------------------------------


def test_package_dataset_writes_chat_jsonl_and_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """打包产物是 chat schema，assistant 带 reasoning_content，并记来源。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={"enabled": True, "output": {"include_reasoning": True}},
        seeds=_seeds(2),
    )
    distill.run(project, limit=2, concurrency=1)
    result = distill.package_dataset(project, "v001")
    out = project / "datasets" / "processed" / "v001"
    rows = [
        json.loads(line)
        for line in (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert result["rows"] == 2
    assert rows[0]["messages"][0]["role"] == "user"
    assert rows[0]["messages"][1]["role"] == "assistant"
    assert rows[0]["messages"][1]["reasoning_content"] == "先这样想，再那样想"
    meta = yaml.safe_load((out / "dataset.yaml").read_text(encoding="utf-8"))
    assert meta["version"] == "v001"
    assert meta["schema"] == "chat"
    assert meta["rows"] == 2
    assert meta["input_hash"]
    assert meta["source"]["teacher_model"] == TEACHER_MODEL
    assert meta["source"]["trace_file"] == "distill/traces/v001.jsonl"
    assert meta["source"]["params_hash"]
    assert meta["source"]["prompt_version"] == "prompt-v1"
    report = json.loads((project / "reports" / "distill.json").read_text(encoding="utf-8"))
    assert report["excluded_total"] == 0
    assert report["dataset_version"] == "v001"


def test_package_dataset_normalizes_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """版本号 001 与 v001 都认。"""
    monkeypatch.setenv(KEY_ENV, "x")
    _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(1))
    distill.run(project, limit=1)
    result = distill.package_dataset(project, "001")
    assert result["version"] == "v001"
    assert (project / "datasets" / "processed" / "v001" / "dataset.jsonl").is_file()


def test_anthropic_provider_uses_messages_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anthropic 兼容端点走 /v1/messages，thinking 块进 reasoning_content。"""
    monkeypatch.setenv(KEY_ENV, "sk-anthropic")
    calls = _install(
        monkeypatch,
        _queue(
            [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "先算再答", "signature": "sig"},
                        {"type": "text", "text": "最终答案"},
                    ],
                    "usage": {"input_tokens": 120, "output_tokens": 80},
                    "stop_reason": "end_turn",
                }
            ]
        ),
    )
    project = _project(
        tmp_path,
        teacher={
            **_teacher(provider="anthropic", base_url="https://api.example.com/anthropic"),
            "pricing": {
                "input_per_million": 0.0,
                "output_per_million": 0.0,
                "currency": "CNY",
                "source": "测试",
                "verified_on": "2026-11-05",
            },
        },
        distill_section={
            "enabled": True,
            "tasks": {"path": "distill/tasks/seeds.jsonl", "limit": 1},
        },
        seeds=_seeds(1),
    )
    summary = distill.run(project, limit=1)
    assert summary["done"] == 1
    row = _rows(project)[0]
    assert row["content"] == "最终答案"
    assert row["reasoning_content"] == "先算再答"
    assert row["trace_source"] == "raw"
    assert row["tokens_in"] == 120
    assert row["tokens_out"] == 80
    request = calls[0]
    assert str(request.url).endswith("/anthropic/v1/messages")
    assert request.headers["x-api-key"] == "sk-anthropic"
    assert request.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(request.content)
    assert body["system"] == "你是教师。"
    assert body["thinking"] == {"type": "enabled"}


def test_build_to_training_writes_sharegpt_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build --to-training 写 datasets/validated 三个分片与 tags（US-DISTILL-006）。"""
    monkeypatch.setenv(KEY_ENV, "sk-test-secret")
    _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={
            "enabled": True,
            "tasks": {"path": "distill/tasks/seeds.jsonl", "limit": 12},
        },
        seeds=_seeds(12),
    )
    distill.run(project, limit=12)
    result = distill.package_dataset(project, "v001", to_training=True)
    training = result["training"]
    assert training["splits"] == {"train": 10, "valid": 1, "test": 1}
    validated = project / "datasets" / "validated"
    row = json.loads((validated / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["messages"][1]["content"].startswith("<think>先这样想，再那样想</think>")
    info = json.loads((validated / "dataset_info.json").read_text(encoding="utf-8"))
    assert info["train"]["tags"]["role_tag"] == "role"
    assert info["train"]["file_name"] == "train.jsonl"
    meta = yaml.safe_load((validated / "dataset.yaml").read_text(encoding="utf-8"))
    assert meta["source"] == "distill"
    assert meta["rows"] == {"train": 10, "valid": 1, "test": 1}
    assert set(meta["hashes"]) == {"train", "valid", "test"}


def test_executable_verify_strips_secrets_from_subprocess_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-09：可执行校验子进程走最小白名单环境，绝不透传教师密钥或其它 SECRET/TOKEN。"""
    monkeypatch.setenv(KEY_ENV, "sk-must-not-leak")
    monkeypatch.setenv("EXTRA_API_TOKEN", "tok-must-not-leak")
    monkeypatch.setenv("MY_SECRET", "sec-must-not-leak")
    _install(monkeypatch, _queue([_teacher_payload(content="ans-ok")]))
    script = (
        "import json, os; "
        "keys = sorted(os.environ); "
        "assert 'TEST_TEACHER_KEY' not in keys; "
        "assert 'EXTRA_API_TOKEN' not in keys; "
        "assert 'MY_SECRET' not in keys; "
        "assert os.environ['FTFLOW_DISTILL_OUTPUT'] == 'ans-ok'; "
        "assert os.environ['FTFLOW_DISTILL_INPUT'] == '问题 1'; "
        "print('env-clean')"
    )
    seeds = [{"id": "s1", "input": "问题 1", "verify": {"command": ["python3", "-c", script]}}]
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={"enabled": True, "verify": {"executable": {"enabled": True}}},
        seeds=seeds,
    )
    distill.run(project, limit=1)
    row = _rows(project)[0]
    assert row["verdict"] == "pass"
    assert "env-clean" in row["evidence"]


def test_paid_teacher_without_budget_requires_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-12 / R4：付费云端教师无预算上限须显式审批（code=6）；本地教师与 fixture 豁免。"""
    monkeypatch.setenv(KEY_ENV, "sk-paid")
    _install(monkeypatch, _queue([_teacher_payload()]))
    paid_dir = tmp_path / "paid"
    paid_dir.mkdir()
    project = _project(paid_dir, teacher=_teacher(), seeds=_seeds(1), default_budget=False)

    with pytest.raises(FtwError) as caught:
        distill.run(project, limit=1)
    assert caught.value.code == distill.EXIT_APPROVAL == 6

    approved = distill.run(project, limit=1, approve=True)
    assert approved["done"] == 1

    local_dir = tmp_path / "local"
    local_dir.mkdir()
    local_project = _project(
        local_dir,
        teacher=_teacher(provider="vllm", api_key_env=None),
        seeds=_seeds(1),
        default_budget=False,
    )
    assert distill.run(local_project, limit=1)["done"] == 1


def test_run_closes_owned_client_and_keeps_injected_client_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run() 自己创建的 httpx.Client 退出时必关闭；外部注入的 client 不由 run() 关闭。"""
    monkeypatch.setenv(KEY_ENV, "sk-close-check")
    closed: list[str] = []

    class _TrackingClient:
        def __init__(self, label: str) -> None:
            self.label = label

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> Any:
            return httpx.Response(200, json=_teacher_payload())

        def close(self) -> None:
            closed.append(self.label)

    monkeypatch.setattr(distill, "_build_client", lambda cfg: _TrackingClient("owned"))
    p1 = tmp_path / "p1"
    p1.mkdir()
    _project(p1, teacher=_teacher(), seeds=_seeds(1))
    distill.run(p1, limit=1)
    assert closed == ["owned"]

    closed.clear()
    p2 = tmp_path / "p2"
    p2.mkdir()
    _project(p2, teacher=_teacher(), seeds=_seeds(1))
    injected = _TrackingClient("injected")
    distill.run(p2, limit=1, client=injected)
    assert closed == []


def test_write_training_split_backs_up_and_rolls_back_on_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """写入 validated 前备份旧分片；若写入后分片间有重叠则抛错并完整回滚。"""
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(1))
    validated = project / "datasets" / "validated"
    validated.mkdir(parents=True, exist_ok=True)
    old_train = (
        '{"messages": [{"role": "user", "content": "旧数据"},'
        ' {"role": "assistant", "content": "旧答"}]}\n'
    )
    (validated / "train.jsonl").write_text(old_train, encoding="utf-8")

    # 3 条样本：train=[r0], valid=[r1], test=[r2]；r0 与 r2 经 NFKC/零宽归一后完全重叠
    overlapping_rows = [
        {"input": "退款\u200b怎么处理", "content": "a1", "reasoning_content": "r1"},
        {"input": "发货要多久", "content": "a2", "reasoning_content": "r2"},
        {"input": "退款怎么处理", "content": "a3", "reasoning_content": "r3"},
    ]
    with pytest.raises(FtwError) as caught:
        distill._write_training_split(project, overlapping_rows)
    assert caught.value.code == 11
    # 回滚恢复旧 train.jsonl，且备份目录保留了旧副本
    assert (validated / "train.jsonl").read_text(encoding="utf-8") == old_train
    backups = list(validated.glob(".backup-*"))
    assert len(backups) == 1
    assert (backups[0] / "train.jsonl").read_text(encoding="utf-8") == old_train
    assert not (validated / "dataset.yaml").exists()


def test_distill_teacher_and_judge_isolated_and_scrubbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """教师与评委认证/协议独立隔离；错误串脱敏；repr 不泄密；可执行白名单不变。"""
    from ftflow.core import settings
    from ftflow.core.workspace import init_workspace

    teacher_key = "sk-teacher-only-12345678"
    judge_key = "sk-judge-only-87654321"
    monkeypatch.setenv(KEY_ENV, teacher_key)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    # 1) 可执行校验环境变量白名单严格不含任何密钥类变量。
    assert set(distill.EXECUTABLE_ENV_WHITELIST) == {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "HOME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "SYSTEMROOT",
        "WINDIR",
        "PATHEXT",
    }

    # 2) 工作区设置中心配置 Anthropic 评委 + 独立密钥；VerifyConfig repr 不泄漏。
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    settings.update_settings(
        ws,
        settings.SettingsPatch(
            eval_judge=settings.LlmSlotPatch(
                provider="anthropic",
                base_url="http://judge-anth.invalid",
                model=JUDGE_MODEL,
                api_key=judge_key,
            )
        ),
    )
    project = ws / "projects" / "demo"
    project.mkdir(parents=True)
    _project(
        project,
        teacher=_teacher(),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    cfg = distill.load_teacher(project)
    assert judge_key not in repr(cfg.verify)
    assert judge_key not in repr(cfg)

    seen_requests: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request, _index: int) -> httpx.Response:
        seen_requests.append((str(request.url), {k.lower(): v for k, v in request.headers.items()}))
        if request.url.path == "/v1/messages":
            return httpx.Response(
                200,
                json={"content": [{"type": "text", "text": '{"score": 0.9, "reason": "通过"}'}]},
            )
        return httpx.Response(200, json=_teacher_payload())

    _install(monkeypatch, handler)
    distill.run(project, limit=1)
    assert len(seen_requests) == 2
    teacher_url, teacher_hdrs = seen_requests[0]
    judge_url, judge_hdrs = seen_requests[1]
    assert teacher_url == "http://teacher.invalid/v1/chat/completions"
    assert teacher_hdrs.get("authorization") == f"Bearer {teacher_key}"
    assert judge_url == "http://judge-anth.invalid/v1/messages"
    assert judge_hdrs.get("x-api-key") == judge_key
    assert judge_hdrs.get("anthropic-version") == "2023-06-01"
    assert "authorization" not in judge_hdrs

    # 3) 未鉴权本地评委与大小写不敏感头守卫均不得泄漏教师密钥。
    local_ws = tmp_path / "ws_local"
    init_workspace(local_ws, "ws_local")
    local_proj = local_ws / "projects" / "demo"
    local_proj.mkdir(parents=True)
    _project(
        local_proj,
        teacher=_teacher(judge={"base_url": "http://127.0.0.1:11434/v1"}),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    local_seen: list[dict[str, str]] = []

    def local_handler(request: httpx.Request, _index: int) -> httpx.Response:
        local_seen.append({k.lower(): v for k, v in request.headers.items()})
        if "127.0.0.1" in str(request.url):
            return httpx.Response(
                400, text=f"bad judge key {teacher_key} Bearer {judge_key}"
            )
        return httpx.Response(200, json=_teacher_payload())

    _install(monkeypatch, local_handler)
    with pytest.raises(FtwError) as qexc:
        distill.run(local_proj, limit=1)
    assert qexc.value.code == distill.EXIT_QUALITY
    assert "authorization" not in local_seen[1]
    assert "x-api-key" not in local_seen[1]
    row = _rows(local_proj)[0]
    assert teacher_key not in row["judge"]["reason"]
    assert judge_key not in row["judge"]["reason"]

    # 4) 小写 authorization 头阻止 _post_json 追加教师 Authorization；超时与网络错误亦脱敏。
    lower_seen: list[dict[str, str]] = []

    def lower_handler(request: httpx.Request) -> httpx.Response:
        lower_seen.append({k.lower(): v for k, v in request.headers.items()})
        return httpx.Response(200, json={})

    dummy_cfg = distill.load_teacher(local_proj)
    dummy_ctx = distill.RunContext(
        project_dir=local_proj,
        cfg=dummy_cfg,
        prompt=distill._load_prompt(local_proj),
        trace_path=local_proj / "t.jsonl",
        fixture=None,
        client=httpx.Client(transport=httpx.MockTransport(lower_handler)),
    )
    distill._post_json(
        dummy_ctx,
        {"ok": True},
        url="http://other.invalid/v1/chat/completions",
        headers_extra={"authorization": f"Bearer {judge_key}"},
    )
    assert lower_seen[0]["authorization"] == f"Bearer {judge_key}"

    monkeypatch.setattr(distill, "_sleep", lambda _s: None)

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timeout leaking {teacher_key}")

    def net_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"connect fail Bearer {judge_key}")

    for err_handler, leaked in ((timeout_handler, teacher_key), (net_handler, judge_key)):
        err_ctx = distill.RunContext(
            project_dir=local_proj,
            cfg=dummy_cfg,
            prompt=distill._load_prompt(local_proj),
            trace_path=local_proj / "t.jsonl",
            fixture=None,
            client=httpx.Client(transport=httpx.MockTransport(err_handler)),
        )
        outcome = distill._post_json(err_ctx, {"ok": True})
        assert outcome.body is None
        assert leaked not in (outcome.error or "")


def test_distill_secret_scope_fail_closed_and_parse_judge_scrub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """跨主机、ws_base 为空、provider 不匹配、显式 api_key_env 均 fail-closed；评委回显脱敏。"""
    from ftflow.core import settings
    from ftflow.core.workspace import init_workspace

    ws_teacher_key = "sk-ws-teacher-11112222"
    ws_judge_key = "sk-ws-judge-33334444"
    monkeypatch.delenv("UNSET_TEACHER_VAR", raising=False)

    # 1) ws_judge base_url 为空 + 显式本地 judge URL → 不泄漏 eval_judge_api_key。
    ws1 = tmp_path / "ws1"
    init_workspace(ws1, "ws1")
    settings.update_settings(
        ws1,
        settings.SettingsPatch(
            distill_teacher=settings.LlmSlotPatch(
                provider="deepseek",
                base_url="http://teacher.invalid/v1",
                model=TEACHER_MODEL,
                api_key=ws_teacher_key,
            ),
            eval_judge=settings.LlmSlotPatch(api_key=ws_judge_key),
        ),
    )
    proj1 = ws1 / "projects" / "demo"
    proj1.mkdir(parents=True)
    teacher_no_env = _teacher(judge={"base_url": "http://127.0.0.1:11434/v1"})
    teacher_no_env.pop("api_key_env", None)
    _project(
        proj1,
        teacher=teacher_no_env,
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    cfg1 = distill.load_teacher(proj1)
    assert cfg1.verify.judge_secret_key is None
    assert cfg1.secret_key == ws_teacher_key

    # 2) judge_base_url 为空时不向教师 base_url 发送 eval_judge_api_key。
    proj2 = ws1 / "projects" / "demo2"
    proj2.mkdir(parents=True)
    _project(
        proj2,
        teacher=_teacher(api_key_env=None),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    cfg2 = distill.load_teacher(proj2)
    assert cfg2.verify.judge_secret_key is None

    # 3) Anthropic 评委缺 judge_base_url 时不回退到 Anthropic 教师 base_url。
    proj3 = ws1 / "projects" / "demo3"
    proj3.mkdir(parents=True)
    _project(
        proj3,
        teacher=_teacher(
            provider="anthropic",
            base_url="http://anth-teacher.invalid",
            api_key_env=None,
            pricing={
                "input_per_million": 1.0,
                "output_per_million": 1.0,
                "currency": "USD",
                "source": "test",
                "verified_on": "2026-12-26",
            },
            judge={"provider": "anthropic"},
        ),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    cfg3 = distill.load_teacher(proj3)
    ctx3 = distill.RunContext(
        project_dir=proj3,
        cfg=cfg3,
        prompt=distill._load_prompt(proj3),
        trace_path=proj3 / "t.jsonl",
        fixture=None,
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: (_ for _ in ()).throw(AssertionError("should not call teacher URL"))
            )
        ),
    )
    res3 = distill._judge_trace(ctx3, {"input": "q", "content": "a"})
    assert res3["score"] == 0.0 and "base_url" in res3["reason"]

    # 4) 同 URL 但 override provider 与 ws_judge provider 不一致 → 拒绝携带 ws_judge_key。
    ws4 = tmp_path / "ws4"
    init_workspace(ws4, "ws4")
    settings.update_settings(
        ws4,
        settings.SettingsPatch(
            eval_judge=settings.LlmSlotPatch(
                provider="anthropic",
                base_url="http://same-host.invalid",
                model=JUDGE_MODEL,
                api_key=ws_judge_key,
            )
        ),
    )
    proj4 = ws4 / "projects" / "demo"
    proj4.mkdir(parents=True)
    _project(
        proj4,
        teacher=_teacher(
            api_key_env="UNSET_TEACHER_VAR",
            judge={"provider": "openai", "base_url": "http://same-host.invalid"},
        ),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    cfg4 = distill.load_teacher(proj4)
    assert cfg4.verify.judge_secret_key is None

    # 5) 显式 api_key_env 未设置时绝不回退工作区 distill_teacher_api_key。
    settings.update_settings(
        ws4,
        settings.SettingsPatch(
            distill_teacher=settings.LlmSlotPatch(
                provider="deepseek",
                base_url="http://teacher.invalid/v1",
                model=TEACHER_MODEL,
                api_key=ws_teacher_key,
            )
        ),
    )
    cfg5 = distill.load_teacher(proj4)
    assert cfg5.secret_key is None
    with pytest.raises(FtwError) as exc:
        distill._check_api_key(cfg5)
    assert exc.value.code == 2

    # 6) _parse_judge 非 JSON 回显与 JSON reason 强制脱敏。
    parsed_bad = distill._parse_judge(
        f"not json Bearer {ws_teacher_key} hf_AbCdEf1234567890",
        scrub_fn=lambda text: distill._scrub_error(ctx3, text),
    )
    assert ws_teacher_key not in parsed_bad["reason"]
    assert "hf_AbCdEf1234567890" not in parsed_bad["reason"]


