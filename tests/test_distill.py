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


@pytest.fixture(autouse=True)
def _stub_public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """离线测试默认把占位域名解析到公开示例 IP，避免依赖外网或弱化 fail-closed 校验。"""
    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )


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
        distill_section={
            "enabled": True,
            "thinking": {"capture": True, "mode": thinking},
            "budget": {"limit": 100.0, "currency": currency},
        },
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
            "budget": {"limit": 100.0, "currency": "CNY"},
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
    topics = (
        "订单如何申请退货",
        "忘记登录密码怎么办",
        "电子发票在哪里下载",
        "配送延迟怎么申请补偿",
        "会员积分多久过期",
        "如何修改收货地址",
        "支付失败扣款未到账",
        "优惠券为什么无法叠加",
        "企业采购如何对公转账",
        "商品破损怎么理赔",
        "如何注销账号并清理数据",
        "人工客服工作时间是几点",
    )
    seeds = [{"id": f"s{index}", "input": topic} for index, topic in enumerate(topics)]
    payloads = [
        _teacher_payload(
            content=f"最终答案 {index}",
            reasoning=f"先这样想，再那样想（步骤 {index}）",
        )
        for index in range(12)
    ]
    _install(monkeypatch, _queue(payloads))
    project = _project(
        tmp_path,
        teacher=_teacher(),
        distill_section={
            "enabled": True,
            "tasks": {"path": "distill/tasks/seeds.jsonl", "limit": 12},
        },
        seeds=seeds,
    )
    distill.run(project, limit=12)
    result = distill.package_dataset(project, "v001", to_training=True)
    training = result["training"]
    assert training["splits"] == {"train": 10, "valid": 1, "test": 1}
    validated = project / "datasets" / "validated"
    row = json.loads((validated / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["messages"][1]["content"].startswith("<think>先这样想，再那样想（步骤 ")
    assert "</think>\n最终答案 " in row["messages"][1]["content"]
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

    from contextlib import nullcontext

    class _TrackingClient:
        def __init__(self, label: str) -> None:
            self.label = label

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> Any:
            return httpx.Response(200, json=_teacher_payload())

        def stream(
            self,
            _method: str,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, Any],
            timeout: float,
            follow_redirects: bool,
        ) -> Any:
            assert follow_redirects is False
            return nullcontext(self.post(url, headers=headers, json=json))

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
        teacher=_teacher(
            judge={"provider": "ollama", "base_url": "http://127.0.0.1:11434/v1"}
        ),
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
    teacher_no_env = _teacher(judge={"base_url": "http://judge.invalid/v1"})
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


# --- M2-A Task 2: 币种隔离、诚实定价、Judge 计费/缓存/隔离、A4 与防误重试 -----------


def test_mixed_currency_budget_fails_closed_and_cny_limit_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """qwen(CNY) 对 USD 预算 fail-closed 退 2；对 CNY limit 通过且分桶统计。"""
    monkeypatch.setenv(KEY_ENV, "sk-cny-test")
    p_bad = tmp_path / "bad"
    p_bad.mkdir()
    _project(
        p_bad,
        teacher=_teacher(provider="qwen"),
        distill_section={"enabled": True, "budget": {"usd": 10.0}},
    )
    with pytest.raises(FtwError) as exc:
        distill.estimate(p_bad, 1000)
    assert exc.value.code == distill.EXIT_CONFIG == 2
    assert "CNY" in exc.value.message and "USD" in exc.value.message

    p_ok = tmp_path / "ok"
    p_ok.mkdir()
    _project(
        p_ok,
        teacher=_teacher(provider="qwen"),
        distill_section={"enabled": True, "budget": {"limit": 50.0, "currency": "CNY"}},
    )
    plan = distill.estimate(p_ok, 1000)
    assert plan.currency == "CNY"
    assert plan.total_cost is not None and plan.total_cost > 0
    assert list(plan.costs_by_currency) == ["CNY"]
    assert plan.costs_by_currency["CNY"] == plan.total_cost


def test_spec_budget_pricing_overrides_builtin_price_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """project.yaml distill.budget.pricing 经 load_teacher 透传覆盖 PRICE_TABLE。"""
    monkeypatch.setenv(KEY_ENV, "sk-spec-price")
    project = _project(
        tmp_path,
        teacher=_teacher(provider="mystery-gw", base_url="https://gw.example.com/v1"),
        distill_section={
            "enabled": True,
            "budget": {
                "limit": 20.0,
                "currency": "CNY",
                "pricing": {
                    "input_per_million": 1.5,
                    "output_per_million": 3.0,
                    "currency": "CNY",
                    "source": "contract-2026",
                    "verified_on": "2026-12-27",
                },
            },
        },
    )
    plan = distill.estimate(project, 1000)
    assert plan.price_in == 1.5
    assert plan.price_out == 3.0
    assert plan.currency == "CNY"
    assert plan.price_source == "contract-2026"
    assert plan.price_verified_on == "2026-12-27"
    assert plan.unpriced is False


def test_mixed_traces_and_cli_formatting_never_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """MIXED 跨币种 trace 返回 spend=None/MIXED，且 logger/report/distill_cli/main 零 TypeError。"""
    import argparse
    import logging

    from ftflow.cli import main as cli_main
    from ftflow.runtime import distill_cli

    monkeypatch.setenv(KEY_ENV, "sk-mixed")
    project = _project(
        tmp_path,
        teacher=_teacher(
            provider="deepseek",
            judge={
                "provider": "qwen",
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            },
        ),
        distill_section={
            "enabled": True,
            "budget": {"tokens": 100_000},
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )

    def handler(request: httpx.Request, _idx: int) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("model") == JUDGE_MODEL:
            return httpx.Response(200, json=_judge_payload(0.95, "ok"))
        return httpx.Response(200, json=_teacher_payload())

    _install(monkeypatch, handler)
    caplog.set_level(logging.INFO, logger="ftflow.distill")
    summary = distill.run(project, limit=1)
    assert summary["currency"] == "MIXED"
    assert summary["cost"] is None
    assert set(summary["costs_by_currency"]) == {"USD", "CNY"}
    assert "None MIXED" not in caplog.text
    assert "USD" in caplog.text and "CNY" in caplog.text

    # status() 对混合 USD/CNY trace 文件返回 None 与 MIXED
    mixed_proj = tmp_path / "mixed_status"
    mixed_proj.mkdir()
    _project(mixed_proj, teacher=_teacher())
    traces_dir = mixed_proj / "distill" / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "id": "a", "status": "ok", "cost": 0.1, "currency": "USD",
            "tokens_in": 10, "tokens_out": 5,
        },
        {
            "id": "b", "status": "ok", "cost": 0.5, "currency": "CNY",
            "tokens_in": 10, "tokens_out": 5,
        },
        {
            "id": "c", "status": "failed", "cost": 0.0, "currency": None,
            "tokens_in": 0, "tokens_out": 0,
        },
    ]
    (traces_dir / "v001.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    st = distill.status(mixed_proj)
    assert st["currency"] == "MIXED"
    assert st["spend"] is None
    assert st["costs_by_currency"] == {"USD": 0.1, "CNY": 0.5}

    report_md = distill.render_report(project)
    assert "None MIXED" not in report_md
    assert "USD" in report_md and "CNY" in report_md

    # distill_cli 正常格式化 MIXED/None 金额
    monkeypatch.setattr(distill, "run_with_progress", lambda _p, _o: summary)
    assert distill_cli.main([str(project)]) == 0
    cli_out = capsys.readouterr().out
    assert "None MIXED" not in cli_out
    assert "USD" in cli_out and "CNY" in cli_out

    # cli/main.py plan/run/status 分支：:1531 单价显示教师自身币种 USD，非 MIXED
    monkeypatch.setattr(cli_main, "_project_dir", lambda _name: project)
    plan_args = argparse.Namespace(
        distill_command="plan", name="demo", tokens_per_sample=100, as_json=False
    )
    assert cli_main._cmd_distill(plan_args) == 0
    plan_out = capsys.readouterr().out
    assert "（USD）" in plan_out
    assert "（MIXED）" not in plan_out
    assert "None MIXED" not in plan_out

    run_args = argparse.Namespace(
        distill_command="run",
        name="demo",
        fixture=None,
        limit=1,
        concurrency=1,
        approve=False,
        as_json=False,
    )
    monkeypatch.setattr(distill, "run", lambda *_a, **_kw: summary)
    assert cli_main._cmd_distill(run_args) == 0
    run_out = capsys.readouterr().out
    assert "None MIXED" not in run_out
    assert "USD" in run_out and "CNY" in run_out

    status_args = argparse.Namespace(distill_command="status", name="demo", as_json=False)
    monkeypatch.setattr(distill, "status", lambda _p: st)
    assert cli_main._cmd_distill(status_args) == 0
    status_out = capsys.readouterr().out
    assert "None MIXED" not in status_out
    assert "USD" in status_out and "CNY" in status_out


def test_token_only_unpriced_teacher_requires_approval_and_not_mixed_with_cny_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """token_only 教师 currency=None：单独为 UNPRICED 须审批；配 CNY 评委不误标 MIXED。"""
    monkeypatch.setenv(KEY_ENV, "sk-tok-only")
    p_solo = tmp_path / "solo"
    p_solo.mkdir()
    _project(
        p_solo,
        teacher=_teacher(provider="anthropic", base_url="https://api.example.com"),
        distill_section={
            "enabled": True,
            "budget": {"token_only": True, "tokens": 50_000},
        },
        seeds=_seeds(1),
    )
    plan_solo = distill.estimate(p_solo, 500)
    assert plan_solo.unpriced is True
    assert plan_solo.currency == "UNPRICED"
    assert plan_solo.total_cost is None
    assert "teacher:anthropic" in plan_solo.unpriced_currencies
    assert plan_solo.costs_by_currency == {}

    with pytest.raises(FtwError) as exc:
        distill.run(p_solo, limit=1)
    assert exc.value.code == distill.EXIT_APPROVAL == 6

    # 配 CNY 评委时不误判为 MIXED；unit price 显示 "未核价"
    import argparse

    from ftflow.cli import main as cli_main

    p_combo = tmp_path / "combo"
    p_combo.mkdir()
    _project(
        p_combo,
        teacher=_teacher(
            provider="anthropic",
            base_url="https://api.example.com",
            judge={
                "provider": "qwen",
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            },
        ),
        distill_section={
            "enabled": True,
            "budget": {"token_only": True, "tokens": 50_000},
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    plan_combo = distill.estimate(p_combo, 500)
    assert plan_combo.currency == "CNY"
    assert plan_combo.total_cost is not None
    assert list(plan_combo.costs_by_currency) == ["CNY"]
    assert "teacher:anthropic" in plan_combo.unpriced_currencies

    # 跑一次（approve=True）确认缓存与 trace 不造假桶
    def anth_handler(request: httpx.Request, _idx: int) -> httpx.Response:
        if request.url.path.endswith("/v1/messages"):
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "想"},
                        {"type": "text", "text": "答"},
                    ],
                    "usage": {"input_tokens": 20, "output_tokens": 30},
                    "stop_reason": "end_turn",
                },
            )
        return httpx.Response(200, json=_judge_payload(0.9, "pass"))

    _install(monkeypatch, anth_handler)
    res = distill.run(p_combo, limit=1, approve=True)
    assert res["currency"] == "CNY"
    assert list(res["costs_by_currency"]) == ["CNY"]
    assert res["has_unpriced"] is True
    assert res["judge_tokens_in"] == 50
    assert res["judge_tokens_out"] == 20
    row = _rows(p_combo)[0]
    assert row["currency"] is None
    assert row["judge"]["currency"] == "CNY"

    # CLI plan 单价币种显示 未核价 而非 CNY
    captured: list[str] = []
    monkeypatch.setattr(cli_main, "_project_dir", lambda _name: p_combo)
    monkeypatch.setattr(
        cli_main, "_emit", lambda *_a, **kw: captured.extend(kw.get("lines", []))
    )
    cli_main._cmd_distill(
        argparse.Namespace(
            distill_command="plan", name="demo", tokens_per_sample=500, as_json=False
        )
    )
    assert any("（未核价）" in line for line in captured)


def test_judge_cost_budget_cache_hit_and_fingerprint_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Judge 计费/per-sample 预算/隔离 judge_cfg/缓存不双计/指纹变化回写。"""
    monkeypatch.setenv(KEY_ENV, "sk-judge-cost")
    project = _project(
        tmp_path,
        teacher=_teacher(
            provider="deepseek",
            params={"temperature": 0.7, "max_tokens": 128},
            judge={
                "provider": "openai",
                "base_url": "https://api.openai.com/v1",
                "pricing": {
                    "input_per_million": 10.0,
                    "output_per_million": 20.0,
                    "currency": "USD",
                    "source": "judge-test",
                    "verified_on": "2026-12-27",
                },
            },
        ),
        distill_section={
            "enabled": True,
            "budget": {"usd": 100.0},
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    plan = distill.estimate(project, 100)
    assert plan.judge_tokens_in_per_sample > 0
    assert plan.judge_tokens_out_per_sample > 0
    assert plan.judge_costs_by_currency["USD"] > 0
    assert plan.total_cost == round(
        plan.teacher_costs_by_currency["USD"] + plan.judge_costs_by_currency["USD"], 6
    )

    # token 预算校验把 judge per-sample token 纳入 formula
    strict_tokens = distill.BudgetConfig(
        tokens=plan.samples * (plan.tokens_in_per_sample + plan.tokens_out_per_sample)
    )
    with pytest.raises(FtwError) as bexc:
        distill._check_budget(plan, strict_tokens)
    assert bexc.value.code == distill.EXIT_BUDGET == 14

    calls = _install(monkeypatch, _by_model(_teacher_payload(), _judge_payload(0.95, "good")))
    first = distill.run(project, limit=1)
    assert len(calls) == 2
    cache_files = list((project / "distill" / "cache").glob("*.json"))
    assert len(cache_files) == 1
    orig_cache = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert orig_cache["cost"] > 0 and orig_cache["created_at"]
    expected_judge_cost = round((50 * 10.0 + 20 * 20.0) / 1_000_000, 8)
    assert first["judge_tokens_in"] == 50
    assert first["judge_tokens_out"] == 20
    assert first["judge_costs_by_currency"]["USD"] == expected_judge_cost
    row1 = _rows(project, "v001.jsonl")[0]
    assert row1["judge"]["cost"] == expected_judge_cost
    assert row1["judge"]["currency"] == "USD"
    assert row1["judge"]["price_unverified"] is False

    # 缓存命中：零网络调用，Judge 增量 cost 归 0，historical_cost 保留原值
    calls.clear()
    second = distill.run(project, limit=1)
    assert calls == []
    assert second["cost"] == 0.0
    assert second["judge_costs_by_currency"]["USD"] == 0.0
    row2 = _rows(project, "v002.jsonl")[0]
    assert row2["judge"]["cost"] == 0.0
    assert row2["judge"]["historical_cost"] == expected_judge_cost
    assert row2["judge"]["cache_hit"] is True

    # 改变 judge_base_url：指纹变化触发重评委，且立即回写缓存，保留原教师 cost/created_at
    t_path = project / "distill" / "teacher.yaml"
    t_data = yaml.safe_load(t_path.read_text(encoding="utf-8"))
    t_data["judge"]["base_url"] = "https://judge-v2.example.com/v1"
    t_path.write_text(yaml.safe_dump(t_data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    calls.clear()
    third = distill.run(project, limit=1)
    assert len(calls) == 1  # 只调评委，不重调教师
    assert "judge-v2.example.com" in str(calls[0].url)
    assert third["judge_costs_by_currency"]["USD"] == expected_judge_cost
    rewritten_cache = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert rewritten_cache["cost"] == orig_cache["cost"]
    assert rewritten_cache["created_at"] == orig_cache["created_at"]

    calls.clear()
    fourth = distill.run(project, limit=1)
    assert calls == []
    assert fourth["judge_costs_by_currency"]["USD"] == 0.0

    # 等价 URL（大小写与尾斜杠差异）经 normalize_base_url 归一化后仍命中缓存
    t_data["judge"]["base_url"] = "HTTPS://JUDGE-V2.EXAMPLE.COM/v1/"
    t_path.write_text(yaml.safe_dump(t_data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    calls.clear()
    fifth = distill.run(project, limit=1)
    assert calls == []
    assert fifth["judge_costs_by_currency"]["USD"] == 0.0

    # 验证 _judge_trace 传入 _response_from_payload 的是 judge_cfg 而非教师 ctx.cfg
    seen_cfgs: list[distill.TeacherConfig] = []
    orig_resp = distill._response_from_payload

    def spy_resp(payload: dict[str, Any], cfg: distill.TeacherConfig, text: str) -> Any:
        seen_cfgs.append(cfg)
        return orig_resp(payload, cfg, text)

    monkeypatch.setattr(distill, "_response_from_payload", spy_resp)
    cfg = distill.load_teacher(project)
    ctx = distill.RunContext(
        project_dir=project,
        cfg=cfg,
        prompt=distill._load_prompt(project),
        trace_path=project / "spy.jsonl",
        fixture=None,
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=_judge_payload(0.9)))
        ),
        client_injected=True,
    )
    distill._judge_trace(ctx, {"input": "q", "content": "a"})
    assert seen_cfgs and seen_cfgs[0].model == JUDGE_MODEL
    assert seen_cfgs[0].provider == "openai"
    assert seen_cfgs[0].thinking_mode == "answer_only"


def test_judge_base_url_validated_and_trust_env_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非法 judge_base_url 被拒；云教师+回环评委与本地教师+云评委均建独立 Client。"""
    monkeypatch.setenv(KEY_ENV, "sk-iso")
    p_bad = tmp_path / "bad_url"
    p_bad.mkdir()
    _project(
        p_bad,
        teacher=_teacher(judge={"base_url": "http://user:pass@127.0.0.1:11434/v1"}),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
    )
    with pytest.raises(FtwError) as exc:
        distill.load_teacher(p_bad)
    assert exc.value.code == distill.EXIT_CONFIG == 2

    created_clients: list[tuple[bool, bool, Any]] = []
    spy_instances: list[Any] = []
    real_client = httpx.Client

    class _SpyClient(real_client):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.closed_spy = False
            spy_instances.append(self)
            created_clients.append(
                (
                    bool(kwargs.get("trust_env", True)),
                    bool(kwargs.get("follow_redirects", True)),
                    kwargs.get("transport"),
                )
            )
            super().__init__(*args, **kwargs)

        def close(self) -> None:
            self.closed_spy = True
            super().close()

    monkeypatch.setattr(httpx, "Client", _SpyClient)
    _install(monkeypatch, _by_model(_teacher_payload(), _judge_payload(0.95, "ok")))

    # 1) 云教师 (trust_env=True) + 回环评委 (trust_env=False)
    p_c2l = tmp_path / "c2l"
    p_c2l.mkdir()
    _project(
        p_c2l,
        teacher=_teacher(
            judge={"provider": "ollama", "base_url": "http://127.0.0.1:11434/v1"}
        ),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    distill.run(p_c2l, limit=1)
    assert len(created_clients) == 2
    assert created_clients[0][0] is True and created_clients[0][1] is False
    assert created_clients[1][0] is False and created_clients[1][1] is False
    assert created_clients[1][2] is distill.HTTP_TRANSPORT
    assert len(spy_instances) == 2 and all(client.closed_spy is True for client in spy_instances)

    # 2) 本地教师 (trust_env=False) + 云评委 (trust_env=True)
    created_clients.clear()
    spy_instances.clear()
    p_l2c = tmp_path / "l2c"
    p_l2c.mkdir()
    _project(
        p_l2c,
        teacher=_teacher(
            provider="ollama",
            base_url="http://127.0.0.1:11434/v1",
            api_key_env=None,
            judge={"provider": "openai", "base_url": "https://api.openai.com/v1"},
        ),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    distill.run(p_l2c, limit=1)
    assert len(created_clients) == 2
    assert created_clients[0][0] is False and created_clients[0][1] is False
    assert created_clients[1][0] is True and created_clients[1][1] is False
    assert created_clients[1][2] is distill.HTTP_TRANSPORT
    assert len(spy_instances) == 2 and all(client.closed_spy is True for client in spy_instances)


@pytest.mark.parametrize(
    ("model", "thinking_mode", "output", "expect_keep", "expect_mode"),
    [
        ("gpt-4o", "full", {"include_reasoning": True}, False, "explicit"),
        ("deepseek-r1", "full", {"include_reasoning": False}, True, "explicit"),
        ("deepseek-r1", "answer_only", {}, True, "auto"),
        ("deepseek-v4-flash", "full", {}, True, "auto"),
        ("deepseek-r1", "full", {}, False, "auto"),
    ],
)
def test_include_reasoning_a4_matrix(
    model: str,
    thinking_mode: str,
    output: dict[str, Any],
    expect_keep: bool,
    expect_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A4 矩阵：显式值 > answer_only > 推理教师识别，拒因与 dataset meta 同步。"""
    monkeypatch.setenv(KEY_ENV, "sk-a4")
    _install(monkeypatch, _queue([_teacher_payload(reasoning="")]))
    project = _project(
        tmp_path,
        teacher=_teacher(model=model),
        distill_section={
            "enabled": True,
            "thinking": {"capture": True, "mode": thinking_mode},
            "output": output,
        },
        seeds=_seeds(1),
    )
    summary = distill.run(project, limit=1)
    if expect_keep:
        assert "no_reasoning" not in summary["rejected"]
    else:
        assert summary["rejected"]["no_reasoning"] == 1
    packaged = distill.package_dataset(project, "v001")
    assert packaged["rows"] == (1 if expect_keep else 0)
    meta = yaml.safe_load(
        (project / "datasets" / "processed" / "v001" / "dataset.yaml").read_text(encoding="utf-8")
    )
    assert meta["filters"]["include_reasoning"] is (not expect_keep)
    assert meta["filters"]["include_reasoning_mode"] == expect_mode


def test_redirect_blocked_before_json_and_symlink_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """302 重定向在 JSON 解析前拒绝；package_dataset / _write_training_split 拒绝符号链接链。"""
    monkeypatch.setenv(KEY_ENV, "sk-sec")
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(1))
    cfg = distill.load_teacher(project)
    ctx = distill.RunContext(
        project_dir=project,
        cfg=cfg,
        prompt=distill._load_prompt(project),
        trace_path=project / "t.jsonl",
        fixture=None,
        client=None,
    )
    redirect_resp = httpx.Response(302, headers={"Location": "http://evil.invalid"}, text="redir")
    outcome, wait = distill._classify_http_response(ctx, redirect_resp, 0)
    assert outcome is not None and outcome.body is None
    assert "302" in (outcome.error or "") and wait is None

    # 符号链接链守卫
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_trace = outside / "v001.jsonl"
    secret_trace.write_text(
        '{"id":"x","status":"ok","input":"q","content":"a"}\n', encoding="utf-8"
    )
    traces_dir = project / "distill" / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    (traces_dir / "v001.jsonl").symlink_to(secret_trace)
    with pytest.raises(FtwError) as exc1:
        distill.package_dataset(project, "v001")
    assert exc1.value.code == distill.EXIT_CONFIG == 2

    (project / "datasets" / "validated").parent.mkdir(parents=True, exist_ok=True)
    (project / "datasets" / "validated").symlink_to(outside)
    with pytest.raises(FtwError) as exc2:
        distill._write_training_split(project, [{"input": "q", "content": "a"}])
    assert exc2.value.code == distill.EXIT_CONFIG == 2


def test_run_with_progress_distill_cli_worker_no_restart_retry_and_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """进度回调、distill_cli 崩溃码 15、worker 禁自动重启、retry 不带 --approve、幂等前缀。"""
    from ftflow.core import jobs, runner
    from ftflow.core.errors import EXIT_RUNTIME
    from ftflow.core.workspace import init_workspace
    from ftflow.runtime import distill_cli
    from ftflow.supervisor import service, worker

    monkeypatch.setenv(KEY_ENV, "sk-prog-secret")
    _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(2))
    events: list[dict[str, Any]] = []
    opts = distill.RunOptions(limit=2, concurrency=1, on_progress=events.append)
    distill.run_with_progress(project, opts)
    assert len(events) == 2
    assert events[-1]["completed"] == 2 and events[-1]["total"] == 2

    # distill_cli 意外异常与 EXIT_RUNTIME=9 均收敛为 EXIT_TEACHER=15 且脱敏
    def boom(_p: Path, _o: Any) -> dict[str, Any]:
        raise RuntimeError("boom sk-prog-secret")

    monkeypatch.setattr(distill, "run_with_progress", boom)
    code = distill_cli.main([str(project)])
    assert code == distill.EXIT_TEACHER == 15
    err = capsys.readouterr().err
    assert "sk-prog-secret" not in err

    def runtime_fail(_p: Path, _o: Any) -> dict[str, Any]:
        raise FtwError("rt fail sk-prog-secret", code=EXIT_RUNTIME, hint="hint sk-prog-secret")

    monkeypatch.setattr(distill, "run_with_progress", runtime_fail)
    assert distill_cli.main([str(project)]) == distill.EXIT_TEACHER == 15
    ftw_err = capsys.readouterr().err
    assert "sk-prog-secret" not in ftw_err

    # describe_distill / describe_for_kind (fail-closed approve=False)
    _, _, argv_ok = runner.describe_distill(project, limit=5, concurrency=2, approve=True)
    assert "--approve" in argv_ok
    kind_r, _, argv_r = runner.describe_for_kind(project, runner.KIND_DISTILL)
    assert kind_r == runner.KIND_DISTILL
    assert "--approve" not in argv_r

    # service.start_detached 对 KIND_DISTILL 传入 run_dir=None
    ws = tmp_path / "ws_sup"
    init_workspace(ws, "ws_sup")
    wp = ws / "projects" / "demo"
    wp.mkdir(parents=True)
    _project(wp, teacher=_teacher(provider="vllm", api_key_env=None))

    class _FakeChild:
        pid = 12345

    monkeypatch.setattr(service, "_spawn_worker", lambda *_a, **_kw: _FakeChild())
    monkeypatch.setattr(service, "_child_pgid", lambda _c: 12345)
    monkeypatch.setattr(service, "write_pid_file", lambda *_a, **_kw: None)
    job = service.start_detached(ws, "demo", runner.KIND_DISTILL, "distill run")
    assert job.run_dir is None

    # worker.py 对 KIND_DISTILL 跳过自动重启循环（含退出码 125）
    monkeypatch.setattr(worker, "_run_child", lambda *_a, **_kw: 125)
    monkeypatch.setattr(
        worker,
        "_recover",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not restart distill")),
    )
    import io

    exit_code, restarts = worker._run_with_restart(
        ws, job, ["echo"], io.StringIO(), worker._Heartbeat(ws, job.id, 12345, 12345)
    )
    assert exit_code == 125 and restarts == 0
    assert (
        worker._handle_post_loop_exit(
            ws, job, io.StringIO(), 125, (0, False, runner.runtime_settings(wp))
        )
        == 125
    )

    # jobs.clear_project_idempotency 清理新 distill scopes
    for scope in (
        "distill:demo",
        "distill_seeds:demo",
        "distill_seeds_gen:demo",
        "distill_package:demo",
        "distill_sample:demo:s1",
    ):
        jobs.idempotency_claim(ws, scope, f"k-{scope}", fingerprint="h1")
    jobs.idempotency_claim(ws, "distill_seeds:other", "k-other", fingerprint="h1")
    removed = jobs.clear_project_idempotency(ws, "demo")
    assert removed == 5
    found_other, _ = jobs.idempotency_lookup(
        ws, "distill_seeds:other", "k-other", fingerprint="h1"
    )
    assert found_other is True


def test_unpriced_anthropic_judge_records_warnings_without_usd_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """未核价 Anthropic 评委不阻断 USD 预算、不编造单价，且落盘告警与 judge token。"""
    monkeypatch.setenv(KEY_ENV, "sk-unp-j")
    project = _project(
        tmp_path,
        teacher=_teacher(
            provider="deepseek",
            judge={
                "provider": "anthropic",
                "base_url": "https://judge-anth.example.com",
            },
        ),
        distill_section={
            "enabled": True,
            "budget": {"usd": 100.0},
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    plan = distill.estimate(project, 100)
    assert plan.currency == "USD"
    assert plan.judge_price_unverified is True
    assert "judge:anthropic" in plan.unpriced_currencies
    assert any("评委未核价" in w for w in plan.warnings)

    def handler(request: httpx.Request, _idx: int) -> httpx.Response:
        if request.url.path.endswith("/v1/messages"):
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": '{"score": 0.9, "reason": "ok"}'}],
                    "usage": {"input_tokens": 33, "output_tokens": 11},
                },
            )
        return httpx.Response(200, json=_teacher_payload())

    _install(monkeypatch, handler)
    summary = distill.run(project, limit=1)
    assert summary["currency"] == "USD"
    assert summary["judge_price_unverified"] is True
    assert summary["has_unpriced"] is True
    assert summary["judge_tokens_in"] == 33
    assert summary["judge_tokens_out"] == 11
    assert "judge:anthropic" in summary["unpriced_currencies"]
    row = _rows(project)[0]
    assert row["judge"]["currency"] is None
    assert row["judge"]["price_unverified"] is True
    assert row["judge"]["cost"] == 0.0
    report_md = distill.render_report(project)
    assert "费用明细：教师" in report_md
    assert "评委 未核价（评委 token 入 33 / 出 11）" in report_md


def test_on_progress_error_disables_callback_and_completes_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """on_progress 抛出 BrokenPipeError 时仅警告一次并停用回调，不中断蒸馏与报告写入。"""
    import logging

    monkeypatch.setenv(KEY_ENV, "sk-pipe-secret")
    _install(monkeypatch, _queue([_teacher_payload()]))
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(3))
    seen_calls = 0

    def broken_progress(_event: dict[str, Any]) -> None:
        nonlocal seen_calls
        seen_calls += 1
        raise BrokenPipeError("broken sk-pipe-secret")

    caplog.set_level(logging.WARNING, logger="ftflow.distill")
    opts = distill.RunOptions(limit=3, concurrency=1, on_progress=broken_progress)
    summary = distill.run_with_progress(project, opts)
    assert seen_calls == 1
    assert summary["samples"] == 3 and summary["done"] == 3
    assert len(_rows(project)) == 3
    report = json.loads((project / distill.REPORT_FILE).read_text(encoding="utf-8"))
    assert report["done"] == 3
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "BrokenPipeError" in warnings[0]
    assert "sk-pipe-secret" not in warnings[0]


def test_unpriced_overridden_judge_base_url_uses_single_default_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """覆盖 judge.base_url 且未设 provider/pricing 时，统一标 judge:default。"""
    monkeypatch.setenv(KEY_ENV, "sk-judge-default")
    project = _project(
        tmp_path,
        teacher=_teacher(
            provider="deepseek",
            judge={"base_url": "https://other-judge.example.com/v1"},
        ),
        distill_section={
            "enabled": True,
            "budget": {"usd": 100.0},
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    plan = distill.estimate(project, 100)
    assert plan.unpriced_currencies == ("judge:default",)
    _install(monkeypatch, _by_model(_teacher_payload(), _judge_payload(0.9, "ok")))
    summary = distill.run(project, limit=1)
    assert summary["unpriced_currencies"] == ["judge:default"]
    row = _rows(project)[0]
    assert row["judge"]["provider"] is None
    assert row["judge"]["price_unverified"] is True


@pytest.mark.parametrize("target", ["teacher", "judge"])
@pytest.mark.parametrize(
    "bad_pricing",
    [
        {"input_per_million": float("nan"), "output_per_million": 1.0, "currency": "USD"},
        {"input_per_million": float("inf"), "output_per_million": 1.0, "currency": "USD"},
        {"input_per_million": float("-inf"), "output_per_million": 1.0, "currency": "USD"},
        {"input_per_million": -0.1, "output_per_million": 1.0, "currency": "USD"},
        {"input_per_million": True, "output_per_million": 1.0, "currency": "USD"},
        {"input_per_million": "1.5", "output_per_million": 1.0, "currency": "USD"},
        {"input_per_million": None, "output_per_million": 1.0, "currency": "USD"},
        {"input_per_million": 1.0, "output_per_million": float("nan"), "currency": "USD"},
        {"input_per_million": 1.0, "output_per_million": float("inf"), "currency": "USD"},
        {"input_per_million": 1.0, "output_per_million": -1.0, "currency": "USD"},
        {"input_per_million": 1.0, "output_per_million": False, "currency": "USD"},
        {"input_per_million": 1.0, "output_per_million": "2.0", "currency": "USD"},
        {"input_per_million": 1.0, "output_per_million": None, "currency": "USD"},
        {"input_per_million": 1.0, "output_per_million": 2.0, "currency": ""},
        {"input_per_million": 1.0, "output_per_million": 2.0, "currency": "   "},
        {"input_per_million": 1.0, "output_per_million": 2.0, "currency": "EUR"},
        {"input_per_million": 1.0, "output_per_million": 2.0, "currency": None},
        {"input_per_million": 1.0, "output_per_million": 2.0, "currency": 123},
    ],
)
def test_price_from_mapping_rejects_invalid_numbers_and_currencies(
    target: str, bad_pricing: dict[str, Any], tmp_path: Path
) -> None:
    """teacher.yaml:pricing 与 judge.pricing 均严格拒绝 NaN/Inf/负数/bool/字符串/空或非法币种。"""
    teacher_kwargs = (
        {"pricing": bad_pricing}
        if target == "teacher"
        else {"judge": {"provider": "openai", "pricing": bad_pricing}}
    )
    project = _project(
        tmp_path,
        teacher=_teacher(**teacher_kwargs),
        distill_section={
            "enabled": True,
            "verify": {"judge": {"enabled": target == "judge", "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
    )
    with pytest.raises(FtwError) as exc:
        distill.load_teacher(project)
    assert exc.value.code == distill.EXIT_CONFIG == 2


def test_price_omitted_currency_defaults_usd_and_empty_verified_on_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """省略 currency 键默认 USD；空 price_verified_on 在 plan/assumptions/report 显示未标注。"""
    import argparse

    from ftflow.cli import main as cli_main

    entry = distill._price_from_mapping(
        {"input_per_million": 1.0, "output_per_million": 2.0}, "test"
    )
    assert entry.currency == "USD"
    assert entry.verified_on == "未标注"

    monkeypatch.setenv(KEY_ENV, "sk-empty-ver")
    project = _project(
        tmp_path,
        teacher=_teacher(provider="anthropic", base_url="https://api.example.com"),
        distill_section={"enabled": True, "budget": {"token_only": True, "tokens": 50_000}},
        seeds=_seeds(1),
    )
    plan = distill.estimate(project, 100)
    assert any("核对于 未标注" in item for item in plan.assumptions)
    captured: list[str] = []
    monkeypatch.setattr(cli_main, "_project_dir", lambda _name: project)
    monkeypatch.setattr(cli_main, "_emit", lambda *_a, **kw: captured.extend(kw.get("lines", [])))
    cli_main._cmd_distill(
        argparse.Namespace(
            distill_command="plan", name="demo", tokens_per_sample=100, as_json=False
        )
    )
    assert any("核对于 未标注" in line for line in captured)
    _install(
        monkeypatch,
        lambda _r, _i: httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "答"}],
                "usage": {"input_tokens": 5, "output_tokens": 5},
            },
        ),
    )
    distill.run(project, limit=1, approve=True)
    report_md = distill.render_report(project)
    assert "核对于 未标注" in report_md


@pytest.mark.parametrize(
    ("provider", "budget", "expected"),
    [
        ("deepseek", None, (False, False)),
        ("deepseek", {"usd": 5.0}, (True, False)),
        ("deepseek", {"limit": 5.0, "currency": "USD"}, (True, False)),
        ("deepseek", {"tokens": 10_000}, (True, False)),
        ("vllm", None, (True, False)),
        ("ollama", None, (True, False)),
        ("anthropic", {"token_only": True, "tokens": 50_000}, (True, True)),
    ],
)
def test_distill_plan_has_budget_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    budget: dict[str, Any] | None,
    expected: tuple[bool, bool],
) -> None:
    want_budget, want_unpriced = expected
    distill_section: dict[str, Any] = {"enabled": True}
    if budget is not None:
        distill_section["budget"] = budget
    teacher = _teacher(provider=provider)
    if provider in distill.LOCAL_PROVIDERS:
        teacher["base_url"] = "http://127.0.0.1:11434/v1"
        teacher["api_key_env"] = ""
    else:
        monkeypatch.setenv(KEY_ENV, "sk-has-budget")
    project = _project(
        tmp_path,
        teacher=teacher,
        distill_section=distill_section,
        seeds=_seeds(1),
        default_budget=False,
    )
    plan = distill.estimate(project, 100)
    assert plan.has_budget is want_budget
    assert plan.unpriced is want_unpriced


def test_unpriced_teacher_judge_fallback_uses_judge_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """token_only 教师下未配置评委 provider/base_url 时，三处统一标 judge:default。"""
    monkeypatch.setenv(KEY_ENV, "sk-unpriced-judge")
    project = _project(
        tmp_path,
        teacher=_teacher(provider="anthropic", base_url="https://api.example.com"),
        distill_section={
            "enabled": True,
            "budget": {"token_only": True, "tokens": 50_000},
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(1),
        default_budget=False,
    )
    plan = distill.estimate(project, 100)
    assert plan.has_budget is True
    assert plan.unpriced is True
    assert "judge:default" in plan.unpriced_currencies

    def _handler(request: httpx.Request, _n: int) -> httpx.Response:
        if request.url.path.endswith("/v1/messages"):
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "答"}],
                    "usage": {"input_tokens": 5, "output_tokens": 5},
                },
            )
        return httpx.Response(200, json=_judge_payload(0.9, "ok"))

    _install(monkeypatch, _handler)
    summary = distill.run(project, limit=1, approve=True)
    assert "judge:default" in summary["unpriced_currencies"]
    row = _rows(project)[0]
    assert row["judge"]["provider"] is None
    assert row["judge"]["price_unverified"] is True


def test_parse_price_number_rejects_overflow_int() -> None:
    with pytest.raises(FtwError) as exc:
        distill._parse_price_number(
            {"input_per_million": 10**400}, "input_per_million", "test"
        )
    assert exc.value.code == distill.EXIT_CONFIG


# --- Wave 1 回归测试：实时预算/Decimal/安全关停/SSRF/解析与卫生 ----------------


def test_runtime_budget_abort_usd_cny_and_tokens_stop_further_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """运行期实际花费/token 超预算：置位中止、停止后续教师/评委调用、保留 trace/report 并退 14。"""
    monkeypatch.setenv(KEY_ENV, "sk-budget-rt")

    # 1) USD 超预算：预估放行（max_tokens=100），实际每条返回 1000 token 触发超限。
    p_usd = tmp_path / "usd"
    p_usd.mkdir()
    _project(
        p_usd,
        teacher=_teacher(
            provider="deepseek",
            params={"max_tokens": 100},
            pricing={
                "input_per_million": 100.0,
                "output_per_million": 100.0,
                "currency": "USD",
                "source": "test",
                "verified_on": "2026-12-28",
            },
        ),
        distill_section={"enabled": True, "budget": {"usd": 0.15, "on_exceed": "stop"}},
        seeds=_seeds(4),
    )
    calls_usd = _install(
        monkeypatch, _queue([_teacher_payload(tokens_in=500, tokens_out=500)])
    )
    with pytest.raises(FtwError) as exc_usd:
        distill.run(p_usd, limit=4, concurrency=1)
    assert exc_usd.value.code == distill.EXIT_BUDGET == 14
    # 第 1 条花 0.10 <= 0.15；第 2 条花 0.10 -> 累计 0.20 > 0.15，第 3/4 条不得发出。
    assert len(calls_usd) == 2
    rows_usd = _rows(p_usd)
    assert len([r for r in rows_usd if r["status"] == "ok"]) == 2
    assert all(
        "预算超限" in str(r["error"]) for r in rows_usd if r["status"] == "failed"
    )
    report_usd = json.loads((p_usd / distill.REPORT_FILE).read_text(encoding="utf-8"))
    assert report_usd["done"] == 2
    assert report_usd["costs_by_currency"]["USD"] == 0.2

    # 2) CNY 超预算同样硬停。
    p_cny = tmp_path / "cny"
    p_cny.mkdir()
    _project(
        p_cny,
        teacher=_teacher(
            provider="qwen",
            params={"max_tokens": 100},
            pricing={
                "input_per_million": 100.0,
                "output_per_million": 100.0,
                "currency": "CNY",
                "source": "test",
                "verified_on": "2026-12-28",
            },
        ),
        distill_section={
            "enabled": True,
            "budget": {"limit": 0.12, "currency": "CNY", "on_exceed": "stop"},
        },
        seeds=_seeds(3),
    )
    calls_cny = _install(
        monkeypatch, _queue([_teacher_payload(tokens_in=500, tokens_out=500)])
    )
    with pytest.raises(FtwError) as exc_cny:
        distill.run(p_cny, limit=3, concurrency=1)
    assert exc_cny.value.code == distill.EXIT_BUDGET == 14
    assert len(calls_cny) == 2
    report_cny = json.loads((p_cny / distill.REPORT_FILE).read_text(encoding="utf-8"))
    assert report_cny["costs_by_currency"]["CNY"] == 0.2

    # 3) Token 上限在教师调用后立即拦截评委调用，且不把未判定的 eval=None 覆写为已完成。
    p_tok = tmp_path / "tok"
    p_tok.mkdir()
    _project(
        p_tok,
        teacher=_teacher(provider="deepseek", params={"max_tokens": 50}),
        distill_section={
            "enabled": True,
            "budget": {"tokens": 800, "on_exceed": "ask"},
            "verify": {"judge": {"enabled": True, "model": JUDGE_MODEL}},
        },
        seeds=_seeds(3),
    )
    calls_tok = _install(
        monkeypatch,
        _by_model(
            _teacher_payload(tokens_in=500, tokens_out=400),
            _judge_payload(0.95, "should-not-run"),
        ),
    )
    with pytest.raises(FtwError) as exc_tok:
        distill.run(p_tok, limit=3, concurrency=1, approve=False)
    assert exc_tok.value.code == distill.EXIT_BUDGET == 14
    assert len(calls_tok) == 1
    cache_files = list((p_tok / "distill" / "cache").glob("*.json"))
    assert len(cache_files) == 1
    assert json.loads(cache_files[0].read_text(encoding="utf-8"))["eval"] is None


def test_budget_on_exceed_ask_with_approve_allows_run_while_stop_stays_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """on_exceed=ask + approve=True 放行预估与运行期超限；on_exceed=stop 仍强制退 14。"""
    monkeypatch.setenv(KEY_ENV, "sk-ask-approve")
    _install(monkeypatch, _queue([_teacher_payload(tokens_in=200, tokens_out=200)]))

    p_ask = tmp_path / "ask"
    p_ask.mkdir()
    _project(
        p_ask,
        teacher=_teacher(params={"max_tokens": 200}),
        distill_section={
            "enabled": True,
            "budget": {"usd": 0.000001, "on_exceed": "ask"},
        },
        seeds=_seeds(2),
    )
    with pytest.raises(FtwError) as unapproved:
        distill.run(p_ask, limit=2, concurrency=1, approve=False)
    assert unapproved.value.code == distill.EXIT_APPROVAL == 6

    summary = distill.run(p_ask, limit=2, concurrency=1, approve=True)
    assert summary["done"] == 2

    p_stop = tmp_path / "stop"
    p_stop.mkdir()
    _project(
        p_stop,
        teacher=_teacher(params={"max_tokens": 200}),
        distill_section={
            "enabled": True,
            "budget": {"usd": 0.000001, "on_exceed": "stop"},
        },
        seeds=_seeds(1),
    )
    with pytest.raises(FtwError) as stopped:
        distill.run(p_stop, limit=1, concurrency=1, approve=True)
    assert stopped.value.code == distill.EXIT_BUDGET == 14


def test_decimal_accounting_avoids_float_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0.1 + 0.1 + 0.1 == 0.3：Decimal 记账不因浮点尾差误触预算超限。"""
    monkeypatch.setenv(KEY_ENV, "sk-decimal")
    _install(monkeypatch, _queue([_teacher_payload(tokens_in=500_000, tokens_out=500_000)]))
    project = _project(
        tmp_path,
        teacher=_teacher(
            params={"max_tokens": 100},
            pricing={
                "input_per_million": 0.1,
                "output_per_million": 0.1,
                "currency": "USD",
                "source": "test",
                "verified_on": "2026-12-28",
            },
        ),
        distill_section={"enabled": True, "budget": {"usd": 0.3, "on_exceed": "stop"}},
        seeds=_seeds(3),
    )
    summary = distill.run(project, limit=3, concurrency=1)
    assert summary["done"] == 3
    assert summary["costs_by_currency"]["USD"] == 0.3
    agg = distill._aggregate_costs(
        [
            {"currency": "USD", "cost": 0.1, "status": "ok"},
            {"currency": "USD", "cost": 0.2, "status": "ok"},
        ]
    )
    assert agg["costs_by_currency"]["USD"] == 0.3


def test_sleep_wakes_on_abort_and_execute_waits_for_inflight_before_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_sleep 收到 abort 立即唤醒；_execute 退出前等在途线程收尾，防止 client 早关。"""
    import threading
    import time

    abort = threading.Event()
    timer = threading.Timer(0.05, abort.set)
    timer.start()
    started = time.monotonic()
    distill._sleep(10.0, abort)
    elapsed = time.monotonic() - started
    timer.cancel()
    assert elapsed < 1.0

    monkeypatch.setenv(KEY_ENV, "sk-shutdown")
    events: list[str] = []
    in_second = threading.Event()
    release_second = threading.Event()

    from contextlib import nullcontext

    class _SlowClient:
        def __init__(self) -> None:
            self._calls = 0
            self._lock = threading.Lock()

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> Any:
            with self._lock:
                self._calls += 1
                idx = self._calls
            if idx == 1:
                assert in_second.wait(timeout=2.0)
                return httpx.Response(429, headers={"Retry-After": "999"}, json={})
            in_second.set()
            release_second.wait(timeout=0.3)
            events.append("worker_done")
            return httpx.Response(200, json=_teacher_payload())

        def stream(
            self,
            _method: str,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, Any],
            timeout: float,
            follow_redirects: bool,
        ) -> Any:
            assert follow_redirects is False
            return nullcontext(self.post(url, headers=headers, json=json))

        def close(self) -> None:
            events.append("client_closed")

    monkeypatch.setattr(distill, "_build_client", lambda _cfg: _SlowClient())
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(2))
    with pytest.raises(FtwError) as exc:
        distill.run(project, limit=2, concurrency=2)
    release_second.set()
    assert exc.value.code == distill.EXIT_TEACHER
    assert events == ["worker_done", "client_closed"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254/latest/meta-data",
        "http://[fe80::1]/v1",
        "http://[::ffff:169.254.169.254]/v1",
        "http://224.0.0.1/v1",
        "http://[ff02::1]/v1",
        "http://0.0.0.0/v1",
        "http://[::]/v1",
        "http://10.0.0.1/v1",
        "http://172.16.0.1/v1",
        "http://192.168.1.1/v1",
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://[::1]:8000/v1",
    ],
)
def test_ssrf_blocks_metadata_private_and_non_local_loopback(
    bad_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非本地 provider 与无 provider 评委均拒绝 metadata/链路本地/私网/组播/未指定/回环。"""
    import dataclasses

    monkeypatch.setenv(KEY_ENV, "sk-ssrf")
    p_teacher = tmp_path / "t"
    p_teacher.mkdir()
    _project(p_teacher, teacher=_teacher(provider="deepseek", base_url=bad_url))
    with pytest.raises(FtwError) as exc_t:
        distill.load_teacher(p_teacher)
    assert exc_t.value.code == distill.EXIT_CONFIG == 2

    p_ok = tmp_path / "ok"
    p_ok.mkdir()
    _project(p_ok, teacher=_teacher(provider="deepseek", base_url="http://teacher.invalid/v1"))
    ok_cfg = distill.load_teacher(p_ok)
    with pytest.raises(FtwError) as exc_build:
        distill._build_client(dataclasses.replace(ok_cfg, base_url=bad_url))
    assert exc_build.value.code == distill.EXIT_CONFIG == 2

    ctx = distill.RunContext(
        project_dir=p_ok,
        cfg=ok_cfg,
        prompt=distill._load_prompt(p_ok),
        trace_path=p_ok / "t.jsonl",
        fixture=None,
        client=None,
        client_injected=True,
    )
    with pytest.raises(FtwError) as exc_judge:
        distill._judge_http_client(ctx, None, bad_url)
    assert exc_judge.value.code == distill.EXIT_CONFIG == 2


def test_ssrf_dns_and_allowed_local_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DNS 解析指向 metadata 被拒；ollama/vllm 允许回环 127.0.0.1/localhost/[::1]。"""
    import socket

    for idx, (provider, url) in enumerate(
        [
            ("ollama", "http://127.0.0.1:11434/v1"),
            ("ollama", "http://localhost:11434/v1"),
            ("vllm", "http://[::1]:8000/v1"),
        ]
    ):
        proj = tmp_path / f"local_{idx}"
        proj.mkdir()
        _project(proj, teacher=_teacher(provider=provider, base_url=url, api_key_env=None))
        cfg = distill.load_teacher(proj)
        assert cfg.base_url == url

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 0))],
    )
    proj_dns = tmp_path / "dns_rebind"
    proj_dns.mkdir()
    _project(proj_dns, teacher=_teacher(provider="deepseek", base_url="https://rebind.example/v1"))
    with pytest.raises(FtwError) as exc_dns:
        distill.load_teacher(proj_dns)
    assert exc_dns.value.code == distill.EXIT_CONFIG == 2


def test_retry_after_handles_naive_http_date() -> None:
    """无时区 HTTP 日期不抛 TypeError：过去日期返 0，未来日期返正秒数。"""
    from datetime import UTC, datetime, timedelta

    past = httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00"})
    assert distill._retry_after(past) == 0.0

    future_str = (datetime.now(UTC) + timedelta(seconds=30)).strftime("%a, %d %b %Y %H:%M:%S")
    future = httpx.Response(429, headers={"Retry-After": future_str})
    wait = distill._retry_after(future)
    assert 0.0 < wait <= 35.0


def test_cache_key_sensitive_to_provider_thinking_and_prompt(tmp_path: Path) -> None:
    """provider、thinking_mode、prompt.system、prompt.template 任一变化均换缓存键。"""
    import dataclasses

    project = _project(tmp_path, teacher=_teacher(api_key_env=None))
    cfg = distill.load_teacher(project)
    prompt = distill.PromptTemplate(version="v1", system="sys-a", template="{input}")
    base = distill._cache_key("hello", cfg, prompt)

    assert distill._cache_key("hello", dataclasses.replace(cfg, provider="openai"), prompt) != base
    assert (
        distill._cache_key("hello", dataclasses.replace(cfg, thinking_mode="answer_only"), prompt)
        != base
    )
    assert (
        distill._cache_key("hello", cfg, dataclasses.replace(prompt, system="sys-b")) != base
    )
    assert (
        distill._cache_key("hello", cfg, dataclasses.replace(prompt, template="Q: {input}")) != base
    )


@pytest.mark.parametrize(
    "raw_content",
    [
        '{"score": NaN, "reason": "bad"}',
        '{"score": Infinity, "reason": "bad"}',
        '{"score": -Infinity, "reason": "bad"}',
        '{"score": 1.5, "reason": "too high"}',
        '{"score": -0.1, "reason": "too low"}',
        '{"score": true, "reason": "bool"}',
    ],
)
def test_parse_judge_rejects_non_finite_and_out_of_range_scores(raw_content: str) -> None:
    result = distill._parse_judge(raw_content)
    assert result["score"] == 0.0
    assert result["reason"]


def test_atomic_write_cache_executable_scrub_and_dead_helpers_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """原子写缓存不留 .tmp、失败不破坏旧缓存；可执行证据脱敏；死辅助函数已删除。"""
    import os

    secret = "sk-exec-evidence-secret-99"
    monkeypatch.setenv(KEY_ENV, secret)
    project = _project(tmp_path, teacher=_teacher(), seeds=_seeds(1))
    cfg = distill.load_teacher(project)
    ctx = distill.RunContext(
        project_dir=project,
        cfg=cfg,
        prompt=distill._load_prompt(project),
        trace_path=project / "t.jsonl",
        fixture=None,
        client=None,
    )
    distill._write_cache(ctx, "abc123", {"ok": 1})
    cache_dir = project / distill.CACHE_DIR
    assert list(cache_dir.glob("*.tmp")) == []
    assert json.loads((cache_dir / "abc123.json").read_text(encoding="utf-8")) == {"ok": 1}

    def boom_replace(_src: Any, _dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom_replace)
    with pytest.raises(OSError, match="disk full"):
        distill._write_cache(ctx, "abc123", {"ok": 2})
    assert list(cache_dir.glob("*.tmp")) == []
    assert json.loads((cache_dir / "abc123.json").read_text(encoding="utf-8")) == {"ok": 1}

    seed = {
        "id": "s1",
        "input": "q",
        "verify": {"command": ["python3", "-c", f"print('{secret}')"]},
    }
    verdict, evidence = distill._run_executable(ctx, seed, {"input": "q", "content": "a"})
    assert verdict == "pass"
    assert secret not in evidence

    assert not hasattr(distill, "_jaccard")
    assert not hasattr(distill, "_is_duplicate")


@pytest.mark.parametrize(
    "dns_behavior",
    [
        "oserror",
        "empty",
        "malformed_ip",
    ],
)
def test_ssrf_dns_failure_empty_and_malformed_ip_fail_closed(
    dns_behavior: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DNS 解析异常、空结果或非法 IP 均 fail-closed 抛 EXIT_CONFIG=2。"""
    import socket

    def fake_getaddrinfo(*_a: Any, **_kw: Any) -> list[Any]:
        if dns_behavior == "oserror":
            raise socket.gaierror(-2, "Name or service not known")
        if dns_behavior == "empty":
            return []
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("not-an-ip", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    project = _project(
        tmp_path, teacher=_teacher(provider="deepseek", base_url="https://x.invalid/v1")
    )
    with pytest.raises(FtwError) as exc:
        distill.load_teacher(project)
    assert exc.value.code == distill.EXIT_CONFIG == 2


def test_request_headers_omits_empty_bearer_when_api_key_env_unset_or_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """配置了 api_key_env 但环境变量缺失或全空白时，不发送空 Authorization: Bearer 头。"""
    project = _project(tmp_path, teacher=_teacher(api_key_env="UNSET_TEACHER_KEY"))
    cfg = distill.load_teacher(project)
    ctx = distill.RunContext(
        project_dir=project,
        cfg=cfg,
        prompt=distill._load_prompt(project),
        trace_path=project / "t.jsonl",
        fixture=None,
        client=None,
    )

    monkeypatch.delenv("UNSET_TEACHER_KEY", raising=False)
    headers_unset = distill._request_headers(ctx, None, use_teacher_auth=True)
    assert "Authorization" not in headers_unset

    monkeypatch.setenv("UNSET_TEACHER_KEY", "   ")
    headers_blank = distill._request_headers(ctx, None, use_teacher_auth=True)
    assert "Authorization" not in headers_blank

    monkeypatch.setenv("UNSET_TEACHER_KEY", "sk-real-key")
    headers_set = distill._request_headers(ctx, None, use_teacher_auth=True)
    assert headers_set["Authorization"] == "Bearer sk-real-key"


def test_post_json_rejects_oversized_content_length_and_chunked_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_post_json 流式限长：超限 Content-Length 与无头 chunked 流均立即拒收且不重试。"""
    cap = 100 * 1024
    monkeypatch.setattr(distill, "MAX_RESPONSE_BYTES", cap)
    project = _project(tmp_path, teacher=_teacher(api_key_env=None))
    cfg = distill.load_teacher(project)
    prompt = distill._load_prompt(project)

    class _BoomStream(httpx.SyncByteStream):
        def __iter__(self) -> Any:
            raise AssertionError("Content-Length 超限时绝不能读取响应体")

    cl_calls = 0

    def _cl_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal cl_calls
        cl_calls += 1
        return httpx.Response(
            200,
            headers={"Content-Length": str(cap + 1)},
            stream=_BoomStream(),
        )

    cl_ctx = distill.RunContext(
        project_dir=project,
        cfg=cfg,
        prompt=prompt,
        trace_path=project / "t.jsonl",
        fixture=None,
        client=httpx.Client(transport=httpx.MockTransport(_cl_handler)),
    )
    cl_outcome = distill._post_json(cl_ctx, {"ok": True})
    assert cl_outcome.body is None
    assert "超过大小上限" in (cl_outcome.error or "")
    assert cl_calls == 1

    chunks_read = 0

    class _ChunkedStream(httpx.SyncByteStream):
        def __iter__(self) -> Any:
            nonlocal chunks_read
            for _ in range(10):
                chunks_read += 1
                yield b"x" * (64 * 1024)

    chunk_calls = 0

    def _chunk_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal chunk_calls
        chunk_calls += 1
        return httpx.Response(200, stream=_ChunkedStream())

    chunk_ctx = distill.RunContext(
        project_dir=project,
        cfg=cfg,
        prompt=prompt,
        trace_path=project / "t.jsonl",
        fixture=None,
        client=httpx.Client(transport=httpx.MockTransport(_chunk_handler)),
    )
    chunk_outcome = distill._post_json(chunk_ctx, {"ok": True})
    assert chunk_outcome.body is None
    assert "超过大小上限" in (chunk_outcome.error or "")
    assert chunk_calls == 1
    assert chunks_read == 2


def test_post_json_handles_gzip_response_and_preserves_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gzip 响应经 iter_bytes 解压后不再触发 DecodingError，且 Retry-After 等头完整保留。"""
    import gzip

    from ftflow.core import llm_client

    project = _project(tmp_path, teacher=_teacher(api_key_env=None))
    cfg = distill.load_teacher(project)
    prompt = distill._load_prompt(project)
    expected = _teacher_payload(content="gzip ok")
    compressed_ok = gzip.compress(json.dumps(expected).encode("utf-8"))
    compressed_429 = gzip.compress(json.dumps({"error": "rate limit"}).encode("utf-8"))
    attempts = 0

    def _gzip_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                content=compressed_429,
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                    "Content-Length": str(len(compressed_429)),
                    "Retry-After": "1",
                    "X-Trace-Id": "t-429",
                },
            )
        return httpx.Response(
            200,
            content=compressed_ok,
            headers={
                "Content-Type": "application/json",
                "Content-Encoding": "gzip",
                "Content-Length": str(len(compressed_ok)),
                "X-Trace-Id": "t-200",
            },
        )

    sleeps: list[float] = []
    monkeypatch.setattr(distill, "_sleep", lambda s: sleeps.append(s))

    with httpx.Client(transport=httpx.MockTransport(_gzip_handler)) as client:
        status, resp_headers, raw = llm_client.stream_post_response(
            client,
            llm_client.StreamPostSpec(
                url="http://teacher.invalid/v1/chat/completions",
                payload={"ok": True},
                headers={"Content-Type": "application/json"},
            ),
        )
        assert status == 429
        lower_keys = {k.lower() for k in resp_headers}
        assert "content-encoding" not in lower_keys
        assert "content-length" not in lower_keys
        assert {k.lower(): v for k, v in resp_headers.items()}["retry-after"] == "1"
        assert {k.lower(): v for k, v in resp_headers.items()}["x-trace-id"] == "t-429"
        assert json.loads(raw.decode("utf-8")) == {"error": "rate limit"}

    attempts = 0
    ctx = distill.RunContext(
        project_dir=project,
        cfg=cfg,
        prompt=prompt,
        trace_path=project / "t.jsonl",
        fixture=None,
        client=httpx.Client(transport=httpx.MockTransport(_gzip_handler)),
    )
    outcome = distill._post_json(ctx, {"ok": True})
    assert outcome.error is None
    assert outcome.body == expected
    assert sleeps == [1.0]
    assert attempts == 2
