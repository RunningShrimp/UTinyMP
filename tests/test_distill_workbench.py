"""核心层 distill_workbench 单元测试（M2-A Task 3，TDD）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from ftflow.core import distill_workbench as dwb
from ftflow.core import jobs, locks, runner, settings
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_PARSE,
    EXIT_TEACHER,
    FtwError,
)
from ftflow.core.workspace import init_workspace, new_project


@pytest.fixture()
def ws(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服", None)
    return tmp_path


def _write_teacher_slot(
    root: Path,
    *,
    provider: str = "openai",
    base_url: str = "https://api.example.com/v1",
    model: str = "gpt-test",
    api_key: str = "sk-super-secret-123456",
) -> None:
    patch = settings.SettingsPatch(
        distill_teacher=settings.LlmSlotPatch(
            provider=provider,
            base_url=base_url,
            model=model,
            api_key=api_key if api_key else None,
            clear_api_key=(api_key == ""),
        )
    )
    settings.update_settings(root, patch)


def _write_trace(root: Path, name: str, filename: str, rows: list[dict[str, Any]]) -> Path:
    traces_dir = root / "projects" / name / "distill" / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    path = traces_dir / filename
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _start_active_job(root: Path, name: str = "demo") -> str:
    jid = jobs.next_id()
    jobs.create_job(root, jid, name, runner.KIND_DISTILL, "echo hi", f"state/logs/{jid}.log")
    jobs.mark_running(root, jid)
    return jid


def _audit_records(root: Path, name: str = "demo") -> list[dict[str, Any]]:
    path = root / "agent" / "audit" / f"{name}.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_seed_save_load_snapshot_and_audit(ws: Path) -> None:
    # new_project creates a default template seeds.jsonl; remove to test empty baseline
    template_seeds = ws / "projects" / "demo" / dwb.SEEDS_REL_PATH
    if template_seeds.exists():
        template_seeds.unlink()

    first = dwb.save_seeds(ws, "demo", [{"id": "s1", "input": "问题一"}])
    assert first["ok"] is True
    assert first["count"] == 1
    assert first["snapshot"] is None

    loaded = dwb.load_seeds(ws, "demo")
    assert loaded["count"] == 1
    assert loaded["seeds"][0]["input"] == "问题一"
    assert loaded["snapshots"] == []

    second = dwb.save_seeds(
        ws, "demo", [{"id": "s1", "input": "问题一-修订"}, {"input": "问题二"}]
    )
    assert second["count"] == 2
    assert second["snapshot"] is not None
    snap_path = ws / "projects" / "demo" / second["snapshot"]
    assert snap_path.is_file()
    assert json.loads(snap_path.read_text(encoding="utf-8").strip())["input"] == "问题一"

    reloaded = dwb.load_seeds(ws, "demo")
    assert reloaded["count"] == 2
    assert reloaded["seeds"][1]["id"] == "seed-002"
    assert len(reloaded["snapshots"]) == 1

    audits = _audit_records(ws)
    assert [row["action"] for row in audits] == ["distill.save_seeds", "distill.save_seeds"]
    assert audits[1]["snapshot"] == second["snapshot"]


def test_dual_lock_ordering_and_ensure_idle(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    acquired: list[tuple[str, ...]] = []
    real_acquire = locks.acquire

    def _spy_acquire(root: Path, resources: tuple[str, ...]) -> Any:
        acquired.append(resources)
        return real_acquire(root, resources)

    monkeypatch.setattr(locks, "acquire", _spy_acquire)
    dwb.save_seeds(ws, "demo", [{"id": "s1", "input": "问题"}])
    _write_trace(
        ws, "demo", "v001.jsonl", [{"id": "s1", "input": "q", "content": "a", "status": "ok"}]
    )
    dwb.edit_sample(ws, "demo", "s1", dwb.SampleEditPatch(content="a2"))
    dwb.delete_sample(ws, "demo", "s1")
    expected = (runner.project_lock("demo"), "edit:demo")
    assert acquired == [expected, expected, expected]

    _start_active_job(ws, "demo")
    with pytest.raises(FtwError) as exc_info:
        dwb.ensure_idle(ws, "demo")
    assert exc_info.value.code == EXIT_CONCURRENT

    with pytest.raises(FtwError) as save_exc:
        dwb.save_seeds(ws, "demo", [{"id": "s2", "input": "冲突"}])
    assert save_exc.value.code == EXIT_CONCURRENT

    with pytest.raises(FtwError) as edit_exc:
        dwb.edit_sample(ws, "demo", "s1", dwb.SampleEditPatch(content="x"))
    assert edit_exc.value.code == EXIT_CONCURRENT

    with pytest.raises(FtwError) as del_exc:
        dwb.delete_sample(ws, "demo", "s1")
    assert del_exc.value.code == EXIT_CONCURRENT

    with pytest.raises(FtwError) as gen_exc:
        dwb.generate_seeds(ws, "demo", dwb.SeedGenOptions(goal="目标", count=2, confirm=True))
    assert gen_exc.value.code == EXIT_CONCURRENT


def test_symlink_rejected_before_resolve(
    ws: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    outside = tmp_path_factory.mktemp("outside")
    secret_file = outside / "seeds.jsonl"
    secret_file.write_text('{"id":"x","input":"leak"}\n', encoding="utf-8")

    tasks_dir = ws / "projects" / "demo" / "distill" / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    seeds_file = tasks_dir / "seeds.jsonl"
    if seeds_file.exists():
        seeds_file.unlink()
    seeds_file.symlink_to(secret_file)
    with pytest.raises(FtwError) as exc_seeds:
        dwb.load_seeds(ws, "demo")
    assert exc_seeds.value.code == EXIT_CONFIG

    report_dir = ws / "projects" / "demo" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    outside_report = outside / "distill.json"
    outside_report.write_text("{}", encoding="utf-8")
    (report_dir / "distill.json").symlink_to(outside_report)
    with pytest.raises(FtwError) as exc_report:
        dwb.read_distill_report(ws, "demo")
    assert exc_report.value.code == EXIT_CONFIG


def test_seed_bounds_and_sample_id_and_patch_caps(ws: Path) -> None:
    with pytest.raises(FtwError) as empty_in:
        dwb.save_seeds(ws, "demo", [{"id": "s1", "input": "   "}])
    assert empty_in.value.code == EXIT_PARSE

    with pytest.raises(FtwError) as too_many:
        dwb.save_seeds(
            ws, "demo", [{"input": "x"} for _ in range(dwb.MAX_SEED_COUNT + 1)]
        )
    assert too_many.value.code == EXIT_PARSE

    with pytest.raises(FtwError) as too_big:
        dwb.save_seeds(ws, "demo", [{"input": "a" * (dwb.MAX_SEED_ITEM_BYTES + 1)}])
    assert too_big.value.code == EXIT_PARSE

    with pytest.raises(ValidationError):
        dwb.SampleEditPatch(content="a", unknown_field="nope")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        dwb.SampleEditPatch(content="x" * (dwb.MAX_SAMPLE_CONTENT_BYTES + 1))

    with pytest.raises(ValidationError):
        dwb.SampleEditPatch(reasoning_content="y" * (dwb.MAX_SAMPLE_REASONING_BYTES + 1))

    for bad_id in ("..", "a..b", "a/b", "a b", "", "x" * 129, "a\nb"):
        with pytest.raises(FtwError) as bad_exc:
            dwb.validate_sample_id(bad_id)
        assert bad_exc.value.code == EXIT_PARSE

    assert dwb.validate_sample_id("seed_01:abc-2.x") == "seed_01:abc-2.x"


def test_plan_seed_generation_zero_network(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unconf = dwb.plan_seed_generation(ws, "demo", dwb.SeedGenOptions(goal="客服问答", count=5))
    assert unconf["configured"] is False
    assert unconf["requires_confirm"] is True
    assert unconf["warnings"]

    _write_teacher_slot(ws)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("plan_seed_generation must not hit network")

    monkeypatch.setattr(httpx, "Client", _boom)
    plan = dwb.plan_seed_generation(ws, "demo", dwb.SeedGenOptions(goal="客服问答", count=5))
    assert plan["configured"] is True
    assert plan["has_api_key"] is True
    assert plan["requires_confirm"] is True
    assert plan["estimated_tokens_out"] > 0

    with pytest.raises(FtwError) as bad_count:
        dwb.plan_seed_generation(ws, "demo", dwb.SeedGenOptions(goal="目标", count=101))
    assert bad_count.value.code == EXIT_PARSE


def test_generate_seeds_requires_confirm_and_blocks_redirect(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_teacher_slot(ws)
    with pytest.raises(FtwError) as unconfirmed:
        dwb.generate_seeds(ws, "demo", dwb.SeedGenOptions(goal="退货", count=2, confirm=False))
    assert unconfirmed.value.code == EXIT_APPROVAL

    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "https://evil.example.com/steal"},
            text="not-json",
        )

    monkeypatch.setattr(dwb, "HTTP_TRANSPORT", httpx.MockTransport(_redirect_handler))
    with pytest.raises(FtwError) as redir_exc:
        dwb.generate_seeds(ws, "demo", dwb.SeedGenOptions(goal="退货", count=2, confirm=True))
    assert redir_exc.value.code == EXIT_TEACHER
    assert "重定向" in redir_exc.value.message


def test_generate_seeds_openai_anthropic_loopback_and_scrubbing(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    real_client = httpx.Client

    class _SpyClient:
        def __init__(self, **kwargs: Any) -> None:
            seen.append(
                {
                    "trust_env": kwargs.get("trust_env"),
                    "timeout": kwargs.get("timeout"),
                    "follow_redirects": kwargs.get("follow_redirects"),
                }
            )
            self._inner = real_client(**kwargs)

        def __enter__(self) -> httpx.Client:
            return self._inner.__enter__()

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

    monkeypatch.setattr(httpx, "Client", _SpyClient)

    # 1) OpenAI cloud request
    captured: list[httpx.Request] = []
    _write_teacher_slot(
        ws,
        provider="openai",
        base_url="https://api.example.com/v1",
        model="m1",
        api_key="sk-secret-openai-999",
    )

    def _openai_ok(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        payload = {"choices": [{"message": {"content": '[{"input":"问题A"},{"input":"问题B"}]'}}]}
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(dwb, "HTTP_TRANSPORT", httpx.MockTransport(_openai_ok))
    res = dwb.generate_seeds(
        ws, "demo", dwb.SeedGenOptions(goal="售后", count=2, confirm=True, timeout_s=45)
    )
    assert res["generated"] == 2
    assert captured[-1].url == httpx.URL("https://api.example.com/v1/chat/completions")
    assert captured[-1].headers["authorization"] == "Bearer sk-secret-openai-999"
    assert seen[-1] == {"trust_env": True, "timeout": 45, "follow_redirects": False}

    # 2) Anthropic request + append + snapshot
    _write_teacher_slot(
        ws,
        provider="anthropic",
        base_url="https://api.anthropic.com",
        model="claude-x",
        api_key="sk-ant-secret-888",
    )

    def _anthropic_ok(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        payload = {"content": [{"type": "text", "text": '```json\n[{"input":"问题C"}]\n```'}]}
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(dwb, "HTTP_TRANSPORT", httpx.MockTransport(_anthropic_ok))
    res2 = dwb.generate_seeds(
        ws, "demo", dwb.SeedGenOptions(goal="售后", count=1, append=True, confirm=True)
    )
    assert res2["generated"] == 1
    assert res2["count"] == 3
    assert res2["snapshot"] is not None
    assert captured[-1].url == httpx.URL("https://api.anthropic.com/v1/messages")
    assert captured[-1].headers["x-api-key"] == "sk-ant-secret-888"
    assert captured[-1].headers["anthropic-version"] == settings.ANTHROPIC_VERSION

    # 3) Loopback ollama with empty key -> trust_env=False and NO auth header
    _write_teacher_slot(
        ws, provider="ollama", base_url="http://127.0.0.1:11434/v1", model="qwen", api_key=""
    )
    monkeypatch.setattr(dwb, "HTTP_TRANSPORT", httpx.MockTransport(_openai_ok))
    dwb.generate_seeds(ws, "demo", dwb.SeedGenOptions(goal="本地", count=2, confirm=True))
    assert seen[-1]["trust_env"] is False
    assert "authorization" not in captured[-1].headers
    assert "x-api-key" not in captured[-1].headers

    # 4) Oversized streaming response rejected
    def _huge(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * (dwb.SEED_GEN_MAX_RESPONSE_BYTES + 10))

    monkeypatch.setattr(dwb, "HTTP_TRANSPORT", httpx.MockTransport(_huge))
    with pytest.raises(FtwError) as huge_exc:
        dwb.generate_seeds(ws, "demo", dwb.SeedGenOptions(goal="过大", count=1, confirm=True))
    assert huge_exc.value.code == EXIT_TEACHER

    # 5) Error scrubs secret key
    _write_teacher_slot(
        ws,
        provider="openai",
        base_url="https://api.example.com/v1",
        model="m1",
        api_key="sk-leak-check-7777",
    )

    def _err_leak(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="bad key sk-leak-check-7777")

    monkeypatch.setattr(dwb, "HTTP_TRANSPORT", httpx.MockTransport(_err_leak))
    with pytest.raises(FtwError) as leak_exc:
        dwb.generate_seeds(ws, "demo", dwb.SeedGenOptions(goal="报错", count=1, confirm=True))
    assert "sk-leak-check-7777" not in leak_exc.value.message

    audits = _audit_records(ws)
    assert any(row["action"] == "distill.generate_seeds" for row in audits)


def test_edit_and_delete_sample_immutable_versions_and_audit(ws: Path) -> None:
    rows = [
        {
            "id": "s-1",
            "input": "问题一",
            "content": "原答复",
            "reasoning_content": "原思考",
            "status": "ok",
            "trace_source": "raw",
            "verdict": "pass",
            "judge": {"cost": 0.01, "currency": "USD"},
            "cost": 0.02,
            "currency": "USD",
        },
        {
            "id": "s-2",
            "input": "问题二",
            "content": "答复二",
            "reasoning_content": "",
            "status": "failed",
            "trace_source": "none",
            "verdict": "fail",
            "error": "timeout",
        },
    ]
    v1_path = _write_trace(ws, "demo", "v001.jsonl", rows)
    v1_bytes = v1_path.read_bytes()

    edited = dwb.edit_sample(
        ws, "demo", "s-1", dwb.SampleEditPatch(content="新答复", reasoning_content="新思考")
    )
    assert edited["trace_file"] == "v002.jsonl"
    assert edited["edited_from"] == "v001.jsonl"
    assert v1_path.read_bytes() == v1_bytes
    v2_path = v1_path.parent / "v002.jsonl"
    v2_bytes = v2_path.read_bytes()
    v2_rows = [json.loads(line) for line in v2_bytes.decode("utf-8").splitlines()]
    assert v2_rows[0]["content"] == "新答复"
    assert v2_rows[0]["edited_from"] == "v001.jsonl"
    assert v2_rows[0]["edited_at"]

    deleted = dwb.delete_sample(ws, "demo", "s-2")
    assert deleted["trace_file"] == "v003.jsonl"
    assert deleted["removed"] == 1
    assert deleted["remaining"] == 1
    assert v1_path.read_bytes() == v1_bytes
    assert v2_path.read_bytes() == v2_bytes

    listed = dwb.list_samples(ws, "demo", dwb.SampleQueryOptions())
    assert listed["trace_file"] == "v003.jsonl"
    assert listed["total"] == 1
    assert listed["samples"][0]["content"] == "新答复"
    assert listed["samples"][0]["judge_cost"] == 0.01
    assert listed["samples"][0]["judge_currency"] == "USD"

    audits = _audit_records(ws)
    assert [row["action"] for row in audits] == ["distill.edit_sample", "distill.delete_sample"]
    assert audits[0]["sample_id"] == "s-1"
    assert audits[1]["sample_id"] == "s-2"


def test_read_distill_report_has_no_markdown_and_scrubs_secrets(ws: Path) -> None:
    empty = dwb.read_distill_report(ws, "demo")
    assert empty == {"present": False, "report": None}

    _write_teacher_slot(ws, api_key="sk-secret-report-5555")
    report_path = ws / "projects" / "demo" / "reports" / "distill.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({"provider": "openai", "note": "key sk-secret-report-5555"}),
        encoding="utf-8",
    )
    loaded = dwb.read_distill_report(ws, "demo")
    assert loaded["present"] is True
    assert "markdown" not in loaded
    assert "sk-secret-report-5555" not in json.dumps(loaded["report"])
