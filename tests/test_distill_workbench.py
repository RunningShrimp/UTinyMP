"""核心层 distill_workbench 单元测试（M2-A Task 3，TDD）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from ftflow.core import distill_workbench as dwb
from ftflow.core import jobs, lifecycle, locks, runner, settings
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_PARSE,
    EXIT_TEACHER,
    FtwError,
)
from ftflow.core.workspace import init_workspace, new_project


@pytest.fixture(autouse=True)
def _stub_public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )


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

    for bad_id in (".", "..", "a..b", "a/b", "a b", "", "x" * 129, "a\nb"):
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
    res_ids = [row["id"] for row in res["seeds"]]
    assert len(res_ids) == len(set(res_ids))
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
    res2_ids = [row["id"] for row in res2["seeds"]]
    assert len(res2_ids) == len(set(res2_ids))
    assert res2["added_seeds"][0]["id"] not in set(res_ids)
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


def test_seed_id_uniqueness_and_append_dedupe(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FtwError) as dup_exc:
        dwb.save_seeds(
            ws, "demo", [{"id": "seed-001", "input": "A"}, {"id": "seed-001", "input": "B"}]
        )
    assert dup_exc.value.code == EXIT_CONFIG

    # Omitted ID must not collide with an explicit later seed-001
    dwb.save_seeds(ws, "demo", [{"input": "A"}, {"id": "seed-001", "input": "B"}])
    saved = dwb.load_seeds(ws, "demo")["seeds"]
    assert [row["id"] for row in saved] == ["seed-002", "seed-001"]

    # generate_seeds(append=True) reassigns colliding seed-001 and keeps valid seed-003 untouched
    _write_teacher_slot(
        ws, provider="ollama", base_url="http://127.0.0.1:11434/v1", model="qwen", api_key=""
    )

    def _dup_llm(request: httpx.Request) -> httpx.Response:
        content = '[{"id":"seed-001","input":"冲突"},{"id":"seed-003","input":"唯一"}]'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr(dwb, "HTTP_TRANSPORT", httpx.MockTransport(_dup_llm))
    res = dwb.generate_seeds(
        ws, "demo", dwb.SeedGenOptions(goal="目标", count=2, append=True, confirm=True)
    )
    all_ids = [row["id"] for row in res["seeds"]]
    assert len(all_ids) == len(set(all_ids)) == 4
    assert [row["id"] for row in res["added_seeds"]] == ["seed-004", "seed-003"]
    assert all(row["id"] in all_ids for row in res["added_seeds"])

    # Single-batch duplicate IDs returned by LLM are also deduplicated
    def _batch_dup_llm(request: httpx.Request) -> httpx.Response:
        content = '[{"id":"seed-001","input":"X"},{"id":"seed-001","input":"Y"}]'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr(dwb, "HTTP_TRANSPORT", httpx.MockTransport(_batch_dup_llm))
    batch = dwb.generate_seeds(
        ws, "demo", dwb.SeedGenOptions(goal="目标", count=2, append=False, confirm=True)
    )
    assert [row["id"] for row in batch["seeds"]] == ["seed-001", "seed-002"]


def test_seed_gen_whitespace_keys_and_content_length(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opts = dwb.SeedGenOptions(goal="问题", count=1, confirm=True)
    openai_cfg = settings.LlmSlotSettings(
        provider="openai", base_url="https://api.example.com/v1", model="m1"
    )
    _, oa_headers, _ = dwb._build_seed_gen_request(openai_cfg, "   ", opts, "问题")
    assert "Authorization" not in oa_headers

    anth_cfg = settings.LlmSlotSettings(
        provider="anthropic", base_url="https://api.anthropic.com", model="c1"
    )
    _, an_headers, _ = dwb._build_seed_gen_request(anth_cfg, " \t ", opts, "问题")
    assert "x-api-key" not in an_headers

    class _BoomStream(httpx.SyncByteStream):
        def __iter__(self) -> Any:
            raise AssertionError("body must not be read when Content-Length exceeds limit")

    _write_teacher_slot(
        ws, provider="ollama", base_url="http://127.0.0.1:11434/v1", model="qwen", api_key=""
    )
    monkeypatch.setattr(
        dwb,
        "HTTP_TRANSPORT",
        httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"Content-Length": str(dwb.SEED_GEN_MAX_RESPONSE_BYTES + 1)},
                stream=_BoomStream(),
            )
        ),
    )
    with pytest.raises(FtwError) as cl_exc:
        dwb.generate_seeds(ws, "demo", opts)
    assert cl_exc.value.code == EXIT_TEACHER


def test_seed_gen_single_resolve_and_chunk_size(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opts = dwb.SeedGenOptions(goal="问题", count=1, confirm=True)
    _write_teacher_slot(
        ws, provider="ollama", base_url="http://127.0.0.1:11434/v1", model="qwen", api_key=""
    )
    body = json.dumps({"choices": [{"message": {"content": '[{"input":"好"}]'}}]}).encode("utf-8")

    class _ChunkStream(httpx.SyncByteStream):
        def __iter__(self) -> Any:
            yield body

    resolve_calls = 0
    real_resolve = settings.resolve_slot

    def _spy_resolve(root: Path, slot: str) -> Any:
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(root, slot)

    seen_chunks: list[int | None] = []
    real_iter_bytes = httpx.Response.iter_bytes

    def _spy_iter(self: httpx.Response, chunk_size: int | None = None) -> Any:
        seen_chunks.append(chunk_size)
        return real_iter_bytes(self, chunk_size=chunk_size)

    monkeypatch.setattr(settings, "resolve_slot", _spy_resolve)
    monkeypatch.setattr(httpx.Response, "iter_bytes", _spy_iter)
    monkeypatch.setattr(
        dwb,
        "HTTP_TRANSPORT",
        httpx.MockTransport(lambda req: httpx.Response(200, stream=_ChunkStream())),
    )
    dwb.generate_seeds(ws, "demo", opts)
    assert resolve_calls == 1
    assert seen_chunks == [dwb.SEED_GEN_STREAM_CHUNK_BYTES]


def test_sample_audit_ref_not_found_and_max_bytes(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(dwb.SampleNotFoundError) as empty_edit:
        dwb.edit_sample(ws, "demo", "s-1", dwb.SampleEditPatch(content="x"))
    assert empty_edit.value.code == EXIT_CONFIG

    with pytest.raises(dwb.SampleNotFoundError) as empty_del:
        dwb.delete_sample(ws, "demo", "s-1")
    assert empty_del.value.code == EXIT_CONFIG

    v1 = _write_trace(
        ws, "demo", "v001.jsonl", [{"id": "s-1", "input": "q", "content": "a", "status": "ok"}]
    )
    seen_limits: list[int | None] = []
    real_read = dwb._read_jsonl_rows

    def _spy_read(path: Path, root: Path, *, max_bytes: int | None = None) -> list[dict[str, Any]]:
        seen_limits.append(max_bytes)
        return real_read(path, root, max_bytes=max_bytes)

    monkeypatch.setattr(dwb, "_read_jsonl_rows", _spy_read)
    monkeypatch.setattr(
        lifecycle, "append_project_audit", lambda *a, **kw: "agent/audit/custom.jsonl"
    )

    dwb.list_samples(ws, "demo", dwb.SampleQueryOptions())
    edited = dwb.edit_sample(ws, "demo", "s-1", dwb.SampleEditPatch(content="b"))
    assert edited["audit_ref"] == "agent/audit/custom.jsonl"
    assert edited["sample"]["audit_ref"] == "agent/audit/custom.jsonl"
    v2_row = json.loads((v1.parent / "v002.jsonl").read_text(encoding="utf-8").strip())
    assert v2_row["audit_ref"] == "agent/audit/custom.jsonl"

    with pytest.raises(dwb.SampleNotFoundError) as miss_del:
        dwb.delete_sample(ws, "demo", "missing")
    assert miss_del.value.code == EXIT_CONFIG
    assert seen_limits == [
        dwb.MAX_TRACES_FILE_BYTES,
        dwb.MAX_TRACES_FILE_BYTES,
        dwb.MAX_TRACES_FILE_BYTES,
    ]


@pytest.mark.parametrize("bad_id", ["a/b", "a\\b", ".", "..", "has space", "x" * 129])
def test_save_seeds_rejects_invalid_seed_ids(ws: Path, bad_id: str) -> None:
    with pytest.raises(FtwError) as exc:
        dwb.save_seeds(ws, "demo", [{"id": bad_id, "input": "合法问题"}])
    assert exc.value.code == EXIT_PARSE


def test_generate_seeds_sanitizes_invalid_llm_ids_without_collisions(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dwb.save_seeds(ws, "demo", [{"id": "seed-001", "input": "已有种子"}])
    _write_teacher_slot(ws)
    llm_rows = [
        {"id": "a/b", "input": "非法斜杠"},
        {"id": "seed-002", "input": "合法保留"},
        {"id": "..", "input": "非法点点"},
        {"id": "has space", "input": "非法空格"},
    ]
    payload = {"choices": [{"message": {"content": json.dumps(llm_rows, ensure_ascii=False)}}]}
    monkeypatch.setattr(
        dwb,
        "HTTP_TRANSPORT",
        httpx.MockTransport(lambda _req: httpx.Response(200, json=payload)),
    )
    res = dwb.generate_seeds(
        ws, "demo", dwb.SeedGenOptions(goal="测试", count=4, append=True, confirm=True)
    )
    added_ids = [row["id"] for row in res["added_seeds"]]
    assert added_ids[1] == "seed-002"
    assert len(set(res_ids := [row["id"] for row in res["seeds"]])) == len(res_ids)
    for sid in res_ids:
        assert dwb.validate_sample_id(sid) == sid


def test_plan_seed_generation_treats_whitespace_api_key_as_missing(ws: Path) -> None:
    _write_teacher_slot(ws, provider="openai", api_key="   ")
    plan = dwb.plan_seed_generation(ws, "demo", dwb.SeedGenOptions(goal="客服", count=3))
    assert plan["has_api_key"] is False
    assert any("API Key" in w for w in plan["warnings"])


def test_generate_seeds_blocks_ssrf_targets(ws: Path) -> None:
    opts = dwb.SeedGenOptions(goal="客服", count=1, confirm=True)
    settings_path = ws / "state" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    for provider, bad_url in (
        ("ollama", "http://169.254.169.254/latest/meta-data"),
        ("openai", "http://127.0.0.1:11434/v1"),
    ):
        # 直接落盘绕过 save-time 校验，验证 generate_seeds 运行时 SSRF 防线。
        settings_path.write_text(
            json.dumps(
                {
                    "distill_teacher": {
                        "provider": provider,
                        "base_url": bad_url,
                        "model": "m",
                    }
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(FtwError) as caught:
            dwb.generate_seeds(ws, "demo", opts)
        assert caught.value.code == EXIT_CONFIG
