"""两阶段造数据工作台 HTTP API 测试（M2-A Task 3，TDD）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import distill_workbench as dwb
from ftflow.core import jobs, runner, settings
from ftflow.core.workspace import init_workspace, new_project
from ftflow.runtime import distill


@pytest.fixture()
def ws(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服", None)
    project = tmp_path / "projects" / "demo"
    teacher = project / "distill" / "teacher.yaml"
    teacher.parent.mkdir(parents=True, exist_ok=True)
    teacher.write_text(
        "provider: ollama\nmodel: llama3\nbase_url: http://127.0.0.1:11434/v1\n"
        "api_key_env: ''\noutput:\n  include_reasoning: false\n",
        encoding="utf-8",
    )
    return tmp_path


def _write_trace(root: Path, rows: list[dict[str, Any]], version: str = "v001.jsonl") -> Path:
    traces_dir = root / "projects" / "demo" / "distill" / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    path = traces_dir / version
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _start_active_job(root: Path) -> str:
    jid = jobs.next_id()
    jobs.create_job(root, jid, "demo", runner.KIND_DISTILL, "echo hi", f"state/logs/{jid}.log")
    jobs.mark_running(root, jid)
    return jid


def test_seeds_crud_and_generate_idempotency(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(create_app(ws))

    initial = client.get("/api/projects/demo/distill/seeds")
    assert initial.status_code == 200
    assert initial.json()["count"] >= 0

    put1 = client.put(
        "/api/projects/demo/distill/seeds",
        json={"seeds": [{"id": "s1", "input": "问题一"}]},
        headers={"Idempotency-Key": "seeds-1"},
    )
    assert put1.status_code == 200
    assert put1.json()["count"] == 1

    replay = client.put(
        "/api/projects/demo/distill/seeds",
        json={"seeds": [{"id": "s1", "input": "问题一"}]},
        headers={"Idempotency-Key": "seeds-1"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True

    conflict = client.put(
        "/api/projects/demo/distill/seeds",
        json={"seeds": [{"id": "s1", "input": "不同"}]},
        headers={"Idempotency-Key": "seeds-1"},
    )
    assert conflict.status_code == 409

    # dry_run exempt from Idempotency-Key
    dry = client.post(
        "/api/projects/demo/distill/seeds/generate",
        json={"goal": "客服退换货", "count": 2, "dry_run": True},
    )
    assert dry.status_code == 200
    assert dry.json()["requires_confirm"] is True

    # non-dry-run requires Idempotency-Key and confirm
    no_key = client.post(
        "/api/projects/demo/distill/seeds/generate",
        json={"goal": "客服退换货", "count": 2, "confirm": True},
    )
    assert no_key.status_code == 400

    settings.update_settings(
        ws,
        settings.SettingsPatch(
            distill_teacher=settings.LlmSlotPatch(
                provider="ollama", base_url="http://127.0.0.1:11434/v1", model="qwen"
            )
        ),
    )
    unconf = client.post(
        "/api/projects/demo/distill/seeds/generate",
        json={"goal": "客服退换货", "count": 2, "confirm": False},
        headers={"Idempotency-Key": "gen-1"},
    )
    assert unconf.status_code == 409

    monkeypatch.setattr(
        dwb,
        "HTTP_TRANSPORT",
        httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": '[{"input":"退货流程"},{"input":"换货条件"}]'
                            }
                        }
                    ]
                },
            )
        ),
    )
    gen = client.post(
        "/api/projects/demo/distill/seeds/generate",
        json={"goal": "客服退换货", "count": 2, "confirm": True, "append": True},
        headers={"Idempotency-Key": "gen-2"},
    )
    assert gen.status_code == 200
    assert gen.json()["generated"] == 2
    assert gen.json()["count"] == 3


def test_distill_report_reuses_render_report(ws: Path) -> None:
    client = TestClient(create_app(ws))
    missing = client.get("/api/projects/demo/distill/report")
    assert missing.status_code == 200
    assert missing.json()["present"] is False

    report_path = ws / "projects" / "demo" / "reports" / "distill.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "provider": "ollama",
                "teacher_model": "llama3",
                "samples": 2,
                "done": 2,
                "failed": 0,
                "cached": 0,
                "cost": 0.0,
                "currency": "USD",
                "tokens_in": 10,
                "tokens_out": 20,
                "pass_rate": 1.0,
                "degraded": 0,
                "truncated": 0,
                "duplicate_rate": 0.0,
                "params_hash": "abc",
                "prompt_version": "v1",
                "price_source": "local",
                "rejected": {},
            }
        ),
        encoding="utf-8",
    )
    expected_md = distill.render_report(ws / "projects" / "demo")
    res = client.get("/api/projects/demo/distill/report")
    assert res.status_code == 200
    body = res.json()
    assert body["present"] is True
    assert body["markdown"] == expected_md


def test_samples_query_edit_delete_and_invalid_id_before_idempotency(ws: Path) -> None:
    v1 = _write_trace(
        ws,
        [
            {
                "id": "s-1",
                "input": "问题一",
                "content": "完整内容一",
                "reasoning_content": "完整思考一",
                "status": "ok",
                "trace_source": "raw",
                "verdict": "pass",
                "judge": {"score": 5, "cost": 0.0, "currency": "USD"},
                "cost": 0.0,
                "currency": "USD",
            },
            {
                "id": "s-2",
                "input": "问题二",
                "content": "",
                "reasoning_content": "",
                "status": "failed",
                "trace_source": "none",
                "verdict": "fail",
                "error": "rate limit",
            },
        ],
    )
    v1_bytes = v1.read_bytes()
    client = TestClient(create_app(ws))

    # Invalid sample_id rejected BEFORE idempotency claim
    bad_put = client.put(
        "/api/projects/demo/distill/samples/a..b",
        json={"content": "x"},
        headers={"Idempotency-Key": "bad-id-key"},
    )
    assert bad_put.status_code == 422
    found, _ = jobs.idempotency_lookup(ws, "distill_sample:demo:a..b", "bad-id-key")
    assert found is False

    bad_del = client.delete(
        "/api/projects/demo/distill/samples/a%2Fb",
        headers={"Idempotency-Key": "bad-del-key"},
    )
    assert bad_del.status_code in {404, 422}
    found_del, _ = jobs.idempotency_lookup(ws, "distill_sample:demo:a/b", "bad-del-key")
    assert found_del is False

    bad_space = client.delete(
        "/api/projects/demo/distill/samples/bad%20id",
        headers={"Idempotency-Key": "bad-space-key"},
    )
    assert bad_space.status_code == 422
    found_sp, _ = jobs.idempotency_lookup(ws, "distill_sample:demo:bad id", "bad-space-key")
    assert found_sp is False

    listing = client.get(
        "/api/projects/demo/distill/samples",
        params={"status": "ok", "source": "raw", "verdict": "pass", "offset": 0, "limit": 10},
    )
    assert listing.status_code == 200
    assert listing.json()["total"] == 1
    assert listing.json()["samples"][0]["content"] == "完整内容一"
    assert listing.json()["samples"][0]["reasoning_content"] == "完整思考一"
    assert listing.json()["samples"][0]["judge"]["score"] == 5

    edited = client.put(
        "/api/projects/demo/distill/samples/s-1",
        json={"content": "修订内容一"},
        headers={"Idempotency-Key": "edit-1"},
    )
    assert edited.status_code == 200
    assert edited.json()["trace_file"] == "v002.jsonl"
    assert v1.read_bytes() == v1_bytes

    deleted = client.delete(
        "/api/projects/demo/distill/samples/s-2",
        headers={"Idempotency-Key": "del-1"},
    )
    assert deleted.status_code == 200
    assert deleted.json()["trace_file"] == "v003.jsonl"
    assert v1.read_bytes() == v1_bytes


def test_package_confirm_version_norm_idle_release_and_warnings(ws: Path) -> None:
    _write_trace(
        ws,
        [
            {
                "id": "s1",
                "input": "问1",
                "content": "答1",
                "status": "ok",
                "trace_source": "none",
                "verdict": "pass",
            },
            {
                "id": "s2",
                "input": "问2",
                "content": "答2",
                "status": "ok",
                "trace_source": "none",
                "verdict": "pass",
            },
        ],
    )
    client = TestClient(create_app(ws))

    # confirm=false -> 409 & idempotency released
    unconf = client.post(
        "/api/projects/demo/distill/package",
        json={"confirm": False, "to_training": True},
        headers={"Idempotency-Key": "pkg-unconf"},
    )
    assert unconf.status_code == 409
    assert jobs.idempotency_lookup(ws, "distill_package:demo", "pkg-unconf")[0] is False

    # rows < 3 with to_training=True emits warning & auto-selects v001
    pkg1 = client.post(
        "/api/projects/demo/distill/package",
        json={"confirm": True, "to_training": True},
        headers={"Idempotency-Key": "pkg-1"},
    )
    assert pkg1.status_code == 200
    body1 = pkg1.json()
    assert body1["version"] == "v001"
    assert body1["rows"] == 2
    assert any("< 3" in w and "R2" in w for w in body1["warnings"])

    # explicit "1" normalizes to "v001" and returns 409 + releases key
    dup = client.post(
        "/api/projects/demo/distill/package",
        json={"version": "1", "confirm": True},
        headers={"Idempotency-Key": "pkg-dup"},
    )
    assert dup.status_code == 409
    assert jobs.idempotency_lookup(ws, "distill_package:demo", "pkg-dup")[0] is False

    # next omitted version auto-picks v002
    pkg2 = client.post(
        "/api/projects/demo/distill/package",
        json={"confirm": True, "to_training": False},
        headers={"Idempotency-Key": "pkg-2"},
    )
    assert pkg2.status_code == 200
    assert pkg2.json()["version"] == "v002"

    # active job blocks package via ensure_idle & releases key
    jid = _start_active_job(ws)
    busy = client.post(
        "/api/projects/demo/distill/package",
        json={"confirm": True},
        headers={"Idempotency-Key": "pkg-busy"},
    )
    assert busy.status_code == 409
    assert jobs.idempotency_lookup(ws, "distill_package:demo", "pkg-busy")[0] is False
    jobs.mark_finished(ws, jid, 0)

    # R2 overlap rollback when to_training=True (real audit.audit_overlaps across splits)
    overlap_rows = [
        {
            "id": f"r{i}",
            "input": "重复问",
            "content": f"答-{i}",
            "status": "ok",
            "trace_source": "none",
            "verdict": "pass",
        }
        for i in range(4)
    ]
    _write_trace(ws, overlap_rows, version="v002.jsonl")
    validated_train = ws / "projects" / "demo" / "datasets" / "validated" / "train.jsonl"
    prev_bytes = validated_train.read_bytes()
    leak_res = client.post(
        "/api/projects/demo/distill/package",
        json={"confirm": True, "to_training": True},
        headers={"Idempotency-Key": "pkg-leak"},
    )
    assert leak_res.status_code == 409
    assert validated_train.read_bytes() == prev_bytes
    assert jobs.idempotency_lookup(ws, "distill_package:demo", "pkg-leak")[0] is False


def test_package_audit_and_symlink_rejections(
    ws: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_trace(
        ws,
        [{"id": "s1", "input": "问1", "content": "答1", "status": "ok", "verdict": "pass"}],
    )
    client = TestClient(create_app(ws))

    # Successful package appends R4 audit record with version/to_training/rows/warnings
    ok = client.post(
        "/api/projects/demo/distill/package",
        json={"confirm": True, "to_training": True},
        headers={"Idempotency-Key": "pkg-audit-1"},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["audit_ref"] == "agent/audit/demo.jsonl"
    audit_path = ws / body["audit_ref"]
    audits = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    pkg_audits = [row for row in audits if row.get("action") == "distill.package_dataset"]
    assert len(pkg_audits) == 1
    assert pkg_audits[0]["version"] == "v001"
    assert pkg_audits[0]["to_training"] is True
    assert pkg_audits[0]["rows"] == 1
    assert pkg_audits[0]["warnings"] == body["warnings"]

    # Symlinked reports/distill.json must fail BEFORE distill.package_dataset runs
    called = False
    real_pkg = distill.package_dataset

    def _spy_pkg(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return real_pkg(*args, **kwargs)

    monkeypatch.setattr(distill, "package_dataset", _spy_pkg)
    outside = tmp_path_factory.mktemp("outside")
    outside_report = outside / "distill.json"
    outside_report.write_text("{}", encoding="utf-8")
    report_path = ws / "projects" / "demo" / "reports" / "distill.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        report_path.unlink()
    report_path.symlink_to(outside_report)
    sym_res = client.post(
        "/api/projects/demo/distill/package",
        json={"confirm": True},
        headers={"Idempotency-Key": "pkg-sym"},
    )
    assert sym_res.status_code == 422
    assert called is False
    assert jobs.idempotency_lookup(ws, "distill_package:demo", "pkg-sym")[0] is False
    assert not (ws / "projects" / "demo" / "datasets" / "processed" / "v002").exists()


@pytest.mark.parametrize(
    "rel_target",
    ["project.yaml", "distill/prompts", "distill/prompts/default.yaml"],
)
def test_package_rejects_project_yaml_and_prompts_symlinks(
    ws: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    rel_target: str,
) -> None:
    import shutil

    _write_trace(
        ws,
        [{"id": "s1", "input": "问1", "content": "答1", "status": "ok", "verdict": "pass"}],
    )
    outside = tmp_path_factory.mktemp("outside-pkg")
    target = ws / "projects" / "demo" / rel_target
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_dir():
        shutil.rmtree(target)
        ext = outside / "prompts"
        ext.mkdir()
        target.symlink_to(ext)
    else:
        if target.exists():
            target.unlink()
        ext = outside / target.name
        ext.write_text("dummy: 1\n", encoding="utf-8")
        target.symlink_to(ext)

    called = False

    def _spy_pkg(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(distill, "package_dataset", _spy_pkg)
    client = TestClient(create_app(ws))
    res = client.post(
        "/api/projects/demo/distill/package",
        json={"confirm": True},
        headers={"Idempotency-Key": f"pkg-sym-{rel_target.replace('/', '-')}"},
    )
    assert res.status_code == 422
    assert called is False


def test_sample_404_null_project_and_bind_failure_release(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(ws))

    # Null byte in project name -> 422 (never 500)
    null_res = client.get("/api/projects/de%00mo/distill/seeds")
    assert null_res.status_code == 422

    # Empty traces dir -> 404 and releases idempotency key
    empty_put = client.put(
        "/api/projects/demo/distill/samples/s-1",
        json={"content": "x"},
        headers={"Idempotency-Key": "empty-put"},
    )
    assert empty_put.status_code == 404
    assert jobs.idempotency_lookup(ws, "distill_sample:demo:s-1", "empty-put")[0] is False

    empty_del = client.delete(
        "/api/projects/demo/distill/samples/s-1",
        headers={"Idempotency-Key": "empty-del"},
    )
    assert empty_del.status_code == 404
    assert jobs.idempotency_lookup(ws, "distill_sample:demo:s-1", "empty-del")[0] is False

    # Non-empty trace with missing sample_id -> 404 and releases idempotency key
    _write_trace(ws, [{"id": "s-1", "input": "q", "content": "a", "status": "ok"}])
    miss_put = client.put(
        "/api/projects/demo/distill/samples/missing",
        json={"content": "x"},
        headers={"Idempotency-Key": "miss-put"},
    )
    assert miss_put.status_code == 404
    assert jobs.idempotency_lookup(ws, "distill_sample:demo:missing", "miss-put")[0] is False

    miss_del = client.delete(
        "/api/projects/demo/distill/samples/missing",
        headers={"Idempotency-Key": "miss-del"},
    )
    assert miss_del.status_code == 404
    assert jobs.idempotency_lookup(ws, "distill_sample:demo:missing", "miss-del")[0] is False

    # idempotency_bind failure releases claim
    def _boom_bind(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("bind failed")

    monkeypatch.setattr(jobs, "idempotency_bind", _boom_bind)
    err_client = TestClient(create_app(ws), raise_server_exceptions=False)
    res = err_client.put(
        "/api/projects/demo/distill/seeds",
        json={"seeds": [{"id": "s1", "input": "ok"}]},
        headers={"Idempotency-Key": "bind-fail"},
    )
    assert res.status_code == 500
    assert jobs.idempotency_lookup(ws, "distill_seeds:demo", "bind-fail")[0] is False
