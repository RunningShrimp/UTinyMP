"""M4-B 桌面控制面后端单测：FTFLOW_WEB_TOKEN 环境兜底与 GET /api/desktop/status。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ftflow import __version__
from ftflow.api import routes_ops
from ftflow.api.app import create_app
from ftflow.cli import _cmd_ops
from ftflow.cli.main import CliContext
from ftflow.core import jobs
from ftflow.core.errors import EXIT_CONFIG, EXIT_OK, FtwError


def _make_web_args(**overrides: Any) -> argparse.Namespace:
    defaults: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": 18080,
        "token": "",
        "static": None,
        "app": False,
        "open": False,
        "as_json": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _make_ctx(root: Path, emitted: list[dict[str, Any]]) -> CliContext:
    def _emit(
        as_json: bool,
        *,
        ok: bool,
        code: int,
        message: str,
        lines: list[str] | None = None,
        **extra: Any,
    ) -> None:
        emitted.append(
            {
                "as_json": as_json,
                "ok": ok,
                "code": code,
                "message": message,
                "lines": lines or [],
                "extra": extra,
            }
        )

    return CliContext(
        emit=_emit,
        project_root=lambda: root,
        project_dir=lambda name: root / "projects" / name,
        write_json=lambda *_a, **_kw: None,
        confirm=lambda *_a, **_kw: True,
        resolve_static=lambda _raw: None,
        start_detached=lambda *_a, **_kw: None,  # type: ignore[arg-type,return-value]
        diagnosis_line=lambda *_a, **_kw: "",
    )


def _patch_web_runtime(monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]) -> None:
    def fake_create_app(root: Path, token: str | None, static: Path | None) -> dict[str, Any]:
        captured["root"] = root
        captured["token"] = token
        captured["static"] = static
        return {"app": True}

    def fake_run(app: Any, *, host: str, port: int, log_level: str) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port
        captured["log_level"] = log_level

    monkeypatch.setattr("ftflow.api.app.create_app", fake_create_app)
    monkeypatch.setattr("uvicorn.run", fake_run)


def test_cmd_web_reads_env_token_without_exposing_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ftflow.yaml").write_text("workspace: demo\n", encoding="utf-8")
    secret = "env-secret-token-xyz-987"
    monkeypatch.setenv("FTFLOW_WEB_TOKEN", f"  {secret}  ")
    captured: dict[str, Any] = {}
    emitted: list[dict[str, Any]] = []
    _patch_web_runtime(monkeypatch, captured)

    code = _cmd_ops.cmd_web(
        _make_web_args(host="0.0.0.0", as_json=True), _make_ctx(tmp_path, emitted)
    )

    assert code == EXIT_OK
    assert captured["token"] == secret
    assert captured["host"] == "0.0.0.0"
    rendered = json.dumps(emitted, ensure_ascii=False)
    assert secret not in rendered


def test_cmd_web_cli_token_takes_precedence_over_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ftflow.yaml").write_text("workspace: demo\n", encoding="utf-8")
    cli_secret = "cli-token-wins-123"
    env_secret = "env-token-ignored-456"
    monkeypatch.setenv("FTFLOW_WEB_TOKEN", env_secret)
    captured: dict[str, Any] = {}
    emitted: list[dict[str, Any]] = []
    _patch_web_runtime(monkeypatch, captured)

    code = _cmd_ops.cmd_web(
        _make_web_args(token=f" {cli_secret} "), _make_ctx(tmp_path, emitted)
    )

    assert code == EXIT_OK
    assert captured["token"] == cli_secret
    rendered = json.dumps(emitted, ensure_ascii=False)
    assert cli_secret not in rendered
    assert env_secret not in rendered


def test_cmd_web_rejects_non_loopback_without_cli_or_env_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ftflow.yaml").write_text("workspace: demo\n", encoding="utf-8")
    monkeypatch.delenv("FTFLOW_WEB_TOKEN", raising=False)
    emitted: list[dict[str, Any]] = []

    with pytest.raises(FtwError, match="非本机监听必须带 --token"):
        _cmd_ops.cmd_web(_make_web_args(host="0.0.0.0"), _make_ctx(tmp_path, emitted))


def test_cmd_web_rejects_whitespace_only_env_token_on_non_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ftflow.yaml").write_text("workspace: demo\n", encoding="utf-8")
    monkeypatch.setenv("FTFLOW_WEB_TOKEN", "   ")
    emitted: list[dict[str, Any]] = []

    with pytest.raises(FtwError, match="非本机监听必须带 --token"):
        _cmd_ops.cmd_web(_make_web_args(host="0.0.0.0"), _make_ctx(tmp_path, emitted))


def test_cmd_web_rejects_control_chars_in_cli_or_env_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ftflow.yaml").write_text("workspace: demo\n", encoding="utf-8")
    emitted: list[dict[str, Any]] = []

    monkeypatch.delenv("FTFLOW_WEB_TOKEN", raising=False)
    with pytest.raises(FtwError, match="控制字符") as cli_exc:
        _cmd_ops.cmd_web(_make_web_args(token="abc\r\n"), _make_ctx(tmp_path, emitted))
    assert cli_exc.value.code == EXIT_CONFIG

    monkeypatch.setenv("FTFLOW_WEB_TOKEN", "abc\r\n")
    with pytest.raises(FtwError, match="控制字符") as env_exc:
        _cmd_ops.cmd_web(_make_web_args(token=""), _make_ctx(tmp_path, emitted))
    assert env_exc.value.code == EXIT_CONFIG


def test_desktop_status_requires_bearer_when_guarded(tmp_path: Path) -> None:
    app = create_app(tmp_path, token="desk-tok-1")
    app.state.pipeline_worker_enabled = False
    client = TestClient(app)

    unauth = client.get("/api/desktop/status")
    assert unauth.status_code == 401

    wrong = client.get("/api/desktop/status", headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 401

    ok = client.get("/api/desktop/status", headers={"Authorization": "Bearer desk-tok-1"})
    assert ok.status_code == 200
    body = ok.json()
    assert body == {
        "ok": True,
        "version": __version__,
        "active_jobs_count": 0,
        "active_jobs": [],
        "r1_safe_quit": True,
        "r1_notice": routes_ops.DESKTOP_R1_NOTICE,
    }


def test_desktop_status_caps_active_jobs_at_20(tmp_path: Path) -> None:
    total = 25
    for idx in range(total):
        job_id = f"job-desk-{idx:02d}"
        log_path = f"state/logs/{job_id}.log"
        abs_log = tmp_path / log_path
        abs_log.parent.mkdir(parents=True, exist_ok=True)
        abs_log.write_text("", encoding="utf-8")
        jobs.create_job(tmp_path, job_id, f"proj-{idx}", "train", "cmd", log_path)
        jobs.mark_running(tmp_path, job_id)
    # 已终结任务不得计入 active_jobs。
    done_log = tmp_path / "state/logs/job-done.log"
    done_log.write_text("", encoding="utf-8")
    jobs.create_job(tmp_path, "job-done", "proj-done", "eval", "cmd", "state/logs/job-done.log")
    jobs.mark_running(tmp_path, "job-done")
    jobs.mark_finished(tmp_path, "job-done", 0)

    app = create_app(tmp_path, token="desk-tok-2")
    app.state.pipeline_worker_enabled = False
    client = TestClient(app)

    resp = client.get("/api/desktop/status", headers={"Authorization": "Bearer desk-tok-2"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["version"] == __version__
    assert data["active_jobs_count"] == total
    assert len(data["active_jobs"]) == routes_ops.DESKTOP_ACTIVE_JOBS_LIMIT
    assert data["r1_safe_quit"] is True
    assert "R1" in data["r1_notice"]
    for item in data["active_jobs"]:
        assert set(item.keys()) == {"id", "project", "kind", "status"}
        assert item["status"] in {"running", "lost"}
    assert SimpleNamespace(**data).active_jobs_count == total
