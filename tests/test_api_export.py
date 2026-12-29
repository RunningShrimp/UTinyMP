"""M1-E Task 3 导出/验收/Sweep API 单测（OQ-01, REQ-EXP-101~103）。"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import jobs, llama_cpp, model_export, sweep
from ftflow.core.workspace import init_workspace, new_project


def _make_app(tmp_path: Path) -> tuple[Path, Path, TestClient]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服问答", None)
    adapter = project / "artifacts" / "adapters" / "exp-001"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 8}), encoding="utf-8"
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter-weights")
    app = create_app(root, token="secret-tok")
    client = TestClient(app)
    client.headers.update({"Authorization": "Bearer secret-tok"})
    return root, project, client


def test_llama_cpp_status_and_install_idempotency_survives_project_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """llama_cpp:install 为全局幂等键，删除工程不误清；model_export:demo 必须被清。"""
    root, _project, client = _make_app(tmp_path)

    status_resp = client.get("/api/llama-cpp/status")
    assert status_resp.status_code == 200
    status = status_resp.json()
    assert status["manifest_verified"] is True
    assert status["download_available"] is True
    assert status["pinned_tag"] == "b13801"
    assert status["env_var"] == "FTFLOW_LLAMA_CPP_DIR"

    # confirm=False -> 409 (EXIT_APPROVAL=6)
    r_unconfirmed = client.post(
        "/api/llama-cpp/install",
        json={"confirm": False},
        headers={"Idempotency-Key": "inst-1"},
    )
    assert r_unconfirmed.status_code == 409
    assert r_unconfirmed.json()["code"] == 6

    # confirm=True + unverified manifest -> 422 (EXIT_PREFLIGHT=10), no network call
    platform_key = llama_cpp.detect_platform_key()
    monkeypatch.setitem(
        llama_cpp.RELEASE_MANIFEST,
        platform_key,
        llama_cpp.ReleaseAsset(tag="b13801", platform_key=platform_key, verified=False),
    )
    r_unverified = client.post(
        "/api/llama-cpp/install",
        json={"confirm": True},
        headers={"Idempotency-Key": "inst-2"},
    )
    assert r_unverified.status_code == 422
    assert r_unverified.json()["code"] == 10
    assert "FTFLOW_LLAMA_CPP_DIR" in (r_unverified.json().get("hint") or "")

    # 全局幂等键不被 clear_project_idempotency 误清，model_export:demo 会被清理
    jobs.idempotency_claim(root, "llama_cpp:install", "global-k", fingerprint="fp1")
    jobs.idempotency_claim(root, "model_export:demo", "proj-k", fingerprint="fp2")
    assert "model_export:" in jobs._EXACT_PROJECT_SCOPE_PREFIXES
    assert "llama_cpp:install" not in jobs._EXACT_PROJECT_SCOPE_PREFIXES
    jobs.clear_project_idempotency(root, "demo")
    found_global, _ = jobs.idempotency_lookup(
        root, "llama_cpp:install", "global-k", fingerprint="fp1"
    )
    found_proj, _ = jobs.idempotency_lookup(root, "model_export:demo", "proj-k", fingerprint="fp2")
    assert found_global is True
    assert found_proj is False
    assert llama_cpp.RELEASE_MANIFEST


def test_model_export_routes_dry_run_background_list_and_stream_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dry_run 免幂等键；真实导出走 start_detached；下载剔除 cmd.json 并防穿越/软链。"""
    root, project, client = _make_app(tmp_path)

    # dry_run=true 免 Idempotency-Key
    dry = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "gguf", "quant": "q4_k_m", "dry_run": True},
    )
    assert dry.status_code == 200
    body = dry.json()
    assert body["dry_run"] is True
    assert body["export_id"] == "exp-001-gguf-q4_k_m"
    assert "template" in body

    # 拒绝客户端传 out_dir (extra=forbid -> 422)
    bad = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged", "out_dir": "/tmp/evil", "dry_run": True},
    )
    assert bad.status_code == 422

    # 真实导出缺少 Idempotency-Key -> 400
    no_key = client.post("/api/projects/demo/model/exports", json={"format": "merged"})
    assert no_key.status_code == 400

    # 模拟 describe + start_detached
    captured: dict[str, Any] = {}

    def _fake_describe(
        _root: Path, _name: str, *, options: model_export.ExportOptions
    ) -> tuple[str, str, list[str], dict[str, Any]]:
        return (
            model_export.KIND_MODEL_EXPORT,
            f"ftflow model export demo --format {options.fmt}",
            ["python", "-m", "ftflow.runtime.model_export_cli"],
            {
                "export_id": "exp-001-merged",
                "output_dir": "artifacts/exports/exp-001-merged",
                "template": "qwen",
                "template_warning": None,
                "commands": ["export"],
            },
        )

    def _fake_start(
        ws_root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
        **_kw: Any,
    ) -> jobs.Job:
        captured.update({"kind": kind, "command": command, "argv": argv})
        jid = jobs.next_id()
        return jobs.create_job(
            ws_root, jid, name, kind, command, f"state/logs/{jid}.log", argv=argv
        )

    monkeypatch.setattr(model_export, "describe_model_export", _fake_describe)
    monkeypatch.setattr("ftflow.supervisor.service.start_detached", _fake_start)
    started = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged"},
        headers={"Idempotency-Key": "exp-run-1"},
    )
    assert started.status_code == 202
    assert captured["kind"] == "model.export"
    assert started.json()["job"]["kind"] == "model.export"

    # 造一份导出产物（故意把 cmd.json 塞进 manifest.files 验证被剔除！）
    exp_dir = project / "artifacts" / "exports" / "exp-001-ollama-q4_k_m"
    exp_dir.mkdir(parents=True)
    gguf_file = exp_dir / "model-q4_k_m.gguf"
    gguf_file.write_bytes(b"GGUF-DATA-123")
    (exp_dir / "Modelfile").write_text("FROM ./model-q4_k_m.gguf\n", encoding="utf-8")
    (exp_dir / "cmd.json").write_text('{"argv_steps": ["/secret/path"]}', encoding="utf-8")
    (exp_dir / "secret.bin").write_bytes(b"unmanifested")
    (exp_dir / "link.gguf").symlink_to(tmp_path / "outside-target")
    manifest = {
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "adapter": "artifacts/adapters/exp-001",
        "format": "ollama",
        "quant": "q4_k_m",
        "template": "qwen",
        "cleaned_intermediate": ["model-f16.gguf"],
        "created_at": "2026-12-26T10:00:00+00:00",
        "files": [
            {"path": "model-q4_k_m.gguf", "size": 13, "sha256": "abc"},
            {"path": "cmd.json", "size": 31, "sha256": "def"},
            {"path": "link.gguf", "size": 1, "sha256": "ghi"},
        ],
    }
    (exp_dir / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    listed = client.get("/api/projects/demo/model/exports")
    assert listed.status_code == 200
    items = listed.json()["exports"]
    assert len(items) == 1
    assert items[0]["cleaned_intermediate"] == ["model-f16.gguf"]
    assert items[0]["git_ignored"] is True
    file_paths = [f["path"] for f in items[0]["files"]]
    assert "model-q4_k_m.gguf" in file_paths
    assert "cmd.json" not in file_paths

    # 正常流式下载 + 安全响应头
    dl = client.get(
        "/api/projects/demo/model/exports/exp-001-ollama-q4_k_m/files/model-q4_k_m.gguf"
    )
    assert dl.status_code == 200
    assert dl.content == b"GGUF-DATA-123"
    assert dl.headers["x-content-type-options"] == "nosniff"
    assert dl.headers["cache-control"] == "no-store"
    assert dl.headers["content-disposition"].startswith('attachment; filename="')

    # Modelfile 和 export_manifest.json 允许下载
    assert (
        client.get("/api/projects/demo/model/exports/exp-001-ollama-q4_k_m/files/Modelfile").status_code
        == 200
    )
    assert (
        client.get(
            "/api/projects/demo/model/exports/exp-001-ollama-q4_k_m/files/export_manifest.json"
        ).status_code
        == 200
    )

    # 显式拒绝 cmd.json、未登记文件、穿越、反斜杠、软链
    assert (
        client.get("/api/projects/demo/model/exports/exp-001-ollama-q4_k_m/files/cmd.json").status_code
        == 404
    )
    assert (
        client.get("/api/projects/demo/model/exports/exp-001-ollama-q4_k_m/files/secret.bin").status_code
        == 404
    )
    assert (
        client.get("/api/projects/demo/model/exports/exp-001-ollama-q4_k_m/files/link.gguf").status_code
        in (400, 404, 422)
    )
    assert (
        client.get("/api/projects/demo/model/exports/exp-001-ollama-q4_k_m/files/..%2F..%2Fproject.yaml").status_code
        in (400, 404, 422)
    )
    assert (
        client.get("/api/projects/demo/model/exports/exp-001-ollama-q4_k_m/files/a%5Cb").status_code
        in (400, 404, 422)
    )


def test_verify_route_static_and_standalone_g1_g6(tmp_path: Path) -> None:
    """verify 路由支持静态检查与 standalone G1–G6。"""
    _root, _project, client = _make_app(tmp_path)

    r_static = client.post("/api/projects/demo/verify", json={"standalone": False})
    assert r_static.status_code == 200
    static_body = r_static.json()
    assert static_body["standalone"] is False
    assert set(("SPEC", "G1", "G2", "G3", "G4", "G5", "G6")).issubset(static_body["checks"].keys())
    assert "ftflow verify demo" == static_body["cli"]

    r_full = client.post("/api/projects/demo/verify", json={"standalone": True})
    assert r_full.status_code == 200
    full_body = r_full.json()
    assert full_body["standalone"] is True
    assert full_body["ok"] is True
    assert full_body["cli"] == "ftflow verify demo --standalone"


def test_export_archive_excludes_secrets_data_artifacts_git_and_symlinks(
    tmp_path: Path,
) -> None:
    """骨架 ZIP 排除 .env/.env.*/pem/key/secrets.json/datasets/artifacts/.git 及全部软链。"""
    _root, project, client = _make_app(tmp_path)
    (project / ".env").write_text("SECRET=1", encoding="utf-8")
    (project / ".env.local").write_text("SECRET=2", encoding="utf-8")
    (project / "id_rsa.pem").write_text("PEM", encoding="utf-8")
    (project / "priv.key").write_text("KEY", encoding="utf-8")
    (project / "secrets.json").write_text('{"k":"v"}', encoding="utf-8")
    (project / "datasets" / "source").mkdir(parents=True, exist_ok=True)
    (project / "datasets" / "source" / "raw.jsonl").write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("leaked", encoding="utf-8")
    (project / "evil_link.txt").symlink_to(outside)

    resp = client.get("/api/projects/demo/export/archive")
    assert resp.status_code == 200
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["cache-control"] == "no-store"
    assert resp.headers["content-disposition"] == 'attachment; filename="demo-project.zip"'

    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
        names = set(zf.namelist())
    assert "project.yaml" in names
    for forbidden in (
        ".env",
        ".env.local",
        "id_rsa.pem",
        "priv.key",
        "secrets.json",
        "evil_link.txt",
    ):
        assert forbidden not in names
    assert not any(n.startswith(("datasets/", "artifacts/", ".git/")) for n in names)


def test_export_archive_closes_temp_file_on_error_and_disconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ZIP 临时文件在构建异常与客户端断连（close）路径均显式关闭。"""
    from ftflow.api import routes_export
    from ftflow.core.errors import FtwError

    _root, project, _client = _make_app(tmp_path)
    created: list[Any] = []
    real_temp = routes_export.tempfile.TemporaryFile

    def _spy_temp(*args: Any, **kwargs: Any) -> Any:
        handle = real_temp(*args, **kwargs)
        created.append(handle)
        return handle

    monkeypatch.setattr(routes_export.tempfile, "TemporaryFile", _spy_temp)

    # 1) 构建失败时关闭 TemporaryFile
    monkeypatch.setattr(routes_export, "MAX_ARCHIVE_FILES", 0)
    with pytest.raises(FtwError):
        routes_export._build_project_zip(project)
    assert len(created) == 1 and created[0].closed is True

    # 2) 流式中断时关闭 TemporaryFile
    monkeypatch.setattr(routes_export, "MAX_ARCHIVE_FILES", 5000)
    tmp_handle = routes_export._build_project_zip(project)
    gen = routes_export._stream_temp_file(tmp_handle)
    next(gen)
    assert tmp_handle.closed is False
    gen.close()
    assert tmp_handle.closed is True


def test_sweeps_routes_reject_traversal_and_symlinks(tmp_path: Path) -> None:
    """sweep 列表/详情仅只读并拒绝非法 key 与软链逃逸。"""
    _root, project, client = _make_app(tmp_path)
    valid_key = "0123abcd"
    sw_dir = project / sweep.SWEEPS_DIR / valid_key
    sw_dir.mkdir(parents=True)
    (sw_dir / "sweep.json").write_text(
        json.dumps(
            {
                "key": valid_key,
                "models": ["m1"],
                "recipes": ["r1"],
                "combos": [],
                "succeeded": 0,
                "failed": 0,
                "finished_at": "2026-12-26T10:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    (sw_dir / "report.md").write_text("# report\n", encoding="utf-8")

    # 非法 key 与软链目录
    bad_dir = project / sweep.SWEEPS_DIR / "deadbeef"
    outside = tmp_path / "ext_sweep"
    outside.mkdir()
    (outside / "sweep.json").write_text("{}", encoding="utf-8")
    bad_dir.symlink_to(outside)

    listed = client.get("/api/projects/demo/sweeps")
    assert listed.status_code == 200
    assert [s["key"] for s in listed.json()["sweeps"]] == [valid_key]

    detail = client.get(f"/api/projects/demo/sweeps/{valid_key}")
    assert detail.status_code == 200
    assert detail.json()["report_md"] == "# report\n"

    assert client.get("/api/projects/demo/sweeps/deadbeef").status_code == 422
    assert client.get("/api/projects/demo/sweeps/not-hex!").status_code == 422
    assert client.get("/api/projects/demo/sweeps/..%2F..").status_code in (404, 422)


def test_all_nine_export_routes_require_auth(tmp_path: Path) -> None:
    """全部 9 条导出/验收/Sweep 路由在未携带有效 Bearer token 时必须返回 401。"""
    root, _project, _client = _make_app(tmp_path)
    anon = TestClient(create_app(root, token="secret-tok"))
    cases = [
        ("GET", "/api/llama-cpp/status"),
        ("POST", "/api/llama-cpp/install"),
        ("POST", "/api/projects/demo/model/exports"),
        ("GET", "/api/projects/demo/model/exports"),
        ("GET", "/api/projects/demo/model/exports/exp-001/files/model.gguf"),
        ("POST", "/api/projects/demo/verify"),
        ("GET", "/api/projects/demo/export/archive"),
        ("GET", "/api/projects/demo/sweeps"),
        ("GET", "/api/projects/demo/sweeps/0123abcd"),
    ]
    assert len(cases) == 9
    for method, url in cases:
        resp = anon.request(method, url, json={} if method == "POST" else None)
        assert resp.status_code == 401, f"{method} {url} -> {resp.status_code}"


def test_model_export_idempotency_replay_release_on_concurrent_and_scrub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /model/exports 支持幂等重放、并发退 17 释放键、软链工程拒写与响应脱敏。"""
    from ftflow.core.errors import EXIT_CONCURRENT, FtwError

    root, _project, client = _make_app(tmp_path)

    # 1) dry_run 响应须脱敏工作区绝对路径
    dry = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged", "dry_run": True},
    )
    assert dry.status_code == 200
    assert str(root.resolve()) not in dry.text
    assert str(root) not in dry.text

    def _fake_describe(
        _root: Path, _name: str, *, options: model_export.ExportOptions
    ) -> tuple[str, str, list[str], dict[str, Any]]:
        return (
            model_export.KIND_MODEL_EXPORT,
            f"ftflow model export demo --format {options.fmt} --root {root}",
            ["python", "-m", "ftflow.runtime.model_export_cli"],
            {
                "export_id": "exp-001-merged",
                "output_dir": "artifacts/exports/exp-001-merged",
                "template": "qwen",
                "template_warning": None,
                "commands": ["export"],
            },
        )

    calls = 0

    def _concurrent_then_ok(
        ws_root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
        **_kw: Any,
    ) -> jobs.Job:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise FtwError("busy", code=EXIT_CONCURRENT)
        jid = jobs.next_id()
        return jobs.create_job(
            ws_root, jid, name, kind, command, f"state/logs/{jid}.log", argv=argv
        )

    monkeypatch.setattr(model_export, "describe_model_export", _fake_describe)
    monkeypatch.setattr("ftflow.supervisor.service.start_detached", _concurrent_then_ok)

    # 2) 首次遇 EXIT_CONCURRENT=17 返回 409 并释放幂等键，同键重试可成功（202），再次重放返回 200
    first = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged"},
        headers={"Idempotency-Key": "exp-idem-1"},
    )
    assert first.status_code == 409
    assert first.json()["code"] == EXIT_CONCURRENT

    second = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged"},
        headers={"Idempotency-Key": "exp-idem-1"},
    )
    assert second.status_code == 202
    assert second.json()["replayed"] is False
    assert str(root) not in second.text
    assert str(root.resolve()) not in second.text
    job_id = second.json()["job"]["id"]

    replay = client.post(
        "/api/projects/demo/model/exports",
        json={"format": "merged"},
        headers={"Idempotency-Key": "exp-idem-1"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["job"]["id"] == job_id
    assert calls == 2

    # 3) 软链工程目录（指向外部 404 或内部兄弟工程 422）在认领幂等键之前即被拒绝
    outside = tmp_path / "ext_proj"
    outside.mkdir()
    (outside / "project.yaml").write_text("name: symproj\n", encoding="utf-8")
    (root / "projects" / "symproj").symlink_to(outside)
    sym_resp = client.post(
        "/api/projects/symproj/model/exports",
        json={"format": "merged"},
        headers={"Idempotency-Key": "sym-k"},
    )
    assert sym_resp.status_code == 404
    found_sym, _ = jobs.idempotency_lookup(root, "model_export:symproj", "sym-k", fingerprint="any")
    assert found_sym is False

    (root / "projects" / "sym-in").symlink_to(root / "projects" / "demo")
    sym_in_resp = client.post(
        "/api/projects/sym-in/model/exports",
        json={"format": "merged"},
        headers={"Idempotency-Key": "sym-in-k"},
    )
    assert sym_in_resp.status_code == 422
    found_in, _ = jobs.idempotency_lookup(
        root, "model_export:sym-in", "sym-in-k", fingerprint="any"
    )
    assert found_in is False


def test_case_insensitive_cmd_json_blocked_in_list_and_download(tmp_path: Path) -> None:
    """CMD.JSON 与 sub/CMD.JSON 在列表过滤与文件下载中均须拦截（APFS 大小写安全）。"""
    _root, project, client = _make_app(tmp_path)
    exp_dir = project / "artifacts" / "exports" / "exp-001-merged"
    (exp_dir / "sub").mkdir(parents=True)
    (exp_dir / "weights.bin").write_bytes(b"ok")
    (exp_dir / "CMD.JSON").write_text('{"secret": 1}', encoding="utf-8")
    (exp_dir / "sub" / "CMD.JSON").write_text('{"secret": 2}', encoding="utf-8")
    manifest = {
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "adapter": "artifacts/adapters/exp-001",
        "format": "merged",
        "created_at": "2026-12-26T10:00:00+00:00",
        "files": [
            {"path": "weights.bin", "size": 2, "sha256": "abc"},
            {"path": "CMD.JSON", "size": 13, "sha256": "def"},
            {"path": "sub/CMD.JSON", "size": 13, "sha256": "ghi"},
        ],
    }
    (exp_dir / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    listed = client.get("/api/projects/demo/model/exports")
    assert listed.status_code == 200
    paths_listed = [f["path"] for f in listed.json()["exports"][0]["files"]]
    assert paths_listed == ["weights.bin"]

    for target in ("CMD.JSON", "sub/CMD.JSON", "cmd.json", "sub/cmd.json"):
        resp = client.get(f"/api/projects/demo/model/exports/exp-001-merged/files/{target}")
        assert resp.status_code in (403, 404, 422), target


def test_sweep_routes_return_422_for_corrupt_nondict_or_oversized_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """损坏、非对象、超限 sweep.json 与超限 report.md 返回 422 而非 500；列表跳过坏记录。"""
    _root, project, client = _make_app(tmp_path)
    monkeypatch.setattr(sweep, "MAX_SUMMARY_BYTES", 64)
    monkeypatch.setattr(sweep, "MAX_REPORT_BYTES", 32)

    cases = {
        "11111111": ("{broken json", "ok"),
        "22222222": ("[1, 2, 3]", "ok"),
        "33333333": ('{"k": "' + "a" * 80 + '"}', "ok"),
        "44444444": ('{"key": "44444444"}', "r" * 40),
    }
    for key, (summary_text, report_text) in cases.items():
        sw_dir = project / sweep.SWEEPS_DIR / key
        sw_dir.mkdir(parents=True)
        (sw_dir / "sweep.json").write_text(summary_text, encoding="utf-8")
        (sw_dir / "report.md").write_text(report_text, encoding="utf-8")

    listed = client.get("/api/projects/demo/sweeps")
    assert listed.status_code == 200
    assert [s["key"] for s in listed.json()["sweeps"]] == ["44444444"]

    for key in cases:
        resp = client.get(f"/api/projects/demo/sweeps/{key}")
        assert resp.status_code == 422, f"{key} -> {resp.status_code}: {resp.text}"


def test_list_model_exports_relativizes_local_path_and_scrubs_manifest(tmp_path: Path) -> None:
    """GET /model/exports 不泄露宿主绝对路径与机密：local_path 为工作区相对路径。"""
    root, project, client = _make_app(tmp_path)
    exp_dir = project / "artifacts" / "exports" / "exp-001-merged"
    exp_dir.mkdir(parents=True)
    (exp_dir / "weights.bin").write_bytes(b"ok")
    secret = "sk-export-manifest-secret-123456"
    manifest = {
        "base_model": f"{root}/models/base",
        "adapter": "artifacts/adapters/exp-001",
        "format": "merged",
        "template_warning": f"path={root}/x token={secret}",
        "created_at": "2026-12-26T10:00:00+00:00",
        "files": [{"path": "weights.bin", "size": 2, "sha256": "abc"}],
    }
    (exp_dir / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    resp = client.get("/api/projects/demo/model/exports")
    assert resp.status_code == 200
    assert str(root) not in resp.text
    assert str(root.resolve()) not in resp.text
    assert secret not in resp.text
    item = resp.json()["exports"][0]
    assert item["local_path"] == "projects/demo/artifacts/exports/exp-001-merged"


