"""M2-B Task 2 单测：KIND_MODEL_PULL、model.pull.progress 信号、CLI、Worker 与模型 API。"""

from __future__ import annotations

import ast
import inspect
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ftflow.api.app import create_app
from ftflow.core import jobs, model_pull, models, runner, settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_RUNTIME, EXIT_SOURCE, FtwError
from ftflow.core.workspace import init_workspace, new_project
from ftflow.supervisor import monitor, service, worker


def _make_app(tmp_path: Path) -> tuple[Path, Path, TestClient]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "模型拉取测试", None)
    app = create_app(root, token="api-secret")
    client = TestClient(app)
    client.headers.update({"Authorization": "Bearer api-secret"})
    return root, project, client


def _set_project_model(project: Path, model_id: str, source: str) -> None:
    spec_path = project / "project.yaml"
    text = spec_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    out: list[str] = []
    in_model = False
    replaced = False
    for line in lines:
        if line.startswith("model:"):
            in_model = True
            out.append(line)
            continue
        if in_model and line and not line.startswith(" "):
            in_model = False
        if in_model and line.strip().startswith("id:"):
            out.append(f"  id: {model_id}")
            replaced = True
            continue
        if in_model and line.strip().startswith("source:"):
            out.append(f"  source: {source}")
            continue
        out.append(line)
    assert replaced, "project.yaml 应包含 model.id"
    spec_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def test_model_pull_progress_signal_and_nine_event_lock(tmp_path: Path) -> None:
    """保持 ADR-0021 的 9 个核心事件锁定，AUX 通道与校验/写入均支持 model.pull.progress。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")

    assert len(monitor.SIGNAL_MODELS) == 9
    assert len(monitor.ALL_SIGNAL_EVENTS) == 9
    assert monitor.EVENT_MODEL_PULL_PROGRESS == "model.pull.progress"
    assert monitor.EVENT_MODEL_PULL_PROGRESS not in monitor.ALL_SIGNAL_EVENTS
    assert monitor.EVENT_MODEL_PULL_PROGRESS in monitor.ALL_JOB_SIGNAL_MODELS

    row = {
        "seq": 1,
        "event": monitor.EVENT_MODEL_PULL_PROGRESS,
        "at": "2026-12-27T00:00:00+00:00",
        "job_id": "job-pull-1",
        "project": "demo",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "source": "hf",
        "bytes_done": 1024,
        "bytes_total": None,
        "percent": None,
        "speed_bps": 512.0,
        "eta_s": None,
        "files_done": 1,
        "files_total": 3,
        "current_file": "config.json",
    }
    validated = monitor.validate_signal(row)
    assert validated["event"] == "model.pull.progress"
    assert validated["bytes_total"] is None
    assert "dedup_key" not in validated

    ok = monitor.append_signal(
        root,
        "job-pull-1",
        monitor.EVENT_MODEL_PULL_PROGRESS,
        {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "source": "hf",
            "bytes_done": 2048,
            "bytes_total": 4096,
            "percent": 50.0,
            "speed_bps": 1024.0,
            "eta_s": 2.0,
            "files_done": 1,
            "files_total": 2,
            "current_file": "model.safetensors",
        },
        project="demo",
    )
    assert ok is True
    saved = monitor.read_signals(root, "job-pull-1")
    assert len(saved) == 1
    assert saved[0]["event"] == "model.pull.progress"
    assert saved[0]["percent"] == 50.0

    base_kwargs: dict[str, Any] = {
        "seq": 1,
        "at": "2026-12-27T00:00:00+00:00",
        "job_id": "j1",
        "model_id": "org/m",
        "source": "hf",
        "bytes_done": 0,
    }
    with pytest.raises(ValidationError):
        monitor.ModelPullProgressSignal(**{**base_kwargs, "bytes_done": -1})
    with pytest.raises(ValidationError):
        monitor.ModelPullProgressSignal(**{**base_kwargs, "bytes_total": -1})
    with pytest.raises(ValidationError):
        monitor.ModelPullProgressSignal(**{**base_kwargs, "eta_s": -0.1})
    with pytest.raises(ValidationError):
        monitor.ModelPullProgressSignal(**{**base_kwargs, "percent": 100.1})
    with pytest.raises(ValidationError):
        monitor.ModelPullProgressSignal(**{**base_kwargs, "current_file": "a" * 257})


def test_model_pull_cli_purity_and_throttle(capsys: pytest.CaptureFixture[str]) -> None:
    """model_pull_cli 不得 import ftflow.supervisor，并按 0.5s/1%/文件边界/100% 节流。"""
    cli_path = Path("src/ftflow/runtime/model_pull_cli.py")
    tree = ast.parse(cli_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(name.startswith("ftflow.supervisor") for name in imported)

    from ftflow.runtime import model_pull_cli

    now = [10.0]
    emitter = model_pull_cli._ProgressEmitter(
        "Qwen/Qwen2.5-0.5B",
        "hf",
        clock=lambda: now[0],
        secrets=(),
    )

    def _tick(
        bytes_done: int,
        percent: float | None,
        files_done: int = 0,
        current_file: str = "a.bin",
    ) -> model_pull.PullProgress:
        return model_pull.PullProgress(
            bytes_done=bytes_done,
            bytes_total=1000,
            percent=percent,
            speed_bps=100.0,
            eta_s=5.0,
            files_done=files_done,
            files_total=2,
            current_file=current_file,
        )

    assert emitter.emit(_tick(10, 1.0)) is True
    # < 0.5s, < 1% -> skip
    now[0] = 10.2
    assert emitter.emit(_tick(15, 1.5)) is False
    # >= 0.5s, unchanged (bytes_done, files_done, current_file) -> skip
    now[0] = 11.0
    assert emitter.emit(_tick(10, 1.0)) is False
    # >= 0.5s and changed bytes_done -> emit
    assert emitter.emit(_tick(16, 1.6)) is True
    # < 0.5s and >= 1% delta -> emit
    now[0] = 11.1
    assert emitter.emit(_tick(30, 3.0)) is True
    # < 0.5s and current_file changed -> emit
    now[0] = 11.15
    assert emitter.emit(_tick(31, 3.1, current_file="b.bin")) is True
    # < 0.5s and files_done changed -> emit
    now[0] = 11.2
    assert emitter.emit(_tick(31, 3.1, files_done=1, current_file="b.bin")) is True
    # Final 100.0% emits once even if < 0.5s and < 1% delta
    emitter.emit(_tick(995, 99.5, files_done=1, current_file="b.bin"))
    now[0] = 11.25
    assert emitter.emit(_tick(1000, 100.0, files_done=2, current_file="")) is True
    # Duplicate unchanged final tick skipped
    now[0] = 12.0
    assert emitter.emit(_tick(1000, 100.0, files_done=2, current_file="")) is False

    out_lines = [
        line for line in capsys.readouterr().out.splitlines() if line.strip()
    ]
    assert len(out_lines) == 7
    assert all(line.startswith("[model-pull-progress] ") for line in out_lines)


def test_model_pull_cli_nonfinite_scrub_and_exit_convergence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NaN/Inf 归一化且 allow_nan=False，敏感词脱敏，EXIT_RUNTIME/Exception 收敛至 EXIT_SOURCE。"""
    from ftflow.runtime import model_pull_cli

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    secret = "tok-super-secret-xyz"
    emitter = model_pull_cli._ProgressEmitter(
        f"org/{secret}",
        "hf",
        clock=lambda: 1.0,
        secrets=(secret,),
    )
    bad_tick = model_pull.PullProgress(
        bytes_done=100,
        bytes_total=200,
        percent=math.nan,
        speed_bps=math.inf,
        eta_s=-math.inf,
        files_done=0,
        files_total=1,
        current_file=f"{secret}/" + ("x" * 300),
    )
    assert emitter.emit(bad_tick) is True
    line = capsys.readouterr().out.strip()
    assert secret not in line
    payload = json.loads(line.removeprefix("[model-pull-progress] "))
    assert payload["percent"] is None
    assert payload["speed_bps"] == 0.0
    assert payload["eta_s"] is None
    assert len(payload["current_file"]) <= 256

    argv = [
        str(root),
        "demo",
        "--job-id",
        "job-1",
        "--model-id",
        "Qwen/Qwen2.5-0.5B",
        "--source",
        "hf",
    ]
    monkeypatch.setattr(
        model_pull,
        "pull_model",
        lambda _req: (_ for _ in ()).throw(
            FtwError(f"boom {secret}", code=EXIT_RUNTIME, hint="hf_secretToken123456")
        ),
    )
    monkeypatch.setattr(settings, "secret_values_for_scrub", lambda _r: (secret,))
    assert model_pull_cli.main(argv) == EXIT_SOURCE
    err = capsys.readouterr().err
    assert secret not in err
    assert "hf_secretToken123456" not in err

    monkeypatch.setattr(
        model_pull,
        "pull_model",
        lambda _req: (_ for _ in ()).throw(RuntimeError(f"unexpected {secret}")),
    )
    assert model_pull_cli.main(argv) == EXIT_SOURCE
    err2 = capsys.readouterr().err
    assert secret not in err2


def test_worker_run_child_scrubs_whitelists_caps_and_isolates_signals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """worker._run_child 精确 5 参数、先脱敏再解析、丢弃信封伪造字段、截断并隔离写入异常。"""
    sig = inspect.signature(worker._run_child)
    assert list(sig.parameters.keys()) == ["argv", "project_dir", "log", "root", "signal_ctx"]

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "worker test", None)
    secret = "raw-hf-secret-9988"
    monkeypatch.setattr(settings, "merged_hub_env", lambda _r: (dict(), (secret,)))

    job = jobs.create_job(
        root,
        "job-worker-pull",
        "demo",
        runner.KIND_MODEL_PULL,
        "pull",
        "state/logs/job-worker-pull.log",
        argv=["true"],
        run_dir=None,
    )
    jobs.mark_running(root, job.id)

    seen_loads: list[str] = []
    real_loads = json.loads

    def _spy_loads(s: str, *args: Any, **kwargs: Any) -> Any:
        seen_loads.append(s)
        return real_loads(s, *args, **kwargs)

    monkeypatch.setattr(worker.json, "loads", _spy_loads)

    script = (
        "import json\n"
        "p1 = {\n"
        "  'seq': 999, 'event': 'job.finished', 'at': '1999-01-01T00:00:00+00:00',\n"
        "  'job_id': 'spoof-job', 'project': 'spoof-proj', 'dedup_key': 'spoof',\n"
        f"  'model_id': 'Qwen/{secret}', 'source': 'hf', 'bytes_done': 50,\n"
        "  'bytes_total': 100, 'percent': 50.0, 'speed_bps': 10.0, 'eta_s': 5.0,\n"
        "  'files_done': 0, 'files_total': 2, 'current_file': 'a' * 400,\n"
        "}\n"
        "print('[model-pull-progress] ' + json.dumps(p1))\n"
        f"print('[model-pull-progress] {{bad-json {secret}')\n"
        "p2 = {\n"
        "  'model_id': 'Qwen/ok', 'source': 'hf', 'bytes_done': 100,\n"
        "  'bytes_total': 100, 'percent': 100.0, 'speed_bps': 20.0, 'eta_s': 0.0,\n"
        "  'files_done': 2, 'files_total': 2, 'current_file': '',\n"
        "}\n"
        "print('[model-pull-progress] ' + json.dumps(p2))\n"
        f"print('plain line {secret}')\n"
    )
    buf = io.StringIO()
    rc = worker._run_child(
        [sys.executable, "-c", script], project, buf, root=root, signal_ctx=(root, job)
    )
    assert rc == 0
    assert seen_loads and all(secret not in item for item in seen_loads)
    log_text = buf.getvalue()
    assert secret not in log_text
    assert '"bytes_done": 50' not in log_text
    assert "[model-pull]" in log_text
    assert "plain line" in log_text

    rows = monitor.read_signals(root, job.id)
    assert len(rows) == 2
    assert rows[0]["seq"] == 1
    assert rows[0]["event"] == "model.pull.progress"
    assert rows[0]["job_id"] == job.id
    assert rows[0]["project"] == "demo"
    assert "dedup_key" not in rows[0]
    assert secret not in rows[0]["model_id"]
    assert len(rows[0]["current_file"]) == 256
    assert rows[1]["seq"] == 2
    assert rows[1]["percent"] == 100.0

    # 隔离 monitor.append_signal 的 ValueError / OSError / FtwError
    for exc in (ValueError("bad"), OSError("disk"), FtwError("locked", code=EXIT_CONFIG)):
        monkeypatch.setattr(
            monitor,
            "append_signal",
            lambda *_a, _e=exc, **_kw: (_ for _ in ()).throw(_e),
        )
        one_line = (
            "print('[model-pull-progress] ' + "
            "'{\"model_id\":\"o/m\",\"source\":\"hf\",\"bytes_done\":1}')\n"
        )
        assert (
            worker._run_child(
                [sys.executable, "-c", one_line],
                project,
                io.StringIO(),
                root=root,
                signal_ctx=(root, job),
            )
            == 0
        )


def test_worker_run_with_restart_passes_signal_ctx_and_no_auto_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NO_AUTO_RESTART_KINDS 含 KIND_MODEL_PULL，且 _run_with_restart 两次调用都传 signal_ctx。"""
    assert runner.KIND_MODEL_PULL in worker.NO_AUTO_RESTART_KINDS
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    new_project(root, "demo", "restart test", None)

    pull_job = jobs.create_job(
        root,
        "job-pull-nr",
        "demo",
        runner.KIND_MODEL_PULL,
        "pull",
        "state/logs/job-pull-nr.log",
        argv=["false"],
        run_dir=None,
    )
    jobs.mark_running(root, pull_job.id)
    ctxs: list[Any] = []

    def _spy_child(*_a: Any, **kw: Any) -> int:
        ctxs.append(kw.get("signal_ctx"))
        return 9

    monkeypatch.setattr(worker, "_run_child", _spy_child)
    hb = worker._Heartbeat(root, pull_job.id, 1, 1)
    code, restarts = worker._run_with_restart(root, pull_job, ["false"], io.StringIO(), hb)
    assert code == 9
    assert restarts == 0
    assert ctxs == [(root, pull_job)]

    build_job = jobs.create_job(
        root,
        "job-build-r",
        "demo",
        runner.KIND_BUILD,
        "build",
        "state/logs/job-build-r.log",
        argv=["false"],
        run_dir=None,
    )
    jobs.mark_running(root, build_job.id)
    build_ctxs: list[Any] = []
    calls = [0]

    def _spy_retry_child(*_a: Any, **kw: Any) -> int:
        build_ctxs.append(kw.get("signal_ctx"))
        calls[0] += 1
        return 9 if calls[0] == 1 else 0

    monkeypatch.setattr(worker, "_run_child", _spy_retry_child)
    monkeypatch.setattr(worker.time, "sleep", lambda _s: None)
    monkeypatch.setattr(worker, "_others_in_group", lambda: [])
    hb2 = worker._Heartbeat(root, build_job.id, 1, 1)
    code2, restarts2 = worker._run_with_restart(root, build_job, ["false"], io.StringIO(), hb2)
    assert code2 == 0
    assert restarts2 == 1
    assert build_ctxs == [(root, build_job), (root, build_job)]


def test_runner_and_service_model_pull_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """describe_for_kind 推导 root、无 GPU 锁、超时、run_dir=None 与 --job-id 注入。"""
    assert runner.KIND_MODEL_PULL == "model.pull"
    assert runner.TIMEOUT_BY_KIND[runner.KIND_MODEL_PULL] == models.DOWNLOAD_TIMEOUT_S
    assert runner.lock_resources(runner.KIND_MODEL_PULL, "demo", "all") == ("project-demo",)

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "runner test", None)
    _set_project_model(project, "Qwen/Qwen2.5-0.5B-Instruct", "hf")

    kind, _cmd, argv = runner.describe_for_kind(project, runner.KIND_MODEL_PULL)
    assert kind == runner.KIND_MODEL_PULL
    assert "ftflow.runtime.model_pull_cli" in argv
    assert str(root) in argv
    assert "demo" in argv
    assert "--model-id" in argv and "Qwen/Qwen2.5-0.5B-Instruct" in argv
    assert "--source" in argv and "hf" in argv

    orphan = tmp_path / "orphan" / "demo"
    orphan.mkdir(parents=True)
    with pytest.raises(FtwError):
        runner.describe_for_kind(orphan, runner.KIND_MODEL_PULL)

    class _DummyChild:
        pid = 12345

    monkeypatch.setattr(service, "_spawn_worker", lambda *_a, **_kw: _DummyChild())
    monkeypatch.setattr(service, "_child_pgid", lambda _c: 12345)
    started = service.start_detached(
        root, "demo", runner.KIND_MODEL_PULL, "pull demo", argv=argv
    )
    assert started.run_dir is None
    assert started.argv is not None
    assert started.argv.count("--job-id") == 1
    assert "--job-id" in started.argv and started.id in started.argv
    assert not list((project / "experiments").glob("exp-*"))


def test_api_models_pull_validation_replay_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /models/pull 校验幂等键、严格白名单拒绝 local/http、安全 ID/rev、重放与失败释放。"""
    root, project, client = _make_app(tmp_path)

    # 缺 Idempotency-Key -> 400
    assert client.post("/api/projects/demo/models/pull", json={}).status_code == 400

    # 请求覆盖 local / http -> 422
    for bad_src in ("local", "http"):
        resp = client.post(
            "/api/projects/demo/models/pull",
            json={"source": bad_src},
            headers={"Idempotency-Key": f"bad-{bad_src}"},
        )
        assert resp.status_code == 422

    # project.yaml 为 local / http 且无覆盖 -> 422
    for bad_src in ("local", "http"):
        _set_project_model(project, "Qwen/Qwen2.5-0.5B-Instruct", bad_src)
        resp = client.post(
            "/api/projects/demo/models/pull",
            json={},
            headers={"Idempotency-Key": f"yaml-{bad_src}"},
        )
        assert resp.status_code == 422

    # 非法 model_id / revision / extra 字段 -> 422
    _set_project_model(project, "Qwen/Qwen2.5-0.5B-Instruct", "hf")
    for body in (
        {"model_id": "../evil"},
        {"model_id": "Qwen/foo?bar=1"},
        {"revision": "../main"},
        {"revision": "bad/rev"},
        {"extra": 1},
    ):
        resp = client.post(
            "/api/projects/demo/models/pull",
            json=body,
            headers={"Idempotency-Key": "bad-body"},
        )
        assert resp.status_code == 422

    # 失败时释放幂等键，后续重试可成功
    monkeypatch.setattr(
        service,
        "start_detached",
        lambda *_a, **_kw: (_ for _ in ()).throw(FtwError("busy", code=17)),
    )
    r_fail = client.post(
        "/api/projects/demo/models/pull",
        json={"source": "hf", "model_id": "Qwen/Qwen2.5-0.5B-Instruct"},
        headers={"Idempotency-Key": "pull-key-1"},
    )
    assert r_fail.status_code == 409

    # 正常启动 202 + 幂等重放 200
    calls: list[dict[str, Any]] = []

    def _fake_start(
        ws_root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
    ) -> jobs.Job:
        calls.append({"kind": kind, "command": command, "argv": argv})
        job = jobs.create_job(
            ws_root,
            "job-api-pull-1",
            name,
            kind,
            command,
            "state/logs/job-api-pull-1.log",
            argv=argv,
            run_dir=None,
        )
        jobs.mark_running(ws_root, job.id)
        return jobs.get_job(ws_root, job.id)

    monkeypatch.setattr(service, "start_detached", _fake_start)
    r_ok = client.post(
        "/api/projects/demo/models/pull",
        json={"source": "hf", "model_id": "Qwen/Qwen2.5-0.5B-Instruct"},
        headers={"Idempotency-Key": "pull-key-1"},
    )
    assert r_ok.status_code == 202
    ok_body = r_ok.json()
    assert ok_body["job_id"] == "job-api-pull-1"
    assert ok_body["kind"] == runner.KIND_MODEL_PULL
    assert ok_body["status"] == "running"
    assert ok_body["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert ok_body["source"] == "hf"
    assert ok_body["sse_url"] == "/api/projects/demo/jobs/job-api-pull-1/events"
    assert len(calls) == 1

    r_replay = client.post(
        "/api/projects/demo/models/pull",
        json={"source": "hf", "model_id": "Qwen/Qwen2.5-0.5B-Instruct"},
        headers={"Idempotency-Key": "pull-key-1"},
    )
    assert r_replay.status_code == 200
    assert r_replay.json()["replayed"] is True
    assert r_replay.json()["job_id"] == "job-api-pull-1"
    assert len(calls) == 1


def test_api_models_cache_and_idempotency_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /models/cache 反映缓存变化并脱敏，clear_project_idempotency 清理两个新前缀。"""
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf"))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "empty-ms"))
    root, project, client = _make_app(tmp_path)
    _set_project_model(project, "Qwen/Qwen2.5-0.5B-Instruct", "hf")

    r_bad = client.get(
        "/api/projects/demo/models/cache",
        params={"model_id": "../evil", "source": "hf"},
    )
    assert r_bad.status_code == 422

    r_miss = client.get("/api/projects/demo/models/cache")
    assert r_miss.status_code == 200
    assert r_miss.json()["cached"] is False

    snap = (
        root / "cache" / "hf" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "r1"
    )
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    r_hit = client.get("/api/projects/demo/models/cache")
    assert r_hit.status_code == 200
    hit_body = r_hit.json()
    assert hit_body["cached"] is True
    assert hit_body["source"] == "hf"
    assert hit_body["files"] == 1
    assert str(root) not in str(hit_body.get("path") or "")

    assert "model_pull:" in jobs._EXACT_PROJECT_SCOPE_PREFIXES
    assert "data:hub_import:" in jobs._EXACT_PROJECT_SCOPE_PREFIXES
    jobs.idempotency_claim(root, "model_pull:demo", "k1", fingerprint="fp1")
    jobs.idempotency_claim(root, "data:hub_import:demo", "k2", fingerprint="fp2")
    jobs.clear_project_idempotency(root, "demo")
    assert jobs.idempotency_lookup(root, "model_pull:demo", "k1", fingerprint="fp1") == (
        False,
        None,
    )
    assert jobs.idempotency_lookup(root, "data:hub_import:demo", "k2", fingerprint="fp2") == (
        False,
        None,
    )


def test_model_pull_progress_signal_rejects_non_finite() -> None:
    """ModelPullProgressSignal 拒绝 percent/speed_bps/eta_s 上的 NaN/Inf/-Inf。"""
    base: dict[str, Any] = {
        "seq": 1,
        "at": "2026-12-27T00:00:00+00:00",
        "job_id": "j1",
        "model_id": "org/m",
        "source": "hf",
        "bytes_done": 1,
    }
    for field in ("percent", "speed_bps", "eta_s"):
        for bad in (float("inf"), float("-inf"), float("nan")):
            with pytest.raises(ValidationError):
                monitor.ModelPullProgressSignal(**{**base, field: bad})


def test_model_pull_cli_main_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """model_pull_cli.main 成功返回 0 并输出脱敏汇总行。"""
    from ftflow.runtime import model_pull_cli

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    monkeypatch.setattr(
        model_pull,
        "pull_model",
        lambda _req: {
            "id": "Qwen/Qwen2.5-0.5B",
            "source": "hf",
            "revision": "main",
            "files": 3,
            "bytes": 4096,
        },
    )
    argv = [
        str(root),
        "demo",
        "--job-id",
        "job-ok",
        "--model-id",
        "Qwen/Qwen2.5-0.5B",
        "--source",
        "hf",
    ]
    assert model_pull_cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "model=Qwen/Qwen2.5-0.5B source=hf revision=main files=3 bytes=4096" in out


def test_worker_ignores_pull_progress_on_non_pull_job(tmp_path: Path) -> None:
    """非 KIND_MODEL_PULL 任务不得拦截 [model-pull-progress] 行或伪造信号。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "gate test", None)
    log_rel = "state/logs/job-train-spoof.log"
    job = jobs.create_job(
        root, "job-train-spoof", "demo", runner.KIND_TRAIN, "train", log_rel, argv=["true"]
    )
    jobs.mark_running(root, job.id)
    spoof = (
        '[model-pull-progress] {"model_id":"o/m","source":"hf",'
        '"bytes_done":100,"percent":100.0,"files_done":1,"files_total":1}'
    )
    log_path = root / log_rel
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        rc = worker._run_child(
            [sys.executable, "-c", f"print({spoof!r})"],
            project,
            handle,
            root=root,
            signal_ctx=(root, job),
        )
    assert rc == 0
    assert spoof in log_path.read_text(encoding="utf-8")
    assert monitor.read_signals(root, job.id) == []


def test_worker_rejects_nonfinite_and_skips_summary_on_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """拒绝 Infinity/NaN（不置 warned_signal、不打 inf%），append_signal 抛 ValueError 跳过汇总。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    job = jobs.create_job(
        root, "job-nf", "demo", runner.KIND_MODEL_PULL, "pull", "state/logs/job-nf.log"
    )
    state = worker._PullLogState(())
    buf = io.StringIO()
    for bad in ("Infinity", "-Infinity", "NaN"):
        line = (
            f'[model-pull-progress] {{"model_id":"o/m","source":"hf",'
            f'"bytes_done":10,"percent":{bad},"files_done":1,"files_total":1}}\n'
        )
        worker._handle_pull_progress_line(line, buf, (root, job), state)
    assert state.warned_signal is False
    assert "inf%" not in buf.getvalue().lower()
    assert "忽略非法进度行" in buf.getvalue()
    assert monitor.read_signals(root, job.id) == []

    err_buf = io.StringIO()
    err_state = worker._PullLogState(())
    monkeypatch.setattr(
        monitor, "append_signal", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("bad"))
    )
    valid_line = (
        '[model-pull-progress] {"model_id":"o/m","source":"hf",'
        '"bytes_done":10,"percent":100.0,"files_done":1,"files_total":1}\n'
    )
    worker._handle_pull_progress_line(valid_line, err_buf, (root, job), err_state)
    assert err_state.warned_signal is True
    assert "[model-pull] o/m" not in err_buf.getvalue()


def test_worker_log_pull_summary_sanitizes_controls() -> None:
    """_log_pull_summary 剥离 CR/LF 与控制字符并截断 model_id/source/current_file 至 256 字符。"""
    sum_buf = io.StringIO()
    sum_state = worker._PullLogState(())
    long_id = "org\r\n\x07\x7f/" + ("m" * 300)
    worker._log_pull_summary(
        {
            "model_id": long_id,
            "source": "hf\r\n",
            "current_file": "a\nb\rc\x7f",
            "files_done": 1,
            "files_total": 1,
            "percent": 100.0,
        },
        sum_buf,
        sum_state,
    )
    out = sum_buf.getvalue()
    assert out.count("\n") == 1
    assert "\r" not in out and "\x07" not in out and "\x7f" not in out
    assert "source=hf " in out and "file=abc" in out
    assert len(out.split(" source=")[0].removeprefix("[model-pull] ")) == 256


def test_api_models_cache_explicit_id_and_local_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """显式 query.model_id/hf_id 无条件校验返回 422；local 项目省略 model_id 仍返回 200。"""
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf"))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "empty-ms"))
    _root, project, client = _make_app(tmp_path)
    for params in (
        {"model_id": "../evil", "source": "local"},
        {"model_id": "../evil", "source": "http"},
        {"hf_id": "../evil"},
    ):
        assert client.get("/api/projects/demo/models/cache", params=params).status_code == 422

    _set_project_model(project, str(tmp_path / "missing-local"), "local")
    resp = client.get("/api/projects/demo/models/cache")
    assert resp.status_code == 200
    assert resp.json()["cached"] is False


def test_api_models_pull_unknown_and_resolved_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """未知工程 404；解析后指纹使 {} 与显式参数互认重放，改 project.yaml 后重放 {} 返回 409。"""
    _root, project, client = _make_app(tmp_path)
    _set_project_model(project, "Qwen/Qwen2.5-0.5B-Instruct", "hf")
    assert (
        client.post(
            "/api/projects/missing/models/pull",
            json={},
            headers={"Idempotency-Key": "k-missing"},
        ).status_code
        == 404
    )

    calls: list[str] = []

    def _fake_start(
        ws_root: Path, name: str, kind: str, command: str, *, argv: list[str] | None = None
    ) -> jobs.Job:
        calls.append(name)
        job = jobs.create_job(
            ws_root, "job-fp-1", name, kind, command, "state/logs/job-fp-1.log", argv=argv
        )
        jobs.mark_running(ws_root, job.id)
        return jobs.get_job(ws_root, job.id)

    monkeypatch.setattr(service, "start_detached", _fake_start)
    r1 = client.post(
        "/api/projects/demo/models/pull", json={}, headers={"Idempotency-Key": "fp-k1"}
    )
    assert r1.status_code == 202
    r2 = client.post(
        "/api/projects/demo/models/pull",
        json={"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "source": "hf"},
        headers={"Idempotency-Key": "fp-k1"},
    )
    assert r2.status_code == 200
    assert r2.json()["replayed"] is True

    _set_project_model(project, "Qwen/Qwen2.5-1.5B-Instruct", "hf")
    r3 = client.post(
        "/api/projects/demo/models/pull", json={}, headers={"Idempotency-Key": "fp-k1"}
    )
    assert r3.status_code == 409
    assert len(calls) == 1
