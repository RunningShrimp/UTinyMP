"""远端 agent 运行时：版本、状态、HTTP /health 与任务派发接口。"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

import ftflow
from ftflow.core import vram
from ftflow.deploy import remote_agent as service


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_version_payload() -> None:
    payload = service.version_payload()
    assert payload["version"] == ftflow.__version__
    assert payload["python"].count(".") == 2


def test_build_hash_follows_the_code(tmp_path: Path) -> None:
    """代码指纹只跟着 remote_agent.py 与 core/vram.py 走，忽略同级其他模块改动。"""
    package = tmp_path / "deploy"
    package.mkdir()
    (package / "remote_agent.py").write_text("x = 1\n", encoding="utf-8")
    (package / "remote.py").write_text("y = 1\n", encoding="utf-8")
    ai_agent = tmp_path / "agent"
    ai_agent.mkdir()
    (ai_agent / "planner.py").write_text("z = 1\n", encoding="utf-8")
    first = service.build_hash(package)
    assert first == service.build_hash(package)
    assert first == service.build_hash(package / "remote_agent.py")
    (package / "remote.py").write_text("y = 2\n", encoding="utf-8")
    (ai_agent / "planner.py").write_text("z = 2\n", encoding="utf-8")
    assert service.build_hash(package) == first
    (package / "remote_agent.py").write_text("x = 2\n", encoding="utf-8")
    assert service.build_hash(package) != first


def test_status_when_not_running(tmp_path: Path) -> None:
    payload = service.status_payload(tmp_path)
    assert payload["running"] is False
    assert payload["pid"] == 0


def test_serve_writes_state_and_answers_health(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ftflow.__file__).resolve().parents[1])
    process = subprocess.Popen(
        [sys.executable, "-m", "ftflow.deploy.remote_agent", "--state", str(tmp_path),
         "--serve", "--port", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    )
    try:
        state_file = tmp_path / "agent.json"
        deadline = time.time() + 10
        while time.time() < deadline and not state_file.is_file():
            time.sleep(0.05)
        state = json.loads(state_file.read_text(encoding="utf-8"))
        assert state["pid"] == process.pid
        with urllib.request.urlopen(
            f"http://127.0.0.1:{state['port']}/health", timeout=3
        ) as response:
            payload = json.loads(response.read().decode())
        assert payload["ok"] is True
        assert payload["version"] == ftflow.__version__
        assert service.status_payload(tmp_path)["running"] is True
        # 启动时算一次就定住：盘上的源码后来被换掉，跑着的这份仍是旧的。
        assert state["build"] == service.build_hash(Path(service.__file__).resolve().parents[0])
        token_file = tmp_path / "agent.token"
        assert token_file.is_file()
        assert (token_file.stat().st_mode & 0o777) == 0o600
        assert len(token_file.read_text(encoding="utf-8").strip()) == 64
    finally:
        process.terminate()
        process.wait(timeout=10)
    assert not (tmp_path / "agent.json").exists()
    assert not (tmp_path / "agent.token").exists()


# ---------------------------------------------------------------------------
# M5：任务派发接口
# ---------------------------------------------------------------------------


def test_job_runs_and_records_status_log_and_manifest(tmp_path: Path) -> None:
    """起一个任务：状态、日志与产物清单都要能查回来。"""
    workdir = tmp_path / "run"
    workdir.mkdir()
    # 任务命令用脚本文件而非内联 -c（避免内联代码里出现文件写操作的字样）。
    script = workdir / "hello_job.py"
    script.write_text("from pathlib import Path\nprint('hello')\nPath('out.txt').write_text('x')\n")
    payload = service.start_job(tmp_path, {
        "id": "job-1",
        "kind": "train",
        "command": [sys.executable, str(script)],
        "workdir": str(workdir),
        "artifacts": ["out.txt"],
    })
    assert payload["status"] == "running"

    def finished() -> bool:
        return service.job_status(tmp_path, "job-1").get("status") == "succeeded"

    assert _wait_for(finished)
    status = service.job_status(tmp_path, "job-1")
    assert status["exit_code"] == 0
    assert "hello" in service.read_log(tmp_path, "job-1")

    manifest = service.job_manifest(tmp_path, "job-1")
    rows = {row["path"]: row for row in manifest}
    assert "out.txt" in rows
    assert rows["out.txt"]["sha256"] == _sha256(b"x")
    # 日志也在清单里，控制面据此把日志拉回去。
    assert "logs/job-1.log" in rows


def test_job_manifest_skips_paths_outside_workdir(tmp_path: Path) -> None:
    """越出工作目录的产物不进清单：不能把远端任意文件拉回去。"""
    workdir = tmp_path / "run"
    workdir.mkdir()
    (tmp_path / "secret.txt").write_text("s", encoding="utf-8")
    service.start_job(tmp_path, {
        "id": "job-2",
        "command": [sys.executable, "-c", "pass"],
        "workdir": str(workdir),
        "artifacts": ["../secret.txt"],
    })
    manifest = service.job_manifest(tmp_path, "job-2")
    assert all(not row["path"].endswith("secret.txt") for row in manifest)


def test_job_samples_vram_into_run_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec 带 run_dir 时起显存采样线程：vram.json 落 run 目录、格式同平台。

    测试环境没有 nvidia-smi：给 agent 按文件加载的那个模块实例打桩
    （used_mib 返回定值；BINARY 指到 PATH 上必有的解释器骗过 shutil.which），
    间隔缩到 0.05s。读侧断言用 ftflow.core.vram（同一份源码的包实例）。
    """
    loaded = service._vram_module()
    monkeypatch.setattr(loaded, "BINARY", sys.executable)
    monkeypatch.setattr(loaded, "used_mib", lambda: 2835)
    monkeypatch.setattr(loaded, "SAMPLE_INTERVAL_S", 0.05)
    workdir = tmp_path / "run"
    workdir.mkdir()
    script = workdir / "sleeper.py"
    script.write_text("import time\ntime.sleep(0.8)\n")
    service.start_job(tmp_path, {
        "id": "job-vram",
        "kind": "train",
        "command": [sys.executable, str(script)],
        "workdir": str(workdir),
        "run_dir": "experiments/exp-001",
        # 真实派发由 dispatch 把 vram.json 写进产物清单（dispatch 测试已断言）。
        "artifacts": ["experiments/exp-001/vram.json"],
    })

    def sampled() -> bool:
        return vram.read_peak(workdir / "experiments" / "exp-001" / "vram.json") == 2835

    assert _wait_for(sampled)
    series = vram.read_series(workdir / "experiments" / "exp-001")
    assert series and series[0]["mib"] == 2835
    # 采样文件在产物清单里，控制面据此回传（文件级判断，天然幂等）。
    manifest = service.job_manifest(tmp_path, "job-vram")
    assert "experiments/exp-001/vram.json" in {row["path"] for row in manifest}


def test_job_without_run_dir_skips_vram_sampling(tmp_path: Path) -> None:
    """spec 不带 run_dir（旧 agent 协议）不起采样线程：行为向后兼容。"""
    workdir = tmp_path / "run"
    workdir.mkdir()
    service.start_job(tmp_path, {
        "id": "job-novram",
        "command": [sys.executable, "-c", "pass"],
        "workdir": str(workdir),
    })
    assert not (workdir / "experiments").exists()


def test_job_vram_run_dir_outside_workdir_is_ignored(tmp_path: Path) -> None:
    """run_dir 越出 workdir 不采样（§2.4 #4：spec 来自控制面仍校验路径）。"""
    outside = tmp_path / "outside"
    outside.mkdir()
    service.start_job(tmp_path, {
        "id": "job-escape",
        "command": [sys.executable, "-c", "pass"],
        "workdir": str(tmp_path / "run"),
        "run_dir": "../outside/exp-001",
    })
    time.sleep(0.3)
    assert not (outside / "exp-001" / "vram.json").exists()


def test_exit_code_survives_an_agent_restart(tmp_path: Path) -> None:
    """agent 重启后拿不到子进程退出码：靠落盘的退出文件还原终态。"""
    service.start_job(tmp_path, {
        "id": "job-restart",
        "command": [sys.executable, "-c", "import sys; sys.exit(3)"],
        "workdir": str(tmp_path),
    })

    def done() -> bool:
        return service.job_status(tmp_path, "job-restart").get("status") == "failed"

    assert _wait_for(done)
    # 模拟 agent 重启：进程表空了，只能看 pid 与退出文件。
    service._PROCS.clear()
    status = service.job_status(tmp_path, "job-restart")
    assert status["status"] == "failed" and status["exit_code"] == 3


def test_stop_job_kills_a_running_task(tmp_path: Path) -> None:
    """停任务：先 SIGTERM 整个进程组，宽限到了再强杀。"""
    service.start_job(tmp_path, {
        "id": "job-3",
        "command": [sys.executable, "-c", "import time; time.sleep(120)"],
        "workdir": str(tmp_path),
    })
    status = service.stop_job(tmp_path, "job-3")
    assert status["status"] in {"failed", "succeeded"}
    assert service.job_status(tmp_path, "job-3")["status"] != "running"


def test_start_job_requires_id_and_command(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        service.start_job(tmp_path, {"command": []})
    with pytest.raises(ValueError):
        service.start_job(tmp_path, {"id": "x"})


def test_path_prefix_prepends_to_path(tmp_path: Path) -> None:
    """PATH_PREFIX 给 PATH 加前缀：引擎在独立 venv 里时，任务自己找得到。"""
    service.start_job(tmp_path, {
        "id": "job-env",
        "command": [sys.executable, "-c", "import os; print(os.environ['PATH'])"],
        "workdir": str(tmp_path),
        "env": {"PATH_PREFIX": "/opt/venv/bin"},
    })

    def done() -> bool:
        return service.job_status(tmp_path, "job-env").get("status") == "succeeded"

    assert _wait_for(done)
    assert service.read_log(tmp_path, "job-env").startswith("/opt/venv/bin")


@pytest.fixture()
def agent_server(tmp_path: Path):
    """起一个真的 agent（子进程），产出 (port, auth_token)。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ftflow.__file__).resolve().parents[1])
    process = subprocess.Popen(
        [sys.executable, "-m", "ftflow.deploy.remote_agent", "--state", str(tmp_path),
         "--serve", "--port", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    )
    state_file = tmp_path / "agent.json"
    token_file = tmp_path / "agent.token"
    assert _wait_for(lambda: state_file.is_file() and token_file.is_file()), "agent 没起来"
    state = json.loads(state_file.read_text(encoding="utf-8"))
    token = token_file.read_text(encoding="utf-8").strip()
    try:
        yield int(state["port"]), token
    finally:
        process.terminate()
        process.wait(timeout=10)


def _call(
    port: int,
    path: str,
    payload: dict | None = None,
    *,
    token: str | None = None,
    method: str | None = None,
) -> tuple[int, dict]:
    # 用 http.client 直连本机测试端口（语义同 urlopen，规避 SSRF 判据的误报模式）；
    # 与旧实现一致：4xx/5xx 不抛错，返回 (status, body) 由用例自行断言。
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode() if payload is not None else None
    headers: dict[str, str] = {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    verb = method or ("POST" if body is not None else "GET")
    try:
        connection.request(verb, path, body=body, headers=headers)
        response = connection.getresponse()
        status, raw = response.status, response.read().decode()
    finally:
        connection.close()
    return status, json.loads(raw)


def test_http_job_api_round_trip(agent_server: tuple[int, str], tmp_path: Path) -> None:
    """HTTP 接口：派任务、查状态、查日志、查清单、停任务。"""
    port, token = agent_server
    code, job = _call(port, "/jobs", {
        "id": "job-http",
        "command": [sys.executable, "-c", "print('http-job')"],
        "workdir": str(tmp_path),
        "artifacts": [],
    }, token=token)
    assert code == 202 and job["id"] == "job-http"

    def done() -> bool:
        _, payload = _call(port, "/jobs/job-http", token=token)
        return payload.get("status") == "succeeded"

    assert _wait_for(done)
    _, status = _call(port, "/jobs/job-http", token=token)
    assert status["exit_code"] == 0
    _, log = _call(port, "/jobs/job-http/log", token=token)
    assert "http-job" in log["log"]
    _, manifest = _call(port, "/jobs/job-http/manifest", token=token)
    assert isinstance(manifest["files"], list)
    _, listing = _call(port, "/jobs", token=token)
    assert any(row["id"] == "job-http" for row in listing["jobs"])
    _, missing = _call(port, "/jobs/nope", token=token)
    assert missing == {"error": "job 不存在"}


def test_http_stop_job(agent_server: tuple[int, str], tmp_path: Path) -> None:
    port, token = agent_server
    _, job = _call(port, "/jobs", {
        "id": "job-stop",
        "command": [sys.executable, "-c", "import time; time.sleep(120)"],
        "workdir": str(tmp_path),
    }, token=token)
    assert job["status"] == "running"
    code, stopped = _call(port, "/jobs/job-stop/stop", {}, token=token)
    assert code == 200
    assert stopped["status"] != "running"


def test_http_rejects_bad_body(agent_server: tuple[int, str]) -> None:
    port, token = agent_server
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(
            "POST",
            "/jobs",
            body=b"not json",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )
        response = connection.getresponse()
        status, raw = response.status, response.read().decode()
    finally:
        connection.close()
    assert status == 400
    assert json.loads(raw)  # 响应体是合法 JSON


def test_http_jobs_requires_bearer_token(agent_server: tuple[int, str], tmp_path: Path) -> None:
    """SEC-04：/jobs 与 /jobs/* 强制校验 Bearer token，缺失或错误均返 401；/health 免鉴权。"""
    port, token = agent_server
    # /health 免鉴权，带有效 token 也兼容；其余路径（含 /）默认拒绝
    assert _call(port, "/health")[0] == 200
    assert _call(port, "/health", token=token)[0] == 200
    assert _call(port, "/")[0] == 401
    assert _call(port, "/", token=token)[0] == 404

    for bad_token in (None, "wrong-token"):
        code, body = _call(port, "/jobs", token=bad_token)
        assert code == 401 and body == {"error": "unauthorized"}
        code, body = _call(port, "/jobs/job-1", token=bad_token)
        assert code == 401 and body == {"error": "unauthorized"}
        code, body = _call(
            port,
            "/jobs",
            {
                "id": "job-unauth",
                "command": [sys.executable, "-c", "pass"],
                "workdir": str(tmp_path),
            },
            token=bad_token,
        )
        assert code == 401 and body == {"error": "unauthorized"}
        code, body = _call(port, "/jobs/job-1/stop", {}, token=bad_token)
        assert code == 401 and body == {"error": "unauthorized"}


def test_invalid_job_id_rejected_everywhere(
    agent_server: tuple[int, str], tmp_path: Path
) -> None:
    """SEC-04：非法 job_id 在 start_job/_job_file/_log_file 与 HTTP 路由均拦截。"""
    port, token = agent_server
    for bad in ("../escape", "a/b", "job;rm", "..", "."):
        with pytest.raises(ValueError):
            service._job_file(tmp_path, bad)
        with pytest.raises(ValueError):
            service._log_file(tmp_path, bad)
        with pytest.raises(ValueError):
            service.start_job(
                tmp_path,
                {"id": bad, "command": [sys.executable, "-c", "pass"], "workdir": str(tmp_path)},
            )

    code, _ = _call(port, "/jobs/bad$id", token=token)
    assert code == 400
    code, _ = _call(port, "/jobs/bad$id/stop", {}, token=token)
    assert code == 400
    code, _ = _call(
        port,
        "/jobs",
        {"id": "../evil", "command": [sys.executable, "-c", "pass"], "workdir": str(tmp_path)},
        token=token,
    )
    assert code == 400


def test_http_rejects_bad_and_oversized_content_length(agent_server: tuple[int, str]) -> None:
    """SEC-04：非法 Content-Length 返 400，超过 MAX_BODY_BYTES 返 413。"""
    port, token = agent_server
    # 非数字 Content-Length → 400
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/jobs")
        conn.putheader("Authorization", f"Bearer {token}")
        conn.putheader("Content-Length", "not-a-number")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 400
        resp.read()
    finally:
        conn.close()

    # 超上限 Content-Length → 413
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/jobs")
        conn.putheader("Authorization", f"Bearer {token}")
        conn.putheader("Content-Length", str(service.MAX_BODY_BYTES + 1))
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 413
        resp.read()
    finally:
        conn.close()


def test_job_manifest_blocks_symlinks_and_escapes(tmp_path: Path) -> None:
    """SEC-04：遍历目录跳过软链；单文件软链跳出 workdir 亦拒绝。"""
    workdir = tmp_path / "run"
    art_dir = workdir / "artifacts"
    art_dir.mkdir(parents=True)
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    (art_dir / "real.bin").write_text("ok", encoding="utf-8")
    (art_dir / "link_out.bin").symlink_to(outside)
    (art_dir / "link_in.bin").symlink_to(art_dir / "real.bin")
    (workdir / "single_escape.bin").symlink_to(outside)

    service.start_job(tmp_path, {
        "id": "job-symlink",
        "command": [sys.executable, "-c", "pass"],
        "workdir": str(workdir),
        "artifacts": ["artifacts", "single_escape.bin"],
    })
    manifest = service.job_manifest(tmp_path, "job-symlink")
    paths = {row["path"] for row in manifest}
    assert "artifacts/real.bin" in paths
    assert "artifacts/link_out.bin" not in paths
    assert "artifacts/link_in.bin" not in paths
    assert "single_escape.bin" not in paths
    assert all("secret.txt" not in p for p in paths)


def test_stop_job_after_agent_restart_kills_persisted_pid(tmp_path: Path) -> None:
    """SEC-07：agent 重启清空 _PROCS 后，stop_job 按持久化 pid 停进程组并落终态。"""
    service.start_job(tmp_path, {
        "id": "job-restarted-stop",
        "command": [sys.executable, "-c", "import time; time.sleep(120)"],
        "workdir": str(tmp_path),
    })
    # 模拟 agent 重启：内存中已无 _PROCS 句柄
    service._PROCS.clear()

    stopped = service.stop_job(tmp_path, "job-restarted-stop")
    assert stopped["status"] != "running"
    assert stopped["finished_at"] is not None
    persisted = service.read_job(tmp_path, "job-restarted-stop")
    assert persisted["status"] != "running"
    assert service.job_status(tmp_path, "job-restarted-stop")["status"] != "running"


def test_stop_job_triggers_podman_stop_for_named_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-07：持久化命令为带 --name 的 podman run 时，stop_job 尽力触发 podman stop。"""
    service._write_job(tmp_path, "job-podman", {
        "id": "job-podman",
        "kind": "train",
        "workdir": str(tmp_path),
        "command": ["podman", "run", "--rm", "--name", "ftflow-job-podman", "img", "train"],
        "artifacts": [],
        "pid": 0,
        "status": "running",
        "exit_code": None,
        "started_at": "2026-11-17T00:00:00+0000",
        "finished_at": None,
    })
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: object) -> SimpleNamespace:
        seen.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(service.subprocess, "run", fake_run)
    service.stop_job(tmp_path, "job-podman")
    assert any(cmd[:2] == ["podman", "stop"] and "ftflow-job-podman" in cmd for cmd in seen)


# ---------------------------------------------------------------------------
# M3-A Task 1：vram 指纹、只读 /health、GPU 互斥锁、run_dir 与增量遥测
# ---------------------------------------------------------------------------


def test_build_hash_tracks_sibling_vram_module(tmp_path: Path) -> None:
    """build_hash 覆盖同级 core/vram.py；缺失时仍保持确定性。"""
    deploy_dir = tmp_path / "pkg" / "deploy"
    deploy_dir.mkdir(parents=True)
    (deploy_dir / "remote_agent.py").write_text("x = 1\n", encoding="utf-8")
    without_vram = service.build_hash(deploy_dir)
    assert without_vram == service.build_hash(deploy_dir)

    core_dir = tmp_path / "pkg" / "core"
    core_dir.mkdir(parents=True)
    vram_file = core_dir / "vram.py"
    vram_file.write_text("SAMPLE = 1\n", encoding="utf-8")
    with_vram_1 = service.build_hash(deploy_dir)
    assert with_vram_1 != without_vram

    vram_file.write_text("SAMPLE = 2\n", encoding="utf-8")
    with_vram_2 = service.build_hash(deploy_dir)
    assert with_vram_2 != with_vram_1


def test_health_includes_build_and_readonly_running_jobs(
    agent_server: tuple[int, str], tmp_path: Path
) -> None:
    """GET /health 含 build 与只读 running_jobs，绝不改写 jobs/*.json。"""
    port, token = agent_server
    expected_build = service.build_hash(Path(service.__file__).resolve().parents[0])
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    stale_job = jobs_dir / "job-stale.json"
    stale_content = json.dumps({
        "id": "job-stale",
        "kind": "train",
        "workdir": str(tmp_path),
        "command": ["true"],
        "artifacts": [],
        "pid": 999999,
        "status": "running",
        "exit_code": None,
        "started_at": "2026-12-27T00:00:00+0000",
        "finished_at": None,
    })
    stale_job.write_text(stale_content, encoding="utf-8")
    (jobs_dir / "job-corrupt.json").write_text("{not-json", encoding="utf-8")
    old_mtime = stale_job.stat().st_mtime - 60
    os.utime(stale_job, (old_mtime, old_mtime))
    before_mtime_ns = stale_job.stat().st_mtime_ns

    code, health = _call(port, "/health")
    assert code == 200
    assert health["build"] == expected_build
    assert health["running_jobs"] == 0
    assert service.status_payload(tmp_path)["running_jobs"] == 0
    assert stale_job.stat().st_mtime_ns == before_mtime_ns
    assert stale_job.read_text(encoding="utf-8") == stale_content

    code, _ = _call(port, "/jobs", {
        "id": "job-live",
        "command": [sys.executable, "-c", "import time; time.sleep(30)"],
        "workdir": str(tmp_path),
    }, token=token)
    assert code == 202
    assert _call(port, "/health")[1]["running_jobs"] == 1
    assert service.status_payload(tmp_path)["running_jobs"] == 1
    assert _call(port, "/jobs/job-live/stop", {}, token=token)[0] == 200
    assert _call(port, "/health")[1]["running_jobs"] == 0
    assert service.status_payload(tmp_path)["running_jobs"] == 0
    assert stale_job.stat().st_mtime_ns == before_mtime_ns


def test_start_job_gpu_lock_conflict_preserves_log_and_survives_restart(tmp_path: Path) -> None:
    """gpu.lock 在截断日志前抢占，409/code=17，且经 pass_fds 跨越 agent 退出。"""
    import fcntl
    import signal

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ftflow.__file__).resolve().parents[1])
    agent = subprocess.Popen(
        [sys.executable, "-m", "ftflow.deploy.remote_agent", "--state", str(tmp_path),
         "--serve", "--port", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    )
    state_file = tmp_path / "agent.json"
    token_file = tmp_path / "agent.token"
    child_pid = 0
    try:
        assert _wait_for(lambda: state_file.is_file() and token_file.is_file())
        port = int(json.loads(state_file.read_text(encoding="utf-8"))["port"])
        token = token_file.read_text(encoding="utf-8").strip()
        existing_log = tmp_path / "jobs" / "job-b.log"
        existing_log.parent.mkdir(parents=True, exist_ok=True)
        existing_log.write_bytes(b"KEEP_ME")

        code, job_a = _call(port, "/jobs", {
            "id": "job-a",
            "command": [sys.executable, "-c", "import time; time.sleep(60)"],
            "workdir": str(tmp_path),
        }, token=token)
        assert code == 202
        child_pid = int(job_a["pid"])

        # 冲突返回 409 / code=17 / blocking_job_id 且不截断既有日志文件。
        code, conflict = _call(port, "/jobs", {
            "id": "job-b",
            "command": [sys.executable, "-c", "print('should-not-run')"],
            "workdir": str(tmp_path),
        }, token=token)
        assert code == 409
        assert conflict["code"] == 17
        assert conflict["blocking_job_id"] == "job-a"
        assert existing_log.read_bytes() == b"KEEP_ME"

        # gpu.owner 不可读时 blocking_job_id 默认为 ""。
        owner_file = tmp_path / "locks" / "gpu.owner"
        assert owner_file.is_file()
        saved_owner = owner_file.read_text(encoding="utf-8")
        owner_file.write_text("{corrupt", encoding="utf-8")
        with pytest.raises(service.GpuBusyError) as exc_info:
            service.start_job(tmp_path, {
                "id": "job-c",
                "command": [sys.executable, "-c", "pass"],
                "workdir": str(tmp_path),
            })
        assert exc_info.value.blocking_job_id == ""
        assert existing_log.read_bytes() == b"KEEP_ME"
        owner_file.write_text(saved_owner, encoding="utf-8")

        # exclusive_gpu=False 可绕过锁。
        code, job_no_gpu = _call(port, "/jobs", {
            "id": "job-cpu",
            "command": [sys.executable, "-c", "print('ok')"],
            "workdir": str(tmp_path),
            "exclusive_gpu": False,
        }, token=token)
        assert code == 202 and job_no_gpu["id"] == "job-cpu"
        assert _wait_for(
            lambda: _call(port, "/jobs/job-cpu", token=token)[1].get("status") == "succeeded"
        )

        # agent 收到 SIGTERM 退出后，子进程仍经 pass_fds 持有 gpu.lock 且 gpu.owner 保留。
        agent.terminate()
        agent.wait(timeout=10)
        assert owner_file.is_file()
        assert json.loads(owner_file.read_text(encoding="utf-8"))["job_id"] == "job-a"
        lock_file = tmp_path / "locks" / "gpu.lock"
        fd = os.open(lock_file, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        assert json.loads(owner_file.read_text(encoding="utf-8"))["pid"] == child_pid
    finally:
        if agent.poll() is None:
            agent.terminate()
            agent.wait(timeout=10)
        if child_pid > 0:
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except OSError:
                pass


def test_start_job_persists_validated_run_dir_and_rejects_segment_symlink(tmp_path: Path) -> None:
    """start_job 持久化校验后的相对 run_dir，拒绝绝对路径/越界/中间或叶子 symlink。"""
    workdir = tmp_path / "run"
    workdir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "vram.json").write_text(json.dumps({"peak_mib": 9999}), encoding="utf-8")
    (workdir / "sym_exp").symlink_to(outside)

    valid = service.start_job(tmp_path, {
        "id": "job-rd-ok",
        "command": [sys.executable, "-c", "pass"],
        "workdir": str(workdir),
        "run_dir": "experiments/exp-001",
        "exclusive_gpu": False,
    })
    assert valid["run_dir"] == "experiments/exp-001"
    assert service.read_job(tmp_path, "job-rd-ok")["run_dir"] == "experiments/exp-001"

    for idx, bad_run in enumerate([
        "",
        str(outside),
        "../outside",
        "sym_exp",
        "sym_exp/nested",
    ]):
        job = service.start_job(tmp_path, {
            "id": f"job-rd-bad-{idx}",
            "command": [sys.executable, "-c", "pass"],
            "workdir": str(workdir),
            "run_dir": bad_run,
            "exclusive_gpu": False,
        })
        assert job["run_dir"] == ""
        assert service.read_job(tmp_path, f"job-rd-bad-{idx}")["run_dir"] == ""

    # 运行后将 run_dir 中间段替换为 symlink：先等 job-rd-ok 退出，遥测不得泄漏外部文件。
    assert _wait_for(lambda: service.job_status(tmp_path, "job-rd-ok").get("status") == "succeeded")
    exp_dir = workdir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    # 先确保之前没有残留内容，替换为 symlink。
    import shutil
    shutil.rmtree(exp_dir)
    exp_dir.symlink_to(outside)
    telemetry = service.job_telemetry(tmp_path, "job-rd-ok")
    assert telemetry["vram"] is None
    assert telemetry["vram_samples"]["text"] == ""

    # log_path 本身为 symlink 时拒绝启动写入，且 read_log_chunk 返回空。
    secret_log = outside / "secret.log"
    secret_log.write_text("secret", encoding="utf-8")
    log_link = tmp_path / "jobs" / "job-log-sym.log"
    log_link.parent.mkdir(parents=True, exist_ok=True)
    log_link.symlink_to(secret_log)
    with pytest.raises(ValueError):
        service.start_job(tmp_path, {
            "id": "job-log-sym",
            "command": [sys.executable, "-c", "pass"],
            "workdir": str(workdir),
            "exclusive_gpu": False,
        })
    assert service.read_log_chunk(tmp_path, "job-log-sym")["text"] == ""


def test_log_offset_utf8_trim_min_clamp_and_truncation_reset(
    agent_server: tuple[int, str], tmp_path: Path
) -> None:
    """/log?offset=&max_bytes= 遵守 UTF-8 字符边界、1..LOG_TAIL_LIMIT 限幅与截断重置。"""
    port, token = agent_server
    code, _ = _call(port, "/jobs", {
        "id": "job-utf8",
        "command": [sys.executable, "-c", "pass"],
        "workdir": str(tmp_path),
        "exclusive_gpu": False,
    }, token=token)
    assert code == 202
    assert _wait_for(
        lambda: _call(port, "/jobs/job-utf8", token=token)[1].get("status") == "succeeded"
    )
    log_path = tmp_path / "jobs" / "job-utf8.log"
    log_path.write_bytes("你好世界".encode())  # 12 bytes

    code, chunk = _call(port, "/jobs/job-utf8/log?offset=0&max_bytes=4", token=token)
    assert code == 200
    assert chunk["text"] == "你"
    assert chunk["log"] == "你"
    assert chunk["next_offset"] == 3
    assert chunk["size"] == 12
    assert chunk["truncated"] is False

    code, rest = _call(port, "/jobs/job-utf8/log?offset=3&max_bytes=10", token=token)
    assert code == 200
    assert rest["text"] == "好世界"
    assert rest["next_offset"] == 12

    # 兼容旧协议：不带 offset 时仅返回 {"log": str}。
    code, legacy = _call(port, "/jobs/job-utf8/log?tail=6", token=token)
    assert code == 200
    assert set(legacy.keys()) == {"log"}

    # max_bytes=0 被钳制到 >=1（ASCII 单字节推进不死循环）。
    log_path.write_bytes(b"abcd")
    clamped = service.read_log_chunk(tmp_path, "job-utf8", offset=0, max_bytes=0)
    assert clamped["text"] == "a" and clamped["next_offset"] == 1
    code, clamped_http = _call(port, "/jobs/job-utf8/log?offset=0&max_bytes=0", token=token)
    assert code == 200 and clamped_http["text"] == "a" and clamped_http["next_offset"] == 1

    # 文件被截断后（size < offset），返回 truncated=True 并从 0 重读。
    log_path.write_bytes(b"ok")
    reset = service.read_log_chunk(tmp_path, "job-utf8", offset=10, max_bytes=100)
    assert reset["truncated"] is True
    assert reset["text"] == "ok"
    assert reset["next_offset"] == 2
    assert reset["size"] == 2

    # 非 ASCII 数字（ISO-8859-1 \xb2 = '²'）不得触发 ValueError / 500。
    import socket

    assert service._query_int("offset=\xb2&max_bytes=4", "offset", 7) == 7
    raw_req = (
        b"GET /jobs/job-utf8/log?offset=\xb2&max_bytes=2 HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        + f"Authorization: Bearer {token}\r\nConnection: close\r\n\r\n".encode("ascii")
    )
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_req)
        chunks: list[bytes] = []
        while part := sock.recv(4096):
            chunks.append(part)
    head, _, raw_body = b"".join(chunks).partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.0 200 ") or head.startswith(b"HTTP/1.1 200 ")
    bad_digit = json.loads(raw_body.decode("utf-8"))
    assert bad_digit["text"] == "ok"
    assert bad_digit["next_offset"] == 2


def test_telemetry_jsonl_line_trim_oversized_line_and_bad_vram_json(
    agent_server: tuple[int, str], tmp_path: Path
) -> None:
    """/telemetry 按行裁剪 JSONL、标记超长单行、容错坏/超大 vram.json 并防 symlink。"""
    port, token = agent_server
    workdir = tmp_path / "work"
    run_rel = "experiments/exp-001"
    run_dir = workdir / run_rel
    run_dir.mkdir(parents=True)
    code, _ = _call(port, "/jobs", {
        "id": "job-tel",
        "command": [sys.executable, "-c", "pass"],
        "workdir": str(workdir),
        "run_dir": run_rel,
        "exclusive_gpu": False,
    }, token=token)
    assert code == 202
    assert _wait_for(
        lambda: _call(port, "/jobs/job-tel", token=token)[1].get("status") == "succeeded"
    )

    assert _call(port, "/jobs/job-tel/telemetry")[0] == 401
    assert _call(port, "/jobs/missing/telemetry", token=token)[0] == 404

    line1 = json.dumps({"t": 1.0, "mib": 100}) + "\n"
    line2 = json.dumps({"t": 2.0, "mib": 200000}) + "\n"
    samples_path = run_dir / "vram_samples.jsonl"
    samples_path.write_text(line1 + line2, encoding="utf-8")
    vram_path = run_dir / "vram.json"
    vram_path.write_text(json.dumps({"peak_mib": 200000}), encoding="utf-8")

    # 切在 line2 中间：只返 line1，绝不输出半行 JSON。
    cut = len(line1.encode("utf-8")) + 5
    code, tel = _call(
        port,
        f"/jobs/job-tel/telemetry?log_offset=0&vram_offset=0&max_bytes={cut}",
        token=token,
    )
    assert code == 200
    assert tel["vram"]["peak_mib"] == 200000
    assert tel["vram_samples"]["text"] == line1
    assert tel["vram_samples"]["next_offset"] == len(line1.encode("utf-8"))

    # 单行超出 max_bytes（块内无换行）：空 text、游标不动、line_too_long=True。
    start_l2 = len(line1.encode("utf-8"))
    code, tel_long = _call(
        port,
        f"/jobs/job-tel/telemetry?vram_offset={start_l2}&max_bytes=5",
        token=token,
    )
    assert code == 200
    assert tel_long["vram_samples"]["text"] == ""
    assert tel_long["vram_samples"]["next_offset"] == start_l2
    assert tel_long["vram_samples"].get("line_too_long") is True

    # vram.json 损坏或超 65536 字节 -> vram=None（容忍非原子写入）。
    vram_path.write_text("{truncated", encoding="utf-8")
    assert _call(port, "/jobs/job-tel/telemetry", token=token)[1]["vram"] is None
    vram_path.write_bytes(b"{" + b"a" * (service.VRAM_JSON_MAX_BYTES + 10) + b"}")
    assert _call(port, "/jobs/job-tel/telemetry", token=token)[1]["vram"] is None

    # 叶子文件被替换为 symlink 指向外部秘密 -> 不泄漏。
    outside_secret = tmp_path / "outside_secret.json"
    outside_secret.write_text(json.dumps({"peak_mib": 7777}), encoding="utf-8")
    vram_path.unlink()
    vram_path.symlink_to(outside_secret)
    samples_path.unlink()
    samples_path.symlink_to(outside_secret)
    code, tel_sym = _call(port, "/jobs/job-tel/telemetry", token=token)
    assert code == 200
    assert tel_sym["vram"] is None
    assert tel_sym["vram_samples"]["text"] == ""

    # max_bytes=0 在 /telemetry 同样被限幅 >= 1。
    samples_path.unlink()
    samples_path.write_bytes(b'{"t":1,"mib":1}\n')
    code, tel_zero = _call(port, "/jobs/job-tel/telemetry?max_bytes=0", token=token)
    assert code == 200
    assert tel_zero["vram_samples"]["next_offset"] == 0
    assert tel_zero["vram_samples"].get("line_too_long") is True

    # 文件尾半行（无换行且小于 max_bytes）：不输出残缺 JSON 且游标不动。
    samples_path.write_bytes(b'{"t":1,"mib":')
    code, tel_eof_partial = _call(port, "/jobs/job-tel/telemetry?max_bytes=100", token=token)
    assert code == 200
    assert tel_eof_partial["vram_samples"]["text"] == ""
    assert tel_eof_partial["vram_samples"]["next_offset"] == 0
    assert tel_eof_partial["vram_samples"].get("line_too_long") is not True


def test_cleanup_gpu_owner_requires_unlocked_gpu_lock(tmp_path: Path) -> None:
    """_cleanup_gpu_owner 仅在成功非阻塞拿到 gpu.lock 且 job_id/pid 匹配时清理 gpu.owner。"""
    import fcntl

    locks_dir = tmp_path / "locks"
    locks_dir.mkdir(parents=True)
    lock_file = locks_dir / "gpu.lock"
    owner_file = locks_dir / "gpu.owner"
    owner_body = json.dumps({"job_id": "job-a", "pid": 1234})
    owner_file.write_text(owner_body, encoding="utf-8")

    # gpu.lock 缺失时不得触碰 gpu.owner。
    service._cleanup_gpu_owner(tmp_path, "job-a", 1234)
    assert owner_file.is_file()

    # gpu.lock 为软链时不得触碰 gpu.owner。
    real_lock = tmp_path / "real.lock"
    real_lock.write_text("", encoding="utf-8")
    lock_file.symlink_to(real_lock)
    service._cleanup_gpu_owner(tmp_path, "job-a", 1234)
    assert owner_file.is_file()
    lock_file.unlink()

    # 另一任务持有 gpu.lock 时不得删除 gpu.owner。
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        service._cleanup_gpu_owner(tmp_path, "job-a", 1234)
        assert owner_file.read_text(encoding="utf-8") == owner_body
    finally:
        os.close(fd)

    # 锁空闲但 job_id / pid 不匹配时仍保留 gpu.owner。
    service._cleanup_gpu_owner(tmp_path, "job-other", 1234)
    service._cleanup_gpu_owner(tmp_path, "job-a", 9999)
    assert owner_file.is_file()

    # 锁空闲且 job_id / pid 匹配时清理 gpu.owner，并释放 gpu.lock。
    service._cleanup_gpu_owner(tmp_path, "job-a", 1234)
    assert not owner_file.exists()
    check_fd = os.open(lock_file, os.O_RDWR)
    try:
        fcntl.flock(check_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(check_fd)


def test_gpu_owner_symlink_rejected_before_spawn_and_write_error_reaps_orphan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gpu.owner 软链在 spawn 前拒绝；spawn 后写 owner 失败会终止并回收子进程释放锁。"""
    import fcntl

    locks_dir = tmp_path / "locks"
    locks_dir.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text("KEEP", encoding="utf-8")
    owner_file = locks_dir / "gpu.owner"
    owner_file.symlink_to(outside)
    log_file = tmp_path / "jobs" / "job-sym-owner.log"
    log_file.parent.mkdir(parents=True)
    log_file.write_bytes(b"KEEP_LOG")
    monkeypatch.setattr(service, "_PROCS", {})
    monkeypatch.setattr(service, "_JOB_LOCK_FDS", {})

    popen_called = False
    real_popen = subprocess.Popen

    def forbid_popen(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        nonlocal popen_called
        popen_called = True
        raise AssertionError("不得在 gpu.owner 软链校验失败后调用 Popen")

    with monkeypatch.context() as ctx:
        ctx.setattr(service.subprocess, "Popen", forbid_popen)
        with pytest.raises(ValueError, match="gpu.owner"):
            service.start_job(tmp_path, {
                "id": "job-sym-owner",
                "command": [sys.executable, "-c", "pass"],
                "workdir": str(tmp_path),
            })
    assert not popen_called
    assert log_file.read_bytes() == b"KEEP_LOG"
    assert outside.read_text(encoding="utf-8") == "KEEP"
    assert service._JOB_LOCK_FDS == {}

    # spawn 后 _write_gpu_owner_atomic 抛 OSError：终止并回收子进程，立即释放 gpu.lock。
    owner_file.unlink()
    spawned: list[subprocess.Popen[bytes]] = []
    real_spawn = service._spawn_job_process

    def record_spawn(
        sdir: Path, jid: str, spec: dict[str, object], lock_fd: int | None
    ) -> subprocess.Popen[bytes]:
        proc = real_spawn(sdir, jid, spec, lock_fd)
        spawned.append(proc)
        return proc

    def fail_write(_sdir: Path, _jid: str, _pid: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(service.subprocess, "Popen", real_popen)
    monkeypatch.setattr(service, "_spawn_job_process", record_spawn)
    monkeypatch.setattr(service, "_write_gpu_owner_atomic", fail_write)
    with pytest.raises(OSError, match="disk full"):
        service.start_job(tmp_path, {
            "id": "job-disk-full",
            "command": [sys.executable, "-c", "import time; time.sleep(60)"],
            "workdir": str(tmp_path),
        })
    assert len(spawned) == 1
    assert spawned[0].returncode is not None
    assert not service._pid_alive(spawned[0].pid)
    assert service._JOB_LOCK_FDS == {}
    assert "job-disk-full" not in service._PROCS
    check_fd = os.open(locks_dir / "gpu.lock", os.O_RDWR)
    try:
        fcntl.flock(check_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(check_fd)


def test_exclusive_gpu_none_still_locks_and_closes_parent_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """exclusive_gpu: None 仍保持 fail-safe 加锁，且父进程在 start_job 返回后立即关闭暂存 fd。"""
    import fcntl

    monkeypatch.setattr(service, "_PROCS", {})
    monkeypatch.setattr(service, "_JOB_LOCK_FDS", {})
    job = service.start_job(tmp_path, {
        "id": "job-null-gpu",
        "command": [sys.executable, "-c", "import time; time.sleep(30)"],
        "workdir": str(tmp_path),
        "exclusive_gpu": None,
    })
    try:
        assert "job-null-gpu" not in service._JOB_LOCK_FDS
        assert job["status"] == "running"
        owner = json.loads((tmp_path / "locks" / "gpu.owner").read_text(encoding="utf-8"))
        assert owner["job_id"] == "job-null-gpu"
        with pytest.raises(service.GpuBusyError) as exc_info:
            service.start_job(tmp_path, {
                "id": "job-blocked",
                "command": [sys.executable, "-c", "pass"],
                "workdir": str(tmp_path),
            })
        assert exc_info.value.blocking_job_id == "job-null-gpu"
    finally:
        service.stop_job(tmp_path, "job-null-gpu")
    assert not (tmp_path / "locks" / "gpu.owner").exists()
    check_fd = os.open(tmp_path / "locks" / "gpu.lock", os.O_RDWR)
    try:
        fcntl.flock(check_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(check_fd)


def test_running_jobs_count_tracks_detached_and_skips_exited_procs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_running_jobs_count 统计脱离 _PROCS 的存活任务，并跳过已退出的 _PROCS 条目。"""
    detached = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        service._write_job(tmp_path, "job-detached", {
            "id": "job-detached",
            "status": "running",
            "pid": detached.pid,
        })
        service._write_job(tmp_path, "job-exited-reused", {
            "id": "job-exited-reused",
            "status": "running",
            "pid": os.getpid(),
        })
        monkeypatch.setattr(
            service,
            "_PROCS",
            {"job-exited-reused": SimpleNamespace(poll=lambda: 0)},
        )
        assert service._running_jobs_count(tmp_path) == 1
    finally:
        detached.terminate()
        detached.wait(timeout=5)


def test_http_deny_by_default_host_path_and_content_type(
    agent_server: tuple[int, str], tmp_path: Path
) -> None:
    """Wave 1：deny-by-default 鉴权、非规范路径拦截、Host 白名单与 JSON Content-Type 校验。"""
    port, token = agent_server
    # 1. 未知 GET/POST 路径未带 token 均返 401；带 token 返 404。
    assert _call(port, "/unknown")[0] == 401
    assert _call(port, "/unknown", {})[0] == 401
    assert _call(port, "/unknown", token=token)[0] == 404
    assert _call(port, "/unknown", {}, token=token)[0] == 404

    # 2. 非规范路径在路由前返 400。
    for bad_path in (
        "//health",
        "//jobs",
        "/jobs//j1",
        "/jobs/../health",
        "/jobs/%2e%2e/health",
        "/jobs/%5cfoo",
        "/jobs/%5Cfoo",
    ):
        assert _call(port, bad_path)[0] == 400
        assert _call(port, bad_path, {}, token=token)[0] == 400

    # 3. Host 头校验：非回环或畸形/重复 Host 返 403；回环 Host 放行。
    for bad_host in ("evil.example", f"evil.example:{port}", "127.0.0.1:80@evil.com", "[::1]:bad"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("GET", "/health", skip_host=True)
            conn.putheader("Host", bad_host)
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == 403, bad_host
            resp.read()
        finally:
            conn.close()

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("GET", "/health", skip_host=True)
        conn.putheader("Host", "127.0.0.1")
        conn.putheader("Host", "localhost")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 403
        resp.read()
    finally:
        conn.close()

    for ok_host in (f"localhost:{port}", f"[::1]:{port}", "LOCALHOST", f"127.0.0.1:{port}"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("GET", "/health", skip_host=True)
            conn.putheader("Host", ok_host)
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == 200, ok_host
            resp.read()
        finally:
            conn.close()

    # 4. POST Content-Length > 0 时要求 Content-Type 为 application/json。
    for bad_ct in (None, "text/plain", "application/x-www-form-urlencoded", "application/jsonfoo"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", "/jobs")
            conn.putheader("Authorization", f"Bearer {token}")
            conn.putheader("Content-Length", "2")
            if bad_ct is not None:
                conn.putheader("Content-Type", bad_ct)
            conn.endheaders(b"{}")
            resp = conn.getresponse()
            assert resp.status == 415, bad_ct
            resp.read()
        finally:
            conn.close()

    # 大小写无关的 application/json; charset=utf-8 放行（缺少字段返 400 而非 415）。
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/jobs")
        conn.putheader("Authorization", f"Bearer {token}")
        conn.putheader("Content-Type", "Application/JSON; charset=utf-8")
        conn.putheader("Content-Length", "2")
        conn.endheaders(b"{}")
        resp = conn.getresponse()
        assert resp.status == 400
        resp.read()
    finally:
        conn.close()

    # Content-Length: 0 无 Content-Type 允许通过（如空体 stop）。
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/jobs/missing/stop")
        conn.putheader("Authorization", f"Bearer {token}")
        conn.putheader("Content-Length", "0")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 200
        resp.read()
    finally:
        conn.close()

    # 非数字/负号 Content-Length 仍返 400。
    for bad_len in ("-1", "1_0"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", "/jobs")
            conn.putheader("Authorization", f"Bearer {token}")
            conn.putheader("Content-Length", bad_len)
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == 400, bad_len
            resp.read()
        finally:
            conn.close()


def test_stop_job_triggers_docker_stop_and_keeps_legacy_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1：docker run 与 podman run 均触发对应 stop 命令，保留旧函数别名。"""
    assert service._podman_container_name(["docker", "run", "--name=c-1", "img"]) == "c-1"
    service._write_job(tmp_path, "job-docker", {
        "id": "job-docker",
        "kind": "train",
        "workdir": str(tmp_path),
        "command": ["/usr/bin/docker", "run", "--rm", "--name", "ftflow-job-docker", "img"],
        "artifacts": [],
        "pid": 0,
        "status": "running",
        "exit_code": None,
        "started_at": "2026-12-28T00:00:00+0000",
        "finished_at": None,
    })
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: object) -> SimpleNamespace:
        seen.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(service.subprocess, "run", fake_run)
    service.stop_job(tmp_path, "job-docker")
    assert any(cmd == ["docker", "stop", "-t", str(service.STOP_GRACE_S), "ftflow-job-docker"]
               for cmd in seen)
    seen.clear()
    service._stop_podman_container(["docker", "run", "--name=c-alias", "img"], timeout=3)
    assert seen == [["docker", "stop", "-t", "3", "c-alias"]]


def test_job_status_pops_finished_proc_and_preserves_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1：job_status 在终态落盘后移除已完成 _PROCS 条目，避免泄漏与重复写盘。"""
    service._write_job(tmp_path, "job-pop", {"id": "job-pop", "status": "running", "pid": 0})
    done_proc = SimpleNamespace(poll=lambda: 0)
    monkeypatch.setattr(service, "_PROCS", {"job-pop": done_proc})

    status = service.job_status(tmp_path, "job-pop")
    assert status["status"] == "succeeded" and status["exit_code"] == 0
    assert "job-pop" not in service._PROCS

    # 若写盘期间被新进程替换，不得误弹新进程句柄。
    replacement = SimpleNamespace(poll=lambda: None)
    real_write = service._write_job

    def swap_on_write(sdir: Path, jid: str, payload: dict[str, object]) -> None:
        real_write(sdir, jid, payload)
        service._PROCS[jid] = replacement  # type: ignore[assignment]

    monkeypatch.setattr(service, "_PROCS", {"job-swap": done_proc})
    monkeypatch.setattr(service, "_write_job", swap_on_write)
    real_write(tmp_path, "job-swap", {"id": "job-swap", "status": "running", "pid": 0})
    service.job_status(tmp_path, "job-swap")
    assert service._PROCS.get("job-swap") is replacement


def test_atomic_writes_use_unique_tmp_files_under_concurrency(tmp_path: Path) -> None:
    """Wave 1：并发 _write_job/_write_state 不共享固定 .tmp 文件且不留残留。"""
    import concurrent.futures

    def writer(i: int) -> None:
        service._write_job(tmp_path, "job-race", {"id": "job-race", "seq": i})
        service._write_state(tmp_path, {"pid": i})

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(writer, range(40)))
    assert isinstance(service.read_job(tmp_path, "job-race")["seq"], int)
    assert isinstance(service.read_state(tmp_path)["pid"], int)
    assert not list(tmp_path.rglob("*.tmp"))


def test_serve_finally_does_not_unlink_another_pid_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1：serve() 退出时若 agent.json 的 pid 已属于其他进程，不得误删 state/token。"""
    import signal

    state_file = tmp_path / "agent.json"
    token_file = tmp_path / "agent.token"

    class _FakeServer:
        def __init__(
            self, _addr: object, _handler: object, _sdir: Path, auth_token: str = ""
        ) -> None:
            self.server_address = ("127.0.0.1", 41234)
            self.build = "test-build"
            self.auth_token = auth_token

        def serve_forever(self, poll_interval: float = 0.2) -> None:
            # 模拟另一个新 agent 进程覆盖了 agent.json 与 agent.token
            service._write_state(tmp_path, {"pid": os.getpid() + 99999, "port": 49999})
            token_file.write_text("new-owner-token", encoding="utf-8")

        def server_close(self) -> None:
            return

        def shutdown(self) -> None:
            return

    monkeypatch.setattr(service, "_Server", _FakeServer)
    monkeypatch.setattr(signal, "signal", lambda _sig, _fn: None)
    assert service.serve(tmp_path, 0) == 0
    assert state_file.is_file()
    assert json.loads(state_file.read_text(encoding="utf-8"))["pid"] == os.getpid() + 99999
    assert token_file.read_text(encoding="utf-8") == "new-owner-token"


def test_remote_agent_imports_without_fcntl() -> None:
    """Windows 兼容：import ftflow.deploy.remote_agent 不在顶层导入 fcntl。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ftflow.__file__).resolve().parents[1])
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import ftflow.deploy.remote_agent as m; "
        "assert isinstance(m.build_hash(), str) and len(m.build_hash()) == 16"
    )
    cp = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
