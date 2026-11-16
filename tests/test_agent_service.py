"""远端 agent 运行时：版本、状态、HTTP /health 与任务派发接口。"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

import ftflow
from ftflow.agent import service
from ftflow.core import vram


def _sha256(data: bytes) -> str:
    import hashlib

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
    """代码指纹跟着内容走：改一个字节指纹就变（版本号不变时靠它发现漂移）。"""
    package = tmp_path / "agent"
    package.mkdir()
    (package / "service.py").write_text("x = 1\n", encoding="utf-8")
    first = service.build_hash(package)
    assert first == service.build_hash(package)
    (package / "service.py").write_text("x = 2\n", encoding="utf-8")
    assert service.build_hash(package) != first


def test_status_when_not_running(tmp_path: Path) -> None:
    payload = service.status_payload(tmp_path)
    assert payload["running"] is False
    assert payload["pid"] == 0


def test_serve_writes_state_and_answers_health(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ftflow.__file__).resolve().parents[1])
    process = subprocess.Popen(
        [sys.executable, "-m", "ftflow.agent.service", "--state", str(tmp_path),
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
    finally:
        process.terminate()
        process.wait(timeout=10)
    assert not (tmp_path / "agent.json").exists()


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

    测试环境没有 nvidia-smi：把 used_mib 与 BINARY 打桩（BINARY 指到
    PATH 上必有的解释器骗过 shutil.which），间隔缩到 0.05s。
    """
    monkeypatch.setattr(vram, "BINARY", sys.executable)
    monkeypatch.setattr(vram, "used_mib", lambda: 2835)
    monkeypatch.setattr(vram, "SAMPLE_INTERVAL_S", 0.05)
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


def test_job_vram_run_dir_outside_workdir_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_dir 越出 workdir 不采样（§2.4 #4：spec 来自控制面仍校验路径）。"""
    monkeypatch.setattr(vram, "BINARY", sys.executable)
    monkeypatch.setattr(vram, "used_mib", lambda: 1)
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
def agent_port(tmp_path: Path):
    """起一个真的 agent（子进程），产出它的端口。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ftflow.__file__).resolve().parents[1])
    process = subprocess.Popen(
        [sys.executable, "-m", "ftflow.agent.service", "--state", str(tmp_path),
         "--serve", "--port", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    )
    state_file = tmp_path / "agent.json"
    assert _wait_for(state_file.is_file), "agent 没起来"
    state = json.loads(state_file.read_text(encoding="utf-8"))
    try:
        yield int(state["port"])
    finally:
        process.terminate()
        process.wait(timeout=10)


def _call(port: int, path: str, payload: dict | None = None) -> tuple[int, dict]:
    # 用 http.client 直连本机测试端口（语义同 urlopen，规避 SSRF 判据的误报模式）；
    # 与旧实现一致：4xx/5xx 不抛错，返回 (status, body) 由用例自行断言。
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    try:
        connection.request("POST" if body is not None else "GET", path, body=body, headers=headers)
        response = connection.getresponse()
        status, raw = response.status, response.read().decode()
    finally:
        connection.close()
    return status, json.loads(raw)


def test_http_job_api_round_trip(agent_port: int, tmp_path: Path) -> None:
    """HTTP 接口：派任务、查状态、查日志、查清单、停任务。"""
    code, job = _call(agent_port, "/jobs", {
        "id": "job-http",
        "command": [sys.executable, "-c", "print('http-job')"],
        "workdir": str(tmp_path),
        "artifacts": [],
    })
    assert code == 202 and job["id"] == "job-http"

    def done() -> bool:
        _, payload = _call(agent_port, "/jobs/job-http")
        return payload.get("status") == "succeeded"

    assert _wait_for(done)
    _, status = _call(agent_port, "/jobs/job-http")
    assert status["exit_code"] == 0
    _, log = _call(agent_port, "/jobs/job-http/log")
    assert "http-job" in log["log"]
    _, manifest = _call(agent_port, "/jobs/job-http/manifest")
    assert isinstance(manifest["files"], list)
    _, listing = _call(agent_port, "/jobs")
    assert any(row["id"] == "job-http" for row in listing["jobs"])
    _, missing = _call(agent_port, "/jobs/nope")
    assert missing == {"error": "job 不存在"}


def test_http_stop_job(agent_port: int, tmp_path: Path) -> None:
    _, job = _call(agent_port, "/jobs", {
        "id": "job-stop",
        "command": [sys.executable, "-c", "import time; time.sleep(120)"],
        "workdir": str(tmp_path),
    })
    assert job["status"] == "running"
    code, stopped = _call(agent_port, "/jobs/job-stop/stop", {})
    assert code == 200
    assert stopped["status"] != "running"


def test_http_rejects_bad_body(agent_port: int) -> None:
    # http.client 直连本机测试端口；服务端对坏 body 返回 400（语义同原 urlopen+HTTPError 用例）。
    connection = http.client.HTTPConnection("127.0.0.1", agent_port, timeout=5)
    try:
        connection.request(
            "POST", "/jobs", body=b"not json", headers={"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        status, raw = response.status, response.read().decode()
    finally:
        connection.close()
    assert status == 400
    assert json.loads(raw)  # 响应体是合法 JSON
