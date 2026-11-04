"""远端 agent 运行时：版本、状态与 HTTP /health。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import ftflow
from ftflow.agent import service


def test_version_payload() -> None:
    payload = service.version_payload()
    assert payload["version"] == ftflow.__version__
    assert payload["python"].count(".") == 2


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
    finally:
        process.terminate()
        process.wait(timeout=10)
    assert not (tmp_path / "agent.json").exists()
