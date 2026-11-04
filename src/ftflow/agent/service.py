"""远端常驻 agent：只绑 127.0.0.1，控制面经 SSH 隧道访问（M5）。

只用标准库：远端机器上不需要装 pydantic、fastapi，一个 python3.11+ 解释器即可。
M5 只提供 /health 与状态查询；任务派发接口留给 M6，避免先定死协议再返工。
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

STATE_FILE = "agent.json"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _state_path(state_dir: Path) -> Path:
    return state_dir / STATE_FILE


def read_state(state_dir: Path) -> dict[str, Any]:
    path = _state_path(state_dir)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _write_state(state_dir: Path, payload: dict[str, Any]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    path = _state_path(state_dir)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def version_payload() -> dict[str, Any]:
    import ftflow

    return {
        "version": ftflow.__version__,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "executable": sys.executable,
    }


def status_payload(state_dir: Path) -> dict[str, Any]:
    state = read_state(state_dir)
    pid = int(state.get("pid", 0) or 0)
    running = _pid_alive(pid) and bool(state.get("port"))
    return {
        "running": running,
        "pid": pid if running else 0,
        "port": int(state.get("port", 0) or 0) if running else 0,
        "version": state.get("version") if running else None,
        "started_at": state.get("started_at") if running else None,
        "state_dir": str(state_dir),
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "ftflow-agent"

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
        if self.path not in ("/health", "/"):
            self._send(404, {"error": "not found"})
            return
        payload = version_payload()
        payload.update({"ok": True, "pid": os.getpid(), "time": _now()})
        self._send(200, payload)

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - 基类签名
        return  # 日志由调用方的重定向文件负责，不往 stderr 刷


def serve(state_dir: Path, port: int) -> int:
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    actual_port = int(server.server_address[1])
    _write_state(state_dir, {
        "pid": os.getpid(),
        "port": actual_port,
        "version": version_payload()["version"],
        "started_at": _now(),
    })
    stop = threading.Event()

    def _stop(signum: int, frame: Any) -> None:
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        path = _state_path(state_dir)
        if path.is_file():
            path.unlink()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ftflow-agent", description="ftflow 远端常驻 agent")
    parser.add_argument("--state", default=os.path.expanduser("~/.ftflow/agent"),
                        help="状态目录（agent.json 写在这里）")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--version", action="store_true", help="打印版本后退出")
    group.add_argument("--status", action="store_true", help="打印运行状态后退出")
    group.add_argument("--serve", action="store_true", help="前台启动 HTTP 服务")
    parser.add_argument("--port", type=int, default=0, help="监听端口，0 表示由系统分配")
    args = parser.parse_args(argv)
    state_dir = Path(args.state).expanduser()
    if args.version:
        print(json.dumps(version_payload(), ensure_ascii=False))
        return 0
    if args.status:
        print(json.dumps(status_payload(state_dir), ensure_ascii=False))
        return 0
    return serve(state_dir, args.port)


if __name__ == "__main__":
    raise SystemExit(main())
