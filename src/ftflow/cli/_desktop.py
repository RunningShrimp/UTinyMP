"""M4-A 桌面控制台启动器：回环 URL 校验、独立应用窗口探测与健康轮询拉起。"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.platform_ops import popen_group_kwargs

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_HEALTH_POLL_SECONDS = 0.2
_HEALTH_REQUEST_TIMEOUT_S = 0.5
_MIN_PORT = 1
_MAX_PORT = 65535


def _probe_health(url: str) -> bool:
    """探测本机回环 /api/health，绕过代理环境变量以免误发到远端代理。"""
    health_url = f"{url.rstrip('/')}/api/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(health_url, timeout=_HEALTH_REQUEST_TIMEOUT_S) as resp:
            status = int(getattr(resp, "status", resp.getcode()))
            return 200 <= status < 300
    except (OSError, urllib.error.URLError, ValueError):
        return False


@dataclass(frozen=True)
class LaunchDeps:
    """可注入的启动器外部依赖，便于无副作用单测三条路径与健康轮询。"""

    find_browser: Callable[[], tuple[str, str] | None] | None = None
    popen: Callable[..., Any] = subprocess.Popen
    open_browser: Callable[[str], bool] = webbrowser.open
    probe: Callable[[str], bool] = _probe_health


def is_loopback_http_url(url: str) -> bool:
    """仅允许无 userinfo、明确端口 1..65535、主机为本机回环的 http URL。"""
    if not isinstance(url, str) or not url:
        return False
    if any(ord(ch) < 32 or ord(ch) == 0x7F or ch.isspace() for ch in url):
        return False
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "http":
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    if parsed.hostname not in LOOPBACK_HOSTS:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    return port is not None and _MIN_PORT <= port <= _MAX_PORT


def _validate_loopback_http_url(url: str) -> str:
    if not is_loopback_http_url(url):
        raise FtwError(
            f"拒绝打开非本机回环 HTTP 地址：{url!r}",
            code=EXIT_CONFIG,
            hint="仅允许 http://127.0.0.1:<port>、http://localhost:<port> 或 http://[::1]:<port>",
        )
    return url


def format_loopback_url(host: str, port: int) -> str:
    """构造并校验本机回环控制台 URL（IPv6 自动加方括号）。"""
    normalized = host.strip()
    host_part = f"[{normalized}]" if ":" in normalized else normalized
    return _validate_loopback_http_url(f"http://{host_part}:{port}")


def _windows_candidates() -> list[tuple[str, tuple[str, ...], list[Path]]]:
    bases = [
        base
        for base in (
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("LOCALAPPDATA", ""),
        )
        if base
    ]
    specs = (
        ("msedge", ("msedge", "msedge.exe"), ("Microsoft", "Edge", "Application", "msedge.exe")),
        ("chrome", ("chrome", "chrome.exe"), ("Google", "Chrome", "Application", "chrome.exe")),
        ("chromium", ("chromium", "chromium.exe"), ("Chromium", "Application", "chrome.exe")),
        (
            "brave",
            ("brave", "brave.exe"),
            ("BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
        ),
    )
    return [
        (name, bins, [Path(base, *parts) for base in bases])
        for name, bins, parts in specs
    ]


def _darwin_candidates() -> list[tuple[str, tuple[str, ...], list[Path]]]:
    roots = (Path("/Applications"), Path.home() / "Applications")
    specs = (
        (
            "msedge",
            ("microsoft-edge", "msedge"),
            "Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ),
        ("chrome", ("google-chrome", "chrome"), "Google Chrome.app/Contents/MacOS/Google Chrome"),
        ("chromium", ("chromium",), "Chromium.app/Contents/MacOS/Chromium"),
        ("brave", ("brave-browser", "brave"), "Brave Browser.app/Contents/MacOS/Brave Browser"),
    )
    return [
        (name, bins, [root / rel for root in roots])
        for name, bins, rel in specs
    ]


def _linux_candidates() -> list[tuple[str, tuple[str, ...], list[Path]]]:
    return [
        ("msedge", ("microsoft-edge", "microsoft-edge-stable", "msedge"), []),
        ("chrome", ("google-chrome", "google-chrome-stable", "chrome"), []),
        ("chromium", ("chromium", "chromium-browser"), []),
        ("brave", ("brave-browser", "brave"), []),
    ]


def find_app_browser(
    *,
    platform_name: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
    exists: Callable[[Path], bool] | None = None,
) -> tuple[str, str] | None:
    """按平台优先级查找支持 --app 的浏览器，返回 (名称, 可执行路径) 或 None。"""
    plat = sys.platform if platform_name is None else platform_name
    path_exists = Path.is_file if exists is None else exists
    if plat == "win32":
        candidates = _windows_candidates()
    elif plat == "darwin":
        candidates = _darwin_candidates()
    else:
        candidates = _linux_candidates()
    for name, bins, paths in candidates:
        for binary in bins:
            resolved = which(binary)
            if resolved:
                return (name, resolved)
        for path in paths:
            if path_exists(path):
                return (name, str(path))
    return None


def build_app_launch_argv(
    browser_path: str, url: str, *, profile_dir: Path | None = None
) -> list[str]:
    """构造无 shell 独立应用窗口启动参数，入口强制校验回环 HTTP URL。"""
    if not browser_path or not browser_path.strip():
        raise FtwError("浏览器可执行路径为空", code=EXIT_CONFIG)
    checked_url = _validate_loopback_http_url(url)
    argv = [browser_path, f"--app={checked_url}", "--new-window"]
    if profile_dir is not None:
        argv.append(f"--user-data-dir={profile_dir}")
    return argv


def launch_console_ui(
    url: str,
    *,
    app_mode: bool = True,
    profile_dir: Path | None = None,
    deps: LaunchDeps | None = None,
) -> dict[str, Any]:
    """优先以 --app 窗口打开回环控制台，不可用时回退系统默认浏览器且不崩服务。"""
    checked_url = _validate_loopback_http_url(url)
    active = deps or LaunchDeps()
    finder = active.find_browser or find_app_browser
    if app_mode:
        found = finder()
        if found is not None:
            name, browser_path = found
            argv = build_app_launch_argv(browser_path, checked_url, profile_dir=profile_dir)
            try:
                active.popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    **popen_group_kwargs(),
                )
                return {"mode": "app", "browser": name, "url": checked_url}
            except OSError:
                pass
    try:
        if bool(active.open_browser(checked_url)):
            return {"mode": "browser", "browser": "default", "url": checked_url}
    except (OSError, webbrowser.Error):
        pass
    return {"mode": "none", "browser": None, "url": checked_url}


def _wait_for_health(
    url: str,
    ready_timeout_s: float,
    stop_event: threading.Event,
    probe: Callable[[str], bool],
) -> bool:
    deadline = time.monotonic() + max(0.0, ready_timeout_s)
    while not stop_event.is_set():
        if probe(url):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if stop_event.wait(min(_HEALTH_POLL_SECONDS, remaining)):
            return False
    return False


def start_ui_launcher(
    url: str,
    *,
    app_mode: bool,
    ready_timeout_s: float = 10.0,
    stop_event: threading.Event | None = None,
    deps: LaunchDeps | None = None,
) -> threading.Thread:
    """启动后台守护线程等待 /api/health 就绪后打开控制台 UI。"""
    checked_url = _validate_loopback_http_url(url)
    event = stop_event if stop_event is not None else threading.Event()
    active = deps or LaunchDeps()

    def _run() -> None:
        if _wait_for_health(checked_url, ready_timeout_s, event, active.probe):
            if not event.is_set():
                launch_console_ui(checked_url, app_mode=app_mode, deps=active)

    thread = threading.Thread(target=_run, name="ftflow-ui-launcher", daemon=True)
    thread.start()
    return thread
