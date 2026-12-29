"""--compact JSON 预算压缩与 M4-A 桌面控制台启动器单测。"""

from __future__ import annotations

import argparse
import copy
import json
import threading
import webbrowser
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ftflow.cli import _cmd_chat, _cmd_ops, _compact, _desktop
from ftflow.cli import main as cli_main
from ftflow.cli.main import CliContext, main
from ftflow.core.errors import EXIT_CONFIG, EXIT_INTERNAL, FtwError


def _utf8_bytes(payload: dict[str, Any]) -> int:
    return len(_compact.compact_json_dumps(payload).encode("utf-8"))


def _max_depth(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + max((_max_depth(item) for item in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((_max_depth(item) for item in value), default=0)
    return 0


def test_compact_small_envelope_unchanged() -> None:
    envelope: dict[str, Any] = {
        "ok": True,
        "code": 0,
        "message": "ok",
        "hint": None,
        "data": {"items": [1, 2, 3]},
    }
    compacted = _compact.compact_envelope(envelope)
    assert compacted == envelope
    assert "truncated" not in compacted
    assert "original_bytes" not in compacted


def test_compact_pass1_and_pass2_strategies() -> None:
    # Pass 1：长字符串与超 12 项列表可在首轮压缩到 4 KB 内。
    env_p1: dict[str, Any] = {
        "ok": True,
        "code": 0,
        "message": "pass1",
        "hint": None,
        "data": {
            "text": "a" * 500,
            "items": list(range(20)),
            "filler": ["x" * 100 for _ in range(45)],
        },
    }
    raw_p1 = _utf8_bytes(env_p1)
    assert raw_p1 > _compact.COMPACT_JSON_MAX_BYTES
    res_p1 = _compact.compact_envelope(env_p1)
    assert res_p1["truncated"] is True
    assert res_p1["original_bytes"] == raw_p1
    assert _utf8_bytes(res_p1) <= _compact.COMPACT_JSON_MAX_BYTES
    assert res_p1["data"]["text"].endswith("…")
    assert len(res_p1["data"]["text"]) <= 240
    assert res_p1["data"]["items"][-1] == {"_omitted": 8}

    # Pass 2：深嵌套 + 中等长度文本触发 depth <= 3 折叠。
    nested: dict[str, Any] = {"leaf": "中" * 300}
    for idx in range(6):
        nested = {f"k{idx}": nested}
    env_p2: dict[str, Any] = {
        "ok": True,
        "code": 0,
        "message": "pass2",
        "hint": None,
        "data": {
            "rows": [{"text": "文" * 200, "deep": nested} for _ in range(12)],
        },
    }
    raw_p2 = _utf8_bytes(env_p2)
    assert raw_p2 > _compact.COMPACT_JSON_MAX_BYTES
    res_p2 = _compact.compact_envelope(env_p2)
    assert res_p2["truncated"] is True
    assert res_p2["original_bytes"] == raw_p2
    assert _utf8_bytes(res_p2) <= _compact.COMPACT_JSON_MAX_BYTES
    assert '{"_omitted_depth":true}' in _compact.compact_json_dumps(res_p2)
    assert _max_depth(res_p2["data"]) <= 4


def test_compact_huge_multibyte_data_message_and_hint_strict_limit() -> None:
    huge_data = {f"键{i}": ("中文载荷🚀" + '"\\\n') * 30 for i in range(120)}
    envelope: dict[str, Any] = {
        "ok": False,
        "code": EXIT_CONFIG,
        "message": "错误信息中文🔥" * 500,
        "hint": "修复建议路径\\提示\n" * 500,
        "data": huge_data,
    }
    raw_bytes = _utf8_bytes(envelope)
    assert raw_bytes > _compact.COMPACT_JSON_MAX_BYTES
    result = _compact.compact_envelope(envelope)
    encoded = _compact.compact_json_dumps(result).encode("utf-8")
    assert len(encoded) <= _compact.COMPACT_JSON_MAX_BYTES
    decoded = json.loads(encoded.decode("utf-8"))
    assert decoded["ok"] is False
    assert decoded["code"] == EXIT_CONFIG
    assert decoded["truncated"] is True
    assert decoded["original_bytes"] == raw_bytes
    assert decoded["data"] == {"_summary": "dict(120 keys)", "_omitted": True}
    assert decoded["message"].endswith("…")
    assert decoded["hint"].endswith("…")


def test_compact_preserves_short_hint_and_handles_tiny_budget() -> None:
    envelope: dict[str, Any] = {
        "ok": False,
        "code": EXIT_CONFIG,
        "message": "错误" * 2000,
        "hint": "先跑 ftflow status",
        "data": {"big": "x" * 100},
    }
    result = _compact.compact_envelope(envelope)
    assert _utf8_bytes(result) <= _compact.COMPACT_JSON_MAX_BYTES
    assert result["hint"] == "先跑 ftflow status"
    assert result["message"].endswith("…")

    tiny = _compact.compact_envelope(envelope, max_bytes=80)
    assert _utf8_bytes(tiny) <= 80
    assert tiny["ok"] is False
    assert tiny["code"] == EXIT_CONFIG
    assert tiny["truncated"] is True
    assert "original_bytes" in tiny

    for budget in (60, 40, 2):
        bounded = _compact.compact_envelope(envelope, max_bytes=budget)
        assert _utf8_bytes(bounded) <= budget
    assert _compact.compact_envelope(envelope, max_bytes=2) == {}

    with pytest.raises(ValueError, match=">= 2"):
        _compact.compact_envelope(envelope, max_bytes=1)


def test_compact_does_not_mutate_nested_input() -> None:
    envelope: dict[str, Any] = {
        "ok": True,
        "code": 0,
        "message": "nested",
        "hint": None,
        "data": {
            "text": "a" * 500,
            "items": [{"k": "中" * 100, "nums": list(range(20))} for _ in range(15)],
        },
    }
    snapshot = copy.deepcopy(envelope)
    compacted = _compact.compact_envelope(envelope)
    assert compacted["truncated"] is True
    assert envelope == snapshot


def test_cli_compact_flag_enables_json_and_resets_context(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["new", "demo"]) == 0
    capsys.readouterr()

    # 只传 --compact（子命令前）无需 --json。
    assert main(["--compact", "list"]) == 0
    out_before = capsys.readouterr().out.strip()
    assert ": " not in out_before
    payload_before = json.loads(out_before)
    assert payload_before["ok"] is True
    assert "truncated" not in payload_before

    # 只传 --compact（子命令后）无需 --json。
    assert main(["list", "--compact"]) == 0
    out_after = capsys.readouterr().out.strip()
    assert json.loads(out_after)["data"][0]["name"] == "demo"

    # ContextVar 已重置：后续普通文本模式不受污染。
    assert main(["list"]) == 0
    plain = capsys.readouterr().out
    assert not plain.lstrip().startswith("{")


def test_cli_compact_compresses_ftw_error_and_unexpected_exception(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def raise_huge_ftw(_args: object) -> int:
        raise FtwError("失败详情中" * 900, code=EXIT_CONFIG, hint="建议操作" * 900)

    monkeypatch.setattr(cli_main, "_cmd_list", raise_huge_ftw)
    capsys.readouterr()
    assert main(["--compact", "list"]) == EXIT_CONFIG
    raw_ftw = capsys.readouterr().out.strip()
    assert len(raw_ftw.encode("utf-8")) <= _compact.COMPACT_JSON_MAX_BYTES
    ftw_payload = json.loads(raw_ftw)
    assert ftw_payload["ok"] is False
    assert ftw_payload["code"] == EXIT_CONFIG
    assert ftw_payload["truncated"] is True

    def raise_boom(_args: object) -> int:
        raise RuntimeError("SECRET-INTERNAL")

    monkeypatch.setattr(cli_main, "_cmd_list", raise_boom)
    monkeypatch.setattr(cli_main.logger, "exception", lambda *_a, **_kw: None)
    assert main(["list", "--compact"]) == EXIT_INTERNAL
    raw_boom = capsys.readouterr().out.strip()
    assert len(raw_boom.encode("utf-8")) <= _compact.COMPACT_JSON_MAX_BYTES
    boom_payload = json.loads(raw_boom)
    assert boom_payload["ok"] is False
    assert boom_payload["code"] == EXIT_INTERNAL
    assert "SECRET-INTERNAL" not in raw_boom


def test_compact_rejected_on_streaming_and_repl(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--compact", "status", "--watch"]) == EXIT_CONFIG
    status_out = capsys.readouterr().out
    assert "不能与" in status_out
    assert json.loads(status_out)["code"] == EXIT_CONFIG

    assert main(["--compact", "logs", "job-x", "-f"]) == EXIT_CONFIG
    logs_out = capsys.readouterr().out
    assert "不能与" in logs_out
    assert json.loads(logs_out)["code"] == EXIT_CONFIG

    assert main(["--compact", "chat"]) == EXIT_CONFIG
    chat_out = capsys.readouterr().out
    assert "不能与" in chat_out
    assert json.loads(chat_out)["code"] == EXIT_CONFIG

    # 直接调用 handler 且只置 compact=True、as_json=False 也必须拒绝。
    dummy_ctx: Any = SimpleNamespace()
    with pytest.raises(FtwError) as exc_status:
        _cmd_ops.cmd_status(
            argparse.Namespace(watch=True, as_json=False, compact=True), dummy_ctx
        )
    assert exc_status.value.code == EXIT_CONFIG
    assert "--compact" in exc_status.value.message

    with pytest.raises(FtwError) as exc_logs:
        _cmd_ops.cmd_logs(
            argparse.Namespace(follow=True, as_json=False, compact=True), dummy_ctx
        )
    assert exc_logs.value.code == EXIT_CONFIG
    assert "--compact" in exc_logs.value.message

    with pytest.raises(FtwError) as exc_chat:
        _cmd_chat._cmd_chat_repl(
            argparse.Namespace(as_json=False, compact=True, cid=""), dummy_ctx
        )
    assert exc_chat.value.code == EXIT_CONFIG
    assert "--compact" in exc_chat.value.message


def test_find_app_browser_cross_platform() -> None:
    win_found = _desktop.find_app_browser(
        platform_name="win32",
        which=lambda name: r"C:\Edge\msedge.exe" if name == "msedge" else None,
        exists=lambda _p: False,
    )
    assert win_found == ("msedge", r"C:\Edge\msedge.exe")

    win_path_found = _desktop.find_app_browser(
        platform_name="win32",
        which=lambda _n: None,
        exists=lambda path: "msedge.exe" in str(path),
    )
    assert win_path_found is not None and win_path_found[0] == "msedge"

    darwin_found = _desktop.find_app_browser(
        platform_name="darwin",
        which=lambda _n: None,
        exists=lambda path: "Google Chrome" in str(path),
    )
    assert darwin_found == (
        "chrome",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    )

    linux_found = _desktop.find_app_browser(
        platform_name="linux",
        which=lambda name: "/usr/bin/chromium" if name == "chromium" else None,
        exists=lambda _p: False,
    )
    assert linux_found == ("chromium", "/usr/bin/chromium")

    assert (
        _desktop.find_app_browser(
            platform_name="linux",
            which=lambda _n: None,
            exists=lambda _p: False,
        )
        is None
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "https://evil.com",
        "https://127.0.0.1:8000",
        "javascript:alert(1)",
        "http://user:pass@127.0.0.1:8000",
        "http://@127.0.0.1:8000",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "http://127.0.0.1",
        "http://0.0.0.0:8000",
        "http://127.0.0.1:8000\n--bad",
        "http://127.0.0.1:8000/\x7f",
    ],
)
def test_build_app_launch_argv_rejects_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(FtwError) as exc:
        _desktop.build_app_launch_argv("/usr/bin/chromium", bad_url)
    assert exc.value.code == EXIT_CONFIG


def test_build_app_launch_argv_accepts_loopback_and_profile(tmp_path: Path) -> None:
    argv = _desktop.build_app_launch_argv(
        "/usr/bin/chromium", "http://[::1]:8010", profile_dir=tmp_path / "profile"
    )
    assert argv == [
        "/usr/bin/chromium",
        "--app=http://[::1]:8010",
        "--new-window",
        f"--user-data-dir={tmp_path / 'profile'}",
    ]


def test_launch_console_ui_three_paths() -> None:
    captured: list[tuple[list[str], dict[str, Any]]] = []

    def fake_popen(argv: list[str], **kwargs: Any) -> object:
        captured.append((argv, kwargs))
        return object()

    app_res = _desktop.launch_console_ui(
        "http://127.0.0.1:8000",
        app_mode=True,
        deps=_desktop.LaunchDeps(
            find_browser=lambda: ("chrome", "/usr/bin/google-chrome"),
            popen=fake_popen,
            open_browser=lambda _u: False,
        ),
    )
    assert app_res == {"mode": "app", "browser": "chrome", "url": "http://127.0.0.1:8000"}
    assert captured and captured[0][0] == [
        "/usr/bin/google-chrome",
        "--app=http://127.0.0.1:8000",
        "--new-window",
    ]

    # 无独立窗口浏览器时回退系统默认浏览器。
    opened_urls: list[str] = []
    browser_res = _desktop.launch_console_ui(
        "http://localhost:8000",
        app_mode=True,
        deps=_desktop.LaunchDeps(
            find_browser=lambda: None,
            popen=fake_popen,
            open_browser=lambda u: opened_urls.append(u) or True,
        ),
    )
    assert browser_res == {
        "mode": "browser",
        "browser": "default",
        "url": "http://localhost:8000",
    }
    assert opened_urls == ["http://localhost:8000"]

    # Popen 失败且 webbrowser 抛异常/返回 False 时不崩服务，返回 mode=none。
    def broken_popen(*_a: Any, **_kw: Any) -> object:
        raise OSError("spawn failed")

    def broken_browser(_u: str) -> bool:
        raise webbrowser.Error("no browser")

    none_res = _desktop.launch_console_ui(
        "http://127.0.0.1:8000",
        app_mode=True,
        deps=_desktop.LaunchDeps(
            find_browser=lambda: ("chrome", "/bad/chrome"),
            popen=broken_popen,
            open_browser=broken_browser,
        ),
    )
    assert none_res == {"mode": "none", "browser": None, "url": "http://127.0.0.1:8000"}


def test_start_ui_launcher_waits_and_stops() -> None:
    launched = threading.Event()
    calls: list[str] = []
    attempts = {"n": 0}

    def flaky_probe(_url: str) -> bool:
        attempts["n"] += 1
        return attempts["n"] >= 2

    thread = _desktop.start_ui_launcher(
        "http://127.0.0.1:8000",
        app_mode=False,
        ready_timeout_s=2.0,
        deps=_desktop.LaunchDeps(
            probe=flaky_probe,
            open_browser=lambda u: calls.append(u) or launched.set() or True,
        ),
    )
    assert launched.wait(timeout=2.0)
    thread.join(timeout=1.0)
    assert calls == ["http://127.0.0.1:8000"]
    assert attempts["n"] >= 2

    stop_event = threading.Event()
    stop_event.set()
    never_called: list[str] = []
    stopped_thread = _desktop.start_ui_launcher(
        "http://127.0.0.1:8000",
        app_mode=True,
        stop_event=stop_event,
        deps=_desktop.LaunchDeps(
            probe=lambda _u: True,
            open_browser=lambda u: never_called.append(u) or True,
        ),
    )
    stopped_thread.join(timeout=1.0)
    assert never_called == []


def test_cmd_web_app_open_and_rejects_non_loopback(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    from ftflow.api import app as api_app

    launcher_calls: list[dict[str, Any]] = []
    uvicorn_calls: list[dict[str, Any]] = []

    def fake_launcher(
        url: str,
        *,
        app_mode: bool,
        ready_timeout_s: float = 10.0,
        stop_event: threading.Event | None = None,
        deps: _desktop.LaunchDeps | None = None,
    ) -> threading.Thread:
        launcher_calls.append({"url": url, "app_mode": app_mode, "stop_event": stop_event})
        t = threading.Thread(target=lambda: None, daemon=True)
        t.start()
        return t

    monkeypatch.setattr(_desktop, "start_ui_launcher", fake_launcher)
    monkeypatch.setattr(api_app, "create_app", lambda *_a, **_kw: object())
    monkeypatch.setattr(
        uvicorn, "run", lambda _app, **kwargs: uvicorn_calls.append(kwargs)
    )

    assert main(["web", "--app", "--port", "8010"]) == 0
    assert launcher_calls[-1]["url"] == "http://127.0.0.1:8010"
    assert launcher_calls[-1]["app_mode"] is True
    assert launcher_calls[-1]["stop_event"].is_set() is True

    assert main(["web", "--open", "--host", "::1", "--port", "8020"]) == 0
    assert launcher_calls[-1]["url"] == "http://[::1]:8020"
    assert launcher_calls[-1]["app_mode"] is False
    assert launcher_calls[-1]["stop_event"].is_set() is True

    # 即使带 --token，非回环地址也拒绝 --app / --open。
    assert main(["web", "--app", "--host", "0.0.0.0", "--token", "secret"]) == EXIT_CONFIG
    assert main(["web", "--open", "--host", "0.0.0.0", "--token", "secret"]) == EXIT_CONFIG
    assert len(uvicorn_calls) == 2

    # 直接调用 cmd_web 时同样拒绝。
    ctx = CliContext(
        emit=lambda *_a, **_kw: None,
        project_root=lambda: workspace,
        project_dir=lambda name: workspace / "projects" / name,
        write_json=lambda *_a, **_kw: None,
        confirm=lambda *_a, **_kw: True,
        resolve_static=lambda _v: None,
        start_detached=cli_main.start_detached,
        diagnosis_line=lambda *_a, **_kw: "",
    )
    with pytest.raises(FtwError) as exc:
        _cmd_ops.cmd_web(
            argparse.Namespace(
                host="10.0.0.5",
                port=8000,
                token="secret",
                static="",
                app=True,
                open=False,
                as_json=False,
            ),
            ctx,
        )
    assert exc.value.code == EXIT_CONFIG
