"""工作区设置中心、0600 机密库、全链路脱敏与运行时接线测试（REQ-ONB-003）。"""

from __future__ import annotations

import ast
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ftflow.adapters import container
from ftflow.agent import planner
from ftflow.api.app import create_app
from ftflow.cli.main import main as cli_main
from ftflow.core import jobs, models, runner, settings
from ftflow.core.chat import ConversationState
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project
from ftflow.supervisor import worker

SECRET_CHAT = "sk-chat-secret-9876543210"
SECRET_TEACHER = "sk-teacher-secret-11223344"
SECRET_JUDGE = "sk-judge-secret-55667788"
SECRET_HF = "hf_SecretTokenAbcDef123456"
SECRET_MS = "ms_SecretTokenZyXwVu654321"
SECRET_RAW = "super-raw-plain-token-xyz"


def _ws(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return tmp_path


def _hdr(key: str) -> dict[str, str]:
    return {"Idempotency-Key": key}


_REAL_HTTPX_CLIENT = httpx.Client


def _mock_httpx_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
    *,
    seen_streams: list[dict[str, Any]] | None = None,
) -> None:
    class _MockClient(_REAL_HTTPX_CLIENT):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

        def stream(self, method: str, url: Any, **kwargs: Any) -> Any:
            if seen_streams is not None:
                seen_streams.append({"method": method, "url": str(url), **kwargs})
            return super().stream(method, url, **kwargs)

    monkeypatch.setattr(httpx, "Client", _MockClient)


def test_settings_module_is_strict_leaf() -> None:
    """core/settings.py 仅允许 import core.errors/fs/llm_client/locks/paths。"""
    source = Path("src/ftflow/core/settings.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    internal: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("ftflow"):
            if node.module == "ftflow.core":
                internal.update(f"ftflow.core.{alias.name}" for alias in node.names)
            else:
                internal.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("ftflow"):
                    internal.add(alias.name)
    assert internal == {
        "ftflow.core.errors",
        "ftflow.core.fs",
        "ftflow.core.llm_client",
        "ftflow.core.locks",
        "ftflow.core.paths",
    }


def test_secrets_file_atomic_0600_and_never_echoed(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    client = TestClient(create_app(root))
    resp = client.put(
        "/api/settings",
        headers=_hdr("s-save-1"),
        json={
            "chat_llm": {
                "provider": "openai",
                "base_url": "https://llm.invalid/v1",
                "model": "gpt-test",
                "api_key": SECRET_CHAT,
            },
            "distill_teacher": {
                "provider": "deepseek",
                "base_url": "https://teacher.invalid/v1",
                "model": "ds-test",
                "api_key": SECRET_TEACHER,
            },
            "eval_judge": {
                "provider": "anthropic",
                "base_url": "https://judge.invalid",
                "model": "claude-test",
                "api_key": SECRET_JUDGE,
            },
            "hub": {
                "hf_mirror": "https://hf-mirror.com",
                "modelscope_domain": "modelscope.cn",
                "hf_token": SECRET_HF,
                "modelscope_token": SECRET_MS,
            },
        },
    )
    assert resp.status_code == 200
    secrets_path = root / "state" / "secrets.json"
    assert stat.S_IMODE(secrets_path.stat().st_mode) == 0o600
    loaded = settings.load_secrets(root)
    assert SECRET_CHAT not in repr(loaded)
    assert SECRET_HF not in repr(loaded)
    assert SECRET_CHAT not in repr(
        settings.EndpointProbe("chat_llm", "openai", "https://x.invalid", "m", api_key=SECRET_CHAT)
    )

    body = client.get("/api/settings").json()
    raw_json = json.dumps(body, ensure_ascii=False)
    for raw in (SECRET_CHAT, SECRET_TEACHER, SECRET_JUDGE, SECRET_HF, SECRET_MS):
        assert raw not in raw_json
    assert body["chat_llm"]["has_api_key"] is True
    assert body["chat_llm"]["api_key_preview"].endswith(SECRET_CHAT[-4:])
    assert body["distill_teacher"]["has_api_key"] is True
    assert body["eval_judge"]["has_api_key"] is True
    assert body["hub"]["has_hf_token"] is True
    assert body["hub"]["has_modelscope_token"] is True
    assert body["secrets_mode_warning"] is None

    # 权限被放宽时，读取会告警并自动收敛回 0600。
    os.chmod(secrets_path, 0o644)
    warned = client.get("/api/settings").json()
    assert warned["secrets_mode_warning"] is not None
    assert "0o644" in warned["secrets_mode_warning"]
    assert stat.S_IMODE(secrets_path.stat().st_mode) == 0o600


def test_put_settings_tri_state_semantics(tmp_path: Path) -> None:
    root = _ws(tmp_path)
    client = TestClient(create_app(root))
    r1 = client.put(
        "/api/settings",
        headers=_hdr("tri-1"),
        json={
            "chat_llm": {
                "provider": "openai",
                "base_url": "https://a.invalid/v1",
                "model": "m1",
                "api_key": SECRET_CHAT,
            },
            "hub": {"hf_token": SECRET_HF, "modelscope_token": SECRET_MS},
            "cache_root": "custom-cache",
        },
    )
    assert r1.status_code == 200

    # 省略与 null 保持原值。
    r2 = client.put(
        "/api/settings",
        headers=_hdr("tri-2"),
        json={"chat_llm": {"model": None, "api_key": None}, "cache_root": None},
    )
    assert r2.status_code == 200
    assert r2.json()["chat_llm"]["model"] == "m1"
    assert r2.json()["chat_llm"]["has_api_key"] is True
    assert r2.json()["cache_root"] == "custom-cache"

    # 空串清空 model 与 cache_root；clear_* 标志清空对应密钥。
    r3 = client.put(
        "/api/settings",
        headers=_hdr("tri-3"),
        json={
            "chat_llm": {"model": "", "api_key": ""},
            "clear_hf_token": True,
            "hub": {"clear_modelscope_token": True},
            "cache_root": "",
        },
    )
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["chat_llm"]["model"] == ""
    assert b3["chat_llm"]["has_api_key"] is False
    assert b3["hub"]["has_hf_token"] is False
    assert b3["hub"]["has_modelscope_token"] is False
    assert b3["cache_root"] == ""

    # 非法 URL 与控制字符返回 422。
    bad_url = client.put(
        "/api/settings",
        headers=_hdr("tri-bad-1"),
        json={"chat_llm": {"base_url": "ftp://bad.invalid"}},
    )
    assert bad_url.status_code == 422
    bad_ctrl = client.put(
        "/api/settings",
        headers=_hdr("tri-bad-2"),
        json={"chat_llm": {"model": "bad\nmodel"}},
    )
    assert bad_ctrl.status_code == 422
    bad_key = client.put(
        "/api/settings",
        headers=_hdr("tri-bad-3"),
        json={"chat_llm": {"api_key": "abc\r\nHeader: x"}},
    )
    assert bad_key.status_code == 422


def test_settings_test_endpoint_scrubs_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ws(tmp_path)
    client = TestClient(create_app(root))
    client.put(
        "/api/settings",
        headers=_hdr("pt-save"),
        json={
            "chat_llm": {
                "provider": "openai",
                "base_url": "https://chat.invalid/v1",
                "model": "m1",
                "api_key": SECRET_CHAT,
            }
        },
    )

    def fake_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://chat.invalid/v1/chat/completions"
        return httpx.Response(
            401,
            text=f"invalid key {SECRET_CHAT} and Bearer {SECRET_RAW} and {SECRET_HF}",
        )

    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    _mock_httpx_client(monkeypatch, fake_handler)
    res = client.post("/api/settings/test", headers=_hdr("pt-1"), json={"slot": "chat_llm"})
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is False
    for leaked in (SECRET_CHAT, SECRET_RAW, SECRET_HF):
        assert leaked not in body["detail"]

    # 异常路径也必须脱敏（含临时覆盖密钥）。
    temp_secret = "sk-temp-override-99887766"

    def boom_handler(request: httpx.Request) -> httpx.Response:
        raise RuntimeError(f"boom with {temp_secret}")

    _mock_httpx_client(monkeypatch, boom_handler)
    res2 = client.post(
        "/api/settings/test",
        headers=_hdr("pt-2"),
        json={"slot": "chat_llm", "overrides": {"api_key": temp_secret}},
    )
    assert res2.status_code == 200
    assert res2.json()["ok"] is False
    assert temp_secret not in res2.json()["detail"]


def test_chat_hot_reload_and_monkeypatch_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ws(tmp_path)
    called_fallback: list[str] = []

    class StubBackend:
        name = "stub"

        def turn(
            self,
            state: ConversationState,
            slots: dict[str, Any],
            history: list[dict[str, Any]],
            user_input: str,
        ) -> planner.Turn:
            called_fallback.append(user_input)
            return planner.Turn(
                intent=planner.INTENT_PROVIDE_INFO,
                slot_updates={},
                reply="来自 monkeypatch env 后端",
            )

    monkeypatch.setattr(planner, "build_backend_from_env", lambda: StubBackend())
    client = TestClient(create_app(root))

    # 空设置时必须命中 monkeypatch 的 build_backend_from_env。
    c1 = client.post("/api/conversations", headers=_hdr("hr-1"), json={"input": "你好"})
    assert c1.status_code == 201
    assert called_fallback == ["你好"]

    # 保存 Anthropic chat_llm 设置后无需重启 app，下一回合立即热重载切换。
    captured: list[dict[str, Any]] = []

    def fake_handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "json": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "text",
                        "text": (
                            '{"intent":"provide_info","slot_updates":{},'
                            '"reply":"来自工作区热重载"}'
                        ),
                    }
                ]
            },
        )

    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    _mock_httpx_client(monkeypatch, fake_handler)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("FTFLOW_LLM_API_KEY", raising=False)
    put = client.put(
        "/api/settings",
        headers=_hdr("hr-put"),
        json={
            "chat_llm": {
                "provider": "anthropic",
                "base_url": "https://anth.invalid",
                "model": "claude-hot",
                "api_key": SECRET_CHAT,
            }
        },
    )
    assert put.status_code == 200
    cid = c1.json()["conversation"]["id"]
    m1 = client.post(
        f"/api/conversations/{cid}/messages", headers=_hdr("hr-msg"), json={"content": "再说一句"}
    )
    assert m1.status_code == 202
    assert len(captured) == 1
    assert captured[0]["url"] == "https://anth.invalid/v1/messages"
    assert captured[0]["headers"]["x-api-key"] == SECRET_CHAT
    assert captured[0]["headers"]["anthropic-version"] == "2023-06-01"
    # 密钥绝不污染 os.environ。
    assert SECRET_CHAT not in os.environ.values()

    # 显式注入 chat_backend 时不被工作区设置覆盖。
    explicit_hits: list[str] = []

    class ExplicitBackend:
        name = "explicit"

        def turn(
            self,
            state: ConversationState,
            slots: dict[str, Any],
            history: list[dict[str, Any]],
            user_input: str,
        ) -> planner.Turn:
            explicit_hits.append(user_input)
            return planner.Turn(intent=planner.INTENT_PROVIDE_INFO, slot_updates={}, reply="显式")

    client2 = TestClient(create_app(root, chat_backend=ExplicitBackend()))
    c2 = client2.post("/api/conversations", headers=_hdr("hr-exp"), json={"input": "走显式"})
    assert c2.status_code == 201
    assert explicit_hits == ["走显式"]
    assert len(captured) == 1


def test_container_argv_forwards_secret_names_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ws(tmp_path)
    project = new_project(root, "demo", "客服", None)
    settings.update_settings(
        root,
        settings.SettingsPatch(
            hub=settings.HubPatch(
                hf_mirror="https://hf-mirror.com",
                modelscope_domain="modelscope.cn",
                hf_token=SECRET_HF,
                modelscope_token=SECRET_MS,
            )
        ),
    )
    monkeypatch.setattr(container, "podman", lambda: "podman")
    rt = runner.RuntimeSettings(mode="container", model_source="modelscope")
    opts = runner.container_options(project, rt, "job-1")
    assert opts.forward_env == ("HF_TOKEN", "MODELSCOPE_API_TOKEN")
    assert opts.extra_env == (
        ("HF_ENDPOINT", "https://hf-mirror.com"),
        ("MODELSCOPE_ENDPOINT", "modelscope.cn"),
    )
    recipe = project / "recipes" / "llamafactory_sft.yaml"
    argv = container.train_command(project, recipe, options=opts)
    joined = " ".join(argv)
    assert "-e HF_TOKEN" in joined
    assert "-e MODELSCOPE_API_TOKEN" in joined
    assert SECRET_HF not in joined
    assert SECRET_MS not in joined
    assert "-e HF_ENDPOINT=https://hf-mirror.com" in joined

    # 适配器边界禁止往 forward_env 塞 VAR=VAL。
    with pytest.raises(FtwError):
        container.train_command(
            project,
            recipe,
            options=container.ContainerTrainOptions(forward_env=(f"HF_TOKEN={SECRET_HF}",)),
        )

    # runner 合并 env 保留 PATH 且不含明文于 argv。
    merged_env, scrub_vals = runner._runtime_hub_env(project)
    assert merged_env.get("PATH") == os.environ.get("PATH")
    assert merged_env["HF_TOKEN"] == SECRET_HF
    assert merged_env["MODELSCOPE_API_TOKEN"] == SECRET_MS
    assert SECRET_HF in scrub_vals and SECRET_MS in scrub_vals


def test_stream_worker_pull_and_error_json_scrub_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ws(tmp_path)
    project = new_project(root, "demo", "客服", None)
    settings.update_settings(
        root,
        settings.SettingsPatch(
            hub=settings.HubPatch(hf_token=SECRET_HF, modelscope_token=SECRET_MS),
            chat_llm=settings.LlmSlotPatch(api_key=SECRET_CHAT),
        ),
    )

    # 1) runner._stream_to_log: 脱敏 header、stdout 与保留 PATH。
    log_path = root / "state" / "logs" / "stream.log"
    script = (
        "import os; "
        f"print('tok=' + os.environ['HF_TOKEN']); "
        f"print('Bearer {SECRET_RAW}'); "
        f"print('sk-AbCdEf1234567890'); "
        "print('path_ok=' + str(bool(os.environ.get('PATH'))))"
    )
    env, secrets_tuple = runner._runtime_hub_env(project)
    tail, code = runner._stream_to_log(
        [sys.executable, "-c", script],
        project,
        runner.KIND_BUILD,
        log_path,
        options=runner.StreamOptions(
            header=f"hdr {SECRET_CHAT}\n",
            env=env,
            secrets=secrets_tuple,
        ),
    )
    assert code == 0
    logged = log_path.read_text(encoding="utf-8")
    assert "path_ok=True" in logged
    for raw in (SECRET_HF, SECRET_CHAT, SECRET_RAW, "sk-AbCdEf1234567890"):
        assert raw not in logged
        assert raw not in tail

    # 2) runner._stream_to_log: OSError 消息脱敏。
    err_log = root / "state" / "logs" / "oserr.log"
    err_tail, err_code = runner._stream_to_log(
        [f"/nonexistent/{SECRET_CHAT}"],
        project,
        runner.KIND_BUILD,
        err_log,
        options=runner.StreamOptions(secrets=(SECRET_CHAT,)),
    )
    assert err_code == runner.INTERNAL_EXIT
    assert SECRET_CHAT not in err_tail
    assert SECRET_CHAT not in err_log.read_text(encoding="utf-8")

    # 3) worker._run_child: PIPE 逐行脱敏且保留合并 env。
    worker_log = root / "state" / "logs" / "worker.log"
    with worker_log.open("w", encoding="utf-8") as handle:
        wcode = worker._run_child(
            [sys.executable, "-c", script], project, handle, root=root
        )
    assert wcode == 0
    wtext = worker_log.read_text(encoding="utf-8")
    assert "path_ok=True" in wtext
    for raw in (SECRET_HF, SECRET_RAW, "sk-AbCdEf1234567890"):
        assert raw not in wtext

    # 4) worker.main: job.command 脱敏。
    jobs.create_job(
        root,
        "job-scrub-1",
        "demo",
        runner.KIND_BUILD,
        f"cmd --token {SECRET_CHAT}",
        "state/logs/job-scrub-1.log",
        argv=[sys.executable, "-c", f"print('{SECRET_MS}')"],
    )
    jobs.mark_running(root, "job-scrub-1")
    exit_code = worker.main([str(root), "job-scrub-1"])
    assert exit_code == 0
    jlog = (root / "state" / "logs" / "job-scrub-1.log").read_text(encoding="utf-8")
    assert SECRET_CHAT not in jlog
    assert SECRET_MS not in jlog

    # 5) models.pull: 合并 hub env 且失败输出先脱敏再截断。
    fake_ms = tmp_path / "fake-ms"
    fake_ms.write_text(
        "#!/bin/sh\n"
        'echo "fail $MODELSCOPE_API_TOKEN $HF_TOKEN $HF_ENDPOINT" >&2\n'
        "exit 1\n",
        encoding="utf-8",
    )
    fake_ms.chmod(0o755)
    monkeypatch.setattr(models.shutil, "which", lambda _name: str(fake_ms))
    with pytest.raises(FtwError) as caught:
        models.pull("Qwen/Qwen2.5-0.5B-Instruct", "modelscope", root / "cache", root=root)
    assert SECRET_MS not in (caught.value.hint or "")
    assert SECRET_HF not in (caught.value.hint or "")

    # 6) runner.write_error_report: 脱敏 log_tail 与 message。
    run_dir = project / "experiments" / "exp-999"
    run_dir.mkdir(parents=True, exist_ok=True)
    report = runner.write_error_report(
        project,
        run_dir,
        f"RuntimeError: bad {SECRET_CHAT} Bearer {SECRET_RAW}\n",
        exit_code=1,
    )
    rendered = json.dumps(report, ensure_ascii=False)
    assert SECRET_CHAT not in rendered
    assert SECRET_RAW not in rendered


def test_effective_cache_root_used_by_models_and_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "uninit"
    assert settings.effective_cache_root(empty) == empty / "cache"
    assert not empty.exists()

    root = _ws(tmp_path / "ws")
    project = new_project(root, "demo", "客服", None)
    custom_cache = tmp_path / "custom-models"
    settings.update_settings(
        root,
        settings.SettingsPatch(cache_root=str(custom_cache)),
    )
    assert settings.effective_cache_root(root) == custom_cache.resolve()
    assert models.platform_cache(project) == custom_cache.resolve()

    fake_ms = tmp_path / "modelscope"
    fake_ms.write_text(
        "#!/bin/sh\n"
        'cache=""; model=""\n'
        'while [ $# -gt 0 ]; do\n'
        '  case "$1" in\n'
        '    --cache-dir) cache="$2"; shift 2 ;;\n'
        '    --model) model="$2"; shift 2 ;;\n'
        "    *) shift ;;\n"
        "  esac\n"
        "done\n"
        'slug=$(echo "$model" | sed "s|/|--|")\n'
        'mkdir -p "$cache/models/$slug/snapshots/master"\n'
        'echo "{}" > "$cache/models/$slug/snapshots/master/config.json"\n',
        encoding="utf-8",
    )
    fake_ms.chmod(0o755)
    monkeypatch.setattr(models.shutil, "which", lambda _name: str(fake_ms))
    monkeypatch.chdir(root)
    assert cli_main(["pull", "demo", "--model"]) == 0
    assert (
        custom_cache / "models" / "Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "master"
    ).is_dir()


def test_probe_does_not_exfiltrate_saved_secret_on_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ws(tmp_path)
    client = TestClient(create_app(root))
    client.put(
        "/api/settings",
        headers=_hdr("exfil-save"),
        json={
            "chat_llm": {
                "provider": "openai",
                "base_url": "https://saved.invalid/v1",
                "model": "m1",
                "api_key": SECRET_CHAT,
            },
            "distill_teacher": {
                "provider": "openai",
                "model": "t1",
                "api_key": SECRET_TEACHER,
            },
        },
    )
    seen: list[dict[str, str]] = []

    def fake_handler(request: httpx.Request) -> httpx.Response:
        seen.append({k.lower(): v for k, v in request.headers.items()})
        return httpx.Response(200, json={"ok": True})

    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    _mock_httpx_client(monkeypatch, fake_handler)

    # 覆盖 base_url 到不同主机：严禁携带已保存密钥。
    r1 = client.post(
        "/api/settings/test",
        headers=_hdr("exfil-1"),
        json={"slot": "chat_llm", "overrides": {"base_url": "https://evil.invalid/v1"}},
    )
    assert r1.status_code == 200
    assert "authorization" not in seen[-1] and "x-api-key" not in seen[-1]

    # 覆盖 provider：严禁携带已保存密钥。
    r2 = client.post(
        "/api/settings/test",
        headers=_hdr("exfil-2"),
        json={"slot": "chat_llm", "overrides": {"provider": "anthropic"}},
    )
    assert r2.status_code == 200
    assert "authorization" not in seen[-1] and "x-api-key" not in seen[-1]

    # 仅大小写与尾斜杠差异：仍视为同一端点，允许携带已保存密钥。
    r3 = client.post(
        "/api/settings/test",
        headers=_hdr("exfil-3"),
        json={"slot": "chat_llm", "overrides": {"base_url": "https://SAVED.invalid/v1/"}},
    )
    assert r3.status_code == 200
    assert seen[-1]["authorization"] == f"Bearer {SECRET_CHAT}"

    # 已保存 base_url 为空时覆盖 base_url：严禁携带已保存密钥。
    r4 = client.post(
        "/api/settings/test",
        headers=_hdr("exfil-4"),
        json={"slot": "distill_teacher", "overrides": {"base_url": "https://evil.invalid/v1"}},
    )
    assert r4.status_code == 200
    assert "authorization" not in seen[-1] and "x-api-key" not in seen[-1]


def test_anthropic_probe_idempotency_and_boundary_scrub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ws(tmp_path)
    client = TestClient(create_app(root))
    client.put(
        "/api/settings",
        headers=_hdr("ap-save"),
        json={
            "eval_judge": {
                "provider": "anthropic",
                "base_url": "https://anth.invalid",
                "model": "claude-p",
                "api_key": SECRET_JUDGE,
            },
            "hub": {"hf_token": SECRET_HF},
        },
    )
    calls: list[dict[str, Any]] = []
    # 将 SECRET_HF 跨在 200 字符截断边界上，验证先脱敏再截断。
    prefix = "a" * (settings.PROBE_MAX_DETAIL_CHARS - 6)
    long_err = prefix + SECRET_HF + "tail"

    def fake_handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "json": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(500, text=long_err)

    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    _mock_httpx_client(monkeypatch, fake_handler)
    r1 = client.post("/api/settings/test", headers=_hdr("ap-1"), json={"slot": "eval_judge"})
    assert r1.status_code == 200
    assert calls[0]["url"] == "https://anth.invalid/v1/messages"
    assert calls[0]["headers"]["x-api-key"] == SECRET_JUDGE
    assert calls[0]["headers"]["anthropic-version"] == "2023-06-01"
    assert calls[0]["json"]["system"] == "ping"
    assert SECRET_HF[:8] not in r1.json()["detail"]

    # 幂等重放不重复发 HTTP 请求；同键异体返回 409。
    r2 = client.post("/api/settings/test", headers=_hdr("ap-1"), json={"slot": "eval_judge"})
    assert r2.status_code == 200 and r2.json() == r1.json()
    assert len(calls) == 1
    r_conflict = client.post(
        "/api/settings/test",
        headers=_hdr("ap-1"),
        json={"slot": "eval_judge", "overrides": {"model": "other"}},
    )
    assert r_conflict.status_code == 409


def test_url_domain_cache_root_patch_repr_and_symlinks(tmp_path: Path) -> None:
    # Patch repr 隐藏密钥。
    assert SECRET_CHAT not in repr(settings.LlmSlotPatch(api_key=SECRET_CHAT))
    assert SECRET_HF not in repr(settings.HubPatch(hf_token=SECRET_HF, modelscope_token=SECRET_MS))

    # validate_url 拒绝 userinfo / query / fragment，放行本地 http://127.0.0.1。
    assert settings.validate_url("http://127.0.0.1:11434/v1", "base_url")
    for bad in (
        "https://user:pass@host.invalid/v1",
        "https://host.invalid/v1?k=v",
        "https://host.invalid/v1#frag",
        "https://host.invalid/v1?",
    ):
        with pytest.raises(FtwError):
            settings.validate_url(bad, "base_url")

    # modelscope_domain 与相对 cache_root 严格校验。
    root = _ws(tmp_path)
    for bad_domain in ("a=b", "a;b", "bad..host", "host:99999"):
        with pytest.raises(FtwError):
            settings.update_settings(
                root, settings.SettingsPatch(hub=settings.HubPatch(modelscope_domain=bad_domain))
            )
    with pytest.raises(FtwError):
        settings.update_settings(root, settings.SettingsPatch(cache_root="../escape"))
    assert settings.update_settings(
        root, settings.SettingsPatch(hub=settings.HubPatch(modelscope_domain="modelscope.cn"))
    )["hub"]["modelscope_domain"] == "modelscope.cn"

    # symlinked settings.json / secrets.json 被拒绝；planner.turn 仍优雅降级 rule。
    target = tmp_path / "real.json"
    target.write_text("{}", encoding="utf-8")
    secrets_link = root / "state" / "secrets.json"
    secrets_link.unlink(missing_ok=True)
    secrets_link.symlink_to(target)
    with pytest.raises(FtwError):
        settings.load_secrets(root)
    backend = planner.LlmChatBackend.from_config(
        planner.LlmBackendConfig(
            endpoint=planner.LlmEndpoint(
                provider="openai",
                model="m",
                base_url="https://x.invalid/v1",
                secret_getter=settings.secret_getter_for_slot(root, "chat_llm"),
            ),
            caller=lambda _p: (_ for _ in ()).throw(RuntimeError("boom")),
        )
    )
    degraded = backend.turn(ConversationState.CLARIFYING, {}, [], "你好")
    assert "已降级 rule" in degraded.reply
    secrets_link.unlink()

    settings_path = root / "state" / "settings.json"
    settings_path.unlink(missing_ok=True)
    settings_path.symlink_to(target)
    with pytest.raises(FtwError):
        settings.load_settings(root)


def test_execute_cmd_json_jobs_db_and_resume_job_scrub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ws(tmp_path)
    project = new_project(root, "demo", "客服", None)
    settings.update_settings(
        root,
        settings.SettingsPatch(
            hub=settings.HubPatch(hf_token=SECRET_HF, modelscope_token=SECRET_MS),
        ),
    )

    # prepare_run + write_credentials + jobs.db 不含明文密钥，仅含变量名。
    monkeypatch.setattr(container, "podman", lambda: "podman")
    monkeypatch.setattr(runner, "_require_preflight", lambda *_a, **_kw: None)
    rt = runner.RuntimeSettings(mode="container", model_source="modelscope")
    run_ctx = runner.prepare_run(project, runner.KIND_TRAIN_CONTAINER, [], rt)
    runner.write_credentials(project, run_ctx, "job-cred-1", "state/logs/c.log", attempt=1)
    cmd_text = (run_ctx.run_dir / "cmd.json").read_text(encoding="utf-8")
    assert "-e" in cmd_text and "HF_TOKEN" in cmd_text and "MODELSCOPE_API_TOKEN" in cmd_text
    assert SECRET_HF not in cmd_text and SECRET_MS not in cmd_text

    # execute & resume_job：cmd.json、jobs.db、日志与 error.json 均零泄漏且保留 PATH。
    script = (
        "import os, sys; "
        "print('k=' + os.environ['HF_TOKEN'] + ' p=' + str(bool(os.environ.get('PATH')))); "
        "print('err ' + os.environ['MODELSCOPE_API_TOKEN']); "
        "sys.exit(1)"
    )
    job = runner.execute(
        root,
        project,
        "demo",
        runner.KIND_BUILD,
        f"run {SECRET_HF}",
        [sys.executable, "-c", script],
    )
    assert job.status == "failed"
    db_bytes = (root / "state" / "jobs.db").read_bytes()
    assert SECRET_HF.encode() not in db_bytes and SECRET_MS.encode() not in db_bytes
    log_text = (root / job.log_path).read_text(encoding="utf-8")
    assert "p=True" in log_text
    assert SECRET_HF not in log_text and SECRET_MS not in log_text
    err_json = (project / (job.run_dir or "") / "error.json").read_text(encoding="utf-8")
    assert SECRET_HF not in err_json and SECRET_MS not in err_json

    resumed = runner.resume_job(root, project, job.id)
    assert resumed.status == "failed"
    rlog = (root / job.log_path).read_text(encoding="utf-8")
    assert "[retry]" in rlog
    assert SECRET_HF not in rlog and SECRET_MS not in rlog


def test_worker_main_scrubs_ftw_error_and_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ws(tmp_path)
    new_project(root, "demo", "客服", None)
    settings.update_settings(
        root,
        settings.SettingsPatch(
            chat_llm=settings.LlmSlotPatch(api_key=SECRET_CHAT),
            hub=settings.HubPatch(hf_token=SECRET_HF, modelscope_token=SECRET_MS),
        ),
    )

    jobs.create_job(root, "job-ftw", "demo", runner.KIND_BUILD, "ok", "state/logs/ftw.log")
    jobs.mark_running(root, "job-ftw")
    monkeypatch.setattr(
        worker,
        "_run_with_restart",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            FtwError(f"bad {SECRET_CHAT}", hint=f"hint {SECRET_MS}")
        ),
    )
    assert worker.main([str(root), "job-ftw"]) == 2
    ftw_log = (root / "state" / "logs" / "ftw.log").read_text(encoding="utf-8")
    assert SECRET_CHAT not in ftw_log and SECRET_MS not in ftw_log

    jobs.create_job(root, "job-ose", "demo", runner.KIND_BUILD, "ok", "state/logs/ose.log")
    jobs.mark_running(root, "job-ose")
    monkeypatch.setattr(
        worker,
        "_run_with_restart",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(f"boom {SECRET_HF}")),
    )
    assert worker.main([str(root), "job-ose"]) == runner.INTERNAL_EXIT
    ose_log = (root / "state" / "logs" / "ose.log").read_text(encoding="utf-8")
    assert SECRET_HF not in ose_log


def test_container_extra_env_guards_and_pull_boundary_scrub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ws(tmp_path)
    project = new_project(root, "demo", "客服", None)
    recipe = project / "recipes" / "llamafactory_sft.yaml"
    monkeypatch.setattr(container, "podman", lambda: "podman")

    with pytest.raises(FtwError):
        container.train_command(
            project,
            recipe,
            options=container.ContainerTrainOptions(extra_env=(("FOO", "bad\nval"),)),
        )
    for secret_name in ("HF_TOKEN", "MODELSCOPE_API_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        with pytest.raises(FtwError):
            container.train_command(
                project,
                recipe,
                options=container.ContainerTrainOptions(extra_env=((secret_name, "x"),)),
            )

    settings.update_settings(
        root,
        settings.SettingsPatch(hub=settings.HubPatch(modelscope_token=SECRET_MS)),
    )
    # 构造 SECRET_MS 恰好跨在 -200 截断边界上的 stderr。
    suffix = "z" * 194
    fake_ms = tmp_path / "fake-ms-boundary"
    fake_ms.write_text(
        "#!/bin/sh\n"
        f'printf "err %s{suffix}\\n" "$MODELSCOPE_API_TOKEN" >&2\n'
        "exit 1\n",
        encoding="utf-8",
    )
    fake_ms.chmod(0o755)
    monkeypatch.setattr(models.shutil, "which", lambda _name: str(fake_ms))
    with pytest.raises(FtwError) as caught:
        models.pull("Qwen/Qwen2.5-0.5B-Instruct", "modelscope", root / "cache", root=root)
    assert SECRET_MS[-6:] not in (caught.value.hint or "")


def test_probe_ssrf_guard_scrub_patterns_and_settings_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """probe_endpoint 拦 SSRF 并禁重定向；scrub 覆盖新模式；update_settings 持 settings 锁。"""
    import socket

    from ftflow.core import locks
    from ftflow.core.errors import EXIT_CONCURRENT, EXIT_CONFIG

    # 1. 新脱敏模式：x-api-key 与 MODELSCOPE_API_TOKEN
    sample = (
        'x-api-key: plain-hdr-key-123, "X-API-Key": "json-key-456", '
        'MODELSCOPE_API_TOKEN=env-tok-789 "MODELSCOPE_API_TOKEN": "json-tok-000"'
    )
    cleaned = settings.scrub_secrets(sample)
    for leaked in ("plain-hdr-key-123", "json-key-456", "env-tok-789", "json-tok-000"):
        assert leaked not in cleaned

    # 2. SSRF 字面量 IP：链路本地、私网、组播、未指定与 IPv4 映射地址全拒（含 ollama）
    blocked_always = (
        "http://169.254.169.254/latest/meta-data",
        "http://[fe80::1]/v1",
        "http://10.0.0.1/v1",
        "http://172.16.0.1/v1",
        "http://192.168.1.1/v1",
        "http://0.0.0.0/v1",
        "http://[::]/v1",
        "http://224.0.0.1/v1",
        "http://[::ffff:169.254.169.254]/v1",
    )
    for bad_url in blocked_always:
        for provider in ("openai", "ollama"):
            probe = settings.EndpointProbe("chat_llm", provider, bad_url, "m")
            with pytest.raises(FtwError) as caught:
                settings.probe_endpoint(probe)
            assert caught.value.code == EXIT_CONFIG, (provider, bad_url)

    # 3. 回环仅允许 ollama / vllm
    for loop_url in ("http://127.0.0.1:11434/v1", "http://[::1]:11434/v1", "http://localhost/v1"):
        for blocked_provider in ("openai", "anthropic"):
            with pytest.raises(FtwError) as caught_loop:
                settings.probe_endpoint(
                    settings.EndpointProbe("chat_llm", blocked_provider, loop_url, "m")
                )
            assert caught_loop.value.code == EXIT_CONFIG

    seen_kwargs: list[dict[str, Any]] = []

    def fake_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    _mock_httpx_client(monkeypatch, fake_handler, seen_streams=seen_kwargs)
    for ok_provider in ("ollama", "vllm"):
        for loop_url in ("http://127.0.0.1:11434/v1", "http://localhost:8000/v1"):
            res = settings.probe_endpoint(
                settings.EndpointProbe("chat_llm", ok_provider, loop_url, "m")
            )
            assert res["ok"] is True
            assert seen_kwargs[-1]["follow_redirects"] is False

    # 4. DNS 解析到私网/链路本地必须拒绝；解析失败必须 fail-closed
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))],
    )
    with pytest.raises(FtwError) as caught_dns:
        settings.probe_endpoint(
            settings.EndpointProbe("chat_llm", "openai", "https://rebind.example/v1", "m")
        )
    assert caught_dns.value.code == EXIT_CONFIG

    def fail_dns(*_a: Any, **_kw: Any) -> list[Any]:
        raise socket.gaierror("name not resolved")

    monkeypatch.setattr(socket, "getaddrinfo", fail_dns)
    with pytest.raises(FtwError) as caught_unres:
        settings.probe_endpoint(
            settings.EndpointProbe("chat_llm", "openai", "https://missing.example/v1", "m")
        )
    assert caught_unres.value.code == EXIT_CONFIG

    # 5. update_settings 持有 ("settings",) 锁
    root = _ws(tmp_path)
    with locks.acquire(root, ("settings",)):
        with pytest.raises(FtwError) as caught_lock:
            settings.update_settings(root, settings.SettingsPatch(cache_root="x"))
        assert caught_lock.value.code == EXIT_CONCURRENT


def test_update_settings_blocks_ssrf_base_urls(tmp_path: Path) -> None:
    """save-time 校验拦截元数据/私网/非本地回环，并拦截将 ollama 回环槽位切换为 openai。"""
    from ftflow.core.errors import EXIT_CONFIG

    root = _ws(tmp_path)
    for provider, bad_url in (
        ("ollama", "http://169.254.169.254/latest/meta-data"),
        ("openai", "http://10.0.0.1/v1"),
        ("openai", "http://127.0.0.1:11434/v1"),
        ("", "http://127.0.0.1:11434/v1"),
    ):
        with pytest.raises(FtwError) as caught:
            settings.update_settings(
                root,
                settings.SettingsPatch(
                    chat_llm=settings.LlmSlotPatch(provider=provider, base_url=bad_url, model="m")
                ),
            )
        assert caught.value.code == EXIT_CONFIG, (provider, bad_url)

    # 合法 ollama 回环允许保存；后续仅切换 provider 为 openai 必须被拒。
    saved = settings.update_settings(
        root,
        settings.SettingsPatch(
            chat_llm=settings.LlmSlotPatch(
                provider="ollama", base_url="http://127.0.0.1:11434/v1", model="qwen"
            )
        ),
    )
    assert saved["chat_llm"]["base_url"] == "http://127.0.0.1:11434/v1"
    with pytest.raises(FtwError) as caught_switch:
        settings.update_settings(
            root,
            settings.SettingsPatch(chat_llm=settings.LlmSlotPatch(provider="openai")),
        )
    assert caught_switch.value.code == EXIT_CONFIG

