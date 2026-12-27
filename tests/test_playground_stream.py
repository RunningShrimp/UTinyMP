"""M1-E Task 2：Playground 版本冲突提示、R6 阻塞任务、顺序双路 SSE 与测试集抽题。"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api import routes_playground
from ftflow.api.app import create_app
from ftflow.core import jobs, locks
from ftflow.core.errors import EXIT_CONCURRENT, FtwError
from ftflow.core.workspace import init_workspace, new_project


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return tmp_path


def _make_adapter(proj_dir: Path, exp_id: str) -> Path:
    adapter_dir = proj_dir / "artifacts" / "adapters" / exp_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    return adapter_dir


def _fake_start(
    root: Path,
    project: str,
    kind: str,
    command: str,
    *,
    argv: list[str] | None = None,
    port: int | None = None,
) -> jobs.Job:
    job_id = jobs.next_id()
    job = jobs.create_job(
        root,
        job_id,
        project,
        kind,
        command,
        f"state/logs/{job_id}.log",
        argv=argv,
        port=port,
    )
    jobs.mark_running(root, job_id)
    return jobs.get_job(root, job_id) or job


def _parse_sse(raw: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if line.startswith("data:"):
            events.append(json.loads(line[5:].strip()))
    return events


def test_playground_start_returns_409_on_changed_adapter_without_killing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """运行中切不同非空 adapter 返回 409 且绝不强杀；空或相同 adapter 返回 200 复用。"""
    proj_dir = new_project(workspace, "demo", "客服", None)
    _make_adapter(proj_dir, "exp-001")
    _make_adapter(proj_dir, "exp-002")
    outside = workspace / "outside-exp"
    outside.mkdir()
    (outside / "adapter_config.json").write_text("{}", encoding="utf-8")
    (proj_dir / "artifacts" / "adapters" / "exp-003").symlink_to(outside)

    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    stop_calls: list[str] = []

    def _forbidden_stop(root: Path, job_id: str, grace_s: int = 10) -> dict[str, Any]:
        stop_calls.append(job_id)
        return {"job_id": job_id, "status": "cancelled"}

    monkeypatch.setattr(app_module.service, "stop_job", _forbidden_stop)
    client = TestClient(create_app(workspace))

    started = client.post(
        "/api/projects/demo/playground/start",
        json={"adapter": "artifacts/adapters/exp-001"},
        headers={"Idempotency-Key": "pg-s1"},
    )
    assert started.status_code == 202
    active_job_id = started.json()["job_id"]

    # health 返回当前加载的 exp-001
    monkeypatch.setattr(
        routes_playground.httpx,
        "get",
        lambda url, timeout=2.0: httpx.Response(
            200,
            json={
                "status": "ok",
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "adapter": True,
                "adapter_path": "artifacts/adapters/exp-001",
                "device": "cpu",
                "idle_timeout_s": 900,
            },
        ),
    )

    # 空串 / 空白 / 同版本均复用 200
    for idx, req_adapter in enumerate(("", "   ", "artifacts/adapters/exp-001")):
        reused = client.post(
            "/api/projects/demo/playground/start",
            json={"adapter": req_adapter},
            headers={"Idempotency-Key": f"pg-reuse-{idx}"},
        )
        assert reused.status_code == 200
        assert reused.json()["job_id"] == active_job_id

    # 显式切换不同版本 -> 409 Problem Details，绝不调 stop_job
    conflict = client.post(
        "/api/projects/demo/playground/start",
        json={"adapter": "artifacts/adapters/exp-002"},
        headers={"Idempotency-Key": "pg-switch"},
    )
    assert conflict.status_code == 409
    body = conflict.json()
    assert body["current_adapter"] == "artifacts/adapters/exp-001"
    assert body["requested_adapter"] == "artifacts/adapters/exp-002"
    assert "停止" in body["hint"]
    assert stop_calls == []
    assert jobs.get_job(workspace, active_job_id).status == "running"

    # 非法/穿越/NUL/符号链接 adapter -> 422 且不杀进程
    for idx, bad_adapter in enumerate(
        ("../outside-exp", "artifacts/adapters/exp-003", "artifacts/adapters/exp-001\x00x")
    ):
        bad = client.post(
            "/api/projects/demo/playground/start",
            json={"adapter": bad_adapter},
            headers={"Idempotency-Key": f"pg-bad-{idx}"},
        )
        assert bad.status_code == 422
    assert stop_calls == []

    # health 不可达（预热中）仍从 argv 回退比对 adapter
    monkeypatch.setattr(
        routes_playground.httpx,
        "get",
        lambda url, timeout=2.0: (_ for _ in ()).throw(httpx.ConnectError("warming")),
    )
    warming_conflict = client.post(
        "/api/projects/demo/playground/start",
        json={"adapter": "artifacts/adapters/exp-002"},
        headers={"Idempotency-Key": "pg-warm-switch"},
    )
    assert warming_conflict.status_code == 409
    assert warming_conflict.json()["current_adapter"] == "artifacts/adapters/exp-001"
    assert stop_calls == []


def test_playground_r6_conflict_includes_blocking_job(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6 冲突返回 409 (code=17) 并透出同工程/跨工程 blocking_job，外部锁为 None。"""
    new_project(workspace, "demo", "客服", None)
    new_project(workspace, "other", "其他", None)
    client = TestClient(create_app(workspace))

    # 1. 同工程在跑训练任务
    same_id = jobs.next_id()
    jobs.create_job(workspace, same_id, "demo", "train.llamafactory", "train", "state/logs/a.log")
    jobs.mark_running(workspace, same_id)
    same_resp = client.post(
        "/api/projects/demo/playground/start",
        json={},
        headers={"Idempotency-Key": "r6-same"},
    )
    assert same_resp.status_code == 409
    assert same_resp.json()["code"] == EXIT_CONCURRENT
    assert same_resp.json()["blocking_job"] == {
        "id": same_id,
        "kind": "train.llamafactory",
        "status": "running",
        "project": "demo",
    }
    jobs.mark_finished(workspace, same_id, 0)

    # 2. 跨工程 GPU 锁冲突：跳过非 GPU 的 data.build，命中 other 工程训练任务
    gpu_id = jobs.next_id()
    jobs.create_job(workspace, gpu_id, "other", "train.llamafactory", "train", "state/logs/b.log")
    jobs.mark_running(workspace, gpu_id)
    build_id = jobs.next_id()
    jobs.create_job(workspace, build_id, "other", "data.build", "build", "state/logs/c.log")
    jobs.mark_running(workspace, build_id)

    real_acquire = locks.acquire

    def _gpu_locked(*args: object, **kwargs: object) -> Any:
        raise FtwError("资源被占用：gpu-all", code=EXIT_CONCURRENT, hint="忙")

    monkeypatch.setattr(locks, "acquire", _gpu_locked)
    cross_resp = client.post(
        "/api/projects/demo/playground/start",
        json={},
        headers={"Idempotency-Key": "r6-cross"},
    )
    assert cross_resp.status_code == 409
    assert cross_resp.json()["code"] == EXIT_CONCURRENT
    assert cross_resp.json()["blocking_job"] == {
        "id": gpu_id,
        "kind": "train.llamafactory",
        "status": "running",
        "project": "other",
    }

    # 3. 外部 CLI 持 flock（DB 中无活跃 GPU 任务）-> blocking_job 为 None
    jobs.mark_finished(workspace, gpu_id, 0)
    monkeypatch.setattr(locks, "acquire", real_acquire)
    with real_acquire(workspace, ("gpu-all",)):
        monkeypatch.setattr(
            routes_playground,
            "_playground_lock_names",
            lambda proj, name: ("project-demo", "gpu-all"),
        )
        ext_resp = client.post(
            "/api/projects/demo/playground/start",
            json={},
            headers={"Idempotency-Key": "r6-ext"},
        )
    assert ext_resp.status_code == 409
    assert ext_resp.json()["code"] == EXIT_CONCURRENT
    assert ext_resp.json()["blocking_job"] is None


class _FakeStreamResp:
    def __init__(
        self,
        *,
        status_code: int = 200,
        content_type: str = "text/event-stream",
        lines: list[str] | None = None,
        json_body: dict[str, Any] | None = None,
        on_exit: Any = None,
    ) -> None:
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self._lines = lines or []
        self._json_body = json_body
        self._on_exit = on_exit

    def __enter__(self) -> _FakeStreamResp:
        return self

    def __exit__(self, *args: object) -> bool:
        if self._on_exit is not None:
            self._on_exit()
        return False

    def iter_lines(self) -> Any:
        yield from self._lines

    def read(self) -> bytes:
        return json.dumps(self._json_body or {}, ensure_ascii=False).encode("utf-8")

    def json(self) -> dict[str, Any]:
        assert self._json_body is not None
        return self._json_body


class _SequentialClientFactory:
    def __init__(
        self,
        *,
        health_resp: httpx.Response | Exception,
        stream_responses: dict[bool, _FakeStreamResp],
        events: list[str],
        payloads: list[dict[str, Any]],
        client_kwargs: list[dict[str, Any]],
    ) -> None:
        self.health_resp = health_resp
        self.stream_responses = stream_responses
        self.events = events
        self.payloads = payloads
        self.client_kwargs = client_kwargs

    def __call__(self, **kwargs: Any) -> Any:
        self.client_kwargs.append(dict(kwargs))
        factory = self

        class _Client:
            def __enter__(self) -> _Client:
                return self

            def __exit__(self, *args: object) -> bool:
                return False

            def get(self, url: str, timeout: float | None = None) -> httpx.Response:
                if isinstance(factory.health_resp, Exception):
                    raise factory.health_resp
                return factory.health_resp

            def stream(self, method: str, url: str, json: dict[str, Any]) -> _FakeStreamResp:
                use_adapter = bool(json["use_adapter"])
                lane = "finetuned" if use_adapter else "base"
                factory.events.append(f"stream_open:{lane}")
                factory.payloads.append(json)
                resp = factory.stream_responses[use_adapter]
                orig_exit = resp._on_exit

                def _exit() -> None:
                    factory.events.append(f"stream_close:{lane}")
                    if orig_exit is not None:
                        orig_exit()

                resp._on_exit = _exit
                return resp

        return _Client()


def test_playground_compare_stream_sequential_isolated_lanes_and_json_fallback(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """compare/stream：流前 Problem Details、严格串行双路历史隔离与 JSON 自动降级。"""
    proj_dir = new_project(workspace, "demo", "客服", None)
    _make_adapter(proj_dir, "exp-001")
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    client = TestClient(create_app(workspace))

    # 1. 未启动时返回 409 Problem Details JSON（非 StreamingResponse）
    inactive = client.post("/api/projects/demo/playground/compare/stream", json={"prompt": "你好"})
    assert inactive.status_code == 409
    assert "application/json" in inactive.headers["content-type"]

    # 启动试聊
    assert (
        client.post(
            "/api/projects/demo/playground/start",
            json={},
            headers={"Idempotency-Key": "pg-stream-start"},
        ).status_code
        == 202
    )

    # 2. 参数校验均在流前返回 422 Problem Details JSON
    for bad_payload in (
        {},
        {"prompt": "   "},
        {"prompt": "", "base_messages": []},
        {"base_messages": [{"role": "assistant", "content": "只有回答"}]},
        {"base_messages": [{"role": "user", "content": "   "}]},
        {"messages": [{"role": "wizard", "content": "非法角色"}]},
    ):
        bad = client.post("/api/projects/demo/playground/compare/stream", json=bad_payload)
        assert bad.status_code == 422
        assert "application/json" in bad.headers["content-type"]

    # 3. /health 未就绪（503 / 302 / ConnectError）均在流前返回 503 Problem Details JSON
    for health_val in (
        httpx.Response(503),
        httpx.Response(302, headers={"Location": "http://evil.example/health"}),
        httpx.ConnectError("down"),
    ):
        factory = _SequentialClientFactory(
            health_resp=health_val,
            stream_responses={},
            events=[],
            payloads=[],
            client_kwargs=[],
        )
        monkeypatch.setattr(routes_playground.httpx, "Client", factory)
        not_ready = client.post(
            "/api/projects/demo/playground/compare/stream", json={"prompt": "你好"}
        )
        assert not_ready.status_code == 503
        assert "application/json" in not_ready.headers["content-type"]

    # 4. 严格串行、两路消息完全隔离、安全 httpx 参数（禁重定向与 env proxy）
    base_msgs = [
        {"role": "user", "content": "第一问"},
        {"role": "assistant", "content": "基座旧答"},
        {"role": "user", "content": "第二问"},
    ]
    tuned_msgs = [
        {"role": "user", "content": "第一问"},
        {"role": "assistant", "content": "微调旧答"},
        {"role": "user", "content": "第二问"},
    ]
    events_log: list[str] = []
    sent_payloads: list[dict[str, Any]] = []
    client_kwargs: list[dict[str, Any]] = []
    factory = _SequentialClientFactory(
        health_resp=httpx.Response(200, json={"status": "ok", "adapter": True, "device": "cpu"}),
        stream_responses={
            False: _FakeStreamResp(
                lines=[
                    'data: {"mode":"base","choices":[{"delta":{"content":"B1"}}]}',
                    'data: {"mode":"base","choices":[{"delta":{"content":"B2"}}]}',
                    "data: [DONE]",
                ]
            ),
            True: _FakeStreamResp(
                lines=[
                    'data: {"mode":"finetuned","choices":[{"delta":{"content":"F1"}}]}',
                    "data: [DONE]",
                ]
            ),
        },
        events=events_log,
        payloads=sent_payloads,
        client_kwargs=client_kwargs,
    )
    monkeypatch.setattr(routes_playground.httpx, "Client", factory)
    resp = client.post(
        "/api/projects/demo/playground/compare/stream",
        json={"prompt": "", "base_messages": base_msgs, "finetuned_messages": tuned_msgs},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert resp.headers.get("cache-control") == "no-cache"
    assert resp.headers.get("x-accel-buffering") == "no"
    assert events_log == [
        "stream_open:base",
        "stream_close:base",
        "stream_open:finetuned",
        "stream_close:finetuned",
    ]
    assert sent_payloads[0]["messages"] == base_msgs
    assert sent_payloads[1]["messages"] == tuned_msgs
    assert all(kw["follow_redirects"] is False and kw["trust_env"] is False for kw in client_kwargs)

    sse = _parse_sse(resp.text)
    assert [e["type"] for e in sse] == [
        "meta",
        "lane_start",
        "delta",
        "delta",
        "lane_done",
        "lane_start",
        "delta",
        "lane_done",
        "done",
    ]
    assert sse[1]["lane"] == "base"
    assert sse[2] == {"type": "delta", "lane": "base", "text": "B1"}
    assert sse[3] == {"type": "delta", "lane": "base", "text": "B2"}
    assert sse[4]["lane"] == "base" and sse[4]["mode"] == "base"
    assert sse[5]["lane"] == "finetuned"
    assert sse[6] == {"type": "delta", "lane": "finetuned", "text": "F1"}
    assert sse[7]["lane"] == "finetuned" and sse[7]["mode"] == "finetuned"

    # 5. 旧版非流式 application/json 自动降级，且重定向/非2xx 转 lane_error
    fallback_factory = _SequentialClientFactory(
        health_resp=httpx.Response(200, json={"status": "ok", "adapter": True, "device": "cpu"}),
        stream_responses={
            False: _FakeStreamResp(
                content_type="application/json",
                json_body={
                    "mode": "base",
                    "choices": [{"message": {"role": "assistant", "content": "整段基座"}}],
                },
            ),
            True: _FakeStreamResp(status_code=302),
        },
        events=[],
        payloads=[],
        client_kwargs=[],
    )
    monkeypatch.setattr(routes_playground.httpx, "Client", fallback_factory)
    fb_resp = client.post(
        "/api/projects/demo/playground/compare/stream",
        json={"prompt": "退货"},
    )
    assert fb_resp.status_code == 200
    fb_sse = _parse_sse(fb_resp.text)
    assert [e["type"] for e in fb_sse] == [
        "meta",
        "lane_start",
        "delta",
        "lane_done",
        "lane_start",
        "lane_error",
        "done",
    ]
    assert fb_sse[2] == {"type": "delta", "lane": "base", "text": "整段基座"}
    assert fb_sse[5]["lane"] == "finetuned"

    # 6. 仅提供 base_messages 时绝不把 base_messages 泄露给 finetuned 路
    solo_events: list[str] = []
    solo_factory = _SequentialClientFactory(
        health_resp=httpx.Response(200, json={"status": "ok", "adapter": True, "device": "cpu"}),
        stream_responses={
            False: _FakeStreamResp(
                lines=['data: {"choices":[{"delta":{"content":"solo"}}]}', "data: [DONE]"]
            ),
        },
        events=solo_events,
        payloads=[],
        client_kwargs=[],
    )
    monkeypatch.setattr(routes_playground.httpx, "Client", solo_factory)
    solo_resp = client.post(
        "/api/projects/demo/playground/compare/stream",
        json={"prompt": "", "base_messages": base_msgs},
    )
    assert solo_resp.status_code == 200
    assert solo_events == ["stream_open:base", "stream_close:base"]

    # 7. 客户端中途断开（关闭生成器）时仍须关闭上游流句柄
    disc_events: list[str] = []
    disc_factory = _SequentialClientFactory(
        health_resp=httpx.Response(200, json={"status": "ok", "adapter": True, "device": "cpu"}),
        stream_responses={
            False: _FakeStreamResp(
                lines=[
                    'data: {"choices":[{"delta":{"content":"part1"}}]}',
                    'data: {"choices":[{"delta":{"content":"part2"}}]}',
                    "data: [DONE]",
                ]
            ),
            True: _FakeStreamResp(lines=["data: [DONE]"]),
        },
        events=disc_events,
        payloads=[],
        client_kwargs=[],
    )
    monkeypatch.setattr(routes_playground.httpx, "Client", disc_factory)
    lane_req = routes_playground._LaneRequest(
        "http://127.0.0.1:8000", "base", base_msgs, False, 64, 0.2
    )
    with disc_factory() as client_obj:
        gen = routes_playground._stream_lane(workspace, client_obj, lane_req)
        assert "lane_start" in next(gen)
        assert "part1" in next(gen)
        gen.close()
    assert disc_events == ["stream_open:base", "stream_close:base"]

    # 8. 非流式 /compare 同样支持 prompt="" + 独立 base_messages / finetuned_messages
    class _SyncCompareClient:
        def __init__(self, timeout: float = 60.0) -> None:
            self.seen: list[tuple[bool, list[dict[str, str]]]] = []

        def __enter__(self) -> _SyncCompareClient:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def get(self, url: str, timeout: float = 2.0) -> httpx.Response:
            return httpx.Response(200, json={"status": "ok", "adapter": True, "device": "cpu"})

        def post(self, url: str, json: dict[str, Any]) -> httpx.Response:
            self.seen.append((bool(json["use_adapter"]), list(json["messages"])))
            ans = "ft-ok" if json["use_adapter"] else "base-ok"
            return httpx.Response(
                200, json={"choices": [{"message": {"role": "assistant", "content": ans}}]}
            )

    sync_client = _SyncCompareClient()
    monkeypatch.setattr(routes_playground.httpx, "Client", lambda timeout=60.0: sync_client)
    sync_resp = client.post(
        "/api/projects/demo/playground/compare",
        json={"prompt": "", "base_messages": base_msgs, "finetuned_messages": tuned_msgs},
    )
    assert sync_resp.status_code == 200
    assert sync_resp.json()["prompt"] == "第二问"
    assert sync_client.seen == [(False, base_msgs), (True, tuned_msgs)]


def test_playground_status_snippets_and_test_sample_symlink_guard(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """status 在 ready 时提供回环接入片段；test-sample 抽题且拒绝软链逃逸。"""
    proj_dir = new_project(workspace, "demo", "客服", None)
    _make_adapter(proj_dir, "exp-001")
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    client = TestClient(create_app(workspace))

    # 1. 无 test.jsonl -> 404
    assert client.get("/api/projects/demo/playground/test-sample").status_code == 404

    # 2. 启动并就绪 -> 暴露 endpoint_url / curl_snippet / python_snippet
    started = client.post(
        "/api/projects/demo/playground/start",
        json={},
        headers={"Idempotency-Key": "pg-snip"},
    )
    port = started.json()["port"]
    monkeypatch.setattr(
        routes_playground.httpx,
        "get",
        lambda url, timeout=2.0: httpx.Response(
            200,
            json={
                "status": "ok",
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "adapter": True,
                "adapter_path": "artifacts/adapters/exp-001",
                "device": "cpu",
                "idle_timeout_s": 900,
            },
        ),
    )
    status = client.get("/api/projects/demo/playground/status").json()
    expected_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    assert status["endpoint_url"] == expected_url
    assert expected_url in status["curl_snippet"]
    assert shlex.split(status["curl_snippet"])[0] == "curl"
    assert expected_url in status["python_snippet"]
    assert "api_key" not in status["curl_snippet"].lower()
    assert "api_key" not in status["python_snippet"].lower()

    # 3. 合法 test.jsonl（含坏行、多轮与尾部悬空 user）
    test_file = proj_dir / "datasets" / "validated" / "test.jsonl"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    good_row = {
        "messages": [
            {"role": "system", "content": "你是售后客服"},
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "第一答"},
            {"role": "user", "content": "怎么申请退货"},
            {"role": "assistant", "content": "在订单页点退货"},
            {"role": "user", "content": "尾部悬空问题"},
        ]
    }
    test_file.write_text(
        "{bad json\n"
        '{"messages":[{"role":"user","content":"无回答"}]}\n'
        + json.dumps(good_row, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    sample = client.get("/api/projects/demo/playground/test-sample")
    assert sample.status_code == 200
    s_body = sample.json()
    assert s_body["prompt"] == "怎么申请退货"
    assert s_body["gold"] == "在订单页点退货"
    assert s_body["turns"] == 2
    assert len(s_body["messages"]) == 4

    # 4. 符号链接 test.jsonl -> 422
    outside_jsonl = workspace / "secret.jsonl"
    outside_jsonl.write_text(json.dumps(good_row, ensure_ascii=False) + "\n", encoding="utf-8")
    test_file.unlink()
    test_file.symlink_to(outside_jsonl)
    sym_resp = client.get("/api/projects/demo/playground/test-sample")
    assert sym_resp.status_code == 422
