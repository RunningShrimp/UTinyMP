"""精简 Streamable HTTP `/mcp` 控制面契约与安全护栏测试。"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ftflow import __version__
from ftflow.agent import planner
from ftflow.api import routes_mcp
from ftflow.api.app import create_app
from ftflow.core import chat, hardware, importer, jobs, settings
from ftflow.core.errors import EXIT_APPROVAL, EXIT_APPROVAL_DECIDED, EXIT_CONFIG
from ftflow.core.workspace import init_workspace, new_project


def _rpc(
    client: TestClient,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    req_id: str | int | None = 1,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        body["id"] = req_id
    if params is not None:
        body["params"] = params
    return client.post("/mcp", json=body, headers=headers)


def _call_tool(
    client: TestClient,
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[bool, dict[str, Any]]:
    resp = _rpc(
        client,
        "tools/call",
        {"name": name, "arguments": arguments or {}},
        headers=headers,
    )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert isinstance(result["isError"], bool)
    text = result["content"][0]["text"]
    assert len(text.encode("utf-8")) <= routes_mcp.MAX_MCP_RESULT_BYTES
    return bool(result["isError"]), json.loads(text)


def _write_validated_splits(project_dir: Path, *, leak: bool = False) -> None:
    validated = project_dir / "datasets" / "validated"
    validated.mkdir(parents=True, exist_ok=True)
    shared = "订单发货后多久能够送达客户手中？"
    train_rows = [
        {
            "messages": [
                {"role": "user", "content": shared},
                {"role": "assistant", "content": "通常 2-3 天"},
            ]
        }
    ]
    valid_rows = [
        {
            "messages": [
                {"role": "user", "content": "发票需要多久开具？"},
                {"role": "assistant", "content": "1-3 个工作日"},
            ]
        }
    ]
    test_prompt = shared if leak else "七天无理由退换有哪些要求？"
    test_rows = [
        {
            "messages": [
                {"role": "user", "content": test_prompt},
                {"role": "assistant", "content": "保持商品完好"},
            ]
        }
    ]
    for name, rows in (("train", train_rows), ("valid", valid_rows), ("test", test_rows)):
        (validated / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in rows) + "\n",
            encoding="utf-8",
        )


def _make_fake_executors(root: Path, stopped: list[tuple[Path, str]]) -> planner.Executors:
    def _stop(ws_root: Path, job_id: str) -> dict[str, Any]:
        stopped.append((ws_root, job_id))
        return {"job_id": job_id, "status": "cancelled", "fake": True}

    return planner.Executors(root=root, stop_job=_stop)


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # 隔离 HOME，防止读写宿主机 ~/.ftflow/hardware 缓存。
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FTFLOW_MCP_ENABLED", raising=False)
    monkeypatch.delenv("FTFLOW_MCP_READ_ONLY", raising=False)
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服", None)
    return tmp_path


def test_mcp_lifecycle_and_tool_inventory(workspace: Path) -> None:
    client = TestClient(create_app(workspace))

    get_resp = client.get("/mcp")
    assert get_resp.status_code == 405
    assert get_resp.headers["allow"] == "POST"

    init_resp = _rpc(client, "initialize", {"protocolVersion": "2025-03-26"})
    assert init_resp.status_code == 200
    init_result = init_resp.json()["result"]
    assert init_result["protocolVersion"] == "2025-03-26"
    assert init_result["capabilities"] == {"tools": {"listChanged": False}}
    assert init_result["serverInfo"] == {"name": "ftflow-mcp", "version": __version__}

    notif_resp = _rpc(client, "notifications/initialized", req_id=None)
    assert notif_resp.status_code == 202
    assert notif_resp.content == b""

    anon_notif = _rpc(client, "unknown/notification", req_id=None)
    assert anon_notif.status_code == 202
    assert anon_notif.content == b""

    ping_resp = _rpc(client, "ping")
    assert ping_resp.status_code == 200
    assert ping_resp.json()["result"] == {}

    list_resp = _rpc(client, "tools/list")
    assert list_resp.status_code == 200
    tools = list_resp.json()["result"]["tools"]
    assert len(tools) == 9
    assert len(tools) <= 10
    names = {item["name"] for item in tools}
    assert names == {
        "ftflow_project_overview",
        "ftflow_data_audit",
        "ftflow_hardware_recommend",
        "ftflow_job_inspect",
        "ftflow_eval_report",
        "ftflow_target_status",
        "ftflow_plan_action",
        "ftflow_request_approval",
        "ftflow_job_stop",
    }


def test_mcp_jsonrpc_error_codes(workspace: Path) -> None:
    client = TestClient(create_app(workspace))

    bad_json = client.post(
        "/mcp",
        content=b"{not-json",
        headers={"content-type": "application/json"},
    )
    assert bad_json.status_code == 200
    assert bad_json.json()["error"]["code"] == -32700

    nan_json = client.post(
        "/mcp",
        content=b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":NaN}}',
        headers={"content-type": "application/json"},
    )
    assert nan_json.status_code == 200
    assert nan_json.json()["error"]["code"] == -32700

    bad_req = client.post("/mcp", json={"jsonrpc": "1.0", "id": 1, "method": "ping"})
    assert bad_req.json()["error"]["code"] == -32600

    bad_id = client.post("/mcp", json={"jsonrpc": "2.0", "id": True, "method": "ping"})
    assert bad_id.json()["error"]["code"] == -32600

    unknown_method = _rpc(client, "resources/list")
    assert unknown_method.json()["error"]["code"] == -32601

    bad_params = _rpc(client, "tools/call", {"name": "ftflow_project_overview", "arguments": []})
    assert bad_params.json()["error"]["code"] == -32602

    unknown_tool = _rpc(client, "tools/call", {"name": "bash.exec", "arguments": {}})
    assert unknown_tool.json()["error"]["code"] == -32602


def test_mcp_guards_enabled_token_and_body_size(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FTFLOW_MCP_ENABLED", "0")
    disabled_client = TestClient(create_app(workspace))
    disabled = _rpc(disabled_client, "ping")
    assert disabled.status_code == 404
    assert disabled.headers["content-type"].startswith("application/problem+json")

    monkeypatch.setenv("FTFLOW_MCP_ENABLED", "1")
    guarded_client = TestClient(create_app(workspace, token="s3cret"))
    unauth = _rpc(guarded_client, "ping")
    assert unauth.status_code == 401
    assert unauth.headers["content-type"].startswith("application/problem+json")

    sub_unauth = guarded_client.post("/mcp/extra", json={})
    assert sub_unauth.status_code == 401

    authed = _rpc(guarded_client, "ping", headers={"Authorization": "Bearer s3cret"})
    assert authed.status_code == 200
    assert authed.json()["result"] == {}

    oversized = b"x" * (routes_mcp.MAX_MCP_BODY_BYTES + 1)
    too_large = guarded_client.post(
        "/mcp",
        content=oversized,
        headers={
            "Authorization": "Bearer s3cret",
            "content-type": "application/json",
        },
    )
    assert too_large.status_code == 413
    assert too_large.headers["content-type"].startswith("application/problem+json")


def test_mcp_loopback_guards_host_origin_and_client(workspace: Path) -> None:
    app = create_app(workspace)
    client = TestClient(app)

    bad_host = _rpc(client, "ping", headers={"Host": "evil.com:8000"})
    assert bad_host.status_code == 403

    bad_host_userinfo = _rpc(client, "ping", headers={"Host": "127.0.0.1@evil.com"})
    assert bad_host_userinfo.status_code == 403

    ok_ipv6_host = _rpc(client, "ping", headers={"Host": "[::1]:8000"})
    assert ok_ipv6_host.status_code == 200

    bad_origin = _rpc(client, "ping", headers={"Origin": "https://evil.com"})
    assert bad_origin.status_code == 403

    null_origin = _rpc(client, "ping", headers={"Origin": "null"})
    assert null_origin.status_code == 403

    ftp_origin = _rpc(client, "ping", headers={"Origin": "ftp://localhost:8000"})
    assert ftp_origin.status_code == 403

    ok_origin = _rpc(client, "ping", headers={"Origin": "http://localhost:5173"})
    assert ok_origin.status_code == 200

    async def _send_with_client(client_tuple: tuple[str, int] | None) -> int:
        async def _wrap_app(scope: Any, receive: Any, send: Any) -> None:
            patched = dict(scope)
            patched["client"] = client_tuple
            await app(patched, receive, send)

        transport = httpx.ASGITransport(app=_wrap_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
            resp = await ac.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
            return resp.status_code

    assert asyncio.run(_send_with_client(("203.0.113.10", 54321))) == 403
    assert asyncio.run(_send_with_client(None)) == 403
    assert asyncio.run(_send_with_client(("127.0.0.1", 54321))) == 200


def test_mcp_l1_overview_audit_recommend_inspect_eval_target(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = workspace / "projects" / "demo"
    _write_validated_splits(proj_dir, leak=False)
    (proj_dir / "reports" / "evaluation.json").write_text(
        json.dumps(
            {
                "rows": 2,
                "base": {"loss": 2.0, "ppl": 7.39, "char_f1": 0.4, "samples": []},
                "finetuned": {"loss": 1.2, "ppl": 3.32, "char_f1": 0.8, "samples": []},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    jobs.create_job(
        workspace, "job-demo-1", "demo", "data.build", "python build_data.py", "state/logs/j1.log"
    )
    log_file = workspace / "state" / "logs" / "j1.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("line-1\nline-2\nline-3\n", encoding="utf-8")

    hardware.save_cache(
        hardware.HardwareProfile(
            target="local",
            accelerator="cuda",
            gpu_name="RTX-4090",
            gpu_count=1,
            vram_total_mib=24576,
            compute_capability=8.9,
            bf16_supported=True,
            memory_gb=64,
            collected_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
    )
    monkeypatch.setattr(
        "ftflow.deploy.remote.list_remotes",
        lambda _root: {
            "gpu1": {
                "host": "10.0.0.2",
                "user": "ubuntu",
                "port": 22,
                "key": "/secret/path/id_rsa",
            }
        },
    )

    client = TestClient(create_app(workspace))

    err, listing = _call_tool(client, "ftflow_project_overview", {})
    assert not err
    assert listing["count"] == 1
    assert listing["projects"][0]["name"] == "demo"

    err, detail = _call_tool(client, "ftflow_project_overview", {"project": "demo"})
    assert not err
    assert detail["name"] == "demo"
    assert "readiness" in detail["data"]
    assert "drift" in detail["lock"]

    err, bad_proj = _call_tool(client, "ftflow_project_overview", {"project": "../etc"})
    assert err and bad_proj["code"] == EXIT_CONFIG

    err, audit_res = _call_tool(
        client,
        "ftflow_data_audit",
        {"project": "demo", "require_splits": True, "include_template": True},
    )
    assert not err and audit_res["ok"] is True
    assert audit_res["template_audit"] is not None

    spec_before = (proj_dir / "project.yaml").read_text(encoding="utf-8")
    err, rec_res = _call_tool(client, "ftflow_hardware_recommend", {"project": "demo"})
    assert not err and rec_res["mutated"] is False
    assert rec_res["recommendation"]["choices"]
    assert (proj_dir / "project.yaml").read_text(encoding="utf-8") == spec_before

    err, job_list = _call_tool(client, "ftflow_job_inspect", {"project": "demo", "limit": 5})
    assert not err and job_list["count"] == 1

    err, job_detail = _call_tool(
        client, "ftflow_job_inspect", {"project": "demo", "job_id": "job-demo-1", "tail_lines": 2}
    )
    assert not err
    assert job_detail["log_tail"] == ["line-2", "line-3"]

    err, bad_limit = _call_tool(client, "ftflow_job_inspect", {"limit": 25})
    assert err and bad_limit["code"] == EXIT_CONFIG

    err, eval_res = _call_tool(
        client,
        "ftflow_eval_report",
        {"project": "demo", "include_verify": True, "standalone": False},
    )
    assert not err
    assert eval_res["evaluation_present"] is True
    assert eval_res["evaluation_summary"]["metrics"]["char_f1"]["improved"] is True
    assert eval_res["verify"]["standalone"] is False

    err, targets_res = _call_tool(client, "ftflow_target_status", {})
    assert not err
    remote_item = next(item for item in targets_res["targets"] if item["alias"] == "gpu1")
    assert "key" not in remote_item
    assert "/secret/path/id_rsa" not in json.dumps(targets_res)


def test_mcp_plan_action_all_branches_and_sandbox_block(workspace: Path) -> None:
    proj_dir = workspace / "projects" / "demo"
    adapter_dir = proj_dir / "artifacts" / "adapters" / "exp-001"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    client = TestClient(create_app(workspace))

    err, preflight = _call_tool(
        client,
        "ftflow_plan_action",
        {"action": "train_preflight", "project": "demo", "allow_cpu": True},
    )
    assert not err
    assert preflight["action"] == "train_preflight"
    assert isinstance(preflight["checks"], list)

    err, export_plan = _call_tool(
        client,
        "ftflow_plan_action",
        {"action": "export_dry_run", "project": "demo", "fmt": "merged"},
    )
    assert not err
    assert export_plan["preview"]["dry_run"] is True
    assert str(workspace) not in json.dumps(export_plan)

    err, roi_res = _call_tool(
        client,
        "ftflow_plan_action",
        {
            "action": "roi_estimate",
            "input": {
                "monthly_requests": 100000,
                "avg_input_tokens": 500,
                "avg_output_tokens": 200,
            },
        },
    )
    assert not err
    assert roi_res["report"]["currency"] == "CNY"

    err, grader_ok = _call_tool(
        client,
        "ftflow_plan_action",
        {
            "action": "rft_grader_test",
            "preset": "strict_classification",
            "samples": [{"response": "billing", "expected": "billing"}],
        },
    )
    assert not err
    assert grader_ok["report"]["pass_rate"] == 1.0

    err, sandbox_flag = _call_tool(
        client,
        "ftflow_plan_action",
        {
            "action": "rft_grader_test",
            "preset": "strict_classification",
            "samples": [{"response": "ok", "expected": "ok"}],
            "allow_python_sandbox": True,
        },
    )
    assert err and sandbox_flag["code"] == EXIT_CONFIG

    err, sandbox_rule = _call_tool(
        client,
        "ftflow_plan_action",
        {
            "action": "rft_grader_test",
            "grader": {
                "name": "bad_sandbox",
                "rules": [
                    {
                        "id": "py",
                        "kind": "python_sandbox",
                        "params": {"code": "print(1)"},
                    }
                ],
            },
            "samples": [{"response": "1"}],
        },
    )
    assert err and sandbox_rule["code"] == EXIT_CONFIG


def test_mcp_request_approval_creates_real_chat_approval(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    err, res = _call_tool(
        client,
        "ftflow_request_approval",
        {"action": "train", "project": "demo", "target": "local", "summary": "申请起训"},
    )
    assert not err
    assert res["status"] == "approval_required"
    assert res["project"] == "demo"
    assert res["action"] == "train"
    assert "web_url" in res and res["conversation_id"] in res["web_url"]
    assert "cli_hint" in res and res["approval_id"] in res["cli_hint"]

    record = chat.get_approval(workspace, res["conversation_id"], res["approval_id"])
    assert record is not None
    assert record.status == "pending"
    assert record.payload["project"] == "demo"
    assert record.payload["action"] == "train"
    assert not jobs.store_path(workspace).is_file()


def test_mcp_job_stop_approval_flow_and_fail_closed(workspace: Path) -> None:
    jobs.create_job(
        workspace, "job-stop-1", "demo", "train.host", "python train.py", "state/logs/s1.log"
    )
    jobs.create_job(
        workspace, "job-stop-2", "demo", "train.host", "python train.py", "state/logs/s2.log"
    )
    stopped: list[tuple[Path, str]] = []
    client = TestClient(create_app(workspace, executors=_make_fake_executors(workspace, stopped)))

    err, req = _call_tool(client, "ftflow_job_stop", {"job_id": "job-stop-1"})
    assert not err
    assert req["status"] == "approval_required"
    cid = req["conversation_id"]
    aid = req["approval_id"]
    assert stopped == []

    # pending 状态必须拒绝执行。
    err, pending_try = _call_tool(
        client, "ftflow_job_stop", {"job_id": "job-stop-1", "approval_id": aid}
    )
    assert err and pending_try["code"] == EXIT_APPROVAL
    assert stopped == []

    # 人工批准后：对错误 job_id 必须拒绝；对精确绑定的 job_id 放行。
    chat.decide_approval(workspace, cid, aid, "approve", decided_by="human")

    err, wrong_job = _call_tool(
        client, "ftflow_job_stop", {"job_id": "job-stop-2", "approval_id": aid}
    )
    assert err and wrong_job["code"] == EXIT_CONFIG
    assert stopped == []

    err, ok_stop = _call_tool(
        client, "ftflow_job_stop", {"job_id": "job-stop-1", "approval_id": aid}
    )
    assert not err
    assert ok_stop["status"] == "stopped"
    assert stopped == [(workspace, "job-stop-1")]

    # rejected 与 expired 审批必须 fail-closed（EXIT_APPROVAL_DECIDED）。
    err, req_rej = _call_tool(client, "ftflow_job_stop", {"job_id": "job-stop-2"})
    assert not err
    chat.decide_approval(
        workspace, req_rej["conversation_id"], req_rej["approval_id"], "reject", decided_by="human"
    )
    err, rej_try = _call_tool(
        client,
        "ftflow_job_stop",
        {"job_id": "job-stop-2", "approval_id": req_rej["approval_id"]},
    )
    assert err and rej_try["code"] == EXIT_APPROVAL_DECIDED

    past = (datetime.now(UTC) - timedelta(minutes=5)).isoformat(timespec="seconds")
    conv, _ = chat.create(workspace, "expired", "stop job-stop-2", actor="planner")
    exp_apr = chat.create_approval(
        workspace,
        conv.id,
        chat.ApprovalKind.DEPLOY.value,
        {"action": "job_stop", "job_id": "job-stop-2", "project": "demo"},
        summary="expired stop",
        expires_at=past,
    )
    conn = chat.connect(workspace)
    try:
        conn.execute(
            "UPDATE approvals SET status = 'approved' WHERE id = ?", (exp_apr.approval_id,)
        )
    finally:
        conn.close()
    err, exp_try = _call_tool(
        client,
        "ftflow_job_stop",
        {"job_id": "job-stop-2", "approval_id": exp_apr.approval_id, "conversation_id": conv.id},
    )
    assert err and exp_try["code"] == EXIT_APPROVAL_DECIDED


def test_mcp_read_only_blocks_l3_tools(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs.create_job(
        workspace, "job-ro-1", "demo", "train.host", "python train.py", "state/logs/ro.log"
    )
    monkeypatch.setenv("FTFLOW_MCP_READ_ONLY", "1")
    client = TestClient(create_app(workspace))

    tools = _rpc(client, "tools/list").json()["result"]["tools"]
    by_name = {item["name"]: item for item in tools}
    for l3_name in ("ftflow_request_approval", "ftflow_job_stop"):
        assert by_name[l3_name]["annotations"]["readOnlyBlocked"] is True
        assert "FTFLOW_MCP_READ_ONLY=1" in by_name[l3_name]["description"]

    err, req_res = _call_tool(
        client, "ftflow_request_approval", {"action": "train", "project": "demo"}
    )
    assert err and req_res["code"] == EXIT_APPROVAL

    err, stop_res = _call_tool(client, "ftflow_job_stop", {"job_id": "job-ro-1"})
    assert err and stop_res["code"] == EXIT_APPROVAL
    # init_workspace 会初始化空 chat.db，此处核验只读拦截未产生任何会话或审批记录。
    assert chat.count_conversations(workspace) == 0
    conn = chat.connect(workspace)
    try:
        approval_count = int(conn.execute("SELECT COUNT(*) FROM approvals").fetchone()[0])
    finally:
        conn.close()
    assert approval_count == 0


def test_mcp_compaction_and_secret_scrubbing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_val = "sk-super-secret-value-987654321"
    monkeypatch.setattr(settings, "secret_values_for_scrub", lambda _root: (secret_val,))

    jobs.create_job(
        workspace, "job-big", "demo", "train.host", f"echo {secret_val}", "state/logs/big.log"
    )
    big_log = workspace / "state" / "logs" / "big.log"
    big_log.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"row-{idx} path={workspace}/projects/demo secret={secret_val}" for idx in range(100)]
    big_log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    client = TestClient(create_app(workspace))
    err, res = _call_tool(
        client, "ftflow_job_inspect", {"project": "demo", "job_id": "job-big", "tail_lines": 100}
    )
    assert not err
    raw = json.dumps(res, ensure_ascii=False)
    assert secret_val not in raw
    assert str(workspace) not in raw
    assert res["truncated"] is True
    assert res["original_bytes"] > routes_mcp.MAX_MCP_RESULT_BYTES


async def _send_raw_asgi_post(
    app: Any,
    headers: list[tuple[bytes, bytes]],
    chunks: list[bytes],
) -> tuple[int, dict[bytes, bytes], bytes]:
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 54321),
        "server": ("127.0.0.1", 8000),
    }
    queue = list(chunks)
    status = 0
    resp_headers: dict[bytes, bytes] = {}
    body = bytearray()

    async def _receive() -> dict[str, Any]:
        chunk = queue.pop(0) if queue else b""
        return {"type": "http.request", "body": chunk, "more_body": bool(queue)}

    async def _send(message: dict[str, Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])
            resp_headers.update(message.get("headers", []))
        elif message["type"] == "http.response.body":
            body.extend(message.get("body", b""))

    await app(scope, _receive, _send)
    return status, resp_headers, bytes(body)


def _insert_approved_card(
    workspace: Path,
    kind: str,
    payload: dict[str, Any],
    *,
    decided_at: str | None = None,
) -> tuple[str, str]:
    future = (datetime.now(UTC) + timedelta(minutes=15)).isoformat(timespec="seconds")
    conv, _ = chat.create(workspace, "stop-card", "stop test", actor="planner")
    created = chat.create_approval(
        workspace, conv.id, kind, payload, summary="stop test", expires_at=future
    )
    conn = chat.connect(workspace)
    try:
        conn.execute(
            "UPDATE approvals SET status = 'approved', decided_at = ? WHERE id = ?",
            (decided_at, created.approval_id),
        )
    finally:
        conn.close()
    return conv.id, created.approval_id


def test_mcp_content_length_non_ascii_and_spoofed_streaming_413(workspace: Path) -> None:
    app = create_app(workspace)
    ping_bytes = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8")
    base = [(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")]

    # "²"（latin-1 0xb2）满足 str.isdigit() 但 int("²") 会抛 ValueError；绝不能触发 500。
    status, _headers, body = asyncio.run(
        _send_raw_asgi_post(
            app, headers=[*base, (b"content-length", "²".encode("latin-1"))], chunks=[ping_bytes]
        )
    )
    assert status == 200 and json.loads(body)["result"] == {}

    # >4300 位 ASCII 数字不得触发 Python int_max_str_digits ValueError/500，须直接返回 413。
    status_huge, headers_huge, _ = asyncio.run(
        _send_raw_asgi_post(
            app, headers=[*base, (b"content-length", b"9" * 5000)], chunks=[ping_bytes]
        )
    )
    assert status_huge == 413
    assert headers_huge[b"content-type"].startswith(b"application/problem+json")

    # 伪造小 Content-Length=10，实际分块流式超过 256 KiB 时必须由流式读取拦截为 413。
    half = routes_mcp.MAX_MCP_BODY_BYTES // 2
    status_413, headers_413, _ = asyncio.run(
        _send_raw_asgi_post(
            app,
            headers=[*base, (b"content-length", b"10")],
            chunks=[b"x" * half, b"x" * (half + 1)],
        )
    )
    assert status_413 == 413
    assert headers_413[b"content-type"].startswith(b"application/problem+json")


def test_mcp_blank_origin_rejected(workspace: Path) -> None:
    app = create_app(workspace)
    ping_bytes = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8")
    base_headers = [
        (b"host", b"127.0.0.1:8000"),
        (b"content-type", b"application/json"),
    ]

    for origin_val in (b"   ", b"", b"http://@127.0.0.1", b"http://localhost:5173/path"):
        status, resp_headers, _ = asyncio.run(
            _send_raw_asgi_post(
                app,
                headers=[*base_headers, (b"origin", origin_val)],
                chunks=[ping_bytes],
            )
        )
        assert status == 403
        assert resp_headers[b"content-type"].startswith(b"application/problem+json")

    absent_status, _, _ = asyncio.run(
        _send_raw_asgi_post(app, headers=base_headers, chunks=[ping_bytes])
    )
    assert absent_status == 200


def test_mcp_project_overview_rejects_symlink_raw_jsonl(workspace: Path) -> None:
    outside = workspace / "outside.jsonl"
    outside.write_text('{"messages": []}\n', encoding="utf-8")
    raw_path = workspace / "projects" / "demo" / importer.SOURCE_DIR / importer.TARGET
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists() or raw_path.is_symlink():
        raw_path.unlink()
    raw_path.symlink_to(outside)

    client = TestClient(create_app(workspace))
    err, res = _call_tool(client, "ftflow_project_overview", {"project": "demo"})
    assert err is True
    assert res["code"] == EXIT_CONFIG
    assert "符号链接" in res["message"]


def test_mcp_job_stop_rejects_mismatched_binding(workspace: Path) -> None:
    jobs.create_job(
        workspace, "job-bind-1", "demo", "train.host", "python train.py", "state/logs/b1.log"
    )
    stopped: list[tuple[Path, str]] = []
    client = TestClient(create_app(workspace, executors=_make_fake_executors(workspace, stopped)))
    deploy_kind = chat.ApprovalKind.DEPLOY.value
    cases = [
        (
            deploy_kind,
            {"action": "deploy", "job_id": "job-bind-1", "project": "demo", "attempts": 0},
            EXIT_CONFIG,
        ),
        (
            deploy_kind,
            {"action": "job_stop", "job_id": "job-bind-1", "project": "other", "attempts": 0},
            EXIT_CONFIG,
        ),
        (
            chat.ApprovalKind.BRIEF.value,
            {"action": "job_stop", "job_id": "job-bind-1", "project": "demo", "attempts": 0},
            EXIT_APPROVAL,
        ),
    ]
    for kind, payload, expected_code in cases:
        cid, aid = _insert_approved_card(
            workspace, kind, payload, decided_at="2026-12-29T12:05:00Z"
        )
        err, res = _call_tool(
            client,
            "ftflow_job_stop",
            {"job_id": "job-bind-1", "approval_id": aid, "conversation_id": cid},
        )
        assert err and res["code"] == expected_code
    assert stopped == []


def test_mcp_job_stop_rejects_stale_approval_after_retry(workspace: Path) -> None:
    jobs.create_job(
        workspace, "job-retry-1", "demo", "train.host", "python train.py", "state/logs/r1.log"
    )
    conn = jobs.connect(workspace)
    try:
        conn.execute(
            "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?",
            ("2026-12-29T20:00:01+08:00", "job-retry-1"),
        )
    finally:
        conn.close()
    stopped: list[tuple[Path, str]] = []
    client = TestClient(create_app(workspace, executors=_make_fake_executors(workspace, stopped)))
    deploy_kind = chat.ApprovalKind.DEPLOY.value
    payload = {"action": "job_stop", "job_id": "job-retry-1", "project": "demo", "attempts": 0}

    # +08:00 20:00:01 等价于 12:00:01Z，晚于审批时间 12:00:00Z，须拒绝。
    stale_cid, stale_aid = _insert_approved_card(
        workspace, deploy_kind, payload, decided_at="2026-12-29T12:00:00Z"
    )
    err, stale_res = _call_tool(
        client,
        "ftflow_job_stop",
        {"job_id": "job-retry-1", "approval_id": stale_aid, "conversation_id": stale_cid},
    )
    assert err and stale_res["code"] == EXIT_APPROVAL_DECIDED
    assert "早于当前任务重试启动时间" in stale_res["message"]
    assert stopped == []

    # +08:00 20:00:01 等价于 12:00:01Z，与审批时间相等时放行。
    fresh_cid, fresh_aid = _insert_approved_card(
        workspace, deploy_kind, payload, decided_at="2026-12-29T12:00:01Z"
    )
    err, ok_res = _call_tool(
        client,
        "ftflow_job_stop",
        {"job_id": "job-retry-1", "approval_id": fresh_aid, "conversation_id": fresh_cid},
    )
    assert not err and ok_res["status"] == "stopped"
    assert stopped == [(workspace, "job-retry-1")]


def test_mcp_job_stop_fails_closed_on_timestamps_and_attempts_retry(workspace: Path) -> None:
    jobs.create_job(
        workspace, "job-fc-1", "demo", "train.host", "python train.py", "state/logs/fc1.log"
    )
    stopped: list[tuple[Path, str]] = []
    client = TestClient(create_app(workspace, executors=_make_fake_executors(workspace, stopped)))
    deploy_kind = chat.ApprovalKind.DEPLOY.value
    base_payload = {"action": "job_stop", "job_id": "job-fc-1", "project": "demo", "attempts": 0}

    for payload, decided_at in (
        (base_payload, None),
        (base_payload, "not-a-date"),
        ({**base_payload, "attempts": False}, "2026-12-29T12:05:00Z"),
    ):
        cid, aid = _insert_approved_card(workspace, deploy_kind, payload, decided_at=decided_at)
        err, res = _call_tool(
            client,
            "ftflow_job_stop",
            {"job_id": "job-fc-1", "approval_id": aid, "conversation_id": cid},
        )
        assert err and res["code"] == EXIT_APPROVAL_DECIDED

    conn = jobs.connect(workspace)
    try:
        conn.execute(
            "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?",
            ("not-a-date", "job-fc-1"),
        )
    finally:
        conn.close()
    bad_cid, bad_aid = _insert_approved_card(
        workspace, deploy_kind, base_payload, decided_at="2026-12-29T12:05:00Z"
    )
    err, bad_res = _call_tool(
        client,
        "ftflow_job_stop",
        {"job_id": "job-fc-1", "approval_id": bad_aid, "conversation_id": bad_cid},
    )
    assert err and bad_res["code"] == EXIT_APPROVAL_DECIDED
    assert stopped == []


def test_mcp_job_stop_rejects_pre_retry_approval_while_queued(workspace: Path) -> None:
    jobs.create_job(
        workspace, "job-qretry-1", "demo", "train.host", "python train.py", "state/logs/qr1.log"
    )
    stopped: list[tuple[Path, str]] = []
    client = TestClient(create_app(workspace, executors=_make_fake_executors(workspace, stopped)))

    err, req = _call_tool(client, "ftflow_job_stop", {"job_id": "job-qretry-1"})
    assert not err
    cid, aid = req["conversation_id"], req["approval_id"]
    chat.decide_approval(workspace, cid, aid, "approve", decided_by="human")
    saved = chat.get_approval(workspace, cid, aid)
    assert saved is not None and saved.payload["attempts"] == 0

    jobs.mark_running(workspace, "job-qretry-1")
    jobs.mark_finished(workspace, "job-qretry-1", exit_code=1)
    retried = jobs.retry(workspace, "job-qretry-1")
    assert retried.status == "queued" and retried.attempts == 1

    err, replay_res = _call_tool(
        client,
        "ftflow_job_stop",
        {"job_id": "job-qretry-1", "approval_id": aid, "conversation_id": cid},
    )
    assert err and replay_res["code"] == EXIT_APPROVAL_DECIDED
    assert stopped == []
