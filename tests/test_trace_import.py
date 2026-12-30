"""外部生产 Trace 导入器与 API 端点单测（Track W5-3）。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import data_workbench, jobs, locks, runner, trace_import
from ftflow.core.errors import EXIT_CONCURRENT, EXIT_CONFIG, EXIT_PARSE, EXIT_QUALITY_GATE, FtwError
from ftflow.core.workspace import init_workspace, new_project


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    proj_dir = new_project(tmp_path, "demo", "Trace测试", None)
    return tmp_path, proj_dir


def _jsonl_bytes(rows: list[Any]) -> bytes:
    lines = [row if isinstance(row, str) else json.dumps(row, ensure_ascii=False) for row in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_parse_all_four_formats_and_auto_detect() -> None:
    """支持 Langfuse / Phoenix（扁平+嵌套）/ OpenAI-JSONL / LiteLLM 与 auto 自动识别。"""
    langfuse_payload = json.dumps(
        {
            "data": [
                {
                    "id": "tr-1",
                    "observations": [
                        {"type": "SPAN", "input": "ignored", "output": "ignored"},
                        {
                            "type": "GENERATION",
                            "input": [{"role": "user", "content": "退款多久到账？"}],
                            "output": {"role": "assistant", "content": "通常 1-3 个工作日。"},
                        },
                    ],
                },
                {
                    "id": "tr-2",
                    "input": {"prompt": "支持发票吗？"},
                    "output": {"text": "支持电子发票。"},
                },
            ]
        },
        ensure_ascii=False,
    ).encode("utf-8")
    lf_res = trace_import.parse_traces(langfuse_payload)
    assert lf_res["format_detected"] == "langfuse"
    assert lf_res["parsed_count"] == 2
    assert lf_res["preview_rows"][0]["messages"][0]["content"] == "退款多久到账？"
    assert lf_res["preview_rows"][1]["messages"][1]["content"] == "支持电子发票。"

    phoenix_flat_attrs: dict[str, Any] = {
        "llm.input_messages.0.message.role": "system",
        "llm.input_messages.0.message.content": "你是客服",
    }
    for idx in range(1, 11):
        phoenix_flat_attrs[f"llm.input_messages.{idx}.message.role"] = "user"
        phoenix_flat_attrs[f"llm.input_messages.{idx}.message.content"] = f"问题{idx}"
    phoenix_flat_attrs["llm.output_messages.0.message.role"] = "assistant"
    phoenix_flat_attrs["llm.output_messages.0.message.content"] = "回答完成"
    phoenix_payload = _jsonl_bytes(
        [
            {"name": "span-flat", "attributes": phoenix_flat_attrs},
            {
                "name": "span-nested",
                "attributes": {
                    "llm": {
                        "input_messages": [{"message": {"role": "user", "content": "嵌套提问"}}],
                        "output_messages": [{"role": "assistant", "content": "嵌套回答"}],
                    }
                },
            },
        ]
    )
    ph_res = trace_import.parse_traces(phoenix_payload)
    assert ph_res["format_detected"] == "phoenix"
    assert ph_res["parsed_count"] == 2
    flat_users = [
        m["content"] for m in ph_res["preview_rows"][0]["messages"] if m["role"] == "user"
    ]
    # 确认索引按数值排序（10 排在 9 之后，而非 1 之后）。
    assert flat_users == [f"问题{idx}" for idx in range(1, 11)]
    assert ph_res["preview_rows"][1]["messages"] == [
        {"role": "user", "content": "嵌套提问"},
        {"role": "assistant", "content": "嵌套回答"},
    ]

    openai_payload = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "human", "content": [{"type": "text", "text": "分段提问"}]},
                    {"role": "tool", "content": "drop-tool"},
                    {"role": "user", "content": "   "},
                    {"role": "gpt", "content": "收到回复"},
                ]
            },
            {
                "request": {"messages": [{"role": "user", "content": "请求消息"}]},
                "response": {
                    "choices": [{"message": {"role": "assistant", "content": "响应消息"}}]
                },
            },
            {
                "messages": [
                    {"role": "user", "content": "bad\x00byte"},
                    {"role": "assistant", "content": "ok"},
                ]
            },
        ]
    )
    oa_res = trace_import.parse_traces(openai_payload)
    assert oa_res["format_detected"] == "openai_jsonl"
    assert oa_res["parsed_count"] == 2
    assert oa_res["skipped_count"] == 1
    assert oa_res["preview_rows"][0]["messages"] == [
        {"role": "user", "content": "分段提问"},
        {"role": "assistant", "content": "收到回复"},
    ]
    assert oa_res["preview_rows"][1]["messages"][1]["content"] == "响应消息"

    litellm_payload = _jsonl_bytes(
        [
            {
                "call_type": "completion",
                "messages": [{"role": "user", "content": "LiteLLM 提问"}],
                "response": {"choices": [{"message": {"role": "assistant", "content": "答1"}}]},
            },
            {
                "request_kwargs": {"messages": [{"role": "user", "content": "LiteLLM kwargs"}]},
                "completion_response": {
                    "choices": [{"message": {"role": "assistant", "content": "答2"}}]
                },
            },
        ]
    )
    ll_res = trace_import.parse_traces(litellm_payload)
    assert ll_res["format_detected"] == "litellm"
    assert ll_res["parsed_count"] == 2
    assert ll_res["preview_rows"][1]["messages"] == [
        {"role": "user", "content": "LiteLLM kwargs"},
        {"role": "assistant", "content": "答2"},
    ]


def test_strip_system_prompt_modes() -> None:
    """system 剥离：none 全保留，all 全删，repeated 单条不删、<50% 保留、>=50% 剥离。"""
    single = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "system", "content": "唯一系统提示"},
                    {"role": "user", "content": "问"},
                    {"role": "assistant", "content": "答"},
                ]
            }
        ]
    )
    res_single = trace_import.parse_traces(
        single, options=trace_import.TraceImportOptions(strip_system_prompt="repeated")
    )
    assert res_single["stripped_system_count"] == 0
    assert res_single["preview_rows"][0]["messages"][0]["role"] == "system"

    batch = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "system", "content": "你是企业客服助手"},
                    {"role": "user", "content": "问题1"},
                    {"role": "assistant", "content": "回答1"},
                ]
            },
            {
                "messages": [
                    {"role": "system", "content": "你是企业客服助手"},
                    {"role": "user", "content": "问题2"},
                    {"role": "assistant", "content": "回答2"},
                ]
            },
            {
                "messages": [
                    {"role": "system", "content": "专属财务提示"},
                    {"role": "system", "content": "专属财务提示"},
                    {"role": "user", "content": "问题3"},
                    {"role": "assistant", "content": "回答3"},
                ]
            },
        ]
    )
    res_none = trace_import.parse_traces(
        batch, options=trace_import.TraceImportOptions(strip_system_prompt="none")
    )
    assert res_none["stripped_system_count"] == 0

    res_rep = trace_import.parse_traces(
        batch, options=trace_import.TraceImportOptions(strip_system_prompt="repeated")
    )
    # 2/3 >= 0.5 剥离通用提示；第 3 条重复两次仅按 1/3 文档频率计算，应保留。
    assert res_rep["stripped_system_count"] == 2
    assert all(m["role"] != "system" for m in res_rep["preview_rows"][0]["messages"])
    assert any(
        m["role"] == "system" and m["content"] == "专属财务提示"
        for m in res_rep["preview_rows"][2]["messages"]
    )

    res_all = trace_import.parse_traces(
        batch, options=trace_import.TraceImportOptions(strip_system_prompt="all")
    )
    assert res_all["stripped_system_count"] == 4
    for row in res_all["preview_rows"]:
        assert all(m["role"] != "system" for m in row["messages"])


def test_pii_detectors_luhn_and_linear_safety() -> None:
    """五类 PII 检测（含 Luhn 正反例、优先级、非数字边界）与对抗输入线性耗时。"""
    raw_text = (
        "邮箱 alice@example.com，手机 13800138000，非手机 913800138000，"
        "身份证 11010119900307777X，有效卡 4111111111111111，无效卡 4111111111111112，"
        "密钥 sk-1234567890abcdef13800138000，GH ghp_1234567890abcdefghij，"
        "HF hf_1234567890abcdef，AWS AKIA1234567890ABCDEF，"
        "头部 Bearer abcdefghijklmnop1234，邮件数字 13800138000@qq.com。"
    )
    payload = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "user", "content": raw_text},
                    {"role": "assistant", "content": "已收到"},
                ]
            }
        ]
    )
    res = trace_import.parse_traces(
        payload, options=trace_import.TraceImportOptions(pii_mode="redact")
    )
    out = res["preview_rows"][0]["messages"][0]["content"]
    assert "[EMAIL]" in out
    assert "alice@example.com" not in out
    assert "13800138000@qq.com" not in out
    assert "[CN_PHONE]" in out
    assert "913800138000" in out
    assert "[CN_ID]" in out
    assert "11010119900307777X" not in out
    assert "[CARD]" in out
    assert "4111111111111111" not in out
    assert "4111111111111112" in out
    assert "sk-1234567890abcdef13800138000" not in out
    assert "ghp_1234567890abcdefghij" not in out
    assert "hf_1234567890abcdef" not in out
    assert "AKIA1234567890ABCDEF" not in out
    assert "Bearer abcdefghijklmnop1234" not in out
    assert res["pii_counts"] == {
        "SECRET": 5,
        "EMAIL": 2,
        "CN_ID": 1,
        "CARD": 1,
        "CN_PHONE": 1,
    }
    assert res["redacted_pii_count"] == 10
    assert res["secret_detected"] is True
    assert res["blocked_by_secret"] is False

    # 对抗输入：超长无匹配邮箱字符应在极短时间内完成（无 ReDoS）。
    adversarial = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "user", "content": "a" * 50_000 + "@" + "b." * 5_000},
                    {"role": "assistant", "content": "ok"},
                ]
            }
        ]
    )
    started = time.monotonic()
    trace_import.parse_traces(adversarial)
    assert time.monotonic() - started < 2.0


def test_pii_reject_and_detect_fail_closed_on_secret(tmp_path: Path) -> None:
    """reject 丢含 PII 行；detect 遇 [SECRET] 预览不回显原文，导入 fail-closed 拒写。"""
    root, proj_dir = _setup_workspace(tmp_path)
    secret_val = "sk-supersecretkeyvalue123456"
    payload = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "user", "content": "普通健康咨询问题"},
                    {"role": "assistant", "content": "普通回答"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "联系我 bob@example.com"},
                    {"role": "assistant", "content": "好的"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": f"请使用 {secret_val}"},
                    {"role": "assistant", "content": "已记录"},
                ]
            },
        ]
    )
    rej_res = trace_import.parse_traces(
        payload, options=trace_import.TraceImportOptions(pii_mode="reject")
    )
    assert rej_res["parsed_count"] == 1
    assert rej_res["rejected_pii_count"] == 2

    det_preview = trace_import.parse_traces(
        payload, options=trace_import.TraceImportOptions(pii_mode="detect")
    )
    assert det_preview["secret_detected"] is True
    assert det_preview["blocked_by_secret"] is True
    assert secret_val not in json.dumps(det_preview, ensure_ascii=False)
    assert det_preview["parsed_count"] == 2

    raw_path = proj_dir / "datasets" / "source" / "raw.jsonl"
    with pytest.raises(FtwError) as exc_info:
        trace_import.import_traces_to_project(
            root,
            "demo",
            payload,
            options=trace_import.TraceImportOptions(pii_mode="detect"),
        )
    assert exc_info.value.code == EXIT_QUALITY_GATE
    assert not raw_path.exists()

    # 无 [SECRET] 仅含 email 时，detect 模式放行并保留告警统计。
    email_only = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "user", "content": "发给 alice@example.com"},
                    {"role": "assistant", "content": "好的"},
                ]
            }
        ]
    )
    ok_res = trace_import.import_traces_to_project(
        root,
        "demo",
        email_only,
        options=trace_import.TraceImportOptions(pii_mode="detect"),
    )
    assert ok_res["imported_count"] == 1
    assert ok_res["pii_counts"] == {"EMAIL": 1}


def test_import_r2_filter_snapshot_audit_and_noop(tmp_path: Path) -> None:
    """R2 过滤冻结 test.jsonl 重叠；导入前留存不可变 v001 快照并写 audit。"""
    root, proj_dir = _setup_workspace(tmp_path)
    raw_path = proj_dir / "datasets" / "source" / "raw.jsonl"
    old_row = {
        "messages": [
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "旧答"},
        ]
    }
    raw_path.write_text(json.dumps(old_row, ensure_ascii=False) + "\n", encoding="utf-8")
    lock_path = proj_dir / "datasets" / "source" / "sources.lock"
    lock_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "sources": [
                    {
                        "id": "raw",
                        "type": "local",
                        "path": "datasets/source/raw.jsonl",
                        "origin": "datasets/source/raw.jsonl",
                        "format": "jsonl",
                        "rows": 1,
                    }
                ],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    test_path = proj_dir / "datasets" / "validated" / "test.jsonl"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_row = {
        "messages": [
            {"role": "user", "content": "冻结评测问题：企业版年付报价是多少？"},
            {"role": "assistant", "content": "请联系销售。"},
        ]
    }
    test_bytes = (json.dumps(test_row, ensure_ascii=False) + "\n").encode("utf-8")
    test_path.write_bytes(test_bytes)

    payload = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "user", "content": "冻结评测问题：企业版年付报价是多少？"},
                    {"role": "assistant", "content": "泄露回答"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "全新的线上客服咨询"},
                    {"role": "assistant", "content": "全新的客服回答"},
                ]
            },
        ]
    )
    res = trace_import.import_traces_to_project(root, "demo", payload)
    assert res["imported_count"] == 1
    assert res["filtered_test_overlap_count"] == 1
    assert res["rows"] == 2
    assert res["snapshot"] == "datasets/source/v001/raw.jsonl"
    assert res["source_tag"] == "trace"
    assert test_path.read_bytes() == test_bytes

    snapshot_file = proj_dir / "datasets" / "source" / "v001" / "raw.jsonl"
    assert _read_jsonl(snapshot_file) == [old_row]
    assert len(_read_jsonl(raw_path)) == 2
    lock_data = yaml.safe_load(lock_path.read_text("utf-8"))
    source_ids = {item["id"] for item in lock_data["sources"]}
    assert "raw_v001" in source_ids and "raw" in source_ids

    audit_entries = _read_jsonl(root / "agent" / "audit" / "demo.jsonl")
    assert audit_entries[-1]["action"] == "data.import_traces"
    assert audit_entries[-1]["source_tag"] == "trace"
    assert audit_entries[-1]["filtered_test_overlap_count"] == 1

    # 全被 R2 过滤时不得生成新快照或改写 raw.jsonl。
    only_overlap = _jsonl_bytes([test_row])
    noop_res = trace_import.import_traces_to_project(root, "demo", only_overlap)
    assert noop_res["imported_count"] == 0
    assert noop_res["filtered_test_overlap_count"] == 1
    assert noop_res["snapshot"] is None
    assert not (proj_dir / "datasets" / "source" / "v002").exists()


def test_depth_corrupt_utf8_size_and_row_limits() -> None:
    """深嵌套、损坏行、非法 UTF-8、超 20 MiB 与超行数上限均安全拦截。"""
    depth_over = trace_import.MAX_TRACE_DEPTH + 1
    deep_json = ("[" * depth_over + "]" * depth_over).encode()
    with pytest.raises(FtwError) as deep_err:
        trace_import.parse_traces(deep_json)
    assert deep_err.value.code == EXIT_PARSE

    valid_row = json.dumps(
        {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    )
    deep_jsonl = (valid_row + "\n" + ("{" * 35) + ("}" * 35)).encode()
    with pytest.raises(FtwError) as deep_line_err:
        trace_import.parse_traces(deep_jsonl)
    assert deep_line_err.value.code == EXIT_PARSE

    good_cn = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "有效"},
                {"role": "assistant", "content": "回答"},
            ]
        },
        ensure_ascii=False,
    )
    mixed = f"not-json\n{good_cn}\n" '{"broken": [\n'
    mixed_res = trace_import.parse_traces(mixed.encode("utf-8"))
    assert mixed_res["parsed_count"] == 1
    assert mixed_res["skipped_count"] == 2
    assert len(mixed_res["warnings"]) == 2

    with pytest.raises(FtwError) as utf8_err:
        trace_import.parse_traces(b"\xff\xfe\x00")
    assert utf8_err.value.code == EXIT_PARSE

    with pytest.raises(trace_import.TraceTooLargeError) as size_err:
        trace_import.parse_traces(b" " * (trace_import.MAX_TRACE_BYTES + 1))
    assert size_err.value.code == EXIT_PARSE

    too_many = _jsonl_bytes([{"messages": []} for _ in range(trace_import.MAX_TRACE_ROWS + 1)])
    with pytest.raises(FtwError) as row_err:
        trace_import.parse_traces(too_many)
    assert row_err.value.code == EXIT_PARSE


def test_symlink_and_active_job_guards(tmp_path: Path) -> None:
    """拒绝符号链接 raw.jsonl/test.jsonl；活跃非 serve 任务阻断，serve.http 允许不重建追加。"""
    root, proj_dir = _setup_workspace(tmp_path)
    outside = tmp_path / "outside.jsonl"
    outside.write_text("{}\n", encoding="utf-8")
    payload = _jsonl_bytes(
        [{"messages": [{"role": "user", "content": "问"}, {"role": "assistant", "content": "答"}]}]
    )

    test_path = proj_dir / "datasets" / "validated" / "test.jsonl"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.symlink_to(outside)
    with pytest.raises(FtwError) as sym_test_err:
        trace_import.import_traces_to_project(root, "demo", payload)
    assert sym_test_err.value.code == EXIT_CONFIG
    test_path.unlink()

    raw_path = proj_dir / "datasets" / "source" / "raw.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.symlink_to(outside)
    with pytest.raises(FtwError) as sym_raw_err:
        trace_import.import_traces_to_project(root, "demo", payload)
    assert sym_raw_err.value.code == EXIT_CONFIG
    raw_path.unlink()

    serve_job = jobs.create_job(
        root, "job-serve-1", "demo", runner.KIND_SERVE, "serve", "runs/serve.log"
    )
    jobs.mark_running(root, serve_job.id)
    ok_res = trace_import.import_traces_to_project(
        root, "demo", payload, options=trace_import.TraceImportOptions(rebuild=False)
    )
    assert ok_res["imported_count"] == 1
    jobs.mark_finished(root, serve_job.id, 0)

    train_job = jobs.create_job(
        root, "job-train-1", "demo", runner.KIND_TRAIN, "train", "runs/train.log"
    )
    jobs.mark_running(root, train_job.id)
    with pytest.raises(FtwError) as busy_err:
        trace_import.import_traces_to_project(root, "demo", payload)
    assert busy_err.value.code == EXIT_CONCURRENT


def test_api_trace_parse_import_idempotency_413_and_strict_validation(tmp_path: Path) -> None:
    """HTTP 接口：parse 零写入、import 201/200 幂等重放/409 冲突、detect 422、超限 413。"""
    root, proj_dir = _setup_workspace(tmp_path)
    app = create_app(root)
    client = TestClient(app)

    content = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "联系 user@example.com"},
                {"role": "assistant", "content": "收到"},
            ]
        },
        ensure_ascii=False,
    )
    parse_resp = client.post(
        "/api/projects/demo/data/traces/parse",
        json={
            "content": content,
            "format": "auto",
            "strip_system_prompt": "repeated",
            "pii_mode": "redact",
        },
    )
    assert parse_resp.status_code == 200
    assert parse_resp.json()["parsed_count"] == 1
    assert "[EMAIL]" in parse_resp.json()["preview_rows"][0]["messages"][0]["content"]
    assert not (proj_dir / "datasets" / "source" / "raw.jsonl").exists()

    # 严格校验：extra 字段与非布尔 rebuild 均返 422。
    extra_resp = client.post(
        "/api/projects/demo/data/traces/parse",
        json={"content": content, "unexpected": 1},
    )
    assert extra_resp.status_code == 422
    bool_resp = client.post(
        "/api/projects/demo/data/traces/import",
        json={"content": content, "rebuild": 1},
        headers={"Idempotency-Key": "k-bool"},
    )
    assert bool_resp.status_code == 422

    # 缺 Idempotency-Key -> 400。
    no_key_resp = client.post(
        "/api/projects/demo/data/traces/import",
        json={"content": content},
    )
    assert no_key_resp.status_code == 400

    # detect 含密钥 -> HTTP 422 且 EXIT_QUALITY_GATE，零写入。
    secret_content = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "key sk-1234567890abcdef12345"},
                {"role": "assistant", "content": "ok"},
            ]
        }
    )
    secret_resp = client.post(
        "/api/projects/demo/data/traces/import",
        json={"content": secret_content, "pii_mode": "detect"},
        headers={"Idempotency-Key": "k-secret"},
    )
    assert secret_resp.status_code == 422
    assert secret_resp.json()["code"] == EXIT_QUALITY_GATE
    assert not (proj_dir / "datasets" / "source" / "raw.jsonl").exists()

    # 首次导入 201，同键同体重放 200（replayed=True），同键异体冲突 409。
    imp_body = {
        "content": content,
        "format": "openai_jsonl",
        "pii_mode": "redact",
        "rebuild": False,
    }
    first = client.post(
        "/api/projects/demo/data/traces/import",
        json=imp_body,
        headers={"Idempotency-Key": "trace-k1"},
    )
    assert first.status_code == 201
    assert first.json()["replayed"] is False
    assert first.json()["imported_count"] == 1

    replay = client.post(
        "/api/projects/demo/data/traces/import",
        json=imp_body,
        headers={"Idempotency-Key": "trace-k1"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert len(_read_jsonl(proj_dir / "datasets" / "source" / "raw.jsonl")) == 1

    conflict = client.post(
        "/api/projects/demo/data/traces/import",
        json={**imp_body, "pii_mode": "reject"},
        headers={"Idempotency-Key": "trace-k1"},
    )
    assert conflict.status_code == 409

    # content 编码字节超 20 MiB -> HTTP 413。
    oversize_content = "x" * (trace_import.MAX_TRACE_BYTES + 1)
    too_big = client.post(
        "/api/projects/demo/data/traces/parse",
        json={"content": oversize_content},
    )
    assert too_big.status_code == 413

    # 原始请求体超 22 MiB 上限 -> 流式前拦截 413。
    raw_too_big = client.post(
        "/api/projects/demo/data/traces/import",
        content=b"{" + b" " * (trace_import.MAX_TRACE_BYTES + 3 * 1024 * 1024) + b"}",
        headers={"Content-Type": "application/json", "Idempotency-Key": "k-big"},
    )
    assert raw_too_big.status_code == 413


def test_http_outer_json_deep_nesting_returns_422_and_missing_key_fails_fast(
    tmp_path: Path,
) -> None:
    """外层 HTTP JSON 深嵌套（如 2000 层）必须返回 422 而非 500；缺幂等键直接返 400。"""
    root, _ = _setup_workspace(tmp_path)
    client = TestClient(create_app(root))
    deep_payload = ('{"a":' + ("[" * 2000) + ("]" * 2000) + "}").encode("utf-8")

    parse_resp = client.post(
        "/api/projects/demo/data/traces/parse",
        content=deep_payload,
        headers={"Content-Type": "application/json"},
    )
    assert parse_resp.status_code == 422
    assert parse_resp.json()["code"] == EXIT_PARSE

    import_resp = client.post(
        "/api/projects/demo/data/traces/import",
        content=deep_payload,
        headers={"Content-Type": "application/json", "Idempotency-Key": "k-deep"},
    )
    assert import_resp.status_code == 422
    assert import_resp.json()["code"] == EXIT_PARSE

    oversize_no_key = client.post(
        "/api/projects/demo/data/traces/import",
        content=b"{" + b" " * (trace_import.MAX_TRACE_BYTES + 3 * 1024 * 1024) + b"}",
        headers={"Content-Type": "application/json"},
    )
    assert oversize_no_key.status_code == 400


def test_r2_answer_exact_filtering_and_corrupt_test_split_fail_closed(tmp_path: Path) -> None:
    """R2 第三层 answer_exact（>=24 字符）过滤；损坏/非对象/非 UTF-8 test.jsonl 阻断。"""
    root, proj_dir = _setup_workspace(tmp_path)
    test_path = proj_dir / "datasets" / "validated" / "test.jsonl"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    shared_long_answer = (
        "这是一段用于测试集精确答案重叠审计的长回复内容，长度明确超过二十四个字符。"
    )
    short_answer = "好的，已收到。"
    test_rows = [
        {
            "messages": [
                {"role": "user", "content": "完全不同的测试集原始提问甲"},
                {"role": "assistant", "content": shared_long_answer},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "完全不同的测试集原始提问乙"},
                {"role": "assistant", "content": short_answer},
            ]
        },
    ]
    test_path.write_bytes(_jsonl_bytes(test_rows))

    candidates = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "user", "content": "改写后的全新提问丙"},
                    # 含额外空白与大小写差异，经 audit._normalize 后应命中 answer_exact。
                    {"role": "assistant", "content": f"  {shared_long_answer}  "},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "改写后的全新提问丁"},
                    {"role": "assistant", "content": short_answer},
                ]
            },
        ]
    )
    res = trace_import.import_traces_to_project(root, "demo", candidates)
    assert res["imported_count"] == 1
    assert res["filtered_test_overlap_count"] == 1

    client = TestClient(create_app(root))
    bad_cases: list[bytes] = [
        b"{not-valid-json}\n",
        b"[1, 2, 3]\n",
        b"\xff\xfe\x00\n",
    ]
    for idx, raw_bad in enumerate(bad_cases, 1):
        test_path.write_bytes(raw_bad)
        with pytest.raises(FtwError) as exc_info:
            trace_import.import_traces_to_project(root, "demo", candidates)
        assert exc_info.value.code == EXIT_PARSE
        http_resp = client.post(
            "/api/projects/demo/data/traces/import",
            json={"content": candidates.decode("utf-8")},
            headers={"Idempotency-Key": f"k-bad-test-{idx}"},
        )
        assert http_resp.status_code == 422
        assert http_resp.json()["code"] == EXIT_PARSE


def test_jsonl_unicode_line_separators_and_expanded_row_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RFC 8259 合法的 \\u2028/\\u2029/\\x85 不得误拆 JSONL；展开后超上限应报 EXIT_PARSE。"""
    raw = (
        '{"messages":[{"role":"user","content":"行1\u2028续\u2029段\x85尾"},'
        '{"role":"assistant","content":"已收到"}]}\n'
        '{"messages":[{"role":"user","content":"第二行"},'
        '{"role":"assistant","content":"第二答"}]}\n'
    ).encode("utf-8")
    parsed = trace_import.parse_traces(raw)
    assert parsed["total_lines"] == 2
    assert parsed["parsed_count"] == 2
    assert parsed["skipped_count"] == 0
    assert parsed["preview_rows"][0]["messages"][0]["content"] == "行1\u2028续\u2029段\x85尾"

    monkeypatch.setattr(trace_import, "MAX_TRACE_ROWS", 2)
    expanded = json.dumps(
        {
            "id": "tr-multi",
            "observations": [
                {"type": "GENERATION", "input": "q1", "output": "a1"},
                {"type": "GENERATION", "input": "q2", "output": "a2"},
                {"type": "GENERATION", "input": "q3", "output": "a3"},
            ],
        }
    ).encode("utf-8")
    with pytest.raises(FtwError) as cap_err:
        trace_import.parse_traces(expanded)
    assert cap_err.value.code == EXIT_PARSE


def test_import_rebuild_releases_dual_locks_before_phase2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """rebuild=True 必须在调用 phase2 重建前释放工程独占锁与编辑锁，避免自死锁。"""
    root, _proj_dir = _setup_workspace(tmp_path)
    seen: list[int] = []

    def _fake_phase2(
        ws_root: Path, _project_dir: Path, name: str, row_count: int
    ) -> dict[str, Any]:
        # 若阶段 1 锁未释放，此处重新申请独占锁会直接抛 EXIT_CONCURRENT。
        with locks.acquire(ws_root, (runner.project_lock(name), f"edit:{name}")):
            seen.append(row_count)
        return {"rebuilt": True, "rebuild_error": None, "leakage": {"ok": True}}

    monkeypatch.setattr(data_workbench, "_run_phase2_rebuild", _fake_phase2)
    payload = _jsonl_bytes(
        [
            {
                "messages": [
                    {"role": "user", "content": "问题"},
                    {"role": "assistant", "content": "答"},
                ]
            }
        ]
    )
    res = trace_import.import_traces_to_project(
        root, "demo", payload, options=trace_import.TraceImportOptions(rebuild=True)
    )
    assert res["rebuilt"] is True
    assert seen == [1]


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_api_trace_parse_rejects_nan_and_infinity(tmp_path: Path, constant: str) -> None:
    """POST /data/traces/parse 拒绝 NaN/Infinity/-Infinity 非标准 JSON 常量（422/EXIT_PARSE）。"""
    root, _proj_dir = _setup_workspace(tmp_path)
    client = TestClient(create_app(root))
    raw_body = f'{{"content": "{{}}", "extra": {constant}}}'
    resp = client.post(
        "/api/projects/demo/data/traces/parse",
        content=raw_body.encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == EXIT_PARSE
    assert constant in resp.json()["detail"]
