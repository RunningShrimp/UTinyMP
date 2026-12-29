"""W8-1 Coding Agent CLI v2.0 / M4-A / M5 契约与 --compact 预算回归测试。

验证 8 组新增命令（roi / rft / ingest / traces / autoresearch / upgrade / distill-v2 / cloud）：
- 全部支持 --json 与 --compact（严格 <= 4096 UTF-8 字节）；
- 干跑模式零磁盘副作用，--write 留备份；traces import 遵守 R2 test.jsonl 过滤与密钥阻断；
- 畸形 JSON、超大文件（> 2 MiB）与符号链接输入按契约返回非零退出码。
"""

from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from ftflow.cli import _cmd_v2, _compact
from ftflow.cli.main import main
from ftflow.core import autoresearch, doc_ingest, fs, rft_graders
from ftflow.core.errors import EXIT_CONFIG, EXIT_LEAK, EXIT_OK, EXIT_PARSE, EXIT_QUALITY_GATE
from ftflow.deploy import cloud_providers


def _run_cli(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    ws: Path,
    argv: list[str],
) -> tuple[int, dict[str, Any], bytes]:
    monkeypatch.chdir(ws)
    code = main(argv)
    out = capsys.readouterr().out.strip()
    raw_bytes = out.encode("utf-8")
    payload = json.loads(out)
    assert isinstance(payload, dict)
    if "--compact" in argv:
        assert len(raw_bytes) <= _compact.COMPACT_JSON_MAX_BYTES
    return code, payload, raw_bytes


def _init_project(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, ws: Path
) -> Path:
    monkeypatch.chdir(ws)
    assert main(["init", "--name", "cli-v2-ws", "--json"]) == EXIT_OK
    capsys.readouterr()
    assert main(["new", "demo", "--goal", "客服问答", "--json"]) == EXIT_OK
    capsys.readouterr()
    return ws / "projects" / "demo"


def _write_json(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _write_splits(proj_dir: Path, test_row: dict[str, Any]) -> str:
    val_dir = proj_dir / "datasets" / "validated"
    val_dir.mkdir(parents=True, exist_ok=True)
    test_path = val_dir / "test.jsonl"
    test_path.write_text(json.dumps(test_row, ensure_ascii=False) + "\n", encoding="utf-8")
    return fs.sha256_file(test_path)


def test_roi_json_and_compact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    base = [
        "roi",
        "--monthly-requests",
        "100000",
        "--avg-input-tokens",
        "500",
        "--avg-output-tokens",
        "200",
        "--currency",
        "CNY",
        "--api-preset",
        "default",
        "--deploy-mode",
        "local_ollama",
        "--one-time-train-cost",
        "120",
        "--task-type",
        "distill_small_model",
    ]
    code_j, data_j, _ = _run_cli(capsys, monkeypatch, ws, [*base, "--json"])
    code_c, data_c, _ = _run_cli(capsys, monkeypatch, ws, [*base, "--compact"])
    assert code_j == code_c == EXIT_OK
    assert data_j["ok"] is True and data_c["ok"] is True
    assert data_j["data"]["recommendation"] == "recommend_finetune"
    assert data_c["data"]["currency"] == "CNY"


def test_rft_presets_and_test_sandbox_blocked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    code, res, _ = _run_cli(capsys, monkeypatch, ws, ["rft", "presets", "--compact"])
    assert code == EXIT_OK and res["data"]["count"] >= 1
    first_preset = res["data"]["presets"][0]["name"]

    samples_file = _write_json(
        tmp_path / "samples.json",
        [{"prompt": "p", "response": '{"answer": 42}', "expected": '{"answer": 42}'}],
    )
    code_p, res_p, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["rft", "test", "--preset", first_preset, "--samples", str(samples_file), "--compact"],
    )
    assert code_p == EXIT_OK and res_p["data"]["total"] == 1

    sentinel = tmp_path / "pwned"
    sandbox_spec = _write_json(
        tmp_path / "spec.json",
        {
            "name": "sandbox-check",
            "pass_threshold": 0.5,
            "rules": [
                {
                    "id": "r1",
                    "kind": "python_sandbox",
                    "weight": 1.0,
                    "params": {"code": f"open({str(sentinel)!r}, 'w').write('x')"},
                }
            ],
        },
    )
    code_s, res_s, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["rft", "test", "--spec", str(sandbox_spec), "--samples", str(samples_file), "--json"],
    )
    assert code_s == EXIT_CONFIG
    assert res_s["ok"] is False
    assert not sentinel.exists()

    code_both, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "rft",
            "test",
            "--preset",
            first_preset,
            "--spec",
            str(sandbox_spec),
            "--samples",
            str(samples_file),
            "--json",
        ],
    )
    assert code_both == EXIT_CONFIG
    assert rft_graders.list_presets()


def test_ingest_engines_doc_dry_run_and_write_backup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    proj_dir = _init_project(capsys, monkeypatch, ws)
    code_e, res_e, _ = _run_cli(capsys, monkeypatch, ws, ["ingest", "engines", "--compact"])
    assert code_e == EXIT_OK and res_e["data"]["builtin"] is True

    doc = tmp_path / "guide.md"
    doc.write_text(
        "# 第一章\n"
        + "内容A" * 50
        + "\n\n# 第二章\n"
        + "内容B" * 50
        + "\n\n# 第三章\n"
        + "内容C" * 50,
        encoding="utf-8",
    )
    seeds_path = proj_dir / "distill" / "tasks" / "seeds.jsonl"
    seeds_before = seeds_path.read_bytes() if seeds_path.exists() else None
    code_dry, res_dry, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["ingest", "doc", "demo", "--file", str(doc), "--engine", "builtin", "--compact"],
    )
    assert code_dry == EXIT_OK
    assert res_dry["data"]["dry_run"] is True
    assert res_dry["data"]["written"] is False
    assert (seeds_path.read_bytes() if seeds_path.exists() else None) == seeds_before
    assert not list(seeds_path.parent.glob("seeds.bak-*.jsonl"))

    code_w1, res_w1, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "ingest",
            "doc",
            "demo",
            "--file",
            str(doc),
            "--engine",
            "builtin",
            "--max-chunk-chars",
            str(doc_ingest.MIN_MAX_CHARS),
            "--write",
            "--compact",
        ],
    )
    assert code_w1 == EXIT_OK and res_w1["data"]["written"] is True and seeds_path.is_file()

    code_w2, res_w2, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["ingest", "doc", "demo", "--file", str(doc), "--write", "--json"],
    )
    assert code_w2 == EXIT_OK and res_w2["data"]["seed_write"]["backup_path"]


def test_traces_parse_and_import_r2_guard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    proj_dir = _init_project(capsys, monkeypatch, ws)
    leak_prompt = "如何重置我的企业账户密码？"
    _write_splits(
        proj_dir,
        {
            "messages": [
                {"role": "user", "content": leak_prompt},
                {"role": "assistant", "content": "请联系管理员处理。"},
            ]
        },
    )
    trace_file = tmp_path / "prod.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": leak_prompt},
                {"role": "assistant", "content": "测试集重复答案"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "我的邮箱是 user@example.com"},
                {"role": "assistant", "content": "收到，我们会尽快处理您的工单。"},
            ]
        },
    ]
    trace_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    raw_path = proj_dir / "datasets" / "source" / "raw.jsonl"
    code_p, res_p, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["traces", "parse", "demo", "--file", str(trace_file), "--pii-mode", "redact", "--compact"],
    )
    assert code_p == EXIT_OK and res_p["data"]["parsed_count"] == 2
    assert res_p["data"]["redacted_pii_count"] >= 1
    assert not raw_path.exists()

    code_mr, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["traces", "parse", "demo", "--file", str(trace_file), "--max-rows", "1", "--json"],
    )
    assert code_mr == EXIT_PARSE

    code_i, res_i, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "traces",
            "import",
            "demo",
            "--file",
            str(trace_file),
            "--pii-mode",
            "redact",
            "--compact",
        ],
    )
    assert code_i == EXIT_OK
    assert res_i["data"]["filtered_test_overlap_count"] == 1
    assert res_i["data"]["imported_count"] == 1
    assert raw_path.is_file()

    secret_file = tmp_path / "secret.jsonl"
    secret_file.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "key is sk-1234567890abcdefghij"},
                    {"role": "assistant", "content": "ok"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    code_sec, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["traces", "import", "demo", "--file", str(secret_file), "--pii-mode", "detect", "--json"],
    )
    assert code_sec == EXIT_QUALITY_GATE


def test_autoresearch_plan_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    proj_dir = _init_project(capsys, monkeypatch, ws)
    code_p, res_p, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "autoresearch",
            "plan",
            "demo",
            "--budget-cap",
            "50",
            "--max-rounds",
            "5",
            "--metric",
            "char_f1",
            "--compact",
        ],
    )
    assert code_p == EXIT_OK and res_p["data"]["effective_max_rounds"] == 5
    assert not (proj_dir / "experiments" / "autoresearch").exists()

    code_s, res_s, _ = _run_cli(
        capsys, monkeypatch, ws, ["autoresearch", "status", "demo", "--compact"]
    )
    assert code_s == EXIT_OK and res_s["data"]["count"] == 0
    assert autoresearch.DEFAULT_LIST_LIMIT == 20


def test_upgrade_plan_and_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    proj_dir = _init_project(capsys, monkeypatch, ws)
    test_sha = _write_splits(proj_dir, {"prompt": "hello", "response": "world"})
    code_p, res_p, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["upgrade", "plan", "demo", "--new-model", "Qwen/Qwen3-1.7B", "--compact"],
    )
    assert code_p == EXIT_OK and res_p["data"]["frozen_test"]["sha256"] == test_sha

    old_f = _write_json(
        tmp_path / "old.json", {"label": "old", "model_id": "m1", "metrics": {"char_f1": 0.70}}
    )
    base_f = _write_json(
        tmp_path / "base.json", {"label": "base", "model_id": "m2", "metrics": {"char_f1": 0.72}}
    )
    ft_f = _write_json(
        tmp_path / "ft.json", {"label": "ft", "model_id": "m2-ft", "metrics": {"char_f1": 0.80}}
    )
    reports_dir = proj_dir / "reports" / "upgrade_regression"
    code_dry, res_dry, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "upgrade",
            "compare",
            "demo",
            "--old-eval",
            str(old_f),
            "--new-base-eval",
            str(base_f),
            "--new-ft-eval",
            str(ft_f),
            "--expected-test-sha256",
            test_sha,
            "--no-save",
            "--compact",
        ],
    )
    assert code_dry == EXIT_OK and res_dry["data"]["test_sha256_verified"] is True
    assert not reports_dir.exists()

    code_bad, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "upgrade",
            "compare",
            "demo",
            "--old-eval",
            str(old_f),
            "--new-base-eval",
            str(base_f),
            "--expected-test-sha256",
            "0" * 64,
            "--no-save",
            "--json",
        ],
    )
    assert code_bad == EXIT_LEAK


def test_distill_v2_plan_and_ruler(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _init_project(capsys, monkeypatch, ws)
    code_opd, res_opd, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "distill-v2",
            "plan",
            "demo",
            "--mode",
            "opd",
            "--teacher",
            "Qwen/Qwen2.5-7B-Instruct",
            "--teacher-endpoint",
            "http://127.0.0.1:8000/v1",
            "--compact",
        ],
    )
    assert code_opd == EXIT_OK and res_opd["data"]["mode"] == "opd"

    code_closed, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "distill-v2",
            "plan",
            "demo",
            "--mode",
            "opd",
            "--teacher",
            "Qwen/Qwen2.5-7B-Instruct",
            "--teacher-endpoint",
            "https://api.openai.com/v1",
            "--json",
        ],
    )
    assert code_closed == EXIT_CONFIG

    code_sdft, res_sdft, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "distill-v2",
            "plan",
            "demo",
            "--mode",
            "sdft",
            "--replay-ratio",
            "0.0",
            "--kl-weight",
            "0.0",
            "--compact",
        ],
    )
    assert code_sdft == EXIT_OK and len(res_sdft["data"]["warnings"]) >= 2

    cands_file = _write_json(
        tmp_path / "cands.json",
        [
            {"candidate_id": "a", "output": "支持 JSON 输出与完整步骤说明"},
            {"candidate_id": "b", "output": "不知道"},
        ],
    )
    code_r, res_r, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "distill-v2",
            "ruler",
            "--prompt",
            "请解释方案",
            "--candidates",
            str(cands_file),
            "--criterion",
            "JSON",
            "--criterion",
            "步骤",
            "--compact",
        ],
    )
    assert code_r == EXIT_OK and res_r["data"]["group_size"] == 2


def test_cloud_providers_offers_and_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    code_p, res_p, _ = _run_cli(capsys, monkeypatch, ws, ["cloud", "providers", "--compact"])
    assert code_p == EXIT_OK and len(res_p["data"]["providers"]) >= 3

    fake_offers = [
        cloud_providers.CloudOffer(
            provider="runpod",
            offer_id="off-4090",
            gpu_name="RTX 4090",
            gpu_count=1,
            vram_gb=24.0,
            price_per_hour=Decimal("0.69"),
            currency="USD",
            region="US",
            reliability=0.99,
        ),
        cloud_providers.CloudOffer(
            provider="runpod",
            offer_id="off-a100",
            gpu_name="A100 80GB",
            gpu_count=1,
            vram_gb=80.0,
            price_per_hour=Decimal("1.99"),
            currency="USD",
            region="EU",
            reliability=0.99,
        ),
    ]

    class _FakeAdapter:
        def list_offers(self, **_kwargs: Any) -> list[cloud_providers.CloudOffer]:
            return fake_offers

    with monkeypatch.context() as mp:
        mp.setattr(cloud_providers, "get_adapter", lambda _provider: _FakeAdapter())
        code_o, res_o, _ = _run_cli(
            capsys,
            monkeypatch,
            ws,
            ["cloud", "offers", "--provider", "runpod", "--gpu", "4090", "--compact"],
        )
    assert code_o == EXIT_OK and res_o["data"]["count"] == 1

    code_pl, res_pl, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "cloud",
            "plan",
            "--provider",
            "runpod",
            "--offer-id",
            "off-4090",
            "--gpu",
            "RTX 4090",
            "--price-per-hour",
            "0.69",
            "--currency",
            "USD",
            "--runtime-minutes",
            "120",
            "--compact",
        ],
    )
    assert code_pl == EXIT_OK
    assert res_pl["data"]["requires_approval"] is True
    assert Decimal(res_pl["data"]["estimated_cost"]) == Decimal("1.38")


def test_negative_malformed_oversized_and_symlink_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _init_project(capsys, monkeypatch, ws)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    code_bad, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "distill-v2",
            "ruler",
            "--prompt",
            "p",
            "--candidates",
            str(bad_json),
            "--criterion",
            "c",
            "--json",
        ],
    )
    assert code_bad == EXIT_PARSE

    huge_json = tmp_path / "huge.json"
    huge_json.write_bytes(b" " * (_cmd_v2.MAX_JSON_INPUT_BYTES + 1))
    code_huge, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "distill-v2",
            "ruler",
            "--prompt",
            "p",
            "--candidates",
            str(huge_json),
            "--criterion",
            "c",
            "--json",
        ],
    )
    assert code_huge == EXIT_PARSE

    real_file = _write_json(tmp_path / "real.json", [])
    link_file = tmp_path / "link.json"
    link_file.symlink_to(real_file)
    code_sym, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        [
            "rft",
            "test",
            "--preset",
            rft_graders.list_presets()[0]["name"],
            "--samples",
            str(link_file),
            "--json",
        ],
    )
    assert code_sym == EXIT_CONFIG

    real_doc = tmp_path / "real.md"
    real_doc.write_text("# t\nbody", encoding="utf-8")
    link_doc = tmp_path / "link.md"
    link_doc.symlink_to(real_doc)
    code_doc_sym, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["ingest", "doc", "demo", "--file", str(link_doc), "--json"],
    )
    assert code_doc_sym == EXIT_PARSE

    real_trace = tmp_path / "real.jsonl"
    real_trace.write_text("{}\n", encoding="utf-8")
    link_trace = tmp_path / "link.jsonl"
    link_trace.symlink_to(real_trace)
    code_tr_sym, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["traces", "parse", "demo", "--file", str(link_trace), "--json"],
    )
    assert code_tr_sym == EXIT_CONFIG


def test_non_regular_files_and_non_finite_json_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _init_project(capsys, monkeypatch, ws)
    preset = rft_graders.list_presets()[0]["name"]

    dir_input = tmp_path / "subdir"
    dir_input.mkdir()
    code_dir, _, _ = _run_cli(
        capsys,
        monkeypatch,
        ws,
        ["rft", "test", "--preset", preset, "--samples", str(dir_input), "--json"],
    )
    assert code_dir == EXIT_CONFIG

    if hasattr(os, "mkfifo"):
        fifo_path = tmp_path / "pipe.json"
        os.mkfifo(fifo_path)
        code_fifo, _, _ = _run_cli(
            capsys,
            monkeypatch,
            ws,
            ["rft", "test", "--preset", preset, "--samples", str(fifo_path), "--json"],
        )
        assert code_fifo == EXIT_CONFIG

    for raw_text in (
        '[{"prompt":"p","response":"r","metadata":{"x":NaN}}]',
        "[Infinity]",
        "[-Infinity]",
    ):
        nf_file = tmp_path / "nonfinite.json"
        nf_file.write_text(raw_text, encoding="utf-8")
        code_nf, _, _ = _run_cli(
            capsys,
            monkeypatch,
            ws,
            ["rft", "test", "--preset", preset, "--samples", str(nf_file), "--json"],
        )
        assert code_nf == EXIT_PARSE


def test_numeric_boundary_flags_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _init_project(capsys, monkeypatch, ws)

    bad_offer_argvs = [
        ["cloud", "offers", "--provider", "runpod", "--min-vram-gb", "nan", "--json"],
        ["cloud", "offers", "--provider", "runpod", "--min-vram-gb", "inf", "--json"],
        ["cloud", "offers", "--provider", "runpod", "--min-vram-gb", "-1", "--json"],
        ["cloud", "offers", "--provider", "runpod", "--min-reliability", "1.5", "--json"],
        ["cloud", "offers", "--provider", "runpod", "--min-reliability", "nan", "--json"],
        ["cloud", "offers", "--provider", "runpod", "--max-price-per-hour", "-0.1", "--json"],
        [
            "cloud",
            "plan",
            "--provider",
            "runpod",
            "--offer-id",
            "off-1",
            "--price-per-hour",
            "1e30",
            "--currency",
            "USD",
            "--json",
        ],
        ["autoresearch", "plan", "demo", "--budget-cap", "nan", "--json"],
        ["autoresearch", "plan", "demo", "--budget-cap", "-1", "--json"],
    ]
    for argv in bad_offer_argvs:
        code, res, _ = _run_cli(capsys, monkeypatch, ws, argv)
        assert code == EXIT_CONFIG, f"expected EXIT_CONFIG for {argv}, got {code}: {res}"
        assert res["ok"] is False
