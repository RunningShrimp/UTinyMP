"""Tests for read-only AGENTS.md §1.3 acceptance preflight tool."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "acceptance_preflight.py"
EXPECTED_GATE_IDS = (
    "m3_cloud_gpu",
    "m4a_xplat_external",
    "m5_engines_vlm",
    "v2_mcp_opd_autoresearch",
    "m4b_desktop_release",
)


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("acceptance_preflight", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["acceptance_preflight"] = module
    spec.loader.exec_module(module)
    return module


def _make_snapshot(
    mod: Any,
    *,
    os_name: str = "Linux",
    machine: str = "x86_64",
    tools: dict[str, bool] | None = None,
    modules: dict[str, bool] | None = None,
    env_present: dict[str, bool] | None = None,
    gpu_detected: bool = False,
    webkit2gtk_present: bool = False,
    has_prepare_runtime: bool = True,
) -> Any:
    return mod.HostSnapshot(
        os_name=os_name,
        machine=machine,
        python_version="3.12.16",
        repo_root=str(REPO_ROOT),
        has_prepare_runtime=has_prepare_runtime,
        tools={name: False for name in mod.PROBED_TOOLS} | (tools or {}),
        modules={name: False for name in mod.PROBED_MODULES} | (modules or {}),
        env_present={name: False for name in mod.PROBED_ENV_KEYS} | (env_present or {}),
        gpu_detected=gpu_detected,
        webkit2gtk_present=webkit2gtk_present,
    )


def _assert_honest_statuses(payload: dict[str, Any]) -> None:
    allowed = {"ready", "partial", "blocked_env"}
    raw = json.dumps(payload, ensure_ascii=False).lower()
    assert "verified" not in raw
    assert "passed" not in raw
    for gate in payload["gates"]:
        assert gate["status"] in allowed


def test_offline_headless_linux_snapshot_reports_honest_non_ready() -> None:
    mod = _load_module()
    snap = _make_snapshot(
        mod,
        os_name="Linux",
        machine="x86_64",
        tools={"ssh": True, "ssh-keygen": True, "ftflow": True, "curl": True, "python3": True},
    )
    results = mod.evaluate_gates(snap, mod.GATE_IDS)
    assert tuple(item.id for item in results) == EXPECTED_GATE_IDS
    by_id = {item.id: item for item in results}
    assert by_id["m3_cloud_gpu"].status == "partial"
    assert by_id["m4a_xplat_external"].status == "blocked_env"
    assert by_id["m5_engines_vlm"].status == "blocked_env"
    assert by_id["v2_mcp_opd_autoresearch"].status == "partial"
    assert by_id["m4b_desktop_release"].status == "blocked_env"
    payload = mod._build_payload(snap, results)
    assert payload["summary"]["all_ready"] is False
    _assert_honest_statuses(payload)


def test_synthetic_cuda_linux_snapshot() -> None:
    mod = _load_module()
    snap = _make_snapshot(
        mod,
        os_name="Linux",
        machine="x86_64",
        tools={
            "ssh": True,
            "ssh-keygen": True,
            "ftflow": True,
            "nvidia-smi": True,
            "docker": True,
            "llama-imatrix": True,
            "llama-quantize": True,
            "curl": True,
            "claude": True,
            "cargo": True,
            "rustc": True,
            "pnpm": True,
            "node": True,
            "uv": True,
            "pkg-config": True,
        },
        modules={"unsloth": True, "trl": True, "vllm": True},
        gpu_detected=True,
        webkit2gtk_present=True,
    )
    by_id = {item.id: item for item in mod.evaluate_gates(snap, mod.GATE_IDS)}
    assert by_id["m3_cloud_gpu"].status == "ready"
    assert by_id["m5_engines_vlm"].status == "ready"
    assert by_id["v2_mcp_opd_autoresearch"].status == "ready"
    assert by_id["m4b_desktop_release"].status == "ready"
    assert by_id["m4a_xplat_external"].status == "blocked_env"


def test_synthetic_apple_silicon_and_windows_snapshots() -> None:
    mod = _load_module()
    mac_snap = _make_snapshot(
        mod,
        os_name="Darwin",
        machine="arm64",
        tools={
            "ssh": True,
            "llama-imatrix": True,
            "llama-quantize": True,
            "cargo": True,
            "rustc": True,
            "pnpm": True,
            "node": True,
            "uv": True,
            "xcodebuild": True,
        },
        modules={"mlx_lm": True, "mlx_vlm": True},
    )
    mac_by_id = {item.id: item for item in mod.evaluate_gates(mac_snap, mod.GATE_IDS)}
    assert mac_by_id["m5_engines_vlm"].status == "ready"
    assert mac_by_id["m4b_desktop_release"].status == "ready"
    assert mac_by_id["m4a_xplat_external"].status == "partial"

    win_snap = _make_snapshot(
        mod,
        os_name="Windows",
        machine="AMD64",
        tools={
            "ssh": True,
            "docling": True,
            "cargo": True,
            "rustc": True,
            "pnpm": True,
            "node": True,
            "uv": True,
        },
        env_present={"RUNPOD_API_KEY": True, "SIGNPATH_API_TOKEN": True},
    )
    win_by_id = {item.id: item for item in mod.evaluate_gates(win_snap, mod.GATE_IDS)}
    assert win_by_id["m4a_xplat_external"].status == "ready"
    assert win_by_id["m4b_desktop_release"].status == "ready"
    assert win_by_id["m5_engines_vlm"].status == "blocked_env"


def test_secret_env_value_never_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module()
    secret = "super-secret-value-123"
    monkeypatch.setenv("RUNPOD_API_KEY", secret)
    monkeypatch.setenv("SIGNPATH_API_TOKEN", secret)
    snap = mod.collect_host_snapshot(REPO_ROOT)
    assert snap.env_present["RUNPOD_API_KEY"] is True
    assert snap.env_present["SIGNPATH_API_TOKEN"] is True
    payload = mod._build_payload(snap, mod.evaluate_gates(snap, mod.GATE_IDS))
    json_out = json.dumps(payload, ensure_ascii=False)
    text_out = mod._format_text(payload)
    assert secret not in repr(snap)
    assert secret not in json_out
    assert secret not in text_out


def test_whitespace_only_env_treated_as_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module()
    blank = "   \t\n"
    monkeypatch.setenv("RUNPOD_API_KEY", blank)
    snap = mod.collect_host_snapshot(REPO_ROOT)
    assert snap.env_present["RUNPOD_API_KEY"] is False
    payload = mod._build_payload(snap, mod.evaluate_gates(snap, mod.GATE_IDS))
    json_out = json.dumps(payload, ensure_ascii=False)
    text_out = mod._format_text(payload)
    assert blank not in json_out
    assert blank not in text_out


def test_compshare_probe_and_secret_non_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module()
    partial_snap = _make_snapshot(
        mod,
        tools={"ssh": True, "ssh-keygen": True, "ftflow": True, "compshare": True},
        env_present={"COMPSHARE_PUBLIC_KEY": True, "COMPSHARE_PRIVATE_KEY": False},
    )
    partial_m3 = mod.evaluate_gates(partial_snap, ("m3_cloud_gpu",))[0]
    assert partial_m3.status == "partial"
    assert "tool:compshare" in partial_m3.present
    assert "env:COMPSHARE_KEYS" in partial_m3.missing

    full_no_gpu = _make_snapshot(
        mod,
        tools={"ssh": True, "ssh-keygen": True, "ftflow": True, "compshare": True},
        env_present={"COMPSHARE_PUBLIC_KEY": True, "COMPSHARE_PRIVATE_KEY": True},
    )
    no_gpu_m3 = mod.evaluate_gates(full_no_gpu, ("m3_cloud_gpu",))[0]
    assert no_gpu_m3.status != "ready"
    assert "env:COMPSHARE_KEYS" in no_gpu_m3.present

    pub_secret = "cs-pub-sentinel-xyz-987"
    priv_secret = "cs-priv-sentinel-uvw-654"
    monkeypatch.setenv("COMPSHARE_PUBLIC_KEY", pub_secret)
    monkeypatch.setenv("COMPSHARE_PRIVATE_KEY", priv_secret)
    snap = mod.collect_host_snapshot(REPO_ROOT)
    assert snap.env_present["COMPSHARE_PUBLIC_KEY"] is True
    assert snap.env_present["COMPSHARE_PRIVATE_KEY"] is True
    payload = mod._build_payload(snap, mod.evaluate_gates(snap, ("m3_cloud_gpu",)))
    json_out = json.dumps(payload, ensure_ascii=False)
    text_out = mod._format_text(payload)
    for secret in (pub_secret, priv_secret):
        assert secret not in repr(snap)
        assert secret not in json_out
        assert secret not in text_out


def test_cli_json_strict_and_unknown_gate() -> None:
    ok_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    payload = json.loads(ok_proc.stdout)
    assert payload["schema_version"] == "ftflow-acceptance-preflight/1"
    assert tuple(g["id"] for g in payload["gates"]) == EXPECTED_GATE_IDS
    _assert_honest_statuses(payload)

    subset_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--gate",
            "m3_cloud_gpu,m5_engines_vlm",
            "--gate",
            "m4b_desktop_release",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert subset_proc.returncode == 0
    subset_payload = json.loads(subset_proc.stdout)
    assert [g["id"] for g in subset_payload["gates"]] == [
        "m3_cloud_gpu",
        "m5_engines_vlm",
        "m4b_desktop_release",
    ]

    strict_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert strict_proc.returncode == 2

    bad_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--gate", "unknown"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 2
    assert "未知验收门槛 ID" in bad_proc.stderr
