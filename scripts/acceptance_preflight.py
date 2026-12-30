"""AGENTS.md §1.3 五项真机与桌面发布验收门槛的只读前置检查与命令计划工具。

安全与诚实性约束：
- 仅使用 Python 3.11+ 标准库，零第三方依赖，零 `shell=True`。
- 环境变量仅记录布尔存在性（`env_present`），绝不读取、保存或打印任何凭据原文。
- 状态仅限 `ready` / `partial` / `blocked_env`，仅反映本地前置条件，绝不输出已通过或已实测结论。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = "ftflow-acceptance-preflight/1"
GateStatus = Literal["ready", "partial", "blocked_env"]

GATE_IDS: tuple[str, ...] = (
    "m3_cloud_gpu",
    "m4a_xplat_external",
    "m5_engines_vlm",
    "v2_mcp_opd_autoresearch",
    "m4b_desktop_release",
)

PROBED_TOOLS: tuple[str, ...] = (
    "ssh", "ssh-keygen", "ftflow", "nvidia-smi", "docker", "podman", "compshare",
    "docling", "mineru", "llama-imatrix", "llama-quantize", "curl", "python3",
    "claude", "cursor", "cargo", "rustc", "pnpm", "node",
    "uv", "pkg-config", "xcodebuild", "signtool",
)
PROBED_MODULES: tuple[str, ...] = ("unsloth", "trl", "mlx_lm", "mlx_vlm", "vllm")
PROBED_ENV_KEYS: tuple[str, ...] = (
    "RUNPOD_API_KEY", "AUTODL_API_KEY", "VAST_API_KEY",
    "COMPSHARE_PUBLIC_KEY", "COMPSHARE_PRIVATE_KEY",
    "VLLM_ENDPOINT", "OPD_ENDPOINT", "SIGNPATH_API_TOKEN",
)
PREPARE_RUNTIME_REL = Path("desktop") / "scripts" / "prepare_python_runtime.py"
PROBE_TIMEOUT_S = 3
EXIT_OK = 0
EXIT_NOT_READY = 2


@dataclass(frozen=True)
class HostSnapshot:
    """只读宿主环境快照（严禁保存任何环境变量原文）。"""

    os_name: str
    machine: str
    python_version: str
    repo_root: str
    has_prepare_runtime: bool
    tools: dict[str, bool]
    modules: dict[str, bool]
    env_present: dict[str, bool]
    gpu_detected: bool
    webkit2gtk_present: bool


@dataclass(frozen=True)
class GateResult:
    """单项验收前置条件检查结果与执行命令计划。"""

    id: str
    title: str
    status: GateStatus
    present: tuple[str, ...]
    missing: tuple[str, ...]
    commands: tuple[str, ...]
    evidence_required: tuple[str, ...]
    docs: tuple[str, ...]


def _safe_probe_ok(argv: Sequence[str]) -> bool:
    try:
        done = subprocess.run(
            list(argv),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _probe_nvidia_gpu(has_nvidia_smi: bool) -> bool:
    if not has_nvidia_smi:
        return False
    return _safe_probe_ok(("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"))


def _probe_webkit2gtk(os_name: str, has_pkg_config: bool) -> bool:
    if os_name != "Linux" or not has_pkg_config:
        return False
    return _safe_probe_ok(("pkg-config", "--exists", "webkit2gtk-4.1"))


def collect_host_snapshot(repo_root: Path | None = None) -> HostSnapshot:
    """采集当前宿主机的只读前置条件快照（环境变量仅记录布尔存在性）。"""
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    os_name = platform.system()
    tools = {name: shutil.which(name) is not None for name in PROBED_TOOLS}
    modules = {name: _module_present(name) for name in PROBED_MODULES}
    env_present = {name: bool((os.environ.get(name) or "").strip()) for name in PROBED_ENV_KEYS}
    return HostSnapshot(
        os_name=os_name,
        machine=platform.machine(),
        python_version=platform.python_version(),
        repo_root=str(root),
        has_prepare_runtime=(root / PREPARE_RUNTIME_REL).is_file(),
        tools=tools,
        modules=modules,
        env_present=env_present,
        gpu_detected=_probe_nvidia_gpu(tools["nvidia-smi"]),
        webkit2gtk_present=_probe_webkit2gtk(os_name, tools["pkg-config"]),
    )


def _split_presence(checks: Sequence[tuple[str, bool]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(label for label, ok in checks if ok),
        tuple(label for label, ok in checks if not ok),
    )


def _has_tool(snap: HostSnapshot, name: str) -> bool:
    return snap.tools.get(name, False)


def _eval_m3_cloud_gpu(snap: HostSnapshot) -> GateResult:
    has_container = _has_tool(snap, "docker") or _has_tool(snap, "podman")
    has_cs_keys = snap.env_present.get("COMPSHARE_PUBLIC_KEY", False) and snap.env_present.get(
        "COMPSHARE_PRIVATE_KEY", False
    )
    checks = (
        ("tool:ssh", _has_tool(snap, "ssh")),
        ("tool:ssh-keygen", _has_tool(snap, "ssh-keygen")),
        ("tool:ftflow", _has_tool(snap, "ftflow")),
        ("gpu:nvidia-smi", snap.gpu_detected),
        ("container:docker_or_podman", has_container),
        ("tool:compshare", _has_tool(snap, "compshare")),
        ("env:COMPSHARE_KEYS", has_cs_keys),
    )
    present, missing = _split_presence(checks)
    base_ok = all(_has_tool(snap, k) for k in ("ssh", "ssh-keygen", "ftflow"))
    status: GateStatus = (
        "ready" if base_ok and snap.gpu_detected else ("partial" if base_ok else "blocked_env")
    )
    return GateResult(
        id="m3_cloud_gpu",
        title="M3-A/B/C 真实云卡 GPU 端到端闭环",
        status=status,
        present=present,
        missing=missing,
        commands=(
            "uv run ftflow target add <alias> --host <host> --user <user> --port <port>",
            "uv run ftflow target test <alias> --accept-new-host-key",
            "uv run ftflow target deploy <alias>",
            "uv run ftflow train <project> --target <alias>",
            "uv run ftflow model export <project> --format merged",
        ),
        evidence_required=(
            "AutoDL 与 Runpod 实测日志（managed_venv/Docker --gpus、cu118/121/124、遥测与导出）",
            "cmd.json 与 export_manifest.json 摘要（无真实密钥与私密地址）",
        ),
        docs=("docs/guide/remote-gpu-setup.md", "docs/guide/gates.md"),
    )


def _eval_m4a_xplat_external(snap: HostSnapshot) -> GateResult:
    keys = ("RUNPOD_API_KEY", "AUTODL_API_KEY", "VAST_API_KEY")
    any_key = any(snap.env_present.get(k, False) for k in keys)
    any_doc = _has_tool(snap, "docling") or _has_tool(snap, "mineru")
    has_ssh = _has_tool(snap, "ssh")
    checks = (
        ("os:windows_or_macos", snap.os_name in {"Windows", "Darwin"}),
        ("tool:ssh", has_ssh),
        ("tool:docling", _has_tool(snap, "docling")),
        ("tool:mineru", _has_tool(snap, "mineru")),
        *((f"env:{k}", snap.env_present.get(k, False)) for k in keys),
    )
    present, missing = _split_presence(checks)
    if snap.os_name == "Windows" and has_ssh and any_key and any_doc:
        status: GateStatus = "ready"
    elif has_ssh and (snap.os_name in {"Windows", "Darwin"} or any_key or any_doc):
        status = "partial"
    else:
        status = "blocked_env"
    return GateResult(
        id="m4a_xplat_external",
        title="M4-A 跨平台与外部集成真机核验",
        status=status,
        present=present,
        missing=missing,
        commands=(
            "uv run pytest tests/test_xplat_core.py tests/test_xplat_runtime.py tests/test_lock.py",
            "uv run pytest tests/test_cloud_providers.py tests/test_doc_ingest.py",
            "docling --version && mineru --version",
        ),
        evidence_required=(
            "GitHub Actions 三端 cross-platform CI 运行链接与日志",
            "Windows LockFileEx/icacls/SSH_ASKPASS、云商实盘 API 与 docling/mineru 冒烟输出",
        ),
        docs=("docs/guide/gates.md", ".github/workflows/ci.yml"),
    )


def _eval_m5_engines_vlm(snap: HostSnapshot) -> GateResult:
    mod = snap.modules.get
    is_mac_arm = snap.os_name == "Darwin" and snap.machine.lower() in {"arm64", "aarch64"}
    cuda_ok = snap.gpu_detected and mod("unsloth", False) and mod("trl", False)
    mlx_ok = is_mac_arm and mod("mlx_lm", False) and mod("mlx_vlm", False)
    has_im = _has_tool(snap, "llama-imatrix")
    has_q = _has_tool(snap, "llama-quantize")
    gguf_ok = has_im and has_q
    checks = (
        ("gpu:nvidia-smi", snap.gpu_detected),
        ("os:darwin_arm64", is_mac_arm),
        ("pkg:unsloth", mod("unsloth", False)),
        ("pkg:trl", mod("trl", False)),
        ("pkg:mlx_lm", mod("mlx_lm", False)),
        ("pkg:mlx_vlm", mod("mlx_vlm", False)),
        ("tool:llama-imatrix", has_im),
        ("tool:llama-quantize", has_q),
    )
    present, missing = _split_presence(checks)
    any_pkg = any(mod(k, False) for k in ("unsloth", "trl", "mlx_lm", "mlx_vlm"))
    any_m5 = snap.gpu_detected or is_mac_arm or has_im or has_q or any_pkg
    status: GateStatus = (
        "ready" if (cuda_ok or mlx_ok) and gguf_ok else ("partial" if any_m5 else "blocked_env")
    )
    return GateResult(
        id="m5_engines_vlm",
        title="M5 多引擎与 VLM 真机核验",
        status=status,
        present=present,
        missing=missing,
        commands=(
            "uv run pytest tests/test_vlm_imatrix_export.py tests/test_m5_toolcall_and_selector.py",
            "uv run ftflow model export <project> --format gguf --quant q4_k_m --dry-run",
            "llama-imatrix --help && llama-quantize --help",
        ),
        evidence_required=(
            "CUDA 目标机 unsloth_trl（DAPO/FP8/NVFP4/QAT）实测日志与硬件型号",
            "Apple Silicon mlx-lm/mlx-vlm fuse 及 llama-imatrix / mmproj 双文件 GGUF 校验输出",
        ),
        docs=("docs/guide/local-training-smoke.md", "docs/guide/gates.md"),
    )


def _eval_v2_mcp_opd_autoresearch(snap: HostSnapshot) -> GateResult:
    has_http = _has_tool(snap, "curl") or _has_tool(snap, "python3")
    local_mcp_ok = _has_tool(snap, "ftflow") and has_http
    opd_ok = (
        snap.modules.get("vllm", False)
        or snap.env_present.get("VLLM_ENDPOINT", False)
        or snap.env_present.get("OPD_ENDPOINT", False)
    )
    client_ok = _has_tool(snap, "claude") or _has_tool(snap, "cursor")
    checks = (
        ("tool:ftflow", _has_tool(snap, "ftflow")),
        ("tool:curl_or_python3", has_http),
        ("pkg:vllm", snap.modules.get("vllm", False)),
        ("env:VLLM_ENDPOINT", snap.env_present.get("VLLM_ENDPOINT", False)),
        ("env:OPD_ENDPOINT", snap.env_present.get("OPD_ENDPOINT", False)),
        ("gpu:nvidia-smi", snap.gpu_detected),
        ("tool:claude", _has_tool(snap, "claude")),
        ("tool:cursor", _has_tool(snap, "cursor")),
    )
    present, missing = _split_presence(checks)
    if local_mcp_ok and opd_ok and snap.gpu_detected and client_ok:
        status: GateStatus = "ready"
    else:
        status = "partial" if local_mcp_ok else "blocked_env"
    return GateResult(
        id="v2_mcp_opd_autoresearch",
        title="v2.0 实盘与外部客户端核验",
        status=status,
        present=present,
        missing=missing,
        commands=(
            "uv run pytest tests/test_mcp_server.py tests/test_autoresearch.py",
            "uv run ftflow web --host 127.0.0.1 --port 8765",
            "curl -fsS -X POST http://127.0.0.1:8765/mcp -H 'Content-Type: application/json' "
            "-d '{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}'",
        ),
        evidence_required=(
            "真实 Claude Code / Cursor 接入精简 /mcp 的 9 工具联调日志",
            "GPU 目标机 vLLM OPD 前缀 logprobs 与过夜 Safe-AutoResearch 会话报告",
        ),
        docs=("docs/guide/gates.md", "docs/guide/remote-gpu-setup.md"),
    )


def _desktop_os_dep(snap: HostSnapshot) -> tuple[str, bool]:
    if snap.os_name == "Linux":
        ok = _has_tool(snap, "pkg-config") and snap.webkit2gtk_present
        return "sys:pkg-config+webkit2gtk-4.1", ok
    if snap.os_name == "Darwin":
        return "tool:xcodebuild", _has_tool(snap, "xcodebuild")
    if snap.os_name == "Windows":
        ok = _has_tool(snap, "signtool") or snap.env_present.get("SIGNPATH_API_TOKEN", False)
        return "sign:signtool_or_SIGNPATH_API_TOKEN", ok
    return "os:supported_desktop_target", False


def _eval_m4b_desktop_release(snap: HostSnapshot) -> GateResult:
    required_tools = ("cargo", "rustc", "pnpm", "node", "uv")
    common_ok = snap.has_prepare_runtime and all(_has_tool(snap, k) for k in required_tools)
    os_dep_label, os_dep_ok = _desktop_os_dep(snap)
    checks = (
        ("file:prepare_python_runtime.py", snap.has_prepare_runtime),
        *((f"tool:{k}", _has_tool(snap, k)) for k in required_tools),
        (os_dep_label, os_dep_ok),
    )
    present, missing = _split_presence(checks)
    any_tool = snap.has_prepare_runtime and any(_has_tool(snap, k) for k in required_tools)
    status: GateStatus = (
        "ready" if common_ok and os_dep_ok else ("partial" if any_tool else "blocked_env")
    )
    core_manifest = "desktop/crates/ftflow-desktop-core/Cargo.toml"
    return GateResult(
        id="m4b_desktop_release",
        title="M4-B 桌面壳三端打包与签名",
        status=status,
        present=present,
        missing=missing,
        commands=(
            f"RUSTFLAGS='-D warnings' cargo test --locked --manifest-path {core_manifest}",
            "uv run python desktop/scripts/prepare_python_runtime.py --dry-run",
            "gh workflow run desktop-release.yml",
        ),
        evidence_required=(
            "三端 desktop-release.yml 打包运行链接、SHA-256 清单与 SignPath 签名烟雾日志",
            "macOS/Windows/Linux 安装启动后托管 Web 控制面且退出不中断训练任务（R1）的截图/日志",
        ),
        docs=(".github/workflows/desktop-release.yml", "docs/guide/gates.md"),
    )


def evaluate_gates(snapshot: HostSnapshot, gate_ids: tuple[str, ...]) -> list[GateResult]:
    """按给定 ID 列表纯函数计算前置条件结果。"""
    evaluators = {
        "m3_cloud_gpu": _eval_m3_cloud_gpu,
        "m4a_xplat_external": _eval_m4a_xplat_external,
        "m5_engines_vlm": _eval_m5_engines_vlm,
        "v2_mcp_opd_autoresearch": _eval_v2_mcp_opd_autoresearch,
        "m4b_desktop_release": _eval_m4b_desktop_release,
    }
    return [evaluators[gid](snapshot) for gid in gate_ids]


def _parse_gate_ids(raw_values: Sequence[str]) -> tuple[str, ...]:
    if not raw_values:
        return GATE_IDS
    selected: list[str] = []
    for raw in raw_values:
        for item in raw.split(","):
            token = item.strip()
            if not token:
                continue
            if token == "all":
                return GATE_IDS
            if token not in GATE_IDS:
                raise ValueError(f"未知验收门槛 ID：{token!r}（可选：all, {', '.join(GATE_IDS)}）")
            if token not in selected:
                selected.append(token)
    if not selected:
        raise ValueError("至少需要指定一个有效的 --gate ID")
    return tuple(selected)


def _build_payload(snapshot: HostSnapshot, results: Sequence[GateResult]) -> dict[str, Any]:
    counts = {"ready": 0, "partial": 0, "blocked_env": 0}
    for item in results:
        counts[item.status] += 1
    return {
        "schema_version": SCHEMA_VERSION,
        "host": asdict(snapshot),
        "gates": [asdict(item) for item in results],
        "summary": {
            "total": len(results),
            **counts,
            "all_ready": counts["ready"] == len(results),
            "note": "仅检查本地前置条件与命令计划；不等同真机或三端发布验收完成。",
        },
    }


def _format_text(payload: dict[str, Any]) -> str:
    host = payload["host"]
    summary = payload["summary"]
    counts = (
        f"ready={summary['ready']} partial={summary['partial']} "
        f"blocked_env={summary['blocked_env']} / total={summary['total']}"
    )
    lines = [
        f"ftflow 验收前置检查（{payload['schema_version']}）",
        f"宿主：{host['os_name']} {host['machine']} · Python {host['python_version']}",
        f"汇总：{counts}",
        f"说明：{summary['note']}",
    ]
    for gate in payload["gates"]:
        missing_text = ", ".join(gate["missing"]) if gate["missing"] else "无"
        lines.extend([
            "",
            f"[{gate['status']}] {gate['id']} — {gate['title']}",
            f"  缺失：{missing_text}",
            f"  文档：{', '.join(gate['docs'])}",
            *(f"  $ {cmd}" for cmd in gate["commands"]),
        ])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGENTS.md §1.3 验收前置检查（只读）")
    parser.add_argument("--gate", action="append", default=[], help="门槛 ID（默认 all）")
    parser.add_argument("--json", action="store_true", dest="as_json", help="输出 JSON")
    parser.add_argument("--strict", action="store_true", help="非全部 ready 时退出 2")
    args = parser.parse_args(argv)
    try:
        gate_ids = _parse_gate_ids(args.gate)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_NOT_READY
    snapshot = collect_host_snapshot()
    payload = _build_payload(snapshot, evaluate_gates(snapshot, gate_ids))
    if args.as_json:
        out = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    else:
        out = _format_text(payload)
    sys.stdout.write(out)
    return EXIT_NOT_READY if args.strict and not payload["summary"]["all_ready"] else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
