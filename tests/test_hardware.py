"""硬件画像：采集分支（cuda/mps/cpu）、缓存 24h 过期、指纹 stale 与远端采集解析。"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ftflow.core import hardware
from ftflow.core.errors import FtwError
from ftflow.deploy import remote

QUERY_LINE = "NVIDIA GeForce RTX 4070 Ti, 12282, 615.71.09, 8.9"
BANNER = "| NVIDIA-SMI 615.71.09  Driver Version: 615.71.09 | CUDA Version: 13.0 |"


def fake_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
             query_lines: list[str] | None = None, driver: str = "615.71.09") -> None:
    """把假 nvidia-smi 放进 PATH：query 调用回 CSV，横幅调用回 CUDA 版本。

    driver 变体同时替换 CSV 与横幅里的版本号：指纹比对两条路都要变。
    """
    lines = query_lines if query_lines is not None else [QUERY_LINE]
    body = 'case "$1" in\n  *query-gpu*)\n'
    for line in lines:
        body += f"    printf '%s\\n' '{line.replace('615.71.09', driver)}'\n"
    body += "    ;;\n  *)\n"
    banner = BANNER.replace("615.71.09", driver)
    body += f"    printf '%s\\n' '{banner}'\n"
    body += "    ;;\nesac\n"
    path = tmp_path / "nvidia-smi"
    path.write_text(f"#!/bin/sh\n{body}", encoding="utf-8")
    path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', '')}")


def no_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PATH 只剩一个空目录：确保没有任何 nvidia-smi（含测试自己造的假脚本）。"""
    empty = tmp_path / "empty-path"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(empty))


def test_collect_local_cuda_parses_query(tmp_path, monkeypatch) -> None:
    fake_smi(tmp_path, monkeypatch)
    profile = hardware.collect_local()
    assert profile.accelerator == "cuda"
    assert profile.gpu_name == "NVIDIA GeForce RTX 4070 Ti"
    assert profile.vram_total_mib == 12282
    assert profile.driver_version == "615.71.09"
    assert profile.compute_capability == 8.9
    assert profile.cuda_version == "13.0"
    assert profile.gpu_count == 1
    assert profile.bf16_supported is True  # CC 8.9 ≥ 8.0（R3）
    assert profile.stale is False
    assert profile.collected_at


def test_collect_local_counts_gpus(tmp_path, monkeypatch) -> None:
    """多卡时 gpu_count 取行数，字段取第一张卡。"""
    fake_smi(tmp_path, monkeypatch, query_lines=[
        QUERY_LINE,
        "NVIDIA GeForce RTX 4070 Ti, 12282, 615.71.09, 8.9",
    ])
    profile = hardware.collect_local()
    assert profile.gpu_count == 2
    assert profile.vram_total_mib == 12282


def test_collect_local_mps_on_apple_silicon(tmp_path, monkeypatch) -> None:
    """没有 nvidia-smi 的 Apple Silicon → mps：vram 恒 None，bf16 推断为支持。"""
    no_smi(tmp_path, monkeypatch)
    monkeypatch.setattr(hardware, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(hardware, "_probe_torch_accelerator", lambda: None)
    profile = hardware.collect_local()
    assert profile.accelerator == "mps"
    assert profile.vram_total_mib is None
    assert profile.compute_capability is None
    assert profile.bf16_supported is True
    if profile.memory_gb is not None:
        assert profile.memory_gb > 0


def test_collect_local_mps_via_torch_probe(tmp_path, monkeypatch) -> None:
    """torch 探测答 mps 就按 mps（不依赖平台推断）。"""
    no_smi(tmp_path, monkeypatch)
    monkeypatch.setattr(hardware, "_probe_torch_accelerator", lambda: "mps")
    assert hardware.collect_local().accelerator == "mps"


def test_collect_local_cpu_when_nothing_answers(tmp_path, monkeypatch) -> None:
    """torch 说没有、又不是 Apple Silicon → cpu，bf16 不标支持。"""
    no_smi(tmp_path, monkeypatch)
    monkeypatch.setattr(hardware, "_probe_torch_accelerator", lambda: "none")
    monkeypatch.setattr(hardware, "_is_apple_silicon", lambda: False)
    profile = hardware.collect_local()
    assert profile.accelerator == "cpu"
    assert profile.bf16_supported is False
    assert profile.gpu_count == 0


def test_collect_local_cuda_via_torch_without_smi(tmp_path, monkeypatch) -> None:
    """torch 认得 CUDA 但问不到容量：cuda 画像带 stale，选型器据此标「无法筛查」。"""
    no_smi(tmp_path, monkeypatch)
    monkeypatch.setattr(hardware, "_probe_torch_accelerator", lambda: "cuda")
    profile = hardware.collect_local()
    assert profile.accelerator == "cuda"
    assert profile.vram_total_mib is None
    assert profile.stale is True


def test_profile_uses_cache_within_ttl(tmp_path, monkeypatch) -> None:
    """缓存新鲜就直接回：nvidia-smi 没了也拿到 cuda 画像。"""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    fake_smi(tmp_path, monkeypatch)
    assert hardware.profile().accelerator == "cuda"
    assert (home / ".ftflow" / "hardware" / "local.json").is_file()
    no_smi(tmp_path, monkeypatch)
    monkeypatch.setattr(hardware, "_probe_torch_accelerator", lambda: "none")
    monkeypatch.setattr(hardware, "_is_apple_silicon", lambda: True)
    assert hardware.profile().accelerator == "cuda"  # 缓存命中


def test_profile_recollects_after_24h(tmp_path, monkeypatch) -> None:
    """collected_at 超 24h → 重采并覆盖缓存。"""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    fake_smi(tmp_path, monkeypatch)
    hardware.profile()
    cache = home / ".ftflow" / "hardware" / "local.json"
    payload = json.loads(cache.read_text(encoding="utf-8"))
    payload["collected_at"] = hardware.expired_after(25)
    cache.write_text(json.dumps(payload), encoding="utf-8")
    no_smi(tmp_path, monkeypatch)
    monkeypatch.setattr(hardware, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(hardware, "_probe_torch_accelerator", lambda: None)
    fresh = hardware.profile()
    assert fresh.accelerator == "mps"  # 真的重采了
    assert json.loads(cache.read_text(encoding="utf-8"))["accelerator"] == "mps"


def test_profile_marks_stale_when_fingerprint_changes(tmp_path, monkeypatch) -> None:
    """重采后 (gpu_name, driver, vram) 指纹变了 → 新画像标 stale（警告不阻断）。"""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    fake_smi(tmp_path, monkeypatch)
    assert hardware.profile().stale is False
    fake_smi(tmp_path, monkeypatch, driver="620.00.00")
    changed = hardware.profile(refresh=True)
    assert changed.accelerator == "cuda"
    assert changed.driver_version == "620.00.00"
    assert changed.stale is True


def test_cache_path_rejects_bad_target() -> None:
    """target 进文件名，路径穿越直接拒（AGENTS §2.4 #4）。"""
    with pytest.raises(FtwError):
        hardware.cache_path("../evil")


def test_profile_requires_root_for_remote() -> None:
    with pytest.raises(FtwError):
        hardware.profile("remote-box", root=None)


def test_collect_remote_parses_probe_output(tmp_path, monkeypatch) -> None:
    """远端脚本输出 → 字段解析；磁盘按 KB 折算 GB，内存按 MB 折算 GB。"""
    output = ("/usr/bin/nvidia-smi|NVIDIA GeForce RTX 4070 Ti, 12282, 615.71.09, 8.9"
              "|1|13.0|2095104|x86_64|262144")
    monkeypatch.setattr(hardware, "_remote_script_output", lambda root, alias, script: output)
    profile = hardware.collect_remote("box", tmp_path)
    assert profile.target == "box"
    assert profile.accelerator == "cuda"
    assert profile.vram_total_mib == 12282
    assert profile.compute_capability == 8.9
    assert profile.cuda_version == "13.0"
    assert profile.gpu_count == 1
    assert profile.disk_free_gb == 1
    assert profile.memory_gb == 256
    assert profile.arch == "x86_64"
    assert profile.stale is False


def test_collect_remote_without_gpu_is_cpu(tmp_path, monkeypatch) -> None:
    """远端没有 nvidia-smi：cpu 画像（确定没有，不算 stale；内存/磁盘仍可用）。"""
    output = "none|none|0||2095104|x86_64|262144"  # 7 段：smi 路径 none + 空查询
    monkeypatch.setattr(hardware, "_remote_script_output", lambda root, alias, script: output)
    profile = hardware.collect_remote("box", tmp_path)
    assert profile.accelerator == "cpu"
    assert profile.gpu_name is None
    assert profile.bf16_supported is False
    assert profile.memory_gb == 256
    assert profile.disk_free_gb == 1
    assert profile.stale is False


def test_collect_remote_smi_present_but_dead_is_stale(tmp_path, monkeypatch) -> None:
    """nvidia-smi 在但查询空（驱动坏）：工具在、数据缺 → 必须标 stale。"""
    output = "/usr/bin/nvidia-smi||0||2095104|x86_64|262144"  # smi 在，查询空
    monkeypatch.setattr(hardware, "_remote_script_output", lambda root, alias, script: output)
    profile = hardware.collect_remote("box", tmp_path)
    assert profile.accelerator == "cpu"
    assert profile.vram_total_mib is None
    assert profile.stale is True


def test_collect_remote_degrades_on_ssh_failure(tmp_path, monkeypatch) -> None:
    """连不上：给「全缺 + stale」画像，不给半个假数字。"""

    def boom(root: Path, alias: str, script: str) -> str:
        raise FtwError("连不上", code=13)

    monkeypatch.setattr(hardware, "_remote_script_output", boom)
    profile = hardware.collect_remote("box", tmp_path)
    assert profile.accelerator == "cpu"
    assert profile.vram_total_mib is None
    assert profile.stale is True


def test_hardware_module_has_zero_deploy_imports() -> None:
    """ARCH-01：core/hardware.py 不得反向 import ftflow.deploy。"""
    source = Path(hardware.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("ftflow.deploy")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith("ftflow.deploy")


def test_collect_remote_supports_explicit_runner_injection(tmp_path: Path) -> None:
    """ARCH-01：collect_remote 可通过 runner 参数显式注入远端脚本执行器。"""
    output = (
        "/usr/bin/nvidia-smi|NVIDIA RTX 4090, 24576, 550.54, 8.9"
        "|2|12.4|4194304|x86_64|131072"
    )
    called: list[tuple[Path, str]] = []

    def fake_runner(root: Path, alias: str, script: str) -> str:
        called.append((root, alias))
        assert script == hardware.HARDWARE_SCRIPT
        return output

    profile = hardware.collect_remote("lab", tmp_path, runner=fake_runner)
    assert called == [(tmp_path, "lab")]
    assert profile.accelerator == "cuda"
    assert profile.gpu_name == "NVIDIA RTX 4090"
    assert profile.gpu_count == 2
    assert profile.vram_total_mib == 24576
    assert profile.stale is False


def test_collect_remote_uses_registered_remote_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ARCH-01：deploy.remote 自动向 core.hardware 注册基于 run_ssh 的执行器。"""
    output = (
        "/usr/bin/nvidia-smi|NVIDIA L4, 24576, 550.54, 8.9"
        "|1|12.4|4194304|x86_64|65536"
    )
    seen: list[str] = []

    def fake_run_ssh(root: Path, alias: str, script: str, *, timeout: int = 20) -> SimpleNamespace:
        seen.append(alias)
        return SimpleNamespace(returncode=0, stdout=output, stderr="")

    monkeypatch.setattr(remote, "run_ssh", fake_run_ssh)
    hardware.register_remote_runner(remote._hardware_remote_runner)
    profile = hardware.collect_remote("lab", tmp_path)
    assert seen == ["lab"]
    assert profile.accelerator == "cuda"
    assert profile.gpu_name == "NVIDIA L4"
    assert profile.stale is False
