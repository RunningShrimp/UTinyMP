"""纯领域 runtime_plan 单测：CUDA 选型、执行计划决策、本机探测与分层约束。"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ftflow.core import hardware, runtime_plan
from ftflow.core.errors import EXIT_NO_RUNTIME, EXIT_PREFLIGHT, FtwError
from ftflow.core.runtime_plan import (
    DEFAULT_GPU_IMAGE,
    DEFAULT_RUNTIME_IMAGE,
    MANAGED_VENV_RELATIVE_PYTHON,
    PlanOptions,
    TargetEnvironment,
    build_args_from_wheel,
    collect_local_environment,
    decide_execution_plan,
    parse_cuda_version,
    select_cuda_wheel,
)


def _linux_env(**overrides: Any) -> TargetEnvironment:
    base: dict[str, Any] = {
        "os_name": "Linux",
        "arch": "x86_64",
        "accelerator": "cuda",
        "cuda_max_version": "12.4",
        "compute_capability": 8.9,
        "python_executable": "/usr/bin/python3",
    }
    base.update(overrides)
    return TargetEnvironment(**base)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("13.4", (13, 4)),
        ("12.4", (12, 4)),
        (" 12.1 ", (12, 1)),
        ("12.4.1", (12, 4)),
        (None, None),
        ("", None),
        ("   ", None),
        ("12", None),
        ("abc", None),
        ("12.x", None),
        ("CUDA 12.4", None),
        ("12.4rc1", None),
        (True, None),
        (False, None),
        ("١٢.٤", None),
    ],
)
def test_parse_cuda_version(raw: Any, expected: tuple[int, int] | None) -> None:
    assert parse_cuda_version(raw) == expected


@pytest.mark.parametrize(
    ("cuda_max", "expected_tag", "expected_torch", "expected_index"),
    [
        ("13.4", "cu130", "2.15.0", ""),
        ("13.0", "cu130", "2.15.0", ""),
        ("12.8", "cu124", "2.6.0", "https://download.pytorch.org/whl/cu124"),
        ("12.4", "cu124", "2.6.0", "https://download.pytorch.org/whl/cu124"),
        ("12.2", "cu121", "2.5.1", "https://download.pytorch.org/whl/cu121"),
        ("12.1", "cu121", "2.5.1", "https://download.pytorch.org/whl/cu121"),
        ("12.0", "cu118", "2.5.1", "https://download.pytorch.org/whl/cu118"),
        ("11.8", "cu118", "2.5.1", "https://download.pytorch.org/whl/cu118"),
    ],
)
def test_select_cuda_wheel_buckets(
    cuda_max: str,
    expected_tag: str,
    expected_torch: str,
    expected_index: str,
) -> None:
    wheel = select_cuda_wheel(cuda_max, compute_capability=8.9)
    assert wheel is not None
    assert wheel.cuda_tag == expected_tag
    assert wheel.torch_version == expected_torch
    assert wheel.torch_index_url == expected_index
    assert wheel.install_flash_attn is False
    assert wheel.attention_backend == "sdpa"


def test_select_cuda_wheel_rejects_below_min() -> None:
    assert EXIT_PREFLIGHT == 10
    with pytest.raises(FtwError) as exc:
        select_cuda_wheel("11.7", compute_capability=8.9)
    assert exc.value.code == EXIT_PREFLIGHT


@pytest.mark.parametrize(
    ("cuda_max", "accelerator"),
    [
        (None, "cuda"),
        ("", "cuda"),
        ("not-a-version", "cuda"),
        ("12.4", "cpu"),
        ("12.4", "mps"),
        ("11.7", "cpu"),
        ("11.7", "mps"),
    ],
)
def test_select_cuda_wheel_safe_none(cuda_max: str | None, accelerator: str) -> None:
    assert select_cuda_wheel(cuda_max, accelerator=accelerator) is None


@pytest.mark.parametrize(
    ("cc", "allow_flash", "expected_install", "expected_backend"),
    [
        (7.5, True, False, "sdpa"),
        (8.0, True, True, "flash_attn"),
        (8.9, True, True, "flash_attn"),
        (None, True, False, "sdpa"),
        (8.9, False, False, "sdpa"),
    ],
)
def test_select_cuda_wheel_flash_attn_gate(
    cc: float | None,
    allow_flash: bool,
    expected_install: bool,
    expected_backend: str,
) -> None:
    wheel = select_cuda_wheel("12.4", cc, allow_flash_attn=allow_flash)
    assert wheel is not None
    assert wheel.install_flash_attn is expected_install
    assert wheel.attention_backend == expected_backend


def test_build_args_from_wheel() -> None:
    assert build_args_from_wheel(None) == {}
    sdpa_wheel = select_cuda_wheel("12.4", 7.5, allow_flash_attn=True)
    assert build_args_from_wheel(sdpa_wheel) == {
        "TORCH_VERSION": "2.6.0",
        "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu124",
        "INSTALL_FLASH_ATTN": "0",
    }
    fa_wheel = select_cuda_wheel("13.0", 8.0, allow_flash_attn=True)
    assert build_args_from_wheel(fa_wheel) == {
        "TORCH_VERSION": "2.15.0",
        "TORCH_INDEX_URL": "",
        "INSTALL_FLASH_ATTN": "1",
    }


def test_plan_preferred_engine_working() -> None:
    env = _linux_env(podman_available=True, podman_working=True, docker_working=True)
    plan = decide_execution_plan(env, PlanOptions(preferred_engine="podman"))
    assert plan.mode == "container"
    assert plan.engine == "podman"
    assert plan.image == DEFAULT_GPU_IMAGE
    assert plan.fallback_used is False
    assert plan.cuda_wheel is not None
    assert plan.cuda_wheel.cuda_tag == "cu124"
    assert plan.build_args["TORCH_VERSION"] == "2.6.0"

    docker_plan = decide_execution_plan(env, PlanOptions(preferred_engine="docker"))
    assert docker_plan.engine == "docker"
    assert docker_plan.fallback_used is False


def test_plan_fallback_when_preferred_unavailable() -> None:
    env = _linux_env(
        podman_available=True,
        podman_working=False,
        docker_available=True,
        docker_working=True,
    )
    plan = decide_execution_plan(env, PlanOptions(preferred_engine="podman"))
    assert plan.mode == "container"
    assert plan.engine == "docker"
    assert plan.fallback_used is True
    assert any("回退" in reason for reason in plan.reasons)


def test_plan_installed_only_does_not_pick_container() -> None:
    env = _linux_env(
        podman_available=True,
        podman_working=False,
        docker_available=True,
        docker_working=False,
    )
    plan = decide_execution_plan(env)
    assert plan.mode == "managed_venv"
    assert plan.engine is None
    assert plan.needs_venv_bootstrap is True
    assert any("守护进程不可用" in reason for reason in plan.reasons)


def test_plan_in_container_bootstrap() -> None:
    env = _linux_env(in_container_instance=True)
    plan = decide_execution_plan(env)
    assert plan.mode == "managed_venv"
    assert plan.needs_venv_bootstrap is True
    assert plan.python_executable == MANAGED_VENV_RELATIVE_PYTHON
    assert plan.cuda_wheel is not None
    assert any("容器实例" in reason for reason in plan.reasons)


def test_plan_in_container_reuses_compatible_preinstalled() -> None:
    env = _linux_env(
        in_container_instance=True,
        engine_cli_present=True,
        torch_version="2.5.1",
        torch_cuda_version="12.1",
        cuda_max_version="12.4",
    )
    plan = decide_execution_plan(env)
    assert plan.mode == "managed_venv"
    assert plan.needs_venv_bootstrap is False
    assert plan.python_executable == "/usr/bin/python3"


def test_plan_in_container_incompatible_torch_cuda_triggers_bootstrap() -> None:
    too_new = _linux_env(
        in_container_instance=True,
        engine_cli_present=True,
        torch_version="2.6.0",
        torch_cuda_version="12.8",
        cuda_max_version="12.4",
    )
    plan_new = decide_execution_plan(too_new)
    assert plan_new.mode == "managed_venv"
    assert plan_new.needs_venv_bootstrap is True
    assert plan_new.python_executable == MANAGED_VENV_RELATIVE_PYTHON

    too_old = _linux_env(
        in_container_instance=True,
        engine_cli_present=True,
        torch_version="2.0.0",
        torch_cuda_version="11.7",
        cuda_max_version="12.4",
    )
    plan_old = decide_execution_plan(too_old)
    assert plan_old.mode == "managed_venv"
    assert plan_old.needs_venv_bootstrap is True

    missing_cuda = _linux_env(
        in_container_instance=True,
        engine_cli_present=True,
        torch_version="2.5.1",
        torch_cuda_version=None,
        cuda_max_version="12.4",
    )
    plan_cpu_torch = decide_execution_plan(missing_cuda)
    assert plan_cpu_torch.mode == "managed_venv"
    assert plan_cpu_torch.needs_venv_bootstrap is True
    assert plan_cpu_torch.python_executable == MANAGED_VENV_RELATIVE_PYTHON


def test_plan_in_container_preinstalled_without_python_triggers_bootstrap() -> None:
    gpu_env = _linux_env(
        in_container_instance=True,
        engine_cli_present=True,
        torch_version="2.5.1",
        torch_cuda_version="12.1",
        cuda_max_version="12.4",
        python_executable=None,
    )
    gpu_plan = decide_execution_plan(gpu_env)
    assert gpu_plan.mode == "managed_venv"
    assert gpu_plan.needs_venv_bootstrap is True
    assert gpu_plan.python_executable == MANAGED_VENV_RELATIVE_PYTHON
    assert any("Python" in reason for reason in gpu_plan.reasons)

    cpu_env = gpu_env.model_copy(
        update={"accelerator": "cpu", "cuda_max_version": None, "torch_cuda_version": None}
    )
    cpu_plan = decide_execution_plan(cpu_env)
    assert cpu_plan.mode == "managed_venv"
    assert cpu_plan.needs_venv_bootstrap is True
    assert cpu_plan.python_executable == MANAGED_VENV_RELATIVE_PYTHON

    both_env = gpu_env.model_copy(update={"torch_cuda_version": "12.8"})
    both_plan = decide_execution_plan(both_env)
    assert both_plan.mode == "managed_venv"
    assert both_plan.needs_venv_bootstrap is True
    assert any("torch CUDA" in reason for reason in both_plan.reasons)
    assert any("Python" in reason for reason in both_plan.reasons)


def test_plan_in_container_reuses_existing_managed_venv() -> None:
    venv_py = "/home/user/.ftflow/venv/bin/python"
    env = _linux_env(
        in_container_instance=True,
        engine_cli_present=True,
        torch_version="2.6.0",
        torch_cuda_version="12.8",
        cuda_max_version="12.4",
        managed_venv_exists=True,
        managed_venv_python=venv_py,
    )
    plan = decide_execution_plan(env)
    assert plan.mode == "managed_venv"
    assert plan.needs_venv_bootstrap is False
    assert plan.python_executable == venv_py


def test_plan_in_container_cpu_only() -> None:
    env = _linux_env(
        in_container_instance=True,
        accelerator="cpu",
        cuda_max_version=None,
        compute_capability=None,
    )
    plan = decide_execution_plan(env)
    assert plan.mode == "managed_venv"
    assert plan.cuda_wheel is None
    assert plan.needs_venv_bootstrap is True

    preinstalled_cpu = env.model_copy(
        update={"engine_cli_present": True, "torch_version": "2.5.1"}
    )
    reused = decide_execution_plan(preinstalled_cpu)
    assert reused.mode == "managed_venv"
    assert reused.cuda_wheel is None
    assert reused.needs_venv_bootstrap is False
    assert reused.python_executable == "/usr/bin/python3"


@pytest.mark.parametrize(
    ("os_name", "accelerator"),
    [("Darwin", "mps"), ("Darwin", "cpu"), ("Linux", "mps")],
)
def test_plan_macos_or_mps_uses_host(os_name: str, accelerator: str) -> None:
    env = _linux_env(
        os_name=os_name,
        accelerator=accelerator,
        cuda_max_version=None,
        podman_working=True,
    )
    plan = decide_execution_plan(env)
    assert plan.mode == "host"
    assert plan.engine is None
    assert plan.python_executable == "/usr/bin/python3"


def test_plan_explicit_host_mode() -> None:
    env = _linux_env(podman_working=True, docker_working=True)
    plan = decide_execution_plan(env, PlanOptions(requested_mode="host"))
    assert plan.mode == "host"
    assert plan.python_executable == "/usr/bin/python3"
    assert plan.cuda_wheel is not None
    assert plan.cuda_wheel.cuda_tag == "cu124"


def test_plan_explicit_host_mode_rejects_low_cuda() -> None:
    env = _linux_env(cuda_max_version="11.7")
    with pytest.raises(FtwError) as exc:
        decide_execution_plan(env, PlanOptions(requested_mode="host"))
    assert exc.value.code == EXIT_PREFLIGHT


def test_plan_explicit_container_mode_raises_without_daemon() -> None:
    assert EXIT_NO_RUNTIME == 16
    env = _linux_env(podman_available=True, podman_working=False)
    with pytest.raises(FtwError) as exc:
        decide_execution_plan(env, PlanOptions(requested_mode="container"))
    assert exc.value.code == EXIT_NO_RUNTIME


def test_plan_explicit_container_custom_image_and_cpu_default() -> None:
    env = _linux_env(docker_working=True)
    cpu_plan = decide_execution_plan(
        env, PlanOptions(requested_mode="container", preferred_engine="podman", gpu="none")
    )
    assert cpu_plan.mode == "container"
    assert cpu_plan.engine == "docker"
    assert cpu_plan.fallback_used is True
    assert cpu_plan.image == DEFAULT_RUNTIME_IMAGE
    assert cpu_plan.cuda_wheel is None
    assert cpu_plan.build_args == {}

    custom = decide_execution_plan(
        env, PlanOptions(requested_mode="container", image="custom/train:1")
    )
    assert custom.image == "custom/train:1"


def test_collect_local_missing_binaries_and_torch_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = hardware.HardwareProfile(
        target="local",
        accelerator="cuda",
        gpu_name="RTX Test",
        gpu_count=1,
        compute_capability=8.9,
        driver_version="550.54",
        cuda_version="12.4",
        disk_free_gb=120,
        arch="x86_64",
    )
    monkeypatch.setattr(hardware, "collect_local", lambda: hw)
    monkeypatch.setattr(runtime_plan.shutil, "which", lambda _name: None)
    monkeypatch.setattr(runtime_plan, "DOCKERENV_PATH", tmp_path / "missing-dockerenv")
    monkeypatch.setattr(runtime_plan, "CONTAINERENV_PATH", tmp_path / "missing-containerenv")
    monkeypatch.setenv("HOME", str(tmp_path))

    def _fail_torch(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args[0], returncode=1, stdout="", stderr="no module")

    monkeypatch.setattr(runtime_plan.subprocess, "run", _fail_torch)
    env = collect_local_environment()
    assert env.source == "local"
    assert env.accelerator == "cuda"
    assert env.cuda_max_version == "12.4"
    assert env.driver_version == "550.54"
    assert env.gpu_name == "RTX Test"
    assert env.gpu_count == 1
    assert env.compute_capability == 8.9
    assert env.disk_free_gb == 120
    assert env.podman_available is False
    assert env.podman_working is False
    assert env.docker_available is False
    assert env.docker_working is False
    assert env.in_container_instance is False
    assert env.torch_version is None
    assert env.torch_cuda_version is None
    assert env.managed_venv_exists is False
    assert env.managed_venv_python is None
    assert env.engine_cli_present is False
    if hasattr(runtime_plan.os, "getuid") and hasattr(runtime_plan.os, "getgid"):
        assert env.uid_gid == f"{runtime_plan.os.getuid()}:{runtime_plan.os.getgid()}"


def test_collect_local_timeout_dockerenv_torch_and_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dockerenv = tmp_path / ".dockerenv"
    dockerenv.write_text("", encoding="utf-8")
    venv_py = tmp_path / MANAGED_VENV_RELATIVE_PYTHON
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FTFLOW_TRAIN_BINARY", "fake-train-cli")
    monkeypatch.setattr(runtime_plan, "DOCKERENV_PATH", dockerenv)
    monkeypatch.setattr(runtime_plan, "CONTAINERENV_PATH", tmp_path / "missing-containerenv")
    monkeypatch.setattr(
        hardware, "collect_local", lambda: (_ for _ in ()).throw(RuntimeError("probe boom"))
    )
    bins = {"docker": "/usr/bin/docker", "fake-train-cli": "/usr/bin/fake-train-cli"}
    monkeypatch.setattr(runtime_plan.shutil, "which", lambda name: bins.get(name))

    def _fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv[0] == "/usr/bin/docker":
            raise subprocess.TimeoutExpired(cmd=argv, timeout=kwargs["timeout"])
        payload = json.dumps({"version": "2.6.0", "cuda": "12.4"})
        return subprocess.CompletedProcess(argv, returncode=0, stdout=payload, stderr="")

    monkeypatch.setattr(runtime_plan.subprocess, "run", _fake_run)
    env = collect_local_environment()
    assert env.accelerator == "cpu"
    assert env.podman_available is False
    assert env.docker_available is True
    assert env.docker_working is False
    assert env.in_container_instance is True
    assert env.torch_version == "2.6.0"
    assert env.torch_cuda_version == "12.4"
    assert env.managed_venv_exists is True
    assert env.managed_venv_python == str(venv_py)
    assert env.engine_cli_present is True

    override = collect_local_environment(engine_cli_present=False)
    assert override.engine_cli_present is False


def test_collect_local_handles_home_exists_and_decode_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hardware, "collect_local", lambda: (_ for _ in ()).throw(RuntimeError()))
    monkeypatch.setattr(runtime_plan.shutil, "which", lambda name: f"/usr/bin/{name}")

    def _no_home() -> Path:
        raise RuntimeError("HOME unset")

    def _denied(_self: Path) -> bool:
        raise OSError("permission denied")

    monkeypatch.setattr(Path, "home", _no_home)
    monkeypatch.setattr(Path, "exists", _denied)

    recorded_errors: list[str | None] = []

    def _decode_fail(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_errors.append(kwargs.get("errors"))
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(runtime_plan.subprocess, "run", _decode_fail)
    env = collect_local_environment()
    assert env.in_container_instance is False
    assert env.managed_venv_exists is False
    assert env.managed_venv_python is None
    assert env.podman_available is True
    assert env.podman_working is False
    assert env.docker_available is True
    assert env.docker_working is False
    assert env.torch_version is None
    assert env.torch_cuda_version is None
    assert recorded_errors == ["replace", "replace", "replace"]


def test_collect_local_non_utf8_output_and_empty_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hardware, "collect_local", lambda: (_ for _ in ()).throw(RuntimeError()))
    monkeypatch.setattr(runtime_plan.shutil, "which", lambda _name: None)
    monkeypatch.setattr(runtime_plan, "DOCKERENV_PATH", tmp_path / "missing-dockerenv")
    monkeypatch.setattr(runtime_plan, "CONTAINERENV_PATH", tmp_path / "missing-containerenv")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        runtime_plan,
        "_TORCH_PROBE_CODE",
        "import sys; sys.stdout.buffer.write(b'\\xff\\xfe')",
    )

    env = collect_local_environment()
    assert env.torch_version is None
    assert env.torch_cuda_version is None

    monkeypatch.setattr(runtime_plan.sys, "executable", "")
    monkeypatch.setattr(
        runtime_plan.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not run")),
    )
    empty_exe_env = collect_local_environment()
    assert empty_exe_env.python_executable is None
    assert empty_exe_env.torch_version is None
    assert empty_exe_env.torch_cuda_version is None


def test_runtime_plan_architectural_constraints() -> None:
    target = Path(runtime_plan.__file__)
    text = target.read_text(encoding="utf-8")
    lowered = text.lower()
    assert "llamafactory" not in lowered
    assert "unsloth" not in lowered

    forbidden_prefixes = (
        "ftflow.adapters",
        "ftflow.deploy",
        "ftflow.supervisor",
        "ftflow.api",
        "ftflow.agent",
        "ftflow.runtime",
        "ftflow.cli",
        "fastapi",
        "sqlalchemy",
    )
    tree = ast.parse(text, filename=str(target))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(forbidden_prefixes)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.end_lineno is not None
            assert (node.end_lineno - node.lineno + 1) <= 50, node.name
            params = (
                len(node.args.posonlyargs)
                + len(node.args.args)
                + len(node.args.kwonlyargs)
                + (1 if node.args.vararg else 0)
                + (1 if node.args.kwarg else 0)
            )
            assert params <= 5, node.name


@pytest.mark.parametrize(
    ("torch_version", "torch_cuda", "cuda_max", "expected"),
    [
        ("2.7.1+cu126", "12.6", "12.8", True),
        ("2.9.1+cu130", "13.0", "13.2", True),
        ("2.6.0", "12.4", "12.4", True),
        ("2.6.0.post1+cu124", "12.4", "12.4", True),
        ("2.5.0+cu121", "12.1", "12.4", False),
        ("2.6.0.dev20241001+cu124", "12.4", "12.4", False),
        ("2.6.0rc1", "12.4", "12.4", False),
        ("2.6junk", "12.4", "12.4", False),
        ("2.7.1+cpu", None, "12.8", False),
        ("3.0.0+cu130", "13.0", "13.2", False),
        ("2.9.1+cu135", "13.5", "12.4", False),
        (None, "12.6", "12.8", False),
        ("garbage", "12.6", "12.8", False),
    ],
)
def test_plan_managed_venv_reuse_system_torch(
    torch_version: str | None,
    torch_cuda: str | None,
    cuda_max: str,
    expected: bool,
) -> None:
    env = _linux_env(
        in_container_instance=True,
        engine_cli_present=False,
        torch_version=torch_version,
        torch_cuda_version=torch_cuda,
        cuda_max_version=cuda_max,
    )
    plan = decide_execution_plan(env)
    assert plan.mode == "managed_venv"
    assert plan.needs_venv_bootstrap is True
    assert plan.reuse_system_torch is expected
    assert any("site-packages" in reason for reason in plan.reasons) is expected


def test_plan_training_backend_propagates_across_modes() -> None:
    assert PlanOptions().training_backend is None
    default_plan = decide_execution_plan(_linux_env(podman_working=True))
    assert default_plan.training_backend is None

    marker = "custom_backend_id"
    container_plan = decide_execution_plan(
        _linux_env(podman_working=True),
        PlanOptions(preferred_engine="podman", training_backend=marker),
    )
    assert container_plan.mode == "container"
    assert container_plan.training_backend == marker

    venv_plan = decide_execution_plan(
        _linux_env(in_container_instance=True),
        PlanOptions(training_backend=marker),
    )
    assert venv_plan.mode == "managed_venv"
    assert venv_plan.training_backend == marker

    host_explicit = decide_execution_plan(
        _linux_env(podman_working=True),
        PlanOptions(requested_mode="host", training_backend=marker),
    )
    assert host_explicit.mode == "host"
    assert host_explicit.training_backend == marker

    mps_host = decide_execution_plan(
        _linux_env(os_name="Darwin", accelerator="mps", cuda_max_version=None),
        PlanOptions(training_backend=marker),
    )
    assert mps_host.mode == "host"
    assert mps_host.training_backend == marker


def test_plan_existing_managed_venv_propagates_reuse_system_torch() -> None:
    venv_py = "/root/.ftflow/venv/bin/python"
    compatible = _linux_env(
        in_container_instance=True,
        managed_venv_exists=True,
        managed_venv_python=venv_py,
        torch_version="2.7.1+cu126",
        torch_cuda_version="12.6",
        cuda_max_version="12.8",
    )
    plan_ok = decide_execution_plan(compatible)
    assert plan_ok.mode == "managed_venv"
    assert plan_ok.needs_venv_bootstrap is False
    assert plan_ok.python_executable == venv_py
    assert plan_ok.reuse_system_torch is True
    assert not any("site-packages" in reason for reason in plan_ok.reasons)

    incompatible = compatible.model_copy(
        update={"torch_version": "2.5.0+cu121", "torch_cuda_version": "12.1"}
    )
    plan_old = decide_execution_plan(incompatible)
    assert plan_old.needs_venv_bootstrap is False
    assert plan_old.reuse_system_torch is False



