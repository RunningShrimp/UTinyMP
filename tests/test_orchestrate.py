"""部署编排：六项预检聚合与幂等派发（05-ops §2，REQ-OPS-005）。

执行体用假替身注入（与 planner.Executors 同口径），不真起进程、不连远端。
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from ftflow.core import jobs, runner
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project
from ftflow.deploy import orchestrate, remote


def _checks(*codes: str) -> list[runner.Check]:
    return [runner.Check(code, True, "ok") for code in codes]


def _runner_checks() -> list[runner.Check]:
    return _checks("METHOD", "ENGINE", "NO_GPU")


def _ok_preflight(*_args: Any, **_kwargs: Any) -> list[runner.Check]:
    return _checks(
        "SPEC", "DATA_VERSION", "METHOD", "ENGINE", "HARDWARE", "IMAGE_DIGEST", "MODEL_REACHABLE"
    )


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服", None)
    return tmp_path


def _new_job(root: Path, name: str, command: str, argv: list[str]) -> jobs.Job:
    job_id = jobs.next_id()
    jobs.create_job(
        root,
        job_id,
        name,
        "train.sft",
        command,
        f"state/logs/{job_id}.log",
        argv=argv,
    )
    return jobs.get_job(root, job_id)


def test_preflight_local_aggregates_each_concern(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrate, "_runner_preflight_checks", lambda _project: _runner_checks())
    checks = orchestrate.preflight_deploy(workspace, "demo", "")
    by_code = {check.code: check for check in checks}

    assert [check.code for check in checks] == [
        "SPEC",
        "DATA_VERSION",
        "METHOD",
        "ENGINE",
        "HARDWARE",
        "IMAGE_DIGEST",
        "MODEL_REACHABLE",
    ]
    assert by_code["SPEC"].ok
    # 模板工程尚未跑数据构建：数据集未就绪要拦下来。
    assert by_code["DATA_VERSION"].ok is False
    assert by_code["HARDWARE"].ok
    assert by_code["IMAGE_DIGEST"].ok and "n/a" in by_code["IMAGE_DIGEST"].message
    assert by_code["MODEL_REACHABLE"].ok and "n/a" in by_code["MODEL_REACHABLE"].message


def test_preflight_unknown_remote_returns_checks_not_raises(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrate, "_runner_preflight_checks", lambda _project: _runner_checks())
    checks = orchestrate.preflight_deploy(workspace, "demo", "ghost")
    by_code = {check.code: check for check in checks}

    assert by_code["HARDWARE"].ok is False
    assert "远程目标不存在" in by_code["HARDWARE"].message
    assert by_code["IMAGE_DIGEST"].ok is True
    assert "n/a" in by_code["IMAGE_DIGEST"].message
    assert by_code["MODEL_REACHABLE"].ok is True
    assert "n/a" in by_code["MODEL_REACHABLE"].message


def test_failed_exit_code_uses_first_failure() -> None:
    assert orchestrate.failed_exit_code(
        [runner.Check("SPEC", False, "坏"), runner.Check("IMAGE_DIGEST", False, "也坏")]
    ) == orchestrate.PREFLIGHT_EXIT
    assert orchestrate.failed_exit_code(
        [runner.Check("IMAGE_DIGEST", False, "坏"), runner.Check("SPEC", False, "也坏")]
    ) == orchestrate.IMAGE_EXIT
    assert (
        orchestrate.failed_exit_code([runner.Check("SPEC", True, "ok")])
        == orchestrate.PREFLIGHT_EXIT
    )


def test_deploy_local_replays_same_job_once(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrate, "preflight_deploy", _ok_preflight)
    monkeypatch.setattr(
        runner, "describe_train", lambda _project: ("train.sft", "fake-train", ["x"])
    )
    calls: list[str] = []

    def fake_start(
        root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
        port: int | None = None,
        options: runner.RunOptions | None = None,
    ) -> jobs.Job:
        calls.append(name)
        return _new_job(root, name, command, argv or command.split())

    executors = SimpleNamespace(start_detached=fake_start)
    first = orchestrate.deploy(workspace, "demo", "", executors=executors, idempotency_key="k1")
    second = orchestrate.deploy(workspace, "demo", "", executors=executors, idempotency_key="k1")

    assert first["replayed"] is False
    assert len(first["preflight"]) == 7
    assert second["replayed"] is True
    assert second["preflight"] == []
    assert second["job_id"] == first["job_id"]
    assert first["target"] == second["target"] == "local"
    assert calls == ["demo"]


def test_deploy_remote_dispatches_with_target_alias(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrate, "preflight_deploy", _ok_preflight)
    seen: dict[str, Any] = {}

    def fake_dispatch(
        root: Path,
        project_dir: Path,
        name: str,
        alias: str,
        *,
        method: str | None = None,
        detach: bool = False,
    ) -> jobs.Job:
        seen.update(alias=alias, detach=detach, project_dir=project_dir)
        return _new_job(root, name, "remote-train", ["remote", "train"])

    result = orchestrate.deploy(
        workspace,
        "demo",
        "box",
        executors=SimpleNamespace(dispatch_train=fake_dispatch),
        idempotency_key="k-remote",
    )

    assert seen["alias"] == "box"
    assert seen["detach"] is True
    assert seen["project_dir"] == workspace / "projects" / "demo"
    assert result["target"] == "box"
    assert result["replayed"] is False


def test_deploy_releases_key_when_dispatch_fails(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrate, "preflight_deploy", _ok_preflight)
    monkeypatch.setattr(
        runner, "describe_train", lambda _project: ("train.sft", "fake-train", ["x"])
    )
    fail = {"now": True}

    def flaky_start(root: Path, name: str, kind: str, command: str, **_kwargs: Any) -> jobs.Job:
        if fail["now"]:
            raise FtwError("起不来", code=13)
        return _new_job(root, name, command, ["x"])

    executors = SimpleNamespace(start_detached=flaky_start)
    with pytest.raises(FtwError):
        orchestrate.deploy(workspace, "demo", "", executors=executors, idempotency_key="retry")
    fail["now"] = False
    result = orchestrate.deploy(workspace, "demo", "", executors=executors, idempotency_key="retry")
    assert result["replayed"] is False


def test_deploy_inflight_key_exits_concurrent(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrate, "preflight_deploy", _ok_preflight)
    scope = orchestrate.deploy_scope("demo", "")
    assert jobs.idempotency_claim(workspace, scope, "busy") is True

    with pytest.raises(FtwError) as excinfo:
        orchestrate.deploy(
            workspace,
            "demo",
            "",
            executors=SimpleNamespace(start_detached=lambda *_a, **_k: pytest.fail("不该派发")),
            idempotency_key="busy",
        )
    assert excinfo.value.code == orchestrate.CONCURRENT_EXIT


def test_dataset_check_hint_uses_ftflow_run_project_name(workspace: Path) -> None:
    """UX-12：缺少 validated 数据版本时提示正确命令 `ftflow run <工程名>` 而非 `ftflow build`。"""
    check = orchestrate._check_dataset(workspace / "projects" / "demo")
    assert check.ok is False
    assert "ftflow run demo" in check.hint
    assert "ftflow build" not in check.hint


def test_preflight_remote_container_skips_local_runner_preflight(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PERF-08：远端容器模式绝不调用本机 _runner_preflight_checks。"""
    from ftflow.core import runtime_plan

    spec_path = workspace / "projects" / "demo" / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "container", "image": "ftflow-train:0.1", "gpu": "all"}
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    def boom(_project: Path) -> list[runner.Check]:
        raise AssertionError("远端容器模式不应调用本机 _runner_preflight_checks")

    env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="RTX 4090",
        podman_working=True,
        source="remote",
    )
    monkeypatch.setattr(orchestrate, "_runner_preflight_checks", boom)
    monkeypatch.setattr(remote, "probe_environment", lambda _r, _a: env)
    monkeypatch.setattr(
        remote, "get_remote", lambda _r, _a: {"host": "10.0.0.5", "user": "rs", "port": 22}
    )
    monkeypatch.setattr(remote, "gpu_plan", lambda *_a, **_k: ["--device", "nvidia.com/gpu=all"])
    monkeypatch.setattr(remote, "ensure_remote_image", lambda *_a, **_k: "sha256:ok")
    monkeypatch.setattr(
        orchestrate,
        "_check_model_reachable",
        lambda *_a: runner.Check("MODEL_REACHABLE", True, "ok"),
    )

    checks = orchestrate.preflight_deploy(workspace, "demo", "gpu")
    by_code = {c.code: c for c in checks}
    assert by_code["METHOD"].ok and "容器模式" in by_code["METHOD"].message
    assert by_code["ENGINE"].ok and "容器模式" in by_code["ENGINE"].message
    assert by_code["HARDWARE"].ok
    assert by_code["IMAGE_DIGEST"].ok


def test_deploy_preflight_failure_attaches_checks_to_exception(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PERF-08：预检失败抛出的 FtwError 附带 checks 列表，避免 API 422 重跑预检。"""
    expected = [
        runner.Check("SPEC", True, "ok"),
        runner.Check("DATA_VERSION", False, "缺失", "ftflow run demo"),
    ]
    monkeypatch.setattr(orchestrate, "preflight_deploy", lambda *_a, **_k: expected)

    with pytest.raises(FtwError) as caught:
        orchestrate.deploy(workspace, "demo", "")

    assert caught.value.code == orchestrate.PREFLIGHT_EXIT
    assert getattr(caught.value, "checks", None) == [asdict(c) for c in expected]


def test_check_model_reachable_uses_public_run_ssh(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PERF-08 / ARCH-01：模型源探测经公共 remote.run_ssh，不碰私有 remote._run。"""
    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        remote,
        "get_remote",
        lambda _root, _alias: {"host": "10.0.0.5", "user": "rs", "port": 22, "python": "python3"},
    )
    monkeypatch.setattr(remote, "ensure_remote_cache", lambda _target: "/home/rs/.ftflow/cache")

    def fake_run_ssh(root: Path, alias: str, script: str, *, timeout: int = 20) -> Any:
        seen.update(root=root, alias=alias, script=script, timeout=timeout)
        return SimpleNamespace(returncode=0, stdout="200\n", stderr="")

    monkeypatch.setattr(remote, "run_ssh", fake_run_ssh)
    monkeypatch.setattr(
        remote, "_run", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("不应直调 _run"))
    )

    check = orchestrate._check_model_reachable(workspace, "gpu", workspace / "projects" / "demo")
    assert check.ok is True
    assert seen["alias"] == "gpu"
    assert seen["timeout"] == orchestrate.PROBE_TIMEOUT_S


def test_local_dispatch_uses_registered_callback_when_executors_none(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """executors=None 且本地派发时走显式注册的回调，不硬耦合 supervisor.service。"""
    monkeypatch.setattr(orchestrate, "preflight_deploy", _ok_preflight)
    monkeypatch.setattr(
        runner, "describe_train", lambda _project: ("train.sft", "fake-train", ["x"])
    )
    seen: list[str] = []

    def fake_local(
        root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
        port: int | None = None,
        options: runner.RunOptions | None = None,
    ) -> jobs.Job:
        seen.append(name)
        return _new_job(root, name, command, argv or ["x"])

    orchestrate.register_local_executor(fake_local)
    try:
        result = orchestrate.deploy(workspace, "demo", "", executors=None)
    finally:
        orchestrate.register_local_executor(None)

    assert seen == ["demo"]
    assert result["target"] == "local"


def test_preflight_remote_probes_once_and_supports_managed_venv(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.core import runtime_plan

    calls = 0
    env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="RTX 4090",
        gpu_count=1,
        in_container_instance=True,
        podman_available=False,
        podman_working=False,
        docker_available=False,
        docker_working=False,
        managed_venv_exists=False,
        disk_free_gb=50,
        source="remote",
    )

    def fake_probe(root: Path, alias: str) -> runtime_plan.TargetEnvironment:
        nonlocal calls
        calls += 1
        return env

    monkeypatch.setattr(remote, "probe_environment", fake_probe)
    monkeypatch.setattr(
        orchestrate,
        "_runner_preflight_checks",
        lambda _p: (_ for _ in ()).throw(AssertionError("managed_venv 不应调用本机预检")),
    )
    monkeypatch.setattr(
        remote,
        "gpu_plan",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("managed_venv 不应探卡")),
    )
    monkeypatch.setattr(
        orchestrate,
        "_check_model_reachable",
        lambda *_a: runner.Check("MODEL_REACHABLE", True, "ok"),
    )

    checks = orchestrate.preflight_deploy(workspace, "demo", "cloud")
    by_code = {c.code: c for c in checks}
    assert calls == 1
    assert by_code["METHOD"].ok and "托管隔离 venv" in by_code["METHOD"].message
    assert by_code["ENGINE"].ok and "首次派发将自动引导" in by_code["ENGINE"].message
    assert by_code["HARDWARE"].ok and "托管隔离 venv" in by_code["HARDWARE"].message
    assert by_code["IMAGE_DIGEST"].ok and "n/a" in by_code["IMAGE_DIGEST"].message


def test_preflight_remote_catches_no_runtime_and_old_cuda(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.core import runtime_plan

    model_calls = 0

    def fake_model(*_a: object) -> runner.Check:
        nonlocal model_calls
        model_calls += 1
        return runner.Check("MODEL_REACHABLE", True, "ok")

    monkeypatch.setattr(orchestrate, "_check_model_reachable", fake_model)
    spec_path = workspace / "projects" / "demo" / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "container", "image": "ftflow-train-gpu:0.1", "gpu": "all"}
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    # 显式 container 且无容器 daemon -> EXIT_NO_RUNTIME = 16 收敛为失败 HARDWARE 检查。
    no_daemon = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        podman_working=False,
        docker_working=False,
        source="remote",
    )
    monkeypatch.setattr(remote, "probe_environment", lambda _r, _a: no_daemon)
    checks_no_rt = orchestrate.preflight_deploy(workspace, "demo", "cloud")
    by_code = {c.code: c for c in checks_no_rt}
    assert by_code["HARDWARE"].ok is False
    assert "未检测到可用容器引擎" in by_code["HARDWARE"].message
    assert by_code["IMAGE_DIGEST"].ok is True
    assert by_code["MODEL_REACHABLE"].ok is True
    assert "n/a" in by_code["MODEL_REACHABLE"].message
    assert model_calls == 0

    # CUDA < 11.8 -> EXIT_PREFLIGHT = 10 收敛为失败 HARDWARE 检查。
    old_cuda = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="11.7",
        docker_working=True,
        source="remote",
    )
    monkeypatch.setattr(remote, "probe_environment", lambda _r, _a: old_cuda)
    checks_old = orchestrate.preflight_deploy(workspace, "demo", "cloud")
    by_code_old = {c.code: c for c in checks_old}
    assert by_code_old["HARDWARE"].ok is False
    assert "CUDA 版本过低" in by_code_old["HARDWARE"].message
    assert by_code_old["IMAGE_DIGEST"].ok is True
    assert by_code_old["MODEL_REACHABLE"].ok is True
    assert "n/a" in by_code_old["MODEL_REACHABLE"].message
    assert model_calls == 0


def test_preflight_remote_docker_forwards_engine_and_build_args(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.core import runtime_plan

    seen: dict[str, Any] = {}
    env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="RTX 4090",
        podman_working=False,
        docker_available=True,
        docker_working=True,
        source="remote",
    )
    monkeypatch.setattr(remote, "probe_environment", lambda _r, _a: env)
    monkeypatch.setattr(
        remote, "get_remote", lambda _r, _a: {"host": "10.0.0.5", "user": "rs", "port": 22}
    )

    def fake_gpu_plan(_t, image, gpu, *, engine="podman"):
        seen["gpu_engine"] = engine
        seen["gpu_image"] = image
        return ["--gpus", "all"]

    def fake_ensure_image(_t, image, digest="", *, engine="podman", build_args=None):
        seen["img_engine"] = engine
        seen["image"] = image
        seen["build_args"] = build_args
        return "sha256:abcd"

    monkeypatch.setattr(remote, "gpu_plan", fake_gpu_plan)
    monkeypatch.setattr(remote, "ensure_remote_image", fake_ensure_image)
    monkeypatch.setattr(
        orchestrate,
        "_check_model_reachable",
        lambda *_a: runner.Check("MODEL_REACHABLE", True, "ok"),
    )

    checks = orchestrate.preflight_deploy(workspace, "demo", "dk")
    assert all(c.ok for c in checks if c.code in {"METHOD", "ENGINE", "HARDWARE", "IMAGE_DIGEST"})
    assert seen["image"] == "ftflow-train-gpu:0.1"
    assert seen["gpu_image"] == "ftflow-train-gpu:0.1"
    assert seen["gpu_engine"] == "docker"
    assert seen["img_engine"] == "docker"
    assert seen["build_args"]["TORCH_INDEX_URL"] == "https://download.pytorch.org/whl/cu124"


def test_probe_remote_plan_uses_default_gpu_image(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """经真实 _probe_remote_plan 路径验证未显式指定 image 时默认选 ftflow-train-gpu:0.1。"""
    from ftflow.core import runtime_plan

    project_dir = workspace / "projects" / "demo"
    spec_path = project_dir / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "container", "gpu": "all"}
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="RTX 4090",
        docker_working=True,
        source="remote",
    )
    seen: dict[str, str] = {}
    monkeypatch.setattr(remote, "probe_environment", lambda _r, _a: env)
    monkeypatch.setattr(
        remote, "get_remote", lambda _r, _a: {"host": "10.0.0.5", "user": "rs", "port": 22}
    )

    def fake_gpu_plan(_t: Any, image: str, _gpu: str, *, engine: str = "podman") -> list[str]:
        seen["gpu_image"] = image
        return ["--gpus", "all"]

    def fake_ensure(
        _t: Any, image: str, _digest: str = "", *, engine: str = "podman", build_args: Any = None
    ) -> str:
        seen["img_image"] = image
        return "sha256:abcd"

    monkeypatch.setattr(remote, "gpu_plan", fake_gpu_plan)
    monkeypatch.setattr(remote, "ensure_remote_image", fake_ensure)

    settings = runner.runtime_settings(project_dir)
    state = orchestrate._probe_remote_plan(workspace, "dk", project_dir, settings)
    hw = orchestrate._check_hardware_with_plan(state)
    img = orchestrate._check_image_with_plan(state)
    assert hw.ok and img.ok
    assert seen == {
        "gpu_image": "ftflow-train-gpu:0.1",
        "img_image": "ftflow-train-gpu:0.1",
    }
    assert "ftflow-train-gpu:0.1" in img.message


def test_preflight_remote_host_mode_uses_remote_env_not_local_runner(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端 host 模式严禁调用本机 _runner_preflight_checks，按探测到的 TargetEnvironment 校验。"""
    from ftflow.core import runtime_plan

    project_dir = workspace / "projects" / "demo"
    spec_path = project_dir / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "host", "gpu": "all"}
    spec["training"]["steps"][0]["method"] = "qlora"
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    monkeypatch.setattr(
        orchestrate,
        "_runner_preflight_checks",
        lambda _p: (_ for _ in ()).throw(AssertionError("远端 host 不应调用本机预检")),
    )
    monkeypatch.setattr(
        orchestrate,
        "_check_model_reachable",
        lambda *_a: runner.Check("MODEL_REACHABLE", True, "ok"),
    )

    # 1. CUDA 宿主且引擎/torch/CUDA 兼容 -> METHOD 与 ENGINE 均通过。
    ready_env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        arch="x86_64",
        accelerator="cuda",
        cuda_max_version="12.4",
        gpu_name="RTX 4090",
        python_executable="/usr/bin/python3",
        torch_version="2.6.0",
        torch_cuda_version="12.4",
        engine_cli_present=True,
        source="remote",
    )
    monkeypatch.setattr(remote, "probe_environment", lambda _r, _a: ready_env)
    ok_checks = {c.code: c for c in orchestrate.preflight_deploy(workspace, "demo", "box")}
    assert ok_checks["METHOD"].ok
    assert ok_checks["ENGINE"].ok
    assert ok_checks["HARDWARE"].ok
    assert ok_checks["IMAGE_DIGEST"].ok

    # 2. 缺 llamafactory-cli -> ENGINE 失败。
    no_cli_env = ready_env.model_copy(update={"engine_cli_present": False})
    monkeypatch.setattr(remote, "probe_environment", lambda _r, _a: no_cli_env)
    no_cli_checks = {c.code: c for c in orchestrate.preflight_deploy(workspace, "demo", "box")}
    assert no_cli_checks["ENGINE"].ok is False

    # 3. PyTorch CUDA 与驱动不兼容 -> ENGINE 失败。
    bad_cuda_env = ready_env.model_copy(update={"torch_cuda_version": "13.0"})
    monkeypatch.setattr(remote, "probe_environment", lambda _r, _a: bad_cuda_env)
    bad_cuda_checks = {c.code: c for c in orchestrate.preflight_deploy(workspace, "demo", "box")}
    assert bad_cuda_checks["ENGINE"].ok is False

    # 4. 非 CUDA 宿主跑 qlora -> METHOD 失败。
    mps_env = ready_env.model_copy(
        update={"os_name": "Darwin", "accelerator": "mps", "cuda_max_version": None}
    )
    monkeypatch.setattr(remote, "probe_environment", lambda _r, _a: mps_env)
    mps_checks = {c.code: c for c in orchestrate.preflight_deploy(workspace, "demo", "box")}
    assert mps_checks["METHOD"].ok is False
    assert "qlora" in mps_checks["METHOD"].message
