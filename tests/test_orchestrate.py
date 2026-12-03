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
    assert by_code["MODEL_REACHABLE"].ok is False
    assert "远程目标不存在" in by_code["MODEL_REACHABLE"].message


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
    spec_path = workspace / "projects" / "demo" / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["runtime"] = {"mode": "container", "image": "ftflow-train:0.1", "gpu": "all"}
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    def boom(_project: Path) -> list[runner.Check]:
        raise AssertionError("远端容器模式不应调用本机 _runner_preflight_checks")

    monkeypatch.setattr(orchestrate, "_runner_preflight_checks", boom)
    monkeypatch.setattr(
        orchestrate, "_check_hardware_remote", lambda *_a: runner.Check("HARDWARE", True, "ok")
    )
    monkeypatch.setattr(
        orchestrate, "_check_image", lambda *_a: runner.Check("IMAGE_DIGEST", True, "ok")
    )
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
