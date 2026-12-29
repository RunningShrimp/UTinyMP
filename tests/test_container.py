"""容器执行：argv 形状默认测；真跑 podman 需要 FTFLOW_CONTAINER=1 且能访问 VM。"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from ftflow.adapters import container
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project

integration = pytest.mark.skipif(
    os.environ.get("FTFLOW_CONTAINER") != "1",
    reason="需要 podman machine 与 danger-full-access；设置 FTFLOW_CONTAINER=1 后运行",
)


@pytest.mark.parametrize(
    ("podman_path", "docker_path", "expected_bin", "expected_identity"),
    [
        ("/mock/podman", None, "/mock/podman", ["--userns=keep-id"]),
        (None, "/mock/docker", "/mock/docker", ["--user", "1001:1002"]),
    ],
)
def test_build_command_mounts_only_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    podman_path: str | None,
    docker_path: str | None,
    expected_bin: str,
    expected_identity: list[str],
) -> None:
    def fake_podman() -> str:
        if podman_path is None:
            raise FtwError("NO_CONTAINER_RUNTIME：未找到 podman", code=container.EXIT_NO_RUNTIME)
        return podman_path

    def fake_docker() -> str:
        if docker_path is None:
            raise FtwError("NO_CONTAINER_RUNTIME：未找到 docker", code=container.EXIT_NO_RUNTIME)
        return docker_path

    monkeypatch.setattr(container, "podman", fake_podman)
    monkeypatch.setattr(container, "docker", fake_docker)
    monkeypatch.setattr(container.os, "getuid", lambda: 1001, raising=False)
    monkeypatch.setattr(container.os, "getgid", lambda: 1002, raising=False)

    argv = container.build_command(tmp_path)
    assert argv[0] == expected_bin
    assert argv[1:3] == ["run", "--rm"]
    assert argv[3 : 3 + len(expected_identity)] == expected_identity
    assert argv.count("-v") == 1
    assert f"{tmp_path}:/work" in argv
    assert argv[-2:] == ["python", "build_data.py"]
    assert container.IMAGE in argv


def test_build_command_fails_without_any_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(container.shutil, "which", lambda _name: None)
    with pytest.raises(FtwError) as caught:
        container.build_command(tmp_path)
    assert caught.value.code == container.EXIT_NO_RUNTIME


def test_dockerfile_for_follows_the_image_name() -> None:
    """镜像名就是 Dockerfile 名：ftflow-train → 训练镜像，ftflow-runtime → 数据段镜像。"""
    assert container.dockerfile_for("ftflow-train:0.1").name == "ftflow-train.Dockerfile"
    assert container.dockerfile_for("ftflow-runtime:0.1").name == "ftflow-runtime.Dockerfile"
    assert container.dockerfile_for("reg.io/x/ftflow-train:0.1").name == "ftflow-train.Dockerfile"


def test_dockerfile_for_reports_a_missing_definition() -> None:
    """没有对应 Dockerfile 就说清楚缺哪个文件，不默默拿别的镜像顶上。"""
    with pytest.raises(FtwError) as caught:
        container.dockerfile_for("ftflow-nope:0.1")
    assert "ftflow-nope.Dockerfile" in caught.value.message


def test_hub_env_points_the_engine_at_modelscope() -> None:
    """远端连不上 huggingface.co，模型统一从 ModelScope 拉。"""
    assert container.hub_env("modelscope") == ["-e", "USE_MODELSCOPE_HUB=1"]
    assert container.hub_env("hf") == []


@integration
def test_container_runs_data_pipeline(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    raw = project / "datasets" / "source" / "raw.jsonl"
    rows = [
        {"question": f"订单 {1000 + index} 到哪了？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(20)
    ]
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    completed = subprocess.run(
        container.build_command(project), cwd=project, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert (project / "datasets" / "validated" / "train.jsonl").is_file()
    assert "数据构建完成" in completed.stdout


def _extract_run_blocks(dockerfile: Path) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    for raw in dockerfile.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not current:
            if line.startswith("RUN "):
                body = line[4:].rstrip()
                if body.endswith("\\"):
                    current.append(body[:-1].rstrip())
                else:
                    blocks.append(body)
        else:
            if line.endswith("\\"):
                current.append(line[:-1].rstrip())
            else:
                current.append(line)
                blocks.append(" ".join(current))
                current = []
    return blocks


def test_detect_engine_honors_preferred_monkeypatch_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(container, "podman", lambda: "/mock/podman")
    monkeypatch.setattr(container, "docker", lambda: "/mock/docker")
    assert container.detect_engine() == "podman"
    assert container.detect_engine("docker") == "docker"
    assert container.runtime_binary("docker") == "/mock/docker"

    def missing_podman() -> str:
        raise FtwError("NO_CONTAINER_RUNTIME：未找到 podman", code=container.EXIT_NO_RUNTIME)

    monkeypatch.setattr(container, "podman", missing_podman)
    assert container.detect_engine() == "docker"
    assert container.detect_engine("podman") == "docker"

    def missing_docker() -> str:
        raise FtwError("NO_CONTAINER_RUNTIME：未找到 docker", code=container.EXIT_NO_RUNTIME)

    monkeypatch.setattr(container, "docker", missing_docker)
    with pytest.raises(FtwError) as caught:
        container.detect_engine()
    assert caught.value.code == container.EXIT_NO_RUNTIME

    with pytest.raises(FtwError) as bad:
        container.detect_engine("nerdctl")  # type: ignore[arg-type]
    assert bad.value.code == 2


def test_docker_missing_raises_exit_no_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(container.shutil, "which", lambda _name: None)
    with pytest.raises(FtwError) as caught:
        container.docker()
    assert caught.value.code == container.EXIT_NO_RUNTIME


def test_docker_build_command_places_user_after_rm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(container, "docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(container.os, "getuid", lambda: 1001, raising=False)
    monkeypatch.setattr(container.os, "getgid", lambda: 1002, raising=False)
    argv = container.build_command(tmp_path, engine="docker")
    assert argv[0] == "/usr/bin/docker"
    assert argv[1:3] == ["run", "--rm"]
    assert argv[3:5] == ["--user", "1001:1002"]
    assert "--userns=keep-id" not in argv
    assert f"{tmp_path}:/work" in argv


def test_docker_run_args_user_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(container.os, "getuid", lambda: 1000, raising=False)
    monkeypatch.setattr(container.os, "getgid", lambda: 1000, raising=False)
    assert "--user" not in container.run_args("/w", [], engine="docker", include_user=False)
    assert "--user" not in container.run_args("/w", [], engine="docker", user="0:0")
    assert "--user" not in container.run_args("/w", [], engine="docker", user="")
    remote = container.run_args("/w", [], engine="docker", user="1000:1000")
    assert remote[:3] == ["--rm", "--user", "1000:1000"]

    monkeypatch.delattr(container.os, "getuid", raising=False)
    assert "--user" not in container.run_args("/w", [], engine="docker")

    for bad_user in ("bad", "root", "1000:abc", "1000:1000\n"):
        with pytest.raises(FtwError) as caught:
            container.run_args("/w", [], engine="docker", user=bad_user)
        assert caught.value.code == 2


def test_train_command_respects_engine_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(container, "docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(container.platform, "system", lambda: "Linux")
    recipe = tmp_path / "experiments" / "exp-001" / "recipe.yaml"
    recipe.parent.mkdir(parents=True)
    recipe.write_text("stage: sft\n", encoding="utf-8")
    opts = container.ContainerTrainOptions(engine="docker", name="job-d1")
    argv = container.train_command(tmp_path, recipe, "ftflow-train-gpu:0.1", "0,1", options=opts)
    assert argv[:4] == ["/usr/bin/docker", "run", "--name", "job-d1"]
    assert ["--gpus", '"device=0,1"'] == argv[4:6]
    assert "--userns=keep-id" not in argv


def test_stop_args_differ_by_engine() -> None:
    assert container.stop_args("podman", "ftflow-1", 5) == ["stop", "--timeout", "5", "ftflow-1"]
    assert container.stop_args("docker", "ftflow-1", 5) == ["stop", "--time", "5", "ftflow-1"]
    assert container.stop_args("docker", "ftflow-1", -3) == ["stop", "--time", "0", "ftflow-1"]
    with pytest.raises(FtwError) as caught:
        container.stop_args("crio", "c", 1)  # type: ignore[arg-type]
    assert caught.value.code == 2


def test_validate_build_args_allowlist_and_rejections() -> None:
    assert container.validate_build_args(None) == {}
    assert container.validate_build_args({}) == {}
    valid = {
        "TORCH_VERSION": "2.15.0+cu130",
        "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu124",
        "INSTALL_FLASH_ATTN": "1",
    }
    assert container.validate_build_args(valid) == valid
    assert container.validate_build_args(
        {"TORCH_INDEX_URL": "", "INSTALL_FLASH_ATTN": "0"}
    ) == {"TORCH_INDEX_URL": "", "INSTALL_FLASH_ATTN": "0"}

    bad_cases: list[dict[object, object]] = [
        {1: "2.15.0"},
        {"TORCH_VERSION": 215},
        {"EXTRA_ARG": "1"},
        {"TORCH_INDEX_URL": "https://evil.invalid/whl/cu130"},
        {"TORCH_VERSION": "2.15.0\n"},
        {"TORCH_VERSION": "2.15.0;id"},
        {"TORCH_VERSION": "2.15.0\x7f"},
        {"INSTALL_FLASH_ATTN": "true"},
        {"INSTALL_FLASH_ATTN": "2"},
    ]
    for case in bad_cases:
        with pytest.raises(FtwError) as caught:
            container.validate_build_args(case)  # type: ignore[arg-type]
        assert caught.value.code == 2

    with pytest.raises(FtwError) as non_map:
        container.validate_build_args(["TORCH_VERSION=2.15.0"])  # type: ignore[arg-type]
    assert non_map.value.code == 2


def test_build_image_forwards_build_args_only_for_gpu_dockerfile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(container, "docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(container.subprocess, "run", fake_run)
    args = {
        "TORCH_VERSION": "2.6.0",
        "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu124",
        "INSTALL_FLASH_ATTN": "0",
    }
    container.build_image("ftflow-train-gpu:0.1", engine="docker", build_args=args)
    container.build_image("ftflow-train:0.1", engine="docker", build_args=args)
    container.build_image("ftflow-runtime:0.1", engine="docker", build_args=args)
    assert "--build-arg" in calls[0]
    assert "TORCH_VERSION=2.6.0" in calls[0]
    assert "TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124" in calls[0]
    assert "INSTALL_FLASH_ATTN=0" in calls[0]
    assert "--build-arg" not in calls[1]
    assert "--build-arg" not in calls[2]


def test_gpu_dockerfile_parameterized_and_valid_posix_sh(tmp_path: Path) -> None:
    dockerfile = container.DOCKER_DIR / "ftflow-train-gpu.Dockerfile"
    content = dockerfile.read_text(encoding="utf-8")
    for needle in (
        "ARG TORCH_VERSION",
        "ARG TORCH_INDEX_URL",
        "ARG INSTALL_FLASH_ATTN",
        'if [ -n "$TORCH_INDEX_URL" ]',
        'if [ "$INSTALL_FLASH_ATTN" = "1" ]',
        "--only-binary=flash-attn",
    ):
        assert needle in content
    blocks = _extract_run_blocks(dockerfile)
    assert len(blocks) == 3
    for block in blocks:
        checked = subprocess.run(["sh", "-n", "-c", block], capture_output=True, text=True)
        assert checked.returncode == 0, checked.stderr

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    pip_stub = stub_bin / "pip"
    pip_stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    pip_stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{stub_bin}:{os.environ.get('PATH', '')}",
        "TORCH_VERSION": "2.15.0",
        "TORCH_INDEX_URL": "",
        "INSTALL_FLASH_ATTN": "0",
    }
    for block in blocks:
        ran = subprocess.run(["sh", "-c", block], env=env, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr
