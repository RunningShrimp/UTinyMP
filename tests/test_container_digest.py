"""容器镜像钉 digest、CDI GPU 映射与 macOS 提示（PRD US-MGR-006）。

不真跑 podman：这里只测「拼出来的命令对不对」与「Spec 有没有被钉住」。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ftflow.adapters import container
from ftflow.cli.main import main
from ftflow.core import runner
from ftflow.core.errors import FtwError
from ftflow.core.spec import patch_spec

EXIT_OK = 0
EXIT_CONFIG = 2


def _spec(project: Path) -> dict:
    return yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))


def test_gpu_args_use_cdi_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """Linux + NVIDIA：CDI 设备参数（ADR-0002）。"""
    monkeypatch.setattr(container.platform, "system", lambda: "Linux")
    assert container.gpu_args("all") == ["--device", "nvidia.com/gpu=all"]
    assert container.gpu_args("0") == ["--device", "nvidia.com/gpu=0"]


def test_gpu_args_absent_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """非 Linux 不给 GPU 参数：macOS 上根本没有 NVIDIA 卡。"""
    monkeypatch.setattr(container.platform, "system", lambda: "Darwin")
    assert container.gpu_args("all") == []
    monkeypatch.setattr(container.platform, "system", lambda: "Linux")
    assert container.gpu_args(container.GPU_OFF) == []
    assert container.gpu_args("") == []


def test_gpu_notice_explains_cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """macOS：明确提示容器内只有 CPU，MPS 走宿主模式。"""
    monkeypatch.setattr(container.platform, "system", lambda: "Darwin")
    notice = container.gpu_notice()
    assert "CPU" in notice
    assert "MPS" in notice
    monkeypatch.setattr(container.platform, "system", lambda: "Linux")
    assert container.gpu_notice() == ""


def test_digest_pins_image_reference(demo: Path) -> None:
    """Spec 里钉了 digest，镜像引用就是 image@sha256:…（跑的就是校验过的那个）。"""
    patch_spec(demo, {"runtime": {"image": "ftflow-runtime:0.1", "image_digest": "sha256:abc"}})

    settings = runner.runtime_settings(demo)

    assert settings.image_ref() == "ftflow-runtime:0.1@sha256:abc"


def test_pinning_digest_does_not_switch_to_container(demo: Path) -> None:
    """钉 digest 不等于改运行模式：没显式写 mode 还是宿主模式。"""
    patch_spec(demo, {"runtime": {"image_digest": "sha256:abc"}})

    settings = runner.runtime_settings(demo)

    assert settings.mode == "host"
    assert _spec(demo)["runtime"]["image_digest"] == "sha256:abc"


def test_patch_spec_keeps_other_sections(demo: Path) -> None:
    """只动给的字段：其余段保持原样。"""
    patch_spec(demo, {"runtime": {"image_digest": "sha256:abc"}})

    spec = _spec(demo)
    assert spec["metadata"]["name"] == "demo"
    assert spec["training"]["hyperparameters"]["batch_size"] == 1


def test_patch_spec_rejects_invalid_result(tmp_path: Path) -> None:
    """改完不合法的 Spec 不许写回去。"""
    (tmp_path / "project.yaml").write_text(
        yaml.safe_dump({"metadata": {"name": "demo"}}), encoding="utf-8"
    )

    with pytest.raises(FtwError):
        patch_spec(tmp_path, {"runtime": {"image_digest": "sha256:abc"}})


def test_image_build_pins_digest_into_spec(
    demo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """ftflow image build <工程>：把 digest 钉进 Spec，运行时用 image@digest。"""
    monkeypatch.setattr(container, "build_image", lambda: "ftflow-runtime:0.1")
    monkeypatch.setattr(container, "image_digest", lambda image=None: "sha256:deadbeef")

    assert main(["image", "build", "demo"]) == EXIT_OK

    spec = _spec(demo)
    assert spec["runtime"]["image_digest"] == "sha256:deadbeef"
    assert spec["runtime"]["image"] == "ftflow-runtime:0.1"
    assert "digest" in capsys.readouterr().out


def test_image_build_syncs_lock_runtime(demo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """锁文件里的镜像引用也同步：不然审计文件还写着旧镜像。"""
    monkeypatch.setattr(container, "build_image", lambda: "ftflow-runtime:0.1")
    monkeypatch.setattr(container, "image_digest", lambda image=None: "sha256:deadbeef")

    assert main(["image", "build", "demo"]) == EXIT_OK

    lock = yaml.safe_load((demo / "ftflow.lock").read_text(encoding="utf-8"))
    assert lock["runtime"]["image_digest"] == "sha256:deadbeef"
    assert lock["generator"]["version"]  # 生成器段没被动过


def test_image_build_without_project_leaves_spec_alone(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不指定工程就只构建，不动任何 Spec。"""
    monkeypatch.setattr(container, "build_image", lambda: "ftflow-runtime:0.1")
    monkeypatch.setattr(container, "image_digest", lambda image=None: "sha256:deadbeef")

    assert main(["image", "build"]) == EXIT_OK

    assert "runtime" not in _spec(demo)
