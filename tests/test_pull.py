"""ftflow pull --model：把模型下到工作区缓存，训练解析时找的就是这里（US-DATA-006）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ftflow.cli.main import main
from ftflow.core import models

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SLUG = MODEL_ID.replace("/", "--")


def fake_modelscope(tmp_path: Path, exit_code: int = 0) -> Path:
    """假的 modelscope CLI：按 --cache-dir 造出 ModelScope 那套缓存布局。"""
    path = tmp_path / "modelscope"
    path.write_text(
        "#!/bin/sh\n"
        'cache=""; model=""\n'
        'while [ $# -gt 0 ]; do\n'
        '  case "$1" in\n'
        '    --cache-dir) cache="$2"; shift 2 ;;\n'
        '    --model) model="$2"; shift 2 ;;\n'
        '    *) shift ;;\n'
        "  esac\n"
        "done\n"
        'slug=$(echo "$model" | sed "s|/|--|")\n'
        'mkdir -p "$cache/models/$slug/snapshots/master"\n'
        'echo "{}" > "$cache/models/$slug/snapshots/master/config.json"\n'
        f"exit {exit_code}\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def make_project(workspace: Path) -> Path:
    assert main(["new", "demo"]) == 0
    return workspace / "projects" / "demo"


def test_pull_downloads_into_workspace_cache(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """模型下到 <workspace>/cache/models/<Org>--<Name>/snapshots/ 下。"""
    make_project(workspace)
    monkeypatch.setattr(models.shutil, "which", lambda name: str(fake_modelscope(tmp_path)))

    assert main(["pull", "demo", "--model"]) == 0

    snapshot = workspace / "cache" / "models" / SLUG / "snapshots" / "master"
    assert (snapshot / "config.json").is_file()


def test_pull_reports_snapshot_path(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """输出要给用户看得见的落点路径。"""
    make_project(workspace)
    monkeypatch.setattr(models.shutil, "which", lambda name: str(fake_modelscope(tmp_path)))

    assert main(["pull", "demo", "--model"]) == 0

    out = capsys.readouterr().out
    assert "snapshots/master" in out
    assert "ftflow train demo" in out


def test_pull_makes_model_resolvable_for_training(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pull 出来的模型，训练解析时要能找到它（工具自己的缓存里没有）。"""
    project = make_project(workspace)
    monkeypatch.setattr(models.shutil, "which", lambda name: str(fake_modelscope(tmp_path)))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "empty"))

    assert main(["pull", "demo", "--model"]) == 0

    found = models.resolve_snapshot(
        MODEL_ID, "modelscope", models.platform_cache(project)
    )
    assert found is not None
    assert found.name == "master"


def test_pull_without_model_flag_is_rejected(workspace: Path) -> None:
    make_project(workspace)

    assert main(["pull", "demo"]) != 0


def test_pull_without_modelscope_cli_falls_back_to_http_and_fails_offline(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """无 modelscope CLI 时回退 HTTP 流式通路；离线 503 退 4，mock 正常时可成功。"""
    import socket

    import httpx

    from ftflow.core import model_pull

    make_project(workspace)
    monkeypatch.setattr(models.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        model_pull.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    monkeypatch.setattr(
        model_pull,
        "HTTP_TRANSPORT",
        httpx.MockTransport(lambda _req: httpx.Response(503, text="offline")),
    )

    assert main(["pull", "demo", "--model"]) == 4

    def _ok_ms(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/repo/files"):
            return httpx.Response(
                200,
                json={
                    "Code": 200,
                    "Data": {
                        "LatestRevision": "master",
                        "Files": [{"Path": "config.json", "Type": "blob", "Size": 2}],
                    },
                },
            )
        return httpx.Response(200, content=b"{}")

    monkeypatch.setattr(model_pull, "HTTP_TRANSPORT", httpx.MockTransport(_ok_ms))
    assert main(["pull", "demo", "--model"]) == 0
    snap_cfg = workspace / "cache" / "models" / SLUG / "snapshots" / "master" / "config.json"
    assert snap_cfg.is_file()


def test_pull_reports_download_failure(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """下载失败退 4，不留半个快照当成功。"""
    make_project(workspace)
    monkeypatch.setattr(
        models.shutil, "which", lambda name: str(fake_modelscope(tmp_path, exit_code=1))
    )

    assert main(["pull", "demo", "--model"]) == 4


def test_pull_supports_hf_source_via_mock_transport(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hf 源通过离线 MockTransport 原子落盘到 <ws>/cache/hf/hub/...。"""
    import socket

    import httpx

    from ftflow.core import model_pull

    project = make_project(workspace)
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    spec["model"]["source"] = "hf"
    (project / "project.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    monkeypatch.setattr(
        model_pull.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )

    def _ok_hf(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(
                200,
                json={"sha": "rev-hf", "siblings": [{"rfilename": "config.json", "size": 2}]},
            )
        return httpx.Response(200, content=b"{}")

    monkeypatch.setattr(model_pull, "HTTP_TRANSPORT", httpx.MockTransport(_ok_hf))

    assert main(["pull", "demo", "--model"]) == 0
    snapshot = workspace / "cache" / "hf" / "hub" / f"models--{SLUG}" / "snapshots" / "rev-hf"
    assert (snapshot / "config.json").is_file()


def test_training_uses_the_pulled_model(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_engine: Path
) -> None:
    """pull 之后，训练用的就是工作区缓存里那一份（工具自己的缓存是空的）。"""
    project = make_project(workspace)
    monkeypatch.setattr(models.shutil, "which", lambda name: str(fake_modelscope(tmp_path)))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "empty"))
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_engine))

    assert main(["pull", "demo", "--model"]) == 0
    assert main(["train", "demo"]) == 0

    recipe = yaml.safe_load(
        (project / "experiments" / "exp-001" / "recipe.yaml").read_text(encoding="utf-8")
    )
    assert recipe["model_name_or_path"].endswith("snapshots/master")
    assert str(workspace / "cache") in recipe["model_name_or_path"]


def test_pull_local_source_says_no_need(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """source: local 的模型本来就在本机：说清不用 pull，别教人改 source。"""
    project = make_project(workspace)
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    spec["model"]["source"] = "local"
    (project / "project.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    monkeypatch.setattr(models.shutil, "which", lambda name: str(fake_modelscope(tmp_path)))

    assert main(["pull", "demo", "--model"]) == 4
    assert "不用 pull" in capsys.readouterr().err


def test_pull_json_output_has_path(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """--json 给结构化字段，方便脚本接。"""
    make_project(workspace)
    capsys.readouterr()  # 清掉 new 的输出，只留 pull 的信封
    monkeypatch.setattr(models.shutil, "which", lambda name: str(fake_modelscope(tmp_path)))

    assert main(["--json", "pull", "demo", "--model"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"]["id"] == MODEL_ID
    assert payload["data"]["path"].endswith("snapshots/master")
    assert payload["data"]["files"] >= 1


def test_resolve_snapshot_prefers_config_json_with_fallback(tmp_path: Path) -> None:
    """优先选含 config.json 的最新快照；都不含 config.json 时回退到最新子目录。"""
    import os

    cache_root = tmp_path / "cache"
    snapshots = cache_root / "models" / SLUG / "snapshots"
    rev_a = snapshots / "rev-a"
    rev_b = snapshots / "rev-b"
    rev_a.mkdir(parents=True)
    rev_b.mkdir(parents=True)
    (rev_a / "config.json").write_text("{}", encoding="utf-8")
    os.utime(rev_a, (1000.0, 1000.0))
    os.utime(rev_b, (2000.0, 2000.0))

    found = models.resolve_snapshot(MODEL_ID, "modelscope", cache_root)
    assert found == rev_a

    # 移除 config.json 后回退到最新子目录（兼容 test_model_export / test_sweep）。
    (rev_a / "config.json").unlink()
    os.utime(rev_a, (1000.0, 1000.0))
    os.utime(rev_b, (2000.0, 2000.0))
    found_fallback = models.resolve_snapshot(MODEL_ID, "modelscope", cache_root)
    assert found_fallback == rev_b


def test_resolve_snapshot_two_pass_skips_incomplete_earlier_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """较早根目录仅有缺 config.json 的残缺快照时，仍继续命中较后根目录的完整快照。"""
    pull_cache = tmp_path / "pull-cache"
    ms_cache = tmp_path / "ms-cache"
    incomplete = pull_cache / "models" / SLUG / "snapshots" / "rev-0"
    complete = ms_cache / "models" / SLUG / "snapshots" / "rev-1"
    incomplete.mkdir(parents=True)
    complete.mkdir(parents=True)
    (complete / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv(models.MODELSCOPE_CACHE_ENV, str(ms_cache))

    assert models.resolve_snapshot(MODEL_ID, "modelscope", pull_cache) == complete

