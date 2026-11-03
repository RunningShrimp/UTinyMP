"""远程目标：SSH 参数、探测解析与 CLI。不发真实网络请求（subprocess 被替换）。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ftflow.cli.main import main
from ftflow.core.errors import FtwError
from ftflow.deploy import remote


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    return tmp_path


def test_add_list_remove(workspace: Path) -> None:
    record = remote.add_remote(workspace, "lab", "10.0.0.5", "rs", 2222, "~/.ssh/id_ed25519")
    assert record["host"] == "10.0.0.5"
    assert record["key"].endswith(".ssh/id_ed25519")
    assert remote.list_remotes(workspace)["lab"]["port"] == 2222
    remote.remove_remote(workspace, "lab")
    assert remote.list_remotes(workspace) == {}


def test_duplicate_alias_rejected(workspace: Path) -> None:
    remote.add_remote(workspace, "lab", "h")
    with pytest.raises(FtwError):
        remote.add_remote(workspace, "lab", "h2")


def test_ssh_argv_has_batchmode_and_key(workspace: Path) -> None:
    target = {"host": "h", "user": "u", "port": 2200, "key": "/k"}
    argv = remote.ssh_argv(target, "uname -s")
    assert argv[0] == "ssh"
    assert "-o" in argv and "BatchMode=yes" in argv
    assert argv[argv.index("-p") + 1] == "2200"
    assert argv[argv.index("-i") + 1] == "/k"
    assert argv[-2] == "u@h" and argv[-1] == "uname -s"


def test_probe_parses_remote_output(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote.add_remote(workspace, "lab", "10.0.0.5")

    def fake_run(argv, **kwargs):
        return SimpleNamespace(returncode=0, stdout="Linux|Python 3.12.3|/usr/bin/nvidia-smi|yes\n",
                               stderr="")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    result = remote.probe(workspace, "lab")
    assert result["system"] == "Linux"
    assert result["python"] == "Python 3.12.3"
    assert result["gpu"] == "/usr/bin/nvidia-smi"
    assert result["agent"] is True


def test_probe_failure_is_actionable(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote.add_remote(workspace, "lab", "10.0.0.5")

    def fake_run(argv, **kwargs):
        return SimpleNamespace(returncode=255, stdout="", stderr="ssh: connect refused\n")

    monkeypatch.setattr("ftflow.deploy.remote._run", fake_run)
    with pytest.raises(FtwError) as caught:
        remote.probe(workspace, "lab")
    assert "connect refused" in caught.value.message
    assert "远程登录" in (caught.value.hint or "")


def test_cli_remote_add_and_list(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["remote", "add", "lab", "--host", "10.0.0.5", "--user", "rs"]) == 0
    assert main(["remote", "list"]) == 0
    out = capsys.readouterr().out
    assert "rs@10.0.0.5:22" in out


def test_cli_remote_unknown_alias(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["remote", "probe", "nope"]) == 2
    assert "远程目标不存在" in capsys.readouterr().out


def test_state_file_shape(workspace: Path) -> None:
    remote.add_remote(workspace, "lab", "h")
    data = json.loads((workspace / "state" / "remotes.json").read_text(encoding="utf-8"))
    assert data["lab"]["host"] == "h"
