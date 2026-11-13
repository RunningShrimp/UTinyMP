"""ftflow select：dry-run 推荐卡、--apply 写入、--json 信封与 REQ-SEL-006
YAML 直填体检（11a / 03-selector §4、§7 REQ-SEL-006）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ftflow.cli.main import main
from ftflow.core import hardware

# 12G 单卡（CC 8.9）：REQ-SEL-001/006 的目标机口径（预算 12G×0.9=10.8GB）。
CARD_12G = hardware.HardwareProfile(
    target="local",
    accelerator="cuda",
    gpu_name="NVIDIA GeForce RTX 4070 Ti",
    vram_total_mib=12282,
    compute_capability=8.9,
    bf16_supported=True,
    collected_at="2026-11-13T00:00:00+00:00",
)


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))  # 硬件画像缓存不落真实家目录
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo", "--goal", "客服"]) == 0
    monkeypatch.setattr(hardware, "profile", lambda *args, **kwargs: CARD_12G)
    return tmp_path


def _project_yaml(workspace: Path) -> Path:
    return workspace / "projects" / "demo" / "project.yaml"


def test_select_dry_run_prints_card_and_keeps_spec(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _project_yaml(workspace)
    before = path.read_text(encoding="utf-8")
    assert main(["select", "demo"]) == 0
    out = capsys.readouterr().out
    assert "[主推荐]" in out
    assert "4×2+2=10GB" in out  # 显存算式（R1）
    assert "bf16" in out
    assert "[一键确认] ftflow select demo --apply" in out
    assert path.read_text(encoding="utf-8") == before  # dry-run 不写 Spec
    card = workspace / "state" / "recommend" / "demo.json"
    assert card.is_file()


def test_select_apply_writes_spec_and_exits_zero(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["select", "demo", "--apply"]) == 0
    out = capsys.readouterr().out
    assert "[已写入]" in out
    raw = yaml.safe_load(_project_yaml(workspace).read_text(encoding="utf-8"))
    step = raw["training"]["steps"][0]
    assert step["precision"] == "bf16"
    assert step["method"] == "lora"
    assert step["lora"]["rank"] == 16
    assert raw["training"]["target"] == "local"
    assert raw["training"]["hyperparameters"]["grad_accum"] == 16
    assert raw["training"]["backend_options"]["cutoff_len"] == 1024
    # 应用之后 validate 的选型体检不应再报冲突。
    assert main(["validate", "demo"]) == 0
    assert "SEL-WARN" not in capsys.readouterr().out


def test_select_json_envelope(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--json", "select", "demo"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["code"] == 0
    assert payload["data"]["applied"] is False
    assert payload["data"]["choices"][0]["formula"] == "4×2+2=10GB"


def test_select_missing_project_uses_existing_code(workspace: Path) -> None:
    assert main(["select", "nope"]) == 2  # 工程不存在沿既有 2 口径


def test_validate_selector_check_warns_without_touching_file(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """REQ-SEL-006：直填 7B + bf16 LoRA 到 12G 工程 → warning 定位 /training/steps/0，
    含显存算式与三条出路；文件不变，退出码仍 0。"""
    path = _project_yaml(workspace)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["model"]["id"] = "Qwen/Qwen2.5-7B-Instruct"
    raw["training"]["steps"][0]["method"] = "lora"
    raw["training"]["steps"][0]["precision"] = "bf16"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    assert main(["validate", "demo"]) == 0
    out = capsys.readouterr().out
    assert "SEL-WARN /training/steps/0/method" in out
    assert "7×2+2=16GB" in out  # 算式
    assert "主推降级 QLoRA、降基座或换更大显存目标机" in out  # 三条出路
    assert path.read_text(encoding="utf-8") == before  # 体检不改文件


def test_validate_silent_when_spec_matches_recommendation(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """已显式填的字段与推荐一致时不产生体检噪音。"""
    path = _project_yaml(workspace)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["training"]["steps"][0]["method"] = "lora"
    raw["training"]["steps"][0]["precision"] = "bf16"
    raw["training"]["steps"][0]["lora"] = {"rank": 16, "alpha": 32,
                                           "target_modules": "all_linear"}
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert main(["validate", "demo"]) == 0
    assert "SEL-WARN" not in capsys.readouterr().out
