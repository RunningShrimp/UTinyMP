"""models.is_model_cached 只读容错、防本地目录碰撞与 HF config.json 校验单测。"""

from __future__ import annotations

from pathlib import Path

import pytest

from ftflow.core import models, settings
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace


def _make_snapshot(root: Path, *, with_config: bool) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if with_config:
        (root / "config.json").write_text("{}", encoding="utf-8")
    return root


def test_is_model_cached_resilient_and_no_local_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """损坏 settings.json 或 OSError 兜底返回 False；同名 cwd 目录不误判；HF 需 config.json。"""
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    ms_cache = tmp_path / "ms_cache"
    hf_home = tmp_path / "hf_home"
    monkeypatch.setenv(models.MODELSCOPE_CACHE_ENV, str(ms_cache))
    monkeypatch.setenv(models.HF_HOME_ENV, str(hf_home))

    # 1) 工作目录存在与 Hub ID 同名目录：不得误判为已缓存
    fake_cwd = tmp_path / "cwd"
    (fake_cwd / "Qwen" / "Qwen3-4B").mkdir(parents=True)
    monkeypatch.chdir(fake_cwd)
    assert models.is_model_cached(ws, "Qwen/Qwen3-4B") is False

    # 2) 损坏 settings.json：只读兜底返回 False 不崩溃
    (ws / "state" / "settings.json").write_text("{broken json", encoding="utf-8")
    assert models.is_model_cached(ws, "Qwen/Qwen3-4B") is False

    # 3) effective_cache_root 抛出 OSError：兜底返回 False
    def _boom(_root: Path) -> Path:
        raise OSError("permission denied")

    monkeypatch.setattr(settings, "effective_cache_root", _boom)
    assert models.is_model_cached(ws, "Qwen/Qwen3-4B") is False

    # 4) effective_cache_root 抛出 FtwError 且缓存存在：正常回退默认/环境缓存
    def _ftw_boom(_root: Path) -> Path:
        raise FtwError("corrupt settings")

    monkeypatch.setattr(settings, "effective_cache_root", _ftw_boom)
    # 5) HF 快照缺少 config.json → False
    _make_snapshot(
        hf_home / "hub" / "models--Qwen--Qwen3-4B" / "snapshots" / "rev1",
        with_config=False,
    )
    assert models.is_model_cached(ws, "Qwen/Qwen3-4B") is False

    # 6) hf_id=None 回退使用 model_id 探测 HF 缓存，补上 config.json 后 → True
    _make_snapshot(
        hf_home / "hub" / "models--Qwen--Qwen3-4B" / "snapshots" / "rev2",
        with_config=True,
    )
    assert models.is_model_cached(ws, "Qwen/Qwen3-4B", hf_id=None) is True

    # 7) 显式 hf_id 与 model_id 不同时按 hf_id 命中 HF 缓存
    _make_snapshot(
        hf_home / "hub" / "models--THUDM--glm-4-9b-chat" / "snapshots" / "main",
        with_config=True,
    )
    assert models.is_model_cached(ws, "ZhipuAI/glm-4-9b-chat", hf_id="THUDM/glm-4-9b-chat") is True

    # 8) 非法/穿越 Hub ID 直接返回 False
    assert models.is_model_cached(ws, "../escape") is False
    assert models.is_model_cached(ws, "/abs/path") is False
    assert models.is_model_cached(ws, "") is False

    # 9) ModelScope 缓存命中（含 workspace cache）
    ws_ok = tmp_path / "ws_ok"
    init_workspace(ws_ok, "ws_ok")
    monkeypatch.setattr(settings, "effective_cache_root", lambda _r: ws_ok / "cache")
    _make_snapshot(
        ws_ok / "cache" / "models" / "Qwen--Qwen3-8B" / "snapshots" / "v1",
        with_config=True,
    )
    assert models.is_model_cached(ws_ok, "Qwen/Qwen3-8B") is True


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "\t",
        "\x1b",
        "Qwen/Qwen3-4B\t",
        "Qwen/Qwen3-4B\n",
        "Qwen/Qwen3-4B --flag",
        " Qwen/Qwen3-4B",
        "/etc/passwd",
        "~/foo",
        "..\\..\\secret",
        "org/../secret",
        "Qwen/Qwen3\x7f-4B",
    ],
)
def test_is_safe_hub_id_rejects_control_whitespace_and_traversal(bad_id: str) -> None:
    assert models.is_safe_hub_id(bad_id) is False


def test_is_safe_hub_id_accepts_normal_ids() -> None:
    assert models.is_safe_hub_id("Qwen/Qwen3-4B") is True
    assert models.is_safe_hub_id("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B") is True
    assert models.is_safe_hub_id("ZhipuAI/GLM-4-9B-0414") is True


def test_workspace_hf_cache_and_two_pass_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    hf_home = tmp_path / "hf_home"
    monkeypatch.setenv(models.HF_HOME_ENV, str(hf_home))
    monkeypatch.delenv(models.HF_HUB_CACHE_ENV, raising=False)

    incomplete = ws / "cache" / "hf" / "hub" / "models--Org--Model" / "snapshots" / "rev-0"
    complete_env = hf_home / "hub" / "models--Org--Model" / "snapshots" / "rev-1"
    _make_snapshot(incomplete, with_config=False)
    _make_snapshot(complete_env, with_config=True)
    assert models.resolve_snapshot("Org/Model", "hf", ws / "cache") == complete_env

    complete_ws = ws / "cache" / "hf" / "hub" / "models--Org--Model" / "snapshots" / "rev-2"
    _make_snapshot(complete_ws, with_config=True)
    assert models.resolve_snapshot("Org/Model", "hf", ws / "cache") == complete_ws
    assert models.is_model_cached(ws, "Org/Model") is True


def test_model_cache_info_fields_and_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    hf_hub = tmp_path / "hf_hub"
    ms_cache = tmp_path / "ms_cache"
    monkeypatch.setenv(models.HF_HUB_CACHE_ENV, str(hf_hub))
    monkeypatch.setenv(models.MODELSCOPE_CACHE_ENV, str(ms_cache))

    miss = models.model_cache_info(ws, "Org/Missing", source="hf")
    assert miss == {
        "cached": False,
        "source": "hf",
        "path": None,
        "revision": None,
        "files": 0,
        "bytes": 0,
        "has_config": False,
    }

    snap = ws / "cache" / "hf" / "hub" / "models--Org--Demo" / "snapshots" / "rev-abc"
    _make_snapshot(snap, with_config=True)
    (snap / "weights.bin").write_bytes(b"12345")
    info = models.model_cache_info(ws, "Org/Demo", source="hf")
    assert info["cached"] is True
    assert info["source"] == "hf"
    assert info["path"] == str(snap)
    assert info["revision"] == "rev-abc"
    assert info["files"] == 2
    assert info["bytes"] == 7
    assert info["has_config"] is True

    # Corrupt settings.json must not raise.
    (ws / "state" / "settings.json").write_text("{broken", encoding="utf-8")
    env_snap = hf_hub / "models--Org--Env" / "snapshots" / "main"
    _make_snapshot(env_snap, with_config=True)
    env_info = models.model_cache_info(ws, "Org/Env", source="hf")
    assert env_info["cached"] is True
    assert env_info["path"] == str(env_snap)


def test_models_strict_validators_exposed() -> None:
    assert models.validate_strict_hub_id("Org/Name") == "Org/Name"
    assert models.validate_revision("rev_1.0-rc") == "rev_1.0-rc"
    with pytest.raises(FtwError):
        models.validate_strict_hub_id("Org/Name?q=1")
    with pytest.raises(FtwError):
        models.validate_revision("..")
