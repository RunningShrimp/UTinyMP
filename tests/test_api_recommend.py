"""GET /projects/{name}/recommend：dry-run 不写 Spec、apply 落字段、404、
unsupported 进响应、推荐卡落盘（11a / 03-selector §4/§5、REQ-SEL-001）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import hardware
from ftflow.core.spec import validate_mapping
from ftflow.core.workspace import init_workspace, new_project

# 12G 单卡（CC 8.9）：REQ-SEL-001 的目标机口径（预算 12G×0.9=10.8GB）。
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
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服", None)
    monkeypatch.setattr(hardware, "profile", lambda *args, **kwargs: CARD_12G)
    return tmp_path


def test_recommend_dry_run_returns_choices_without_writing_spec(workspace: Path) -> None:
    path = workspace / "projects" / "demo" / "project.yaml"
    before = path.read_text(encoding="utf-8")
    client = TestClient(create_app(workspace))
    body = client.get("/api/projects/demo/recommend").json()
    assert body["applied"] is False
    assert body["spec_diff"] is None
    assert body["target"] == "local"
    choice = body["choices"][0]
    # 12G 上 bf16 LoRA 可行的最大候选是 Qwen3-4B（4×2+2=10GB ≤ 10.8GB，R0/R1）。
    assert choice["model"] == "Qwen/Qwen3-4B"
    assert choice["method"] == "lora"
    assert choice["precision"] == "bf16"
    assert choice["formula"] == "4×2+2=10GB"
    assert choice["hyperparams"]["rank"] == 16
    assert choice["hyperparams"]["cutoff_len"] == 1024
    for key in ("warnings", "alternatives", "unsupported"):
        assert isinstance(body[key], list)
    assert path.read_text(encoding="utf-8") == before  # dry-run 不写 Spec


def test_recommend_apply_writes_spec_and_returns_diff(workspace: Path) -> None:
    path = workspace / "projects" / "demo" / "project.yaml"
    before_source = yaml.safe_load(path.read_text(encoding="utf-8"))["model"]["source"]
    client = TestClient(create_app(workspace))
    body = client.post(
        "/api/projects/demo/recommend/apply", headers={"Idempotency-Key": "rec-1"}
    ).json()
    assert body["applied"] is True
    locs = {change["loc"] for change in body["spec_diff"]["changes"]}
    assert "/model/id" in locs
    assert "/training/steps/0/precision" in locs
    assert "/training/steps/0/method" in locs
    assert "/training/hyperparameters/scheduler" in locs
    assert "/training/hyperparameters/warmup_ratio" in locs
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["model"]["id"] == "Qwen/Qwen3-4B"
    assert raw["model"]["source"] == before_source
    step = raw["training"]["steps"][0]
    assert step["precision"] == "bf16"
    assert step["method"] == "lora"
    assert step["lora"] == {"rank": 16, "alpha": 32, "target_modules": "all_linear"}
    training = raw["training"]
    # Qwen3-4B 在 Liger 支持列表且 CC 8.9 ≥ 8.0：liger/fa2 开（R4）；packing 缺 p95 关。
    assert training["efficiency"] == {
        "liger": True,
        "flash_attn": True,
        "packing": False,
        "offload_optimizer": False,
    }
    assert training["target"] == "local"
    assert training["hyperparameters"]["epochs"] == 3  # 样本数未知 → <1k 档（R5）
    assert training["hyperparameters"]["batch_size"] == 1
    assert training["hyperparameters"]["grad_accum"] == 16
    assert training["hyperparameters"]["scheduler"] == "cosine"
    assert training["hyperparameters"]["warmup_ratio"] == 0.03
    assert training["backend_options"]["cutoff_len"] == 1024
    assert validate_mapping(raw) == []  # 写完必须仍然合法


def test_recommend_apply_is_idempotent(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.core import generator

    calls = 0
    real_apply = generator.apply_recommendation

    def spy_apply(*args: object, **kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return real_apply(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(generator, "apply_recommendation", spy_apply)
    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "rec-idem"}
    first = client.post("/api/projects/demo/recommend/apply", headers=headers).json()
    assert first["spec_diff"]["changes"]
    assert calls == 1

    # 同键重放：不重复执行 apply_recommendation，返回首次结果并标记 replayed=True
    second = client.post("/api/projects/demo/recommend/apply", headers=headers).json()
    assert second["replayed"] is True
    assert second["spec_diff"] == first["spec_diff"]
    assert calls == 1

    # 同键异体（换 target）：409 冲突
    conflict = client.post(
        "/api/projects/demo/recommend/apply?target=lab", headers=headers
    )
    assert conflict.status_code == 409
    assert calls == 1

    # 换新键再应用：Spec 已更新，diff 为空
    fresh = client.post(
        "/api/projects/demo/recommend/apply", headers={"Idempotency-Key": "rec-idem-2"}
    ).json()
    assert fresh["spec_diff"]["changes"] == []
    assert calls == 2


def test_recommend_apply_releases_key_on_failure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = workspace / "projects" / "demo" / "project.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    original_task = raw["training"]["steps"][0]["task"]
    raw["training"]["steps"][0]["task"] = "orpo"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")

    client = TestClient(create_app(workspace))
    headers = {"Idempotency-Key": "rec-retry"}
    denied = client.post("/api/projects/demo/recommend/apply", headers=headers)
    assert denied.status_code == 422

    # 失败释放键后，修好 Spec 可用同一键重试成功
    raw["training"]["steps"][0]["task"] = original_task
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    retried = client.post("/api/projects/demo/recommend/apply", headers=headers)
    assert retried.status_code == 200
    assert retried.json()["applied"] is True



def test_recommend_missing_project_is_404(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    response = client.get("/api/projects/nope/recommend")
    assert response.status_code == 404
    assert response.json()["type"] == "urn:ftflow:error:not-found"


def test_recommend_unsupported_task_goes_into_response(workspace: Path) -> None:
    path = workspace / "projects" / "demo" / "project.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["training"]["steps"][0]["task"] = "orpo"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    client = TestClient(create_app(workspace))
    body = client.get("/api/projects/demo/recommend").json()
    assert body["choices"] == []
    assert body["unsupported"]
    assert "task=orpo" in body["unsupported"][0]["message"]
    # unsupported 没有主推荐可写：apply 拒绝且不落盘。
    denied = client.post(
        "/api/projects/demo/recommend/apply", headers={"Idempotency-Key": "rec-orpo"}
    )
    assert denied.status_code == 422


def test_recommend_persists_card_to_state(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    client.get("/api/projects/demo/recommend")
    card = workspace / "state" / "recommend" / "demo.json"
    assert card.is_file()
    data = json.loads(card.read_text(encoding="utf-8"))
    assert data["applied"] is False
    assert data["choices"]
    client.post(
        "/api/projects/demo/recommend/apply", headers={"Idempotency-Key": "rec-card"}
    )
    data = json.loads(card.read_text(encoding="utf-8"))
    assert data["applied"] is True  # 两种模式都刷新同一张卡


def test_recommend_target_param_is_echoed(workspace: Path) -> None:
    client = TestClient(create_app(workspace))
    body = client.get("/api/projects/demo/recommend?target=lab").json()
    assert body["target"] == "lab"  # 画像取远端别名（测试里 profile 已打桩）


def test_recommend_apply_requires_idempotency_key(workspace: Path) -> None:
    """写口不能裸奔：没有 Idempotency-Key 直接 400，且不改 Spec。"""
    path = workspace / "projects" / "demo" / "project.yaml"
    before = path.read_text(encoding="utf-8")
    client = TestClient(create_app(workspace))
    response = client.post("/api/projects/demo/recommend/apply")
    assert response.status_code == 400
    assert path.read_text(encoding="utf-8") == before


def test_recommend_get_rejects_apply_query(workspace: Path) -> None:
    """旧的 GET?apply=true 不再静默当 dry-run，明确指向 POST。"""
    client = TestClient(create_app(workspace))
    response = client.get("/api/projects/demo/recommend?apply=true")
    assert response.status_code == 422
    assert "POST" in response.json()["detail"]


def test_recommend_maps_ftw_error_instead_of_500(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /recommend 捕获 FtwError 转 Problem Details（404/502），不再返 500。"""
    from ftflow.core.errors import EXIT_REMOTE_UNREACHABLE, FtwError
    from ftflow.deploy import remote

    client = TestClient(create_app(workspace))
    monkeypatch.setattr(
        hardware,
        "profile",
        lambda *a, **kw: (_ for _ in ()).throw(remote.RemoteNotFound("ghost")),
    )
    not_found = client.get("/api/projects/demo/recommend?target=ghost")
    assert not_found.status_code == 404

    monkeypatch.setattr(
        hardware,
        "profile",
        lambda *a, **kw: (_ for _ in ()).throw(
            FtwError("SSH 不可达", code=EXIT_REMOTE_UNREACHABLE)
        ),
    )
    unreachable = client.get("/api/projects/demo/recommend?target=lab")
    assert unreachable.status_code == 502


def test_recommend_enriches_payload_and_handles_empty_choices(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /recommend 增量返回 hardware/budget_gb/explanation/ETA/presets/cached_models；
    choices 为空时返回 None/[] 且不报错。"""
    client = TestClient(create_app(workspace))
    body = client.get("/api/projects/demo/recommend").json()
    assert body["hardware"]["accelerator"] == "cuda"
    assert body["budget_gb"] == 10.8
    assert isinstance(body["explanation"], str)
    assert body["choices"][0]["model"] in body["explanation"]
    assert isinstance(body["estimated_minutes"], (int, float))
    assert [p["id"] for p in body["presets"]] == ["speed", "balanced", "quality"]
    assert all(p["model"] == body["choices"][0]["model"] for p in body["presets"])
    assert isinstance(body["cached_models"], list)

    cpu = hardware.HardwareProfile(target="local", accelerator="cpu")
    monkeypatch.setattr(hardware, "profile", lambda *args, **kwargs: cpu)
    empty = client.get("/api/projects/demo/recommend").json()
    assert empty["choices"] == []
    assert empty["explanation"] is None
    assert empty["estimated_minutes"] is None
    assert empty["presets"] == []
    assert empty["cached_models"] == []

