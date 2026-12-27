"""可视化配置写回、模型目录 API、漂移冲突与无环锁契约单测（REQ-SEL-101/102）。"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import drift, edits, generator, hardware, jobs, models, selector
from ftflow.core.errors import ERROR_APPROVAL_REQUIRED, EXIT_APPROVAL, EXIT_VERIFY
from ftflow.core.spec import load_project, patch_spec
from ftflow.core.workspace import init_workspace, new_project

CARD_12G = hardware.HardwareProfile(
    target="local",
    accelerator="cuda",
    gpu_name="NVIDIA GeForce RTX 4070 Ti",
    vram_total_mib=12282,
    compute_capability=8.9,
    bf16_supported=True,
    collected_at="2026-12-26T00:00:00+00:00",
)

CARD_MPS_24G = hardware.HardwareProfile(
    target="local",
    accelerator="mps",
    memory_gb=24,
    bf16_supported=True,
    arch="arm64",
    collected_at="2026-12-26T00:00:00+00:00",
)


def _setup_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(models.MODELSCOPE_CACHE_ENV, str(tmp_path / "ms_empty"))
    monkeypatch.setenv(models.HF_HOME_ENV, str(tmp_path / "hf_empty"))
    init_workspace(tmp_path, "ws")
    proj_dir = new_project(tmp_path, "demo", "客服问答", None)
    edits.baseline_init(proj_dir)
    monkeypatch.setattr(hardware, "profile", lambda *args, **kwargs: CARD_12G)
    return tmp_path, proj_dir


def _hand_edit_recipe(proj_dir: Path, line_suffix: str = "\n# manual edit\n") -> None:
    target = proj_dir / "train" / "recipe.yaml"
    target.write_text(target.read_text(encoding="utf-8") + line_suffix, encoding="utf-8")


def test_generator_has_no_drift_or_runner_import() -> None:
    """generator.py 不得导入 drift 或 runner（防止模块级/函数级环依赖）。"""
    path = Path(generator.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.endswith((".drift", ".runner"))
                assert alias.name not in {"drift", "runner"}
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.endswith((".drift", ".runner"))
            assert mod not in {"drift", "runner"}
            imported = {alias.name for alias in node.names}
            assert "drift" not in imported
            assert "runner" not in imported


def test_models_catalog_filtering_mps_feasibility_and_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /api/models/catalog 覆盖五系列过滤、MPS 不推荐 qlora、并容错缓存探测。"""
    root, _proj = _setup_workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(hardware, "profile", lambda *args, **kwargs: CARD_MPS_24G)
    client = TestClient(create_app(root))
    (root / "state" / "settings.json").write_text("{invalid", encoding="utf-8")
    resp = client.get("/api/models/catalog")
    assert resp.status_code == 200
    body = resp.json()
    assert body["series"] == ["Qwen", "DeepSeek", "Llama", "Gemma", "GLM"]
    assert body["accelerator"] == "mps"
    assert body["budget_gb"] == 14.4
    assert all(m["recommended_method"] != "qlora" for m in body["models"])
    assert all(m["cached"] is False for m in body["models"])

    glm_resp = client.get("/api/models/catalog?series=GLM").json()
    assert glm_resp["models"]
    assert all(m["series"] == "GLM" and m["liger_supported"] is False for m in glm_resp["models"])

    tiny_resp = client.get("/api/models/catalog?tier=tiny&q=qwen3").json()
    assert any(m["id"] == "Qwen/Qwen3-1.7B" for m in tiny_resp["models"])


def test_put_config_validation_and_explicit_mps_qlora(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """严格边界校验（422）；MPS 仅拦截显式 method=qlora，method=None 允许保存并给警告。"""
    root, proj_dir = _setup_workspace(tmp_path, monkeypatch)
    client = TestClient(create_app(root))

    bad_payloads: list[dict[str, Any]] = [
        {"cutoff_len": 500},
        {"scheduler": "unknown_sched"},
        {"efficiency": {"bogus": True}},
        {"epochs": 0},
        {"epochs": True},
        {"warmup_ratio": 0.9},
        {"extra_key": 1},
    ]
    for idx, bad in enumerate(bad_payloads):
        res = client.put(
            "/api/projects/demo/config",
            json=bad,
            headers={"Idempotency-Key": f"bad-{idx}"},
        )
        assert res.status_code == 422, f"expected 422 for {bad}, got {res.status_code}: {res.text}"

    # 切到 MPS 24G：默认工程 method 仍为 qlora
    monkeypatch.setattr(hardware, "profile", lambda *args, **kwargs: CARD_MPS_24G)
    explicit = client.put(
        "/api/projects/demo/config",
        json={"method": "qlora"},
        headers={"Idempotency-Key": "mps-explicit"},
    )
    assert explicit.status_code == 422

    # 释放了幂等键，同键可重试合法配置
    implicit = client.put(
        "/api/projects/demo/config",
        json={"epochs": 2, "cutoff_len": 512, "efficiency": {"liger": False}},
        headers={"Idempotency-Key": "mps-explicit"},
    )
    assert implicit.status_code == 200
    body = implicit.json()
    assert body["ok"] is True
    assert body["warnings"]
    assert any("qlora" in w for w in body["warnings"])
    assert body["drift_after"]["has_drift"] is False
    loaded, errors = load_project(proj_dir / "project.yaml")
    assert not errors
    assert loaded.training.hyperparameters["epochs"] == 2


def test_put_config_spec_ahead_and_unrelated_pipeline_drift_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """干净 SPEC_AHEAD 与无关 pipeline 漂移不阻断保存，也不导致 drift_after 失败。"""
    root, proj_dir = _setup_workspace(tmp_path, monkeypatch)
    # Spec 先改（配方文件仍是基线内容 → SPEC_AHEAD）
    patch_spec(proj_dir, {"training": {"hyperparameters": {"epochs": 4}}})
    # 手改 pipeline（非配方文件）
    pipeline_path = proj_dir / "pipelines" / "data_pipeline.yaml"
    pipeline_path.write_text(
        pipeline_path.read_text(encoding="utf-8") + "# pipeline note\n", encoding="utf-8"
    )
    # 确认确实存在 pipeline 漂移（通过改写 params）
    raw_pipe = yaml.safe_load(pipeline_path.read_text(encoding="utf-8"))
    raw_pipe["steps"][0]["with"] = {"custom": 1}
    pipeline_path.write_text(yaml.safe_dump(raw_pipe, allow_unicode=True), encoding="utf-8")
    assert any(
        e.file == "pipelines/data_pipeline.yaml" for e in drift.detect_drift(proj_dir).drifts
    )

    client = TestClient(create_app(root))
    res = client.put(
        "/api/projects/demo/config",
        json={"epochs": 3, "lr": 1.0e-4, "model_id": "Qwen/Qwen3-4B"},
        headers={"Idempotency-Key": "ahead-1"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["drift_after"]["has_drift"] is False
    assert body["drift_after"]["count"] == 0
    assert body["spec"]["model"]["id"] == "Qwen/Qwen3-4B"


def test_put_config_conflict_409_release_and_force_overwrite_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """手改/adopted 配方未确认返 409 且释放幂等键；force_overwrite 清 sidecar 与 adopted。"""
    root, proj_dir = _setup_workspace(tmp_path, monkeypatch)
    _hand_edit_recipe(proj_dir, "\nnum_train_epochs: 9\n")
    generator._adopt_files(proj_dir, ["train/recipe.yaml"])
    sidecar = proj_dir / f"train/recipe.yaml{edits.FTFLOW_NEW_SUFFIX}"
    sidecar.write_text("stale sidecar", encoding="utf-8")
    before_spec = (proj_dir / "project.yaml").read_text(encoding="utf-8")

    client = TestClient(create_app(root))
    conflict = client.put(
        "/api/projects/demo/config",
        json={"epochs": 2},
        headers={"Idempotency-Key": "cfg-conflict"},
    )
    assert conflict.status_code == 409
    cbody = conflict.json()
    assert cbody["type"] == ERROR_APPROVAL_REQUIRED
    assert cbody["code"] == EXIT_APPROVAL
    assert "train/recipe.yaml" in cbody["hand_edited_files"]
    assert "train/recipe.yaml" in cbody["adopted_files"]
    assert cbody["drifts"]
    assert (proj_dir / "project.yaml").read_text(encoding="utf-8") == before_spec

    # 幂等键已释放，同一键带 force_overwrite=True 应能通过（指纹不同需新键）
    forced = client.put(
        "/api/projects/demo/config",
        json={"epochs": 2, "force_overwrite": True},
        headers={"Idempotency-Key": "cfg-force"},
    )
    assert forced.status_code == 200, forced.text
    fbody = forced.json()
    assert fbody["drift_after"]["has_drift"] is False
    assert "train/recipe.yaml" not in generator.adopted_files(proj_dir)
    assert not sidecar.exists()
    states = edits.classify_files(proj_dir, load_project(proj_dir / "project.yaml")[0])
    assert states["train/recipe.yaml"] == edits.FileState.GENERATED_CLEAN
    assert states["recipes/llamafactory_sft.yaml"] == edits.FileState.GENERATED_CLEAN

    # 释放验证：先前因 409 冲突而释放的 cfg-conflict 键现可携带新请求体直接成功返回 200
    retry_conflict = client.put(
        "/api/projects/demo/config",
        json={"epochs": 2, "force_overwrite": True},
        headers={"Idempotency-Key": "cfg-conflict"},
    )
    assert retry_conflict.status_code == 200


def test_put_config_rolled_back_returns_422_and_preserves_adopted_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """apply_regeneration 回滚时返回 422 (code 12)，且不清理 adopted 与 .ftflow-new。"""
    root, proj_dir = _setup_workspace(tmp_path, monkeypatch)
    generator._adopt_files(proj_dir, ["train/recipe.yaml"])
    sidecar = proj_dir / f"train/recipe.yaml{edits.FTFLOW_NEW_SUFFIX}"
    sidecar.write_text("keep me", encoding="utf-8")

    seen_lock_held: list[bool] = []

    def _fake_regen(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_lock_held.append(bool(kwargs.get("lock_held")))
        return {
            "edit_id": "edit-rb",
            "written": [],
            "verify_passed": False,
            "commit": "",
            "rolled_back": True,
            "verify_report": "verify.json",
        }

    monkeypatch.setattr(edits, "apply_regeneration", _fake_regen)
    client = TestClient(create_app(root))
    res = client.put(
        "/api/projects/demo/config",
        json={"epochs": 2, "force_overwrite": True},
        headers={"Idempotency-Key": "cfg-rb"},
    )
    assert res.status_code == 422
    assert res.json()["code"] == EXIT_VERIFY
    assert seen_lock_held == [True]
    assert "train/recipe.yaml" in generator.adopted_files(proj_dir)
    assert sidecar.is_file()


def test_config_idempotency_scope_cleared_on_project_purge_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """config:update:<slug> 精确匹配清理，不误伤前缀重叠工程。"""
    root, _proj = _setup_workspace(tmp_path, monkeypatch)
    jobs.idempotency_claim(root, "config:update:demo", "k1", fingerprint="h1")
    jobs.idempotency_claim(root, "config:update:demo-2", "k2", fingerprint="h2")
    removed = jobs.clear_project_idempotency(root, "demo")
    assert removed == 1
    found_demo, _ = jobs.idempotency_lookup(root, "config:update:demo", "k1", fingerprint="h1")
    found_other, _ = jobs.idempotency_lookup(root, "config:update:demo-2", "k2", fingerprint="h2")
    assert found_demo is False
    assert found_other is True


def test_apply_visual_config_idempotency_and_selector_catalog_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同键重放返回 cached 结果且不重复写盘；推荐与目录参数量一致。"""
    root, _proj = _setup_workspace(tmp_path, monkeypatch)
    client = TestClient(create_app(root))
    first = client.put(
        "/api/projects/demo/config",
        json={"epochs": 3},
        headers={"Idempotency-Key": "replay-1"},
    )
    assert first.status_code == 200
    second = client.put(
        "/api/projects/demo/config",
        json={"epochs": 3},
        headers={"Idempotency-Key": "replay-1"},
    )
    assert second.status_code == 200
    assert second.json()["replayed"] is True

    # 所有 DEFAULT_CANDIDATES 都在 MODEL_CATALOG 中且 params_b 一致
    by_id = {m.id: m for m in selector.MODEL_CATALOG}
    for cand in selector.DEFAULT_CANDIDATES:
        assert cand.id in by_id
        assert by_id[cand.id].params_b == cand.params_b


def test_put_config_active_job_409_and_drift_checker_inside_dual_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """活跃任务返 409 (code 17) 并释放幂等键；drift_checker 必须在双锁内运行。"""
    from ftflow.core import locks
    from ftflow.core.errors import EXIT_CONCURRENT

    root, _proj = _setup_workspace(tmp_path, monkeypatch)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.sft", "train", f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)

    client = TestClient(create_app(root))
    blocked = client.put(
        "/api/projects/demo/config",
        json={"epochs": 2},
        headers={"Idempotency-Key": "busy-key"},
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == EXIT_CONCURRENT

    # 结束后同键可重试
    jobs.mark_finished(root, job_id, exit_code=0)

    checked_held: list[bool] = []

    def _checking_drift(proj_dir: Path) -> list[dict[str, Any]]:
        from ftflow.core.errors import FtwError

        for lock_name in ("project-demo", "edit:demo"):
            try:
                with locks.acquire(root, (lock_name,)):
                    checked_held.append(False)
            except FtwError as exc:
                checked_held.append(exc.code == EXIT_CONCURRENT)
        return [e.to_dict() for e in drift.detect_drift(proj_dir).drifts]

    result = generator.apply_visual_config(
        root,
        "demo",
        generator.VisualConfigPatch(epochs=2),
        options=generator.ApplyConfigOptions(drift_checker=_checking_drift),
    )
    assert result["ok"] is True
    assert checked_held and all(checked_held)

    retry = client.put(
        "/api/projects/demo/config",
        json={"epochs": 2},
        headers={"Idempotency-Key": "busy-key"},
    )
    assert retry.status_code == 200


@pytest.mark.parametrize(
    "bad_id",
    [
        "\t",
        "\x1b",
        "Qwen/Qwen3-4B\t",
        "Qwen/Qwen3-4B --flag",
        "/etc/passwd",
        "~/foo",
        "..\\..\\secret",
    ],
)
def test_put_config_rejects_unsafe_model_id_and_local_to_hub_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_id: str
) -> None:
    """非 local 来源拒绝控制字符/空白/绝对路径/穿越；local→modelscope 时复校原 model.id。"""
    root, proj_dir = _setup_workspace(tmp_path, monkeypatch)
    client = TestClient(create_app(root))
    res = client.put(
        "/api/projects/demo/config",
        json={"model_id": bad_id, "model_source": "modelscope"},
        headers={"Idempotency-Key": f"bad-model-{hash(bad_id)}"},
    )
    assert res.status_code == 422, f"{bad_id!r} should fail 422, got {res.status_code}: {res.text}"

    # local 来源允许本地路径，但仍拒控制字符
    ctrl = client.put(
        "/api/projects/demo/config",
        json={"model_id": "/models/qwen\x1b", "model_source": "local"},
        headers={"Idempotency-Key": f"bad-local-{hash(bad_id)}"},
    )
    assert ctrl.status_code == 422

    # 先设为 local + /models/qwen，再只切 model_source -> modelscope（model_id=None）须拦截
    ok_local = client.put(
        "/api/projects/demo/config",
        json={"model_id": "/models/qwen", "model_source": "local"},
        headers={"Idempotency-Key": f"ok-local-{hash(bad_id)}"},
    )
    assert ok_local.status_code == 200
    switch = client.put(
        "/api/projects/demo/config",
        json={"model_source": "modelscope"},
        headers={"Idempotency-Key": f"bad-switch-{hash(bad_id)}"},
    )
    assert switch.status_code == 422
    assert load_project(proj_dir / "project.yaml")[0].model.source == "local"


def test_put_config_scrubs_drift_after_on_immediate_and_replay_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PUT /config 200 路径与幂等重放均必须脱敏 drift_after.drifts 内的工作区绝对路径。"""
    root, _proj = _setup_workspace(tmp_path, monkeypatch)
    secret_path = str(root.resolve() / "projects" / "demo" / "train" / "recipe.yaml")
    monkeypatch.setattr(
        drift,
        "detect_drift",
        lambda _p: drift.DriftReport(
            drifts=(
                drift.DriftEntry(
                    file="train/recipe.yaml",
                    pointer="/training/hyperparameters/epochs",
                    key="num_train_epochs",
                    spec_value=2,
                    code_value=f"leaked:{secret_path}",
                ),
            )
        ),
    )
    # force_overwrite=True 放行前置检查，让 drift_after 返回带路径的伪造漂移条目
    client = TestClient(create_app(root))
    first = client.put(
        "/api/projects/demo/config",
        json={"epochs": 2, "force_overwrite": True},
        headers={"Idempotency-Key": "scrub-1"},
    )
    assert first.status_code == 200
    assert str(root.resolve()) not in first.text
    assert "/projects/demo/train/recipe.yaml" in first.text

    second = client.put(
        "/api/projects/demo/config",
        json={"epochs": 2, "force_overwrite": True},
        headers={"Idempotency-Key": "scrub-1"},
    )
    assert second.status_code == 200
    assert second.json()["replayed"] is True
    assert str(root.resolve()) not in second.text


def test_catalog_q_max_length_422_and_symlink_sidecar_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /api/models/catalog?q=超长返 422；_clear_sidecars_and_adopted 拒符号链接 sidecar。"""
    from ftflow.core.errors import EXIT_CONFIG, FtwError

    root, proj_dir = _setup_workspace(tmp_path, monkeypatch)
    client = TestClient(create_app(root))
    res = client.get(f"/api/models/catalog?q={'a' * 129}")
    assert res.status_code == 422

    outside = tmp_path / "outside.txt"
    outside.write_text("do not delete", encoding="utf-8")
    sidecar = proj_dir / f"train/recipe.yaml{edits.FTFLOW_NEW_SUFFIX}"
    sidecar.symlink_to(outside)
    with pytest.raises(FtwError) as caught:
        generator._clear_sidecars_and_adopted(proj_dir, ["train/recipe.yaml"], {})
    assert caught.value.code == EXIT_CONFIG
    assert outside.is_file()
    assert sidecar.is_symlink()


