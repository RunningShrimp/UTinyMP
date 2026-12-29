"""W5-2 基座换代一键重训回归套件单测：规划、三方对比、不可变报告、幂等与边界安全。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ftflow.api.app import create_app
from ftflow.core import fs, hardware, upgrade_regression
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.workspace import init_workspace, new_project


def _make_workspace(tmp_path: Path) -> tuple[Path, Path, TestClient]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "升级回归测试", "Qwen/Qwen2.5-7B-Instruct")
    app = create_app(root, token="api-secret")
    client = TestClient(app)
    client.headers.update({"Authorization": "Bearer api-secret"})
    return root, project, client


def _set_project_model(project: Path, model_id: str, source: str = "modelscope") -> None:
    spec_path = project / "project.yaml"
    lines = spec_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    in_model = False
    for line in lines:
        if line.startswith("model:"):
            in_model = True
        elif in_model and line and not line.startswith(" "):
            in_model = False
        if in_model and line.strip().startswith("id:"):
            out.append(f"  id: {model_id}")
        elif in_model and line.strip().startswith("source:"):
            out.append(f"  source: {source}")
        else:
            out.append(line)
    spec_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _write_test_jsonl(project: Path, rows: list[dict[str, Any]]) -> tuple[Path, str]:
    path = project / upgrade_regression.TEST_DATASET_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(content, encoding="utf-8")
    return path, hashlib.sha256(content.encode("utf-8")).hexdigest()


def _snap(
    label: str,
    model_id: str,
    metrics: dict[str, Any],
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "label": label,
        "model_id": model_id,
        "metrics": metrics,
        "samples": samples or [],
    }


def _fake_hw(
    target: str, accel: str, vram_mib: int | None = None, mem_gb: int | None = None
) -> hardware.HardwareProfile:
    return hardware.HardwareProfile(
        target=target,
        accelerator=accel,  # type: ignore[arg-type]
        vram_total_mib=vram_mib,
        memory_gb=mem_gb,
        compute_capability=8.9 if accel == "cuda" else None,
        bf16_supported=True,
    )


def test_plan_readonly_frozen_hash_and_three_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, client = _make_workspace(tmp_path)
    spec_before = (project / "project.yaml").read_bytes()
    test_path, expected_sha = _write_test_jsonl(
        project, [{"prompt": "p1", "gold": "g1"}, {"prompt": "p2", "gold": "g2"}]
    )
    test_before = test_path.read_bytes()
    monkeypatch.setattr(hardware, "load_cached", lambda t: _fake_hw(t, "cuda", 24576))

    resp = client.post(
        "/api/projects/demo/upgrade-regression/plan",
        json={"new_model_id": "Qwen/Qwen3.5-4B", "new_model_source": "modelscope"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["read_only"] is True
    assert body["frozen_test"]["present"] is True
    assert body["frozen_test"]["sha256"] == expected_sha
    assert body["frozen_test"]["rows"] == 2
    assert body["vram_fit"]["fits"] is True
    assert body["vram_fit"]["recommended_method"] == "lora"
    assert len(body["steps"]) == 3
    assert all(
        s["output_dir"].startswith("experiments/upgrade_regression/")
        and s["mutates_project_yaml"] is False
        for s in body["steps"]
    )
    codes = {w["code"] for w in body["migration_warnings"]}
    assert "qwen_thinking_template_migration" in codes
    assert (project / "project.yaml").read_bytes() == spec_before
    assert test_path.read_bytes() == test_before
    assert not (project / upgrade_regression.REPORTS_REL_DIR).exists()
    assert not (root / "projects" / "demo" / upgrade_regression.EXPERIMENTS_REL_DIR).exists()


def test_plan_migration_warnings_gemma_and_cross_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _make_workspace(tmp_path)
    monkeypatch.setattr(hardware, "load_cached", lambda _t: None)

    _set_project_model(project, "google/gemma-3-4b-it", "hf")
    gemma_plan = upgrade_regression.plan_model_upgrade(
        root,
        "demo",
        upgrade_regression.UpgradePlanRequest(
            new_model_id="LLM-Research/gemma-4-E4B-it", new_model_source="modelscope"
        ),
    )
    gemma_codes = {w["code"] for w in gemma_plan["migration_warnings"]}
    assert {"gemma_template_migration", "modality_change"} <= gemma_codes
    assert gemma_plan["frozen_test"]["present"] is False
    assert any("test.jsonl" in msg for msg in gemma_plan["warnings"])

    _set_project_model(project, "Qwen/Qwen2.5-7B-Instruct", "modelscope")
    ds_plan = upgrade_regression.plan_model_upgrade(
        root,
        "demo",
        upgrade_regression.UpgradePlanRequest(
            new_model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            new_model_source="modelscope",
        ),
    )
    ds_codes = {w["code"] for w in ds_plan["migration_warnings"]}
    assert {"cross_family_template_change", "thinking_tags_enabled"} <= ds_codes


def test_plan_uncatalogued_custom_model_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _project, _client = _make_workspace(tmp_path)
    monkeypatch.setattr(hardware, "load_cached", lambda _t: None)
    c1 = upgrade_regression.plan_model_upgrade(
        root,
        "demo",
        upgrade_regression.UpgradePlanRequest(new_model_id="org/mystery-base"),
    )
    assert c1["new_model"]["in_catalog"] is False
    assert c1["vram_fit"]["params_b_used"] == 4.0
    assert "uncatalogued_model" in {w["code"] for w in c1["migration_warnings"]}
    c2 = upgrade_regression.plan_model_upgrade(
        root,
        "demo",
        upgrade_regression.UpgradePlanRequest(
            new_model_id="/models/my-custom-7b", new_model_source="local"
        ),
    )
    assert c2["vram_fit"]["params_b_used"] == 7.0


def test_plan_vram_overflow_and_mps_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _project, _client = _make_workspace(tmp_path)
    monkeypatch.setattr(hardware, "load_cached", lambda t: _fake_hw(t, "cuda", 8192))
    over = upgrade_regression.plan_model_upgrade(
        root,
        "demo",
        upgrade_regression.UpgradePlanRequest(new_model_id="Qwen/Qwen3-14B"),
    )
    assert over["vram_fit"]["fits"] is False
    assert over["vram_fit"]["recommended_method"] is None
    assert any(
        "超出" in msg and "qlora" not in msg and "lora" not in msg for msg in over["warnings"]
    )

    monkeypatch.setattr(hardware, "load_cached", lambda t: _fake_hw(t, "mps", mem_gb=24))
    mps = upgrade_regression.plan_model_upgrade(
        root,
        "demo",
        upgrade_regression.UpgradePlanRequest(new_model_id="Qwen/Qwen3-4B"),
    )
    assert mps["vram_fit"]["fits"] is False
    assert mps["vram_fit"]["recommended_method"] == "lora"
    assert any("MPS" in msg and "建议改用 lora" in msg for msg in mps["warnings"])
    mps_over = upgrade_regression.plan_model_upgrade(
        root,
        "demo",
        upgrade_regression.UpgradePlanRequest(new_model_id="Qwen/Qwen3-8B"),
    )
    assert mps_over["vram_fit"]["recommended_method"] is None
    assert any("建议换用更小基座" in msg and "建议改用" not in msg for msg in mps_over["warnings"])


def test_compare_two_way_verdicts_and_directions(tmp_path: Path) -> None:
    root, _project, _client = _make_workspace(tmp_path)
    r1 = upgrade_regression.compare_three_way(
        root,
        "demo",
        upgrade_regression.UpgradeCompareRequest(
            old_finetuned=_snap("old", "m1", {"char_f1": 0.70}),
            new_base=_snap("base", "m2", {"char_f1": 0.78}),
            primary_metric="char_f1",
            min_gain=0.05,
            save=False,
        ),
    )
    assert r1["verdict"] == "use_new_base_directly"
    assert r1["metric_deltas"]["char_f1"]["new_base_vs_old"]["gain"] == 0.08

    r2 = upgrade_regression.compare_three_way(
        root,
        "demo",
        upgrade_regression.UpgradeCompareRequest(
            old_finetuned=_snap("old", "m1", {"loss": 1.2}),
            new_base=_snap("base", "m2", {"loss": 1.5}),
            primary_metric="loss",
            min_gain=0.1,
            save=False,
        ),
    )
    assert r2["verdict"] == "need_new_finetune"
    assert r2["metric_deltas"]["loss"]["new_base_vs_old"]["gain"] == -0.3
    assert r2["metric_deltas"]["loss"]["new_base_vs_old"]["improved"] is False


def test_compare_three_way_verdicts_and_directions(tmp_path: Path) -> None:
    root, _project, _client = _make_workspace(tmp_path)
    cases = [
        ("ppl", 2.0, {"ppl": 12.0}, {"ppl": 8.0}, {"ppl": 8.0}, "use_new_base_directly"),
        (
            "char_f1",
            0.05,
            {"char_f1": 0.70},
            {"char_f1": 0.65},
            {"char_f1": 0.82},
            "upgrade_and_finetune",
        ),
        (
            "pass_rate",
            0.05,
            {"pass_rate": 0.80},
            {"pass_rate": 0.70},
            {"pass_rate": 0.81},
            "keep_old",
        ),
    ]
    for metric, min_gain, old_m, base_m, ft_m, expected in cases:
        res = upgrade_regression.compare_three_way(
            root,
            "demo",
            upgrade_regression.UpgradeCompareRequest(
                old_finetuned=_snap("old", "m1", old_m),
                new_base=_snap("base", "m2", base_m),
                new_finetuned=_snap("ft", "m2-ft", ft_m),
                primary_metric=metric,  # type: ignore[arg-type]
                min_gain=min_gain,
                save=False,
            ),
        )
        assert res["verdict"] == expected


def test_compare_inconclusive_branches_and_zero_writes(tmp_path: Path) -> None:
    root, project, _client = _make_workspace(tmp_path)
    cases = [
        (_snap("old", "m1", {"loss": 1.0}), _snap("base", "m2", {"char_f1": 0.8}), None),
        (_snap("old", "m1", {"char_f1": 0.8}), _snap("base", "m2", {"loss": 1.0}), None),
        (
            _snap("old", "m1", {"char_f1": 0.8}),
            _snap("base", "m2", {"char_f1": 0.7}),
            _snap("ft", "m2-ft", {"loss": 0.5}),
        ),
    ]
    for old_s, base_s, ft_s in cases:
        res = upgrade_regression.compare_three_way(
            root,
            "demo",
            upgrade_regression.UpgradeCompareRequest(
                old_finetuned=old_s,
                new_base=base_s,
                new_finetuned=ft_s,
                primary_metric="char_f1",
                save=False,
            ),
        )
        assert res["verdict"] == "inconclusive"
        assert res["saved"] is False
        assert res["report_id"] is None
    assert not (project / upgrade_regression.REPORTS_REL_DIR).exists()
    assert not (root / "agent" / "audit" / "demo.jsonl").exists()


def test_sample_alignment_top5_fallback_and_regression_gate(tmp_path: Path) -> None:
    root, _project, _client = _make_workspace(tmp_path)
    old_samples: list[dict[str, Any]] = []
    ft_samples: list[dict[str, Any]] = []
    # 8 提升 + 8 回退 + 1 重复键 + 1 布尔值（应跳过）
    for i in range(8):
        old_samples.append({"prompt": f"w{i}", "gold": "g", "f1": 0.1})
        ft_samples.append({"prompt": f"w{i}", "gold": "g", "f1": 0.2 + i * 0.1})
        old_samples.append({"prompt": f"r{i}", "gold": "g", "score": 0.9})
        ft_samples.append({"prompt": f"r{i}", "gold": "g", "score": 0.8 - i * 0.1})
    old_samples.extend(
        [
            {"prompt": "dup", "gold": "g", "char_f1": 0.5},
            {"prompt": "dup", "gold": "g", "char_f1": 0.5},
            {"prompt": "bool_case", "gold": "g", "pass": True},
        ]
    )
    ft_samples.extend(
        [
            {"prompt": "dup", "gold": "g", "char_f1": 0.5},
            {"prompt": "dup", "gold": "g", "char_f1": 0.5},
            {"prompt": "bool_case", "gold": "g", "pass": False},
        ]
    )
    res = upgrade_regression.compare_three_way(
        root,
        "demo",
        upgrade_regression.UpgradeCompareRequest(
            old_finetuned=_snap("old", "m1", {"char_f1": 0.5}, old_samples),
            new_base=_snap("base", "m2", {"char_f1": 0.6}, ft_samples),
            new_finetuned=_snap("ft", "m2-ft", {"char_f1": 0.7}, ft_samples),
            primary_metric="char_f1",
            max_regression_rate=0.05,
            save=False,
        ),
    )
    sc = res["sample_comparison"]
    assert sc["aligned_count"] == 19
    assert sc["scored_count"] == 18  # 布尔 pass 被忽略
    assert sc["improved"] == 8 and sc["regressed"] == 8 and sc["unchanged"] == 2
    assert sc["regression_rate"] == round(8 / 18, 4)
    assert len(sc["top_wins"]) == 5
    assert len(sc["top_regressions"]) == 5
    assert sc["top_wins"][0]["prompt"] == "w7"
    assert sc["top_regressions"][0]["prompt"] == "r7"
    # 尽管均值提升，但回归率 > 0.05，应拒绝升级
    assert res["verdict"] == "keep_old"


def test_base_regression_rate_blocks_direct_switch_in_three_way(tmp_path: Path) -> None:
    root, _project, _client = _make_workspace(tmp_path)
    old_s = [{"prompt": f"p{i}", "gold": "g", "char_f1": 0.8} for i in range(4)]
    bad_base = [
        {"prompt": "p0", "gold": "g", "char_f1": 0.2},
        {"prompt": "p1", "gold": "g", "char_f1": 1.0},
        {"prompt": "p2", "gold": "g", "char_f1": 1.0},
        {"prompt": "p3", "gold": "g", "char_f1": 1.0},
    ]
    good_ft = [{"prompt": f"p{i}", "gold": "g", "char_f1": 0.85} for i in range(4)]
    res = upgrade_regression.compare_three_way(
        root,
        "demo",
        upgrade_regression.UpgradeCompareRequest(
            old_finetuned=_snap("old", "m1", {"char_f1": 0.8}, old_s),
            new_base=_snap("base", "m2", {"char_f1": 0.86}, bad_base),
            new_finetuned=_snap("ft", "m2-ft", {"char_f1": 0.85}, good_ft),
            primary_metric="char_f1",
            min_gain=0.02,
            max_regression_rate=0.05,
            save=False,
        ),
    )
    assert res["base_vs_old_regression_rate"] == 0.25
    assert res["sample_comparison"]["regression_rate"] == 0.0
    assert res["verdict"] == "upgrade_and_finetune"


def _compare_payload(*, save: bool) -> dict[str, Any]:
    return {
        "old_finetuned": _snap("old", "m1", {"char_f1": 0.7}),
        "new_base": _snap("base", "m2", {"char_f1": 0.8}),
        "primary_metric": "char_f1",
        "save": save,
    }


def test_api_dry_run_and_idempotency_conflict(tmp_path: Path) -> None:
    _root, project, client = _make_workspace(tmp_path)
    url = "/api/projects/demo/upgrade-regression/compare"
    r_dry = client.post(url, json=_compare_payload(save=False))
    assert r_dry.status_code == 200 and r_dry.json()["saved"] is False
    assert not (project / upgrade_regression.REPORTS_REL_DIR).exists()

    save_body = _compare_payload(save=True)
    assert client.post(url, json=save_body).status_code == 400
    r_created = client.post(url, json=save_body, headers={"Idempotency-Key": "upg-key-1"})
    assert r_created.status_code == 201 and r_created.json()["replayed"] is False
    report_id = r_created.json()["report_id"]

    r_replay = client.post(url, json=save_body, headers={"Idempotency-Key": "upg-key-1"})
    assert r_replay.status_code == 200
    assert r_replay.json()["replayed"] is True and r_replay.json()["report_id"] == report_id
    r_conflict = client.post(
        url, json={**save_body, "min_gain": 0.2}, headers={"Idempotency-Key": "upg-key-1"}
    )
    assert r_conflict.status_code == 409

    (project / r_created.json()["json_path"]).unlink()
    r_missing = client.post(url, json=save_body, headers={"Idempotency-Key": "upg-key-1"})
    assert r_missing.status_code == 409


def test_api_save_audit_list_and_get(tmp_path: Path) -> None:
    root, project, client = _make_workspace(tmp_path)
    r_created = client.post(
        "/api/projects/demo/upgrade-regression/compare",
        json=_compare_payload(save=True),
        headers={"Idempotency-Key": "upg-save-1"},
    )
    assert r_created.status_code == 201
    created = r_created.json()
    report_id = created["report_id"]
    assert upgrade_regression.REPORT_ID_RE.fullmatch(report_id)
    assert (project / created["json_path"]).is_file()
    assert (project / created["md_path"]).is_file()
    assert (root / created["audit_ref"]).is_file()

    r_list = client.get("/api/projects/demo/upgrade-regression", params={"limit": 10})
    assert r_list.status_code == 200 and r_list.json()["count"] == 1
    assert r_list.json()["items"][0]["report_id"] == report_id
    r_get = client.get(f"/api/projects/demo/upgrade-regression/{report_id}")
    assert r_get.status_code == 200 and r_get.json()["report_id"] == report_id
    assert client.get("/api/projects/demo/upgrade-regression/upg-000000000000").status_code == 404


def test_validation_rejects_bad_ids_bool_nan_inf_and_extra() -> None:
    for bad_hub in ("../evil", "Qwen/foo?bar=1", "a/b/c", ""):
        with pytest.raises(ValidationError):
            upgrade_regression.UpgradePlanRequest(new_model_id=bad_hub, new_model_source="hf")
    for bad_local in ("/tmp/../etc", "bad\x00path", "   "):
        with pytest.raises(ValidationError):
            upgrade_regression.UpgradePlanRequest(
                new_model_id=bad_local, new_model_source="local"
            )
    with pytest.raises(ValidationError):
        upgrade_regression.UpgradePlanRequest(
            new_model_id="Qwen/Qwen3-4B", extra_field="x"  # type: ignore[call-arg]
        )
    for bad_num in (True, False, float("nan"), float("inf"), float("-inf"), "0.5"):
        with pytest.raises(ValidationError):
            upgrade_regression.EvalSnapshot(
                label="o", model_id="m", metrics={"char_f1": bad_num}  # type: ignore[dict-item]
            )
    with pytest.raises(ValidationError):
        upgrade_regression.EvalSnapshot(
            label="o",
            model_id="m",
            metrics={"char_f1": 0.5},
            samples=[{"prompt": "p", "gold": "g", "bad": float("nan")}],
        )
    for kw in (
        {"min_gain": True},
        {"min_gain": float("nan")},
        {"max_regression_rate": float("inf")},
        {"max_regression_rate": False},
    ):
        with pytest.raises(ValidationError):
            upgrade_regression.UpgradeCompareRequest(
                old_finetuned=upgrade_regression.EvalSnapshot(
                    label="o", model_id="m1", metrics={"char_f1": 0.5}
                ),
                new_base=upgrade_regression.EvalSnapshot(
                    label="b", model_id="m2", metrics={"char_f1": 0.6}
                ),
                **kw,  # type: ignore[arg-type]
            )


def test_symlink_and_invalid_report_id_protection(tmp_path: Path) -> None:
    root, project, client = _make_workspace(tmp_path)
    secret_file = tmp_path / "outside.txt"
    secret_file.write_text("secret", encoding="utf-8")

    # 非法 report_id -> 422 / FtwError
    assert client.get("/api/projects/demo/upgrade-regression/upg-bad").status_code == 422
    assert client.get("/api/projects/nonexistent/upgrade-regression").status_code == 404
    with pytest.raises(FtwError) as exc_info:
        upgrade_regression.get_upgrade_report(root, "demo", "../evil")
    assert exc_info.value.code == EXIT_CONFIG

    # 软链 test.jsonl -> 拒绝
    test_path = project / upgrade_regression.TEST_DATASET_REL
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.symlink_to(secret_file)
    r_plan = client.post(
        "/api/projects/demo/upgrade-regression/plan",
        json={"new_model_id": "Qwen/Qwen3-4B"},
    )
    assert r_plan.status_code == 422

    # 软链单份报告文件：list 跳过，get 拒绝
    reports_dir = project / upgrade_regression.REPORTS_REL_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)
    sym_id = "upg-abcdef012345"
    (reports_dir / f"{sym_id}.json").symlink_to(secret_file)
    assert upgrade_regression.list_upgrade_reports(root, "demo") == []
    assert client.get(f"/api/projects/demo/upgrade-regression/{sym_id}").status_code == 422

    # 软链报告目录：拒绝保存与列表
    bad_project = new_project(root, "sym-proj", "软链测试", None)
    (bad_project / upgrade_regression.REPORTS_REL_DIR).parent.mkdir(parents=True, exist_ok=True)
    (bad_project / upgrade_regression.REPORTS_REL_DIR).symlink_to(tmp_path)
    with pytest.raises(FtwError):
        upgrade_regression.list_upgrade_reports(root, "sym-proj")
    with pytest.raises(FtwError):
        upgrade_regression.compare_three_way(
            root,
            "sym-proj",
            upgrade_regression.UpgradeCompareRequest(
                old_finetuned=_snap("o", "m1", {"char_f1": 0.5}),
                new_base=_snap("b", "m2", {"char_f1": 0.6}),
                save=True,
            ),
        )


def test_atomic_pair_write_cleans_json_on_md_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _make_workspace(tmp_path)
    real_write = fs.atomic_write_text
    calls = [0]

    def _fail_second(path: Path, content: str, *, mode: int | None = None) -> None:
        calls[0] += 1
        if calls[0] == 2:
            raise OSError("disk full")
        real_write(path, content, mode=mode)

    monkeypatch.setattr(fs, "atomic_write_text", _fail_second)
    with pytest.raises(OSError, match="disk full"):
        upgrade_regression.compare_three_way(
            root,
            "demo",
            upgrade_regression.UpgradeCompareRequest(
                old_finetuned=_snap("o", "m1", {"char_f1": 0.5}),
                new_base=_snap("b", "m2", {"char_f1": 0.6}),
                save=True,
            ),
        )
    reports_dir = project / upgrade_regression.REPORTS_REL_DIR
    assert not list(reports_dir.glob("*.json"))
    assert not list(reports_dir.glob("*.md"))


def test_plan_rejects_symlink_data_quality_and_reads_valid_version(tmp_path: Path) -> None:
    root, project, client = _make_workspace(tmp_path)
    secret = tmp_path / "ext_dq.json"
    secret.write_text('{"version":"v999"}', encoding="utf-8")
    dq_path = project / "reports" / "data_quality.json"
    dq_path.parent.mkdir(parents=True, exist_ok=True)
    dq_path.symlink_to(secret)

    resp = client.post(
        "/api/projects/demo/upgrade-regression/plan",
        json={"new_model_id": "Qwen/Qwen3-4B"},
    )
    assert resp.status_code == 422

    dq_path.unlink()
    dq_path.write_text('{"version":"v007"}', encoding="utf-8")
    ok = upgrade_regression.plan_model_upgrade(
        root, "demo", upgrade_regression.UpgradePlanRequest(new_model_id="Qwen/Qwen3-4B")
    )
    assert ok["frozen_test"]["dataset_version"] == "v007"


def test_sample_scoring_disables_fallback_for_loss_and_requires_same_key(tmp_path: Path) -> None:
    root, _project, _client = _make_workspace(tmp_path)
    loss_res = upgrade_regression.compare_three_way(
        root,
        "demo",
        upgrade_regression.UpgradeCompareRequest(
            old_finetuned=_snap(
                "o", "m1", {"loss": 1.0}, [{"prompt": "p", "gold": "g", "f1": 0.2}]
            ),
            new_base=_snap("b", "m2", {"loss": 0.8}, [{"prompt": "p", "gold": "g", "f1": 0.9}]),
            primary_metric="loss",
            save=False,
        ),
    )
    assert loss_res["sample_comparison"]["aligned_count"] == 1
    assert loss_res["sample_comparison"]["scored_count"] == 0

    mismatch_res = upgrade_regression.compare_three_way(
        root,
        "demo",
        upgrade_regression.UpgradeCompareRequest(
            old_finetuned=_snap(
                "o",
                "m1",
                {"char_f1": 0.5},
                [
                    {"prompt": "p1", "gold": "g", "f1": 0.5},
                    {"prompt": "p2", "gold": "g", "f1": 0.5},
                ],
            ),
            new_base=_snap(
                "b",
                "m2",
                {"char_f1": 0.7},
                [
                    {"prompt": "p1", "gold": "g", "score": 0.9},
                    {"prompt": "p2", "gold": "g", "f1": 0.8},
                ],
            ),
            primary_metric="char_f1",
            save=False,
        ),
    )
    sc = mismatch_res["sample_comparison"]
    assert sc["aligned_count"] == 2 and sc["scored_count"] == 1 and sc["improved"] == 1


def test_sample_scoring_uses_raw_gain_before_rounding(tmp_path: Path) -> None:
    root, _project, _client = _make_workspace(tmp_path)
    res = upgrade_regression.compare_three_way(
        root,
        "demo",
        upgrade_regression.UpgradeCompareRequest(
            old_finetuned=_snap(
                "o",
                "m1",
                {"char_f1": 0.5},
                [
                    {"prompt": "up", "gold": "g", "char_f1": 0.5},
                    {"prompt": "down", "gold": "g", "char_f1": 0.5},
                ],
            ),
            new_base=_snap(
                "b",
                "m2",
                {"char_f1": 0.5},
                [
                    {"prompt": "up", "gold": "g", "char_f1": 0.5 + 1.4e-6},
                    {"prompt": "down", "gold": "g", "char_f1": 0.5 - 1.4e-6},
                ],
            ),
            primary_metric="char_f1",
            save=False,
        ),
    )
    sc = res["sample_comparison"]
    assert sc["improved"] == 1 and sc["regressed"] == 1 and sc["unchanged"] == 0
    assert sc["top_wins"][0]["prompt"] == "up"
    assert sc["top_regressions"][0]["prompt"] == "down"


def test_audit_symlink_and_failure_leave_no_orphan_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project, _client = _make_workspace(tmp_path)
    audit_path = root / "agent" / "audit" / "demo.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    ext_audit = tmp_path / "ext_audit.jsonl"
    ext_audit.write_text("", encoding="utf-8")
    audit_path.symlink_to(ext_audit)

    req = upgrade_regression.UpgradeCompareRequest(
        old_finetuned=_snap("o", "m1", {"char_f1": 0.5}),
        new_base=_snap("b", "m2", {"char_f1": 0.6}),
        save=True,
    )
    with pytest.raises(FtwError):
        upgrade_regression.compare_three_way(root, "demo", req)
    reports_dir = project / upgrade_regression.REPORTS_REL_DIR
    assert not reports_dir.exists()

    audit_path.unlink()
    monkeypatch.setattr(
        upgrade_regression.lifecycle,
        "append_project_audit",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("audit down")),
    )
    with pytest.raises(OSError, match="audit down"):
        upgrade_regression.compare_three_way(root, "demo", req)
    assert not list(reports_dir.glob("*.json"))
    assert not list(reports_dir.glob("*.md"))

