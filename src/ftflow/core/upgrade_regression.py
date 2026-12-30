"""基座换代一键重训回归套件（W5-2）：只读升级规划、三方对比判定与不可变报告。

严守分层与红线：
- 仅依赖标准库、Pydantic 与 core 内部模块，零反向依赖、零引擎名字面量。
- 升级规划（plan_model_upgrade）严格只读，不修改 project.yaml 或冻结测试集。
- 评测对比默认保留不可变 JSON + Markdown 报告（atomic_write_text）与审计记录；
  save=False 时零磁盘写入。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from ftflow.core import fs, hardware, lifecycle, models, paths, selector, spec, workspace
from ftflow.core._upgrade_scoring import (
    LOWER_IS_BETTER as LOWER_IS_BETTER,
)
from ftflow.core._upgrade_scoring import (
    EvalSnapshot as EvalSnapshot,
)
from ftflow.core._upgrade_scoring import (
    PrimaryMetric as PrimaryMetric,
)
from ftflow.core._upgrade_scoring import (
    UpgradeCompareRequest as UpgradeCompareRequest,
)
from ftflow.core._upgrade_scoring import (
    Verdict as Verdict,
)
from ftflow.core._upgrade_scoring import (
    _compare_samples,
    _compute_metric_deltas,
    _decide_verdict,
    _infer_model_profile,
    _migration_warnings,
    _ModelProfile,
    _VerdictInputs,
)
from ftflow.core._upgrade_scoring import (
    _render_markdown as _render_markdown,
)
from ftflow.core.errors import EXIT_CONFIG, EXIT_LEAK, EXIT_PARSE, FtwError
from ftflow.core.spec import Strict

REPORT_ID_RE = re.compile(r"^upg-[0-9a-f]{12}$")
REPORTS_REL_DIR = "reports/upgrade_regression"
TEST_DATASET_REL = "datasets/validated/test.jsonl"
EXPERIMENTS_REL_DIR = "experiments/upgrade_regression"
MAX_REPORT_BYTES = 4 * 1024 * 1024
MAX_DATA_QUALITY_BYTES = 2 * 1024 * 1024
MAX_TEST_SPLIT_BYTES = 50 * 1024 * 1024
MAX_REPORT_LIST_LIMIT = 100
MIN_REPORT_LIST_LIMIT = 1
DATASET_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
TARGET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

ModelSource = Literal["modelscope", "hf", "local"]


class UpgradePlanRequest(Strict):
    """基座换代只读升级规划请求。"""

    new_model_id: str = Field(min_length=1, max_length=256)
    new_model_source: ModelSource = "modelscope"
    dataset_version: str | None = Field(default=None, min_length=1, max_length=64)
    target: str = Field(default="local", min_length=1, max_length=64)

    @field_validator("dataset_version")
    @classmethod
    def _validate_dataset_version(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not DATASET_VERSION_RE.fullmatch(value):
            raise ValueError(f"dataset_version 字符非法：{value!r}")
        return value

    @field_validator("target")
    @classmethod
    def _validate_target(cls, value: str) -> str:
        if not TARGET_RE.fullmatch(value):
            raise ValueError(f"target 别名非法：{value!r}")
        return value

    @model_validator(mode="after")
    def _validate_model_id(self) -> UpgradePlanRequest:
        if self.new_model_source == "local":
            if (
                not self.new_model_id.strip()
                or "\x00" in self.new_model_id
                or ".." in self.new_model_id
                or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in self.new_model_id)
            ):
                raise ValueError("local 模型路径非法（禁止空串、控制字符或 ..）")
            return self
        try:
            models.validate_strict_hub_id(self.new_model_id)
        except FtwError as exc:
            raise ValueError(exc.message) from exc
        return self


@dataclass(frozen=True)
class _ProjectContext:
    proj_dir: Path
    project: spec.Project
    cutoff_len: int
    task: str
    method: str
    num_generations: int


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _project_path(root: Path, name: str) -> Path:
    workspace.validate_project_name(name)
    projects_dir = root / "projects"
    paths.assert_no_symlink_chain(projects_dir, root)
    proj_dir = projects_dir / name
    paths.assert_no_symlink_chain(proj_dir, root)
    manifest = proj_dir / "project.yaml"
    paths.assert_no_symlink_chain(manifest, root)
    if not proj_dir.is_dir() or not manifest.is_file():
        raise FtwError(f"工程不存在：{name}", code=EXIT_CONFIG)
    return proj_dir


def _load_project_context(root: Path, name: str) -> _ProjectContext:
    proj_dir = _project_path(root, name)
    project, errors = spec.load_project(proj_dir / "project.yaml")
    if errors:
        raise FtwError(f"工程 Spec 校验失败：{errors[0]}", code=EXIT_CONFIG)
    step = project.training.steps[0]
    raw_cutoff = project.training.hyperparameters.get("cutoff_len")
    cutoff = (
        int(raw_cutoff)
        if isinstance(raw_cutoff, (int, float))
        and not isinstance(raw_cutoff, bool)
        and raw_cutoff > 0
        else selector.CUTOFF_FALLBACK
    )
    num_gens = (
        step.grpo.num_generations if step.grpo is not None else selector.DEFAULT_GRPO_GENERATIONS
    )
    return _ProjectContext(
        proj_dir=proj_dir,
        project=project,
        cutoff_len=cutoff,
        task=step.task,
        method=step.method,
        num_generations=num_gens,
    )


def _count_jsonl_rows(path: Path) -> int:
    rows = 0
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                rows += 1
    return rows


def _read_bounded_bytes(path: Path, max_bytes: int) -> bytes | None:
    with path.open("rb") as handle:
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        return None
    return data


def _read_data_version_safe(proj_dir: Path) -> str | None:
    reports_dir = proj_dir / "reports"
    report_path = reports_dir / "data_quality.json"
    paths.assert_no_symlink_chain(reports_dir, proj_dir)
    paths.assert_no_symlink_chain(report_path, proj_dir)
    if not report_path.is_file():
        return None
    try:
        raw_bytes = _read_bounded_bytes(report_path, MAX_DATA_QUALITY_BYTES)
        if raw_bytes is None:
            return None
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    version = payload.get("version")
    return version if isinstance(version, str) and version else None


def _inspect_frozen_test(
    root: Path, proj_dir: Path, requested_version: str | None
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    test_path = proj_dir / TEST_DATASET_REL
    paths.assert_no_symlink_chain(test_path, root)
    resolved_version = requested_version or _read_data_version_safe(proj_dir)
    if requested_version is not None:
        ver_dir = proj_dir / "datasets" / "processed" / requested_version
        paths.assert_no_symlink_chain(ver_dir, root)
        if not ver_dir.is_dir():
            warnings.append(f"指定的数据版本目录不存在：datasets/processed/{requested_version}")
    if not test_path.is_file():
        warnings.append(
            f"未找到冻结评测集 {TEST_DATASET_REL}（R2）：请先完成数据构建并锁定测试集后再执行对比。"
        )
        return (
            {
                "path": TEST_DATASET_REL,
                "present": False,
                "sha256": None,
                "rows": 0,
                "bytes": 0,
                "dataset_version": resolved_version,
            },
            warnings,
        )
    test_bytes = test_path.stat().st_size
    if test_bytes > MAX_TEST_SPLIT_BYTES:
        raise FtwError(
            f"冻结测试集 {TEST_DATASET_REL} 超过体积上限 {MAX_TEST_SPLIT_BYTES} 字节",
            code=EXIT_PARSE,
        )
    return (
        {
            "path": TEST_DATASET_REL,
            "present": True,
            "sha256": fs.sha256_file(test_path),
            "rows": _count_jsonl_rows(test_path),
            "bytes": test_bytes,
            "dataset_version": resolved_version,
        },
        warnings,
    )


def _safe_load_hardware(target: str) -> hardware.HardwareProfile | None:
    try:
        return hardware.load_cached(target)
    except (FtwError, OSError):
        return None


def _evaluate_budget_fit(
    target: str,
    profile: hardware.HardwareProfile | None,
    method: str,
    by_method: Mapping[str, float],
) -> tuple[float | None, bool | None, str | None, list[str]]:
    budget = selector.budget_gb(profile) if profile is not None else None
    if budget is None:
        return None, None, None, []
    is_mps = profile is not None and profile.accelerator == "mps"
    est_gb = by_method.get(method, by_method["lora"])
    fits = est_gb <= budget and not (is_mps and method in {"full", "qlora"})
    rec = (
        "lora"
        if by_method["lora"] <= budget
        else ("qlora" if not is_mps and by_method["qlora"] <= budget else None)
    )
    warnings: list[str] = []
    if is_mps and method in {"full", "qlora"}:
        rec_hint = (
            f"建议改用 {rec}。"
            if rec is not None
            else "当前候选超出 MPS 预算，建议换用更小基座。"
        )
        warnings.append(f"目标机 {target} 为 MPS，当前方法 {method} 不可用，{rec_hint}")
    elif est_gb > budget:
        rec_hint = (
            f"建议改用 {rec} 或切换更大显存目标机。"
            if rec is not None
            else "建议换用更小基座或切换更大显存目标机。"
        )
        warnings.append(
            f"新基座预计占用 {est_gb:g} GB，超出目标机 {target} 预算 {budget:.1f} GB；{rec_hint}"
        )
    return budget, fits, rec, warnings


def _estimate_vram_fit(
    ctx: _ProjectContext, new_p: _ModelProfile, target: str
) -> tuple[dict[str, Any], list[str]]:
    params_b = new_p.params_b if new_p.params_b is not None else selector.ESTIMATE_FALLBACK_PARAMS_B
    opts = selector.VramOptions(
        cutoff_len=ctx.cutoff_len,
        task=ctx.task,
        num_generations=ctx.num_generations,
        modality=new_p.modality,
    )
    by_method = {
        method: round(selector.estimate_vram_gb(params_b, method, options=opts), 2)
        for method in ("full", "lora", "qlora")
    }
    profile = _safe_load_hardware(target)
    budget, fits, recommended_method, warnings = _evaluate_budget_fit(
        target, profile, ctx.method, by_method
    )
    return (
        {
            "target": target,
            "hardware_known": profile is not None,
            "accelerator": profile.accelerator if profile is not None else None,
            "budget_gb": round(budget, 2) if budget is not None else None,
            "current_method": ctx.method,
            "cutoff_len": ctx.cutoff_len,
            "task": ctx.task,
            "params_b_used": params_b,
            "estimated_gb": by_method.get(ctx.method, by_method["lora"]),
            "by_method": by_method,
            "fits": fits,
            "recommended_method": recommended_method,
        },
        warnings,
    )


def _build_three_step_plan(old_model_id: str, new_model_id: str) -> list[dict[str, Any]]:
    return [
        {
            "step": 1,
            "id": "eval_old_finetuned",
            "title": "评测旧微调基线（old_finetuned）",
            "model_id": old_model_id,
            "output_dir": f"{EXPERIMENTS_REL_DIR}/old_finetuned",
            "uses_frozen_test": True,
            "mutates_project_yaml": False,
        },
        {
            "step": 2,
            "id": "eval_new_base",
            "title": "评测新基座零样本（new_base）",
            "model_id": new_model_id,
            "output_dir": f"{EXPERIMENTS_REL_DIR}/new_base",
            "uses_frozen_test": True,
            "mutates_project_yaml": False,
        },
        {
            "step": 3,
            "id": "retrain_and_eval_new_finetuned",
            "title": "隔离重训并评测新微调模型（new_finetuned）",
            "model_id": new_model_id,
            "output_dir": f"{EXPERIMENTS_REL_DIR}/new_finetuned",
            "uses_frozen_test": True,
            "mutates_project_yaml": False,
            "condition": "若第 2 步对比判定 use_new_base_directly 且回归率达标，可跳过重训。",
        },
    ]


def plan_model_upgrade(root: Path, name: str, req: UpgradePlanRequest) -> dict[str, Any]:
    """只读干跑生成基座换代规划：不修改 project.yaml 或冻结测试集。"""
    ctx = _load_project_context(root, name)
    old_p = _infer_model_profile(ctx.project.model.id)
    new_p = _infer_model_profile(req.new_model_id)
    frozen_test, test_warnings = _inspect_frozen_test(root, ctx.proj_dir, req.dataset_version)
    vram_fit, vram_warnings = _estimate_vram_fit(ctx, new_p, req.target)
    migration_warnings = _migration_warnings(old_p, new_p)
    flat_warnings = [
        *test_warnings,
        *vram_warnings,
        *(item["message"] for item in migration_warnings if item["severity"] == "warning"),
    ]
    return {
        "project": name,
        "read_only": True,
        "target": req.target,
        "current_model": old_p.to_dict(source=ctx.project.model.source),
        "new_model": new_p.to_dict(source=req.new_model_source),
        "frozen_test": frozen_test,
        "vram_fit": vram_fit,
        "migration_warnings": migration_warnings,
        "warnings": flat_warnings,
        "workspace_isolated_dir": EXPERIMENTS_REL_DIR,
        "steps": _build_three_step_plan(old_p.model_id, new_p.model_id),
    }


def _reports_dir(root: Path, proj_dir: Path) -> Path:
    paths.assert_no_symlink_chain(proj_dir / "reports", root)
    target = proj_dir / REPORTS_REL_DIR
    paths.assert_no_symlink_chain(target, root)
    return target


def _allocate_report_id(reports_dir: Path) -> str:
    while True:
        candidate = f"upg-{uuid.uuid4().hex[:12]}"
        if not (reports_dir / f"{candidate}.json").exists() and not (
            reports_dir / f"{candidate}.md"
        ).exists():
            return candidate


def _write_immutable_pair(
    json_path: Path, md_path: Path, encoded_json: str, encoded_md: str
) -> None:
    if len(encoded_json.encode("utf-8")) > MAX_REPORT_BYTES:
        raise FtwError(f"回归报告超过体积上限 {MAX_REPORT_BYTES} 字节", code=EXIT_CONFIG)
    if len(encoded_md.encode("utf-8")) > MAX_REPORT_BYTES:
        raise FtwError(f"Markdown 报告超过体积上限 {MAX_REPORT_BYTES} 字节", code=EXIT_CONFIG)
    fs.atomic_write_text(json_path, encoded_json)
    try:
        fs.atomic_write_text(md_path, encoded_md)
    except BaseException:
        json_path.unlink(missing_ok=True)
        raise


def _audit_entry(report: Mapping[str, Any]) -> dict[str, Any]:
    ft_meta = report["snapshots"]["new_finetuned"]
    new_model_id = (
        ft_meta["model_id"] if ft_meta is not None else report["snapshots"]["new_base"]["model_id"]
    )
    return {
        "action": "upgrade_regression.compare",
        "report_id": report["report_id"],
        "verdict": report["verdict"],
        "primary_metric": report["primary_metric"],
        "old_model_id": report["snapshots"]["old_finetuned"]["model_id"],
        "new_model_id": new_model_id,
        "json_path": report["json_path"],
        "md_path": report["md_path"],
    }


def _persist_report(
    root: Path,
    name: str,
    proj_dir: Path,
    report: dict[str, Any],
) -> dict[str, Any]:
    reports_dir = _reports_dir(root, proj_dir)
    report_id = _allocate_report_id(reports_dir)
    if not REPORT_ID_RE.fullmatch(report_id):
        raise FtwError(f"生成的报告 ID 非法：{report_id}", code=EXIT_CONFIG)
    json_path = reports_dir / f"{report_id}.json"
    md_path = reports_dir / f"{report_id}.md"
    paths.assert_no_symlink_chain(json_path, root)
    paths.assert_no_symlink_chain(md_path, root)
    paths.assert_no_symlink_chain(root / "agent" / "audit" / f"{name}.jsonl", root)
    if json_path.exists() or md_path.exists():
        raise FtwError(f"回归报告不可覆盖：{report_id}", code=EXIT_CONFIG)
    json_rel, md_rel = f"{REPORTS_REL_DIR}/{report_id}.json", f"{REPORTS_REL_DIR}/{report_id}.md"
    report.update({"report_id": report_id, "saved": True, "json_path": json_rel, "md_path": md_rel})
    encoded_json = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_immutable_pair(json_path, md_path, encoded_json, _render_markdown(report))
    try:
        report["audit_ref"] = lifecycle.append_project_audit(root, name, _audit_entry(report))
    except BaseException:
        json_path.unlink(missing_ok=True)
        md_path.unlink(missing_ok=True)
        raise
    return report


def _snapshot_meta(snap: EvalSnapshot) -> dict[str, Any]:
    return {
        "label": snap.label,
        "model_id": snap.model_id,
        "exp_id": snap.exp_id,
        "sample_count": len(snap.samples),
        "metrics": {key: round(val, 6) for key, val in sorted(snap.metrics.items())},
    }


def _hash_frozen_test_only(project_dir: Path, root: Path) -> str | None:
    """仅校验冻结 test.jsonl 软链链与有界流式 SHA-256，跳过 data_quality.json 与行计数。"""
    validated_dir = project_dir / "datasets" / "validated"
    test_path = project_dir / TEST_DATASET_REL
    paths.assert_no_symlink_chain(validated_dir, root)
    paths.assert_no_symlink_chain(test_path, root)
    if not test_path.is_file():
        return None
    digest = hashlib.sha256()
    total = 0
    with test_path.open("rb") as handle:
        while chunk := handle.read(fs.DEFAULT_HASH_CHUNK_BYTES):
            total += len(chunk)
            if total > MAX_TEST_SPLIT_BYTES:
                raise FtwError(
                    f"冻结测试集 {TEST_DATASET_REL} 超过体积上限 {MAX_TEST_SPLIT_BYTES} 字节",
                    code=EXIT_PARSE,
                )
            digest.update(chunk)
    return digest.hexdigest().lower()


def _verify_expected_test_sha256(
    root: Path, proj_dir: Path, expected_sha256: str | None
) -> bool | None:
    if expected_sha256 is None:
        return None
    actual_sha256 = _hash_frozen_test_only(proj_dir, root)
    if actual_sha256 is None:
        raise FtwError(
            f"冻结测试集缺失：{TEST_DATASET_REL}（无法校验 expected_test_sha256）",
            code=EXIT_LEAK,
            hint="请先完成数据构建并锁定 test.jsonl 后再执行对比",
        )
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise FtwError(
            f"冻结测试集 SHA-256 不匹配：期望 {expected_sha256}，实际 {actual_sha256}",
            code=EXIT_LEAK,
            hint="冻结测试集可能已被篡改或替换，请重新执行 plan 核验哈希（R2）",
        )
    return True


def _build_compare_report(
    name: str,
    actor: str,
    req: UpgradeCompareRequest,
    stats: tuple[dict[str, Any], dict[str, Any] | None],
    test_sha256_verified: bool | None = None,
) -> dict[str, Any]:
    base_stats, ft_stats = stats
    active_stats = ft_stats if ft_stats is not None else base_stats
    compared_against = "new_finetuned" if ft_stats is not None else "new_base"
    old_val = req.old_finetuned.metrics.get(req.primary_metric)
    base_val = req.new_base.metrics.get(req.primary_metric)
    ft_val = req.new_finetuned.metrics.get(req.primary_metric) if req.new_finetuned else None
    verdict, reason = _decide_verdict(
        req,
        _VerdictInputs(
            old_val=old_val,
            base_val=base_val,
            ft_val=ft_val,
            base_regression_rate=float(base_stats["regression_rate"]),
            ft_regression_rate=float(ft_stats["regression_rate"]) if ft_stats is not None else None,
        ),
    )
    return {
        "report_id": None,
        "saved": False,
        "project": name,
        "actor": actor,
        "created_at": _now_iso(),
        "primary_metric": req.primary_metric,
        "direction": "lower" if req.primary_metric in LOWER_IS_BETTER else "higher",
        "thresholds": {"min_gain": req.min_gain, "max_regression_rate": req.max_regression_rate},
        "verdict": verdict,
        "verdict_reason": reason,
        "compared_against": compared_against,
        "base_vs_old_regression_rate": base_stats["regression_rate"],
        "test_sha256_verified": test_sha256_verified,
        "snapshots": {
            "old_finetuned": _snapshot_meta(req.old_finetuned),
            "new_base": _snapshot_meta(req.new_base),
            "new_finetuned": _snapshot_meta(req.new_finetuned) if req.new_finetuned else None,
        },
        "metric_deltas": _compute_metric_deltas(req),
        "sample_comparison": active_stats,
        "json_path": None,
        "md_path": None,
        "audit_ref": None,
    }


def compare_three_way(
    root: Path,
    name: str,
    req: UpgradeCompareRequest,
    *,
    actor: str = "web",
) -> dict[str, Any]:
    """执行三方回归对比与确定性判定；save=False 时保证零磁盘写入。"""
    proj_dir = _project_path(root, name)
    verified = _verify_expected_test_sha256(root, proj_dir, req.expected_test_sha256)
    base_stats = _compare_samples(req.old_finetuned, req.new_base, req.primary_metric)
    ft_stats = (
        _compare_samples(req.old_finetuned, req.new_finetuned, req.primary_metric)
        if req.new_finetuned is not None
        else None
    )
    report = _build_compare_report(name, actor, req, (base_stats, ft_stats), verified)
    if not req.save:
        return report
    return _persist_report(root, name, proj_dir, report)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _summarize_report_dict(report_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    snaps = _as_dict(payload.get("snapshots"))
    old_s = _as_dict(snaps.get("old_finetuned"))
    base_s = _as_dict(snaps.get("new_base"))
    ft_s = _as_dict(snaps.get("new_finetuned"))
    sc = _as_dict(payload.get("sample_comparison"))
    return {
        "report_id": report_id,
        "created_at": payload.get("created_at"),
        "verdict": payload.get("verdict"),
        "verdict_reason": payload.get("verdict_reason"),
        "primary_metric": payload.get("primary_metric"),
        "old_model_id": old_s.get("model_id"),
        "new_base_model_id": base_s.get("model_id"),
        "new_finetuned_model_id": ft_s.get("model_id") if ft_s else None,
        "regression_rate": sc.get("regression_rate"),
        "scored_count": sc.get("scored_count"),
        "json_path": f"{REPORTS_REL_DIR}/{report_id}.json",
        "md_path": f"{REPORTS_REL_DIR}/{report_id}.md",
    }


def _read_report_json(root: Path, json_path: Path) -> dict[str, Any] | None:
    paths.assert_no_symlink_chain(json_path, root)
    if not json_path.is_file():
        return None
    try:
        raw_bytes = _read_bounded_bytes(json_path, MAX_REPORT_BYTES)
        if raw_bytes is None:
            return None
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def list_upgrade_reports(root: Path, name: str, *, limit: int = 20) -> list[dict[str, Any]]:
    """列出工程下不可变基座换代报告摘要（最新在前，拒绝目录软链与非法条目）。"""
    if isinstance(limit, bool) or not isinstance(limit, int) or not (
        MIN_REPORT_LIST_LIMIT <= limit <= MAX_REPORT_LIST_LIMIT
    ):
        raise FtwError(
            f"limit 必须在 {MIN_REPORT_LIST_LIMIT}..{MAX_REPORT_LIST_LIMIT} 之间",
            code=EXIT_CONFIG,
        )
    proj_dir = _project_path(root, name)
    reports_dir = _reports_dir(root, proj_dir)
    if not reports_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(reports_dir.iterdir()):
        if entry.suffix != ".json" or not REPORT_ID_RE.fullmatch(entry.stem):
            continue
        if entry.is_symlink():
            continue
        payload = _read_report_json(root, entry)
        if payload is not None:
            items.append(_summarize_report_dict(entry.stem, payload))
    items.sort(
        key=lambda item: (str(item.get("created_at") or ""), str(item.get("report_id") or "")),
        reverse=True,
    )
    return items[:limit]


def get_upgrade_report(root: Path, name: str, report_id: str) -> dict[str, Any] | None:
    """按 report_id 读取单份不可变回归报告；ID 非法或路径含软链抛出 EXIT_CONFIG，缺失返回 None。"""
    proj_dir = _project_path(root, name)
    if not REPORT_ID_RE.fullmatch(report_id):
        raise FtwError(f"回归报告 ID 不合法：{report_id!r}", code=EXIT_CONFIG)
    reports_dir = _reports_dir(root, proj_dir)
    json_path = reports_dir / f"{report_id}.json"
    paths.assert_no_symlink_chain(json_path, root)
    if not json_path.is_file():
        return None
    try:
        raw_bytes = _read_bounded_bytes(json_path, MAX_REPORT_BYTES)
    except OSError as exc:
        raise FtwError(f"回归报告无法读取：{report_id}", code=EXIT_CONFIG) from exc
    if raw_bytes is None:
        raise FtwError(f"回归报告超过体积上限 {MAX_REPORT_BYTES} 字节", code=EXIT_CONFIG)
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FtwError(f"回归报告无法读取：{report_id}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict):
        raise FtwError(f"回归报告顶层必须是对象：{report_id}", code=EXIT_CONFIG)
    return payload
