"""数据工作台 Union-Find 全局自动去重与冻结测试集对账叶模块（由 `data_workbench.py` 拆出）。

约束：
- 严格无环：本模块不得反向 import `data_workbench.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
- 通过 `DedupeDeps` 注入 `data_workbench` 的回调，确保对 `data_workbench._run_phase2_rebuild`
  的 monkeypatch 实时生效。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftflow.core import audit, importer, lifecycle, locks, runner
from ftflow.core.errors import EXIT_PARSE, EXIT_QUALITY_GATE, FtwError

RAW_REL_PATH = f"{importer.SOURCE_DIR}/{importer.TARGET}"
DATA_QUALITY_REL_PATH = "reports/data_quality.json"


@dataclass(frozen=True)
class MutationOptions:
    """批量删除与全局自动去重选项。"""

    confirm: bool = False
    actor: str = "web"
    rebuild: bool = True


@dataclass(frozen=True)
class DedupeDeps:
    """注入 data_workbench 的锁内/锁外依赖，保持无环并透传测试 monkeypatch。"""

    project_path: Callable[[Path, str], Path]
    ensure_idle: Callable[[Path, str], None]
    require_confirm: Callable[[bool, str], None]
    check_validated_symlinks: Callable[[Path, Path], None]
    read_jsonl_strict: Callable[[Path, Path], list[dict[str, Any]]]
    read_jsonl_lenient: Callable[[Path, Path], list[tuple[int, dict[str, Any]]]]
    commit_phase1: Callable[[Path, Path, str, Any], Any]
    run_phase2_rebuild: Callable[[Path, Path, str, int], dict[str, Any]]
    no_rebuild: Callable[[], dict[str, Any]]
    rebuild_error: Callable[..., dict[str, Any]]
    atomic_write_bytes: Callable[[Path, bytes, Path], None]
    atomic_write_text: Callable[[Path, str, Path], None]
    read_optional_json: Callable[[Path, Path], Any]
    write_leakage_report: Callable[[Path, Path, dict[str, Any]], None]
    make_commit: Callable[[list[dict[str, Any]], dict[str, Any]], Any]


def _priority_norms(
    project_dir: Path, root: Path, split: str, deps: DedupeDeps
) -> set[str]:
    path = project_dir / audit.VALIDATED_DIR / f"{split}.jsonl"
    norms: set[str] = set()
    for _, row in deps.read_jsonl_lenient(path, root):
        norm = audit.build_prompt(row).norm
        if norm:
            norms.add(norm)
    return norms


def _uf_find(parent: list[int], node: int) -> int:
    root_node = node
    while parent[root_node] != root_node:
        root_node = parent[root_node]
    while parent[node] != root_node:
        nxt = parent[node]
        parent[node] = root_node
        node = nxt
    return root_node


def _uf_union(parent: list[int], left: int, right: int) -> None:
    ra, rb = _uf_find(parent, left), _uf_find(parent, right)
    if ra == rb:
        return
    if ra < rb:
        parent[rb] = ra
    else:
        parent[ra] = rb


def _dedupe_rank(
    norm: str, test_norms: set[str], valid_norms: set[str], idx: int
) -> tuple[int, int]:
    if norm in test_norms:
        return (0, idx)
    if norm in valid_norms:
        return (1, idx)
    return (2, idx)


def _cluster_dedupe_plan(
    rows: list[dict[str, Any]], test_norms: set[str], valid_norms: set[str]
) -> tuple[list[int], int]:
    """用 PromptIndex.match_all + Union-Find 全局聚类；保留 test > valid > 最早行。"""
    prompts = [audit.build_prompt(row) for row in rows]
    index = audit.PromptIndex(prompts)
    parent = list(range(len(rows)))
    for i, prompt in enumerate(prompts):
        if not prompt.norm:
            continue
        for j in index.match_all(prompt, exclude_index=i):
            _uf_union(parent, i, j)
    groups: dict[int, list[int]] = {}
    kept: list[int] = []
    for i, prompt in enumerate(prompts):
        if not prompt.norm:
            kept.append(i)
            continue
        groups.setdefault(_uf_find(parent, i), []).append(i)
    cluster_count = 0
    for members in groups.values():
        if len(members) > 1:
            cluster_count += 1
        kept.append(
            min(
                members,
                key=lambda idx: _dedupe_rank(prompts[idx].norm, test_norms, valid_norms, idx),
            )
        )
    return sorted(kept), cluster_count


def _no_op_dedupe_result(
    root: Path, name: str, actor: str, row_count: int, deps: DedupeDeps
) -> dict[str, Any]:
    audit_ref = lifecycle.append_project_audit(
        root,
        name,
        {"action": "data.auto_dedupe", "actor": actor, "removed_count": 0, "cluster_count": 0},
    )
    return {
        "ok": True,
        "removed_count": 0,
        "cluster_count": 0,
        "kept_rows": list(range(1, row_count + 1)),
        "snapshot": None,
        "rows": row_count,
        "readiness": importer.assess_readiness(row_count),
        "profile_warning": None,
        **deps.no_rebuild(),
        "audit_ref": audit_ref,
    }


def _dedupe_phase1(
    root: Path, project_dir: Path, name: str, opts: MutationOptions, deps: DedupeDeps
) -> tuple[Any | None, int, int, list[int], int]:
    deps.ensure_idle(root, name)
    deps.require_confirm(opts.confirm, "全局自动去重")
    deps.check_validated_symlinks(project_dir, root)
    rows = deps.read_jsonl_strict(project_dir / RAW_REL_PATH, root)
    test_norms = _priority_norms(project_dir, root, "test", deps)
    valid_norms = _priority_norms(project_dir, root, "valid", deps)
    kept_indices, cluster_count = _cluster_dedupe_plan(rows, test_norms, valid_norms)
    removed_count = len(rows) - len(kept_indices)
    if removed_count == 0:
        return None, 0, 0, list(range(1, len(rows) + 1)), len(rows)
    if len(kept_indices) < importer.READINESS_MIN_ROWS:
        raise FtwError(
            f"去重后仅剩 {len(kept_indices)} 条样本（少于最小切分要求 "
            f"{importer.READINESS_MIN_ROWS} 条），已拒绝覆盖原数据",
            code=EXIT_QUALITY_GATE,
            hint="请先补充样本或手动保留至少 3 条有效数据",
        )
    kept_rows = [idx + 1 for idx in kept_indices]
    commit = deps.make_commit(
        [rows[idx] for idx in kept_indices],
        {
            "action": "data.auto_dedupe",
            "actor": opts.actor,
            "removed_count": removed_count,
            "cluster_count": cluster_count,
            "kept_rows": kept_rows,
        },
    )
    phase1 = deps.commit_phase1(root, project_dir, name, commit)
    return phase1, removed_count, cluster_count, kept_rows, int(phase1.rows)


def _snapshot_test_split(
    project_dir: Path, root: Path
) -> tuple[bytes, audit.PromptIndex] | None:
    test_path = project_dir / audit.VALIDATED_DIR / "test.jsonl"
    lifecycle.assert_no_symlink_chain(test_path, root)
    if not test_path.is_file():
        return None
    raw_bytes = test_path.read_bytes()
    prompts: list[audit.Prompt] = []
    for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            prompts.append(audit.build_prompt(parsed))
    return raw_bytes, audit.PromptIndex(prompts)


def _restore_test_split(
    project_dir: Path, root: Path, raw_bytes: bytes, deps: DedupeDeps
) -> None:
    test_path = project_dir / audit.VALIDATED_DIR / "test.jsonl"
    lifecycle.assert_no_symlink_chain(test_path, root)
    if not test_path.is_file() or test_path.read_bytes() != raw_bytes:
        deps.atomic_write_bytes(test_path, raw_bytes, root)


def _filter_split_against_test(
    path: Path, root: Path, test_index: audit.PromptIndex, deps: DedupeDeps
) -> int:
    lifecycle.assert_no_symlink_chain(path, root)
    if not path.is_file():
        return 0
    kept_lines: list[bytes] = []
    removed = 0
    for raw_line in path.read_bytes().splitlines():
        text = raw_line.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            kept_lines.append(raw_line + b"\n")
            continue
        if isinstance(parsed, dict) and test_index.match(audit.build_prompt(parsed)) is not None:
            removed += 1
            continue
        kept_lines.append(raw_line + b"\n")
    if removed > 0:
        deps.atomic_write_bytes(path, b"".join(kept_lines), root)
    return removed


def _refresh_data_quality_counts(project_dir: Path, root: Path, deps: DedupeDeps) -> None:
    report_path = project_dir / DATA_QUALITY_REL_PATH
    report = deps.read_optional_json(report_path, root)
    if not isinstance(report, dict):
        return
    splits: dict[str, int] = {}
    hashes: dict[str, str] = {}
    for split_name in audit.SPLITS:
        path = project_dir / audit.VALIDATED_DIR / f"{split_name}.jsonl"
        lifecycle.assert_no_symlink_chain(path, root)
        if not path.is_file():
            splits[split_name] = 0
            hashes[split_name] = hashlib.sha256(b"").hexdigest()[:16]
            continue
        data = path.read_bytes()
        splits[split_name] = sum(1 for line in data.splitlines() if line.strip())
        hashes[split_name] = hashlib.sha256(data).hexdigest()[:16]
    report["splits"] = splits
    report["hashes"] = hashes
    report["kept_rows"] = sum(splits.values())
    deps.atomic_write_text(report_path, json.dumps(report, ensure_ascii=False, indent=2), root)


def _reconcile_dedupe_with_frozen_test(
    project_dir: Path,
    root: Path,
    test_index: audit.PromptIndex,
    phase2: dict[str, Any],
    deps: DedupeDeps,
) -> dict[str, Any]:
    if not phase2.get("rebuilt"):
        return phase2
    try:
        deps.check_validated_symlinks(project_dir, root)
        for split_name in ("train", "valid"):
            split_path = project_dir / audit.VALIDATED_DIR / f"{split_name}.jsonl"
            _filter_split_against_test(split_path, root, test_index, deps)
        _refresh_data_quality_counts(project_dir, root, deps)
        leakage = audit.audit_overlaps(project_dir, require_splits=True)
        deps.write_leakage_report(project_dir, root, leakage)
    except FtwError as exc:
        return deps.rebuild_error(exc.code, exc.message, exc.hint)
    except (OSError, UnicodeDecodeError) as exc:
        return deps.rebuild_error(EXIT_PARSE, f"泄漏审计读取失败：{exc}")
    return {"rebuilt": True, "rebuild_error": None, "leakage": leakage}


def auto_dedupe_project(
    root: Path,
    name: str,
    *,
    options: MutationOptions | None = None,
    deps: DedupeDeps,
) -> dict[str, Any]:
    """全局 R2 聚类自动去重：优先保留 test > valid > 最早 raw 行，绝不改 test.jsonl。"""
    opts = options or MutationOptions()
    project_dir = deps.project_path(root, name)
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        phase1, removed_count, cluster_count, kept_rows, row_count = _dedupe_phase1(
            root, project_dir, name, opts, deps
        )
        if phase1 is None:
            return _no_op_dedupe_result(root, name, opts.actor, row_count, deps)
        test_snapshot = _snapshot_test_split(project_dir, root) if opts.rebuild else None
    if opts.rebuild:
        try:
            phase2 = deps.run_phase2_rebuild(root, project_dir, name, phase1.rows)
        finally:
            if test_snapshot is not None:
                _restore_test_split(project_dir, root, test_snapshot[0], deps)
        if test_snapshot is not None:
            phase2 = _reconcile_dedupe_with_frozen_test(
                project_dir, root, test_snapshot[1], phase2, deps
            )
    else:
        phase2 = deps.no_rebuild()
    return {
        "ok": True,
        "removed_count": removed_count,
        "cluster_count": cluster_count,
        "kept_rows": kept_rows,
        "snapshot": phase1.snapshot,
        "rows": phase1.rows,
        "readiness": phase1.readiness,
        "profile_warning": phase1.profile_warning,
        **phase2,
        "audit_ref": phase1.audit_ref,
    }
