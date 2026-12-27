"""项目生命周期管理（REQ-ONB-005 / ADR-0025 决策 4）。

涵盖：中文显示名派生 slug、无死锁重命名、受排除规则保护的原子克隆、磁盘统计、
受 R8/symlink 保护的 checkpoint 清理、以及二阶段回收站（移入 / 列表 / 恢复 / 彻底删除）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Collection
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import (
    chat,
    edits,
    export,
    jobs,
    locks,
    pipelines,
    registry,
    runner,
    spec,
    workspace,
)
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONCURRENT, EXIT_CONFIG, FtwError
from ftflow.core.paths import PROJECT_NAME_PATTERN, TEMP_PROJECT_PREFIX

TRASH_ID_PATTERN = re.compile(r"^trash-\d{8}-\d{6}-[0-9a-f]{6}$")
CHECKPOINT_DIR_PATTERN = re.compile(r"^checkpoint-\d+$")
TRASH_DIR = Path("state") / "trash"
TRASH_META_FILE = "meta.json"
MAX_DISPLAY_NAME_LEN = 80
SLUG_MAX_LEN = 39
CHECKPOINT_PARENT_PREFIXES = (
    "artifacts",
    "artifacts/adapters",
    "artifacts/checkpoints",
    "experiments",
    "experiments/sweeps",
)
CHECKPOINT_SCAN_GLOBS = (
    "artifacts/adapters/exp-*",
    "artifacts/checkpoints",
    "experiments/exp-*",
    "experiments/exp-*/adapter",
    "experiments/sweeps/*/exp-*",
)
DISK_CATEGORY_PREFIXES = ("datasets", "artifacts", "experiments", "distill", "reports")
RESUMABLE_JOB_SCAN_LIMIT = 500


class TrashNotFoundError(FtwError):
    """回收站条目不存在（API 边界映射为 HTTP 404）。"""


@dataclass(frozen=True)
class CloneOptions:
    """clone_project 的目标命名选项。"""

    name: str | None = None
    display_name: str | None = None


@dataclass(frozen=True)
class _TrashTarget:
    trash_id: str
    slug: str
    trash_dir: Path
    meta: dict[str, Any]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _validate_slug(slug: str) -> None:
    workspace.validate_project_name(slug)


def _validate_trash_id(trash_id: str) -> str:
    if not TRASH_ID_PATTERN.fullmatch(trash_id):
        raise FtwError(f"回收站 ID 不合法：{trash_id!r}", code=EXIT_CONFIG)
    return trash_id


def _validate_display_name(display_name: str) -> str:
    if not isinstance(display_name, str):
        raise FtwError("display_name 必须是字符串", code=EXIT_CONFIG)
    if len(display_name) > MAX_DISPLAY_NAME_LEN:
        raise FtwError(f"display_name 长度不能超过 {MAX_DISPLAY_NAME_LEN}", code=EXIT_CONFIG)
    if not display_name.strip():
        raise FtwError("display_name 不能为空白", code=EXIT_CONFIG)
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in display_name):
        raise FtwError("display_name 不能包含控制字符", code=EXIT_CONFIG)
    return display_name.strip()


def assert_no_symlink_chain(path: Path, boundary: Path) -> Path:
    """拒绝 boundary 下方路径链上的任何符号链接与目录穿越。

    不检查 boundary 之上的系统目录（兼容 macOS `/var -> /private/var`）。
    """
    if boundary.is_symlink():
        raise FtwError(f"拒绝符号链接根目录：{boundary}", code=EXIT_CONFIG)
    try:
        rel = path.relative_to(boundary)
    except ValueError as exc:
        raise FtwError(f"路径越出边界：{path}", code=EXIT_CONFIG) from exc
    current = boundary
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise FtwError(f"拒绝符号链接路径：{rel.as_posix()}", code=EXIT_CONFIG)
    resolved = path.resolve()
    if not resolved.is_relative_to(boundary.resolve()):
        raise FtwError(f"路径解析越出边界：{rel.as_posix()}", code=EXIT_CONFIG)
    return resolved


_assert_no_symlink_chain = assert_no_symlink_chain


def _project_path(root: Path, slug: str) -> Path:
    _validate_slug(slug)
    project_dir = root / "projects" / slug
    _assert_no_symlink_chain(project_dir, root)
    manifest = project_dir / "project.yaml"
    _assert_no_symlink_chain(manifest, root)
    if not project_dir.is_dir() or not manifest.is_file():
        raise FtwError(f"工程不存在：{slug}", code=EXIT_CONFIG)
    return project_dir


def _trash_base(root: Path) -> Path:
    trash_base = root / TRASH_DIR
    _assert_no_symlink_chain(trash_base, root)
    return trash_base


def _trash_path(root: Path, trash_id: str) -> Path:
    _validate_trash_id(trash_id)
    trash_base = _trash_base(root)
    trash_dir = trash_base / trash_id
    _assert_no_symlink_chain(trash_dir, root)
    meta_path = trash_dir / TRASH_META_FILE
    _assert_no_symlink_chain(meta_path, root)
    if not trash_dir.is_dir() or not meta_path.is_file():
        raise TrashNotFoundError(f"回收站记录不存在：{trash_id}", code=EXIT_CONFIG)
    return trash_dir


def _sidecar_map(slug: str) -> dict[str, Path]:
    """可随项目移入/恢复/删除的 sidecar 相对路径白名单（绝不含只增审计与信号）。"""
    return {
        "recommend": Path("state") / "recommend" / f"{slug}.json",
        "edits": Path("agent") / "edits" / slug,
        "proposals": Path("agent") / "proposals" / slug,
        "snapshots": Path("agent") / "snapshots" / slug,
        "uploads": Path("agent") / "uploads" / slug,
        "plans": Path("agent") / slug / "plans",
    }


def append_project_audit(root: Path, slug: str, record: dict[str, Any]) -> str:
    """向工程只增审计日志追加一条记录（拒绝路径链符号链接）。"""
    audit_path = root / "agent" / "audit" / f"{slug}.jsonl"
    assert_no_symlink_chain(audit_path, root)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"at": _now_iso(), "project": slug, **record}
    with audit_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return f"agent/audit/{slug}.jsonl"


_append_project_audit = append_project_audit


def _ensure_no_active_jobs(root: Path, slug: str, action: str) -> None:
    active = jobs.active_project_jobs(root, slug)
    if active:
        ids = ", ".join(job.id for job in active[:5])
        raise FtwError(
            f"工程 {slug} 存在活跃任务（{ids}），拒绝{action}",
            code=EXIT_CONCURRENT,
            hint="请等待任务结束或先停止任务（R1/R6）",
        )
    active_pipes = pipelines.active_project_pipelines(root, slug)
    if active_pipes:
        ids = ", ".join(pipe.id for pipe in active_pipes[:5])
        raise FtwError(
            f"工程 {slug} 存在活跃流水线（{ids}），拒绝{action}",
            code=EXIT_CONCURRENT,
            hint="请等待流水线结束或先取消流水线（R1/R6）",
        )


def _require_confirm(confirm: bool, action: str) -> None:
    if not confirm:
        raise FtwError(
            f"{action}命中 R4 审批红线，需要显式确认",
            code=EXIT_APPROVAL,
            hint="请传入 confirm=true 后再执行",
        )


def _dual_lock(root: Path, slug: str) -> Any:
    return locks.acquire(root, (runner.project_lock(slug), f"edit:{slug}"))


def _safe_rmtree(path: Path, boundary: Path) -> None:
    _assert_no_symlink_chain(path, boundary)
    if path.exists():
        shutil.rmtree(path)


def _existing_project_names(root: Path) -> set[str]:
    projects_dir = root / "projects"
    if not projects_dir.is_dir():
        return set()
    return {entry.name for entry in projects_dir.iterdir()}


def _read_trash_meta(trash_dir: Path) -> dict[str, Any]:
    meta_path = trash_dir / TRASH_META_FILE
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FtwError(f"回收站元数据损坏：{trash_dir.name}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict):
        raise FtwError(f"回收站元数据格式非法：{trash_dir.name}", code=EXIT_CONFIG)
    return payload


def _write_trash_meta(trash_dir: Path, payload: dict[str, Any]) -> None:
    (trash_dir / TRASH_META_FILE).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _next_trash_id(trash_base: Path) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    while True:
        candidate = f"trash-{stamp}-{uuid.uuid4().hex[:6]}"
        if not (trash_base / candidate).exists():
            return candidate


def _dir_bytes(directory: Path) -> int:
    total = 0
    stack = [directory]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        with suppress(OSError):
                            total += entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total


def derive_slug(display_name: str, existing: Collection[str]) -> str:
    """从显示名确定性派生合法 slug；纯中文等无 ASCII 字符时回退 proj-<sha256[:8]>。"""
    cleaned = display_name.strip()
    ascii_part = re.sub(r"[^a-z0-9]+", "-", cleaned.lower()).strip("-")
    if not ascii_part:
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:8]
        base = f"proj-{digest}"
    elif not ascii_part[0].isalpha() or len(ascii_part) < 2:
        base = f"proj-{ascii_part}"
    else:
        base = ascii_part
    base = base[:SLUG_MAX_LEN].rstrip("-")
    taken = set(existing)
    if base not in taken and PROJECT_NAME_PATTERN.fullmatch(base):
        return base
    index = 2
    while True:
        suffix = f"-{index}"
        candidate = f"{base[: SLUG_MAX_LEN - len(suffix)].rstrip('-')}{suffix}"
        if candidate not in taken and PROJECT_NAME_PATTERN.fullmatch(candidate):
            return candidate
        index += 1


def rename_display_name(root: Path, slug: str, display_name: str) -> dict[str, Any]:
    """仅更新 metadata.display_name；严禁预拿 edit:<slug>，锁职责完全交由 spec.patch_spec。"""
    project_dir = _project_path(root, slug)
    clean_name = _validate_display_name(display_name)
    spec.patch_spec(project_dir, {"metadata": {"display_name": clean_name}})
    audit_ref = _append_project_audit(
        root, slug, {"action": "project.rename", "display_name": clean_name}
    )
    return {"name": slug, "display_name": clean_name, "audit_ref": audit_ref}


def _resolve_clone_identity(
    root: Path, source_slug: str, opts: CloneOptions
) -> tuple[str, str | None]:
    source_dir = _project_path(root, source_slug)
    project, errors = spec.load_project(source_dir / "project.yaml")
    if errors:
        raise FtwError(f"源工程 Spec 校验失败：{errors[0]}", code=EXIT_CONFIG)
    existing = _existing_project_names(root)
    clean_display = (
        _validate_display_name(opts.display_name) if opts.display_name is not None else None
    )
    if opts.name is not None:
        _validate_slug(opts.name)
        new_slug = opts.name
    elif clean_display is not None:
        new_slug = derive_slug(clean_display, existing)
    else:
        new_slug = derive_slug(f"{source_slug}-copy", existing)
    if new_slug in existing or (root / "projects" / new_slug).exists():
        raise FtwError(f"目标工程已存在：{new_slug}", code=EXIT_CONCURRENT)
    if clean_display is None and project.metadata.display_name:
        clean_display = f"{project.metadata.display_name} 副本"[:MAX_DISPLAY_NAME_LEN]
    return new_slug, clean_display


def _copy_filtered_tree(source_dir: Path, temp_dir: Path) -> None:
    temp_dir.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(source_dir, followlinks=False):
        current = Path(dirpath)
        rel_dir = current.relative_to(source_dir)
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            child = current / dirname
            rel_child = rel_dir / dirname if rel_dir.parts else Path(dirname)
            if export.is_excluded(rel_child):
                continue
            if child.is_symlink():
                raise FtwError(f"克隆源含符号链接目录，已拒绝：{rel_child}", code=EXIT_CONFIG)
            (temp_dir / rel_child).mkdir(parents=True, exist_ok=True)
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs
        for filename in sorted(filenames):
            src_file = current / filename
            rel_file = rel_dir / filename if rel_dir.parts else Path(filename)
            if export.is_excluded(rel_file):
                continue
            if src_file.is_symlink():
                raise FtwError(f"克隆源含符号链接文件，已拒绝：{rel_file}", code=EXIT_CONFIG)
            dst_file = temp_dir / rel_file
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file, follow_symlinks=False)


def _rewrite_cloned_spec(temp_dir: Path, new_slug: str, display_name: str | None) -> None:
    manifest = temp_dir / "project.yaml"
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("metadata"), dict):
        raise FtwError("克隆后的 project.yaml 结构异常", code=EXIT_CONFIG)
    raw["metadata"]["name"] = new_slug
    if display_name is not None:
        raw["metadata"]["display_name"] = display_name
    else:
        raw["metadata"].pop("display_name", None)
    errors = spec.validate_mapping(raw)
    if errors:
        raise FtwError(f"克隆后 Spec 校验失败：{errors[0]}", code=EXIT_CONFIG)
    manifest.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _cleanup_clone_staging(root: Path, temp: Path, new_slug: str, existed_edits: bool) -> None:
    edits_dir = root / "agent" / "edits"
    with suppress(FtwError, OSError):
        _safe_rmtree(temp, root)
    with suppress(FtwError, OSError):
        _safe_rmtree(edits_dir / temp.name, root)
    if not existed_edits:
        with suppress(FtwError, OSError):
            _safe_rmtree(edits_dir / new_slug, root)


def _stage_and_commit_clone(
    root: Path,
    source_dir: Path,
    temp: Path,
    target: Path,
    identity: tuple[str, str | None],
) -> None:
    new_slug, display_name = identity
    edits_target_dir = root / "agent" / "edits" / new_slug
    _copy_filtered_tree(source_dir, temp)
    for rel in workspace.PROJECT_DIRS:
        (temp / rel).mkdir(parents=True, exist_ok=True)
    _rewrite_cloned_spec(temp, new_slug, display_name)
    workspace._git_init(temp)
    workspace._git_commit(temp, f"chore: 从 {source_dir.name} 克隆工程骨架")
    baseline = edits.baseline_init(temp)
    edits_target_dir.mkdir(parents=True, exist_ok=True)
    os.replace(baseline, edits_target_dir / baseline.name)
    with suppress(OSError):
        baseline.parent.rmdir()
    if target.exists():
        raise FtwError(f"目标工程已存在：{new_slug}", code=EXIT_CONCURRENT)
    os.replace(temp, target)


def clone_project(
    root: Path, source_slug: str, options: CloneOptions | None = None
) -> dict[str, Any]:
    """克隆工程配置骨架：复用 export.is_excluded，暂存临时目录，git init + baseline 后原子落位。"""
    source_dir = _project_path(root, source_slug)
    opts = options or CloneOptions()
    new_slug, display_name = _resolve_clone_identity(root, source_slug, opts)
    with _dual_lock(root, new_slug):
        projects_dir = root / "projects"
        target = projects_dir / new_slug
        temp_name = f"{TEMP_PROJECT_PREFIX}{new_slug}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        temp = projects_dir / temp_name
        edits_target_dir = root / "agent" / "edits" / new_slug
        edits_temp_dir = root / "agent" / "edits" / temp.name
        for candidate in (target, temp, edits_target_dir, edits_temp_dir):
            _assert_no_symlink_chain(candidate, root)
        if target.exists():
            raise FtwError(f"目标工程已存在：{new_slug}", code=EXIT_CONCURRENT)
        existed_edits = edits_target_dir.exists()
        try:
            _stage_and_commit_clone(root, source_dir, temp, target, (new_slug, display_name))
        except BaseException:
            _cleanup_clone_staging(root, temp, new_slug, existed_edits)
            raise
        audit_ref = _append_project_audit(
            root, new_slug, {"action": "project.clone", "source": source_slug}
        )
    return {
        "name": new_slug,
        "display_name": display_name,
        "source": source_slug,
        "audit_ref": audit_ref,
    }


def _protected_checkpoints(root: Path, slug: str, project_dir: Path) -> set[Path]:
    protected: set[Path] = set()
    for job in jobs.list_project_jobs(root, slug, limit=RESUMABLE_JOB_SCAN_LIMIT):
        if job.status != "failed" or not job.run_dir:
            continue
        run_dir = project_dir / job.run_dir
        _assert_no_symlink_chain(run_dir, project_dir)
        if not run_dir.is_dir():
            continue
        latest = runner._latest_checkpoint(project_dir, run_dir)
        if latest is None:
            continue
        _assert_no_symlink_chain(latest, project_dir)
        protected.add(latest.resolve())
    return protected


def _scan_checkpoints(
    root: Path, slug: str, *, keep_latest_resumable: bool = True
) -> tuple[list[Path], list[Path]]:
    project_dir = _project_path(root, slug)
    for prefix in CHECKPOINT_PARENT_PREFIXES:
        _assert_no_symlink_chain(project_dir / prefix, project_dir)
    protected = (
        _protected_checkpoints(root, slug, project_dir) if keep_latest_resumable else set()
    )
    seen: set[Path] = set()
    cleanable: list[Path] = []
    kept: list[Path] = []
    for pattern in CHECKPOINT_SCAN_GLOBS:
        for base in sorted(project_dir.glob(pattern)):
            _assert_no_symlink_chain(base, project_dir)
            if not base.is_dir():
                continue
            for entry in sorted(base.iterdir()):
                if not CHECKPOINT_DIR_PATTERN.fullmatch(entry.name):
                    continue
                if entry.is_symlink():
                    rel = entry.relative_to(project_dir).as_posix()
                    raise FtwError(f"拒绝符号链接 checkpoint：{rel}", code=EXIT_CONFIG)
                if not entry.is_dir():
                    continue
                resolved = _assert_no_symlink_chain(entry, project_dir)
                if resolved in seen:
                    continue
                seen.add(resolved)
                if resolved in protected:
                    kept.append(entry)
                else:
                    cleanable.append(entry)
    return cleanable, kept


def _checkpoint_entry_info(project_dir: Path, entry: Path) -> dict[str, Any]:
    return {
        "path": entry.relative_to(project_dir).as_posix(),
        "bytes": _dir_bytes(entry),
    }


def disk_usage(root: Path, slug: str) -> dict[str, Any]:
    """统计工程磁盘分布与可清理 checkpoint（只读，拒绝 symlink）。"""
    project_dir = _project_path(root, slug)
    categories: dict[str, int] = {key: 0 for key in (*DISK_CATEGORY_PREFIXES, "other")}
    for entry in project_dir.iterdir():
        if entry.name == ".git" or entry.is_symlink():
            continue
        size = (
            _dir_bytes(entry)
            if entry.is_dir()
            else entry.stat(follow_symlinks=False).st_size
        )
        bucket = entry.name if entry.name in DISK_CATEGORY_PREFIXES else "other"
        categories[bucket] += size
    cleanable, kept = _scan_checkpoints(root, slug, keep_latest_resumable=True)
    clean_infos = [_checkpoint_entry_info(project_dir, item) for item in cleanable]
    kept_infos = [_checkpoint_entry_info(project_dir, item) for item in kept]
    clean_bytes = sum(int(item["bytes"]) for item in clean_infos)
    kept_bytes = sum(int(item["bytes"]) for item in kept_infos)
    return {
        "name": slug,
        "total_bytes": sum(categories.values()),
        "checkpoints_bytes": clean_bytes + kept_bytes,
        "cleanable_checkpoint_bytes": clean_bytes,
        "categories": categories,
        "cleanable_checkpoints": clean_infos,
        "protected_checkpoints": kept_infos,
    }


def clean_checkpoints(
    root: Path,
    slug: str,
    *,
    confirm: bool = False,
    keep_latest_resumable: bool = True,
) -> dict[str, Any]:
    """清理真实非 symlink 的 checkpoint-<digits> 目录，默认保留 R8 可恢复最新断点。"""
    _validate_slug(slug)
    with _dual_lock(root, slug):
        project_dir = _project_path(root, slug)
        _ensure_no_active_jobs(root, slug, "清理 checkpoint")
        _require_confirm(confirm, "清理 checkpoint")
        cleanable, kept = _scan_checkpoints(
            root, slug, keep_latest_resumable=keep_latest_resumable
        )
        removed: list[dict[str, Any]] = []
        for entry in cleanable:
            if entry.is_symlink() or not entry.is_dir():
                continue
            info = _checkpoint_entry_info(project_dir, entry)
            _safe_rmtree(entry, project_dir)
            removed.append(info)
        freed_bytes = sum(int(item["bytes"]) for item in removed)
        kept_paths = [item.relative_to(project_dir).as_posix() for item in kept]
        audit_ref = _append_project_audit(
            root,
            slug,
            {
                "action": "project.clean_checkpoints",
                "keep_latest_resumable": keep_latest_resumable,
                "removed": [item["path"] for item in removed],
                "protected": kept_paths,
                "freed_bytes": freed_bytes,
            },
        )
    return {
        "name": slug,
        "removed": removed,
        "removed_count": len(removed),
        "freed_bytes": freed_bytes,
        "protected": kept_paths,
        "audit_ref": audit_ref,
    }


def _read_display_name(project_dir: Path) -> str | None:
    project, errors = spec.load_project(project_dir / "project.yaml")
    return project.metadata.display_name if not errors else None


def _rollback_trash(
    root: Path,
    trash_dir: Path,
    slug: str,
    state: dict[str, Any],
) -> None:
    trash_id = str(state["trash_id"])
    with suppress(Exception):
        if state.get("db_pipelines"):
            pipelines.restore_project_pipelines(root, trash_id)
    with suppress(Exception):
        if state["db_chat"]:
            chat.restore_project_conversations(root, trash_id)
    with suppress(Exception):
        if state["db_jobs"]:
            jobs.restore_project_jobs(root, trash_id)
    with suppress(Exception):
        if state["saved_reg"] is not None:
            registry.restore_record(root, state["saved_reg"])
    all_restored = True
    for src, dst in reversed(state["moved_sidecars"]):
        try:
            src.parent.mkdir(parents=True, exist_ok=True)
            os.replace(dst, src)
        except OSError:
            all_restored = False
    if state["moved_project"]:
        try:
            os.replace(trash_dir / "project", root / "projects" / slug)
        except OSError:
            all_restored = False
    if all_restored:
        with suppress(FtwError, OSError):
            _safe_rmtree(trash_dir, root)


def _archive_project_db_rows(root: Path, slug: str, state: dict[str, Any]) -> None:
    trash_id = str(state["trash_id"])
    archived_at = str(state["archived_at"])
    state["saved_reg"] = registry.remove_record(root, slug)
    archived_ids = jobs.archive_project_jobs(root, slug, trash_id, archived_at)
    state["db_jobs"] = True
    state["archived_ids"] = archived_ids
    archived_convs = chat.archive_project_conversations(root, slug, trash_id, archived_at)
    state["db_chat"] = True
    state["archived_convs"] = archived_convs
    archived_pipes = pipelines.archive_project_pipelines(root, slug, trash_id, archived_at)
    state["db_pipelines"] = True
    state["archived_pipeline_ids"] = archived_pipes


def _execute_trash_moves(
    root: Path,
    project_dir: Path,
    slug: str,
    trash_dir: Path,
    state: dict[str, Any],
) -> None:
    trash_id = str(state["trash_id"])
    archived_at = str(state["archived_at"])
    display_name = state["display_name"]
    sidecars = _sidecar_map(slug)
    (trash_dir / "sidecars").mkdir(parents=True, exist_ok=True)
    _write_trash_meta(
        trash_dir, {"trash_id": trash_id, "slug": slug, "archived_at": archived_at}
    )
    os.replace(project_dir, trash_dir / "project")
    state["moved_project"] = True
    moved_keys: list[str] = []
    for key, rel in sidecars.items():
        src = root / rel
        if not src.exists():
            continue
        dst = trash_dir / "sidecars" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        state["moved_sidecars"].append((src, dst))
        moved_keys.append(key)
    state["moved_keys"] = moved_keys
    _archive_project_db_rows(root, slug, state)
    _write_trash_meta(
        trash_dir,
        {
            "trash_id": trash_id,
            "slug": slug,
            "display_name": display_name,
            "archived_at": archived_at,
            "sidecars": moved_keys,
            "registry_record": state["saved_reg"],
            "archived_job_ids": state["archived_ids"],
            "archived_conversations": state["archived_convs"],
            "archived_pipeline_ids": state["archived_pipeline_ids"],
        },
    )


def _init_trash_state(trash_id: str, archived_at: str, display_name: str | None) -> dict[str, Any]:
    return {
        "trash_id": trash_id,
        "archived_at": archived_at,
        "display_name": display_name,
        "moved_project": False,
        "moved_sidecars": [],
        "moved_keys": [],
        "saved_reg": None,
        "db_jobs": False,
        "db_chat": False,
        "db_pipelines": False,
        "archived_ids": [],
        "archived_convs": 0,
        "archived_pipeline_ids": [],
    }


def trash_project(root: Path, slug: str, *, confirm: bool = False) -> dict[str, Any]:
    """将闲置工程原子移入 state/trash/<trash_id>/ 并归档数据库行（失败按逆序回滚）。"""
    _validate_slug(slug)
    with _dual_lock(root, slug):
        project_dir = _project_path(root, slug)
        _ensure_no_active_jobs(root, slug, "移入回收站")
        _require_confirm(confirm, "移入回收站")
        trash_base = _trash_base(root)
        trash_base.mkdir(parents=True, exist_ok=True)
        for rel in _sidecar_map(slug).values():
            _assert_no_symlink_chain(root / rel, root)
        trash_id = _next_trash_id(trash_base)
        archived_at = _now_iso()
        display_name = _read_display_name(project_dir)
        trash_dir = trash_base / trash_id
        state = _init_trash_state(trash_id, archived_at, display_name)
        try:
            _execute_trash_moves(root, project_dir, slug, trash_dir, state)
        except BaseException:
            _rollback_trash(root, trash_dir, slug, state)
            raise
        audit_ref = _append_project_audit(
            root,
            slug,
            {
                "action": "project.trash",
                "trash_id": trash_id,
                "sidecars": state["moved_keys"],
                "archived_job_ids": state["archived_ids"],
                "archived_conversations": state["archived_convs"],
                "archived_pipeline_ids": state["archived_pipeline_ids"],
            },
        )
    return {
        "name": slug,
        "display_name": display_name,
        "trash_id": trash_id,
        "archived_at": archived_at,
        "archived_jobs": len(state["archived_ids"]),
        "archived_conversations": int(state["archived_convs"]),
        "archived_pipelines": len(state["archived_pipeline_ids"]),
        "sidecars": state["moved_keys"],
        "audit_ref": audit_ref,
    }


def _parse_trash_summary(entry_name: str, meta: dict[str, Any]) -> dict[str, Any] | None:
    slug = meta.get("slug")
    sidecars = meta.get("sidecars")
    job_ids = meta.get("archived_job_ids")
    conv_count = meta.get("archived_conversations", 0)
    if not isinstance(slug, str) or not slug:
        return None
    if sidecars is not None and not isinstance(sidecars, list):
        return None
    if job_ids is not None and not isinstance(job_ids, list):
        return None
    if isinstance(conv_count, bool) or not isinstance(conv_count, int):
        return None
    return {
        "trash_id": entry_name,
        "name": slug,
        "display_name": meta.get("display_name"),
        "archived_at": meta.get("archived_at"),
        "sidecars": list(sidecars or []),
        "archived_jobs": len(job_ids or []),
        "archived_conversations": conv_count,
    }


def list_trash(root: Path) -> list[dict[str, Any]]:
    """列出回收站条目（按 archived_at 倒序，跳过非法/损坏目录与 symlink）。"""
    trash_base = _trash_base(root)
    if not trash_base.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(trash_base.iterdir(), reverse=True):
        if not TRASH_ID_PATTERN.fullmatch(entry.name) or entry.is_symlink() or not entry.is_dir():
            continue
        meta_path = entry / TRASH_META_FILE
        if meta_path.is_symlink() or not meta_path.is_file():
            continue
        try:
            meta = _read_trash_meta(entry)
            summary = _parse_trash_summary(entry.name, meta)
        except (FtwError, TypeError, ValueError):
            continue
        if summary is not None:
            items.append(summary)
    items.sort(key=lambda item: str(item.get("archived_at") or ""), reverse=True)
    return items


def _load_trash_target(root: Path, trash_id: str) -> _TrashTarget:
    trash_dir = _trash_path(root, trash_id)
    meta = _read_trash_meta(trash_dir)
    slug = str(meta.get("slug") or "")
    _validate_slug(slug)
    return _TrashTarget(trash_id=trash_id, slug=slug, trash_dir=trash_dir, meta=meta)


def _rollback_restore(root: Path, target: _TrashTarget, state: dict[str, Any]) -> None:
    archived_at = str(target.meta.get("archived_at") or _now_iso())
    with suppress(Exception):
        if state.get("db_pipelines"):
            pipelines.archive_project_pipelines(root, target.slug, target.trash_id, archived_at)
    with suppress(Exception):
        if state["db_chat"]:
            chat.archive_project_conversations(root, target.slug, target.trash_id, archived_at)
    with suppress(Exception):
        if state["db_jobs"]:
            jobs.archive_project_jobs(root, target.slug, target.trash_id, archived_at)
    with suppress(Exception):
        if state["registry"]:
            registry.remove_record(root, target.slug)
    for live_path, trash_path in reversed(state["restored_sidecars"]):
        with suppress(OSError):
            trash_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(live_path, trash_path)
    if state["restored_project"]:
        with suppress(OSError):
            os.replace(root / "projects" / target.slug, target.trash_dir / "project")


def _prepare_restore_sidecars(root: Path, target: _TrashTarget) -> list[tuple[Path, Path]]:
    allowed = _sidecar_map(target.slug)
    raw_sidecars = target.meta.get("sidecars")
    if raw_sidecars is None:
        return []
    if not isinstance(raw_sidecars, list):
        raise FtwError("回收站记录 sidecars 字段必须是列表", code=EXIT_CONFIG)
    pairs: list[tuple[Path, Path]] = []
    for raw_key in raw_sidecars:
        if not isinstance(raw_key, str) or raw_key not in allowed:
            raise FtwError(f"回收站记录含非法 sidecar 项：{raw_key!r}", code=EXIT_CONFIG)
        rel = allowed[raw_key]
        src = target.trash_dir / "sidecars" / rel
        dst = root / rel
        _assert_no_symlink_chain(src, root)
        _assert_no_symlink_chain(dst, root)
        if not src.exists():
            continue
        if dst.exists():
            raise FtwError(f"恢复目标 sidecar 已被占用：{rel.as_posix()}", code=EXIT_CONCURRENT)
        pairs.append((src, dst))
    return pairs


def _validated_registry_record(target: _TrashTarget) -> dict[str, Any] | None:
    reg_record = target.meta.get("registry_record")
    if reg_record is None:
        return None
    if not isinstance(reg_record, dict) or reg_record.get("name") != target.slug:
        raise FtwError("回收站记录 registry_record 非法或工程名不匹配", code=EXIT_CONFIG)
    return reg_record


def _execute_restore_moves(
    root: Path,
    target: _TrashTarget,
    project_dst: Path,
    sidecar_pairs: list[tuple[Path, Path]],
    state: dict[str, Any],
) -> None:
    reg_record = _validated_registry_record(target)
    project_dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(target.trash_dir / "project", project_dst)
    state["restored_project"] = True
    for src, dst in sidecar_pairs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        state["restored_sidecars"].append((dst, src))
    if reg_record is not None:
        registry.restore_record(root, reg_record)
        state["registry"] = True
    jobs.restore_project_jobs(root, target.trash_id)
    state["db_jobs"] = True
    chat.restore_project_conversations(root, target.trash_id)
    state["db_chat"] = True
    pipelines.restore_project_pipelines(root, target.trash_id)
    state["db_pipelines"] = True
    _safe_rmtree(target.trash_dir, root)


def restore_project(root: Path, trash_id: str) -> dict[str, Any]:
    """从回收站恢复工程与关联数据（双锁 + 原 slug 空闲校验 + 逆序回滚）。"""
    target = _load_trash_target(root, trash_id)
    with _dual_lock(root, target.slug):
        project_dst = root / "projects" / target.slug
        _assert_no_symlink_chain(project_dst, root)
        if project_dst.exists():
            raise FtwError(
                f"原工程名已被占用：{target.slug}",
                code=EXIT_CONCURRENT,
                hint="请先移走或重命名占用该 slug 的工程后再恢复",
            )
        project_src = target.trash_dir / "project"
        _assert_no_symlink_chain(project_src, root)
        if not project_src.is_dir():
            raise FtwError(f"回收站工程目录缺失：{trash_id}", code=EXIT_CONFIG)
        _validated_registry_record(target)
        sidecar_pairs = _prepare_restore_sidecars(root, target)
        state: dict[str, Any] = {
            "restored_project": False,
            "restored_sidecars": [],
            "registry": False,
            "db_jobs": False,
            "db_chat": False,
            "db_pipelines": False,
        }
        try:
            _execute_restore_moves(root, target, project_dst, sidecar_pairs, state)
        except BaseException:
            _rollback_restore(root, target, state)
            raise
        audit_ref = _append_project_audit(
            root, target.slug, {"action": "project.restore", "trash_id": trash_id}
        )
    return {
        "name": target.slug,
        "display_name": target.meta.get("display_name"),
        "trash_id": trash_id,
        "audit_ref": audit_ref,
    }


def purge_trash(
    root: Path,
    trash_id: str,
    *,
    confirm: bool = False,
    keep_idempotency_key: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """彻底删除回收站工程（先落库后删目录，不信任可变 meta.json 的 archived_job_ids）。"""
    target = _load_trash_target(root, trash_id)
    with _dual_lock(root, target.slug):
        _require_confirm(confirm, "彻底删除回收站工程")
        _assert_no_symlink_chain(target.trash_dir, root)
        chat.mark_project_conversations_purged(root, trash_id)
        purged_job_ids = jobs.mark_project_jobs_purged(root, trash_id)
        purged_pipeline_ids = pipelines.mark_project_pipelines_purged(root, trash_id)
        cleared = jobs.clear_project_idempotency(
            root,
            target.slug,
            archived_job_ids=purged_job_ids,
            archived_pipeline_ids=purged_pipeline_ids,
            exclude_key=keep_idempotency_key,
        )
        _safe_rmtree(target.trash_dir, root)
        audit_ref = _append_project_audit(
            root,
            target.slug,
            {
                "action": "project.purge",
                "trash_id": trash_id,
                "cleared_idempotency": cleared,
            },
        )
    return {
        "name": target.slug,
        "trash_id": trash_id,
        "purged": True,
        "cleared_idempotency": cleared,
        "audit_ref": audit_ref,
    }
