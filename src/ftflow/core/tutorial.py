"""内置一键教程示例（REQ-ONB-001 / ADR-0025 决策 5）。

示例数据从包内 `src/ftflow/core/assets/tutorial/raw.jsonl` 经 `importlib.resources`
读取（不放 `templates/project/`，避免污染 `paths.template_hash()`）。
"""

from __future__ import annotations

import importlib.resources
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ftflow.core import importer, lifecycle, profile, workspace

TUTORIAL_BASE_SLUG = "tutorial-cs"
TUTORIAL_DISPLAY_NAME = "客服问答示例"
TUTORIAL_GOAL = "客服物流问答示例：快速体验数据画像、选型与微调流程"
TUTORIAL_ORIGIN = "builtin://tutorial/raw.jsonl"


def _load_tutorial_bytes() -> bytes:
    resource = importlib.resources.files("ftflow.core").joinpath(
        "assets", "tutorial", "raw.jsonl"
    )
    return resource.read_bytes()


def _next_tutorial_slug(root: Path) -> str:
    """分配空闲教程 slug：tutorial-cs、tutorial-cs-2、tutorial-cs-3…"""
    projects_dir = root / "projects"
    existing = (
        {entry.name for entry in projects_dir.iterdir()}
        if projects_dir.is_dir()
        else set()
    )
    if TUTORIAL_BASE_SLUG not in existing:
        return TUTORIAL_BASE_SLUG
    index = 2
    while f"{TUTORIAL_BASE_SLUG}-{index}" in existing:
        index += 1
    return f"{TUTORIAL_BASE_SLUG}-{index}"


def _safe_cleanup_dir(path: Path, root: Path) -> None:
    """仅删除位于 workspace root 内且祖先链无符号链接的本次新建目录。"""
    try:
        lifecycle.assert_no_symlink_chain(path, root)
    except Exception:
        return
    if path.exists():
        try:
            shutil.rmtree(path)
        except OSError:
            pass  # 清理失败不掩盖原始异常


def _check_tutorial_paths(root: Path, project_dir: Path, project_edits_dir: Path) -> None:
    for path in (
        root / "projects",
        project_dir,
        root / "agent",
        root / "agent" / "edits",
        project_edits_dir,
    ):
        lifecycle.assert_no_symlink_chain(path, root)


def create_tutorial_project(root: Path) -> dict[str, Any]:
    """一键创建带内置客服问答示例数据与画像的体验工程；失败时回滚清理。"""
    lifecycle.assert_no_symlink_chain(root / "projects", root)
    slug = _next_tutorial_slug(root)
    project_dir = root / "projects" / slug
    project_edits_dir = root / "agent" / "edits" / slug
    _check_tutorial_paths(root, project_dir, project_edits_dir)
    existed_edits = project_edits_dir.exists()
    created_project = False
    try:
        workspace.new_project(
            root,
            slug,
            TUTORIAL_GOAL,
            None,
            options=workspace.NewProjectOptions(
                auto_method=True,
                display_name=TUTORIAL_DISPLAY_NAME,
            ),
        )
        created_project = True
        with tempfile.TemporaryDirectory(prefix="ftflow-tutorial-") as tmp:
            sample_path = Path(tmp) / "raw.jsonl"
            sample_path.write_bytes(_load_tutorial_bytes())
            import_report = importer.run_import(
                project_dir,
                sample_path,
                fmt="jsonl",
                origin=TUTORIAL_ORIGIN,
            )
        profile.generate_profile(project_dir)
    except BaseException:
        if created_project:
            _safe_cleanup_dir(project_dir, root)
        if not existed_edits and project_edits_dir.exists():
            _safe_cleanup_dir(project_edits_dir, root)
        raise
    return {
        "name": slug,
        "display_name": TUTORIAL_DISPLAY_NAME,
        "origin": TUTORIAL_ORIGIN,
        "profile_path": profile.PROFILE_PATH,
        "import": import_report,
    }
