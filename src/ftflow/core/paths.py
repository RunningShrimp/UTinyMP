"""纯路径常量与零依赖定位函数（叶模块，供 core 各模块共用，避免循环依赖）。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.fs import package_asset_dir

WORKSPACE_FILE = "ftflow.yaml"
WORKSPACE_CACHE_DIR: str = "cache"
# 工程名规则，与 Canonical Spec 的 Metadata.name 同一条（src/ftflow/core/spec.py）。
# 名字会拼进 root/projects/<name>，所以落盘前必须先校验，否则就是路径穿越。
PROJECT_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9-]{1,38}$")
# 生成期间的临时目录前缀：写完再原子改名，避免留下半成品工程（US-GEN-001）。
TEMP_PROJECT_PREFIX = ".tmp-"

TEMPLATE_DIR = package_asset_dir("templates") / "project"
PIPELINE_PATH = "pipelines/data_pipeline.yaml"
# 默认回退配方相对路径；多引擎活动配方解析统一走 ports.recipe_relpath_for_backend
# 与 ports.active_recipe_relpaths。
RECIPE_PATH = "recipes/llamafactory_sft.yaml"
TRAIN_RECIPE_PATH = "train/recipe.yaml"
TEACHER_PATH = "distill/teacher.yaml"
LOCK_PATH = "ftflow.lock"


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


def workspace_root(start: Path) -> Path:
    """从 start 向上找 ftflow.yaml；找不到就报错。"""
    for candidate in (start, *start.parents):
        if (candidate / WORKSPACE_FILE).is_file():
            return candidate
    raise FtwError(f"当前目录不是 workspace：未找到 {WORKSPACE_FILE}", hint="先运行 ftflow init")


def agent_home(project_dir: Path) -> Path:
    """平台侧 Agent 的产物根：<workspace>/agent，不在生成工程内（ADR-0004）。"""
    return workspace_root(project_dir) / "agent"


def template_hash() -> str:
    """模板集 hash：templates/project 下所有模板源文件按相对路径排序求 sha256，取前 16 位。

    只覆盖模板源，不覆盖渲染结果：渲染结果随 Spec 变，模板集只随 ftflow 版本变，
    因此这个 hash 能回答「这份工程是不是用当前这版模板生成的」。
    """
    digest = hashlib.sha256()
    for path in sorted(TEMPLATE_DIR.rglob("*")):
        if not path.is_file():
            continue
        digest.update(path.relative_to(TEMPLATE_DIR).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]
