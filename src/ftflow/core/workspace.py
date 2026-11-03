"""Workspace 与工程骨架：init / new / list。目录契约见 PRD §10.1 与 §6.7。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from ftflow.core.errors import FtwError
from ftflow.core.generator import generate_files
from ftflow.core.spec import load_project

WORKSPACE_FILE = "ftflow.yaml"
WORKSPACE_DIRS = ("projects", "cache", "registry", "runs", "state", "targets", "images")
PROJECT_DIRS = (
    "datasets/source",
    "datasets/processed",
    "datasets/validated",
    "pipelines",
    "recipes",
    "distill/prompts",
    "distill/tasks",
    "experiments",
    "artifacts/checkpoints",
    "artifacts/adapters",
    "artifacts/exports",
    "reports",
)
TEMPLATE_YAML = Path(__file__).resolve().parents[3] / "templates" / "project" / "project.yaml"
TEMPLATE_GITIGNORE = Path(__file__).resolve().parents[3] / "templates" / "project" / "gitignore"


def workspace_root(start: Path) -> Path:
    """从 start 向上找 ftflow.yaml；找不到就报错。"""
    for candidate in (start, *start.parents):
        if (candidate / WORKSPACE_FILE).is_file():
            return candidate
    raise FtwError(f"当前目录不是 workspace：未找到 {WORKSPACE_FILE}", hint="先运行 ftflow init")


def init_workspace(root: Path, name: str) -> tuple[Path, list[Path]]:
    """建 workspace 骨架；幂等：已存在则保留现状，只补缺的目录。"""
    root.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    manifest = root / WORKSPACE_FILE
    if not manifest.is_file():
        manifest.write_text(
            yaml.safe_dump(
                {"apiVersion": "ftflow/v1", "kind": "Workspace", "name": name, "cache": "cache"},
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        created.append(manifest)
    for rel in WORKSPACE_DIRS:
        path = root / rel
        if not path.exists():
            path.mkdir(parents=True)
            created.append(path)
    return root, created


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def new_project(root: Path, name: str, goal: str | None, model: str | None) -> Path:
    """按模板生成可独立运行的工程并 git init；已存在则拒绝，不覆盖。"""
    target = root / "projects" / name
    if target.exists():
        raise FtwError(f"工程已存在：{target}", hint="换一个名字，或先归档旧工程")

    template = TEMPLATE_YAML.read_text(encoding="utf-8").replace("__MODEL__", DEFAULT_MODEL)
    spec = yaml.safe_load(template)
    spec["metadata"]["name"] = name
    spec["metadata"]["goal"] = goal or "未填写：改 project.yaml 的 metadata.goal，再重新生成"
    if model:
        spec["model"]["id"] = model

    for rel in PROJECT_DIRS:
        (target / rel).mkdir(parents=True)
    (target / "project.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (target / ".gitignore").write_text(
        TEMPLATE_GITIGNORE.read_text(encoding="utf-8"), encoding="utf-8"
    )

    project, errors = load_project(target / "project.yaml")
    if errors:
        raise FtwError(
            f"生成的 project.yaml 校验失败：{errors[0]}",
            hint="检查 templates/project/project.yaml 与 templates/project/gitignore",
        )
    generate_files(target, project)
    _git_init(target)
    _git_commit(target, "chore: 由 ftflow 生成工程骨架")
    return target


def _git_init(path: Path) -> None:
    """R12：生成即 git init。git 不在时留一行提示，不阻断生成。"""
    try:
        subprocess.run(["git", "init", "-q"], cwd=path, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        (path / "GIT-INIT-FAILED.txt").write_text(
            "git init 失败：检查 git 是否安装。工程本身可用，但缺少版本记录。\n",
            encoding="utf-8",
        )


def _git_commit(path: Path, message: str) -> None:
    """首个快照，供用户看到生成后的 diff；失败不阻断生成。"""
    commands = (
        ["git", "add", "-A"],
        [
            "git",
            "-c",
            "user.name=ftflow",
            "-c",
            "user.email=ftflow@local",
            "commit",
            "-q",
            "-m",
            message,
        ],
    )
    try:
        for command in commands:
            subprocess.run(command, cwd=path, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        pass


def list_projects(root: Path) -> list[dict[str, str]]:
    """列出 projects/*/project.yaml 的摘要；坏文件不抛错，标记为 invalid。"""
    base = root / "projects"
    rows: list[dict[str, str]] = []
    if not base.is_dir():
        return rows
    for project_yaml in sorted(base.glob("*/project.yaml")):
        project, errors = load_project(project_yaml)
        rows.append(
            {
                "name": project_yaml.parent.name,
                "version": project.metadata.version if not errors else "-",
                "status": "ok" if not errors else f"invalid({len(errors)})",
                "path": str(project_yaml.parent),
            }
        )
    return rows


def validate_project_file(path: Path) -> list[str]:
    """给 CLI 用：返回可读的错误行。"""
    _, errors = load_project(path)
    return [str(error) for error in errors]
