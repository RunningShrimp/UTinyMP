"""生成物契约验收（G1–G5，AGENTS §3.6）：只读，不改工程文件。

静态检查，不跑训练、不装依赖；`verify --standalone` 用它回答
「这把工程目录拷走、离开平台还能不能跑」。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from ftflow.core.generator import RECIPE_PATH
from ftflow.core.spec import load_project

CHECKS = ("SPEC", "G1", "G2", "G3", "G4", "G5")
README_COMMANDS = (
    "pip install -r requirements.txt",
    "python build_data.py",
    "bash launch.sh",
)
SKIP_DIRS = {".git", ".venv", "__pycache__"}
ABSOLUTE_PATH = re.compile(r"(/Users/|/home/|/root/|[A-Za-z]:\\\\|(^|\s)/[a-z]+/)")
PINNED = re.compile(r"^[A-Za-z0-9_.\-\[\]]+==[^\s=]+$")
FTFLOW_IMPORT = re.compile(r"^\s*(?:from|import)\s+ftflow\b", re.MULTILINE)


@dataclass(frozen=True)
class Issue:
    check: str
    message: str


def _text_files(project_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in project_dir.rglob("*"):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix in {".py", ".sh", ".yaml", ".yml", ".txt", ".md", ".json"}:
            files.append(path)
    return sorted(files)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def check_g1(project_dir: Path) -> list[Issue]:
    """G1：生成物不 import ftflow。"""
    issues = []
    for path in project_dir.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if FTFLOW_IMPORT.search(_read(path)):
            issues.append(Issue("G1", f"{path.relative_to(project_dir)} 引用了平台包 ftflow"))
    return issues


def check_g2(project_dir: Path) -> list[Issue]:
    """G2：README 给出三条能直接跑的命令。"""
    readme = project_dir / "README.md"
    if not readme.is_file():
        return [Issue("G2", "缺少 README.md")]
    body = _read(readme)
    return [
        Issue("G2", f"README 缺少命令：{command}")
        for command in README_COMMANDS
        if command not in body
    ]


def check_g3(project_dir: Path) -> list[Issue]:
    """G3：路径全部相对工程根。"""
    issues = []
    for path in _text_files(project_dir):
        relative = path.relative_to(project_dir)
        if relative.suffix == ".json":
            continue
        for number, line in enumerate(_read(path).splitlines(), 1):
            if ABSOLUTE_PATH.search(line):
                issues.append(Issue("G3", f"{relative}:{number} 含绝对路径：{line.strip()[:60]}"))
    return issues


def check_g4(project_dir: Path) -> list[Issue]:
    """G4：依赖与引擎版本钉死，配方可解析。"""
    issues: list[Issue] = []
    requirements = project_dir / "requirements.txt"
    if not requirements.is_file():
        issues.append(Issue("G4", "缺少 requirements.txt"))
    else:
        for line in _read(requirements).splitlines():
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            if not PINNED.match(text):
                issues.append(Issue("G4", f"requirements 未钉版本：{text}"))
    recipe_path = project_dir / RECIPE_PATH
    if not recipe_path.is_file():
        issues.append(Issue("G4", f"缺少 {RECIPE_PATH}"))
        return issues
    try:
        recipe = yaml.safe_load(_read(recipe_path))
    except yaml.YAMLError as exc:
        issues.append(Issue("G4", f"{RECIPE_PATH} 无法解析：{exc}"))
        return issues
    if not isinstance(recipe, dict) or not recipe.get("model_name_or_path"):
        issues.append(Issue("G4", f"{RECIPE_PATH} 缺少 model_name_or_path"))
    return issues


def check_g5(project_dir: Path) -> list[Issue]:
    """G5：移走平台目录后仍可运行——Python 可编译，工程内引用不越界。"""
    issues: list[Issue] = []
    for path in project_dir.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        relative = path.relative_to(project_dir)
        try:
            compile(_read(path), str(relative), "exec")
        except SyntaxError as exc:
            issues.append(Issue("G5", f"{relative}:{exc.lineno} 语法错误：{exc.msg}"))
    spec_path = project_dir / "project.yaml"
    if spec_path.is_file():
        spec = yaml.safe_load(_read(spec_path)) or {}
        for source in (spec.get("data") or {}).get("sources") or []:
            if not isinstance(source, dict):
                continue
            value = str(source.get("path", ""))
            if ".." in Path(value).parts or Path(value).is_absolute():
                issues.append(Issue("G5", f"数据源路径越出工程目录：{value}"))
    return issues


def verify_project(project_dir: Path) -> list[Issue]:
    """按 SPEC / G1–G5 顺序返回全部问题；空列表表示通过。"""
    if not (project_dir / "project.yaml").is_file():
        return [Issue("SPEC", f"{project_dir} 不是生成的工程：缺 project.yaml")]
    _, errors = load_project(project_dir / "project.yaml")
    issues = [Issue("SPEC", str(error)) for error in errors]
    issues += check_g1(project_dir)
    issues += check_g2(project_dir)
    issues += check_g3(project_dir)
    issues += check_g4(project_dir)
    issues += check_g5(project_dir)
    return issues


def summarize(issues: list[Issue]) -> dict[str, list[str]]:
    """按检查项分组，供 CLI 打印 PASS/FAIL。"""
    grouped: dict[str, list[str]] = {check: [] for check in CHECKS}
    for issue in issues:
        grouped.setdefault(issue.check, []).append(issue.message)
    return grouped
