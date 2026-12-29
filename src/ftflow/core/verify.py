"""生成物契约验收（G1–G5，AGENTS §3.6）：只读，不改工程文件。

G1–G4 是静态检查；G5 会把工程拷到临时目录真跑一次数据构建，
证明离开平台目录仍能运行。`verify --standalone` 用它回答
→「这把工程目录拷走、离开平台还能不能跑」。

注意：G5 会**执行工程里的 build_data.py**（副本、120 秒超时、
PYTHONPATH 上放会报错的 ftflow 桩）。这是 G5 的定义决定的——
不真跑就证明不了「离开平台仍能跑」。因此 verify 的信任边界是
「你自己生成的工程」；验收来路不明的工程前先读一遍 build_data.py。
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow import __version__
from ftflow.core import ports
from ftflow.core.errors import FtwError
from ftflow.core.paths import (
    LOCK_PATH,
    RECIPE_PATH,
    TRAIN_RECIPE_PATH,
    assert_no_symlink_chain,
    template_hash,
)
from ftflow.core.spec import load_project

CHECKS = ("SPEC", "G1", "G2", "G3", "G4", "G5", "G6")
README_COMMANDS = (
    "pip install -r requirements.txt",
    "python build_data.py",
    "bash launch.sh --dry-run",
)
SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "artifacts",
    "experiments",
    "reports",
    "datasets/processed",
    "distill/cache",
    "distill/traces",
}
# 段标记：`# --- name ---`。名字不能以短横开头，否则 `# -------` 这种分隔线会被当成空段。
SEGMENT_MARKER = re.compile(r"^#\s*---\s*([^-\s][^#]*?)\s*---\s*$")
PINNED = re.compile(r"^[A-Za-z0-9_.\-\[\]]+==[^\s=]+$")
_MARKER_VARS = frozenset(
    {
        "python_version",
        "python_full_version",
        "os_name",
        "sys_platform",
        "platform_release",
        "platform_system",
        "platform_version",
        "platform_machine",
        "platform_python_implementation",
        "implementation_name",
        "implementation_version",
        "extra",
    }
)
_MARKER_TOKEN = re.compile(
    r"""
    \s*(?:
        (?P<op>===|==|!=|<=|>=|<|>|~=)
        |(?P<paren>[()])
        |(?P<str>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")
        |(?P<ident>[A-Za-z_][A-Za-z0-9_.]*)
    )
    """,
    re.VERBOSE,
)
# 绝对路径三类：已知家目录/系统根、盘符路径、引号里的绝对文件路径。
# 盘符前不许有字母，否则 http:// 会被误判；引号路径要带扩展名，
# 否则 serve/app.py 的 "/v1/chat/completions" 这类接口路由会被误判。
ABSOLUTE_PATH = re.compile(
    r"(/Users/|/home/|/root/|/opt/|/etc/|/var/|/tmp/|/mnt/|/srv/"
    r"|/private/|/Volumes/|/Applications/|/workspace/"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/]"
    r"|[\"'](?!https?://)/[^\"'\s]*/[^\"'\s]*\.[A-Za-z0-9]+[\"']"
    r"|(^|[\s=\"'(])/[a-z][a-z_.\-]*/)"
)
IMPORT_TO_REQUIREMENT = {"yaml": "pyyaml"}
# 散文文件不查绝对路径：README、报告与生成说明里的路径不是运行依赖。
PROSE_SUFFIXES = frozenset({".md"})
# YAML 里的路径字段：这些键下的值是路径，必须相对工程根。
# 其余键（goal、说明、样例、提示词）只是文本，里面出现路径不代表路径依赖。
PATH_KEYS = frozenset(
    {
        "path",
        "paths",
        "dir",
        "dirs",
        "file",
        "files",
        "src",
        "dst",
        "source_path",
        "data_path",
        "train_file",
        "model_path",
        "cache_dir",
        "output_dir",
        "input_path",
        "output_path",
        "log_path",
    }
)
STANDALONE_TIMEOUT_S = 120
BUILD_DATA_MISSING_SOURCE_EXIT = 4
MAX_MARKER_DEPTH = 32
_NORMALIZE_PKG_RE = re.compile(r"[-_.]+")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class Issue:
    """一条验收结论。level=note 是提示（可见但不算失败），error 才阻断。"""

    check: str
    message: str
    level: str = "error"

    @property
    def is_error(self) -> bool:
        return self.level != "note"


_SINGLE_SKIP_DIRS = frozenset(entry for entry in SKIP_DIRS if "/" not in entry)
_NESTED_SKIP_DIRS = frozenset(entry.strip("/") for entry in SKIP_DIRS if "/" in entry)


def copytree_ignore(project_dir: Path) -> Callable[[str, list[str]], set[str]]:
    """copytree 忽略函数：跳过大产物/缓存目录，保留源码与验证必需目录。"""
    base = project_dir.resolve()

    def _ignore(directory: str, names: list[str]) -> set[str]:
        rel_dir = Path(directory).resolve().relative_to(base)
        ignored: set[str] = set()
        for name in names:
            if name in _SINGLE_SKIP_DIRS:
                ignored.add(name)
                continue
            rel_posix = (rel_dir / name).as_posix() if rel_dir != Path(".") else name
            if rel_posix in _NESTED_SKIP_DIRS:
                ignored.add(name)
        return ignored

    return _ignore


def _walk_project_files(project_dir: Path) -> list[Path]:
    """原地剪枝遍历工程文件，不递归进入 artifacts/experiments/缓存等大目录。"""
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(project_dir):
        rel_dir = Path(dirpath).relative_to(project_dir)
        kept: list[str] = []
        for dirname in sorted(dirnames):
            rel_sub = (rel_dir / dirname).as_posix() if rel_dir != Path(".") else dirname
            if dirname in _SINGLE_SKIP_DIRS or rel_sub in _NESTED_SKIP_DIRS:
                continue
            kept.append(dirname)
        dirnames[:] = kept
        for filename in sorted(filenames):
            candidate = Path(dirpath) / filename
            if candidate.is_file():
                files.append(candidate)
    return files


def _text_files(project_dir: Path) -> list[Path]:
    return [
        path
        for path in _walk_project_files(project_dir)
        if path.suffix in {".py", ".sh", ".yaml", ".yml", ".txt", ".md", ".json"}
    ]


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _python_files(project_dir: Path) -> list[Path]:
    return [path for path in _walk_project_files(project_dir) if path.suffix == ".py"]


def _is_ftflow(module: str) -> bool:
    """ftflow 包根判定：ftflow、ftflow.core 都算。"""
    return module.split(".")[0] == "ftflow"


def _imported_modules(path: Path) -> set[str]:
    """文件里 import 到的模块名（语法错的文件按没 import 处理）。"""
    try:
        tree = ast.parse(_read(path))
    except SyntaxError:
        return set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module)
    return modules


def _imports_ftflow(path: Path) -> bool:
    """用 ast 判 Python 文件是否 import 平台包 ftflow。

    覆盖 import ftflow、import os, ftflow、from ftflow.x import y、from . import ftflow。
    """
    try:
        tree = ast.parse(_read(path))
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_is_ftflow(alias.name) for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and _is_ftflow(node.module):
                return True
            if any(_is_ftflow(alias.name) for alias in node.names):
                return True
    return False


def check_g1(project_dir: Path) -> list[Issue]:
    """G1：生成物不 import ftflow。"""
    return [
        Issue("G1", f"{path.relative_to(project_dir)} 引用了平台包 ftflow")
        for path in _python_files(project_dir)
        if _imports_ftflow(path)
    ]


def _command_lines(body: str) -> set[str]:
    """README 里的命令行：去掉行首缩进与反引号后取整行文本。"""
    lines: set[str] = set()
    for raw in body.splitlines():
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        text = text.strip("`").strip()
        if text:
            lines.add(text)
    return lines


def check_g2(project_dir: Path) -> list[Issue]:
    """G2：README 给出三条能直接跑的命令；含 launch.py 时须另列跨平台干跑命令。

    要求整行出现：子串匹配会把「bash launch.sh --dry-run」当成「bash launch.sh」，
    于是永远不训练的命令也算通过。
    """
    readme = project_dir / "README.md"
    if not readme.is_file():
        return [Issue("G2", "缺少 README.md")]
    commands = _command_lines(_read(readme))
    required = list(README_COMMANDS)
    if (project_dir / "launch.py").is_file():
        required.append("python launch.py --dry-run")
    return [
        Issue("G2", f"README 缺少命令：{command}")
        for command in required
        if command not in commands
    ]


def _yaml_path_line(line: str) -> bool:
    """YAML 这一行是不是路径字段。

    只认 `- key:` / `key:` 形式的键；列表项与散文字段不算路径依赖，
    否则「目标：处理 /opt/data 的数据」这种散文会误报成路径越界。
    """
    stripped = line.strip()
    if stripped.startswith("-"):
        stripped = stripped.lstrip("- ").strip()
    key = stripped.split(":", 1)[0].strip().strip("\"'").lower()
    return key in PATH_KEYS


def check_g3(project_dir: Path) -> list[Issue]:
    """G3：路径全部相对工程根。

    分三种口径查，避免把散文当路径依赖：
    - 代码与脚本（.py/.sh/.txt 等）按行查；
    - YAML 只查路径字段（`path:`、`cache_dir:` 这类键）；
    - Markdown 与 JSON 不查：那是给人看的文本。
    """
    issues = []
    for path in _text_files(project_dir):
        relative = path.relative_to(project_dir)
        if relative.suffix == ".json" or relative.suffix in PROSE_SUFFIXES:
            continue
        yaml_file = relative.suffix in {".yaml", ".yml"}
        for number, line in enumerate(_read(path).splitlines(), 1):
            if not ABSOLUTE_PATH.search(line):
                continue
            if yaml_file and not _yaml_path_line(line):
                continue
            issues.append(Issue("G3", f"{relative}:{number} 含绝对路径：{line.strip()[:60]}"))
    return issues


def _split_marker(line: str) -> tuple[str, str | None]:
    """拆分 `pkg==ver; marker` 为 (spec, marker)；无分号时 marker 为 None。"""
    spec, sep, marker = line.partition(";")
    if not sep:
        return line.strip(), None
    return spec.strip(), marker.strip()


def _tokenize_marker(marker: str) -> list[tuple[str, str]] | None:
    """将 PEP 508 环境标记切分为 token 列表；含非法字符返回 None。"""
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(marker):
        if not marker[pos:].strip():
            break
        match = _MARKER_TOKEN.match(marker, pos)
        if match is None:
            return None
        kind = match.lastgroup
        if kind is None:
            return None
        tokens.append((kind, match.group(kind)))
        pos = match.end()
    return tokens


def _parse_marker_value(tokens: list[tuple[str, str]], pos: int) -> int | None:
    if pos >= len(tokens):
        return None
    kind, value = tokens[pos]
    if kind == "str" or (kind == "ident" and value in _MARKER_VARS):
        return pos + 1
    return None


def _parse_marker_op(tokens: list[tuple[str, str]], pos: int) -> int | None:
    if pos >= len(tokens):
        return None
    kind, value = tokens[pos]
    if kind == "op" or (kind == "ident" and value == "in"):
        return pos + 1
    if (
        kind == "ident"
        and value == "not"
        and pos + 1 < len(tokens)
        and tokens[pos + 1] == ("ident", "in")
    ):
        return pos + 2
    return None


def _parse_marker_expr(
    tokens: list[tuple[str, str]], pos: int, depth: int = 0
) -> int | None:
    if depth > MAX_MARKER_DEPTH or pos >= len(tokens):
        return None
    if tokens[pos] == ("paren", "("):
        end = _parse_marker_or(tokens, pos + 1, depth + 1)
        if end is None or end >= len(tokens) or tokens[end] != ("paren", ")"):
            return None
        return end + 1
    left = _parse_marker_value(tokens, pos)
    if left is None:
        return None
    op_end = _parse_marker_op(tokens, left)
    if op_end is None:
        return None
    return _parse_marker_value(tokens, op_end)


def _parse_marker_and(
    tokens: list[tuple[str, str]], pos: int, depth: int = 0
) -> int | None:
    end = _parse_marker_expr(tokens, pos, depth)
    while end is not None and end < len(tokens) and tokens[end] == ("ident", "and"):
        end = _parse_marker_expr(tokens, end + 1, depth)
    return end


def _parse_marker_or(
    tokens: list[tuple[str, str]], pos: int, depth: int = 0
) -> int | None:
    end = _parse_marker_and(tokens, pos, depth)
    while end is not None and end < len(tokens) and tokens[end] == ("ident", "or"):
        end = _parse_marker_and(tokens, end + 1, depth)
    return end


def _valid_marker(marker: str) -> bool:
    """用纯标准库递归下降校验 PEP 508 环境标记语法（限嵌套深度防 RecursionError）。"""
    tokens = _tokenize_marker(marker)
    if not tokens:
        return False
    end = _parse_marker_or(tokens, 0)
    return end == len(tokens)


def _is_valid_requirement(line: str) -> bool:
    """判定一行是否为钉死依赖 `pkg==ver[; valid_marker]`。"""
    spec, marker = _split_marker(line)
    if not PINNED.match(spec):
        return False
    return marker is None or _valid_marker(marker)


def _parse_requirements(text: str) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """按 `# --- name ---` 分段解析 requirements.txt。

    返回 (段列表, 问题列表)：段是 (段名, 钉死的需求)；
    「注释掉的依赖」与「没钉版本的依赖」都算没钉死。
    """
    segments: list[tuple[str, list[str]]] = []
    problems: list[str] = []
    name = ""
    items: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        marker = SEGMENT_MARKER.match(line)
        if marker:
            if name or items:
                segments.append((name, items))
            name = marker.group(1).strip()
            items = []
            continue
        if not line:
            continue
        if line.startswith("#"):
            body = line.lstrip("#").strip()
            if _is_valid_requirement(body):
                problems.append(f"依赖被注释掉，视为未钉死：{body}")
            continue
        if not _is_valid_requirement(line):
            problems.append(f"requirements 未钉版本：{line}")
            continue
        items.append(line)
    if name or items:
        segments.append((name, items))
    return segments, problems


def _normalize_package_name(name: str) -> str:
    """按 PEP 503 归一化包名（去首尾空白、合并 -_. 为 - 并转小写）。"""
    return _NORMALIZE_PKG_RE.sub("-", name.strip()).lower()


def _package_name(requirement: str) -> str:
    """取钉死依赖的包名（去掉 extras 与版本号并按 PEP 503 归一化）。"""
    name = requirement.split("==", 1)[0]
    return _normalize_package_name(re.split(r"[\[\s]", name)[0])


def _pinned_versions(segments: list[tuple[str, list[str]]]) -> dict[str, str]:
    """段列表 → 包名到版本的映射（剥离 PEP 508 环境标记与空白）。"""
    versions: dict[str, str] = {}
    for _, items in segments:
        for item in items:
            spec, _ = _split_marker(item)
            _, _, version = spec.partition("==")
            versions[_package_name(spec)] = version.strip()
    return versions


def _third_party_imports(project_dir: Path) -> set[str]:
    """工程内 *.py 的第三方 import 名（标准库不算）。"""
    names: set[str] = set()
    for path in _python_files(project_dir):
        for module in _imported_modules(path):
            root = module.split(".")[0]
            if root and root not in sys.stdlib_module_names:
                names.add(root)
    return names


def _local_module_names(project_dir: Path) -> set[str]:
    """工程根下的本地 Python 模块与包名（如 _runtime.py → _runtime），不计入第三方依赖。"""
    names: set[str] = set()
    for path in _python_files(project_dir):
        rel = path.relative_to(project_dir)
        if len(rel.parts) == 1 and path.stem != "__init__":
            names.add(path.stem)
        elif len(rel.parts) == 2 and rel.name == "__init__.py":
            names.add(rel.parts[0])
    return names


def _coverage_issues(project_dir: Path, pinned: dict[str, str]) -> list[Issue]:
    """工程代码 import 的第三方包必须被 requirements 钉住，否则 G4 是空的。"""
    local_modules = _local_module_names(project_dir)
    missing = []
    for name in sorted(_third_party_imports(project_dir)):
        if name in local_modules:
            continue
        package = IMPORT_TO_REQUIREMENT.get(name, name)
        if _normalize_package_name(package) not in pinned:
            missing.append(package)
    return [
        Issue("G4", f"工程代码 import {package}，requirements.txt 没有钉住这个依赖")
        for package in missing
    ]


def _lock_engine_issues(engine: dict[str, Any], pinned: dict[str, str]) -> list[Issue]:
    """按 package（缺省或纯空白回退 name，PEP 503 归一化）比对 lock 与 requirements。"""
    raw_pkg = engine.get("package")
    raw_name = str(engine["name"]).strip()
    candidate = raw_pkg.strip() if isinstance(raw_pkg, str) and raw_pkg.strip() else raw_name
    pkg = _normalize_package_name(candidate)
    if pkg not in pinned:
        return [Issue("G4", f"requirements.txt 未钉住引擎 {pkg} 的版本")]
    if pinned[pkg] != engine["version"]:
        return [
            Issue(
                "G4",
                f"{LOCK_PATH} 的引擎版本 {engine['version']} "
                f"与 requirements.txt 的 {pinned[pkg]} 不一致",
            )
        ]
    return []


def _lock_issues(project_dir: Path, pinned: dict[str, str]) -> list[Issue]:
    """ftflow.lock 必须存在，并记着生成器版本、引擎版本与模板集 hash。

    模板 hash 只当诊断信息：不阻断存量工程，仅以 note 提示跑 ftflow regenerate。
    """
    path = project_dir / LOCK_PATH
    if not path.is_file():
        return [Issue("G4", f"缺少 {LOCK_PATH}")]
    try:
        lock = yaml.safe_load(_read(path))
    except yaml.YAMLError as exc:
        return [Issue("G4", f"{LOCK_PATH} 无法解析：{exc}")]
    if not isinstance(lock, dict):
        return [Issue("G4", f"{LOCK_PATH} 顶层必须是映射")]
    issues: list[Issue] = []
    generator = lock.get("generator")
    version = generator.get("version") if isinstance(generator, dict) else None
    if version != __version__:
        issues.append(
            Issue("G4", f"{LOCK_PATH} 的生成器版本是 {version}，当前平台是 {__version__}")
        )
    engine = lock.get("engine")
    if not isinstance(engine, dict) or not engine.get("name") or not engine.get("version"):
        issues.append(Issue("G4", f"{LOCK_PATH} 缺少引擎名与版本"))
        return issues
    templates = lock.get("templates")
    digest = templates.get("hash") if isinstance(templates, dict) else None
    current = template_hash()
    if digest != current:
        # 提示而非阻断：模板更新了不代表这个工程坏了，只是它是旧模板生成的。
        issues.append(
            Issue(
                "G4",
                f"{LOCK_PATH} 记录的是旧模板集（{digest}，当前 {current}）；"
                "要同步新模板跑 ftflow regenerate（只出 diff，不覆盖手改）",
                level="note",
            )
        )
    issues.extend(_lock_engine_issues(engine, pinned))
    return issues


def _is_safe_recipe_relpath(relpath: Any) -> bool:
    """校验配方相对路径不含越界（..）、前导斜杠、反斜杠、盘符或控制字符。"""
    if not isinstance(relpath, str):
        return False
    cleaned = relpath.strip()
    if not cleaned or cleaned != relpath:
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return False
    if cleaned.startswith(("/", "\\")) or "\\" in cleaned or _WIN_DRIVE_RE.match(cleaned):
        return False
    return all(part and part not in {".", ".."} for part in cleaned.split("/"))


def _active_recipe_relpath(project_dir: Path) -> str:
    """按 project.yaml 首步 backend 解析活动配方路径；未知/非法路径回退默认 RECIPE_PATH。"""
    spec_path = project_dir / "project.yaml"
    if not spec_path.is_file():
        return RECIPE_PATH
    try:
        raw = yaml.safe_load(_read(spec_path))
    except yaml.YAMLError:
        return RECIPE_PATH
    training = raw.get("training") if isinstance(raw, dict) else None
    steps = training.get("steps") if isinstance(training, dict) else None
    first = steps[0] if isinstance(steps, list) and steps and isinstance(steps[0], dict) else {}
    backend = first.get("backend")
    if not isinstance(backend, str) or not backend.strip():
        return RECIPE_PATH
    try:
        adapter = ports.get_engine_adapter(backend)
    except FtwError:
        return RECIPE_PATH
    rel = getattr(adapter, "RECIPE_PATH", RECIPE_PATH)
    return rel if _is_safe_recipe_relpath(rel) else RECIPE_PATH


def _recipe_issues(project_dir: Path) -> list[Issue]:
    """配方必须存在、非符号链接、能解析，且带非空字符串 model_name_or_path 或 model。"""
    active_rel = _active_recipe_relpath(project_dir)
    issues: list[Issue] = []
    for relative in dict.fromkeys((active_rel, TRAIN_RECIPE_PATH)):
        path = project_dir / relative
        try:
            assert_no_symlink_chain(path, project_dir)
        except FtwError as exc:
            issues.append(Issue("G4", f"{relative} 路径非法：{exc.message}"))
            continue
        if not path.is_file():
            issues.append(Issue("G4", f"缺少 {relative}"))
            continue
        try:
            recipe = yaml.safe_load(_read(path))
        except yaml.YAMLError as exc:
            issues.append(Issue("G4", f"{relative} 无法解析：{exc}"))
            continue
        model_val = (
            recipe.get("model_name_or_path") or recipe.get("model")
            if isinstance(recipe, dict)
            else None
        )
        if not isinstance(model_val, str) or not model_val.strip():
            issues.append(Issue("G4", f"{relative} 缺少 model_name_or_path 或 model"))
    return issues


def check_g4(project_dir: Path) -> list[Issue]:
    """G4：依赖与引擎版本钉死——分段钉死、覆盖工程实际 import、ftflow.lock 对得上、配方可解析。"""
    issues: list[Issue] = []
    pinned: dict[str, str] = {}
    requirements = project_dir / "requirements.txt"
    if not requirements.is_file():
        issues.append(Issue("G4", "缺少 requirements.txt"))
    else:
        segments, problems = _parse_requirements(_read(requirements))
        issues.extend(Issue("G4", problem) for problem in problems)
        if not segments or not segments[0][0]:
            issues.append(Issue("G4", "requirements.txt 没有分段标记（# --- name ---）"))
        for name, items in segments:
            if not items:
                issues.append(Issue("G4", f"requirements 段为空：{name or '(未命名)'}"))
        pinned = _pinned_versions(segments)
        issues.extend(_coverage_issues(project_dir, pinned))
    issues.extend(_lock_issues(project_dir, pinned))
    issues.extend(_recipe_issues(project_dir))
    return issues


def _syntax_issues(project_dir: Path) -> list[Issue]:
    """工程内 Python 必须能编译。"""
    issues: list[Issue] = []
    for path in _python_files(project_dir):
        relative = path.relative_to(project_dir)
        try:
            compile(_read(path), str(relative), "exec")
        except SyntaxError as exc:
            issues.append(Issue("G5", f"{relative}:{exc.lineno} 语法错误：{exc.msg}"))
    return issues


def _source_path_issues(project_dir: Path) -> list[Issue]:
    """数据源路径不能越出工程目录；project.yaml 顶层不是映射时如实报出来。"""
    spec_path = project_dir / "project.yaml"
    if not spec_path.is_file():
        return []
    try:
        spec = yaml.safe_load(_read(spec_path))
    except yaml.YAMLError as exc:
        return [Issue("G5", f"project.yaml 无法解析：{exc}")]
    if not isinstance(spec, dict):
        return [Issue("G5", "project.yaml 顶层必须是映射")]
    data = spec.get("data")
    sources = data.get("sources") if isinstance(data, dict) else None
    issues: list[Issue] = []
    for source in sources or []:
        if not isinstance(source, dict):
            continue
        value = str(source.get("path", ""))
        if ".." in Path(value).parts or Path(value).is_absolute():
            issues.append(Issue("G5", f"数据源路径越出工程目录：{value}"))
    return issues


def _run_build_data(copy: Path) -> list[Issue]:
    """在工程副本里跑 build_data.py，把失败原因（stderr 尾巴）带回来。

    判据：进程能起来，且退出码是 0 或 4。
    退出码 4 是 build_data.py 的「缺少数据源」——新工程本来就没有数据，
    属于正常状态，判为通过；其他非零退出码都是契约问题。
    """
    stub = copy.parent / "blocked"
    stub.mkdir(exist_ok=True)
    (stub / "ftflow.py").write_text(
        "raise ImportError('ftflow is not importable outside the platform')\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(stub)
    try:
        result = subprocess.run(
            [sys.executable, "build_data.py"],
            cwd=copy,
            capture_output=True,
            text=True,
            timeout=STANDALONE_TIMEOUT_S,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return [Issue("G5", f"build_data.py 超过 {STANDALONE_TIMEOUT_S}s 没结束")]
    except OSError as exc:
        return [Issue("G5", f"build_data.py 起不来：{exc}")]
    if result.returncode in (0, BUILD_DATA_MISSING_SOURCE_EXIT):
        return []
    tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
    return [Issue("G5", f"独立运行 build_data.py 退出码 {result.returncode}：{' | '.join(tail)}")]


def _standalone_run_issues(project_dir: Path) -> list[Issue]:
    """把工程拷到临时目录跑一次 build_data.py，证明它不依赖平台目录。

    副本放在平台目录之外，且 PYTHONPATH 上放一个会报错的 ftflow 桩：
    工程里只要 import 平台包就会立刻炸，不靠「没 import 就没事」。
    """
    entry = project_dir / "build_data.py"
    if not entry.is_file():
        return [Issue("G5", "缺少 build_data.py：无法验证独立运行")]
    with tempfile.TemporaryDirectory(prefix="ftflow-standalone-") as tmp:
        copy = Path(tmp) / "project"
        shutil.copytree(project_dir, copy, ignore=copytree_ignore(project_dir))
        issues = [
            Issue("G5", f"{path.relative_to(copy)} 引用了平台包 ftflow")
            for path in _python_files(copy)
            if _imports_ftflow(path)
        ]
        return issues + _run_build_data(copy)


def check_g5(project_dir: Path) -> list[Issue]:
    """G5：移走平台目录后仍可运行——代码能编译、数据构建能跑起来、引用不越界。"""
    issues: list[Issue] = []
    issues.extend(_syntax_issues(project_dir))
    issues.extend(_source_path_issues(project_dir))
    issues.extend(_standalone_run_issues(project_dir))
    return issues


def check_g6(project_dir: Path) -> list[Issue]:
    """G6：生成物里没有 agent——Agent 在平台侧，生成工程只运行与训练。"""
    issues: list[Issue] = []
    spec_path = project_dir / "project.yaml"
    try:
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return issues  # 解析问题由 G5 报
    if isinstance(raw, dict) and "agent" in raw:
        issues.append(
            Issue("G6", "project.yaml 含 agent 段：Agent 属于平台，生成工程不嵌 agent")
        )
    for relative in ("proposals", "experiments/agent"):
        if (project_dir / relative).exists():
            issues.append(
                Issue("G6", f"生成物含 {relative}/：Agent 产物应写到 workspace 的 agent/")
            )
    return issues


def verify_project(project_dir: Path) -> list[Issue]:
    """按 SPEC / G1–G6 顺序返回全部问题；空列表表示通过。"""
    if not (project_dir / "project.yaml").is_file():
        return [Issue("SPEC", f"{project_dir} 不是生成的工程：缺 project.yaml")]
    _, errors = load_project(project_dir / "project.yaml")
    issues = [Issue("SPEC", str(error)) for error in errors]
    issues += check_g1(project_dir)
    issues += check_g2(project_dir)
    issues += check_g3(project_dir)
    issues += check_g4(project_dir)
    issues += check_g5(project_dir)
    issues += check_g6(project_dir)
    return issues


def summarize(issues: list[Issue]) -> dict[str, list[str]]:
    """按检查项分组，供 CLI 打印 PASS/FAIL。"""
    grouped: dict[str, list[str]] = {check: [] for check in CHECKS}
    for issue in issues:
        grouped.setdefault(issue.check, []).append(issue.message)
    return grouped


def split_notes(issues: list[Issue]) -> tuple[list[Issue], list[Issue]]:
    """分成「阻断项」与「提示项」：提示要让人看见，但不让验收失败。"""
    errors = [issue for issue in issues if issue.is_error]
    notes = [issue for issue in issues if not issue.is_error]
    return errors, notes
