"""工程自身 git：保存、打归档 tag。每个生成工程一个仓库（AGENTS §6.7）。

归档只打 tag，不复制数据；打 tag 前要求工作树干净，避免把半成品当成基线。
入库只走显式文本路径白名单（AGENTS §2.6 R5）：权重、数据集与产物一律不进版本库，
所以这里不用 `git add -A`，只 add 白名单里的具体文件。
"""

from __future__ import annotations

import os
import subprocess
import warnings
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from ftflow.core.errors import FtwError

GIT_IDENTITY = ("-c", "user.name=ftflow", "-c", "user.email=ftflow@local")

# 可入库的文本后缀：工程配置、脚本与说明。权重/数据集靠后缀与排除目录双重挡掉。
STAGEABLE_SUFFIXES = frozenset({".py", ".sh", ".yaml", ".yml", ".txt", ".md", ".jsonl"})
# 需要精确放行的文件名（后缀规则覆盖不到或需要单独允许的）。
STAGEABLE_NAMES = frozenset({"project.yaml", "ftflow.lock", ".gitignore"})
# 一律不入库的目录名（AGENTS §2.6 R5/R12：数据、产物与报告不进版本库）。
EXCLUDED_DIRS = frozenset({".git", "datasets", "artifacts", "experiments", "reports", "state"})
# 一律不入库的目录前缀（相对工程根）。
EXCLUDED_PREFIXES = ("distill/cache", "distill/traces")
# 单文件入库上限 1 MiB：文本配置远小于此，权重与数据集大几个数量级。
MAX_STAGE_BYTES = 1024 * 1024


def _git(target: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args], cwd=target, capture_output=True, text=True, check=False
    )
    if check and completed.returncode != 0:
        raise FtwError(
            f"git {' '.join(args)} 失败：{completed.stderr.strip()[:200]}",
            hint="检查工程仓库状态（ftflow list / git status）",
        )
    return completed


def is_repo(target: Path) -> bool:
    return (target / ".git").is_dir()


def _is_excluded(relative: Path) -> bool:
    """相对路径是否落在一律不入库的目录里。"""
    if any(part in EXCLUDED_DIRS for part in relative.parts[:-1]):
        return True
    text = relative.as_posix()
    return any(text == prefix or text.startswith(f"{prefix}/") for prefix in EXCLUDED_PREFIXES)


def _is_stageable(relative: Path) -> bool:
    """白名单：后缀在允许集合内，或文件名被显式放行。"""
    return relative.name in STAGEABLE_NAMES or relative.suffix.lower() in STAGEABLE_SUFFIXES


def _file_size(path: Path) -> int | None:
    """文件大小；读不到时返回 None（按不可入库处理）。"""
    try:
        return path.stat().st_size
    except OSError:
        return None


def _iter_files(root: Path) -> Iterator[Path]:
    """遍历工程内文件，跳过不入库的目录。"""
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        relative_dir = here.relative_to(root)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in EXCLUDED_DIRS and not _is_excluded(relative_dir / name)
        )
        for filename in sorted(filenames):
            yield here / filename


def _drop_ignored(target: Path, paths: list[str]) -> list[str]:
    """剔除被 .gitignore 忽略的路径：git add 撞上忽略项会整条失败。"""
    if not paths:
        return []
    completed = subprocess.run(
        ["git", "check-ignore", "-z", "--stdin"],
        cwd=target,
        input="\0".join(paths) + "\0",
        capture_output=True,
        text=True,
        check=False,
    )
    ignored = {item for item in completed.stdout.split("\0") if item}
    return [path for path in paths if path not in ignored]


def stage_text_files(target: Path) -> tuple[list[str], list[str]]:
    """挑出工程内可入库的文本文件；返回 (相对路径, 被跳过的超大文件)。"""
    candidates: list[str] = []
    skipped: list[str] = []
    for path in _iter_files(target):
        relative = path.relative_to(target)
        if _is_excluded(relative) or not _is_stageable(relative):
            continue
        size = _file_size(path)
        if size is None or size > MAX_STAGE_BYTES:
            shown = size if size is not None else "大小未知"
            skipped.append(f"{relative.as_posix()}（{shown} 字节）")
            continue
        candidates.append(relative.as_posix())
    return _drop_ignored(target, candidates), skipped


def commit_files(target: Path, paths: list[str], message: str) -> str:
    """显式 add 指定路径后提交；没有可提交内容时返回空串。"""
    if not paths:
        return ""
    _git(target, ["add", "--", *paths])
    staged = _git(target, ["diff", "--cached", "--name-only", "-z", "--", *paths]).stdout
    if not staged.strip("\0"):
        return ""
    _git(target, [*GIT_IDENTITY, "commit", "-q", "-m", message, "--", *paths])
    return _git(target, ["rev-parse", "--short", "HEAD"]).stdout.strip()


def save(target: Path, message: str) -> str:
    """提交工程内的文本改动，返回短哈希；无改动返回空串。"""
    if not is_repo(target):
        raise FtwError(f"不是 git 仓库：{target.name}", hint="用 ftflow new 生成工程")
    paths, skipped = stage_text_files(target)
    if skipped:
        warnings.warn(
            f"跳过 {len(skipped)} 个超过 {MAX_STAGE_BYTES // 1024} KiB 的文件："
            f"{'; '.join(skipped)}",
            stacklevel=2,
        )
    return commit_files(target, paths, message)


def is_clean(target: Path) -> bool:
    return not _git(target, ["status", "--porcelain"]).stdout.strip()


def is_clean_for_archive(target: Path) -> bool:
    """归档口径的干净判定：忽略 *.ftflow-new 暂存文件。

    它们是 regenerate 的差异暂存（工具产物，随时可再生成/丢弃），不是用户
    改动；算进 dirty 会让 archive 的 hint（先 ftflow save）永远走不通——
    save 的白名单本就不收暂存文件（全功能验收实测抓出）。
    """
    out = _git(target, ["status", "--porcelain"]).stdout
    lines = [
        line
        for line in out.splitlines()
        if line.strip() and not line.rstrip().endswith(".ftflow-new")
    ]
    return not lines


def last_commit(target: Path) -> dict[str, str] | None:
    """最近一次提交：短哈希与提交时间；不是仓库或还没有提交返回 None。"""
    if not is_repo(target):
        return None
    completed = _git(target, ["log", "-1", "--format=%h%x09%cI"], check=False)
    line = completed.stdout.strip()
    if completed.returncode != 0 or not line:
        return None
    commit, _, when = line.partition("\t")
    return {"hash": commit, "date": when}


def pending_changes(target: Path) -> list[str]:
    """未提交改动的清单（状态 + 路径）；给人看 diff 用的。"""
    if not is_repo(target):
        return []
    out = _git(target, ["status", "--porcelain"], check=False).stdout
    items: list[str] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        items.append(f"{line[:2].strip() or '?'} {line[3:].strip()}")
    return items


def tag_exists(target: Path, tag: str) -> bool:
    """tag 在不在。"""
    if not is_repo(target):
        return False
    return bool(_git(target, ["tag", "--list", tag], check=False).stdout.strip())


def list_tags(target: Path) -> list[str]:
    """工程里的 tag（按创建时间倒序）。"""
    if not is_repo(target):
        return []
    out = _git(target, ["tag", "--list", "--sort=-creatordate"], check=False).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def create_tag(target: Path, tag: str, message: str) -> None:
    """打带说明的 tag；同名就报错，不覆盖旧归档。"""
    if tag_exists(target, tag):
        raise FtwError(f"tag 已存在：{tag}", hint="换个名字或等一天")
    _git(target, [*GIT_IDENTITY, "tag", "-a", tag, "-m", message])


def next_archive_tag(target: Path) -> str:
    """归档 tag 名：archive/<日期>；当天重名就加序号（PRD US-MGR-005）。"""
    base = f"archive/{datetime.now().strftime('%Y-%m-%d')}"
    tag = base
    index = 2
    while tag_exists(target, tag):
        tag = f"{base}-{index}"
        index += 1
    return tag


def files_changed_since(target: Path, ref: str) -> list[str]:
    """相对某个 ref 哪些文件不同（恢复前先给人看）。"""
    if not is_repo(target):
        return []
    out = _git(target, ["diff", "--name-only", ref, "--"], check=False).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def restore_from_tag(target: Path, tag: str) -> None:
    """把 tag 里的代码与配置恢复到工作树。

    只动索引里的已跟踪文件：数据、产物与实验都不在版本库里，恢复碰不到它们。
    """
    _git(target, ["restore", "--source", tag, "--worktree", "--", "."])


def archive(target: Path) -> str:
    """给当前 HEAD 打 archive/<日期> tag；要求工作树干净且 tag 不重名。

    干净口径忽略 *.ftflow-new 暂存（is_clean_for_archive）。
    """
    if not is_repo(target):
        raise FtwError(f"不是 git 仓库：{target.name}", hint="用 ftflow new 生成工程")
    if not is_clean_for_archive(target):
        raise FtwError(
            "工程有未提交改动，不能归档", hint="先运行 ftflow save <name> -m '...'"
        )
    tag = next_archive_tag(target)
    create_tag(target, tag, "ftflow archive")
    return tag
