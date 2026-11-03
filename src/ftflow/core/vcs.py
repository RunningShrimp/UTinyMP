"""工程自身 git：保存、打归档 tag。每个生成工程一个仓库（AGENTS §6.7）。

归档只打 tag，不复制数据；打 tag 前要求工作树干净，避免把半成品当成基线。
"""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

from ftflow.core.errors import FtwError

GIT_IDENTITY = ("-c", "user.name=ftflow", "-c", "user.email=ftflow@local")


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


def save(target: Path, message: str) -> str:
    """提交工程内的文本改动，返回短哈希；无改动返回空串。"""
    if not is_repo(target):
        raise FtwError(f"不是 git 仓库：{target.name}", hint="用 ftflow new 生成工程")
    _git(target, ["add", "-A"])
    if _git(target, ["diff", "--cached", "--quiet"], check=False).returncode == 0:
        return ""
    _git(target, [*GIT_IDENTITY, "commit", "-q", "-m", message])
    return _git(target, ["rev-parse", "--short", "HEAD"]).stdout.strip()


def is_clean(target: Path) -> bool:
    return not _git(target, ["status", "--porcelain"]).stdout.strip()


def archive(target: Path) -> str:
    """给当前 HEAD 打 archive-<时间> tag；要求工作树干净且 tag 不重名。"""
    if not is_repo(target):
        raise FtwError(f"不是 git 仓库：{target.name}", hint="用 ftflow new 生成工程")
    if not is_clean(target):
        raise FtwError(
            "工程有未提交改动，不能归档", hint="先运行 ftflow save <name> -m '...'"
        )
    tag = f"archive-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    if _git(target, ["tag", "--list", tag]).stdout.strip():
        raise FtwError(f"tag 已存在：{tag}", hint="等一秒再试")
    _git(target, [*GIT_IDENTITY, "tag", "-a", tag, "-m", "ftflow archive"])
    return tag
