"""模型 id → 本地快照：训练前把 id 解析成已经下载好的那份权重。

Spec 里写的是模型 id（如 `Qwen/Qwen2.5-0.5B-Instruct`），但训练真正要的是
一份确定的权重。解析到本地快照后，实验目录里的配方副本写的是路径，
命令凭证也记下这份路径——事后能说清「这次跑的是哪份权重」。

解析不到不拦：本地没有就让引擎自己去下载（模型源不可达由引擎报错），
命令凭证里 `local: false` 如实记着。
"""

from __future__ import annotations

import os
from pathlib import Path

MODELSCOPE_CACHE_ENV = "MODELSCOPE_CACHE"
HF_HOME_ENV = "HF_HOME"
HF_HUB_CACHE_ENV = "HF_HUB_CACHE"
DEFAULT_MODELSCOPE_CACHE = "~/.cache/modelscope"
DEFAULT_HF_HOME = "~/.cache/huggingface"


def _modelscope_cache() -> Path:
    """ModelScope 缓存根：环境变量优先，默认 ~/.cache/modelscope。"""
    return Path(os.environ.get(MODELSCOPE_CACHE_ENV) or DEFAULT_MODELSCOPE_CACHE).expanduser()


def _hf_cache() -> Path:
    """HuggingFace 缓存根：HF_HUB_CACHE 优先，否则 <HF_HOME>/hub。"""
    explicit = os.environ.get(HF_HUB_CACHE_ENV)
    if explicit:
        return Path(explicit).expanduser()
    home = os.environ.get(HF_HOME_ENV) or DEFAULT_HF_HOME
    return Path(home).expanduser() / "hub"


def _mtime(path: Path) -> float:
    """修改时间；读不到当 0（排序时沉到末尾，不抛错）。"""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _newest_snapshot(snapshots: Path) -> Path | None:
    """快照目录里可能有多份（HF 按 commit、ModelScope 一般是 master）：取最新那份。"""
    if not snapshots.is_dir():
        return None
    candidates = [child for child in snapshots.iterdir() if child.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=_mtime)


def resolve_snapshot(model_id: str, source: str) -> Path | None:
    """把模型 id 解析成本地快照目录；本地没有就返回 None。

    已经是本地路径的 id 原样返回；其余按来源去对应缓存里找。
    """
    candidate = Path(model_id).expanduser()
    if candidate.is_dir():
        return candidate
    # 缓存目录用 Org--Name 命名（两个来源都是这个约定）。
    slug = model_id.replace("/", "--")
    if source == "modelscope":
        return _newest_snapshot(_modelscope_cache() / "models" / slug / "snapshots")
    if source == "hf":
        return _newest_snapshot(_hf_cache() / f"models--{slug}" / "snapshots")
    return None
