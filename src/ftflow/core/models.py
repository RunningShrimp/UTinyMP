"""模型 id → 本地快照：训练前把 id 解析成已经下载好的那份权重。

Spec 里写的是模型 id（如 `Qwen/Qwen2.5-0.5B-Instruct`），但训练真正要的是
一份确定的权重。解析到本地快照后，实验目录里的配方副本写的是路径，
命令凭证也记下这份路径——事后能说清「这次跑的是哪份权重」。

两条来源：
- 平台 pull 出来的缓存（`<workspace>/cache`，布局与 ModelScope 缓存一致）
- 工具自己的缓存（ModelScope / HuggingFace）

解析不到不拦：本地没有就让引擎自己去下载（模型源不可达由引擎报错），
命令凭证里 `local: false` 如实记着。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ftflow.core import settings
from ftflow.core.errors import EXIT_SOURCE, FtwError

MODELSCOPE_CACHE_ENV = "MODELSCOPE_CACHE"
HF_HOME_ENV = "HF_HOME"
HF_HUB_CACHE_ENV = "HF_HUB_CACHE"
DEFAULT_MODELSCOPE_CACHE = "~/.cache/modelscope"
DEFAULT_HF_HOME = "~/.cache/huggingface"
DOWNLOAD_TIMEOUT_S = 3600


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


def _newest_snapshot(snapshots: Path, require_config: bool = False) -> Path | None:
    """快照目录里可能有多份：优先含 config.json 的最新份，按需回退最新子目录。"""
    if not snapshots.is_dir():
        return None
    candidates = [child for child in snapshots.iterdir() if child.is_dir()]
    if not candidates:
        return None
    with_config = [child for child in candidates if (child / "config.json").is_file()]
    if require_config:
        return max(with_config, key=_mtime) if with_config else None
    return max(with_config or candidates, key=_mtime)


def platform_cache(project_dir: Path) -> Path | None:
    """工程所在工作区的有效 pull 缓存根；不在工作区里就返回 None（零副作用）。"""
    if project_dir.parent.name != "projects":
        return None
    return settings.effective_cache_root(project_dir.parent.parent)


def resolve_snapshot(
    model_id: str, source: str, pull_cache: Path | None = None
) -> Path | None:
    """把模型 id 解析成本地快照目录；本地没有就返回 None。

    已经是本地路径的 id 原样返回；其余按来源去对应缓存里找。
    pull_cache 是平台 pull 出来的缓存根（`<workspace>/cache`），优先于工具自己的缓存。
    """
    candidate = Path(model_id).expanduser()
    if candidate.is_dir():
        return candidate
    # 缓存目录用 Org--Name 命名（两个来源都是这个约定）。
    slug = model_id.replace("/", "--")
    if source == "modelscope":
        roots = [_modelscope_cache() / "models"]
        if pull_cache is not None:
            roots.insert(0, pull_cache / "models")
        for require_config in (True, False):
            for root in roots:
                found = _newest_snapshot(
                    root / slug / "snapshots", require_config=require_config
                )
                if found is not None:
                    return found
        return None
    if source == "hf":
        return _newest_snapshot(_hf_cache() / f"models--{slug}" / "snapshots")
    return None


def _has_snapshot(snapshots: Path) -> bool:
    """检查快照目录是否存在至少一个含 config.json 的子目录（只读、吞 OSError）。"""
    try:
        return _newest_snapshot(snapshots, require_config=True) is not None
    except OSError:
        return False


def is_safe_hub_id(model_id: str) -> bool:
    """校验 Hub 模型 ID：禁空、控制字符、空白、反斜杠、前导 / 或 ~ 及 .. 路径段。"""
    if not model_id:
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in model_id):
        return False
    if "\\" in model_id or model_id.startswith("/") or model_id.startswith("~"):
        return False
    return ".." not in model_id.split("/")


_is_safe_hub_id = is_safe_hub_id


def is_model_cached(root: Path, model_id: str, *, hf_id: str | None = None) -> bool:
    """只读检查 Hub 模型是否已缓存（ModelScope 与 HF）；忽略本地同名目录碰撞。

    读取工作区 settings.json 或缓存目录遇到 (FtwError, OSError) 时兜底返回 False，
    绝不因损坏配置弄崩只读模型目录接口。HF 快照要求存在 config.json。
    """
    if not is_safe_hub_id(model_id):
        return False
    try:
        pull_cache = settings.effective_cache_root(root)
    except (FtwError, OSError):
        pull_cache = None
    ms_slug = model_id.replace("/", "--")
    ms_roots: list[Path] = []
    if pull_cache is not None:
        ms_roots.append(pull_cache / "models")
    ms_roots.append(_modelscope_cache() / "models")
    if any(_has_snapshot(base / ms_slug / "snapshots") for base in ms_roots):
        return True
    hf_target = hf_id if hf_id is not None else model_id
    if not is_safe_hub_id(hf_target):
        return False
    hf_slug = hf_target.replace("/", "--")
    return _has_snapshot(_hf_cache() / f"models--{hf_slug}" / "snapshots")


def _snapshot_stats(snapshot: Path) -> dict[str, Any]:
    """快照里的文件数与总大小：给用户看落了多少东西。"""
    files = [path for path in snapshot.rglob("*") if path.is_file()]
    return {"files": len(files), "bytes": sum(path.stat().st_size for path in files)}


def _pull_env_and_secrets(root: Path | None) -> tuple[dict[str, str], tuple[str, ...]]:
    return settings.merged_hub_env(root)


def _require_modelscope_binary(source: str) -> str:
    if source != "modelscope":
        hint = (
            "模型已经是本机路径，不用 pull"
            if source == "local"
            else "把 Spec 的 model.source 改成 modelscope，或手动把权重放到本地缓存里"
        )
        raise FtwError(f"暂不支持从 {source} 拉模型", code=EXIT_SOURCE, hint=hint)
    binary = shutil.which("modelscope")
    if binary is None:
        raise FtwError(
            "本机没有 modelscope 命令，拉不了模型",
            code=EXIT_SOURCE,
            hint="pip install modelscope 后重试",
        )
    return binary


def pull(
    model_id: str, source: str, cache_root: Path, *, root: Path | None = None
) -> dict[str, Any]:
    """把模型拉到平台缓存，返回落点与统计。

    给出 root 时将工作区 hub 凭据与镜像合并进子进程 env，并对失败输出做脱敏。
    """
    binary = _require_modelscope_binary(source)
    slug = model_id.replace("/", "--")
    existed = (cache_root / "models" / slug / "snapshots").is_dir()
    env, secret_values = _pull_env_and_secrets(root)
    completed = subprocess.run(
        [binary, "download", "--model", model_id, "--cache-dir", str(cache_root)],
        capture_output=True,
        text=True,
        timeout=DOWNLOAD_TIMEOUT_S,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        raw_detail = (completed.stderr or completed.stdout or "").strip()
        detail = settings.scrub_secrets(raw_detail, secret_values)[-200:]
        raise FtwError(
            f"ModelScope 拉取失败：{model_id}",
            code=EXIT_SOURCE,
            hint=detail or "看 modelscope download 的输出",
        )
    snapshot = _newest_snapshot(cache_root / "models" / slug / "snapshots")
    if snapshot is None:
        raise FtwError(
            f"拉完了但找不到快照：{model_id}",
            code=EXIT_SOURCE,
            hint="看 modelscope download 的输出，确认缓存目录",
        )
    stats = _snapshot_stats(snapshot)
    return {
        "id": model_id,
        "source": source,
        "path": str(snapshot),
        "cache_dir": str(cache_root),
        "skipped": existed,
        **stats,
    }
