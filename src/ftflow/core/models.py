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
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ftflow.core import model_pull, settings
from ftflow.core.errors import EXIT_SOURCE, FtwError

validate_strict_hub_id = model_pull.validate_strict_hub_id
validate_revision = model_pull.validate_revision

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


def _ms_roots(pull_cache: Path | None) -> list[Path]:
    roots = [_modelscope_cache() / "models"]
    if pull_cache is not None:
        roots.insert(0, pull_cache / "models")
    return roots


def _hf_roots(pull_cache: Path | None) -> list[Path]:
    roots = [_hf_cache()]
    if pull_cache is not None:
        roots.insert(0, pull_cache / "hf" / "hub")
    return roots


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


def _search_snapshots(roots: list[Path], dir_name: str) -> Path | None:
    for require_config in (True, False):
        for root in roots:
            found = _newest_snapshot(root / dir_name / "snapshots", require_config=require_config)
            if found is not None:
                return found
    return None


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
        return _search_snapshots(_ms_roots(pull_cache), slug)
    if source == "hf":
        return _search_snapshots(_hf_roots(pull_cache), f"models--{slug}")
    return None


def _has_snapshot(snapshots: Path) -> bool:
    """检查快照目录是否存在至少一个含 config.json 的子目录（只读、吞 OSError）。"""
    try:
        return _newest_snapshot(snapshots, require_config=True) is not None
    except OSError:
        return False


def _find_cached_snapshot(roots: list[Path], dir_name: str) -> Path | None:
    for base in roots:
        try:
            found = _newest_snapshot(base / dir_name / "snapshots", require_config=True)
        except OSError:
            continue
        if found is not None:
            return found
    return None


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


def _safe_pull_cache(root: Path) -> Path | None:
    try:
        return settings.effective_cache_root(root)
    except (FtwError, OSError):
        return None


def is_model_cached(root: Path, model_id: str, *, hf_id: str | None = None) -> bool:
    """只读检查 Hub 模型是否已缓存（ModelScope 与 HF）；忽略本地同名目录碰撞。

    读取工作区 settings.json 或缓存目录遇到 (FtwError, OSError) 时兜底返回 False，
    绝不因损坏配置弄崩只读模型目录接口。HF 快照要求存在 config.json。
    """
    if not is_safe_hub_id(model_id):
        return False
    pull_cache = _safe_pull_cache(root)
    ms_slug = model_id.replace("/", "--")
    if any(_has_snapshot(base / ms_slug / "snapshots") for base in _ms_roots(pull_cache)):
        return True
    hf_target = hf_id if hf_id is not None else model_id
    if not is_safe_hub_id(hf_target):
        return False
    hf_slug = hf_target.replace("/", "--")
    return any(
        _has_snapshot(base / f"models--{hf_slug}" / "snapshots")
        for base in _hf_roots(pull_cache)
    )


def _snapshot_stats(snapshot: Path) -> dict[str, Any]:
    """快照里的文件数与总大小：给用户看落了多少东西。"""
    files = [path for path in snapshot.rglob("*") if path.is_file()]
    return {"files": len(files), "bytes": sum(path.stat().st_size for path in files)}


def _build_cache_entry(snapshot: Path, source: str) -> dict[str, Any]:
    stats = _snapshot_stats(snapshot)
    return {
        "cached": True,
        "source": source,
        "path": str(snapshot),
        "revision": snapshot.name,
        "files": stats["files"],
        "bytes": stats["bytes"],
        "has_config": (snapshot / "config.json").is_file(),
    }


def model_cache_info(
    root: Path, model_id: str, *, source: str = "modelscope", hf_id: str | None = None
) -> dict[str, Any]:
    """只读返回模型缓存详情（吞 FtwError/OSError，绝不弄崩目录接口）。"""
    empty: dict[str, Any] = {
        "cached": False,
        "source": source,
        "path": None,
        "revision": None,
        "files": 0,
        "bytes": 0,
        "has_config": False,
    }
    if source not in {"modelscope", "hf"}:
        return empty
    pull_cache = _safe_pull_cache(root)
    try:
        if source == "modelscope" and is_safe_hub_id(model_id):
            found = _find_cached_snapshot(_ms_roots(pull_cache), model_id.replace("/", "--"))
            if found is not None:
                return _build_cache_entry(found, "modelscope")
        hf_target = hf_id if hf_id is not None else (model_id if source == "hf" else None)
        if hf_target is not None and is_safe_hub_id(hf_target):
            dir_name = f"models--{hf_target.replace('/', '--')}"
            found = _find_cached_snapshot(_hf_roots(pull_cache), dir_name)
            if found is not None:
                return _build_cache_entry(found, "hf")
    except (FtwError, OSError):
        return empty
    return empty


def _pull_env_and_secrets(root: Path | None) -> tuple[dict[str, str], tuple[str, ...]]:
    return settings.merged_hub_env(root)


def _pull_via_cli(
    binary: str, model_id: str, cache_root: Path, root: Path | None
) -> dict[str, Any]:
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
        "source": "modelscope",
        "path": str(snapshot),
        "cache_dir": str(cache_root),
        "skipped": existed,
        **stats,
    }


def pull(
    model_id: str,
    source: str,
    cache_root: Path,
    *,
    root: Path | None = None,
    on_progress: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """把模型拉到平台缓存，返回落点与统计。

    给出 root 时合并工作区 hub 凭据与镜像并脱敏错误；modelscope 无回调且本机已装 CLI
    时保留既有子进程通路，其余走零依赖 HTTP 流式原子拉取。
    """
    if source == "local":
        raise FtwError(
            f"暂不支持从 {source} 拉模型",
            code=EXIT_SOURCE,
            hint="模型已经是本机路径，不用 pull",
        )
    if source not in {"modelscope", "hf"}:
        raise FtwError(
            f"暂不支持从 {source} 拉模型",
            code=EXIT_SOURCE,
            hint="把 Spec 的 model.source 改成 modelscope 或 hf，或手动把权重放到本地缓存里",
        )
    if source == "modelscope" and on_progress is None:
        binary = shutil.which("modelscope")
        if binary is not None:
            return _pull_via_cli(binary, model_id, cache_root, root)
    return model_pull.pull_model(
        model_pull.PullRequest(
            model_id=model_id,
            source=source,
            cache_root=cache_root,
            root=root,
            on_progress=on_progress,
        )
    )
