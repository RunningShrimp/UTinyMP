"""数据收集下载缓存、文件索引、跨来源重复率与清单/报告/审计写入（从 agent/collect.py 拆出）。

严格禁止反向 import `ftflow.agent.collect`、`search.py` 或 `dataset_hub.py`；
需要受测试 monkeypatch 影响的回调（`sha256_fn`、`iter_local_files`、`remove_target`、`now_fn`）
一律由调用方动态注入。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from ftflow.core import paths
from ftflow.core.errors import EXIT_CONFIG, EXIT_SOURCE, FtwError
from ftflow.core.paths import WORKSPACE_CACHE_DIR
from ftflow.core.workspace import agent_audit_path, workspace_root

logger = logging.getLogger(__name__)

SOURCE_DIR = "datasets/source"
OUTPUT_MANIFEST = "manifest.yaml"
REPORT_PATH = "reports/collect.json"
# 重复率保留 4 位小数：够看趋势，又不假装精确。
RATE_DECIMALS = 4
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
# 下载缓存的落点与清单文件名（cache/ 已在 WORKSPACE_DIRS，ADR-0018）。
CACHE_SUBDIR = f"{WORKSPACE_CACHE_DIR}/datasets"
CACHE_INDEX = "cache.json"
CACHE_KEY_CHARS = 16


@dataclass(frozen=True)
class SourceSpec:
    """清单里的一个来源：字段与清单 YAML 一一对应。"""

    id: str
    type: str
    origin: str
    license: str = "unknown"
    paid: bool = False
    path: str = ""
    url: str = ""
    dataset_id: str = ""
    sha256: str = ""
    # 工程外本地来源必须显式声明：默认 False，未标记的工程外绝对路径照旧拒绝。
    external: bool = False


@dataclass(frozen=True)
class CacheWriteHooks:
    """回填缓存时动态注入的文件遍历、摘要与清理回调（保持 `_write_cache` 参数 <= 5）。"""

    sha256_fn: Callable[[Path], str]
    iter_local_files: Callable[[Path], list[Path]]
    remove_target: Callable[[Path], None]


def _file_entries(
    target: Path,
    project_dir: Path,
    *,
    sha256_fn: Callable[[Path], str],
    iter_local_files: Callable[[Path], list[Path]],
) -> list[dict[str, Any]]:
    """收集到的文件清单：工程内相对路径 + 大小 + sha256（拒绝符号链接）。"""
    if target.is_symlink():
        raise FtwError(
            f"收集目录含符号链接，拒绝读取：{target}",
            code=EXIT_CONFIG,
            hint="请移除目录中的符号链接后重试",
        )
    if not target.exists():
        return []
    files = [target] if target.is_file() else iter_local_files(target)
    return [
        {
            "path": path.relative_to(project_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_fn(path),
        }
        for path in sorted(files)
    ]


def _digest(files: list[dict[str, Any]]) -> str:
    """收集物摘要：文件清单的指纹，用来判断「是不是同一份」。"""
    digest = hashlib.sha256()
    for item in files:
        digest.update(f"{item['path']}:{item['sha256']}\n".encode())
    return digest.hexdigest()


# --- 下载缓存（ADR-0018 附带裁决 #8）：只加速下载，不改变工程自包含 ------------


def _cache_dir(project_dir: Path, spec: SourceSpec) -> Path | None:
    """缓存落点：<workspace>/cache/datasets/<sha256(来源标识)[:16]>/；本地来源不缓存。"""
    if spec.type == "http":
        key = f"http:{spec.url}"
    elif spec.type == "modelscope":
        key = f"modelscope:{spec.dataset_id}"
    elif spec.type == "hf":
        key = f"hf:{spec.dataset_id}"
    else:
        return None
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:CACHE_KEY_CHARS]
    return workspace_root(project_dir) / CACHE_SUBDIR / digest


def _is_safe_cache_rel(relative: Any) -> bool:
    """在拼接 cache_dir / relative 前拒绝空串、绝对路径、盘符、..、反斜杠与 NUL。"""
    if not isinstance(relative, str) or not relative:
        return False
    if "\x00" in relative or "\\" in relative or relative.startswith("/"):
        return False
    if _DRIVE_PREFIX_RE.match(relative):
        return False
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts:
        return False
    return bool(posix.parts) and all(seg not in ("", ".", "..") for seg in relative.split("/"))


def _drop_corrupt_cache(cache_dir: Path) -> None:
    if not cache_dir.is_symlink():
        shutil.rmtree(cache_dir, ignore_errors=True)


def _check_cache_root(cache_dir: Path, boundary: Path | None) -> bool:
    """校验 cache_dir 到 boundary（或父目录）的路径链无符号链接且不越界。"""
    if cache_dir.is_symlink():
        return False
    root = cache_dir.parent if boundary is None else boundary
    if boundary is None and root.is_symlink():
        return False
    try:
        paths.assert_no_symlink_chain(cache_dir, root)
    except FtwError:
        return False
    return True


def _read_cache(
    cache_dir: Path | None,
    *,
    boundary: Path | None = None,
    sha256_fn: Callable[[Path], str],
) -> list[str] | None:
    """读缓存清单：拒符号链接与穿越路径，摘要全过才命中；损坏则清缓存按未命中处理。"""
    if cache_dir is None or not _check_cache_root(cache_dir, boundary):
        return None
    index_path = cache_dir / CACHE_INDEX
    try:
        paths.assert_no_symlink_chain(index_path, cache_dir)
    except FtwError:
        _drop_corrupt_cache(cache_dir)
        return None
    if not index_path.is_file():
        return None
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        _drop_corrupt_cache(cache_dir)
        return None
    files = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(files, dict) or not files:
        _drop_corrupt_cache(cache_dir)
        return None
    for relative, digest in files.items():
        if not _is_safe_cache_rel(relative):
            _drop_corrupt_cache(cache_dir)
            return None
        path = cache_dir / relative
        try:
            paths.assert_no_symlink_chain(path, cache_dir)
        except FtwError:
            _drop_corrupt_cache(cache_dir)
            return None
        if not path.is_file() or sha256_fn(path) != str(digest):
            _drop_corrupt_cache(cache_dir)
            return None
    return [str(name) for name in files]


def _validate_cache_destinations(
    cache_dir: Path,
    target: Path,
    source_files: list[Path],
    *,
    boundary: Path | None = None,
) -> list[tuple[Path, str, Path]] | None:
    """校验 cache_dir、祖先链、index 与每个目标路径均无符号链接；失败则跳过写缓存。"""
    if not _check_cache_root(cache_dir, boundary):
        logger.warning("缓存目录含符号链接或越界，跳过回填：%s", cache_dir)
        return None
    try:
        paths.assert_no_symlink_chain(cache_dir / CACHE_INDEX, cache_dir)
        planned: list[tuple[Path, str, Path]] = []
        for path in sorted(source_files):
            relative = path.relative_to(target).as_posix()
            destination = cache_dir / relative
            paths.assert_no_symlink_chain(destination, cache_dir)
            planned.append((path, relative, destination))
    except FtwError as exc:
        logger.warning("缓存路径含符号链接或越界，跳过回填：%s", exc.message)
        return None
    return planned


def _write_cache(
    cache_dir: Path | None,
    target: Path,
    *,
    hooks: CacheWriteHooks,
    boundary: Path | None = None,
) -> None:
    """回填缓存：target 含软链则清理并抛 EXIT_CONFIG；缓存侧含软链则记告警跳过且不跟随。"""
    if cache_dir is None:
        return
    try:
        source_files = hooks.iter_local_files(target)
    except FtwError:
        hooks.remove_target(target)
        raise
    if not source_files:
        return
    planned = _validate_cache_destinations(cache_dir, target, source_files, boundary=boundary)
    if planned is None:
        return
    files: dict[str, str] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    for path, relative, destination in planned:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        files[relative] = hooks.sha256_fn(path)
    (cache_dir / CACHE_INDEX).write_text(
        json.dumps({"files": files}, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _copy_from_cache(
    cache_dir: Path,
    target: Path,
    cached: list[str],
    spec: SourceSpec,
    *,
    sha256_fn: Callable[[Path], str],
) -> None:
    """命中：整份拷进工程（不引用不软链，G3/G5 不破），按清单核对 sha256。"""
    if target.is_symlink():
        raise FtwError(f"缓存写入目标不能是符号链接：{target}", code=EXIT_CONFIG)
    for relative in cached:
        destination = target / relative
        paths.assert_no_symlink_chain(destination, target)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cache_dir / relative, destination)
    if spec.sha256:
        for relative in cached:
            path = target / relative
            if path.is_file() and sha256_fn(path) != spec.sha256:
                raise FtwError(
                    f"缓存内容与清单里的 sha256 不一致：{spec.origin}",
                    code=EXIT_SOURCE,
                    hint="源站可能换了内容：清掉 workspace 缓存后重试",
                )


def _row_hashes(target: Path) -> list[str]:
    """jsonl 行摘要：跨来源重复率按行算，行内空白先去掉。"""
    hashes: list[str] = []
    for path in sorted(target.rglob("*.jsonl")):
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    hashes.append(hashlib.sha256(text.encode("utf-8")).hexdigest())
    return hashes


def analyze_duplicates(project_dir: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """跨来源重复率：只报不删，删哪部分由人决定（US-AGENT-003）。"""
    owners: dict[str, set[str]] = {}
    per_source: dict[str, list[str]] = {}
    for entry in entries:
        hashes = _row_hashes(project_dir / entry["path"])
        per_source[entry["id"]] = hashes
        for digest in set(hashes):
            owners.setdefault(digest, set()).add(entry["id"])
    rows: list[dict[str, Any]] = []
    total_rows = 0
    total_duplicate = 0
    for entry in entries:
        hashes = per_source[entry["id"]]
        duplicated = sum(1 for digest in hashes if len(owners[digest]) > 1)
        total_rows += len(hashes)
        total_duplicate += duplicated
        rows.append(
            {
                "id": entry["id"],
                "rows": len(hashes),
                "duplicate_rows": duplicated,
                "duplicate_rate": round(duplicated / len(hashes), RATE_DECIMALS) if hashes else 0.0,
            }
        )
    file_owners: dict[str, set[str]] = {}
    for entry in entries:
        for item in entry["files"]:
            file_owners.setdefault(item["sha256"], set()).add(entry["id"])
    overlaps = [
        {"sha256": digest, "sources": sorted(ids)}
        for digest, ids in file_owners.items()
        if len(ids) > 1
    ]
    return {
        "method": "jsonl 行去空白后 sha256；文件级另按 sha256 比对",
        "total_rows": total_rows,
        "duplicate_rows": total_duplicate,
        "duplicate_rate": round(total_duplicate / total_rows, RATE_DECIMALS) if total_rows else 0.0,
        "per_source": rows,
        "file_overlaps": overlaps,
        "deleted": False,
    }


def _write_manifest(
    project_dir: Path,
    entries: list[dict[str, Any]],
    *,
    now_fn: Callable[[], str],
) -> Path:
    """来源清单：带许可证字段，写在 datasets/source/manifest.yaml。"""
    payload = {"version": 1, "updated_at": now_fn(), "sources": entries}
    path = project_dir / SOURCE_DIR / OUTPUT_MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _write_report(project_dir: Path, payload: dict[str, Any]) -> Path:
    """收集报告写 reports/collect.json：JSON 不参与 G3 路径检查。"""
    path = project_dir / REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _append_audit(project_dir: Path, payload: dict[str, Any]) -> None:
    """收集也要留审批痕迹：批没批、拉了什么、产物哈希、缓存命中（AGENTS §2.6 R4）。"""
    record = {
        "ts": payload["collected_at"],
        "action": "collect",
        "actor": "human",
        "approved_at": payload["collected_at"] if payload["approved"] else None,
        "approved": payload["approved"],
        "command": payload["command"],
        "cache_hit": list(payload.get("cache_hits") or []),
        "sources": [
            {
                "id": item["id"],
                "type": item["type"],
                "bytes": item["bytes"],
                "sha256": item["sha256"],
            }
            for item in payload["sources"]
        ],
        "artifacts": payload["artifacts"],
    }
    path = agent_audit_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
