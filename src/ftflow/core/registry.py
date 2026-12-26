"""工程登记表：归档与恢复的记录（PRD US-MGR-005）。

登记表在 workspace 的 `registry/projects.yaml`：一个工程一条，记当前状态
（active/archived）、归档 tag、时间与归档时的数据版本指纹。

恢复时按指纹校验数据：缺数据或对不上就给出拉取命令，不猜数据还能不能用。
数据与实验不入库，所以指纹只覆盖 `datasets/validated/train.jsonl`。
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REGISTRY_PATH = "registry/projects.yaml"
STATUS_ACTIVE = "active"
STATUS_ARCHIVED = "archived"
TRAIN_FILE = "datasets/validated/train.jsonl"
CHUNK_BYTES = 65536


def registry_path(root: Path) -> Path:
    return root / REGISTRY_PATH


def read_registry(root: Path) -> dict[str, Any]:
    """读登记表；没有或坏掉都当空表。"""
    path = registry_path(root)
    if not path.is_file():
        return {"version": 1, "projects": []}
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {"version": 1, "projects": []}
    if not isinstance(payload, dict) or not isinstance(payload.get("projects"), list):
        return {"version": 1, "projects": []}
    return payload


def write_registry(root: Path, payload: dict[str, Any]) -> Path:
    """写登记表：只存文本与哈希，不存数据本身。"""
    path = registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        **payload,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    path.write_text(
        yaml.safe_dump(body, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def data_fingerprint(project_dir: Path) -> dict[str, Any]:
    """数据版本指纹：训练集的哈希与行数（单遍二进制分块读）；没有数据就说缺。"""
    train = project_dir / TRAIN_FILE
    if not train.is_file():
        return {"present": False}
    digest = hashlib.sha256()
    rows = 0
    total_bytes = 0
    has_non_ws = False
    with train.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
            total_bytes += len(chunk)
            parts = chunk.split(b"\n")
            if len(parts) == 1:
                if not has_non_ws and parts[0].strip():
                    has_non_ws = True
                continue
            if has_non_ws or parts[0].strip():
                rows += 1
            for middle in parts[1:-1]:
                if middle.strip():
                    rows += 1
            has_non_ws = bool(parts[-1].strip())
    if has_non_ws:
        rows += 1
    return {
        "present": True,
        "sha256": digest.hexdigest(),
        "rows": rows,
        "bytes": total_bytes,
    }


def get_record(root: Path, name: str) -> dict[str, Any] | None:
    """查一个工程在登记表里的记录。"""
    for item in read_registry(root).get("projects", []):
        if isinstance(item, dict) and item.get("name") == name:
            return item
    return None


def update_record(root: Path, name: str, **fields: Any) -> dict[str, Any]:
    """写一个工程的登记记录（同名合并覆盖）。"""
    payload = read_registry(root)
    records = [item for item in payload.get("projects", []) if isinstance(item, dict)]
    existing = next((item for item in records if item.get("name") == name), {})
    record = {**existing, **fields, "name": name}
    kept = [item for item in records if item.get("name") != name]
    kept.append(record)
    payload["projects"] = kept
    write_registry(root, payload)
    return record


def remove_record(root: Path, name: str) -> dict[str, Any] | None:
    """移除指定工程的登记记录并返回原条目；不存在时返回 None 且不写盘。"""
    if not registry_path(root).is_file():
        return None
    payload = read_registry(root)
    records = [item for item in payload.get("projects", []) if isinstance(item, dict)]
    removed = next((item for item in records if item.get("name") == name), None)
    if removed is None:
        return None
    payload["projects"] = [item for item in records if item.get("name") != name]
    write_registry(root, payload)
    return removed


def restore_record(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    """原样恢复一条登记记录（替换同名旧条目）。"""
    name = str(record.get("name") or "")
    payload = read_registry(root)
    records = [item for item in payload.get("projects", []) if isinstance(item, dict)]
    kept = [item for item in records if item.get("name") != name]
    kept.append(dict(record))
    payload["projects"] = kept
    write_registry(root, payload)
    return dict(record)
