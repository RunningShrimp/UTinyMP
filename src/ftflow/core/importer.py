"""导入现有数据为 chat JSONL（US-IMPORT-001）。

支持 JSONL / JSON 数组 / CSV 三路输入，统一落 `datasets/source/raw.jsonl`，
校验失败的行走报告、不静默丢弃；写文件用临时文件 + 原子替换，失败不留半份。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from ftflow.core.errors import FtwError

SOURCE_DIR = "datasets/source"
TARGET = "raw.jsonl"
REPORT = "import.json"
COLUMNS = ("prompt", "response")
ALIASES = {
    "prompt": ("prompt", "instruction", "question", "input"),
    "response": ("response", "output", "answer", "completion"),
}
EXIT_PARSE = 3
EXIT_SOURCE = 4


def _pick(row: dict[str, Any], field: str) -> str | None:
    for key in ALIASES[field]:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def normalize(row: dict[str, Any]) -> dict[str, Any]:
    """统一成 messages；已有 messages 的只校验角色，其余的按 prompt/response 组。"""
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        roles = {message.get("role") for message in messages if isinstance(message, dict)}
        if "user" not in roles or "assistant" not in roles:
            raise ValueError("messages 里必须同时有 user 与 assistant")
        return {"messages": messages}
    prompt, response = _pick(row, "prompt"), _pick(row, "response")
    if not prompt or not response:
        raise ValueError("缺少 prompt/response（或 instruction/output）")
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FtwError(
                f"{path.name}:{number} JSON 解析失败：{exc.msg}", code=EXIT_PARSE
            ) from exc
        if not isinstance(row, dict):
            raise FtwError(f"{path.name}:{number} 每行必须是 JSON 对象", code=EXIT_PARSE)
        rows.append(row)
    return rows


def _read_json(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FtwError(f"{path.name} 不是合法 JSON：{exc.msg}", code=EXIT_PARSE) from exc
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise FtwError(f"{path.name} 顶层必须是对象或对象数组", code=EXIT_PARSE)
    return data


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise FtwError(f"{path.name} 没有表头", code=EXIT_PARSE)
        rows = list(reader)
    return rows


def detect(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix == ".csv":
        return "csv"
    raise FtwError(f"不认识的格式：{suffix or '无后缀'}", hint="用 --format jsonl|json|csv 指定")


def _write_atomic(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text("".join(lines), encoding="utf-8")
    os.replace(temp, path)


def run_import(project_dir: Path, source: Path, fmt: str | None = None) -> dict[str, Any]:
    if not source.is_file():
        raise FtwError(f"数据源不存在：{source}", code=EXIT_SOURCE)
    fmt = fmt or detect(source)
    rows = {"jsonl": _read_jsonl, "json": _read_json, "csv": _read_csv}[fmt](source)

    good: list[str] = []
    rejected: list[dict[str, Any]] = []
    offset = 1 if fmt == "csv" else 0  # CSV 首行是表头
    for number, row in enumerate(rows, 1):
        try:
            normalized = normalize(row)
        except ValueError as exc:
            rejected.append({"line": number + offset, "reason": str(exc)})
            continue
        good.append(json.dumps(normalized, ensure_ascii=False) + "\n")

    if not good:
        raise FtwError(
            f"没有可导入的行：{len(rejected)} 行被拒",
            code=EXIT_PARSE,
            hint="检查 prompt/response 字段或 messages 角色",
        )

    target = project_dir / SOURCE_DIR / TARGET
    _write_atomic(target, good)
    digest = hashlib.sha256("".join(good).encode("utf-8")).hexdigest()
    report = {
        "source": str(source),
        "format": fmt,
        "target": str(target.relative_to(project_dir)),
        "rows": len(good),
        "rejected": len(rejected),
        "rejected_samples": rejected[:20],
        "sha256": digest,
        "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (target.parent / REPORT).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
