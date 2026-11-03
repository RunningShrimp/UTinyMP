"""评测集与训练集的重叠审计（R2：发布前必跑，重叠即阻断）。

两层：prompt 归一化后完全相同；字符 8-gram Jaccard ≥ 0.8 视为近重复。
纯文本比对，不加载模型，毫秒级。退出码由调用方决定（重叠 11）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SHINGLE = 8
THRESHOLD = 0.8
MAX_OVERLAPS = 50
WHITESPACE = re.compile(r"\s+")


def _messages(row: dict) -> list[dict[str, Any]]:
    value = row.get("messages")
    return value if isinstance(value, list) else []


def prompt_of(row: dict) -> str:
    for message in _messages(row):
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def _normalize(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip().lower()


def _shingles(text: str) -> set[str]:
    return {text[i : i + SHINGLE] for i in range(max(0, len(text) - SHINGLE + 1))}


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def audit_overlaps(project_dir: Path) -> dict[str, Any]:
    """返回 {ok, checked, overlaps}；overlaps 里给训练集行号与类型。"""
    validated = project_dir / "datasets" / "validated"
    train = _read(validated / "train.jsonl")
    valid = _read(validated / "valid.jsonl")
    test = _read(validated / "test.jsonl")

    test_prompts = [_normalize(prompt_of(row)) for row in test]
    test_shingles = [_shingles(prompt) for prompt in test_prompts]

    overlaps: list[dict[str, Any]] = []
    for split_name, rows in (("train", train), ("valid", valid)):
        for index, row in enumerate(rows):
            prompt = _normalize(prompt_of(row))
            if not prompt:
                continue
            for test_index, test_prompt in enumerate(test_prompts):
                if not test_prompt:
                    continue
                if prompt == test_prompt:
                    overlaps.append(
                        {
                            "split": split_name,
                            "row": index,
                            "test_row": test_index,
                            "kind": "exact",
                            "score": 1.0,
                            "prompt": prompt[:120],
                        }
                    )
                    break
                left, right = _shingles(prompt), test_shingles[test_index]
                if not left or not right:
                    continue
                score = len(left & right) / len(left | right)
                if score >= THRESHOLD:
                    overlaps.append(
                        {
                            "split": split_name,
                            "row": index,
                            "test_row": test_index,
                            "kind": "near",
                            "score": round(score, 3),
                            "prompt": prompt[:120],
                        }
                    )
                    break
            if len(overlaps) >= MAX_OVERLAPS:
                break

    return {
        "ok": not overlaps,
        "checked": {"train": len(train), "valid": len(valid), "test": len(test)},
        "shingle": SHINGLE,
        "threshold": THRESHOLD,
        "overlaps": overlaps,
    }
