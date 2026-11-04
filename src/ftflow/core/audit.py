"""评测集与训练集的重叠审计（R2：发布前必跑，重叠即阻断）。

两层：prompt 归一化后完全相同；字符 8-gram Jaccard ≥ 0.8 视为近重复。
纯文本比对，不加载模型，毫秒级。退出码由调用方决定（重叠 11）。

审计必须「查不到就说查不到」：分片缺失、为空、解析失败都判为无法核查，
ok=False 并写明原因。没准备好数据时说「没有重叠」等于给发布开了后门。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SHINGLE = 8
THRESHOLD = 0.8
MAX_OVERLAPS = 50
SPLITS = ("train", "valid", "test")
SPLIT_LABELS = {"train": "训练集", "valid": "验证集", "test": "测试集"}
VALIDATED_DIR = "datasets/validated"
WHITESPACE = re.compile(r"\s+")
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def _messages(row: dict) -> list[dict[str, Any]]:
    value = row.get("messages")
    return value if isinstance(value, list) else []


def prompt_of(row: dict) -> str:
    for message in _messages(row):
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def _normalize(text: str) -> str:
    """大小写与空白归一：完全相同的判定用它。"""
    return WHITESPACE.sub(" ", text).strip().lower()


def _shingles(text: str) -> set[str]:
    return {text[i : i + SHINGLE] for i in range(max(0, len(text) - SHINGLE + 1))}


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


@dataclass(frozen=True)
class Prompt:
    """一条 prompt 的归一形态：比较时取最接近的一对。

    variants 里放两种标点归一（删标点、标点换空格），它们互补：
    删标点能认出 "What's" ≡ "whats"，换空格能认出 "hello,world" ≡ "hello world"。
    """

    norm: str
    variants: tuple[tuple[str, frozenset[str]], ...]
    tokens: frozenset[str]
    short: bool


def _variants(text: str) -> tuple[tuple[str, frozenset[str]], ...]:
    """两种标点归一后的 (文本, 8-gram 集合)。"""
    base = _normalize(text)
    forms = (PUNCT.sub("", base), WHITESPACE.sub(" ", PUNCT.sub(" ", base)).strip())
    out: list[tuple[str, frozenset[str]]] = []
    for form in forms:
        if form and form not in [item[0] for item in out]:
            out.append((form, frozenset(_shingles(form))))
    return tuple(out)


def _prompt(row: dict) -> Prompt:
    text = prompt_of(row)
    variants = _variants(text)
    tokens = frozenset(variants[0][0].split()) if variants else frozenset()
    return Prompt(
        norm=_normalize(text),
        variants=variants,
        tokens=tokens,
        short=bool(variants) and len(variants[0][0]) < SHINGLE,
    )


def _compare(left: Prompt, right: Prompt) -> tuple[str, float] | None:
    """两条 prompt 是否重复：返回 (kind, score)，不重复返回 None。"""
    if left.norm and left.norm == right.norm:
        return "exact", 1.0
    best = 0.0
    for text_left, shingles_left in left.variants:
        for text_right, shingles_right in right.variants:
            if text_left == text_right:
                return "near", 1.0
            best = max(best, _jaccard(shingles_left, shingles_right))
    if left.short or right.short:
        # 短于一个 shingle 时字符集是空的，退回词集合比较，别把整段跳过
        best = max(best, _jaccard(left.tokens, right.tokens))
    if best < THRESHOLD:
        return None
    return "near", round(best, 3)


def _read(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """读一个分片：返回 (行, 解析错误)。坏行不抛异常，记行号。"""
    if not path.is_file():
        return [], []
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append({"line": number, "message": f"JSON 解析失败：{exc.msg}"})
            continue
        if not isinstance(row, dict):
            errors.append({"line": number, "message": "每行必须是 JSON 对象"})
            continue
        rows.append(row)
    return rows, errors


def _split_reasons(
    missing: list[str], empty: list[str], parse_errors: list[dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """返回 (缺分片的理由, 解析失败的理由)。"""
    gaps: list[str] = []
    for name in missing:
        gaps.append(f"缺少{SPLIT_LABELS[name]}：{VALIDATED_DIR}/{name}.jsonl")
    for name in empty:
        gaps.append(f"{SPLIT_LABELS[name]}为空：{VALIDATED_DIR}/{name}.jsonl")
    broken: list[str] = []
    for error in parse_errors:
        broken.append(
            f"{error['split']}.jsonl 第 {error['line']} 行无法解析：{error['message']}"
        )
    return gaps, broken


def _find_overlaps(splits: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """train/valid 与 test 的重叠：先精确，再近重复。"""
    test_prompts = [_prompt(row) for row in splits["test"]]
    overlaps: list[dict[str, Any]] = []
    for split_name in ("train", "valid"):
        for index, row in enumerate(splits[split_name]):
            prompt = _prompt(row)
            if not prompt.norm:
                continue
            for test_index, test_prompt in enumerate(test_prompts):
                if not test_prompt.norm:
                    continue
                found = _compare(prompt, test_prompt)
                if found is None:
                    continue
                kind, score = found
                overlaps.append(
                    {
                        "split": split_name,
                        "row": index,
                        "test_row": test_index,
                        "kind": kind,
                        "score": score,
                        "prompt": prompt.norm[:120],
                    }
                )
                break
            if len(overlaps) >= MAX_OVERLAPS:
                break
    return overlaps


def _exit_code(
    overlaps: list[dict[str, Any]], blocking: list[str], parse_errors: list[dict[str, Any]]
) -> int:
    """建议退出码：解析失败是 3，重叠或无法核查是 11，通过是 0。"""
    if parse_errors:
        return 3
    if overlaps or blocking:
        return 11
    return 0


def _message(
    overlaps: list[dict[str, Any]],
    gaps: list[str],
    broken: list[str],
    blocking: list[str],
) -> str:
    if broken:
        return "数据解析失败：分片里有坏行，没法核查重叠"
    if overlaps:
        return f"发现 {len(overlaps)} 处重叠"
    if blocking:
        return "无法核查重叠：" + "；".join(blocking)
    if gaps:
        return "已核查现有分片：没有重叠（未核查：" + "；".join(gaps) + "）"
    return "已核查：训练/验证/测试集之间没有重叠"


def audit_overlaps(project_dir: Path, *, require_splits: bool = True) -> dict[str, Any]:
    """返回 {ok, checked, missing_splits, overlaps, reasons, exit_code}。

    ok=True 只在「三个分片都在、都非空、都能解析、且没有重叠」时成立。
    require_splits=False 时缺分片只记原因不阻断（给「数据还没建好」的调用方用）。
    """
    validated = project_dir / VALIDATED_DIR
    splits: dict[str, list[dict[str, Any]]] = {}
    missing: list[str] = []
    empty: list[str] = []
    parse_errors: list[dict[str, Any]] = []
    for name in SPLITS:
        path = validated / f"{name}.jsonl"
        rows, errors = _read(path)
        splits[name] = rows
        if not path.is_file():
            missing.append(name)
        elif not rows:
            empty.append(name)
        for error in errors:
            parse_errors.append({"split": name, **error})

    overlaps = _find_overlaps(splits)
    gaps, broken = _split_reasons(missing, empty, parse_errors)
    blocking = broken + (gaps if require_splits else [])
    ok = not overlaps and not blocking
    return {
        "ok": ok,
        "checked": {name: len(splits[name]) for name in SPLITS},
        "missing_splits": missing,
        "empty_splits": empty,
        "parse_errors": parse_errors,
        "reasons": gaps + broken,
        "overlaps": overlaps,
        "shingle": SHINGLE,
        "threshold": THRESHOLD,
        "exit_code": _exit_code(overlaps, blocking, parse_errors),
        "message": _message(overlaps, gaps, broken, blocking),
    }
