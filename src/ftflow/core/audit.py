"""评测集与训练集的重叠审计（R2：发布前必跑，重叠即阻断）。

两层：prompt 归一化后完全相同；字符 8-gram Jaccard ≥ 0.8 视为近重复。
纯文本比对，不加载模型，毫秒级。退出码由调用方决定（重叠 11）。

审计必须「查不到就说查不到」：分片缺失、为空、解析失败都判为无法核查，
ok=False 并写明原因。没准备好数据时说「没有重叠」等于给发布开了后门。
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SHINGLE = 8
THRESHOLD = 0.8
MAX_OVERLAPS = 50
SPLITS = ("train", "valid", "test")
SPLIT_PAIRS = (("train", "test"), ("valid", "test"), ("train", "valid"))
SPLIT_LABELS = {"train": "训练集", "valid": "验证集", "test": "测试集"}
VALIDATED_DIR = "datasets/validated"
WHITESPACE = re.compile(r"\s+")
ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
PROMPT_FIELDS = ("prompt", "question", "问题", "提问", "用户输入")
SHAREGPT_USER_ROLES = ("human", "user")


def _messages(row: dict[str, Any]) -> list[dict[str, Any]]:
    value = row.get("messages")
    return value if isinstance(value, list) else []


def _non_empty_text(value: Any) -> str:
    if value is None or isinstance(value, (dict, list, bool)):
        return ""
    return str(value).strip()


def prompt_of(row: dict[str, Any]) -> str:
    """提取一条样本的用户侧 prompt，兼容 messages / ShareGPT / Alpaca / 常见中英文字段。"""
    messages = _messages(row)
    if messages:
        parts = [
            _non_empty_text(message.get("content"))
            for message in messages
            if isinstance(message, dict) and message.get("role") == "user"
        ]
        joined = "\n".join(part for part in parts if part)
        if joined:
            return joined

    conversations = row.get("conversations")
    if isinstance(conversations, list):
        parts = [
            _non_empty_text(turn.get("value"))
            for turn in conversations
            if isinstance(turn, dict) and turn.get("from") in SHAREGPT_USER_ROLES
        ]
        joined = "\n".join(part for part in parts if part)
        if joined:
            return joined

    instruction = _non_empty_text(row.get("instruction"))
    if instruction:
        extra = _non_empty_text(row.get("input"))
        return f"{instruction}\n{extra}" if extra else instruction

    for field in PROMPT_FIELDS:
        text = _non_empty_text(row.get(field))
        if text:
            return text
    return ""


def _normalize(text: str) -> str:
    """NFKC + 零宽字符剥离 + 大小写与空白归一：防全角/零宽字符绕过。"""
    cleaned = ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))
    return WHITESPACE.sub(" ", cleaned).strip().lower()


def shingles(text: str) -> set[str]:
    """字符 8-gram 集合（供审计与蒸馏共用单一事实源）。"""
    return {text[i : i + SHINGLE] for i in range(max(0, len(text) - SHINGLE + 1))}


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    """两个 shingle 集合的 Jaccard 相似度。"""
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


_shingles = shingles
_jaccard = jaccard


def _length_compatible(left_len: int, right_len: int) -> bool:
    """Jaccard >= THRESHOLD 的必要条件：min(|A|, |B|) / max(|A|, |B|) >= THRESHOLD。"""
    if left_len == 0 or right_len == 0:
        return False
    return min(left_len, right_len) / max(left_len, right_len) >= THRESHOLD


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


def build_prompt(row: dict[str, Any]) -> Prompt:
    """将单条样本提取并归一为 Prompt 结构（供审计与数据工作台复用）。"""
    text = prompt_of(row)
    variants = _variants(text)
    tokens = frozenset(variants[0][0].split()) if variants else frozenset()
    return Prompt(
        norm=_normalize(text),
        variants=variants,
        tokens=tokens,
        short=bool(variants) and len(variants[0][0]) < SHINGLE,
    )


def compare_prompts(left: Prompt, right: Prompt) -> tuple[str, float] | None:
    """两条 prompt 是否重复：返回 (kind, score)，不重复返回 None。"""
    if left.norm and left.norm == right.norm:
        return "exact", 1.0
    best = 0.0
    for text_left, shingles_left in left.variants:
        for text_right, shingles_right in right.variants:
            if text_left == text_right:
                return "near", 1.0
            if _length_compatible(len(shingles_left), len(shingles_right)):
                best = max(best, _jaccard(shingles_left, shingles_right))
    if (left.short or right.short) and _length_compatible(len(left.tokens), len(right.tokens)):
        # 短于一个 shingle 时字符集是空的，退回词集合比较，别把整段跳过
        best = max(best, _jaccard(left.tokens, right.tokens))
    if best < THRESHOLD:
        return None
    return "near", round(best, 3)


_prompt = build_prompt
_compare = compare_prompts


class _PromptIndex:
    """右侧分片的索引：O(1) 精确匹配 + shingle 倒排 + 短文本词集兜底。"""

    def __init__(self, prompts: list[Prompt]) -> None:
        self.prompts = prompts
        self.exact: dict[str, int] = {}
        self.variant_exact: dict[str, int] = {}
        self._exact_all: dict[str, list[int]] = {}
        self._variant_exact_all: dict[str, list[int]] = {}
        self.shingles: dict[str, list[int]] = {}
        self.tokens: dict[str, list[int]] = {}
        self.short_tokens: dict[str, list[int]] = {}
        for index, prompt in enumerate(prompts):
            if not prompt.norm:
                continue
            self.exact.setdefault(prompt.norm, index)
            self._exact_all.setdefault(prompt.norm, []).append(index)
            seen_shingles: set[str] = set()
            for text, shingles in prompt.variants:
                self.variant_exact.setdefault(text, index)
                self._variant_exact_all.setdefault(text, []).append(index)
                for shingle in shingles:
                    if shingle not in seen_shingles:
                        seen_shingles.add(shingle)
                        self.shingles.setdefault(shingle, []).append(index)
            for token in prompt.tokens:
                self.tokens.setdefault(token, []).append(index)
                if prompt.short:
                    self.short_tokens.setdefault(token, []).append(index)

    def match(self, left: Prompt) -> tuple[int, str, float] | None:
        if not left.norm:
            return None
        exact_index = self.exact.get(left.norm)
        if exact_index is not None:
            return exact_index, "exact", 1.0
        for text, _ in left.variants:
            variant_index = self.variant_exact.get(text)
            if variant_index is not None:
                return variant_index, "near", 1.0
        candidates: set[int] = set()
        for _, shingles in left.variants:
            for shingle in shingles:
                hits = self.shingles.get(shingle)
                if hits:
                    candidates.update(hits)
        token_table = self.tokens if left.short else self.short_tokens
        if token_table:
            for token in left.tokens:
                hits = token_table.get(token)
                if hits:
                    candidates.update(hits)
        for index in sorted(candidates):
            found = _compare(left, self.prompts[index])
            if found is not None:
                return index, found[0], found[1]
        return None

    def match_all(self, left: Prompt, *, exclude_index: int | None = None) -> list[int]:
        """返回全部精确 + 近重复索引（绝不在 exact 命中时提前短路）。"""
        if not left.norm:
            return []
        candidates: set[int] = set(self._exact_all.get(left.norm) or ())
        for text, shingles in left.variants:
            variant_hits = self._variant_exact_all.get(text)
            if variant_hits:
                candidates.update(variant_hits)
            for shingle in shingles:
                shingle_hits = self.shingles.get(shingle)
                if shingle_hits:
                    candidates.update(shingle_hits)
        token_table = self.tokens if left.short else self.short_tokens
        if token_table:
            for token in left.tokens:
                token_hits = token_table.get(token)
                if token_hits:
                    candidates.update(token_hits)
        if exclude_index is not None:
            candidates.discard(exclude_index)
        return [
            index
            for index in sorted(candidates)
            if compare_prompts(left, self.prompts[index]) is not None
        ]


PromptIndex = _PromptIndex


def _read(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """读一个分片：返回 (行, 解析错误)。坏行不抛异常，记行号。"""
    if not path.is_file():
        return [], []
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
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


def _unextractable_reasons(splits: dict[str, list[dict[str, Any]]]) -> list[str]:
    """非空分片中无法提取非空 prompt 的行必须 fail-closed 阻断（R2 / SEC-06）。"""
    reasons: list[str] = []
    for name in SPLITS:
        count = sum(1 for row in splits[name] if not _normalize(prompt_of(row)))
        if count:
            reasons.append(
                f"{SPLIT_LABELS[name]}有 {count} 行无法提取非空 prompt"
                f"（{VALIDATED_DIR}/{name}.jsonl）"
            )
    return reasons


def _collect_overlaps(
    splits: dict[str, list[dict[str, Any]]], *, max_items: int | None
) -> list[dict[str, Any]]:
    """两两分片重叠：(train, test)、(valid, test)、(train, valid)；max_items=None 不截断。"""
    prompts_by_split = {name: [build_prompt(row) for row in splits[name]] for name in SPLITS}
    indices: dict[str, PromptIndex] = {}
    overlaps: list[dict[str, Any]] = []
    for left_name, right_name in SPLIT_PAIRS:
        if max_items is not None and len(overlaps) >= max_items:
            break
        right_prompts = prompts_by_split[right_name]
        if not right_prompts:
            continue
        index = indices.get(right_name)
        if index is None:
            index = PromptIndex(right_prompts)
            indices[right_name] = index
        for row_index, prompt in enumerate(prompts_by_split[left_name]):
            found = index.match(prompt)
            if found is None:
                continue
            other_index, kind, score = found
            overlaps.append(
                {
                    "split": left_name,
                    "other_split": right_name,
                    "row": row_index,
                    "test_row": other_index,
                    "kind": kind,
                    "score": score,
                    "prompt": prompt.norm[:120],
                }
            )
            if max_items is not None and len(overlaps) >= max_items:
                break
    return overlaps


def _find_overlaps(splits: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return _collect_overlaps(splits, max_items=MAX_OVERLAPS)


def find_all_overlaps(splits: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """返回全量分片重叠结果（无 MAX_OVERLAPS=50 截断，供数据工作台展示）。"""
    return _collect_overlaps(splits, max_items=None)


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
    unextractable = _unextractable_reasons(splits)
    blocking = broken + unextractable + (gaps if require_splits else [])
    ok = not overlaps and not blocking
    return {
        "ok": ok,
        "checked": {name: len(splits[name]) for name in SPLITS},
        "missing_splits": missing,
        "empty_splits": empty,
        "parse_errors": parse_errors,
        "reasons": gaps + broken + unextractable,
        "overlaps": overlaps,
        "shingle": SHINGLE,
        "threshold": THRESHOLD,
        "exit_code": _exit_code(overlaps, blocking, parse_errors),
        "message": _message(overlaps, gaps, broken, blocking),
    }
