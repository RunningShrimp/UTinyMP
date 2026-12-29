"""评测集与训练集的重叠审计（R2：发布前必跑，重叠即阻断）。

三层：
- prompt 归一化后完全相同或字符 8-gram Jaccard ≥ 0.8（短中文文本退回 2-gram Jaccard ≥ 0.75）；
- assistant 回答归一化后长度 ≥ 24 字符且跨分片完全一致（`kind="answer_exact"`）。
纯文本比对，不加载模型，毫秒级。退出码由调用方决定（重叠 EXIT_LEAK=11）。

审计必须「查不到就说查不到」：分片缺失、为空、解析失败都判为无法核查，
ok=False 并写明原因。没准备好数据时说「没有重叠」等于给发布开了后门。
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftflow.core import paths
from ftflow.core.errors import EXIT_LEAK, EXIT_OK, EXIT_PARSE

SHINGLE = 8
THRESHOLD = 0.8
SHORT_CJK_SHINGLE = 2
SHORT_CJK_THRESHOLD = 0.75
SHORT_CJK_MAX_LEN = 12
FLOAT_EPS = 1e-12
ANSWER_MIN_CHARS = 24
MAX_OVERLAPS = 50
SPLITS = ("train", "valid", "test")
SPLIT_PAIRS = (("train", "test"), ("valid", "test"), ("train", "valid"))
SPLIT_LABELS = {"train": "训练集", "valid": "验证集", "test": "测试集"}
VALIDATED_DIR = "datasets/validated"
WHITESPACE = re.compile(r"\s+")
ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
PROMPT_FIELDS = ("prompt", "question", "问题", "提问", "用户输入")
ANSWER_FIELDS = ("response", "answer", "回答")
SHAREGPT_USER_ROLES = ("human", "user")
SHAREGPT_ASSISTANT_ROLES = ("gpt", "assistant")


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


def answer_of(row: dict[str, Any]) -> str:
    """提取一条样本的 assistant 回答，兼容 messages / ShareGPT / Alpaca / 常见中英文字段。"""
    messages = _messages(row)
    if messages:
        parts = [
            _non_empty_text(message.get("content"))
            for message in messages
            if isinstance(message, dict) and message.get("role") == "assistant"
        ]
        joined = "\n".join(part for part in parts if part)
        if joined:
            return joined

    conversations = row.get("conversations")
    if isinstance(conversations, list):
        parts = [
            _non_empty_text(turn.get("value"))
            for turn in conversations
            if isinstance(turn, dict) and turn.get("from") in SHAREGPT_ASSISTANT_ROLES
        ]
        joined = "\n".join(part for part in parts if part)
        if joined:
            return joined

    output = _non_empty_text(row.get("output"))
    if output:
        return output

    for field in ANSWER_FIELDS:
        text = _non_empty_text(row.get(field))
        if text:
            return text
    return ""


def _normalize(text: str) -> str:
    """NFKC + 零宽字符剥离 + 大小写与空白归一：防全角/零宽字符绕过。"""
    cleaned = ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))
    return WHITESPACE.sub(" ", cleaned).strip().lower()


def normalize_text(text: str) -> str:
    """归一化文本（NFKC + 去零宽 + 空白折叠 + 小写），供跨模块复用。"""
    return _normalize(text)


def shingles(text: str) -> set[str]:
    """字符 8-gram 集合（供审计与蒸馏共用单一事实源）。"""
    return {text[i : i + SHINGLE] for i in range(max(0, len(text) - SHINGLE + 1))}


def _bigrams(text: str) -> frozenset[str]:
    """短中文文本的字符 2-gram 集合（仅限含 CJK 且长度可控的文本）。"""
    if len(text) < SHORT_CJK_SHINGLE or len(text) > SHORT_CJK_MAX_LEN:
        return frozenset()
    if CJK_CHAR.search(text) is None:
        return frozenset()
    return frozenset(
        text[i : i + SHORT_CJK_SHINGLE] for i in range(len(text) - SHORT_CJK_SHINGLE + 1)
    )


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    """两个 shingle 集合的 Jaccard 相似度。"""
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


_shingles = shingles
_jaccard = jaccard


def _length_compatible(left_len: int, right_len: int, threshold: float = THRESHOLD) -> bool:
    """Jaccard >= threshold 的必要条件：min(|A|, |B|) / max(|A|, |B|) >= threshold。"""
    if left_len == 0 or right_len == 0:
        return False
    return min(left_len, right_len) / max(left_len, right_len) >= threshold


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
    bigrams: frozenset[str] = frozenset()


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
    primary = variants[0][0] if variants else ""
    tokens = frozenset(primary.split()) if primary else frozenset()
    return Prompt(
        norm=_normalize(text),
        variants=variants,
        tokens=tokens,
        short=bool(variants) and len(primary) < SHINGLE,
        bigrams=_bigrams(primary) if primary else frozenset(),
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
    matched = best >= THRESHOLD
    if (
        (left.short or right.short)
        and left.bigrams
        and right.bigrams
        and _length_compatible(len(left.bigrams), len(right.bigrams), SHORT_CJK_THRESHOLD)
    ):
        cjk_score = _jaccard(left.bigrams, right.bigrams)
        if cjk_score >= SHORT_CJK_THRESHOLD:
            best = max(best, cjk_score)
            matched = True
    if not matched:
        return None
    return "near", round(best, 3)


_prompt = build_prompt
_compare = compare_prompts


def _prefix_candidates(
    table: dict[str, list[int]],
    keys: set[str] | frozenset[str],
    threshold: float,
) -> set[int]:
    """鸽巢原理精确前缀过滤：保证不漏任何 Jaccard >= threshold 的候选（零假阴性）。"""
    size = len(keys)
    if size == 0:
        return set()
    need = math.ceil(size * threshold - FLOAT_EPS)
    keep = size - need + 1
    if keep <= 0:
        return set()
    # 缺失键以空列表（长度 0）参与排序并计入允许失配预算 keep - 1。
    ranked = sorted((table.get(key) or () for key in keys), key=len)
    out: set[int] = set()
    for hits in ranked[:keep]:
        out.update(hits)
    return out


class _PromptIndex:
    """右侧分片的索引：O(1) 精确匹配 + 精确前缀过滤 shingle 倒排 + 短文本词集/CJK 2-gram 兜底。"""

    def __init__(self, prompts: list[Prompt]) -> None:
        self.prompts = prompts
        self.exact: dict[str, int] = {}
        self.variant_exact: dict[str, int] = {}
        self._exact_all: dict[str, list[int]] = {}
        self._variant_exact_all: dict[str, list[int]] = {}
        self.shingles: dict[str, list[int]] = {}
        self.tokens: dict[str, list[int]] = {}
        self.short_tokens: dict[str, list[int]] = {}
        self.bigrams: dict[str, list[int]] = {}
        self.short_bigrams: dict[str, list[int]] = {}
        for index, prompt in enumerate(prompts):
            if not prompt.norm:
                continue
            self._index_one(index, prompt)

    def _index_one(self, index: int, prompt: Prompt) -> None:
        self.exact.setdefault(prompt.norm, index)
        self._exact_all.setdefault(prompt.norm, []).append(index)
        seen_shingles: set[str] = set()
        for text, item_shingles in prompt.variants:
            self.variant_exact.setdefault(text, index)
            self._variant_exact_all.setdefault(text, []).append(index)
            for shingle in item_shingles:
                if shingle not in seen_shingles:
                    seen_shingles.add(shingle)
                    self.shingles.setdefault(shingle, []).append(index)
        for token in prompt.tokens:
            self.tokens.setdefault(token, []).append(index)
            if prompt.short:
                self.short_tokens.setdefault(token, []).append(index)
        for bigram in prompt.bigrams:
            self.bigrams.setdefault(bigram, []).append(index)
            if prompt.short:
                self.short_bigrams.setdefault(bigram, []).append(index)

    def _candidates(self, left: Prompt) -> set[int]:
        candidates: set[int] = set()
        # 按每种标点归一变体分别做精确前缀过滤，防止某一变体的罕见项掩盖另一变体的命中。
        for _, item_shingles in left.variants:
            if item_shingles:
                candidates.update(_prefix_candidates(self.shingles, item_shingles, THRESHOLD))
        token_table = self.tokens if left.short else self.short_tokens
        if token_table and left.tokens:
            candidates.update(_prefix_candidates(token_table, left.tokens, THRESHOLD))
        bigram_table = self.bigrams if left.short else self.short_bigrams
        if bigram_table and left.bigrams:
            candidates.update(_prefix_candidates(bigram_table, left.bigrams, SHORT_CJK_THRESHOLD))
        return candidates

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
        for index in sorted(self._candidates(left)):
            found = _compare(left, self.prompts[index])
            if found is not None:
                return index, found[0], found[1]
        return None

    def match_all(self, left: Prompt, *, exclude_index: int | None = None) -> list[int]:
        """返回全部精确 + 近重复索引（绝不在 exact 命中时提前短路）。"""
        if not left.norm:
            return []
        candidates: set[int] = set(self._exact_all.get(left.norm) or ())
        for text, _ in left.variants:
            variant_hits = self._variant_exact_all.get(text)
            if variant_hits:
                candidates.update(variant_hits)
        candidates.update(self._candidates(left))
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


def _answer_index(answers: list[str]) -> dict[str, int]:
    """构建长回答（≥24 字符）精确索引。"""
    index: dict[str, int] = {}
    for row_idx, ans in enumerate(answers):
        if len(ans) >= ANSWER_MIN_CHARS:
            index.setdefault(ans, row_idx)
    return index


def _match_pair_row(
    left_prompt: Prompt,
    left_answer: str,
    prompt_index: PromptIndex,
    right_answers: dict[str, int],
) -> tuple[int, str, float] | None:
    found = prompt_index.match(left_prompt)
    if found is not None:
        return found
    if len(left_answer) >= ANSWER_MIN_CHARS:
        other_idx = right_answers.get(left_answer)
        if other_idx is not None:
            return other_idx, "answer_exact", 1.0
    return None


def _collect_overlaps(
    splits: dict[str, list[dict[str, Any]]], *, max_items: int | None
) -> list[dict[str, Any]]:
    """两两分片重叠：(train, test)、(valid, test)、(train, valid)；max_items=None 不截断。"""
    prompts_by_split = {name: [build_prompt(row) for row in splits[name]] for name in SPLITS}
    answers_by_split = {
        name: [_normalize(answer_of(row)) for row in splits[name]] for name in SPLITS
    }
    indices: dict[str, PromptIndex] = {}
    answer_indices: dict[str, dict[str, int]] = {}
    overlaps: list[dict[str, Any]] = []
    for left_name, right_name in SPLIT_PAIRS:
        if max_items is not None and len(overlaps) >= max_items:
            break
        right_prompts = prompts_by_split[right_name]
        if not right_prompts:
            continue
        index = indices.setdefault(right_name, PromptIndex(right_prompts))
        ans_index = answer_indices.setdefault(
            right_name, _answer_index(answers_by_split[right_name])
        )
        left_answers = answers_by_split[left_name]
        for row_index, prompt in enumerate(prompts_by_split[left_name]):
            found = _match_pair_row(prompt, left_answers[row_index], index, ans_index)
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
    """建议退出码：解析失败是 EXIT_PARSE，重叠或无法核查是 EXIT_LEAK，通过是 EXIT_OK。"""
    if parse_errors:
        return EXIT_PARSE
    if overlaps or blocking:
        return EXIT_LEAK
    return EXIT_OK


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
        safe_path = paths.assert_no_symlink_chain(validated / f"{name}.jsonl", project_dir)
        rows, errors = _read(safe_path)
        splits[name] = rows
        if not safe_path.is_file():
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
