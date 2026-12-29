"""数据画像：流式计算字段、长度与 token 分布、质量事实与前 50 行预览。

画像有两个用途：
- 给人看：`ftflow new --data` 之后先看 `reports/generation.md` 与 `reports/profile.json`
  （PRD §5 入口 A 的第 3 步）。
- 给 Agent 看：Agent 的提案只以画像为输入，所以每条结论都要能指回源文件的行号
  （AGENTS §3.5 #5：没有证据不下结论）。

token 数只做确定性估算（CJK 按 1.5 字符/token，其余按 4.0 字符/token）：不装 tokenizer
（NFR-03 离线可用），也不把估算说成真计数——估算方法写在 `token_method` 字段里。

本模块以 O(1) 内存流式读取源数据，只读不写 `datasets/`（AGENTS §3.5）。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import struct
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO

from ftflow.core import paths
from ftflow.core.errors import EXIT_CONFIG, EXIT_PARSE, EXIT_SOURCE, FtwError
from ftflow.core.fs import atomic_write_json, atomic_write_text
from ftflow.core.spec import Project, load_project

PROFILE_PATH = "reports/profile.json"
GENERATION_PATH = "reports/generation.md"
DEFAULT_SOURCE = "datasets/source/raw.jsonl"
API_VERSION = "ftflow.dev/v1"
TOKEN_METHOD = "cjk-aware (estimate)"
CJK_CHARS_PER_TOKEN = 1.5
ASCII_CHARS_PER_TOKEN = 4.0
DEFAULT_MAX_CHARS_FLOOR = 8192
MAX_CHARS_P99_FACTOR = 1.5
PREVIEW_ROWS = 50
SAMPLE_COUNT = 3
SAMPLE_MAX_CHARS = 120
# 嵌套深度上限：再深就当整体 JSON 文本统计，避免画像自己失控。
MAX_DEPTH = 3
# 有界流式统计上限：小数据集精确，超大数据集恒定内存（O(1) RAM）。
RESERVOIR_SIZE = 4096
MAX_DISTINCT_HASHES = 4096
MAX_DEDUP_HASHES = 100_000
MAX_FIELDS = 512
MAX_LINE_BYTES = 64 * 1024 * 1024
# 近重复有界采样与倒排索引上限（毫秒级、O(1) RAM）。
SHINGLE_K = 5
NEAR_DUP_SAMPLE_SIZE = 512
NEAR_DUP_THRESHOLD = 0.85
MAX_SHINGLE_TEXT_CHARS = 16_384
MAX_PREFIX_SHINGLES = 128
MAX_POSTING_LIST = 256
MAX_NEAR_DUP_CANDIDATES = 128
# 通用指令重放防遗忘告警阈值与提示文案。
REPLAY_WARNING_MIN_ROWS = 200
REPLAY_WARNING_MESSAGE = "建议混入 5%–20% 通用指令重放数据缓解灾难性遗忘"
# VLM 只读图片头探测上限（纯标准库解析，防御解压炸弹与越界路径）。
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_INSPECTIONS = 2048
MAX_JPEG_MARKERS = 4096
MAX_JPEG_SCAN_BYTES = 2 * 1024 * 1024
VLM_MIN_RECOMMENDED_PIXELS = 256 * 28 * 28
VLM_MAX_RECOMMENDED_PIXELS = 1280 * 28 * 28
_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)
_JPEG_STANDALONE_MARKERS = frozenset({0x00, 0x01, 0xD8, *range(0xD0, 0xD8)})
_WHITESPACE_RE = re.compile(r"\s+")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_PATH_SEP_RE = re.compile(r"[\\/]+")
# 过短阈值与 build_data.py 的 quality_filter 默认值一致；
# 过长阈值按数据长度分布 p99 动态推导，不写死固定上限。
MIN_CHARS = 4
# 这些字段名通常是「一段话」，值得问一句单轮还是多轮。
TEXT_FIELDS = frozenset(
    {"content", "text", "instruction", "question", "prompt", "answer", "response", "output"}
)


def _now() -> str:
    """ISO8601 本地时间：带时区偏移，评审时能对上时间线。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _percentile(ordered: list[int], quantile: float) -> int:
    """最近秩分位数：确定性、可复现（不做插值，避免浮点抖动）。"""
    if not ordered:
        return 0
    index = min(len(ordered) - 1, max(0, int(round(quantile * (len(ordered) - 1)))))
    return ordered[index]


def _text(value: Any) -> str:
    """把字段值转成可量长度的文本：字符串原样，其它用 JSON 或字面量表示。"""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (bool, int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "null"


def _is_cjk(ch: str) -> bool:
    """判定字符是否落在 CJK 表意文字、标点或全角/半角码段。"""
    return (
        "\u3400" <= ch <= "\u4dbf"
        or "\u4e00" <= ch <= "\u9fff"
        or "\uf900" <= ch <= "\ufaff"
        or "\u3000" <= ch <= "\u303f"
        or "\uff00" <= ch <= "\uffef"
    )


def _token_estimate(text: str) -> int:
    """token 估算：CJK 字符 ÷ 1.5 + 其余字符 ÷ 4.0 后向上取整。不是真 tokenizer 结果。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if _is_cjk(ch))
    other = len(text) - cjk
    return math.ceil(cjk / CJK_CHARS_PER_TOKEN + other / ASCII_CHARS_PER_TOKEN)


@dataclass
class _IntStats:
    """有界整数分布统计：精确维护 count/total/min/max，分位数用确定性蓄水池抽样。"""

    count: int = 0
    total: int = 0
    min_val: int = 0
    max_val: int = 0
    samples: list[int] = field(default_factory=list)
    _rng: random.Random = field(default_factory=lambda: random.Random(0))

    def add(self, value: int) -> None:
        self.count += 1
        self.total += value
        if self.count == 1:
            self.min_val = value
            self.max_val = value
        else:
            if value < self.min_val:
                self.min_val = value
            if value > self.max_val:
                self.max_val = value
        if len(self.samples) < RESERVOIR_SIZE:
            self.samples.append(value)
        else:
            slot = self._rng.randint(0, self.count - 1)
            if slot < RESERVOIR_SIZE:
                self.samples[slot] = value

    def percentile(self, quantile: float) -> int:
        return _percentile(sorted(self.samples), quantile)

    def summary(self) -> dict[str, Any]:
        if not self.count:
            return {"min": 0, "max": 0, "avg": 0.0, "p50": 0, "p95": 0}
        ordered = sorted(self.samples)
        return {
            "min": self.min_val,
            "max": self.max_val,
            "avg": round(self.total / self.count, 1),
            "p50": _percentile(ordered, 0.5),
            "p95": _percentile(ordered, 0.95),
        }


def _questions(field_entry: dict[str, Any]) -> list[str]:
    """待确认点：只问画像能证伪的问题，不编造。"""
    questions: list[str] = []
    missing = int(field_entry.get("missing", 0))
    if missing > 0:
        questions.append(f"缺失 {missing} 行：这些行要丢弃还是补齐？")
    if field_entry.get("type") == "mixed":
        questions.append("取值类型不统一：是不是混进了另一种格式的数据？")
    if int(field_entry.get("distinct", 0)) <= 1 and int(field_entry.get("present", 0)) > 1:
        questions.append("全表只有 1 个取值：是占位常量吗？")
    leaf = str(field_entry.get("name", "")).split(".")[-1].replace("[]", "")
    if leaf in TEXT_FIELDS:
        questions.append("这一段是单轮对话还是多轮？")
    if leaf == "role":
        questions.append("角色是否覆盖 user 与 assistant 全集？")
    return questions[:3]


@dataclass
class _FieldAccumulator:
    """单字段流式统计器：不保留原始值列表。"""

    name: str
    first_line: int
    present: int = 0
    last_line: int = 0
    types: set[str] = field(default_factory=set)
    seen_hashes: set[bytes] = field(default_factory=set)
    samples: list[str] = field(default_factory=list)
    lengths: _IntStats = field(default_factory=_IntStats)
    tokens: _IntStats = field(default_factory=_IntStats)

    def add(self, value: Any, line: int) -> None:
        if line != self.last_line:
            self.present += 1
            self.last_line = line
        if value is not None:
            self.types.add(_type_name(value))
        text = _text(value)
        self.lengths.add(len(text))
        self.tokens.add(_token_estimate(text))
        if len(self.seen_hashes) < MAX_DISTINCT_HASHES:
            self.seen_hashes.add(hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest())
        if len(self.samples) < SAMPLE_COUNT:
            clipped = text if len(text) <= SAMPLE_MAX_CHARS else text[:SAMPLE_MAX_CHARS] + "…"
            if clipped not in self.samples:
                self.samples.append(clipped)

    def to_dict(self, rows: int) -> dict[str, Any]:
        kind = (
            next(iter(self.types))
            if len(self.types) == 1
            else ("mixed" if self.types else "null")
        )
        entry: dict[str, Any] = {
            "name": self.name,
            "type": kind,
            "present": self.present,
            "missing": max(0, rows - self.present),
            "distinct": len(self.seen_hashes),
            "length": self.lengths.summary(),
            "tokens": self.tokens.summary(),
            "token_method": TOKEN_METHOD,
            "samples": self.samples,
            "open_questions": [],
            # 证据锚点：Agent 的提案要指回源文件的具体行。
            "first_line": self.first_line,
        }
        entry["open_questions"] = _questions(entry)
        return entry


def _collect_field(
    fields: dict[str, _FieldAccumulator],
    path: str,
    value: Any,
    line: int,
    depth: int,
) -> None:
    """按字段路径流式累积：数组展开成 `parent[].key`，嵌套 dict 展开成 `parent.key`。"""
    acc = fields.get(path)
    if acc is None:
        if len(fields) >= MAX_FIELDS:
            return
        acc = _FieldAccumulator(name=path, first_line=line)
        fields[path] = acc
    acc.add(value, line)
    if depth >= MAX_DEPTH:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _collect_field(fields, f"{path}.{key}", item, line, depth + 1)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                for key, sub in item.items():
                    _collect_field(fields, f"{path}[].{key}", sub, line, depth + 1)


def _body_text(row: dict[str, Any]) -> str:
    """正文口径与 build_data.py 的 content_text 对齐：messages 的 content 拼接。"""
    messages = row.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for message in messages:
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    parts.append(content)
        return "\n".join(parts)
    return "\n".join(value for value in row.values() if isinstance(value, str))


@dataclass
class _QualityAccumulator:
    """清洗要用的三个事实：重复行、过短行、过长行（有界内存）。"""

    total: int = 0
    duplicates: int = 0
    short_rows: int = 0
    seen: set[bytes] = field(default_factory=set)
    sizes: _IntStats = field(default_factory=_IntStats)

    def add(self, row: dict[str, Any]) -> None:
        self.total += 1
        blob = json.dumps(row, sort_keys=True, ensure_ascii=False)
        digest = hashlib.blake2b(blob.encode("utf-8"), digest_size=16).digest()
        if digest in self.seen:
            self.duplicates += 1
        elif len(self.seen) < MAX_DEDUP_HASHES:
            self.seen.add(digest)
        size = len(_body_text(row))
        if size < MIN_CHARS:
            self.short_rows += 1
        self.sizes.add(size)

    def finalize(self) -> dict[str, Any]:
        p99 = self.sizes.percentile(0.99)
        max_chars = max(DEFAULT_MAX_CHARS_FLOOR, math.ceil(p99 * MAX_CHARS_P99_FACTOR))
        sample_long = sum(1 for size in self.sizes.samples if size > max_chars)
        if self.sizes.count <= len(self.sizes.samples):
            long_rows = sample_long
        else:
            long_rows = round(sample_long * self.sizes.count / len(self.sizes.samples))
        return {
            "duplicate_rows": self.duplicates,
            "duplicate_rate": round(self.duplicates / self.total, 4) if self.total else 0.0,
            "short_rows": self.short_rows,
            "long_rows": long_rows,
            "min_chars": MIN_CHARS,
            "max_chars": max_chars,
        }


def _quality(rows: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    """兼容既有调用：把行列表喂给流式质量统计器。"""
    acc = _QualityAccumulator()
    for _, row in rows:
        acc.add(row)
    return acc.finalize()


def _is_replay_row(row: dict[str, Any]) -> bool:
    """识别通用指令重放样本标记（与 build_data.py 口径一致）。"""
    if row.get("is_replay") is True or row.get("source") == "replay":
        return True
    meta = row.get("meta")
    return isinstance(meta, dict) and meta.get("replay") is True


def _text_shingles(text: str) -> tuple[frozenset[int], tuple[int, ...]]:
    """计算确定性 5-char shingle 的 64-bit blake2b 哈希集合与升序元组。"""
    clipped = text[:MAX_SHINGLE_TEXT_CHARS]
    normalized = _WHITESPACE_RE.sub(" ", clipped.lower()).strip()
    if not normalized:
        return frozenset(), ()
    if len(normalized) < SHINGLE_K:
        raw_items: tuple[str, ...] = (normalized,)
    else:
        raw_items = tuple(
            normalized[i : i + SHINGLE_K] for i in range(len(normalized) - SHINGLE_K + 1)
        )
    hashed = frozenset(
        int.from_bytes(hashlib.blake2b(item.encode("utf-8"), digest_size=8).digest(), "big")
        for item in raw_items
    )
    return hashed, tuple(sorted(hashed))


def _prefix_len(size: int, threshold: float) -> int:
    """Jaccard 前缀过滤长度（带 1e-12 浮点容差防止误缩前缀）。"""
    if size <= 0:
        return 0
    required = math.ceil(threshold * size - 1e-12)
    return min(MAX_PREFIX_SHINGLES, max(1, size - required + 1))


@dataclass
class _NearDupSampler:
    """有界蓄水池近重复率估算器（最多保留 512 条 shingle 集合，O(1) RAM）。"""

    total: int = 0
    samples: list[tuple[frozenset[int], tuple[int, ...], tuple[str, ...]]] = field(
        default_factory=list
    )
    _rng: random.Random = field(default_factory=lambda: random.Random(0))

    def add(self, row: dict[str, Any]) -> None:
        self.total += 1
        raw_images = row.get("images")
        images_key = (
            tuple(str(item) for item in raw_images)
            if isinstance(raw_images, list)
            else ()
        )
        entry = (*_text_shingles(_body_text(row)), images_key)
        if len(self.samples) < NEAR_DUP_SAMPLE_SIZE:
            self.samples.append(entry)
            return
        slot = self._rng.randint(0, self.total - 1)
        if slot < NEAR_DUP_SAMPLE_SIZE:
            self.samples[slot] = entry

    def _matches_existing(
        self,
        entry: tuple[frozenset[int], tuple[int, ...]],
        docs: list[frozenset[int]],
        postings: dict[tuple[tuple[str, ...], int], list[int]],
        images_key: tuple[str, ...],
    ) -> bool:
        shingles, ordered = entry
        prefix = ordered[: _prefix_len(len(ordered), NEAR_DUP_THRESHOLD)]
        seen: set[int] = set()
        checked = 0
        for shingle in prefix:
            for doc_id in postings.get((images_key, shingle), ()):
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                cand = docs[doc_id]
                hi = max(len(shingles), len(cand))
                if hi and min(len(shingles), len(cand)) / hi < NEAR_DUP_THRESHOLD:
                    continue
                inter = len(shingles & cand)
                union = len(shingles) + len(cand) - inter
                if union and inter / union >= NEAR_DUP_THRESHOLD:
                    return True
                checked += 1
                if checked >= MAX_NEAR_DUP_CANDIDATES:
                    return False
        return False

    def rate(self) -> float:
        """在有界样本上以确定性前缀倒排索引计算 Jaccard >= 0.85 的近重复比例。"""
        if len(self.samples) <= 1:
            return 0.0
        docs: list[frozenset[int]] = []
        postings: dict[tuple[tuple[str, ...], int], list[int]] = {}
        near_dups = 0
        for shingles, ordered, images_key in self.samples:
            if not shingles:
                continue
            if self._matches_existing((shingles, ordered), docs, postings, images_key):
                near_dups += 1
                continue
            new_id = len(docs)
            docs.append(shingles)
            for shingle in ordered[: _prefix_len(len(ordered), NEAR_DUP_THRESHOLD)]:
                bucket = postings.setdefault((images_key, shingle), [])
                if len(bucket) < MAX_POSTING_LIST:
                    bucket.append(new_id)
        return round(near_dups / len(self.samples), 4)


def _jpeg_size(handle: BinaryIO) -> tuple[int, int] | None:
    """扫描 JPEG 段头直到 SOF 标记，解析 (width, height)。"""
    for _ in range(MAX_JPEG_MARKERS):
        if handle.read(1) != b"\xff":
            return None
        marker_byte = handle.read(1)
        while marker_byte == b"\xff" and handle.tell() <= MAX_JPEG_SCAN_BYTES:
            marker_byte = handle.read(1)
        if not marker_byte or marker_byte == b"\xff":
            return None
        marker = marker_byte[0]
        if marker in _JPEG_STANDALONE_MARKERS:
            continue
        if marker in (0xD9, 0xDA):
            return None
        length_bytes = handle.read(2)
        if len(length_bytes) != 2:
            return None
        seg_len = int(struct.unpack(">H", length_bytes)[0])
        if seg_len < 2:
            return None
        if marker in _JPEG_SOF_MARKERS:
            payload = handle.read(5) if seg_len >= 7 else b""
            if len(payload) != 5:
                return None
            _, height, width = struct.unpack(">BHH", payload)
            return int(width), int(height)
        if handle.tell() + (seg_len - 2) > MAX_JPEG_SCAN_BYTES:
            return None
        handle.seek(seg_len - 2, 1)
    return None


def _webp_size(header: bytes) -> tuple[int, int] | None:
    """解析 WEBP 容器头（VP8X / VP8 / VP8L）的画布尺寸。"""
    if len(header) < 20 or header[:4] != b"RIFF" or header[8:12] != b"WEBP":
        return None
    chunk = header[12:16]
    if chunk == b"VP8X" and len(header) >= 30:
        width = int.from_bytes(header[24:27], "little") + 1
        height = int.from_bytes(header[27:30], "little") + 1
        return width, height
    if chunk == b"VP8 " and len(header) >= 30 and header[23:26] == b"\x9d\x01\x2a":
        width = int(struct.unpack("<H", header[26:28])[0]) & 0x3FFF
        height = int(struct.unpack("<H", header[28:30])[0]) & 0x3FFF
        return width, height
    if chunk == b"VP8L" and len(header) >= 25 and header[20] == 0x2F:
        bits = int(struct.unpack("<I", header[21:25])[0])
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


def _bmp_size(header: bytes) -> tuple[int, int] | None:
    """解析 BMP 文件头（OS/2 CORE 与 BITMAPINFOHEADER+）尺寸。"""
    if len(header) < 18 or header[:2] != b"BM":
        return None
    dib_size = int(struct.unpack("<I", header[14:18])[0])
    if dib_size == 12 and len(header) >= 22:
        width, height = struct.unpack("<HH", header[18:22])
        return int(width), int(height)
    if dib_size >= 40 and len(header) >= 26:
        width, raw_height = struct.unpack("<ii", header[18:26])
        return int(width), abs(int(raw_height)) if raw_height != 0 else 0
    return None


def _read_image_size(path: Path) -> tuple[int, int] | None:
    """纯标准库读取 PNG/JPEG/GIF/BMP/WEBP 头尺寸，不解码像素。"""
    try:
        with path.open("rb") as handle:
            header = handle.read(30)
            if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n":
                if header[12:16] == b"IHDR":
                    width, height = struct.unpack(">II", header[16:24])
                    return int(width), int(height)
                return None
            if len(header) >= 10 and header[:6] in (b"GIF87a", b"GIF89a"):
                width, height = struct.unpack("<HH", header[6:10])
                return int(width), int(height)
            if header[:2] == b"BM":
                return _bmp_size(header)
            if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
                return _webp_size(header)
            if header[:2] == b"\xff\xd8":
                handle.seek(2)
                return _jpeg_size(handle)
    except (OSError, struct.error):
        return None
    return None


def _safe_image_candidate(project_dir: Path | None, raw_item: Any) -> Path | None:
    """校验单条 images 路径安全且无软链链；不安全返回 None。"""
    if not isinstance(raw_item, str) or not raw_item.strip():
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_item):
        return None
    if raw_item.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(raw_item):
        return None
    if Path(raw_item).is_absolute():
        return None
    segments = _PATH_SEP_RE.split(raw_item)
    if ".." in segments:
        return None
    parts = [part for part in segments if part and part != "."]
    if not parts:
        return None
    if project_dir is None:
        return Path(*parts)
    candidate = project_dir.joinpath(*parts)
    try:
        paths.assert_no_symlink_chain(candidate, project_dir)
    except (FtwError, OSError):
        return None
    return candidate


@dataclass
class _VlmAccumulator:
    """VLM images 只读安全与分辨率统计器（仅在出现 images 字段时输出）。"""

    project_dir: Path | None = None
    seen_images: bool = False
    image_rows: int = 0
    total_images: int = 0
    unsafe_path_count: int = 0
    oversized_pixel_count: int = 0
    max_width: int = 0
    max_height: int = 0
    _size_cache: dict[str, tuple[int, int] | None] = field(default_factory=dict)

    def _inspect_image(self, candidate: Path) -> None:
        if self.project_dir is None:
            return
        cache_key = candidate.as_posix()
        if cache_key in self._size_cache:
            dims = self._size_cache[cache_key]
        else:
            if not candidate.is_file():
                return
            dims = _read_image_size(candidate)
            if len(self._size_cache) < MAX_IMAGE_INSPECTIONS:
                self._size_cache[cache_key] = dims
        if dims is None:
            return
        width, height = dims
        if width > 0 and height > 0:
            self.max_width = max(self.max_width, width)
            self.max_height = max(self.max_height, height)
        if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
            self.oversized_pixel_count += 1

    def add(self, row: dict[str, Any]) -> None:
        if "images" not in row or row["images"] is None:
            return
        self.seen_images = True
        raw_images = row["images"]
        if not isinstance(raw_images, list):
            self.unsafe_path_count += 1
            return
        if not raw_images:
            return
        self.image_rows += 1
        for item in raw_images:
            self.total_images += 1
            candidate = _safe_image_candidate(self.project_dir, item)
            if candidate is None:
                self.unsafe_path_count += 1
                continue
            self._inspect_image(candidate)

    def to_dict(self) -> dict[str, Any] | None:
        if not self.seen_images:
            return None
        max_pixels = self.max_width * self.max_height
        note = (
            "检测到高分辨率或异常像素图片，建议启用 max_pixels 上限并提前校验尺寸"
            if self.oversized_pixel_count > 0 or max_pixels > VLM_MAX_RECOMMENDED_PIXELS
            else "建议在多模态训练配方中显式设定 min_pixels/max_pixels 以稳定显存占用"
        )
        return {
            "image_rows": self.image_rows,
            "total_images": self.total_images,
            "unsafe_path_count": self.unsafe_path_count,
            "oversized_pixel_count": self.oversized_pixel_count,
            "max_width": self.max_width,
            "max_height": self.max_height,
            "resolution_guidance": {
                "min_pixels": VLM_MIN_RECOMMENDED_PIXELS,
                "max_pixels": VLM_MAX_RECOMMENDED_PIXELS,
                "note": note,
            },
        }


@dataclass
class _ProfileAccumulator:
    """整份 JSONL 的单遍流式画像状态。"""

    project_dir: Path | None = None
    rows: int = 0
    replay_count: int = 0
    file_hash: Any = field(default_factory=hashlib.sha256)
    fields: dict[str, _FieldAccumulator] = field(default_factory=dict)
    quality: _QualityAccumulator = field(default_factory=_QualityAccumulator)
    near_dup: _NearDupSampler = field(default_factory=_NearDupSampler)
    vlm: _VlmAccumulator = field(init=False)
    preview: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.vlm = _VlmAccumulator(project_dir=self.project_dir)

    def add_row(self, line: int, row: dict[str, Any]) -> None:
        self.rows += 1
        if _is_replay_row(row):
            self.replay_count += 1
        for key, value in row.items():
            _collect_field(self.fields, str(key), value, line, 1)
        self.quality.add(row)
        self.near_dup.add(row)
        self.vlm.add(row)
        if len(self.preview) < PREVIEW_ROWS:
            self.preview.append(row)

    def _replay_warning(self) -> dict[str, Any]:
        replay_ratio = round(self.replay_count / self.rows, 4) if self.rows else 0.0
        warning = (
            REPLAY_WARNING_MESSAGE
            if self.rows >= REPLAY_WARNING_MIN_ROWS and replay_ratio == 0.0
            else None
        )
        return {
            "replay_count": self.replay_count,
            "replay_ratio": replay_ratio,
            "warning": warning,
        }

    def to_profile(self, project_dir: Path, source: Path) -> dict[str, Any]:
        return {
            "apiVersion": API_VERSION,
            "kind": "DataProfile",
            "source": source.relative_to(project_dir).as_posix(),
            "rows": self.rows,
            "token_method": TOKEN_METHOD,
            "source_sha256": self.file_hash.hexdigest(),
            "fields": [self.fields[name].to_dict(self.rows) for name in sorted(self.fields)],
            "quality": self.quality.finalize(),
            "near_dup_sample_rate": self.near_dup.rate(),
            "replay_forgetting_warning": self._replay_warning(),
            "vlm_stats": self.vlm.to_dict(),
            "preview": self.preview,
            "generated_at": _now(),
        }


def _source_path(project_dir: Path, project: Project) -> Path:
    """原始数据路径：project.yaml 里 id=raw 的那条；越出工程目录或含软链就拒绝。"""
    relative = DEFAULT_SOURCE
    for source in project.data.sources:
        if source.id == "raw":
            relative = source.path
            break
    path = project_dir / relative
    if not path.resolve().is_relative_to(project_dir.resolve()):
        raise FtwError(f"数据源路径越出工程目录：{relative}", code=EXIT_CONFIG)
    paths.assert_no_symlink_chain(path, project_dir)
    return path


def _stream_profile(project_dir: Path, source: Path) -> dict[str, Any]:
    """逐行二进制流式读 JSONL，增量计算 SHA-256 与全部画像指标（O(1) 内存）。"""
    acc = _ProfileAccumulator(project_dir=project_dir)
    with source.open("rb") as handle:
        number = 0
        while True:
            raw_line = handle.readline(MAX_LINE_BYTES + 1)
            if not raw_line:
                break
            number += 1
            if len(raw_line) > MAX_LINE_BYTES:
                raise FtwError(
                    f"{source.name}:{number} 单行体积超过上限（{MAX_LINE_BYTES} 字节）",
                    code=EXIT_PARSE,
                )
            acc.file_hash.update(raw_line)
            try:
                text = raw_line.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                raise FtwError(
                    f"{source.name}:{number} UTF-8 解码失败：{exc.reason}", code=EXIT_PARSE
                ) from exc
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise FtwError(
                    f"{source.name}:{number} JSON 解析失败：{exc.msg}", code=EXIT_PARSE
                ) from exc
            if not isinstance(row, dict):
                raise FtwError(f"{source.name}:{number} 每行必须是 JSON 对象", code=EXIT_PARSE)
            acc.add_row(number, row)
    if acc.rows == 0:
        raise FtwError("数据源没有数据行", code=EXIT_PARSE, hint="检查源文件内容")
    return acc.to_profile(project_dir, source)


def _render_generation(project: Project, profile: dict[str, Any]) -> str:
    """生成说明：工程、目标、模型、数据、字段判断摘要、管线步骤与下一步。"""
    fields = profile.get("fields") or []
    lines = [
        f"# {project.metadata.name} · 生成说明",
        "",
        f"- 工程名：{project.metadata.name}",
        f"- 目标：{project.metadata.goal or '未填写（改 project.yaml 的 metadata.goal）'}",
        f"- 基座模型：{project.model.id}",
        f"- 数据来源：{profile.get('source', '')}（{profile.get('rows', 0)} 行）",
        f"- 生成时间：{profile.get('generated_at', '')}",
        "",
        "## 字段判断摘要",
        "",
        "| 字段 | 类型 | 覆盖 | 缺失 | 不同取值 | 长度 p50 | token 均值（估算） |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for field_entry in fields:
        lines.append(
            f"| {field_entry['name']} | {field_entry['type']} | {field_entry['present']} | "
            f"{field_entry['missing']} | {field_entry['distinct']} | "
            f"{field_entry['length']['p50']} | {field_entry['tokens']['avg']} |"
        )
    quality = profile.get("quality") or {}
    lines += [
        "",
        f"重复行 {quality.get('duplicate_rows', 0)} 行；"
        f"过短行 {quality.get('short_rows', 0)} 行；过长行 {quality.get('long_rows', 0)} 行。",
        "",
        "## 管线步骤清单",
        "",
    ]
    for step in project.data.pipeline:
        params = step.params or {}
        suffix = f"（{params}）" if params else ""
        lines.append(f"- {step.id}{suffix}")
    lines += [
        "",
        "## 下一步",
        "",
        f"- 看画像：`{PROFILE_PATH}`；本文件：`{GENERATION_PATH}`",
        f"- 生成 schema 提案：`ftflow agent data {project.metadata.name} --dry-run`",
        f"- 生成清洗提案：`ftflow agent data {project.metadata.name} --plan`",
        f"- 构建数据：`ftflow run {project.metadata.name}`",
        "",
    ]
    return "\n".join(lines)


def generate_profile(project_dir: Path) -> dict[str, Any]:
    """生成 `reports/profile.json` 与 `reports/generation.md`；返回画像内容。

    数据后来变了就再跑一次（`ftflow data profile <name>`），画像永远跟着源数据走。
    """
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        raise FtwError(
            f"工程校验失败：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先运行 ftflow validate <name>",
        )
    source = _source_path(project_dir, project)
    if not source.is_file():
        raise FtwError(
            f"缺少数据源：{source.relative_to(project_dir).as_posix()}",
            code=EXIT_SOURCE,
            hint="先运行 ftflow import <name> --source <文件>",
        )
    profile = _stream_profile(project_dir, source)
    atomic_write_json(project_dir / PROFILE_PATH, profile)
    atomic_write_text(project_dir / GENERATION_PATH, _render_generation(project, profile))
    return profile
