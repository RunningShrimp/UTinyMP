#!/usr/bin/env python3
"""数据管线：inspect → normalize → dedupe → quality_filter → split。

只依赖标准库与 PyYAML；不 import ftflow（生成物契约 G1）。
参数从同目录 project.yaml 读取，改配置后重跑即可。

每次构建产出一个不可变版本 datasets/processed/vNNN/（splits + dataset.yaml），
并同步到 datasets/validated/ 作为训练入口；同一输入与同一参数重跑命中缓存，
产物哈希不变（PRD US-DATA-004/005）。

两类「少掉的行」要分清（PRD §12）：
- 坏行：normalize 转不出来的行（缺字段、角色不全、内容为空），落
  datasets/source/rejects.jsonl，坏行率 > 5% 中止（退出码 5）；
- 去重与过滤删掉的行：正常清洗，不算坏行，也不中止。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import yaml

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "datasets" / "processed"
VALIDATED = ROOT / "datasets" / "validated"
SOURCE = ROOT / "datasets" / "source"
REJECTS = SOURCE / "rejects.jsonl"
REPORTS = ROOT / "reports"
EXIT_CONFIG = 2
EXIT_PARSE = 3
EXIT_SOURCE = 4
EXIT_QUALITY = 5
BAD_ROW_LIMIT = 0.05
REQUIRED_ROLES = ("user", "assistant")
KNOWN_ROLES = ("system", "user", "assistant")
# split 策略（ADR-0018）：random 与旧版逐字节等价；其余三种按 key_field 切。
SPLIT_STRATEGIES = ("random", "stratified", "temporal", "by_source")
# key_field 点号路径深度上限：与平台画像 MAX_DEPTH=3 对齐（ADR-0018 开放问题 #7）。
KEY_FIELD_MAX_DEPTH = 3
# ratios 三段比例的浮点容差：和为 1 才算合法。
RATIO_EPS = 1e-6
# key_field 取不到值的行落的组：不崩不丢行，整组归并参与切分。
MISSING_KEY = ""
# normalize → split 之间侧车保留 key_field 的内部字段名，split 后剥离，不落盘。
SIDECAR_KEY_FIELD = "__ftflow_split_key__"
# normalize → 报告统计之间侧车保留 replay 标记的内部字段名，落盘前剥离。
SIDECAR_REPLAY_FIELD = "__ftflow_is_replay__"
SIDECAR_KEYS = frozenset({SIDECAR_KEY_FIELD, SIDECAR_REPLAY_FIELD})
# 近重复 shingle/Jaccard 有界倒排索引参数（防止 O(N²) 退化）。
SHINGLE_K = 5
MAX_PREFIX_SHINGLES = 128
MAX_POSTING_LIST = 256
MAX_NEAR_DUP_CANDIDATES = 128
# VLM 图片安全守卫阈值（纯标准库字节头校验，防御解压炸弹与越界路径）。
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_JPEG_MARKERS = 4096
MAX_JPEG_SCAN_BYTES = 2 * 1024 * 1024
_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)
_JPEG_STANDALONE_MARKERS = frozenset({0x00, 0x01, 0xD8, *range(0xD0, 0xD8)})
_WHITESPACE_RE = re.compile(r"\s+")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_PATH_SEP_RE = re.compile(r"[\\/]+")
# 源文件哈希的分块大小（1 MiB），避免大文件一次性吃满内存。
HASH_CHUNK_BYTES = 1024 * 1024
SHAREGPT_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}
QUESTION_ALIASES = ("question", "prompt", "问题", "提问", "用户输入")
ANSWER_ALIASES = ("answer", "response", "output", "completion", "答案", "回答", "回复")
# 工具版本进构建键：模板变了就是另一份产物，不能拿旧缓存糊弄。
TOOL_VERSION = "ftflow-build-data {{VERSION}}"
VERSION_PATTERN = re.compile(r"^v(\d{3})$")


def load_spec() -> dict:
    path = ROOT / "project.yaml"
    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        print(f"读取 project.yaml 失败：{exc}", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    if not isinstance(spec, dict):
        print("project.yaml 顶层必须是映射", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    return spec


def read_numbered_jsonl(path: Path) -> list[tuple[int, dict]]:
    """逐行流式读 JSONL 并记住原始行号：坏行要能指回源文件的第几行。"""
    if not path.is_file():
        print(f"缺少数据源：{path}（退出码 {EXIT_SOURCE}）", file=sys.stderr)
        raise SystemExit(EXIT_SOURCE)
    rows: list[tuple[int, dict]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"{path.name}:{number} JSON 解析失败：{exc.msg}", file=sys.stderr)
                raise SystemExit(EXIT_PARSE)
            if not isinstance(row, dict):
                print(f"{path.name}:{number} 每行必须是 JSON 对象", file=sys.stderr)
                raise SystemExit(EXIT_PARSE)
            rows.append((number, row))
    return rows


def content_text(row: dict) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return ""
    parts = []
    for message in messages:
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            parts.append(message["content"])
    return "\n".join(parts)


def checked_messages(messages: list) -> list[dict]:
    """校验 messages：至少一条 user 与一条 assistant，内容是非空字符串。"""
    roles: set[str] = set()
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("messages 里每项必须是对象")
        role = message.get("role")
        content = message.get("content")
        if role not in KNOWN_ROLES:
            raise ValueError(f"messages 里的角色不合法：{role}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"messages 里的 {role} 内容为空或不是字符串")
        roles.add(str(role))
    missing = [role for role in REQUIRED_ROLES if role not in roles]
    if missing:
        raise ValueError(f"messages 缺少角色：{'、'.join(missing)}")
    return [dict(message) for message in messages]


def _sharegpt_to_messages(conversations: list) -> list[dict]:
    """把 ShareGPT conversations（from/value）转成 role/content 并校验。"""
    converted: list[dict] = []
    for turn in conversations:
        if not isinstance(turn, dict):
            raise ValueError("conversations 里每项必须是对象")
        raw_role = turn.get("from", turn.get("role"))
        role = (
            SHAREGPT_ROLE_MAP.get(raw_role.strip().lower())
            if isinstance(raw_role, str)
            else None
        )
        content = turn.get("value", turn.get("content"))
        converted.append({"role": role, "content": content})
    return checked_messages(converted)


def _pair_to_chat(question: object, answer: object, q_label: str, a_label: str) -> dict:
    if not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError(f"缺少 {q_label}/{a_label}，或字段类型不是字符串")
    question, answer = question.strip(), answer.strip()
    if not question or not answer:
        raise ValueError(f"{q_label}/{a_label} 为空")
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def _first_present_key(row: dict, candidates: tuple[str, ...]) -> str | None:
    for key in candidates:
        if key in row:
            return key
    return None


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
        seg_len = struct.unpack(">H", length_bytes)[0]
        if seg_len < 2:
            return None
        if marker in _JPEG_SOF_MARKERS:
            payload = handle.read(5) if seg_len >= 7 else b""
            if len(payload) != 5:
                return None
            _, height, width = struct.unpack(">BHH", payload)
            return width, height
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
        width = struct.unpack("<H", header[26:28])[0] & 0x3FFF
        height = struct.unpack("<H", header[28:30])[0] & 0x3FFF
        return width, height
    if chunk == b"VP8L" and len(header) >= 25 and header[20] == 0x2F:
        bits = struct.unpack("<I", header[21:25])[0]
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


def _bmp_size(header: bytes) -> tuple[int, int] | None:
    """解析 BMP 文件头（OS/2 CORE 与 BITMAPINFOHEADER+）尺寸。"""
    if len(header) < 18 or header[:2] != b"BM":
        return None
    dib_size = struct.unpack("<I", header[14:18])[0]
    if dib_size == 12 and len(header) >= 22:
        return struct.unpack("<HH", header[18:22])
    if dib_size >= 40 and len(header) >= 26:
        width, raw_height = struct.unpack("<ii", header[18:26])
        return width, abs(raw_height) if raw_height != 0 else 0
    return None


def _read_image_size(path: Path) -> tuple[int, int] | None:
    """纯标准库读取 PNG/JPEG/GIF/BMP/WEBP 头尺寸，不解码像素以防解压炸弹。"""
    try:
        with path.open("rb") as handle:
            header = handle.read(30)
            if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n":
                if header[12:16] == b"IHDR":
                    return struct.unpack(">II", header[16:24])
                return None
            if len(header) >= 10 and header[:6] in (b"GIF87a", b"GIF89a"):
                return struct.unpack("<HH", header[6:10])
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


def _safe_relative_image_parts(raw_item: object) -> list[str]:
    """校验单条图片路径为安全的工程内相对路径，返回规范分段列表。"""
    if not isinstance(raw_item, str) or not raw_item.strip():
        raise ValueError("images 条目必须是非空字符串")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_item):
        raise ValueError(f"images 路径含非法控制字符：{raw_item!r}")
    if raw_item.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(raw_item):
        raise ValueError(f"images 路径禁止绝对路径或盘符前缀：{raw_item}")
    if Path(raw_item).is_absolute():
        raise ValueError(f"images 路径禁止绝对路径：{raw_item}")
    segments = _PATH_SEP_RE.split(raw_item)
    if ".." in segments:
        raise ValueError(f"images 路径禁止目录穿越：{raw_item}")
    parts = [part for part in segments if part and part != "."]
    if not parts:
        raise ValueError(f"images 路径为空或无效：{raw_item!r}")
    return parts


def _validate_image_file(candidate: Path, raw_item: str) -> None:
    """对磁盘已存在的图片校验常规文件、体积上限与头像素上限。"""
    if not candidate.exists():
        return
    if not candidate.is_file():
        raise ValueError(f"images 路径不是普通文件：{raw_item}")
    try:
        size_bytes = candidate.stat().st_size
    except OSError as exc:
        raise ValueError(f"读取图片元信息失败：{raw_item}（{exc}）") from exc
    if size_bytes > MAX_IMAGE_BYTES:
        raise ValueError(f"图片体积超限：{raw_item}（{size_bytes} > {MAX_IMAGE_BYTES} 字节）")
    dims = _read_image_size(candidate)
    if dims is None:
        raise ValueError(f"无法解析图片头尺寸（支持 PNG/JPEG/GIF/BMP/WEBP）：{raw_item}")
    width, height = dims
    if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
        raise ValueError(f"图片像素异常或超过解压炸弹上限：{raw_item}（{width}x{height}）")


def _validate_images(raw_images: object) -> list[str]:
    """校验 VLM images 字段：禁绝对路径/穿越/软链链/超体积/解压炸弹。"""
    if not isinstance(raw_images, list):
        raise ValueError("images 字段必须是路径字符串列表")
    root_resolved = ROOT.resolve()
    validated: list[str] = []
    for raw_item in raw_images:
        parts = _safe_relative_image_parts(raw_item)
        current = ROOT
        for part in parts:
            current = current / part
            try:
                if current.is_symlink():
                    raise ValueError(f"images 路径禁止符号链接：{raw_item}")
            except OSError as exc:
                raise ValueError(f"检查图片路径失败：{raw_item}（{exc}）") from exc
        if not current.resolve().is_relative_to(root_resolved):
            raise ValueError(f"images 路径越出工程根目录：{raw_item}")
        _validate_image_file(current, str(raw_item))
        validated.append(str(raw_item))
    return validated


def _is_replay_row(row: dict) -> bool:
    """识别通用指令重放样本标记（缓解微调灾难性遗忘）。"""
    if row.get("is_replay") is True or row.get("source") == "replay":
        return True
    meta = row.get("meta")
    return isinstance(meta, dict) and meta.get("replay") is True


def _row_to_chat(row: dict, question_key: str, answer_key: str) -> dict:
    """一行 → {"messages": [...]}；兼容 messages/ShareGPT/Alpaca/中英文问答别名。"""
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        return {"messages": checked_messages(messages)}

    conversations = row.get("conversations")
    if isinstance(conversations, list) and conversations:
        return {"messages": _sharegpt_to_messages(conversations)}

    if question_key in row and answer_key in row:
        return _pair_to_chat(row[question_key], row[answer_key], question_key, answer_key)

    if "instruction" in row:
        instruction = row.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction 为空或不是字符串")
        extra = row.get("input")
        user_text = (
            f"{instruction.strip()}\n{extra.strip()}"
            if isinstance(extra, str) and extra.strip()
            else instruction.strip()
        )
        ans_key = "output" if "output" in row else _first_present_key(row, ANSWER_ALIASES)
        if ans_key is None:
            raise ValueError("Alpaca 格式缺少 output/answer 字段")
        return _pair_to_chat(user_text, row.get(ans_key), "instruction", ans_key)

    q_key = _first_present_key(row, (question_key, *QUESTION_ALIASES))
    a_key = _first_present_key(row, (answer_key, *ANSWER_ALIASES))
    if q_key is not None and a_key is not None:
        return _pair_to_chat(row.get(q_key), row.get(a_key), q_key, a_key)

    raise ValueError(f"缺少 {question_key}/{answer_key}，或字段类型不是字符串")


def to_chat(row: dict, question_key: str, answer_key: str) -> dict:
    """规范化单行并校验/保留可选 VLM images 相对路径列表。"""
    chat = _row_to_chat(row, question_key, answer_key)
    if "images" in row and row["images"] is not None:
        images = _validate_images(row["images"])
        if images:
            chat["images"] = images
    return chat


def normalize(
    rows: list[dict],
    params: dict,
    line_numbers: list[int] | None = None,
    *,
    preserve_key_field: str = "",
) -> tuple[list[dict], list[dict]]:
    """把原始行转成 chat messages；转不出来的行是坏行，记进 rejects。

    当 split 指定了 key_field 或存在 replay 标记时，通过侧车字段透传直至
    split/统计完成再剥离，避免清洗丢键或污染训练 JSONL schema。
    """
    field_map = params.get("field_map") or {}
    question_key = field_map.get("question", "question")
    answer_key = field_map.get("answer", "answer")
    good: list[dict] = []
    rejects: list[dict] = []
    for index, row in enumerate(rows, 1):
        line = index
        if line_numbers is not None and index <= len(line_numbers):
            line = line_numbers[index - 1]
        try:
            normalized = to_chat(row, question_key, answer_key)
        except ValueError as exc:
            rejects.append({"line": line, "reason": str(exc), "row": row})
            continue
        if preserve_key_field:
            normalized[SIDECAR_KEY_FIELD] = key_value(row, preserve_key_field)
        if _is_replay_row(row):
            normalized[SIDECAR_REPLAY_FIELD] = True
        good.append(normalized)
    return good, rejects


def _near_dup_threshold(params: dict) -> float | None:
    """校验可选 near_dup_threshold：未传返回 None，非法值 fail-closed 退 2。"""
    raw = params.get("near_dup_threshold")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        print(f"near_dup_threshold 非法：{raw!r}（要求 (0, 1] 内的有限数值）", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        print(f"near_dup_threshold 越界：{raw!r}（要求 0 < threshold <= 1）", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    return value


def _text_shingles(text: str) -> tuple[frozenset[int], tuple[int, ...]]:
    """计算确定性 5-char shingle 的 64-bit blake2b 哈希集合与升序元组。"""
    normalized = _WHITESPACE_RE.sub(" ", text.lower()).strip()
    if not normalized:
        return frozenset(), ()
    if len(normalized) < SHINGLE_K:
        raw_items = (normalized,)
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


class _NearDupIndex:
    """有界前缀倒排索引 + 精确 Jaccard 复核（确定性、防 O(N²)）。"""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.docs: list[frozenset[int]] = []
        self.postings: dict[tuple[tuple[str, ...], int], list[int]] = {}

    def _candidates(
        self, prefix: tuple[int, ...], size: int, images_key: tuple[str, ...]
    ) -> list[int]:
        seen: set[int] = set()
        found: list[int] = []
        for shingle in prefix:
            for doc_id in self.postings.get((images_key, shingle), ()):
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                cand_size = len(self.docs[doc_id])
                hi = max(size, cand_size)
                if hi and min(size, cand_size) / hi < self.threshold:
                    continue
                found.append(doc_id)
                if len(found) >= MAX_NEAR_DUP_CANDIDATES:
                    return found
        return found

    def check_and_add(self, text: str, images_key: tuple[str, ...]) -> bool:
        """若与已有样本 Jaccard >= threshold 返回 True（丢弃），否则入索引返回 False。"""
        shingles, ordered = _text_shingles(text)
        if not shingles:
            return False
        prefix = ordered[: _prefix_len(len(ordered), self.threshold)]
        for doc_id in self._candidates(prefix, len(shingles), images_key):
            cand = self.docs[doc_id]
            inter = len(shingles & cand)
            union = len(shingles) + len(cand) - inter
            if union and inter / union >= self.threshold:
                return True
        new_id = len(self.docs)
        self.docs.append(shingles)
        for shingle in prefix:
            bucket = self.postings.setdefault((images_key, shingle), [])
            if len(bucket) < MAX_POSTING_LIST:
                bucket.append(new_id)
        return False


def _strip_row_sidecars(row: dict) -> dict:
    if any(key in row for key in SIDECAR_KEYS):
        return {key: value for key, value in row.items() if key not in SIDECAR_KEYS}
    return row


def _dedupe_with_stats(rows: list[dict], params: dict) -> tuple[list[dict], int]:
    """精确 SHA-256 去重；显式指定 near_dup_threshold 时追加有界近重复去重。"""
    threshold = _near_dup_threshold(params)
    index = _NearDupIndex(threshold) if threshold is not None else None
    seen: set[str] = set()
    out: list[dict] = []
    near_dup_removed = 0
    for row in rows:
        target = _strip_row_sidecars(row)
        blob = json.dumps(target, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        if index is not None:
            raw_images = target.get("images")
            images_key = tuple(raw_images) if isinstance(raw_images, list) else ()
            if index.check_and_add(content_text(target), images_key):
                near_dup_removed += 1
                continue
        out.append(row)
    return out, near_dup_removed


def dedupe(rows: list[dict], params: dict) -> list[dict]:
    """精确去重（兼容既有调用签名），可选启用 near_dup_threshold 近重复去重。"""
    kept, _ = _dedupe_with_stats(rows, params)
    return kept


def quality_filter(rows: list[dict], params: dict) -> list[dict]:
    min_chars = int(params.get("min_chars", 4))
    raw_max = params.get("max_chars")
    max_chars = (
        raw_max
        if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0
        else None
    )
    out = []
    for row in rows:
        size = len(content_text(row))
        if size >= min_chars and (max_chars is None or size <= max_chars):
            out.append(row)
    return out


def _split_random(rows: list[dict], params: dict) -> dict[str, list[dict]]:
    """随机划分（旧路径，逐字节等价）：seed 洗牌后按比例切三段。

    不认 strategy/ratios/key_field 等新参数——旧工程不带这些键，行为一个字节不变
    （ADR-0018）。
    """
    train = float(params.get("train", 0.9))
    valid = float(params.get("valid", 0.05))
    seed = int(params.get("seed", 42))
    if not 0 < train < 1 or not 0 <= valid < 1 or train + valid >= 1:
        print("split 参数非法：要求 0<train<1、0<=valid<1、train+valid<1", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    if total < 3:
        return {"train": shuffled, "valid": [], "test": []}
    # 小样本时每段至少 1 行，否则 valid 空文件会让评测无数据
    n_valid = max(1, int(total * valid))
    n_test = max(1, int(total * (1.0 - train - valid)))
    n_train = total - n_valid - n_test
    if n_train < 1:
        n_train, n_valid, n_test = total - 2, 1, 1
    return {
        "train": shuffled[:n_train],
        "valid": shuffled[n_train : n_train + n_valid],
        "test": shuffled[n_train + n_valid :],
    }


def split_sizes(total: int, train: float, valid: float, test: float) -> tuple[int, int, int]:
    """按比例算三段行数：每段至少 1 行（样本够时），否则 valid/test 空文件让评测无数据。"""
    if total < 3:
        return total, 0, 0
    n_valid = max(1, int(total * valid))
    n_test = max(1, int(total * test))
    n_train = total - n_valid - n_test
    if n_train < 1:
        n_train, n_valid, n_test = total - 2, 1, 1
    return n_train, n_valid, n_test


def key_value(row: dict, key_field: str) -> object:
    """按点号路径取嵌套字段的值（深度上限 3）；优先读 normalize 侧车保留的键。"""
    if SIDECAR_KEY_FIELD in row:
        return row[SIDECAR_KEY_FIELD]
    value: object = row
    for part in key_field.split(".")[:KEY_FIELD_MAX_DEPTH]:
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def group_key(row: dict, key_field: str) -> str:
    """分组键的字符串形态：取不到值的行落 MISSING_KEY 组，整组参与切分。"""
    value = key_value(row, key_field)
    if value is None or isinstance(value, (dict, list)):
        return MISSING_KEY
    return str(value)


def split_params_checked(params: dict) -> tuple[float, float, float, int, str]:
    """校验 split 新参数：返回 (train, valid, test, seed, key_field)，非法退 2。"""
    ratios = params.get("ratios")
    if isinstance(ratios, dict) and ratios:
        train = float(ratios.get("train", 0))
        valid = float(ratios.get("valid", 0))
        test = float(ratios.get("test", 0))
        if min(train, valid, test) < 0 or abs(train + valid + test - 1.0) > RATIO_EPS:
            print(
                "ratios 非法：train/valid/test 都要 >=0 且加起来等于 1",
                file=sys.stderr,
            )
            raise SystemExit(EXIT_CONFIG)
    else:
        train = float(params.get("train", 0.9))
        valid = float(params.get("valid", 0.05))
        if not 0 < train < 1 or not 0 <= valid < 1 or train + valid >= 1:
            print("split 参数非法：要求 0<train<1、0<=valid<1、train+valid<1", file=sys.stderr)
            raise SystemExit(EXIT_CONFIG)
        test = 1.0 - train - valid
    seed = int(params.get("seed", 42))
    key_field = str(params.get("key_field", "") or "")
    return train, valid, test, seed, key_field


def _split_stratified(
    rows: list[dict], key_field: str, train: float, valid: float, test: float, seed: int
) -> dict[str, list[dict]]:
    """分层划分：按 key 分组，组内洗牌按比例切，各段按组合并（分布保持一致）。"""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(group_key(row, key_field), []).append(row)
    out: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    for name in sorted(groups):  # 组序按名字排：同输入同输出，与 dict 插入序无关
        items = list(groups[name])
        random.Random(f"{seed}:{name}").shuffle(items)
        n_train, n_valid, n_test = split_sizes(len(items), train, valid, test)
        out["train"].extend(items[:n_train])
        out["valid"].extend(items[n_train : n_train + n_valid])
        out["test"].extend(items[n_train + n_valid :])
    return out


def _split_temporal(
    rows: list[dict], key_field: str, train: float, valid: float, test: float
) -> dict[str, list[dict]]:
    """按时间划分：key 排序后切头中尾（train 在前、test 在后），不洗牌。

    全列数值按数值序，其余按字符串序（ISO 时间戳字典序即时间序）。
    """
    keyed = [(row, key_value(row, key_field)) for row in rows]
    values = [value for _, value in keyed]
    numeric = bool(values) and all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in values
    )
    if numeric:
        ordered = sorted(keyed, key=lambda pair: float(pair[1]))
    else:
        ordered = sorted(keyed, key=lambda pair: "" if pair[1] is None else str(pair[1]))
    items = [row for row, _ in ordered]
    n_train, n_valid, n_test = split_sizes(len(items), train, valid, test)
    return {
        "train": items[:n_train],
        "valid": items[n_train : n_train + n_valid],
        "test": items[n_train + n_valid :],
    }


def _split_by_source(
    rows: list[dict], key_field: str, train: float, valid: float, test: float, seed: int
) -> dict[str, list[dict]]:
    """按来源划分：整组装段、组不跨段（防来源泄漏）。

    seed 洗组序后，每组装进「目标行数最欠」的段（并列时 train>valid>test）；
    组数少于 3 或组远大于段时比例会粗，空段交给构建后的泄漏审计拦（fail-closed）。
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(group_key(row, key_field), []).append(row)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    n_train, n_valid, n_test = split_sizes(len(rows), train, valid, test)
    targets = {"train": n_train, "valid": n_valid, "test": n_test}
    filled = {"train": 0, "valid": 0, "test": 0}
    out: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    for name in names:
        remaining = {seg: targets[seg] - filled[seg] for seg in ("train", "valid", "test")}
        # max 平列取第一个：固定 train → valid → test 的优先序，结果可复现
        chosen = max(("train", "valid", "test"), key=lambda seg: remaining[seg])
        out[chosen].extend(groups[name])
        filled[chosen] += len(groups[name])
    return out


def split_rows(rows: list[dict], params: dict) -> dict[str, list[dict]]:
    """按 strategy 划分（ADR-0018）：random|stratified|temporal|by_source。

    random 且未给 ratios 时走旧路径（与旧版逐字节等价）；其余策略要求 key_field。
    """
    strategy = str(params.get("strategy", "random"))
    if strategy == "random" and not isinstance(params.get("ratios"), dict):
        return _split_random(rows, params)
    if strategy not in SPLIT_STRATEGIES:
        print(
            f"split strategy 不支持：{strategy}（支持：{'、'.join(SPLIT_STRATEGIES)}）",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_CONFIG)
    train, valid, test, seed, key_field = split_params_checked(params)
    if strategy != "random" and not key_field:
        print(f"strategy={strategy} 需要 key_field（分组/排序/来源键）", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    if len(key_field.split(".")) > KEY_FIELD_MAX_DEPTH:
        print(
            f"key_field 嵌套超深：{key_field}（最多 {KEY_FIELD_MAX_DEPTH} 层，与画像对齐）",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_CONFIG)
    if strategy == "random":
        shuffled = list(rows)
        random.Random(seed).shuffle(shuffled)
        n_train, n_valid, n_test = split_sizes(len(shuffled), train, valid, test)
        return {
            "train": shuffled[:n_train],
            "valid": shuffled[n_train : n_train + n_valid],
            "test": shuffled[n_train + n_valid :],
        }
    if strategy == "stratified":
        return _split_stratified(rows, key_field, train, valid, test, seed)
    if strategy == "temporal":
        return _split_temporal(rows, key_field, train, valid, test)
    return _split_by_source(rows, key_field, train, valid, test, seed)


def write_jsonl(path: Path, rows: list[dict]) -> str:
    """逐行流式写入 JSONL 并同步算 sha256，避免大数据集整份拼进内存。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("wb") as handle:
        for row in rows:
            encoded = (
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            ).encode("utf-8")
            handle.write(encoded)
            digest.update(encoded)
    return digest.hexdigest()[:16]


def write_rejects(rejects: list[dict]) -> str:
    """坏行落盘：每行一个 JSON 对象，带原始行号、原因与原内容。"""
    REJECTS.parent.mkdir(parents=True, exist_ok=True)
    with REJECTS.open("w", encoding="utf-8") as handle:
        for item in rejects:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return str(REJECTS.relative_to(ROOT))


def ratio(part: int, whole: int) -> float:
    return 0.0 if whole <= 0 else part / whole


def write_report(report: dict) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def file_hash(path: Path) -> str:
    """源文件内容哈希：1 MiB 分块读取，避免大文件一次性吃满内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_key(source_hash: str, steps: list) -> str:
    """构建键：输入内容 + 步骤参数 + 工具版本。

    键一样就是同一份产物，重跑直接复用旧版本（PRD US-DATA-004）。
    """
    payload = json.dumps(
        {"source": source_hash, "steps": steps, "tool": TOOL_VERSION},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def version_number(name: str) -> int:
    """版本目录名 vNNN 的序号；不是这个格式就当没有。"""
    match = VERSION_PATTERN.match(name)
    return int(match.group(1)) if match else 0


def existing_versions() -> list[str]:
    """已有的数据版本目录，按序号排。"""
    if not PROCESSED.is_dir():
        return []
    names = [
        path.name
        for path in PROCESSED.iterdir()
        if path.is_dir() and version_number(path.name)
    ]
    return sorted(names, key=version_number)


def read_yaml(path: Path) -> dict:
    """读一个 yaml；读不出来就当没有，不让坏文件卡住构建。"""
    if not path.is_file():
        return {}
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return payload if isinstance(payload, dict) else {}


def read_report() -> dict:
    """读上次的质量报告；读不出来就当没有。"""
    path = REPORTS / "data_quality.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def find_cached(key: str) -> tuple[str, dict] | None:
    """找构建键相同的旧版本：命中就复用，产物哈希不变。"""
    for name in existing_versions():
        meta = read_yaml(PROCESSED / name / "dataset.yaml")
        if meta.get("build_key") == key:
            return name, meta
    return None


def next_version() -> str:
    """下一个版本号：已有目录与上次报告里的都算，别把删掉的号再用一遍。"""
    highest = max((version_number(name) for name in existing_versions()), default=0)
    current = version_number(str(read_report().get("version") or ""))
    return f"v{max(highest, current) + 1:03d}"


@dataclass
class Counts:
    """清洗与重放统计：坏行、去重（含近重复拆解）、过滤、训练集重放行数。"""

    rejects: list[dict]
    deduped: int = 0
    near_dup_removed: int = 0
    filtered: int = 0
    replay_count: int = 0


@dataclass
class Build:
    """一次构建的输入：哪一版、源是什么、跑了哪些步骤、留下多少行。"""

    version: str
    parent: str
    key: str
    source_path: Path
    source_hash: str
    steps: list
    counts: Counts
    stats: dict[str, int]
    input_rows: int
    kept_rows: int


def _strip_sidecar(rows: list[dict]) -> list[dict]:
    """剥离 normalize 侧车键，保证输出 JSONL 纯净。"""
    return [_strip_row_sidecars(row) for row in rows]


def _pipeline_split_key_field(steps: list) -> str:
    for step in steps:
        if isinstance(step, dict) and step.get("id") == "split":
            with_params = step.get("with") or {}
            if isinstance(with_params, dict):
                return str(with_params.get("key_field", "") or "")
    return ""


def _build_step_handlers(
    counts: Counts, line_numbers: list[int], split_key_field: str
) -> dict:
    """构造管线步骤分发器：隔离闭包计数更新。"""

    def normalize_step(items: list[dict], params: dict) -> list[dict]:
        good, bad = normalize(
            items, params, line_numbers, preserve_key_field=split_key_field
        )
        counts.rejects.extend(bad)
        return good

    def dedupe_step(items: list[dict], params: dict) -> list[dict]:
        out, near_removed = _dedupe_with_stats(items, params)
        counts.deduped += len(items) - len(out)
        counts.near_dup_removed += near_removed
        return out

    def filter_step(items: list[dict], params: dict) -> list[dict]:
        out = quality_filter(items, params)
        counts.filtered += len(items) - len(out)
        return out

    return {
        "inspect": lambda items, params: items,
        "normalize": normalize_step,
        "dedupe": dedupe_step,
        "quality_filter": filter_step,
        "split": split_rows,
        "tokenize_preview": lambda items, params: items,
    }


def _finalize_splits(splits: dict[str, list[dict]], counts: Counts) -> dict[str, list[dict]]:
    """基于最终训练集统计重放样本数，并剥离全部内部侧车键。"""
    counts.replay_count = sum(
        1
        for item in splits.get("train", [])
        if item.get(SIDECAR_REPLAY_FIELD) is True or _is_replay_row(item)
    )
    return {name: _strip_sidecar(items) for name, items in splits.items()}


def run_pipeline(
    data: dict, rows: list[dict], line_numbers: list[int]
) -> tuple[dict[str, list[dict]], Counts, dict[str, int]]:
    """按 project.yaml 的步骤跑管线；返回 (划分, 计数, 每步行数)。"""
    counts = Counts(rejects=[])
    steps = data.get("pipeline") or []
    handlers = _build_step_handlers(counts, line_numbers, _pipeline_split_key_field(steps))
    splits: dict[str, list[dict]] | None = None
    stats: dict[str, int] = {"inspect": len(rows)}
    for step in steps:
        if not isinstance(step, dict):
            continue
        step_id = step.get("id")
        handler = handlers.get(step_id)
        if handler is None:
            print(f"未知步骤：{step_id}", file=sys.stderr)
            raise SystemExit(EXIT_CONFIG)
        params = step.get("with") or {}
        if splits is not None:
            splits = {name: handler(items, params) for name, items in splits.items()}
            continue
        result = handler(rows, params)
        if step_id == "split" and isinstance(result, dict):
            splits = result
        else:
            rows = result
            stats[step_id] = len(rows)
    if splits is None:
        print("数据管线缺少 split 步骤", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    return _finalize_splits(splits, counts), counts, stats


def resolve_source(data: dict) -> Path:
    """原始数据路径：project.yaml 里 id=raw 的那条优先，防越出工程根目录（G3）。"""
    raw_path = "datasets/source/raw.jsonl"
    for source in data.get("sources") or []:
        if isinstance(source, dict) and source.get("id") == "raw":
            raw_path = str(source.get("path", raw_path))
            break
    candidate = Path(raw_path)
    if candidate.is_absolute():
        print(f"数据源路径不能是绝对路径：{raw_path}（退出码 {EXIT_CONFIG}）", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    resolved = (ROOT / candidate).resolve()
    if not resolved.is_relative_to(ROOT.resolve()):
        print(f"数据源路径越出工程根目录：{raw_path}（退出码 {EXIT_CONFIG}）", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    return resolved


def build_report(
    source_path: Path,
    input_rows: int,
    splits: dict[str, list[dict]],
    counts: Counts,
    stats: dict[str, int],
    hashes: dict[str, str],
    status: str,
) -> dict:
    """质量报告：三类计数分开，别让去重混进坏行率。"""
    kept = sum(len(items) for items in splits.values())
    normalized_rows = input_rows - len(counts.rejects)
    train_rows = len(splits.get("train", []))
    return {
        "source": str(source_path.relative_to(ROOT)),
        "status": status,
        "input_rows": input_rows,
        "normalized_rows": normalized_rows,
        "rejected_rows": len(counts.rejects),
        "deduped_rows": counts.deduped,
        "near_dup_removed": counts.near_dup_removed,
        "filtered_rows": counts.filtered,
        "kept_rows": kept,
        "replay_count": counts.replay_count,
        "replay_ratio": round(ratio(counts.replay_count, train_rows), 4),
        "bad_ratio": round(ratio(len(counts.rejects), input_rows), 4),
        "dedupe_ratio": round(ratio(counts.deduped, normalized_rows), 4),
        "filter_ratio": round(ratio(counts.filtered, normalized_rows - counts.deduped), 4),
        "rejects_path": str(REJECTS.relative_to(ROOT)),
        "splits": {name: len(items) for name, items in splits.items()},
        "hashes": hashes,
        "steps": stats,
    }


def split_seed(steps: list) -> int:
    """划分用的随机种子：记进版本，换台机器重跑才能复现。"""
    for step in steps:
        if isinstance(step, dict) and step.get("id") == "split":
            return int((step.get("with") or {}).get("seed", 42))
    return 42


def split_meta(steps: list) -> dict:
    """split 参数摘录进 dataset.yaml：strategy/key_field/ratios 可溯源（ADR-0018）。

    strategy/key_field/ratios 都在 split 的 with 里，build_key 因此把它们一并纳入
    ——参数变即新构建键、新版本。
    """
    params: dict = {}
    for step in steps:
        if isinstance(step, dict) and step.get("id") == "split":
            with_params = step.get("with") or {}
            if isinstance(with_params, dict):
                params = with_params
            break
    ratios = params.get("ratios")
    if isinstance(ratios, dict):
        ratios_out = {name: float(ratios.get(name, 0)) for name in ("train", "valid", "test")}
    else:
        train = float(params.get("train", 0.9))
        valid = float(params.get("valid", 0.05))
        ratios_out = {"train": train, "valid": valid, "test": round(1.0 - train - valid, 6)}
    return {
        "strategy": str(params.get("strategy", "random")),
        "key_field": str(params.get("key_field", "") or "") or None,
        "ratios": ratios_out,
    }


def build_meta(build: "Build") -> dict:
    """dataset.yaml 的内容：这一版是什么、从哪来、怎么来的。"""
    counts = build.counts
    return {
        "version": build.version,
        "parent": build.parent or None,
        "build_key": build.key,
        "tool": TOOL_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": {
            "path": str(build.source_path.relative_to(ROOT)),
            "sha256": build.source_hash,
        },
        "rows": {
            "input": build.input_rows,
            "normalized": build.input_rows - len(counts.rejects),
            "kept": build.kept_rows,
            "rejected": len(counts.rejects),
            "deduped": counts.deduped,
            "near_dup_removed": counts.near_dup_removed,
            "filtered": counts.filtered,
            "replay_count": counts.replay_count,
        },
        "steps": build.steps,
        "step_counts": build.stats,
        "seed": split_seed(build.steps),
        "split": split_meta(build.steps),
    }


def write_version(version: str, meta: dict, splits: dict[str, list[dict]]) -> dict:
    """把这一版产物写进 datasets/processed/<version>/；返回补全后的 meta。"""
    out_dir = PROCESSED / version
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {
        name: write_jsonl(out_dir / f"{name}.jsonl", items)
        for name, items in splits.items()
    }
    write_dataset_info(splits, out_dir)
    meta = dict(meta)
    meta["hashes"] = hashes
    meta["splits"] = {name: len(items) for name, items in splits.items()}
    (out_dir / "dataset.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return meta


def publish(version: str, meta: dict) -> None:
    """把这一版同步成训练入口，并写质量报告与一页结论。"""
    source_dir = PROCESSED / version
    VALIDATED.mkdir(parents=True, exist_ok=True)
    for path in sorted(source_dir.iterdir()):
        if path.is_file():
            shutil.copyfile(path, VALIDATED / path.name)
    write_report(build_report_from_meta(meta))
    write_summary(meta)


def build_report_from_meta(meta: dict) -> dict:
    """质量报告：从版本元数据拼，三类计数分开，别让去重混进坏行率。"""
    rows = meta["rows"]
    input_rows = rows["input"]
    normalized = rows["normalized"]
    train_rows = int((meta.get("splits") or {}).get("train", 0))
    replay_count = int(rows.get("replay_count", 0))
    return {
        "version": meta["version"],
        "build_key": meta["build_key"],
        "source": meta["source"]["path"],
        "status": "ok",
        "input_rows": input_rows,
        "normalized_rows": normalized,
        "rejected_rows": rows["rejected"],
        "deduped_rows": rows["deduped"],
        "near_dup_removed": int(rows.get("near_dup_removed", 0)),
        "filtered_rows": rows["filtered"],
        "kept_rows": rows["kept"],
        "replay_count": replay_count,
        "replay_ratio": round(ratio(replay_count, train_rows), 4),
        "bad_ratio": round(ratio(rows["rejected"], input_rows), 4),
        "dedupe_ratio": round(ratio(rows["deduped"], normalized), 4),
        "filter_ratio": round(ratio(rows["filtered"], normalized - rows["deduped"]), 4),
        "rejects_path": str(REJECTS.relative_to(ROOT)),
        "splits": meta["splits"],
        "hashes": meta["hashes"],
        "steps": meta["step_counts"],
    }


def write_summary(meta: dict) -> None:
    """一页结论：这份数据能不能训，训的是哪一版。"""
    rows = meta["rows"]
    splits = meta["splits"]
    steps = " → ".join(
        str(step.get("id")) for step in meta["steps"] if isinstance(step, dict)
    )
    hashes = "、".join(f"{name}={value}" for name, value in meta["hashes"].items())
    lines = [
        f"# 数据质量：{meta['version']}",
        "",
        f"- 输入：{meta['source']['path']}（{rows['input']} 行，"
        f"sha256 {meta['source']['sha256'][:12]}）",
        f"- 产出：保留 {rows['kept']} 行；坏行 {rows['rejected']}、"
        f"去重 {rows['deduped']}、过滤 {rows['filtered']}",
        f"- 划分：train {splits.get('train', 0)} / valid {splits.get('valid', 0)}"
        f" / test {splits.get('test', 0)}",
        f"- 步骤：{steps}（seed {meta['seed']}）",
        f"- 产物哈希：{hashes}",
        f"- 版本目录：datasets/processed/{meta['version']}"
        f"（不可变；父版本 {meta['parent'] or '无'}）",
        f"- 工具版本：{meta['tool']}；构建键 {meta['build_key']}",
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dataset_info(splits: dict[str, list[dict]], target: Path) -> None:
    """LLaMA-Factory 的 sharegpt 转换器默认找 from/value；声明 tags 才认 role/content。"""
    tags = {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
        "system_tag": "system",
    }
    dataset_info = {
        name: {
            "file_name": f"{name}.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": tags,
        }
        for name in splits
    }
    target.mkdir(parents=True, exist_ok=True)
    (target / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> int:
    spec = load_spec()
    data = spec.get("data") or {}
    source_path = resolve_source(data)
    steps = data.get("pipeline") or []
    # 先确认源存在：源不在就直接退 4，别让哈希计算先炸。
    if not source_path.is_file():
        print(f"缺少数据源：{source_path}（退出码 {EXIT_SOURCE}）", file=sys.stderr)
        raise SystemExit(EXIT_SOURCE)
    source_hash = file_hash(source_path)
    key = build_key(source_hash, steps)

    # 同一输入与同一参数：命中缓存直接复用旧版本，不重复全量解析 JSONL（PRD US-DATA-004）。
    cached = find_cached(key)
    if cached is not None:
        version, meta = cached
        publish(version, meta)
        print(f"命中缓存：数据版本 {version}（产物哈希不变）")
        return 0

    numbered = read_numbered_jsonl(source_path)
    rows = [row for _, row in numbered]
    line_numbers = [number for number, _ in numbered]
    input_rows = len(rows)

    splits, counts, stats = run_pipeline(data, rows, line_numbers)
    rejects_path = write_rejects(counts.rejects)

    # 只有坏行率才中止：去重与过滤删掉的行是正常清洗（PRD §12）。
    # 整数比较，避免 19/20 被浮点算成超过 5%。
    if input_rows and len(counts.rejects) * 20 > input_rows:
        write_report(
            build_report(source_path, input_rows, splits, counts, stats, {}, "aborted")
        )
        bad = ratio(len(counts.rejects), input_rows)
        print(f"坏行率 {bad:.1%} 超过 {BAD_ROW_LIMIT:.0%}，中止（退出码 {EXIT_QUALITY}）",
              file=sys.stderr)
        print(f"坏行 {len(counts.rejects)} 行 → {rejects_path}", file=sys.stderr)
        return EXIT_QUALITY

    version = next_version()
    build = Build(
        version=version,
        parent=str(read_report().get("version") or ""),
        key=key,
        source_path=source_path,
        source_hash=source_hash,
        steps=steps,
        counts=counts,
        stats=stats,
        input_rows=input_rows,
        kept_rows=sum(len(items) for items in splits.values()),
    )
    meta = write_version(version, build_meta(build), splits)
    publish(version, meta)
    print(f"数据构建完成：{build.kept_rows}/{input_rows} 行，"
          f"train/valid/test = {len(splits['train'])}/{len(splits['valid'])}/{len(splits['test'])}")
    print(f"数据版本 {version} → datasets/processed/{version}")
    print(f"坏行 {len(counts.rejects)} 行 → {rejects_path}；"
          f"去重 {counts.deduped} 行；过滤 {counts.filtered} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
