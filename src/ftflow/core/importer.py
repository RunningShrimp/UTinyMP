"""导入：把外部数据登记进工程，或把已有训练脚本接进来。

- `run_import`：jsonl / json / csv / xlsx → chat JSONL 落 `datasets/source/raw.jsonl`，
  写 `datasets/source/sources.lock`（路径、大小、sha256、时间）与版本快照，
  旧数据不覆盖就消失（AGENTS §2.3）。校验失败的行走报告、不静默丢弃。
  对应 US-DATA-001（登记来源）、US-DATA-003（字段映射与转换）与 ADR-0026。
- `wrap_script`：把已有 `train.sh` 接进工程，原脚本一字不改（US-IMPORT-001）。
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
import math
import os
import posixpath
import re
import shutil
import time
import zipfile
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

import openpyxl
import yaml
from openpyxl.utils.exceptions import InvalidFileException

from ftflow.core import workspace
from ftflow.core.errors import EXIT_INTERNAL, EXIT_PARSE, EXIT_SOURCE, FtwError
from ftflow.core.spec import validate_mapping

SOURCE_DIR = "datasets/source"
TARGET = "raw.jsonl"
REPORT = "import.json"
LOCK_FILE = "sources.lock"
SNAPSHOT_PREFIX = "v"
PROJECT_YAML = "project.yaml"
WRAPPER_META = "train/wrapper.json"
ENV_EXAMPLE = ".env.example"
SUPPORTED_FORMATS = ("jsonl", "json", "csv", "xlsx")
MAPPING_KEYS = frozenset({"prompt", "response", "system"})
CHAT_FIELDS = ("messages", "conversations")
READ_CHUNK_BYTES = 64 * 1024
MAX_LINE_BYTES = 1024 * 1024
MAX_JSON_FILE_BYTES = 100 * 1024 * 1024
MAX_JSON_DEPTH = 32
PREVIEW_DEFAULT_MAX_ROWS = 20
PREVIEW_MAX_ROWS_LIMIT = 200
PREVIEW_MAX_CELL_CHARS = 200
PREVIEW_MAX_NESTED_ITEMS = 20
PREVIEW_MAX_NESTED_KEYS = 50
XLSX_MAX_MEMBERS = 1000
XLSX_MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024
XLSX_MAX_MEMBER_BYTES = 100 * 1024 * 1024
XLSX_RATIO_FLOOR_BYTES = 4096
XLSX_MAX_COMPRESSION_RATIO = 100
XLSX_MAX_SHEETS = 50
XLSX_MAX_COLUMNS = 128
XLSX_MAX_ROWS = 200_000
XLSX_MAX_CELL_BYTES = 1024 * 1024
XLSX_CONTENT_TYPES_MAX_BYTES = 2 * 1024 * 1024
XLSX_RELS_MAX_BYTES = 2 * 1024 * 1024
XLSX_CONTENT_TYPES_NAME = "[content_types].xml"
XLSX_WORKBOOK_NAME = "xl/workbook.xml"
XLSX_WORKBOOK_RELS_NAME = "xl/_rels/workbook.xml.rels"
XLSX_REL_ID_ATTR = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
XLSX_XML_EXTENSIONS = frozenset({".xml", ".rels"})
XLSX_BINARY_MEDIA_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico", ".tif", ".tiff", ".bin"}
)
XLSX_BINARY_PREFIX_SKIP = frozenset(b" \t\r\n\x00\xef\xbb\xbf\xff\xfe")
XLSX_BINARY_MAGIC_PREFIX_BYTES = 12
XLSX_EBCDIC_XML_PREFIX = b"\x4c\x6f\xa7\x94"
XLSX_WIDE_BOMS = (b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff", b"\xff\xfe", b"\xfe\xff")
XLSX_IMAGE_MAGIC: dict[str, tuple[bytes, ...]] = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".bmp": (b"BM",),
    ".ico": (b"\x00\x00\x01\x00",),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
}
XLSX_BINARY_REL_TYPES = frozenset(
    {
        "image",
        "printersettings",
        "thumbnail",
        "oleobject",
        "package",
        "audio",
        "video",
        "media",
        "control",
        "activex",
    }
)
XLSX_FILE_TYPE_MASK = 0o170000
XLSX_SYMLINK_MODE = 0o120000
XLSX_XML_PREFIX_BYTES = 256
XLSX_XML_OVERLAP_BYTES = 64
XLSX_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
XLSX_WIDE_ENCODING_RE = re.compile(
    rb'encoding\s*=\s*["\']?\s*(?:utf-?16|utf-?32|ucs-?[24])',
    re.IGNORECASE,
)
READINESS_MIN_ROWS = 3
READINESS_RECOMMENDED_ROWS = 20
REJECTED_SAMPLE_LIMIT = 20
REJECTED_RAW_PREVIEW_CHARS = 200
TEMPLATE_COLUMNS = ("prompt", "response", "system")
TEMPLATE_ROWS: tuple[tuple[str, str, str], ...] = (
    (
        "你好，请问订单什么时候发货？",
        "您好，现货订单通常会在付款后 24 小时内发出，发货后可在订单详情查看物流单号。",
        "你是礼貌、简洁的电商客服助手。",
    ),
    (
        "收到的商品尺寸不合适，可以退换吗？",
        "可以的，签收 7 天内保持商品完好且不影响二次销售，可在订单页发起无理由退换。",
        "你是礼貌、简洁的电商客服助手。",
    ),
    (
        "支持开具电子发票吗？",
        "支持的，订单完成后在“申请开票”页面填写抬头与邮箱，电子发票会在 1-3 个工作日内发送。",
        "你是礼貌、简洁的电商客服助手。",
    ),
)
ALIASES: dict[str, tuple[str, ...]] = {
    "prompt": ("prompt", "instruction", "question", "input", "问题", "提问", "用户输入"),
    "response": ("response", "output", "answer", "completion", "答案", "回答", "回复"),
    "system": (
        "system",
        "system_prompt",
        "sys",
        "系统",
        "系统提示",
        "系统提示词",
        "系统设定",
        "角色设定",
    ),
}
SHAREGPT_ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}
EXIT_RUNTIME = EXIT_INTERNAL

# 脚本里常见的写法：key=value、--key value、--key=value。
MODEL_KEYS = (
    "model_name_or_path",
    "pretrained_model_name_or_path",
    "MODEL_ID",
    "BASE_MODEL",
    "model",
)
DATA_KEYS = (
    "dataset_dir",
    "dataset",
    "train_file",
    "data_path",
    "data_dir",
)
HYPER_KEYS: dict[str, tuple[str, ...]] = {
    "lr": ("learning_rate", "lr", "LR"),
    "epochs": ("num_train_epochs", "epochs", "EPOCHS"),
    "batch_size": ("per_device_train_batch_size", "batch_size", "BATCH_SIZE"),
    "grad_accum": ("gradient_accumulation_steps", "grad_accum", "GRAD_ACCUM"),
}
BACKEND_KEYS: dict[str, tuple[str, ...]] = {
    "lora_rank": ("lora_rank", "LORA_R"),
    "cutoff_len": ("cutoff_len", "CUTOFF_LEN"),
    "max_steps": ("max_steps", "MAX_STEPS"),
}
ENV_USE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
ENV_ASSIGN = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", re.MULTILINE)
# 包装器模板靠字面替换拼脚本名：名字先卡死在安全字符集里，才能同时当文件名与 Python 字面量。
SCRIPT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

WRAPPER_TEMPLATE = '''#!/usr/bin/env python3
"""包装器：以子进程方式跑原训练脚本，透传输出与退出码。

只依赖标准库；不 import ftflow（生成物契约 G1）。
原脚本按原名放在同目录，本文件不改动它。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# __SCRIPT_NAME__ 由导入器用 repr() 填入合法字符串字面量，本模板不改这一行的形态。
DEFAULT_SCRIPT = ROOT / "train" / __SCRIPT_NAME__
EXIT_CONFIG = 2


def pick_script() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).expanduser().resolve()
    return DEFAULT_SCRIPT


def command_for(script: Path) -> list[str]:
    if script.suffix == ".sh":
        return ["bash", str(script)]
    if script.suffix == ".py":
        return [sys.executable, str(script)]
    return [str(script)]


def main() -> int:
    script = pick_script()
    if not script.is_file():
        print(f"找不到原脚本：{script}", file=sys.stderr)
        return EXIT_CONFIG
    completed = subprocess.run(
        command_for(script), cwd=str(ROOT), env=dict(os.environ), check=False
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
'''


@dataclass(frozen=True)
class ImportOptions:
    """导入可选参数（收口参数个数，保持 run_import 签名 ≤5 参）。"""

    mapping: Mapping[str, str] | None = None
    origin: str | None = None
    sheet: str | None = None


@dataclass(frozen=True)
class UploadPreview:
    """上传文件预览结果：供前端展示样例行与自动推荐列映射（ADR-0022 / ADR-0026）。"""

    format: str
    detected_format: str
    size_bytes: int
    columns: list[str]
    suggested_mapping: dict[str, str | None]
    preview_rows: list[dict[str, Any]]
    warnings: list[str]
    sample_count: int
    sheets: list[dict[str, Any]] | None = None
    selected_sheet: str | None = None
    readiness: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "detected_format": self.detected_format,
            "size_bytes": self.size_bytes,
            "columns": list(self.columns),
            "suggested_mapping": dict(self.suggested_mapping),
            "preview_rows": list(self.preview_rows),
            "warnings": list(self.warnings),
            "sample_count": self.sample_count,
            "sheets": list(self.sheets) if self.sheets is not None else [],
            "selected_sheet": self.selected_sheet,
            "readiness": dict(self.readiness) if self.readiness is not None else None,
        }


def assess_readiness(row_count: int) -> dict[str, Any]:
    """按有效样本量评估就绪度：blocked(<3) / low(3..19) / ready(>=20)。"""
    rows = max(0, int(row_count))
    if rows < READINESS_MIN_ROWS:
        status = "blocked"
        message = f"有效样本仅 {rows} 条，至少需要 {READINESS_MIN_ROWS} 条才能切分训练/验证/测试集"
        advice = "请补充至少 3 条有效问答样本，或点击「加载内置客服样例」体验完整流程"
    elif rows < READINESS_RECOMMENDED_ROWS:
        status = "low"
        message = (
            f"当前有效样本 {rows} 条，可运行流程但建议至少准备 "
            f"{READINESS_RECOMMENDED_ROWS} 条以保证评测稳定"
        )
        advice = "样本较少时验证集与测试集代表性不足，正式微调前建议继续补充高质量数据"
    else:
        status = "ready"
        message = f"当前有效样本 {rows} 条，已达到建议规模（≥{READINESS_RECOMMENDED_ROWS} 条）"
        advice = "可继续构建数据并进入选型配置"
    return {
        "status": status,
        "rows": rows,
        "min_required": READINESS_MIN_ROWS,
        "recommended_min": READINESS_RECOMMENDED_ROWS,
        "message": message,
        "advice": advice,
    }


def count_effective_rows(path: Path, *, stop_at: int = READINESS_MIN_ROWS) -> int:
    """流式统计非空行数（O(1) 内存，达到 stop_at 即提前结束）。"""
    if stop_at <= 0 or not path.is_file():
        return 0
    count = 0
    in_line_nonblank = False
    with path.open("rb") as handle:
        while count < stop_at:
            chunk = handle.readline(READ_CHUNK_BYTES)
            if not chunk:
                if in_line_nonblank:
                    count += 1
                break
            if chunk.strip():
                in_line_nonblank = True
            if chunk.endswith(b"\n"):
                if in_line_nonblank:
                    count += 1
                    in_line_nonblank = False
    return count


def _pick(row: dict[str, Any], field: str) -> str | None:
    for key in ALIASES[field]:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _normalize_conversations(conversations: Any) -> dict[str, Any] | None:
    """ShareGPT conversations（from: human/user & gpt/assistant, value）→ messages。"""
    if not isinstance(conversations, list) or not conversations:
        return None
    mapped: list[dict[str, str]] = []
    for item in conversations:
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("from") or item.get("role") or "").strip().lower()
        role = SHAREGPT_ROLES.get(raw_role)
        raw_text = item.get("value") if "value" in item else item.get("content")
        if role is None or not isinstance(raw_text, str) or not raw_text.strip():
            continue
        mapped.append({"role": role, "content": raw_text.strip()})
    roles = {entry["role"] for entry in mapped}
    if "user" not in roles or "assistant" not in roles:
        raise ValueError("conversations 里必须同时有 human/user 与 gpt/assistant")
    return {"messages": mapped}


def _validate_column_mapping(mapping: Mapping[str, str]) -> dict[str, str]:
    """校验显式列映射配置：必须含非空 prompt/response，可选 system。"""
    unknown = sorted(key for key in mapping if key not in MAPPING_KEYS)
    if unknown:
        raise FtwError(
            f"列映射包含不支持的目标字段：{', '.join(unknown)}",
            code=EXIT_PARSE,
            hint="只允许指定 prompt、response 与可选的 system",
        )
    cleaned: dict[str, str] = {}
    for required in ("prompt", "response"):
        column = mapping.get(required)
        if not isinstance(column, str) or not column.strip():
            raise FtwError(
                f"列映射缺少必填字段：{required}",
                code=EXIT_PARSE,
                hint="请同时指定非空的 prompt 与 response 列名",
            )
        cleaned[required] = column
    raw_system: Any = mapping.get("system")
    if raw_system is not None:
        if not isinstance(raw_system, str):
            raise FtwError("列映射字段 system 必须是列名字符串", code=EXIT_PARSE)
        if raw_system.strip():
            cleaned["system"] = raw_system
    return cleaned


def _extract_mapped_text(row: dict[str, Any], column: str, role: str) -> str:
    if column not in row:
        raise ValueError(f"缺少映射列 {role} 对应的字段 {column!r}")
    value = row.get(column)
    if value is None:
        raise ValueError(f"映射列 {role}（字段 {column!r}）为空")
    if not isinstance(value, str):
        raise ValueError(f"映射列 {role}（字段 {column!r}）必须是文本")
    text = value.strip()
    if not text:
        raise ValueError(f"映射列 {role}（字段 {column!r}）为空")
    return text


def _normalize_mapped(row: dict[str, Any], mapping: Mapping[str, str]) -> dict[str, Any]:
    """按显式列映射强制抽取 system/user/assistant，缺列或空值直接拒行。"""
    prompt_col = mapping.get("prompt")
    response_col = mapping.get("response")
    if not isinstance(prompt_col, str) or not prompt_col.strip():
        raise ValueError("列映射缺少必填字段 prompt")
    if not isinstance(response_col, str) or not response_col.strip():
        raise ValueError("列映射缺少必填字段 response")
    prompt = _extract_mapped_text(row, prompt_col, "prompt")
    response = _extract_mapped_text(row, response_col, "response")
    messages: list[dict[str, str]] = []
    system_col = mapping.get("system")
    if isinstance(system_col, str) and system_col.strip():
        if system_col not in row:
            raise ValueError(f"缺少映射列 system 对应的字段 {system_col!r}")
        raw_system = row.get(system_col)
        if raw_system is not None:
            if not isinstance(raw_system, str):
                raise ValueError(f"映射列 system（字段 {system_col!r}）必须是文本")
            if raw_system.strip():
                messages.append({"role": "system", "content": raw_system.strip()})
    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": response})
    return {"messages": messages}


def normalize(
    row: dict[str, Any], *, mapping: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """统一成 messages；支持显式列映射，默认兼容 messages、ShareGPT、Alpaca 及中文别名。"""
    if mapping is not None:
        return _normalize_mapped(row, mapping)
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        roles = {message.get("role") for message in messages if isinstance(message, dict)}
        if "user" not in roles or "assistant" not in roles:
            raise ValueError("messages 里必须同时有 user 与 assistant")
        return {"messages": messages}
    if "conversations" in row:
        converted = _normalize_conversations(row.get("conversations"))
        if converted is not None:
            return converted
    instruction = row.get("instruction")
    extra_input = row.get("input")
    if (
        isinstance(instruction, str)
        and instruction.strip()
        and isinstance(extra_input, str)
        and extra_input.strip()
    ):
        prompt: str | None = f"{instruction.strip()}\n{extra_input.strip()}"
    else:
        prompt = _pick(row, "prompt")
    response = _pick(row, "response")
    if not prompt or not response:
        raise ValueError("缺少 prompt/response（或 instruction/output、问题/答案）")
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    }


def _check_chunk_line_lengths(
    filename: str,
    chunk: bytes,
    carry: int,
    line_number: int,
    max_line_bytes: int,
) -> tuple[int, int]:
    parts = chunk.split(b"\n")
    for index, part in enumerate(parts):
        length = carry + len(part) if index == 0 else len(part)
        if length > max_line_bytes:
            raise FtwError(
                f"{filename}:{line_number} 单行长度超过上限（{max_line_bytes} 字节）",
                code=EXIT_PARSE,
                hint="请拆分过长记录或检查文件是否缺少换行符",
            )
        if index < len(parts) - 1:
            line_number += 1
    last_len = carry + len(parts[0]) if len(parts) == 1 else len(parts[-1])
    return last_len, line_number


def _validate_text_stream(path: Path, *, max_line_bytes: int | None = None) -> None:
    """流式校验文件为合法 UTF-8 且不含空字节 \\x00；可选限制单行字节长度（AGENTS §2.4）。"""
    decoder = codecs.getincrementaldecoder("utf-8")()
    carry = 0
    line_number = 1
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(READ_CHUNK_BYTES)
                if not chunk:
                    break
                if b"\x00" in chunk:
                    raise FtwError(
                        f"{path.name} 包含非法空字节（疑似二进制文件）",
                        code=EXIT_PARSE,
                        hint=(
                            "请上传纯文本 UTF-8 格式的 .jsonl / .json / .csv 文件，"
                            "或使用 .xlsx 工作簿"
                        ),
                    )
                if max_line_bytes is not None:
                    carry, line_number = _check_chunk_line_lengths(
                        path.name, chunk, carry, line_number, max_line_bytes
                    )
                decoder.decode(chunk, final=False)
            decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise FtwError(
            f"{path.name} 不是合法 UTF-8 文本：{exc.reason}",
            code=EXIT_PARSE,
            hint="请先将文件转为 UTF-8 编码后重试",
        ) from exc


def _check_string_limit(text: str, max_bytes: int, label: str) -> None:
    if len(text) * 4 > max_bytes and len(text.encode("utf-8")) > max_bytes:
        raise FtwError(f"{label}长度超过上限（{max_bytes} 字节）", code=EXIT_PARSE)


def _check_json_structure(
    value: Any,
    *,
    max_depth: int = MAX_JSON_DEPTH,
    max_string_bytes: int = MAX_LINE_BYTES,
) -> None:
    """迭代校验 JSON 嵌套深度与字符串长度，防深层嵌套与单值内存炸弹（AGENTS §2.4）。"""
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            raise FtwError(
                f"JSON 嵌套深度超过上限（{max_depth} 层）",
                code=EXIT_PARSE,
                hint="检查数据源是否包含异常深层嵌套结构",
            )
        if isinstance(current, dict):
            for key, child in current.items():
                if isinstance(key, str):
                    _check_string_limit(key, max_string_bytes, "JSON 键")
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))
                elif isinstance(child, str):
                    _check_string_limit(child, max_string_bytes, "JSON 字符串")
        elif isinstance(current, list):
            for child in current:
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))
                elif isinstance(child, str):
                    _check_string_limit(child, max_string_bytes, "JSON 字符串")


def _iter_bounded_lines(
    path: Path, *, max_line_bytes: int = MAX_LINE_BYTES
) -> Iterator[tuple[int, str]]:
    """逐行流式读取并校验单行上限、空字节与 UTF-8 编码。"""
    with path.open("rb") as handle:
        number = 0
        while True:
            raw = handle.readline(max_line_bytes + 1)
            if not raw:
                break
            number += 1
            if len(raw) > max_line_bytes:
                raise FtwError(
                    f"{path.name}:{number} 单行长度超过上限（{max_line_bytes} 字节）",
                    code=EXIT_PARSE,
                    hint="请拆分过长记录或检查文件是否缺少换行符",
                )
            if b"\x00" in raw:
                raise FtwError(
                    f"{path.name}:{number} 包含非法空字节（疑似二进制文件）",
                    code=EXIT_PARSE,
                    hint="请上传纯文本 UTF-8 格式的数据文件",
                )
            encoding = "utf-8-sig" if number == 1 else "utf-8"
            try:
                yield number, raw.decode(encoding)
            except UnicodeDecodeError as exc:
                raise FtwError(
                    f"{path.name}:{number} 不是合法 UTF-8 文本：{exc.reason}",
                    code=EXIT_PARSE,
                    hint="请先将文件转为 UTF-8 编码后重试",
                ) from exc


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    for number, raw_line in _iter_bounded_lines(path):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FtwError(
                f"{path.name}:{number} JSON 解析失败：{exc.msg}", code=EXIT_PARSE
            ) from exc
        except RecursionError as exc:
            raise FtwError(
                f"{path.name}:{number} JSON 嵌套深度超过上限（{MAX_JSON_DEPTH} 层）",
                code=EXIT_PARSE,
            ) from exc
        if not isinstance(row, dict):
            raise FtwError(f"{path.name}:{number} 每行必须是 JSON 对象", code=EXIT_PARSE)
        _check_json_structure(row)
        yield row


def _iter_json(path: Path) -> Iterator[dict[str, Any]]:
    size = path.stat().st_size
    if size > MAX_JSON_FILE_BYTES:
        raise FtwError(
            f"{path.name} 文件体积超过上限（{MAX_JSON_FILE_BYTES} 字节）",
            code=EXIT_PARSE,
        )
    _validate_text_stream(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise FtwError(f"{path.name} 不是合法 JSON：{exc.msg}", code=EXIT_PARSE) from exc
    except RecursionError as exc:
        raise FtwError(
            f"{path.name} JSON 嵌套深度超过上限（{MAX_JSON_DEPTH} 层）", code=EXIT_PARSE
        ) from exc
    _check_json_structure(data)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise FtwError(f"{path.name} 顶层必须是对象或对象数组", code=EXIT_PARSE)
    yield from data


def _iter_csv(path: Path) -> Iterator[dict[str, Any]]:
    lines = (line for _, line in _iter_bounded_lines(path))
    reader = csv.DictReader(lines)
    try:
        if not reader.fieldnames:
            raise FtwError(f"{path.name} 没有表头", code=EXIT_PARSE)
        yield from reader
    except csv.Error as exc:
        raise FtwError(f"{path.name} CSV 解析失败：{exc}", code=EXIT_PARSE) from exc


@dataclass
class _XmlScanState:
    prefix: bytearray
    byte_tail: bytes
    text_tail: str
    decoder: codecs.IncrementalDecoder
    header_checked: bool = False


def _reject_wide_xml_prefix(name: str, prefix: bytes) -> None:
    if prefix.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        raise FtwError(f"不支持 UTF-32 编码的 xlsx XML 成员：{name}", code=EXIT_PARSE)
    if prefix.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise FtwError(f"不支持 UTF-16 编码的 xlsx XML 成员：{name}", code=EXIT_PARSE)
    if b"\x00" in prefix:
        raise FtwError(f"xlsx XML 成员含非法空字节（疑似宽字节编码）：{name}", code=EXIT_PARSE)
    if XLSX_WIDE_ENCODING_RE.search(prefix):
        raise FtwError(f"不支持 UTF-16/UTF-32 声明的 xlsx XML 成员：{name}", code=EXIT_PARSE)


def _check_xml_chunk(name: str, chunk: bytes, state: _XmlScanState) -> None:
    if not state.header_checked:
        need = XLSX_XML_PREFIX_BYTES - len(state.prefix)
        if need > 0:
            state.prefix.extend(chunk[:need])
        _reject_wide_xml_prefix(name, bytes(state.prefix))
        if len(state.prefix) >= XLSX_XML_PREFIX_BYTES:
            state.header_checked = True
    combined_bytes = (state.byte_tail + chunk).lower()
    if b"<!doctype" in combined_bytes or b"<!entity" in combined_bytes:
        raise FtwError(f"xlsx 包含不安全 XML 声明（DTD/实体）：{name}", code=EXIT_PARSE)
    state.byte_tail = combined_bytes[-XLSX_XML_OVERLAP_BYTES:]
    try:
        decoded = state.decoder.decode(chunk, final=False)
    except UnicodeDecodeError as exc:
        raise FtwError(
            f"xlsx XML 成员不是合法 UTF-8：{name}（{exc.reason}）", code=EXIT_PARSE
        ) from exc
    combined_text = (state.text_tail + decoded).casefold()
    if "<!doctype" in combined_text or "<!entity" in combined_text:
        raise FtwError(f"xlsx 包含不安全 XML 声明（DTD/实体）：{name}", code=EXIT_PARSE)
    state.text_tail = combined_text[-XLSX_XML_OVERLAP_BYTES:]


def _flush_xml_state(name: str, state: _XmlScanState) -> None:
    if not state.header_checked:
        _reject_wide_xml_prefix(name, bytes(state.prefix))
    try:
        decoded = state.decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise FtwError(
            f"xlsx XML 成员 UTF-8 结尾截断：{name}（{exc.reason}）", code=EXIT_PARSE
        ) from exc
    combined_text = (state.text_tail + decoded).casefold()
    if "<!doctype" in combined_text or "<!entity" in combined_text:
        raise FtwError(f"xlsx 包含不安全 XML 声明（DTD/实体）：{name}", code=EXIT_PARSE)


def _check_xlsx_member_info(info: zipfile.ZipInfo, seen: set[str]) -> str:
    name = info.filename
    raw_parts = name.split("/")
    parts = raw_parts[:-1] if name.endswith("/") else raw_parts
    if (
        "\x00" in name
        or "\\" in name
        or name.startswith("/")
        or XLSX_DRIVE_PREFIX_RE.match(name)
        or any(part in ("..", ".", "") for part in parts)
    ):
        raise FtwError(f"xlsx 包含非法成员路径：{name}", code=EXIT_PARSE)
    norm_key = posixpath.normpath(name).casefold()
    if norm_key in seen:
        raise FtwError(f"xlsx 包含重复成员名：{name}", code=EXIT_PARSE)
    seen.add(norm_key)
    if info.flag_bits & 0x1:
        raise FtwError(
            "不支持加密的 xlsx 文件",
            code=EXIT_PARSE,
            hint="请先在表格软件中移除密码保护后再上传",
        )
    if ((info.external_attr >> 16) & XLSX_FILE_TYPE_MASK) == XLSX_SYMLINK_MODE:
        raise FtwError(f"xlsx 包含符号链接成员：{name}", code=EXIT_PARSE)
    base = norm_key.rsplit("/", 1)[-1]
    norm_parts = norm_key.split("/")
    if (
        ("vbaproject" in base and base.endswith(".bin"))
        or norm_parts[:2] == ["xl", "macrosheets"]
        or base.endswith(".xlm")
    ):
        raise FtwError(
            f"不支持包含宏的 xlsx 文件：{name}",
            code=EXIT_PARSE,
            hint="请另存为不含宏的标准 .xlsx 文件",
        )
    if info.file_size > XLSX_MAX_MEMBER_BYTES:
        raise FtwError(f"xlsx 成员声明体积超过上限：{name}", code=EXIT_PARSE)
    return norm_key


def _is_xml_content_type(content_type: str) -> bool:
    media = content_type.split(";", 1)[0].strip().casefold()
    return (
        media.endswith("+xml")
        or media in ("application/xml", "text/xml")
        or media.startswith(("application/xml-", "text/xml-"))
    )


def _validate_content_types_xml(data: bytes) -> None:
    try:
        ct_root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise FtwError(f"xlsx [Content_Types].xml 解析失败：{exc}", code=EXIT_PARSE) from exc
    for elem in ct_root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].casefold()
        if not _is_xml_content_type(elem.attrib.get("ContentType") or ""):
            continue
        if tag == "override":
            part = (elem.attrib.get("PartName") or "").strip()
            if posixpath.splitext(part)[1].casefold() not in XLSX_XML_EXTENSIONS:
                raise FtwError(
                    f"xlsx 不允许非 .xml/.rels 部件声明 XML 类型：{part}", code=EXIT_PARSE
                )
        elif tag == "default":
            ext_raw = (elem.attrib.get("Extension") or "").strip().lstrip(".").casefold()
            ext = f".{ext_raw}" if ext_raw else ""
            if ext not in XLSX_XML_EXTENSIONS:
                raise FtwError(
                    f"xlsx 不允许非 .xml/.rels 扩展名声明 XML 类型：{ext_raw!r}", code=EXIT_PARSE
                )


@dataclass
class _BinaryScanState:
    ext: str
    prefix: bytearray
    magic_checked: bool = False
    saw_non_ws: bool = False


@dataclass
class _XlsxArchiveState:
    archive_size: int
    total_bytes: int = 0
    workbook_xml: bytes | None = None
    workbook_rels: dict[str, tuple[str, str | None, str]] | None = None


def _reject_binary_xml_prefix(name: str, prefix: bytes) -> None:
    if prefix.startswith(XLSX_WIDE_BOMS):
        raise FtwError(f"xlsx 二进制成员含宽字节 BOM：{name}", code=EXIT_PARSE)
    if prefix.startswith(XLSX_EBCDIC_XML_PREFIX):
        raise FtwError(f"xlsx 二进制成员含 EBCDIC XML 声明：{name}", code=EXIT_PARSE)


def _check_binary_magic(name: str, ext: str, prefix: bytes, *, final: bool) -> bool:
    if ext == ".webp":
        if len(prefix) < XLSX_BINARY_MAGIC_PREFIX_BYTES:
            if final or (len(prefix) >= 4 and prefix[:4] != b"RIFF"):
                raise FtwError(f"xlsx 图片文件头与扩展名不符：{name}", code=EXIT_PARSE)
            return False
        if prefix[:4] != b"RIFF" or prefix[8:12] != b"WEBP":
            raise FtwError(f"xlsx 图片文件头与扩展名不符：{name}", code=EXIT_PARSE)
        return True
    magics = XLSX_IMAGE_MAGIC.get(ext)
    if magics is None:
        return True
    max_len = max(len(magic) for magic in magics)
    if len(prefix) < max_len:
        if final or not any(magic.startswith(prefix) for magic in magics):
            raise FtwError(f"xlsx 图片文件头与扩展名不符：{name}", code=EXIT_PARSE)
        return False
    if not any(prefix.startswith(magic) for magic in magics):
        raise FtwError(f"xlsx 图片文件头与扩展名不符：{name}", code=EXIT_PARSE)
    return True


def _check_binary_chunk(name: str, chunk: bytes, state: _BinaryScanState) -> None:
    need = XLSX_BINARY_MAGIC_PREFIX_BYTES - len(state.prefix)
    if need > 0:
        state.prefix.extend(chunk[:need])
        prefix = bytes(state.prefix)
        _reject_binary_xml_prefix(name, prefix)
        if not state.magic_checked:
            state.magic_checked = _check_binary_magic(name, state.ext, prefix, final=False)
    if not state.saw_non_ws:
        for byte in chunk:
            if byte in XLSX_BINARY_PREFIX_SKIP:
                continue
            state.saw_non_ws = True
            if byte == 0x3C:
                raise FtwError(f"xlsx 二进制成员含 XML 起始标记：{name}", code=EXIT_PARSE)
            break


def _flush_binary_state(name: str, state: _BinaryScanState) -> None:
    prefix = bytes(state.prefix)
    _reject_binary_xml_prefix(name, prefix)
    if not state.magic_checked:
        _check_binary_magic(name, state.ext, prefix, final=True)


def _validate_rels_xml(data: bytes, name: str) -> dict[str, tuple[str, str | None, str]]:
    try:
        rels_root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise FtwError(f"xlsx 关系文件解析失败：{name}（{exc}）", code=EXIT_PARSE) from exc
    parsed: dict[str, tuple[str, str | None, str]] = {}
    for elem in rels_root.iter():
        if elem.tag.rsplit("}", 1)[-1].casefold() != "relationship":
            continue
        rel_id = (elem.attrib.get("Id") or "").strip()
        raw_mode = elem.attrib.get("TargetMode")
        if raw_mode is not None and raw_mode not in ("Internal", "External"):
            raise FtwError(f"xlsx 关系文件 {name} 含非法 TargetMode：{raw_mode!r}", code=EXIT_PARSE)
        rel_type = (elem.attrib.get("Type") or "").strip().rstrip("/").rsplit("/", 1)[-1].casefold()
        raw_target = (elem.attrib.get("Target") or "").strip()
        if rel_id and rel_id in parsed:
            raise FtwError(f"xlsx 关系文件 {name} 含重复关系 ID：{rel_id!r}", code=EXIT_PARSE)
        if raw_mode == "External":
            if rel_type != "hyperlink":
                raise FtwError(
                    f"xlsx 关系文件 {name} 禁止非超链接使用外部目标：{rel_type!r}", code=EXIT_PARSE
                )
            if rel_id:
                parsed[rel_id] = (rel_type, raw_mode, raw_target)
            continue
        cleaned = unquote(raw_target.split("#", 1)[0].split("?", 1)[0]).strip()
        if not cleaned or "\x00" in cleaned or "\\" in cleaned or urlsplit(cleaned).scheme:
            raise FtwError(f"xlsx 关系文件 {name} 含非法目标：{raw_target!r}", code=EXIT_PARSE)
        if rel_type not in XLSX_BINARY_REL_TYPES:
            if posixpath.splitext(cleaned)[1].casefold() not in XLSX_XML_EXTENSIONS:
                raise FtwError(
                    f"xlsx 关系文件 {name} 指向非 .xml/.rels 目标：{raw_target!r}", code=EXIT_PARSE
                )
        if rel_id:
            parsed[rel_id] = (rel_type, raw_mode, cleaned)
    return parsed


def _validate_workbook_sheets(
    workbook_data: bytes, workbook_rels: dict[str, tuple[str, str | None, str]]
) -> None:
    try:
        wb_root = ET.fromstring(workbook_data)
    except ET.ParseError as exc:
        raise FtwError(f"xlsx xl/workbook.xml 解析失败：{exc}", code=EXIT_PARSE) from exc
    for elem in wb_root.iter():
        if elem.tag.rsplit("}", 1)[-1].casefold() != "sheet":
            continue
        rid = (elem.attrib.get(XLSX_REL_ID_ATTR) or "").strip()
        entry = workbook_rels.get(rid)
        if entry is None:
            raise FtwError(f"xlsx 工作表引用了不存在的关系：{rid!r}", code=EXIT_PARSE)
        rel_type, raw_mode, target = entry
        if (
            raw_mode == "External"
            or rel_type != "worksheet"
            or posixpath.splitext(target)[1].casefold() != ".xml"
        ):
            raise FtwError(f"xlsx 工作表关系目标不合法：{rid!r} -> {target!r}", code=EXIT_PARSE)


def _check_xlsx_stream_limits(
    name: str, member_bytes: int, total_bytes: int, ratio_denom: int
) -> None:
    if member_bytes > XLSX_MAX_MEMBER_BYTES:
        raise FtwError(f"xlsx 成员解压体积超过上限：{name}", code=EXIT_PARSE)
    if total_bytes > XLSX_MAX_UNCOMPRESSED_BYTES:
        raise FtwError("xlsx 解压总体积超过上限", code=EXIT_PARSE)
    if (
        member_bytes > XLSX_RATIO_FLOOR_BYTES
        and member_bytes > ratio_denom * XLSX_MAX_COMPRESSION_RATIO
    ):
        raise FtwError(
            f"xlsx 成员压缩比异常（疑似炸弹）：{name}",
            code=EXIT_PARSE,
            hint="请确认文件由正常表格软件导出",
        )


def _should_scan_xlsx_xml(info: zipfile.ZipInfo, norm_key: str) -> bool:
    if info.is_dir():
        return False
    ext = posixpath.splitext(norm_key)[1].casefold()
    return ext not in XLSX_BINARY_MEDIA_EXTENSIONS


def _xlsx_meta_limit(info: zipfile.ZipInfo, norm_key: str) -> int:
    if norm_key == XLSX_CONTENT_TYPES_NAME:
        return XLSX_CONTENT_TYPES_MAX_BYTES
    if not info.is_dir() and (norm_key.endswith(".rels") or norm_key == XLSX_WORKBOOK_NAME):
        return XLSX_RELS_MAX_BYTES
    return 0


def _finalize_xlsx_meta(name: str, norm_key: str, data: bytes, state: _XlsxArchiveState) -> None:
    if norm_key == XLSX_CONTENT_TYPES_NAME:
        _validate_content_types_xml(data)
    elif norm_key == XLSX_WORKBOOK_NAME:
        state.workbook_xml = data
    else:
        parsed_rels = _validate_rels_xml(data, name)
        if norm_key == XLSX_WORKBOOK_RELS_NAME:
            state.workbook_rels = parsed_rels


def _stream_validate_xlsx_member(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, state: _XlsxArchiveState
) -> None:
    name = info.filename
    norm_key = posixpath.normpath(name).casefold()
    meta_limit = _xlsx_meta_limit(info, norm_key)
    meta_buf = bytearray() if meta_limit > 0 else None
    xml_state = (
        _XmlScanState(bytearray(), b"", "", codecs.getincrementaldecoder("utf-8")())
        if _should_scan_xlsx_xml(info, norm_key)
        else None
    )
    bin_state = (
        _BinaryScanState(posixpath.splitext(norm_key)[1].casefold(), bytearray())
        if not info.is_dir() and xml_state is None
        else None
    )
    ratio_denom = max(min(info.compress_size, state.archive_size), 1)
    member_bytes = 0
    with zf.open(info, "r") as member:
        while True:
            chunk = member.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            member_bytes += len(chunk)
            state.total_bytes += len(chunk)
            _check_xlsx_stream_limits(name, member_bytes, state.total_bytes, ratio_denom)
            if xml_state is not None:
                _check_xml_chunk(name, chunk, xml_state)
            elif bin_state is not None:
                _check_binary_chunk(name, chunk, bin_state)
            if meta_buf is not None:
                if len(meta_buf) + len(chunk) > meta_limit:
                    raise FtwError(f"xlsx 元数据 XML 体积超过上限：{name}", code=EXIT_PARSE)
                meta_buf.extend(chunk)
    if xml_state is not None:
        _flush_xml_state(name, xml_state)
    elif bin_state is not None:
        _flush_binary_state(name, bin_state)
    if meta_buf is not None:
        _finalize_xlsx_meta(name, norm_key, bytes(meta_buf), state)


def _validate_xlsx_archive(path: Path) -> None:
    """在交给 openpyxl 打开前，流式校验 ZIP 容器安全性、真实解压体积与 XML/XXE。"""
    if not zipfile.is_zipfile(path):
        raise FtwError(
            f"{path.name} 不是合法的 .xlsx（ZIP）文件",
            code=EXIT_PARSE,
            hint="请上传标准 .xlsx 工作簿文件",
        )
    state = _XlsxArchiveState(archive_size=max(path.stat().st_size, 1))
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > XLSX_MAX_MEMBERS:
                raise FtwError(f"xlsx 成员数超过上限（{XLSX_MAX_MEMBERS}）", code=EXIT_PARSE)
            seen: set[str] = set()
            total_header_bytes = 0
            for info in infos:
                _check_xlsx_member_info(info, seen)
                total_header_bytes += max(info.file_size, 0)
                if total_header_bytes > XLSX_MAX_UNCOMPRESSED_BYTES:
                    raise FtwError("xlsx 成员声明总体积超过上限", code=EXIT_PARSE)
                _stream_validate_xlsx_member(zf, info, state)
        if state.workbook_xml is not None:
            _validate_workbook_sheets(state.workbook_xml, state.workbook_rels or {})
    except FtwError:
        raise
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        RuntimeError,
        zlib.error,
        EOFError,
        OSError,
    ) as exc:
        raise FtwError(f"{path.name} xlsx 容器损坏或不受支持：{exc}", code=EXIT_PARSE) from exc


def _check_cell_bytes(text: str) -> str:
    if len(text) > XLSX_MAX_CELL_BYTES or (
        len(text) * 4 > XLSX_MAX_CELL_BYTES and len(text.encode("utf-8")) > XLSX_MAX_CELL_BYTES
    ):
        raise FtwError(f"xlsx 单元格内容超过上限（{XLSX_MAX_CELL_BYTES} 字节）", code=EXIT_PARSE)
    return text


def _coerce_xlsx_cell(value: Any) -> str:
    """严格顺序转换单元格标量：先判字节/bool，再判日期与 float 非有限值。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return _check_cell_bytes(value)
    if isinstance(value, bytes):
        if len(value) > XLSX_MAX_CELL_BYTES:
            raise FtwError(
                f"xlsx 单元格内容超过上限（{XLSX_MAX_CELL_BYTES} 字节）", code=EXIT_PARSE
            )
        return _check_cell_bytes(value.decode("utf-8", errors="replace"))
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (datetime, date)):
        return _check_cell_bytes(value.isoformat())
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        text = str(int(value)) if value.is_integer() else str(value)
        return _check_cell_bytes(text)
    return _check_cell_bytes(str(value))


def _normalize_xlsx_headers(cells: Sequence[Any]) -> list[str]:
    """表头转标量文本并去空白；空表头命名为 col_<1-based>，重名追加 _2/_3 后缀。"""
    if len(cells) > XLSX_MAX_COLUMNS:
        raise FtwError(f"xlsx 列数超过上限（{XLSX_MAX_COLUMNS} 列）", code=EXIT_PARSE)
    used: set[str] = set()
    headers: list[str] = []
    for index, cell in enumerate(cells, 1):
        raw = _coerce_xlsx_cell(cell).strip()
        base = raw if raw else f"col_{index}"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        headers.append(candidate)
    return headers


def _open_xlsx_workbook(path: Path) -> openpyxl.Workbook:
    try:
        return openpyxl.load_workbook(path, read_only=True, data_only=True)
    except (
        zipfile.BadZipFile,
        InvalidFileException,
        ET.ParseError,
        KeyError,
        ValueError,
        OSError,
    ) as exc:
        raise FtwError(f"{path.name} 无法作为 xlsx 工作簿读取：{exc}", code=EXIT_PARSE) from exc


def _inspect_xlsx_sheets(wb: openpyxl.Workbook) -> list[dict[str, Any]]:
    names = list(wb.sheetnames)
    if not names:
        raise FtwError("xlsx 工作簿不包含任何工作表", code=EXIT_PARSE)
    if len(names) > XLSX_MAX_SHEETS:
        raise FtwError(f"xlsx 工作表数量超过上限（{XLSX_MAX_SHEETS}）", code=EXIT_PARSE)
    sheets: list[dict[str, Any]] = []
    for name in names:
        ws = wb[name]
        if not hasattr(ws, "iter_rows"):
            sheets.append({"name": name, "estimated_rows": 0, "is_empty": True})
            continue
        non_empty_rows = 0
        for row_idx, values in enumerate(ws.iter_rows(values_only=True), 1):
            if row_idx > XLSX_MAX_ROWS:
                raise FtwError(
                    f"xlsx 工作表 {name!r} 行数超过上限（{XLSX_MAX_ROWS}）", code=EXIT_PARSE
                )
            if len(values) > XLSX_MAX_COLUMNS:
                raise FtwError(
                    f"xlsx 工作表 {name!r} 列数超过上限（{XLSX_MAX_COLUMNS}）", code=EXIT_PARSE
                )
            if any(_coerce_xlsx_cell(cell).strip() for cell in values):
                non_empty_rows += 1
        est = max(0, non_empty_rows - 1)
        sheets.append({"name": name, "estimated_rows": est, "is_empty": est == 0})
    return sheets


def _select_sheet_from_info(sheets: list[dict[str, Any]], sheet: str | None) -> str:
    names = [str(item["name"]) for item in sheets]
    if sheet is not None:
        if sheet not in names:
            raise FtwError(
                f"工作表不存在：{sheet!r}（可选：{', '.join(names)}）",
                code=EXIT_PARSE,
            )
        return sheet
    for item in sheets:
        if not item["is_empty"]:
            return str(item["name"])
    return names[0]


def resolve_xlsx_sheet(path: Path, sheet: str | None = None) -> str:
    """安全预检并解析实际导入的 xlsx 工作表名（未指定时选首个非空 Sheet）。"""
    if not path.is_file():
        raise FtwError(f"数据源不存在：{path}", code=EXIT_SOURCE)
    _validate_xlsx_archive(path)
    wb = _open_xlsx_workbook(path)
    try:
        names = list(wb.sheetnames)
        if not names:
            raise FtwError("xlsx 工作簿不包含任何工作表", code=EXIT_PARSE)
        if len(names) > XLSX_MAX_SHEETS:
            raise FtwError(f"xlsx 工作表数量超过上限（{XLSX_MAX_SHEETS}）", code=EXIT_PARSE)
        if sheet is not None:
            if sheet not in names:
                raise FtwError(
                    f"工作表不存在：{sheet!r}（可选：{', '.join(names)}）",
                    code=EXIT_PARSE,
                )
            return sheet
        return _select_sheet_from_info(_inspect_xlsx_sheets(wb), None)
    finally:
        wb.close()


def _iter_worksheet_rows(
    ws: Any, target: str
) -> tuple[list[str], Iterator[tuple[int, dict[str, Any]]]]:
    if not hasattr(ws, "iter_rows"):
        raise FtwError(f"工作表不是数据表：{target!r}", code=EXIT_PARSE)
    row_iter = enumerate(ws.iter_rows(values_only=True), 1)
    headers: list[str] | None = None
    for excel_row, values in row_iter:
        if excel_row > XLSX_MAX_ROWS:
            raise FtwError(
                f"xlsx 工作表 {target!r} 行数超过上限（{XLSX_MAX_ROWS}）", code=EXIT_PARSE
            )
        if len(values) > XLSX_MAX_COLUMNS:
            raise FtwError(
                f"xlsx 工作表 {target!r} 列数超过上限（{XLSX_MAX_COLUMNS}）", code=EXIT_PARSE
            )
        coerced = [_coerce_xlsx_cell(cell) for cell in values]
        if any(cell.strip() for cell in coerced):
            headers = _normalize_xlsx_headers(coerced)
            break
    if headers is None:
        return [], iter(())
    resolved_headers = headers

    def _gen() -> Iterator[tuple[int, dict[str, Any]]]:
        for excel_row, values in row_iter:
            if excel_row > XLSX_MAX_ROWS:
                raise FtwError(
                    f"xlsx 工作表 {target!r} 行数超过上限（{XLSX_MAX_ROWS}）", code=EXIT_PARSE
                )
            if len(values) > XLSX_MAX_COLUMNS:
                raise FtwError(
                    f"xlsx 工作表 {target!r} 列数超过上限（{XLSX_MAX_COLUMNS}）", code=EXIT_PARSE
                )
            coerced = [_coerce_xlsx_cell(cell) for cell in values]
            if not any(cell.strip() for cell in coerced):
                continue
            yield excel_row, {
                header: coerced[idx] if idx < len(coerced) else ""
                for idx, header in enumerate(resolved_headers)
            }

    return resolved_headers, _gen()


def _iter_xlsx_rows(path: Path, sheet: str | None) -> Iterator[tuple[int, dict[str, Any]]]:
    """流式读取指定 Sheet，产出真实 1-based Excel 行号与字典行（跳过全空行）。"""
    _validate_xlsx_archive(path)
    wb = _open_xlsx_workbook(path)
    try:
        target = _select_sheet_from_info(_inspect_xlsx_sheets(wb), sheet)
        _headers, rows = _iter_worksheet_rows(wb[target], target)
        yield from rows
    finally:
        wb.close()


def _sample_xlsx(
    path: Path, max_rows: int, *, sheet: str | None = None
) -> tuple[list[str], list[dict[str, Any]], list[str], list[dict[str, Any]], str, int]:
    """采样 xlsx 指定 Sheet 预览行，并返回全部工作表元信息与预估数据行数。"""
    _validate_xlsx_archive(path)
    wb = _open_xlsx_workbook(path)
    try:
        sheets = _inspect_xlsx_sheets(wb)
        selected = _select_sheet_from_info(sheets, sheet)
        warnings: list[str] = []
        if all(bool(item["is_empty"]) for item in sheets):
            warnings.append("所有工作表均为空，已默认选择首个工作表")
        headers, row_iter = _iter_worksheet_rows(wb[selected], selected)
        rows: list[dict[str, Any]] = []
        for _excel_row, row in row_iter:
            rows.append(row)
            if len(rows) >= max_rows:
                break
        est_rows = next(
            (int(item["estimated_rows"]) for item in sheets if item["name"] == selected), 0
        )
        return headers, rows, warnings, sheets, selected, est_rows
    finally:
        wb.close()


def _build_xlsx_template() -> bytes:
    wb = openpyxl.Workbook()
    try:
        ws = wb.active
        if ws is not None:
            ws.title = "数据模板"
            ws.append(list(TEMPLATE_COLUMNS))
            for row in TEMPLATE_ROWS:
                ws.append(list(row))
        out = io.BytesIO()
        wb.save(out)
        return out.getvalue()
    finally:
        wb.close()


def build_template_bytes(fmt: str) -> tuple[bytes, str, str]:
    """动态生成标准中文客服数据模板（csv / jsonl / xlsx），零二进制入库。"""
    normalized = fmt.strip().lower()
    if normalized == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(TEMPLATE_COLUMNS)
        writer.writerows(TEMPLATE_ROWS)
        return buf.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8", "ftflow-template.csv"
    if normalized == "jsonl":
        lines = [
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": response},
                    ]
                },
                ensure_ascii=False,
            )
            for prompt, response, system in TEMPLATE_ROWS
        ]
        return (
            ("\n".join(lines) + "\n").encode("utf-8"),
            "application/x-ndjson; charset=utf-8",
            "ftflow-template.jsonl",
        )
    if normalized == "xlsx":
        return (
            _build_xlsx_template(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "ftflow-template.xlsx",
        )
    raise FtwError(
        f"不支持的模板格式：{fmt}",
        code=EXIT_PARSE,
        hint="可选格式：csv / jsonl / xlsx",
    )


def detect(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix == ".csv":
        return "csv"
    if suffix == ".xlsx":
        return "xlsx"
    raise FtwError(
        f"不认识的格式：{suffix or '无后缀'}",
        hint="用 --format jsonl|json|csv|xlsx 指定",
    )


def _resolve_format(path: Path, fmt: str | None) -> str:
    if fmt is None:
        return detect(path)
    normalized = fmt.strip().lower()
    if normalized not in SUPPORTED_FORMATS:
        raise FtwError(
            f"不支持的格式：{fmt}",
            code=EXIT_PARSE,
            hint="仅支持 jsonl / json / csv / xlsx",
        )
    return normalized


def _truncate_preview_value(value: Any, *, max_chars: int = PREVIEW_MAX_CELL_CHARS) -> Any:
    """递归截断预览单元格中的长文本与超大容器，保证前端展示安全。"""
    if isinstance(value, str):
        return value if len(value) <= max_chars else value[:max_chars] + "…"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        items = list(value.items())[:PREVIEW_MAX_NESTED_KEYS]
        return {str(k): _truncate_preview_value(v, max_chars=max_chars) for k, v in items}
    if isinstance(value, list):
        truncated = [
            _truncate_preview_value(item, max_chars=max_chars)
            for item in value[:PREVIEW_MAX_NESTED_ITEMS]
        ]
        if len(value) > PREVIEW_MAX_NESTED_ITEMS:
            truncated.append("…")
        return truncated
    rendered = str(value)
    return rendered if len(rendered) <= max_chars else rendered[:max_chars] + "…"


def _sample_csv(path: Path, max_rows: int) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    columns: list[str] = []
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    lines = (line for _, line in _iter_bounded_lines(path))
    reader = csv.DictReader(lines)
    try:
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise FtwError(f"{path.name} 没有表头", code=EXIT_PARSE)
        for field in fieldnames:
            if isinstance(field, str) and field and field not in seen:
                seen.add(field)
                columns.append(field)
        has_extra = False
        for row in reader:
            if None in row:
                has_extra = True
            rows.append({str(k): v for k, v in row.items() if k is not None})
            if len(rows) >= max_rows:
                break
        if has_extra:
            warnings.append("部分行的列数超出表头，多余列已忽略")
    except csv.Error as exc:
        raise FtwError(f"{path.name} CSV 解析失败：{exc}", code=EXIT_PARSE) from exc
    return columns, rows, warnings


def _sample_structured(
    path: Path, fmt: str, max_rows: int
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    columns: list[str] = []
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    iterator = _iter_jsonl(path) if fmt == "jsonl" else _iter_json(path)
    for row in iterator:
        for key in row:
            name = str(key)
            if name not in seen:
                seen.add(name)
                columns.append(name)
        rows.append(row)
        if len(rows) >= max_rows:
            break
    return columns, rows, []


def _match_alias_column(
    columns: list[str], aliases: tuple[str, ...], used: set[str]
) -> str | None:
    lower_map = {col.strip().lower(): col for col in columns if col not in used}
    for alias in aliases:
        if alias in columns and alias not in used:
            return alias
        matched = lower_map.get(alias.lower())
        if matched is not None:
            return matched
    return None


def _infer_preview_schema(
    columns: list[str], rows: list[dict[str, Any]]
) -> tuple[str, dict[str, str | None], list[str]]:
    """根据列名与采样行判断数据形态（chat/tabular）并推荐列映射。"""
    warnings: list[str] = []
    if not rows:
        warnings.append("文件没有可预览的数据行")
    is_chat = any(
        field in columns and any(isinstance(row.get(field), list) for row in rows)
        for field in CHAT_FIELDS
    )
    if is_chat:
        suggested: dict[str, str | None] = {"prompt": None, "response": None, "system": None}
        invalid = 0
        first_reason = ""
        for row in rows:
            try:
                normalize(row)
            except ValueError as exc:
                invalid += 1
                if not first_reason:
                    first_reason = str(exc)
        if invalid:
            warnings.append(f"采样中发现 {invalid} 行对话格式不完整（首条：{first_reason}）")
        return "chat", suggested, warnings

    used: set[str] = set()
    suggested = {}
    for role in ("prompt", "response", "system"):
        matched = _match_alias_column(columns, ALIASES[role], used)
        suggested[role] = matched
        if matched is not None:
            used.add(matched)
    if suggested["prompt"] is None and suggested["response"] is None:
        warnings.append("未能自动识别提问列（prompt）与回答列（response），请手动指定列映射")
    elif suggested["prompt"] is None:
        warnings.append("未能自动识别提问列（prompt），请手动指定列映射")
    elif suggested["response"] is None:
        warnings.append("未能自动识别回答列（response），请手动指定列映射")
    if (
        "instruction" in columns
        and "input" in columns
        and any(isinstance(r.get("input"), str) and r["input"].strip() for r in rows)
    ):
        warnings.append("检测到 instruction 与 input 两列；不指定列映射时默认会合并两列作为提问")
    return "tabular", suggested, warnings


def _sample_json_with_total(
    path: Path, max_rows: int
) -> tuple[list[str], list[dict[str, Any]], list[str], int]:
    columns: list[str] = []
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    total = 0
    for row in _iter_json(path):
        total += 1
        if len(rows) < max_rows:
            for key in row:
                name = str(key)
                if name not in seen:
                    seen.add(name)
                    columns.append(name)
            rows.append(row)
    return columns, rows, [], total


def _sample_upload_source(
    path: Path, resolved_fmt: str, max_rows: int, sheet: str | None
) -> tuple[list[str], list[dict[str, Any]], list[str], list[dict[str, Any]], str | None, int]:
    if resolved_fmt == "xlsx":
        return _sample_xlsx(path, max_rows, sheet=sheet)
    if resolved_fmt == "csv":
        _validate_text_stream(path, max_line_bytes=MAX_LINE_BYTES)
        columns, rows, warnings = _sample_csv(path, max_rows)
        est_rows = max(0, count_effective_rows(path, stop_at=READINESS_RECOMMENDED_ROWS + 1) - 1)
        return columns, rows, warnings, [], None, est_rows
    if resolved_fmt == "jsonl":
        _validate_text_stream(path, max_line_bytes=MAX_LINE_BYTES)
        columns, rows, warnings = _sample_structured(path, resolved_fmt, max_rows)
        return columns, rows, warnings, [], None, count_effective_rows(
            path, stop_at=READINESS_RECOMMENDED_ROWS
        )
    columns, rows, warnings, total_rows = _sample_json_with_total(path, max_rows)
    return columns, rows, warnings, [], None, total_rows


def preview_upload(
    path: Path,
    *,
    fmt: str | None = None,
    max_rows: int = PREVIEW_DEFAULT_MAX_ROWS,
    sheet: str | None = None,
) -> dict[str, Any]:
    """安全校验并预览上传的数据文件，返回列名、推荐映射与截断样例行（ADR-0022 / ADR-0026）。"""
    if not path.is_file():
        raise FtwError(f"数据源不存在：{path}", code=EXIT_SOURCE)
    if max_rows < 1 or max_rows > PREVIEW_MAX_ROWS_LIMIT:
        raise FtwError(
            f"预览行数必须在 1 到 {PREVIEW_MAX_ROWS_LIMIT} 之间：{max_rows}",
            code=EXIT_PARSE,
        )
    resolved_fmt = _resolve_format(path, fmt)
    columns, rows, sample_warnings, sheets, selected_sheet, est_rows = _sample_upload_source(
        path, resolved_fmt, max_rows, sheet
    )
    detected_format, suggested, schema_warnings = _infer_preview_schema(columns, rows)
    preview_rows = [
        {str(k): _truncate_preview_value(v) for k, v in row.items()} for row in rows
    ]
    warnings = list(dict.fromkeys([*sample_warnings, *schema_warnings]))
    return UploadPreview(
        format=resolved_fmt,
        detected_format=detected_format,
        size_bytes=path.stat().st_size,
        columns=columns,
        suggested_mapping=suggested,
        preview_rows=preview_rows,
        warnings=warnings,
        sample_count=len(preview_rows),
        sheets=sheets,
        selected_sheet=selected_sheet,
        readiness=assess_readiness(est_rows),
    ).to_dict()


def _write_yaml_atomic(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    os.replace(temp, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_sources_lock(project_dir: Path) -> list[dict[str, Any]]:
    """读 datasets/source/sources.lock；没有或坏掉都当空表。"""
    path = project_dir / SOURCE_DIR / LOCK_FILE
    if not path.is_file():
        return []
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return []
    if not isinstance(payload, dict):
        return []
    sources = payload.get("sources")
    if not isinstance(sources, list):
        return []
    return [item for item in sources if isinstance(item, dict)]


def write_sources_lock(project_dir: Path, entries: list[dict[str, Any]]) -> Path:
    """写 datasets/source/sources.lock：每个来源记 path/size/sha256/时间。

    同 id 覆盖、不同 id 保留；这是来源登记表的唯一写入口（US-DATA-001）。
    """
    merged: dict[str, dict[str, Any]] = {}
    for item in read_sources_lock(project_dir):
        merged[str(item.get("id", ""))] = item
    for entry in entries:
        merged[str(entry.get("id", ""))] = entry
    payload = {
        "version": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sources": list(merged.values()),
    }
    path = project_dir / SOURCE_DIR / LOCK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _next_version(base: Path) -> int:
    highest = 0
    for entry in base.glob(f"{SNAPSHOT_PREFIX}*"):
        suffix = entry.name[len(SNAPSHOT_PREFIX) :]
        if entry.is_dir() and suffix.isdigit():
            highest = max(highest, int(suffix))
    return highest + 1


def snapshot_raw(project_dir: Path) -> str | None:
    """覆盖前给现有 raw.jsonl 留版本快照：datasets/source/v<NNN>/raw.jsonl。

    旧数据不许凭空消失（AGENTS §2.3）。返回快照的工程内相对路径。
    """
    target = project_dir / SOURCE_DIR / TARGET
    if not target.is_file() or target.stat().st_size == 0:
        return None
    base = project_dir / SOURCE_DIR
    number = _next_version(base)
    folder = base / f"{SNAPSHOT_PREFIX}{number:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, folder / TARGET)
    return f"{SOURCE_DIR}/{folder.name}/{TARGET}"


def _find_registered(
    project_dir: Path,
    digest: str,
    mapping: dict[str, str] | None = None,
    *,
    sheet: str | None = None,
) -> dict[str, Any] | None:
    for item in read_sources_lock(project_dir):
        # 只认当前生效的 raw 条目；归档快照 raw_vNNN 与 collect 收集源都不能判重复。
        if item.get("id") != "raw" or item.get("kind") == "collected":
            continue
        if (
            item.get("sha256") == digest
            and item.get("mapping") == mapping
            and item.get("sheet") == sheet
        ):
            return item
    return None


def _register(project_dir: Path, entry: dict[str, Any], snapshot: str | None) -> None:
    """登记来源：旧 raw 改成快照 id，新条目占 raw。"""
    entries: list[dict[str, Any]] = []
    for old in read_sources_lock(project_dir):
        if old.get("id") != "raw":
            entries.append(old)
        elif snapshot:
            moved = dict(old)
            moved["id"] = f"raw_{Path(snapshot).parent.name}"
            moved["path"] = snapshot
            entries.append(moved)
    entries.append(entry)
    write_sources_lock(project_dir, entries)


def _set_raw_source(raw: dict[str, Any], relative_path: str) -> None:
    """把 data.sources 里 id=raw 的那条指向登记的路径。"""
    data = raw.get("data")
    if not isinstance(data, dict):
        return
    sources = data.get("sources")
    if not isinstance(sources, list):
        return
    for source in sources:
        if isinstance(source, dict) and source.get("id") == "raw":
            source["path"] = relative_path
            return


def write_project_sources(project_dir: Path, relative_path: str) -> bool:
    """把登记的来源写回 project.yaml 的 data.sources（原子替换，保持 Spec 合法）。"""
    manifest = project_dir / PROJECT_YAML
    if not manifest.is_file():
        return False
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return False
    data = raw.get("data")
    if not isinstance(data, dict):
        return False
    sources = data.get("sources")
    if not isinstance(sources, list):
        return False
    updated: list[Any] = []
    found = False
    for source in sources:
        if isinstance(source, dict) and source.get("id") == "raw":
            updated.append({**source, "path": relative_path})
            found = True
        else:
            updated.append(source)
    if not found:
        updated.insert(0, {"id": "raw", "type": "local", "path": relative_path})
    raw["data"]["sources"] = updated
    _write_yaml_atomic(manifest, raw)
    return True


def _duplicate_report(
    source: Path, known: dict[str, Any], *, origin: str | None = None
) -> dict[str, Any]:
    """同一文件已登记：不重复拷贝，只报历史副本在哪。"""
    source_label = origin if origin is not None else str(source)
    rows = int(known.get("rows", 0))
    report: dict[str, Any] = {
        "source": source_label,
        "format": known.get("format", ""),
        "target": known.get("path", f"{SOURCE_DIR}/{TARGET}"),
        "rows": rows,
        "rejected": 0,
        "rejected_samples": [],
        "sha256": known.get("sha256", ""),
        "source_sha256": known.get("sha256", ""),
        "snapshot": None,
        "sources_lock": f"{SOURCE_DIR}/{LOCK_FILE}",
        "status": "duplicate",
        "readiness": assess_readiness(rows),
        "message": "已登记，哈希一致，未重复拷贝",
        "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if known.get("sheet") is not None:
        report["sheet"] = known["sheet"]
    return report


def _truncate_rejected_raw(row: dict[str, Any]) -> str:
    try:
        rendered = json.dumps(row, ensure_ascii=False)
    except (TypeError, ValueError):
        rendered = str(row)
    if len(rendered) <= REJECTED_RAW_PREVIEW_CHARS:
        return rendered
    return rendered[:REJECTED_RAW_PREVIEW_CHARS] + "…"


def _stream_numbered_import_rows(
    rows: Iterator[tuple[int, dict[str, Any]]],
    temp: Path,
    *,
    mapping: dict[str, str] | None,
) -> tuple[int, int, list[dict[str, Any]], str]:
    """按真实 1-based 行号流式转换并写入临时文件，坏行附截断原文预览。"""
    good_count = 0
    rejected_count = 0
    rejected_samples: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    with temp.open("w", encoding="utf-8") as handle:
        for line_number, row in rows:
            try:
                normalized = normalize(row, mapping=mapping)
            except ValueError as exc:
                rejected_count += 1
                if len(rejected_samples) < REJECTED_SAMPLE_LIMIT:
                    rejected_samples.append(
                        {
                            "line": line_number,
                            "reason": str(exc),
                            "raw": _truncate_rejected_raw(row),
                        }
                    )
                continue
            line = json.dumps(normalized, ensure_ascii=False) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
            good_count += 1
    return good_count, rejected_count, rejected_samples, digest.hexdigest()


@dataclass(frozen=True)
class _ImportMeta:
    source: Path
    source_label: str
    resolved_fmt: str
    source_digest: str
    digest_hex: str
    good_count: int
    rejected_count: int
    rejected_samples: list[dict[str, Any]]
    snapshot: str | None
    clean_mapping: dict[str, str] | None
    sheet: str | None = None


def _finalize_import(project_dir: Path, target: Path, meta: _ImportMeta) -> dict[str, Any]:
    """登记来源、更新 project.yaml 并写回导入报告。"""
    entry: dict[str, Any] = {
        "id": "raw",
        "type": "local",
        "path": f"{SOURCE_DIR}/{TARGET}",
        "origin": meta.source_label,
        "format": meta.resolved_fmt,
        "size": meta.source.stat().st_size,
        "sha256": meta.source_digest,
        "rows": meta.good_count,
        "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if meta.clean_mapping is not None:
        entry["mapping"] = meta.clean_mapping
    if meta.sheet is not None:
        entry["sheet"] = meta.sheet
    _register(project_dir, entry, meta.snapshot)
    write_project_sources(project_dir, f"{SOURCE_DIR}/{TARGET}")
    report: dict[str, Any] = {
        "source": meta.source_label,
        "format": meta.resolved_fmt,
        "target": f"{SOURCE_DIR}/{TARGET}",
        "rows": meta.good_count,
        "rejected": meta.rejected_count,
        "rejected_samples": meta.rejected_samples,
        "sha256": meta.digest_hex,
        "source_sha256": meta.source_digest,
        "snapshot": meta.snapshot,
        "sources_lock": f"{SOURCE_DIR}/{LOCK_FILE}",
        "status": "imported",
        "readiness": assess_readiness(meta.good_count),
        "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if meta.clean_mapping is not None:
        report["mapping"] = meta.clean_mapping
    if meta.sheet is not None:
        report["sheet"] = meta.sheet
    (target.parent / REPORT).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _write_imported_raw(
    project_dir: Path,
    source: Path,
    resolved_fmt: str,
    options: ImportOptions,
) -> tuple[Path, int, int, list[dict[str, Any]], str, str | None]:
    clean_mapping = dict(options.mapping) if options.mapping is not None else None
    if resolved_fmt == "xlsx":
        numbered = _iter_xlsx_rows(source, options.sheet)
    else:
        raw_rows = {"jsonl": _iter_jsonl, "json": _iter_json, "csv": _iter_csv}[resolved_fmt](
            source
        )
        offset = 1 if resolved_fmt == "csv" else 0  # CSV 首行是表头
        numbered = ((number + offset, row) for number, row in enumerate(raw_rows, 1))
    target = project_dir / SOURCE_DIR / TARGET
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    try:
        good_count, rejected_count, rejected_samples, digest_hex = _stream_numbered_import_rows(
            numbered, temp, mapping=clean_mapping
        )
        if good_count == 0:
            temp.unlink(missing_ok=True)
            detail = rejected_samples[0]["reason"] if rejected_samples else ""
            hint = (
                f"检查列映射 {clean_mapping} 是否与数据列名一致"
                if clean_mapping
                else "检查 prompt/response 字段或 messages 角色"
            )
            message = f"没有可导入的行：{rejected_count} 行被拒"
            if detail:
                message = f"{message}（首条原因：{detail}）"
            raise FtwError(message, code=EXIT_PARSE, hint=hint)
        snapshot = snapshot_raw(project_dir)
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return target, good_count, rejected_count, rejected_samples, digest_hex, snapshot


def run_import(
    project_dir: Path,
    source: Path,
    fmt: str | None = None,
    *,
    options: ImportOptions | None = None,
) -> dict[str, Any]:
    """导入外部数据到 datasets/source/raw.jsonl，并登记来源。

    覆盖前先给旧数据留快照；同一文件同映射同 Sheet 再导一次不重复拷贝（US-DATA-001）。
    支持可选列映射、逻辑来源标识与 Excel Sheet（经 ImportOptions 传入，ADR-0026）。
    """
    if not source.is_file():
        raise FtwError(f"数据源不存在：{source}", code=EXIT_SOURCE)
    opt = options or ImportOptions()
    clean_mapping = _validate_column_mapping(opt.mapping) if opt.mapping is not None else None
    resolved_fmt = _resolve_format(source, fmt)
    effective_sheet = resolve_xlsx_sheet(source, opt.sheet) if resolved_fmt == "xlsx" else None
    source_digest = _sha256_file(source)
    known = _find_registered(
        project_dir, source_digest, mapping=clean_mapping, sheet=effective_sheet
    )
    if known is not None:
        return _duplicate_report(source, known, origin=opt.origin)
    write_opts = ImportOptions(mapping=clean_mapping, origin=opt.origin, sheet=effective_sheet)
    target, good_count, rejected_count, rejected_samples, digest_hex, snapshot = (
        _write_imported_raw(project_dir, source, resolved_fmt, write_opts)
    )
    meta = _ImportMeta(
        source=source,
        source_label=opt.origin if opt.origin is not None else str(source),
        resolved_fmt=resolved_fmt,
        source_digest=source_digest,
        digest_hex=digest_hex,
        good_count=good_count,
        rejected_count=rejected_count,
        rejected_samples=rejected_samples,
        snapshot=snapshot,
        clean_mapping=clean_mapping,
        sheet=effective_sheet,
    )
    return _finalize_import(project_dir, target, meta)


def _search(text: str, keys: tuple[str, ...]) -> str | None:
    """在脚本文本里找 key=value 或 --key value 形式的值。

    键名忽略大小写（MODEL_ID 与 model_id 都是常见写法），但取值必须是字面量：
    形如 $VAR 的引用不算解析出来，宁可留默认值也不猜。
    """
    for key in keys:
        pattern = (
            rf"(?:--{re.escape(key)}[=\s]+|(?:^|\s){re.escape(key)}\s*[=:]\s*)"
            r"[\"']?([^\s\"'#]+)"
        )
        for match in re.finditer(pattern, text, re.MULTILINE | re.IGNORECASE):
            value = match.group(1)
            if value.startswith("$"):
                continue
            return value
    return None


def _as_number(value: str) -> Any:
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_script(script_path: Path) -> tuple[dict[str, Any], list[str]]:
    """尽力解析脚本里的模型、数据路径与超参；解析不到的留空，不瞎猜。

    返回 (解析到的字段, 没解析到的字段名)。
    """
    text = script_path.read_text(encoding="utf-8", errors="replace")
    model = _search(text, MODEL_KEYS)
    data_path = _search(text, DATA_KEYS)
    hyperparameters: dict[str, Any] = {}
    backend_options: dict[str, Any] = {}
    for target, keys in HYPER_KEYS.items():
        found = _search(text, keys)
        if found is not None:
            hyperparameters[target] = _as_number(found)
    for target, keys in BACKEND_KEYS.items():
        found = _search(text, keys)
        if found is not None:
            backend_options[target] = _as_number(found)
    detected: dict[str, Any] = {}
    if model:
        detected["model"] = model
    if data_path:
        detected["data_path"] = data_path
    if hyperparameters:
        detected["hyperparameters"] = hyperparameters
    if backend_options:
        detected["backend_options"] = backend_options
    missing: list[str] = []
    if model is None:
        missing.append("model")
    if data_path is None:
        missing.append("data_path")
    missing += [f"hyperparameters.{key}" for key in HYPER_KEYS if key not in hyperparameters]
    missing += [f"backend_options.{key}" for key in BACKEND_KEYS if key not in backend_options]
    return detected, missing


def _env_names(script_path: Path) -> list[str]:
    """脚本用到的环境变量名（只有名字，没有值）。"""
    text = script_path.read_text(encoding="utf-8", errors="replace")
    names: set[str] = set()
    for match in ENV_USE.finditer(text):
        names.add(match.group(1) or match.group(2))
    for match in ENV_ASSIGN.finditer(text):
        name = match.group(1)
        if name.isupper():
            names.add(name)
    return sorted(names)


def _write_env_example(project_dir: Path, names: list[str]) -> Path:
    """写 .env.example：只列变量名，绝不写真实值（AGENTS §2.1 #1）。"""
    lines = [
        "# 由 ftflow import --from 生成：这里只有变量名，没有真实值。",
        "# 复制成 .env 再填值；.env 不要提交（AGENTS §2.1 #1）。",
    ]
    lines += [f"{name}=" for name in names]
    path = project_dir / ENV_EXAMPLE
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _map_data_path(project_dir: Path, value: str) -> str | None:
    """脚本里的数据路径只有落在工程内且存在时才写进 Spec（绝对路径会被 verify 判越界）。"""
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None
    if not (project_dir / candidate).exists():
        return None
    return candidate.as_posix()


def _apply_detected(raw: dict[str, Any], detected: dict[str, Any], project_dir: Path) -> None:
    """把解析到的模型/数据/超参写进 Spec；没解析到的字段保持原样。"""
    model = detected.get("model")
    if model:
        spec_model = raw.get("model")
        if isinstance(spec_model, dict):
            spec_model["id"] = model
    training = raw.get("training")
    if isinstance(training, dict):
        hyperparameters = training.get("hyperparameters")
        if not isinstance(hyperparameters, dict):
            hyperparameters = {}
            training["hyperparameters"] = hyperparameters
        hyperparameters.update(detected.get("hyperparameters") or {})
        options = training.get("backend_options")
        if not isinstance(options, dict):
            options = {}
            training["backend_options"] = options
        options.update(detected.get("backend_options") or {})
    data_path = detected.get("data_path")
    if data_path:
        mapped = _map_data_path(project_dir, data_path)
        if mapped:
            _set_raw_source(raw, mapped)


def _ensure_skeleton(project_dir: Path) -> None:
    """工程不存在就按目录契约建一个：复用 workspace 的生成流程，产物与 ftflow new 一致。"""
    if (project_dir / PROJECT_YAML).is_file():
        return
    if project_dir.parent.name != "projects":
        raise FtwError(
            f"包装工程要放在 <workspace>/projects/<name>：{project_dir}",
            hint="先 ftflow init，再 ftflow import <name> --from ./train.sh",
        )
    workspace.new_project(project_dir.parent.parent, project_dir.name, goal=None, model=None)


def _validated_script_name(script_file: Path) -> str:
    """脚本名进包装器模板前先校验：含引号等字符会拼出语法坏的 train.py（EXIT_SOURCE=4）。"""
    name = script_file.name
    if not SCRIPT_NAME_RE.fullmatch(name):
        raise FtwError(
            f"脚本名不安全：{name!r}",
            code=EXIT_SOURCE,
            hint="脚本名只允许字母、数字、点、下划线与连字符；改名后再 ftflow import --from",
        )
    return name


def wrap_script(
    project_dir: Path, script_path: Path | str, script: Path | None = None
) -> dict[str, Any]:
    """把已有训练脚本接进工程（US-IMPORT-001）。

    两种调用都支持：
    - wrap_script(project_dir, script_path)   —— 直接给工程目录
    - wrap_script(root, name, script_path)    —— 给 workspace 根与工程名

    原脚本一字不改：复制进 train/ 并核对前后哈希；工程内的 train/train.py
    只是转发器。解析出的模型/数据/超参写进 project.yaml，解析不到就留默认值。
    """
    if script is not None:
        project_dir = Path(project_dir) / "projects" / str(script_path)
        script_file = Path(script)
    else:
        script_file = Path(script_path)
    if not script_file.is_file():
        raise FtwError(f"脚本不存在：{script_file}", code=EXIT_SOURCE)
    # 坏名字在建工程之前就拒绝：不留半个骨架，也不产生语法坏的包装器。
    _validated_script_name(script_file)
    before = _sha256_file(script_file)
    _ensure_skeleton(project_dir)
    manifest = project_dir / PROJECT_YAML
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise FtwError(f"project.yaml 不是映射：{manifest}", code=EXIT_PARSE)
    detected, missing = parse_script(script_file)
    _apply_detected(raw, detected, project_dir)
    errors = validate_mapping(raw)
    if errors:
        raise FtwError(
            f"包装后的 project.yaml 校验失败：{errors[0]}",
            hint="检查从脚本解析出的字段，或手工改 project.yaml",
        )
    _write_yaml_atomic(manifest, raw)

    target = project_dir / "train" / f"original_{script_file.name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(script_file, target)
    after = _sha256_file(script_file)
    if before != after:
        raise FtwError("原脚本哈希发生变化，已中止包装", code=EXIT_RUNTIME)

    # 校验已保证名字安全；repr() 是双保险，保证插入的一定是合法 Python 字面量。
    (project_dir / "train" / "train.py").write_text(
        WRAPPER_TEMPLATE.replace("__SCRIPT_NAME__", repr(target.name)), encoding="utf-8"
    )
    env_names = _env_names(script_file)
    _write_env_example(project_dir, env_names)
    meta = {
        "project": str(project_dir),
        "script": str(target.relative_to(project_dir)),
        "origin": str(script_file),
        "sha256": before,
        "original_sha256": before,
        "wrapper": "train/train.py",
        "env_example": ENV_EXAMPLE,
        "detected": detected,
        "not_detected": missing,
        "env_names": env_names,
        "wrapped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (project_dir / WRAPPER_META).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta
