"""导入：把外部数据登记进工程，或把已有训练脚本接进来。

- `run_import`：jsonl / json / csv → chat JSONL 落 `datasets/source/raw.jsonl`，
  写 `datasets/source/sources.lock`（路径、大小、sha256、时间）与版本快照，
  旧数据不覆盖就消失（AGENTS §2.3）。校验失败的行走报告、不静默丢弃。
  对应 US-DATA-001（登记来源）与 US-DATA-003（字段映射与转换）。
- `wrap_script`：把已有 `train.sh` 接进工程，原脚本一字不改（US-IMPORT-001）。
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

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
SUPPORTED_FORMATS = ("jsonl", "json", "csv")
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
class UploadPreview:
    """上传文件预览结果：供前端展示样例行与自动推荐列映射（ADR-0022）。"""

    format: str
    detected_format: str
    size_bytes: int
    columns: list[str]
    suggested_mapping: dict[str, str | None]
    preview_rows: list[dict[str, Any]]
    warnings: list[str]
    sample_count: int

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
        }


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
                        hint="请上传纯文本 UTF-8 格式的 .jsonl / .json / .csv 文件",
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


def detect(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix == ".csv":
        return "csv"
    raise FtwError(f"不认识的格式：{suffix or '无后缀'}", hint="用 --format jsonl|json|csv 指定")


def _resolve_format(path: Path, fmt: str | None) -> str:
    if fmt is None:
        return detect(path)
    normalized = fmt.strip().lower()
    if normalized not in SUPPORTED_FORMATS:
        raise FtwError(
            f"不支持的格式：{fmt}",
            code=EXIT_PARSE,
            hint="仅支持 jsonl / json / csv",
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


def preview_upload(
    path: Path, *, fmt: str | None = None, max_rows: int = PREVIEW_DEFAULT_MAX_ROWS
) -> dict[str, Any]:
    """安全校验并预览上传的数据文件，返回列名、推荐映射与截断样例行（ADR-0022）。"""
    if not path.is_file():
        raise FtwError(f"数据源不存在：{path}", code=EXIT_SOURCE)
    if max_rows < 1 or max_rows > PREVIEW_MAX_ROWS_LIMIT:
        raise FtwError(
            f"预览行数必须在 1 到 {PREVIEW_MAX_ROWS_LIMIT} 之间：{max_rows}",
            code=EXIT_PARSE,
        )
    resolved_fmt = _resolve_format(path, fmt)
    if resolved_fmt in ("jsonl", "csv"):
        _validate_text_stream(path, max_line_bytes=MAX_LINE_BYTES)
        if resolved_fmt == "csv":
            columns, rows, sample_warnings = _sample_csv(path, max_rows)
        else:
            columns, rows, sample_warnings = _sample_structured(path, resolved_fmt, max_rows)
    else:
        columns, rows, sample_warnings = _sample_structured(path, resolved_fmt, max_rows)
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
    project_dir: Path, digest: str, mapping: dict[str, str] | None = None
) -> dict[str, Any] | None:
    for item in read_sources_lock(project_dir):
        # kind=collected 是收集来的来源（Agent 的 collect），不是导入目标；
        # 拿它当「已导入」会让新文件永远进不了 raw.jsonl。
        if item.get("kind") == "collected":
            continue
        if item.get("sha256") == digest and item.get("mapping") == mapping:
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
    return {
        "source": source_label,
        "format": known.get("format", ""),
        "target": known.get("path", f"{SOURCE_DIR}/{TARGET}"),
        "rows": int(known.get("rows", 0)),
        "rejected": 0,
        "rejected_samples": [],
        "sha256": known.get("sha256", ""),
        "source_sha256": known.get("sha256", ""),
        "snapshot": None,
        "sources_lock": f"{SOURCE_DIR}/{LOCK_FILE}",
        "status": "duplicate",
        "message": "已登记，哈希一致，未重复拷贝",
        "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _stream_import_rows(
    rows: Iterator[dict[str, Any]],
    temp: Path,
    *,
    offset: int,
    mapping: dict[str, str] | None,
) -> tuple[int, int, list[dict[str, Any]], str]:
    """流式逐行转换并写入临时文件，返回 (成功数, 拒绝数, 坏行样例, 产物 sha256)。"""
    good_count = 0
    rejected_count = 0
    rejected_samples: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    with temp.open("w", encoding="utf-8") as handle:
        for number, row in enumerate(rows, 1):
            try:
                normalized = normalize(row, mapping=mapping)
            except ValueError as exc:
                rejected_count += 1
                if len(rejected_samples) < 20:
                    rejected_samples.append({"line": number + offset, "reason": str(exc)})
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
        "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if meta.clean_mapping is not None:
        report["mapping"] = meta.clean_mapping
    (target.parent / REPORT).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _write_imported_raw(
    project_dir: Path,
    source: Path,
    resolved_fmt: str,
    clean_mapping: dict[str, str] | None,
) -> tuple[Path, int, int, list[dict[str, Any]], str, str | None]:
    rows = {"jsonl": _iter_jsonl, "json": _iter_json, "csv": _iter_csv}[resolved_fmt](source)
    target = project_dir / SOURCE_DIR / TARGET
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    offset = 1 if resolved_fmt == "csv" else 0  # CSV 首行是表头
    try:
        good_count, rejected_count, rejected_samples, digest_hex = _stream_import_rows(
            rows, temp, offset=offset, mapping=clean_mapping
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
    mapping: Mapping[str, str] | None = None,
    origin: str | None = None,
) -> dict[str, Any]:
    """导入外部数据到 datasets/source/raw.jsonl，并登记来源。

    覆盖前先给旧数据留快照；同一文件再导一次不重复拷贝（US-DATA-001）。
    支持可选显式列映射 `mapping`（ADR-0022）与逻辑来源标识 `origin`（ADR-0025）。
    """
    if not source.is_file():
        raise FtwError(f"数据源不存在：{source}", code=EXIT_SOURCE)
    clean_mapping = _validate_column_mapping(mapping) if mapping is not None else None
    source_digest = _sha256_file(source)
    known = _find_registered(project_dir, source_digest, mapping=clean_mapping)
    if known is not None:
        return _duplicate_report(source, known, origin=origin)
    resolved_fmt = _resolve_format(source, fmt)
    target, good_count, rejected_count, rejected_samples, digest_hex, snapshot = (
        _write_imported_raw(project_dir, source, resolved_fmt, clean_mapping)
    )
    meta = _ImportMeta(
        source=source,
        source_label=origin if origin is not None else str(source),
        resolved_fmt=resolved_fmt,
        source_digest=source_digest,
        digest_hex=digest_hex,
        good_count=good_count,
        rejected_count=rejected_count,
        rejected_samples=rejected_samples,
        snapshot=snapshot,
        clean_mapping=clean_mapping,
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
