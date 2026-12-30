"""导入：把外部数据登记进工程。

- `run_import`：jsonl / json / csv / xlsx → chat JSONL 落 `datasets/source/raw.jsonl`，
  写 `datasets/source/sources.lock`（路径、大小、sha256、时间）与版本快照，
  旧数据不覆盖就消失（AGENTS §2.3）。校验失败的行走报告、不静默丢弃。
  对应 US-DATA-001（登记来源）、US-DATA-003（字段映射与转换）与 ADR-0026。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openpyxl as openpyxl
import yaml

from ftflow.core import _importer_formats as _formats
from ftflow.core._importer_formats import (
    MAX_JSON_DEPTH as MAX_JSON_DEPTH,
)
from ftflow.core._importer_formats import (
    MAX_JSON_FILE_BYTES as MAX_JSON_FILE_BYTES,
)
from ftflow.core._importer_formats import (
    MAX_LINE_BYTES as MAX_LINE_BYTES,
)
from ftflow.core._importer_formats import (
    READ_CHUNK_BYTES as READ_CHUNK_BYTES,
)
from ftflow.core._importer_formats import (
    TEMPLATE_COLUMNS as TEMPLATE_COLUMNS,
)
from ftflow.core._importer_formats import (
    TEMPLATE_ROWS as TEMPLATE_ROWS,
)
from ftflow.core._importer_formats import (
    XLSX_MAX_CELL_BYTES as XLSX_MAX_CELL_BYTES,
)
from ftflow.core._importer_formats import (
    XLSX_MAX_COLUMNS as XLSX_MAX_COLUMNS,
)
from ftflow.core._importer_formats import (
    XLSX_MAX_ROWS as XLSX_MAX_ROWS,
)
from ftflow.core._importer_formats import (
    XLSX_MAX_SHEETS as XLSX_MAX_SHEETS,
)
from ftflow.core._importer_formats import (
    _coerce_xlsx_cell as _coerce_xlsx_cell,
)
from ftflow.core._importer_formats import (
    _iter_bounded_lines as _iter_bounded_lines,
)
from ftflow.core._importer_formats import (
    _iter_csv as _iter_csv,
)
from ftflow.core._importer_formats import (
    _iter_json as _iter_json,
)
from ftflow.core._importer_formats import (
    _iter_jsonl as _iter_jsonl,
)
from ftflow.core._importer_formats import (
    _validate_text_stream as _validate_text_stream,
)
from ftflow.core._importer_formats import (
    build_template_bytes as build_template_bytes,
)
from ftflow.core.errors import EXIT_PARSE, EXIT_SOURCE, FtwError
from ftflow.core.fs import atomic_write_text, sha256_file

SOURCE_DIR = "datasets/source"
TARGET = "raw.jsonl"
REPORT = "import.json"
LOCK_FILE = "sources.lock"
SNAPSHOT_PREFIX = "v"
PROJECT_YAML = "project.yaml"
SUPPORTED_FORMATS = ("jsonl", "json", "csv", "xlsx")
MAPPING_KEYS = frozenset({"prompt", "response", "system"})
CHAT_FIELDS = ("messages", "conversations")
PREVIEW_DEFAULT_MAX_ROWS = 20
PREVIEW_MAX_ROWS_LIMIT = 200
PREVIEW_MAX_CELL_CHARS = 200
PREVIEW_MAX_NESTED_ITEMS = 20
PREVIEW_MAX_NESTED_KEYS = 50
READINESS_MIN_ROWS = 3
READINESS_RECOMMENDED_ROWS = 20
REJECTED_SAMPLE_LIMIT = 20
REJECTED_RAW_PREVIEW_CHARS = 200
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


def _validate_xlsx_archive(path: Path) -> None:
    """保留可 monkeypatch 的薄包装，实际容器与 XXE 校验委托 _importer_formats。"""
    _formats._validate_xlsx_archive(path)


def _xlsx_limits() -> _formats.XlsxLimits:
    return _formats.XlsxLimits(
        max_sheets=XLSX_MAX_SHEETS,
        max_columns=XLSX_MAX_COLUMNS,
        max_rows=XLSX_MAX_ROWS,
    )


def resolve_xlsx_sheet(path: Path, sheet: str | None = None) -> str:
    """安全预检并解析实际导入的 xlsx 工作表名（未指定时选首个非空 Sheet）。"""
    return _formats.resolve_xlsx_sheet(
        path,
        sheet,
        limits=_xlsx_limits(),
        validate_archive=_validate_xlsx_archive,
    )


def _iter_xlsx_rows(path: Path, sheet: str | None) -> Iterator[tuple[int, dict[str, Any]]]:
    """流式读取指定 Sheet，产出真实 1-based Excel 行号与字典行（跳过全空行）。"""
    yield from _formats._iter_xlsx_rows(
        path,
        sheet,
        limits=_xlsx_limits(),
        validate_archive=_validate_xlsx_archive,
    )


def _sample_xlsx(
    path: Path, max_rows: int, *, sheet: str | None = None
) -> tuple[list[str], list[dict[str, Any]], list[str], list[dict[str, Any]], str, int]:
    """采样 xlsx 指定 Sheet 预览行，并返回全部工作表元信息与预估数据行数。"""
    return _formats._sample_xlsx(
        path,
        max_rows,
        sheet=sheet,
        limits=_xlsx_limits(),
        validate_archive=_validate_xlsx_archive,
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
    atomic_write_text(path, yaml.safe_dump(payload, allow_unicode=True, sort_keys=False))


def _sha256_file(path: Path) -> str:
    return sha256_file(path, chunk_size=READ_CHUNK_BYTES)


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


