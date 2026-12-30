"""数据导入格式解析、流式安全校验、XLSX 工作表读取与模板生成叶模块。

约束：
- 严格无环：本模块不得反向 import `importer.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
"""

from __future__ import annotations

import codecs
import csv
import io
import json
import math
import zipfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import openpyxl
from openpyxl.utils.exceptions import InvalidFileException

from ftflow.core.errors import EXIT_PARSE, EXIT_SOURCE, FtwError
from ftflow.core.xlsx_guard import (
    XLSX_MAX_CELL_BYTES as XLSX_MAX_CELL_BYTES,
)
from ftflow.core.xlsx_guard import (
    check_cell_bytes,
    validate_xlsx_archive,
)

READ_CHUNK_BYTES = 64 * 1024
MAX_LINE_BYTES = 1024 * 1024
MAX_JSON_FILE_BYTES = 100 * 1024 * 1024
MAX_JSON_DEPTH = 32
XLSX_MAX_SHEETS = 50
XLSX_MAX_COLUMNS = 128
XLSX_MAX_ROWS = 200_000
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


@dataclass(frozen=True)
class XlsxLimits:
    """XLSX 结构上限参数对象（便于上层门面透传可测试阈值）。"""

    max_sheets: int = XLSX_MAX_SHEETS
    max_columns: int = XLSX_MAX_COLUMNS
    max_rows: int = XLSX_MAX_ROWS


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


def _validate_xlsx_archive(path: Path) -> None:
    """在交给 openpyxl 打开前，委托 core.xlsx_guard 流式校验容器与 XML/XXE。"""
    validate_xlsx_archive(path)


def _check_cell_bytes(text: str) -> str:
    return check_cell_bytes(text, max_bytes=XLSX_MAX_CELL_BYTES, error_code=EXIT_PARSE)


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


def _normalize_xlsx_headers(
    cells: Sequence[Any], *, max_columns: int = XLSX_MAX_COLUMNS
) -> list[str]:
    """表头转标量文本并去空白；空表头命名为 col_<1-based>，重名追加 _2/_3 后缀。"""
    if len(cells) > max_columns:
        raise FtwError(f"xlsx 列数超过上限（{max_columns} 列）", code=EXIT_PARSE)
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


def _inspect_xlsx_sheets(
    wb: openpyxl.Workbook, *, limits: XlsxLimits | None = None
) -> list[dict[str, Any]]:
    eff = limits or XlsxLimits()
    names = list(wb.sheetnames)
    if not names:
        raise FtwError("xlsx 工作簿不包含任何工作表", code=EXIT_PARSE)
    if len(names) > eff.max_sheets:
        raise FtwError(f"xlsx 工作表数量超过上限（{eff.max_sheets}）", code=EXIT_PARSE)
    sheets: list[dict[str, Any]] = []
    for name in names:
        ws = wb[name]
        if not hasattr(ws, "iter_rows"):
            sheets.append({"name": name, "estimated_rows": 0, "is_empty": True})
            continue
        non_empty_rows = 0
        for row_idx, values in enumerate(ws.iter_rows(values_only=True), 1):
            if row_idx > eff.max_rows:
                raise FtwError(
                    f"xlsx 工作表 {name!r} 行数超过上限（{eff.max_rows}）", code=EXIT_PARSE
                )
            if len(values) > eff.max_columns:
                raise FtwError(
                    f"xlsx 工作表 {name!r} 列数超过上限（{eff.max_columns}）", code=EXIT_PARSE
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


def resolve_xlsx_sheet(
    path: Path,
    sheet: str | None = None,
    *,
    limits: XlsxLimits | None = None,
    validate_archive: Callable[[Path], None] | None = None,
) -> str:
    """安全预检并解析实际导入的 xlsx 工作表名（未指定时选首个非空 Sheet）。"""
    if not path.is_file():
        raise FtwError(f"数据源不存在：{path}", code=EXIT_SOURCE)
    eff = limits or XlsxLimits()
    validator = validate_archive if validate_archive is not None else _validate_xlsx_archive
    validator(path)
    wb = _open_xlsx_workbook(path)
    try:
        names = list(wb.sheetnames)
        if not names:
            raise FtwError("xlsx 工作簿不包含任何工作表", code=EXIT_PARSE)
        if len(names) > eff.max_sheets:
            raise FtwError(f"xlsx 工作表数量超过上限（{eff.max_sheets}）", code=EXIT_PARSE)
        if sheet is not None:
            if sheet not in names:
                raise FtwError(
                    f"工作表不存在：{sheet!r}（可选：{', '.join(names)}）",
                    code=EXIT_PARSE,
                )
            return sheet
        return _select_sheet_from_info(_inspect_xlsx_sheets(wb, limits=eff), None)
    finally:
        wb.close()


def _iter_worksheet_rows(
    ws: Any, target: str, *, limits: XlsxLimits | None = None
) -> tuple[list[str], Iterator[tuple[int, dict[str, Any]]]]:
    if not hasattr(ws, "iter_rows"):
        raise FtwError(f"工作表不是数据表：{target!r}", code=EXIT_PARSE)
    eff = limits or XlsxLimits()
    row_iter = enumerate(ws.iter_rows(values_only=True), 1)
    headers: list[str] | None = None
    for excel_row, values in row_iter:
        if excel_row > eff.max_rows:
            raise FtwError(
                f"xlsx 工作表 {target!r} 行数超过上限（{eff.max_rows}）", code=EXIT_PARSE
            )
        if len(values) > eff.max_columns:
            raise FtwError(
                f"xlsx 工作表 {target!r} 列数超过上限（{eff.max_columns}）", code=EXIT_PARSE
            )
        coerced = [_coerce_xlsx_cell(cell) for cell in values]
        if any(cell.strip() for cell in coerced):
            headers = _normalize_xlsx_headers(coerced, max_columns=eff.max_columns)
            break
    if headers is None:
        return [], iter(())
    resolved_headers = headers

    def _gen() -> Iterator[tuple[int, dict[str, Any]]]:
        for excel_row, values in row_iter:
            if excel_row > eff.max_rows:
                raise FtwError(
                    f"xlsx 工作表 {target!r} 行数超过上限（{eff.max_rows}）", code=EXIT_PARSE
                )
            if len(values) > eff.max_columns:
                raise FtwError(
                    f"xlsx 工作表 {target!r} 列数超过上限（{eff.max_columns}）", code=EXIT_PARSE
                )
            coerced = [_coerce_xlsx_cell(cell) for cell in values]
            if not any(cell.strip() for cell in coerced):
                continue
            yield excel_row, {
                header: coerced[idx] if idx < len(coerced) else ""
                for idx, header in enumerate(resolved_headers)
            }

    return resolved_headers, _gen()


def _iter_xlsx_rows(
    path: Path,
    sheet: str | None,
    *,
    limits: XlsxLimits | None = None,
    validate_archive: Callable[[Path], None] | None = None,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """流式读取指定 Sheet，产出真实 1-based Excel 行号与字典行（跳过全空行）。"""
    eff = limits or XlsxLimits()
    validator = validate_archive if validate_archive is not None else _validate_xlsx_archive
    validator(path)
    wb = _open_xlsx_workbook(path)
    try:
        target = _select_sheet_from_info(_inspect_xlsx_sheets(wb, limits=eff), sheet)
        _headers, rows = _iter_worksheet_rows(wb[target], target, limits=eff)
        yield from rows
    finally:
        wb.close()


def _sample_xlsx(
    path: Path,
    max_rows: int,
    *,
    sheet: str | None = None,
    limits: XlsxLimits | None = None,
    validate_archive: Callable[[Path], None] | None = None,
) -> tuple[list[str], list[dict[str, Any]], list[str], list[dict[str, Any]], str, int]:
    """采样 xlsx 指定 Sheet 预览行，并返回全部工作表元信息与预估数据行数。"""
    eff = limits or XlsxLimits()
    validator = validate_archive if validate_archive is not None else _validate_xlsx_archive
    validator(path)
    wb = _open_xlsx_workbook(path)
    try:
        sheets = _inspect_xlsx_sheets(wb, limits=eff)
        selected = _select_sheet_from_info(sheets, sheet)
        warnings: list[str] = []
        if all(bool(item["is_empty"]) for item in sheets):
            warnings.append("所有工作表均为空，已默认选择首个工作表")
        headers, row_iter = _iter_worksheet_rows(wb[selected], selected, limits=eff)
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
