"""OOXML/XLSX 流式安全校验器（严格合并 importer 与 dataset_hub 全部防护规则）。"""

from __future__ import annotations

import codecs
import io
import posixpath
import re
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

from ftflow.core.errors import EXIT_PARSE, FtwError

READ_CHUNK_BYTES = 64 * 1024
XLSX_MAX_MEMBERS = 1000
XLSX_MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024
XLSX_MAX_MEMBER_BYTES = 100 * 1024 * 1024
XLSX_RATIO_FLOOR_BYTES = 4096
XLSX_MAX_COMPRESSION_RATIO = 100
XLSX_MAX_CELL_BYTES = 1024 * 1024
XLSX_MAX_META_BYTES = 2 * 1024 * 1024
XLSX_XML_PREFIX_BYTES = 256
XLSX_XML_OVERLAP_BYTES = 64
XLSX_BINARY_MAGIC_PREFIX_BYTES = 12
XLSX_FILE_TYPE_MASK = 0o170000
XLSX_SYMLINK_MODE = 0o120000
ASCII_CTRL_LIMIT = 0x20
ASCII_DEL = 0x7F

XLSX_CONTENT_TYPES_NAME = "[content_types].xml"
XLSX_WORKBOOK_NAME = "xl/workbook.xml"
XLSX_WORKBOOK_RELS_NAME = "xl/_rels/workbook.xml.rels"
XLSX_REL_ID_ATTR = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
XLSX_XML_EXTENSIONS = frozenset({".xml", ".rels"})
XLSX_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico", ".tif", ".tiff"}
)
XLSX_BINARY_MEDIA_EXTENSIONS = XLSX_IMAGE_EXTENSIONS | frozenset({".bin"})
XLSX_BINARY_PREFIX_SKIP = frozenset(b" \t\r\n\x00\xef\xbb\xbf\xff\xfe")
XLSX_WIDE_BOMS: tuple[bytes, ...] = (
    b"\xff\xfe\x00\x00",
    b"\x00\x00\xfe\xff",
    b"\xff\xfe",
    b"\xfe\xff",
)
XLSX_EBCDIC_XML_PREFIX = b"\x4c\x6f\xa7\x94"
XLSX_SUSPICIOUS_BINARY_PREFIXES: tuple[bytes, ...] = (
    *XLSX_WIDE_BOMS,
    XLSX_EBCDIC_XML_PREFIX,
    b"\x00\x00\x00<",
    b"<\x00\x00\x00",
    b"\x00<",
    b"<\x00",
)
XLSX_ASCII_XML_PREFIXES: tuple[bytes, ...] = (b"<?xml", b"<!doctype", b"<!entity")
XLSX_DTD_TOKENS: tuple[bytes, ...] = (
    b"<!doctype",
    b"<!entity",
    b"<\x00!\x00d\x00o\x00c\x00t\x00y\x00p\x00e",
    b"\x00<\x00!\x00d\x00o\x00c\x00t\x00y\x00p\x00e",
    b"<\x00!\x00e\x00n\x00t\x00i\x00t\x00y",
    b"\x00<\x00!\x00e\x00n\x00t\x00i\x00t\x00y",
    b"<\x00\x00\x00!\x00\x00\x00d\x00\x00\x00o\x00\x00\x00c\x00\x00\x00t\x00\x00\x00y\x00\x00\x00p\x00\x00\x00e",
    b"\x00\x00\x00<\x00\x00\x00!\x00\x00\x00d\x00\x00\x00o\x00\x00\x00c\x00\x00\x00t\x00\x00\x00y\x00\x00\x00p\x00\x00\x00e",
    b"<\x00\x00\x00!\x00\x00\x00e\x00\x00\x00n\x00\x00\x00t\x00\x00\x00i\x00\x00\x00t\x00\x00\x00y",
    b"\x00\x00\x00<\x00\x00\x00!\x00\x00\x00e\x00\x00\x00n\x00\x00\x00t\x00\x00\x00i\x00\x00\x00t\x00\x00\x00y",
)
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
XLSX_EXTERNAL_REL_TYPES = frozenset({"hyperlink"})
XLSX_EXTERNAL_SCHEMES: tuple[str, ...] = ("http://", "https://", "mailto:")
XLSX_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
XLSX_WIDE_ENCODING_RE = re.compile(
    rb'encoding\s*=\s*["\']?\s*(?:utf-?16|utf-?32|ucs-?[24])',
    re.IGNORECASE,
)
XLSX_ARCHIVE_ERRORS = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    RuntimeError,
    zlib.error,
    EOFError,
    OSError,
)


@dataclass(frozen=True)
class XlsxLimits:
    """XLSX 安全校验配额。"""

    max_members: int = XLSX_MAX_MEMBERS
    max_uncompressed_bytes: int = XLSX_MAX_UNCOMPRESSED_BYTES
    max_member_bytes: int = XLSX_MAX_MEMBER_BYTES
    ratio_floor_bytes: int = XLSX_RATIO_FLOOR_BYTES
    max_compression_ratio: int = XLSX_MAX_COMPRESSION_RATIO
    max_meta_bytes: int = XLSX_MAX_META_BYTES
    max_cell_bytes: int = XLSX_MAX_CELL_BYTES
    error_code: int = EXIT_PARSE


DEFAULT_XLSX_LIMITS = XlsxLimits()
PREVIEW_XLSX_LIMITS = XlsxLimits(
    max_members=256,
    max_uncompressed_bytes=16 * 1024 * 1024,
    max_member_bytes=16 * 1024 * 1024,
)


@dataclass
class _XmlScanState:
    prefix: bytearray
    byte_tail: bytes
    text_tail: str
    decoder: codecs.IncrementalDecoder
    header_checked: bool = False


@dataclass
class _BinaryScanState:
    ext: str
    prefix: bytearray
    byte_tail: bytes
    header_checked: bool = False
    magic_checked: bool = False
    saw_non_ws: bool = False


@dataclass
class _ArchiveState:
    archive_size: int
    limits: XlsxLimits
    total_bytes: int = 0
    has_content_types: bool = False
    workbook_xml: bytes | None = None
    workbook_rels: dict[str, tuple[str, str, str]] | None = None


def _fail(message: str, limits: XlsxLimits, *, hint: str | None = None) -> FtwError:
    return FtwError(message, code=limits.error_code, hint=hint)


def _check_dtd_bytes(name: str, chunk: bytes, byte_tail: bytes, limits: XlsxLimits) -> bytes:
    combined = (byte_tail + chunk).lower()
    if any(token in combined for token in XLSX_DTD_TOKENS):
        raise _fail(f"xlsx 包含不安全 XML 声明（DTD/实体）：{name}", limits)
    return combined[-XLSX_XML_OVERLAP_BYTES:]


def _reject_wide_xml_prefix(name: str, prefix: bytes, limits: XlsxLimits) -> None:
    if prefix.startswith(XLSX_WIDE_BOMS) or prefix.startswith(XLSX_EBCDIC_XML_PREFIX):
        raise _fail(f"不支持宽字节或 EBCDIC 编码的 xlsx XML 成员：{name}", limits)
    if b"\x00" in prefix or XLSX_WIDE_ENCODING_RE.search(prefix):
        raise _fail(f"不支持含空字节或宽字节声明的 xlsx XML 成员：{name}", limits)


def _check_xml_chunk(name: str, chunk: bytes, state: _XmlScanState, limits: XlsxLimits) -> None:
    if not state.header_checked:
        need = XLSX_XML_PREFIX_BYTES - len(state.prefix)
        if need > 0:
            state.prefix.extend(chunk[:need])
        _reject_wide_xml_prefix(name, bytes(state.prefix), limits)
        if len(state.prefix) >= XLSX_XML_PREFIX_BYTES:
            state.header_checked = True
    state.byte_tail = _check_dtd_bytes(name, chunk, state.byte_tail, limits)
    try:
        decoded = state.decoder.decode(chunk, final=False)
    except UnicodeDecodeError as exc:
        raise _fail(f"xlsx XML 成员不是合法 UTF-8：{name}（{exc.reason}）", limits) from exc
    combined_text = (state.text_tail + decoded).casefold()
    if "<!doctype" in combined_text or "<!entity" in combined_text:
        raise _fail(f"xlsx 包含不安全 XML 声明（DTD/实体）：{name}", limits)
    state.text_tail = combined_text[-XLSX_XML_OVERLAP_BYTES:]


def _flush_xml_state(name: str, state: _XmlScanState, limits: XlsxLimits) -> None:
    if not state.header_checked:
        _reject_wide_xml_prefix(name, bytes(state.prefix), limits)
    try:
        decoded = state.decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise _fail(f"xlsx XML 成员 UTF-8 结尾截断：{name}（{exc.reason}）", limits) from exc
    combined_text = (state.text_tail + decoded).casefold()
    if "<!doctype" in combined_text or "<!entity" in combined_text:
        raise _fail(f"xlsx 包含不安全 XML 声明（DTD/实体）：{name}", limits)


def _reject_binary_prefix(name: str, prefix: bytes, limits: XlsxLimits) -> None:
    if prefix.startswith(XLSX_WIDE_BOMS) or prefix.startswith(XLSX_EBCDIC_XML_PREFIX):
        raise _fail(f"xlsx 二进制成员含宽字节 BOM 或 EBCDIC 声明：{name}", limits)
    stripped = prefix[3:] if prefix.startswith(b"\xef\xbb\xbf") else prefix
    stripped = stripped.lstrip(b" \t\r\n")
    if stripped and (
        stripped.startswith(XLSX_SUSPICIOUS_BINARY_PREFIXES)
        or stripped.lower().startswith(XLSX_ASCII_XML_PREFIXES)
    ):
        raise _fail(f"xlsx 非 XML 成员含疑似 XML/宽字节前缀：{name}", limits)
    if XLSX_WIDE_ENCODING_RE.search(prefix):
        raise _fail(f"xlsx 非 XML 成员含宽字节编码声明：{name}", limits)


def _check_image_magic(
    name: str, ext: str, prefix: bytes, *, final: bool, limits: XlsxLimits
) -> bool:
    if ext == ".webp":
        if len(prefix) < XLSX_BINARY_MAGIC_PREFIX_BYTES:
            if final or (len(prefix) >= 4 and prefix[:4] != b"RIFF"):
                raise _fail(f"xlsx 图片文件头与扩展名不符：{name}", limits)
            return False
        if prefix[:4] != b"RIFF" or prefix[8:12] != b"WEBP":
            raise _fail(f"xlsx 图片文件头与扩展名不符：{name}", limits)
        return True
    magics = XLSX_IMAGE_MAGIC.get(ext)
    if magics is None:
        return True
    max_len = max(len(magic) for magic in magics)
    if len(prefix) < max_len:
        if final or not any(magic.startswith(prefix) for magic in magics):
            raise _fail(f"xlsx 图片文件头与扩展名不符：{name}", limits)
        return False
    if not any(prefix.startswith(magic) for magic in magics):
        raise _fail(f"xlsx 图片文件头与扩展名不符：{name}", limits)
    return True


def _check_binary_chunk(
    name: str, chunk: bytes, state: _BinaryScanState, limits: XlsxLimits
) -> None:
    if not state.header_checked:
        need = XLSX_XML_PREFIX_BYTES - len(state.prefix)
        if need > 0:
            state.prefix.extend(chunk[:need])
        prefix = bytes(state.prefix)
        _reject_binary_prefix(name, prefix, limits)
        if not state.magic_checked:
            state.magic_checked = _check_image_magic(
                name, state.ext, prefix[:XLSX_BINARY_MAGIC_PREFIX_BYTES], final=False, limits=limits
            )
        if len(state.prefix) >= XLSX_XML_PREFIX_BYTES:
            state.header_checked = True
    state.byte_tail = _check_dtd_bytes(name, chunk, state.byte_tail, limits)
    if not state.saw_non_ws:
        for byte in chunk:
            if byte in XLSX_BINARY_PREFIX_SKIP:
                continue
            state.saw_non_ws = True
            if byte == 0x3C:
                raise _fail(f"xlsx 二进制成员含 XML 起始标记：{name}", limits)
            break


def _flush_binary_state(name: str, state: _BinaryScanState, limits: XlsxLimits) -> None:
    prefix = bytes(state.prefix)
    if not state.header_checked:
        _reject_binary_prefix(name, prefix, limits)
    if not state.magic_checked:
        _check_image_magic(
            name, state.ext, prefix[:XLSX_BINARY_MAGIC_PREFIX_BYTES], final=True, limits=limits
        )


def _check_member_info(info: zipfile.ZipInfo, seen: set[str], limits: XlsxLimits) -> str:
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
        raise _fail(f"xlsx 包含非法成员路径：{name}", limits)
    norm_key = posixpath.normpath(name).casefold()
    if norm_key in seen:
        raise _fail(f"xlsx 包含重复成员名：{name}", limits)
    seen.add(norm_key)
    if info.flag_bits & 0x1:
        raise _fail(
            "不支持加密的 xlsx 文件",
            limits,
            hint="请先在表格软件中移除密码保护后再上传",
        )
    if ((info.external_attr >> 16) & XLSX_FILE_TYPE_MASK) == XLSX_SYMLINK_MODE:
        raise _fail(f"xlsx 包含符号链接成员：{name}", limits)
    base = norm_key.rsplit("/", 1)[-1]
    norm_parts = norm_key.split("/")
    if (
        ("vbaproject" in base and base.endswith(".bin"))
        or norm_parts[:2] == ["xl", "macrosheets"]
        or base.endswith(".xlm")
    ):
        raise _fail(
            f"不支持包含宏的 xlsx 文件：{name}",
            limits,
            hint="请另存为不含宏的标准 .xlsx 文件",
        )
    if info.file_size < 0 or info.file_size > limits.max_member_bytes:
        raise _fail(f"xlsx 成员声明体积超过上限：{name}", limits)
    return norm_key


def _check_stream_limits(
    name: str,
    member_bytes: int,
    total_bytes: int,
    ratio_denom: int,
    limits: XlsxLimits,
) -> None:
    if member_bytes > limits.max_member_bytes:
        raise _fail(f"xlsx 成员解压体积超过上限：{name}", limits)
    if total_bytes > limits.max_uncompressed_bytes:
        raise _fail("xlsx 解压总体积超过上限", limits)
    if (
        member_bytes > limits.ratio_floor_bytes
        and member_bytes > ratio_denom * limits.max_compression_ratio
    ):
        raise _fail(
            f"xlsx 成员压缩比异常（疑似炸弹）：{name}",
            limits,
            hint="请确认文件由正常表格软件导出",
        )


def _validate_content_types_xml(data: bytes, limits: XlsxLimits) -> None:
    try:
        ct_root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise _fail(f"xlsx [Content_Types].xml 解析失败：{exc}", limits) from exc
    for elem in ct_root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].casefold()
        content_type = elem.attrib.get("ContentType") or ""
        media = content_type.split(";", 1)[0].strip().casefold()
        if not (
            media.endswith("+xml")
            or media in ("application/xml", "text/xml")
            or media.startswith(("application/xml-", "text/xml-"))
        ):
            continue
        if tag == "override":
            part = (elem.attrib.get("PartName") or "").strip()
            part_clean = unquote(part.split("#", 1)[0].split("?", 1)[0]).strip().casefold()
            if (
                "#" in part_clean
                or "?" in part_clean
                or posixpath.splitext(part.casefold())[1] not in XLSX_XML_EXTENSIONS
                or posixpath.splitext(part_clean)[1] not in XLSX_XML_EXTENSIONS
            ):
                raise _fail(f"xlsx 不允许非 .xml/.rels 部件声明 XML 类型：{part}", limits)
        elif tag == "default":
            ext_raw = (elem.attrib.get("Extension") or "").strip().lstrip(".").casefold()
            ext = f".{ext_raw}" if ext_raw else ""
            if ext not in XLSX_XML_EXTENSIONS:
                raise _fail(f"xlsx 不允许非 .xml/.rels 扩展名声明 XML 类型：{ext_raw!r}", limits)


def _rels_base_dir(rels_path: str) -> str:
    rels_dir, _ = posixpath.split(rels_path)
    if rels_dir.casefold() == "_rels":
        return ""
    if rels_dir.casefold().endswith("/_rels"):
        return rels_dir[: -len("/_rels")]
    return rels_dir


def _resolve_rels_target(rels_path: str, raw_target: str, limits: XlsxLimits) -> str:
    cleaned = unquote(raw_target.split("#", 1)[0].split("?", 1)[0]).strip()
    parts_url = urlsplit(cleaned)
    if (
        not cleaned
        or "\x00" in cleaned
        or "\\" in cleaned
        or "#" in cleaned
        or "?" in cleaned
        or parts_url.scheme
        or parts_url.netloc
        or cleaned.startswith("//")
    ):
        raise _fail(f"xlsx 关系文件 {rels_path} 含非法目标：{raw_target!r}", limits)
    is_abs = cleaned.startswith("/")
    rel_part = cleaned[1:] if is_abs else cleaned
    if XLSX_DRIVE_PREFIX_RE.match(rel_part):
        raise _fail(f"xlsx 关系文件 {rels_path} 含非法目标：{raw_target!r}", limits)
    resolved = [] if is_abs else [p for p in _rels_base_dir(rels_path).split("/") if p]
    for seg in rel_part.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if not resolved:
                raise _fail(f"xlsx 关系文件 {rels_path} 目标越界：{raw_target!r}", limits)
            resolved.pop()
            continue
        resolved.append(seg)
    if not resolved or cleaned.endswith("/"):
        raise _fail(f"xlsx 关系文件 {rels_path} 含非法目标：{raw_target!r}", limits)
    return "/".join(resolved)


def _validate_external_rel(
    rels_path: str, rel_type: str, raw_target: str, limits: XlsxLimits
) -> None:
    has_unsafe_char = any(
        ord(ch) < ASCII_CTRL_LIMIT or ord(ch) == ASCII_DEL or ch.isspace() for ch in raw_target
    )
    if (
        has_unsafe_char
        or rel_type not in XLSX_EXTERNAL_REL_TYPES
        or not raw_target.lower().startswith(XLSX_EXTERNAL_SCHEMES)
    ):
        raise _fail(
            f"xlsx 关系文件 {rels_path} 含非法外部关系：{rel_type!r} -> {raw_target!r}",
            limits,
        )


def _validate_internal_rel(
    rels_path: str, rel_type: str, raw_target: str, limits: XlsxLimits
) -> str:
    resolved = _resolve_rels_target(rels_path, raw_target, limits)
    resolved_cf = resolved.casefold()
    ext = PurePosixPath(resolved_cf).suffix.lower()
    is_xml_target = ext in XLSX_XML_EXTENSIONS
    is_media_image = (
        rel_type == "image"
        and resolved_cf.startswith("xl/media/")
        and ext in XLSX_IMAGE_EXTENSIONS
    )
    is_other_binary = (
        rel_type in XLSX_BINARY_REL_TYPES
        and rel_type != "image"
        and ext in XLSX_BINARY_MEDIA_EXTENSIONS
    )
    if not is_xml_target and not is_media_image and not is_other_binary:
        raise _fail(f"xlsx 关系文件 {rels_path} 指向非预期目标：{raw_target!r}", limits)
    return resolved


def _validate_rels_xml(
    data: bytes, name: str, limits: XlsxLimits
) -> dict[str, tuple[str, str, str]]:
    try:
        rels_root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise _fail(f"xlsx 关系文件解析失败：{name}（{exc}）", limits) from exc
    parsed: dict[str, tuple[str, str, str]] = {}
    for elem in rels_root.iter():
        if elem.tag.rsplit("}", 1)[-1].casefold() != "relationship":
            continue
        rel_id = (elem.attrib.get("Id") or "").strip()
        if rel_id and rel_id in parsed:
            raise _fail(f"xlsx 关系文件 {name} 含重复关系 ID：{rel_id!r}", limits)
        raw_mode = elem.attrib.get("TargetMode")
        mode = raw_mode.casefold() if raw_mode is not None else "internal"
        if mode not in ("internal", "external"):
            raise _fail(f"xlsx 关系文件 {name} 含非法 TargetMode：{raw_mode!r}", limits)
        rel_type = (elem.attrib.get("Type") or "").strip().rstrip("/").rsplit("/", 1)[-1].casefold()
        raw_target = (elem.attrib.get("Target") or "").strip()
        if mode == "external":
            _validate_external_rel(name, rel_type, raw_target, limits)
            if rel_id:
                parsed[rel_id] = (rel_type, mode, raw_target)
            continue
        resolved = _validate_internal_rel(name, rel_type, raw_target, limits)
        if rel_id:
            parsed[rel_id] = (rel_type, mode, resolved)
    return parsed


def _validate_workbook_sheets(
    workbook_data: bytes,
    workbook_rels: dict[str, tuple[str, str, str]],
    limits: XlsxLimits,
) -> None:
    try:
        wb_root = ET.fromstring(workbook_data)
    except ET.ParseError as exc:
        raise _fail(f"xlsx xl/workbook.xml 解析失败：{exc}", limits) from exc
    for elem in wb_root.iter():
        if elem.tag.rsplit("}", 1)[-1].casefold() != "sheet":
            continue
        rid = (elem.attrib.get(XLSX_REL_ID_ATTR) or "").strip()
        entry = workbook_rels.get(rid)
        if entry is None:
            raise _fail(f"xlsx 工作表引用了不存在的关系：{rid!r}", limits)
        rel_type, mode, target = entry
        if (
            mode == "external"
            or rel_type != "worksheet"
            or posixpath.splitext(target)[1].casefold() != ".xml"
        ):
            raise _fail(f"xlsx 工作表关系目标不合法：{rid!r} -> {target!r}", limits)


def _meta_limit(info: zipfile.ZipInfo, norm_key: str, limits: XlsxLimits) -> int:
    if info.is_dir():
        return 0
    if norm_key == XLSX_CONTENT_TYPES_NAME or norm_key.endswith(".rels"):
        return limits.max_meta_bytes
    if norm_key == XLSX_WORKBOOK_NAME:
        return limits.max_meta_bytes
    return 0


def _finalize_meta(name: str, norm_key: str, data: bytes, state: _ArchiveState) -> None:
    if norm_key == XLSX_CONTENT_TYPES_NAME:
        _validate_content_types_xml(data, state.limits)
        state.has_content_types = True
    elif norm_key == XLSX_WORKBOOK_NAME:
        state.workbook_xml = data
    else:
        parsed_rels = _validate_rels_xml(data, name, state.limits)
        if norm_key == XLSX_WORKBOOK_RELS_NAME:
            state.workbook_rels = parsed_rels


def _stream_validate_member(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, state: _ArchiveState
) -> None:
    name = info.filename
    norm_key = posixpath.normpath(name).casefold()
    ext = posixpath.splitext(norm_key)[1].casefold()
    limits = state.limits
    meta_limit = _meta_limit(info, norm_key, limits)
    meta_buf = bytearray() if meta_limit > 0 else None
    is_dir = info.is_dir()
    is_binary = not is_dir and ext in XLSX_BINARY_MEDIA_EXTENSIONS
    xml_state = (
        _XmlScanState(bytearray(), b"", "", codecs.getincrementaldecoder("utf-8")())
        if not is_dir and not is_binary
        else None
    )
    bin_state = _BinaryScanState(ext, bytearray(), b"") if is_binary else None
    ratio_denom = max(min(info.compress_size, state.archive_size), 1)
    member_bytes = 0
    with zf.open(info, "r") as member:
        while chunk := member.read(READ_CHUNK_BYTES):
            member_bytes += len(chunk)
            state.total_bytes += len(chunk)
            _check_stream_limits(name, member_bytes, state.total_bytes, ratio_denom, limits)
            if xml_state is not None:
                _check_xml_chunk(name, chunk, xml_state, limits)
            elif bin_state is not None:
                _check_binary_chunk(name, chunk, bin_state, limits)
            if meta_buf is not None:
                if len(meta_buf) + len(chunk) > meta_limit:
                    raise _fail(f"xlsx 元数据 XML 体积超过上限：{name}", limits)
                meta_buf.extend(chunk)
    if xml_state is not None:
        _flush_xml_state(name, xml_state, limits)
    elif bin_state is not None:
        _flush_binary_state(name, bin_state, limits)
    if meta_buf is not None:
        _finalize_meta(name, norm_key, bytes(meta_buf), state)


def _validate_zip_source(
    source: Path | io.BytesIO,
    *,
    archive_size: int,
    limits: XlsxLimits,
    label: str,
) -> None:
    if not zipfile.is_zipfile(source):
        raise _fail(
            f"{label} 不是合法的 .xlsx（ZIP）文件",
            limits,
            hint="请上传标准 .xlsx 工作簿文件",
        )
    if isinstance(source, io.BytesIO):
        source.seek(0)
    state = _ArchiveState(archive_size=max(archive_size, 1), limits=limits)
    try:
        with zipfile.ZipFile(source, "r") as zf:
            infos = zf.infolist()
            if len(infos) > limits.max_members:
                raise _fail(f"xlsx 成员数超过上限（{limits.max_members}）", limits)
            seen: set[str] = set()
            declared_total = 0
            for info in infos:
                _check_member_info(info, seen, limits)
                declared_total += max(info.file_size, 0)
                if declared_total > limits.max_uncompressed_bytes:
                    raise _fail("xlsx 成员声明总体积超过上限", limits)
            for info in infos:
                _stream_validate_member(zf, info, state)
        if not state.has_content_types:
            raise _fail("xlsx 缺少必需的 [Content_Types].xml", limits)
        if state.workbook_xml is not None:
            _validate_workbook_sheets(state.workbook_xml, state.workbook_rels or {}, limits)
    except FtwError:
        raise
    except XLSX_ARCHIVE_ERRORS as exc:
        raise _fail(f"{label} xlsx 容器损坏或不受支持：{exc}", limits) from exc


def validate_xlsx_archive(path: Path, *, limits: XlsxLimits = DEFAULT_XLSX_LIMITS) -> None:
    """流式校验磁盘上的 .xlsx 文件安全性；违规抛出 EXIT_PARSE 错误。"""
    try:
        archive_size = max(path.stat().st_size, 1)
    except OSError as exc:
        raise _fail(f"{path.name} xlsx 文件不可读：{exc}", limits) from exc
    _validate_zip_source(
        path,
        archive_size=archive_size,
        limits=limits,
        label=path.name,
    )


def validate_xlsx_bytes(
    data: bytes,
    *,
    limits: XlsxLimits = DEFAULT_XLSX_LIMITS,
    label: str = "xlsx",
) -> None:
    """流式校验内存中的 .xlsx 字节安全性；违规抛出 EXIT_PARSE 错误。"""
    _validate_zip_source(
        io.BytesIO(data),
        archive_size=max(len(data), 1),
        limits=limits,
        label=label,
    )


def check_cell_bytes(
    text: str,
    *,
    max_bytes: int = XLSX_MAX_CELL_BYTES,
    error_code: int = EXIT_PARSE,
) -> str:
    """校验单个单元格 UTF-8 字节长度上限。"""
    if len(text) > max_bytes or (
        len(text) * 4 > max_bytes and len(text.encode("utf-8")) > max_bytes
    ):
        raise FtwError(f"xlsx 单元格内容超过上限（{max_bytes} 字节）", code=error_code)
    return text
