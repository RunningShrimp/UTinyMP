"""非结构化文档摄取：纯标准库解析、可选隔离 PDF 引擎、防泄漏切块与蒸馏种子桥接。

安全边界：
- 严禁跟随符号链接、严禁路径穿越，读取前与流式读取时双层校验 <= 20 MiB；
- DOCX 解压前校验条目数、解压总量、单条目压缩比、成员路径安全与 XML 实体炸弹；
- PDF 可选引擎（docling / mineru）以 list argv 独立子进程执行（零 shell=True）。
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import Any

from ftflow.core import (
    distill_workbench,
    fs,
    lifecycle,
    locks,
    paths,
    profile,
    runner,
    workspace,
)
from ftflow.core.errors import EXIT_CONFIG, EXIT_PARSE, EXIT_PREFLIGHT, FtwError

SUPPORTED_DOC_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".html", ".htm", ".docx", ".pdf"})
ALLOWED_DOC_ENGINES = frozenset({"auto", "builtin", "docling", "mineru"})
MAX_DOC_BYTES = 20 * 1024 * 1024
DOCX_MAX_ENTRIES = 500
DOCX_MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
DOCX_MAX_COMPRESSION_RATIO = 100
DEFAULT_MAX_CHARS = 1500
DEFAULT_OVERLAP_CHARS = 150
DEFAULT_MIN_CHARS = 80
MAX_PREVIEW_CHUNKS = 30
MIN_MAX_CHARS = 200
MAX_FILENAME_CHARS = 255
PDF_SUBPROCESS_TIMEOUT_S = 120
READ_CHUNK_BYTES = 64 * 1024
RATIO_SUM_TOLERANCE = 1e-6
FILE_MODE = 0o644

DOCX_DOCUMENT_XML = "word/document.xml"
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
DOCX_HEADING_RE = re.compile(r"^(?:Heading|标题)\s*([1-6])$", re.IGNORECASE)
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
MD_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
TXT_PARAGRAPH_SPLIT_RE = re.compile(r"\r?\n[ \t]*\r?\n+")
XML_FORBIDDEN_DECL_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")

HTML_SKIP_TAGS = frozenset({"script", "style", "noscript"})
HTML_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
HTML_BLOCK_TAGS = frozenset(
    {"p", "div", "li", "tr", "br", "pre", "blockquote", "section", "article", "hr"}
)
PDF_INSTALL_HINT = "安装可选解析器：uv tool install docling 或 pip install mineru"
SPLIT_SEPARATORS = ("\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", " ")


class DocTooLargeError(FtwError):
    """文档体积超过 MAX_DOC_BYTES 上限（API 层映射为 HTTP 413）。"""


@dataclass(frozen=True)
class DocSection:
    """解析后的文档逻辑章节（level=0 表示正文/无标题段落）。"""

    title: str
    level: int
    text: str


@dataclass(frozen=True)
class ChunkOptions:
    """章节级切块参数对象。"""

    max_chars: int = DEFAULT_MAX_CHARS
    overlap_chars: int = DEFAULT_OVERLAP_CHARS
    min_chars: int = DEFAULT_MIN_CHARS


@dataclass(frozen=True)
class DocChunk:
    """带确定性 group_id 的防泄漏文档切块。"""

    chunk_id: str
    group_id: str
    section_title: str
    text: str
    char_count: int
    estimated_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "group_id": self.group_id,
            "section_title": self.section_title,
            "text": self.text,
            "char_count": self.char_count,
            "estimated_tokens": self.estimated_tokens,
        }


@dataclass(frozen=True)
class DocParseOptions:
    """文档解析选项（支持注入 run_fn/which_fn 供离线测试）。"""

    engine: str = "auto"
    chunk_options: ChunkOptions = field(default_factory=ChunkOptions)
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None
    which_fn: Callable[[str], str | None] | None = None


@dataclass(frozen=True)
class ParsedDocument:
    """文档解析与切块完整结果。"""

    filename: str
    format: str
    engine_used: str
    sections: list[DocSection]
    chunks: list[DocChunk]
    warnings: list[str]


def detect_doc_engines() -> dict[str, Any]:
    """探测本机可用的文档解析引擎与支持的扩展名列表。"""
    return {
        "builtin": True,
        "docling": shutil.which("docling") is not None,
        "mineru": shutil.which("mineru") is not None,
        "supported_extensions": sorted(SUPPORTED_DOC_EXTENSIONS),
    }


def validate_doc_filename(filename: str) -> tuple[str, str]:
    """校验上传文档名：拦截路径穿越、控制字符、过长名与不支持的后缀。"""
    if not isinstance(filename, str) or not filename.strip():
        raise FtwError("文档文件名不能为空", code=EXIT_PARSE)
    if (
        ".." in filename
        or "/" in filename
        or "\\" in filename
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in filename)
    ):
        raise FtwError(f"文档文件名包含非法字符：{filename!r}", code=EXIT_PARSE)
    safe_name = filename.strip()
    if safe_name in {".", ".."} or len(safe_name) > MAX_FILENAME_CHARS:
        raise FtwError(f"文档文件名不合法或超过 {MAX_FILENAME_CHARS} 字符", code=EXIT_PARSE)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_DOC_EXTENSIONS:
        supported = " / ".join(sorted(SUPPORTED_DOC_EXTENSIONS))
        raise FtwError(
            f"不支持的文档格式：{ext or '无后缀'}",
            code=EXIT_PARSE,
            hint=f"仅支持：{supported}",
        )
    return safe_name, ext


def validate_doc_path(path: Path, *, boundary: Path | None = None) -> tuple[str, str]:
    """校验本地文档路径：拒绝空字节、.. 穿越、符号链接与不支持的后缀。"""
    raw = str(path)
    if "\x00" in raw or ".." in path.parts:
        raise FtwError(f"文档路径包含非法穿越或空字节：{raw!r}", code=EXIT_PARSE)
    if path.is_symlink():
        raise FtwError(f"拒绝读取符号链接文档：{path.name}", code=EXIT_PARSE)
    if boundary is not None:
        paths.assert_no_symlink_chain(path, boundary)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_DOC_EXTENSIONS:
        supported = " / ".join(sorted(SUPPORTED_DOC_EXTENSIONS))
        raise FtwError(
            f"不支持的文档格式：{ext or '无后缀'}",
            code=EXIT_PARSE,
            hint=f"仅支持：{supported}",
        )
    if not path.is_file():
        raise FtwError(f"文档文件不存在：{path.name}", code=EXIT_PARSE)
    return path.name, ext


def read_doc_bytes(
    path: Path,
    *,
    max_bytes: int = MAX_DOC_BYTES,
    boundary: Path | None = None,
) -> bytes:
    """安全有界读取文档字节（拒绝符号链接，读前与读中双层限大小）。"""
    validate_doc_path(path, boundary=boundary)
    try:
        st = path.lstat()
    except OSError as exc:
        raise FtwError(f"无法读取文档元信息：{exc}", code=EXIT_PARSE) from exc
    if st.st_size > max_bytes:
        raise DocTooLargeError(
            f"文档超过大小上限（{max_bytes} 字节）：{path.name}",
            code=EXIT_PARSE,
            hint="请拆分文档后重试",
        )
    buf = bytearray()
    with path.open("rb") as handle:
        while chunk := handle.read(READ_CHUNK_BYTES):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise DocTooLargeError(
                    f"文档超过大小上限（{max_bytes} 字节）：{path.name}",
                    code=EXIT_PARSE,
                    hint="请拆分文档后重试",
                )
    return bytes(buf)


def _decode_utf8_text(raw_bytes: bytes, label: str) -> str:
    try:
        return raw_bytes.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise FtwError(
            f"{label} 不是有效的 UTF-8 文本：{exc}",
            code=EXIT_PARSE,
            hint="请将文档转换为 UTF-8 编码后重试",
        ) from exc


def _flush_section(sections: list[DocSection], title: str, level: int, buf: list[str]) -> None:
    text = "\n".join(buf).strip()
    if text:
        sections.append(DocSection(title=title, level=level, text=text))


def _fence_marker(line: str) -> tuple[str, int, str] | None:
    match = MD_FENCE_RE.match(line)
    if not match:
        return None
    marker, info = match.group(1), match.group(2)
    # CommonMark 规范：反引号围栏的 info string 不能包含反引号。
    if marker[0] == "`" and "`" in info:
        return None
    return marker[0], len(marker), info


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    match = MD_FENCE_RE.match(line)
    if not match:
        return False
    marker, info = match.group(1), match.group(2)
    return marker[0] == fence_char and len(marker) >= fence_len and not info.strip()


def parse_markdown(text: str, doc_name: str = "document") -> list[DocSection]:
    """按 Markdown #–###### 切节，严格跟踪 fenced code block 防止代码注释误切。"""
    sections: list[DocSection] = []
    title, level = doc_name, 0
    buf: list[str] = []
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        if fence is not None:
            buf.append(line)
            if _is_closing_fence(line, fence[0], fence[1]):
                fence = None
            continue
        opened = _fence_marker(line)
        if opened is not None:
            fence = (opened[0], opened[1])
            buf.append(line)
            continue
        heading = MD_HEADING_RE.match(line)
        if heading:
            _flush_section(sections, title, level, buf)
            buf = []
            level = len(heading.group(1))
            title = heading.group(2).strip() or doc_name
            continue
        buf.append(line)
    _flush_section(sections, title, level, buf)
    return sections


def parse_txt(text: str, doc_name: str = "document") -> list[DocSection]:
    """按空行将纯文本拆分为逻辑段落章节。"""
    sections: list[DocSection] = []
    for idx, block in enumerate(TXT_PARAGRAPH_SPLIT_RE.split(text.strip()), 1):
        cleaned = block.strip()
        if not cleaned:
            continue
        title = f"{doc_name} · 段落 {idx}"
        sections.append(DocSection(title=title, level=0, text=cleaned))
    return sections


class _SectionHTMLParser(HTMLParser):
    """纯标准库 HTML 章节解析器：剥离 script/style/noscript，按 h1–h6 切节。"""

    def __init__(self, doc_name: str) -> None:
        super().__init__(convert_charrefs=True)
        self._doc_name = doc_name
        self._skip_stack: list[str] = []
        self._heading_level: int | None = None
        self._heading_buf: list[str] = []
        self._body_buf: list[str] = []
        self._current_title = doc_name
        self._current_level = 0
        self.sections: list[DocSection] = []

    def _flush(self) -> None:
        raw = "".join(self._body_buf)
        lines = [line.strip() for line in raw.splitlines()]
        text = "\n".join(line for line in lines if line)
        if text:
            self.sections.append(
                DocSection(title=self._current_title, level=self._current_level, text=text)
            )
        self._body_buf = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in HTML_SKIP_TAGS:
            self._skip_stack.append(low)
            return
        if self._skip_stack:
            return
        if low in HTML_HEADING_TAGS:
            self._flush()
            self._heading_level = int(low[1])
            self._heading_buf = []
        elif low in HTML_BLOCK_TAGS:
            self._body_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if self._skip_stack:
            if low == self._skip_stack[-1]:
                self._skip_stack.pop()
            return
        if low in HTML_HEADING_TAGS and self._heading_level == int(low[1]):
            heading_text = " ".join("".join(self._heading_buf).split())
            self._current_title = heading_text or self._doc_name
            self._current_level = self._heading_level
            self._heading_level = None
            self._heading_buf = []
        elif low in HTML_BLOCK_TAGS:
            self._body_buf.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._heading_level is not None:
            self._heading_buf.append(data)
        else:
            self._body_buf.append(data)

    def finalize(self) -> list[DocSection]:
        self._flush()
        return self.sections


def parse_html(text: str, doc_name: str = "document") -> list[DocSection]:
    """解析 HTML 文档为逻辑章节。"""
    parser = _SectionHTMLParser(doc_name)
    parser.feed(text)
    parser.close()
    return parser.finalize()


def _validate_zip_member_name(name: str) -> None:
    if (
        not name
        or "\x00" in name
        or "\\" in name
        or name.startswith("/")
        or WIN_DRIVE_RE.match(name) is not None
    ):
        raise FtwError(f"DOCX 包含非法成员路径：{name!r}", code=EXIT_PARSE)
    if ".." in name.split("/") or ".." in PurePosixPath(name).parts:
        raise FtwError(f"DOCX 成员路径包含目录穿越：{name!r}", code=EXIT_PARSE)


def _validate_docx_entries(infos: list[zipfile.ZipInfo]) -> zipfile.ZipInfo:
    if len(infos) > DOCX_MAX_ENTRIES:
        raise FtwError(
            f"DOCX 条目数超过上限（{DOCX_MAX_ENTRIES}）",
            code=EXIT_PARSE,
            hint="疑似异常压缩包，已拒绝解析",
        )
    total_uncompressed = 0
    doc_info: zipfile.ZipInfo | None = None
    for info in infos:
        _validate_zip_member_name(info.filename)
        unix_mode = (info.external_attr >> 16) & 0o170000
        if unix_mode == 0o120000:
            raise FtwError(f"DOCX 包含符号链接条目：{info.filename}", code=EXIT_PARSE)
        if info.compress_size == 0 and info.file_size > 0:
            raise FtwError(f"DOCX 条目压缩元数据异常：{info.filename}", code=EXIT_PARSE)
        if (
            info.compress_size > 0
            and info.file_size > info.compress_size * DOCX_MAX_COMPRESSION_RATIO
        ):
            raise FtwError(
                f"DOCX 条目压缩比超过 {DOCX_MAX_COMPRESSION_RATIO}:1 上限：{info.filename}",
                code=EXIT_PARSE,
                hint="疑似 ZIP 炸弹，已拒绝解析",
            )
        total_uncompressed += info.file_size
        if total_uncompressed > DOCX_MAX_UNCOMPRESSED_BYTES:
            raise FtwError(
                f"DOCX 总解压字节超过上限（{DOCX_MAX_UNCOMPRESSED_BYTES}）",
                code=EXIT_PARSE,
            )
        if info.filename == DOCX_DOCUMENT_XML:
            if doc_info is not None:
                raise FtwError("DOCX 包含重复的 word/document.xml", code=EXIT_PARSE)
            doc_info = info
    if doc_info is None:
        raise FtwError(f"DOCX 缺少必需文件：{DOCX_DOCUMENT_XML}", code=EXIT_PARSE)
    return doc_info


def _read_docx_document_xml(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    """实际解压时再做字节与压缩比硬限，防止伪造 ZIP 中央目录大小。"""
    buf = bytearray()
    with zf.open(info, "r") as stream:
        while chunk := stream.read(READ_CHUNK_BYTES):
            buf.extend(chunk)
            if len(buf) > DOCX_MAX_UNCOMPRESSED_BYTES:
                raise FtwError(
                    f"DOCX {DOCX_DOCUMENT_XML} 解压超过上限（{DOCX_MAX_UNCOMPRESSED_BYTES} 字节）",
                    code=EXIT_PARSE,
                )
            if info.compress_size == 0 and len(buf) > 0:
                raise FtwError(
                    f"DOCX {DOCX_DOCUMENT_XML} 压缩元数据异常（compress_size=0）",
                    code=EXIT_PARSE,
                )
            if (
                info.compress_size > 0
                and len(buf) > info.compress_size * DOCX_MAX_COMPRESSION_RATIO
            ):
                raise FtwError(
                    f"DOCX {DOCX_DOCUMENT_XML} 实际压缩比超过 {DOCX_MAX_COMPRESSION_RATIO}:1",
                    code=EXIT_PARSE,
                )
    return bytes(buf)


def _extract_docx_paragraph(elem: ET.Element) -> tuple[int | None, str]:
    level: int | None = None
    ppr = elem.find(f"{W_NS}pPr")
    if ppr is not None:
        pstyle = ppr.find(f"{W_NS}pStyle")
        val = pstyle.get(f"{W_NS}val", "") if pstyle is not None else ""
        match = DOCX_HEADING_RE.match(val.strip())
        if match:
            level = int(match.group(1))
    parts: list[str] = []
    for node in elem.iter():
        if node.tag == f"{W_NS}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{W_NS}tab":
            parts.append("\t")
        elif node.tag == f"{W_NS}br":
            parts.append("\n")
    return level, "".join(parts).strip()


def _has_forbidden_xml_decl(xml_bytes: bytes) -> bool:
    if XML_FORBIDDEN_DECL_RE.search(xml_bytes):
        return True
    # 剥除 NUL 字节以拦截 UTF-16 / UTF-32 编码（含无 BOM 形式）的 DOCTYPE / ENTITY。
    return XML_FORBIDDEN_DECL_RE.search(xml_bytes.replace(b"\x00", b"")) is not None


def parse_docx_bytes(raw_bytes: bytes, doc_name: str = "document") -> list[DocSection]:
    """安全解析 DOCX 字节流为逻辑章节（识别 Heading1–6 / 标题 1–6）。"""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            doc_info = _validate_docx_entries(zf.infolist())
            xml_bytes = _read_docx_document_xml(zf, doc_info)
    except FtwError:
        raise
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        zlib.error,
        KeyError,
        OSError,
        RuntimeError,
        EOFError,
    ) as exc:
        raise FtwError(f"DOCX 文件损坏或无法解压：{exc}", code=EXIT_PARSE) from exc
    if _has_forbidden_xml_decl(xml_bytes):
        raise FtwError("DOCX XML 包含禁止的 DOCTYPE 或 ENTITY 声明", code=EXIT_PARSE)
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise FtwError(f"DOCX XML 解析失败：{exc}", code=EXIT_PARSE) from exc
    sections: list[DocSection] = []
    title, level = doc_name, 0
    buf: list[str] = []
    for para in root.iter(f"{W_NS}p"):
        heading_level, text = _extract_docx_paragraph(para)
        if not text:
            continue
        if heading_level is not None:
            _flush_section(sections, title, level, buf)
            buf = []
            title, level = text, heading_level
        else:
            buf.append(text)
    _flush_section(sections, title, level, buf)
    return sections


def _select_pdf_engine(engine: str, which_fn: Callable[[str], str | None]) -> tuple[str, str]:
    if engine == "builtin":
        raise FtwError(
            "builtin 引擎不支持解析 PDF",
            code=EXIT_PREFLIGHT,
            hint=PDF_INSTALL_HINT,
        )
    candidates = ("docling", "mineru") if engine == "auto" else (engine,)
    for candidate in candidates:
        found = which_fn(candidate)
        if found:
            return candidate, found
    if engine == "auto":
        raise FtwError(
            "未检测到可用的 PDF 解析器（docling / mineru）",
            code=EXIT_PREFLIGHT,
            hint=PDF_INSTALL_HINT,
        )
    raise FtwError(
        f"未安装指定的 PDF 解析器：{engine}",
        code=EXIT_PREFLIGHT,
        hint=PDF_INSTALL_HINT,
    )


def _pdf_argv(selected: str, exe_path: str, pdf_path: Path, out_dir: Path) -> list[str]:
    if selected == "docling":
        return [exe_path, str(pdf_path), "--to", "md", "--output", str(out_dir)]
    return [exe_path, "-p", str(pdf_path), "-o", str(out_dir)]


def _read_pdf_markdown_outputs(out_dir: Path) -> str:
    md_files = [
        item for item in sorted(out_dir.rglob("*.md")) if not item.is_symlink() and item.is_file()
    ]
    if not md_files:
        raise FtwError("PDF 解析器未产出任何 Markdown 文件", code=EXIT_PARSE)
    total = 0
    chunks: list[str] = []
    for item in md_files:
        data = read_doc_bytes(item, boundary=out_dir)
        total += len(data)
        if total > MAX_DOC_BYTES:
            raise DocTooLargeError(
                f"PDF 解析产物超过大小上限（{MAX_DOC_BYTES} 字节）",
                code=EXIT_PARSE,
            )
        chunks.append(_decode_utf8_text(data, item.name))
    return "\n\n".join(chunks)


def _parse_pdf_bytes(
    raw_bytes: bytes, doc_name: str, options: DocParseOptions
) -> tuple[list[DocSection], str, list[str]]:
    which_fn = options.which_fn or shutil.which
    run_fn = options.run_fn or subprocess.run
    selected, exe_path = _select_pdf_engine(options.engine, which_fn)
    with tempfile.TemporaryDirectory(prefix="ftflow-doc-pdf-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        pdf_path = tmp_dir / "input.pdf"
        out_dir = tmp_dir / "out"
        out_dir.mkdir()
        pdf_path.write_bytes(raw_bytes)
        argv = _pdf_argv(selected, exe_path, pdf_path, out_dir)
        try:
            proc = run_fn(
                argv,
                capture_output=True,
                text=True,
                timeout=PDF_SUBPROCESS_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise FtwError(
                f"{selected} 解析 PDF 超时（>{PDF_SUBPROCESS_TIMEOUT_S}s）",
                code=EXIT_PARSE,
            ) from exc
        except OSError as exc:
            raise FtwError(
                f"启动 PDF 解析器失败（{selected}）：{exc}",
                code=EXIT_PREFLIGHT,
                hint=PDF_INSTALL_HINT,
            ) from exc
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-200:]
            raise FtwError(
                f"{selected} 解析 PDF 失败（退出码 {proc.returncode}）：{tail or '无输出'}",
                code=EXIT_PARSE,
            )
        md_text = _read_pdf_markdown_outputs(out_dir)
    return parse_markdown(md_text, doc_name=doc_name), selected, []


def _validate_chunk_options(opts: ChunkOptions) -> None:
    if opts.max_chars < MIN_MAX_CHARS:
        raise FtwError(f"max_chars 必须 >= {MIN_MAX_CHARS}", code=EXIT_PARSE)
    if opts.overlap_chars < 0 or opts.overlap_chars >= opts.max_chars:
        raise FtwError("overlap_chars 必须满足 0 <= overlap_chars < max_chars", code=EXIT_PARSE)
    if opts.min_chars < 0 or opts.min_chars >= opts.max_chars:
        raise FtwError("min_chars 必须满足 0 <= min_chars < max_chars", code=EXIT_PARSE)


def _find_split_point(text: str, start: int, end: int, min_cut: int) -> int:
    window = text[min_cut:end]
    for sep in SPLIT_SEPARATORS:
        pos = window.rfind(sep)
        if pos != -1:
            return min_cut + pos + len(sep)
    return end


def _split_text_with_overlap(text: str, opts: ChunkOptions) -> list[str]:
    if len(text) <= opts.max_chars:
        return [text]
    pieces: list[str] = []
    start = 0
    total_len = len(text)
    while start < total_len:
        end = min(total_len, start + opts.max_chars)
        if end < total_len:
            min_cut = start + max(opts.min_chars, opts.overlap_chars + 1)
            cut = _find_split_point(text, start, end, min(min_cut, end))
        else:
            cut = total_len
        piece = text[start:cut].strip()
        if piece:
            pieces.append(piece)
        if cut >= total_len:
            break
        start = max(cut - opts.overlap_chars, start + 1)
    if (
        len(pieces) >= 2
        and len(pieces[-1]) < opts.min_chars
        and len(pieces[-2]) + 1 + len(pieces[-1]) <= opts.max_chars
    ):
        pieces[-2] = f"{pieces[-2]}\n{pieces[-1]}"
        pieces.pop()
    return pieces


def chunk_sections(
    doc_name: str,
    sections: list[DocSection],
    *,
    options: ChunkOptions | None = None,
) -> list[DocChunk]:
    """按章节生成带确定性 group_id 的文本切块（token 估算复用 core.profile）。"""
    opts = options or ChunkOptions()
    _validate_chunk_options(opts)
    chunks: list[DocChunk] = []
    for sec_idx, sec in enumerate(sections):
        body = sec.text.strip()
        if not body:
            continue
        group_id = hashlib.sha256(f"{doc_name}::{sec_idx}::{sec.title}".encode()).hexdigest()[:12]
        for idx, piece in enumerate(_split_text_with_overlap(body, opts)):
            chunks.append(
                DocChunk(
                    chunk_id=f"{group_id}-{idx:03d}",
                    group_id=group_id,
                    section_title=sec.title,
                    text=piece,
                    char_count=len(piece),
                    estimated_tokens=profile._token_estimate(piece),
                )
            )
    return chunks


def _allocate_group_counts(
    n_groups: int, ratios: tuple[float, float, float]
) -> tuple[int, int, int]:
    positive = [idx for idx, ratio in enumerate(ratios) if ratio > 0.0]
    raw = [n_groups * ratio for ratio in ratios]
    counts = [math.floor(val) for val in raw]
    guarantee_min = n_groups >= len(positive)
    if guarantee_min:
        for idx in positive:
            if counts[idx] == 0:
                counts[idx] = 1
    while sum(counts) > n_groups:
        floor_for = {idx: (1 if guarantee_min and idx in positive else 0) for idx in range(3)}
        candidates = [idx for idx in range(3) if counts[idx] > floor_for[idx]]
        drop_idx = max(candidates, key=lambda idx: (counts[idx] - raw[idx], -idx))
        counts[drop_idx] -= 1
    while sum(counts) < n_groups:
        add_idx = max(positive, key=lambda idx: (raw[idx] - counts[idx], -idx))
        counts[add_idx] += 1
    return counts[0], counts[1], counts[2]


def assign_leak_safe_splits(
    chunks: list[DocChunk],
    *,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> dict[str, list[DocChunk]]:
    """严格按 group_id 分组分配 train/valid/test，数学上杜绝跨分片同节泄漏。"""
    ratios = (train_ratio, valid_ratio, test_ratio)
    if any(not math.isfinite(r) or r < 0.0 for r in ratios):
        raise FtwError("分片比例必须为非负有限数值", code=EXIT_PARSE)
    if abs(sum(ratios) - 1.0) > RATIO_SUM_TOLERANCE:
        raise FtwError("train/valid/test 分片比例之和必须等于 1.0", code=EXIT_PARSE)
    grouped: dict[str, list[DocChunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.group_id, []).append(chunk)
    ordered_ids = sorted(grouped.keys())
    n_train, n_valid, _n_test = _allocate_group_counts(len(ordered_ids), ratios)
    result: dict[str, list[DocChunk]] = {"train": [], "valid": [], "test": []}
    for idx, gid in enumerate(ordered_ids):
        if idx < n_train:
            bucket = "train"
        elif idx < n_train + n_valid:
            bucket = "valid"
        else:
            bucket = "test"
        result[bucket].extend(grouped[gid])
    return result


def _dispatch_parse(
    ext: str, raw_bytes: bytes, label: str, opts: DocParseOptions
) -> tuple[list[DocSection], str, list[str]]:
    if ext == ".pdf":
        return _parse_pdf_bytes(raw_bytes, label, opts)
    if ext == ".docx":
        return parse_docx_bytes(raw_bytes, doc_name=label), "builtin", []
    text = _decode_utf8_text(raw_bytes, label)
    if ext in {".html", ".htm"}:
        return parse_html(text, doc_name=label), "builtin", []
    if ext == ".txt":
        return parse_txt(text, doc_name=label), "builtin", []
    return parse_markdown(text, doc_name=label), "builtin", []


def parse_document(
    path: Path,
    *,
    doc_name: str | None = None,
    options: DocParseOptions | None = None,
    boundary: Path | None = None,
) -> ParsedDocument:
    """统一解析本地非结构化文档并返回章节、切块与警告。"""
    opts = options or DocParseOptions()
    if opts.engine not in ALLOWED_DOC_ENGINES:
        allowed = " / ".join(sorted(ALLOWED_DOC_ENGINES))
        raise FtwError(f"不支持的解析引擎：{opts.engine}", code=EXIT_PARSE, hint=f"可选：{allowed}")
    _file_name, ext = validate_doc_path(path, boundary=boundary)
    label = doc_name.strip() if doc_name and doc_name.strip() else path.name
    raw_bytes = read_doc_bytes(path, boundary=boundary)
    sections, engine_used, warnings = _dispatch_parse(ext, raw_bytes, label, opts)
    chunks = chunk_sections(label, sections, options=opts.chunk_options)
    group_count = len({chunk.group_id for chunk in chunks})
    if 0 < group_count < 3:
        warnings.append("章节组数少于 3，无法同时填满 train/valid/test 三个分片")
    if not chunks:
        warnings.append("未从文档中提取到有效正文内容")
    fmt = "md" if ext == ".markdown" else ext.lstrip(".")
    return ParsedDocument(
        filename=label,
        format=fmt,
        engine_used=engine_used,
        sections=sections,
        chunks=chunks,
        warnings=warnings,
    )


def _seed_id_for_chunk(item: dict[str, Any], idx: int, used_ids: set[str]) -> str:
    raw_id = item.get("chunk_id")
    if isinstance(raw_id, str) and raw_id.strip():
        candidate = distill_workbench.validate_sample_id(raw_id.strip())
        if candidate in used_ids:
            raise FtwError(f"chunks[{idx}].chunk_id 重复：{candidate}", code=EXIT_CONFIG)
        used_ids.add(candidate)
        return candidate
    seq = idx
    while True:
        candidate = f"seed-{seq:03d}"
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate
        seq += 1


def _build_seed_row(
    item: Any, idx: int, prefix: str, used_ids: set[str]
) -> tuple[dict[str, Any], str]:
    if not isinstance(item, dict):
        raise FtwError(f"chunks[{idx}] 必须是对象", code=EXIT_PARSE)
    raw_text = item.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip() or "\x00" in raw_text:
        raise FtwError(f"chunks[{idx}].text 必须是非空字符串且无空字节", code=EXIT_PARSE)
    text = raw_text.strip()
    seed_id = _seed_id_for_chunk(item, idx, used_ids)
    raw_group = item.get("group_id")
    if isinstance(raw_group, str):
        if "\x00" in raw_group:
            raise FtwError(f"chunks[{idx}].group_id 不能包含空字节", code=EXIT_PARSE)
        stripped_group = raw_group.strip()
        group_id = (
            stripped_group
            if stripped_group
            else hashlib.sha256(seed_id.encode("utf-8")).hexdigest()[:12]
        )
    else:
        group_id = hashlib.sha256(seed_id.encode("utf-8")).hexdigest()[:12]
    section_title = item.get("section_title")
    title = section_title.strip() if isinstance(section_title, str) else ""
    seed_input = f"{prefix}\n\n{text}".strip() if prefix else text
    row = {
        "id": seed_id,
        "input": seed_input,
        "group_id": group_id,
        "section_title": title,
        "char_count": len(text),
        "estimated_tokens": profile._token_estimate(text),
        "source": "doc_ingest",
    }
    return row, group_id


def _normalize_seed_rows(
    chunks: list[dict[str, Any]], instruction_prefix: str
) -> tuple[list[dict[str, Any]], str, int]:
    if not isinstance(chunks, list) or not chunks:
        raise FtwError("chunks 必须是非空数组", code=EXIT_PARSE)
    if len(chunks) > distill_workbench.MAX_SEED_COUNT:
        raise FtwError(
            f"切块数量不能超过 {distill_workbench.MAX_SEED_COUNT}",
            code=EXIT_PARSE,
        )
    if "\x00" in instruction_prefix:
        raise FtwError("instruction_prefix 不能包含空字节", code=EXIT_PARSE)
    prefix = instruction_prefix.strip()
    used_ids: set[str] = set()
    group_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    lines: list[str] = []
    total_bytes = 0
    for idx, item in enumerate(chunks, 1):
        row, group_id = _build_seed_row(item, idx, prefix, used_ids)
        line = json.dumps(row, ensure_ascii=False)
        item_bytes = len(line.encode("utf-8"))
        if item_bytes > distill_workbench.MAX_SEED_ITEM_BYTES:
            raise FtwError(
                f"chunks[{idx}] 超过单条种子字节上限（{distill_workbench.MAX_SEED_ITEM_BYTES}）",
                code=EXIT_PARSE,
            )
        total_bytes += item_bytes + 1
        if total_bytes > distill_workbench.MAX_SEEDS_FILE_BYTES:
            raise FtwError(
                f"种子文件超过大小上限（{distill_workbench.MAX_SEEDS_FILE_BYTES}）",
                code=EXIT_PARSE,
            )
        rows.append(row)
        group_ids.add(group_id)
        lines.append(line + "\n")
    return rows, "".join(lines), len(group_ids)


def _backup_existing_seeds(seeds_path: Path, root: Path) -> str | None:
    if not seeds_path.is_file() or seeds_path.stat().st_size == 0:
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tasks_dir = seeds_path.parent
    candidate = tasks_dir / f"seeds.bak-{stamp}.jsonl"
    seq = 1
    while candidate.exists():
        candidate = tasks_dir / f"seeds.bak-{stamp}-{seq:02d}.jsonl"
        seq += 1
    lifecycle.assert_no_symlink_chain(candidate, root)
    fs.atomic_write_bytes(candidate, seeds_path.read_bytes(), mode=FILE_MODE)
    return f"distill/tasks/{candidate.name}"


def write_chunks_as_distill_seeds(
    root: Path,
    name: str,
    chunks: list[dict[str, Any]],
    *,
    instruction_prefix: str = "",
) -> dict[str, Any]:
    """将文档切块原子写入 distill/tasks/seeds.jsonl（写前备份旧版，持共享工程锁+编辑锁）。"""
    workspace.validate_project_name(name)
    proj_dir = root / "projects" / name
    lifecycle.assert_no_symlink_chain(proj_dir, root)
    if not proj_dir.is_dir() or not (proj_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{name}", code=EXIT_CONFIG)
    rows, serialized, group_count = _normalize_seed_rows(chunks, instruction_prefix)
    seeds_path = proj_dir / distill_workbench.SEEDS_REL_PATH
    with locks.acquire(root, (f"{locks.SHARED_PREFIX}{runner.project_lock(name)}", f"edit:{name}")):
        for target in (proj_dir / "distill", proj_dir / "distill" / "tasks", seeds_path):
            lifecycle.assert_no_symlink_chain(target, root)
        backup_path = _backup_existing_seeds(seeds_path, root)
        fs.atomic_write_text(seeds_path, serialized, mode=FILE_MODE)
    return {
        "ok": True,
        "written": len(rows),
        "seeds_path": distill_workbench.SEEDS_REL_PATH,
        "backup_path": backup_path,
        "group_count": group_count,
    }
