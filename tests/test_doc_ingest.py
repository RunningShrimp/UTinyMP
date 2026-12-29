"""非结构化文档摄取、防泄漏切块与 API 端点单测（Track W3-5）。"""

from __future__ import annotations

import email.message
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import distill_workbench, doc_ingest, locks, profile, runner
from ftflow.core.errors import EXIT_PARSE, EXIT_PREFLIGHT, FtwError
from ftflow.core.workspace import init_workspace, new_project

CONTENT_TYPES_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    "</Types>"
)


def _docx_bytes(
    paragraphs: list[tuple[str | None, str]],
    *,
    extra_entries: list[tuple[str, bytes]] | None = None,
    compression: int = zipfile.ZIP_DEFLATED,
    xml_override: bytes | None = None,
) -> bytes:
    body_parts: list[str] = []
    for style, text in paragraphs:
        ppr = (
            f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
            if style is not None
            else ""
        )
        body_parts.append(f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>")
    doc_xml = (
        xml_override
        if xml_override is not None
        else (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{''.join(body_parts)}</w:body></w:document>"
        ).encode()
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES_XML.encode("utf-8"))
        zf.writestr("word/document.xml", doc_xml)
        for name, data in extra_entries or []:
            zf.writestr(name, data)
    return buf.getvalue()


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    proj_dir = new_project(tmp_path, "demo", "文档知识库", None)
    return tmp_path, proj_dir


def test_parse_markdown_ignores_hashes_inside_fenced_code_blocks() -> None:
    """代码块（``` 与 ~~~）内的 # 注释绝不得被误切为章节标题。"""
    md = """引导段落文本。

# 安装指南
```bash
# 这是 shell 注释，不是标题
echo "hello"
## 也不是标题
```
安装完成后检查版本。

## 高级配置
~~~python
# python 注释
def run():
    return 1
~~~
配置文件路径见说明。
"""
    sections = doc_ingest.parse_markdown(md, doc_name="guide.md")
    assert [sec.title for sec in sections] == ["guide.md", "安装指南", "高级配置"]
    assert [sec.level for sec in sections] == [0, 1, 2]
    assert "# 这是 shell 注释，不是标题" in sections[1].text
    assert "## 也不是标题" in sections[1].text
    assert "# python 注释" in sections[2].text


def test_parse_txt_and_html_sections() -> None:
    """TXT 按空行分组；HTML 剥离 script/style/noscript 并按 h1-h6 切节。"""
    txt = "第一段正文内容。\n\n第二段第一行\n第二段第二行\n\n\n第三段正文。"
    txt_sections = doc_ingest.parse_txt(txt, doc_name="notes.txt")
    assert len(txt_sections) == 3
    assert txt_sections[1].text == "第二段第一行\n第二段第二行"

    html = """<!doctype html>
<html>
  <head>
    <style>body { color: red; }</style>
    <script>console.log("ignore me");</script>
  </head>
  <body>
    <h1>产品概述</h1>
    <p>这是 &amp; 概述正文。</p>
    <noscript>enable js</noscript>
    <h2>常见问题</h2>
    <div><p>问：如何重置？</p><p>答：点击重置按钮。</p></div>
  </body>
</html>
"""
    html_sections = doc_ingest.parse_html(html, doc_name="faq.html")
    assert [(s.level, s.title) for s in html_sections] == [(1, "产品概述"), (2, "常见问题")]
    assert "这是 & 概述正文。" in html_sections[0].text
    joined = "\n".join(s.text for s in html_sections)
    assert "color: red" not in joined
    assert "ignore me" not in joined
    assert "enable js" not in joined


def test_parse_docx_valid_headings_and_body() -> None:
    """动态构建的合法 DOCX 能识别 Heading1/Heading2 与正文段落。"""
    data = _docx_bytes(
        [
            ("Heading1", "第一章 概览"),
            (None, "概览正文第一段。"),
            (None, "概览正文第二段。"),
            ("Heading2", "1.1 快速开始"),
            (None, "启动命令说明。"),
        ]
    )
    sections = doc_ingest.parse_docx_bytes(data, doc_name="manual.docx")
    assert [(s.level, s.title) for s in sections] == [(1, "第一章 概览"), (2, "1.1 快速开始")]
    assert "概览正文第一段。\n概览正文第二段。" == sections[0].text
    assert sections[1].text == "启动命令说明。"


def test_parse_docx_rejects_zip_bombs_and_traversal() -> None:
    """DOCX 必须拒绝高压缩比 ZIP 炸弹、超多条目、../ 穿越、绝对路径与 DOCTYPE。"""
    # 1) 高压缩比炸弹 (>100:1)
    bomb_data = _docx_bytes(
        [("Heading1", "ok")],
        extra_entries=[("word/bomb.xml", b"A" * 500_000)],
    )
    with pytest.raises(FtwError) as bomb_err:
        doc_ingest.parse_docx_bytes(bomb_data)
    assert bomb_err.value.code == EXIT_PARSE
    assert "压缩比" in bomb_err.value.message

    # 2) 条目数超过上限 (>500)
    many_entries = [(f"word/part-{idx}.xml", b"<x/>") for idx in range(505)]
    many_data = _docx_bytes([("Heading1", "ok")], extra_entries=many_entries)
    with pytest.raises(FtwError) as count_err:
        doc_ingest.parse_docx_bytes(many_data)
    assert count_err.value.code == EXIT_PARSE
    assert "条目数" in count_err.value.message

    # 3) 路径穿越与绝对路径
    for evil_name in ("../evil.xml", "word/../../etc/passwd", "/etc/passwd", "C:/secret.xml"):
        evil_data = _docx_bytes([("Heading1", "ok")], extra_entries=[(evil_name, b"bad")])
        with pytest.raises(FtwError) as trav_err:
            doc_ingest.parse_docx_bytes(evil_data)
        assert trav_err.value.code == EXIT_PARSE

    # 4) XML DOCTYPE / ENTITY 炸弹声明
    doctype_xml = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE foo [<!ENTITY xxe "boom">]>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b"<w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body></w:document>"
    )
    with pytest.raises(FtwError) as xml_err:
        doc_ingest.parse_docx_bytes(_docx_bytes([], xml_override=doctype_xml))
    assert xml_err.value.code == EXIT_PARSE
    assert "DOCTYPE" in xml_err.value.message

    # 5) 符号链接 ZIP 条目
    sym_buf = io.BytesIO()
    with zipfile.ZipFile(sym_buf, "w") as zf:
        zf.writestr("word/document.xml", b"<w:document/>")
        info = zipfile.ZipInfo("word/link.xml")
        info.external_attr = 0o120777 << 16
        zf.writestr(info, b"/etc/passwd")
    with pytest.raises(FtwError) as sym_err:
        doc_ingest.parse_docx_bytes(sym_buf.getvalue())
    assert sym_err.value.code == EXIT_PARSE


def test_read_doc_bytes_rejects_symlink_and_oversized(tmp_path: Path) -> None:
    """拒绝符号链接、不支持的扩展名与超 MAX_DOC_BYTES 文件。"""
    target = tmp_path / "real.md"
    target.write_text("# hi\nhello", encoding="utf-8")
    link = tmp_path / "link.md"
    link.symlink_to(target)
    with pytest.raises(FtwError) as sym_err:
        doc_ingest.read_doc_bytes(link)
    assert sym_err.value.code == EXIT_PARSE

    bad_ext = tmp_path / "archive.bin"
    bad_ext.write_bytes(b"abc")
    with pytest.raises(FtwError) as ext_err:
        doc_ingest.read_doc_bytes(bad_ext)
    assert ext_err.value.code == EXIT_PARSE

    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * 1024)
    with pytest.raises(doc_ingest.DocTooLargeError) as size_err:
        doc_ingest.read_doc_bytes(big, max_bytes=512)
    assert size_err.value.code == EXIT_PARSE


def test_pdf_mock_docling_mineru_and_missing_preflight(tmp_path: Path) -> None:
    """PDF mock docling/mineru 成功（list argv）；两者缺失抛 EXIT_PREFLIGHT。"""
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%mock\n")
    calls: list[list[str]] = []

    def _fake_docling_run(
        argv: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        assert isinstance(argv, list)
        assert "shell" not in kwargs or not kwargs["shell"]
        calls.append(argv)
        out_dir = Path(argv[argv.index("--output") + 1])
        (out_dir / "paper.md").write_text("# 摘要\n这是 docling 解析的正文。", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    parsed_docling = doc_ingest.parse_document(
        pdf_path,
        options=doc_ingest.DocParseOptions(
            engine="auto",
            which_fn=lambda tool: f"/usr/bin/{tool}" if tool == "docling" else None,
            run_fn=_fake_docling_run,
        ),
    )
    assert parsed_docling.engine_used == "docling"
    assert parsed_docling.format == "pdf"
    assert parsed_docling.sections[0].title == "摘要"
    assert calls[0][0] == "/usr/bin/docling"

    def _fake_mineru_run(
        argv: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        assert isinstance(argv, list)
        assert "shell" not in kwargs or not kwargs["shell"]
        out_dir = Path(argv[argv.index("-o") + 1])
        (out_dir / "nested").mkdir(parents=True, exist_ok=True)
        (out_dir / "nested" / "result.md").write_text(
            "# 方法\n这是 mineru 内容。", encoding="utf-8"
        )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    parsed_mineru = doc_ingest.parse_document(
        pdf_path,
        options=doc_ingest.DocParseOptions(
            engine="auto",
            which_fn=lambda tool: f"/usr/bin/{tool}" if tool == "mineru" else None,
            run_fn=_fake_mineru_run,
        ),
    )
    assert parsed_mineru.engine_used == "mineru"
    assert parsed_mineru.sections[0].title == "方法"

    with pytest.raises(FtwError) as missing_err:
        doc_ingest.parse_document(
            pdf_path,
            options=doc_ingest.DocParseOptions(engine="auto", which_fn=lambda _tool: None),
        )
    assert missing_err.value.code == EXIT_PREFLIGHT
    assert "docling" in (missing_err.value.hint or "")
    assert "mineru" in (missing_err.value.hint or "")


def test_chunk_sections_and_leak_safe_splits_disjoint_groups() -> None:
    """确定性 group_id/chunk_id；train/valid/test 的 group_id 集合两两严格互斥。"""
    sections = [
        doc_ingest.DocSection(title=f"章节 {i}", level=1, text=("中文知识段落。" * 80))
        for i in range(10)
    ]
    opts = doc_ingest.ChunkOptions(max_chars=240, overlap_chars=40, min_chars=40)
    chunks = doc_ingest.chunk_sections("kb.md", sections, options=opts)
    assert len(chunks) > len(sections)

    expected_gid = hashlib.sha256(b"kb.md::0::\xe7\xab\xa0\xe8\x8a\x82 0").hexdigest()[:12]
    assert chunks[0].group_id == expected_gid
    assert chunks[0].chunk_id == f"{expected_gid}-000"
    assert chunks[0].estimated_tokens == profile._token_estimate(chunks[0].text)

    with pytest.raises(FtwError):
        doc_ingest.chunk_sections(
            "kb.md", sections, options=doc_ingest.ChunkOptions(max_chars=100, overlap_chars=10)
        )
    with pytest.raises(FtwError):
        doc_ingest.chunk_sections(
            "kb.md", sections, options=doc_ingest.ChunkOptions(max_chars=200, overlap_chars=200)
        )

    splits = doc_ingest.assign_leak_safe_splits(chunks)
    train_g = {c.group_id for c in splits["train"]}
    valid_g = {c.group_id for c in splits["valid"]}
    test_g = {c.group_id for c in splits["test"]}
    assert train_g and valid_g and test_g
    assert train_g.isdisjoint(valid_g)
    assert train_g.isdisjoint(test_g)
    assert valid_g.isdisjoint(test_g)
    assert len(train_g | valid_g | test_g) == 10

    three_sections = sections[:3]
    three_chunks = doc_ingest.chunk_sections("three.md", three_sections, options=opts)
    three_splits = doc_ingest.assign_leak_safe_splits(three_chunks)
    assert all(three_splits[name] for name in ("train", "valid", "test"))


def test_write_chunks_as_distill_seeds_backup_symlink_and_shared_lock(tmp_path: Path) -> None:
    """写入前备份非空 seeds.jsonl、拒绝 symlink、兼容 load_seeds、持共享工程锁。"""
    root, proj_dir = _setup_workspace(tmp_path)
    seeds_path = proj_dir / distill_workbench.SEEDS_REL_PATH
    seeds_path.parent.mkdir(parents=True, exist_ok=True)
    old_content = '{"id": "old-001", "input": "旧种子"}\n'
    seeds_path.write_text(old_content, encoding="utf-8")

    # 共享工程锁可共存（模拟 live serve.http）
    chunks = [
        {
            "chunk_id": "abc123def456-000",
            "group_id": "abc123def456",
            "section_title": "S1",
            "text": "内容一",
        },
        {
            "chunk_id": "fedcba654321-000",
            "group_id": "fedcba654321",
            "section_title": "S2",
            "text": "内容二",
        },
    ]
    with locks.acquire(root, (f"{locks.SHARED_PREFIX}{runner.project_lock('demo')}",)):
        result = doc_ingest.write_chunks_as_distill_seeds(
            root, "demo", chunks, instruction_prefix="请根据以下段落生成问答："
        )
    assert result["ok"] is True
    assert result["written"] == 2
    assert result["group_count"] == 2
    assert result["backup_path"] is not None
    backup_file = proj_dir / result["backup_path"]
    assert backup_file.name.startswith("seeds.bak-")
    assert backup_file.read_text(encoding="utf-8") == old_content

    loaded = distill_workbench.load_seeds(root, "demo")
    assert loaded["count"] == 2
    assert loaded["seeds"][0]["id"] == "abc123def456-000"
    assert loaded["seeds"][0]["input"].startswith("请根据以下段落生成问答：\n\n内容一")

    # 拒绝符号链接 seeds.jsonl
    outside = tmp_path / "outside.jsonl"
    outside.write_text("keep", encoding="utf-8")
    seeds_path.unlink()
    seeds_path.symlink_to(outside)
    with pytest.raises(FtwError):
        doc_ingest.write_chunks_as_distill_seeds(root, "demo", chunks)
    assert outside.read_text(encoding="utf-8") == "keep"


def test_api_doc_engines_and_parse_and_payload_too_large(tmp_path: Path) -> None:
    """API：doc-engines、parse 预览（含代码块不切节）、超 20 MiB 返回 HTTP 413。"""
    root, _proj_dir = _setup_workspace(tmp_path)
    client = TestClient(create_app(root))

    eng_resp = client.get("/api/data/doc-engines")
    assert eng_resp.status_code == 200
    eng_body = eng_resp.json()
    assert eng_body["builtin"] is True
    assert isinstance(eng_body["docling"], bool)
    assert isinstance(eng_body["mineru"], bool)
    assert ".docx" in eng_body["supported_extensions"]
    assert ".pdf" in eng_body["supported_extensions"]

    md_content = (
        "# 第一节\n```bash\n# 注释\necho ok\n```\n正文一。\n\n"
        "# 第二节\n正文二。\n\n# 第三节\n正文三。\n"
    ).encode()
    parse_resp = client.post(
        "/api/projects/demo/data/documents/parse",
        files={"file": ("知识库.md", md_content, "text/markdown")},
        data={"engine": "auto", "max_chars": "1500", "overlap_chars": "150"},
    )
    assert parse_resp.status_code == 200
    body = parse_resp.json()
    assert body["filename"] == "知识库.md"
    assert body["format"] == "md"
    assert body["engine_used"] == "builtin"
    assert body["sections_count"] == 3
    assert body["chunks_count"] == 3
    assert body["group_count"] == 3
    assert body["split_preview"] == {"train": 1, "valid": 1, "test": 1}
    assert len(body["preview_chunks"]) == 3
    assert body["warnings"] == []

    # 不支持的后缀 -> 422
    bad_resp = client.post(
        "/api/projects/demo/data/documents/parse",
        files={"file": ("bad.exe", b"mz", "application/octet-stream")},
    )
    assert bad_resp.status_code == 422

    # 精确超过 20 MiB（20 MiB + 1 byte）-> 413 Problem Details
    over_one = b"a" * (doc_ingest.MAX_DOC_BYTES + 1)
    big_resp_1 = client.post(
        "/api/projects/demo/data/documents/parse",
        files={"file": ("huge.txt", over_one, "text/plain")},
    )
    assert big_resp_1.status_code == 413
    assert big_resp_1.headers["content-type"].startswith("application/problem+json")

    # 明显超过 20 MiB -> 流式/Content-Length 拦截 413
    much_bigger = b"a" * (doc_ingest.MAX_DOC_BYTES + 200_000)
    big_resp_2 = client.post(
        "/api/projects/demo/data/documents/parse",
        files={"file": ("huge2.txt", much_bigger, "text/plain")},
    )
    assert big_resp_2.status_code == 413


def test_api_doc_to_seeds_backup_idempotency_and_conflict(tmp_path: Path) -> None:
    """API：to-seeds 备份旧版、首次 201、同键重放 200+replayed=True、异体同键 409。"""
    root, proj_dir = _setup_workspace(tmp_path)
    seeds_path = proj_dir / distill_workbench.SEEDS_REL_PATH
    seeds_path.parent.mkdir(parents=True, exist_ok=True)
    seeds_path.write_text('{"id": "legacy", "input": "旧记录"}\n', encoding="utf-8")

    client = TestClient(create_app(root))
    payload = {
        "chunks": [
            {
                "chunk_id": "111122223333-000",
                "group_id": "111122223333",
                "section_title": "安装",
                "text": "运行 uv sync 安装依赖。",
            }
        ],
        "instruction_prefix": "提取问题：",
    }
    headers = {"Idempotency-Key": "doc-seeds-key-1"}

    first = client.post(
        "/api/projects/demo/data/documents/to-seeds", headers=headers, json=payload
    )
    assert first.status_code == 201
    first_body = first.json()
    assert first_body["ok"] is True
    assert first_body["written"] == 1
    assert first_body["group_count"] == 1
    assert first_body["replayed"] is False
    assert first_body["backup_path"].startswith("distill/tasks/seeds.bak-")
    assert (proj_dir / first_body["backup_path"]).read_text(encoding="utf-8") == (
        '{"id": "legacy", "input": "旧记录"}\n'
    )
    written_rows = [
        json.loads(line)
        for line in seeds_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert written_rows[0]["id"] == "111122223333-000"

    replay = client.post(
        "/api/projects/demo/data/documents/to-seeds", headers=headers, json=payload
    )
    assert replay.status_code == 200
    replay_body = replay.json()
    assert replay_body["replayed"] is True
    assert replay_body["backup_path"] == first_body["backup_path"]

    diff_payload = {**payload, "instruction_prefix": "换一个前缀："}
    conflict = client.post(
        "/api/projects/demo/data/documents/to-seeds", headers=headers, json=diff_payload
    )
    assert conflict.status_code == 409


def test_api_multipart_lf_quoted_chunk_seam_and_malformed(tmp_path: Path) -> None:
    """API：LF-only 边界、引号边界、跨 64 KiB 块边界、缺闭合边界、重复 file 与非法编码。"""
    root, _proj_dir = _setup_workspace(tmp_path)
    client = TestClient(create_app(root))

    # 1) LF-only boundary + \n\n 头部结束符 + 引号 boundary
    lf_boundary = "lf-bound-01"
    lf_body = (
        f"--{lf_boundary}\n"
        'Content-Disposition: form-data; name="file"; filename="lf.md"\n'
        "Content-Type: text/markdown\n\n"
        "# LF 标题\nLF 正文内容。\n"
        f"--{lf_boundary}\n"
        'Content-Disposition: form-data; name="engine"\n\n'
        "builtin\n"
        f"--{lf_boundary}--\n"
    ).encode()
    lf_resp = client.post(
        "/api/projects/demo/data/documents/parse",
        content=lf_body,
        headers={"Content-Type": f'multipart/form-data; boundary="{lf_boundary}"'},
    )
    assert lf_resp.status_code == 200
    lf_json = lf_resp.json()
    assert lf_json["filename"] == "lf.md"
    assert lf_json["sections_count"] == 1
    assert lf_json["preview_chunks"][0]["text"] == "LF 正文内容。"

    # 2) 边界跨越 64 KiB 读取块接缝（CRLF 与 LF 接缝）
    seam_boundary = "seam-bound-64k"
    header_part = (
        f"--{seam_boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="seam.txt"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    ).encode()
    # 让接下来的 \r\n--seam-bound-64k 正好横跨 65536 字节接缝
    pad_len = 65536 - len(header_part) - 4
    seam_body = (
        header_part
        + (b"A" * pad_len)
        + f"\r\n--{seam_boundary}\r\n"
        'Content-Disposition: form-data; name="max_chars"\r\n\r\n'
        "2000\r\n"
        f"--{seam_boundary}--\r\n".encode()
    )
    seam_resp = client.post(
        "/api/projects/demo/data/documents/parse",
        content=seam_body,
        headers={"Content-Type": f"multipart/form-data; boundary={seam_boundary}"},
    )
    assert seam_resp.status_code == 200
    assert seam_resp.json()["filename"] == "seam.txt"
    assert seam_resp.json()["chunks_count"] >= 1

    # 3) 缺少闭合边界（末尾是 --boundary 而非 --boundary--）-> 422
    unclosed_body = (
        f"--{lf_boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="a.md"\r\n\r\n'
        "# H\nhello\r\n"
        f"--{lf_boundary}\r\n"
    ).encode()
    unclosed_resp = client.post(
        "/api/projects/demo/data/documents/parse",
        content=unclosed_body,
        headers={"Content-Type": f"multipart/form-data; boundary={lf_boundary}"},
    )
    assert unclosed_resp.status_code == 422

    # 4) 重复 file 字段 -> 422
    dup_body = (
        f"--{lf_boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="a.md"\r\n\r\n'
        "one\r\n"
        f"--{lf_boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="b.md"\r\n\r\n'
        "two\r\n"
        f"--{lf_boundary}--\r\n"
    ).encode()
    dup_resp = client.post(
        "/api/projects/demo/data/documents/parse",
        content=dup_body,
        headers={"Content-Type": f"multipart/form-data; boundary={lf_boundary}"},
    )
    assert dup_resp.status_code == 422

    # 5) get_filename 触发 LookupError -> 422 而非 500
    bad_charset_body = (
        f"--{lf_boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="bad.md"\r\n\r\n'
        "hello\r\n"
        f"--{lf_boundary}--\r\n"
    ).encode()

    def _raise_lookup(_self: email.message.Message) -> str:
        raise LookupError("unknown encoding: no-such-enc")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(email.message.Message, "get_filename", _raise_lookup)
        bad_charset_resp = client.post(
            "/api/projects/demo/data/documents/parse",
            content=bad_charset_body,
            headers={"Content-Type": f"multipart/form-data; boundary={lf_boundary}"},
        )
    assert bad_charset_resp.status_code == 422


def test_parse_docx_spoofed_zero_sizes_encrypted_corrupt_and_utf16_dtd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DOCX：伪造 compress_size=0/file_size=0、加密、损坏/EOF、UTF-16 DTD 均转 EXIT_PARSE。"""
    valid_docx = _docx_bytes([("Heading1", "H"), (None, "body text")])

    # 1) 伪造 compress_size=0, file_size=0：真实 zipfile 触发 Bad CRC-32 -> EXIT_PARSE；
    #    若流仍产出字节则在 _read_docx_document_xml 命中 compress_size=0 硬限。
    orig_infolist = zipfile.ZipFile.infolist

    def _spoof_infolist(self: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
        infos = orig_infolist(self)
        for info in infos:
            if info.filename == "word/document.xml":
                info.compress_size = 0
                info.file_size = 0
        return infos

    with monkeypatch.context() as mp:
        mp.setattr(zipfile.ZipFile, "infolist", _spoof_infolist)
        with pytest.raises(FtwError) as real_spoof_err:
            doc_ingest.parse_docx_bytes(valid_docx)
        assert real_spoof_err.value.code == EXIT_PARSE

        mp.setattr(
            zipfile.ZipFile,
            "open",
            lambda _self, _name, _mode="r": io.BytesIO(b"A" * 1024),
        )
        with pytest.raises(FtwError) as spoof_err:
            doc_ingest.parse_docx_bytes(valid_docx)
        assert spoof_err.value.code == EXIT_PARSE
        assert "compress_size=0" in spoof_err.value.message

    # 2) 加密 ZIP 抛出 RuntimeError -> EXIT_PARSE
    def _raise_encrypted(self: zipfile.ZipFile, name: Any, mode: str = "r") -> Any:
        raise RuntimeError("File is encrypted, password required for extraction")

    with monkeypatch.context() as mp:
        mp.setattr(zipfile.ZipFile, "open", _raise_encrypted)
        with pytest.raises(FtwError) as enc_err:
            doc_ingest.parse_docx_bytes(valid_docx)
        assert enc_err.value.code == EXIT_PARSE

    # 3) 损坏/截断 ZIP -> EXIT_PARSE
    with pytest.raises(FtwError) as bad_err:
        doc_ingest.parse_docx_bytes(valid_docx[:40])
    assert bad_err.value.code == EXIT_PARSE

    # 4) EOFError -> EXIT_PARSE
    def _raise_eof(self: zipfile.ZipFile, name: Any, mode: str = "r") -> Any:
        raise EOFError("unexpected end of stream")

    with monkeypatch.context() as mp:
        mp.setattr(zipfile.ZipFile, "open", _raise_eof)
        with pytest.raises(FtwError) as eof_err:
            doc_ingest.parse_docx_bytes(valid_docx)
        assert eof_err.value.code == EXIT_PARSE

    # 5) UTF-16LE 与 UTF-16BE 编码的 DOCTYPE / ENTITY 声明均被拦截
    dtd_text = (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<!DOCTYPE foo [<!ENTITY xxe "boom">]>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body></w:document>"
    )
    for enc in ("utf-16-le", "utf-16-be", "utf-16"):
        with pytest.raises(FtwError) as dtd_err:
            doc_ingest.parse_docx_bytes(_docx_bytes([], xml_override=dtd_text.encode(enc)))
        assert dtd_err.value.code == EXIT_PARSE
        assert "DOCTYPE" in dtd_err.value.message


def test_seed_validation_reuses_sample_id_and_rejects_nul_group_id(tmp_path: Path) -> None:
    """种子写入复用 validate_sample_id 拦截 '..'，并拦截 group_id 中的空字节。"""
    root, _proj_dir = _setup_workspace(tmp_path)
    for bad_id in (".", "..", "a..b"):
        with pytest.raises(FtwError) as id_err:
            doc_ingest.write_chunks_as_distill_seeds(
                root, "demo", [{"chunk_id": bad_id, "text": "正文"}]
            )
        assert id_err.value.code == EXIT_PARSE

    with pytest.raises(FtwError) as grp_err:
        doc_ingest.write_chunks_as_distill_seeds(
            root, "demo", [{"chunk_id": "ok-1", "group_id": "g\x00bad", "text": "正文"}]
        )
    assert grp_err.value.code == EXIT_PARSE
