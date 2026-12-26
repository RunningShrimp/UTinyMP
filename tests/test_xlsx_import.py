"""M1-C Task 1 测试：多 Sheet .xlsx 安全导入、模板下载、示例加载与低样本守卫。"""

from __future__ import annotations

import io
import json
import struct
import zipfile
from datetime import date, datetime
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from fastapi.testclient import TestClient

from ftflow.api import app as app_module
from ftflow.api.app import create_app
from ftflow.core import importer, jobs, locks, runner
from ftflow.core.errors import EXIT_CONCURRENT, EXIT_PARSE, EXIT_QUALITY_GATE, FtwError
from ftflow.core.workspace import init_workspace, new_project


def _make_workspace(tmp_path: Path) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    proj = new_project(tmp_path, "demo", "客服问答", None)
    return tmp_path, proj


def _fake_start(root: Path, name: str, kind: str, command: str, **kwargs: object) -> jobs.Job:
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, name, kind, command, f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)
    return jobs.get_job(root, job_id)


def _save_minimal_xlsx(path: Path, rows_by_sheet: dict[str, list[list[Any]]]) -> Path:
    wb = openpyxl.Workbook()
    first = True
    for sheet_name, rows in rows_by_sheet.items():
        ws = wb.active if first else wb.create_sheet(title=sheet_name)
        assert ws is not None
        ws.title = sheet_name
        first = False
        for row in rows:
            ws.append(row)
    wb.save(path)
    wb.close()
    return path


def _inject_cached_formula(path: Path, sheet_xml: str, formula: str, cached: str) -> None:
    """在工作表 XML 中写入带缓存值的公式单元格，验证 data_only=True 读取。"""
    with zipfile.ZipFile(path, "r") as zin:
        items = [(info, zin.read(info.filename)) for info in zin.infolist()]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in items:
            if info.filename == sheet_xml:
                xml_text = data.decode("utf-8").replace(
                    "<t>__FORMULA__</t>", ""
                )
                xml_text = xml_text.replace(
                    't="inlineStr"><is></is>',
                    f"><f>{formula}</f><v>{cached}</v>",
                )
                xml_text = xml_text.replace(
                    "<v>__FORMULA__</v>",
                    f"<f>{formula}</f><v>{cached}</v>",
                )
                data = xml_text.encode("utf-8")
            zout.writestr(info, data)


def _patch_zip_member(
    src: Path, dst: Path, extra_entries: list[tuple[zipfile.ZipInfo, bytes]]
) -> Path:
    with zipfile.ZipFile(src, "r") as zin:
        existing = [(info, zin.read(info.filename)) for info in zin.infolist()]
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in existing:
            zout.writestr(info, data)
        for info, data in extra_entries:
            zout.writestr(info, data)
    return dst


def _spoof_zip_bomb(dst: Path, payload: bytes) -> Path:
    """构造真实压缩率 >100:1 但中央目录/本地头声明 file_size 与 compress_size 被伪造的 zip。"""
    raw_buf = io.BytesIO()
    with zipfile.ZipFile(raw_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/worksheets/sheet1.xml", payload)
    blob = bytearray(raw_buf.getvalue())
    # 在本地文件头 (PK\x03\x04) 与中央目录 (PK\x01\x02) 中伪造 compress_size=99999999, file_size=123
    lfh = blob.find(b"PK\x03\x04")
    struct.pack_into("<II", blob, lfh + 18, 99_999_999, 123)
    cdh = blob.find(b"PK\x01\x02")
    struct.pack_into("<II", blob, cdh + 20, 99_999_999, 123)
    dst.write_bytes(blob)
    return dst


def test_resolve_xlsx_sheet_validates_before_openpyxl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ws, proj = _make_workspace(tmp_path)
    src = _save_minimal_xlsx(tmp_path / "ok.xlsx", {"Data": [["prompt", "response"], ["a", "b"]]})
    calls: list[str] = []
    orig_validate = importer._validate_xlsx_archive
    orig_load = importer.openpyxl.load_workbook

    def spy_validate(path: Path) -> None:
        calls.append("validate")
        orig_validate(path)

    def spy_load(*args: Any, **kwargs: Any) -> Any:
        calls.append("load")
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(importer, "_validate_xlsx_archive", spy_validate)
    monkeypatch.setattr(importer.openpyxl, "load_workbook", spy_load)
    assert importer.resolve_xlsx_sheet(src) == "Data"
    assert calls == ["validate", "load"]

    calls.clear()
    importer.preview_upload(src)
    assert calls[0] == "validate"
    assert calls == ["validate", "load"]

    calls.clear()
    importer.run_import(proj, src)
    assert calls[0] == "validate"
    assert "load" in calls
    for idx, event in enumerate(calls):
        if event == "load":
            assert idx > 0 and calls[idx - 1] == "validate"

    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not a zip archive")
    calls.clear()
    with pytest.raises(FtwError) as err:
        importer.resolve_xlsx_sheet(bad)
    assert err.value.code == EXIT_PARSE
    assert calls == ["validate"]


def test_xlsx_multisheet_default_resolution_coercion_headers_and_row_numbers(
    tmp_path: Path,
) -> None:
    _ws, proj = _make_workspace(tmp_path)
    xlsx = tmp_path / "multi.xlsx"
    _save_minimal_xlsx(
        xlsx,
        {
            "Cover": [],
            "Data": [
                ["prompt", None, "response", "prompt", 123],
                [True, 42.0, 3.14, "dup", date(2026, 12, 26)],
                [None, None, None, None, None],
                ["bad_only_prompt", "x", "", "y", datetime(2026, 12, 26, 10, 30)],
                ["__FORMULA__", "ok", "ans", "dup2", 7],
            ],
            "Other": [["prompt", "response"], ["other_q", "other_a"]],
        },
    )
    _inject_cached_formula(xlsx, "xl/worksheets/sheet2.xml", "1+1", "2")

    # 直接验证标量转换顺序（bool 先于 int、isfinite 先于 is_integer）。
    assert importer._coerce_xlsx_cell(None) == ""
    assert importer._coerce_xlsx_cell(True) == "true"
    assert importer._coerce_xlsx_cell(False) == "false"
    assert importer._coerce_xlsx_cell(42.0) == "42"
    assert importer._coerce_xlsx_cell(3.14) == "3.14"
    assert importer._coerce_xlsx_cell(float("nan")) == ""
    assert importer._coerce_xlsx_cell(float("inf")) == ""
    assert importer._coerce_xlsx_cell(float("-inf")) == ""
    assert importer._coerce_xlsx_cell(date(2026, 12, 26)) == "2026-12-26"
    assert importer._coerce_xlsx_cell(datetime(2026, 12, 26, 8, 9)) == "2026-12-26T08:09:00"
    with pytest.raises(FtwError) as big_cell:
        importer._coerce_xlsx_cell("a" * (importer.XLSX_MAX_CELL_BYTES + 1))
    assert big_cell.value.code == EXIT_PARSE

    # 默认选首个非空 Sheet（跳过空 Cover，选中 Data）。
    preview = importer.preview_upload(xlsx)
    assert preview["selected_sheet"] == "Data"
    assert [s["name"] for s in preview["sheets"]] == ["Cover", "Data", "Other"]
    assert preview["sheets"][0]["is_empty"] is True
    assert preview["columns"] == ["prompt", "col_2", "response", "prompt_2", "123"]
    assert preview["preview_rows"][0]["prompt"] == "true"
    assert preview["preview_rows"][0]["col_2"] == "42"
    assert preview["preview_rows"][0]["response"] == "3.14"
    assert preview["preview_rows"][0]["123"] == "2026-12-26T00:00:00"
    assert preview["preview_rows"][2]["prompt"] == "2"

    first = importer.run_import(proj, xlsx)
    assert first["status"] == "imported"
    assert first["sheet"] == "Data"
    assert first["rows"] == 2
    assert first["rejected"] == 1
    assert first["readiness"]["status"] == "blocked"
    # 行 1=表头, 行 2=true/3.14, 行 3=全空(跳过), 行 4=bad_only_prompt(拒绝)
    assert first["rejected_samples"][0]["line"] == 4
    assert "bad_only_prompt" in first["rejected_samples"][0]["raw"]

    # 显式传 sheet="Data" 与 sheet=None 解析后命中同一判重口径。
    dup = importer.run_import(proj, xlsx, options=importer.ImportOptions(sheet="Data"))
    assert dup["status"] == "duplicate"
    assert dup["sheet"] == "Data"


def test_xlsx_all_empty_workbook_and_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = _save_minimal_xlsx(tmp_path / "empty.xlsx", {"First": [], "Second": []})
    preview = importer.preview_upload(empty)
    assert preview["selected_sheet"] == "First"
    assert preview["preview_rows"] == []
    assert preview["readiness"]["status"] == "blocked"
    assert any("空" in msg for msg in preview["warnings"])

    normal = _save_minimal_xlsx(
        tmp_path / "wide.xlsx", {"S1": [["a", "b", "c"], ["1", "2", "3"]]}
    )
    monkeypatch.setattr(importer, "XLSX_MAX_COLUMNS", 2)
    with pytest.raises(FtwError) as col_err:
        importer.preview_upload(normal)
    assert col_err.value.code == EXIT_PARSE

    monkeypatch.setattr(importer, "XLSX_MAX_COLUMNS", 128)
    monkeypatch.setattr(importer, "XLSX_MAX_ROWS", 1)
    with pytest.raises(FtwError) as row_err:
        importer.preview_upload(normal)
    assert row_err.value.code == EXIT_PARSE

    monkeypatch.setattr(importer, "XLSX_MAX_ROWS", 200_000)
    monkeypatch.setattr(importer, "XLSX_MAX_SHEETS", 1)
    two_sheets = _save_minimal_xlsx(tmp_path / "two.xlsx", {"A": [["x"]], "B": [["y"]]})
    with pytest.raises(FtwError) as sheet_err:
        importer.resolve_xlsx_sheet(two_sheets)
    assert sheet_err.value.code == EXIT_PARSE


def test_xlsx_security_stream_bomb_encrypted_dup_macro_symlink_and_utf16_xxe(
    tmp_path: Path,
) -> None:
    base = _save_minimal_xlsx(tmp_path / "base.xlsx", {"Sheet1": [["prompt", "response"]]})

    # 1) 非 ZIP 文件
    fake = tmp_path / "fake.xlsx"
    fake.write_text("hello", encoding="utf-8")
    with pytest.raises(FtwError) as err:
        importer.preview_upload(fake)
    assert err.value.code == EXIT_PARSE

    # 2) 加密成员 (flag_bits & 0x1)：writestr 会清零加密位，故在头字节中置位。
    enc = _patch_zip_member(base, tmp_path / "enc.xlsx", [(zipfile.ZipInfo("xl/secret.xml"), b"x")])
    enc_blob = bytearray(enc.read_bytes())
    lfh = enc_blob.rfind(b"PK\x03\x04")
    cdh = enc_blob.rfind(b"PK\x01\x02")
    flags_lfh = struct.unpack_from("<H", enc_blob, lfh + 6)[0]
    flags_cdh = struct.unpack_from("<H", enc_blob, cdh + 8)[0]
    struct.pack_into("<H", enc_blob, lfh + 6, flags_lfh | 0x1)
    struct.pack_into("<H", enc_blob, cdh + 8, flags_cdh | 0x1)
    enc.write_bytes(enc_blob)
    with pytest.raises(FtwError) as err:
        importer.preview_upload(enc)
    assert err.value.code == EXIT_PARSE

    # 3) 重复成员名
    dup = _patch_zip_member(
        base, tmp_path / "dup.xlsx", [(zipfile.ZipInfo("xl/workbook.xml"), b"<x/>")]
    )
    with pytest.raises(FtwError) as err:
        importer.preview_upload(dup)
    assert err.value.code == EXIT_PARSE

    # 4) 符号链接成员 (0o120000)
    sym_info = zipfile.ZipInfo("xl/link.xml")
    sym_info.external_attr = 0o120777 << 16
    sym = _patch_zip_member(base, tmp_path / "sym.xlsx", [(sym_info, b"../etc/passwd")])
    with pytest.raises(FtwError) as err:
        importer.preview_upload(sym)
    assert err.value.code == EXIT_PARSE

    # 5) 路径穿越 / 绝对路径 / 反斜杠 / 盘符 / 宏文件
    bad_names = [
        "../evil.xml",
        "/abs.xml",
        "xl\\evil.xml",
        "C:/evil.xml",
        "xl/vbaProject.bin",
        "xl/vbaProject2.bin",
        "xl/custom_vbaProject.bin",
        "xl/macrosheets/sheet1.xml",
        "xl/legacy.xlm",
    ]
    for idx, bad_name in enumerate(bad_names):
        crafted = _patch_zip_member(
            base, tmp_path / f"bad_{idx}.xlsx", [(zipfile.ZipInfo(bad_name), b"x")]
        )
        with pytest.raises(FtwError) as err:
            importer.preview_upload(crafted)
        assert err.value.code == EXIT_PARSE, f"failed to reject {bad_name}"

    # 6) 伪造 ZipInfo.file_size 与 compress_size 的炸弹（真实流式计数拦截）
    bomb = _spoof_zip_bomb(tmp_path / "bomb.xlsx", b"<x>" + b"A" * 512_000 + b"</x>")
    with pytest.raises(FtwError) as err:
        importer.preview_upload(bomb)
    assert err.value.code == EXIT_PARSE

    # 7) UTF-16 / UTF-32 BOM 与声明 XXE
    xxe_payloads = [
        "\ufeff<!DOCTYPE foo [<!ENTITY x 'y'>]><a/>".encode("utf-16-le"),
        "\ufeff<!DOCTYPE foo><a/>".encode("utf-16-be"),
        "\ufeff<!ENTITY x 'y'><a/>".encode("utf-32-le"),
        b'<?xml version="1.0" encoding="utf-16"?><a/>',
        b"<\x00?\x00x\x00m\x00l\x00",
        b"<!DOCTYPE foo><a/>",
        b"A" * (importer.READ_CHUNK_BYTES - 4) + b"<!ENTITY xxe SYSTEM 'file:///etc/passwd'>",
        b"\xff\xfe" + b"bad",
        b"\x80\x81\x82",
    ]
    for idx, payload in enumerate(xxe_payloads):
        xxe = _patch_zip_member(
            base, tmp_path / f"xxe_{idx}.xlsx", [(zipfile.ZipInfo("xl/extra.xml"), payload)]
        )
        with pytest.raises(FtwError) as err:
            importer.preview_upload(xxe)
        assert err.value.code == EXIT_PARSE, f"failed to reject xxe payload #{idx}"


def test_find_registered_checks_active_raw_id_and_sheet(tmp_path: Path) -> None:
    ws, proj = _make_workspace(tmp_path)
    xlsx = _save_minimal_xlsx(
        tmp_path / "sheets.xlsx",
        {
            "Sheet1": [["prompt", "response"], ["q1", "a1"], ["q2", "a2"], ["q3", "a3"]],
            "Sheet2": [
                ["prompt", "response"],
                ["s2q1", "s2a1"],
                ["s2q2", "s2a2"],
                ["s2q3", "s2a3"],
            ],
        },
    )
    r1 = importer.run_import(proj, xlsx, options=importer.ImportOptions(sheet="Sheet1"))
    assert r1["status"] == "imported"
    assert r1["sheet"] == "Sheet1"

    r_dup = importer.run_import(proj, xlsx, options=importer.ImportOptions(sheet="Sheet1"))
    assert r_dup["status"] == "duplicate"

    r2 = importer.run_import(proj, xlsx, options=importer.ImportOptions(sheet="Sheet2"))
    assert r2["status"] == "imported"
    assert r2["sheet"] == "Sheet2"
    assert r2["snapshot"] == "datasets/source/v001/raw.jsonl"

    # 切回 Sheet1 时 raw_v001 已归档，不能误判 duplicate。
    r3 = importer.run_import(proj, xlsx, options=importer.ImportOptions(sheet="Sheet1"))
    assert r3["status"] == "imported"
    assert r3["sheet"] == "Sheet1"
    assert r3["snapshot"] == "datasets/source/v002/raw.jsonl"

    # API 上传 + Sheet 切换预览 + 导入。
    client = TestClient(create_app(ws))
    up = client.post(
        "/api/projects/demo/data/upload",
        content=xlsx.read_bytes(),
        headers={"X-Filename": "sheets.xlsx"},
    )
    assert up.status_code == 200
    up_body = up.json()
    assert up_body["selected_sheet"] == "Sheet1"
    assert up_body["readiness"]["status"] == "low"
    upload_id = up_body["upload_id"]

    sw = client.get(
        f"/api/projects/demo/data/uploads/{upload_id}/preview", params={"sheet": "Sheet2"}
    )
    assert sw.status_code == 200
    assert sw.json()["selected_sheet"] == "Sheet2"
    assert sw.json()["preview_rows"][0]["prompt"] == "s2q1"

    assert client.get("/api/projects/demo/data/uploads/../bad/preview").status_code in (400, 404)
    assert client.get("/api/projects/demo/data/uploads/upl-000000000000/preview").status_code == 404
    assert (
        client.get(
            f"/api/projects/demo/data/uploads/{upload_id}/preview", params={"sheet": "NoSuch"}
        ).status_code
        == 422
    )

    imp = client.post(
        "/api/projects/demo/data/import",
        json={"upload_id": upload_id, "format": "xlsx", "sheet": "Sheet2"},
        headers={"Idempotency-Key": "xlsx-imp-1"},
    )
    assert imp.status_code == 200
    imp_body = imp.json()
    assert imp_body["sheet"] == "Sheet2"
    assert imp_body["status"] == "imported"
    assert imp_body["readiness"]["status"] == "low"
    assert imp_body["rejected_samples"] == []


def test_templates_download_and_tutorial_into_project_lock_release(tmp_path: Path) -> None:
    ws, proj = _make_workspace(tmp_path)
    client = TestClient(create_app(ws))

    for fmt in ("csv", "jsonl", "xlsx"):
        resp = client.get(f"/api/data/templates/{fmt}")
        assert resp.status_code == 200
        assert "attachment;" in resp.headers["content-disposition"]
        tpl_path = tmp_path / f"tpl.{fmt}"
        tpl_path.write_bytes(resp.content)
        report = importer.run_import(proj, tpl_path, fmt=fmt)
        assert report["rows"] == 3
    assert client.get("/api/data/templates/pdf").status_code == 422

    # guarded 模式要求 Bearer token。
    guarded_client = TestClient(create_app(ws, token="tok-123"))
    assert guarded_client.get("/api/data/templates/xlsx").status_code == 401
    ok_tpl = guarded_client.get(
        "/api/data/templates/xlsx", headers={"Authorization": "Bearer tok-123"}
    )
    assert ok_tpl.status_code == 200

    # 活跃任务时，tutorial 与 import 均返回 409/17 且释放幂等键，任务结束后同键可重试成功。
    job_id = jobs.next_id()
    jobs.create_job(ws, job_id, "demo", "data.build", "echo hi", f"state/logs/{job_id}.log")
    jobs.mark_running(ws, job_id)

    busy_tut = client.post(
        "/api/projects/demo/data/sample/tutorial", headers={"Idempotency-Key": "tut-1"}
    )
    assert busy_tut.status_code == 409
    assert busy_tut.json()["code"] == EXIT_CONCURRENT

    csv_bytes = b"prompt,response\nq1,a1\nq2,a2\nq3,a3\n"
    up = client.post(
        "/api/projects/demo/data/upload",
        content=csv_bytes,
        headers={"X-Filename": "sample.csv"},
    ).json()
    busy_imp = client.post(
        "/api/projects/demo/data/import",
        json={"upload_id": up["upload_id"]},
        headers={"Idempotency-Key": "imp-retry-1"},
    )
    assert busy_imp.status_code == 409
    assert busy_imp.json()["code"] == EXIT_CONCURRENT

    # 结束活跃任务后，用同一 Idempotency-Key 重试均成功。
    jobs.mark_finished(ws, job_id, 0)

    # 持锁冲突也应返回 409/17 并释放幂等键。
    with locks.acquire(ws, (runner.project_lock("demo"),)):
        locked_tut = client.post(
            "/api/projects/demo/data/sample/tutorial", headers={"Idempotency-Key": "tut-1"}
        )
        assert locked_tut.status_code == 409
        assert locked_tut.json()["code"] == EXIT_CONCURRENT

    ok_tut = client.post(
        "/api/projects/demo/data/sample/tutorial", headers={"Idempotency-Key": "tut-1"}
    )
    assert ok_tut.status_code == 200
    assert ok_tut.json()["rows"] == 20
    assert ok_tut.json()["readiness"]["status"] == "ready"
    assert (proj / "reports" / "profile.json").is_file()

    ok_tut_replay = client.post(
        "/api/projects/demo/data/sample/tutorial", headers={"Idempotency-Key": "tut-1"}
    )
    assert ok_tut_replay.status_code == 200
    assert ok_tut_replay.json()["replayed"] is True

    ok_imp = client.post(
        "/api/projects/demo/data/import",
        json={"upload_id": up["upload_id"]},
        headers={"Idempotency-Key": "imp-retry-1"},
    )
    assert ok_imp.status_code == 200
    assert ok_imp.json()["rows"] == 3


def test_readiness_tiers_and_prebuild_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert importer.assess_readiness(0)["status"] == "blocked"
    assert importer.assess_readiness(2)["status"] == "blocked"
    assert importer.assess_readiness(3)["status"] == "low"
    assert importer.assess_readiness(19)["status"] == "low"
    assert importer.assess_readiness(20)["status"] == "ready"

    ws, proj = _make_workspace(tmp_path)
    monkeypatch.setattr(app_module.service, "start_detached", _fake_start)
    client = TestClient(create_app(ws))

    # 无 raw.jsonl 时放行 202（保留 test_api_actions.py 契约）。
    no_raw = client.post(
        "/api/projects/demo/runs",
        json={"kind": "data.build"},
        headers={"Idempotency-Key": "run-empty"},
    )
    assert no_raw.status_code == 202
    jobs.mark_finished(ws, no_raw.json()["job"]["id"], 0)

    # 导入 2 行：导入成功，readiness=blocked；POST /runs 返 422 code=5 + readiness。
    csv2 = b"prompt,response\nq1,a1\nq2,a2\n"
    up = client.post(
        "/api/projects/demo/data/upload", content=csv2, headers={"X-Filename": "two.csv"}
    ).json()
    imp = client.post(
        "/api/projects/demo/data/import",
        json={"upload_id": up["upload_id"]},
        headers={"Idempotency-Key": "imp-2"},
    )
    assert imp.status_code == 200
    assert imp.json()["readiness"]["status"] == "blocked"

    blocked = client.post(
        "/api/projects/demo/runs",
        json={"kind": "data.build"},
        headers={"Idempotency-Key": "run-2"},
    )
    assert blocked.status_code == 422
    body = blocked.json()
    assert body["code"] == EXIT_QUALITY_GATE
    assert body["readiness"]["status"] == "blocked"
    assert body["readiness"]["rows"] == 2

    # 补到 3 行（含空行验证 count_effective_rows）后，同一幂等键可重试并成功放行。
    raw_path = proj / "datasets" / "source" / "raw.jsonl"
    extra = json.dumps(
        {"messages": [{"role": "user", "content": "q3"}, {"role": "assistant", "content": "a3"}]},
        ensure_ascii=False,
    )
    raw_path.write_text(
        raw_path.read_text(encoding="utf-8") + "\n   \n" + extra + "\n", encoding="utf-8"
    )
    assert importer.count_effective_rows(raw_path) == 3

    allowed = client.post(
        "/api/projects/demo/runs",
        json={"kind": "data.build"},
        headers={"Idempotency-Key": "run-2"},
    )
    assert allowed.status_code == 202


def _build_content_types_override_xlsx(
    dst: Path,
    base: Path,
    *,
    part_name: str,
    part_bytes: bytes,
    override_content_type: str | None = None,
    default_ext: tuple[str, str] | None = None,
) -> Path:
    """在合法 xlsx 中改写 [Content_Types].xml 并注入非 .xml 扩展名部件。"""
    with zipfile.ZipFile(base, "r") as zin:
        items = [(info, zin.read(info.filename)) for info in zin.infolist()]
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in items:
            if info.filename == "[Content_Types].xml":
                text = data.decode("utf-8")
                extra = ""
                if override_content_type is not None:
                    extra += (
                        f'<Override PartName="/{part_name}" '
                        f'ContentType="{override_content_type}"/>'
                    )
                if default_ext is not None:
                    ext, ctype = default_ext
                    extra += f'<Default Extension="{ext}" ContentType="{ctype}"/>'
                data = text.replace("</Types>", extra + "</Types>").encode("utf-8")
            zout.writestr(info, data)
        zout.writestr(part_name, part_bytes)
    return dst


def test_xlsx_non_xml_part_xxe_billion_laughs_and_normalized_dups(tmp_path: Path) -> None:
    _ws, proj = _make_workspace(tmp_path)
    base = _save_minimal_xlsx(tmp_path / "base.xlsx", {"Sheet1": [["prompt", "response"]]})
    ws_ctype = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"

    billion_laughs = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE lolz [<!ENTITY lol "lol">'
        b'<!ENTITY lol1 "&lol;&lol;&lol;">'
        b'<!ENTITY lol2 "&lol1;&lol1;&lol1;">'
        b'<!ENTITY lol3 "&lol2;&lol2;&lol2;">'
        b'<!ENTITY lol4 "&lol3;&lol3;&lol3;">]>'
        b"<worksheet>&lol4;</worksheet>"
    )
    utf16_xxe = (
        '\ufeff<?xml version="1.0" encoding="utf-16"?>'
        '<!DOCTYPE foo [<!ENTITY x "EXPANDED">]>'
        "<worksheet>&x;</worksheet>"
    ).encode("utf-16-le")

    cases = [
        ("bl_dat.xlsx", "xl/sheet1.dat", billion_laughs, ws_ctype, None),
        ("utf16_dat.xlsx", "xl/sheet1.dat", utf16_xxe, ws_ctype, None),
        ("bl_default_dat.xlsx", "xl/sheet1.dat", b"<worksheet/>", None, ("dat", "application/xml")),
        ("bin_xml_ctype.xlsx", "xl/sheet1.bin", b"<worksheet/>", ws_ctype, None),
        ("unreg_dat_bl.xlsx", "xl/sheet1.dat", billion_laughs, None, None),
    ]
    for fname, part, payload, ov_ctype, def_ext in cases:
        crafted = _build_content_types_override_xlsx(
            tmp_path / fname,
            base,
            part_name=part,
            part_bytes=payload,
            override_content_type=ov_ctype,
            default_ext=def_ext,
        )
        with pytest.raises(FtwError) as p_err:
            importer.preview_upload(crafted)
        assert p_err.value.code == EXIT_PARSE, f"preview failed to reject {fname}"
        with pytest.raises(FtwError) as i_err:
            importer.run_import(proj, crafted)
        assert i_err.value.code == EXIT_PARSE, f"import failed to reject {fname}"

    # 规范化路径重复与点/空段绕过均须拒绝。
    for idx, dup_name in enumerate(("xl/./workbook.xml", "xl//workbook.xml", "xl/WORKBOOK.XML")):
        dup_zip = _patch_zip_member(
            base, tmp_path / f"norm_dup_{idx}.xlsx", [(zipfile.ZipInfo(dup_name), b"<x/>")]
        )
        with pytest.raises(FtwError) as d_err:
            importer.preview_upload(dup_zip)
        assert d_err.value.code == EXIT_PARSE, f"failed to reject {dup_name}"


def test_symlinks_in_staged_upload_and_tutorial_leaves_rejected(tmp_path: Path) -> None:
    from ftflow.core import tutorial
    from ftflow.core.errors import EXIT_CONFIG

    ws, proj = _make_workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.csv"
    secret.write_text("prompt,response\nsec,val\n", encoding="utf-8")

    client = TestClient(create_app(ws))
    uploads_dir = ws / "agent" / "uploads" / "demo"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    # 1) 符号链接暂存目录
    sym_dir = uploads_dir / "upl-aaaa11112222"
    sym_dir.symlink_to(outside)
    assert client.get("/api/projects/demo/data/uploads/upl-aaaa11112222/preview").status_code == 422
    assert (
        client.post(
            "/api/projects/demo/data/import",
            json={"upload_id": "upl-aaaa11112222"},
            headers={"Idempotency-Key": "sym-dir-1"},
        ).status_code
        == 422
    )

    # 2) 符号链接源文件与 meta.json
    leaf_dir = uploads_dir / "upl-bbbb11112222"
    leaf_dir.mkdir()
    (leaf_dir / "source.csv").symlink_to(secret)
    assert client.get("/api/projects/demo/data/uploads/upl-bbbb11112222/preview").status_code == 422
    assert (
        client.post(
            "/api/projects/demo/data/import",
            json={"upload_id": "upl-bbbb11112222"},
            headers={"Idempotency-Key": "sym-leaf-1"},
        ).status_code
        == 422
    )

    # 3) tutorial 叶子路径符号链接均须拒绝（EXIT_CONFIG）。
    leaf_paths = [
        proj / "datasets" / "source" / "sources.lock",
        proj / "datasets" / "source" / "import.json",
        proj / "datasets" / "source" / "raw.jsonl.tmp",
        proj / "project.yaml",
        proj / "reports" / "generation.md",
    ]
    for leaf in leaf_paths:
        backup = leaf.read_bytes() if leaf.exists() else None
        if leaf.exists():
            leaf.unlink()
        leaf.parent.mkdir(parents=True, exist_ok=True)
        leaf.symlink_to(secret)
        try:
            with pytest.raises(FtwError) as err:
                tutorial.import_tutorial_into_project(ws, "demo")
            assert err.value.code == EXIT_CONFIG, f"failed to reject symlink leaf {leaf}"
        finally:
            leaf.unlink()
            if backup is not None:
                leaf.write_bytes(backup)


def test_import_profile_runs_inside_dual_lock_json_total_and_cli_xlsx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftflow.cli import main as cli_main
    from ftflow.core import profile

    ws, _proj = _make_workspace(tmp_path)
    client = TestClient(create_app(ws))
    lock_held: list[bool] = []
    orig_profile = profile.generate_profile

    def spy_profile(project_dir: Path) -> dict[str, Any]:
        try:
            with locks.acquire(ws, (runner.project_lock("demo"),)):
                lock_held.append(False)
        except FtwError as exc:
            lock_held.append(exc.code == EXIT_CONCURRENT)
        return orig_profile(project_dir)

    monkeypatch.setattr(profile, "generate_profile", spy_profile)
    up = client.post(
        "/api/projects/demo/data/upload",
        content=b"prompt,response\nq1,a1\nq2,a2\nq3,a3\n",
        headers={"X-Filename": "lock.csv"},
    ).json()
    imp = client.post(
        "/api/projects/demo/data/import",
        json={"upload_id": up["upload_id"]},
        headers={"Idempotency-Key": "lock-prof-1"},
    )
    assert imp.status_code == 200
    assert lock_held == [True]

    # .json 预览 readiness 按真实总条数计算，而非 max_rows。
    big_json = tmp_path / "many.json"
    rows = [{"prompt": f"q{i}", "response": f"a{i}"} for i in range(25)]
    big_json.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    preview = importer.preview_upload(big_json, max_rows=5)
    assert preview["sample_count"] == 5
    assert preview["readiness"]["rows"] == 25
    assert preview["readiness"]["status"] == "ready"

    # CLI ftflow import 支持 --format xlsx。
    parser = cli_main.build_parser()
    parsed = parser.parse_args(["import", "demo", "--source", "a.xlsx", "--format", "xlsx"])
    assert parsed.format == "xlsx"


def _rewrite_workbook_rels_xlsx(
    dst: Path,
    base: Path,
    *,
    extra_rels: str = "",
    replace_sheet_target: str | None = None,
    extra_files: dict[str, bytes] | None = None,
    extra_content_types: str = "",
) -> Path:
    """改写 xl/_rels/workbook.xml.rels 并注入可选部件，验证 .rels 目标校验。"""
    with zipfile.ZipFile(base, "r") as zin:
        items = [(info, zin.read(info.filename)) for info in zin.infolist()]
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in items:
            if info.filename == "xl/_rels/workbook.xml.rels":
                text = data.decode("utf-8")
                if replace_sheet_target is not None:
                    text = text.replace(
                        'Target="worksheets/sheet1.xml"', f'Target="{replace_sheet_target}"'
                    )
                    text = text.replace(
                        'Target="/xl/worksheets/sheet1.xml"', f'Target="{replace_sheet_target}"'
                    )
                if extra_rels:
                    text = text.replace("</Relationships>", extra_rels + "</Relationships>")
                data = text.encode("utf-8")
            elif info.filename == "[Content_Types].xml" and extra_content_types:
                text = data.decode("utf-8")
                data = text.replace("</Types>", extra_content_types + "</Types>").encode("utf-8")
            zout.writestr(info, data)
        for fname, content in (extra_files or {}).items():
            zout.writestr(fname, content)
    return dst


def test_xlsx_rels_target_bypass_blocked_and_benign_media_hyperlink_allowed(
    tmp_path: Path,
) -> None:
    _ws, proj = _make_workspace(tmp_path)
    base = _save_minimal_xlsx(
        tmp_path / "base.xlsx",
        {"Sheet1": [["prompt", "response"], ["q1", "a1"], ["q2", "a2"], ["q3", "a3"]]},
    )
    billion_laughs = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE lolz [<!ENTITY lol "lol">'
        b'<!ENTITY lol1 "&lol;&lol;&lol;">'
        b'<!ENTITY lol2 "&lol1;&lol1;&lol1;">'
        b'<!ENTITY lol3 "&lol2;&lol2;&lol2;">'
        b'<!ENTITY lol4 "&lol3;&lol3;&lol3;">]>'
        b"<worksheet>&lol4;</worksheet>"
    )
    utf16_xxe = (
        '\ufeff<?xml version="1.0" encoding="utf-16"?>'
        '<!DOCTYPE foo [<!ENTITY x "EXPANDED">]>'
        "<worksheet>&x;</worksheet>"
    ).encode("utf-16-le")

    attack_cases = [
        (
            "bin_octet_utf16.xlsx",
            "sheet1.bin",
            {"xl/sheet1.bin": utf16_xxe},
            '<Override PartName="/xl/sheet1.bin" ContentType="application/octet-stream"/>',
        ),
        ("bin_no_ct_bl.xlsx", "sheet1.bin", {"xl/sheet1.bin": billion_laughs}, ""),
        ("png_no_ct_utf16.xlsx", "sheet1.png", {"xl/sheet1.png": utf16_xxe}, ""),
        ("encoded_bin_rel.xlsx", "sheet1.%62%69%6e", {"xl/sheet1.bin": billion_laughs}, ""),
    ]
    for fname, rel_target, files, ct_extra in attack_cases:
        crafted = _rewrite_workbook_rels_xlsx(
            tmp_path / fname,
            base,
            replace_sheet_target=rel_target,
            extra_files=files,
            extra_content_types=ct_extra,
        )
        with pytest.raises(FtwError) as p_err:
            importer.preview_upload(crafted)
        assert p_err.value.code == EXIT_PARSE, f"preview failed to reject {fname}"
        with pytest.raises(FtwError) as i_err:
            importer.run_import(proj, crafted)
        assert i_err.value.code == EXIT_PARSE, f"import failed to reject {fname}"

    # 合法工作簿：包含真实 PNG 图片关系与 External 超链接仍须正常放行。
    benign_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    benign_rels = (
        '<Relationship Id="rId90" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        'Target="media/image1.png"/>'
        '<Relationship Id="rId91" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
        'Target="https://example.com/docs" TargetMode="External"/>'
    )
    benign = _rewrite_workbook_rels_xlsx(
        tmp_path / "benign.xlsx",
        base,
        extra_rels=benign_rels,
        extra_files={"xl/media/image1.png": benign_png},
        extra_content_types='<Default Extension="png" ContentType="image/png"/>',
    )
    preview = importer.preview_upload(benign)
    assert preview["selected_sheet"] == "Sheet1"
    assert preview["sample_count"] == 3
    report = importer.run_import(proj, benign)
    assert report["status"] == "imported"
    assert report["rows"] == 3


def test_xlsx_layer1_layer2_binary_magic_target_mode_and_workbook_crosscheck(
    tmp_path: Path,
) -> None:
    _ws, proj = _make_workspace(tmp_path)
    base = _save_minimal_xlsx(
        tmp_path / "base.xlsx",
        {"Sheet1": [["prompt", "response"], ["q1", "a1"], ["q2", "a2"], ["q3", "a3"]]},
    )

    # 1) TargetMode 空格/小写绕过 & 非超链接使用 External 均须拒绝。
    mode_cases = [
        (
            "mode_space_ext.xlsx",
            '<Relationship Id="rId90" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
            'Target="/xl/sheet1.bin" TargetMode=" External "/>',
            None,
            {"xl/sheet1.bin": b"HP LaserJet\x00\x01\x02"},
        ),
        (
            "mode_lower_ext.xlsx",
            '<Relationship Id="rId90" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
            'Target="/xl/sheet1.bin" TargetMode="external"/>',
            None,
            {"xl/sheet1.bin": b"HP LaserJet\x00\x01\x02"},
        ),
        (
            "mode_ws_external.xlsx",
            '<Relationship Id="rId90" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="https://evil.example/s.xml" TargetMode="External"/>',
            None,
            {},
        ),
    ]
    for fname, rel_xml, replace_target, files in mode_cases:
        crafted = _rewrite_workbook_rels_xlsx(
            tmp_path / fname,
            base,
            extra_rels=rel_xml,
            replace_sheet_target=replace_target,
            extra_files=files,
        )
        with pytest.raises(FtwError) as p_err:
            importer.preview_upload(crafted)
        assert p_err.value.code == EXIT_PARSE, f"preview failed to reject {fname}"
        with pytest.raises(FtwError) as i_err:
            importer.run_import(proj, crafted)
        assert i_err.value.code == EXIT_PARSE, f"import failed to reject {fname}"

    # 2) image/printerSettings 伪造 XML / 假 PNG / 跨 64 KiB 填充 / BOM-less UTF-16 / EBCDIC。
    img_rel = (
        '<Relationship Id="rId91" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        'Target="{target}"/>'
    )
    ps_rel = (
        '<Relationship Id="rId92" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/printerSettings" '
        'Target="{target}"/>'
    )
    spoof_cases = [
        ("img_bin_xml.xlsx", img_rel.format(target="sheet1.bin"), {"xl/sheet1.bin": b"<a/>"}),
        ("img_fake_png.xlsx", img_rel.format(target="sheet1.png"), {"xl/sheet1.png": b"<a/>"}),
        ("img_trunc_png.xlsx", img_rel.format(target="t.png"), {"xl/t.png": b"\x89PNG"}),
        ("img_bad_webp.xlsx", img_rel.format(target="bad.webp"), {"xl/bad.webp": b"RIFF0000AVI "}),
        ("ps_plain_xml.xlsx", ps_rel.format(target="sheet1.bin"), {"xl/sheet1.bin": b"<x/>"}),
        (
            "ps_pad_1k_dtd.xlsx",
            ps_rel.format(target="sheet1.bin"),
            {"xl/sheet1.bin": b" " * 1024 + b"<!DOCTYPE x><x/>"},
        ),
        (
            "ps_pad_70k_xml.xlsx",
            ps_rel.format(target="sheet1.bin"),
            {"xl/sheet1.bin": b" " * 70_000 + b'<?xml version="1.0"?><x/>'},
        ),
        ("ps_utf16_nolbom.xlsx", ps_rel.format(target="sheet1.bin"), {"xl/sheet1.bin": b"<\x00"}),
        (
            "ps_ebcdic_xml.xlsx",
            ps_rel.format(target="sheet1.bin"),
            {"xl/sheet1.bin": b"\x4c\x6f\xa7\x94\x00"},
        ),
    ]
    for fname, rel_xml, files in spoof_cases:
        crafted = _rewrite_workbook_rels_xlsx(
            tmp_path / fname, base, extra_rels=rel_xml, extra_files=files
        )
        with pytest.raises(FtwError) as p_err:
            importer.preview_upload(crafted)
        assert p_err.value.code == EXIT_PARSE, f"preview failed to reject {fname}"
        with pytest.raises(FtwError) as i_err:
            importer.run_import(proj, crafted)
        assert i_err.value.code == EXIT_PARSE, f"import failed to reject {fname}"

    # 3) workbook <sheet r:id> 改为合法二进制 PNG / 非 worksheet 时须被交叉核验拒绝。
    sheet_swap = _rewrite_workbook_rels_xlsx(
        tmp_path / "sheet_to_image.xlsx",
        base,
        replace_sheet_target="media/image1.png",
        extra_files={"xl/media/image1.png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 16},
    )
    with pytest.raises(FtwError) as sw_err:
        importer.preview_upload(sheet_swap)
    assert sw_err.value.code == EXIT_PARSE

    # 4) 合法工作簿：真 PNG、二进制 printerSettings 与 External 超链接须正常通过。
    benign_rels = (
        '<Relationship Id="rId90" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        'Target="media/image1.png"/>'
        '<Relationship Id="rId91" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/printerSettings" '
        'Target="printerSettings/printerSettings1.bin"/>'
        '<Relationship Id="rId92" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
        'Target="https://example.com/help" TargetMode="External"/>'
    )
    benign = _rewrite_workbook_rels_xlsx(
        tmp_path / "benign_full.xlsx",
        base,
        extra_rels=benign_rels,
        extra_files={
            "xl/media/image1.png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 16,
            "xl/printerSettings/printerSettings1.bin": b"HP LaserJet\x00\x01\x02",
        },
        extra_content_types=(
            '<Default Extension="png" ContentType="image/png"/>'
            '<Default Extension="bin" '
            'ContentType="application/vnd.openxmlformats-officedocument.'
            'spreadsheetml.printerSettings"/>'
        ),
    )
    preview = importer.preview_upload(benign)
    assert preview["selected_sheet"] == "Sheet1"
    assert preview["sample_count"] == 3
    report = importer.run_import(proj, benign)
    assert report["status"] == "imported"
    assert report["rows"] == 3
