"""P0 数据管线加固契约测试（近重复 shingle 去重、VLM 图片安全、重放防遗忘）。"""

from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.cli.main import main as cli_main
from ftflow.core import profile, verify
from ftflow.core.workspace import init_workspace, new_project


def _make_project(tmp_path: Path, name: str = "demo") -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, name, "P0 数据守卫测试", None)


def _write_rows(project: Path, rows: list[dict[str, Any]]) -> None:
    target = project / "datasets" / "source" / "raw.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _set_pipeline(project: Path, pipeline: list[dict[str, Any]]) -> None:
    spec_path = project / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["data"]["pipeline"] = pipeline
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def _run_build(project: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "build_data.py"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )


def _load_build_module(project: Path, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, project / "build_data.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _make_png(width: int, height: int) -> bytes:
    ihdr = b"IHDR" + struct.pack(">II", width, height)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + ihdr


def _make_jpeg_sof0(width: int, height: int) -> bytes:
    app0_payload = b"JFIF\x00\x01\x02\x00\x00\x01\x00\x01\x00\x00"
    app0 = b"\xff\xe0" + struct.pack(">H", len(app0_payload) + 2) + app0_payload
    sof_payload = struct.pack(">BHH", 8, height, width) + b"\x03\x01\x11\x00"
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof_payload) + 2) + sof_payload
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def _make_gif(width: int, height: int) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\x00\x00\x00"


def _make_bmp(width: int, height: int) -> bytes:
    file_header = b"BM" + struct.pack("<III", 54, 0, 54)
    dib = struct.pack("<IiiHHIIIIII", 40, width, height, 1, 24, 0, 0, 0, 0, 0, 0)
    return file_header + dib


def _make_webp_vp8x(width: int, height: int) -> bytes:
    payload = b"\x00\x00\x00\x00" + (width - 1).to_bytes(3, "little") + (
        (height - 1).to_bytes(3, "little")
    )
    return b"RIFF" + struct.pack("<I", 12 + len(payload)) + b"WEBP" + b"VP8X" + (
        struct.pack("<I", len(payload)) + payload
    )


def _make_webp_vp8l(width: int, height: int) -> bytes:
    bits = ((width - 1) & 0x3FFF) | (((height - 1) & 0x3FFF) << 14)
    payload = b"\x2f" + struct.pack("<I", bits)
    return b"RIFF" + struct.pack("<I", 12 + len(payload)) + b"WEBP" + b"VP8L" + (
        struct.pack("<I", len(payload)) + payload
    )


def _make_webp_vp8(width: int, height: int) -> bytes:
    payload = b"\x00\x00\x00\x9d\x01\x2a" + struct.pack("<HH", width & 0x3FFF, height & 0x3FFF)
    return b"RIFF" + struct.pack("<I", 12 + len(payload)) + b"WEBP" + b"VP8 " + (
        struct.pack("<I", len(payload)) + payload
    )


def _chat_row(user: str, assistant: str, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }
    row.update(extra)
    return row


def test_near_dup_dedup_opt_in(tmp_path: Path) -> None:
    """默认仅精确去重；开启 near_dup_threshold=0.85 移除近重复并记入 data_quality.json。"""
    base_q = "订单显示已经发货但是三天没有收到包裹，请帮我查询具体的物流进度和预计送达时间"
    near_q = "订单显示已经发货但是三天没有收到包裹，请帮我查询具体的物流进度和预计送达时间！"
    distinct_q = "电子普通发票抬头填错了能不能在线重新申请开具并发送到指定邮箱"
    rows = [
        _chat_row(base_q, "已为您查询到最新物流信息，包裹正在中转站派送。"),
        _chat_row(near_q, "已为您查询到最新物流信息，包裹正在中转站派送。"),
        _chat_row(distinct_q, "可以的，请在订单详情页点击重开发票并填写正确抬头。"),
    ]

    proj_default = _make_project(tmp_path / "default")
    _write_rows(proj_default, rows)
    assert _run_build(proj_default).returncode == 0
    rep_default = json.loads(
        (proj_default / "reports" / "data_quality.json").read_text(encoding="utf-8")
    )
    assert (rep_default["kept_rows"], rep_default["deduped_rows"]) == (3, 0)
    assert rep_default["near_dup_removed"] == 0

    proj_near = _make_project(tmp_path / "near")
    _write_rows(proj_near, rows)
    _set_pipeline(
        proj_near,
        [
            {"id": "inspect"},
            {"id": "normalize"},
            {"id": "dedupe", "with": {"near_dup_threshold": 0.85}},
            {"id": "quality_filter", "with": {"min_chars": 4}},
            {"id": "split", "with": {"train": 0.8, "valid": 0.1, "seed": 42}},
        ],
    )
    res_near = _run_build(proj_near)
    assert res_near.returncode == 0, res_near.stderr
    rep_near = json.loads(
        (proj_near / "reports" / "data_quality.json").read_text(encoding="utf-8")
    )
    assert (rep_near["near_dup_removed"], rep_near["deduped_rows"]) == (1, 1)
    assert rep_near["kept_rows"] == 2


def test_near_dup_vlm_isolation_and_invalid_thresholds(tmp_path: Path) -> None:
    """文本相同但 images 不同不应误删；非法/bool/越界阈值 fail-closed 退 2。"""
    base_q = "订单显示已经发货但是三天没有收到包裹，请帮我查询具体的物流进度和预计送达时间"
    near_q = "订单显示已经发货但是三天没有收到包裹，请帮我查询具体的物流进度和预计送达时间！"
    proj = _make_project(tmp_path / "near-invalid")
    mod = _load_build_module(proj, "build_data_p0_neardup")
    try:
        vlm_rows = [
            _chat_row(base_q, "描述图一", images=["images/a.png"]),
            _chat_row(near_q, "描述图二", images=["images/b.png"]),
        ]
        assert len(mod.dedupe(vlm_rows, {"near_dup_threshold": 0.85})) == 2
        for bad in (True, False, 0.0, -0.5, 1.1, float("nan"), float("inf"), "0.85"):
            with pytest.raises(SystemExit) as caught:
                mod.dedupe(vlm_rows, {"near_dup_threshold": bad})
            assert caught.value.code == 2, f"非法阈值应退 2：{bad!r}"
    finally:
        sys.modules.pop("build_data_p0_neardup", None)


def _create_sample_images(project: Path, outside_dir: Path) -> None:
    img_dir = project / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "ok.png": _make_png(16, 12),
        "ok.jpg": _make_jpeg_sof0(64, 32),
        "ok.gif": _make_gif(20, 10),
        "ok.bmp": _make_bmp(32, -16),
        "ok_vp8x.webp": _make_webp_vp8x(80, 40),
        "ok_vp8l.webp": _make_webp_vp8l(48, 24),
        "ok_vp8.webp": _make_webp_vp8(36, 18),
        "bomb.png": _make_png(10000, 10000),
    }
    for filename, payload in files.items():
        (img_dir / filename).write_bytes(payload)
    outside = outside_dir / "secret.png"
    outside.write_bytes(_make_png(4, 4))
    (img_dir / "link.png").symlink_to(outside)
    (project / "symdir").symlink_to(outside_dir)


def test_vlm_image_guards_accept_valid_formats_and_reject_threats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PNG/JPEG/GIF/BMP/WEBP 合法图保留 images；越界/软链/超体积/解压炸弹入 rejects。"""
    project = _make_project(tmp_path / "vlm")
    _create_sample_images(project, tmp_path)
    valid_names = (
        "ok.png",
        "ok.jpg",
        "ok.gif",
        "ok.bmp",
        "ok_vp8x.webp",
        "ok_vp8l.webp",
        "ok_vp8.webp",
    )
    valid_rows = [
        _chat_row(f"查看图片 {name}", "已识别内容", images=[f"images/{name}"])
        for name in valid_names
    ]
    valid_rows.append(_chat_row("未落盘元数据图片", "占位回复", images=["images/future.png"]))
    bad_rows = [
        _chat_row("绝对路径", "答", images=["/etc/passwd"]),
        _chat_row("盘符路径", "答", images=["C:\\a.png"]),
        _chat_row("穿越路径", "答", images=["../escape.png"]),
        _chat_row("软链逃逸", "答", images=["images/link.png"]),
        _chat_row("父目录软链", "答", images=["symdir/secret.png"]),
        _chat_row("解压炸弹", "答", images=["images/bomb.png"]),
    ]

    mod = _load_build_module(project, "build_data_p0_vlm")
    try:
        good, rejects = mod.normalize(valid_rows + bad_rows, {})
        assert len(good) == len(valid_rows)
        assert good[0]["images"] == ["images/ok.png"]
        assert good[-1]["images"] == ["images/future.png"]
        assert len(rejects) == len(bad_rows)
        reasons = [item["reason"] for item in rejects]
        for keyword in ("绝对路径", "盘符", "穿越", "符号链接", "解压炸弹"):
            assert any(keyword in reason for reason in reasons)
        monkeypatch.setattr(mod, "MAX_IMAGE_BYTES", 16)
        _, size_rejects = mod.normalize([valid_rows[0]], {})
        assert len(size_rejects) == 1 and "体积超限" in size_rejects[0]["reason"]
    finally:
        sys.modules.pop("build_data_p0_vlm", None)


def test_replay_ratio_accounting_and_sidecar_stripping(tmp_path: Path) -> None:
    """三种 replay 标记计入 data_quality.json 的 replay_count/ratio，输出 JSONL 无侧车键。"""
    project = _make_project(tmp_path / "replay")
    rows = (
        [
            _chat_row(f"普通重放样本一 {i}，说明通用写作规则", "通用回答", is_replay=True)
            for i in range(4)
        ]
        + [
            _chat_row(f"普通重放样本二 {i}，解释基础科学原理", "通用回答", source="replay")
            for i in range(3)
        ]
        + [
            _chat_row(f"普通重放样本三 {i}，整理会议纪要要点", "通用回答", meta={"replay": True})
            for i in range(3)
        ]
    )
    _write_rows(project, rows)
    _set_pipeline(
        project,
        [
            {"id": "inspect"},
            {"id": "normalize"},
            {"id": "dedupe"},
            {"id": "quality_filter", "with": {"min_chars": 4}},
            {"id": "split", "with": {"train": 0.6, "valid": 0.2, "seed": 7}},
        ],
    )
    res = _run_build(project)
    assert res.returncode == 0, res.stderr
    report = json.loads((project / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    assert report["splits"]["train"] == 6
    assert report["replay_count"] == 6
    assert report["replay_ratio"] == 1.0
    for split_name in ("train", "valid", "test"):
        split_file = project / "datasets" / "validated" / f"{split_name}.jsonl"
        for line in split_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                assert list(json.loads(line).keys()) == ["messages"]


def test_profile_near_dup_and_replay_forgetting_warning(tmp_path: Path) -> None:
    """profile.py 对 <200 行不告警，对 >=200 行且 replay_ratio==0.0 告警并报告近重复率。"""
    proj_small = _make_project(tmp_path / "prof-small")
    _write_rows(proj_small, [_chat_row(f"小样本问题 {i}", "通用回答") for i in range(10)])
    prof_small = profile.generate_profile(proj_small)
    assert prof_small["replay_forgetting_warning"]["warning"] is None
    assert prof_small["vlm_stats"] is None

    proj_warn = _make_project(tmp_path / "prof-warn")
    rows_warn = [
        _chat_row(
            f"这是第 {i} 个客服售后物流查询工单问题，请帮我核实最新状态",
            f"已核实第 {i} 个工单的物流状态并为您同步处理进度。",
        )
        for i in range(198)
    ]
    base_q = "请问如何修改我的订单收货地址并联系快递公司完成改派操作"
    rows_warn.append(_chat_row(base_q, "请联系客服在发货前修改收货地址。"))
    rows_warn.append(_chat_row(base_q + "？", "请联系客服在发货前修改收货地址。"))
    _write_rows(proj_warn, rows_warn)
    prof_warn = profile.generate_profile(proj_warn)
    assert prof_warn["near_dup_sample_rate"] > 0.0
    assert prof_warn["replay_forgetting_warning"]["replay_count"] == 0
    assert prof_warn["replay_forgetting_warning"]["replay_ratio"] == 0.0
    assert "5%–20%" in prof_warn["replay_forgetting_warning"]["warning"]
    assert prof_warn["vlm_stats"] is None


def test_profile_vlm_stats_readonly_and_suppresses_replay_warning(tmp_path: Path) -> None:
    """混入 replay 行消除告警；profile VLM 探测只读不改 datasets/ 且捕获不安全与超像素。"""
    proj_vlm = _make_project(tmp_path / "prof-vlm")
    img_dir = proj_vlm / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    (img_dir / "small.png").write_bytes(_make_png(32, 24))
    (img_dir / "ok.jpg").write_bytes(_make_jpeg_sof0(120, 90))
    (img_dir / "ok.webp").write_bytes(_make_webp_vp8x(160, 100))
    (img_dir / "huge.png").write_bytes(_make_png(10000, 10000))
    outside = tmp_path / "outside.png"
    outside.write_bytes(_make_png(10, 10))
    (img_dir / "sym.png").symlink_to(outside)

    rows_vlm = [
        _chat_row(
            f"业务问答 {i}：请根据图片说明情况",
            "已根据图片给出处理建议。",
            is_replay=(i % 10 == 0),
        )
        for i in range(200)
    ]
    rows_vlm[0]["images"] = ["images/small.png", "images/ok.jpg", "images/ok.webp"]
    rows_vlm[1]["images"] = ["images/huge.png", "../escape.png", "images/sym.png"]
    _write_rows(proj_vlm, rows_vlm)
    raw_before = (proj_vlm / "datasets" / "source" / "raw.jsonl").read_bytes()

    prof_vlm = profile.generate_profile(proj_vlm)
    assert (proj_vlm / "datasets" / "source" / "raw.jsonl").read_bytes() == raw_before
    assert prof_vlm["replay_forgetting_warning"]["replay_count"] == 20
    assert prof_vlm["replay_forgetting_warning"]["replay_ratio"] == 0.1
    assert prof_vlm["replay_forgetting_warning"]["warning"] is None
    vlm_stats = prof_vlm["vlm_stats"]
    assert vlm_stats["image_rows"] == 2
    assert vlm_stats["total_images"] == 6
    assert vlm_stats["unsafe_path_count"] == 2
    assert vlm_stats["oversized_pixel_count"] == 1
    assert (vlm_stats["max_width"], vlm_stats["max_height"]) == (10000, 10000)
    assert vlm_stats["resolution_guidance"]["min_pixels"] > 0
    assert vlm_stats["resolution_guidance"]["max_pixels"] > 0


def test_generated_project_passes_standalone_g1_to_g6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """更新后的 build_data.py.tpl 生成工程必须继续通过 G1–G6 独立运行验收。"""
    project = _make_project(tmp_path)
    assert verify.verify_project(project) == []
    monkeypatch.chdir(tmp_path)
    assert cli_main(["verify", "demo", "--standalone"]) == 0
