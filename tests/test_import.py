"""数据导入：jsonl / json / csv → chat JSONL；快照、来源登记、原子写入。"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

from ftflow.cli.main import main
from ftflow.core import generator, importer, profile
from ftflow.core.errors import FtwError
from ftflow.core.spec import load_project
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服", None)


def write_source(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def test_jsonl_messages_passthrough(tmp_path: Path) -> None:
    project = make(tmp_path)
    source = tmp_path / "in.jsonl"
    source.write_text(
        json.dumps({"messages": [
            {"role": "user", "content": "退款"}, {"role": "assistant", "content": "走售后"},
        ]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report = importer.run_import(project, source)
    assert report["rows"] == 1
    target = project / "datasets" / "source" / "raw.jsonl"
    row = json.loads(target.read_text(encoding="utf-8").splitlines()[0])
    assert row["messages"][1]["content"] == "走售后"


def test_json_array_prompt_response(tmp_path: Path) -> None:
    project = make(tmp_path)
    source = tmp_path / "in.json"
    source.write_text(json.dumps([
        {"instruction": "退货怎么走", "output": "先申请售后"},
        {"prompt": "多久到", "response": "三天"},
    ], ensure_ascii=False), encoding="utf-8")
    report = importer.run_import(project, source)
    assert report["rows"] == 2
    assert report["format"] == "json"


def test_csv_with_aliases_and_bad_rows(tmp_path: Path) -> None:
    project = make(tmp_path)
    source = tmp_path / "in.csv"
    source.write_text("question,answer\n问1,答1\n只有问题,\n", encoding="utf-8")
    report = importer.run_import(project, source)
    assert report["rows"] == 1
    assert report["rejected"] == 1
    samples = report["rejected_samples"]
    assert samples and samples[0]["line"] == 3


def test_all_rejected_keeps_previous_file(tmp_path: Path) -> None:
    project = make(tmp_path)
    target = project / "datasets" / "source" / "raw.jsonl"
    target.write_text('{"messages": []}\n', encoding="utf-8")
    source = tmp_path / "bad.csv"
    source.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(FtwError) as caught:
        importer.run_import(project, source)
    assert caught.value.code == 3
    assert target.read_text(encoding="utf-8") == '{"messages": []}\n'


def test_missing_source_code_4(tmp_path: Path) -> None:
    project = make(tmp_path)
    with pytest.raises(FtwError) as caught:
        importer.run_import(project, tmp_path / "nope.jsonl")
    assert caught.value.code == 4


def test_cli_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    source = tmp_path / "in.jsonl"
    source.write_text(
        json.dumps({"prompt": "问", "response": "答"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    assert main(["import", "demo", "--source", str(source)]) == 0
    assert "导入 1 行" in capsys.readouterr().out


def test_import_writes_sources_lock(tmp_path: Path) -> None:
    """US-DATA-001：来源要登记路径、大小、sha256 与时间。"""
    project = make(tmp_path)
    source = write_source(tmp_path / "in.jsonl", [{"prompt": "问", "response": "答"}])
    importer.run_import(project, source)
    lock = yaml.safe_load(
        (project / "datasets" / "source" / "sources.lock").read_text(encoding="utf-8")
    )
    entry = lock["sources"][0]
    assert entry["id"] == "raw"
    assert entry["path"] == "datasets/source/raw.jsonl"
    assert entry["size"] == source.stat().st_size
    assert entry["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert entry["registered_at"]


def test_import_snapshots_previous_raw(tmp_path: Path) -> None:
    """覆盖前先留快照：旧数据不许凭空消失（AGENTS §2.3）。"""
    project = make(tmp_path)
    first = write_source(tmp_path / "a.jsonl", [
        {"prompt": "问1", "response": "答1"}, {"prompt": "问2", "response": "答2"},
    ])
    importer.run_import(project, first)
    second = write_source(tmp_path / "b.jsonl", [{"prompt": "问3", "response": "答3"}])
    report = importer.run_import(project, second)

    snapshot = project / "datasets" / "source" / "v001" / "raw.jsonl"
    assert report["snapshot"] == "datasets/source/v001/raw.jsonl"
    assert len(snapshot.read_text(encoding="utf-8").splitlines()) == 2
    raw = project / "datasets" / "source" / "raw.jsonl"
    assert len(raw.read_text(encoding="utf-8").splitlines()) == 1

    lock = yaml.safe_load(
        (project / "datasets" / "source" / "sources.lock").read_text(encoding="utf-8")
    )
    ids = {item["id"]: item["path"] for item in lock["sources"]}
    assert ids["raw"] == "datasets/source/raw.jsonl"
    assert ids["raw_v001"] == "datasets/source/v001/raw.jsonl"


def test_same_file_imported_twice_is_not_copied_twice(tmp_path: Path) -> None:
    """同一文件再导一次不重复拷贝（PRD US-DATA-001）。"""
    project = make(tmp_path)
    source = write_source(tmp_path / "in.jsonl", [{"prompt": "问", "response": "答"}])
    first = importer.run_import(project, source)
    assert first["status"] == "imported"
    raw = project / "datasets" / "source" / "raw.jsonl"
    before = raw.read_text(encoding="utf-8")

    second = importer.run_import(project, source)
    assert second["status"] == "duplicate"
    assert "已登记，哈希一致，未重复拷贝" in second["message"]
    assert raw.read_text(encoding="utf-8") == before
    assert not (project / "datasets" / "source" / "v001").exists()


def test_import_keeps_project_yaml_valid(tmp_path: Path) -> None:
    project = make(tmp_path)
    source = write_source(tmp_path / "in.jsonl", [{"prompt": "问", "response": "答"}])
    importer.run_import(project, source)
    _, errors = load_project(project / "project.yaml")
    assert errors == []


# --- build_data.py 模板：坏行与清洗分开计数（PRD §12、US-DATA-003） ---


def run_build(project: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "build_data.py"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )


def build_project_with(rows: list[dict]) -> Path:
    tmp = Path(tempfile.mkdtemp())
    init_workspace(tmp, "ws")
    project = new_project(tmp, "demo", "客服", None)
    write_source(project / "datasets" / "source" / "raw.jsonl", rows)
    return project


def test_build_data_duplicate_rows_do_not_abort(tmp_path: Path) -> None:
    """去重删掉的行不算坏行：110 行里有 20 行重复也必须能构建成功。"""
    unique = [{"question": f"问题 {index}", "answer": f"答案 {index}"} for index in range(90)]
    project = build_project_with(unique + unique[:20])
    result = run_build(project)
    assert result.returncode == 0, result.stderr
    report = json.loads((project / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    assert report["input_rows"] == 110
    assert report["rejected_rows"] == 0
    assert report["deduped_rows"] == 20
    assert report["bad_ratio"] == 0.0
    assert report["kept_rows"] == 90


def test_build_data_malformed_rows_abort_and_write_rejects(tmp_path: Path) -> None:
    """坏行率 > 5% 中止（退出码 5），坏行落 rejects.jsonl。"""
    good = [{"question": f"问题 {index}", "answer": f"答案 {index}"} for index in range(90)]
    bad = [{"messages": [{"role": "user", "content": "只有问题"}]} for _ in range(10)]
    project = build_project_with(good + bad)
    result = run_build(project)
    assert result.returncode == 5
    assert "坏行率" in result.stderr

    rejects = project / "datasets" / "source" / "rejects.jsonl"
    assert rejects.is_file()
    items = [json.loads(line) for line in rejects.read_text(encoding="utf-8").splitlines()]
    assert len(items) == 10
    assert items[0]["line"] == 91
    assert items[0]["reason"]
    assert items[0]["row"] == bad[0]
    assert not (project / "datasets" / "validated" / "train.jsonl").exists()

    report = json.loads((project / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    assert report["rejected_rows"] == 10
    assert report["rejects_path"] == "datasets/source/rejects.jsonl"


def test_import_sharegpt_alpaca_and_chinese_aliases_and_profile_p95(tmp_path: Path) -> None:
    """UX-07 + UX-11：支持 ShareGPT/Alpaca/中文列名导入，且画像补齐 tokens.p50/p95 供选型器消费。"""
    project = make(tmp_path)
    source = write_source(
        tmp_path / "mixed.jsonl",
        [
            {
                "conversations": [
                    {"from": "human", "value": "怎么申请退货？"},
                    {"from": "gpt", "value": "在订单页面点击售后申请即可。"},
                ]
            },
            {
                "instruction": "把下面内容翻译成英文",
                "input": "订单已发货",
                "output": "The order has been shipped.",
            },
            {"问题": "支持开发票吗？", "答案": "支持电子普通发票。"},
            {"提问": "多久能到货？", "回答": "一般 2 到 3 个工作日。"},
            {"用户输入": "能改地址吗？", "回复": "未发货前可联系客服修改。"},
        ],
    )
    report = importer.run_import(project, source)
    assert report["rows"] == 5
    assert report["rejected"] == 0
    rows = [
        json.loads(line)
        for line in (project / "datasets" / "source" / "raw.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert rows[0]["messages"][0] == {"role": "user", "content": "怎么申请退货？"}
    assert rows[1]["messages"][0]["content"] == "把下面内容翻译成英文\n订单已发货"
    assert rows[2]["messages"][1]["content"] == "支持电子普通发票。"

    prof = profile.generate_profile(project)
    for field in prof["fields"]:
        assert isinstance(field["tokens"]["p50"], int)
        assert isinstance(field["tokens"]["p95"], int)
        assert field["tokens"]["p95"] >= field["tokens"]["p50"]
    p95_total = generator._profile_p95_tokens(project)
    assert p95_total is not None and p95_total > 0


def test_streaming_profile_raw_sha256_and_bounded_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """流式画像按原始字节算 SHA-256，蓄水池与预览严格有界，写入走原子文件。"""
    project = make(tmp_path)
    raw = project / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": f"问题编号 {i:03d}，请解释什么是微调？"},
                    {"role": "assistant", "content": f"回答编号 {i:03d}，微调是指在基座上续训。"},
                ]
            },
            ensure_ascii=False,
        )
        for i in range(60)
    ]
    lines.append(lines[0])
    payload_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    raw.write_bytes(payload_bytes)
    monkeypatch.setattr(profile, "RESERVOIR_SIZE", 16)

    prof = profile.generate_profile(project)
    assert prof["rows"] == 61
    assert prof["source_sha256"] == hashlib.sha256(payload_bytes).hexdigest()
    assert len(prof["preview"]) == profile.PREVIEW_ROWS == 50
    assert prof["quality"]["duplicate_rows"] == 1
    assert (project / "reports" / "profile.json").read_text(encoding="utf-8").endswith("\n")
    assert (project / "reports" / "generation.md").is_file()


def test_profile_rejects_symlink_and_oversized_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """profile.py 拒绝工程内软链数据源，且单行超限 fail-closed 退 EXIT_PARSE。"""
    project = make(tmp_path)
    raw = project / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    real_inside = project / "datasets" / "source" / "real.jsonl"
    real_inside.write_text(
        '{"messages": [{"role": "user", "content": "你好"}]}\n', encoding="utf-8"
    )
    raw.symlink_to(real_inside)
    with pytest.raises(FtwError) as sym_err:
        profile.generate_profile(project)
    assert sym_err.value.code == 2

    raw.unlink()
    raw.write_text(json.dumps({"text": "x" * 100}) + "\n", encoding="utf-8")
    monkeypatch.setattr(profile, "MAX_LINE_BYTES", 64)
    with pytest.raises(FtwError) as line_err:
        profile.generate_profile(project)
    assert line_err.value.code == 3


# --- ADR-0022：上传预览（preview_upload）与显式列映射（run_import mapping） ---


def test_preview_upload_csv_chinese_aliases_and_truncation(tmp_path: Path) -> None:
    """REQ-UX-001：CSV 预览识别中英文列名、推荐映射、截断超长单元格并限制采样行数。"""
    source = tmp_path / "qa.csv"
    long_text = "超长客户描述" * 80
    lines = ["问题,答案,系统设定"]
    lines.append(f'"{long_text}","处理流程\n第二步","你是专业售后客服"')
    for idx in range(25):
        lines.append(f"问题{idx},答案{idx},设定{idx}")
    source.write_text("\ufeff" + "\n".join(lines) + "\n", encoding="utf-8")

    preview = importer.preview_upload(source, max_rows=5)
    assert preview["format"] == "csv"
    assert preview["detected_format"] == "tabular"
    assert preview["columns"] == ["问题", "答案", "系统设定"]
    assert preview["suggested_mapping"] == {
        "prompt": "问题",
        "response": "答案",
        "system": "系统设定",
    }
    assert preview["sample_count"] == 5
    assert len(preview["preview_rows"]) == 5
    assert preview["preview_rows"][0]["问题"].endswith("…")
    assert len(preview["preview_rows"][0]["问题"]) == importer.PREVIEW_MAX_CELL_CHARS + 1
    assert preview["preview_rows"][0]["答案"] == "处理流程\n第二步"
    assert preview["warnings"] == []


def test_preview_upload_detects_chat_and_warns_unmapped_tabular(tmp_path: Path) -> None:
    """对话格式标注 detected_format='chat'；自定义列无法自动推断时给出清晰告警。"""
    chat_file = tmp_path / "chat.jsonl"
    write_source(
        chat_file,
        [
            {
                "messages": [
                    {"role": "user", "content": "退款多久到账？"},
                    {"role": "assistant", "content": "原路退回 1-3 个工作日。"},
                ]
            }
        ],
    )
    chat_preview = importer.preview_upload(chat_file)
    assert chat_preview["detected_format"] == "chat"
    assert chat_preview["columns"] == ["messages"]
    assert chat_preview["suggested_mapping"] == {"prompt": None, "response": None, "system": None}
    assert chat_preview["sample_count"] == 1
    assert chat_preview["warnings"] == []

    sharegpt_file = tmp_path / "sharegpt.json"
    sharegpt_file.write_text(
        json.dumps(
            [
                {
                    "conversations": [
                        {"from": "human", "value": "你好"},
                        {"from": "gpt", "value": "您好，请问有什么可以帮您？"},
                    ]
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    sg_preview = importer.preview_upload(sharegpt_file)
    assert sg_preview["format"] == "json"
    assert sg_preview["detected_format"] == "chat"
    assert sg_preview["sample_count"] == 1

    custom_file = tmp_path / "raw.txt"
    custom_file.write_text("客户问题,标准答复\n运费谁出,质量问题包邮\n", encoding="utf-8")
    custom_preview = importer.preview_upload(custom_file, fmt="csv")
    assert custom_preview["format"] == "csv"
    assert custom_preview["detected_format"] == "tabular"
    assert custom_preview["suggested_mapping"] == {"prompt": None, "response": None, "system": None}
    assert any("手动指定列映射" in w for w in custom_preview["warnings"])


def test_preview_upload_security_boundaries(tmp_path: Path) -> None:
    """AGENTS §2.4：缺文件报 EXIT_SOURCE；空字节、非 UTF-8、超长行、深嵌套均报 EXIT_PARSE。"""
    with pytest.raises(FtwError) as missing:
        importer.preview_upload(tmp_path / "missing.jsonl")
    assert missing.value.code == 4

    nul_file = tmp_path / "binary.jsonl"
    nul_file.write_bytes(b'{"prompt":"hi","response":"ok"}\x00\n')
    with pytest.raises(FtwError) as nul_err:
        importer.preview_upload(nul_file)
    assert nul_err.value.code == 3

    bad_utf8 = tmp_path / "gbk.csv"
    bad_utf8.write_bytes("问题,答案\n你好,世界\n".encode("gbk"))
    with pytest.raises(FtwError) as utf8_err:
        importer.preview_upload(bad_utf8)
    assert utf8_err.value.code == 3

    long_line = tmp_path / "bomb.jsonl"
    huge = "x" * (importer.MAX_LINE_BYTES + 16)
    long_line.write_text(f'{{"prompt":"{huge}","response":"ok"}}\n', encoding="utf-8")
    with pytest.raises(FtwError) as line_err:
        importer.preview_upload(long_line)
    assert line_err.value.code == 3

    deep_json = tmp_path / "deep.json"
    depth = importer.MAX_JSON_DEPTH + 10
    deep_json.write_text('{"a":' * depth + "1" + "}" * depth, encoding="utf-8")
    with pytest.raises(FtwError) as depth_err:
        importer.preview_upload(deep_json)
    assert depth_err.value.code == 3

    extreme_json = tmp_path / "recursion.json"
    extreme_json.write_text('{"a":' * 2000 + "1" + "}" * 2000, encoding="utf-8")
    with pytest.raises(FtwError) as rec_err:
        importer.preview_upload(extreme_json)
    assert rec_err.value.code == 3


def test_run_import_explicit_mapping_and_snapshot_semantics(tmp_path: Path) -> None:
    """REQ-UX-001：显式列映射支持中文列名与可选 system，坏行如实报错，重映射保留快照。"""
    project = make(tmp_path)
    source = tmp_path / "custom.csv"
    source.write_text(
        "客户问题,标准答复,备用答复,系统设定\n"
        "怎么退货,打开订单申请售后,联系在线客服,你是商城售后助手\n"
        "多久发货,48小时内发货,一般两天内,\n"
        "缺回答的行,,备用也有,\n",
        encoding="utf-8",
    )

    first = importer.run_import(
        project,
        source,
        options=importer.ImportOptions(
            mapping={"prompt": "客户问题", "response": "标准答复", "system": "系统设定"}
        ),
    )
    assert first["status"] == "imported"
    assert first["rows"] == 2
    assert first["rejected"] == 1
    assert first["rejected_samples"][0]["line"] == 4
    assert "标准答复" in first["rejected_samples"][0]["reason"]
    assert first["mapping"] == {"prompt": "客户问题", "response": "标准答复", "system": "系统设定"}

    raw_rows = [
        json.loads(line)
        for line in (project / "datasets" / "source" / "raw.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert raw_rows[0]["messages"] == [
        {"role": "system", "content": "你是商城售后助手"},
        {"role": "user", "content": "怎么退货"},
        {"role": "assistant", "content": "打开订单申请售后"},
    ]
    assert raw_rows[1]["messages"] == [
        {"role": "user", "content": "多久发货"},
        {"role": "assistant", "content": "48小时内发货"},
    ]

    # 同文件 + 同映射 → 判重不重复拷贝
    dup = importer.run_import(
        project,
        source,
        options=importer.ImportOptions(
            mapping={"prompt": "客户问题", "response": "标准答复", "system": "系统设定"}
        ),
    )
    assert dup["status"] == "duplicate"

    # 同文件 + 新映射 → 留 v001 快照并按新列重新导入
    remapped = importer.run_import(
        project,
        source,
        options=importer.ImportOptions(mapping={"prompt": "客户问题", "response": "备用答复"}),
    )
    assert remapped["status"] == "imported"
    assert remapped["rows"] == 3
    assert remapped["snapshot"] == "datasets/source/v001/raw.jsonl"
    assert (project / "datasets" / "source" / "v001" / "raw.jsonl").is_file()


def test_run_import_explicit_mapping_errors(tmp_path: Path) -> None:
    """缺失映射列或非法映射配置报 EXIT_PARSE 且不破坏已有 raw.jsonl。"""
    project = make(tmp_path)
    target = project / "datasets" / "source" / "raw.jsonl"
    old_row = {
        "messages": [
            {"role": "user", "content": "旧"},
            {"role": "assistant", "content": "旧"},
        ]
    }
    target.write_text(json.dumps(old_row, ensure_ascii=False) + "\n", encoding="utf-8")
    source = tmp_path / "data.csv"
    source.write_text("客户问题,标准答复\n问1,答1\n", encoding="utf-8")

    with pytest.raises(FtwError) as bad_cfg:
        importer.run_import(
            project, source, options=importer.ImportOptions(mapping={"prompt": "客户问题"})
        )
    assert bad_cfg.value.code == 3

    with pytest.raises(FtwError) as missing_col:
        importer.run_import(
            project,
            source,
            options=importer.ImportOptions(
                mapping={"prompt": "不存在的提问列", "response": "标准答复"}
            ),
        )
    assert missing_col.value.code == 3
    assert "不存在的提问列" in missing_col.value.message
    assert "旧" in target.read_text(encoding="utf-8")
