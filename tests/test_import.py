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

SCRIPT = """#!/bin/bash
set -euo pipefail
export HF_TOKEN=real-token-must-not-be-copied
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-0.5B-Instruct
DATA_DIR=data/train.jsonl
python -m llamafactory.cli train \\
  --dataset_dir $DATA_DIR \\
  --model_name_or_path $MODEL_NAME_OR_PATH \\
  --learning_rate 2e-5 \\
  --num_train_epochs 3 \\
  --per_device_train_batch_size 2 \\
  --gradient_accumulation_steps 4 \\
  --lora_rank 8
"""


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


def test_wrap_script_creates_wrapper_project(tmp_path: Path) -> None:
    """US-IMPORT-001：接已有脚本，原脚本一字不改。"""
    init_workspace(tmp_path, "ws")
    script = tmp_path / "train.sh"
    script.write_text(SCRIPT, encoding="utf-8")
    before = hashlib.sha256(script.read_bytes()).hexdigest()

    project = tmp_path / "projects" / "wrapped"
    meta = importer.wrap_script(project, script)

    assert hashlib.sha256(script.read_bytes()).hexdigest() == before
    assert (project / "train" / "original_train.sh").is_file()
    assert (project / "train" / "train.py").is_file()
    assert meta["sha256"] == before
    assert meta["detected"]["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert meta["detected"]["hyperparameters"]["lr"] == 2e-05
    assert meta["detected"]["hyperparameters"]["epochs"] == 3
    assert meta["detected"]["hyperparameters"]["batch_size"] == 2
    assert meta["detected"]["hyperparameters"]["grad_accum"] == 4
    assert meta["detected"]["backend_options"]["lora_rank"] == 8


def test_wrap_script_writes_spec_and_env_example(tmp_path: Path) -> None:
    init_workspace(tmp_path, "ws")
    script = tmp_path / "train.sh"
    script.write_text(SCRIPT, encoding="utf-8")
    project = tmp_path / "projects" / "wrapped"
    importer.wrap_script(project, script)

    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    assert spec["model"]["id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert spec["training"]["hyperparameters"]["epochs"] == 3
    _, errors = load_project(project / "project.yaml")
    assert errors == []

    env_example = (project / ".env.example").read_text(encoding="utf-8")
    assert "HF_TOKEN" in env_example
    assert "real-token-must-not-be-copied" not in env_example


def test_wrap_script_rejects_missing_script(tmp_path: Path) -> None:
    init_workspace(tmp_path, "ws")
    project = tmp_path / "projects" / "wrapped"
    with pytest.raises(FtwError) as caught:
        importer.wrap_script(project, tmp_path / "nope.sh")
    assert caught.value.code == 4


def test_wrap_script_rejects_unsafe_script_name(tmp_path: Path) -> None:
    """文件名要能安全拼进包装器模板：含引号的脚本名直接拒绝，不产出语法坏的 train.py。"""
    init_workspace(tmp_path, "ws")
    script = tmp_path / 'in"j.sh'
    script.write_text(SCRIPT, encoding="utf-8")
    project = tmp_path / "projects" / "wrapped"
    with pytest.raises(FtwError) as caught:
        importer.wrap_script(project, script)
    assert caught.value.code == 4
    assert "字母、数字、点、下划线" in (caught.value.hint or "")
    assert not (project / "train" / "train.py").exists()


def test_wrap_script_accepts_safe_special_names(tmp_path: Path) -> None:
    """合法字符（点、下划线、连字符）照常通过：包装器里的字面量要能 parse。"""
    init_workspace(tmp_path, "ws")
    script = tmp_path / "my_train-v2.final.sh"
    script.write_text(SCRIPT, encoding="utf-8")
    project = tmp_path / "projects" / "wrapped"
    importer.wrap_script(project, script)
    wrapper = (project / "train" / "train.py").read_text(encoding="utf-8")
    compile(wrapper, "train.py", "exec")
    assert "original_my_train-v2.final.sh" in wrapper


def test_wrap_script_reports_missing_fields(tmp_path: Path) -> None:
    """解析不到的字段要如实记下来，不能瞎填。"""
    init_workspace(tmp_path, "ws")
    script = tmp_path / "plain.sh"
    script.write_text("#!/bin/bash\necho hi\n", encoding="utf-8")
    project = tmp_path / "projects" / "wrapped"
    meta = importer.wrap_script(project, script)
    assert meta["detected"] == {}
    assert "model" in meta["not_detected"]
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    assert spec["model"]["id"] == "Qwen/Qwen2.5-0.5B-Instruct"


def test_wrap_script_accepts_root_and_name(tmp_path: Path) -> None:
    """CLI 的调用形态：wrap_script(root, name, script)。"""
    init_workspace(tmp_path, "ws")
    script = tmp_path / "train.sh"
    script.write_text(SCRIPT, encoding="utf-8")
    meta = importer.wrap_script(tmp_path, "wrapped", script)
    project = tmp_path / "projects" / "wrapped"
    assert meta["project"] == str(project)
    assert meta["original_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert (project / "train" / "original_train.sh").is_file()


def test_wrap_script_forwards_exit_code(tmp_path: Path) -> None:
    """包装器只是转发：原脚本的输出与退出码要原样传出来。"""
    init_workspace(tmp_path, "ws")
    script = tmp_path / "train.sh"
    script.write_text("#!/bin/bash\necho hello-from-original\nexit 3\n", encoding="utf-8")
    project = tmp_path / "projects" / "wrapped"
    importer.wrap_script(project, script)
    result = subprocess.run(
        [sys.executable, "train/train.py"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 3
    assert "hello-from-original" in result.stdout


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
