"""build_data split 策略契约（ADR-0018 / REQ-DATA-102/105）。

生成物契约变更的验收面：
- 四策略的划分正确性（stratified 分层比例、temporal 头中尾有序、by_source 整组不跨段）；
- `strategy: random`（及无 strategy 键）与旧算法逐字节等价——同 seed 同输入输出一致，
  对照实现按改动前的 split_rows 原样抄录；
- 参数进构建键：strategy/key_field/ratios 任一变化 → 新构建键、新版本；同参数重跑
  命中缓存（REQ-DATA-105）；dataset.yaml 记 strategy/key_field/ratios；
- 非法参数（未知 strategy、非 random 缺 key_field、ratios 和≠1）退 2。
"""

from __future__ import annotations

import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from ftflow.core.workspace import init_workspace, new_project

VALID = {"train": 0.5, "valid": 0.25, "test": 0.25}


def make_project(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "划分契约", None)


def set_pipeline(project: Path, split_with: dict[str, Any]) -> None:
    """把 data.pipeline 换成「split 单步」：切分行为只由 split 参数决定。"""
    path = project / "project.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec["data"]["pipeline"] = [{"id": "split", "with": split_with}]
    path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")


def write_rows(project: Path, rows: list[dict], name: str = "raw.jsonl") -> None:
    target = project / "datasets" / "source" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def run_build(project: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "build_data.py"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )


def read_split(project: Path, version: str = "v001") -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name in ("train", "valid", "test"):
        lines = (project / "datasets" / "processed" / version / f"{name}.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        out[name] = [line for line in lines if line.strip()]
    return out


def read_meta(project: Path, version: str = "v001") -> dict:
    path = project / "datasets" / "processed" / version / "dataset.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def question_rows(count: int, prefix: str = "q") -> list[dict]:
    return [{"question": f"{prefix}{index}", "answer": f"a{index}"} for index in range(count)]


# --- 对照实现：改动前的 split_rows 原样抄录（random 逐字节等价的基准） ----------


def _legacy_split(rows: list[dict], params: dict) -> dict[str, list[dict]]:
    train = float(params.get("train", 0.9))
    valid = float(params.get("valid", 0.05))
    seed = int(params.get("seed", 42))
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    if total < 3:
        return {"train": shuffled, "valid": [], "test": []}
    n_valid = max(1, int(total * valid))
    n_test = max(1, int(total * (1.0 - train - valid)))
    n_train = total - n_valid - n_test
    if n_train < 1:
        n_train, n_valid, n_test = total - 2, 1, 1
    return {
        "train": shuffled[:n_train],
        "valid": shuffled[n_train : n_train + n_valid],
        "test": shuffled[n_train + n_valid :],
    }


def _golden_bytes(splits: dict[str, list[dict]]) -> dict[str, str]:
    return {
        name: "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in items)
        for name, items in splits.items()
    }


def test_random_strategy_is_byte_identical_to_legacy(tmp_path: Path) -> None:
    """random（含无 strategy 键）与旧算法逐字节等价：多组 seed/规模逐一对照。"""
    rows = question_rows(20, "订单")
    for label, split_with in (
        ("no-strategy", {"train": 0.8, "valid": 0.1, "seed": 7}),
        ("explicit-random", {"strategy": "random", "train": 0.8, "valid": 0.1, "seed": 7}),
    ):
        project = make_project(tmp_path / label)
        project.parent.mkdir(parents=True, exist_ok=True)
        write_rows(project, rows)
        set_pipeline(project, split_with)
        assert run_build(project).returncode == 0
        golden = _golden_bytes(_legacy_split(rows, split_with))
        actual = read_split(project)
        for name in ("train", "valid", "test"):
            body = "".join(line + "\n" for line in actual[name])
            assert body == golden[name], f"{label}/{name} 与旧算法不一致"


def test_random_edge_cases_match_legacy(tmp_path: Path) -> None:
    """小样本（total<3、每段至少 1 行）的边界行为也与旧算法一致。"""
    for count in (2, 3, 5):
        rows = question_rows(count, "边")
        project = make_project(tmp_path / f"edge{count}")
        project.parent.mkdir(parents=True, exist_ok=True)
        write_rows(project, rows)
        set_pipeline(project, {"train": 0.6, "valid": 0.2, "seed": 1})
        assert run_build(project).returncode == 0
        golden = _golden_bytes(_legacy_split(rows, {"train": 0.6, "valid": 0.2, "seed": 1}))
        actual = read_split(project)
        for name in ("train", "valid", "test"):
            assert "".join(line + "\n" for line in actual[name]) == golden[name]


def test_stratified_keeps_group_distribution(tmp_path: Path) -> None:
    """stratified：组内按比例切、各段按组合并——每个 key 在三段都有、计数精确。"""
    rows = [
        {"question": f"a{index}", "answer": f"ans{index}", "topic": "a"} for index in range(8)
    ] + [
        {"question": f"b{index}", "answer": f"ans{index}", "topic": "b"} for index in range(8)
    ]
    project = make_project(tmp_path / "strat")
    write_rows(project, rows)
    set_pipeline(
        project, {"strategy": "stratified", "key_field": "topic", "ratios": VALID, "seed": 42}
    )
    assert run_build(project).returncode == 0
    splits = read_split(project)
    # 组内 8 行 × (0.5, 0.25, 0.25)：train 4、valid 2、test 2；两组合并后翻倍。
    assert {name: len(items) for name, items in splits.items()} == {
        "train": 8,
        "valid": 4,
        "test": 4,
    }
    for name, items in splits.items():
        topics = {json.loads(line)["question"][0] for line in items}
        assert topics == {"a", "b"}, f"{name} 应同时含两个分层"
    meta = read_meta(project)
    assert meta["split"]["strategy"] == "stratified"
    assert meta["split"]["key_field"] == "topic"
    assert meta["split"]["ratios"] == VALID


def test_temporal_cuts_head_middle_tail(tmp_path: Path) -> None:
    """temporal：按 key 排序切头中尾，train 在前 test 在后，不洗牌。"""
    rows = [
        {"question": f"q{index}", "answer": "a", "day": f"2024-01-{index + 1:02d}"}
        for index in range(10)
    ]
    project = make_project(tmp_path / "temporal")
    write_rows(project, rows)
    set_pipeline(
        project,
        {
            "strategy": "temporal",
            "key_field": "day",
            "ratios": {"train": 0.6, "valid": 0.2, "test": 0.2},
        },
    )
    assert run_build(project).returncode == 0
    splits = read_split(project)
    days = {
        name: [json.loads(line)["day"] for line in items] for name, items in splits.items()
    }
    assert {name: len(items) for name, items in days.items()} == {"train": 6, "valid": 2, "test": 2}
    assert days["train"] == sorted(days["train"])
    assert max(days["train"]) < min(days["valid"])
    assert max(days["valid"]) < min(days["test"])
    # 数值键同样按数值序（不是字典序）
    numeric = [{"question": f"q{i}", "answer": "a", "seq": i} for i in range(10, 0, -1)]
    project2 = make_project(tmp_path / "temporal-numeric")
    write_rows(project2, numeric)
    set_pipeline(
        project2,
        {
            "strategy": "temporal",
            "key_field": "seq",
            "ratios": {"train": 0.6, "valid": 0.2, "test": 0.2},
        },
    )
    assert run_build(project2).returncode == 0
    seqs = [
        json.loads(line)["seq"]
        for line in (project2 / "datasets" / "validated" / "test.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    assert seqs == [9, 10]  # 逆序输入排序后是 1..10，test 取尾段两行


def test_by_source_keeps_groups_whole(tmp_path: Path) -> None:
    """by_source：整组装段、组不跨段；全部行都在且恰好一次。"""
    rows: list[dict] = []
    for name, count in (("s1", 6), ("s2", 2), ("s3", 2)):
        rows.extend({"question": f"{name}-{i}", "answer": "a", "src": name} for i in range(count))
    project = make_project(tmp_path / "bysource")
    write_rows(project, rows)
    set_pipeline(
        project,
        {
            "strategy": "by_source",
            "key_field": "src",
            "ratios": {"train": 0.8, "valid": 0.1, "test": 0.1},
            "seed": 42,
        },
    )
    assert run_build(project).returncode == 0
    seen: dict[str, set[str]] = {}
    total = 0
    for name in ("train", "valid", "test"):
        for line in read_split(project)[name]:
            row = json.loads(line)
            seen.setdefault(row["src"], set()).add(name)
            total += 1
    assert total == 10
    for src, split_names in seen.items():
        assert len(split_names) == 1, f"来源 {src} 跨段了：{split_names}（防泄漏要求整组）"


def test_params_change_build_key_and_cache_hit(tmp_path: Path) -> None:
    """strategy/seed 变 → 新构建键新版本；同参数重跑命中缓存版本不变（REQ-DATA-105）。"""
    rows = question_rows(12, "缓存")
    project = make_project(tmp_path / "cache")
    write_rows(project, rows)
    set_pipeline(project, {"strategy": "random", "ratios": VALID, "seed": 42})
    assert run_build(project).returncode == 0
    first_key = read_meta(project)["build_key"]
    first_hashes = read_meta(project)["hashes"]
    assert read_meta(project)["split"]["strategy"] == "random"
    # 同参数重跑：命中缓存，版本号与产物哈希不变
    assert run_build(project).returncode == 0
    assert read_meta(project)["build_key"] == first_key
    assert read_meta(project)["hashes"] == first_hashes
    assert not (project / "datasets" / "processed" / "v002").exists()
    # 换 seed：新构建键 → 新版本
    set_pipeline(project, {"strategy": "random", "ratios": VALID, "seed": 43})
    assert run_build(project).returncode == 0
    assert read_meta(project, "v002")["build_key"] != first_key
    # 换 strategy：构建键同样要变（ratios/strategy/key_field 都在键里）
    set_pipeline(
        project, {"strategy": "stratified", "key_field": "question", "ratios": VALID, "seed": 43}
    )
    assert run_build(project).returncode == 0
    assert read_meta(project, "v003")["split"]["strategy"] == "stratified"


def test_invalid_split_params_fail_closed(tmp_path: Path) -> None:
    """未知 strategy / 非 random 缺 key_field / ratios 和≠1 → 退 2，不产出版本。"""
    rows = question_rows(9, "非法")
    cases = (
        {"strategy": "byo", "key_field": "q"},
        {"strategy": "stratified", "ratios": VALID},
        {"strategy": "random", "ratios": {"train": 0.5, "valid": 0.5, "test": 0.5}},
    )
    for index, split_with in enumerate(cases):
        project = make_project(tmp_path / f"bad{index}")
        project.parent.mkdir(parents=True, exist_ok=True)
        write_rows(project, rows)
        set_pipeline(project, split_with)
        assert run_build(project).returncode == 2, f"用例 {split_with} 应退 2"
        assert not (project / "datasets" / "processed" / "v001").exists()


def test_normalize_preserves_key_field_for_by_source_and_strips_output(tmp_path: Path) -> None:
    """SEC-14：带 normalize 的完整管线不丢 key_field，且落盘 JSONL 仅含 messages。"""
    rows: list[dict[str, Any]] = []
    for src, count in (("alpha", 6), ("beta", 2), ("gamma", 2)):
        for index in range(count):
            rows.append(
                {
                    "question": f"{src} 的第 {index} 个工单问题",
                    "answer": f"{src} 的第 {index} 个回答内容",
                    "meta": {"source": src},
                }
            )
    project = make_project(tmp_path / "norm-by-source")
    write_rows(project, rows)
    spec_path = project / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["data"]["pipeline"] = [
        {"id": "inspect"},
        {"id": "normalize"},
        {"id": "dedupe"},
        {"id": "quality_filter", "with": {"min_chars": 4, "max_chars": 2048}},
        {
            "id": "split",
            "with": {
                "strategy": "by_source",
                "key_field": "meta.source",
                "ratios": {"train": 0.8, "valid": 0.1, "test": 0.1},
                "seed": 42,
            },
        },
    ]
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    result = run_build(project)
    assert result.returncode == 0, result.stderr
    splits = read_split(project)
    seen_sources: dict[str, set[str]] = {}
    for split_name, lines in splits.items():
        for line in lines:
            row = json.loads(line)
            # 侧车字段与原始元数据绝不泄漏进最终 JSONL
            assert list(row.keys()) == ["messages"]
            user_text = row["messages"][0]["content"]
            src = user_text.split(" 的第 ", 1)[0]
            seen_sources.setdefault(src, set()).add(split_name)
    assert set(seen_sources) == {"alpha", "beta", "gamma"}
    assert all(len(where) == 1 for where in seen_sources.values())


def test_normalize_supports_sharegpt_alpaca_and_chinese_aliases(tmp_path: Path) -> None:
    """UX-07：normalize 兼容 ShareGPT / Alpaca / prompt-response / 中英文问答列名。"""
    rows: list[dict[str, Any]] = [
        {
            "conversations": [
                {"from": "human", "value": "ShareGPT 用户提问"},
                {"from": "gpt", "value": "ShareGPT 助手回答"},
            ]
        },
        {"instruction": "翻译下面文本", "input": "你好世界", "output": "Hello world"},
        {"prompt": "prompt 写法的问题", "response": "response 写法的回答"},
        {"问题": "中文问题字段怎么处理", "答案": "中文答案字段回复"},
        {"提问": "中文提问字段测试", "回答": "中文回答字段测试"},
        {"用户输入": "用户输入字段测试", "回复": "回复字段测试"},
    ]
    project = make_project(tmp_path / "aliases")
    write_rows(project, rows)
    result = run_build(project)
    assert result.returncode == 0, result.stderr
    report = json.loads((project / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    assert report["rejected_rows"] == 0
    assert report["kept_rows"] == 6
    all_rows = [
        json.loads(line)
        for lines in read_split(project).values()
        for line in lines
    ]
    prompts = {row["messages"][0]["content"] for row in all_rows}
    assert "翻译下面文本\n你好世界" in prompts
    assert "ShareGPT 用户提问" in prompts
    assert "中文问题字段怎么处理" in prompts


def test_resolve_source_rejects_path_traversal(tmp_path: Path) -> None:
    """G3：project.yaml 的数据源路径指向工程外时直接退 2，不读外部文件。"""
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"question": "q", "answer": "a"}\n', encoding="utf-8")
    for bad_path in ("../../outside.jsonl", str(outside)):
        project = make_project(tmp_path / f"trav-{abs(hash(bad_path)) % 10000}")
        spec_path = project / "project.yaml"
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        spec["data"]["sources"][0]["path"] = bad_path
        spec_path.write_text(
            yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        result = run_build(project)
        assert result.returncode == 2, f"{bad_path} 应被拒绝"


def test_quality_filter_respects_explicit_max_chars_only(tmp_path: Path) -> None:
    """REQ-FIX-004：quality_filter 仅在显式传入非 bool 正整数 max_chars 时做上限过滤。"""
    project = make_project(tmp_path / "qf")
    spec = importlib.util.spec_from_file_location(
        "generated_build_data_qf", project / "build_data.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        rows = [
            {
                "messages": [
                    {"role": "user", "content": "a" * 1500},
                    {"role": "assistant", "content": "b" * 1499},
                ]
            }
        ]
        assert len(module.content_text(rows[0])) == 3000
        for params in (
            {},
            {"max_chars": None},
            {"max_chars": True},
            {"max_chars": False},
            {"max_chars": 0},
            {"max_chars": -1},
            {"max_chars": "abc"},
            {"max_chars": 10.9},
            {"max_chars": float("inf")},
        ):
            assert module.quality_filter(rows, params) == rows, f"params={params!r} 应保留"
        assert module.quality_filter(rows, {"max_chars": 3000}) == rows
        assert module.quality_filter(rows, {"min_chars": 3001, "max_chars": 3000}) == []
        assert module.quality_filter(rows, {"max_chars": 2048}) == []
    finally:
        sys.modules.pop(spec.name, None)
