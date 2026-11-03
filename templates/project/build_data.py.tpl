#!/usr/bin/env python3
"""数据管线：inspect → normalize → dedupe → quality_filter → split。

只依赖标准库与 PyYAML；不 import ftflow（生成物契约 G1）。
参数从同目录 project.yaml 读取，改配置后重跑即可。
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
VALIDATED = ROOT / "datasets" / "validated"
REPORTS = ROOT / "reports"
EXIT_CONFIG = 2
EXIT_PARSE = 3
EXIT_SOURCE = 4
EXIT_QUALITY = 5
BAD_ROW_LIMIT = 0.05


def load_spec() -> dict:
    path = ROOT / "project.yaml"
    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        print(f"读取 project.yaml 失败：{exc}", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    if not isinstance(spec, dict):
        print("project.yaml 顶层必须是映射", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    return spec


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f"缺少数据源：{path}（退出码 {EXIT_SOURCE}）", file=sys.stderr)
        raise SystemExit(EXIT_SOURCE)
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"{path.name}:{number} JSON 解析失败：{exc.msg}", file=sys.stderr)
            raise SystemExit(EXIT_PARSE)
        if not isinstance(row, dict):
            print(f"{path.name}:{number} 每行必须是 JSON 对象", file=sys.stderr)
            raise SystemExit(EXIT_PARSE)
        rows.append(row)
    return rows


def content_text(row: dict) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return ""
    parts = []
    for message in messages:
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            parts.append(message["content"])
    return "\n".join(parts)


def normalize(rows: list[dict], params: dict) -> list[dict]:
    field_map = params.get("field_map") or {}
    question_key = field_map.get("question", "question")
    answer_key = field_map.get("answer", "answer")
    out = []
    for row in rows:
        if isinstance(row.get("messages"), list) and row["messages"]:
            out.append(row)
            continue
        question = row.get(question_key)
        answer = row.get(answer_key)
        if not isinstance(question, str) or not isinstance(answer, str):
            continue
        question, answer = question.strip(), answer.strip()
        if not question or not answer:
            continue
        out.append(
            {
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            }
        )
    return out


def dedupe(rows: list[dict], params: dict) -> list[dict]:
    seen: set[str] = set()
    out = []
    for row in rows:
        blob = json.dumps(row, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        out.append(row)
    return out


def quality_filter(rows: list[dict], params: dict) -> list[dict]:
    min_chars = int(params.get("min_chars", 4))
    max_chars = int(params.get("max_chars", 2048))
    out = []
    for row in rows:
        size = len(content_text(row))
        if min_chars <= size <= max_chars:
            out.append(row)
    return out


def split_rows(rows: list[dict], params: dict) -> dict[str, list[dict]]:
    train = float(params.get("train", 0.9))
    valid = float(params.get("valid", 0.05))
    seed = int(params.get("seed", 42))
    if not 0 < train < 1 or not 0 <= valid < 1 or train + valid >= 1:
        print("split 参数非法：要求 0<train<1、0<=valid<1、train+valid<1", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    if total < 3:
        return {"train": shuffled, "valid": [], "test": []}
    # 小样本时每段至少 1 行，否则 valid 空文件会让评测无数据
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


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    path.write_text(body, encoding="utf-8")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def main() -> int:
    spec = load_spec()
    data = spec.get("data") or {}
    sources = data.get("sources") or []
    source_path = ROOT / "datasets" / "source" / "raw.jsonl"
    for source in sources:
        if isinstance(source, dict) and source.get("id") == "raw":
            source_path = ROOT / str(source.get("path", "datasets/source/raw.jsonl"))
            break

    rows = read_jsonl(source_path)
    input_rows = len(rows)

    handlers = {
        "inspect": lambda items, params: items,
        "normalize": normalize,
        "dedupe": dedupe,
        "quality_filter": quality_filter,
        "split": split_rows,
        "tokenize_preview": lambda items, params: items,
    }

    splits: dict[str, list[dict]] | None = None
    stats: dict[str, int] = {"inspect": input_rows}
    for step in data.get("pipeline") or []:
        if not isinstance(step, dict):
            continue
        step_id = step.get("id")
        handler = handlers.get(step_id)
        if handler is None:
            print(f"未知步骤：{step_id}", file=sys.stderr)
            return EXIT_CONFIG
        params = step.get("with") or {}
        if splits is not None:
            splits = {name: handler(items, params) for name, items in splits.items()}
            continue
        result = handler(rows, params)
        if step_id == "split" and isinstance(result, dict):
            splits = result
        else:
            rows = result
            stats[step_id] = len(rows)

    if splits is None:
        print("数据管线缺少 split 步骤", file=sys.stderr)
        return EXIT_CONFIG

    kept = sum(len(items) for items in splits.values())
    dropped = input_rows - kept
    bad_ratio = 0.0 if input_rows == 0 else dropped / input_rows
    # 整数比较，避免 19/20 被浮点算成超过 5%
    if input_rows and dropped * 20 > input_rows:
        print(f"坏行率 {bad_ratio:.1%} 超过 {BAD_ROW_LIMIT:.0%}，中止（退出码 {EXIT_QUALITY}）",
              file=sys.stderr)
        return EXIT_QUALITY

    hashes = {name: write_jsonl(VALIDATED / f"{name}.jsonl", items)
              for name, items in splits.items()}
    # LLaMA-Factory 的 sharegpt 转换器默认找 from/value；声明 tags 才认 role/content
    tags = {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
        "system_tag": "system",
    }
    dataset_info = {
        name: {
            "file_name": f"{name}.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": tags,
        }
        for name in splits
    }
    (VALIDATED / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    REPORTS.mkdir(parents=True, exist_ok=True)
    report = {
        "source": str(source_path.relative_to(ROOT)),
        "input_rows": input_rows,
        "kept_rows": kept,
        "bad_ratio": round(bad_ratio, 4),
        "splits": {name: len(items) for name, items in splits.items()},
        "hashes": hashes,
        "steps": stats,
    }
    (REPORTS / "data_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"数据构建完成：{kept}/{input_rows} 行，"
          f"train/valid/test = {len(splits['train'])}/{len(splits['valid'])}/{len(splits['test'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
