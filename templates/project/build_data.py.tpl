#!/usr/bin/env python3
"""数据管线：inspect → normalize → dedupe → quality_filter → split。

只依赖标准库与 PyYAML；不 import ftflow（生成物契约 G1）。
参数从同目录 project.yaml 读取，改配置后重跑即可。

两类「少掉的行」要分清（PRD §12）：
- 坏行：normalize 转不出来的行（缺字段、角色不全、内容为空），落
  datasets/source/rejects.jsonl，坏行率 > 5% 中止（退出码 5）；
- 去重与过滤删掉的行：正常清洗，不算坏行，也不中止。
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
VALIDATED = ROOT / "datasets" / "validated"
SOURCE = ROOT / "datasets" / "source"
REJECTS = SOURCE / "rejects.jsonl"
REPORTS = ROOT / "reports"
EXIT_CONFIG = 2
EXIT_PARSE = 3
EXIT_SOURCE = 4
EXIT_QUALITY = 5
BAD_ROW_LIMIT = 0.05
REQUIRED_ROLES = ("user", "assistant")
KNOWN_ROLES = ("system", "user", "assistant")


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


def read_numbered_jsonl(path: Path) -> list[tuple[int, dict]]:
    """读 JSONL 并记住原始行号：坏行要能指回源文件的第几行。"""
    if not path.exists():
        print(f"缺少数据源：{path}（退出码 {EXIT_SOURCE}）", file=sys.stderr)
        raise SystemExit(EXIT_SOURCE)
    rows: list[tuple[int, dict]] = []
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
        rows.append((number, row))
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


def checked_messages(messages: list) -> list[dict]:
    """校验 messages：至少一条 user 与一条 assistant，内容是非空字符串。"""
    roles: set[str] = set()
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("messages 里每项必须是对象")
        role = message.get("role")
        content = message.get("content")
        if role not in KNOWN_ROLES:
            raise ValueError(f"messages 里的角色不合法：{role}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"messages 里的 {role} 内容为空或不是字符串")
        roles.add(str(role))
    missing = [role for role in REQUIRED_ROLES if role not in roles]
    if missing:
        raise ValueError(f"messages 缺少角色：{'、'.join(missing)}")
    return [dict(message) for message in messages]


def to_chat(row: dict, question_key: str, answer_key: str) -> dict:
    """一行 → {"messages": [...]}；不合法的行抛 ValueError（算坏行）。"""
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        return {"messages": checked_messages(messages)}
    question = row.get(question_key)
    answer = row.get(answer_key)
    if not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError(f"缺少 {question_key}/{answer_key}，或字段类型不是字符串")
    question, answer = question.strip(), answer.strip()
    if not question or not answer:
        raise ValueError(f"{question_key}/{answer_key} 为空")
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def normalize(
    rows: list[dict], params: dict, line_numbers: list[int] | None = None
) -> tuple[list[dict], list[dict]]:
    """把原始行转成 chat messages；转不出来的行是坏行，记进 rejects。

    返回 (好行, 坏行)。坏行不再静默丢弃（PRD US-DATA-003）。
    """
    field_map = params.get("field_map") or {}
    question_key = field_map.get("question", "question")
    answer_key = field_map.get("answer", "answer")
    good: list[dict] = []
    rejects: list[dict] = []
    for index, row in enumerate(rows, 1):
        line = index
        if line_numbers is not None and index <= len(line_numbers):
            line = line_numbers[index - 1]
        try:
            good.append(to_chat(row, question_key, answer_key))
        except ValueError as exc:
            rejects.append({"line": line, "reason": str(exc), "row": row})
    return good, rejects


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


def write_rejects(rejects: list[dict]) -> str:
    """坏行落盘：每行一个 JSON 对象，带原始行号、原因与原内容。"""
    REJECTS.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rejects)
    REJECTS.write_text(body, encoding="utf-8")
    return str(REJECTS.relative_to(ROOT))


def ratio(part: int, whole: int) -> float:
    return 0.0 if whole <= 0 else part / whole


def write_report(report: dict) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


@dataclass
class Counts:
    """清洗过程的三类计数：坏行、去重、过滤。"""

    rejects: list[dict]
    deduped: int = 0
    filtered: int = 0


def run_pipeline(
    data: dict, rows: list[dict], line_numbers: list[int]
) -> tuple[dict[str, list[dict]], Counts, dict[str, int]]:
    """按 project.yaml 的步骤跑管线；返回 (划分, 计数, 每步行数)。"""
    counts = Counts(rejects=[])

    def normalize_step(items: list[dict], params: dict) -> list[dict]:
        good, bad = normalize(items, params, line_numbers)
        counts.rejects.extend(bad)
        return good

    def dedupe_step(items: list[dict], params: dict) -> list[dict]:
        out = dedupe(items, params)
        counts.deduped += len(items) - len(out)
        return out

    def filter_step(items: list[dict], params: dict) -> list[dict]:
        out = quality_filter(items, params)
        counts.filtered += len(items) - len(out)
        return out

    handlers = {
        "inspect": lambda items, params: items,
        "normalize": normalize_step,
        "dedupe": dedupe_step,
        "quality_filter": filter_step,
        "split": split_rows,
        "tokenize_preview": lambda items, params: items,
    }

    splits: dict[str, list[dict]] | None = None
    stats: dict[str, int] = {"inspect": len(rows)}
    for step in data.get("pipeline") or []:
        if not isinstance(step, dict):
            continue
        step_id = step.get("id")
        handler = handlers.get(step_id)
        if handler is None:
            print(f"未知步骤：{step_id}", file=sys.stderr)
            raise SystemExit(EXIT_CONFIG)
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
        raise SystemExit(EXIT_CONFIG)
    return splits, counts, stats


def resolve_source(data: dict) -> Path:
    """原始数据路径：project.yaml 里 id=raw 的那条优先。"""
    for source in data.get("sources") or []:
        if isinstance(source, dict) and source.get("id") == "raw":
            return ROOT / str(source.get("path", "datasets/source/raw.jsonl"))
    return SOURCE / "raw.jsonl"


def build_report(
    source_path: Path,
    input_rows: int,
    splits: dict[str, list[dict]],
    counts: Counts,
    stats: dict[str, int],
    hashes: dict[str, str],
    status: str,
) -> dict:
    """质量报告：三类计数分开，别让去重混进坏行率。"""
    kept = sum(len(items) for items in splits.values())
    normalized_rows = input_rows - len(counts.rejects)
    return {
        "source": str(source_path.relative_to(ROOT)),
        "status": status,
        "input_rows": input_rows,
        "normalized_rows": normalized_rows,
        "rejected_rows": len(counts.rejects),
        "deduped_rows": counts.deduped,
        "filtered_rows": counts.filtered,
        "kept_rows": kept,
        "bad_ratio": round(ratio(len(counts.rejects), input_rows), 4),
        "dedupe_ratio": round(ratio(counts.deduped, normalized_rows), 4),
        "filter_ratio": round(ratio(counts.filtered, normalized_rows - counts.deduped), 4),
        "rejects_path": str(REJECTS.relative_to(ROOT)),
        "splits": {name: len(items) for name, items in splits.items()},
        "hashes": hashes,
        "steps": stats,
    }


def write_dataset_info(splits: dict[str, list[dict]]) -> None:
    """LLaMA-Factory 的 sharegpt 转换器默认找 from/value；声明 tags 才认 role/content。"""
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


def main() -> int:
    spec = load_spec()
    data = spec.get("data") or {}
    source_path = resolve_source(data)

    numbered = read_numbered_jsonl(source_path)
    rows = [row for _, row in numbered]
    line_numbers = [number for number, _ in numbered]
    input_rows = len(rows)

    splits, counts, stats = run_pipeline(data, rows, line_numbers)
    rejects_path = write_rejects(counts.rejects)

    # 只有坏行率才中止：去重与过滤删掉的行是正常清洗（PRD §12）。
    # 整数比较，避免 19/20 被浮点算成超过 5%。
    if input_rows and len(counts.rejects) * 20 > input_rows:
        write_report(
            build_report(source_path, input_rows, splits, counts, stats, {}, "aborted")
        )
        bad = ratio(len(counts.rejects), input_rows)
        print(f"坏行率 {bad:.1%} 超过 {BAD_ROW_LIMIT:.0%}，中止（退出码 {EXIT_QUALITY}）",
              file=sys.stderr)
        print(f"坏行 {len(counts.rejects)} 行 → {rejects_path}", file=sys.stderr)
        return EXIT_QUALITY

    hashes = {name: write_jsonl(VALIDATED / f"{name}.jsonl", items)
              for name, items in splits.items()}
    write_dataset_info(splits)
    write_report(
        build_report(source_path, input_rows, splits, counts, stats, hashes, "ok")
    )
    print(f"数据构建完成：{sum(len(i) for i in splits.values())}/{input_rows} 行，"
          f"train/valid/test = {len(splits['train'])}/{len(splits['valid'])}/{len(splits['test'])}")
    print(f"坏行 {len(counts.rejects)} 行 → {rejects_path}；"
          f"去重 {counts.deduped} 行；过滤 {counts.filtered} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
