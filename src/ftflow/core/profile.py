"""数据画像：字段、长度与 token 分布、前 50 行预览。

画像有两个用途：
- 给人看：`ftflow new --data` 之后先看 `reports/generation.md` 与 `reports/profile.json`
  （PRD §5 入口 A 的第 3 步）。
- 给 Agent 看：Agent 的提案只以画像为输入，所以每条结论都要能指回源文件的行号
  （AGENTS §3.5 #5：没有证据不下结论）。

token 数只做确定性估算（CJK 按 1.5 字符/token，其余按 4.0 字符/token）：不装 tokenizer
（NFR-03 离线可用），也不把估算说成真计数——估算方法写在 `token_method` 字段里。

本模块只读源数据，不写 `datasets/`（AGENTS §3.5：Agent 与画像都不执行变更）。
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from ftflow.core.errors import EXIT_CONFIG, EXIT_PARSE, EXIT_SOURCE, FtwError
from ftflow.core.spec import Project, load_project

PROFILE_PATH = "reports/profile.json"
GENERATION_PATH = "reports/generation.md"
DEFAULT_SOURCE = "datasets/source/raw.jsonl"
API_VERSION = "ftflow.dev/v1"
TOKEN_METHOD = "cjk-aware (estimate)"
CJK_CHARS_PER_TOKEN = 1.5
ASCII_CHARS_PER_TOKEN = 4.0
DEFAULT_MAX_CHARS_FLOOR = 8192
MAX_CHARS_P99_FACTOR = 1.5
PREVIEW_ROWS = 50
SAMPLE_COUNT = 3
SAMPLE_MAX_CHARS = 120
# 嵌套深度上限：再深就当整体 JSON 文本统计，避免画像自己失控。
MAX_DEPTH = 3
# 过短阈值与 build_data.py 的 quality_filter 默认值一致；
# 过长阈值按数据长度分布 p99 动态推导，不写死固定上限。
MIN_CHARS = 4
# 这些字段名通常是「一段话」，值得问一句单轮还是多轮。
TEXT_FIELDS = frozenset(
    {"content", "text", "instruction", "question", "prompt", "answer", "response", "output"}
)


def _now() -> str:
    """ISO8601 本地时间：带时区偏移，评审时能对上时间线。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _percentile(ordered: list[int], quantile: float) -> int:
    """最近秩分位数：确定性、可复现（不做插值，避免浮点抖动）。"""
    if not ordered:
        return 0
    index = min(len(ordered) - 1, max(0, int(round(quantile * (len(ordered) - 1)))))
    return ordered[index]


def _text(value: Any) -> str:
    """把字段值转成可量长度的文本：字符串原样，其它用 JSON 或字面量表示。"""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (bool, int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "null"


def _is_cjk(ch: str) -> bool:
    """判定字符是否落在 CJK 表意文字、标点或全角/半角码段。"""
    return (
        "\u3400" <= ch <= "\u4dbf"
        or "\u4e00" <= ch <= "\u9fff"
        or "\uf900" <= ch <= "\ufaff"
        or "\u3000" <= ch <= "\u303f"
        or "\uff00" <= ch <= "\uffef"
    )


def _token_estimate(text: str) -> int:
    """token 估算：CJK 字符 ÷ 1.5 + 其余字符 ÷ 4.0 后向上取整。不是真 tokenizer 结果。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if _is_cjk(ch))
    other = len(text) - cjk
    return math.ceil(cjk / CJK_CHARS_PER_TOKEN + other / ASCII_CHARS_PER_TOKEN)


def _length_stats(lengths: list[int]) -> dict[str, Any]:
    """长度分布：min/max/avg 与 p50/p95 分位。"""
    if not lengths:
        return {"min": 0, "max": 0, "avg": 0.0, "p50": 0, "p95": 0}
    ordered = sorted(lengths)
    return {
        "min": ordered[0],
        "max": ordered[-1],
        "avg": round(sum(ordered) / len(ordered), 1),
        "p50": _percentile(ordered, 0.5),
        "p95": _percentile(ordered, 0.95),
    }


def _collect(
    values: dict[str, list[tuple[int, Any]]],
    path: str,
    value: Any,
    line: int,
    depth: int,
) -> None:
    """按字段路径收值：数组额外展开成 `parent[].key`，嵌套 dict 展开成 `parent.key`。"""
    values.setdefault(path, []).append((line, value))
    if depth >= MAX_DEPTH:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _collect(values, f"{path}.{key}", item, line, depth + 1)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                for key, sub in item.items():
                    _collect(values, f"{path}[].{key}", sub, line, depth + 1)


def _samples(texts: list[str]) -> list[str]:
    """样例：去重后取前几条，过长截断（样例是给人看的，不是数据本体）。"""
    out: list[str] = []
    for text in texts:
        if text in out:
            continue
        out.append(text if len(text) <= SAMPLE_MAX_CHARS else text[:SAMPLE_MAX_CHARS] + "…")
        if len(out) >= SAMPLE_COUNT:
            break
    return out


def _questions(field: dict[str, Any]) -> list[str]:
    """待确认点：只问画像能证伪的问题，不编造。"""
    questions: list[str] = []
    missing = int(field.get("missing", 0))
    if missing > 0:
        questions.append(f"缺失 {missing} 行：这些行要丢弃还是补齐？")
    if field.get("type") == "mixed":
        questions.append("取值类型不统一：是不是混进了另一种格式的数据？")
    if int(field.get("distinct", 0)) <= 1 and int(field.get("present", 0)) > 1:
        questions.append("全表只有 1 个取值：是占位常量吗？")
    leaf = str(field.get("name", "")).split(".")[-1].replace("[]", "")
    if leaf in TEXT_FIELDS:
        questions.append("这一段是单轮对话还是多轮？")
    if leaf == "role":
        questions.append("角色是否覆盖 user 与 assistant 全集？")
    return questions[:3]


def _field_entry(name: str, entries: list[tuple[int, Any]], rows: int) -> dict[str, Any]:
    """一个字段的统计：覆盖、缺失、不同取值、长度与 token 分位、样例。"""
    texts = [_text(value) for _, value in entries]
    lengths = [len(text) for text in texts]
    tokens = [_token_estimate(text) for text in texts]
    types = {_type_name(value) for _, value in entries if value is not None}
    lines = sorted({line for line, _ in entries})
    return {
        "name": name,
        "type": next(iter(types)) if len(types) == 1 else ("mixed" if types else "null"),
        "present": len(lines),
        "missing": max(0, rows - len(lines)),
        "distinct": len(set(texts)),
        "length": _length_stats(lengths),
        "tokens": _length_stats(tokens),
        "token_method": TOKEN_METHOD,
        "samples": _samples(texts),
        "open_questions": [],
        # 证据锚点：Agent 的提案要指回源文件的具体行。
        "first_line": lines[0] if lines else 0,
    }


def _body_text(row: dict[str, Any]) -> str:
    """正文口径与 build_data.py 的 content_text 对齐：messages 的 content 拼接。"""
    messages = row.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for message in messages:
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    parts.append(content)
        return "\n".join(parts)
    return "\n".join(value for value in row.values() if isinstance(value, str))


def _quality(rows: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    """清洗要用的三个事实：重复行、过短行、过长行（过长阈值按长度分布 p99 推导）。"""
    seen: set[bytes] = set()
    duplicates = 0
    sizes: list[int] = []
    for _, row in rows:
        blob = json.dumps(row, sort_keys=True, ensure_ascii=False)
        digest = hashlib.blake2b(blob.encode("utf-8"), digest_size=16).digest()
        if digest in seen:
            duplicates += 1
        seen.add(digest)
        sizes.append(len(_body_text(row)))
    p99 = _percentile(sorted(sizes), 0.99)
    max_chars = max(DEFAULT_MAX_CHARS_FLOOR, math.ceil(p99 * MAX_CHARS_P99_FACTOR))
    short = sum(1 for size in sizes if size < MIN_CHARS)
    long = sum(1 for size in sizes if size > max_chars)
    total = len(rows)
    return {
        "duplicate_rows": duplicates,
        "duplicate_rate": round(duplicates / total, 4) if total else 0.0,
        "short_rows": short,
        "long_rows": long,
        "min_chars": MIN_CHARS,
        "max_chars": max_chars,
    }


def _source_path(project_dir: Path, project: Project) -> Path:
    """原始数据路径：project.yaml 里 id=raw 的那条；越出工程目录就拒绝。"""
    relative = DEFAULT_SOURCE
    for source in project.data.sources:
        if source.id == "raw":
            relative = source.path
            break
    path = project_dir / relative
    if not path.resolve().is_relative_to(project_dir.resolve()):
        raise FtwError(f"数据源路径越出工程目录：{relative}", code=EXIT_CONFIG)
    return path


def _read_rows(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """流式读 JSONL 并记住行号；坏行直接报错（退出码 3），不静默丢弃。"""
    rows: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise FtwError(
                    f"{path.name}:{number} JSON 解析失败：{exc.msg}", code=EXIT_PARSE
                ) from exc
            if not isinstance(row, dict):
                raise FtwError(f"{path.name}:{number} 每行必须是 JSON 对象", code=EXIT_PARSE)
            rows.append((number, row))
    return rows


def _build_profile(
    project_dir: Path, source: Path, rows: list[tuple[int, dict[str, Any]]]
) -> dict[str, Any]:
    """汇总画像：字段统计 + 质量事实 + 前 50 行预览。"""
    values: dict[str, list[tuple[int, Any]]] = {}
    for line, row in rows:
        for key, value in row.items():
            _collect(values, str(key), value, line, 1)
    fields: list[dict[str, Any]] = []
    for name in sorted(values):
        entry = _field_entry(name, values[name], len(rows))
        entry["open_questions"] = _questions(entry)
        fields.append(entry)
    return {
        "apiVersion": API_VERSION,
        "kind": "DataProfile",
        "source": source.relative_to(project_dir).as_posix(),
        "rows": len(rows),
        "token_method": TOKEN_METHOD,
        "source_sha256": _sha256_text(
            json.dumps([row for _, row in rows], sort_keys=True, ensure_ascii=False)
        ),
        "fields": fields,
        "quality": _quality(rows),
        "preview": [row for _, row in rows[:PREVIEW_ROWS]],
        "generated_at": _now(),
    }


def _render_generation(project: Project, profile: dict[str, Any]) -> str:
    """生成说明：工程、目标、模型、数据、字段判断摘要、管线步骤与下一步。"""
    fields = profile.get("fields") or []
    lines = [
        f"# {project.metadata.name} · 生成说明",
        "",
        f"- 工程名：{project.metadata.name}",
        f"- 目标：{project.metadata.goal or '未填写（改 project.yaml 的 metadata.goal）'}",
        f"- 基座模型：{project.model.id}",
        f"- 数据来源：{profile.get('source', '')}（{profile.get('rows', 0)} 行）",
        f"- 生成时间：{profile.get('generated_at', '')}",
        "",
        "## 字段判断摘要",
        "",
        "| 字段 | 类型 | 覆盖 | 缺失 | 不同取值 | 长度 p50 | token 均值（估算） |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for field in fields:
        lines.append(
            f"| {field['name']} | {field['type']} | {field['present']} | {field['missing']} | "
            f"{field['distinct']} | {field['length']['p50']} | {field['tokens']['avg']} |"
        )
    quality = profile.get("quality") or {}
    lines += [
        "",
        f"重复行 {quality.get('duplicate_rows', 0)} 行；"
        f"过短行 {quality.get('short_rows', 0)} 行；过长行 {quality.get('long_rows', 0)} 行。",
        "",
        "## 管线步骤清单",
        "",
    ]
    for step in project.data.pipeline:
        params = step.params or {}
        suffix = f"（{params}）" if params else ""
        lines.append(f"- {step.id}{suffix}")
    lines += [
        "",
        "## 下一步",
        "",
        f"- 看画像：`{PROFILE_PATH}`；本文件：`{GENERATION_PATH}`",
        f"- 生成 schema 提案：`ftflow agent data {project.metadata.name} --dry-run`",
        f"- 生成清洗提案：`ftflow agent data {project.metadata.name} --plan`",
        f"- 构建数据：`ftflow run {project.metadata.name}`",
        "",
    ]
    return "\n".join(lines)


def generate_profile(project_dir: Path) -> dict[str, Any]:
    """生成 `reports/profile.json` 与 `reports/generation.md`；返回画像内容。

    数据后来变了就再跑一次（`ftflow data profile <name>`），画像永远跟着源数据走。
    """
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        raise FtwError(
            f"工程校验失败：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先运行 ftflow validate <name>",
        )
    source = _source_path(project_dir, project)
    if not source.is_file():
        raise FtwError(
            f"缺少数据源：{source.relative_to(project_dir).as_posix()}",
            code=EXIT_SOURCE,
            hint="先运行 ftflow import <name> --source <文件>",
        )
    rows = _read_rows(source)
    if not rows:
        raise FtwError("数据源没有数据行", code=EXIT_PARSE, hint="检查源文件内容")
    profile = _build_profile(project_dir, source, rows)
    profile_path = project_dir / PROFILE_PATH
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (project_dir / GENERATION_PATH).write_text(
        _render_generation(project, profile), encoding="utf-8"
    )
    return profile
