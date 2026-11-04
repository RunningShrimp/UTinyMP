"""把 reports/evaluation.json 渲染成给人看的 markdown（US-EVAL-002）。

结论先行、指标一张表、F1 最低的几条样例；行数上限 60 行（AGENTS §1.2 门禁）。
缺失的指标写 n/a：没测过的数不能拿 0 冒充。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ftflow.core.errors import FtwError

MAX_SAMPLES = 3
MAX_LINES = 60
CLIP = 60
NA = "n/a"


def _clip(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= CLIP else text[: CLIP - 1] + "…"


def _num(value: Any, digits: int) -> str:
    """指标取值；没有就写 n/a，不写 0.0000（0 会被当成「测出来是 0」）。"""
    if value is None:
        return NA
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return NA


def _delta(before: Any, after: Any, digits: int = 4) -> str:
    if before is None or after is None:
        return f"{_num(before, digits)} → {_num(after, digits)}"
    change = float(after) - float(before)
    sign = "+" if change >= 0 else ""
    return f"{float(before):.{digits}f} → {float(after):.{digits}f}（{sign}{change:.{digits}f}）"


def _samples(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("samples")
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _sample_lines(
    base: dict[str, Any], tuned: dict[str, Any], limit: int
) -> list[str]:
    """失败样例：有微调结果才对比两栏，否则只列基座（别把基座输出写成微调输出）。"""
    source = tuned if tuned else base
    samples = _samples(source)
    ranked = sorted(enumerate(samples), key=lambda pair: pair[1].get("f1", 0.0))[:limit]
    if not ranked:
        return []
    title = "失败样例" if tuned else "基座样例"
    base_samples = _samples(base)
    lines = ["", f"## {title}（F1 最低 {len(ranked)} 条）", ""]
    for rank, (index, sample) in enumerate(ranked, 1):
        lines.append(f"{rank}. 问：{_clip(sample.get('prompt', ''))}")
        lines.append(f"   - 参考：{_clip(sample.get('gold', ''))}")
        if tuned:
            base_answer = base_samples[index].get("answer", "") if index < len(base_samples) else ""
            lines.append(f"   - 基座：{_clip(base_answer)}")
            lines.append(f"   - 微调：{_clip(sample.get('answer', ''))}")
        else:
            lines.append(f"   - 基座：{_clip(sample.get('answer', ''))}")
    return lines


def _build(data: dict[str, Any], name: str, sample_limit: int) -> list[str]:
    base = data.get("base") or {}
    tuned = data.get("finetuned") or {}
    rows = data.get("rows", 0)
    lines = [
        f"# 评测报告：{name}",
        "",
        f"- 生成时间：{data.get('created_at', '未知')}",
        f"- 设备：{data.get('device', '未知')}；测试样本：{rows}",
        "",
        "## 结论",
    ]
    if tuned:
        lines.append(f"- loss {_delta(base.get('loss'), tuned.get('loss'))}，越低越好。")
        lines.append(
            f"- PPL {_num(base.get('ppl'), 2)} → {_num(tuned.get('ppl'), 2)}，越低越好。"
        )
        lines.append(
            f"- 字符 F1 {_delta(base.get('char_f1'), tuned.get('char_f1'))}，越高越好。"
        )
    else:
        lines.append("- 只评测了基座：没有 adapter，无法给出对比。")
    if rows < 30:
        lines.append(f"- 样本仅 {rows} 条，差值不具统计意义，只能判断链路是否通。")

    lines += [
        "",
        "## 指标",
        "",
        "| 版本 | loss | PPL | 字符 F1 |",
        "| --- | --- | --- | --- |",
        "| 基座 | {} | {} | {} |".format(
            _num(base.get("loss"), 4), _num(base.get("ppl"), 2), _num(base.get("char_f1"), 4)
        ),
    ]
    if tuned:
        lines.append(
            "| 微调 | {} | {} | {} |".format(
                _num(tuned.get("loss"), 4), _num(tuned.get("ppl"), 2), _num(tuned.get("char_f1"), 4)
            )
        )
    lines += _sample_lines(base, tuned, sample_limit)
    lines += [
        "",
        "## 边界",
        "- 指标来自本机评测脚本，样本与解码参数见 reports/evaluation.json。",
        "- LLM Judge 未启用；需要时加 --judge 并配置 key。",
        "",
    ]
    return lines


def render_report(project_dir: Path) -> str:
    """渲染评测报告；样例太多时逐级少给几条，保证不超过 MAX_LINES 行。"""
    path = project_dir / "reports" / "evaluation.json"
    if not path.is_file():
        raise FtwError(f"缺少评测报告：{path.name}", hint="先跑 ftflow eval <name>")
    data = json.loads(path.read_text(encoding="utf-8"))
    for limit in range(MAX_SAMPLES, -1, -1):
        lines = _build(data, project_dir.name, limit)
        if len(lines) <= MAX_LINES:
            return "\n".join(lines)
    return "\n".join(_build(data, project_dir.name, 0)[:MAX_LINES])
