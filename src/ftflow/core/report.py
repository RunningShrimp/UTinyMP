"""把 reports/evaluation.json 渲染成给人看的 markdown（US-EVAL-002）。

结论先行、指标一张表、F1 最低的三条样例；控制在 60 行内。
"""

from __future__ import annotations

import json
from pathlib import Path

from ftflow.core.errors import FtwError

MAX_SAMPLES = 3
CLIP = 60


def _clip(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= CLIP else text[: CLIP - 1] + "…"


def _delta(before: float, after: float, digits: int = 4) -> str:
    change = after - before
    sign = "+" if change >= 0 else ""
    return f"{before:.{digits}f} → {after:.{digits}f}（{sign}{change:.{digits}f}）"


def render_report(project_dir: Path) -> str:
    path = project_dir / "reports" / "evaluation.json"
    if not path.is_file():
        raise FtwError(f"缺少评测报告：{path.name}", hint="先跑 ftflow eval <name>")
    data = json.loads(path.read_text(encoding="utf-8"))
    base = data.get("base") or {}
    tuned = data.get("finetuned") or {}
    rows = data.get("rows", 0)

    lines = [
        f"# 评测报告：{project_dir.name}",
        "",
        f"- 生成时间：{data.get('created_at', '未知')}",
        f"- 设备：{data.get('device', '未知')}；测试样本：{rows}",
        "",
        "## 结论",
    ]
    if tuned:
        lines.append(f"- loss {_delta(base.get('loss', 0), tuned.get('loss', 0))}，越低越好。")
        lines.append(
            f"- PPL {base.get('ppl', 0):.2f} → {tuned.get('ppl', 0):.2f}，越低越好。"
        )
        lines.append(
            f"- 字符 F1 {_delta(base.get('char_f1', 0), tuned.get('char_f1', 0))}，越高越好。"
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
        "| 基座 | {:.4f} | {:.2f} | {:.4f} |".format(
            base.get("loss", 0), base.get("ppl", 0), base.get("char_f1", 0)
        ),
    ]
    if tuned:
        lines.append(
            "| 微调 | {:.4f} | {:.2f} | {:.4f} |".format(
                tuned.get("loss", 0), tuned.get("ppl", 0), tuned.get("char_f1", 0)
            )
        )

    tuned_samples = (tuned or base).get("samples", [])
    base_samples = base.get("samples", [])
    ranked = sorted(
        enumerate(tuned_samples), key=lambda pair: pair[1].get("f1", 0.0)
    )[:MAX_SAMPLES]
    if ranked:
        lines += ["", f"## 失败样例（F1 最低 {len(ranked)} 条）", ""]
        for rank, (index, sample) in enumerate(ranked, 1):
            base_answer = (
                base_samples[index].get("answer", "") if index < len(base_samples) else ""
            )
            lines += [
                f"{rank}. 问：{_clip(sample.get('prompt', ''))}",
                f"   - 参考：{_clip(sample.get('gold', ''))}",
                f"   - 基座：{_clip(base_answer)}",
                f"   - 微调：{_clip(sample.get('answer', ''))}",
            ]

    lines += [
        "",
        "## 边界",
        "- 指标来自本机评测脚本，样本与解码参数见 reports/evaluation.json。",
        "- LLM Judge 未启用；需要时加 --judge 并配置 key。",
        "",
    ]
    return "\n".join(lines)
