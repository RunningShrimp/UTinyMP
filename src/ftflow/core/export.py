"""导出工程代码骨架：把生成物拷成可交付目录（US-GEN-001 / DELIV-001，ADR-0023）。

与 `core/model_export.py` 的「模型权重导出（merged / gguf / ollama）」职责明确区隔：
本模块仅导出「工程代码骨架（不含数据与权重）」，按 AGENTS R12 显式排除
datasets/、artifacts/、experiments/、reports/ 与 distill 的缓存及轨迹；
distill/teacher.yaml 与 prompts/ 属于配置，随工程走。导出后目录里不 import ftflow，
拷到干净机器上 `pip install -r requirements.txt && bash launch.sh` 能跑（G1–G5）。

导出是复制，不是移动：源工程原样保留。包内不含 .git，交付方自己开版本库。
若要导出训练产出的合并权重、GGUF 或 Ollama Modelfile，请使用 `core/model_export.py`。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ftflow.core.errors import FtwError

# PRD §10.4：8 = 导出失败。源工程不在、目标目录已占用都归这一类。
EXIT_EXPORT = 8

# 不进包的一级目录：数据、产物、运行记录、缓存与轨迹。
EXCLUDED_DIRS = (
    ".git",
    ".venv",
    "__pycache__",
    "datasets",
    "artifacts",
    "experiments",
    "reports",
    "cache",
    "state",
)
# 不进包的子目录（相对工程根）：教师响应缓存与合成轨迹是数据；
# distill/teacher.yaml 与 distill/prompts/ 是配置，要跟工程一起走。
EXCLUDED_PREFIXES = ("distill/cache", "distill/traces", "distill/reports")
# 不进包的文件模式（相对任意层级）。
EXCLUDED_PATTERNS = ("*.pyc", ".DS_Store", "*.ftflow-new", ".env")


@dataclass(frozen=True)
class ExportResult:
    """一次导出的结果：包在哪、带了什么、跳过了什么。"""

    source: Path
    target: Path
    included: tuple[str, ...] = field(default_factory=tuple)
    skipped: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "source": str(self.source),
            "target": str(self.target),
            "files": len(self.included),
            "included": list(self.included),
            "skipped": list(self.skipped),
        }


def is_excluded(rel: Path) -> bool:
    """相对路径是否该被排除出交付包或克隆骨架。"""
    if rel.parts and rel.parts[0] in EXCLUDED_DIRS:
        return True
    if any(part in EXCLUDED_DIRS for part in rel.parts[:-1]):
        return True
    text = rel.as_posix()
    if any(text == prefix or text.startswith(f"{prefix}/") for prefix in EXCLUDED_PREFIXES):
        return True
    return any(rel.match(pattern) for pattern in EXCLUDED_PATTERNS)


def _excluded(rel: Path) -> bool:
    """向后兼容内部别名，复用 is_excluded。"""
    return is_excluded(rel)


def export_project(project_dir: Path, target: Path) -> ExportResult:
    """把工程拷到 target；target 已存在且非空则拒绝，不覆盖。"""
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(
            f"不是生成的工程：{project_dir}",
            code=EXIT_EXPORT,
            hint="用 ftflow list 查看已有工程",
        )
    if target.exists() and any(target.iterdir()):
        raise FtwError(
            f"导出目录已存在且非空：{target}",
            code=EXIT_EXPORT,
            hint="换一个目标目录，或先清空它",
        )

    included: list[str] = []
    skipped: list[str] = []
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(project_dir.rglob("*")):
        rel = path.relative_to(project_dir)
        if not path.is_file():
            continue
        if is_excluded(rel):
            skipped.append(str(rel))
            continue
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        included.append(str(rel))

    return ExportResult(
        source=project_dir,
        target=target,
        included=tuple(included),
        skipped=tuple(skipped),
    )
