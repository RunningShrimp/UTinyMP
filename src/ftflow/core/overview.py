"""工程概览：Spec 摘要、数据版本、最近 run、锁文件漂移与可用磁盘（PRD US-MGR-004）。

`ftflow project show` 的内容都在这里：给人看的结论 + 结构化字段。
漂移只报能比对的：拿不到引擎版本就说拿不到，不猜。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml

from ftflow import __version__
from ftflow.adapters import llamafactory
from ftflow.core import generator, jobs, registry, workspace
from ftflow.core.errors import FtwError
from ftflow.core.spec import load_project

# 剩余空间低于这个数就当危险：训练写 checkpoint 时会直接撑爆磁盘。
LOW_DISK_BYTES = 10 * 1024**3
RECENT_RUNS = 5
JOB_SCAN_LIMIT = 50
EXIT_CONFIG = 2


def _spec_summary(project_dir: Path) -> dict[str, Any]:
    """Spec 摘要：目标、任务/方法/后端、模型与关键超参。"""
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return {"valid": False, "error": str(errors[0])}
    step = project.training.steps[0]
    return {
        "valid": True,
        "name": project.metadata.name,
        "version": project.metadata.version,
        "goal": project.metadata.goal,
        "task": step.task,
        "method": step.method,
        "backend": step.backend,
        "model": project.model.id,
        "hyperparameters": project.training.hyperparameters,
    }


def lock_drift(project_dir: Path) -> dict[str, Any]:
    """锁文件与当前环境的漂移：生成器版本、模板 hash、引擎版本。"""
    lock_path = project_dir / "ftflow.lock"
    if not lock_path.is_file():
        return {"present": False, "drift": [], "note": "锁文件缺失"}
    try:
        payload = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {"present": False, "drift": [], "note": "锁文件无法解析"}
    if not isinstance(payload, dict):
        return {"present": False, "drift": [], "note": "锁文件无法解析"}
    drift: list[str] = []
    locked_generator = str((payload.get("generator") or {}).get("version", ""))
    if locked_generator and locked_generator != __version__:
        drift.append(f"生成器 {locked_generator} → 当前 {__version__}")
    locked_hash = str((payload.get("templates") or {}).get("hash", ""))
    current_hash = generator.template_hash()
    if locked_hash and locked_hash != current_hash:
        drift.append(f"模板 hash {locked_hash} → 当前 {current_hash}")
    engine = payload.get("engine") or {}
    engine_name = str(engine.get("name", ""))
    locked_version = str(engine.get("version") or "")
    note = ""
    if engine_name == "llamafactory":
        current_version = llamafactory.version()
        if not current_version:
            note = "本机没有 llamafactory-cli，引擎版本比不了"
        elif locked_version and locked_version != current_version:
            drift.append(f"引擎 {engine_name} {locked_version} → 当前 {current_version}")
    return {"present": True, "lock": payload, "drift": drift, "note": note}


def _recent_runs(root: Path, name: str) -> list[dict[str, Any]]:
    """最近几个 run（取自任务库）。"""
    if not jobs.store_path(root).is_file():
        return []
    rows = [job for job in jobs.list_jobs(root, limit=JOB_SCAN_LIMIT) if job.project == name]
    return [
        {
            "id": job.id,
            "kind": job.kind,
            "status": job.status,
            "exit_code": job.exit_code,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
        }
        for job in rows[:RECENT_RUNS]
    ]


def _disk(root: Path) -> dict[str, Any]:
    """可用磁盘：剩余低于 10 GB 就标警告并给清理建议。"""
    try:
        usage = shutil.disk_usage(root)
    except OSError:
        return {"available": False, "low": False}
    low = usage.free < LOW_DISK_BYTES
    return {
        "available": True,
        "free_bytes": usage.free,
        "total_bytes": usage.total,
        "low": low,
        "suggestion": (
            "清理 workspace 的 cache/ 与工程的旧 experiments/（只增不删，别删还在跑的实验）"
            if low
            else ""
        ),
    }


def project_overview(root: Path, name: str) -> dict[str, Any]:
    """工程概览：Spec、数据版本、最近 run、锁文件漂移与磁盘。"""
    project_dir = root / "projects" / name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{name}", hint="用 ftflow list 查看已有工程")
    return {
        "name": name,
        "spec": _spec_summary(project_dir),
        "data": registry.data_fingerprint(project_dir),
        "runs": _recent_runs(root, name),
        "lock": lock_drift(project_dir),
        "disk": _disk(root),
        "health": workspace.project_health(project_dir),
    }
