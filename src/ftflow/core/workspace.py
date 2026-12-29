"""Workspace 与工程骨架：init / new / list。目录契约见 PRD §10.1 与 §6.7。"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

import ftflow
from ftflow.core import chat, generator, jobs, ports, registry, vcs
from ftflow.core.errors import FtwError
from ftflow.core.generator import generate_files
from ftflow.core.paths import (
    PROJECT_NAME_PATTERN,
    TEMP_PROJECT_PREFIX,
    TEMPLATE_DIR,
    WORKSPACE_CACHE_DIR,
    WORKSPACE_FILE,
    agent_home,
    workspace_root,
)
from ftflow.core.spec import load_project

WORKSPACE_DIRS = (
    "projects",
    WORKSPACE_CACHE_DIR,
    "registry",
    "runs",
    "state",
    "targets",
    "images",
    "agent",
)
PROJECT_DIRS = (
    "datasets/source",
    "datasets/processed",
    "datasets/validated",
    "pipelines",
    "recipes",
    "distill/prompts",
    "distill/tasks",
    "distill/cache",
    "distill/traces",
    "distill/reports",
    "experiments",
    "artifacts/checkpoints",
    "artifacts/adapters",
    "artifacts/exports",
    "reports",
)
TEMPLATE_YAML = TEMPLATE_DIR / "project.yaml"
TEMPLATE_GITIGNORE = TEMPLATE_DIR / "gitignore"
TEMPLATE_PRE_COMMIT = TEMPLATE_DIR / "hooks" / "pre-commit"

# git 不可用时的提示文件名；失败原因一并写进去，不吞错误。
GIT_NOTE_FILE = "GIT-SETUP-FAILED.txt"

__all__ = [
    "PROJECT_NAME_PATTERN",
    "TEMP_PROJECT_PREFIX",
    "WORKSPACE_FILE",
    "agent_home",
    "workspace_root",
]


def agent_project_dir(project_dir: Path) -> Path:
    """单个工程在 Agent 侧的目录：agent/<project>/（快照等按工程分目录）。"""
    return agent_home(project_dir) / project_dir.name


def agent_audit_path(project_dir: Path) -> Path:
    """审计日志：agent/audit/<project>.jsonl，只增不删。"""
    return agent_home(project_dir) / "audit" / f"{project_dir.name}.jsonl"


def agent_snapshot_root(project_dir: Path) -> Path:
    """执行前快照：agent/snapshots/<project>/<proposal-id>/。"""
    return agent_home(project_dir) / "snapshots" / project_dir.name


def init_workspace(root: Path, name: str, force: bool = False) -> tuple[Path, list[Path]]:
    """建 workspace 骨架；已有 workspace 时拒绝，除非 force（PRD US-WS-001）。

    force 只重建清单并补齐缺的目录，不删已有工程。
    """
    manifest = root / WORKSPACE_FILE
    if manifest.is_file() and not force:
        raise FtwError(f"workspace 已存在：{root}", hint="要重建请加 --force，或换个目录")
    root.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    if force or not manifest.is_file():
        manifest.write_text(
            yaml.safe_dump(
                {
                    "apiVersion": "ftflow/v1",
                    "kind": "Workspace",
                    "name": name,
                    "cache": WORKSPACE_CACHE_DIR,
                },
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        created.append(manifest)
    for rel in WORKSPACE_DIRS:
        path = root / rel
        if not path.exists():
            path.mkdir(parents=True)
            created.append(path)
    # 会话域库：state/ 已在 WORKSPACE_DIRS，这里幂等建四表（09 §1 / ADR-0014）。
    chat.init_store(root)
    return root, created


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def validate_project_name(name: str) -> None:
    """工程名必须是安全的单层名字：不合法就报错，绝不落盘。"""
    if "/" in name or "\\" in name or name in {".", ".."}:
        raise FtwError(f"工程名不合法：{name!r}", hint="名字不能含路径分隔符，也不能是 . 或 ..")
    if not PROJECT_NAME_PATTERN.fullmatch(name):
        raise FtwError(
            f"工程名不合法：{name!r}",
            hint="小写字母开头，只含小写字母、数字与连字符，长度 2–39 个字符",
        )


def _assert_inside(target: Path, parent: Path) -> None:
    """双保险：目标必须落在 parent 之内，否则拒绝。"""
    if not target.resolve().is_relative_to(parent.resolve()):
        raise FtwError(f"目标路径越界：{target}", hint="工程名不合法")


def _cleanup_temp(path: Path, projects_dir: Path) -> None:
    """只删本次生成的临时目录：必须在 projects/ 下且以 .tmp- 开头。"""
    if not path.name.startswith(TEMP_PROJECT_PREFIX):
        return
    if not path.resolve().is_relative_to(projects_dir.resolve()):
        return
    try:
        shutil.rmtree(path)
    except OSError:
        pass  # 清理失败不掩盖原始异常：残留临时目录由下次生成顺手清掉


def _failure_reason(exc: BaseException) -> str:
    """把异常压成一行人可读的原因（CalledProcessError 取 stderr）。"""
    stderr = getattr(exc, "stderr", None)
    if isinstance(stderr, str) and stderr.strip():
        return stderr.strip()[:200]
    return str(exc)[:200]


def _record_git_failure(path: Path, stage: str, reason: str) -> None:
    """git 失败不阻断生成，但把原因写进工程内提示文件，方便用户定位。"""
    try:
        note = path / GIT_NOTE_FILE
        existing = note.read_text(encoding="utf-8") if note.is_file() else ""
        note.write_text(
            existing + f"{stage} 失败：{reason}\n工程本身可用，但缺少版本记录。\n",
            encoding="utf-8",
        )
    except OSError:
        pass  # 连提示文件都写不了时不再抛错：生成流程不能因记录失败而中断


@dataclass(frozen=True)
class NewProjectOptions:
    """new_project 可选参数对象（AGENTS §4 #2：收敛至 <= 5 参数）。"""

    brief: Mapping[str, Any] | None = None
    method: str | None = None
    auto_method: bool = False
    display_name: str | None = None
    target: str | None = None


def _apply_spec_options(spec: dict[str, Any], opts: NewProjectOptions) -> dict[str, Any]:
    """把可选 display_name、method、target 与任务简报写入初始 spec 字典。"""
    if opts.display_name is not None:
        spec["metadata"]["display_name"] = opts.display_name
    chosen_method = opts.method
    if chosen_method is None and opts.auto_method and platform.system() == "Darwin":
        chosen_method = "lora"
    if chosen_method:
        steps = spec.get("training", {}).get("steps")
        if isinstance(steps, list) and steps and isinstance(steps[0], dict):
            steps[0]["method"] = chosen_method
    if opts.target is not None and opts.target.strip():
        spec.setdefault("training", {})["target"] = opts.target.strip()
    if isinstance(opts.brief, Mapping) and opts.brief:
        # 简报是确认后的第一份事实源（ADR-0015）：对话流生成的工程要写进 Spec
        # （§3.2 Spec 唯一事实源、T-M1-19 验收：project.yaml 含 /task/brief）。
        # 按 Pydantic 字段序把 task 段插在 metadata 之后，YAML 可读。
        ordered: dict[str, Any] = {}
        for key, value in spec.items():
            ordered[key] = value
            if key == "metadata":
                ordered["task"] = {"brief": dict(opts.brief)}
        return ordered
    return spec


def _build_project(
    target: Path,
    name: str,
    goal: str | None,
    model: str | None,
    *,
    options: NewProjectOptions | None = None,
) -> None:
    """在 target 下写出工程骨架、校验 Spec，并 git init + 首个 commit。"""
    opts = options or NewProjectOptions()
    template = TEMPLATE_YAML.read_text(encoding="utf-8").replace("__MODEL__", DEFAULT_MODEL)
    spec = yaml.safe_load(template)
    spec["metadata"]["name"] = name
    spec["metadata"]["generated_by"] = f"ftflow-{ftflow.__version__}"
    spec["metadata"]["goal"] = goal or "未填写：改 project.yaml 的 metadata.goal，再重新生成"
    if model:
        spec["model"]["id"] = model
    spec = _apply_spec_options(spec, opts)

    for rel in PROJECT_DIRS:
        (target / rel).mkdir(parents=True, exist_ok=True)
    (target / "project.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (target / ".gitignore").write_text(
        TEMPLATE_GITIGNORE.read_text(encoding="utf-8"), encoding="utf-8"
    )

    project, errors = load_project(target / "project.yaml")
    if errors:
        raise FtwError(
            f"生成的 project.yaml 校验失败：{errors[0]}",
            hint="检查 templates/project/project.yaml 与 templates/project/gitignore",
        )
    generate_files(target, project)
    _git_init(target)
    _git_commit(target, "chore: 由 ftflow 生成工程骨架")


def new_project(
    root: Path,
    name: str,
    goal: str | None,
    model: str | None,
    *,
    options: NewProjectOptions | None = None,
) -> Path:
    """按模板生成可独立运行的工程并 git init；已存在则拒绝，不覆盖。

    先在临时目录里造好再原子改名，任何一步失败都不留半成品工程（US-GEN-001）。
    options 承载可选 brief / method / auto_method / display_name / target。
    """
    validate_project_name(name)
    projects_dir = root / "projects"
    target = projects_dir / name
    if target.exists():
        raise FtwError(f"工程已存在：{target}", hint="换一个名字，或先归档旧工程")
    _assert_inside(target, projects_dir)
    temp = projects_dir / f"{TEMP_PROJECT_PREFIX}{name}-{os.getpid()}"
    _cleanup_temp(temp, projects_dir)
    try:
        _build_project(temp, name, goal, model, options=options)
        os.replace(temp, target)
    except BaseException:
        _cleanup_temp(temp, projects_dir)
        raise
    return target


# 生成工程的 git 首提要带上种子任务（.jsonl 文本）：
# core/vcs.py 的白名单按后缀放行，.jsonl 不在其中，而种子是工程源文件不是数据产物；
# 不入库的话工程一生成就是脏的，ftflow archive 会拒绝。
EXTRA_STAGEABLE_DIRS = ("distill/tasks",)
EXTRA_STAGEABLE_SUFFIXES = (".jsonl",)


def _extra_text_paths(root: Path) -> list[str]:
    """种子任务等 .jsonl 文本的相对路径：与白名单分开收集，避免重复。"""
    out: list[str] = []
    for rel_dir in EXTRA_STAGEABLE_DIRS:
        directory = root / rel_dir
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in EXTRA_STAGEABLE_SUFFIXES:
                out.append(path.relative_to(root).as_posix())
    return out


def _git_init(path: Path) -> None:
    """R12：生成即 git init。git 不在时留提示文件，不阻断生成。"""
    try:
        subprocess.run(["git", "init", "-q"], cwd=path, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        _record_git_failure(path, "git init", _failure_reason(exc))
        return
    _install_pre_commit(path)


def _install_pre_commit(path: Path) -> None:
    """装 pre-commit 钩子：权重与大文件不进版本库（PRD US-MGR-005）。

    钩子装不上不阻断生成：工程照样能用，只是少了这层保险，记录原因即可。
    """
    target = path / ".git" / "hooks" / "pre-commit"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(TEMPLATE_PRE_COMMIT.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)
    except OSError as exc:
        _record_git_failure(path, "安装 pre-commit 钩子", _failure_reason(exc))


def _git_commit(path: Path, message: str) -> None:
    """首个快照：只提交白名单里的文本文件；失败不阻断生成，但记录原因。"""
    try:
        paths, _ = vcs.stage_text_files(path)
        paths.extend(_extra_text_paths(path))
        vcs.commit_files(path, paths, message)
    except (OSError, subprocess.CalledProcessError, FtwError) as exc:
        _record_git_failure(path, "git commit", _failure_reason(exc))


def list_projects(root: Path) -> list[dict[str, str]]:
    """列出 projects/*/project.yaml 的摘要；坏文件不抛错，标记为 invalid。"""
    base = root / "projects"
    rows: list[dict[str, str]] = []
    if not base.is_dir():
        return rows
    for project_yaml in sorted(base.glob("*/project.yaml")):
        if project_yaml.parent.name.startswith("."):
            continue  # 隐藏目录（生成中的临时目录）不是工程
        project, errors = load_project(project_yaml)
        rows.append(
            {
                "name": project_yaml.parent.name,
                "version": project.metadata.version if not errors else "-",
                "status": "ok" if not errors else f"invalid({len(errors)})",
                "path": str(project_yaml.parent),
            }
        )
    return rows


def validate_project_file(path: Path) -> list[str]:
    """给 CLI 用：返回可读的错误行。"""
    _, errors = load_project(path)
    lines = [str(error) for error in errors]
    lines += dataset_version_errors(path.parent)
    return lines


def data_version(project_dir: Path) -> str:
    """当前数据版本（记在质量报告里）；没有就返回空串。"""
    report = project_dir / "reports" / "data_quality.json"
    if not report.is_file():
        return ""
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("version") or "")


def dataset_version_errors(project_dir: Path) -> list[str]:
    """训练用的数据版本不在了就说清楚：起跑前不该拿缺的数据开跑（PRD US-DATA-005）。

    版本号记在质量报告里（构建时写的），报告不在就查不了——不猜。
    """
    version = data_version(project_dir)
    if not version:
        return []
    if not (project_dir / "datasets" / "processed" / version).is_dir():
        return [f"数据版本 {version} 不在了：datasets/processed/{version} 被删了"]
    return []


# 工程阶段：按目录里实际存在的东西推出来，不猜。
STAGE_INVALID = "invalid"
STAGE_EMPTY = "empty"
STAGE_DATA = "data"
STAGE_TRAINED = "trained"
STAGE_EVALUATED = "evaluated"
# 一次最多看多少条任务来填「最近 run」；工程数再多也就几十个。
MAX_STATUS_JOBS = 200


def project_stage(project_dir: Path, *, valid: bool) -> str:
    """工程阶段：数据 → 训练 → 评测，按实际产物推进。"""
    if not valid:
        return STAGE_INVALID
    if (project_dir / "reports" / "evaluation.json").is_file():
        return STAGE_EVALUATED
    adapters = project_dir / "artifacts" / "adapters"
    if adapters.is_dir() and any(adapters.iterdir()):
        return STAGE_TRAINED
    validated = project_dir / "datasets" / "validated"
    if validated.is_dir() and any(validated.glob("*.jsonl")):
        return STAGE_DATA
    if (project_dir / "datasets" / "source" / "raw.jsonl").is_file():
        return STAGE_DATA
    return STAGE_EMPTY


def project_disk_bytes(project_dir: Path) -> int:
    """工程目录占用：跳过 .git/ 避免重复 stat，使用 os.scandir 降低系统调用开销。"""
    total = 0
    stack = [project_dir]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name == ".git":
                            continue
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        try:
                            total += entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            continue
        except OSError:
            continue
    return total


def project_health(project_dir: Path, *, valid: bool = True) -> dict[str, Any]:
    """工程健康摘要：阶段、磁盘占用、git 是否干净、最近提交。"""
    git_state = "-"
    if vcs.is_repo(project_dir):
        git_state = "clean" if vcs.is_clean(project_dir) else "dirty"
    return {
        "stage": project_stage(project_dir, valid=valid),
        "disk_bytes": project_disk_bytes(project_dir),
        "git": git_state,
        "last_commit": vcs.last_commit(project_dir),
    }


def list_project_status(root: Path) -> list[dict[str, Any]]:
    """工程状态行（PRD US-MGR-004）：名称、阶段、最近 run、磁盘、git、最近提交。"""
    latest: dict[str, str] = {}
    if jobs.store_path(root).is_file():
        for job in jobs.list_jobs(root, limit=MAX_STATUS_JOBS):
            latest.setdefault(job.project, f"{job.kind} {job.status}")
    rows: list[dict[str, Any]] = []
    for row in list_projects(root):
        project_dir = Path(row["path"])
        health = project_health(project_dir, valid=row["status"] == "ok")
        rows.append({**row, **health, "last_run": latest.get(row["name"], "-")})
    return rows


# 剩余空间低于这个数就当危险：训练写 checkpoint 时会直接撑爆磁盘。
LOW_DISK_BYTES = 10 * 1024**3
RECENT_RUNS = 5


def _spec_summary(project_dir: Path) -> dict[str, Any]:
    """Spec 摘要：目标、任务/方法/后端、模型与关键超参。"""
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return {"valid": False, "error": str(errors[0])}
    step = project.training.steps[0]
    return {
        "valid": True,
        "name": project.metadata.name,
        "display_name": project.metadata.display_name,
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
    if locked_generator and locked_generator != ftflow.__version__:
        drift.append(f"生成器 {locked_generator} → 当前 {ftflow.__version__}")
    locked_hash = str((payload.get("templates") or {}).get("hash", ""))
    current_hash = generator.template_hash()
    if locked_hash and locked_hash != current_hash:
        drift.append(f"模板 hash {locked_hash} → 当前 {current_hash}")
    engine = payload.get("engine") or {}
    engine_name = str(engine.get("name", ""))
    locked_version = str(engine.get("version") or "")
    # 引擎比对交给端口适配器：core 里不反向 import adapters。
    status, message = ports.get_engine_adapter().version_status(engine_name, locked_version)
    note = message if status in {"missing", "unknown"} else ""
    if status == "mismatch":
        drift.append(message)
    return {"present": True, "lock": payload, "drift": drift, "note": note}


def _recent_runs(root: Path, name: str) -> list[dict[str, Any]]:
    """最近几个 run（SQL 下推按工程过滤）。"""
    rows = jobs.list_project_jobs(root, name, limit=RECENT_RUNS)
    return [
        {
            "id": job.id,
            "kind": job.kind,
            "status": job.status,
            "exit_code": job.exit_code,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
        }
        for job in rows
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
        "health": project_health(project_dir),
    }
