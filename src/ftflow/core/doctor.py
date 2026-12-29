"""环境体检与受审批保护的最小自举修复（ADR-0023 §3 / REQ-UX-004）。

设计红线：
- `run_checks` 为 L1 严格只读，零副作用（不建目录、不写文件、不初始化库）；
- 远端诊断走回调注册表（`register_remote_checker` / `remote_check_fn`），
  遵循 `core/hardware.py` 范式，不在 core 反向 import 远端部署层；
- 训练引擎探测走适配器公共接口，不在 core 出现引擎名字面量；
- `apply_fixes` 强制守卫 R1/R7（存在 running 任务立即退码 17）与 R4（须显式 yes=True，
  否则退码 6），仅执行白名单内工作区目录/权限修复并向 `agent/audit/doctor.jsonl` 写审计。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ftflow.core import hardware, jobs, locks, models, ports, runtime_plan, selector, settings
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONCURRENT, EXIT_PREFLIGHT, FtwError
from ftflow.core.paths import WORKSPACE_CACHE_DIR, WORKSPACE_FILE

Severity = Literal["error", "warn", "info"]

MIN_PYTHON_HARD = (3, 11)
RECOMMENDED_PYTHON = (3, 12)
MIN_DISK_FREE_GB = 10
JOBS_SCAN_LIMIT = 200

# 仅白名单内的检查项与工作区相对目录允许自动修复；严禁触碰系统 Python / 驱动 / ~/.ssh/known_hosts。
AUTO_FIX_CHECK_IDS = frozenset({"workspace_ready", "model_cache"})
WHITELIST_WORKSPACE_DIRS: tuple[str, ...] = (
    "state",
    "projects",
    WORKSPACE_CACHE_DIR,
    "agent/audit",
)
CRITICAL_WORKSPACE_DIRS = frozenset({"state", "projects"})
AUDIT_REL_PATH = Path("agent") / "audit" / "doctor.jsonl"
DOCTOR_FIX_LOCK = "doctor-fix"


def _engine() -> Any:
    return ports.get_engine_adapter()


@dataclass(frozen=True)
class DoctorCheck:
    """单项体检结果。"""

    id: str
    ok: bool
    severity: Severity
    detail: str
    fix_cmd: str = ""
    auto_fixable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ok": self.ok,
            "severity": self.severity,
            "detail": self.detail,
            "fix_cmd": self.fix_cmd,
            "auto_fixable": self.auto_fixable,
        }


RemoteChecker = Callable[[Path, str], list[DoctorCheck]]


@dataclass(frozen=True)
class FixOptions:
    """环境修复参数对象（收口 <= 5 参数，透传审批人与远端体检回调）。"""

    yes: bool = False
    actor: str = "human"
    approved_by: str | None = None
    target: str = ""
    remote_check_fn: RemoteChecker | None = None


_REMOTE_CHECKER: RemoteChecker | None = None


def register_remote_checker(fn: RemoteChecker | None) -> None:
    """注册远端目标诊断回调（避免 core 反向依赖远端模块，与 core/hardware.py 同范式）。"""
    global _REMOTE_CHECKER
    _REMOTE_CHECKER = fn


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _is_writable_dir(path: Path) -> bool:
    """只读权限探测：使用 os.access，不创建任何文件或目录。"""
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


def _check_python_version() -> DoctorCheck:
    ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    current = (sys.version_info.major, sys.version_info.minor)
    if current >= RECOMMENDED_PYTHON:
        return DoctorCheck("python_version", True, "info", f"Python {ver}（满足 ≥3.12）")
    if current >= MIN_PYTHON_HARD:
        return DoctorCheck(
            "python_version",
            True,
            "warn",
            f"Python {ver}（满足最低 ≥3.11，建议使用 3.12+）",
            fix_cmd="uv python install 3.12",
            auto_fixable=False,
        )
    return DoctorCheck(
        "python_version",
        False,
        "error",
        f"Python {ver} 版本过低（要求 ≥3.11）",
        fix_cmd="uv python install 3.12",
        auto_fixable=False,
    )


def _check_cli_tool(check_id: str, binary: str, fix_cmd: str) -> DoctorCheck:
    found = shutil.which(binary)
    if found:
        return DoctorCheck(check_id, True, "info", f"{binary} 可用：{found}")
    return DoctorCheck(
        check_id,
        False,
        "error",
        f"未找到 {binary} 命令",
        fix_cmd=fix_cmd,
        auto_fixable=False,
    )


def _resolve_cache_location(root: Path) -> tuple[Path, str | None, str | None]:
    """解析 (缓存路径, 工作区内相对路径或 None, 配置错误或 None)，保证零副作用。"""
    try:
        cache_path = settings.effective_cache_root(root)
    except FtwError as exc:
        return root / WORKSPACE_CACHE_DIR, None, exc.message
    root_resolved = root.resolve()
    resolved = cache_path.resolve()
    if resolved.is_relative_to(root_resolved):
        return resolved, resolved.relative_to(root_resolved).as_posix(), None
    return resolved, None, None


def _workspace_dirs(root: Path) -> tuple[str, ...]:
    """工作区受检/可修复目录：自定义工作区内缓存替代默认 cache/，外部缓存不报默认目录缺失。"""
    _, in_ws_rel, cfg_error = _resolve_cache_location(root)
    if cfg_error is not None or in_ws_rel is None:
        return tuple(rel for rel in WHITELIST_WORKSPACE_DIRS if rel != WORKSPACE_CACHE_DIR)
    dirs = [
        in_ws_rel if rel == WORKSPACE_CACHE_DIR else rel for rel in WHITELIST_WORKSPACE_DIRS
    ]
    return tuple(dict.fromkeys(dirs))


def _check_workspace(root: Path) -> DoctorCheck:
    manifest = root / WORKSPACE_FILE
    if not manifest.is_file():
        return DoctorCheck(
            "workspace_ready",
            False,
            "error",
            f"缺少 {WORKSPACE_FILE}（目录不是已初始化的 workspace：{root}）",
            fix_cmd="ftflow init",
            auto_fixable=False,
        )
    missing: list[str] = []
    unwritable: list[str] = []
    for rel in _workspace_dirs(root):
        path = root / rel
        if not path.is_dir():
            missing.append(f"{rel}/")
        elif not _is_writable_dir(path):
            unwritable.append(f"{rel}/")
    if not missing and not unwritable:
        return DoctorCheck("workspace_ready", True, "info", f"workspace 结构完整且可写：{root}")
    parts: list[str] = []
    if missing:
        parts.append(f"缺少目录 {', '.join(missing)}")
    if unwritable:
        parts.append(f"目录不可写 {', '.join(unwritable)}")
    all_bad = (*missing, *unwritable)
    has_critical = any(item.rstrip("/") in CRITICAL_WORKSPACE_DIRS for item in all_bad)
    return DoctorCheck(
        "workspace_ready",
        False,
        "error" if has_critical else "warn",
        "；".join(parts),
        fix_cmd="ftflow doctor --fix --yes",
        auto_fixable=True,
    )


def _check_container_runtime(
    env: runtime_plan.TargetEnvironment | None = None,
) -> DoctorCheck:
    target_env = env if env is not None else runtime_plan.collect_local_environment()
    states = (
        ("podman", target_env.podman_available, target_env.podman_working),
        ("docker", target_env.docker_available, target_env.docker_working),
    )
    working = [name for name, _avail, is_ok in states if is_ok]
    not_working = [name for name, avail, is_ok in states if avail and not is_ok]
    if working:
        parts = [f"容器运行时就绪：{'、'.join(working)}（Podman/Docker 均为一等支持）"]
        if not_working:
            parts.append(f"已安装但守护进程不可用：{'、'.join(not_working)}")
        return DoctorCheck("container_runtime", True, "info", "；".join(parts))
    if not_working:
        return DoctorCheck(
            "container_runtime",
            False,
            "warn",
            f"检测到容器 CLI（{'、'.join(not_working)}），但守护进程不可用"
            "（容器模式暂不可用，本机冒烟不受影响）",
            fix_cmd="启动 podman machine 或 docker daemon 后重试",
            auto_fixable=False,
        )
    return DoctorCheck(
        "container_runtime",
        False,
        "warn",
        "未检测到 podman 或 docker（容器模式不可用，本机冒烟不受影响）",
        fix_cmd="安装 podman 或 docker 并启动对应守护进程",
        auto_fixable=False,
    )


def _check_runtime_plan(
    env: runtime_plan.TargetEnvironment | None = None,
) -> DoctorCheck:
    target_env = env if env is not None else runtime_plan.collect_local_environment()
    try:
        plan = runtime_plan.decide_execution_plan(
            target_env, runtime_plan.PlanOptions(requested_mode="auto")
        )
    except FtwError as exc:
        return DoctorCheck(
            "runtime_plan",
            False,
            "error" if exc.code == EXIT_PREFLIGHT else "warn",
            f"动态运行方案预检未通过（退出码 {exc.code}）：{exc.message}",
            fix_cmd=exc.hint or "",
            auto_fixable=False,
        )
    parts = [f"mode={plan.mode}"]
    if plan.engine:
        parts.append(f"engine={plan.engine}")
    if plan.cuda_wheel is not None:
        parts.append(
            f"cuda={plan.cuda_wheel.cuda_tag} (torch=={plan.cuda_wheel.torch_version}, "
            f"{plan.cuda_wheel.attention_backend})"
        )
    elif target_env.accelerator == "cuda":
        parts.append("cuda=未知（sdpa）")
    if plan.fallback_used:
        parts.append("已回退备选运行时")
    if plan.needs_venv_bootstrap:
        parts.append("需首次引导托管 venv")
    return DoctorCheck("runtime_plan", True, "info", "；".join(parts))


def _check_hardware(hw_profile: hardware.HardwareProfile | None = None) -> DoctorCheck:
    profile = hw_profile if hw_profile is not None else hardware.collect_local()
    disk_gb = profile.disk_free_gb
    disk_text = f"可用磁盘 {disk_gb} GB" if disk_gb is not None else "可用磁盘未知"
    low_disk = disk_gb is not None and disk_gb < MIN_DISK_FREE_GB
    if profile.accelerator == "cuda":
        gpu_desc = profile.gpu_name or "NVIDIA GPU"
        vram_part = f", {profile.vram_total_mib} MiB" if profile.vram_total_mib else ""
        detail = f"CUDA：{gpu_desc} x{profile.gpu_count}{vram_part}；{disk_text}"
        severity: Severity = "warn" if (profile.stale or low_disk) else "info"
        return DoctorCheck("hardware_accelerator", not low_disk, severity, detail)
    if profile.accelerator == "mps":
        if profile.memory_gb is not None:
            budget = round(profile.memory_gb * selector.MPS_MEMORY_RATIO, 1)
            mem_part = f"统一内存 {profile.memory_gb} GB，LoRA 预算约 {budget:g} GB"
        else:
            mem_part = f"支持 bf16 LoRA，按统一内存×{selector.MPS_MEMORY_RATIO} 折算预算"
        detail = f"Apple MPS（{mem_part}，不支持 QLoRA）；{disk_text}"
        return DoctorCheck(
            "hardware_accelerator",
            not low_disk,
            "warn" if low_disk else "info",
            detail,
        )
    return DoctorCheck(
        "hardware_accelerator",
        False,
        "warn",
        f"仅检测到 CPU（无 CUDA/MPS，正式训练建议配置 GPU 目标）；{disk_text}",
        fix_cmd="ftflow target add <alias> <user@host>",
        auto_fixable=False,
    )


def _check_train_engine() -> DoctorCheck:
    adapter = _engine()
    if adapter.engine_present():
        ver = adapter.version()
        return DoctorCheck(
            "train_engine",
            True,
            "info",
            f"训练引擎 {adapter.KIND} 可用（版本 {ver or '未知'}）",
        )
    return DoctorCheck(
        "train_engine",
        False,
        "warn",
        f"未检测到训练引擎命令 {adapter.BINARY}",
        fix_cmd=f"在训练环境安装 {adapter.KIND}，或设置 {adapter.ENV_BINARY}",
        auto_fixable=False,
    )


def _probe_env_cache(env_cache: str | None) -> tuple[bool, Path | None]:
    if not env_cache:
        return True, None
    env_cache_path = Path(env_cache).expanduser()
    probe = env_cache_path if env_cache_path.exists() else env_cache_path.parent
    return _is_writable_dir(probe), env_cache_path


def _missing_cache_check(root: Path, cache_path: Path, in_workspace: bool) -> DoctorCheck:
    if not in_workspace:
        return DoctorCheck(
            "model_cache",
            False,
            "warn",
            f"modelscope 可用，但外部缓存目录不可用：{cache_path}",
            fix_cmd=f"手动创建并确保可写：{cache_path}",
            auto_fixable=False,
        )
    is_workspace = (root / WORKSPACE_FILE).is_file()
    return DoctorCheck(
        "model_cache",
        False,
        "warn",
        f"modelscope 可用，但 workspace 缓存目录不可用：{cache_path}",
        fix_cmd="ftflow doctor --fix --yes" if is_workspace else "ftflow init",
        auto_fixable=is_workspace,
    )


def _cache_issue_check(
    ms_cli: str | None,
    cache_path: Path,
    cache_ok: bool,
    in_workspace: bool,
    env_probe: tuple[bool, Path | None],
) -> DoctorCheck:
    env_cache_ok, env_cache_path = env_probe
    issues: list[str] = []
    if not ms_cli:
        issues.append("未找到 modelscope CLI")
    if env_cache_path is not None and not env_cache_ok:
        issues.append(f"{models.MODELSCOPE_CACHE_ENV} 不可写：{env_cache_path}")
    if not cache_ok:
        label = "workspace 缓存目录" if in_workspace else "外部缓存目录"
        issues.append(f"{label}不可用：{cache_path}")
    fix = "pip install modelscope" if not ms_cli else f"检查 {models.MODELSCOPE_CACHE_ENV} 目录权限"
    return DoctorCheck(
        "model_cache", False, "warn", "；".join(issues), fix_cmd=fix, auto_fixable=False
    )


def _check_model_cache(root: Path) -> DoctorCheck:
    cache_path, in_ws_rel, cfg_error = _resolve_cache_location(root)
    if cfg_error is not None:
        return DoctorCheck(
            "model_cache",
            False,
            "error",
            f"缓存目录配置无效：{cfg_error}",
            fix_cmd="检查 state/settings.json 的 cache_root 配置",
            auto_fixable=False,
        )
    ms_cli = shutil.which("modelscope")
    env_cache_ok, env_cache_path = _probe_env_cache(os.environ.get(models.MODELSCOPE_CACHE_ENV))
    cache_ok = _is_writable_dir(cache_path)
    if ms_cli and cache_ok and env_cache_ok:
        shown = env_cache_path if env_cache_path is not None else cache_path
        return DoctorCheck(
            "model_cache",
            True,
            "info",
            f"modelscope 可用（{ms_cli}），缓存可写：{shown}",
        )
    if ms_cli and not cache_ok and env_cache_ok:
        return _missing_cache_check(root, cache_path, in_ws_rel is not None)
    return _cache_issue_check(
        ms_cli, cache_path, cache_ok, in_ws_rel is not None, (env_cache_ok, env_cache_path)
    )


def run_checks(
    root: Path,
    *,
    target: str = "",
    remote_check_fn: RemoteChecker | None = None,
) -> list[DoctorCheck]:
    """执行 L1 只读环境体检，保证零磁盘副作用。"""
    env = runtime_plan.collect_local_environment()
    checks = [
        _check_python_version(),
        _check_cli_tool("tool_uv", "uv", "curl -LsSf https://astral.sh/uv/install.sh | sh"),
        _check_cli_tool("tool_git", "git", "安装 git 并确保在 PATH 中"),
        _check_workspace(root),
        _check_container_runtime(env),
        _check_hardware(),
        _check_train_engine(),
        _check_model_cache(root),
        _check_runtime_plan(env),
    ]
    if target:
        checker = remote_check_fn if remote_check_fn is not None else _REMOTE_CHECKER
        if checker is None:
            checks.append(
                DoctorCheck(
                    "remote_target",
                    False,
                    "error",
                    f"未注册远端诊断回调，无法检查目标：{target}",
                    fix_cmd=f"先执行 ftflow target test {target}",
                    auto_fixable=False,
                )
            )
        else:
            checks.extend(checker(root, target))
    return checks


def _dir_fix_items(root: Path, check_id: str, rel_dirs: tuple[str, ...]) -> list[dict[str, Any]]:
    root_resolved = root.resolve()
    items: list[dict[str, Any]] = []
    for rel in rel_dirs:
        target = root / rel
        resolved = target.resolve()
        if not resolved.is_relative_to(root_resolved):
            continue
        if not target.exists():
            items.append(
                {
                    "check_id": check_id,
                    "action": "mkdir",
                    "relative": rel,
                    "target": str(target),
                    "command": f"mkdir -p {target}",
                    "description": f"补建工作区缺失目录 {rel}/",
                }
            )
        elif target.is_dir() and not _is_writable_dir(target):
            items.append(
                {
                    "check_id": check_id,
                    "action": "chmod",
                    "relative": rel,
                    "target": str(target),
                    "command": f"chmod u+rwx {target}",
                    "description": f"修复工作区目录写权限 {rel}/",
                }
            )
    return items


def plan_fixes(root: Path, checks: list[DoctorCheck]) -> list[dict[str, Any]]:
    """仅针对白名单内可自动修复项产出确定性变更计划（零副作用）。"""
    _, in_ws_rel, cfg_error = _resolve_cache_location(root)
    ws_dirs = _workspace_dirs(root)
    cache_dirs = (in_ws_rel,) if (cfg_error is None and in_ws_rel is not None) else ()
    plan: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for check in checks:
        if check.ok or not check.auto_fixable or check.id not in AUTO_FIX_CHECK_IDS:
            continue
        rel_dirs = ws_dirs if check.id == "workspace_ready" else cache_dirs
        for item in _dir_fix_items(root, check.id, rel_dirs):
            key = (str(item["action"]), str(item["relative"]))
            if key in seen:
                continue
            seen.add(key)
            plan.append(item)
    return plan


def _running_jobs(root: Path) -> list[jobs.Job]:
    """查询在跑任务（含 lost：远端失联仍算在跑，AGENTS §3.4 #2）；无 jobs.db 避免副作用。"""
    return jobs.active_jobs(root)


def _execute_fix_item(root: Path, item: dict[str, Any]) -> tuple[int, str]:
    """执行单条白名单修复动作，强校验目标仍在 workspace 根目录内。"""
    target = Path(str(item["target"]))
    if not target.resolve().is_relative_to(root.resolve()):
        return 1, f"拒绝越界路径：{target}"
    action = str(item["action"])
    try:
        if action == "mkdir":
            target.mkdir(parents=True, exist_ok=True)
            return 0, ""
        if action == "chmod":
            mode = target.stat().st_mode
            os.chmod(target, mode | 0o700)
            return 0, ""
    except OSError as exc:
        return 1, str(exc)
    return 1, f"不支持的修复动作：{action}"


def _append_audit_record(audit_path: Path, record: dict[str, Any]) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _build_audit_record(
    item: dict[str, Any], actor: str, approved_by: str, exit_code: int, error: str
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "at": _now_iso(),
        "actor": actor,
        "approved_by": approved_by,
        "check_id": item["check_id"],
        "action": item["action"],
        "target": item["target"],
        "command": item["command"],
        "exit_code": exit_code,
    }
    if error:
        record["error"] = error
    return record


def _assert_no_running_jobs(root: Path) -> None:
    running = _running_jobs(root)
    if not running:
        return
    ids = ", ".join(job.id for job in running[:5])
    raise FtwError(
        f"存在在跑任务（{ids}），拒绝执行环境修复",
        code=EXIT_CONCURRENT,
        hint="存在在跑任务，禁止 doctor --fix 改动运行环境（R1/R7）",
    )


def apply_fixes(
    root: Path,
    checks: list[DoctorCheck],
    *,
    options: FixOptions | None = None,
) -> dict[str, Any]:
    """受 R1/R7 在跑保护与 R4 审批门保护的白名单环境修复，写审计并返回前后对比。"""
    opts = options if options is not None else FixOptions()
    _assert_no_running_jobs(root)
    plan = plan_fixes(root, checks)
    if plan and not opts.yes:
        raise FtwError(
            f"存在 {len(plan)} 项待审批的环境修复（命中 R4 红线）",
            code=EXIT_APPROVAL,
            hint="环境修复命中 R4 审批红线，确认变更计划后加 --yes 执行",
        )

    approved_by = opts.approved_by or f"{opts.actor}:--yes"
    audit_path = root / AUDIT_REL_PATH
    applied: list[dict[str, Any]] = []
    if plan:
        # 仅在确需落盘时加锁（拒绝路径保持零磁盘副作用），并在锁内复核在跑任务防 TOCTOU。
        with locks.acquire(root, (DOCTOR_FIX_LOCK,)):
            _assert_no_running_jobs(root)
            for item in plan:
                exit_code, error = _execute_fix_item(root, item)
                record = _build_audit_record(item, opts.actor, approved_by, exit_code, error)
                _append_audit_record(audit_path, record)
                applied.append(record)

    after = run_checks(root, target=opts.target, remote_check_fn=opts.remote_check_fn)
    return {
        "ok": all(entry["exit_code"] == 0 for entry in applied),
        "applied": applied,
        "audit_path": str(audit_path),
        "before": [check.to_dict() for check in checks],
        "after": [check.to_dict() for check in after],
    }
