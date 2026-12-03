"""可用模型权重导出：merged / gguf / ollama（ADR-0023 §1 / REQ-UX-003）。

与 `core/export.py`（导出工程代码骨架，不含数据与权重）职责明确分离：
本模块把基座模型与训练产出的 LoRA adapter 合并或量化为可直接部署的模型资产。

强制红线护栏：
- R5 / R12：通过 `git check-ignore` 拒绝权重写入任何未忽略的 git 路径（退码 2）；
- R6：经 `core/locks.py` 获取工程锁与 GPU 锁，并调用 `runner.reject_concurrent`（退码 17）；
- §2.3 #1：目标目录非空时拒绝覆盖（退码 8）；
- §2.5 #3：纳入 JobStore（kind="model.export"），落盘 `cmd.json` 与 `export_manifest.json`；
- §3.3 #3：固定版本独立子进程调用训练引擎适配器，不在 core 硬编码引擎名。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.adapters import llamafactory
from ftflow.core import jobs, locks, models, runner
from ftflow.core.errors import EXIT_CONFIG, EXIT_PREFLIGHT, FtwError
from ftflow.core.export import EXIT_EXPORT
from ftflow.core.paths import PROJECT_NAME_PATTERN
from ftflow.core.spec import Project, load_project

EXPORT_FORMATS: tuple[str, ...] = ("merged", "gguf", "ollama")
QUANT_OPTIONS: tuple[str, ...] = ("q4_k_m", "q8_0", "f16")
MANIFEST_NAME = "export_manifest.json"
DEFAULT_EXPORTS_DIR = "artifacts/exports"

KIND_MODEL_EXPORT = "model.export"
RECIPE_NAME = "export_recipe.yaml"
MODELFILE_NAME = "Modelfile"
CMD_NAME = "cmd.json"
ENV_LLAMA_CPP_DIR = "FTFLOW_LLAMA_CPP_DIR"
CONVERT_SCRIPT = "convert_hf_to_gguf.py"
QUANTIZE_BINARY = "llama-quantize"
OLLAMA_BINARY = "ollama"
HASH_CHUNK_BYTES = 1 << 20
GIT_TIMEOUT_S = 10

GIT_TRACKED_HINT = "权重禁止落入未忽略的 git 路径，请改用默认 artifacts/exports/ 或仓库外目录"
LLAMA_CPP_MISSING_HINT = (
    "缺少 llama.cpp 工具（convert_hf_to_gguf.py / llama-quantize），"
    "请安装并设置 FTFLOW_LLAMA_CPP_DIR"
)
OLLAMA_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


@dataclass(frozen=True)
class _ExportPlan:
    """校验完成后的导出执行计划。"""

    project_dir: Path
    project: Project
    name: str
    fmt: str
    quant: str
    adapter_path: Path
    adapter_rel: str
    destination: Path
    merged_dir: Path
    recipe_path: Path
    model_path: str
    template: str
    ollama_name: str
    register: bool


@dataclass(frozen=True)
class _StepCommand:
    """单个子进程步骤：argv + 工作目录。"""

    argv: list[str]
    cwd: Path


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _run_git(cwd: Path, args: list[str]) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_head(project_dir: Path) -> str | None:
    completed = _run_git(project_dir, ["rev-parse", "HEAD"])
    if completed is None or completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def resolve_adapter(project_dir: Path, adapter: str = "") -> Path:
    """解析待导出的 LoRA adapter 目录（默认按 newest_adapter 口径）。"""
    project_root = project_dir.resolve()
    raw = adapter.strip()
    if not raw:
        rel = runner.newest_adapter(project_dir)
        if not rel:
            raise FtwError(
                f"工程 {project_dir.name} 未找到可用的训练 adapter",
                code=EXIT_CONFIG,
                hint="先完成一次训练产出 adapter",
            )
        return (project_dir / rel).resolve()

    if raw in {".", ".."}:
        raise FtwError(f"非法的 adapter 路径：{adapter}", code=EXIT_CONFIG)
    candidates: list[Path] = []
    if "/" not in raw and "\\" not in raw and not Path(raw).is_absolute():
        candidates.append(project_dir / "artifacts" / "adapters" / raw)
        candidates.append(project_dir / raw)
    else:
        candidates.append(project_dir / raw)

    for candidate in candidates:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(project_root) or resolved == project_root:
            raise FtwError(
                f"adapter 路径越出工程目录：{adapter}",
                code=EXIT_CONFIG,
                hint="adapter 必须位于当前工程目录内",
            )
        if resolved.is_dir():
            return resolved
    raise FtwError(
        f"adapter 目录不存在：{adapter}",
        code=EXIT_CONFIG,
        hint="检查 --adapter 路径，或先完成一次训练产出 adapter",
    )


def _nearest_existing_dir(target: Path) -> Path | None:
    probe = target if target.is_dir() else target.parent
    while not probe.is_dir() and probe != probe.parent:
        probe = probe.parent
    return probe if probe.is_dir() else None


def assert_not_tracked_by_git(target: Path) -> None:
    """R5 / R12 防权重入 git 护栏：目标位于未忽略的 git 路径时立即拒绝（退码 2）。"""
    resolved = target.expanduser().resolve()
    if ".git" in resolved.parts:
        raise FtwError(
            f"导出目录不能落在 .git 目录内：{resolved}",
            code=EXIT_CONFIG,
            hint=GIT_TRACKED_HINT,
        )
    probe = _nearest_existing_dir(resolved)
    if probe is None:
        return
    inside = _run_git(probe, ["rev-parse", "--is-inside-work-tree"])
    if inside is None:
        # git 命令不可用时向上扫描 .git 兜底 fail-closed，绝不放行可能被追踪的仓库路径（R5/R12）。
        if any((parent / ".git").exists() for parent in (probe, *probe.parents)):
            raise FtwError(
                f"无法运行 git check-ignore 且目标位于 git 仓库内：{resolved}",
                code=EXIT_CONFIG,
                hint=GIT_TRACKED_HINT,
            )
        return
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        return
    top_proc = _run_git(probe, ["rev-parse", "--show-toplevel"])
    if top_proc is None or top_proc.returncode != 0 or not top_proc.stdout.strip():
        return
    repo_root = Path(top_proc.stdout.strip()).resolve()
    try:
        rel = resolved.relative_to(repo_root)
    except ValueError:
        return
    if rel == Path("."):
        raise FtwError(
            f"导出目录不能是 git 仓库根目录：{resolved}",
            code=EXIT_CONFIG,
            hint=GIT_TRACKED_HINT,
        )
    check_path = f"{rel.as_posix().rstrip('/')}/"
    ignored = _run_git(repo_root, ["check-ignore", "-q", "--", check_path])
    if ignored is None or ignored.returncode != 0:
        raise FtwError(
            f"导出目录落在未忽略的 git 路径：{resolved}",
            code=EXIT_CONFIG,
            hint=GIT_TRACKED_HINT,
        )


def render_ollama_modelfile(gguf_filename: str, *, system: str = "") -> str:
    """生成包含相对 FROM 与聊天 TEMPLATE/停止词的标准 Ollama Modelfile。"""
    cleaned = gguf_filename.strip()
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        raise FtwError(f"非法的 GGUF 文件名：{gguf_filename!r}", code=EXIT_CONFIG)
    filename = Path(cleaned).name
    if not filename or filename in {".", ".."}:
        raise FtwError(f"非法的 GGUF 文件名：{gguf_filename!r}", code=EXIT_CONFIG)
    lines = [
        f"FROM ./{filename}",
        "",
        'TEMPLATE """{{- if .System }}<|im_start|>system',
        "{{ .System }}<|im_end|>",
        "{{ end }}{{- range .Messages }}<|im_start|>{{ .Role }}",
        "{{ .Content }}<|im_end|>",
        "{{ end }}<|im_start|>assistant",
        '"""',
        "",
        'PARAMETER stop "<|im_start|>"',
        'PARAMETER stop "<|im_end|>"',
        "PARAMETER temperature 0.7",
        "PARAMETER top_p 0.9",
    ]
    if system.strip():
        escaped = system.strip().replace('"""', '\\"\\"\\"')
        lines += ["", f'SYSTEM """{escaped}"""']
    return "\n".join(lines) + "\n"


def _find_llama_cpp_tool(tool_name: str) -> Path | None:
    """查找 llama.cpp 工具：优先 FTFLOW_LLAMA_CPP_DIR（含常见 build/bin 子目录），再查 PATH。"""
    base_env = os.environ.get(ENV_LLAMA_CPP_DIR)
    if base_env:
        base = Path(base_env).expanduser()
        candidates = (
            base / tool_name,
            base / "build" / "bin" / tool_name,
            base / "bin" / tool_name,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
    found = shutil.which(tool_name)
    return Path(found).resolve() if found else None


def _script_argv(script: Path, args: list[str]) -> list[str]:
    """按脚本类型组装执行 argv：可执行非 Python 脚本直接跑，其余交由 Python 解释器。"""
    if os.access(script, os.X_OK):
        try:
            first = script.read_text(encoding="utf-8", errors="replace").splitlines()[0]
        except (OSError, IndexError):
            first = ""
        if first.startswith("#!") and "python" not in first.lower():
            return [str(script), *args]
    return [sys.executable, str(script), *args]


def _validate_destination(destination: Path) -> None:
    """校验目标目录不可变契约（§2.3 #1）：已存在且非空则拒绝覆盖（退码 8）。"""
    if destination.exists() and (destination.is_file() or any(destination.iterdir())):
        raise FtwError(
            f"导出目录非空：{destination}",
            code=EXIT_EXPORT,
            hint="导出目录非空，请换 --out 目录或清理后重试",
        )


def _load_validated_project(root: Path, name: str) -> tuple[Path, Project]:
    if not PROJECT_NAME_PATTERN.fullmatch(name):
        raise FtwError(f"工程名非法：{name!r}", code=EXIT_CONFIG)
    project_dir = root / "projects" / name
    spec_path = project_dir / "project.yaml"
    if not spec_path.is_file():
        raise FtwError(
            f"工程不存在：{name}",
            code=EXIT_CONFIG,
            hint="用 ftflow list 查看已有工程",
        )
    project, errors = load_project(spec_path)
    if errors:
        raise FtwError(
            f"工程 Spec 校验不过：{errors[0]}",
            code=EXIT_CONFIG,
            hint=f"先执行 ftflow validate {name}",
        )
    return project_dir, project


def _validate_export_args(fmt: str, quant: str, ollama_name: str) -> None:
    if fmt not in EXPORT_FORMATS:
        raise FtwError(
            f"不支持的导出格式：{fmt}",
            code=EXIT_CONFIG,
            hint=f"可选格式：{', '.join(EXPORT_FORMATS)}",
        )
    if quant not in QUANT_OPTIONS:
        raise FtwError(
            f"不支持的量化档位：{quant}",
            code=EXIT_CONFIG,
            hint=f"可选档位：{', '.join(QUANT_OPTIONS)}",
        )
    if fmt == "ollama" and ollama_name and not OLLAMA_NAME_RE.fullmatch(ollama_name):
        raise FtwError(
            f"非法的 Ollama 模型名：{ollama_name!r}",
            code=EXIT_CONFIG,
            hint="仅允许字母、数字及 . _ : / -",
        )


def _build_plan(
    root: Path,
    name: str,
    *,
    fmt: str,
    adapter: str,
    out_dir: Path | None,
    quant: str,
    ollama_name: str,
    register: bool,
) -> _ExportPlan:
    _validate_export_args(fmt, quant, ollama_name.strip())
    project_dir, project = _load_validated_project(root, name)
    adapter_path = resolve_adapter(project_dir, adapter)
    adapter_id = adapter_path.name
    if out_dir is not None:
        destination = out_dir.expanduser().resolve()
    else:
        destination = (project_dir / DEFAULT_EXPORTS_DIR / f"{adapter_id}-{fmt}").resolve()

    assert_not_tracked_by_git(destination)
    _validate_destination(destination)

    resolved_ollama = ollama_name.strip() or f"{name}-{adapter_id}"
    snapshot = models.resolve_snapshot(
        project.model.id, project.model.source, models.platform_cache(project_dir)
    )
    model_path = str(snapshot) if snapshot is not None else project.model.id
    template = str(
        project.training.backend_options.get("template") or llamafactory.DEFAULT_EXPORT_TEMPLATE
    )
    merged_dir = destination if fmt == "merged" else destination / "merged"
    return _ExportPlan(
        project_dir=project_dir,
        project=project,
        name=name,
        fmt=fmt,
        quant=quant,
        adapter_path=adapter_path,
        adapter_rel=runner.relative_path(adapter_path, project_dir),
        destination=destination,
        merged_dir=merged_dir,
        recipe_path=destination / RECIPE_NAME,
        model_path=model_path,
        template=template,
        ollama_name=resolved_ollama,
        register=register,
    )


def _plan_preview_commands(plan: _ExportPlan) -> list[str]:
    """生成 dry-run 展示命令列表：不依赖外部工具已安装、不产生副作用。"""
    try:
        merge_argv = llamafactory.export_command(plan.recipe_path)
    except FtwError:
        merge_argv = [llamafactory.BINARY, "export", str(plan.recipe_path)]
    commands = [shlex.join(merge_argv)]
    if plan.fmt in ("gguf", "ollama"):
        convert_tool = _find_llama_cpp_tool(CONVERT_SCRIPT)
        convert_str = str(convert_tool) if convert_tool else CONVERT_SCRIPT
        f16_path = plan.destination / "model-f16.gguf"
        convert_cmd = [
            sys.executable,
            convert_str,
            str(plan.merged_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ]
        commands.append(shlex.join(convert_cmd))
        if plan.quant != "f16":
            quant_tool = _find_llama_cpp_tool(QUANTIZE_BINARY)
            quant_str = str(quant_tool) if quant_tool else QUANTIZE_BINARY
            final_gguf = plan.destination / f"model-{plan.quant}.gguf"
            quant_cmd = [quant_str, str(f16_path), str(final_gguf), plan.quant.upper()]
            commands.append(shlex.join(quant_cmd))
    if plan.fmt == "ollama":
        commands.append(f"ollama create {plan.ollama_name} -f {MODELFILE_NAME}")
    return commands


def _resolve_gguf_steps(plan: _ExportPlan) -> list[_StepCommand]:
    convert_tool = _find_llama_cpp_tool(CONVERT_SCRIPT)
    quant_tool = _find_llama_cpp_tool(QUANTIZE_BINARY) if plan.quant != "f16" else None
    if convert_tool is None or (plan.quant != "f16" and quant_tool is None):
        raise FtwError(
            "缺少 GGUF 转换或量化工具",
            code=EXIT_PREFLIGHT,
            hint=LLAMA_CPP_MISSING_HINT,
        )
    f16_path = plan.destination / "model-f16.gguf"
    steps = [
        _StepCommand(
            argv=_script_argv(
                convert_tool,
                [str(plan.merged_dir), "--outfile", str(f16_path), "--outtype", "f16"],
            ),
            cwd=plan.destination,
        )
    ]
    if plan.quant != "f16" and quant_tool is not None:
        final_gguf = plan.destination / f"model-{plan.quant}.gguf"
        steps.append(
            _StepCommand(
                argv=[str(quant_tool), str(f16_path), str(final_gguf), plan.quant.upper()],
                cwd=plan.destination,
            )
        )
    return steps


def _resolve_execution_steps(plan: _ExportPlan) -> tuple[list[_StepCommand], _StepCommand | None]:
    """真实执行前解析并校验全部外部命令（缺工具即刻退 10，避免留下半成品目录）。"""
    try:
        merge_argv = llamafactory.export_command(plan.recipe_path)
    except FtwError as exc:
        raise FtwError(exc.message, code=EXIT_PREFLIGHT, hint=exc.hint) from exc
    steps: list[_StepCommand] = [_StepCommand(argv=merge_argv, cwd=plan.project_dir)]
    register_step: _StepCommand | None = None

    if plan.fmt in ("gguf", "ollama"):
        steps.extend(_resolve_gguf_steps(plan))
    if plan.fmt == "ollama" and plan.register:
        ollama_bin = shutil.which(OLLAMA_BINARY)
        if ollama_bin is None:
            raise FtwError(
                "未找到 ollama CLI，无法自动登记模型",
                code=EXIT_PREFLIGHT,
                hint="请安装 ollama 后重试，或去掉 --register 手动执行 ollama create",
            )
        register_step = _StepCommand(
            argv=[ollama_bin, "create", plan.ollama_name, "-f", MODELFILE_NAME],
            cwd=plan.destination,
        )
    return steps, register_step


def _export_lock_names(project_dir: Path, name: str) -> tuple[str, ...]:
    """获取工程锁与（存在 GPU 时）GPU 锁，与训练互斥（R6 退码 17）。"""
    settings = runner.runtime_settings(project_dir)
    names = [runner.project_lock(name)]
    if settings.gpu != "none" and llamafactory.has_gpu() is not False:
        names.append(f"gpu-{settings.gpu}")
    return tuple(names)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_manifest_files(destination: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(destination.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(destination).as_posix()
        if rel == MANIFEST_NAME:
            continue
        entries.append(
            {
                "path": rel,
                "size": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return entries


def _run_step(step: _StepCommand, log_path: Path) -> None:
    """运行单个导出子进程并追加日志；失败抛出 EXIT_EXPORT。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"$ {shlex.join(step.argv)}\n")
        log_file.flush()
        try:
            completed = subprocess.run(
                step.argv,
                cwd=step.cwd,
                capture_output=True,
                text=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log_file.write(f"[error] {exc}\n")
            raise FtwError(
                f"导出命令启动失败：{exc}",
                code=EXIT_EXPORT,
                hint=f"查看日志：{log_path}",
            ) from exc
        if completed.stdout:
            log_file.write(completed.stdout)
        if completed.stderr:
            log_file.write(completed.stderr)
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip()[-300:]
            raise FtwError(
                f"导出命令执行失败（退出码 {completed.returncode}）",
                code=EXIT_EXPORT,
                hint=tail or f"查看日志：{log_path}",
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_export_inputs(
    plan: _ExportPlan,
    *,
    job_id: str,
    log_relative: str,
    display_commands: list[str],
    all_steps: list[_StepCommand],
    git_commit: str | None,
    created_at: str,
) -> None:
    plan.destination.mkdir(parents=True, exist_ok=True)
    plan.merged_dir.mkdir(parents=True, exist_ok=True)
    recipe = llamafactory.render_export_recipe(
        model_path=plan.model_path,
        adapter_path=str(plan.adapter_path),
        export_dir=str(plan.merged_dir),
        template=plan.template,
    )
    plan.recipe_path.write_text(
        yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    _write_json(
        plan.destination / CMD_NAME,
        {
            "job_id": job_id,
            "kind": KIND_MODEL_EXPORT,
            "project": plan.name,
            "format": plan.fmt,
            "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
            "adapter": plan.adapter_rel,
            "base_model": plan.project.model.id,
            "model_path": plan.model_path,
            "output_dir": str(plan.destination),
            "commands": display_commands,
            "argv_steps": [step.argv for step in all_steps],
            "engine": {"name": llamafactory.KIND, "version": llamafactory.version()},
            "git_commit": git_commit,
            "log_path": log_relative,
            "created_at": created_at,
        },
    )


def _write_manifest(
    plan: _ExportPlan, git_commit: str | None, created_at: str
) -> tuple[Path, dict[str, Any]]:
    manifest: dict[str, Any] = {
        "base_model": plan.project.model.id,
        "adapter": plan.adapter_rel,
        "format": plan.fmt,
        "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
        "git_commit": git_commit,
        "created_at": created_at,
        "files": _collect_manifest_files(plan.destination),
    }
    manifest_path = plan.destination / MANIFEST_NAME
    _write_json(manifest_path, manifest)
    return manifest_path, manifest


def _build_export_result(
    plan: _ExportPlan,
    *,
    job_id: str,
    manifest_path: Path,
    manifest: dict[str, Any],
    display_commands: list[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": True,
        "dry_run": False,
        "job_id": job_id,
        "project": plan.name,
        "format": plan.fmt,
        "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
        "adapter": plan.adapter_rel,
        "output_dir": str(plan.destination),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
        "commands": display_commands,
    }
    if plan.fmt == "ollama":
        result["modelfile"] = str(plan.destination / MODELFILE_NAME)
        result["ollama_name"] = plan.ollama_name
        result["ollama_command"] = f"ollama create {plan.ollama_name} -f {MODELFILE_NAME}"
        result["registered"] = bool(plan.register)
    return result


def _run_export_pipeline(
    plan: _ExportPlan,
    steps: list[_StepCommand],
    register_step: _StepCommand | None,
    log_path: Path,
) -> None:
    for step in steps:
        _run_step(step, log_path)
    if plan.fmt == "ollama":
        gguf_name = f"model-{plan.quant}.gguf"
        (plan.destination / MODELFILE_NAME).write_text(
            render_ollama_modelfile(gguf_name),
            encoding="utf-8",
        )
        if register_step is not None:
            _run_step(register_step, log_path)


def _execute_export(root: Path, plan: _ExportPlan) -> dict[str, Any]:
    steps, register_step = _resolve_execution_steps(plan)
    all_steps = [*steps, *([register_step] if register_step is not None else [])]
    display_commands = [shlex.join(step.argv) for step in all_steps]
    if plan.fmt == "ollama" and register_step is None:
        display_commands.append(f"ollama create {plan.ollama_name} -f {MODELFILE_NAME}")

    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(
        root,
        job_id,
        plan.name,
        KIND_MODEL_EXPORT,
        " && ".join(display_commands),
        log_relative,
        argv=steps[0].argv,
        run_dir=runner.relative_path(plan.destination, plan.project_dir),
    )
    jobs.mark_running(root, job_id)
    git_commit, created_at = _git_head(plan.project_dir), _now_iso()

    try:
        _write_export_inputs(
            plan,
            job_id=job_id,
            log_relative=log_relative,
            display_commands=display_commands,
            all_steps=all_steps,
            git_commit=git_commit,
            created_at=created_at,
        )
        _run_export_pipeline(plan, steps, register_step, root / log_relative)
        manifest_path, manifest = _write_manifest(plan, git_commit, created_at)
        jobs.mark_finished(root, job_id, 0)
    except FtwError as exc:
        jobs.mark_finished(root, job_id, exc.code or EXIT_EXPORT, reason=exc.message[:200])
        raise
    except Exception as exc:
        jobs.mark_finished(root, job_id, EXIT_EXPORT, reason=str(exc)[:200])
        raise FtwError(f"模型导出异常：{exc}", code=EXIT_EXPORT) from exc

    return _build_export_result(
        plan,
        job_id=job_id,
        manifest_path=manifest_path,
        manifest=manifest,
        display_commands=display_commands,
    )


def export_model(
    root: Path,
    name: str,
    *,
    fmt: str = "merged",
    adapter: str = "",
    out_dir: Path | None = None,
    quant: str = "q4_k_m",
    ollama_name: str = "",
    register: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """将微调产出的 adapter 导出为 merged / gguf / ollama 可用模型资产。"""
    plan = _build_plan(
        root,
        name,
        fmt=fmt,
        adapter=adapter,
        out_dir=out_dir,
        quant=quant,
        ollama_name=ollama_name,
        register=register,
    )
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "project": plan.name,
            "format": plan.fmt,
            "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
            "adapter": plan.adapter_rel,
            "output_dir": str(plan.destination),
            "commands": _plan_preview_commands(plan),
            "manifest_path": str(plan.destination / MANIFEST_NAME),
        }

    lock_names = _export_lock_names(plan.project_dir, plan.name)
    with locks.acquire(root, lock_names):
        runner.reject_concurrent(root, plan.name)
        return _execute_export(root, plan)
