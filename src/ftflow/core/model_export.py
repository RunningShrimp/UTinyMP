"""可用模型权重导出：merged / gguf / ollama（ADR-0023 §1、ADR-0028 决策 3 / REQ-EXP-101~102）。

与 `core/export.py`（导出工程代码骨架，不含数据与权重）职责明确分离：
本模块把基座模型与训练产出的 LoRA adapter 合并或量化为可直接部署的模型资产。

强制红线护栏：
- R5 / R12：通过 `git check-ignore` 拒绝权重写入任何未忽略的 git 路径（退码 2）；
- R6：经 `core/locks.py` 与 `runner.lock_resources` 获取工程锁与（非 Darwin MPS 时）GPU 锁；
- §2.3 #1：目标目录非空时拒绝覆盖（退码 8）；默认目录 gguf/ollama 附量化后缀防碰撞；
- §2.5 #3：纳入 JobStore（kind="model.export"），落盘 `cmd.json` 与 `export_manifest.json`；
- 后台导出经 `run_export_with_held_lock` 复用外部锁与 Job，输出直写 `sys.stdout`。
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from dataclasses import replace as replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import jobs, llama_cpp, locks, models, paths, ports, runner
from ftflow.core import settings as ws_settings
from ftflow.core._model_export_gguf import (
    CONVERT_SCRIPT as CONVERT_SCRIPT,
)
from ftflow.core._model_export_gguf import (
    EXPORT_TEMPLATES as EXPORT_TEMPLATES,
)
from ftflow.core._model_export_gguf import (
    IMATRIX_BINARY as IMATRIX_BINARY,
)
from ftflow.core._model_export_gguf import (
    IMATRIX_CALIBRATION_NAME as IMATRIX_CALIBRATION_NAME,
)
from ftflow.core._model_export_gguf import (
    IMATRIX_DATA_NAME as IMATRIX_DATA_NAME,
)
from ftflow.core._model_export_gguf import (
    INTERMEDIATE_F16_NAME as INTERMEDIATE_F16_NAME,
)
from ftflow.core._model_export_gguf import (
    MMPROJ_F16_NAME as MMPROJ_F16_NAME,
)
from ftflow.core._model_export_gguf import (
    QUANTIZE_BINARY as QUANTIZE_BINARY,
)
from ftflow.core._model_export_gguf import (
    ExportTemplateSpec as ExportTemplateSpec,
)
from ftflow.core._model_export_gguf import (
    _assert_mmproj_present as _assert_mmproj_present,
)
from ftflow.core._model_export_gguf import (
    _resolve_template as _resolve_template,
)
from ftflow.core._model_export_gguf import (
    _validate_imatrix_source as _validate_imatrix_source,
)
from ftflow.core._model_export_gguf import (
    build_imatrix_calibration_file as build_imatrix_calibration_file,
)
from ftflow.core._model_export_gguf import (
    is_vision_model as is_vision_model,
)
from ftflow.core._model_export_gguf import (
    match_export_template as match_export_template,
)
from ftflow.core._model_export_gguf import (
    render_ollama_modelfile as render_ollama_modelfile,
)
from ftflow.core._model_export_gguf import (
    verify_gguf_artifact as verify_gguf_artifact,
)
from ftflow.core._model_export_verify import (
    EXPORT_FORMATS as EXPORT_FORMATS,
)
from ftflow.core._model_export_verify import (
    MANIFEST_NAME as MANIFEST_NAME,
)
from ftflow.core._model_export_verify import (
    QUANT_OPTIONS as QUANT_OPTIONS,
)
from ftflow.core._model_export_verify import (
    QUANT_RECIPE_KEYS as QUANT_RECIPE_KEYS,
)
from ftflow.core._model_export_verify import (
    TOKENIZER_FILENAMES as TOKENIZER_FILENAMES,
)
from ftflow.core._model_export_verify import (
    WEIGHT_PATTERNS as WEIGHT_PATTERNS,
)
from ftflow.core._model_export_verify import (
    _assert_dequantized_export_recipe as _assert_dequantized_export_recipe,
)
from ftflow.core._model_export_verify import (
    _collect_manifest_files as _collect_manifest_files,
)
from ftflow.core._model_export_verify import (
    _git_head as _git_head,
)
from ftflow.core._model_export_verify import (
    _sha256_file as _sha256_file,
)
from ftflow.core._model_export_verify import (
    _validate_destination,
)
from ftflow.core._model_export_verify import (
    _validate_export_args as _validate_export_args,
)
from ftflow.core._model_export_verify import (
    _write_json as _write_json,
)
from ftflow.core._model_export_verify import (
    assert_not_tracked_by_git as assert_not_tracked_by_git,
)
from ftflow.core._model_export_verify import (
    default_export_dirname as default_export_dirname,
)
from ftflow.core._model_export_verify import (
    resolve_adapter as resolve_adapter,
)
from ftflow.core._model_export_verify import (
    verify_merged_export as verify_merged_export,
)
from ftflow.core.errors import EXIT_CONFIG, EXIT_PREFLIGHT, FtwError
from ftflow.core.export import EXIT_EXPORT
from ftflow.core.paths import PROJECT_NAME_PATTERN
from ftflow.core.spec import Project, load_project


def _engine(backend: str | None = None) -> Any:
    try:
        return ports.get_engine_adapter(backend)
    except TypeError:
        return ports.get_engine_adapter()


def _project_backend(project: Project) -> str | None:
    if not project.training.steps:
        return None
    backend = project.training.steps[0].backend
    return backend.strip() if isinstance(backend, str) and backend.strip() else None


def _resolve_engine(project: Project) -> Any:
    backend = _project_backend(project)
    try:
        return _engine(backend)
    except TypeError:
        return _engine()


DEFAULT_EXPORTS_DIR = "artifacts/exports"
KIND_MODEL_EXPORT = runner.KIND_MODEL_EXPORT
RECIPE_NAME = "export_recipe.yaml"
MODELFILE_NAME = "Modelfile"
CMD_NAME = "cmd.json"
ENV_LLAMA_CPP_DIR = llama_cpp.ENV_LLAMA_CPP_DIR
OLLAMA_BINARY = "ollama"
LLAMA_CPP_MISSING_HINT = (
    "缺少 llama.cpp 工具（convert_hf_to_gguf.py / llama-quantize），"
    "请安装并设置 FTFLOW_LLAMA_CPP_DIR"
)


@dataclass(frozen=True)
class ExportOptions:
    """模型导出参数对象（保持对外函数参数简洁 <= 5）。"""

    fmt: str = "merged"
    adapter: str = ""
    out_dir: Path | None = None
    quant: str = "q4_k_m"
    ollama_name: str = ""
    register: bool = False
    dry_run: bool = False
    use_imatrix: bool = False
    export_mmproj: bool | None = None
    verify_smoke: bool = False


@dataclass(frozen=True)
class _ExportPlan:
    """校验完成后的导出执行计划。"""

    root: Path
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
    template_warning: str
    ollama_name: str
    register: bool
    use_imatrix: bool = False
    export_mmproj: bool = False
    verify_smoke: bool = False


@dataclass(frozen=True)
class _StepCommand:
    """单个子进程步骤：argv + 工作目录。"""

    argv: list[str]
    cwd: Path


@dataclass(frozen=True)
class _PipelineOutcome:
    """导出流水线执行后的中间清理与可选 GGUF 校验结果。"""

    cleaned_intermediate: list[str]
    gguf_verification: dict[str, Any] | None = None


@dataclass(frozen=True)
class _ExportArtifacts:
    """一次导出的命令与日志元信息。"""

    job_id: str
    log_relative: str
    display_commands: list[str]
    all_steps: list[_StepCommand]
    git_commit: str | None
    created_at: str


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _find_llama_cpp_tool(tool_name: str, *, root: Path | None = None) -> Path | None:
    """委托 llama_cpp.find_tool，保持 model_export.shutil.which 可注入供测试 monkeypatch。"""
    return llama_cpp.find_tool(tool_name, root=root, which=shutil.which)


def _script_argv(script: Path, args: list[str]) -> list[str]:
    if os.access(script, os.X_OK):
        try:
            first = script.read_text(encoding="utf-8", errors="replace").splitlines()[0]
        except (OSError, IndexError):
            first = ""
        if first.startswith("#!") and "python" not in first.lower():
            return [str(script), *args]
    return [sys.executable, str(script), *args]


def _load_validated_project(root: Path, name: str) -> tuple[Path, Project]:
    if not PROJECT_NAME_PATTERN.fullmatch(name):
        raise FtwError(f"工程名非法：{name!r}", code=EXIT_CONFIG)
    project_dir = root / "projects" / name
    paths.assert_no_symlink_chain(project_dir, root)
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


def _imatrix_enabled(plan: _ExportPlan) -> bool:
    return plan.use_imatrix and plan.fmt in ("gguf", "ollama") and plan.quant != "f16"


def _mmproj_enabled(plan: _ExportPlan) -> bool:
    return plan.export_mmproj and plan.fmt in ("gguf", "ollama")


def _final_gguf_path(plan: _ExportPlan) -> Path:
    name = INTERMEDIATE_F16_NAME if plan.quant == "f16" else f"model-{plan.quant}.gguf"
    return plan.destination / name


def _build_plan(root: Path, name: str, options: ExportOptions) -> _ExportPlan:
    ollama_clean = options.ollama_name.strip()
    _validate_export_args(options.fmt, options.quant, ollama_clean)
    project_dir, project = _load_validated_project(root, name)
    adapter_path = resolve_adapter(project_dir, options.adapter)
    adapter_id = adapter_path.name
    if options.out_dir is not None:
        destination = options.out_dir.expanduser().resolve()
    else:
        dir_name = default_export_dirname(adapter_id, options.fmt, options.quant)
        dest_rel = project_dir / DEFAULT_EXPORTS_DIR / dir_name
        destination = paths.assert_no_symlink_chain(dest_rel, project_dir)
    assert_not_tracked_by_git(destination)
    _validate_destination(destination)
    snapshot = models.resolve_snapshot(
        project.model.id, project.model.source, models.platform_cache(project_dir)
    )
    model_path = str(snapshot) if snapshot is not None else project.model.id
    template, warning = _resolve_template(project)
    merged_dir = destination if options.fmt == "merged" else destination / "merged"
    export_mmproj = (
        is_vision_model(project, snapshot)
        if options.export_mmproj is None
        else bool(options.export_mmproj)
    )
    return _ExportPlan(
        root=root,
        project_dir=project_dir,
        project=project,
        name=name,
        fmt=options.fmt,
        quant=options.quant,
        adapter_path=adapter_path,
        adapter_rel=runner.relative_path(adapter_path, project_dir),
        destination=destination,
        merged_dir=merged_dir,
        recipe_path=destination / RECIPE_NAME,
        model_path=model_path,
        template=template,
        template_warning=warning,
        ollama_name=ollama_clean or f"{name}-{adapter_id}",
        register=options.register,
        use_imatrix=bool(options.use_imatrix),
        export_mmproj=export_mmproj,
        verify_smoke=bool(options.verify_smoke),
    )


def _gguf_convert_args(plan: _ExportPlan, *, mmproj: bool = False) -> list[str]:
    out = plan.destination / (MMPROJ_F16_NAME if mmproj else INTERMEDIATE_F16_NAME)
    extra = ["--mmproj"] if mmproj else []
    return [str(plan.merged_dir), *extra, "--outfile", str(out), "--outtype", "f16"]


def _imatrix_argv(plan: _ExportPlan, imatrix_bin: str) -> list[str]:
    return [
        imatrix_bin,
        "-m",
        str(plan.destination / INTERMEDIATE_F16_NAME),
        "-f",
        str(plan.destination / IMATRIX_CALIBRATION_NAME),
        "-o",
        str(plan.destination / IMATRIX_DATA_NAME),
    ]


def _quantize_argv(plan: _ExportPlan, quant_bin: str, *, use_imatrix: bool) -> list[str]:
    f16_path = plan.destination / INTERMEDIATE_F16_NAME
    final_gguf = plan.destination / f"model-{plan.quant}.gguf"
    argv = [quant_bin, str(f16_path), str(final_gguf), plan.quant.upper()]
    if use_imatrix:
        argv.extend(["--imatrix", str(plan.destination / IMATRIX_DATA_NAME)])
    return argv


def _gguf_preview_commands(plan: _ExportPlan) -> list[str]:
    convert_tool = _find_llama_cpp_tool(CONVERT_SCRIPT, root=plan.root)
    convert_str = str(convert_tool) if convert_tool else CONVERT_SCRIPT
    commands = [shlex.join([sys.executable, convert_str, *_gguf_convert_args(plan)])]
    if _mmproj_enabled(plan):
        commands.append(
            shlex.join([sys.executable, convert_str, *_gguf_convert_args(plan, mmproj=True)])
        )
    if plan.quant != "f16":
        use_imatrix = _imatrix_enabled(plan)
        if use_imatrix:
            # 干跑仅校验 valid.jsonl 存在与非软链，不落盘 calibration.txt。
            _validate_imatrix_source(plan.project_dir)
            imatrix_tool = _find_llama_cpp_tool(IMATRIX_BINARY, root=plan.root)
            imatrix_str = str(imatrix_tool) if imatrix_tool else IMATRIX_BINARY
            commands.append(shlex.join(_imatrix_argv(plan, imatrix_str)))
        quant_tool = _find_llama_cpp_tool(QUANTIZE_BINARY, root=plan.root)
        quant_str = str(quant_tool) if quant_tool else QUANTIZE_BINARY
        commands.append(shlex.join(_quantize_argv(plan, quant_str, use_imatrix=use_imatrix)))
    return commands


def _plan_preview_commands(plan: _ExportPlan) -> list[str]:
    adapter = _resolve_engine(plan.project)
    try:
        merge_argv = adapter.export_command(plan.recipe_path)
    except FtwError:
        merge_argv = [adapter.BINARY, "export", str(plan.recipe_path)]
    commands = [shlex.join(merge_argv)]
    if plan.fmt in ("gguf", "ollama"):
        commands.extend(_gguf_preview_commands(plan))
    if plan.fmt == "ollama":
        commands.append(f"ollama create {plan.ollama_name} -f {MODELFILE_NAME}")
    return commands


def _resolve_gguf_tools(plan: _ExportPlan) -> tuple[Path, Path | None, Path | None]:
    convert_tool = _find_llama_cpp_tool(CONVERT_SCRIPT, root=plan.root)
    quant_tool = (
        _find_llama_cpp_tool(QUANTIZE_BINARY, root=plan.root) if plan.quant != "f16" else None
    )
    if convert_tool is None or (plan.quant != "f16" and quant_tool is None):
        raise FtwError(
            "缺少 GGUF 转换或量化工具",
            code=EXIT_PREFLIGHT,
            hint=LLAMA_CPP_MISSING_HINT,
        )
    imatrix_tool: Path | None = None
    if _imatrix_enabled(plan):
        imatrix_tool = _find_llama_cpp_tool(IMATRIX_BINARY, root=plan.root)
        if imatrix_tool is None:
            raise FtwError(
                f"缺少 {IMATRIX_BINARY} 工具，无法执行 imatrix 校准量化",
                code=EXIT_PREFLIGHT,
                hint=LLAMA_CPP_MISSING_HINT,
            )
        _validate_imatrix_source(plan.project_dir)
    return convert_tool, quant_tool, imatrix_tool


def _resolve_gguf_steps(plan: _ExportPlan) -> list[_StepCommand]:
    convert_tool, quant_tool, imatrix_tool = _resolve_gguf_tools(plan)
    steps = [
        _StepCommand(
            argv=_script_argv(convert_tool, _gguf_convert_args(plan)),
            cwd=plan.destination,
        )
    ]
    if _mmproj_enabled(plan):
        steps.append(
            _StepCommand(
                argv=_script_argv(convert_tool, _gguf_convert_args(plan, mmproj=True)),
                cwd=plan.destination,
            )
        )
    if imatrix_tool is not None:
        steps.append(
            _StepCommand(argv=_imatrix_argv(plan, str(imatrix_tool)), cwd=plan.destination)
        )
    if plan.quant != "f16" and quant_tool is not None:
        steps.append(
            _StepCommand(
                argv=_quantize_argv(plan, str(quant_tool), use_imatrix=imatrix_tool is not None),
                cwd=plan.destination,
            )
        )
    return steps


def _resolve_post_merge_steps(
    plan: _ExportPlan,
) -> tuple[list[_StepCommand], _StepCommand | None]:
    post_steps: list[_StepCommand] = []
    register_step: _StepCommand | None = None
    if plan.fmt in ("gguf", "ollama"):
        post_steps.extend(_resolve_gguf_steps(plan))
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
    return post_steps, register_step


def _resolve_merge_argv(plan: _ExportPlan) -> list[str]:
    try:
        return list(_resolve_engine(plan.project).export_command(plan.recipe_path))
    except FtwError as exc:
        raise FtwError(exc.message, code=EXIT_PREFLIGHT, hint=exc.hint) from exc


def _preflight_engine_binary(plan: _ExportPlan) -> None:
    adapter = _resolve_engine(plan.project)
    binary_fn = getattr(adapter, "binary", None)
    if not callable(binary_fn):
        return
    try:
        binary_fn()
    except FtwError as exc:
        raise FtwError(exc.message, code=EXIT_PREFLIGHT, hint=exc.hint) from exc


def _export_lock_names(project_dir: Path, name: str) -> tuple[str, ...]:
    """对齐 runner.lock_resources 的 Darwin MPS 锁口径（R6 退码 17）。"""
    settings = runner.runtime_settings(project_dir)
    return runner.lock_resources(KIND_MODEL_EXPORT, name, settings.gpu)


def _emit_step_output(text: str, log_file: Any, secret_values: tuple[str, ...]) -> None:
    if not text:
        return
    cleaned = ws_settings.scrub_secrets(text, secret_values) if secret_values else text
    log_file.write(cleaned)
    log_file.flush()


def _run_step(
    step: _StepCommand, log_path: Path | None, secret_values: tuple[str, ...] = ()
) -> None:
    """运行单个导出子进程；log_path=None 时写 sys.stdout（后台 worker 单写日志）。"""
    stream_ctx = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream_ctx = log_path.open("a", encoding="utf-8")
    try:
        log_file = stream_ctx if stream_ctx is not None else sys.stdout
        _emit_step_output(f"$ {shlex.join(step.argv)}\n", log_file, secret_values)
        try:
            completed = subprocess.run(
                step.argv, cwd=step.cwd, capture_output=True, text=True, check=False
            )
        except (OSError, subprocess.SubprocessError) as exc:
            _emit_step_output(f"[error] {exc}\n", log_file, secret_values)
            hint = f"查看日志：{log_path}" if log_path is not None else "查看任务日志"
            raise FtwError(f"导出命令启动失败：{exc}", code=EXIT_EXPORT, hint=hint) from exc
        _emit_step_output(completed.stdout, log_file, secret_values)
        _emit_step_output(completed.stderr, log_file, secret_values)
        if completed.returncode != 0:
            raw_tail = (completed.stderr or completed.stdout or "").strip()[-300:]
            tail = ws_settings.scrub_secrets(raw_tail, secret_values) if secret_values else raw_tail
            fallback_hint = f"查看日志：{log_path}" if log_path is not None else "查看任务日志"
            raise FtwError(
                f"导出命令执行失败（退出码 {completed.returncode}）",
                code=EXIT_EXPORT,
                hint=tail or fallback_hint,
            )
    finally:
        if stream_ctx is not None:
            stream_ctx.close()


def _write_export_recipe(plan: _ExportPlan) -> Any:
    adapter = _resolve_engine(plan.project)
    recipe = adapter.render_export_recipe(
        model_path=plan.model_path,
        adapter_path=str(plan.adapter_path),
        export_dir=str(plan.merged_dir),
        template=plan.template,
    )
    _assert_dequantized_export_recipe(recipe)
    plan.destination.mkdir(parents=True, exist_ok=True)
    plan.merged_dir.mkdir(parents=True, exist_ok=True)
    plan.recipe_path.write_text(
        yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return adapter


def _write_cmd_json(plan: _ExportPlan, adapter: Any, artifacts: _ExportArtifacts) -> None:
    _write_json(
        plan.destination / CMD_NAME,
        {
            "job_id": artifacts.job_id,
            "kind": KIND_MODEL_EXPORT,
            "project": plan.name,
            "format": plan.fmt,
            "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
            "adapter": plan.adapter_rel,
            "base_model": plan.project.model.id,
            "model_path": plan.model_path,
            "template": plan.template,
            "output_dir": str(plan.destination),
            "commands": artifacts.display_commands,
            "argv_steps": [step.argv for step in artifacts.all_steps],
            "engine": {"name": adapter.KIND, "version": adapter.version()},
            "git_commit": artifacts.git_commit,
            "log_path": artifacts.log_relative,
            "created_at": artifacts.created_at,
        },
    )


def _write_export_inputs(plan: _ExportPlan, artifacts: _ExportArtifacts) -> None:
    adapter = _write_export_recipe(plan)
    _write_cmd_json(plan, adapter, artifacts)


def _write_manifest(
    plan: _ExportPlan,
    artifacts: _ExportArtifacts,
    *,
    outcome: _PipelineOutcome | None = None,
    verification: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    cleaned = outcome.cleaned_intermediate if outcome is not None else []
    manifest: dict[str, Any] = {
        "base_model": plan.project.model.id,
        "adapter": plan.adapter_rel,
        "format": plan.fmt,
        "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
        "template": plan.template,
        "template_warning": plan.template_warning or None,
        "cleaned_intermediate": list(cleaned),
        "git_commit": artifacts.git_commit,
        "created_at": artifacts.created_at,
        "files": _collect_manifest_files(plan.destination),
    }
    if _mmproj_enabled(plan):
        _assert_mmproj_present(plan.destination / MMPROJ_F16_NAME)
        manifest["mmproj_file"] = MMPROJ_F16_NAME
    if _imatrix_enabled(plan):
        manifest["imatrix_used"] = True
    if outcome is not None and outcome.gguf_verification is not None:
        manifest["gguf_verification"] = outcome.gguf_verification
    if verification is not None:
        manifest["verification"] = verification
    manifest_path = plan.destination / MANIFEST_NAME
    _write_json(manifest_path, manifest)
    return manifest_path, manifest


def _build_export_result(
    plan: _ExportPlan,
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
        "template": plan.template,
        "template_warning": plan.template_warning or None,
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


def _cleanup_intermediate_f16(plan: _ExportPlan) -> list[str]:
    if plan.fmt not in ("gguf", "ollama") or plan.quant not in ("q4_k_m", "q8_0"):
        return []
    final_gguf = plan.destination / f"model-{plan.quant}.gguf"
    f16_path = plan.destination / INTERMEDIATE_F16_NAME
    if (
        final_gguf.is_file()
        and final_gguf.stat().st_size > 0
        and f16_path.is_file()
        and not f16_path.is_symlink()
    ):
        f16_path.unlink()
        return [INTERMEDIATE_F16_NAME]
    return []


def _run_export_pipeline(
    plan: _ExportPlan,
    steps: list[_StepCommand],
    register_step: _StepCommand | None,
    log_path: Path | None,
) -> _PipelineOutcome:
    if _imatrix_enabled(plan):
        build_imatrix_calibration_file(
            plan.project_dir, plan.destination / IMATRIX_CALIBRATION_NAME
        )
    secret_values = ws_settings.secret_values_for_scrub(plan.root)
    for step in steps:
        _run_step(step, log_path, secret_values=secret_values)
    # 校验必须在删除中间 model-f16.gguf 之前完成，失败时保留 f16 便于排障重试。
    gguf_verification: dict[str, Any] | None = None
    if plan.verify_smoke and plan.fmt in ("gguf", "ollama"):
        mmproj_path = plan.destination / MMPROJ_F16_NAME if _mmproj_enabled(plan) else None
        gguf_verification = verify_gguf_artifact(_final_gguf_path(plan), mmproj_path=mmproj_path)
    cleaned = _cleanup_intermediate_f16(plan)
    if plan.fmt == "ollama":
        gguf_name = f"model-{plan.quant}.gguf"
        (plan.destination / MODELFILE_NAME).write_text(
            render_ollama_modelfile(
                gguf_name,
                model_id=plan.project.model.id,
                template_name=plan.template,
            ),
            encoding="utf-8",
        )
        if register_step is not None:
            _run_step(register_step, log_path, secret_values=secret_values)
    return _PipelineOutcome(cleaned_intermediate=cleaned, gguf_verification=gguf_verification)


def _execute_export_under_job(
    plan: _ExportPlan,
    job_id: str,
    log_relative: str,
    log_path: Path | None,
) -> dict[str, Any]:
    post_steps, register_step = _resolve_post_merge_steps(plan)
    # 必须先落盘 export_recipe.yaml 再调用 export_command（MLX fuse 需读取配方拼装参数）。
    adapter = _write_export_recipe(plan)
    merge_argv = _resolve_merge_argv(plan)
    steps = [_StepCommand(argv=merge_argv, cwd=plan.project_dir), *post_steps]
    all_steps = [*steps, *([register_step] if register_step is not None else [])]
    display_commands = [shlex.join(step.argv) for step in all_steps]
    if plan.fmt == "ollama" and register_step is None:
        display_commands.append(f"ollama create {plan.ollama_name} -f {MODELFILE_NAME}")
    artifacts = _ExportArtifacts(
        job_id=job_id,
        log_relative=log_relative,
        display_commands=display_commands,
        all_steps=all_steps,
        git_commit=_git_head(plan.project_dir),
        created_at=_now_iso(),
    )
    _write_cmd_json(plan, adapter, artifacts)
    outcome = _run_export_pipeline(plan, steps, register_step, log_path)
    base_snapshot = Path(plan.model_path) if Path(plan.model_path).is_dir() else None
    verification = verify_merged_export(
        plan.merged_dir,
        base_snapshot=base_snapshot,
        strict=False,
    )
    manifest_path, manifest = _write_manifest(
        plan,
        artifacts,
        outcome=outcome,
        verification=verification,
    )
    return _build_export_result(plan, job_id, manifest_path, manifest, display_commands)


def _execute_export(root: Path, plan: _ExportPlan) -> dict[str, Any]:
    _resolve_post_merge_steps(plan)
    _preflight_engine_binary(plan)
    command = f"ftflow model export {plan.name} --format {plan.fmt}"
    if plan.fmt in ("gguf", "ollama"):
        command += f" --quant {plan.quant}"
    job_id = jobs.next_id()
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(
        root,
        job_id,
        plan.name,
        KIND_MODEL_EXPORT,
        command,
        log_relative,
        run_dir=runner.relative_path(plan.destination, plan.project_dir),
    )
    jobs.mark_running(root, job_id)
    try:
        result = _execute_export_under_job(plan, job_id, log_relative, root / log_relative)
        jobs.mark_finished(root, job_id, 0)
        return result
    except FtwError as exc:
        jobs.mark_finished(root, job_id, exc.code or EXIT_EXPORT, reason=exc.message[:200])
        raise
    except Exception as exc:
        jobs.mark_finished(root, job_id, EXIT_EXPORT, reason=str(exc)[:200])
        raise FtwError(f"模型导出异常：{exc}", code=EXIT_EXPORT) from exc


def _build_background_export_cli(
    root: Path, name: str, options: ExportOptions
) -> tuple[str, list[str]]:
    argv = [
        sys.executable,
        "-m",
        "ftflow.runtime.model_export_cli",
        str(root),
        name,
        "--format",
        options.fmt,
        "--quant",
        options.quant,
    ]
    if options.adapter:
        argv.append(f"--adapter={options.adapter}")
    if options.ollama_name:
        argv.extend(["--ollama-name", options.ollama_name])
    if options.register:
        argv.append("--register")
    command = f"ftflow model export {name} --format {options.fmt}"
    if options.fmt in ("gguf", "ollama"):
        command += f" --quant {options.quant}"
    if options.adapter:
        command += f" --adapter={shlex.quote(options.adapter)}"
    if options.fmt == "ollama" and options.ollama_name:
        command += f" --ollama-name {options.ollama_name}"
    if options.fmt == "ollama" and options.register:
        command += " --register"
    return command, argv


def describe_model_export(
    root: Path, name: str, *, options: ExportOptions
) -> tuple[str, str, list[str], dict[str, Any]]:
    """预检导出计划并组装后台 model_export_cli 命令（不加锁、不建 Job）。"""
    if not options.dry_run and (
        options.use_imatrix or options.export_mmproj is not None or options.verify_smoke
    ):
        raise FtwError(
            "当前后台 model_export_cli 暂不支持 use_imatrix/export_mmproj/verify_smoke，"
            "请改用 dry_run=True 预览或 run_export_with_held_lock",
            code=EXIT_CONFIG,
        )
    plan = _build_plan(root, name, options)
    if not options.dry_run:
        _resolve_post_merge_steps(plan)
        _preflight_engine_binary(plan)
    command, argv = _build_background_export_cli(root, name, options)
    preview = {
        "ok": True,
        "dry_run": options.dry_run,
        "project": plan.name,
        "export_id": plan.destination.name,
        "format": plan.fmt,
        "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
        "adapter": plan.adapter_rel,
        "template": plan.template,
        "template_warning": plan.template_warning or None,
        "output_dir": runner.relative_path(plan.destination, plan.project_dir),
        "local_path": str(plan.destination),
        "git_ignored": True,
        "commands": _plan_preview_commands(plan),
        "manifest_path": runner.relative_path(plan.destination / MANIFEST_NAME, plan.project_dir),
    }
    return KIND_MODEL_EXPORT, command, argv, preview


def run_export_with_held_lock(
    root: Path, name: str, job_id: str, options: ExportOptions
) -> dict[str, Any]:
    """在外部已持锁且已建 running Job 下执行导出，输出直写 sys.stdout。"""
    plan = _build_plan(root, name, options)
    log_relative = f"state/logs/{job_id}.log"
    return _execute_export_under_job(plan, job_id, log_relative, log_path=None)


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
    options = ExportOptions(
        fmt=fmt,
        adapter=adapter,
        out_dir=out_dir,
        quant=quant,
        ollama_name=ollama_name,
        register=register,
        dry_run=dry_run,
    )
    plan = _build_plan(root, name, options)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "project": plan.name,
            "export_id": plan.destination.name,
            "format": plan.fmt,
            "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
            "adapter": plan.adapter_rel,
            "template": plan.template,
            "template_warning": plan.template_warning or None,
            "output_dir": str(plan.destination),
            "commands": _plan_preview_commands(plan),
            "manifest_path": str(plan.destination / MANIFEST_NAME),
        }
    lock_names = _export_lock_names(plan.project_dir, plan.name)
    with locks.acquire(root, lock_names):
        runner.reject_concurrent(root, plan.name)
        return _execute_export(root, plan)
