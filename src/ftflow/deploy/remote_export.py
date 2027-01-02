"""远端模型权重导出、SHA-256 回收与 R4 远端工作目录清理（REQ-CLOUD-004）。

职责边界：
- 复用 core/model_export 的格式校验、adapter 解析、模板解析、git ignore 与反量化配方门禁；
- 绝不向远端配方写入控制面宿主绝对快照路径（`model_name_or_path` 恒为 Spec 的 model.id）；
- 派发前校验远端主机指纹（`ensure_host_key(..., accept_new=False)`，绝不自动信任未知指纹）；
- 派发任务强制 `exclusive_gpu=True`（R6），并通过 argv 列表调用远端纯标准库脚本（无 shell 注入）；
- 回收阶段先校验远端任务终态 `succeeded` 且 `exit_code == 0`，
  再严格限域 manifest 路径并校验 SHA-256；
- 远端状态写入独立 sidecar `remote_export_state.json`，绝不原地篡改远端 `export_manifest.json`；
- 清理阶段强制 R4 `confirm=True` 门禁（否则退 6），原子更新 sidecar 并追加审计。
"""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from ftflow.core import fs, jobs, lifecycle, model_export, paths, ports, runner
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_EXPORT,
    EXIT_REMOTE_VERIFY,
    FtwError,
)
from ftflow.core.paths import PROJECT_NAME_PATTERN
from ftflow.deploy import _remote_venv, remote

TARGET_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
EXPORT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
KIND_MODEL_EXPORT_REMOTE = "model.export.remote"
REMOTE_EXPORT_JOB_KIND = "model.export"
META_FILENAME = "export_meta.json"
REMOTE_NOTE_FILENAME = "remote.json"
REMOTE_EXPORT_STATE_FILENAME = "remote_export_state.json"

# 远端执行的纯标准库导出脚本：全部参数经 sys.argv 传入，绝不拼接 shell 或字符串插值。
_REMOTE_EXPORT_SCRIPT = """
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

(
    recipe_rel,
    engine_bin,
    fmt,
    quant,
    output_dir,
    merged_rel,
    ollama_name,
    reg_flag,
    modelfile_rel,
    meta_rel,
) = sys.argv[1:11]
out = Path(output_dir)
merged = Path(merged_rel)
out.mkdir(parents=True, exist_ok=True)
merged.mkdir(parents=True, exist_ok=True)
if engine_bin == "python":
    import importlib, yaml
    recipe = yaml.safe_load(Path(recipe_rel).read_text(encoding="utf-8")) or {}
    model_id = str(recipe.get("model_name_or_path") or recipe.get("model") or "").strip()
    adapter_dir = str(
        recipe.get("adapter_name_or_path") or recipe.get("adapter_path") or ""
    ).strip()
    if not model_id or model_id.startswith("-"):
        raise SystemExit(f"非法的基座模型标识：{model_id!r}")
    if not adapter_dir or not Path(adapter_dir).is_dir():
        raise SystemExit(f"adapter 目录不存在：{adapter_dir!r}")
    use_ms = os.environ.get("USE_MODELSCOPE_HUB") == "1"
    if use_ms and "/" in model_id and not Path(model_id).exists():
        model_id = str(importlib.import_module("modelscope").snapshot_download(model_id))
    torch = importlib.import_module("torch")
    tf = importlib.import_module("transformers")
    peft = importlib.import_module("peft")
    try:
        base = tf.AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, low_cpu_mem_usage=True
        )
    except TypeError:
        base = tf.AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
    merged_model = peft.PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged_model.save_pretrained(str(merged), safe_serialization=True)
    tok_src = adapter_dir if (Path(adapter_dir) / "tokenizer_config.json").is_file() else model_id
    tf.AutoTokenizer.from_pretrained(tok_src).save_pretrained(str(merged))
else:
    subprocess.run([engine_bin, "export", recipe_rel], check=True)
cleaned = []
if fmt in ("gguf", "ollama"):
    llama_dir = os.environ.get("FTFLOW_LLAMA_CPP_DIR", "").strip()
    def _find(name):
        if llama_dir:
            cand = Path(llama_dir) / name
            if cand.is_file():
                return str(cand)
        return shutil.which(name)
    convert_tool = _find("convert_hf_to_gguf.py")
    if not convert_tool:
        raise SystemExit("缺少 convert_hf_to_gguf.py（请设置 FTFLOW_LLAMA_CPP_DIR）")
    f16_path = out / "model-f16.gguf"
    subprocess.run(
        [sys.executable, convert_tool, str(merged), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )
    if quant != "f16":
        quant_tool = _find("llama-quantize")
        if not quant_tool:
            raise SystemExit("缺少 llama-quantize（请设置 FTFLOW_LLAMA_CPP_DIR）")
        final_gguf = out / f"model-{quant}.gguf"
        subprocess.run([quant_tool, str(f16_path), str(final_gguf), quant.upper()], check=True)
        if (
            final_gguf.is_file()
            and final_gguf.stat().st_size > 0
            and f16_path.is_file()
            and not f16_path.is_symlink()
        ):
            f16_path.unlink()
            cleaned.append("model-f16.gguf")
if fmt == "ollama":
    dst_mf = out / "Modelfile"
    if modelfile_rel and Path(modelfile_rel).is_file():
        shutil.copy2(modelfile_rel, dst_mf)
    if reg_flag == "1":
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            raise SystemExit("未找到 ollama CLI")
        subprocess.run(
            [ollama_bin, "create", ollama_name, "-f", "Modelfile"],
            cwd=str(out),
            check=True,
        )
files = []
for path in sorted(out.rglob("*")):
    if path.is_symlink() or not path.is_file():
        continue
    rel = path.relative_to(out).as_posix()
    if rel == "export_manifest.json":
        continue
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            digest.update(chunk)
    files.append({"path": rel, "size": path.stat().st_size, "sha256": digest.hexdigest()})
meta_path = Path(meta_rel)
meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
meta["cleaned_intermediate"] = cleaned
meta["files"] = files
(out / "export_manifest.json").write_text(
    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
)
"""


@dataclass(frozen=True)
class RemoteExportOptions:
    """远端模型导出参数对象（保持对外函数参数 <= 5）。"""

    fmt: str = "merged"
    adapter: str = ""
    quant: str = "q4_k_m"
    ollama_name: str = ""
    register: bool = False
    dry_run: bool = False


@dataclass(frozen=True)
class _RemoteExportPlan:
    """校验完成后的远端导出计划（不含任何本地宿主绝对路径）。"""

    project_dir: Path
    name: str
    alias: str
    target: dict[str, Any]
    export_id: str
    output_dir: str
    merged_rel: str
    adapter_rel: str
    model_id: str
    fmt: str
    quant: str
    template: str
    template_warning: str
    ollama_name: str
    register: bool
    engine_binary: str
    recipe: dict[str, Any]
    commands: list[str]
    cli: str
    model_source: str = "modelscope"
    training_backend: str | None = None


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def validate_target_alias(target_alias: str) -> str:
    """校验远端目标别名格式，拒绝空白与特殊注入字符。"""
    alias = target_alias.strip()
    if not alias or not TARGET_ALIAS_RE.fullmatch(alias):
        raise FtwError(
            f"非法的远端目标别名：{target_alias!r}",
            code=EXIT_CONFIG,
            hint="目标别名须以字母或数字开头，仅含字母、数字、. _ -（最长 64 字符）",
        )
    return alias


def validate_job_id(job_id: str) -> str:
    """校验远端/本地任务 id，拒绝路径穿越字符。"""
    cleaned = job_id.strip()
    if not cleaned or cleaned in {".", ".."} or not remote.JOB_ID_RE.fullmatch(cleaned):
        raise FtwError(f"非法的远端任务 id：{job_id!r}", code=EXIT_CONFIG)
    return cleaned


def _validate_export_id(export_id: str) -> str:
    cleaned = export_id.strip()
    if not cleaned or cleaned in {".", ".."} or not EXPORT_ID_RE.fullmatch(cleaned):
        raise FtwError(f"非法的 export_id：{export_id!r}", code=EXIT_CONFIG)
    return cleaned


def _validate_target(root: Path, target_alias: str) -> tuple[str, dict[str, Any]]:
    alias = validate_target_alias(target_alias)
    target = remote.get_remote(root, alias)
    # 绝不自动信任未知或变更的主机指纹（退出码 18）。
    remote.ensure_host_key(root, alias, accept_new=False)
    return alias, target


def _validated_project_dir(root: Path, name: str) -> Path:
    if not PROJECT_NAME_PATTERN.fullmatch(name):
        raise FtwError(f"工程名非法：{name!r}", code=EXIT_CONFIG)
    project_dir = root / "projects" / name
    paths.assert_no_symlink_chain(project_dir, root)
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(
            f"工程不存在：{name}",
            code=EXIT_CONFIG,
            hint="用 ftflow list 查看已有工程",
        )
    return project_dir


def _build_preview_commands(
    engine_bin: str,
    fmt: str,
    quant: str,
    output_dir: str,
    ollama_name: str,
) -> list[str]:
    merged_rel = output_dir if fmt == "merged" else f"{output_dir}/merged"
    recipe_rel = f"{output_dir}/{model_export.RECIPE_NAME}"
    merge_cmd = (
        ["python3", "-c", "<peft_fp16_merge>", recipe_rel]
        if engine_bin == "python"
        else [engine_bin, "export", recipe_rel]
    )
    commands = [shlex.join(merge_cmd)]
    if fmt in ("gguf", "ollama"):
        f16_rel = f"{output_dir}/{model_export.INTERMEDIATE_F16_NAME}"
        commands.append(
            shlex.join(
                [
                    "python3",
                    model_export.CONVERT_SCRIPT,
                    merged_rel,
                    "--outfile",
                    f16_rel,
                    "--outtype",
                    "f16",
                ]
            )
        )
        if quant != "f16":
            gguf_rel = f"{output_dir}/model-{quant}.gguf"
            commands.append(
                shlex.join([model_export.QUANTIZE_BINARY, f16_rel, gguf_rel, quant.upper()])
            )
    if fmt == "ollama":
        commands.append(
            f"ollama create {shlex.quote(ollama_name)} -f {model_export.MODELFILE_NAME}"
        )
    return commands


def _build_cli(
    name: str, alias: str, options: RemoteExportOptions, ollama_clean: str
) -> str:
    cli = f"ftflow model export {name} --format {options.fmt} --target {shlex.quote(alias)}"
    if options.fmt in ("gguf", "ollama"):
        cli += f" --quant {options.quant}"
    if options.adapter:
        cli += f" --adapter={shlex.quote(options.adapter)}"
    if options.fmt == "ollama" and ollama_clean:
        cli += f" --ollama-name {shlex.quote(ollama_clean)}"
    if options.fmt == "ollama" and options.register:
        cli += " --register"
    return cli


def _render_dequantized_recipe(
    model_id: str,
    adapter_rel: str,
    merged_rel: str,
    template: str,
    *,
    backend: str | None = None,
) -> tuple[str, dict[str, Any]]:
    engine = (
        ports.get_engine_adapter()
        if not backend or backend == ports.default_engine_name()
        else ports.get_engine_adapter(backend)
    )
    recipe = engine.render_export_recipe(
        model_path=model_id,
        adapter_path=adapter_rel,
        export_dir=merged_rel,
        template=template,
    )
    model_export._assert_dequantized_export_recipe(recipe)
    return str(engine.BINARY), recipe


def _build_remote_plan(
    root: Path, name: str, target_alias: str, options: RemoteExportOptions
) -> _RemoteExportPlan:
    ollama_clean = options.ollama_name.strip()
    model_export._validate_export_args(options.fmt, options.quant, ollama_clean)
    alias, target = _validate_target(root, target_alias)
    project_dir, project = model_export._load_validated_project(root, name)
    adapter_path = model_export.resolve_adapter(project_dir, options.adapter)
    adapter_rel = runner.relative_path(adapter_path, project_dir)
    export_id = model_export.default_export_dirname(adapter_path.name, options.fmt, options.quant)
    output_dir = f"{model_export.DEFAULT_EXPORTS_DIR}/{export_id}"
    export_dir = paths.assert_no_symlink_chain(project_dir / output_dir, project_dir)
    model_export.assert_not_tracked_by_git(export_dir)
    merged_rel = output_dir if options.fmt == "merged" else f"{output_dir}/merged"
    template, warning = model_export._resolve_template(project)
    # 远端导出恒用逻辑模型 ID，绝不将本地宿主快照绝对路径泄露进远端配方。
    model_id = project.model.id
    backend = project.training.steps[0].backend if project.training.steps else None
    engine_binary, recipe = _render_dequantized_recipe(
        model_id, adapter_rel, merged_rel, template, backend=backend
    )
    ollama_name = ollama_clean or f"{name}-{adapter_path.name}"
    commands = _build_preview_commands(
        engine_binary, options.fmt, options.quant, output_dir, ollama_name
    )
    cli = _build_cli(name, alias, options, ollama_clean)
    return _RemoteExportPlan(
        project_dir=project_dir,
        name=name,
        alias=alias,
        target=target,
        export_id=export_id,
        output_dir=output_dir,
        merged_rel=merged_rel,
        adapter_rel=adapter_rel,
        model_id=model_id,
        fmt=options.fmt,
        quant=options.quant,
        template=template,
        template_warning=warning,
        ollama_name=ollama_name,
        register=options.register,
        engine_binary=engine_binary,
        recipe=recipe,
        commands=commands,
        cli=cli,
        model_source=str(project.model.source or "").strip() or "modelscope",
        training_backend=project.training.steps[0].backend if project.training.steps else None,
    )


def _preview_payload(plan: _RemoteExportPlan, *, dry_run: bool) -> dict[str, Any]:
    return {
        "ok": True,
        "dry_run": dry_run,
        "project": plan.name,
        "export_id": plan.export_id,
        "format": plan.fmt,
        "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
        "adapter": plan.adapter_rel,
        "template": plan.template,
        "template_warning": plan.template_warning or None,
        "output_dir": plan.output_dir,
        "target": plan.alias,
        "commands": plan.commands,
        "cli": plan.cli,
        "manifest_path": f"{plan.output_dir}/{model_export.MANIFEST_NAME}",
    }


def preview_remote_export(
    root: Path, name: str, target_alias: str, options: RemoteExportOptions
) -> dict[str, Any]:
    """校验并预览远端模型导出计划（零本地快照绝对路径泄露、强制反量化门禁）。"""
    plan = _build_remote_plan(root, name, target_alias, options)
    return _preview_payload(plan, dry_run=options.dry_run)


def _stage_remote_export_inputs(
    plan: _RemoteExportPlan, run_rel: str
) -> tuple[Path, tuple[str, ...], str]:
    run_dir = paths.assert_no_symlink_chain(plan.project_dir / run_rel, plan.project_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    recipe_file = paths.assert_no_symlink_chain(
        run_dir / model_export.RECIPE_NAME, plan.project_dir
    )
    fs.atomic_write_text(
        recipe_file, yaml.safe_dump(plan.recipe, allow_unicode=True, sort_keys=False)
    )
    meta_file = paths.assert_no_symlink_chain(run_dir / META_FILENAME, plan.project_dir)
    fs.atomic_write_json(
        meta_file,
        {
            "base_model": plan.model_id,
            "adapter": plan.adapter_rel,
            "format": plan.fmt,
            "quant": plan.quant if plan.fmt in ("gguf", "ollama") else None,
            "template": plan.template,
            "template_warning": plan.template_warning or None,
            "created_at": _now_iso(),
        },
    )
    extra_list = [
        plan.adapter_rel,
        f"{run_rel}/{model_export.RECIPE_NAME}",
        f"{run_rel}/{META_FILENAME}",
    ]
    modelfile_rel = ""
    if plan.fmt == "ollama":
        mf_path = paths.assert_no_symlink_chain(
            run_dir / model_export.MODELFILE_NAME, plan.project_dir
        )
        gguf_name = f"model-{plan.quant}.gguf"
        fs.atomic_write_text(
            mf_path,
            model_export.render_ollama_modelfile(
                gguf_name, model_id=plan.model_id, template_name=plan.template
            ),
        )
        modelfile_rel = f"{run_rel}/{model_export.MODELFILE_NAME}"
        extra_list.append(modelfile_rel)
    return run_dir, tuple(extra_list), modelfile_rel


def _export_python_bin(target: Mapping[str, Any], *, engine: str | None = None) -> str:
    """优先使用对应引擎已引导就绪的 managed_venv Python，回退默认 venv 与目标登记解释器。"""
    return _remote_venv.resolve_recorded_venv_python(target, engine=engine)


def _build_remote_command(
    plan: _RemoteExportPlan, run_rel: str, modelfile_rel: str
) -> list[str]:
    python_bin = _export_python_bin(plan.target, engine=plan.training_backend)
    return [
        python_bin,
        "-c",
        _REMOTE_EXPORT_SCRIPT,
        f"{run_rel}/{model_export.RECIPE_NAME}",
        plan.engine_binary,
        plan.fmt,
        plan.quant,
        plan.output_dir,
        plan.merged_rel,
        plan.ollama_name,
        "1" if plan.register else "0",
        modelfile_rel,
        f"{run_rel}/{META_FILENAME}",
    ]


def _build_remote_job_spec(
    plan: _RemoteExportPlan, job_id: str, command: list[str]
) -> dict[str, Any]:
    python_bin = _export_python_bin(plan.target, engine=plan.training_backend)
    env: dict[str, str] = {
        "PYTHONUNBUFFERED": "1",
        "WANDB_DISABLED": "true",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if plan.model_source == "modelscope":
        env["USE_MODELSCOPE_HUB"] = "1"
    if "/" in python_bin or os.sep in python_bin:
        env["PATH_PREFIX"] = PurePosixPath(python_bin).parent.as_posix()
    return {
        "id": job_id,
        "kind": REMOTE_EXPORT_JOB_KIND,
        "command": command,
        "workdir": remote.remote_run_dir_sftp(job_id),
        "exclusive_gpu": True,
        "artifacts": [plan.output_dir],
        "env": env,
    }


def _write_remote_note(
    run_dir: Path, plan: _RemoteExportPlan, remote_job_id: str, synced: list[str]
) -> None:
    note_path = paths.assert_no_symlink_chain(run_dir / REMOTE_NOTE_FILENAME, plan.project_dir)
    fs.atomic_write_json(
        note_path,
        {
            "alias": plan.alias,
            "host": plan.target.get("host"),
            "remote_job_id": remote_job_id,
            "export_id": plan.export_id,
            "output_dir": plan.output_dir,
            "synced": synced,
            "created_at": _now_iso(),
        },
    )


def dispatch_remote_export(
    root: Path, name: str, target_alias: str, options: RemoteExportOptions
) -> tuple[jobs.Job, dict[str, Any]]:
    """同步工程与 adapter 并向远端 agent 派发导出任务（失败自动标记本地 Job 终态）。"""
    plan = _build_remote_plan(root, name, target_alias, options)
    preview = _preview_payload(plan, dry_run=False)
    job_id = jobs.next_id()
    log_rel = f"state/logs/{job_id}.log"
    run_rel = f"experiments/{job_id}"
    jobs.create_job(
        root, job_id, plan.name, KIND_MODEL_EXPORT_REMOTE, plan.cli, log_rel, run_dir=run_rel
    )
    jobs.mark_running(root, job_id)
    try:
        run_dir, extra_paths, modelfile_rel = _stage_remote_export_inputs(plan, run_rel)
        command = _build_remote_command(plan, run_rel, modelfile_rel)
        synced = remote.sync_project(plan.target, plan.project_dir, job_id, extra=extra_paths)
        spec = _build_remote_job_spec(plan, job_id, command)
        _write_remote_note(run_dir, plan, job_id, synced)
        resp = remote.agent_call(plan.target, "POST", "/jobs", spec)
        remote_job_id = str(resp.get("id") or job_id) if isinstance(resp, dict) else job_id
        if remote_job_id != job_id:
            _write_remote_note(run_dir, plan, remote_job_id, synced)
    except FtwError as exc:
        jobs.mark_finished(root, job_id, exc.code or EXIT_EXPORT, reason=exc.message[:200])
        raise
    except Exception as exc:
        jobs.mark_finished(root, job_id, EXIT_EXPORT, reason=str(exc)[:200])
        raise FtwError(f"远端模型导出派发失败：{exc}", code=EXIT_EXPORT) from exc
    return jobs.get_job(root, job_id), preview


def _load_json_dict(path: Path, project_dir: Path) -> dict[str, Any]:
    resolved = paths.assert_no_symlink_chain(path, project_dir)
    if not resolved.is_file():
        return {}
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_remote_note(
    root: Path, name: str, project_dir: Path, job_id: str
) -> dict[str, Any]:
    local_job = jobs.get_project_job(root, name, job_id)
    if local_job is None or not local_job.run_dir:
        return {}
    run_rel = local_job.run_dir.strip()
    if not run_rel or Path(run_rel).is_absolute():
        return {}
    return _load_json_dict(project_dir / run_rel / REMOTE_NOTE_FILENAME, project_dir)


def resolve_collect_defaults(root: Path, name: str, job_id: str) -> tuple[str, str]:
    """从本地 remote.json 读取远端导出回收所需的 (alias, export_id)。"""
    safe_job_id = validate_job_id(job_id)
    project_dir = _validated_project_dir(root, name)
    note = _read_remote_note(root, name, project_dir, safe_job_id)
    alias = str(note.get("alias") or "").strip()
    export_id = str(note.get("export_id") or "").strip()
    return alias, export_id


def _ensure_remote_job_succeeded(target: dict[str, Any], remote_job_id: str) -> None:
    """回收前核验远端任务终态：运行中或非 succeeded/exit_code!=0 均 fail-closed。"""
    status_resp = remote.agent_call(target, "GET", f"/jobs/{remote_job_id}")
    if not isinstance(status_resp, dict):
        raise FtwError(
            f"远端导出任务状态响应异常：{remote_job_id}",
            code=EXIT_REMOTE_VERIFY,
            hint="检查远端 agent 状态与日志",
        )
    status = str(status_resp.get("status") or "")
    exit_code = status_resp.get("exit_code")
    if status in ("running", "queued"):
        raise FtwError(
            f"远端导出任务仍在运行：{remote_job_id}",
            code=EXIT_CONCURRENT,
            hint="等待任务结束后再执行回收",
        )
    if status != "succeeded" or isinstance(exit_code, bool) or exit_code != 0:
        code = EXIT_EXPORT if status == "failed" else EXIT_REMOTE_VERIFY
        raise FtwError(
            f"远端导出任务未成功结束（status={status or 'unknown'}, exit_code={exit_code}）",
            code=code,
            hint="检查远端任务日志定位失败原因",
        )


def _validate_remote_manifest_files(raw_files: Any, safe_export_id: str) -> list[dict[str, Any]]:
    """严格限定远端 manifest 的全部非 logs 路径必须落在目标 export_id 目录内。"""
    if not isinstance(raw_files, list):
        raise FtwError("远端导出 manifest 格式非法：files 必须是列表", code=EXIT_REMOTE_VERIFY)
    expected_prefix = f"{model_export.DEFAULT_EXPORTS_DIR}/{safe_export_id}/"
    export_files: list[dict[str, Any]] = []
    for row in raw_files:
        if not isinstance(row, dict):
            continue
        raw_path = str(row.get("path") or "")
        parts = raw_path.split("/")
        if (
            not raw_path
            or "\x00" in raw_path
            or "\\" in raw_path
            or raw_path.startswith("/")
            or ".." in parts
            or "." in parts
            or "" in parts
        ):
            raise FtwError(f"远端导出 manifest 路径非法：{raw_path!r}", code=EXIT_REMOTE_VERIFY)
        posix = PurePosixPath(raw_path)
        if len(posix.parts) >= 2 and posix.parts[0] == "logs":
            continue
        if (
            not raw_path.startswith(expected_prefix)
            or not posix.as_posix().startswith(expected_prefix)
            or len(raw_path) <= len(expected_prefix)
        ):
            raise FtwError(
                f"远端导出 manifest 路径越界：{raw_path}",
                code=EXIT_REMOTE_VERIFY,
                hint=f"仅允许回收 {expected_prefix} 下的文件",
            )
        export_files.append(row)
    return export_files


def _build_collected_files(
    project_dir: Path, export_id: str, fetched: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    prefix = f"{model_export.DEFAULT_EXPORTS_DIR}/{export_id}/"
    export_dir = project_dir / model_export.DEFAULT_EXPORTS_DIR / export_id
    entries: list[dict[str, Any]] = []
    for row in fetched:
        raw_path = str(row.get("path") or "")
        if not raw_path:
            continue
        rel = raw_path[len(prefix) :] if raw_path.startswith(prefix) else raw_path
        if rel == model_export.MANIFEST_NAME:
            continue
        size: int | None = None
        try:
            local = paths.assert_no_symlink_chain(export_dir / rel, export_dir)
            if local.is_file():
                size = local.stat().st_size
        except (FtwError, OSError):
            size = None
        entries.append({"path": rel, "size": size, "sha256": row.get("sha256")})
    return entries


def _finalize_collected_manifest(
    export_dir: Path,
    project_dir: Path,
    safe_export_id: str,
    fetched: list[dict[str, Any]],
) -> dict[str, Any]:
    """保留远端 export_manifest.json 原样不篡改（防止二次 collect 触发 SHA-256 冲突）。"""
    manifest_path = paths.assert_no_symlink_chain(
        export_dir / model_export.MANIFEST_NAME, project_dir
    )
    if manifest_path.is_file():
        return _load_json_dict(manifest_path, project_dir)
    manifest: dict[str, Any] = {
        "cleaned_intermediate": [],
        "created_at": _now_iso(),
        "files": _build_collected_files(project_dir, safe_export_id, fetched),
    }
    fs.atomic_write_json(manifest_path, manifest)
    return manifest


def _write_sidecar_state(
    export_dir: Path, project_dir: Path, payload: dict[str, Any]
) -> Path:
    state_path = paths.assert_no_symlink_chain(
        export_dir / REMOTE_EXPORT_STATE_FILENAME, project_dir
    )
    fs.atomic_write_json(state_path, payload)
    return state_path


def _fetch_verified_export(
    target: dict[str, Any], remote_job_id: str, project_dir: Path, safe_export_id: str
) -> list[dict[str, Any]]:
    manifest_resp = remote.agent_call(target, "GET", f"/jobs/{remote_job_id}/manifest")
    raw_files = manifest_resp.get("files") if isinstance(manifest_resp, dict) else None
    export_files = _validate_remote_manifest_files(raw_files, safe_export_id)
    if not export_files:
        raise FtwError(
            f"远端导出任务 {remote_job_id} 未产出导出文件",
            code=EXIT_REMOTE_VERIFY,
            hint="检查远端导出日志与 artifacts 配置",
        )
    fetched = remote.fetch_artifacts(target, remote_job_id, project_dir, export_files)
    bad = [row for row in fetched if row.get("status") in ("mismatch", "conflict")]
    if bad:
        names = ", ".join(str(row.get("path") or "") for row in bad)
        raise FtwError(
            f"远端导出产物校验失败或冲突（{len(bad)} 项）：{names}",
            code=EXIT_REMOTE_VERIFY,
            hint="排查本地同名导出冲突或重新拉取校验",
        )
    return fetched


def collect_remote_export(
    root: Path, name: str, job_id: str, target_alias: str, export_id: str
) -> dict[str, Any]:
    """核验远端终态、限域校验 manifest 并拉回产物（SHA-256 不符或越界均退 18）。"""
    safe_job_id = validate_job_id(job_id)
    safe_export_id = _validate_export_id(export_id)
    alias, target = _validate_target(root, target_alias)
    project_dir = _validated_project_dir(root, name)
    export_dir = paths.assert_no_symlink_chain(
        project_dir / model_export.DEFAULT_EXPORTS_DIR / safe_export_id, project_dir
    )
    model_export.assert_not_tracked_by_git(export_dir)
    note = _read_remote_note(root, name, project_dir, safe_job_id)
    remote_job_id = validate_job_id(str(note.get("remote_job_id") or safe_job_id))
    _ensure_remote_job_succeeded(target, remote_job_id)
    fetched = _fetch_verified_export(target, remote_job_id, project_dir, safe_export_id)
    manifest = _finalize_collected_manifest(export_dir, project_dir, safe_export_id, fetched)
    state_path = export_dir / REMOTE_EXPORT_STATE_FILENAME
    existing_state = _load_json_dict(state_path, project_dir)
    remote_cleaned = bool(existing_state.get("remote_cleaned", False))
    _write_sidecar_state(
        export_dir,
        project_dir,
        {
            **existing_state,
            "export_id": safe_export_id,
            "remote_target": alias,
            "remote_job_id": remote_job_id,
            "remote_cleaned": remote_cleaned,
            "updated_at": _now_iso(),
        },
    )
    local_job = jobs.get_project_job(root, name, safe_job_id)
    if local_job is not None and local_job.status in ("running", "lost"):
        jobs.mark_finished(root, safe_job_id, 0)
    return {
        "ok": True,
        "export_id": safe_export_id,
        "target": alias,
        "remote_target": alias,
        "remote_job_id": remote_job_id,
        "remote_cleaned": remote_cleaned,
        "manifest_path": runner.relative_path(
            export_dir / model_export.MANIFEST_NAME, project_dir
        ),
        "state_path": runner.relative_path(state_path, project_dir),
        "manifest": manifest,
        "fetched": fetched,
    }


def _resolve_cleanup_state(
    export_dir: Path, project_dir: Path, safe_export_id: str
) -> tuple[dict[str, Any], str, str]:
    state_path = paths.assert_no_symlink_chain(
        export_dir / REMOTE_EXPORT_STATE_FILENAME, project_dir
    )
    manifest_path = paths.assert_no_symlink_chain(
        export_dir / model_export.MANIFEST_NAME, project_dir
    )
    if not state_path.is_file() and not manifest_path.is_file():
        raise FtwError(f"导出记录不存在：{safe_export_id}", code=EXIT_CONFIG)
    state = _load_json_dict(state_path, project_dir) if state_path.is_file() else {}
    raw_target = str(state.get("remote_target") or "").strip()
    raw_job_id = str(state.get("remote_job_id") or "").strip()
    if (not raw_target or not raw_job_id) and manifest_path.is_file():
        manifest = _load_json_dict(manifest_path, project_dir)
        raw_target = raw_target or str(manifest.get("remote_target") or "").strip()
        raw_job_id = raw_job_id or str(manifest.get("remote_job_id") or "").strip()
    if not raw_target or not raw_job_id:
        raise FtwError(
            f"导出记录 {safe_export_id} 缺少远端关联信息（remote_target/remote_job_id）",
            code=EXIT_CONFIG,
            hint="仅远端导出记录支持远端清理",
        )
    return state, raw_target, raw_job_id


@dataclass(frozen=True)
class _CleanupOutcome:
    root: Path
    name: str
    export_id: str
    alias: str
    remote_job_id: str
    removed_paths: list[str]
    freed_bytes: int


def _finalize_cleanup(
    export_dir: Path, project_dir: Path, state: dict[str, Any], outcome: _CleanupOutcome
) -> dict[str, Any]:
    _write_sidecar_state(
        export_dir,
        project_dir,
        {
            **state,
            "export_id": outcome.export_id,
            "remote_target": outcome.alias,
            "remote_job_id": outcome.remote_job_id,
            "remote_cleaned": True,
            "cleaned_at": _now_iso(),
        },
    )
    audit_ref = lifecycle.append_project_audit(
        outcome.root,
        outcome.name,
        {
            "action": "model_export.remote_cleanup",
            "export_id": outcome.export_id,
            "target": outcome.alias,
            "remote_job_id": outcome.remote_job_id,
            "removed_count": len(outcome.removed_paths),
            "freed_bytes": outcome.freed_bytes,
        },
    )
    return {
        "ok": True,
        "export_id": outcome.export_id,
        "target": outcome.alias,
        "remote_job_id": outcome.remote_job_id,
        "cleaned": True,
        "removed_paths": outcome.removed_paths,
        "freed_bytes": outcome.freed_bytes,
        "audit_ref": audit_ref,
    }


def cleanup_remote_export(
    root: Path, name: str, export_id: str, *, confirm: bool
) -> dict[str, Any]:
    """清理远端导出工作目录（R4 confirm=True 门禁，原子更新 sidecar 并追加审计）。"""
    if confirm is not True:
        raise FtwError(
            "清理远端导出产物命中 R4 审批红线，需要显式确认",
            code=EXIT_APPROVAL,
            hint="请传入 confirm=true 后再执行清理",
        )
    safe_export_id = _validate_export_id(export_id)
    project_dir = _validated_project_dir(root, name)
    export_dir = paths.assert_no_symlink_chain(
        project_dir / model_export.DEFAULT_EXPORTS_DIR / safe_export_id, project_dir
    )
    state, raw_target, raw_job_id = _resolve_cleanup_state(
        export_dir, project_dir, safe_export_id
    )
    alias, target = _validate_target(root, raw_target)
    remote_job_id = validate_job_id(raw_job_id)
    resp = remote.agent_call(target, "POST", f"/jobs/{remote_job_id}/cleanup", {})
    removed_paths = list(resp.get("removed_paths") or []) if isinstance(resp, dict) else []
    freed_bytes = int(resp.get("freed_bytes") or 0) if isinstance(resp, dict) else 0
    outcome = _CleanupOutcome(
        root=root,
        name=name,
        export_id=safe_export_id,
        alias=alias,
        remote_job_id=remote_job_id,
        removed_paths=removed_paths,
        freed_bytes=freed_bytes,
    )
    return _finalize_cleanup(export_dir, project_dir, state, outcome)
