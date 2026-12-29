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

import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import struct
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import fs, jobs, llama_cpp, locks, models, paths, ports, runner, template_guard
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_PREFLIGHT, FtwError
from ftflow.core.export import EXIT_EXPORT
from ftflow.core.paths import PROJECT_NAME_PATTERN
from ftflow.core.spec import Project, load_project

EXPORT_FORMATS: tuple[str, ...] = ("merged", "gguf", "ollama")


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


QUANT_OPTIONS: tuple[str, ...] = ("q4_k_m", "q8_0", "f16")
MANIFEST_NAME = "export_manifest.json"
DEFAULT_EXPORTS_DIR = "artifacts/exports"

KIND_MODEL_EXPORT = runner.KIND_MODEL_EXPORT
RECIPE_NAME = "export_recipe.yaml"
MODELFILE_NAME = "Modelfile"
CMD_NAME = "cmd.json"
ENV_LLAMA_CPP_DIR = llama_cpp.ENV_LLAMA_CPP_DIR
CONVERT_SCRIPT = llama_cpp.CONVERT_SCRIPT
QUANTIZE_BINARY = llama_cpp.QUANTIZE_BINARY
IMATRIX_BINARY = llama_cpp.IMATRIX_BINARY
MMPROJ_F16_NAME = "mmproj-model-f16.gguf"
IMATRIX_CALIBRATION_NAME = "calibration.txt"
IMATRIX_DATA_NAME = "imatrix.dat"
GGUF_MAGIC = b"GGUF"
GGUF_MIN_BYTES = 64
GGUF_VALID_VERSIONS = (2, 3)
VALID_JSONL_REL = Path("datasets") / "validated" / "valid.jsonl"
VISION_CONFIG_KEYS: tuple[str, ...] = ("vision_config", "visual")
DEFAULT_IMATRIX_MAX_LINES = 200
MAX_CALIBRATION_BYTES = 2 * 1024 * 1024
OLLAMA_BINARY = "ollama"
HASH_CHUNK_BYTES = 1 << 20
GIT_TIMEOUT_S = 10
INTERMEDIATE_F16_NAME = "model-f16.gguf"
TOKENIZER_FILENAMES: tuple[str, ...] = (
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
)
WEIGHT_PATTERNS: tuple[str, ...] = ("*.safetensors", "*.bin")
QUANT_RECIPE_KEYS: tuple[str, ...] = (
    "quantization_bit",
    "quantization_method",
    "quantization_type",
    "bnb_4bit_quant_type",
    "load_in_4bit",
    "load_in_8bit",
)

GIT_TRACKED_HINT = "权重禁止落入未忽略的 git 路径，请改用默认 artifacts/exports/ 或仓库外目录"
LLAMA_CPP_MISSING_HINT = (
    "缺少 llama.cpp 工具（convert_hf_to_gguf.py / llama-quantize），"
    "请安装并设置 FTFLOW_LLAMA_CPP_DIR"
)
OLLAMA_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


@dataclass(frozen=True)
class ExportTemplateSpec:
    """单个模型系列的合并配方模板与 Ollama Modelfile 停止词规范。"""

    family: str
    recipe_template: str
    modelfile_template: str
    stop_tokens: tuple[str, ...]
    warning: bool = False
    warning_message: str = ""


_QWEN_MODELFILE_TEMPLATE = "\n".join(
    (
        "{{- if .System }}<|im_start|>system",
        "{{ .System }}<|im_end|>",
        "{{ end }}{{- range .Messages }}<|im_start|>{{ .Role }}",
        "{{ .Content }}<|im_end|>",
        "{{ end }}<|im_start|>assistant",
    )
)
_DEEPSEEK_MODELFILE_TEMPLATE = (
    "<｜begin▁of▁sentence｜>{{ .System }}"
    "{{- range .Messages }}"
    "{{- if eq .Role \"user\" }}<｜User｜>{{ .Content }}"
    "{{- else if eq .Role \"assistant\" }}<｜Assistant｜>{{ .Content }}<｜end▁of▁sentence｜>"
    "{{- end }}{{- end }}<｜Assistant｜>"
)
_LLAMA3_MODELFILE_TEMPLATE = (
    "<|begin_of_text|>"
    "{{- if .System }}<|start_header_id|>system<|end_header_id|>\n\n"
    "{{ .System }}<|eot_id|>{{- end }}"
    "{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n"
    "{{ .Content }}<|eot_id|>{{- end }}"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)
_GEMMA_MODELFILE_TEMPLATE = (
    "{{- range $i, $_ := .Messages }}"
    "{{- if eq .Role \"user\" }}<start_of_turn>user\n"
    "{{- if and $.System (eq $i 0) }}{{ $.System }}\n\n{{- end }}{{ .Content }}<end_of_turn>\n"
    "{{- else if eq .Role \"assistant\" }}<start_of_turn>model\n{{ .Content }}<end_of_turn>\n"
    "{{- end }}{{- end }}<start_of_turn>model\n"
)
_GLM4_MODELFILE_TEMPLATE = (
    "[gMASK]<sop>{{- if .System }}<|system|>\n{{ .System }}{{- end }}"
    "{{- range .Messages }}<|{{ .Role }}|>\n{{ .Content }}{{- end }}<|assistant|>\n"
)

EXPORT_TEMPLATES: dict[str, ExportTemplateSpec] = {
    "deepseekr1": ExportTemplateSpec(
        family="deepseek",
        recipe_template="deepseekr1",
        modelfile_template=_DEEPSEEK_MODELFILE_TEMPLATE,
        stop_tokens=("<｜end▁of▁sentence｜>",),
    ),
    "deepseek": ExportTemplateSpec(
        family="deepseek",
        recipe_template="deepseek",
        modelfile_template=_DEEPSEEK_MODELFILE_TEMPLATE,
        stop_tokens=("<｜end▁of▁sentence｜>",),
    ),
    "llama3": ExportTemplateSpec(
        family="llama3",
        recipe_template="llama3",
        modelfile_template=_LLAMA3_MODELFILE_TEMPLATE,
        stop_tokens=("<|eot_id|>", "<|end_of_text|>"),
    ),
    "gemma": ExportTemplateSpec(
        family="gemma",
        recipe_template="gemma",
        modelfile_template=_GEMMA_MODELFILE_TEMPLATE,
        stop_tokens=("<end_of_turn>",),
    ),
    "glm4": ExportTemplateSpec(
        family="glm4",
        recipe_template="glm4",
        modelfile_template=_GLM4_MODELFILE_TEMPLATE,
        stop_tokens=("<|user|>", "<|observation|>", "<|endoftext|>"),
    ),
    "qwen": ExportTemplateSpec(
        family="qwen",
        recipe_template="qwen",
        modelfile_template=_QWEN_MODELFILE_TEMPLATE,
        stop_tokens=("<|im_start|>", "<|im_end|>"),
    ),
}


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


def match_export_template(model_id: str) -> ExportTemplateSpec:
    """按五系列规则匹配导出模板；deepseek 必须优先于 qwen（覆盖 R1-Distill-Qwen）。"""
    lowered = model_id.lower()
    if "deepseek" in lowered:
        if "r1" in lowered or "distill" in lowered:
            return EXPORT_TEMPLATES["deepseekr1"]
        return EXPORT_TEMPLATES["deepseek"]
    if "llama-3" in lowered or "llama3" in lowered:
        return EXPORT_TEMPLATES["llama3"]
    if "gemma" in lowered:
        return EXPORT_TEMPLATES["gemma"]
    if "glm-4" in lowered or "glm4" in lowered:
        return EXPORT_TEMPLATES["glm4"]
    if "qwen" in lowered:
        return EXPORT_TEMPLATES["qwen"]
    return replace(
        EXPORT_TEMPLATES["qwen"],
        warning=True,
        warning_message=f"未识别模型架构 {model_id}，暂按 qwen ChatML 模板导出",
    )


def _resolve_template(project: Project) -> tuple[str, str]:
    override = str(project.training.backend_options.get("template") or "").strip()
    if override:
        return override, ""
    matched = match_export_template(project.model.id)
    return matched.recipe_template, matched.warning_message if matched.warning else ""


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


def _verify_adapter_dir(project_dir: Path, candidate: Path, raw: str) -> Path:
    resolved = paths.assert_no_symlink_chain(candidate, project_dir)
    if resolved == project_dir.resolve():
        raise FtwError(f"adapter 路径越出工程目录：{raw}", code=EXIT_CONFIG)
    if not resolved.is_dir():
        raise FtwError(
            f"adapter 目录不存在：{raw}",
            code=EXIT_CONFIG,
            hint="检查 --adapter 路径，或先完成一次训练产出 adapter",
        )
    cfg = candidate / "adapter_config.json"
    paths.assert_no_symlink_chain(cfg, project_dir)
    if not cfg.is_file():
        raise FtwError(
            f"adapter 目录缺少 adapter_config.json：{raw}",
            code=EXIT_CONFIG,
            hint="请确认训练已产出有效 LoRA adapter",
        )
    return resolved


def resolve_adapter(project_dir: Path, adapter: str = "") -> Path:
    """解析待导出的 LoRA adapter 目录（校验无软链逃逸与 adapter_config.json）。"""
    raw = adapter.strip()
    if not raw:
        rel = runner.newest_adapter(project_dir)
        if not rel:
            raise FtwError(
                f"工程 {project_dir.name} 未找到可用的训练 adapter",
                code=EXIT_CONFIG,
                hint="先完成一次训练产出 adapter",
            )
        return _verify_adapter_dir(project_dir, project_dir / rel, rel)
    if "\x00" in raw or "\\" in raw:
        raise FtwError(f"非法的 adapter 路径：{adapter}", code=EXIT_CONFIG)
    rel_path = Path(raw)
    if raw in {".", ".."} or rel_path.is_absolute() or ".." in rel_path.parts:
        raise FtwError(f"adapter 路径越出工程目录：{adapter}", code=EXIT_CONFIG)
    candidates = (
        (project_dir / "artifacts" / "adapters" / raw, project_dir / raw)
        if "/" not in raw
        else (project_dir / raw,)
    )
    for candidate in candidates:
        resolved = paths.assert_no_symlink_chain(candidate, project_dir)
        if resolved.exists():
            return _verify_adapter_dir(project_dir, candidate, adapter)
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


def _check_git_ignore_in_repo(probe: Path, resolved: Path) -> None:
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
        if any((parent / ".git").exists() for parent in (probe, *probe.parents)):
            raise FtwError(
                f"无法运行 git check-ignore 且目标位于 git 仓库内：{resolved}",
                code=EXIT_CONFIG,
                hint=GIT_TRACKED_HINT,
            )
        return
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        return
    _check_git_ignore_in_repo(probe, resolved)


def _select_modelfile_spec(model_id: str, template_name: str) -> ExportTemplateSpec:
    key = template_name.strip().lower()
    if key in EXPORT_TEMPLATES:
        return EXPORT_TEMPLATES[key]
    if model_id.strip():
        return match_export_template(model_id)
    return EXPORT_TEMPLATES["qwen"]


def render_ollama_modelfile(
    gguf_filename: str,
    *,
    system: str = "",
    model_id: str = "",
    template_name: str = "",
) -> str:
    """生成对应模型架构 TEMPLATE 与停止词的 Ollama Modelfile（缺省回落 ChatML）。"""
    cleaned = gguf_filename.strip()
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        raise FtwError(f"非法的 GGUF 文件名：{gguf_filename!r}", code=EXIT_CONFIG)
    filename = Path(cleaned).name
    if not filename or filename in {".", ".."}:
        raise FtwError(f"非法的 GGUF 文件名：{gguf_filename!r}", code=EXIT_CONFIG)
    spec = _select_modelfile_spec(model_id, template_name)
    stop_lines = [f'PARAMETER stop "{token}"' for token in spec.stop_tokens]
    lines = [
        f"FROM ./{filename}",
        "",
        f'TEMPLATE """{spec.modelfile_template}',
        '"""',
        "",
        *stop_lines,
        "PARAMETER temperature 0.7",
        "PARAMETER top_p 0.9",
    ]
    if system.strip():
        escaped = system.strip().replace('"""', '\\"\\"\\"')
        lines += ["", f'SYSTEM """{escaped}"""']
    return "\n".join(lines) + "\n"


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


def default_export_dirname(adapter_id: str, fmt: str, quant: str) -> str:
    """默认导出目录名：merged 保持 `{adapter}-merged`，gguf/ollama 带量化后缀防碰撞。"""
    return f"{adapter_id}-{fmt}" if fmt == "merged" else f"{adapter_id}-{fmt}-{quant}"


def is_vision_model(project: Project, model_dir: Path | None = None) -> bool:
    """判定模型是否为视觉多模态（Spec 显式声明或本地 config.json 含视觉配置键）。"""
    if project.model.modality == "vision":
        return True
    if model_dir is None:
        return False
    config = template_guard._read_safe_json(model_dir, template_guard.MODEL_CONFIG_NAME)
    if config is None:
        return False
    return any(key in config and config[key] is not None for key in VISION_CONFIG_KEYS)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return " ".join(content.splitlines()).strip()
    if isinstance(content, list):
        parts = [
            " ".join(block["text"].splitlines()).strip()
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
            and block["text"].strip()
        ]
        return " ".join(parts).strip()
    return ""


def _extract_message_texts(record: Any) -> list[str]:
    if not isinstance(record, dict):
        return []
    messages = record.get("messages")
    if not isinstance(messages, list):
        return []
    out: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        text = _content_to_text(msg.get("content"))
        if text:
            out.append(text)
    return out


def _validate_imatrix_source(project_dir: Path) -> Path:
    """R2 强约束：仅校验 datasets/validated/valid.jsonl 常规文件与无软链链。"""
    valid_path = project_dir / VALID_JSONL_REL
    try:
        resolved = paths.assert_no_symlink_chain(valid_path, project_dir)
    except FtwError as exc:
        raise FtwError(
            f"imatrix 校准源路径不安全：{VALID_JSONL_REL.as_posix()}",
            code=EXIT_EXPORT,
            hint="imatrix 校准仅允许读取非符号链接的 datasets/validated/valid.jsonl（R2）",
        ) from exc
    fd = template_guard._open_regular_readonly(resolved)
    if fd is None:
        raise FtwError(
            f"缺少或不可读的 imatrix 校准文件：{VALID_JSONL_REL.as_posix()}",
            code=EXIT_EXPORT,
            hint="请先准备 datasets/validated/valid.jsonl（严禁使用评测集）",
        )
    os.close(fd)
    return resolved


def build_imatrix_calibration_file(
    project_dir: Path,
    dest_file: Path,
    *,
    max_lines: int = DEFAULT_IMATRIX_MAX_LINES,
) -> int:
    """仅从 datasets/validated/valid.jsonl 提取消息文本生成 imatrix 校准文件（R2）。"""
    if max_lines <= 0:
        raise FtwError("max_lines 必须为正整数", code=EXIT_CONFIG)
    resolved = _validate_imatrix_source(project_dir)
    fd = template_guard._open_regular_readonly(resolved)
    if fd is None:
        raise FtwError(f"无法安全打开校准源：{VALID_JSONL_REL.as_posix()}", code=EXIT_EXPORT)
    lines: list[str] = []
    bytes_read = 0
    with os.fdopen(fd, "rb") as handle:
        while len(lines) < max_lines and bytes_read < MAX_CALIBRATION_BYTES:
            try:
                raw_line = handle.readline(MAX_CALIBRATION_BYTES - bytes_read)
            except OSError as exc:
                raise FtwError(f"读取校准源失败：{exc}", code=EXIT_EXPORT) from exc
            if not raw_line:
                break
            bytes_read += len(raw_line)
            try:
                record = json.loads(raw_line.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, ValueError):
                continue
            remaining = max_lines - len(lines)
            lines.extend(_extract_message_texts(record)[:remaining])
    if not lines:
        raise FtwError(
            "valid.jsonl 未提取到可用于 imatrix 校准的非空消息文本",
            code=EXIT_EXPORT,
            hint="确认 datasets/validated/valid.jsonl 包含带非空文本的 messages 字段",
        )
    if dest_file.is_symlink():
        raise FtwError(f"imatrix 校准输出不能是符号链接：{dest_file.name}", code=EXIT_EXPORT)
    try:
        fs.atomic_write_text(dest_file, "\n".join(lines) + "\n")
    except FtwError as exc:
        raise FtwError(exc.message, code=EXIT_EXPORT, hint=exc.hint) from exc
    return len(lines)


def _open_regular_gguf(path: Path, label: str) -> tuple[int, os.stat_result]:
    if path.is_symlink():
        raise FtwError(
            f"{label} 文件不能是符号链接：{path.name}",
            code=EXIT_EXPORT,
            hint="确认导出已产出常规 GGUF 文件且路径不含符号链接",
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise FtwError(
            f"{label} 文件无法安全打开（可能缺失或为符号链接）：{path.name}",
            code=EXIT_EXPORT,
            hint="确认导出已产出常规 GGUF 文件且路径不含符号链接",
        ) from exc
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise FtwError(f"无法读取 {label} 文件元数据：{path.name}", code=EXIT_EXPORT) from exc
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise FtwError(
            f"{label} 必须是常规文件（拒绝目录/FIFO/设备）：{path.name}",
            code=EXIT_EXPORT,
        )
    return fd, st


def _verify_single_gguf(path: Path, label: str) -> dict[str, Any]:
    fd, st = _open_regular_gguf(path, label)
    with os.fdopen(fd, "rb") as handle:
        if st.st_size < GGUF_MIN_BYTES:
            raise FtwError(
                f"{label} 文件过小或已截断（{st.st_size} < {GGUF_MIN_BYTES}B）：{path.name}",
                code=EXIT_EXPORT,
            )
        try:
            header = handle.read(8)
        except OSError as exc:
            raise FtwError(f"无法读取 {label} 文件内容：{path.name}", code=EXIT_EXPORT) from exc
    if len(header) < 8 or header[:4] != GGUF_MAGIC:
        raise FtwError(f"{label} 文件头魔数非法（非 GGUF）：{path.name}", code=EXIT_EXPORT)
    version = struct.unpack("<I", header[4:8])[0]
    if version not in GGUF_VALID_VERSIONS:
        raise FtwError(
            f"{label} GGUF 版本不受支持（version={version}）：{path.name}",
            code=EXIT_EXPORT,
            hint=f"仅支持 GGUF 版本：{', '.join(str(v) for v in GGUF_VALID_VERSIONS)}",
        )
    return {
        "path": path.name,
        "size": st.st_size,
        "magic": GGUF_MAGIC.decode("ascii"),
        "version": version,
    }


def verify_gguf_artifact(gguf_path: Path, *, mmproj_path: Path | None = None) -> dict[str, Any]:
    """校验 GGUF（及可选 mmproj）常规文件、最小体积、魔数与版本号（fail-closed 退 8）。"""
    gguf_info = _verify_single_gguf(gguf_path, "GGUF")
    mmproj_info = _verify_single_gguf(mmproj_path, "mmproj") if mmproj_path is not None else None
    return {"ok": True, "gguf": gguf_info, "mmproj": mmproj_info}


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


def _resolve_execution_steps(plan: _ExportPlan) -> tuple[list[_StepCommand], _StepCommand | None]:
    post_steps, register_step = _resolve_post_merge_steps(plan)
    merge_argv = _resolve_merge_argv(plan)
    return [_StepCommand(argv=merge_argv, cwd=plan.project_dir), *post_steps], register_step


def _export_lock_names(project_dir: Path, name: str) -> tuple[str, ...]:
    """对齐 runner.lock_resources 的 Darwin MPS 锁口径（R6 退码 17）。"""
    settings = runner.runtime_settings(project_dir)
    return runner.lock_resources(KIND_MODEL_EXPORT, name, settings.gpu)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_manifest_files(destination: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(destination.rglob("*")):
        if path.is_symlink() or not path.is_file():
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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


_TRUTHY_QUANT_STRINGS = frozenset({"true", "1", "yes"})


def _is_quantized_recipe_entry(key: str, value: Any) -> bool:
    if key in ("load_in_4bit", "load_in_8bit"):
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() in _TRUTHY_QUANT_STRINGS
        return False
    if isinstance(value, bool):
        return value
    return value is not None and value != ""


def _assert_dequantized_export_recipe(recipe: dict[str, Any]) -> None:
    """禁止在量化态（4-bit/8-bit）配方下直接合并 LoRA 权重。"""
    flagged = [
        key
        for key in QUANT_RECIPE_KEYS
        if key in recipe and _is_quantized_recipe_entry(key, recipe[key])
    ]
    if flagged:
        raise FtwError(
            "禁止在量化态（4-bit/8-bit）下直接合并 LoRA 权重",
            code=EXIT_EXPORT,
            hint=(
                f"检测到量化配置项 {', '.join(flagged)}；"
                "请先以未量化 FP16/BF16 基座反量化合并后再量化导出"
            ),
        )


def _find_weight_files(merged_dir: Path) -> list[str]:
    if not merged_dir.is_dir():
        return []
    found: set[str] = set()
    for pattern in WEIGHT_PATTERNS:
        for path in merged_dir.glob(pattern):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                if path.stat().st_size > 0:
                    found.add(path.name)
            except OSError:
                continue
    return sorted(found)


def _check_tokenizer_files(
    merged_dir: Path, base_snapshot: Path | None
) -> tuple[bool, bool, list[str]]:
    if base_snapshot is None or base_snapshot.is_symlink() or not base_snapshot.is_dir():
        return False, True, []
    missing: list[str] = []
    verified_count = 0
    skipped_unverified = 0
    for filename in TOKENIZER_FILENAMES:
        src = base_snapshot / filename
        if not src.exists() and not src.is_symlink():
            continue
        if template_guard.resolve_snapshot_file(base_snapshot, filename) is None:
            skipped_unverified += 1
            continue
        verified_count += 1
        dst = merged_dir / filename
        try:
            present = not dst.is_symlink() and dst.is_file() and dst.stat().st_size > 0
        except OSError:
            present = False
        if not present:
            missing.append(filename)
    if verified_count == 0 and skipped_unverified > 0:
        return False, True, []
    return True, not missing, missing


def _run_parity_check(
    merged_dir: Path, parity_fn: Callable[[Path], dict[str, Any]] | None
) -> tuple[bool, dict[str, Any] | None]:
    if parity_fn is None:
        return True, None
    try:
        result = parity_fn(merged_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        return False, {"ok": False, "error": str(exc)}
    if not isinstance(result, dict):
        return False, {"ok": False, "error": "parity_fn 必须返回字典"}
    return result.get("ok") is True, result


def _verification_failure_reasons(
    weights_ok: bool, missing_tok: list[str], parity: dict[str, Any] | None
) -> list[str]:
    reasons: list[str] = []
    if not weights_ok:
        reasons.append("缺少非空合并权重文件")
    if missing_tok:
        reasons.append(f"缺少 tokenizer 文件：{', '.join(missing_tok)}")
    if parity is not None and parity.get("ok") is not True:
        detail = parity.get("error") or "结果未通过"
        reasons.append(f"parity 校验失败（{detail}）")
    return reasons


def verify_merged_export(
    merged_dir: Path,
    *,
    base_snapshot: Path | None = None,
    parity_fn: Callable[[Path], dict[str, Any]] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """校验合并导出目录：非空权重、tokenizer 文件完整性与可选 parity 回调。"""
    weight_files = _find_weight_files(merged_dir)
    weights_ok = bool(weight_files)
    tokenizer_checked, tokenizer_ok, missing_tok = _check_tokenizer_files(
        merged_dir, base_snapshot
    )
    parity_ok, parity = _run_parity_check(merged_dir, parity_fn)
    ok = bool(weights_ok and tokenizer_ok and parity_ok)
    report: dict[str, Any] = {
        "ok": ok,
        "weights_ok": weights_ok,
        "weight_files": weight_files,
        "tokenizer_checked": tokenizer_checked,
        "tokenizer_ok": tokenizer_ok,
        "missing_tokenizer_files": missing_tok,
    }
    if parity is not None:
        report["parity"] = parity
    if strict and not ok:
        reasons = _verification_failure_reasons(weights_ok, missing_tok, parity)
        raise FtwError(
            f"合并导出校验失败：{'；'.join(reasons)}",
            code=EXIT_EXPORT,
            hint="检查合并权重文件、tokenizer 文件是否齐全及 parity 校验结果",
        )
    return report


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


def _assert_mmproj_present(mmproj_path: Path) -> None:
    fd, _st = _open_regular_gguf(mmproj_path, "mmproj")
    os.close(fd)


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
