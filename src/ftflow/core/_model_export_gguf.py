"""GGUF / Modelfile / imatrix 校准与 VLM 产物校验叶模块（由 `model_export.py` 拆出）。

约束：
- 严格无环：本模块不得反向 import `model_export.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
- R2：imatrix 校准仅允许读取非符号链接的 `datasets/validated/valid.jsonl`。
"""

from __future__ import annotations

import json
import os
import stat
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ftflow.core import fs, llama_cpp, paths, template_guard
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.export import EXIT_EXPORT
from ftflow.core.spec import Project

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
INTERMEDIATE_F16_NAME = "model-f16.gguf"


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


def _open_imatrix_source(project_dir: Path) -> tuple[Path, int]:
    """R2 强约束：校验 datasets/validated/valid.jsonl 无软链并返回已打开的只读 fd。"""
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
    return resolved, fd


def _validate_imatrix_source(project_dir: Path) -> Path:
    """R2 强约束：仅校验 datasets/validated/valid.jsonl 常规文件与无软链链。"""
    resolved, fd = _open_imatrix_source(project_dir)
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
    _resolved, fd = _open_imatrix_source(project_dir)
    try:
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    lines: list[str] = []
    bytes_read = 0
    with handle:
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


def _assert_mmproj_present(mmproj_path: Path) -> None:
    fd, st = _open_regular_gguf(mmproj_path, "mmproj")
    os.close(fd)
    if st.st_size <= 0:
        raise FtwError(
            f"mmproj 文件为空（0 字节）：{mmproj_path.name}",
            code=EXIT_EXPORT,
            hint="确认导出已产出非空 mmproj-model-f16.gguf",
        )
