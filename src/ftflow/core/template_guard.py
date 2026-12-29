"""训练前模板与特殊 token 体检：防 eos==pad 死循环、思考标签错配与零嵌入风险。

纯只读检查本地快照（绝不联网），遇缺失、损坏、软链或超限文件均安全退让，
避免离线/模拟环境误伤主流程。
"""

from __future__ import annotations

import json
import math
import os
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ftflow.core import models, paths
from ftflow.core.errors import FtwError
from ftflow.core.spec import Project, load_project

MAX_CONFIG_BYTES = 2 * 1024 * 1024
MAX_SAMPLE_LINES = 200
THINK_MARKERS: tuple[str, ...] = ("<think>", "enable_thinking")
TOOL_CALL_MARKERS: tuple[str, ...] = ("<tool_call>", "</tool_call>")
DEFAULT_ZERO_EMBED_EPS = 1e-12

TOKENIZER_CONFIG_NAME = "tokenizer_config.json"
MODEL_CONFIG_NAME = "config.json"
TRAIN_JSONL_REL = Path("datasets") / "validated" / "train.jsonl"
EMBED_SAVE_MODULES = frozenset({"embed_tokens", "lm_head"})
_LORA_METHODS = frozenset({"lora", "qlora"})


@dataclass(frozen=True)
class TemplateFinding:
    """单条模板/特殊 token 体检发现。"""

    code: str
    severity: Literal["error", "warning"]
    message: str
    hint: str


@dataclass(frozen=True)
class TemplateAudit:
    """模板体检汇总；ok 仅在无 error 级发现时为 True。"""

    ok: bool
    findings: list[TemplateFinding]
    summary: str


def _open_regular_readonly(path: Path) -> int | None:
    """以 O_NOFOLLOW|O_NONBLOCK 只读打开常规文件并校验 S_ISREG，防软链/FIFO 竞态。"""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return None
    except OSError:
        os.close(fd)
        return None
    return fd


def _read_regular_bytes(path: Path, max_bytes: int) -> bytes | None:
    fd = _open_regular_readonly(path)
    if fd is None:
        return None
    with os.fdopen(fd, "rb") as handle:
        try:
            if os.fstat(handle.fileno()).st_size > max_bytes:
                return None
            raw = handle.read(max_bytes + 1)
        except OSError:
            return None
    return None if len(raw) > max_bytes else raw


def _resolve_hf_blob_symlink(base_dir: Path, target: Path) -> Path | None:
    """仅放行标准 HF Hub 快照相对软链：snapshots/<rev>/* -> ../../blobs/<hash>。"""
    if base_dir.parent.name != "snapshots" or base_dir.parent.is_symlink():
        return None
    blobs_dir = base_dir.parent.parent / "blobs"
    if blobs_dir.is_symlink() or not blobs_dir.is_dir():
        return None
    try:
        raw_link = os.readlink(target)
    except OSError:
        return None
    if os.path.isabs(raw_link):
        return None
    blobs_root = blobs_dir.resolve()
    joined = (base_dir / raw_link).resolve()
    if joined == blobs_root or not joined.is_relative_to(blobs_root):
        return None
    rel_in_blobs = joined.relative_to(blobs_root)
    try:
        return paths.assert_no_symlink_chain(blobs_dir / rel_in_blobs, blobs_dir)
    except FtwError:
        return None


def resolve_snapshot_file(base_dir: Path, filename: str) -> Path | None:
    """解析快照下单个常规文件：拒越界/任意软链，仅放行 HF Hub blobs 相对软链。"""
    if not filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
        return None
    if base_dir.is_symlink() or not base_dir.is_dir():
        return None
    target = base_dir / filename
    try:
        if target.is_symlink():
            resolved = _resolve_hf_blob_symlink(base_dir, target)
            if resolved is None:
                return None
        else:
            resolved = paths.assert_no_symlink_chain(target, base_dir)
    except (FtwError, OSError, ValueError):
        return None
    fd = _open_regular_readonly(resolved)
    if fd is None:
        return None
    os.close(fd)
    return resolved


def _read_safe_json(base_dir: Path, filename: str) -> dict[str, Any] | None:
    """安全读取 base_dir 下 <= MAX_CONFIG_BYTES 的 JSON 对象；异常或非法软链返回 None。"""
    resolved = resolve_snapshot_file(base_dir, filename)
    if resolved is None:
        return None
    raw = _read_regular_bytes(resolved, MAX_CONFIG_BYTES)
    if raw is None:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _normalize_token_text(value: Any) -> str:
    """提取字符串或 AddedToken dict（含 content）的规范 token 文本；空/空白返回空串。"""
    if isinstance(value, str):
        return value if value.strip() else ""
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, str) and content.strip():
            return content
    return ""


def _valid_token_id(value: Any) -> int | None:
    """接受非 bool 的整数 token id，或非空列表的首元素（避免整表求交误拦）。"""
    if isinstance(value, list):
        if not value:
            return None
        value = value[0]
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _first_token_id(
    primary: dict[str, Any] | None,
    secondary: dict[str, Any] | None,
    key: str,
) -> int | None:
    for mapping in (primary, secondary):
        if mapping is None:
            continue
        token_id = _valid_token_id(mapping.get(key))
        if token_id is not None:
            return token_id
    return None


def _first_token_text(
    primary: dict[str, Any] | None,
    secondary: dict[str, Any] | None,
    key: str,
) -> str:
    for mapping in (primary, secondary):
        if mapping is None:
            continue
        text = _normalize_token_text(mapping.get(key))
        if text:
            return text
    return ""


def _extract_chat_template(tok_cfg: dict[str, Any]) -> tuple[bool, str]:
    """判定 chat_template 是否有效（非空 str 或含非空 template 的 dict 列表）。"""
    raw = tok_cfg.get("chat_template")
    if isinstance(raw, str):
        return bool(raw.strip()), raw
    if isinstance(raw, list) and raw:
        parts = [
            item["template"]
            for item in raw
            if isinstance(item, dict) and isinstance(item.get("template"), str)
        ]
        joined = "\n".join(part for part in parts if part.strip())
        if joined:
            return True, joined
    return False, ""


def _check_eos_equals_pad(
    tok_cfg: dict[str, Any] | None,
    model_cfg: dict[str, Any] | None,
) -> TemplateFinding | None:
    eos_id = _first_token_id(model_cfg, tok_cfg, "eos_token_id")
    pad_id = _first_token_id(model_cfg, tok_cfg, "pad_token_id")
    id_equal = eos_id is not None and pad_id is not None and eos_id == pad_id

    eos_text = _first_token_text(tok_cfg, model_cfg, "eos_token")
    pad_text = _first_token_text(tok_cfg, model_cfg, "pad_token")
    text_equal = bool(eos_text and pad_text and eos_text == pad_text)

    if not id_equal and not text_equal:
        return None
    detail = f"id={eos_id}" if id_equal else f"token={eos_text!r}"
    return TemplateFinding(
        code="EOS_EQUALS_PAD",
        severity="error",
        message=f"eos_token 与 pad_token 相同（{detail}），易导致推理陷入无限生成循环",
        hint="请为 tokenizer 指定独立的 pad_token（及对应 pad_token_id），切勿与 eos_token 共用",
    )


def _check_think_mismatch(
    template_text: str,
    sample_texts: Sequence[str],
) -> TemplateFinding | None:
    if not sample_texts:
        return None
    template_has_think = any(marker in template_text for marker in THINK_MARKERS)
    samples_have_think = any("<think>" in text for text in sample_texts)
    if template_has_think == samples_have_think:
        return None
    if template_has_think:
        msg = (
            "chat_template 包含思考标签标记，但训练样本未见 <think>，"
            "存在思考泄漏（Thinking Leakage）风险"
        )
    else:
        msg = "训练样本包含 <think>，但 chat_template 未声明思考标签标记，存在模板错配风险"
    return TemplateFinding(
        code="THINK_TAG_MISMATCH",
        severity="warning",
        message=msg,
        hint="请核对 chat_template 与训练样本的思考格式（<think> / enable_thinking）是否一致",
    )


def _check_tool_call_embed_risk(
    sample_texts: Sequence[str],
    lora_freeze_embed: bool,
) -> TemplateFinding | None:
    if not lora_freeze_embed or not sample_texts:
        return None
    if not any(marker in text for text in sample_texts for marker in TOOL_CALL_MARKERS):
        return None
    return TemplateFinding(
        code="TOOL_CALL_EMBED_RISK",
        severity="warning",
        message=(
            "LoRA/QLoRA 冻结嵌入层且样本含工具调用标签（<tool_call>），"
            "存在静默零嵌入风险（参考 peft#4130）"
        ),
        hint=(
            "请检查相关特殊 token 的 embedding 范数，"
            "或按需在 modules_to_save 中包含 embed_tokens/lm_head"
        ),
    )


def _build_audit(findings: list[TemplateFinding]) -> TemplateAudit:
    errors = [item for item in findings if item.severity == "error"]
    warnings = [item for item in findings if item.severity == "warning"]
    ok = not errors
    if not findings:
        summary = "模板与特殊 token 检查通过"
    elif errors:
        summary = (
            f"发现 {len(errors)} 个阻断问题、{len(warnings)} 条提醒"
            f"（首个阻断：{errors[0].code}）"
        )
    else:
        summary = f"模板检查通过（{len(warnings)} 条提醒：{warnings[0].code}）"
    return TemplateAudit(ok=ok, findings=findings, summary=summary)


def inspect_tokenizer_dir(
    model_dir: Path,
    *,
    sample_texts: Sequence[str] = (),
    lora_freeze_embed: bool = True,
) -> TemplateAudit:
    """检查本地模型目录的 tokenizer_config.json 与 config.json（只读、零网络）。"""
    tok_cfg = _read_safe_json(model_dir, TOKENIZER_CONFIG_NAME)
    model_cfg = _read_safe_json(model_dir, MODEL_CONFIG_NAME)
    if tok_cfg is None and model_cfg is None:
        return TemplateAudit(
            ok=True,
            findings=[],
            summary="未检测到可读的 tokenizer_config.json 或 config.json，跳过模板检查",
        )
    findings: list[TemplateFinding] = []
    eos_finding = _check_eos_equals_pad(tok_cfg, model_cfg)
    if eos_finding is not None:
        findings.append(eos_finding)

    if tok_cfg is not None:
        has_template, template_text = _extract_chat_template(tok_cfg)
        if not has_template:
            findings.append(
                TemplateFinding(
                    code="MISSING_CHAT_TEMPLATE",
                    severity="warning",
                    message="tokenizer_config.json 缺少有效的 chat_template",
                    hint="建议补充与训练/推理格式一致的 chat_template，以免对话边界丢失",
                )
            )
        think_finding = _check_think_mismatch(template_text, sample_texts)
        if think_finding is not None:
            findings.append(think_finding)

    tool_finding = _check_tool_call_embed_risk(sample_texts, lora_freeze_embed)
    if tool_finding is not None:
        findings.append(tool_finding)
    return _build_audit(findings)


def detect_zero_embedding_tokens(
    token_norms: Mapping[str, float],
    *,
    eps: float = DEFAULT_ZERO_EMBED_EPS,
) -> list[str]:
    """返回有限范数 <= eps 的 token 键（字典序）；跳过 bool 与 NaN/Inf 等非有限值。"""
    return sorted(
        token
        for token, norm in token_norms.items()
        if not isinstance(norm, bool) and math.isfinite(norm) and norm <= eps
    )


def _collect_strings(value: Any, out: list[str]) -> None:
    """迭代栈提取全部字符串值，防止深层嵌套 JSONL 触发 RecursionError。"""
    stack: list[Any] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            out.append(current)
        elif isinstance(current, list):
            stack.extend(reversed(current))
        elif isinstance(current, dict):
            stack.extend(reversed(list(current.values())))


def _read_train_samples(project_dir: Path) -> list[str]:
    """安全采样 datasets/validated/train.jsonl 最多 MAX_SAMPLE_LINES 行（总字节 <= 2 MiB）。"""
    train_path = project_dir / TRAIN_JSONL_REL
    try:
        resolved = paths.assert_no_symlink_chain(train_path, project_dir)
    except (FtwError, OSError):
        return []
    fd = _open_regular_readonly(resolved)
    if fd is None:
        return []
    texts: list[str] = []
    bytes_read = 0
    with os.fdopen(fd, "rb") as handle:
        for _ in range(MAX_SAMPLE_LINES):
            remaining = MAX_CONFIG_BYTES - bytes_read
            if remaining <= 0:
                break
            try:
                raw_line = handle.readline(remaining)
            except OSError:
                break
            if not raw_line:
                break
            bytes_read += len(raw_line)
            try:
                record = json.loads(raw_line.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, ValueError):
                continue
            _collect_strings(record, texts)
    return texts


def _modules_save_embeds(backend_options: Mapping[str, Any]) -> bool:
    raw = backend_options.get("modules_to_save")
    if isinstance(raw, str):
        items = {part.strip() for part in raw.split(",") if part.strip()}
    elif isinstance(raw, (list, tuple, set)):
        items = {str(part).strip() for part in raw}
    else:
        return False
    return bool(items & EMBED_SAVE_MODULES)


def _is_lora_freeze_embed(project: Project) -> bool:
    has_lora = any(step.method in _LORA_METHODS for step in project.training.steps)
    if not has_lora:
        return False
    return not _modules_save_embeds(project.training.backend_options)


def audit_project_template(project_dir: Path) -> TemplateAudit:
    """结合工程 Spec、本地模型快照与训练样本做只读模板体检（绝不联网）。"""
    spec_path = project_dir / "project.yaml"
    try:
        resolved_spec = paths.assert_no_symlink_chain(spec_path, project_dir)
    except (FtwError, OSError):
        return TemplateAudit(ok=True, findings=[], summary="project.yaml 路径异常，跳过模板检查")
    if not resolved_spec.is_file():
        return TemplateAudit(ok=True, findings=[], summary="未找到 project.yaml，跳过模板检查")
    project, errors = load_project(resolved_spec)
    if errors:
        return TemplateAudit(ok=True, findings=[], summary="project.yaml 校验未过，跳过模板检查")
    try:
        snapshot = models.resolve_snapshot(
            project.model.id,
            project.model.source,
            models.platform_cache(project_dir),
        )
    except (FtwError, OSError):
        snapshot = None
    if snapshot is None:
        return TemplateAudit(ok=True, findings=[], summary="本地暂无模型快照，跳过模板检查")
    sample_texts = _read_train_samples(project_dir)
    lora_freeze_embed = _is_lora_freeze_embed(project)
    return inspect_tokenizer_dir(
        snapshot,
        sample_texts=sample_texts,
        lora_freeze_embed=lora_freeze_embed,
    )
