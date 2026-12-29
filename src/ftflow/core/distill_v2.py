"""Distill 2.0 规划与 RULER 组内相对评委（纯领域逻辑，零副作用与零网络调用）。

核心能力：
- OPD（On-Policy Distillation）干跑规划：校验自托管教师端点、拒绝闭源 SaaS
  主机（缺少 prefix full-vocab logprobs），估算 chunked/full logits 显存与带宽，
  并输出引擎无关的可移植配方字典。
- SDFT（Self-Distillation Fine-Tuning）干跑规划：零外部教师，基于共享底座与
  EMA/参考适配器计算额外显存开销与防遗忘告警。
- RULER 组内相对评委：支持外部注入 judge_fn 或确定性规则+rubric+防啰嗦惩罚打分，
  计算零均值组内相对优势（mean≈0，std≈0 时全 0）及并列感知竞赛排名。
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator

from ftflow.core import models, rft_graders, workspace
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.spec import Strict

CLOSED_SOURCE_OPD_HOSTS = frozenset(
    {
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
    }
)
ALLOWED_ENDPOINT_SCHEMES = frozenset({"http", "https"})

MAX_MODEL_ID_LEN = 256
MAX_ENDPOINT_LEN = 512
MAX_SAMPLES = 100_000
MIN_SEQ_LEN = 128
MAX_SEQ_LEN = 32768
DEFAULT_SEQ_LEN = 2048
MIN_TOP_K_LOGPROBS = 1
MAX_TOP_K_LOGPROBS = 256
DEFAULT_TOP_K_LOGPROBS = 64
MIN_TEMPERATURE = 0.1
MAX_TEMPERATURE = 2.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_REPLAY_RATIO = 0.15
MIN_SAFE_REPLAY_RATIO = 0.05
MAX_REPLAY_RATIO = 0.5
MIN_EMA_DECAY = 0.9
MAX_EMA_DECAY = 0.9999
DEFAULT_EMA_DECAY = 0.995
MAX_KL_WEIGHT = 2.0
DEFAULT_KL_WEIGHT = 0.1
MAX_CANDIDATE_ID_LEN = 64
MAX_RULER_PROMPT_LEN = 16384
MAX_RULER_OUTPUT_LEN = 32768
MAX_RULER_CRITERION_LEN = 256
MIN_RULER_CANDIDATES = 2
MAX_RULER_CANDIDATES = 16
MIN_RULER_CRITERIA = 1
MAX_RULER_CRITERIA = 10
DEFAULT_LENGTH_PENALTY = 0.05
MAX_LENGTH_PENALTY = 0.5

MIN_PORT = 1
MAX_PORT = 65535
BYTES_PER_GIB = float(1024**3)
DEFAULT_VOCAB_SIZE = 152_064
BYTES_PER_FP32_LOGIT = 4
LOGIT_FWD_BWD_FACTOR = 2
LOGIT_CHUNK_TOKENS = 256
LOGPROB_ENTRY_BYTES = 8
BF16_BYTES_PER_PARAM = 2.0
LORA_PARAM_RATIO = 0.02
ADAPTER_OPT_BYTES_PER_PARAM = 8.0
OPD_OVERHEAD_GB_PER_B = 0.35
ACTIVATION_COEFF = 0.0005
DEFAULT_STUDENT_PARAMS_B = 7.0
DEFAULT_TEACHER_PARAMS_B = 32.0
DEFAULT_BASE_PARAMS_B = 7.0
MIN_PARAMS_B = 0.05
MAX_PARAMS_B = 2000.0
STD_EPS = 1e-12
HIGH_VRAM_SEQ_WARN_LEN = 2048
DECIMAL_ROUND = 4

_PARAM_SIZE_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")
_LOCAL_SEG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

KlDirection = Literal["reverse_kl", "forward_kl", "jsd"]


def _require_strict_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("字段必须为严格整数（拒绝 bool/float/str）")
    return value


def _require_strict_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("字段必须为严格有限浮点数（拒绝 bool/str）")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise ValueError("浮点数值溢出") from exc
    if not math.isfinite(parsed):
        raise ValueError("浮点数必须为有限值（拒绝 NaN/Inf）")
    return parsed


def _is_safe_local_model_path(value: str) -> bool:
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in value):
        return False
    if "\\" in value or "://" in value or any(ch in value for ch in "?#%@:"):
        return False
    if value.startswith("~") or value.endswith("/"):
        return False
    trimmed = value[1:] if value.startswith("/") else value
    parts = trimmed.split("/")
    for idx, seg in enumerate(parts):
        if seg == "..":
            return False
        if seg == "." and idx == 0 and len(parts) > 1 and not value.startswith("/"):
            continue
        if not _LOCAL_SEG_RE.fullmatch(seg):
            return False
    return True


def _is_non_finite_number(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, Decimal):
        return not value.is_finite()
    return False


def _assert_finite_nested(root: Any) -> None:
    """迭代栈检查容器内是否存在非有限浮点或 Decimal（防 NaN/Inf 与循环引用溢出）。"""
    stack: list[Any] = [root]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if _is_non_finite_number(node):
            raise ValueError("grader_spec.rules.params 不能包含 NaN 或 Infinity")
        if isinstance(node, (dict, list, tuple, set, frozenset)):
            obj_id = id(node)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            if isinstance(node, dict):
                for key, val in node.items():
                    if _is_non_finite_number(key):
                        raise ValueError("grader_spec.rules.params 键不能包含 NaN 或 Infinity")
                    stack.append(val)
            else:
                stack.extend(node)


def _validate_model_id(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("模型 ID 必须为字符串")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > MAX_MODEL_ID_LEN:
        raise ValueError(f"模型 ID 长度必须在 1..{MAX_MODEL_ID_LEN} 之间")
    try:
        return models.validate_strict_hub_id(cleaned)
    except FtwError:
        pass
    if _is_safe_local_model_path(cleaned):
        return cleaned
    raise ValueError("模型 ID 必须为合法 Hub ID 或安全的本地权重路径")


class OpdPlanRequest(Strict):
    """OPD（On-Policy Distillation）干跑规划请求体。"""

    student_model_id: str = Field(min_length=1, max_length=MAX_MODEL_ID_LEN)
    teacher_model_id: str = Field(min_length=1, max_length=MAX_MODEL_ID_LEN)
    teacher_endpoint: str = Field(min_length=1, max_length=MAX_ENDPOINT_LEN)
    sample_count: int = Field(ge=1, le=MAX_SAMPLES)
    max_seq_len: int = Field(ge=MIN_SEQ_LEN, le=MAX_SEQ_LEN)
    kl_direction: KlDirection = "reverse_kl"
    chunked_logits: bool = Field(default=True, strict=True)
    top_k_logprobs: int = Field(
        default=DEFAULT_TOP_K_LOGPROBS,
        ge=MIN_TOP_K_LOGPROBS,
        le=MAX_TOP_K_LOGPROBS,
    )
    temperature: float = Field(
        default=DEFAULT_TEMPERATURE,
        ge=MIN_TEMPERATURE,
        le=MAX_TEMPERATURE,
        allow_inf_nan=False,
    )

    @field_validator("student_model_id", "teacher_model_id", mode="before")
    @classmethod
    def _check_model_ids(cls, value: Any) -> str:
        return _validate_model_id(value)

    @field_validator("sample_count", "max_seq_len", "top_k_logprobs", mode="before")
    @classmethod
    def _check_ints(cls, value: Any) -> int:
        return _require_strict_int(value)

    @field_validator("temperature", mode="before")
    @classmethod
    def _check_float(cls, value: Any) -> float:
        return _require_strict_float(value)


class SdftPlanRequest(Strict):
    """SDFT（Self-Distillation Fine-Tuning）干跑规划请求体。"""

    base_model_id: str = Field(min_length=1, max_length=MAX_MODEL_ID_LEN)
    sample_count: int = Field(ge=1, le=MAX_SAMPLES)
    replay_ratio: float = Field(
        default=DEFAULT_REPLAY_RATIO,
        ge=0.0,
        le=MAX_REPLAY_RATIO,
        allow_inf_nan=False,
    )
    ema_decay: float = Field(
        default=DEFAULT_EMA_DECAY,
        ge=MIN_EMA_DECAY,
        le=MAX_EMA_DECAY,
        allow_inf_nan=False,
    )
    kl_weight: float = Field(
        default=DEFAULT_KL_WEIGHT,
        ge=0.0,
        le=MAX_KL_WEIGHT,
        allow_inf_nan=False,
    )
    max_seq_len: int = Field(default=DEFAULT_SEQ_LEN, ge=MIN_SEQ_LEN, le=MAX_SEQ_LEN)

    @field_validator("base_model_id", mode="before")
    @classmethod
    def _check_base_model_id(cls, value: Any) -> str:
        return _validate_model_id(value)

    @field_validator("sample_count", "max_seq_len", mode="before")
    @classmethod
    def _check_ints(cls, value: Any) -> int:
        return _require_strict_int(value)

    @field_validator("replay_ratio", "ema_decay", "kl_weight", mode="before")
    @classmethod
    def _check_floats(cls, value: Any) -> float:
        return _require_strict_float(value)


class RulerCandidate(Strict):
    """RULER 组内单个待评分候选回答。"""

    candidate_id: str = Field(min_length=1, max_length=MAX_CANDIDATE_ID_LEN)
    output: str = Field(max_length=MAX_RULER_OUTPUT_LEN)

    @field_validator("candidate_id")
    @classmethod
    def _check_candidate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
            raise ValueError("candidate_id 不能为空或包含控制字符")
        return cleaned


class RulerGroupRequest(Strict):
    """RULER 组内相对评委打分请求体。"""

    prompt: str = Field(min_length=1, max_length=MAX_RULER_PROMPT_LEN)
    candidates: list[RulerCandidate] = Field(
        min_length=MIN_RULER_CANDIDATES,
        max_length=MAX_RULER_CANDIDATES,
    )
    rubric_criteria: list[str] = Field(
        min_length=MIN_RULER_CRITERIA,
        max_length=MAX_RULER_CRITERIA,
    )
    reference: str | None = Field(default=None, max_length=MAX_RULER_PROMPT_LEN)
    grader_spec: rft_graders.GraderSpec | None = None
    length_penalty: float = Field(
        default=DEFAULT_LENGTH_PENALTY,
        ge=0.0,
        le=MAX_LENGTH_PENALTY,
        allow_inf_nan=False,
    )

    @field_validator("prompt")
    @classmethod
    def _check_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("prompt 不能为空")
        return cleaned

    @field_validator("rubric_criteria")
    @classmethod
    def _check_criteria(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            text = item.strip()
            if not text or len(text) > MAX_RULER_CRITERION_LEN:
                raise ValueError(f"rubric_criteria 每条须为 1..{MAX_RULER_CRITERION_LEN} 字符")
            cleaned.append(text)
        return cleaned

    @field_validator("length_penalty", mode="before")
    @classmethod
    def _check_length_penalty(cls, value: Any) -> float:
        return _require_strict_float(value)

    @field_validator("grader_spec", mode="after")
    @classmethod
    def _check_grader_spec_finite(
        cls, value: rft_graders.GraderSpec | None
    ) -> rft_graders.GraderSpec | None:
        if value is None:
            return None
        for rule in value.rules:
            _assert_finite_nested(rule.params)
        return value


RulerJudgeFn = Callable[[str, list[RulerCandidate], list[str]], list[float]]


@dataclass(frozen=True)
class _CandidateBreakdown:
    score: float
    rubric_score: float | None
    reference_score: float | None
    grader_score: float | None
    grader_passed: bool | None
    length_penalty: float
    dry_run: bool = False
    warnings: tuple[str, ...] = ()


def _is_closed_source_host(hostname: str) -> bool:
    return hostname in CLOSED_SOURCE_OPD_HOSTS or any(
        hostname.endswith(f".{blocked}") for blocked in CLOSED_SOURCE_OPD_HOSTS
    )


def _format_sanitized_endpoint(scheme: str, host: str, port: int | None, path: str) -> str:
    host_fmt = f"[{host}]" if ":" in host else host
    port_part = f":{port}" if port is not None else ""
    return f"{scheme}://{host_fmt}{port_part}{path}"


def _validate_opd_endpoint(raw_endpoint: str) -> str:
    raw = raw_endpoint.strip()
    if not raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in raw):
        raise FtwError("OPD teacher_endpoint 为空或包含非法空白/控制字符", code=EXIT_CONFIG)
    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_ENDPOINT_SCHEMES:
        raise FtwError(
            f"OPD teacher_endpoint 仅允许 http/https 协议，当前为：{scheme or '空'}",
            code=EXIT_CONFIG,
        )
    if parsed.username is not None or parsed.password is not None:
        raise FtwError("OPD teacher_endpoint 禁止内嵌用户名或密码凭据", code=EXIT_CONFIG)
    try:
        port = parsed.port
    except ValueError as exc:
        raise FtwError(f"OPD teacher_endpoint 端口非法：{exc}", code=EXIT_CONFIG) from exc
    if port is not None and not MIN_PORT <= port <= MAX_PORT:
        raise FtwError(f"OPD teacher_endpoint 端口越界：{port}", code=EXIT_CONFIG)
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host:
        raise FtwError("OPD teacher_endpoint 缺少有效主机名", code=EXIT_CONFIG)
    if _is_closed_source_host(host):
        raise FtwError(
            f"OPD 不支持闭源 SaaS 端点 {host}："
            "OPD 需要开放/自托管服务的 prefix full-vocab logprobs",
            code=EXIT_CONFIG,
            hint="请改用自托管推理端点（如 vLLM/SGLang），或切换 SDFT 自蒸馏模式",
        )
    return _format_sanitized_endpoint(scheme, host, port, parsed.path)


def _estimate_params_b(model_id: str, default_b: float) -> tuple[float, str]:
    match = _PARAM_SIZE_RE.search(model_id)
    if match is None:
        return default_b, "default"
    parsed = float(match.group(1))
    if MIN_PARAMS_B <= parsed <= MAX_PARAMS_B and math.isfinite(parsed):
        return parsed, "parsed"
    return default_b, "default"


def _round_gb(value: float) -> float:
    return round(max(0.0, value), DECIMAL_ROUND)


def _opd_vram_estimate(req: OpdPlanRequest, student_params_b: float) -> dict[str, Any]:
    full_bytes = req.max_seq_len * DEFAULT_VOCAB_SIZE * BYTES_PER_FP32_LOGIT * LOGIT_FWD_BWD_FACTOR
    chunk_tokens = min(req.max_seq_len, LOGIT_CHUNK_TOKENS)
    chunk_bytes = chunk_tokens * DEFAULT_VOCAB_SIZE * BYTES_PER_FP32_LOGIT * LOGIT_FWD_BWD_FACTOR
    full_gb = full_bytes / BYTES_PER_GIB
    chunk_gb = chunk_bytes / BYTES_PER_GIB
    active_gb = chunk_gb if req.chunked_logits else full_gb
    saved_gb = max(0.0, full_gb - active_gb)
    saved_pct = (saved_gb / full_gb * 100.0) if full_gb > 0 else 0.0
    student_weights_gb = student_params_b * BF16_BYTES_PER_PARAM
    overhead_gb = student_params_b * OPD_OVERHEAD_GB_PER_B
    activation_gb = ACTIVATION_COEFF * req.max_seq_len * math.sqrt(student_params_b)
    total_gb = student_weights_gb + overhead_gb + activation_gb + active_gb
    return {
        "student_weights_gb": _round_gb(student_weights_gb),
        "student_overhead_gb": _round_gb(overhead_gb),
        "activation_gb": _round_gb(activation_gb),
        "full_logits_vram_gb": _round_gb(full_gb),
        "chunked_logits_vram_gb": _round_gb(chunk_gb),
        "logits_vram_gb": _round_gb(active_gb),
        "logits_vram_saved_gb": _round_gb(saved_gb),
        "logits_vram_saved_pct": round(saved_pct, 2),
        "chunk_tokens": chunk_tokens if req.chunked_logits else req.max_seq_len,
        "estimated_total_vram_gb": _round_gb(total_gb),
        "teacher_requires_local_vram": False,
        "assumed_vocab_size": DEFAULT_VOCAB_SIZE,
    }


def _opd_warnings(req: OpdPlanRequest, student_b: float, teacher_b: float) -> list[str]:
    warnings: list[str] = []
    if not req.chunked_logits and req.max_seq_len >= HIGH_VRAM_SEQ_WARN_LEN:
        warnings.append(
            "未开启 chunked_logits 且 max_seq_len >= 2048，全词表 logits 显存峰值显著升高"
        )
    if student_b > teacher_b:
        warnings.append(
            f"学生模型估算参数量（{student_b}B）大于教师模型（{teacher_b}B），蒸馏收益可能受限"
        )
    return warnings


def _build_opd_recipe(
    req: OpdPlanRequest, safe_endpoint: str, chunk_tokens: int
) -> dict[str, Any]:
    return {
        "schema_version": "distill-v2/1",
        "method": "opd",
        "student_model_id": req.student_model_id,
        "teacher_model_id": req.teacher_model_id,
        "teacher_endpoint": safe_endpoint,
        "loss": {
            "kind": "token_kl_divergence",
            "direction": req.kl_direction,
            "temperature": req.temperature,
            "top_k_logprobs": req.top_k_logprobs,
            "chunked_logits": req.chunked_logits,
            "chunk_tokens": chunk_tokens,
        },
        "data": {"sample_count": req.sample_count, "max_seq_len": req.max_seq_len},
        "execution": {"mode": "dry_run_plan", "engine_agnostic": True},
    }


def plan_opd_distillation(
    req: OpdPlanRequest, *, project_name: str | None = None
) -> dict[str, Any]:
    """生成引擎无关的 OPD 干跑蒸馏规划（零副作用、零网络请求）。"""
    if project_name is not None:
        workspace.validate_project_name(project_name)
    safe_endpoint = _validate_opd_endpoint(req.teacher_endpoint)
    student_b, student_src = _estimate_params_b(req.student_model_id, DEFAULT_STUDENT_PARAMS_B)
    teacher_b, teacher_src = _estimate_params_b(req.teacher_model_id, DEFAULT_TEACHER_PARAMS_B)
    vram = _opd_vram_estimate(req, student_b)
    est_avg_tokens = max(1, req.sample_count * (req.max_seq_len // 2))
    cache_gb = est_avg_tokens * req.top_k_logprobs * LOGPROB_ENTRY_BYTES / BYTES_PER_GIB
    return {
        "mode": "opd",
        "project_name": project_name,
        "dry_run": True,
        "requires_external_teacher": True,
        "requires_prefix_full_vocab_logprobs": True,
        "teacher_endpoint": safe_endpoint,
        "student_params_b": student_b,
        "student_params_source": student_src,
        "teacher_params_b": teacher_b,
        "teacher_params_source": teacher_src,
        "vram_estimate": vram,
        "token_budget": {
            "sample_count": req.sample_count,
            "max_seq_len": req.max_seq_len,
            "max_total_tokens": req.sample_count * req.max_seq_len,
            "estimated_avg_tokens": est_avg_tokens,
            "logprob_cache_gb": _round_gb(cache_gb),
        },
        "warnings": _opd_warnings(req, student_b, teacher_b),
        "recipe": _build_opd_recipe(req, safe_endpoint, vram["chunk_tokens"]),
    }


def _sdft_warnings(req: SdftPlanRequest) -> list[str]:
    warnings: list[str] = []
    if req.replay_ratio < MIN_SAFE_REPLAY_RATIO:
        warnings.append(
            f"replay_ratio={req.replay_ratio} 低于 {MIN_SAFE_REPLAY_RATIO}，存在较高灾难性遗忘风险"
        )
    if req.kl_weight == 0.0:
        warnings.append("kl_weight=0.0 已关闭参考分布 KL 正则，模型分布漂移与遗忘风险升高")
    return warnings


def _sdft_estimates(req: SdftPlanRequest, base_b: float) -> tuple[dict[str, Any], dict[str, Any]]:
    base_weights_gb = base_b * BF16_BYTES_PER_PARAM
    adapter_params_b = base_b * LORA_PARAM_RATIO
    adapter_weights_gb = adapter_params_b * BF16_BYTES_PER_PARAM
    adapter_opt_gb = adapter_params_b * ADAPTER_OPT_BYTES_PER_PARAM
    ema_adapter_gb = adapter_params_b * BF16_BYTES_PER_PARAM
    ref_adapter_gb = adapter_params_b * BF16_BYTES_PER_PARAM
    activation_gb = ACTIVATION_COEFF * req.max_seq_len * math.sqrt(base_b)
    total_gb = (
        base_weights_gb
        + adapter_weights_gb
        + adapter_opt_gb
        + ema_adapter_gb
        + ref_adapter_gb
        + activation_gb
    )
    replay_samples = math.ceil(req.sample_count * req.replay_ratio) if req.replay_ratio > 0 else 0
    effective_samples = req.sample_count + replay_samples
    vram = {
        "base_weights_gb": _round_gb(base_weights_gb),
        "trainable_adapter_gb": _round_gb(adapter_weights_gb + adapter_opt_gb),
        "ema_adapter_vram_gb": _round_gb(ema_adapter_gb),
        "ref_adapter_vram_gb": _round_gb(ref_adapter_gb),
        "activation_gb": _round_gb(activation_gb),
        "shared_base_saved_gb": _round_gb(base_weights_gb),
        "estimated_total_vram_gb": _round_gb(total_gb),
    }
    budget = {
        "sample_count": req.sample_count,
        "replay_samples": replay_samples,
        "effective_total_samples": effective_samples,
        "max_seq_len": req.max_seq_len,
        "max_total_tokens": effective_samples * req.max_seq_len,
    }
    return vram, budget


def plan_sdft_distillation(
    req: SdftPlanRequest, *, project_name: str | None = None
) -> dict[str, Any]:
    """生成引擎无关的 SDFT 自蒸馏干跑规划（无需外部教师、零副作用）。"""
    if project_name is not None:
        workspace.validate_project_name(project_name)
    base_b, base_src = _estimate_params_b(req.base_model_id, DEFAULT_BASE_PARAMS_B)
    vram, budget = _sdft_estimates(req, base_b)
    recipe = {
        "schema_version": "distill-v2/1",
        "method": "sdft",
        "base_model_id": req.base_model_id,
        "self_distill": {
            "replay_ratio": req.replay_ratio,
            "ema_decay": req.ema_decay,
            "kl_weight": req.kl_weight,
            "shared_frozen_base": True,
        },
        "data": {
            "sample_count": req.sample_count,
            "replay_samples": budget["replay_samples"],
            "max_seq_len": req.max_seq_len,
        },
        "execution": {"mode": "dry_run_plan", "engine_agnostic": True},
    }
    return {
        "mode": "sdft",
        "project_name": project_name,
        "dry_run": True,
        "requires_external_teacher": False,
        "base_params_b": base_b,
        "base_params_source": base_src,
        "vram_estimate": vram,
        "token_budget": budget,
        "warnings": _sdft_warnings(req),
        "recipe": recipe,
    }


def _ensure_unique_candidate_ids(candidates: list[RulerCandidate]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for cand in candidates:
        if cand.candidate_id in seen and cand.candidate_id not in duplicates:
            duplicates.append(cand.candidate_id)
        seen.add(cand.candidate_id)
    if duplicates:
        joined = ", ".join(duplicates)
        raise FtwError(f"RULER candidate_id 存在重复：{joined}", code=EXIT_CONFIG)


def _tokenize_for_overlap(text: str) -> set[str]:
    folded = text.casefold()
    tokens = set(_ASCII_TOKEN_RE.findall(folded))
    for run in _CJK_RUN_RE.findall(folded):
        if len(run) == 1:
            tokens.add(run)
        else:
            tokens.update(run[idx : idx + 2] for idx in range(len(run) - 1))
    return tokens


def _rubric_overlap_score(output: str, out_tokens: set[str], criteria: list[str]) -> float:
    out_folded = output.casefold()
    scores: list[float] = []
    for item in criteria:
        crit_folded = item.casefold()
        if crit_folded in out_folded:
            scores.append(1.0)
            continue
        crit_tokens = _tokenize_for_overlap(item)
        if not crit_tokens:
            scores.append(0.0)
        else:
            scores.append(len(crit_tokens & out_tokens) / len(crit_tokens))
    return sum(scores) / len(scores)


def _reference_overlap_score(output: str, out_tokens: set[str], reference: str) -> float:
    if output.strip().casefold() == reference.strip().casefold():
        return 1.0
    ref_tokens = _tokenize_for_overlap(reference)
    if not ref_tokens:
        return 0.0
    return len(ref_tokens & out_tokens) / len(ref_tokens)


def _compute_length_penalty(output: str, target_len: int, max_penalty: float) -> float:
    if max_penalty <= 0.0 or target_len <= 0:
        return 0.0
    out_len = len(output.strip())
    if out_len <= target_len:
        return 0.0
    excess_ratio = (out_len - target_len) / float(target_len)
    return min(max_penalty, max_penalty * excess_ratio)


def _blend_components(
    rubric_score: float,
    ref_score: float | None,
    grader_score: float | None,
) -> float:
    if ref_score is not None and grader_score is not None:
        return 0.4 * rubric_score + 0.2 * ref_score + 0.4 * grader_score
    if grader_score is not None:
        return 0.5 * rubric_score + 0.5 * grader_score
    if ref_score is not None:
        return 0.6 * rubric_score + 0.4 * ref_score
    return rubric_score


def _score_single_deterministic(
    req: RulerGroupRequest, cand: RulerCandidate, target_len: int
) -> _CandidateBreakdown:
    out_tokens = _tokenize_for_overlap(cand.output)
    rubric_s = _rubric_overlap_score(cand.output, out_tokens, req.rubric_criteria)
    ref_text = req.reference.strip() if req.reference is not None else ""
    ref_s = _reference_overlap_score(cand.output, out_tokens, ref_text) if ref_text else None
    grader_s: float | None = None
    grader_passed: bool | None = None
    dry_run = False
    warnings: tuple[str, ...] = ()
    if req.grader_spec is not None:
        sample = rft_graders.GraderSample(
            prompt=req.prompt,
            response=cand.output,
            expected=req.reference,
        )
        # 强制禁用 python_sandbox：RULER 评委绝不通过此路径执行用户脚本。
        g_res = rft_graders.evaluate_grader(req.grader_spec, sample, allow_python_sandbox=False)
        grader_s = g_res.score
        grader_passed = g_res.passed
        dry_run = g_res.dry_run
        warnings = tuple(g_res.warnings)
    base = _blend_components(rubric_s, ref_s, grader_s)
    penalty = _compute_length_penalty(cand.output, target_len, req.length_penalty)
    final_score = max(0.0, min(1.0, base - penalty))
    return _CandidateBreakdown(
        score=final_score,
        rubric_score=rubric_s,
        reference_score=ref_s,
        grader_score=grader_s,
        grader_passed=grader_passed,
        length_penalty=penalty,
        dry_run=dry_run,
        warnings=warnings,
    )


def _call_custom_judge(req: RulerGroupRequest, judge_fn: RulerJudgeFn) -> list[_CandidateBreakdown]:
    raw_scores = judge_fn(req.prompt, req.candidates, list(req.rubric_criteria))
    if not isinstance(raw_scores, (list, tuple)) or len(raw_scores) != len(req.candidates):
        raise FtwError(
            f"judge_fn 返回分数数量须等于候选数量（{len(req.candidates)}）",
            code=EXIT_CONFIG,
        )
    items: list[_CandidateBreakdown] = []
    for raw in raw_scores:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise FtwError("judge_fn 返回分数必须为有限非布尔数值", code=EXIT_CONFIG)
        try:
            score = float(raw)
        except OverflowError as exc:
            raise FtwError("judge_fn 返回数值溢出", code=EXIT_CONFIG) from exc
        if not math.isfinite(score):
            raise FtwError("judge_fn 返回分数必须为有限值（拒绝 NaN/Inf）", code=EXIT_CONFIG)
        items.append(
            _CandidateBreakdown(
                score=score,
                rubric_score=None,
                reference_score=None,
                grader_score=None,
                grader_passed=None,
                length_penalty=0.0,
            )
        )
    return items


def _group_advantages(scores: list[float]) -> tuple[float, float, list[float]]:
    count = len(scores)
    try:
        mean = sum(scores) / count
        variance = sum((item - mean) ** 2 for item in scores) / count
        std = math.sqrt(variance)
    except OverflowError as exc:
        raise FtwError("RULER 分数统计计算溢出", code=EXIT_CONFIG) from exc
    if not math.isfinite(mean) or not math.isfinite(std):
        raise FtwError("RULER 分数均值或标准差非有限值", code=EXIT_CONFIG)
    if std < STD_EPS:
        return mean, std, [0.0] * count
    try:
        advantages = [(item - mean) / std for item in scores]
    except OverflowError as exc:
        raise FtwError("RULER 相对优势计算溢出", code=EXIT_CONFIG) from exc
    if not all(math.isfinite(adv) for adv in advantages):
        raise FtwError("RULER 相对优势计算结果包含非有限值", code=EXIT_CONFIG)
    return mean, std, advantages


def _target_length(req: RulerGroupRequest) -> int:
    ref_text = req.reference.strip() if req.reference is not None else ""
    if ref_text:
        return len(ref_text)
    lengths = [len(cand.output.strip()) for cand in req.candidates]
    return int(round(statistics.median(lengths)))


def _format_ruler_results(
    candidates: list[RulerCandidate],
    breakdowns: list[_CandidateBreakdown],
    ranks: list[int],
    advantages: list[float],
) -> list[dict[str, Any]]:
    return [
        {
            "candidate_id": cand.candidate_id,
            "rank": rank,
            "score": item.score,
            "advantage": adv,
            "length_chars": len(cand.output),
            "length_penalty": item.length_penalty,
            "rubric_score": item.rubric_score,
            "reference_score": item.reference_score,
            "grader_score": item.grader_score,
            "grader_passed": item.grader_passed,
        }
        for cand, item, rank, adv in zip(candidates, breakdowns, ranks, advantages, strict=True)
    ]


def score_ruler_group(
    req: RulerGroupRequest,
    *,
    judge_fn: RulerJudgeFn | None = None,
) -> dict[str, Any]:
    """执行 RULER 组内相对评分，返回零均值优势与并列感知竞赛排名。"""
    _ensure_unique_candidate_ids(req.candidates)
    if judge_fn is not None:
        scoring_source = "custom_judge"
        breakdowns = _call_custom_judge(req, judge_fn)
    else:
        scoring_source = "deterministic"
        target_len = _target_length(req)
        breakdowns = [_score_single_deterministic(req, cand, target_len) for cand in req.candidates]
    scores = [item.score for item in breakdowns]
    mean, std, advantages = _group_advantages(scores)
    ranks = [1 + sum(1 for other in scores if other > score) for score in scores]
    winner_ids = [
        cand.candidate_id for cand, rank in zip(req.candidates, ranks, strict=True) if rank == 1
    ]
    warnings = list(dict.fromkeys(msg for item in breakdowns for msg in item.warnings))
    return {
        "prompt_len": len(req.prompt),
        "scoring_source": scoring_source,
        "group_size": len(req.candidates),
        "mean_score": mean,
        "std_score": std,
        "winner_ids": winner_ids,
        "tie_detected": len(winner_ids) > 1,
        "dry_run": any(item.dry_run for item in breakdowns),
        "warnings": warnings,
        "results": _format_ruler_results(req.candidates, breakdowns, ranks, advantages),
    }
