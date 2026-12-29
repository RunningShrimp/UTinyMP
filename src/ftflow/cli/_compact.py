"""CLI 紧凑 JSON 信封压缩器（纯标准库）：将 --compact 输出严格限制在 4 KB 以内。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

# Coding Agent 低 token 消费预算（UTF-8 字节上限）。
COMPACT_JSON_MAX_BYTES = 4096

_ELLIPSIS = "…"
_PRESERVED_KEYS = frozenset({"ok", "code", "truncated", "original_bytes"})
_DROP_ORDER = ("original_bytes", "truncated", "code", "ok")
_MIN_JSON_BYTES = 2
_DEFAULT_MAX_DEPTH = 64


@dataclass(frozen=True)
class _CompactPolicy:
    """单轮压缩参数：依次收紧字符串长度、列表项数与嵌套深度。"""

    max_str: int
    max_items: int
    max_depth: int | None


_PASS_1 = _CompactPolicy(max_str=240, max_items=12, max_depth=None)
_PASS_2 = _CompactPolicy(max_str=96, max_items=5, max_depth=3)


def compact_json_dumps(envelope: dict[str, Any]) -> str:
    """以无多余空白的 UTF-8 紧凑格式序列化信封。"""
    return json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))


def _utf8_size(envelope: dict[str, Any]) -> int:
    return len(compact_json_dumps(envelope).encode("utf-8"))


def _truncate_str(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    if limit <= 1:
        return _ELLIPSIS
    return f"{value[: limit - 1]}{_ELLIPSIS}"


def _compact_value(value: Any, policy: _CompactPolicy, depth: int) -> Any:
    """按给定策略递归裁剪任意 JSON 值，避免原地修改调用方对象。"""
    if isinstance(value, str):
        return _truncate_str(value, policy.max_str)
    if isinstance(value, (dict, list, tuple)):
        effective_depth = _DEFAULT_MAX_DEPTH if policy.max_depth is None else policy.max_depth
        if value and depth >= effective_depth:
            return {"_omitted_depth": True}
        if isinstance(value, dict):
            return {
                key: _compact_value(item, policy, depth + 1)
                for key, item in value.items()
            }
        items = [
            _compact_value(item, policy, depth + 1)
            for item in value[: policy.max_items]
        ]
        omitted = len(value) - policy.max_items
        if omitted > 0:
            items.append({"_omitted": omitted})
        return items
    return value


def _summarize_data(data: Any) -> dict[str, Any]:
    """Pass 3：把仍超预算的 data 折叠成轻量摘要。"""
    if isinstance(data, dict):
        return {"_summary": f"dict({len(data)} keys)", "_omitted": True}
    if isinstance(data, (list, tuple)):
        return {"_summary": f"{type(data).__name__}({len(data)} items)", "_omitted": True}
    if isinstance(data, str):
        return {"_summary": f"str({len(data)} chars)", "_omitted": True}
    return {"_summary": type(data).__name__, "_omitted": True}


def _fit_str_field(payload: dict[str, Any], key: str, max_bytes: int) -> bool:
    """按 JSON 序列化后的真实 UTF-8 字节数二分截断字符串字段，绝不切坏多字节字符。"""
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        return _utf8_size(payload) <= max_bytes
    empty_payload = {**payload, key: ""}
    if _utf8_size(empty_payload) > max_bytes:
        payload[key] = ""
        return False
    ellipsis_payload = {**payload, key: _ELLIPSIS}
    if _utf8_size(ellipsis_payload) > max_bytes:
        payload[key] = ""
        return True
    lo = 0
    hi = len(value)
    best = _ELLIPSIS
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = f"{value[:mid]}{_ELLIPSIS}" if mid < len(value) else value
        if _utf8_size({**payload, key: candidate}) <= max_bytes:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    payload[key] = best
    return True


def _shrink_text_fields(payload: dict[str, Any], max_bytes: int) -> None:
    """先保住短字段或均分预算，再按真实 JSON UTF-8 字节数截断超长文本。"""
    if _utf8_size(payload) <= max_bytes:
        return
    text_keys = [key for key in ("message", "hint") if isinstance(payload.get(key), str)]
    if not text_keys:
        return
    ordered = sorted(
        text_keys,
        key=lambda key: len(json.dumps(payload[key], ensure_ascii=False).encode("utf-8")),
        reverse=True,
    )
    if len(ordered) == 2:
        longer, shorter = ordered
        overhead = _utf8_size({**payload, longer: "", shorter: ""})
        avail = max(0, max_bytes - overhead)
        shorter_bytes = len(json.dumps(payload[shorter], ensure_ascii=False).encode("utf-8")) - 2
        if shorter_bytes > avail // 2:
            saved_longer = payload[longer]
            payload[longer] = ""
            if not _fit_str_field(payload, shorter, overhead + avail // 2):
                payload[shorter] = ""
            payload[longer] = saved_longer
    for key in ordered:
        _fit_str_field(payload, key, max_bytes)
        if _utf8_size(payload) <= max_bytes:
            return


def _enforce_hard_cap(payload: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    """Pass 3 后仍超限时截断 message/hint，极端小预算下保留核心元数据键。"""
    result = dict(payload)
    _shrink_text_fields(result, max_bytes)
    if _utf8_size(result) <= max_bytes:
        return result
    if result.get("hint"):
        result["hint"] = None
        _shrink_text_fields(result, max_bytes)
        if _utf8_size(result) <= max_bytes:
            return result
    if "data" in result and result["data"] is not None:
        result["data"] = None
        if _utf8_size(result) <= max_bytes:
            return result
    minimal = {key: result[key] for key in result if key in _PRESERVED_KEYS}
    for key in _DROP_ORDER:
        if _utf8_size(minimal) <= max_bytes:
            return minimal
        minimal.pop(key, None)
    return minimal


def compact_envelope(
    envelope: dict[str, Any], *, max_bytes: int = COMPACT_JSON_MAX_BYTES
) -> dict[str, Any]:
    """压缩 JSON 信封至 max_bytes UTF-8 字节以内；未超限时原样返回。"""
    if max_bytes < _MIN_JSON_BYTES:
        raise ValueError("max_bytes 必须 >= 2")
    raw_bytes = _utf8_size(envelope)
    if raw_bytes <= max_bytes:
        return envelope
    base = {**envelope, "truncated": True, "original_bytes": raw_bytes}
    raw_data = envelope.get("data")
    for policy in (_PASS_1, _PASS_2):
        candidate = {**base, "data": _compact_value(raw_data, policy, 0)}
        if _utf8_size(candidate) <= max_bytes:
            return candidate
    summarized = {**base, "data": _summarize_data(raw_data)}
    if _utf8_size(summarized) <= max_bytes:
        return summarized
    return _enforce_hard_cap(summarized, max_bytes)
