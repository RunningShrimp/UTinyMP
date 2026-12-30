"""外部生产 Trace 多格式对话解析叶模块（由 `trace_import.py` 拆出）。

支持 Langfuse / Phoenix / OpenAI-JSONL / LiteLLM 格式检测与规范化：
- 严格无环：本模块不得反向 import `trace_import.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
"""

from __future__ import annotations

from typing import Any

from ftflow.core.errors import EXIT_PARSE, FtwError

_FORMAT_ORDER = ("phoenix", "litellm", "langfuse", "openai_jsonl")
_ROLE_ALIASES = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
}
_MAX_WARNINGS = 50
_DETECT_SAMPLE_LIMIT = 100


def _append_warning(warnings: list[str], message: str) -> None:
    if len(warnings) < _MAX_WARNINGS:
        warnings.append(message)


def _extract_text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str) and item:
                parts.append(item)
            elif isinstance(item, dict):
                kind = item.get("type", "text")
                text = item.get("text")
                if kind == "text" and isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _normalize_role(raw_role: Any) -> str | None:
    if not isinstance(raw_role, str):
        return None
    return _ROLE_ALIASES.get(raw_role.strip().lower())


def _normalize_messages(raw_messages: Any) -> tuple[list[dict[str, str]] | None, str | None]:
    if not isinstance(raw_messages, list):
        return None, "messages 不是数组"
    cleaned: list[dict[str, str]] = []
    roles: set[str] = set()
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = _normalize_role(item.get("role"))
        if role is None:
            continue
        content = _extract_text_content(item.get("content"))
        if "\x00" in content:
            return None, "消息包含空字节"
        if not content.strip():
            continue
        roles.add(role)
        cleaned.append({"role": role, "content": content})
    if "user" not in roles or "assistant" not in roles:
        return None, "缺少非空的 user 或 assistant 消息"
    return cleaned, None


def _response_choice_message(resp: Any) -> dict[str, Any] | None:
    if isinstance(resp, str) and resp.strip():
        return {"role": "assistant", "content": resp}
    if not isinstance(resp, dict):
        return None
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    return message if isinstance(message, dict) else None


def _parse_openai_record(record: dict[str, Any]) -> tuple[list[list[dict[str, str]]], str | None]:
    raw_msgs: list[Any] = []
    if isinstance(record.get("messages"), list):
        raw_msgs = list(record["messages"])
    elif isinstance(record.get("request"), dict) and isinstance(
        record["request"].get("messages"), list
    ):
        raw_msgs = list(record["request"]["messages"])
    else:
        return [], "缺少 messages 或 request.messages"
    resp_msg = _response_choice_message(record.get("response"))
    if resp_msg is not None:
        raw_msgs.append(resp_msg)
    normalized, err = _normalize_messages(raw_msgs)
    return ([normalized], None) if normalized is not None else ([], err)


def _extract_langfuse_input(inp: Any) -> list[Any]:
    if isinstance(inp, list):
        return list(inp)
    if isinstance(inp, str):
        return [{"role": "user", "content": inp}]
    if isinstance(inp, dict):
        for list_key in ("messages", "prompt"):
            if isinstance(inp.get(list_key), list):
                return list(inp[list_key])
        for text_key in ("prompt", "text", "content"):
            if isinstance(inp.get(text_key), str):
                role = inp.get("role") if text_key == "content" else "user"
                return [{"role": role or "user", "content": inp[text_key]}]
    return []


def _extract_langfuse_output(out: Any) -> list[Any]:
    if isinstance(out, str):
        return [{"role": "assistant", "content": out}]
    if isinstance(out, list):
        if out and all(isinstance(item, dict) and "role" in item for item in out):
            return list(out)
        text = _extract_text_content(out)
        return [{"role": "assistant", "content": text}] if text else []
    if isinstance(out, dict):
        choice_msg = _response_choice_message(out)
        if choice_msg is not None:
            return [choice_msg]
        if "content" in out:
            return [{"role": out.get("role") or "assistant", "content": out["content"]}]
        for text_key in ("text", "output"):
            if isinstance(out.get(text_key), str):
                return [{"role": "assistant", "content": out[text_key]}]
    return []


def _parse_langfuse_pair(inp: Any, out: Any) -> tuple[list[dict[str, str]] | None, str | None]:
    raw_msgs = [*_extract_langfuse_input(inp), *_extract_langfuse_output(out)]
    if not raw_msgs:
        return None, "Langfuse input/output 无法提取对话"
    return _normalize_messages(raw_msgs)


def _parse_langfuse_record(record: dict[str, Any]) -> tuple[list[list[dict[str, str]]], str | None]:
    conversations: list[list[dict[str, str]]] = []
    last_err: str | None = None
    observations = record.get("observations")
    if isinstance(observations, list):
        for obs in observations:
            if not isinstance(obs, dict):
                continue
            if str(obs.get("type", "")).upper() != "GENERATION":
                continue
            conv, err = _parse_langfuse_pair(obs.get("input"), obs.get("output"))
            if conv is not None:
                conversations.append(conv)
            elif err:
                last_err = err
    if conversations:
        return conversations, None
    if "input" in record or "output" in record:
        conv, err = _parse_langfuse_pair(record.get("input"), record.get("output"))
        return ([conv], None) if conv is not None else ([], err)
    return [], last_err or "缺少 GENERATION observation 或顶层 input/output"


def _collect_phoenix_flat(attrs: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    buckets: dict[int, dict[str, Any]] = {}
    for key, value in attrs.items():
        if not isinstance(key, str) or not key.startswith(prefix):
            continue
        parts = key[len(prefix) :].split(".")
        if len(parts) != 3 or parts[1] != "message" or parts[2] not in {"role", "content"}:
            continue
        idx_str, _, field_name = parts
        if not (idx_str.isascii() and idx_str.isdigit()):
            continue
        buckets.setdefault(int(idx_str), {})[field_name] = value
    return [buckets[idx] for idx in sorted(buckets)]


def _unwrap_phoenix_nested(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        nested = item.get("message")
        if isinstance(nested, dict) and "role" not in item:
            out.append(nested)
        else:
            out.append(item)
    return out


def _parse_phoenix_record(record: dict[str, Any]) -> tuple[list[list[dict[str, str]]], str | None]:
    attrs = record.get("attributes")
    if not isinstance(attrs, dict):
        return [], "Phoenix span 缺少 attributes 对象"
    raw_msgs = [
        *_collect_phoenix_flat(attrs, "llm.input_messages."),
        *_collect_phoenix_flat(attrs, "llm.output_messages."),
    ]
    if not raw_msgs and isinstance(attrs.get("llm"), dict):
        llm = attrs["llm"]
        raw_msgs = [
            *_unwrap_phoenix_nested(llm.get("input_messages")),
            *_unwrap_phoenix_nested(llm.get("output_messages")),
        ]
    if not raw_msgs:
        return [], "Phoenix span 缺少 llm.input_messages / llm.output_messages"
    normalized, err = _normalize_messages(raw_msgs)
    return ([normalized], None) if normalized is not None else ([], err)


def _parse_litellm_record(record: dict[str, Any]) -> tuple[list[list[dict[str, str]]], str | None]:
    raw_msgs: list[Any] = []
    if isinstance(record.get("messages"), list):
        raw_msgs = list(record["messages"])
    elif isinstance(record.get("request_kwargs"), dict) and isinstance(
        record["request_kwargs"].get("messages"), list
    ):
        raw_msgs = list(record["request_kwargs"]["messages"])
    else:
        return [], "LiteLLM 日志缺少 messages 或 request_kwargs.messages"
    resp_msg = _response_choice_message(record.get("response"))
    if resp_msg is None:
        resp_msg = _response_choice_message(record.get("completion_response"))
    if resp_msg is not None:
        raw_msgs.append(resp_msg)
    normalized, err = _normalize_messages(raw_msgs)
    return ([normalized], None) if normalized is not None else ([], err)


def _is_phoenix_record(record: dict[str, Any]) -> bool:
    attrs = record.get("attributes")
    if not isinstance(attrs, dict):
        return False
    if any(
        isinstance(key, str)
        and key.startswith(("llm.input_messages.", "llm.output_messages."))
        for key in attrs
    ):
        return True
    llm = attrs.get("llm")
    return isinstance(llm, dict) and ("input_messages" in llm or "output_messages" in llm)


def _detect_record_format(record: dict[str, Any]) -> str | None:
    if _is_phoenix_record(record):
        return "phoenix"
    if (
        isinstance(record.get("request_kwargs"), dict)
        or "completion_response" in record
        or "call_type" in record
        or "litellm_call_id" in record
        or "proxy_server_request" in record
    ):
        return "litellm"
    if isinstance(record.get("observations"), list):
        return "langfuse"
    if ("input" in record and "output" in record) and not (
        "messages" in record or "request" in record
    ):
        return "langfuse"
    if isinstance(record.get("messages"), list) or (
        isinstance(record.get("request"), dict)
        and isinstance(record["request"].get("messages"), list)
    ):
        return "openai_jsonl"
    return None


def _detect_batch_format(records: list[Any]) -> str:
    counts: dict[str, int] = dict.fromkeys(_FORMAT_ORDER, 0)
    inspected = 0
    for rec in records:
        if not isinstance(rec, dict):
            continue
        inspected += 1
        fmt = _detect_record_format(rec)
        if fmt is not None:
            counts[fmt] += 1
        if inspected >= _DETECT_SAMPLE_LIMIT:
            break
    best_fmt = max(_FORMAT_ORDER, key=lambda key: counts[key])
    return best_fmt if counts[best_fmt] > 0 else "unknown"


def _dispatch_record(
    record: dict[str, Any], fmt: str
) -> tuple[list[list[dict[str, str]]], str | None]:
    if fmt == "phoenix":
        return _parse_phoenix_record(record)
    if fmt == "litellm":
        return _parse_litellm_record(record)
    if fmt == "langfuse":
        return _parse_langfuse_record(record)
    if fmt == "openai_jsonl":
        return _parse_openai_record(record)
    return [], "无法识别 trace 格式"


def _extract_conversations(
    records: list[Any],
    requested_format: str,
    warnings: list[str],
    *,
    max_rows: int,
) -> tuple[str, list[list[dict[str, str]]], int]:
    batch_fmt = (
        _detect_batch_format(records) if requested_format == "auto" else requested_format
    )
    conversations: list[list[dict[str, str]]] = []
    skipped = 0
    for idx, rec in enumerate(records, 1):
        if not isinstance(rec, dict):
            skipped += 1
            _append_warning(warnings, f"第 {idx} 条记录不是 JSON 对象，已跳过")
            continue
        rec_fmt = (
            _detect_record_format(rec) or batch_fmt
            if requested_format == "auto"
            else requested_format
        )
        extracted, err = _dispatch_record(rec, rec_fmt)
        if not extracted:
            skipped += 1
            _append_warning(warnings, f"第 {idx} 条记录已跳过：{err or '无有效对话'}")
            continue
        if len(conversations) + len(extracted) > max_rows:
            raise FtwError(f"Trace 对话数超过上限（{max_rows}）", code=EXIT_PARSE)
        conversations.extend(extracted)
    return batch_fmt, conversations, skipped
