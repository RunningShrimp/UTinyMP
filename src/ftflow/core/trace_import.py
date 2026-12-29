"""外部生产 Trace 导入器：Langfuse / Phoenix / OpenAI-JSONL / LiteLLM 解析、脱敏与 R2 防泄漏落盘。

安全边界：
- 严格校验原始载荷体积 <= MAX_TRACE_BYTES、UTF-8 编码、记录数 <= MAX_TRACE_ROWS；
- 迭代式词法扫描校验 JSON 嵌套深度 <= MAX_TRACE_DEPTH，杜绝深嵌套 RecursionError；
- 全线性非回溯 PII 扫描（Email / 中国大陆手机号 / 18 位身份证 / Luhn 校验银行卡 / API 密钥）；
- detect 模式下发现 [SECRET] 密钥在预览阶段不回显原文，
  导入阶段 fail-closed 拒写（EXIT_QUALITY_GATE）；
- 导入前持工程锁与编辑锁、拒符号链接链、过滤冻结 test.jsonl 重叠（R2）并留存不可变 vNNN 快照。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftflow.core import (
    audit,
    data_workbench,
    importer,
    jobs,
    locks,
    paths,
    runner,
    workspace,
)
from ftflow.core.errors import (
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_PARSE,
    EXIT_QUALITY_GATE,
    FtwError,
)

MAX_TRACE_BYTES = 20 * 1024 * 1024
MAX_TEST_SPLIT_BYTES = 50 * 1024 * 1024
MAX_TRACE_ROWS = 20_000
MAX_TRACE_DEPTH = 32
MAX_PREVIEW_ROWS = 30
REPEATED_SYSTEM_RATIO = 0.5
SUPPORTED_FORMATS = frozenset({"auto", "langfuse", "phoenix", "openai_jsonl", "litellm"})
STRIP_MODES = frozenset({"none", "repeated", "all"})
PII_MODES = frozenset({"detect", "redact", "reject"})

_FORMAT_ORDER = ("phoenix", "litellm", "langfuse", "openai_jsonl")
_WRAPPER_KEYS = ("data", "traces", "spans")
_ROLE_ALIASES = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
}
_MAX_WARNINGS = 50
_DETECT_SAMPLE_LIMIT = 100
_EMAIL_LOCAL_MAX = 64
_EMAIL_DOMAIN_MAX = 253
_EMAIL_TLD_MIN = 2
_EMAIL_TLD_MAX = 24
_EMAIL_LOCAL_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._%+-"
)
_EMAIL_DOMAIN_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-"
)
_EMAIL_LABEL_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
)

# 无嵌套量词、带固定前缀或严格边界，避免回溯 ReDoS。
_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-[A-Za-z0-9_-]{16,}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|hf_[A-Za-z0-9]{16,}"
    r"|AKIA[0-9A-Z]{16}(?![0-9A-Z])"
    r"|Bearer [A-Za-z0-9._-]{16,}"
    r")"
)
_CN_ID_RE = re.compile(r"(?<![A-Za-z0-9])\d{17}[\dXx](?![A-Za-z0-9])")
_CARD_RE = re.compile(r"(?<!\d)\d{13,19}(?!\d)")
_CN_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_JSONL_LINE_SPLIT_RE = re.compile(r"\r\n|\n|\r")


class TraceTooLargeError(FtwError):
    """trace 载荷超过 MAX_TRACE_BYTES 上限（API 层映射为 HTTP 413）。"""


@dataclass(frozen=True)
class TraceImportOptions:
    """外部生产 trace 解析与导入参数。"""

    format: str = "auto"
    strip_system_prompt: str = "repeated"
    pii_mode: str = "redact"
    rebuild: bool = False
    actor: str = "web"


@dataclass(frozen=True)
class _ParsedTraceBatch:
    summary: dict[str, Any]
    rows: list[dict[str, Any]]


@dataclass
class _PiiState:
    counts: dict[str, int]
    redacted_count: int = 0
    rejected_count: int = 0
    secret_detected: bool = False
    blocked_by_secret: bool = False


def _validate_options(options: TraceImportOptions) -> TraceImportOptions:
    if options.format not in SUPPORTED_FORMATS:
        raise FtwError(f"不支持的 trace 格式：{options.format!r}", code=EXIT_PARSE)
    if options.strip_system_prompt not in STRIP_MODES:
        raise FtwError(
            f"不支持的 strip_system_prompt 模式：{options.strip_system_prompt!r}",
            code=EXIT_PARSE,
        )
    if options.pii_mode not in PII_MODES:
        raise FtwError(f"不支持的 pii_mode：{options.pii_mode!r}", code=EXIT_PARSE)
    if not isinstance(options.rebuild, bool):
        raise FtwError("rebuild 必须是布尔值", code=EXIT_PARSE)
    if not isinstance(options.actor, str) or not options.actor.strip():
        raise FtwError("actor 必须是非空字符串", code=EXIT_PARSE)
    return options


def _append_warning(warnings: list[str], message: str) -> None:
    if len(warnings) < _MAX_WARNINGS:
        warnings.append(message)


def check_json_depth(text: str, max_depth: int = MAX_TRACE_DEPTH) -> None:
    """迭代式词法扫描校验 JSON 嵌套深度，杜绝深嵌套触发 RecursionError。"""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise FtwError(
                    f"JSON 嵌套深度超过上限（{max_depth}）",
                    code=EXIT_PARSE,
                    hint="请扁平化或拆分异常嵌套的 trace 数据",
                )
        elif ch in "}]" and depth > 0:
            depth -= 1


def _assert_obj_depth(root: Any, max_depth: int = MAX_TRACE_DEPTH) -> None:
    """迭代栈复核已解析 Python 对象的最大容器嵌套深度。"""
    stack: list[tuple[Any, int]] = [(root, 1 if isinstance(root, (dict, list)) else 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise FtwError(f"JSON 嵌套深度超过上限（{max_depth}）", code=EXIT_PARSE)
        if isinstance(node, dict):
            for child in node.values():
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))
        elif isinstance(node, list):
            for child in node:
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))


def _loads_bounded(text: str) -> Any:
    check_json_depth(text, MAX_TRACE_DEPTH)
    try:
        parsed = json.loads(text)
    except RecursionError as exc:
        raise FtwError(f"JSON 嵌套深度超过上限（{MAX_TRACE_DEPTH}）", code=EXIT_PARSE) from exc
    _assert_obj_depth(parsed, MAX_TRACE_DEPTH)
    return parsed


def _looks_like_single_record(obj: dict[str, Any]) -> bool:
    return any(
        key in obj
        for key in ("messages", "observations", "attributes", "request", "request_kwargs")
    ) or ("input" in obj and "output" in obj)


def _unwrap_single_json(parsed: Any) -> list[Any]:
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        if not _looks_like_single_record(parsed):
            for key in _WRAPPER_KEYS:
                inner = parsed.get(key)
                if isinstance(inner, list):
                    return inner
        return [parsed]
    raise FtwError("Trace JSON 顶层必须是对象或数组", code=EXIT_PARSE)


def _parse_jsonl_lines(lines: list[str]) -> tuple[list[Any], int, list[str]]:
    if len(lines) > MAX_TRACE_ROWS:
        raise FtwError(f"Trace 记录数超过上限（{MAX_TRACE_ROWS}）", code=EXIT_PARSE)
    records: list[Any] = []
    skipped = 0
    warnings: list[str] = []
    for idx, line in enumerate(lines, 1):
        check_json_depth(line, MAX_TRACE_DEPTH)
        try:
            parsed = json.loads(line)
        except RecursionError as exc:
            raise FtwError(f"JSON 嵌套深度超过上限（{MAX_TRACE_DEPTH}）", code=EXIT_PARSE) from exc
        except json.JSONDecodeError as exc:
            skipped += 1
            _append_warning(warnings, f"第 {idx} 行 JSON 解析失败：{exc.msg}")
            continue
        _assert_obj_depth(parsed, MAX_TRACE_DEPTH)
        records.append(parsed)
    return records, skipped, warnings


def _first_line_is_standalone_object(first_line: str) -> bool:
    if not first_line.startswith("{"):
        return False
    check_json_depth(first_line, MAX_TRACE_DEPTH)
    try:
        parsed = json.loads(first_line)
    except (json.JSONDecodeError, RecursionError):
        return False
    return isinstance(parsed, dict)


def _decode_and_load_records(raw_bytes: bytes) -> tuple[list[Any], int, int, list[str]]:
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise FtwError("Trace 数据必须是字节序列", code=EXIT_PARSE)
    raw = bytes(raw_bytes)
    if len(raw) > MAX_TRACE_BYTES:
        raise TraceTooLargeError(
            f"Trace 数据超过大小上限（{MAX_TRACE_BYTES} 字节）",
            code=EXIT_PARSE,
            hint="请拆分 trace 文件后重试",
        )
    try:
        text = raw.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise FtwError(f"Trace 不是有效的 UTF-8 文本：{exc}", code=EXIT_PARSE) from exc
    stripped = text.strip()
    if not stripped:
        raise FtwError("Trace 内容为空", code=EXIT_PARSE)
    # 仅按 ASCII 行结束符切分，避免误拆 RFC 8259 合法的 \u2028/\u2029/\x85 字符。
    lines = [line.strip() for line in _JSONL_LINE_SPLIT_RE.split(stripped) if line.strip()]
    if len(lines) > 1 and _first_line_is_standalone_object(lines[0]):
        records, skipped, warnings = _parse_jsonl_lines(lines)
        return records, len(lines), skipped, warnings
    try:
        parsed = _loads_bounded(stripped)
    except json.JSONDecodeError as exc:
        if len(lines) > 1:
            records, skipped, warnings = _parse_jsonl_lines(lines)
            return records, len(lines), skipped, warnings
        raise FtwError(f"Trace JSON 解析失败：{exc.msg}", code=EXIT_PARSE) from exc
    records = _unwrap_single_json(parsed)
    if len(records) > MAX_TRACE_ROWS:
        raise FtwError(f"Trace 记录数超过上限（{MAX_TRACE_ROWS}）", code=EXIT_PARSE)
    return records, len(records), 0, []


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
    records: list[Any], requested_format: str, warnings: list[str]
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
        if len(conversations) + len(extracted) > MAX_TRACE_ROWS:
            raise FtwError(f"Trace 对话数超过上限（{MAX_TRACE_ROWS}）", code=EXIT_PARSE)
        conversations.extend(extracted)
    return batch_fmt, conversations, skipped


def _system_hash(content: str) -> str:
    normalized = " ".join(content.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _repeated_system_hashes(conversations: list[list[dict[str, str]]]) -> set[str]:
    if len(conversations) < 2:
        return set()
    freq: dict[str, int] = {}
    for conv in conversations:
        seen = {_system_hash(msg["content"]) for msg in conv if msg["role"] == "system"}
        for digest in seen:
            freq[digest] = freq.get(digest, 0) + 1
    threshold = REPEATED_SYSTEM_RATIO * len(conversations)
    return {digest for digest, count in freq.items() if count >= threshold}


def _strip_system_prompts(
    conversations: list[list[dict[str, str]]], mode: str
) -> tuple[list[list[dict[str, str]]], int]:
    if mode == "none" or not conversations:
        return conversations, 0
    repeated = _repeated_system_hashes(conversations) if mode == "repeated" else set()
    stripped_count = 0
    result: list[list[dict[str, str]]] = []
    for conv in conversations:
        kept: list[dict[str, str]] = []
        for msg in conv:
            if msg["role"] == "system" and (
                mode == "all" or _system_hash(msg["content"]) in repeated
            ):
                stripped_count += 1
                continue
            kept.append(msg)
        result.append(kept)
    return result, stripped_count


def _luhn_valid(digits: str) -> bool:
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        val = ord(ch) - 48
        if idx % 2 == parity:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _valid_email_domain(domain: str) -> bool:
    if not domain or len(domain) > _EMAIL_DOMAIN_MAX or "." not in domain:
        return False
    labels = domain.split(".")
    tld = labels[-1]
    if not (_EMAIL_TLD_MIN <= len(tld) <= _EMAIL_TLD_MAX and tld.isascii() and tld.isalpha()):
        return False
    for label in labels:
        if not label or label[0] == "-" or label[-1] == "-":
            return False
        if any(ch not in _EMAIL_LABEL_CHARS for ch in label):
            return False
    return True


def _scan_and_replace_emails(text: str) -> tuple[str, int]:
    """严格线性 O(n) 扫描邮箱，彻底规避正则回溯。"""
    if "@" not in text:
        return text, 0
    out: list[str] = []
    cursor = 0
    count = 0
    length = len(text)
    search_pos = 0
    while (at_pos := text.find("@", search_pos)) != -1:
        left = at_pos
        while (
            left > cursor
            and at_pos - left < _EMAIL_LOCAL_MAX
            and text[left - 1] in _EMAIL_LOCAL_CHARS
        ):
            left -= 1
        right = at_pos + 1
        while (
            right < length
            and right - (at_pos + 1) < _EMAIL_DOMAIN_MAX
            and text[right] in _EMAIL_DOMAIN_CHARS
        ):
            right += 1
        # 剔除句末常见英文句点（如 "email a@b.com."），避免漏判或误吞。
        domain = text[at_pos + 1 : right].rstrip(".")
        end = at_pos + 1 + len(domain)
        boundary_ok = (left == 0 or text[left - 1] not in _EMAIL_LOCAL_CHARS) and (
            end == length or text[end] not in _EMAIL_LABEL_CHARS
        )
        if left < at_pos and boundary_ok and _valid_email_domain(domain):
            out.append(text[cursor:left])
            out.append("[EMAIL]")
            cursor = end
            search_pos = end
            count += 1
            continue
        search_pos = at_pos + 1
    if count == 0:
        return text, 0
    out.append(text[cursor:])
    return "".join(out), count


def _replace_luhn_cards(text: str) -> tuple[str, int]:
    hits = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal hits
        token = match.group(0)
        if _luhn_valid(token):
            hits += 1
            return "[CARD]"
        return token

    return _CARD_RE.sub(_sub, text), hits


def _scan_text_pii(text: str) -> tuple[str, dict[str, int]]:
    hits: dict[str, int] = {}
    cleaned, secret_n = _SECRET_RE.subn("[SECRET]", text)
    if secret_n:
        hits["SECRET"] = secret_n
    cleaned, email_n = _scan_and_replace_emails(cleaned)
    if email_n:
        hits["EMAIL"] = email_n
    cleaned, cn_id_n = _CN_ID_RE.subn("[CN_ID]", cleaned)
    if cn_id_n:
        hits["CN_ID"] = cn_id_n
    cleaned, card_n = _replace_luhn_cards(cleaned)
    if card_n:
        hits["CARD"] = card_n
    cleaned, phone_n = _CN_PHONE_RE.subn("[CN_PHONE]", cleaned)
    if phone_n:
        hits["CN_PHONE"] = phone_n
    return cleaned, hits


def _apply_pii_to_conversation(
    conv: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    redacted_msgs: list[dict[str, str]] = []
    conv_hits: dict[str, int] = {}
    for msg in conv:
        redacted_text, msg_hits = _scan_text_pii(msg["content"])
        for cat, count in msg_hits.items():
            conv_hits[cat] = conv_hits.get(cat, 0) + count
        redacted_msgs.append({"role": msg["role"], "content": redacted_text})
    return redacted_msgs, conv_hits


def _filter_pii(
    conversations: list[list[dict[str, str]]], mode: str, warnings: list[str]
) -> tuple[list[dict[str, Any]], _PiiState]:
    state = _PiiState(counts={})
    rows: list[dict[str, Any]] = []
    for idx, conv in enumerate(conversations, 1):
        redacted_conv, hits = _apply_pii_to_conversation(conv)
        for cat, count in hits.items():
            state.counts[cat] = state.counts.get(cat, 0) + count
        has_secret = hits.get("SECRET", 0) > 0
        if has_secret:
            state.secret_detected = True
        if mode == "redact":
            state.redacted_count += sum(hits.values())
            rows.append({"messages": redacted_conv})
            continue
        if mode == "reject":
            if hits:
                state.rejected_count += 1
                tags = ", ".join(sorted(hits))
                _append_warning(warnings, f"第 {idx} 条对话含 PII（{tags}），已拒绝")
                continue
            rows.append({"messages": conv})
            continue
        if has_secret:
            state.blocked_by_secret = True
            state.rejected_count += 1
            _append_warning(
                warnings,
                f"第 {idx} 条对话检测到 [SECRET] 密钥，"
                "detect 模式下导入将被阻断（EXIT_QUALITY_GATE）",
            )
            continue
        if hits:
            tags = ", ".join(sorted(hits))
            _append_warning(warnings, f"第 {idx} 条对话检测到 PII（{tags}）")
        rows.append({"messages": conv})
    return rows, state


def _process_traces(raw_bytes: bytes, options: TraceImportOptions) -> _ParsedTraceBatch:
    opts = _validate_options(options)
    records, total_lines, parse_skipped, warnings = _decode_and_load_records(raw_bytes)
    format_detected, conversations, extract_skipped = _extract_conversations(
        records, opts.format, warnings
    )
    stripped_convs, stripped_system_count = _strip_system_prompts(
        conversations, opts.strip_system_prompt
    )
    rows, pii = _filter_pii(stripped_convs, opts.pii_mode, warnings)
    summary: dict[str, Any] = {
        "format_detected": format_detected,
        "total_lines": total_lines,
        "parsed_count": len(rows),
        "skipped_count": parse_skipped + extract_skipped,
        "stripped_system_count": stripped_system_count,
        "pii_counts": pii.counts,
        "redacted_pii_count": pii.redacted_count,
        "rejected_pii_count": pii.rejected_count,
        "secret_detected": pii.secret_detected,
        "blocked_by_secret": pii.blocked_by_secret,
        "warnings": warnings,
        "preview_rows": rows[:MAX_PREVIEW_ROWS],
    }
    return _ParsedTraceBatch(summary=summary, rows=rows)


def parse_traces(
    raw_bytes: bytes, *, options: TraceImportOptions | None = None
) -> dict[str, Any]:
    """零写入预览解析外部生产 trace，返回统计、脱敏/检测报告与前 30 条预览样本。"""
    batch = _process_traces(raw_bytes, options or TraceImportOptions())
    return batch.summary


def _project_path(root: Path, name: str) -> Path:
    workspace.validate_project_name(name)
    project_dir = root / "projects" / name
    paths.assert_no_symlink_chain(project_dir, root)
    manifest = project_dir / importer.PROJECT_YAML
    paths.assert_no_symlink_chain(manifest, root)
    if not project_dir.is_dir() or not manifest.is_file():
        raise FtwError(f"工程不存在：{name}", code=EXIT_CONFIG)
    return project_dir


def _ensure_can_import(root: Path, name: str, *, allow_serve: bool) -> None:
    active = jobs.active_project_jobs(root, name)
    blocking = (
        [job for job in active if job.kind != runner.KIND_SERVE] if allow_serve else active
    )
    if blocking:
        ids = ", ".join(job.id for job in blocking[:5])
        raise FtwError(
            f"工程 {name} 存在活跃任务（{ids}），暂不能导入 trace",
            code=EXIT_CONCURRENT,
            hint="请等待当前任务结束或先停止任务（R1/R6）",
        )


def _read_bounded_test_text(test_path: Path) -> str:
    with test_path.open("rb") as handle:
        raw = handle.read(MAX_TEST_SPLIT_BYTES + 1)
    if len(raw) > MAX_TEST_SPLIT_BYTES:
        raise FtwError(
            f"冻结测试集 test.jsonl 超过大小上限（{MAX_TEST_SPLIT_BYTES} 字节）",
            code=EXIT_PARSE,
            hint="请拆分或精简测试集后再导入 trace",
        )
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise FtwError(f"冻结测试集 test.jsonl UTF-8 解码失败：{exc}", code=EXIT_PARSE) from exc


def _load_test_split_indices(test_path: Path) -> tuple[audit.PromptIndex | None, set[str]]:
    prompts: list[audit.Prompt] = []
    answer_set: set[str] = set()
    content = _read_bounded_test_text(test_path)
    for line_no, line in enumerate(_JSONL_LINE_SPLIT_RE.split(content), 1):
        text = line.strip()
        if not text:
            continue
        check_json_depth(text, MAX_TRACE_DEPTH)
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise FtwError(
                f"冻结测试集 test.jsonl 第 {line_no} 行 JSON 解析失败：{exc}",
                code=EXIT_PARSE,
            ) from exc
        if not isinstance(parsed, dict):
            raise FtwError(
                f"冻结测试集 test.jsonl 第 {line_no} 行必须是 JSON 对象",
                code=EXIT_PARSE,
            )
        prompts.append(audit.build_prompt(parsed))
        norm_ans = audit.normalize_text(audit.answer_of(parsed))
        if len(norm_ans) >= audit.ANSWER_MIN_CHARS:
            answer_set.add(norm_ans)
    return (audit.PromptIndex(prompts) if prompts else None), answer_set


def _filter_against_test_split(
    project_dir: Path, root: Path, rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    validated_dir = project_dir / audit.VALIDATED_DIR
    test_path = validated_dir / "test.jsonl"
    paths.assert_no_symlink_chain(validated_dir, root)
    paths.assert_no_symlink_chain(test_path, root)
    if not test_path.is_file():
        return rows, 0
    test_index, test_answers = _load_test_split_indices(test_path)
    if test_index is None and not test_answers:
        return rows, 0
    kept: list[dict[str, Any]] = []
    filtered = 0
    for row in rows:
        prompt_hit = (
            test_index is not None and test_index.match(audit.build_prompt(row)) is not None
        )
        norm_ans = audit.normalize_text(audit.answer_of(row))
        answer_hit = len(norm_ans) >= audit.ANSWER_MIN_CHARS and norm_ans in test_answers
        if prompt_hit or answer_hit:
            filtered += 1
            continue
        kept.append(row)
    return kept, filtered


def _build_audit_record(
    opts: TraceImportOptions,
    summary: dict[str, Any],
    imported_count: int,
    filtered_overlap: int,
) -> dict[str, Any]:
    return {
        "action": "data.import_traces",
        "actor": opts.actor,
        "source_tag": "trace",
        "format_detected": summary["format_detected"],
        "strip_system_prompt": opts.strip_system_prompt,
        "pii_mode": opts.pii_mode,
        "imported_count": imported_count,
        "skipped_count": summary["skipped_count"],
        "stripped_system_count": summary["stripped_system_count"],
        "redacted_pii_count": summary["redacted_pii_count"],
        "rejected_pii_count": summary["rejected_pii_count"],
        "filtered_test_overlap_count": filtered_overlap,
        "pii_counts": summary["pii_counts"],
    }


def _commit_traces_locked(
    root: Path,
    name: str,
    batch: _ParsedTraceBatch,
    opts: TraceImportOptions,
) -> tuple[data_workbench._Phase1Result | None, int, int, int]:
    project_dir = _project_path(root, name)
    _ensure_can_import(root, name, allow_serve=not opts.rebuild)
    raw_path = data_workbench._precheck_phase1_paths(root, project_dir, name)
    kept_rows, filtered_overlap = _filter_against_test_split(project_dir, root, batch.rows)
    existing_rows = data_workbench._read_jsonl_strict(raw_path, root) if raw_path.exists() else []
    if not kept_rows:
        return None, 0, filtered_overlap, len(existing_rows)
    new_rows = [*existing_rows, *kept_rows]
    commit = data_workbench._Phase1Commit(
        new_rows=new_rows,
        audit_record=_build_audit_record(opts, batch.summary, len(kept_rows), filtered_overlap),
    )
    phase1 = data_workbench._commit_phase1(root, project_dir, name, commit)
    return phase1, len(kept_rows), filtered_overlap, phase1.rows


def import_traces_to_project(
    root: Path,
    name: str,
    raw_bytes: bytes,
    *,
    options: TraceImportOptions | None = None,
) -> dict[str, Any]:
    """导入外部生产 trace 至 raw.jsonl：fail-closed 拦密钥、过滤 R2 重叠、留快照并审计。"""
    opts = _validate_options(options or TraceImportOptions())
    project_dir = _project_path(root, name)
    batch = _process_traces(raw_bytes, opts)
    if opts.pii_mode == "detect" and batch.summary["blocked_by_secret"]:
        raise FtwError(
            "检测到包含 [SECRET] 密钥的 trace 记录，已按 fail-closed 策略拒绝导入",
            code=EXIT_QUALITY_GATE,
            hint="请改用 pii_mode=redact 或 pii_mode=reject，或在导入前移除密钥",
        )
    proj_lock = (
        runner.project_lock(name)
        if opts.rebuild
        else f"{locks.SHARED_PREFIX}{runner.project_lock(name)}"
    )
    with locks.acquire(root, (proj_lock, f"edit:{name}")):
        phase1, imported_count, filtered_overlap, total_rows = _commit_traces_locked(
            root, name, batch, opts
        )
    if phase1 is not None and opts.rebuild:
        phase2 = data_workbench._run_phase2_rebuild(root, project_dir, name, phase1.rows)
    else:
        phase2 = data_workbench._no_rebuild()
    warnings = list(batch.summary["warnings"])
    if filtered_overlap:
        _append_warning(warnings, f"已按 R2 规则过滤 {filtered_overlap} 条与冻结测试集重叠的样本")
    return {
        "ok": True,
        **{k: v for k, v in batch.summary.items() if k not in {"preview_rows", "warnings"}},
        "warnings": warnings,
        "imported_count": imported_count,
        "filtered_test_overlap_count": filtered_overlap,
        "rows": total_rows,
        "snapshot": phase1.snapshot if phase1 is not None else None,
        "readiness": (
            phase1.readiness if phase1 is not None else importer.assess_readiness(total_rows)
        ),
        "profile_warning": phase1.profile_warning if phase1 is not None else None,
        "audit_ref": phase1.audit_ref if phase1 is not None else None,
        "source_tag": "trace",
        **phase2,
    }
