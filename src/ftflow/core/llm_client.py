"""共享 OpenAI 兼容与 Anthropic Messages HTTP 客户端辅助（含 fail-closed SSRF 防护）。"""

from __future__ import annotations

import ipaddress
import json
import socket
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from ftflow.core.errors import EXIT_CONFIG, EXIT_TEACHER, FtwError

if TYPE_CHECKING:
    import httpx

ANTHROPIC_PROVIDER = "anthropic"
ANTHROPIC_VERSION = "2023-06-01"
LOCAL_PROVIDERS: frozenset[str] = frozenset({"ollama", "vllm"})
ALLOWED_URL_SCHEMES: frozenset[str] = frozenset({"http", "https"})
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
DEFAULT_ANTHROPIC_MAX_TOKENS = 1024
STREAM_CHUNK_BYTES = 64 * 1024

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_ASCII_CTRL_LIMIT = 0x20
_ASCII_DEL = 0x7F
_DECODED_STRIP_HEADERS: frozenset[str] = frozenset({"content-encoding", "content-length"})


@dataclass(frozen=True)
class ChatRequestSpec:
    """OpenAI / Anthropic 对话请求构造参数。"""

    provider: str
    base_url: str
    model: str
    api_key: str = ""
    prompt: str = ""
    system: str = ""
    max_tokens: int | None = None
    temperature: float | None = None
    anthropic_version: str = ANTHROPIC_VERSION
    anthropic_default_max_tokens: int = DEFAULT_ANTHROPIC_MAX_TOKENS


def is_local_provider(provider: str | None) -> bool:
    """判断 provider 是否属于允许访问回环地址的本地推理引擎。"""
    return (provider or "").strip().lower() in LOCAL_PROVIDERS


def _unwrap_ip(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def is_loopback_url(url: str) -> bool:
    """判断 URL 主机是否为 localhost 或回环 IP（含 IPv4-mapped IPv6）。"""
    try:
        host = (urlparse(url).hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        addr = _unwrap_ip(ipaddress.ip_address(host.split("%", 1)[0]))
    except ValueError:
        return False
    return addr.is_loopback


def should_trust_env(provider: str | None, base_url: str) -> bool:
    """仅回环且为本地或未指定 provider 时关闭 trust_env，避免代理拦截本机流量。"""
    norm_provider = (provider or "").strip().lower()
    if is_loopback_url(base_url) and (not norm_provider or norm_provider in LOCAL_PROVIDERS):
        return False
    return True


def _validate_url_syntax(url: str, label: str) -> str:
    if any(ord(ch) < _ASCII_CTRL_LIMIT or ord(ch) == _ASCII_DEL for ch in url):
        raise FtwError(f"{label} 不能包含控制字符或换行", code=EXIT_CONFIG)
    text = url.strip()
    if not text:
        return ""
    if any(ch.isspace() for ch in text):
        raise FtwError(f"{label} 不能包含空白字符", code=EXIT_CONFIG)
    parsed = urlparse(text)
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise FtwError(f"{label} 必须是合法的 http/https URL", code=EXIT_CONFIG)
    if parsed.username is not None or parsed.password is not None:
        raise FtwError(f"{label} 不能包含 userinfo 凭据", code=EXIT_CONFIG)
    if parsed.query or parsed.fragment or "?" in text or "#" in text:
        raise FtwError(f"{label} 不能包含 query 或 fragment", code=EXIT_CONFIG)
    try:
        _ = parsed.port
    except ValueError as exc:
        raise FtwError(f"{label} 端口号非法", code=EXIT_CONFIG) from exc
    return text


def _check_endpoint_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
    label: str,
    target: str,
    *,
    allow_loopback: bool,
) -> None:
    addr = _unwrap_ip(address)
    if addr.is_loopback:
        if allow_loopback:
            return
        raise FtwError(
            f"{label} 拒绝回环地址（仅 ollama/vllm 允许）：{target}",
            code=EXIT_CONFIG,
            hint="仅本地 provider（ollama/vllm）允许访问回环地址",
        )
    is_cgnat = isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NETWORK
    if (
        addr.is_link_local
        or addr.is_multicast
        or addr.is_unspecified
        or addr.is_private
        or addr.is_reserved
        or is_cgnat
    ):
        raise FtwError(
            f"{label} 拒绝内网/链路本地/元数据/组播/未指定/保留地址：{target}",
            code=EXIT_CONFIG,
            hint="请配置公开可访问的 http/https 端点，或使用 ollama/vllm 本地回环端点",
        )


def _resolve_and_check_host(
    bare_host: str,
    port: int,
    label: str,
    *,
    allow_loopback: bool,
) -> None:
    try:
        infos = socket.getaddrinfo(bare_host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise FtwError(f"{label} 无法解析目标主机：{bare_host}", code=EXIT_CONFIG) from exc
    if not infos:
        raise FtwError(f"{label} 无法解析目标主机：{bare_host}", code=EXIT_CONFIG)
    for info in infos:
        raw_ip = str(info[4][0]).split("%", 1)[0]
        try:
            resolved = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise FtwError(f"{label} DNS 解析结果非法：{raw_ip}", code=EXIT_CONFIG) from exc
        _check_endpoint_ip(resolved, label, bare_host, allow_loopback=allow_loopback)


def validate_endpoint_url(
    url: str,
    *,
    provider: str | None,
    label: str = "base_url",
    allow_dns_resolve: bool = True,
) -> str:
    """校验 LLM 端点 URL 与 fail-closed SSRF 边界；仅 LOCAL_PROVIDERS 允许回环。"""
    validated = _validate_url_syntax(url, label)
    if not validated:
        return ""
    parsed = urlparse(validated)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise FtwError(f"{label} 缺少主机名", code=EXIT_CONFIG)
    allow_loopback = is_local_provider(provider)
    if host == "localhost" or host.endswith(".localhost"):
        if allow_loopback:
            return validated
        raise FtwError(
            f"{label} 拒绝回环地址（仅 ollama/vllm 允许）：{host}",
            code=EXIT_CONFIG,
            hint="仅本地 provider（ollama/vllm）允许访问回环地址",
        )
    if host.endswith(".local"):
        raise FtwError(f"{label} 拒绝链路本地/mDNS 地址：{host}", code=EXIT_CONFIG)
    bare_host = host.split("%", 1)[0]
    try:
        literal = ipaddress.ip_address(bare_host)
    except ValueError:
        literal = None
    if literal is not None:
        _check_endpoint_ip(literal, label, host, allow_loopback=allow_loopback)
        return validated
    if not allow_dns_resolve:
        return validated
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    _resolve_and_check_host(bare_host, port, label, allow_loopback=allow_loopback)
    return validated


def build_auth_headers(
    *,
    provider: str,
    api_key: str,
    anthropic_version: str = ANTHROPIC_VERSION,
) -> dict[str, str]:
    """构建 JSON 请求头；api_key 为空时省略 Authorization / x-api-key。"""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    clean_key = api_key.strip()
    if provider.strip().lower() == ANTHROPIC_PROVIDER:
        headers["anthropic-version"] = anthropic_version
        if clean_key:
            headers["x-api-key"] = clean_key
        return headers
    if clean_key:
        headers["Authorization"] = f"Bearer {clean_key}"
    return headers


def build_chat_request(spec: ChatRequestSpec) -> tuple[str, dict[str, str], dict[str, Any]]:
    """按 OpenAI / Anthropic 协议构造 (url, headers, body)。"""
    base = spec.base_url.rstrip("/")
    headers = build_auth_headers(
        provider=spec.provider,
        api_key=spec.api_key,
        anthropic_version=spec.anthropic_version,
    )
    model = spec.model.strip()
    if spec.provider.strip().lower() == ANTHROPIC_PROVIDER:
        max_tokens = (
            spec.max_tokens if spec.max_tokens is not None else spec.anthropic_default_max_tokens
        )
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": spec.prompt}],
        }
        if spec.system:
            body["system"] = spec.system
        if spec.temperature is not None:
            body["temperature"] = spec.temperature
        return f"{base}/v1/messages", headers, body

    messages: list[dict[str, str]] = []
    if spec.system:
        messages.append({"role": "system", "content": spec.system})
    messages.append({"role": "user", "content": spec.prompt})
    body = {"model": model, "messages": messages}
    if spec.max_tokens is not None:
        body["max_tokens"] = spec.max_tokens
    if spec.temperature is not None:
        body["temperature"] = spec.temperature
    return f"{base}/chat/completions", headers, body


def _extract_anthropic_text(payload: dict[str, Any]) -> str:
    blocks = payload.get("content")
    if not isinstance(blocks, list):
        raise FtwError("Anthropic 响应缺少 content 数组", code=EXIT_TEACHER)
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        text = block.get("text")
        if not isinstance(text, str):
            continue
        if block.get("type") == "text" or "type" not in block:
            parts.append(text)
    joined = "".join(parts)
    if not joined.strip():
        raise FtwError("Anthropic 响应缺少可用文本内容", code=EXIT_TEACHER)
    return joined


def _extract_openai_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise FtwError("OpenAI 响应缺少 choices[0]", code=EXIT_TEACHER)
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise FtwError("OpenAI 响应缺少 choices[0].message.content 文本", code=EXIT_TEACHER)
    return content


def extract_chat_text(provider: str, payload: Any) -> str:
    """从 OpenAI / Anthropic JSON 响应对象提取模型文本。"""
    if not isinstance(payload, dict):
        raise FtwError("LLM 响应不是 JSON 对象", code=EXIT_TEACHER)
    if provider.strip().lower() == ANTHROPIC_PROVIDER:
        return _extract_anthropic_text(payload)
    return _extract_openai_text(payload)


def _check_content_length(resp: httpx.Response, limit: int) -> None:
    raw_len = resp.headers.get("content-length")
    if not raw_len:
        return
    try:
        content_length = int(raw_len.strip())
    except ValueError:
        return
    if content_length > limit:
        raise FtwError(f"LLM 响应体超过大小上限（{limit} 字节）", code=EXIT_TEACHER)


def _read_bounded_bytes(resp: httpx.Response, limit: int) -> bytes:
    _check_content_length(resp, limit)
    buf = bytearray()
    for chunk in resp.iter_bytes(chunk_size=STREAM_CHUNK_BYTES):
        buf.extend(chunk)
        if len(buf) > limit:
            raise FtwError(f"LLM 响应体超过大小上限（{limit} 字节）", code=EXIT_TEACHER)
    return bytes(buf)


@dataclass(frozen=True)
class StreamPostSpec:
    """流式限长 POST JSON 请求参数。"""

    url: str
    payload: dict[str, Any]
    headers: dict[str, str]
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES


def _validate_stream_bounds(timeout_s: float, max_response_bytes: int) -> None:
    if timeout_s <= 0:
        raise FtwError("timeout_s 必须大于 0", code=EXIT_CONFIG)
    if max_response_bytes <= 0:
        raise FtwError("max_response_bytes 必须大于 0", code=EXIT_CONFIG)


def stream_post_response(
    client: httpx.Client,
    spec: StreamPostSpec,
) -> tuple[int, dict[str, str], bytes]:
    """禁重定向并带流式字节上限地发送 POST JSON；返回 (status_code, headers, raw_bytes)。"""
    _validate_stream_bounds(spec.timeout_s, spec.max_response_bytes)
    with client.stream(
        "POST",
        spec.url,
        headers=spec.headers,
        json=spec.payload,
        timeout=spec.timeout_s,
        follow_redirects=False,
    ) as resp:
        if 300 <= resp.status_code < 400:
            raise FtwError(f"禁止重定向：HTTP {resp.status_code}", code=EXIT_TEACHER)
        raw = _read_bounded_bytes(resp, spec.max_response_bytes)
        # iter_bytes() 返回已解压字节，必须剥离原编码与压缩长度头避免下游重复解压报错。
        headers = {
            k: v for k, v in resp.headers.items() if k.lower() not in _DECODED_STRIP_HEADERS
        }
        return resp.status_code, headers, raw


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    trust_env: bool = True,
    client: httpx.Client | None = None,
) -> tuple[int, dict[str, Any]]:
    """禁重定向并带流式字节上限地发送 POST JSON；返回 (status_code, body_dict)。"""
    import httpx as httpx_mod

    _validate_stream_bounds(timeout_s, max_response_bytes)
    ctx = (
        nullcontext(client)
        if client is not None
        else httpx_mod.Client(
            timeout=timeout_s,
            follow_redirects=False,
            trust_env=trust_env,
        )
    )
    spec = StreamPostSpec(
        url=url,
        payload=payload,
        headers=headers,
        timeout_s=timeout_s,
        max_response_bytes=max_response_bytes,
    )
    with ctx as active_client:
        status, _headers, raw = stream_post_response(active_client, spec)
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace")) if raw else None
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        return status, parsed
    if 200 <= status < 300:
        raise FtwError("LLM 响应不是合法 JSON 对象", code=EXIT_TEACHER)
    return status, {"error_text": raw.decode("utf-8", errors="replace")}
