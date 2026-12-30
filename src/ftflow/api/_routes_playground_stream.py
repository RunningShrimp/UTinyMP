"""在线试聊 Playground 上游补全、SSE 流式对比与测试集抽题子模块。

从 routes_playground.py 拆出以降低单模块体积；严禁反向 import routes_playground
（AGENTS.md §5.2，零延迟 import）。与主模块共享 sys.modules["httpx"]，
确保 tests 中 monkeypatch routes_playground.httpx.* 自动生效。
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ftflow.api.common import scrub, sse_frame
from ftflow.core.errors import EXIT_CONFIG, EXIT_RUNTIME, FtwError

MAX_COMPARE_PROMPT_CHARS = 4000
MAX_COMPARE_SYSTEM_CHARS = 4000
MAX_COMPARE_MESSAGES = 64
MAX_COMPARE_CONTENT_CHARS = 8192
MAX_TEST_SAMPLE_BYTES = 16 * 1024 * 1024
COMPARE_TIMEOUT_S = 60.0
VALID_MESSAGE_ROLES = frozenset({"system", "user", "assistant"})


class PlaygroundMessage(BaseModel):
    """单条试聊对话消息（与 serve/app.py 的 Message 口径一致，禁额外字段防串路）。"""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_COMPARE_CONTENT_CHARS)


class PlaygroundCompareRequest(BaseModel):
    """同屏对比基座（use_adapter=false）与微调后（use_adapter=true）回答。"""

    prompt: str = Field(default="", max_length=MAX_COMPARE_PROMPT_CHARS)
    system: str = Field(default="", max_length=MAX_COMPARE_SYSTEM_CHARS)
    messages: list[PlaygroundMessage] | None = Field(default=None, max_length=MAX_COMPARE_MESSAGES)
    base_messages: list[PlaygroundMessage] | None = Field(
        default=None, max_length=MAX_COMPARE_MESSAGES
    )
    finetuned_messages: list[PlaygroundMessage] | None = Field(
        default=None, max_length=MAX_COMPARE_MESSAGES
    )
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


@dataclass(frozen=True)
class _ComparePlan:
    prompt: str
    base_messages: list[dict[str, str]]
    finetuned_messages: list[dict[str, str]]


@dataclass(frozen=True)
class _LaneRequest:
    base_url: str
    lane: str
    messages: list[dict[str, str]]
    use_adapter: bool
    max_tokens: int
    temperature: float


def _normalize_messages(
    items: list[PlaygroundMessage] | None, label: str
) -> list[dict[str, str]]:
    if not items:
        return []
    cleaned: list[dict[str, str]] = []
    has_user = False
    for item in items:
        text = item.content.strip()
        if not text:
            raise FtwError(f"{label} 中存在空白消息内容", code=EXIT_CONFIG)
        if item.role == "user":
            has_user = True
        cleaned.append({"role": item.role, "content": text})
    if not has_user:
        raise FtwError(f"{label} 至少需要包含一条 user 消息", code=EXIT_CONFIG)
    return cleaned


def _prepend_system(msgs: list[dict[str, str]], system_text: str) -> list[dict[str, str]]:
    if not msgs or not system_text or any(m["role"] == "system" for m in msgs):
        return msgs
    if len(msgs) >= MAX_COMPARE_MESSAGES:
        raise FtwError(
            f"拼接 system 消息后消息数超过上限 {MAX_COMPARE_MESSAGES}",
            code=EXIT_CONFIG,
        )
    return [{"role": "system", "content": system_text}, *msgs]


def _resolve_compare_plan(payload: PlaygroundCompareRequest) -> _ComparePlan:
    system_text = payload.system.strip()
    prompt_text = payload.prompt.strip()
    shared = _normalize_messages(payload.messages, "messages")
    if not shared and prompt_text:
        shared = [{"role": "user", "content": prompt_text}]
    shared = _prepend_system(shared, system_text)
    base_explicit = _normalize_messages(payload.base_messages, "base_messages")
    tuned_explicit = _normalize_messages(payload.finetuned_messages, "finetuned_messages")
    # 两路历史严格隔离：缺省时仅回退共享 messages/prompt，绝不引用另一路的助手回复。
    base_msgs = _prepend_system(base_explicit, system_text) if base_explicit else list(shared)
    tuned_msgs = _prepend_system(tuned_explicit, system_text) if tuned_explicit else list(shared)
    if not base_msgs and not tuned_msgs:
        raise FtwError(
            "prompt、messages、base_messages、finetuned_messages 不能全部为空",
            code=EXIT_CONFIG,
        )
    display_prompt = prompt_text
    if not display_prompt:
        source = base_msgs or tuned_msgs
        for msg in reversed(source):
            if msg["role"] == "user":
                display_prompt = msg["content"]
                break
    return _ComparePlan(display_prompt, base_msgs, tuned_msgs)


def _parse_completion_json(data: Any, default_mode: str) -> tuple[str, str]:
    answer = ""
    choices = data.get("choices") if isinstance(data, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict):
            answer = str(message.get("content") or "")
    mode = str(data.get("mode") or default_mode) if isinstance(data, dict) else default_mode
    return answer, mode


def _call_completion(client: httpx.Client, req: _LaneRequest) -> dict[str, Any]:
    started = time.monotonic()
    resp = client.post(
        f"{req.base_url}/v1/chat/completions",
        json={
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "use_adapter": req.use_adapter,
        },
    )
    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    if resp.status_code != 200:
        raise FtwError(
            f"本地推理服务返回错误（HTTP {resp.status_code}）",
            code=EXIT_RUNTIME,
            hint="查看 Playground 任务日志排查推理错误",
        )
    try:
        data = resp.json()
    except ValueError as exc:
        raise FtwError("本地推理服务返回了非法 JSON", code=EXIT_RUNTIME) from exc
    default_mode = "finetuned" if req.use_adapter else "base"
    answer, mode = _parse_completion_json(data, default_mode)
    return {"answer": answer, "mode": mode, "latency_ms": latency_ms}


def _lane_error(root: Path, lane: str, message: str) -> str:
    return sse_frame({"type": "lane_error", "lane": lane, "message": scrub(root, message)})


def _consume_upstream_sse(
    root: Path, resp: httpx.Response, req: _LaneRequest, started: float
) -> Iterator[str]:
    mode = "finetuned" if req.use_adapter else "base"
    saw_done = False
    for line in resp.iter_lines():
        text = line.strip()
        if not text.startswith("data:"):
            continue
        raw = text[5:].strip()
        if raw == "[DONE]":
            saw_done = True
            break
        try:
            data = json.loads(raw)
        except ValueError:
            yield _lane_error(root, req.lane, "本地推理服务返回了非法流式事件")
            return
        if not isinstance(data, dict):
            continue
        if "error" in data:
            err = data["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            yield _lane_error(root, req.lane, str(msg or "本地推理服务生成失败"))
            return
        if isinstance(data.get("mode"), str) and data["mode"]:
            mode = data["mode"]
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
            piece = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(piece, str) and piece:
                yield sse_frame({"type": "delta", "lane": req.lane, "text": piece})
    if not saw_done:
        yield _lane_error(root, req.lane, "上游流意外中断（未收到完成标记）")
        return
    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    yield sse_frame({"type": "lane_done", "lane": req.lane, "mode": mode, "latency_ms": latency_ms})


def _consume_upstream_json(
    root: Path, resp: httpx.Response, req: _LaneRequest, started: float
) -> Iterator[str]:
    resp.read()
    try:
        data = resp.json()
    except ValueError:
        yield _lane_error(root, req.lane, "本地推理服务返回了非法 JSON")
        return
    default_mode = "finetuned" if req.use_adapter else "base"
    answer, mode = _parse_completion_json(data, default_mode)
    if answer:
        yield sse_frame({"type": "delta", "lane": req.lane, "text": answer})
    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    yield sse_frame({"type": "lane_done", "lane": req.lane, "mode": mode, "latency_ms": latency_ms})


def _stream_lane(root: Path, client: httpx.Client, req: _LaneRequest) -> Iterator[str]:
    started = time.monotonic()
    yield sse_frame({"type": "lane_start", "lane": req.lane})
    try:
        with client.stream(
            "POST",
            f"{req.base_url}/v1/chat/completions",
            json={
                "messages": req.messages,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "use_adapter": req.use_adapter,
                "stream": True,
            },
        ) as resp:
            if 300 <= resp.status_code < 400:
                yield _lane_error(
                    root, req.lane, f"本地推理服务返回意外重定向（HTTP {resp.status_code}）"
                )
                return
            if resp.status_code != 200:
                yield _lane_error(
                    root, req.lane, f"本地推理服务返回错误（HTTP {resp.status_code}）"
                )
                return
            content_type = resp.headers.get("content-type", "").lower()
            if "text/event-stream" in content_type:
                yield from _consume_upstream_sse(root, resp, req, started)
            else:
                yield from _consume_upstream_json(root, resp, req, started)
    except (httpx.HTTPError, ValueError):
        yield _lane_error(root, req.lane, "调用本地试聊服务失败，请确认服务仍在运行并已就绪")


def _extract_test_sample(row: Any) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    last_assistant_idx = -1
    for idx, msg in enumerate(messages):
        if (
            isinstance(msg, dict)
            and msg.get("role") == "assistant"
            and isinstance(msg.get("content"), str)
            and msg["content"].strip()
        ):
            last_assistant_idx = idx
    if last_assistant_idx < 0:
        return None
    prompt_messages: list[dict[str, str]] = []
    last_user = ""
    turns = 0
    for msg in messages[:last_assistant_idx]:
        if not isinstance(msg, dict):
            continue
        role, content = msg.get("role"), msg.get("content")
        if role not in VALID_MESSAGE_ROLES or not isinstance(content, str) or not content.strip():
            continue
        cleaned = content.strip()
        prompt_messages.append({"role": role, "content": cleaned})
        if role == "user":
            last_user = cleaned
            turns += 1
    if not last_user:
        return None
    return {
        "prompt": last_user,
        "gold": str(messages[last_assistant_idx]["content"]).strip(),
        "messages": prompt_messages,
        "turns": turns,
    }


def _pick_test_sample(
    test_path: Path, *, max_bytes: int = MAX_TEST_SAMPLE_BYTES
) -> dict[str, Any] | None:
    chosen: dict[str, Any] | None = None
    seen = 0
    bytes_read = 0
    with test_path.open("rb") as handle:
        while bytes_read < max_bytes:
            raw_line = handle.readline(max_bytes - bytes_read + 1)
            if not raw_line:
                break
            bytes_read += len(raw_line)
            if bytes_read > max_bytes:
                break
            stripped = raw_line.decode("utf-8", errors="replace").strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError:
                continue
            sample = _extract_test_sample(parsed)
            if sample is None:
                continue
            seen += 1
            if random.randrange(seen) == 0:
                chosen = sample
    return chosen


def _build_compare_lanes(
    base_url: str, plan: _ComparePlan, payload: PlaygroundCompareRequest, has_adapter: bool
) -> list[_LaneRequest]:
    lanes: list[_LaneRequest] = []
    if plan.base_messages:
        lanes.append(
            _LaneRequest(
                base_url,
                "base",
                plan.base_messages,
                False,
                payload.max_tokens,
                payload.temperature,
            )
        )
    if has_adapter and plan.finetuned_messages:
        lanes.append(
            _LaneRequest(
                base_url,
                "finetuned",
                plan.finetuned_messages,
                True,
                payload.max_tokens,
                payload.temperature,
            )
        )
    return lanes


def _stream_compare_events(
    root: Path, meta: dict[str, Any], lanes: list[_LaneRequest]
) -> Iterator[str]:
    yield sse_frame(meta)
    with httpx.Client(
        timeout=COMPARE_TIMEOUT_S, follow_redirects=False, trust_env=False
    ) as client:
        for lane_req in lanes:
            yield from _stream_lane(root, client, lane_req)
    yield sse_frame({"type": "done"})
