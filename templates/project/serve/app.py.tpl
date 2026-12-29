#!/usr/bin/env python3
"""推理服务：基座 + LoRA adapter，暴露 /health 与 /v1/chat/completions。

独立进程，不 import ftflow（G1）。依赖 fastapi/uvicorn/transformers/peft。
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import queue
import re
import signal
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

try:
    import torch
    import yaml
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse, StreamingResponse
    from peft import PeftModel
    from pydantic import BaseModel, Field
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:
    # 依赖没装是环境问题：给 PRD §10.4 的 10（环境预检失败），不是 1（未定义）。
    print(
        f"缺少依赖：{exc}；请 pip install -r requirements.txt"
        "（退出码 10）",
        file=sys.stderr,
    )
    raise SystemExit(10) from exc

ROOT = Path(__file__).resolve().parent.parent
TRAIN_RECIPE = ROOT / "train" / "recipe.yaml"
FALLBACK_RECIPE = ROOT / "recipes" / "llamafactory_sft.yaml"
RECIPE = TRAIN_RECIPE
# 训练把 adapter 落在 artifacts/adapters/exp-NNN/（每次训练一个目录）；
# 该目录本身不是 adapter，加载前要先解析到 exp-NNN（resolve_adapter）。
ADAPTERS = ROOT / "artifacts" / "adapters"

EXIT_CONFIG = 2
EXIT_RUNTIME = 9

# 请求体上限：超了直接 413，不进模型（AGENTS §2.4 #1：非法输入给 4xx，不给 500）。
MAX_BODY_BYTES = 64 * 1024
MAX_TOKENS = 4096
MIN_TOKENS = 1
MAX_TEMPERATURE = 2.0
MAX_MESSAGES = 64
MAX_CONTENT_CHARS = 8192
IDLE_CHECK_INTERVAL_S = 5.0
STREAM_TOKEN_TIMEOUT_SECONDS = 60.0
QUANT_BITS_4BIT = 4
PRIMARY_CUDA_DEVICE = 0

app = FastAPI(title="ftflow serve")
STATE: dict[str, Any] = {
    "idle_timeout_s": 0,
    "last_request_at": time.monotonic(),
}
INFER_LOCK = threading.Lock()


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_CONTENT_CHARS)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=MAX_MESSAGES)
    max_tokens: int = Field(128, ge=MIN_TOKENS, le=MAX_TOKENS)
    temperature: float = Field(0.0, ge=0.0, le=MAX_TEMPERATURE)
    use_adapter: bool = True
    stream: bool = False


def touch_activity() -> None:
    """刷新最近推理活跃时间，供空闲自动回收线程判定。"""
    STATE["last_request_at"] = time.monotonic()


def start_idle_watchdog(
    timeout_s: int,
    *,
    poll_interval: float | None = None,
    on_timeout: Callable[[], None] | None = None,
) -> threading.Thread | None:
    """空闲超时后台守护线程：timeout_s<=0 时禁用，超时优雅发送 SIGTERM。"""
    if timeout_s <= 0:
        return None
    interval = (
        poll_interval
        if poll_interval is not None
        else min(IDLE_CHECK_INTERVAL_S, max(0.1, timeout_s / 4.0))
    )
    trigger = (
        on_timeout
        if on_timeout is not None
        else (lambda: os.kill(os.getpid(), signal.SIGTERM))
    )

    def _watch() -> None:
        while True:
            time.sleep(interval)
            if INFER_LOCK.locked():
                continue
            last_at = float(STATE.get("last_request_at", 0.0))
            if time.monotonic() - last_at >= timeout_s:
                print(f"空闲超过 {timeout_s}s，自动退出", flush=True)
                trigger()
                return

    thread = threading.Thread(target=_watch, name="ftflow-idle-watchdog", daemon=True)
    thread.start()
    return thread


class BodySizeLimitMiddleware:
    """按 Content-Length 与实际流式字节数拦超大请求体（兼容 Transfer-Encoding: chunked）。"""

    def __init__(self, asgi_app: Any) -> None:
        self.app = asgi_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers") or ()}
        raw_len = headers.get(b"content-length", b"").decode("latin-1").strip()
        if raw_len.isascii() and raw_len.isdigit() and int(raw_len) > MAX_BODY_BYTES:
            await JSONResponse({"error": "请求体过大"}, status_code=413)(scope, receive, send)
            return
        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message.get("type") != "http.request":
                if message.get("type") == "http.disconnect":
                    return
                await self.app(scope, receive, send)
                return
            body.extend(message.get("body", b""))
            if len(body) > MAX_BODY_BYTES:
                await JSONResponse({"error": "请求体过大"}, status_code=413)(scope, receive, send)
                return
            more_body = bool(message.get("more_body", False))
        cached = bytes(body)
        sent = False

        async def _replay() -> dict[str, Any]:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": cached, "more_body": False}

        await self.app(scope, _replay, send)


app.add_middleware(BodySizeLimitMiddleware)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": STATE.get("model_id"),
        "adapter": bool(STATE.get("adapter")),
        "adapter_path": STATE.get("adapter_path"),
        "device": STATE.get("device"),
        "idle_timeout_s": int(STATE.get("idle_timeout_s", 0)),
    }


def chat_template(tokenizer: Any, messages: list[dict], add_generation_prompt: bool) -> list[int]:
    # transformers 5 默认返回 BatchEncoding，显式要 list[int]（与 eval.py 保持一致）。
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=False,
    )
    return [int(token) for token in ids]


def _resolve_adapter_ctx(model: Any, request: ChatRequest) -> tuple[Any, str]:
    """返回 (adapter_ctx, mode)；use_adapter=False 且支持 disable_adapter() 时切回基座。"""
    has_adapter = bool(STATE.get("adapter"))
    disable_fn = getattr(model, "disable_adapter", None)
    if (not request.use_adapter) and has_adapter and callable(disable_fn):
        return disable_fn(), "base"
    return contextlib.nullcontext(), ("finetuned" if has_adapter else "base")


def _build_generate_kwargs(
    tokenizer: Any, prompt_ids: list[int], request: ChatRequest
) -> dict[str, Any]:
    return {
        "input_ids": torch.tensor([prompt_ids], device=STATE["device"]),
        "max_new_tokens": request.max_tokens,
        "do_sample": request.temperature > 0,
        "temperature": max(request.temperature, 1e-5),
        "pad_token_id": tokenizer.eos_token_id,
    }


def _sse_chunk(
    chunk_id: str, mode: str, content: str, finish_reason: str | None = None
) -> str:
    delta: dict[str, str] = {"content": content} if content else {}
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "model": "ftflow-serve",
        "mode": mode,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _sse_error(message: str) -> str:
    return f"data: {json.dumps({'error': {'message': message}}, ensure_ascii=False)}\n\n"


def _iter_sse_events(
    streamer: Any, stream_errors: list[str], mode: str, chunk_id: str
) -> Iterator[str]:
    try:
        for chunk in streamer:
            if chunk:
                touch_activity()
                yield _sse_chunk(chunk_id, mode, str(chunk))
        if stream_errors:
            yield _sse_error(f"推理失败：{stream_errors[0]}")
        else:
            yield _sse_chunk(chunk_id, mode, "", finish_reason="stop")
        yield "data: [DONE]\n\n"
    except queue.Empty:
        yield _sse_error("推理超时，请稍后重试")
        yield "data: [DONE]\n\n"
    except Exception as exc:
        yield _sse_error(f"推理流中断：{exc}")
        yield "data: [DONE]\n\n"
    finally:
        touch_activity()


def _run_stream_worker(
    model: Any,
    adapter_ctx: Any,
    gen_kwargs: dict[str, Any],
    stream_errors: list[str],
) -> None:
    streamer = gen_kwargs["streamer"]
    try:
        with torch.no_grad(), adapter_ctx:
            model.generate(**gen_kwargs)
    except Exception as exc:
        stream_errors.append(str(exc) or type(exc).__name__)
        end_fn = getattr(streamer, "end", None)
        if callable(end_fn):
            end_fn()
    finally:
        touch_activity()
        INFER_LOCK.release()


def _stream_chat_response(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    request: ChatRequest,
) -> StreamingResponse:
    """流式 SSE 推理：线程启动前预加 INFER_LOCK，配超时与异常收流。"""
    try:
        from transformers import TextIteratorStreamer
    except ImportError as exc:
        raise HTTPException(status_code=501, detail="当前推理环境不支持流式输出") from exc

    touch_activity()
    adapter_ctx, mode = _resolve_adapter_ctx(model, request)
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    stream_errors: list[str] = []
    INFER_LOCK.acquire()
    started = False
    try:
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=STREAM_TOKEN_TIMEOUT_SECONDS,
        )
        gen_kwargs = {**_build_generate_kwargs(tokenizer, prompt_ids, request), "streamer": streamer}
        thread = threading.Thread(
            target=_run_stream_worker,
            args=(model, adapter_ctx, gen_kwargs, stream_errors),
            name="ftflow-serve-stream",
            daemon=True,
        )
        thread.start()
        started = True
    except BaseException:
        if not started:
            INFER_LOCK.release()
        raise
    return StreamingResponse(
        _iter_sse_events(streamer, stream_errors, mode, chunk_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _generate_tokens(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    request: ChatRequest,
) -> tuple[Any, str]:
    """执行前向生成；use_adapter=False 且支持 disable_adapter() 时临时切回基座。"""
    adapter_ctx, mode = _resolve_adapter_ctx(model, request)
    gen_kwargs = _build_generate_kwargs(tokenizer, prompt_ids, request)
    with INFER_LOCK:
        try:
            with torch.no_grad(), adapter_ctx:
                output = model.generate(**gen_kwargs)
        finally:
            touch_activity()
    return output, mode


@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest) -> Any:
    touch_activity()
    tokenizer = STATE["tokenizer"]
    model = STATE["model"]
    prompt_ids = chat_template(
        tokenizer, [message.model_dump() for message in request.messages], True
    )
    if request.stream:
        return _stream_chat_response(model, tokenizer, prompt_ids, request)
    try:
        output, mode = _generate_tokens(model, tokenizer, prompt_ids, request)
    except ValueError as exc:
        # 生成参数非法是客户端问题，回 400 而不是 500（AGENTS §2.4 #1）。
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        touch_activity()
    generated = output[0][len(prompt_ids) :]
    completion_tokens = int(generated.shape[-1]) if hasattr(generated, "shape") else len(generated)
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return {
        "model": "ftflow-serve",
        "mode": mode,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": completion_tokens,
            "total_tokens": len(prompt_ids) + completion_tokens,
        },
    }


def _is_safe_adapter_dir(adapter: Path, root_resolved: Path) -> bool:
    """确认 adapter 目录与 adapter_config.json 非软链且解析后位于工程根内。"""
    cfg = adapter / "adapter_config.json"
    if adapter.is_symlink() or cfg.is_symlink():
        return False
    try:
        adapter_resolved = adapter.resolve()
        cfg_resolved = cfg.resolve()
    except (OSError, RuntimeError):
        return False
    return (
        adapter_resolved.is_relative_to(root_resolved)
        and cfg_resolved.is_relative_to(root_resolved)
        and adapter_resolved.is_dir()
        and cfg_resolved.is_file()
    )


def newest_adapter(base: Path) -> Path | None:
    """编号最大且真有 adapter_config.json 的 exp-NNN（拒绝越界与软链）。"""
    try:
        root_resolved = ROOT.resolve()
        base_resolved = base.resolve()
    except (OSError, RuntimeError):
        return None
    if base.is_symlink() or not base_resolved.is_relative_to(root_resolved):
        return None
    best: tuple[int, Path] | None = None
    for entry in base.iterdir():
        match = re.fullmatch(r"exp-([0-9]+)", entry.name)
        if not match or not _is_safe_adapter_dir(entry, root_resolved):
            continue
        number = int(match.group(1))
        if best is None or number > best[0]:
            best = (number, entry.resolve())
    return best[1] if best else None


def resolve_adapter(explicit: str = "") -> Path | None:
    """adapter 实际位置：显式指定优先（须在工程内且含 adapter_config.json），否则取最新 exp。"""
    cleaned = explicit.strip()
    if cleaned:
        candidate = (ROOT / cleaned).resolve()
        if not candidate.is_relative_to(ROOT.resolve()):
            print(f"adapter 路径越出工程目录：{cleaned}（退出码 {EXIT_CONFIG}）", file=sys.stderr)
            raise SystemExit(EXIT_CONFIG)
        if not (candidate / "adapter_config.json").is_file():
            print(f"adapter 缺少 adapter_config.json：{cleaned}（退出码 {EXIT_CONFIG}）", file=sys.stderr)
            raise SystemExit(EXIT_CONFIG)
        return candidate
    if (ADAPTERS / "adapter_config.json").is_file():
        return ADAPTERS
    if ADAPTERS.is_dir():
        return newest_adapter(ADAPTERS)
    return None


def resolve_recipe() -> Path:
    """优先读 train/recipe.yaml，不存在再回退 recipes/llamafactory_sft.yaml。"""
    if TRAIN_RECIPE.is_file():
        return TRAIN_RECIPE
    return FALLBACK_RECIPE


def _snapshot_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _newest_snapshot(snapshots: Path, require_config: bool = False) -> Path | None:
    if not snapshots.is_dir():
        return None
    candidates = [child for child in snapshots.iterdir() if child.is_dir()]
    if not candidates:
        return None
    with_config = [child for child in candidates if (child / "config.json").is_file()]
    if require_config:
        return max(with_config, key=_snapshot_mtime) if with_config else None
    return max(with_config or candidates, key=_snapshot_mtime)


def _read_workspace_cache_root(ws_dir: Path) -> Path | None:
    """只读工作区 state 下 settings.json 的 cache_root，拒绝软链与越界路径。"""
    state_dir = ws_dir / "state"
    settings_path = state_dir / "settings.json"
    if ws_dir.is_symlink() or state_dir.is_symlink() or settings_path.is_symlink():
        return None
    if not settings_path.is_file():
        return None
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    configured = raw.get("cache_root", "") if isinstance(raw, dict) else ""
    if not isinstance(configured, str):
        return None
    configured = configured.strip()
    if not configured or ".." in Path(configured).parts:
        return None
    candidate = Path(configured).expanduser()
    try:
        if candidate.is_absolute():
            return candidate.resolve()
        ws_resolved = ws_dir.resolve()
        resolved = (ws_dir / candidate).resolve()
        return resolved if resolved.is_relative_to(ws_resolved) else None
    except (OSError, ValueError, RuntimeError):
        return None


def _append_unique(items: list[tuple[Path, str]], seen: set[str], path: Path, kind: str) -> None:
    try:
        key = f"{kind}:{path.resolve()}"
    except (OSError, ValueError, RuntimeError):
        key = f"{kind}:{path}"
    if key in seen:
        return
    seen.add(key)
    items.append((path, kind))


def _candidate_cache_roots() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    seen: set[str] = set()
    if ROOT.parent.name == "projects":
        ws_dir = ROOT.parent.parent
        configured = _read_workspace_cache_root(ws_dir)
        if configured is not None:
            _append_unique(items, seen, configured, "workspace")
        _append_unique(items, seen, ws_dir / "cache", "workspace")
    ms_env = os.environ.get("MODELSCOPE_CACHE", "").strip()
    if ms_env:
        _append_unique(items, seen, Path(ms_env).expanduser(), "ms")
    _append_unique(items, seen, Path.home() / ".cache" / "modelscope", "ms")
    hf_hub_env = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub_env:
        _append_unique(items, seen, Path(hf_hub_env).expanduser(), "hf")
    hf_home_env = os.environ.get("HF_HOME", "").strip()
    if hf_home_env:
        _append_unique(items, seen, Path(hf_home_env).expanduser() / "hub", "hf")
    _append_unique(items, seen, Path.home() / ".cache" / "huggingface" / "hub", "hf")
    return items


def _safe_direct_candidate(
    cache_root: Path, root_resolved: Path, sub: tuple[str, ...], model_id: str
) -> Path | None:
    candidate = cache_root.joinpath(*sub, model_id)
    try:
        candidate.resolve().relative_to(root_resolved)
    except (OSError, ValueError, RuntimeError):
        return None
    return candidate if (candidate / "config.json").is_file() else None


def _find_model_in_root(
    cache_root: Path, model_id: str, slug: str, *, require_config: bool, kind: str = "workspace"
) -> Path | None:
    if kind == "hf":
        return _newest_snapshot(
            cache_root / f"models--{slug}" / "snapshots", require_config=require_config
        )
    snapshot = _newest_snapshot(
        cache_root / "models" / slug / "snapshots", require_config=require_config
    )
    if snapshot is not None:
        return snapshot
    if kind == "workspace":
        hf_snap = _newest_snapshot(
            cache_root / "hf" / "hub" / f"models--{slug}" / "snapshots",
            require_config=require_config,
        )
        if hf_snap is not None:
            return hf_snap
    if not require_config or not model_id or model_id.startswith("/") or "\\" in model_id:
        return None
    if len(model_id) >= 2 and model_id[0].isalpha() and model_id[1] == ":":
        return None
    parts = Path(model_id).parts
    if not parts or ".." in parts:
        return None
    try:
        root_resolved = cache_root.resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    for sub in (("hub", "models"), ("hub",), ("models",), ()):
        candidate = _safe_direct_candidate(cache_root, root_resolved, sub, model_id)
        if candidate is not None:
            return candidate
    return None


def _resolve_model_path(model_id: str) -> str:
    """优先解析工作区缓存与本地双源缓存，不依赖平台包（G1）。"""
    local = Path(model_id)
    if local.is_dir():
        return str(local)
    roots = _candidate_cache_roots()
    slug = model_id.replace("/", "--")
    for require_config in (True, False):
        for cache_root, kind in roots:
            found = _find_model_in_root(
                cache_root, model_id, slug, require_config=require_config, kind=kind
            )
            if found is not None:
                return str(found)
    return model_id


def _select_dtype(device: str, recipe: dict[str, Any]) -> Any:
    """按设备与配方选择推理精度，CPU 固定 float32。"""
    if device == "cpu":
        return getattr(torch, "float32", None)
    if recipe.get("bf16"):
        return getattr(torch, "bfloat16", None)
    if recipe.get("fp16"):
        return getattr(torch, "float16", None)
    if device == "cuda":
        is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16) and is_bf16():
            return getattr(torch, "bfloat16", None)
        return getattr(torch, "float16", None)
    if device == "mps":
        return getattr(torch, "float16", None)
    return getattr(torch, "float32", None)


def _load_quant_config(device: str, recipe: dict[str, Any], compute_dtype: Any) -> Any | None:
    """仅在 CUDA 且配方指定 quantization_bit 为 4 或 '4' 时启用 NF4；缺包时告警并回退。"""
    if device != "cuda" or recipe.get("quantization_bit") not in (
        QUANT_BITS_4BIT,
        str(QUANT_BITS_4BIT),
    ):
        return None
    try:
        spec = importlib.util.find_spec("bitsandbytes")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        print(
            "警告：配方要求 4-bit 量化但未安装 bitsandbytes，回退为非量化加载",
            file=sys.stderr,
            flush=True,
        )
        return None
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        print(
            f"警告：无法导入 BitsAndBytesConfig（{exc}），回退为非量化加载",
            file=sys.stderr,
            flush=True,
        )
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def _build_load_options(device: str, recipe: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    compute_dtype = _select_dtype(device, recipe)
    quant_config = _load_quant_config(device, recipe, compute_dtype)
    kwargs: dict[str, Any] = {"trust_remote_code": True, "dtype": compute_dtype}
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        kwargs["device_map"] = {"": PRIMARY_CUDA_DEVICE}
    return kwargs, quant_config is not None


def load(recipe_path: Path | None = None, explicit_adapter: str = "") -> tuple[str, str]:
    target_recipe = recipe_path if recipe_path is not None else resolve_recipe()
    try:
        recipe = yaml.safe_load(target_recipe.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        print(f"读取配方失败：{exc}（退出码 {EXIT_CONFIG}）", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    model_id = recipe.get("model_name_or_path") if isinstance(recipe, dict) else None
    if not model_id:
        print("配方缺少 model_name_or_path", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)

    adapter = resolve_adapter(explicit_adapter)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model_path = _resolve_model_path(str(model_id))
    model_kwargs, quantized = _build_load_options(device, recipe)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        if adapter:
            model = PeftModel.from_pretrained(model, str(adapter))
        if not quantized:
            model = model.to(device)
    except torch.cuda.OutOfMemoryError:
        print("OOM_SERVE：显存不足，改用 CPU 或 4bit 量化（退出码 9）", file=sys.stderr)
        raise SystemExit(EXIT_RUNTIME)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"OOM_SERVE/模型加载失败：{exc}（退出码 9）", file=sys.stderr)
        raise SystemExit(EXIT_RUNTIME)
    adapter_path = str(adapter.relative_to(ROOT)) if adapter else None
    STATE.update(model=model, tokenizer=tokenizer, model_id=model_id,
                 adapter=bool(adapter), adapter_path=adapter_path, device=device)
    return model_id, device


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--idle-timeout", type=int, default=0)
    parser.add_argument("--adapter", default="")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        print(f"端口非法：{args.port}", file=sys.stderr)
        return EXIT_CONFIG
    if args.idle_timeout < 0:
        print(f"空闲超时不能为负数：{args.idle_timeout}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        import uvicorn
    except ImportError:
        print("缺少 uvicorn：pip install -r requirements.txt（退出码 9）", file=sys.stderr)
        return EXIT_RUNTIME

    model_id, device = load(resolve_recipe(), args.adapter)
    STATE["idle_timeout_s"] = args.idle_timeout
    touch_activity()
    start_idle_watchdog(args.idle_timeout)
    print(f"serving {model_id} on http://{args.host}:{args.port}（{device}）", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
