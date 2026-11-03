#!/usr/bin/env python3
"""推理服务：基座 + LoRA adapter，暴露 /health 与 /v1/chat/completions。

独立进程，不 import ftflow（G1）。依赖 fastapi/uvicorn/transformers/peft。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
RECIPE = ROOT / "recipes" / "llamafactory_sft.yaml"
ADAPTER = ROOT / "artifacts" / "adapters"

EXIT_CONFIG = 2
EXIT_RUNTIME = 9

app = FastAPI(title="ftflow serve")
STATE: dict[str, Any] = {}


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    max_tokens: int = 128
    temperature: float = 0.0


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": STATE.get("model_id"),
        "adapter": bool(STATE.get("adapter")),
        "device": STATE.get("device"),
    }


@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest) -> dict[str, Any]:
    tokenizer = STATE["tokenizer"]
    model = STATE["model"]
    prompt_ids = tokenizer.apply_chat_template(
        [message.model_dump() for message in request.messages],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    with torch.no_grad():
        output = model.generate(
            input_ids=torch.tensor([prompt_ids], device=STATE["device"]),
            max_new_tokens=request.max_tokens,
            do_sample=request.temperature > 0,
            temperature=max(request.temperature, 1e-5),
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][len(prompt_ids) :]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return {
        "model": "ftflow-serve",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": int(generated.shape[-1]),
            "total_tokens": len(prompt_ids) + int(generated.shape[-1]),
        },
    }


def load(recipe_path: Path) -> tuple[str, str]:
    try:
        recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        print(f"读取配方失败：{exc}（退出码 {EXIT_CONFIG}）", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)
    model_id = recipe.get("model_name_or_path")
    if not model_id:
        print("配方缺少 model_name_or_path", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
        if ADAPTER.is_dir():
            model = PeftModel.from_pretrained(model, str(ADAPTER))
        model = model.to(device)
    except torch.cuda.OutOfMemoryError:
        print("OOM_SERVE：显存不足，改用 CPU 或 4bit 量化（退出码 9）", file=sys.stderr)
        raise SystemExit(EXIT_RUNTIME)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"OOM_SERVE/模型加载失败：{exc}（退出码 9）", file=sys.stderr)
        raise SystemExit(EXIT_RUNTIME)
    STATE.update(model=model, tokenizer=tokenizer, model_id=model_id,
                 adapter=ADAPTER.is_dir(), device=device)
    return model_id, device


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        print(f"端口非法：{args.port}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        import uvicorn
    except ImportError:
        print("缺少 uvicorn：pip install -r requirements.txt（退出码 9）", file=sys.stderr)
        return EXIT_RUNTIME

    model_id, device = load(RECIPE)
    print(f"serving {model_id} on http://{args.host}:{args.port}（{device}）", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
