#!/usr/bin/env python3
"""评测：基座 vs adapter 的 loss/PPL 与字符级 F1。不 import ftflow（G1）。

用 recipes/llamafactory_sft.yaml 里的 model_name_or_path 作基座；
artifacts/adapters 存在就加载 LoRA。结果写 reports/evaluation.json。

`--adapter` 可以指向别的实验目录（sweep 的产物在 experiments/sweeps/<key>/exp-NNN/），
路径相对工程根；不传就是原来的 artifacts/adapters。给的是 exp-NNN 的父目录时
自动取编号最大且真有 adapter_config.json 的那份。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import torch
    import yaml
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:
    # 推理依赖没装是环境问题，不是评测失败：给 PRD §10.4 的 10（环境预检失败）。
    print(
        f"缺少推理依赖：{exc}；请在装了 torch/transformers/peft 的环境里跑"
        "（退出码 10）",
        file=sys.stderr,
    )
    raise SystemExit(10) from exc
ROOT = Path(__file__).resolve().parent
TRAIN_RECIPE = ROOT / "train" / "recipe.yaml"
FALLBACK_RECIPE = ROOT / "recipes" / "llamafactory_sft.yaml"
RECIPE = TRAIN_RECIPE
DEFAULT_ADAPTER = "artifacts/adapters"
TEST = ROOT / "datasets" / "validated" / "test.jsonl"
REPORT = ROOT / "reports" / "evaluation.json"

EXIT_CONFIG = 2
EXIT_DATA = 3
EXIT_RUNTIME = 9
MAX_NEW_TOKENS = 256
MIN_NEW_TOKENS = 16
MAX_ALLOWED_NEW_TOKENS = 2048


def _load_runtime() -> Any:
    path = ROOT / "_runtime.py"
    spec = importlib.util.spec_from_file_location("_ftflow_project_runtime", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载项目运行时模块：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_runtime = _load_runtime()
QUANT_BITS_4BIT = _runtime.QUANT_BITS_4BIT
PRIMARY_CUDA_DEVICE = _runtime.PRIMARY_CUDA_DEVICE


def fail(message: str, code: int) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


def resolve_recipe() -> Path:
    """优先读 train/recipe.yaml，不存在再回退 recipes/llamafactory_sft.yaml。"""
    return Path(_runtime.resolve_recipe(ROOT))


def _read_workspace_cache_root(ws_dir: Path) -> Path | None:
    return _runtime.read_workspace_cache_root(ws_dir)


_append_unique = _runtime._append_unique
_find_model_in_root = _runtime._find_model_in_root
_safe_direct_candidate = _runtime._safe_direct_candidate


def _resolve_model_path(model_id: str) -> str:
    return str(_runtime.resolve_model_path(model_id, ROOT))


def _select_dtype(device: str, recipe: dict[str, Any]) -> Any:
    return _runtime.select_dtype(torch, device, recipe)


def _load_quant_config(device: str, recipe: dict[str, Any], compute_dtype: Any) -> Any | None:
    return _runtime.load_quant_config(device, recipe, compute_dtype)


def _build_load_options(device: str, recipe: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    result: tuple[dict[str, Any], bool] = _runtime.build_load_options(torch, device, recipe)
    return result


def _load_recipe() -> tuple[dict[str, Any], str]:
    try:
        recipe = yaml.safe_load(resolve_recipe().read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        fail(f"读取配方失败：{exc}（退出码 {EXIT_CONFIG}）", EXIT_CONFIG)
    raw_model = (
        recipe.get("model_name_or_path") or recipe.get("model")
        if isinstance(recipe, dict)
        else None
    )
    if not isinstance(raw_model, str) or not raw_model.strip():
        fail("配方缺少有效的 model_name_or_path 或 model", EXIT_CONFIG)
    return recipe, raw_model.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评测基座与 adapter")
    parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER,
        help="adapter 目录（相对工程根），默认 %(default)s",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help=f"单条回答最大生成 token 数（{MIN_NEW_TOKENS}..{MAX_ALLOWED_NEW_TOKENS}），默认 %(default)s",
    )
    args = parser.parse_args()
    if not MIN_NEW_TOKENS <= args.max_new_tokens <= MAX_ALLOWED_NEW_TOKENS:
        fail(
            f"--max-new-tokens 必须在 {MIN_NEW_TOKENS}..{MAX_ALLOWED_NEW_TOKENS} 之间：{args.max_new_tokens}（退出码 {EXIT_CONFIG}）",
            EXIT_CONFIG,
        )
    return args


def resolve_adapter(value: str) -> Path:
    """adapter 必须是工程内的相对路径：越界的路径直接拒绝（§2.4 #4）。"""
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        fail(f"adapter 路径越出工程目录：{value}（退出码 {EXIT_CONFIG}）", EXIT_CONFIG)
    return path


def _is_safe_adapter_dir(adapter: Path, root_resolved: Path) -> bool:
    return bool(_runtime.is_safe_adapter_dir(adapter, root_resolved))


def newest_adapter(base: Path) -> Path | None:
    """编号最大且真有 adapter_config.json 的 exp-NNN（拒绝越界与软链）。"""
    result: Path | None = _runtime.newest_adapter(base, ROOT)
    return result


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        fail(f"缺少测试集：{path.relative_to(ROOT)}（退出码 {EXIT_DATA}）", EXIT_DATA)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        fail("测试集为空", EXIT_DATA)
    return rows


def chat_template(
    tokenizer: Any, messages: list[dict[str, Any]], add_generation_prompt: bool
) -> list[int]:
    ids: list[int] = _runtime.chat_template(tokenizer, messages, add_generation_prompt)
    return ids


def split_conversation(row: dict[str, Any]) -> tuple[list[dict[str, str]], str, str]:
    """锚定最后一条非空 assistant 消息，保留其前全部 system/多轮历史。"""
    messages = row.get("messages")
    if not isinstance(messages, list):
        return [], "", ""
    last_assistant_idx = -1
    for idx, message in enumerate(messages):
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and isinstance(message.get("content"), str)
            and message["content"].strip()
        ):
            last_assistant_idx = idx
    if last_assistant_idx < 0:
        return [], "", ""
    prompt_messages: list[dict[str, str]] = []
    last_user = ""
    for message in messages[:last_assistant_idx]:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            continue
        prompt_messages.append({"role": role, "content": content})
        if role == "user" and content.strip():
            last_user = content
    if not last_user:
        return [], "", ""
    gold = str(messages[last_assistant_idx]["content"])
    return prompt_messages, last_user, gold


def split_messages(row: dict[str, Any]) -> tuple[str, str]:
    """兼容旧调用方：返回 (最后一个前置 user 文本, 末条 assistant 文本)。"""
    _, last_user, gold = split_conversation(row)
    return last_user, gold


def char_f1(prediction: str, gold: str) -> float:
    """字符袋 F1：中文客服场景不依赖分词器，按字交集算。"""
    predicted = Counter(prediction.replace(" ", ""))
    expected = Counter(gold.replace(" ", ""))
    if not predicted or not expected:
        return 0.0
    overlap = sum((predicted & expected).values())
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def answer_loss(
    model: Any, tokenizer: Any, prompt_messages: list[dict[str, str]], gold: str, device: str
) -> float:
    prompt_ids = chat_template(tokenizer, prompt_messages, add_generation_prompt=True)
    answer_ids = tokenizer(gold, add_special_tokens=False).input_ids
    if not answer_ids:
        return 0.0
    input_ids = torch.tensor([prompt_ids + answer_ids], device=device)
    labels = torch.tensor(
        [[-100] * len(prompt_ids) + answer_ids], device=device
    )
    with torch.no_grad():
        output = model(input_ids=input_ids, labels=labels)
    return float(output.loss)


def generate(
    model: Any,
    tokenizer: Any,
    prompt_messages: list[dict[str, str]],
    device: str,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:
    prompt_ids = chat_template(tokenizer, prompt_messages, True)
    input_ids = torch.tensor([prompt_ids], device=device)
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(generated[0][len(prompt_ids) :], skip_special_tokens=True)
    return text.strip()


def evaluate(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: str,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict[str, Any]:
    losses, f1s, samples = [], [], []
    for row in rows:
        prompt_messages, prompt, gold = split_conversation(row)
        if not prompt_messages or not prompt or not gold:
            continue
        loss = answer_loss(model, tokenizer, prompt_messages, gold, device)
        answer = generate(model, tokenizer, prompt_messages, device, max_new_tokens=max_new_tokens)
        score = char_f1(answer, gold)
        turns = sum(1 for msg in prompt_messages if msg.get("role") == "user")
        losses.append(loss)
        f1s.append(score)
        samples.append(
            {
                "prompt": prompt,
                "gold": gold,
                "answer": answer,
                "f1": round(score, 4),
                "turns": turns,
            }
        )
    mean_loss = sum(losses) / len(losses) if losses else 0.0
    return {
        "rows": len(losses),
        "loss": round(mean_loss, 4),
        "ppl": round(math.exp(min(mean_loss, 20)), 4),
        "char_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "samples": samples,
    }


def _evaluate_section(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]], device: str, max_new_tokens: int
) -> dict[str, Any]:
    if max_new_tokens == MAX_NEW_TOKENS:
        return evaluate(model, tokenizer, rows, device)
    return evaluate(model, tokenizer, rows, device, max_new_tokens=max_new_tokens)


def _write_report(result: dict[str, Any], row_count: int) -> None:
    result["rows"] = row_count
    result["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{REPORT.relative_to(ROOT)}")


def _run_eval_models(
    model_id: str,
    adapter: Path,
    rows: list[dict[str, Any]],
    recipe: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model_path = _resolve_model_path(model_id)
    model_kwargs, quantized = _build_load_options(device, recipe)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    if not quantized:
        base = base.to(device)
    root_resolved = ROOT.resolve()
    adapter_resolved = adapter.resolve()
    if not adapter_resolved.is_relative_to(root_resolved):
        fail(f"adapter 路径越出工程目录：{args.adapter}（退出码 {EXIT_CONFIG}）", EXIT_CONFIG)
    result: dict[str, Any] = {
        "model": model_id,
        "device": device,
        "adapter": str(adapter_resolved.relative_to(root_resolved)),
        "max_new_tokens": args.max_new_tokens,
    }
    print(f"评测基座 {model_id}（{len(rows)} 行，{device}）", flush=True)
    result["base"] = _evaluate_section(base, tokenizer, rows, device, args.max_new_tokens)
    if _is_safe_adapter_dir(adapter_resolved, root_resolved):
        tuned = PeftModel.from_pretrained(base, str(adapter_resolved))
        if not quantized:
            tuned = tuned.to(device)
        print("评测 adapter", flush=True)
        result["finetuned"] = _evaluate_section(tuned, tokenizer, rows, device, args.max_new_tokens)
        result["delta"] = {
            "loss": round(result["finetuned"]["loss"] - result["base"]["loss"], 4),
            "char_f1": round(
                result["finetuned"]["char_f1"] - result["base"]["char_f1"], 4
            ),
        }
    else:
        print(f"未找到 adapter（{args.adapter}），只评测基座", flush=True)
    return result


def main() -> int:
    args = parse_args()
    adapter = resolve_adapter(args.adapter)
    if adapter.is_dir() and not (adapter / "adapter_config.json").is_file():
        newest = newest_adapter(adapter)
        if newest:
            adapter = newest
    recipe, model_id = _load_recipe()
    rows = read_jsonl(TEST)
    try:
        result = _run_eval_models(model_id, adapter, rows, recipe, args)
    except (OSError, ValueError, RuntimeError) as exc:
        fail(f"评测失败：{exc}（退出码 {EXIT_RUNTIME}）", EXIT_RUNTIME)
    _write_report(result, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
