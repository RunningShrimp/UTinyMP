#!/usr/bin/env python3
"""评测：基座 vs adapter 的 loss/PPL 与字符级 F1。不 import ftflow（G1）。

用 recipes/llamafactory_sft.yaml 里的 model_name_or_path 作基座；
artifacts/adapters 存在就加载 LoRA。结果写 reports/evaluation.json。
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
RECIPE = ROOT / "recipes" / "llamafactory_sft.yaml"
ADAPTER = ROOT / "artifacts" / "adapters"
TEST = ROOT / "datasets" / "validated" / "test.jsonl"
REPORT = ROOT / "reports" / "evaluation.json"

EXIT_CONFIG = 2
EXIT_DATA = 3
EXIT_RUNTIME = 9
MAX_NEW_TOKENS = 48


def fail(message: str, code: int) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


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


def chat_template(tokenizer, messages: list[dict], add_generation_prompt: bool) -> list[int]:
    # transformers 5 默认返回 BatchEncoding，显式要 list[int]。
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=False,
    )
    return [int(token) for token in ids]


def split_messages(row: dict) -> tuple[str, str]:
    messages = row.get("messages") or []
    prompt, gold = "", ""
    for message in messages:
        if message.get("role") == "user":
            prompt = message.get("content", "")
        elif message.get("role") == "assistant":
            gold = message.get("content", "")
    return prompt, gold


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


def answer_loss(model, tokenizer, prompt: str, gold: str, device: str) -> float:
    prompt_ids = chat_template(
        tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True
    )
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


def generate(model, tokenizer, prompt: str, device: str) -> str:
    prompt_ids = chat_template(tokenizer, [{"role": "user", "content": prompt}], True)
    input_ids = torch.tensor([prompt_ids], device=device)
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(generated[0][len(prompt_ids) :], skip_special_tokens=True)
    return text.strip()


def evaluate(model, tokenizer, rows: list[dict], device: str) -> dict:
    losses, f1s, samples = [], [], []
    for row in rows:
        prompt, gold = split_messages(row)
        if not prompt or not gold:
            continue
        loss = answer_loss(model, tokenizer, prompt, gold, device)
        answer = generate(model, tokenizer, prompt, device)
        score = char_f1(answer, gold)
        losses.append(loss)
        f1s.append(score)
        samples.append(
            {"prompt": prompt, "gold": gold, "answer": answer, "f1": round(score, 4)}
        )
    mean_loss = sum(losses) / len(losses) if losses else 0.0
    return {
        "rows": len(losses),
        "loss": round(mean_loss, 4),
        "ppl": round(math.exp(min(mean_loss, 20)), 4),
        "char_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "samples": samples,
    }


def main() -> int:
    try:
        recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        fail(f"读取配方失败：{exc}（退出码 {EXIT_CONFIG}）", EXIT_CONFIG)
    model_id = recipe.get("model_name_or_path")
    if not model_id:
        fail("配方缺少 model_name_or_path", EXIT_CONFIG)
    rows = read_jsonl(TEST)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True
        ).to(device)
        result = {"model": model_id, "device": device}
        print(f"评测基座 {model_id}（{len(rows)} 行，{device}）", flush=True)
        result["base"] = evaluate(base, tokenizer, rows, device)

        if ADAPTER.is_dir():
            tuned = PeftModel.from_pretrained(base, str(ADAPTER)).to(device)
            print("评测 adapter", flush=True)
            result["finetuned"] = evaluate(tuned, tokenizer, rows, device)
            result["delta"] = {
                "loss": round(result["finetuned"]["loss"] - result["base"]["loss"], 4),
                "char_f1": round(
                    result["finetuned"]["char_f1"] - result["base"]["char_f1"], 4
                ),
            }
        else:
            print("未找到 adapter，只评测基座", flush=True)
    except (OSError, ValueError, RuntimeError) as exc:
        fail(f"评测失败：{exc}（退出码 {EXIT_RUNTIME}）", EXIT_RUNTIME)

    result["rows"] = len(rows)
    result["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
