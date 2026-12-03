"""导入：把外部数据登记进工程，或把已有训练脚本接进来。

- `run_import`：jsonl / json / csv → chat JSONL 落 `datasets/source/raw.jsonl`，
  写 `datasets/source/sources.lock`（路径、大小、sha256、时间）与版本快照，
  旧数据不覆盖就消失（AGENTS §2.3）。校验失败的行走报告、不静默丢弃。
  对应 US-DATA-001（登记来源）与 US-DATA-003（字段映射与转换）。
- `wrap_script`：把已有 `train.sh` 接进工程，原脚本一字不改（US-IMPORT-001）。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import workspace
from ftflow.core.errors import EXIT_INTERNAL, EXIT_PARSE, EXIT_SOURCE, FtwError
from ftflow.core.spec import validate_mapping

SOURCE_DIR = "datasets/source"
TARGET = "raw.jsonl"
REPORT = "import.json"
LOCK_FILE = "sources.lock"
SNAPSHOT_PREFIX = "v"
PROJECT_YAML = "project.yaml"
WRAPPER_META = "train/wrapper.json"
ENV_EXAMPLE = ".env.example"
ALIASES = {
    "prompt": ("prompt", "instruction", "question", "input", "问题", "提问", "用户输入"),
    "response": ("response", "output", "answer", "completion", "答案", "回答", "回复"),
}
SHAREGPT_ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}
EXIT_RUNTIME = EXIT_INTERNAL

# 脚本里常见的写法：key=value、--key value、--key=value。
MODEL_KEYS = (
    "model_name_or_path",
    "pretrained_model_name_or_path",
    "MODEL_ID",
    "BASE_MODEL",
    "model",
)
DATA_KEYS = (
    "dataset_dir",
    "dataset",
    "train_file",
    "data_path",
    "data_dir",
)
HYPER_KEYS: dict[str, tuple[str, ...]] = {
    "lr": ("learning_rate", "lr", "LR"),
    "epochs": ("num_train_epochs", "epochs", "EPOCHS"),
    "batch_size": ("per_device_train_batch_size", "batch_size", "BATCH_SIZE"),
    "grad_accum": ("gradient_accumulation_steps", "grad_accum", "GRAD_ACCUM"),
}
BACKEND_KEYS: dict[str, tuple[str, ...]] = {
    "lora_rank": ("lora_rank", "LORA_R"),
    "cutoff_len": ("cutoff_len", "CUTOFF_LEN"),
    "max_steps": ("max_steps", "MAX_STEPS"),
}
ENV_USE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
ENV_ASSIGN = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", re.MULTILINE)
# 包装器模板靠字面替换拼脚本名：名字先卡死在安全字符集里，才能同时当文件名与 Python 字面量。
SCRIPT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

WRAPPER_TEMPLATE = '''#!/usr/bin/env python3
"""包装器：以子进程方式跑原训练脚本，透传输出与退出码。

只依赖标准库；不 import ftflow（生成物契约 G1）。
原脚本按原名放在同目录，本文件不改动它。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# __SCRIPT_NAME__ 由导入器用 repr() 填入合法字符串字面量，本模板不改这一行的形态。
DEFAULT_SCRIPT = ROOT / "train" / __SCRIPT_NAME__
EXIT_CONFIG = 2


def pick_script() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).expanduser().resolve()
    return DEFAULT_SCRIPT


def command_for(script: Path) -> list[str]:
    if script.suffix == ".sh":
        return ["bash", str(script)]
    if script.suffix == ".py":
        return [sys.executable, str(script)]
    return [str(script)]


def main() -> int:
    script = pick_script()
    if not script.is_file():
        print(f"找不到原脚本：{script}", file=sys.stderr)
        return EXIT_CONFIG
    completed = subprocess.run(
        command_for(script), cwd=str(ROOT), env=dict(os.environ), check=False
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _pick(row: dict[str, Any], field: str) -> str | None:
    for key in ALIASES[field]:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _normalize_conversations(conversations: Any) -> dict[str, Any] | None:
    """ShareGPT conversations（from: human/user & gpt/assistant, value）→ messages。"""
    if not isinstance(conversations, list) or not conversations:
        return None
    mapped: list[dict[str, str]] = []
    for item in conversations:
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("from") or item.get("role") or "").strip().lower()
        role = SHAREGPT_ROLES.get(raw_role)
        raw_text = item.get("value") if "value" in item else item.get("content")
        if role is None or not isinstance(raw_text, str) or not raw_text.strip():
            continue
        mapped.append({"role": role, "content": raw_text.strip()})
    roles = {entry["role"] for entry in mapped}
    if "user" not in roles or "assistant" not in roles:
        raise ValueError("conversations 里必须同时有 human/user 与 gpt/assistant")
    return {"messages": mapped}


def normalize(row: dict[str, Any]) -> dict[str, Any]:
    """统一成 messages；兼容 messages、ShareGPT conversations、Alpaca 及中文问答列名。"""
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        roles = {message.get("role") for message in messages if isinstance(message, dict)}
        if "user" not in roles or "assistant" not in roles:
            raise ValueError("messages 里必须同时有 user 与 assistant")
        return {"messages": messages}
    if "conversations" in row:
        converted = _normalize_conversations(row.get("conversations"))
        if converted is not None:
            return converted
    instruction = row.get("instruction")
    extra_input = row.get("input")
    if (
        isinstance(instruction, str)
        and instruction.strip()
        and isinstance(extra_input, str)
        and extra_input.strip()
    ):
        prompt: str | None = f"{instruction.strip()}\n{extra_input.strip()}"
    else:
        prompt = _pick(row, "prompt")
    response = _pick(row, "response")
    if not prompt or not response:
        raise ValueError("缺少 prompt/response（或 instruction/output、问题/答案）")
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    }


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FtwError(
                    f"{path.name}:{number} JSON 解析失败：{exc.msg}", code=EXIT_PARSE
                ) from exc
            if not isinstance(row, dict):
                raise FtwError(f"{path.name}:{number} 每行必须是 JSON 对象", code=EXIT_PARSE)
            yield row


def _iter_json(path: Path) -> Iterator[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FtwError(f"{path.name} 不是合法 JSON：{exc.msg}", code=EXIT_PARSE) from exc
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise FtwError(f"{path.name} 顶层必须是对象或对象数组", code=EXIT_PARSE)
    yield from data


def _iter_csv(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise FtwError(f"{path.name} 没有表头", code=EXIT_PARSE)
        yield from reader


def detect(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix == ".csv":
        return "csv"
    raise FtwError(f"不认识的格式：{suffix or '无后缀'}", hint="用 --format jsonl|json|csv 指定")


def _write_yaml_atomic(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    os.replace(temp, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_sources_lock(project_dir: Path) -> list[dict[str, Any]]:
    """读 datasets/source/sources.lock；没有或坏掉都当空表。"""
    path = project_dir / SOURCE_DIR / LOCK_FILE
    if not path.is_file():
        return []
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return []
    if not isinstance(payload, dict):
        return []
    sources = payload.get("sources")
    if not isinstance(sources, list):
        return []
    return [item for item in sources if isinstance(item, dict)]


def write_sources_lock(project_dir: Path, entries: list[dict[str, Any]]) -> Path:
    """写 datasets/source/sources.lock：每个来源记 path/size/sha256/时间。

    同 id 覆盖、不同 id 保留；这是来源登记表的唯一写入口（US-DATA-001）。
    """
    merged: dict[str, dict[str, Any]] = {}
    for item in read_sources_lock(project_dir):
        merged[str(item.get("id", ""))] = item
    for entry in entries:
        merged[str(entry.get("id", ""))] = entry
    payload = {
        "version": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sources": list(merged.values()),
    }
    path = project_dir / SOURCE_DIR / LOCK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _next_version(base: Path) -> int:
    highest = 0
    for entry in base.glob(f"{SNAPSHOT_PREFIX}*"):
        suffix = entry.name[len(SNAPSHOT_PREFIX) :]
        if entry.is_dir() and suffix.isdigit():
            highest = max(highest, int(suffix))
    return highest + 1


def snapshot_raw(project_dir: Path) -> str | None:
    """覆盖前给现有 raw.jsonl 留版本快照：datasets/source/v<NNN>/raw.jsonl。

    旧数据不许凭空消失（AGENTS §2.3）。返回快照的工程内相对路径。
    """
    target = project_dir / SOURCE_DIR / TARGET
    if not target.is_file() or target.stat().st_size == 0:
        return None
    base = project_dir / SOURCE_DIR
    number = _next_version(base)
    folder = base / f"{SNAPSHOT_PREFIX}{number:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, folder / TARGET)
    return f"{SOURCE_DIR}/{folder.name}/{TARGET}"


def _find_registered(project_dir: Path, digest: str) -> dict[str, Any] | None:
    for item in read_sources_lock(project_dir):
        # kind=collected 是收集来的来源（Agent 的 collect），不是导入目标；
        # 拿它当「已导入」会让新文件永远进不了 raw.jsonl。
        if item.get("kind") == "collected":
            continue
        if item.get("sha256") == digest:
            return item
    return None


def _register(project_dir: Path, entry: dict[str, Any], snapshot: str | None) -> None:
    """登记来源：旧 raw 改成快照 id，新条目占 raw。"""
    entries: list[dict[str, Any]] = []
    for old in read_sources_lock(project_dir):
        if old.get("id") != "raw":
            entries.append(old)
        elif snapshot:
            moved = dict(old)
            moved["id"] = f"raw_{Path(snapshot).parent.name}"
            moved["path"] = snapshot
            entries.append(moved)
    entries.append(entry)
    write_sources_lock(project_dir, entries)


def _set_raw_source(raw: dict[str, Any], relative_path: str) -> None:
    """把 data.sources 里 id=raw 的那条指向登记的路径。"""
    data = raw.get("data")
    if not isinstance(data, dict):
        return
    sources = data.get("sources")
    if not isinstance(sources, list):
        return
    for source in sources:
        if isinstance(source, dict) and source.get("id") == "raw":
            source["path"] = relative_path
            return


def write_project_sources(project_dir: Path, relative_path: str) -> bool:
    """把登记的来源写回 project.yaml 的 data.sources（原子替换，保持 Spec 合法）。"""
    manifest = project_dir / PROJECT_YAML
    if not manifest.is_file():
        return False
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return False
    data = raw.get("data")
    if not isinstance(data, dict):
        return False
    sources = data.get("sources")
    if not isinstance(sources, list):
        return False
    updated: list[Any] = []
    found = False
    for source in sources:
        if isinstance(source, dict) and source.get("id") == "raw":
            updated.append({**source, "path": relative_path})
            found = True
        else:
            updated.append(source)
    if not found:
        updated.insert(0, {"id": "raw", "type": "local", "path": relative_path})
    raw["data"]["sources"] = updated
    _write_yaml_atomic(manifest, raw)
    return True


def _duplicate_report(source: Path, known: dict[str, Any]) -> dict[str, Any]:
    """同一文件已登记：不重复拷贝，只报历史副本在哪。"""
    return {
        "source": str(source),
        "format": known.get("format", ""),
        "target": known.get("path", f"{SOURCE_DIR}/{TARGET}"),
        "rows": int(known.get("rows", 0)),
        "rejected": 0,
        "rejected_samples": [],
        "sha256": known.get("sha256", ""),
        "source_sha256": known.get("sha256", ""),
        "snapshot": None,
        "sources_lock": f"{SOURCE_DIR}/{LOCK_FILE}",
        "status": "duplicate",
        "message": "已登记，哈希一致，未重复拷贝",
        "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def run_import(project_dir: Path, source: Path, fmt: str | None = None) -> dict[str, Any]:
    """导入外部数据到 datasets/source/raw.jsonl，并登记来源。

    覆盖前先给旧数据留快照；同一文件再导一次不重复拷贝（US-DATA-001）。
    """
    if not source.is_file():
        raise FtwError(f"数据源不存在：{source}", code=EXIT_SOURCE)
    source_digest = _sha256_file(source)
    known = _find_registered(project_dir, source_digest)
    if known is not None:
        return _duplicate_report(source, known)

    fmt = fmt or detect(source)
    rows = {"jsonl": _iter_jsonl, "json": _iter_json, "csv": _iter_csv}[fmt](source)

    target = project_dir / SOURCE_DIR / TARGET
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    good_count = 0
    rejected_count = 0
    rejected_samples: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    offset = 1 if fmt == "csv" else 0  # CSV 首行是表头
    try:
        with temp.open("w", encoding="utf-8") as handle:
            for number, row in enumerate(rows, 1):
                try:
                    normalized = normalize(row)
                except ValueError as exc:
                    rejected_count += 1
                    if len(rejected_samples) < 20:
                        rejected_samples.append({"line": number + offset, "reason": str(exc)})
                    continue
                line = json.dumps(normalized, ensure_ascii=False) + "\n"
                handle.write(line)
                digest.update(line.encode("utf-8"))
                good_count += 1
        if good_count == 0:
            temp.unlink(missing_ok=True)
            raise FtwError(
                f"没有可导入的行：{rejected_count} 行被拒",
                code=EXIT_PARSE,
                hint="检查 prompt/response 字段或 messages 角色",
            )
        snapshot = snapshot_raw(project_dir)
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise

    digest_hex = digest.hexdigest()
    entry = {
        "id": "raw",
        "type": "local",
        "path": f"{SOURCE_DIR}/{TARGET}",
        "origin": str(source),
        "format": fmt,
        "size": source.stat().st_size,
        "sha256": source_digest,
        "rows": good_count,
        "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _register(project_dir, entry, snapshot)
    write_project_sources(project_dir, f"{SOURCE_DIR}/{TARGET}")
    report = {
        "source": str(source),
        "format": fmt,
        "target": f"{SOURCE_DIR}/{TARGET}",
        "rows": good_count,
        "rejected": rejected_count,
        "rejected_samples": rejected_samples,
        "sha256": digest_hex,
        "source_sha256": source_digest,
        "snapshot": snapshot,
        "sources_lock": f"{SOURCE_DIR}/{LOCK_FILE}",
        "status": "imported",
        "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (target.parent / REPORT).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _search(text: str, keys: tuple[str, ...]) -> str | None:
    """在脚本文本里找 key=value 或 --key value 形式的值。

    键名忽略大小写（MODEL_ID 与 model_id 都是常见写法），但取值必须是字面量：
    形如 $VAR 的引用不算解析出来，宁可留默认值也不猜。
    """
    for key in keys:
        pattern = (
            rf"(?:--{re.escape(key)}[=\s]+|(?:^|\s){re.escape(key)}\s*[=:]\s*)"
            r"[\"']?([^\s\"'#]+)"
        )
        for match in re.finditer(pattern, text, re.MULTILINE | re.IGNORECASE):
            value = match.group(1)
            if value.startswith("$"):
                continue
            return value
    return None


def _as_number(value: str) -> Any:
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_script(script_path: Path) -> tuple[dict[str, Any], list[str]]:
    """尽力解析脚本里的模型、数据路径与超参；解析不到的留空，不瞎猜。

    返回 (解析到的字段, 没解析到的字段名)。
    """
    text = script_path.read_text(encoding="utf-8", errors="replace")
    model = _search(text, MODEL_KEYS)
    data_path = _search(text, DATA_KEYS)
    hyperparameters: dict[str, Any] = {}
    backend_options: dict[str, Any] = {}
    for target, keys in HYPER_KEYS.items():
        found = _search(text, keys)
        if found is not None:
            hyperparameters[target] = _as_number(found)
    for target, keys in BACKEND_KEYS.items():
        found = _search(text, keys)
        if found is not None:
            backend_options[target] = _as_number(found)
    detected: dict[str, Any] = {}
    if model:
        detected["model"] = model
    if data_path:
        detected["data_path"] = data_path
    if hyperparameters:
        detected["hyperparameters"] = hyperparameters
    if backend_options:
        detected["backend_options"] = backend_options
    missing: list[str] = []
    if model is None:
        missing.append("model")
    if data_path is None:
        missing.append("data_path")
    missing += [f"hyperparameters.{key}" for key in HYPER_KEYS if key not in hyperparameters]
    missing += [f"backend_options.{key}" for key in BACKEND_KEYS if key not in backend_options]
    return detected, missing


def _env_names(script_path: Path) -> list[str]:
    """脚本用到的环境变量名（只有名字，没有值）。"""
    text = script_path.read_text(encoding="utf-8", errors="replace")
    names: set[str] = set()
    for match in ENV_USE.finditer(text):
        names.add(match.group(1) or match.group(2))
    for match in ENV_ASSIGN.finditer(text):
        name = match.group(1)
        if name.isupper():
            names.add(name)
    return sorted(names)


def _write_env_example(project_dir: Path, names: list[str]) -> Path:
    """写 .env.example：只列变量名，绝不写真实值（AGENTS §2.1 #1）。"""
    lines = [
        "# 由 ftflow import --from 生成：这里只有变量名，没有真实值。",
        "# 复制成 .env 再填值；.env 不要提交（AGENTS §2.1 #1）。",
    ]
    lines += [f"{name}=" for name in names]
    path = project_dir / ENV_EXAMPLE
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _map_data_path(project_dir: Path, value: str) -> str | None:
    """脚本里的数据路径只有落在工程内且存在时才写进 Spec（绝对路径会被 verify 判越界）。"""
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None
    if not (project_dir / candidate).exists():
        return None
    return candidate.as_posix()


def _apply_detected(raw: dict[str, Any], detected: dict[str, Any], project_dir: Path) -> None:
    """把解析到的模型/数据/超参写进 Spec；没解析到的字段保持原样。"""
    model = detected.get("model")
    if model:
        spec_model = raw.get("model")
        if isinstance(spec_model, dict):
            spec_model["id"] = model
    training = raw.get("training")
    if isinstance(training, dict):
        hyperparameters = training.get("hyperparameters")
        if not isinstance(hyperparameters, dict):
            hyperparameters = {}
            training["hyperparameters"] = hyperparameters
        hyperparameters.update(detected.get("hyperparameters") or {})
        options = training.get("backend_options")
        if not isinstance(options, dict):
            options = {}
            training["backend_options"] = options
        options.update(detected.get("backend_options") or {})
    data_path = detected.get("data_path")
    if data_path:
        mapped = _map_data_path(project_dir, data_path)
        if mapped:
            _set_raw_source(raw, mapped)


def _ensure_skeleton(project_dir: Path) -> None:
    """工程不存在就按目录契约建一个：复用 workspace 的生成流程，产物与 ftflow new 一致。"""
    if (project_dir / PROJECT_YAML).is_file():
        return
    if project_dir.parent.name != "projects":
        raise FtwError(
            f"包装工程要放在 <workspace>/projects/<name>：{project_dir}",
            hint="先 ftflow init，再 ftflow import <name> --from ./train.sh",
        )
    workspace.new_project(project_dir.parent.parent, project_dir.name, goal=None, model=None)


def _validated_script_name(script_file: Path) -> str:
    """脚本名进包装器模板前先校验：含引号等字符会拼出语法坏的 train.py（EXIT_SOURCE=4）。"""
    name = script_file.name
    if not SCRIPT_NAME_RE.fullmatch(name):
        raise FtwError(
            f"脚本名不安全：{name!r}",
            code=EXIT_SOURCE,
            hint="脚本名只允许字母、数字、点、下划线与连字符；改名后再 ftflow import --from",
        )
    return name


def wrap_script(
    project_dir: Path, script_path: Path | str, script: Path | None = None
) -> dict[str, Any]:
    """把已有训练脚本接进工程（US-IMPORT-001）。

    两种调用都支持：
    - wrap_script(project_dir, script_path)   —— 直接给工程目录
    - wrap_script(root, name, script_path)    —— 给 workspace 根与工程名

    原脚本一字不改：复制进 train/ 并核对前后哈希；工程内的 train/train.py
    只是转发器。解析出的模型/数据/超参写进 project.yaml，解析不到就留默认值。
    """
    if script is not None:
        project_dir = Path(project_dir) / "projects" / str(script_path)
        script_file = Path(script)
    else:
        script_file = Path(script_path)
    if not script_file.is_file():
        raise FtwError(f"脚本不存在：{script_file}", code=EXIT_SOURCE)
    # 坏名字在建工程之前就拒绝：不留半个骨架，也不产生语法坏的包装器。
    _validated_script_name(script_file)
    before = _sha256_file(script_file)
    _ensure_skeleton(project_dir)
    manifest = project_dir / PROJECT_YAML
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise FtwError(f"project.yaml 不是映射：{manifest}", code=EXIT_PARSE)
    detected, missing = parse_script(script_file)
    _apply_detected(raw, detected, project_dir)
    errors = validate_mapping(raw)
    if errors:
        raise FtwError(
            f"包装后的 project.yaml 校验失败：{errors[0]}",
            hint="检查从脚本解析出的字段，或手工改 project.yaml",
        )
    _write_yaml_atomic(manifest, raw)

    target = project_dir / "train" / f"original_{script_file.name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(script_file, target)
    after = _sha256_file(script_file)
    if before != after:
        raise FtwError("原脚本哈希发生变化，已中止包装", code=EXIT_RUNTIME)

    # 校验已保证名字安全；repr() 是双保险，保证插入的一定是合法 Python 字面量。
    (project_dir / "train" / "train.py").write_text(
        WRAPPER_TEMPLATE.replace("__SCRIPT_NAME__", repr(target.name)), encoding="utf-8"
    )
    env_names = _env_names(script_file)
    _write_env_example(project_dir, env_names)
    meta = {
        "project": str(project_dir),
        "script": str(target.relative_to(project_dir)),
        "origin": str(script_file),
        "sha256": before,
        "original_sha256": before,
        "wrapper": "train/train.py",
        "env_example": ENV_EXAMPLE,
        "detected": detected,
        "not_detected": missing,
        "env_names": env_names,
        "wrapped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (project_dir / WRAPPER_META).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta
