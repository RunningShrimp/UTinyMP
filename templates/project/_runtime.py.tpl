#!/usr/bin/env python3
"""生成工程共享运行时辅助（独立模块，不 import ftflow，满足 G1–G6）。

供 eval.py 与 serve/app.py 复用：配方回退、双源模型缓存解析、推理精度与
4-bit 量化配置、软链安全 adapter 查找以及 chat template 编码。
所有函数均为无状态纯辅助（显式接收 root / torch_mod）。
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

TRAIN_RECIPE_REL = Path("train") / "recipe.yaml"
FALLBACK_RECIPE_REL = Path("recipes") / "llamafactory_sft.yaml"
FALLBACK_RECIPE_CANDIDATES = (
    FALLBACK_RECIPE_REL,
    Path("recipes") / "unsloth_trl.yaml",
    Path("recipes") / "mlx_lora.yaml",
)
QUANT_BITS_4BIT = 4
PRIMARY_CUDA_DEVICE = 0


def resolve_recipe(root: Path) -> Path:
    """优先读非软链 train/recipe.yaml，否则按多引擎配方候选依次回退。"""
    primary = root / TRAIN_RECIPE_REL
    if not primary.is_symlink() and primary.is_file():
        return primary
    for rel in FALLBACK_RECIPE_CANDIDATES:
        candidate = root / rel
        if not candidate.is_symlink() and candidate.is_file():
            return candidate
    return root / FALLBACK_RECIPE_REL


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


def read_workspace_cache_root(ws_dir: Path) -> Path | None:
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


def _candidate_cache_roots(root: Path) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    seen: set[str] = set()
    if root.parent.name == "projects":
        ws_dir = root.parent.parent
        configured = read_workspace_cache_root(ws_dir)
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


def resolve_model_path(model_id: str, root: Path) -> str:
    """优先解析工作区缓存与本地双源缓存，不依赖平台包（G1）。"""
    local = Path(model_id)
    if local.is_dir():
        return str(local)
    roots = _candidate_cache_roots(root)
    slug = model_id.replace("/", "--")
    for require_config in (True, False):
        for cache_root, kind in roots:
            found = _find_model_in_root(
                cache_root, model_id, slug, require_config=require_config, kind=kind
            )
            if found is not None:
                return str(found)
    if (
        os.environ.get("USE_MODELSCOPE_HUB") == "1"
        and "/" in model_id
        and not model_id.startswith("-")
    ):
        try:
            snapshot_download = importlib.import_module("modelscope").snapshot_download
            downloaded = str(snapshot_download(model_id)).strip()
            if downloaded and not downloaded.startswith("-"):
                return downloaded
        except Exception:  # noqa: BLE001 - 下载失败回退 model_id 交由上游处理
            return model_id
    return model_id


def select_dtype(torch_mod: Any, device: str, recipe: dict[str, Any]) -> Any:
    """按设备与配方选择推理精度，CPU 固定 float32。"""
    if device == "cpu":
        return getattr(torch_mod, "float32", None)
    if recipe.get("bf16"):
        return getattr(torch_mod, "bfloat16", None)
    if recipe.get("fp16"):
        return getattr(torch_mod, "float16", None)
    if device == "cuda":
        is_bf16 = getattr(torch_mod.cuda, "is_bf16_supported", None)
        if callable(is_bf16) and is_bf16():
            return getattr(torch_mod, "bfloat16", None)
        return getattr(torch_mod, "float16", None)
    if device == "mps":
        return getattr(torch_mod, "float16", None)
    return getattr(torch_mod, "float32", None)


def load_quant_config(device: str, recipe: dict[str, Any], compute_dtype: Any) -> Any | None:
    """在 CUDA 且配方指定 quantization_bit=4/'4' 或 load_in_4bit=True 时启用 NF4。"""
    wants_4bit = (
        recipe.get("quantization_bit") in (QUANT_BITS_4BIT, str(QUANT_BITS_4BIT))
        or recipe.get("load_in_4bit") is True
    )
    if device != "cuda" or not wants_4bit:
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


def build_load_options(
    torch_mod: Any, device: str, recipe: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    compute_dtype = select_dtype(torch_mod, device, recipe)
    quant_config = load_quant_config(device, recipe, compute_dtype)
    kwargs: dict[str, Any] = {"trust_remote_code": True, "dtype": compute_dtype}
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        kwargs["device_map"] = {"": PRIMARY_CUDA_DEVICE}
    return kwargs, quant_config is not None


def is_safe_adapter_dir(adapter: Path, root_resolved: Path) -> bool:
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


def newest_adapter(base: Path, root: Path) -> Path | None:
    """编号最大且真有 adapter_config.json 的 exp-NNN（拒绝越界与软链）。"""
    try:
        root_resolved = root.resolve()
        base_resolved = base.resolve()
    except (OSError, RuntimeError):
        return None
    if base.is_symlink() or not base_resolved.is_relative_to(root_resolved):
        return None
    best: tuple[int, Path] | None = None
    for entry in base.iterdir():
        match = re.fullmatch(r"exp-([0-9]+)", entry.name)
        if not match or not is_safe_adapter_dir(entry, root_resolved):
            continue
        number = int(match.group(1))
        if best is None or number > best[0]:
            best = (number, entry.resolve())
    return best[1] if best else None


def chat_template(
    tokenizer: Any, messages: list[dict[str, Any]], add_generation_prompt: bool
) -> list[int]:
    """调用 tokenizer.apply_chat_template 并显式返回 list[int]（兼容 transformers 5）。"""
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=False,
    )
    return [int(token) for token in ids]
