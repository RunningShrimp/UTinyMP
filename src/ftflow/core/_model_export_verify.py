"""模型导出校验、git 防跟踪护栏、adapter 解析、清单哈希与合并产物验收叶模块。

由 `model_export.py` 拆出：
- 严格无环：本模块不得反向 import `model_export.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ftflow.core import paths, runner, template_guard
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.export import EXIT_EXPORT

EXPORT_FORMATS: tuple[str, ...] = ("merged", "gguf", "ollama")
QUANT_OPTIONS: tuple[str, ...] = ("q4_k_m", "q8_0", "f16")
MANIFEST_NAME = "export_manifest.json"
HASH_CHUNK_BYTES = 1 << 20
GIT_TIMEOUT_S = 10
TOKENIZER_FILENAMES: tuple[str, ...] = (
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
)
WEIGHT_PATTERNS: tuple[str, ...] = ("*.safetensors", "*.bin")
QUANT_RECIPE_KEYS: tuple[str, ...] = (
    "quantization_bit",
    "quantization_method",
    "quantization_type",
    "bnb_4bit_quant_type",
    "load_in_4bit",
    "load_in_8bit",
)
_TRUTHY_QUANT_STRINGS = frozenset({"true", "1", "yes"})
GIT_TRACKED_HINT = "权重禁止落入未忽略的 git 路径，请改用默认 artifacts/exports/ 或仓库外目录"
OLLAMA_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def _run_git(cwd: Path, args: list[str]) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_head(project_dir: Path) -> str | None:
    completed = _run_git(project_dir, ["rev-parse", "HEAD"])
    if completed is None or completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def _verify_adapter_dir(project_dir: Path, candidate: Path, raw: str) -> Path:
    resolved = paths.assert_no_symlink_chain(candidate, project_dir)
    if resolved == project_dir.resolve():
        raise FtwError(f"adapter 路径越出工程目录：{raw}", code=EXIT_CONFIG)
    if not resolved.is_dir():
        raise FtwError(
            f"adapter 目录不存在：{raw}",
            code=EXIT_CONFIG,
            hint="检查 --adapter 路径，或先完成一次训练产出 adapter",
        )
    cfg = candidate / "adapter_config.json"
    paths.assert_no_symlink_chain(cfg, project_dir)
    if not cfg.is_file():
        raise FtwError(
            f"adapter 目录缺少 adapter_config.json：{raw}",
            code=EXIT_CONFIG,
            hint="请确认训练已产出有效 LoRA adapter",
        )
    return resolved


def resolve_adapter(project_dir: Path, adapter: str = "") -> Path:
    """解析待导出的 LoRA adapter 目录（校验无软链逃逸与 adapter_config.json）。"""
    raw = adapter.strip()
    if not raw:
        rel = runner.newest_adapter(project_dir)
        if not rel:
            raise FtwError(
                f"工程 {project_dir.name} 未找到可用的训练 adapter",
                code=EXIT_CONFIG,
                hint="先完成一次训练产出 adapter",
            )
        return _verify_adapter_dir(project_dir, project_dir / rel, rel)
    if "\x00" in raw or "\\" in raw:
        raise FtwError(f"非法的 adapter 路径：{adapter}", code=EXIT_CONFIG)
    rel_path = Path(raw)
    if raw in {".", ".."} or rel_path.is_absolute() or ".." in rel_path.parts:
        raise FtwError(f"adapter 路径越出工程目录：{adapter}", code=EXIT_CONFIG)
    candidates = (
        (project_dir / "artifacts" / "adapters" / raw, project_dir / raw)
        if "/" not in raw
        else (project_dir / raw,)
    )
    for candidate in candidates:
        resolved = paths.assert_no_symlink_chain(candidate, project_dir)
        if resolved.exists():
            return _verify_adapter_dir(project_dir, candidate, adapter)
    raise FtwError(
        f"adapter 目录不存在：{adapter}",
        code=EXIT_CONFIG,
        hint="检查 --adapter 路径，或先完成一次训练产出 adapter",
    )


def _nearest_existing_dir(target: Path) -> Path | None:
    probe = target if target.is_dir() else target.parent
    while not probe.is_dir() and probe != probe.parent:
        probe = probe.parent
    return probe if probe.is_dir() else None


def _check_git_ignore_in_repo(probe: Path, resolved: Path) -> None:
    top_proc = _run_git(probe, ["rev-parse", "--show-toplevel"])
    if top_proc is None or top_proc.returncode != 0 or not top_proc.stdout.strip():
        return
    repo_root = Path(top_proc.stdout.strip()).resolve()
    try:
        rel = resolved.relative_to(repo_root)
    except ValueError:
        return
    if rel == Path("."):
        raise FtwError(
            f"导出目录不能是 git 仓库根目录：{resolved}",
            code=EXIT_CONFIG,
            hint=GIT_TRACKED_HINT,
        )
    check_path = f"{rel.as_posix().rstrip('/')}/"
    ignored = _run_git(repo_root, ["check-ignore", "-q", "--", check_path])
    if ignored is None or ignored.returncode != 0:
        raise FtwError(
            f"导出目录落在未忽略的 git 路径：{resolved}",
            code=EXIT_CONFIG,
            hint=GIT_TRACKED_HINT,
        )


def assert_not_tracked_by_git(target: Path) -> None:
    """R5 / R12 防权重入 git 护栏：目标位于未忽略的 git 路径时立即拒绝（退码 2）。"""
    resolved = target.expanduser().resolve()
    if ".git" in resolved.parts:
        raise FtwError(
            f"导出目录不能落在 .git 目录内：{resolved}",
            code=EXIT_CONFIG,
            hint=GIT_TRACKED_HINT,
        )
    probe = _nearest_existing_dir(resolved)
    if probe is None:
        return
    inside = _run_git(probe, ["rev-parse", "--is-inside-work-tree"])
    if inside is None:
        if any((parent / ".git").exists() for parent in (probe, *probe.parents)):
            raise FtwError(
                f"无法运行 git check-ignore 且目标位于 git 仓库内：{resolved}",
                code=EXIT_CONFIG,
                hint=GIT_TRACKED_HINT,
            )
        return
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        return
    _check_git_ignore_in_repo(probe, resolved)


def _validate_destination(destination: Path) -> None:
    """校验目标目录不可变契约（§2.3 #1）：已存在且非空则拒绝覆盖（退码 8）。"""
    if destination.exists() and (destination.is_file() or any(destination.iterdir())):
        raise FtwError(
            f"导出目录非空：{destination}",
            code=EXIT_EXPORT,
            hint="导出目录非空，请换 --out 目录或清理后重试",
        )


def _validate_export_args(fmt: str, quant: str, ollama_name: str) -> None:
    if fmt not in EXPORT_FORMATS:
        raise FtwError(
            f"不支持的导出格式：{fmt}",
            code=EXIT_CONFIG,
            hint=f"可选格式：{', '.join(EXPORT_FORMATS)}",
        )
    if quant not in QUANT_OPTIONS:
        raise FtwError(
            f"不支持的量化档位：{quant}",
            code=EXIT_CONFIG,
            hint=f"可选档位：{', '.join(QUANT_OPTIONS)}",
        )
    if fmt == "ollama" and ollama_name and not OLLAMA_NAME_RE.fullmatch(ollama_name):
        raise FtwError(
            f"非法的 Ollama 模型名：{ollama_name!r}",
            code=EXIT_CONFIG,
            hint="仅允许字母、数字及 . _ : / -",
        )


def default_export_dirname(adapter_id: str, fmt: str, quant: str) -> str:
    """默认导出目录名：merged 保持 `{adapter}-merged`，gguf/ollama 带量化后缀防碰撞。"""
    return f"{adapter_id}-{fmt}" if fmt == "merged" else f"{adapter_id}-{fmt}-{quant}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_manifest_files(destination: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(destination.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(destination).as_posix()
        if rel == MANIFEST_NAME:
            continue
        entries.append(
            {
                "path": rel,
                "size": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return entries


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _is_quantized_recipe_entry(key: str, value: Any) -> bool:
    if key in ("load_in_4bit", "load_in_8bit"):
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() in _TRUTHY_QUANT_STRINGS
        return False
    if isinstance(value, bool):
        return value
    return value is not None and value != ""


def _assert_dequantized_export_recipe(recipe: dict[str, Any]) -> None:
    """禁止在量化态（4-bit/8-bit）配方下直接合并 LoRA 权重。"""
    flagged = [
        key
        for key in QUANT_RECIPE_KEYS
        if key in recipe and _is_quantized_recipe_entry(key, recipe[key])
    ]
    if flagged:
        raise FtwError(
            "禁止在量化态（4-bit/8-bit）下直接合并 LoRA 权重",
            code=EXIT_EXPORT,
            hint=(
                f"检测到量化配置项 {', '.join(flagged)}；"
                "请先以未量化 FP16/BF16 基座反量化合并后再量化导出"
            ),
        )


def _find_weight_files(merged_dir: Path) -> list[str]:
    if not merged_dir.is_dir():
        return []
    found: set[str] = set()
    for pattern in WEIGHT_PATTERNS:
        for path in merged_dir.glob(pattern):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                if path.stat().st_size > 0:
                    found.add(path.name)
            except OSError:
                continue
    return sorted(found)


def _check_tokenizer_files(
    merged_dir: Path, base_snapshot: Path | None
) -> tuple[bool, bool, list[str]]:
    if base_snapshot is None or base_snapshot.is_symlink() or not base_snapshot.is_dir():
        return False, True, []
    missing: list[str] = []
    verified_count = 0
    skipped_unverified = 0
    for filename in TOKENIZER_FILENAMES:
        src = base_snapshot / filename
        if not src.exists() and not src.is_symlink():
            continue
        if template_guard.resolve_snapshot_file(base_snapshot, filename) is None:
            skipped_unverified += 1
            continue
        verified_count += 1
        dst = merged_dir / filename
        try:
            present = not dst.is_symlink() and dst.is_file() and dst.stat().st_size > 0
        except OSError:
            present = False
        if not present:
            missing.append(filename)
    if verified_count == 0 and skipped_unverified > 0:
        return False, True, []
    return True, not missing, missing


def _run_parity_check(
    merged_dir: Path, parity_fn: Callable[[Path], dict[str, Any]] | None
) -> tuple[bool, dict[str, Any] | None]:
    if parity_fn is None:
        return True, None
    try:
        result = parity_fn(merged_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        return False, {"ok": False, "error": str(exc)}
    if not isinstance(result, dict):
        return False, {"ok": False, "error": "parity_fn 必须返回字典"}
    return result.get("ok") is True, result


def _verification_failure_reasons(
    weights_ok: bool, missing_tok: list[str], parity: dict[str, Any] | None
) -> list[str]:
    reasons: list[str] = []
    if not weights_ok:
        reasons.append("缺少非空合并权重文件")
    if missing_tok:
        reasons.append(f"缺少 tokenizer 文件：{', '.join(missing_tok)}")
    if parity is not None and parity.get("ok") is not True:
        detail = parity.get("error") or "结果未通过"
        reasons.append(f"parity 校验失败（{detail}）")
    return reasons


def verify_merged_export(
    merged_dir: Path,
    *,
    base_snapshot: Path | None = None,
    parity_fn: Callable[[Path], dict[str, Any]] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """校验合并导出目录：非空权重、tokenizer 文件完整性与可选 parity 回调。"""
    weight_files = _find_weight_files(merged_dir)
    weights_ok = bool(weight_files)
    tokenizer_checked, tokenizer_ok, missing_tok = _check_tokenizer_files(
        merged_dir, base_snapshot
    )
    parity_ok, parity = _run_parity_check(merged_dir, parity_fn)
    ok = bool(weights_ok and tokenizer_ok and parity_ok)
    report: dict[str, Any] = {
        "ok": ok,
        "weights_ok": weights_ok,
        "weight_files": weight_files,
        "tokenizer_checked": tokenizer_checked,
        "tokenizer_ok": tokenizer_ok,
        "missing_tokenizer_files": missing_tok,
    }
    if parity is not None:
        report["parity"] = parity
    if strict and not ok:
        reasons = _verification_failure_reasons(weights_ok, missing_tok, parity)
        raise FtwError(
            f"合并导出校验失败：{'；'.join(reasons)}",
            code=EXIT_EXPORT,
            hint="检查合并权重文件、tokenizer 文件是否齐全及 parity 校验结果",
        )
    return report
