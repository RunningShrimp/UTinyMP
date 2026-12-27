"""双源模型拉取后台任务入口：`python -m ftflow.runtime.model_pull_cli <root> <project> ...`。

只调用 core/{model_pull,models,settings}，绝不 import ftflow.supervisor；
进度以节流单行 `[model-pull-progress] <json>` 输出到 stdout，由 worker 统一写入信号流。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ftflow.core import model_pull, models, settings
from ftflow.core.errors import EXIT_RUNTIME, EXIT_SOURCE, FtwError

PROGRESS_PREFIX = "[model-pull-progress] "
MIN_EMIT_INTERVAL_S = 0.5
MIN_EMIT_PCT_DELTA = 1.0
MAX_CURRENT_FILE_CHARS = 256


def _normalize_float(value: Any, *, allow_none: bool, max_val: float | None = None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None if allow_none else 0.0
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        return None if allow_none else 0.0
    if max_val is not None:
        numeric = min(max_val, numeric)
    return numeric


def _scrub_bounded(text: str, secret_values: tuple[str, ...], max_len: int | None = None) -> str:
    cleaned = settings.scrub_secrets(text, secret_values)
    return cleaned[:max_len] if max_len is not None else cleaned


class _ProgressEmitter:
    """按 0.5s / 1% / 文件切换 / 最终 100% 节流输出脱敏进度 JSON（跳过未变化 tick）。"""

    def __init__(
        self,
        model_id: str,
        source: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        secrets: tuple[str, ...] = (),
    ) -> None:
        self._model_id = _scrub_bounded(model_id, secrets)
        self._source = _scrub_bounded(source, secrets)
        self._clock = clock
        self._secrets = secrets
        self._last_emit_at: float | None = None
        self._last_pct: float | None = None
        self._last_files_done: int | None = None
        self._last_file: str | None = None
        self._last_tick: tuple[int, int, str] | None = None
        self._emitted_final = False

    def _should_emit(
        self, progress: model_pull.PullProgress, percent: float | None, now: float
    ) -> bool:
        is_final = percent == 100.0
        tick = (progress.bytes_done, progress.files_done, progress.current_file)
        if is_final and not self._emitted_final:
            return True
        if self._last_tick is not None and tick == self._last_tick:
            return False
        if self._last_emit_at is None:
            return True
        if (now - self._last_emit_at) >= MIN_EMIT_INTERVAL_S:
            return True
        if percent is not None and (
            self._last_pct is None or abs(percent - self._last_pct) >= MIN_EMIT_PCT_DELTA
        ):
            return True
        if self._last_files_done is not None and progress.files_done != self._last_files_done:
            return True
        return self._last_file is not None and progress.current_file != self._last_file

    def emit(self, progress: model_pull.PullProgress) -> bool:
        now = self._clock()
        percent = _normalize_float(progress.percent, allow_none=True, max_val=100.0)
        if not self._should_emit(progress, percent, now):
            return False
        speed_bps = _normalize_float(progress.speed_bps, allow_none=False)
        eta_s = _normalize_float(progress.eta_s, allow_none=True)
        current_file = _scrub_bounded(
            progress.current_file, self._secrets, MAX_CURRENT_FILE_CHARS
        )
        payload: dict[str, Any] = {
            "model_id": self._model_id,
            "source": self._source,
            "bytes_done": max(0, int(progress.bytes_done)),
            "bytes_total": (
                max(0, int(progress.bytes_total)) if progress.bytes_total is not None else None
            ),
            "percent": percent,
            "speed_bps": speed_bps if speed_bps is not None else 0.0,
            "eta_s": eta_s,
            "files_done": max(0, int(progress.files_done)),
            "files_total": max(0, int(progress.files_total)),
            "current_file": current_file,
        }
        line = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        print(f"{PROGRESS_PREFIX}{line}", flush=True)
        self._last_emit_at = now
        self._last_pct = percent
        self._last_files_done = progress.files_done
        self._last_file = progress.current_file
        self._last_tick = (progress.bytes_done, progress.files_done, progress.current_file)
        if percent == 100.0:
            self._emitted_final = True
        return True


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ftflow-model-pull")
    parser.add_argument("root", help="工作区根目录")
    parser.add_argument("project", help="工程名称")
    parser.add_argument("--job-id", required=True, help="关联任务 ID")
    parser.add_argument("--model-id", required=True, help="Hub 模型 ID")
    parser.add_argument("--source", required=True, choices=("modelscope", "hf"))
    parser.add_argument("--revision", default=None, help="可选修订号")
    return parser.parse_args(list(argv) if argv is not None else None)


def _safe_secrets(root: Path) -> tuple[str, ...]:
    try:
        return settings.secret_values_for_scrub(root)
    except (FtwError, OSError):
        return ()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    root = Path(args.root)
    secrets = _safe_secrets(root)
    emitter = _ProgressEmitter(args.model_id, args.source, secrets=secrets)
    def _on_progress(progress: model_pull.PullProgress) -> None:
        emitter.emit(progress)

    try:
        models.validate_strict_hub_id(args.model_id)
        if args.revision is not None:
            models.validate_revision(args.revision)
        cache_root = settings.effective_cache_root(root)
        result = model_pull.pull_model(
            model_pull.PullRequest(
                model_id=args.model_id,
                source=args.source,
                cache_root=cache_root,
                root=root,
                revision=args.revision,
                on_progress=_on_progress,
            )
        )
    except FtwError as exc:
        print(f"模型拉取失败：{_scrub_bounded(exc.message, secrets)}", file=sys.stderr)
        if exc.hint:
            print(f"提示：{_scrub_bounded(exc.hint, secrets)}", file=sys.stderr)
        return EXIT_SOURCE if exc.code == EXIT_RUNTIME else exc.code
    except Exception as exc:
        safe = _scrub_bounded(f"{type(exc).__name__}: {exc}", secrets)
        print(f"模型拉取异常：{safe}", file=sys.stderr)
        return EXIT_SOURCE
    summary = (
        f"model={result['id']} source={result['source']} revision={result['revision']} "
        f"files={result['files']} bytes={result['bytes']}"
    )
    print(_scrub_bounded(summary, secrets), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
