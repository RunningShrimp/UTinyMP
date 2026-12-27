"""蒸馏后台任务入口：`python -m ftflow.runtime.distill_cli <project> [--limit N]`。

只做参数解析与退出码映射；真正逻辑在 `ftflow.runtime.distill`，与 CLI 同源。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ftflow.core import paths
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_RUNTIME, FtwError
from ftflow.runtime import distill


def _scrub_progress_value(project_dir: Path, value: Any) -> Any:
    if isinstance(value, str):
        return _scrub_cli_error(project_dir, value)
    if isinstance(value, list):
        return [_scrub_progress_value(project_dir, item) for item in value]
    if isinstance(value, dict):
        return {k: _scrub_progress_value(project_dir, v) for k, v in value.items()}
    return value


def _emit_progress(event: dict[str, Any], project_dir: Path | None = None) -> None:
    if project_dir is None:
        payload = {
            k: ws_settings.scrub_secrets(v) if isinstance(v, str) else v for k, v in event.items()
        }
    else:
        payload = _scrub_progress_value(project_dir, event)
    print(f"[distill-progress] {json.dumps(payload, ensure_ascii=False)}", flush=True)


def _scrub_cli_error(project_dir: Path, text: str) -> str:
    extra: list[str] = []
    try:
        extra.extend(ws_settings.secret_values_for_scrub(paths.workspace_root(project_dir)))
    except FtwError:
        pass
    return ws_settings.scrub_secrets(text, extra)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ftflow-distill")
    parser.add_argument("project", help="工程目录")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--approve", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    project_dir = Path(args.project)
    opts = distill.RunOptions(
        limit=args.limit,
        concurrency=args.concurrency,
        approve=bool(args.approve),
        on_progress=lambda event: _emit_progress(event, project_dir),
    )
    try:
        summary = distill.run_with_progress(project_dir, opts)
    except FtwError as exc:
        print(f"蒸馏失败：{_scrub_cli_error(project_dir, exc.message)}", file=sys.stderr)
        if exc.hint:
            print(f"提示：{_scrub_cli_error(project_dir, exc.hint)}", file=sys.stderr)
        return distill.EXIT_TEACHER if exc.code == EXIT_RUNTIME else exc.code
    except Exception as exc:
        safe = _scrub_cli_error(project_dir, f"{type(exc).__name__}: {exc}")
        print(f"蒸馏异常：{safe}", file=sys.stderr)
        return distill.EXIT_TEACHER
    cost_text = distill.format_cost_display(
        summary["cost"], summary["currency"], summary.get("costs_by_currency")
    )
    print(
        f"done={summary['done']} failed={summary['failed']} cached={summary['cached']} "
        f"tokens_in={summary['tokens_in']} tokens_out={summary['tokens_out']} "
        f"cost={cost_text}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
