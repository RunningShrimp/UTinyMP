"""后台模型导出入口：`python -m ftflow.runtime.model_export_cli <root> <project> ...`。

仅做参数解析、密钥脱敏与退出码收敛：
- 复用 `service.start_detached` + `supervisor/worker.py` 已持锁与已建 Job（绝不二次加锁/建任务）；
- 将可重试的 EXIT_RUNTIME(9) 及未预期异常收敛为非重试 EXIT_EXPORT(8)，防止撞非空目录掩盖真实报错。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ftflow.core import model_export
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_RUNTIME, FtwError
from ftflow.core.export import EXIT_EXPORT


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ftflow-model-export")
    parser.add_argument("root", help="工作区根目录")
    parser.add_argument("project", help="工程名")
    parser.add_argument("--job-id", required=True, help="已创建的 Job ID")
    parser.add_argument("--format", dest="fmt", required=True, help="导出格式")
    parser.add_argument("--adapter", default="", help="adapter 路径或名")
    parser.add_argument("--quant", default="q4_k_m", help="量化档位")
    parser.add_argument("--ollama-name", default="", help="Ollama 模型名")
    parser.add_argument("--register", action="store_true", help="是否自动执行 ollama create")
    return parser


def _scrub(root: Path, text: str) -> str:
    return ws_settings.scrub_secrets(text, ws_settings.secret_values_for_scrub(root))


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    root = Path(args.root)
    options = model_export.ExportOptions(
        fmt=args.fmt,
        adapter=args.adapter,
        quant=args.quant,
        ollama_name=args.ollama_name,
        register=bool(args.register),
    )
    try:
        result = model_export.run_export_with_held_lock(
            root, args.project, args.job_id, options
        )
    except FtwError as exc:
        print(f"模型导出失败：{_scrub(root, exc.message)}", file=sys.stderr)
        if exc.hint:
            print(f"提示：{_scrub(root, exc.hint)}", file=sys.stderr)
        if exc.code in (0, EXIT_RUNTIME):
            return EXIT_EXPORT
        return exc.code
    except Exception as exc:
        print(f"模型导出异常：{_scrub(root, str(exc))}", file=sys.stderr)
        return EXIT_EXPORT
    print(
        f"ok=true format={result['format']} quant={result.get('quant')} "
        f"manifest={result['manifest_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
