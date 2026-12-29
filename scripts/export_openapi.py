#!/usr/bin/env python3
"""导出控制面 OpenAPI 3.x Schema（确定性 JSON，零工作区副作用）。

用法：
    uv run python scripts/export_openapi.py
    uv run python scripts/export_openapi.py --out /tmp/ftflow-openapi.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from ftflow.api.app import create_app  # type: ignore[import-untyped]


def build_openapi_json() -> str:
    """在临时目录中实例化控制面并输出排序后的确定性 OpenAPI JSON 文本。"""
    # 在隔离临时目录中创建 app，避免初始化 state/ 或 SQLite 文件污染当前工作区。
    with tempfile.TemporaryDirectory(prefix="ftflow-openapi-") as tmp_dir:
        schema = create_app(Path(tmp_dir)).openapi()
    return json.dumps(schema, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _write_atomic(out_path: Path, payload: str) -> None:
    """在目标目录内写临时文件后原子替换，防止半写损坏契约产物。"""
    resolved = out_path.expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{resolved.name}.",
        suffix=".tmp",
        dir=resolved.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, resolved)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出 ftflow 控制面确定性 OpenAPI JSON Schema")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="目标输出文件路径；省略时写入 stdout",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI 入口：导出 OpenAPI JSON 至 stdout 或指定文件。"""
    args = _parse_args(argv)
    payload = build_openapi_json()
    if args.out is None:
        sys.stdout.write(payload)
        return 0
    _write_atomic(args.out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
