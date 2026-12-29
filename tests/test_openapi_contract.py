"""OpenAPI 契约与生成物 `web/src/lib/api.generated.ts` 一致性测试。

确保 Wave 1–5 新增的控制面路由同时存在于运行时 OpenAPI Schema 与前端生成的
TypeScript `export interface paths` 类型定义中，避免前后端契约漂移（AGENTS.md §4 #10）。
"""

from __future__ import annotations

import importlib.util
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast

from ftflow.api.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATED_TS_PATH = REPO_ROOT / "web" / "src" / "lib" / "api.generated.ts"
EXPORT_OPENAPI_PATH = REPO_ROOT / "scripts" / "export_openapi.py"
PATHS_INTERFACE_RE = re.compile(r"^export\s+interface\s+paths\s*\{", re.MULTILINE)

REQUIRED_WAVE_ROUTES: tuple[str, ...] = (
    "/api/projects/{name}/autoresearch/plan",
    "/api/projects/{name}/autoresearch",
    "/api/projects/{name}/autoresearch/{run_id}",
    "/api/projects/{name}/autoresearch/{run_id}/rounds",
    "/api/projects/{name}/autoresearch/{run_id}/rollback",
    "/api/projects/{name}/upgrade-regression/plan",
    "/api/projects/{name}/upgrade-regression/compare",
    "/api/projects/{name}/upgrade-regression",
    "/api/projects/{name}/upgrade-regression/{report_id}",
    "/api/projects/{name}/data/traces/parse",
    "/api/projects/{name}/data/traces/import",
    "/api/data/doc-engines",
    "/api/projects/{name}/data/documents/parse",
    "/api/projects/{name}/data/documents/to-seeds",
    "/api/projects/{name}/distill/v2/plan",
    "/api/distill/v2/ruler/score",
    "/api/rft/graders/presets",
    "/api/rft/graders/test",
    "/api/roi/estimate",
    "/api/cloud/providers/{provider}/offers",
    "/api/cloud/providers/{provider}/plan",
    "/api/cloud/providers/{provider}/provision",
    "/api/cloud/providers/{provider}/instances/{instance_id}/stop",
)


def _skip_non_code(text: str, index: int) -> int:
    """跳过注释与字符串字面量，避免其中的花括号干扰配对扫描。"""
    ch = text[index]
    if ch == "/" and index + 1 < len(text):
        nxt = text[index + 1]
        if nxt == "/":
            end = text.find("\n", index + 2)
            return len(text) if end == -1 else end + 1
        if nxt == "*":
            end = text.find("*/", index + 2)
            if end == -1:
                raise AssertionError("api.generated.ts 存在未闭合的块注释")
            return end + 2
    if ch in {'"', "'", "`"}:
        pos = index + 1
        while pos < len(text):
            if text[pos] == "\\":
                pos += 2
                continue
            if text[pos] == ch:
                return pos + 1
            pos += 1
        raise AssertionError("api.generated.ts 存在未闭合的字符串字面量")
    return index


def _extract_paths_interface_block(ts_text: str) -> str:
    """通过花括号配对提取 `export interface paths { ... }` 代码块正文。"""
    match = PATHS_INTERFACE_RE.search(ts_text)
    assert match is not None, "api.generated.ts 缺少 export interface paths { ... } 声明"
    start = match.end()
    depth = 1
    idx = start
    while idx < len(ts_text):
        skipped = _skip_non_code(ts_text, idx)
        if skipped != idx:
            idx = skipped
            continue
        ch = ts_text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return ts_text[start:idx]
        idx += 1
    raise AssertionError("api.generated.ts 中 export interface paths 代码块未闭合")


def _find_missing_ts_routes(ts_text: str, routes: tuple[str, ...]) -> list[str]:
    """仅在 `paths` 接口块内以行首锚定属性键校验路由存在性。"""
    paths_block = _extract_paths_interface_block(ts_text)
    return [
        route
        for route in routes
        if re.search(rf'^\s*"{re.escape(route)}":\s*\{{', paths_block, re.MULTILINE) is None
    ]


def _load_build_openapi_json() -> Callable[[], str]:
    """在不修改 sys.path/sys.modules 的前提下加载 scripts/export_openapi.py。"""
    assert EXPORT_OPENAPI_PATH.is_file(), f"缺少导出脚本：{EXPORT_OPENAPI_PATH}"
    spec = importlib.util.spec_from_file_location("_ftflow_export_openapi", EXPORT_OPENAPI_PATH)
    assert spec is not None and spec.loader is not None, (
        f"无法创建导出脚本加载规格：{EXPORT_OPENAPI_PATH}"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builder = getattr(module, "build_openapi_json", None)
    assert callable(builder), "scripts/export_openapi.py 缺少可调用的 build_openapi_json()"
    return cast(Callable[[], str], builder)


def test_openapi_contains_wave_routes(tmp_path: Path) -> None:
    """控制面 OpenAPI Schema 必须包含全部 Wave 1–5 核心路由。"""
    paths = create_app(tmp_path).openapi()["paths"]
    missing = [route for route in REQUIRED_WAVE_ROUTES if route not in paths]
    assert not missing, f"OpenAPI Schema 缺少关键路由：{missing}"


def test_generated_ts_contains_wave_routes() -> None:
    """前端生成的 api.generated.ts 必须与 OpenAPI Schema 同步包含全部关键路由。"""
    assert GENERATED_TS_PATH.is_file(), f"缺少生成文件：{GENERATED_TS_PATH}"
    ts_text = GENERATED_TS_PATH.read_text(encoding="utf-8")
    missing = _find_missing_ts_routes(ts_text, REQUIRED_WAVE_ROUTES)
    assert not missing, (
        f"{GENERATED_TS_PATH.relative_to(REPO_ROOT)} 缺少关键路由，请重新运行 "
        f"scripts/export_openapi.py 与 openapi-typescript：{missing}"
    )


def test_paths_block_check_ignores_routes_outside_paths_interface() -> None:
    """仅出现在 components 或注释内的伪造路由不得通过检查，且注释花括号不得破坏配对。"""
    sample_ts = """
export interface paths {
    "/api/real": {
        /** 注释里的 } 与 "/api/decoy": { 不得提前闭合或误命中 */
        get: never;
    };
    "/api/after-comment": {
        get: never;
    };
}
export interface components {
    schemas: {
        "/api/outside": {
            id: string;
        };
    };
}
"""
    assert _find_missing_ts_routes(sample_ts, ("/api/real", "/api/after-comment")) == []
    assert _find_missing_ts_routes(sample_ts, ("/api/decoy", "/api/outside")) == [
        "/api/decoy",
        "/api/outside",
    ]


def test_openapi_schema_serialization_is_deterministic() -> None:
    """复用 export_openapi.build_openapi_json() 验证连续导出的 OpenAPI JSON 逐字一致。"""
    build_openapi_json = _load_build_openapi_json()
    first = build_openapi_json()
    second = build_openapi_json()
    assert first == second
    assert first.endswith("\n")
    parsed = json.loads(first)
    assert isinstance(parsed, dict) and "paths" in parsed
