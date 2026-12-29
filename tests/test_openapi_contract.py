"""OpenAPI 契约与生成物 `web/src/lib/api.generated.ts` 一致性测试。

确保 Wave 1–5 新增的控制面路由同时存在于运行时 OpenAPI Schema 与前端生成的
TypeScript 路径类型定义中，避免前后端契约漂移（AGENTS.md §4 #10）。
"""

from __future__ import annotations

import json
from pathlib import Path

from ftflow.api.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATED_TS_PATH = REPO_ROOT / "web" / "src" / "lib" / "api.generated.ts"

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


def test_openapi_contains_wave_routes(tmp_path: Path) -> None:
    """控制面 OpenAPI Schema 必须包含全部 Wave 1–5 核心路由。"""
    paths = create_app(tmp_path).openapi()["paths"]
    missing = [route for route in REQUIRED_WAVE_ROUTES if route not in paths]
    assert not missing, f"OpenAPI Schema 缺少关键路由：{missing}"


def test_generated_ts_contains_wave_routes() -> None:
    """前端生成的 api.generated.ts 必须与 OpenAPI Schema 同步包含全部关键路由。"""
    assert GENERATED_TS_PATH.is_file(), f"缺少生成文件：{GENERATED_TS_PATH}"
    ts_text = GENERATED_TS_PATH.read_text(encoding="utf-8")
    # 精确匹配带引号的接口属性键，避免前缀路由误命中（如 /autoresearch 命中 /plan）。
    missing = [route for route in REQUIRED_WAVE_ROUTES if f'"{route}":' not in ts_text]
    assert not missing, (
        f"{GENERATED_TS_PATH.relative_to(REPO_ROOT)} 缺少关键路由，请重新运行 "
        f"scripts/export_openapi.py 与 openapi-typescript：{missing}"
    )


def test_openapi_schema_serialization_is_deterministic(tmp_path: Path) -> None:
    """不同临时目录生成的 OpenAPI 排序 JSON 必须逐字一致。"""
    first = json.dumps(
        create_app(tmp_path / "ws_a").openapi(),
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
    )
    second = json.dumps(
        create_app(tmp_path / "ws_b").openapi(),
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
    )
    assert first == second
