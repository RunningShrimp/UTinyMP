"""数据域子模块：公开数据集 Hub 目录、预览与两阶段一键导入路由（REQ-ECO-003）。

从 routes_data.py 拆出以降低单模块体积；依赖通过 DataHubDeps 注入，
严禁反向 import routes_data（AGENTS.md §5.2，零延迟 import）。
"""

from __future__ import annotations

import gzip
import json
import tempfile
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ftflow.agent import collect as agent_collect
from ftflow.agent import dataset_hub
from ftflow.api.common import (
    API_PREFIX,
    ftw_problem_response,
    idempotency_key,
    logger,
    scrub_obj,
)
from ftflow.core import (
    data_workbench,
    importer,
    jobs,
    lifecycle,
    locks,
    model_pull,
    models,
    paths,
    profile,
    runner,
)
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, EXIT_SOURCE, FtwError

ALLOWED_HUB_SOURCES = frozenset({"modelscope", "hf"})
GZIP_SUFFIXES = (".jsonl.gz", ".ndjson.gz")
GZIP_RATIO_FLOOR_BYTES = 4096
GZIP_MAX_COMPRESSION_RATIO = 100


class ReplayOrClaimFn(Protocol):
    """Idempotency-Key 回放或占位回调签名。"""

    def __call__(
        self,
        root: Path,
        request: Request,
        scope: str,
        payload_obj: Mapping[str, Any],
        *,
        key: str | None = None,
    ) -> tuple[str, JSONResponse | None]: ...


@dataclass(frozen=True)
class DataHubDeps:
    """公开数据集 Hub 路由注入依赖（避免反向 import routes_data）。"""

    checked_project_dir: Callable[[Path, str], Path]
    ensure_project_idle: Callable[[Path, str], None]
    clean_import_mapping: Callable[
        [Mapping[str, str | None] | None], dict[str, str] | None
    ]
    replay_or_claim_json: ReplayOrClaimFn


class DatasetHubPreviewQuery(BaseModel):
    """公开数据集前 20 行预览查询参数（打包保持路由处理函数参数 <= 5）。"""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, max_length=32)
    dataset_id: str = Field(min_length=1, max_length=256)
    limit: int = Field(
        default=dataset_hub.DEFAULT_PREVIEW_LIMIT,
        ge=1,
        le=dataset_hub.MAX_PREVIEW_LIMIT,
    )
    config: str | None = Field(default=None, min_length=1, max_length=128)
    split: str | None = Field(default=None, min_length=1, max_length=128)
    revision: str | None = Field(default=None, min_length=1, max_length=128)


class DatasetHubImportRequest(BaseModel):
    """公开数据集一键导入请求体（禁 extra 字段，R4 confirm 门）。"""

    model_config = ConfigDict(extra="forbid")

    source: Literal["modelscope", "hf"]
    dataset_id: str = Field(min_length=1, max_length=256)
    confirm: bool = False
    config: str | None = Field(default=None, min_length=1, max_length=128)
    split: str | None = Field(default=None, min_length=1, max_length=128)
    revision: str | None = Field(default=None, min_length=1, max_length=128)
    mapping: dict[str, str | None] | None = None


def _safe_hub_project_dir(root: Path, name: str, deps: DataHubDeps) -> Path:
    if "\x00" in name:
        raise FtwError("工程名不能包含空字节", code=EXIT_CONFIG)
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=404, detail=f"工程不存在：{name}")
    return deps.checked_project_dir(root, name)


def _hub_preview_response(
    root: Path,
    name: str,
    query: DatasetHubPreviewQuery,
    request: Request,
    deps: DataHubDeps,
) -> JSONResponse:
    try:
        _safe_hub_project_dir(root, name, deps)
        if query.source not in ALLOWED_HUB_SOURCES:
            raise FtwError(
                f"不支持的数据集平台：{query.source}",
                code=EXIT_CONFIG,
                hint="仅支持 modelscope 或 hf",
            )
        models.validate_strict_hub_id(query.dataset_id)
        if query.revision is not None:
            models.validate_revision(query.revision)
        adapter = dataset_hub.get_adapter(query.source)
        if not adapter.available:
            raise FtwError(
                f"{adapter.display_name}（{adapter.id}）暂未接入：{adapter.note}",
                code=EXIT_CONFIG,
            )
        opts = dataset_hub.HubPreviewOptions(
            limit=query.limit,
            config=query.config,
            split=query.split,
            root=root,
            revision=query.revision,
        )
        raw = adapter.preview(query.dataset_id, opts)
        denied, denied_reasons = dataset_hub.is_denied_license(raw.get("license"))
        body = {**raw, "license_denied": denied, "denied_reasons": denied_reasons}
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    return JSONResponse(status_code=200, content=scrub_obj(root, body))


def _assert_hub_license_allowed(meta: Mapping[str, Any], stage: str) -> None:
    lic = meta.get("license")
    denied, reasons = dataset_hub.is_denied_license(lic)
    if denied:
        raise FtwError(
            f"{stage}检测到禁止许可证（{'、'.join(reasons)}）：{lic}",
            code=EXIT_CONFIG,
            hint="LICENSE_DENY 数据集禁止导入，请选择其他数据集",
        )


def _decompress_gzip_bounded(src: Path, dst: Path, max_bytes: int) -> None:
    compressed_size = max(src.stat().st_size, 1)
    total = 0
    try:
        with gzip.open(src, "rb") as reader, dst.open("wb") as writer:
            while True:
                chunk = reader.read(agent_collect.CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise FtwError(
                        f"解压后数据超过大小上限（{max_bytes} 字节）",
                        code=EXIT_SOURCE,
                        hint="请选择更小的数据集或指定 split",
                    )
                if (
                    total > GZIP_RATIO_FLOOR_BYTES
                    and total > compressed_size * GZIP_MAX_COMPRESSION_RATIO
                ):
                    raise FtwError(
                        f"gzip 压缩比异常（超过 {GZIP_MAX_COMPRESSION_RATIO}:1 上限）",
                        code=EXIT_SOURCE,
                        hint="疑似压缩炸弹或异常文件，已拒绝解压导入",
                    )
                writer.write(chunk)
    except (OSError, EOFError, zlib.error) as exc:
        dst.unlink(missing_ok=True)
        raise FtwError(f"gzip 数据解压失败：{exc}", code=EXIT_SOURCE) from exc
    except BaseException:
        dst.unlink(missing_ok=True)
        raise


def _stage_hub_import_file(
    dl_dir: Path, dl_meta: Mapping[str, Any], tmp_dir: Path
) -> tuple[Path, str]:
    raw_primary = dl_meta.get("primary_file")
    if not isinstance(raw_primary, str) or not raw_primary:
        raise FtwError("下载结果缺少 primary_file", code=EXIT_SOURCE)
    rel = model_pull.validate_rel_file_path(raw_primary)
    primary = dl_dir / rel
    paths.assert_no_symlink_chain(primary, dl_dir)
    if not primary.is_file():
        raise FtwError(f"下载主文件不存在：{rel.as_posix()}", code=EXIT_SOURCE)
    lower = primary.name.lower()
    if lower.endswith(GZIP_SUFFIXES):
        out = tmp_dir / "decompressed.jsonl"
        _decompress_gzip_bounded(primary, out, agent_collect.SIZE_LIMIT_BYTES)
        return out, "jsonl"
    if lower.endswith((".jsonl", ".ndjson")):
        return primary, "jsonl"
    if lower.endswith(".json"):
        return primary, "json"
    if lower.endswith(".csv"):
        return primary, "csv"
    if lower.endswith(".xlsx"):
        return primary, "xlsx"
    raise FtwError(
        f"不支持导入的文件格式：{primary.name}",
        code=EXIT_CONFIG,
        hint="仅支持 .jsonl / .jsonl.gz / .json / .csv / .xlsx",
    )


def _get_available_hub_adapter(source: str) -> dataset_hub.DatasetHubAdapter:
    adapter = dataset_hub.get_adapter(source)
    if not adapter.available:
        raise FtwError(
            f"{adapter.display_name}（{adapter.id}）暂未接入：{adapter.note}",
            code=EXIT_CONFIG,
        )
    return adapter


def _precheck_hub_phase1_paths(root: Path, proj_dir: Path, name: str) -> None:
    source_dir = proj_dir / importer.SOURCE_DIR
    targets = (
        proj_dir,
        proj_dir / "datasets",
        source_dir,
        source_dir / importer.TARGET,
        source_dir / f"{importer.TARGET}.tmp",
        source_dir / importer.LOCK_FILE,
        source_dir / importer.REPORT,
        proj_dir / importer.PROJECT_YAML,
        proj_dir / f"{importer.PROJECT_YAML}.tmp",
        proj_dir / "reports",
        proj_dir / profile.PROFILE_PATH,
        proj_dir / profile.GENERATION_PATH,
        root / "agent" / "audit" / f"{name}.jsonl",
    )
    for target in targets:
        lifecycle.assert_no_symlink_chain(target, root)


def _run_hub_phase1(
    root: Path,
    name: str,
    staged: tuple[Path, str],
    options: importer.ImportOptions,
    deps: DataHubDeps,
) -> tuple[dict[str, Any], list[str]]:
    staged_file, fmt = staged
    proj_dir = root / "projects" / name
    warnings: list[str] = []
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        deps.ensure_project_idle(root, name)
        _precheck_hub_phase1_paths(root, proj_dir, name)
        report = importer.run_import(proj_dir, staged_file, fmt=fmt, options=options)
        try:
            profile.generate_profile(proj_dir)
        except Exception as exc:  # noqa: BLE001 - 画像失败不阻断已成功的导入
            logger.warning("导入后生成数据画像失败（%s）：%s", name, exc)
            warnings.append(f"数据画像刷新失败：{exc}")
    return report, warnings


def _download_and_import_hub(
    root: Path,
    name: str,
    payload: DatasetHubImportRequest,
    clean_mapping: dict[str, str] | None,
    deps: DataHubDeps,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    adapter = _get_available_hub_adapter(payload.source)
    preview_opts = dataset_hub.HubPreviewOptions(
        limit=1, config=payload.config, split=payload.split, root=root, revision=payload.revision
    )
    _assert_hub_license_allowed(adapter.preview(payload.dataset_id, preview_opts), "预览")
    options = importer.ImportOptions(
        mapping=clean_mapping,
        origin=f"{payload.source}:{payload.dataset_id}",
    )
    with tempfile.TemporaryDirectory(prefix="ftflow-hub-import-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        dl_dir = tmp_dir / "dl"
        dl_opts = dataset_hub.HubDownloadOptions(
            max_bytes=agent_collect.SIZE_LIMIT_BYTES,
            root=root,
            config=payload.config,
            split=payload.split,
            revision=payload.revision,
        )
        dl_meta = adapter.download(payload.dataset_id, dl_dir, dl_opts)
        _assert_hub_license_allowed(dl_meta, "下载清单")
        staged = _stage_hub_import_file(dl_dir, dl_meta, tmp_dir)
        report, warnings = _run_hub_phase1(root, name, staged, options, deps)
    if dl_meta.get("truncated"):
        warnings.append("数据集已按行数上限截断，仅导入前段样本")
    files = dl_meta.get("files") or []
    if isinstance(files, list) and len(files) > 1:
        extra_count = len(files) - 1
        warnings.append(
            f"下载共含 {len(files)} 个文件，仅导入主文件 {dl_meta.get('primary_file')}，"
            f"其余 {extra_count} 个文件未导入"
        )
    return report, dl_meta, warnings


def _finalize_hub_import(
    root: Path,
    name: str,
    payload: DatasetHubImportRequest,
    outcome: tuple[dict[str, Any], dict[str, Any], list[str]],
) -> dict[str, Any]:
    report, dl_meta, warnings = outcome
    rows = int(report.get("rows", 0))
    proj_dir = root / "projects" / name
    # Phase 2 必须在退出双锁后运行，避免同进程重入 project_lock 死锁。
    phase2 = data_workbench._run_phase2_rebuild(root, proj_dir, name, rows)
    audit_ref = lifecycle.append_project_audit(
        root,
        name,
        {
            "action": "data.hub_import",
            "actor": "web",
            "source": payload.source,
            "dataset_id": payload.dataset_id,
            "revision": dl_meta.get("revision"),
            "license": dl_meta.get("license"),
            "imported_file": dl_meta.get("primary_file"),
            "rows": rows,
            "snapshot": report.get("snapshot"),
            "confirmed": True,
            "rebuilt": phase2["rebuilt"],
        },
    )
    return scrub_obj(
        root,
        {
            "ok": True,
            "source": payload.source,
            "dataset_id": payload.dataset_id,
            "revision": dl_meta.get("revision"),
            "license": dl_meta.get("license"),
            "imported_file": dl_meta.get("primary_file"),
            "rows": rows,
            "bad_rows": int(report.get("rejected", 0)),
            "snapshot": report.get("snapshot"),
            "status": str(report.get("status", "")),
            "readiness": report.get("readiness") or importer.assess_readiness(rows),
            "rebuilt": phase2["rebuilt"],
            "leakage": phase2["leakage"],
            "rebuild_error": phase2["rebuild_error"],
            "warnings": warnings,
            "audit_ref": audit_ref,
            "replayed": False,
        },
    )


def _handle_hub_import(
    root: Path,
    name: str,
    payload: DatasetHubImportRequest,
    request: Request,
    deps: DataHubDeps,
) -> JSONResponse:
    try:
        _safe_hub_project_dir(root, name, deps)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    key = idempotency_key(request)
    if not payload.confirm:
        return ftw_problem_response(
            root,
            request,
            FtwError(
                "一键导入公开数据集命中 R4 审批红线，需要显式确认",
                code=EXIT_APPROVAL,
                hint="确认来源与许可证后传入 confirm=true 重试",
            ),
        )
    try:
        models.validate_strict_hub_id(payload.dataset_id)
        if payload.revision is not None:
            models.validate_revision(payload.revision)
        clean_mapping = deps.clean_import_mapping(payload.mapping)
    except FtwError as exc:
        return ftw_problem_response(root, request, exc)
    scope = f"data:hub_import:{name}"
    normalized_payload = {**payload.model_dump(), "mapping": clean_mapping}
    key, replay = deps.replay_or_claim_json(root, request, scope, normalized_payload, key=key)
    if replay is not None:
        return replay
    try:
        # 下载前快速失败：忙碌工程直接返 409，避免先拉取高达 2 GB 的暂存文件。
        deps.ensure_project_idle(root, name)
        outcome = _download_and_import_hub(root, name, payload, clean_mapping, deps)
        body = _finalize_hub_import(root, name, payload, outcome)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
    return JSONResponse(status_code=200, content=body)


def register_hub_routes(router: APIRouter, root: Path, deps: DataHubDeps) -> None:
    """挂载公开数据集平台目录、预览与一键导入路由（REQ-ECO-003）。"""

    @router.get(f"{API_PREFIX}/datasets/hub/adapters")
    def list_dataset_hub_adapters() -> JSONResponse:
        return JSONResponse(status_code=200, content={"adapters": dataset_hub.list_adapters()})

    @router.get(f"{API_PREFIX}/projects/{{name}}/datasets/hub/preview")
    def preview_dataset_hub(
        name: str,
        request: Request,
        query: Annotated[DatasetHubPreviewQuery, Query()],
    ) -> JSONResponse:
        return _hub_preview_response(root, name, query, request, deps)

    @router.post(f"{API_PREFIX}/projects/{{name}}/datasets/hub/import")
    def import_dataset_hub(
        name: str,
        payload: DatasetHubImportRequest,
        request: Request,
    ) -> JSONResponse:
        return _handle_hub_import(root, name, payload, request, deps)
