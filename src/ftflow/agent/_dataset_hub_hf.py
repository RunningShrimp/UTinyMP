"""HuggingFace 公开数据集适配器与 Parquet /rows 分页子模块（无环叶子）。

从 dataset_hub.py 拆出以降低单模块体积；仅依赖标准库、httpx、_dataset_hub_preview
与 ftflow.core/*，严禁反向 import dataset_hub / search / collect（AGENTS.md §5.2）。
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Protocol
from urllib.parse import quote, urlencode

import httpx

from ftflow.agent._dataset_hub_preview import (
    HTTP_RATE_LIMIT,
    _collect_columns,
    _detect_format,
    _is_supported_raw,
    _pick_raw_file,
    _PreviewResult,
    _row_to_dict,
    _select_split,
    _sort_by_format,
)
from ftflow.core import model_pull, models
from ftflow.core.errors import EXIT_SOURCE, FtwError


class _SearchOptionsProto(Protocol):
    @property
    def limit(self) -> int: ...

    @property
    def root(self) -> Path | None: ...


class _PreviewOptionsProto(Protocol):
    @property
    def limit(self) -> int: ...

    @property
    def config(self) -> str | None: ...

    @property
    def split(self) -> str | None: ...

    @property
    def root(self) -> Path | None: ...

    @property
    def revision(self) -> str | None: ...


class _DownloadOptionsProto(Protocol):
    @property
    def max_bytes(self) -> int: ...

    @property
    def root(self) -> Path | None: ...

    @property
    def config(self) -> str | None: ...

    @property
    def split(self) -> str | None: ...

    @property
    def revision(self) -> str | None: ...


@dataclass(frozen=True)
class _ParquetTarget:
    dataset_id: str
    revision: str
    config: str
    split: str
    license_raw: Any


@dataclass(frozen=True)
class _HfRepoMeta:
    dataset_id: str
    revision: str
    license_raw: Any


@dataclass
class _ParquetWriteState:
    max_bytes: int
    max_rows: int
    rows_written: int = 0
    bytes_written: int = 0
    truncated: bool = False


@dataclass(frozen=True)
class _ParquetDownloadReq:
    repo_meta: _HfRepoMeta
    dest_dir: Path
    options: _DownloadOptionsProto


@dataclass(frozen=True)
class HfHubDeps:
    """HuggingFace 适配器动态依赖注入（保留 monkeypatch 与 caplog 目标）。"""

    default_hf_endpoint: str
    default_hf_datasets_server: str
    max_search_limit: int
    max_preview_limit: int
    parquet_page_length: int
    max_parquet_rows: int
    license_unknown: str
    logger: logging.Logger
    download_spec_cls: type[Any]
    resolve_context: Callable[[str, Path | None], Any]
    make_client: Callable[[str], httpx.Client]
    require_json: Callable[..., Any]
    fetch_json_status: Callable[..., tuple[int, Any, str]]
    prepare_dest_dir: Callable[[Path, int], None]
    safe_dest_path: Callable[[Path, str], Path]
    cleanup_files: Callable[[list[Path], Path], None]
    stream_download_files: Callable[[httpx.Client, Any, Path, list[Any], int], int]
    stream_preview_file: Callable[[httpx.Client, Any, str, str, int], tuple[str, _PreviewResult]]
    build_preview_payload: Callable[[dict[str, Any], _PreviewResult, Any], dict[str, Any]]
    validate_inputs: Callable[[str, str | None], str]
    require_revision: Callable[[Any], str]
    valid_nonneg_int: Callable[[Any], int | None]
    sanitize_collect_id: Callable[[str, str], str]
    format_license: Callable[[Any], str]


def _filter_download_files(
    files: list[tuple[str, int | None]], split: str | None
) -> list[tuple[str, int | None]]:
    supported = [(rel, size) for rel, size in files if _is_supported_raw(rel)]
    if not supported:
        return []
    if split:
        token = split.lower()
        matching = [(rel, size) for rel, size in supported if token in Path(rel).name.lower()]
        if matching:
            return matching
    return supported


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_split_filename(config: str, split: str) -> str:
    cfg = _SAFE_FILENAME_RE.sub("_", config).strip("._-") or "default"
    spl = _SAFE_FILENAME_RE.sub("_", split).strip("._-") or "train"
    return f"{cfg}_{spl}.jsonl"[:120]


def _hf_extract_license(item: dict[str, Any], license_unknown: str) -> Any:
    card_data = item.get("cardData")
    if isinstance(card_data, dict):
        lic = card_data.get("license")
        if lic not in (None, "", []):
            return lic
    tags = item.get("tags")
    if isinstance(tags, list):
        found = [
            tag[len("license:") :].strip()
            for tag in tags
            if isinstance(tag, str) and tag.lower().startswith("license:")
        ]
        found = [tag for tag in found if tag]
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            return found
    return license_unknown


def _hf_card(item: dict[str, Any], endpoint: str, deps: HfHubDeps) -> dict[str, Any] | None:
    ds_id = str(item.get("id") or "").strip()
    try:
        models.validate_strict_hub_id(ds_id)
    except FtwError:
        return None
    card_data = item.get("cardData")
    desc = item.get("description") or (
        card_data.get("pretty_name") if isinstance(card_data, dict) else ""
    )
    updated = item.get("lastModified") or item.get("updated_at")
    slug = deps.sanitize_collect_id(ds_id.replace("/", "_"), "ds")
    return {
        "id": f"hf-{slug}",
        "name": ds_id,
        "source": "hf",
        "collect_type": "hf",
        "collect_id": slug,
        "dataset_id": ds_id,
        "license": _hf_extract_license(item, deps.license_unknown),
        "est_bytes": deps.valid_nonneg_int(item.get("usedStorage")),
        "rows": deps.valid_nonneg_int(item.get("rows")),
        "downloads": deps.valid_nonneg_int(item.get("downloads")),
        "updated_at": str(updated) if updated is not None else None,
        "evidence": f"{endpoint}/datasets/{model_pull.quote_hub_id(ds_id)}",
        "description": str(desc or ""),
    }


def _hf_fetch_meta(
    client: httpx.Client,
    ctx: Any,
    dataset_id: str,
    revision: str | None,
    deps: HfHubDeps,
) -> tuple[str, list[tuple[str, int | None]], Any]:
    quoted_id = model_pull.quote_hub_id(dataset_id)
    url = f"{ctx.endpoint}/api/datasets/{quoted_id}"
    if revision is not None:
        url = f"{url}/revision/{quote(revision, safe='')}"
    url = f"{url}?blobs=true"
    payload = deps.require_json(client, ctx, url)
    if not isinstance(payload, dict):
        raise FtwError("HuggingFace 元数据响应格式非法", code=EXIT_SOURCE)
    raw_rev = payload["sha"] if payload.get("sha") is not None else (revision or "main")
    rev = deps.require_revision(raw_rev)
    siblings = payload.get("siblings") or []
    if not isinstance(siblings, list):
        raise FtwError("HuggingFace 元数据缺少 siblings 列表", code=EXIT_SOURCE)
    files: list[tuple[str, int | None]] = []
    seen: set[str] = set()
    for item in siblings:
        if not isinstance(item, dict):
            continue
        rel = model_pull.validate_rel_file_path(item.get("rfilename") or "")
        rel_str = rel.as_posix()
        if rel_str in seen:
            raise FtwError(f"HuggingFace 文件清单存在重复文件路径：{rel_str}", code=EXIT_SOURCE)
        seen.add(rel_str)
        raw_lfs = item.get("lfs")
        lfs: dict[str, Any] = raw_lfs if isinstance(raw_lfs, dict) else {}
        size = deps.valid_nonneg_int(item.get("size"))
        if size is None:
            size = deps.valid_nonneg_int(lfs.get("size"))
        files.append((rel_str, size))
    return rev, files, _hf_extract_license(payload, deps.license_unknown)


def _hf_optional_meta(
    client: httpx.Client, ctx: Any, dataset_id: str, deps: HfHubDeps
) -> tuple[str, Any]:
    quoted_id = model_pull.quote_hub_id(dataset_id)
    status, payload, _ = deps.fetch_json_status(
        client, ctx, f"{ctx.endpoint}/api/datasets/{quoted_id}"
    )
    if status >= 400 or not isinstance(payload, dict):
        return "main", deps.license_unknown
    rev = deps.require_revision(payload["sha"]) if payload.get("sha") is not None else "main"
    return rev, _hf_extract_license(payload, deps.license_unknown)


def _hf_file_url(ctx: Any, dataset_id: str, revision: str, rel_path: str) -> str:
    quoted_id = model_pull.quote_hub_id(dataset_id)
    quoted_file = "/".join(quote(seg, safe="") for seg in rel_path.split("/"))
    return f"{ctx.endpoint}/{quoted_id}/resolve/{quote(revision, safe='')}/{quoted_file}"


def _ds_server_get(
    client: httpx.Client, ctx: Any, url: str, deps: HfHubDeps
) -> dict[str, Any] | None:
    status, payload, detail = deps.fetch_json_status(client, ctx, url, send_auth=False)
    if status == HTTP_RATE_LIMIT:
        raise FtwError(
            "HuggingFace datasets-server 限流（HTTP 429），请稍后重试",
            code=EXIT_SOURCE,
            hint=detail or "触发平台限流，未挂起重试",
        )
    if status >= 400 or not isinstance(payload, dict):
        return None
    return payload


def _hf_ds_server_preview(
    client: httpx.Client,
    ctx: Any,
    dataset_id: str,
    options: _PreviewOptionsProto,
    deps: HfHubDeps,
) -> dict[str, Any] | None:
    if ctx.endpoint != deps.default_hf_endpoint or options.revision is not None:
        return None
    ds_server = deps.default_hf_datasets_server
    splits_payload = _ds_server_get(
        client, ctx, f"{ds_server}/splits?{urlencode({'dataset': dataset_id})}", deps
    )
    if splits_payload is None:
        return None
    splits_raw = splits_payload.get("splits")
    if not isinstance(splits_raw, list):
        raise FtwError("HuggingFace datasets-server /splits 响应缺少 splits 列表", code=EXIT_SOURCE)
    chosen = _select_split(splits_raw, options.config, options.split)
    if chosen is None:
        return None
    cfg, spl = str(chosen.get("config") or "default"), str(chosen["split"])
    params = urlencode({"dataset": dataset_id, "config": cfg, "split": spl})
    fr_payload = _ds_server_get(client, ctx, f"{ds_server}/first-rows?{params}", deps)
    if fr_payload is None:
        return None
    limit = max(1, min(options.limit, deps.max_preview_limit))
    raw_rows = fr_payload.get("rows")
    if not isinstance(raw_rows, list):
        return None
    rows = [
        _row_to_dict(item["row"] if isinstance(item, dict) and "row" in item else item)
        for item in raw_rows[:limit]
    ]
    features = fr_payload.get("features") or []
    cols = [str(f["name"]) for f in features if isinstance(f, dict) and f.get("name")]
    parsed = _PreviewResult(
        columns=cols or _collect_columns(rows),
        rows=rows,
        truncated=bool(fr_payload.get("truncated")) or len(raw_rows) > limit,
    )
    rev, raw_lic = _hf_optional_meta(client, ctx, dataset_id, deps)
    meta = {
        "source": "hf",
        "dataset_id": dataset_id,
        "revision": rev,
        "config": cfg,
        "split": spl,
        "file": None,
        "format": "datasets-server",
        "source_url": f"{ctx.endpoint}/datasets/{model_pull.quote_hub_id(dataset_id)}",
    }
    return deps.build_preview_payload(meta, parsed, raw_lic)


def _fetch_parquet_page(
    client: httpx.Client,
    ctx: Any,
    target: _ParquetTarget,
    offset: int,
    deps: HfHubDeps,
) -> tuple[list[Any], int | None, bool]:
    params = urlencode({
        "dataset": target.dataset_id,
        "config": target.config,
        "split": target.split,
        "offset": offset,
        "length": deps.parquet_page_length,
    })
    url = f"{deps.default_hf_datasets_server}/rows?{params}"
    payload = deps.require_json(client, ctx, url, send_auth=False)
    if not isinstance(payload, dict):
        raise FtwError("HuggingFace datasets-server /rows 响应格式非法", code=EXIT_SOURCE)
    batch = payload.get("rows")
    if not isinstance(batch, list):
        raise FtwError("HuggingFace datasets-server /rows 缺少 rows 列表", code=EXIT_SOURCE)
    total = deps.valid_nonneg_int(payload.get("num_rows_total"))
    return batch, total, bool(payload.get("truncated"))


def _write_parquet_batch(
    handle: IO[bytes],
    batch: list[Any],
    target: _ParquetTarget,
    state: _ParquetWriteState,
    logger: logging.Logger,
) -> None:
    for item in batch:
        if state.rows_written >= state.max_rows:
            state.truncated = True
            logger.warning(
                "hf parquet reached MAX_PARQUET_ROWS=%d for %s",
                state.max_rows,
                target.dataset_id,
            )
            return
        row = item["row"] if isinstance(item, dict) and "row" in item else item
        line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        if state.bytes_written + len(line) > state.max_bytes:
            raise FtwError(
                f"Parquet 分页导出超过大小上限（{state.max_bytes} 字节）", code=EXIT_SOURCE
            )
        handle.write(line)
        state.bytes_written += len(line)
        state.rows_written += 1


def _write_parquet_pages(
    client: httpx.Client,
    ctx: Any,
    target: _ParquetTarget,
    out: tuple[Path, int],
    deps: HfHubDeps,
) -> tuple[int, int, bool]:
    out_path, max_bytes = out
    offset = 0
    state = _ParquetWriteState(max_bytes=max_bytes, max_rows=deps.max_parquet_rows)
    with out_path.open("wb") as handle:
        while True:
            batch, total, page_truncated = _fetch_parquet_page(client, ctx, target, offset, deps)
            if page_truncated:
                state.truncated = True
                deps.logger.warning(
                    "hf parquet /rows truncated for %s (%s/%s)",
                    target.dataset_id,
                    target.config,
                    target.split,
                )
            if not batch:
                break
            _write_parquet_batch(handle, batch, target, state, deps.logger)
            offset += len(batch)
            if state.rows_written >= deps.max_parquet_rows:
                if not state.truncated and (total is None or offset < total):
                    state.truncated = True
                    deps.logger.warning(
                        "hf parquet reached MAX_PARQUET_ROWS=%d for %s",
                        deps.max_parquet_rows,
                        target.dataset_id,
                    )
                break
            if (total is not None and offset >= total) or len(batch) < deps.parquet_page_length:
                break
    return state.rows_written, state.bytes_written, state.truncated


def _parquet_result_payload(
    target: _ParquetTarget,
    rel_out: str,
    stats: tuple[int, int, bool],
    format_license: Callable[[Any], str],
) -> dict[str, Any]:
    rows_written, bytes_written, truncated = stats
    return {
        "source": "hf",
        "dataset_id": target.dataset_id,
        "revision": target.revision,
        "config": target.config,
        "split": target.split,
        "files": [rel_out],
        "primary_file": rel_out,
        "rows": rows_written,
        "bytes": bytes_written,
        "format": "jsonl",
        "mode": "parquet_rows",
        "truncated": truncated,
        "license": format_license(target.license_raw),
    }


def _download_hf_parquet(
    client: httpx.Client,
    ctx: Any,
    req: _ParquetDownloadReq,
    deps: HfHubDeps,
) -> dict[str, Any]:
    if ctx.endpoint != deps.default_hf_endpoint:
        raise FtwError(
            "当前镜像不支持 datasets-server Parquet 分页回退，请使用默认 HuggingFace 源",
            code=EXIT_SOURCE,
        )
    if req.options.revision is not None:
        raise FtwError(
            "datasets-server Parquet 分页回退不支持指定 revision，"
            "请省略 revision 或选择含原始文件的版本",
            code=EXIT_SOURCE,
        )
    splits_url = (
        f"{deps.default_hf_datasets_server}/splits?"
        f"{urlencode({'dataset': req.repo_meta.dataset_id})}"
    )
    splits_payload = deps.require_json(client, ctx, splits_url, send_auth=False)
    splits_raw = splits_payload.get("splits") if isinstance(splits_payload, dict) else None
    if not isinstance(splits_raw, list):
        raise FtwError("HuggingFace datasets-server /splits 响应缺少 splits 列表", code=EXIT_SOURCE)
    chosen = _select_split(splits_raw, req.options.config, req.options.split)
    if chosen is None:
        raise FtwError("Parquet 数据集没有可用 split", code=EXIT_SOURCE)
    target = _ParquetTarget(
        dataset_id=req.repo_meta.dataset_id,
        revision=req.repo_meta.revision,
        config=str(chosen.get("config") or "default"),
        split=str(chosen["split"]),
        license_raw=req.repo_meta.license_raw,
    )
    rel_out = _safe_split_filename(target.config, target.split)
    out_path = deps.safe_dest_path(req.dest_dir, rel_out)
    try:
        stats = _write_parquet_pages(
            client, ctx, target, (out_path, req.options.max_bytes), deps
        )
        if stats[0] == 0:
            raise FtwError("Parquet 数据集 split 为空", code=EXIT_SOURCE)
    except BaseException:
        deps.cleanup_files([out_path], req.dest_dir)
        raise
    return _parquet_result_payload(target, rel_out, stats, deps.format_license)


class HuggingFaceDatasetAdapter:
    """HuggingFace 公开数据集适配器（datasets-server 预览 + 原始流 + Parquet /rows 分页）。"""

    id = "hf"
    display_name = "HuggingFace"
    available = True
    requires_token = False
    note = (
        "支持 HuggingFace 公开数据集 REST 检索、前 20 行预览与安全下载"
        "（Parquet-only 经 /rows 分页转 JSONL）。"
    )

    def __init__(self, deps_fn: Callable[[], HfHubDeps]) -> None:
        self._deps_fn = deps_fn

    def search(self, query: str, options: _SearchOptionsProto) -> list[dict[str, Any]]:
        deps = self._deps_fn()
        limit = max(1, min(options.limit, deps.max_search_limit))
        ctx = deps.resolve_context(self.id, options.root)
        url = f"{ctx.endpoint}/api/datasets?{urlencode({'search': query, 'limit': limit})}"
        with deps.make_client(ctx.endpoint) as client:
            payload = deps.require_json(client, ctx, url)
        if not isinstance(payload, list):
            raise FtwError("HuggingFace 检索响应格式非法", code=EXIT_SOURCE)
        cards: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            card = _hf_card(item, ctx.endpoint, deps)
            if card is not None:
                cards.append(card)
            if len(cards) >= limit:
                break
        return cards

    def preview(self, dataset_id: str, options: _PreviewOptionsProto) -> dict[str, Any]:
        deps = self._deps_fn()
        deps.validate_inputs(dataset_id, options.revision)
        limit = max(1, min(options.limit, deps.max_preview_limit))
        ctx = deps.resolve_context(self.id, options.root)
        with deps.make_client(ctx.endpoint) as client:
            ds_preview = _hf_ds_server_preview(client, ctx, dataset_id, options, deps)
            if ds_preview is not None:
                return ds_preview
            rev, files, raw_lic = _hf_fetch_meta(client, ctx, dataset_id, options.revision, deps)
            chosen = _pick_raw_file([rel for rel, _ in files], options.split)
            if chosen is None:
                raise FtwError(
                    "未找到可预览的数据文件（datasets-server 不可用且无原始文件）",
                    code=EXIT_SOURCE,
                )
            fmt, parsed = deps.stream_preview_file(
                client, ctx, _hf_file_url(ctx, dataset_id, rev, chosen), chosen, limit
            )
        meta = {
            "source": self.id,
            "dataset_id": dataset_id,
            "revision": rev,
            "config": options.config,
            "split": options.split,
            "file": chosen,
            "format": fmt,
            "source_url": f"{ctx.endpoint}/datasets/{model_pull.quote_hub_id(dataset_id)}",
        }
        return deps.build_preview_payload(meta, parsed, raw_lic)

    def download(
        self, dataset_id: str, dest_dir: Path, options: _DownloadOptionsProto
    ) -> dict[str, Any]:
        deps = self._deps_fn()
        deps.validate_inputs(dataset_id, options.revision)
        deps.prepare_dest_dir(dest_dir, options.max_bytes)
        ctx = deps.resolve_context(self.id, options.root)
        with deps.make_client(ctx.endpoint) as client:
            rev, files, raw_lic = _hf_fetch_meta(client, ctx, dataset_id, options.revision, deps)
            selected = _filter_download_files(files, options.split)
            if not selected:
                has_parquet = any(rel.lower().endswith(".parquet") for rel, _ in files)
                if has_parquet:
                    repo_meta = _HfRepoMeta(
                        dataset_id=dataset_id, revision=rev, license_raw=raw_lic
                    )
                    req = _ParquetDownloadReq(
                        repo_meta=repo_meta, dest_dir=dest_dir, options=options
                    )
                    return _download_hf_parquet(client, ctx, req, deps)
                raise FtwError(
                    "仓库中未找到可下载的数据文件（支持 JSONL/JSONL.GZ/JSON/CSV/XLSX/Parquet）",
                    code=EXIT_SOURCE,
                )
            specs = [
                deps.download_spec_cls(
                    rel_path=rel, url=_hf_file_url(ctx, dataset_id, rev, rel), size=size
                )
                for rel, size in selected
            ]
            total = deps.stream_download_files(client, ctx, dest_dir, specs, options.max_bytes)
        primary = _sort_by_format([spec.rel_path for spec in specs])[0]
        return {
            "source": self.id,
            "dataset_id": dataset_id,
            "revision": rev,
            "files": [spec.rel_path for spec in specs],
            "primary_file": primary,
            "bytes": total,
            "format": _detect_format(primary),
            "mode": "raw",
            "truncated": False,
            "license": deps.format_license(raw_lic),
        }
