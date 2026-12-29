"""模型导出、llama.cpp 安装、独立工程验收（G1–G6）与 Sweep 只读子路由（ADR-0028）。"""

from __future__ import annotations

import json
import os
import re
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ftflow.api.common import (
    API_PREFIX,
    AppContext,
    ftw_problem_response,
    idempotency_key,
    idempotent_lookup,
    job_payload,
    problem_response,
    project_dir,
    relative_loc,
    scrub_obj,
    target_failure,
)
from ftflow.core import export, jobs, llama_cpp, model_export, paths, sweep, verify
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.export import EXIT_EXPORT
from ftflow.core.spec import load_project
from ftflow.deploy import remote_export
from ftflow.supervisor import service

EXPORT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
DOWNLOAD_CHUNK_BYTES = 1 << 20
ARCHIVE_CHUNK_BYTES = 64 * 1024
MAX_ARCHIVE_FILES = 5000
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
EXCLUDED_SECRET_SUFFIXES = (".pem", ".key")
EXCLUDED_SECRET_NAMES = frozenset({"secrets.json", ".env"})
LLAMA_CPP_INSTALL_SCOPE = "llama_cpp:install"
VERIFY_TRUST_BOUNDARY = "仅限验收用户自行生成的工程（core/verify.py:7-10）"
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


class LlamaCppInstallRequest(BaseModel):
    """确认下载安装 llama.cpp 工具（confirm=true 门禁）。"""

    model_config = ConfigDict(extra="forbid")

    confirm: bool = False


class ModelExportRequest(BaseModel):
    """模型权重导出请求（禁客户端传 out_dir，仅服务端推导）。"""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    format: Literal["merged", "gguf", "ollama"] = "merged"
    adapter: str = Field(default="", max_length=128)
    quant: Literal["q4_k_m", "q8_0", "f16"] = "q4_k_m"
    ollama_name: str = Field(default="", max_length=128)
    register_ollama: bool = Field(default=False, alias="register")
    target: str = Field(default="", max_length=64)
    dry_run: bool = False


class RemoteCleanupRequest(BaseModel):
    """远端导出工作目录清理请求（R4 审批门：confirm=true）。"""

    model_config = ConfigDict(extra="forbid")

    confirm: bool = False


class RemoteCollectRequest(BaseModel):
    """远端导出产物回收请求（target/export_id 可省，缺省读本地 remote.json）。"""

    model_config = ConfigDict(extra="forbid")

    target: str = Field(default="", max_length=64)
    export_id: str = Field(default="", max_length=128)


class VerifyRequest(BaseModel):
    """工程契约验收请求。"""

    model_config = ConfigDict(extra="forbid")

    standalone: bool = False


def _sanitize_download_name(raw_name: str) -> str:
    base = Path(raw_name).name.lstrip(".")
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("_")
    return cleaned or "download.bin"


def _attachment_headers(filename: str) -> dict[str, str]:
    safe = _sanitize_download_name(filename)
    return {
        **SECURITY_HEADERS,
        "Content-Disposition": f'attachment; filename="{safe}"',
    }


def _safe_proj_dir(root: Path, name: str) -> Path:
    proj_dir = project_dir(root, name)
    paths.assert_no_symlink_chain(root / "projects" / name, root)
    return proj_dir


def _validate_export_id(export_id: str) -> str:
    if not export_id or export_id in {".", ".."} or not EXPORT_ID_RE.fullmatch(export_id):
        raise HTTPException(status_code=400, detail="非法的 export_id")
    return export_id


def _validate_rel_filename(raw: str) -> str:
    if not raw or "\x00" in raw or "\\" in raw or raw.startswith("/"):
        raise HTTPException(status_code=400, detail="非法的文件路径")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or ".." in posix.parts or ".." in raw.split("/"):
        raise HTTPException(status_code=400, detail="非法的文件路径")
    parts = [part for part in posix.parts if part not in ("", ".")]
    if not parts:
        raise HTTPException(status_code=400, detail="非法的文件路径")
    return "/".join(parts)


def _read_sidecar_state(export_dir: Path, proj_dir: Path) -> dict[str, Any]:
    state_path = export_dir / remote_export.REMOTE_EXPORT_STATE_FILENAME
    try:
        resolved = paths.assert_no_symlink_chain(state_path, proj_dir)
    except FtwError:
        return {}
    if not resolved.is_file():
        return {}
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_manifest_json(export_dir: Path, proj_dir: Path) -> dict[str, Any] | None:
    manifest_path = export_dir / model_export.MANIFEST_NAME
    try:
        resolved = paths.assert_no_symlink_chain(manifest_path, proj_dir)
    except FtwError:
        return None
    if not resolved.is_file():
        return None
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _is_cmd_json(rel_posix: str) -> bool:
    return PurePosixPath(rel_posix).name.lower() == model_export.CMD_NAME.lower()


def _safe_manifest_files(raw_files: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_files, list):
        return []
    safe: list[dict[str, Any]] = []
    for item in raw_files:
        if not isinstance(item, dict):
            continue
        raw_path = str(item.get("path") or "")
        try:
            normalized = _validate_rel_filename(raw_path)
        except HTTPException:
            continue
        if _is_cmd_json(normalized):
            continue
        safe.append(
            {
                "path": normalized,
                "size": item.get("size"),
                "sha256": item.get("sha256"),
            }
        )
    return safe


def _export_entry(
    root: Path, proj_dir: Path, export_dir: Path, manifest: dict[str, Any]
) -> dict[str, Any]:
    try:
        model_export.assert_not_tracked_by_git(export_dir)
        git_ignored = True
    except FtwError:
        git_ignored = False
    fmt = str(manifest.get("format") or "")
    ollama_cmd = (
        f"ollama create {proj_dir.name}-{export_dir.name} -f {model_export.MODELFILE_NAME}"
        if fmt == "ollama"
        else None
    )
    state = _read_sidecar_state(export_dir, proj_dir)
    remote_target = state.get("remote_target") or manifest.get("remote_target") or None
    remote_job_id = state.get("remote_job_id") or manifest.get("remote_job_id") or None
    remote_cleaned = bool(
        state["remote_cleaned"]
        if "remote_cleaned" in state
        else manifest.get("remote_cleaned", False)
    )
    return {
        "export_id": export_dir.name,
        "base_model": manifest.get("base_model"),
        "adapter": manifest.get("adapter"),
        "format": fmt,
        "quant": manifest.get("quant"),
        "template": manifest.get("template"),
        "template_warning": manifest.get("template_warning"),
        "cleaned_intermediate": manifest.get("cleaned_intermediate") or [],
        "git_ignored": git_ignored,
        "git_commit": manifest.get("git_commit"),
        "created_at": manifest.get("created_at"),
        "local_path": relative_loc(root, str(export_dir)),
        "ollama_command": ollama_cmd,
        "remote_target": remote_target,
        "remote_job_id": remote_job_id,
        "remote_cleaned": remote_cleaned,
        "files": _safe_manifest_files(manifest.get("files")),
    }


def _list_exports(root: Path, proj_dir: Path) -> list[dict[str, Any]]:
    exports_root = proj_dir / model_export.DEFAULT_EXPORTS_DIR
    if not exports_root.is_dir() or exports_root.is_symlink():
        return []
    paths.assert_no_symlink_chain(exports_root, proj_dir)
    items: list[dict[str, Any]] = []
    for entry in sorted(exports_root.iterdir()):
        if entry.is_symlink() or not entry.is_dir() or not EXPORT_ID_RE.fullmatch(entry.name):
            continue
        manifest = _read_manifest_json(entry, proj_dir)
        if manifest is not None:
            items.append(_export_entry(root, proj_dir, entry, manifest))
    items.sort(
        key=lambda x: (str(x.get("created_at") or ""), str(x.get("export_id") or "")),
        reverse=True,
    )
    return items


def _resolve_export_download(
    proj_dir: Path, export_id: str, filename: str
) -> Path:
    safe_id = _validate_export_id(export_id)
    normalized = _validate_rel_filename(filename)
    if _is_cmd_json(normalized):
        raise HTTPException(status_code=404, detail="文件不存在或禁止下载")
    exports_root = proj_dir / model_export.DEFAULT_EXPORTS_DIR
    paths.assert_no_symlink_chain(exports_root, proj_dir)
    export_dir = exports_root / safe_id
    paths.assert_no_symlink_chain(export_dir, proj_dir)
    manifest = _read_manifest_json(export_dir, proj_dir)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"导出记录不存在：{safe_id}")
    allowed = {entry["path"] for entry in _safe_manifest_files(manifest.get("files"))}
    allowed.add(model_export.MANIFEST_NAME)
    if (export_dir / model_export.MODELFILE_NAME).is_file():
        allowed.add(model_export.MODELFILE_NAME)
    allowed = {entry for entry in allowed if not _is_cmd_json(entry)}
    if normalized not in allowed:
        raise HTTPException(status_code=404, detail=f"文件不在导出清单内：{normalized}")
    candidate = export_dir / normalized
    resolved = paths.assert_no_symlink_chain(candidate, export_dir)
    if not resolved.is_file() or not resolved.is_relative_to(export_dir.resolve()):
        raise HTTPException(status_code=404, detail=f"文件不存在：{normalized}")
    return resolved


def _stream_file_chunks(path: Path) -> Iterator[bytes]:
    handle = path.open("rb")
    try:
        while chunk := handle.read(DOWNLOAD_CHUNK_BYTES):
            yield chunk
    finally:
        handle.close()


def _is_archive_excluded(rel: Path) -> bool:
    if export.is_excluded(rel):
        return True
    name = rel.name.lower()
    if name in EXCLUDED_SECRET_NAMES or name.startswith(".env."):
        return True
    return name.endswith(EXCLUDED_SECRET_SUFFIXES)


def _write_archive_entry(
    zf: zipfile.ZipFile, file_path: Path, arcname: str, total_bytes: int
) -> int:
    with file_path.open("rb") as src, zf.open(arcname, "w") as dst:
        while chunk := src.read(ARCHIVE_CHUNK_BYTES):
            total_bytes += len(chunk)
            if total_bytes > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise FtwError(
                    f"工程骨架未压缩体积超过上限 {MAX_ARCHIVE_UNCOMPRESSED_BYTES} 字节",
                    code=EXIT_EXPORT,
                )
            dst.write(chunk)
    return total_bytes


def _build_project_zip(proj_dir: Path) -> Any:
    tmp = tempfile.TemporaryFile()
    file_count = 0
    total_bytes = 0
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for dirpath, dirnames, filenames in os.walk(proj_dir, followlinks=False):
                rel_dir = Path(dirpath).relative_to(proj_dir)
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if not (Path(dirpath) / d).is_symlink()
                    and d not in export.EXCLUDED_DIRS
                    and not _is_archive_excluded(rel_dir / d)
                )
                for fname in sorted(filenames):
                    fpath = Path(dirpath) / fname
                    if fpath.is_symlink():
                        continue
                    rel = fpath.relative_to(proj_dir)
                    if _is_archive_excluded(rel):
                        continue
                    try:
                        resolved = paths.assert_no_symlink_chain(fpath, proj_dir)
                    except FtwError:
                        continue
                    if not resolved.is_file():
                        continue
                    file_count += 1
                    if file_count > MAX_ARCHIVE_FILES:
                        raise FtwError(
                            f"工程骨架文件数超过上限 {MAX_ARCHIVE_FILES}", code=EXIT_EXPORT
                        )
                    total_bytes = _write_archive_entry(zf, resolved, rel.as_posix(), total_bytes)
        tmp.seek(0)
        return tmp
    except BaseException:
        tmp.close()
        raise


def _stream_temp_file(tmp: Any) -> Iterator[bytes]:
    try:
        while chunk := tmp.read(ARCHIVE_CHUNK_BYTES):
            yield chunk
    finally:
        tmp.close()


def _run_verify(proj_dir: Path, standalone: bool) -> list[verify.Issue]:
    if standalone:
        return verify.verify_project(proj_dir)
    if not (proj_dir / "project.yaml").is_file():
        return [verify.Issue("SPEC", f"{proj_dir} 不是生成的工程：缺 project.yaml")]
    _, errors = load_project(proj_dir / "project.yaml")
    issues = [verify.Issue("SPEC", str(error)) for error in errors]
    issues += verify.check_g1(proj_dir)
    issues += verify.check_g2(proj_dir)
    issues += verify.check_g3(proj_dir)
    issues += verify.check_g4(proj_dir)
    issues += verify._syntax_issues(proj_dir)
    issues += verify._source_path_issues(proj_dir)
    issues += verify.check_g6(proj_dir)
    return issues


def _handle_llama_cpp_install(
    root: Path, payload: LlamaCppInstallRequest, request: Request
) -> JSONResponse:
    key = idempotency_key(request)
    fp = jobs.request_fingerprint(payload.model_dump())
    found, bound = idempotent_lookup(root, LLAMA_CPP_INSTALL_SCOPE, key, fingerprint=fp)
    if found and bound is not None:
        return JSONResponse(
            status_code=200,
            content={
                "ok": True,
                "replayed": True,
                "status": scrub_obj(root, llama_cpp.probe_status(root)),
            },
        )
    if found or not jobs.idempotency_claim(root, LLAMA_CPP_INSTALL_SCOPE, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的安装请求正在处理，稍后重试")
    try:
        result = llama_cpp.install_llama_cpp(
            root, options=llama_cpp.InstallOptions(confirm=payload.confirm)
        )
    except FtwError as exc:
        jobs.idempotency_release(root, LLAMA_CPP_INSTALL_SCOPE, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, LLAMA_CPP_INSTALL_SCOPE, key)
        raise
    compact = json.dumps(
        {"installed": True, "tag": result["tag"], "platform_key": result["platform_key"]},
        ensure_ascii=False,
    )
    jobs.idempotency_bind(root, LLAMA_CPP_INSTALL_SCOPE, key, compact)
    return JSONResponse(status_code=200, content=scrub_obj(root, result))


def _dispatch_model_export(
    root: Path,
    name: str,
    payload: ModelExportRequest,
    opts: model_export.ExportOptions,
    request: Request,
) -> JSONResponse:
    key = idempotency_key(request)
    scope = f"model_export:{name}"
    fp = jobs.request_fingerprint(payload.model_dump(by_alias=True))
    found, bound_job_id = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound_job_id is not None:
        return JSONResponse(
            status_code=200,
            content={"job": job_payload(root, name, bound_job_id), "replayed": True},
        )
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的导出请求正在处理，稍后重试")
    try:
        kind, command, argv, preview = model_export.describe_model_export(
            root, name, options=opts
        )
        job = service.start_detached(root, name, kind, command, argv=argv)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return ftw_problem_response(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, job.id)
    return JSONResponse(
        status_code=202,
        content=scrub_obj(
            root,
            {
                "job": job.to_dict(),
                "replayed": False,
                "command": command,
                "export_id": preview["export_id"],
                "output_dir": preview["output_dir"],
                "template": preview["template"],
                "template_warning": preview.get("template_warning"),
                "cli": command,
            },
        ),
    )


def _remote_export_options(payload: ModelExportRequest) -> remote_export.RemoteExportOptions:
    return remote_export.RemoteExportOptions(
        fmt=payload.format,
        adapter=payload.adapter,
        quant=payload.quant,
        ollama_name=payload.ollama_name,
        register=payload.register_ollama,
        dry_run=payload.dry_run,
    )


def _dispatch_remote_model_export(
    root: Path,
    name: str,
    payload: ModelExportRequest,
    target_alias: str,
    request: Request,
) -> JSONResponse:
    key = idempotency_key(request)
    scope = f"model_export:{name}"
    fp = jobs.request_fingerprint(payload.model_dump(by_alias=True))
    found, bound_job_id = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound_job_id is not None:
        return JSONResponse(
            status_code=200,
            content={"job": job_payload(root, name, bound_job_id), "replayed": True},
        )
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的导出请求正在处理，稍后重试")
    try:
        opts = _remote_export_options(payload)
        job, preview = remote_export.dispatch_remote_export(root, name, target_alias, opts)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return target_failure(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, job.id)
    body = {
        "job": job.to_dict(),
        "replayed": False,
        "command": preview["cli"],
        "export_id": preview["export_id"],
        "output_dir": preview["output_dir"],
        "template": preview["template"],
        "template_warning": preview.get("template_warning"),
        "cli": preview["cli"],
        "target": preview["target"],
    }
    return JSONResponse(status_code=202, content=scrub_obj(root, body))


def _replay_json_response(
    root: Path, bound: str, fallback: dict[str, Any]
) -> JSONResponse:
    try:
        cached = json.loads(bound)
    except json.JSONDecodeError:
        cached = fallback
    if not isinstance(cached, dict):
        cached = fallback
    return JSONResponse(status_code=200, content=scrub_obj(root, {**cached, "replayed": True}))


def _handle_remote_collect(
    root: Path,
    name: str,
    job_id: str,
    payload: RemoteCollectRequest,
    request: Request,
) -> JSONResponse:
    key = idempotency_key(request)
    scope = f"model_export:{name}"
    fp = jobs.request_fingerprint(
        {"action": "remote-collect", "job_id": job_id, **payload.model_dump()}
    )
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound is not None:
        return _replay_json_response(root, bound, {"ok": True, "remote_job_id": job_id})
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的回收请求正在处理，稍后重试")
    try:
        default_alias, default_export_id = remote_export.resolve_collect_defaults(
            root, name, job_id
        )
        target_alias = payload.target.strip() or default_alias
        export_id = payload.export_id.strip() or default_export_id
        if not target_alias or not export_id:
            raise FtwError(
                f"缺少回收目标或 export_id：{job_id}",
                code=EXIT_CONFIG,
                hint="请传入 target/export_id，或确认本地 remote.json 存在",
            )
        result = remote_export.collect_remote_export(root, name, job_id, target_alias, export_id)
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return target_failure(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, json.dumps(result, ensure_ascii=False))
    return JSONResponse(status_code=200, content=scrub_obj(root, {**result, "replayed": False}))


def _handle_remote_cleanup(
    root: Path,
    name: str,
    export_id: str,
    payload: RemoteCleanupRequest,
    request: Request,
) -> JSONResponse:
    key = idempotency_key(request)
    scope = f"model_export:{name}"
    fp = jobs.request_fingerprint(
        {"action": "remote-cleanup", "export_id": export_id, **payload.model_dump()}
    )
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fp)
    if found and bound is not None:
        return _replay_json_response(
            root, bound, {"ok": True, "export_id": export_id, "cleaned": True}
        )
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fp):
        return problem_response(request, 409, "同一 Idempotency-Key 的清理请求正在处理，稍后重试")
    try:
        result = remote_export.cleanup_remote_export(
            root, name, export_id, confirm=payload.confirm
        )
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return target_failure(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    jobs.idempotency_bind(root, scope, key, json.dumps(result, ensure_ascii=False))
    return JSONResponse(status_code=200, content=scrub_obj(root, result))


def _handle_model_export_post(
    root: Path, name: str, payload: ModelExportRequest, request: Request
) -> JSONResponse:
    target_alias = payload.target.strip()
    if target_alias:
        if payload.dry_run:
            try:
                preview = remote_export.preview_remote_export(
                    root, name, target_alias, _remote_export_options(payload)
                )
            except FtwError as exc:
                return target_failure(root, request, exc)
            return JSONResponse(status_code=200, content=scrub_obj(root, preview))
        return _dispatch_remote_model_export(root, name, payload, target_alias, request)
    opts = model_export.ExportOptions(
        fmt=payload.format,
        adapter=payload.adapter,
        quant=payload.quant,
        ollama_name=payload.ollama_name,
        register=payload.register_ollama,
        dry_run=payload.dry_run,
    )
    if payload.dry_run:
        try:
            _kind, command, _argv, preview = model_export.describe_model_export(
                root, name, options=opts
            )
        except FtwError as exc:
            return ftw_problem_response(root, request, exc)
        return JSONResponse(status_code=200, content=scrub_obj(root, {**preview, "cli": command}))
    return _dispatch_model_export(root, name, payload, opts, request)


def _register_tool_routes(router: APIRouter, ctx: AppContext) -> None:
    @router.get(f"{API_PREFIX}/llama-cpp/status")
    def llama_cpp_status() -> JSONResponse:
        status = scrub_obj(ctx.root, llama_cpp.probe_status(ctx.root))
        return JSONResponse(status_code=200, content=status)

    @router.post(f"{API_PREFIX}/llama-cpp/install")
    def llama_cpp_install(payload: LlamaCppInstallRequest, request: Request) -> JSONResponse:
        return _handle_llama_cpp_install(ctx.root, payload, request)


def _register_model_export_routes(router: APIRouter, ctx: AppContext) -> None:
    @router.post(f"{API_PREFIX}/projects/{{name}}/model/exports", status_code=202)
    def create_model_export(
        name: str, payload: ModelExportRequest, request: Request
    ) -> JSONResponse:
        try:
            _safe_proj_dir(ctx.root, name)
        except FtwError as exc:
            return ftw_problem_response(ctx.root, request, exc)
        return _handle_model_export_post(ctx.root, name, payload, request)

    @router.get(f"{API_PREFIX}/projects/{{name}}/model/exports")
    def list_model_exports(name: str, request: Request) -> JSONResponse:
        try:
            proj_dir = _safe_proj_dir(ctx.root, name)
            items = _list_exports(ctx.root, proj_dir)
        except FtwError as exc:
            return ftw_problem_response(ctx.root, request, exc)
        return JSONResponse(status_code=200, content=scrub_obj(ctx.root, {"exports": items}))

    @router.get(
        f"{API_PREFIX}/projects/{{name}}/model/exports/{{export_id}}/files/{{filename:path}}"
    )
    def download_export_file(
        name: str, export_id: str, filename: str, request: Request
    ) -> Any:
        try:
            proj_dir = _safe_proj_dir(ctx.root, name)
            target = _resolve_export_download(proj_dir, export_id, filename)
        except FtwError as exc:
            return ftw_problem_response(ctx.root, request, exc)
        return StreamingResponse(
            _stream_file_chunks(target),
            media_type="application/octet-stream",
            headers=_attachment_headers(target.name),
        )

    _register_remote_export_routes(router, ctx)


def _register_remote_export_routes(router: APIRouter, ctx: AppContext) -> None:
    @router.post(f"{API_PREFIX}/projects/{{name}}/model/exports/{{job_id}}/collect")
    def collect_remote_model_export(
        name: str,
        job_id: str,
        request: Request,
        payload: RemoteCollectRequest | None = None,
    ) -> JSONResponse:
        try:
            _safe_proj_dir(ctx.root, name)
            safe_job_id = remote_export.validate_job_id(job_id)
        except FtwError as exc:
            return target_failure(ctx.root, request, exc)
        return _handle_remote_collect(
            ctx.root, name, safe_job_id, payload or RemoteCollectRequest(), request
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/model/exports/{{export_id}}/remote-cleanup")
    def cleanup_remote_model_export(
        name: str,
        export_id: str,
        payload: RemoteCleanupRequest,
        request: Request,
    ) -> JSONResponse:
        try:
            _safe_proj_dir(ctx.root, name)
            safe_id = _validate_export_id(export_id)
        except FtwError as exc:
            return target_failure(ctx.root, request, exc)
        return _handle_remote_cleanup(ctx.root, name, safe_id, payload, request)


def _register_verify_archive_routes(router: APIRouter, ctx: AppContext) -> None:
    @router.post(f"{API_PREFIX}/projects/{{name}}/verify")
    def verify_project_route(
        name: str, request: Request, payload: VerifyRequest | None = None
    ) -> JSONResponse:
        req = payload or VerifyRequest()
        try:
            proj_dir = _safe_proj_dir(ctx.root, name)
            issues = _run_verify(proj_dir, req.standalone)
        except FtwError as exc:
            return ftw_problem_response(ctx.root, request, exc)
        errors, notes = verify.split_notes(issues)
        cli = f"ftflow verify {name}" + (" --standalone" if req.standalone else "")
        body = {
            "ok": not errors,
            "standalone": req.standalone,
            "checks": verify.summarize(errors),
            "errors": [{"check": item.check, "message": item.message} for item in errors],
            "notes": [{"check": item.check, "message": item.message} for item in notes],
            "cli": cli,
            "trust_boundary": VERIFY_TRUST_BOUNDARY,
        }
        return JSONResponse(status_code=200, content=scrub_obj(ctx.root, body))

    @router.get(f"{API_PREFIX}/projects/{{name}}/export/archive")
    def export_archive_route(name: str, request: Request) -> Any:
        try:
            proj_dir = _safe_proj_dir(ctx.root, name)
            tmp = _build_project_zip(proj_dir)
        except FtwError as exc:
            return ftw_problem_response(ctx.root, request, exc)
        return StreamingResponse(
            _stream_temp_file(tmp),
            media_type="application/zip",
            headers=_attachment_headers(f"{name}-project.zip"),
        )


def _register_sweep_routes(router: APIRouter, ctx: AppContext) -> None:
    @router.get(f"{API_PREFIX}/projects/{{name}}/sweeps")
    def list_sweeps_route(name: str, request: Request) -> JSONResponse:
        try:
            proj_dir = _safe_proj_dir(ctx.root, name)
            items = sweep.list_sweeps(proj_dir)
        except FtwError as exc:
            return ftw_problem_response(ctx.root, request, exc)
        return JSONResponse(
            status_code=200,
            content=scrub_obj(ctx.root, {"sweeps": items, "cli": f"ftflow sweep {name}"}),
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/sweeps/{{key}}")
    def sweep_detail_route(name: str, key: str, request: Request) -> JSONResponse:
        try:
            proj_dir = _safe_proj_dir(ctx.root, name)
            summary = sweep.load_summary(proj_dir, key)
            report_md = sweep.load_report(proj_dir, key)
        except FtwError as exc:
            if "sweep 不存在" in exc.message:
                return problem_response(request, 404, exc.message, code=exc.code, hint=exc.hint)
            return ftw_problem_response(ctx.root, request, exc)
        body = {
            "key": key,
            "summary": summary,
            "report_md": report_md,
            "cli": f"ftflow sweep {name} --show {key}",
        }
        return JSONResponse(status_code=200, content=scrub_obj(ctx.root, body))


def build_router(ctx: AppContext) -> APIRouter:
    """装配导出、llama.cpp 安装、工程验收与 Sweep 只读子路由。"""
    router = APIRouter()
    _register_tool_routes(router, ctx)
    _register_model_export_routes(router, ctx)
    _register_verify_archive_routes(router, ctx)
    _register_sweep_routes(router, ctx)
    return router
