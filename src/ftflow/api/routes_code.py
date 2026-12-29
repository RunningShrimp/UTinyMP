"""代码域子路由（11c）：文件树、单文件只读/受控编辑、漂移处置与再生成裁决。"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ftflow.agent.code_proposals import is_allowed
from ftflow.api.common import (
    API_PREFIX,
    MAX_LIST_BYTES,
    MAX_PAGE_SIZE,
    AppContext,
    data_problem,
    idempotency_key,
    idempotent_lookup,
    problem_response,
    project_dir,
    valid_project,
)
from ftflow.core import drift, edits, generator, jobs
from ftflow.core.errors import FtwError


class FileSaveRequest(BaseModel):
    """GUI 编辑保存（04-codegen §6 D5 v1）：content 是目标文件的完整新内容。"""

    content: str = Field(min_length=1, max_length=256 * 1024)


class DriftResolveRequest(BaseModel):
    """漂移处置（04-codegen §5）：code_wins 手改迁回 Spec / spec_wins 按 Spec 再生成。"""

    action: Literal["code_wins", "spec_wins"]


class RegenerateResolveRequest(BaseModel):
    """再生成裁决（04-codegen §4）：逐文件 accept_new/keep_mine。"""

    resolutions: dict[str, Literal["accept_new", "keep_mine"]] = Field(min_length=1)
    confirmed: bool = False


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _classify_rendered_content(
    disk_content: str, render_hash: str, base_hash: str | None
) -> edits.FileState:
    disk_hash = _sha256_text(disk_content)
    if disk_hash == render_hash:
        return edits.FileState.GENERATED_CLEAN
    if base_hash is None:
        return edits.FileState.GENERATED_MODIFIED
    if disk_hash == base_hash:
        return (
            edits.FileState.SPEC_AHEAD
            if render_hash != base_hash
            else edits.FileState.GENERATED_CLEAN
        )
    return (
        edits.FileState.DIVERGED
        if render_hash != base_hash
        else edits.FileState.GENERATED_MODIFIED
    )


def _classify_single_file(
    proj_dir: Path, relative: str, content: str, rendered: str | None
) -> edits.FileState | None:
    """单文件状态判定：避免 GET /files/{path} 触发全树 os.walk 扫描。"""
    if rendered is None:
        return None if edits.is_forbidden(relative) else edits.FileState.USER_ADDED
    baseline = edits.baseline_read(proj_dir)
    return _classify_rendered_content(content, _sha256_text(rendered), baseline.get(relative))


def _scan_project_tree(
    proj_dir: Path, renderable: Mapping[str, str]
) -> tuple[dict[str, edits.FileState], list[str]]:
    """基于单次 render_files 结果一次 os.walk 同时算出文件状态与 .ftflow-new 清单。"""
    rendered_hash = {rel: _sha256_text(body) for rel, body in renderable.items()}
    baseline = edits.baseline_read(proj_dir)
    states: dict[str, edits.FileState] = {}
    ftflow_new: set[str] = set()
    suffix = edits.FTFLOW_NEW_SUFFIX
    for dirpath, dirnames, filenames in os.walk(proj_dir):
        rel_dir = Path(dirpath).relative_to(proj_dir)
        kept: list[str] = []
        for dirname in sorted(dirnames):
            rel_sub = (rel_dir / dirname).as_posix() if rel_dir != Path(".") else dirname
            if dirname in edits.CLASSIFY_SKIP_DIRS or rel_sub in edits.CLASSIFY_SKIP_DIRS:
                continue
            kept.append(dirname)
        dirnames[:] = kept
        for filename in sorted(filenames):
            relative = (rel_dir / filename).as_posix() if rel_dir != Path(".") else filename
            if relative.endswith(suffix):
                ftflow_new.add(relative[: -len(suffix)])
                continue
            if relative not in rendered_hash and edits.is_forbidden(relative):
                continue
            path = Path(dirpath) / filename
            if not path.is_file():
                continue
            if relative not in rendered_hash:
                states[relative] = edits.FileState.USER_ADDED
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                states[relative] = edits.FileState.GENERATED_MODIFIED
            else:
                states[relative] = _classify_rendered_content(
                    content, rendered_hash[relative], baseline.get(relative)
                )
    for relative in sorted(rendered_hash):
        if relative not in states:
            path = proj_dir / relative
            if path.is_file():
                try:
                    content = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    states[relative] = edits.FileState.GENERATED_MODIFIED
                else:
                    states[relative] = _classify_rendered_content(
                        content, rendered_hash[relative], baseline.get(relative)
                    )
        if (proj_dir / f"{relative}{suffix}").is_file():
            ftflow_new.add(relative)
    return dict(sorted(states.items())), sorted(ftflow_new)


def _regeneration_body(
    name: str, plan: generator.Regeneration, states: Mapping[str, edits.FileState]
) -> dict[str, Any]:
    return {
        "project": name,
        "added": sorted(plan.added),
        "changed": [
            {
                "path": relative,
                "state": states[relative].value if relative in states else None,
                "new_ref": f"{relative}{edits.FTFLOW_NEW_SUFFIX}",
            }
            for relative in sorted(plan.changed)
        ],
        "unchanged": sorted(plan.unchanged),
        "adopted": sorted(plan.adopted),
    }


def _optional_idempotency_key(request: Request) -> str | None:
    if not request.headers.get("idempotency-key", "").strip():
        return None
    return idempotency_key(request)


def _run_with_optional_idempotency(
    root: Path,
    request: Request,
    scope: str,
    fingerprint_payload: dict[str, Any],
    action: Callable[[], dict[str, Any]],
) -> JSONResponse:
    key = _optional_idempotency_key(request)
    if key is None:
        try:
            body = action()
        except FtwError as exc:
            return data_problem(root, request, exc)
        return JSONResponse(status_code=200, content=body)
    fingerprint = jobs.request_fingerprint(fingerprint_payload)
    found, bound = idempotent_lookup(root, scope, key, fingerprint=fingerprint)
    if found and bound is not None:
        try:
            cached = json.loads(bound)
        except ValueError:
            cached = None
        if isinstance(cached, dict):
            cached["replayed"] = True
            return JSONResponse(status_code=200, content=cached)
    if found or not jobs.idempotency_claim(root, scope, key, fingerprint=fingerprint):
        return problem_response(request, 409, "同一 Idempotency-Key 的请求正在处理，稍后重试")
    try:
        body = action()
    except FtwError as exc:
        jobs.idempotency_release(root, scope, key)
        return data_problem(root, request, exc)
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    try:
        jobs.idempotency_bind(root, scope, key, json.dumps(body, ensure_ascii=False))
    except BaseException:
        jobs.idempotency_release(root, scope, key)
        raise
    return JSONResponse(status_code=200, content=body)


def build_router(ctx: AppContext) -> APIRouter:
    """装配代码域路由。"""
    root = ctx.root
    router = APIRouter()

    @router.get(f"{API_PREFIX}/projects/{{name}}/files")
    def project_files(name: str, request: Request) -> JSONResponse:
        """文件树：单次请求只调用一次 render_files + 一次剪枝遍历。"""
        proj_dir, project = valid_project(root, name)
        try:
            renderable = generator.render_files(project)
            adopted = set(generator.adopted_files(proj_dir))
            states, ftflow_new = _scan_project_tree(proj_dir, renderable)
        except FtwError as exc:
            return data_problem(root, request, exc)
        user_added_all = sorted(
            relative
            for relative, state in states.items()
            if state == edits.FileState.USER_ADDED
        )
        return JSONResponse(
            status_code=200,
            content={
                "project": name,
                "files": [
                    {
                        "path": relative,
                        "state": states[relative].value if relative in states else None,
                        "adopted": relative in adopted,
                        "editable": is_allowed(relative),
                    }
                    for relative in sorted(renderable)
                ],
                "user_added": user_added_all[:MAX_PAGE_SIZE],
                "user_added_total": len(user_added_all),
                "ftflow_new": ftflow_new,
                "adopted": sorted(adopted),
            },
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/files/{{path:path}}")
    def project_file(name: str, path: str, request: Request) -> JSONResponse:
        """只读单文件：单次 render_files，不触发全树扫描。"""
        proj_dir, project = valid_project(root, name)
        try:
            relative = edits.check_target(path)
            disk = edits.resolve_inside(proj_dir, relative)
        except FtwError as exc:
            return data_problem(root, request, exc)
        if not disk.is_file():
            raise HTTPException(status_code=404, detail=f"文件不存在：{relative}")
        if disk.stat().st_size > MAX_LIST_BYTES:
            raise HTTPException(
                status_code=422, detail=f"文件超过响应上限（{MAX_LIST_BYTES} 字节）：{relative}"
            )
        try:
            content = disk.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise HTTPException(
                status_code=422, detail=f"不是可读文本文件：{relative}（{exc}）"
            ) from exc
        try:
            rendered = generator.render_files(project).get(relative)
            state = _classify_single_file(proj_dir, relative, content, rendered)
        except FtwError as exc:
            return data_problem(root, request, exc)
        return JSONResponse(
            status_code=200,
            content={
                "project": name,
                "path": relative,
                "state": state.value if state else None,
                "editable": is_allowed(relative),
                "content": content,
                "rendered": rendered,
            },
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/files/{{path:path}}")
    def save_project_file(
        name: str, path: str, payload: FileSaveRequest, request: Request
    ) -> JSONResponse:
        """GUI 编辑保存（04-codegen §6 D5 v1 受控编辑）。"""
        project_dir(root, name)
        try:
            relative = edits.check_target(path)
        except FtwError as exc:
            return data_problem(root, request, exc)
        if not is_allowed(relative):
            raise HTTPException(
                status_code=422,
                detail=f"文件不在受控编辑白名单：{relative}"
                "（project.yaml/recipe/pipeline 的修改走对话改参数或 CLI）",
            )

        def _do_save() -> dict[str, Any]:
            result = edits.apply_edit(
                root,
                name,
                relative,
                payload.content,
                source=edits.EditSource.GUI,
                actor="human",
            )
            return result.to_dict()

        return _run_with_optional_idempotency(
            root,
            request,
            f"apply_code:{name}:file:{relative}",
            {"path": relative, **payload.model_dump()},
            _do_save,
        )

    @router.get(f"{API_PREFIX}/projects/{{name}}/drift")
    def project_drift(name: str, request: Request) -> JSONResponse:
        proj_dir = project_dir(root, name)
        try:
            report = drift.detect_drift(proj_dir)
        except FtwError as exc:
            return data_problem(root, request, exc)
        return JSONResponse(status_code=200, content={"project": name, **report.to_dict()})

    @router.post(f"{API_PREFIX}/projects/{{name}}/drift/resolve")
    def resolve_project_drift(
        name: str, payload: DriftResolveRequest, request: Request
    ) -> JSONResponse:
        proj_dir = project_dir(root, name)

        def _do_resolve() -> dict[str, Any]:
            if payload.action == "code_wins":
                result = drift.resolve_code_wins(proj_dir, actor="human")
            else:
                result = drift.resolve_spec_wins(proj_dir, actor="human", confirmed=True)
            return {"project": name, "action": payload.action, **result}

        return _run_with_optional_idempotency(
            root,
            request,
            f"apply_code:{name}:drift",
            payload.model_dump(),
            _do_resolve,
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/regenerate")
    def regenerate_project(name: str, request: Request) -> JSONResponse:
        proj_dir, project = valid_project(root, name)

        def _do_regenerate() -> dict[str, Any]:
            plan = generator.stage_regeneration(proj_dir, project)
            states = edits.classify_files(proj_dir, project)
            body = _regeneration_body(name, plan, states)
            body["cli"] = f"ftflow regenerate {name}"
            return body

        return _run_with_optional_idempotency(
            root,
            request,
            f"apply_code:{name}:regenerate",
            {"project": name},
            _do_regenerate,
        )

    @router.post(f"{API_PREFIX}/projects/{{name}}/regenerate/resolve")
    def resolve_project_regeneration(
        name: str, payload: RegenerateResolveRequest, request: Request
    ) -> JSONResponse:
        project_dir(root, name)

        def _do_resolve_regen() -> dict[str, Any]:
            plan = generator.resolve_regeneration(
                root,
                name,
                payload.resolutions,
                actor="human",
                confirmed=payload.confirmed,
            )
            proj_dir, project = valid_project(root, name)
            states = edits.classify_files(proj_dir, project)
            body = _regeneration_body(name, plan, states)
            body["resolutions"] = dict(payload.resolutions)
            return body

        return _run_with_optional_idempotency(
            root,
            request,
            f"apply_code:{name}:regenerate_resolve",
            payload.model_dump(),
            _do_resolve_regen,
        )

    return router
