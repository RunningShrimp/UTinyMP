"""数据工作台领域核心（REQ-DATA-202, REQ-DATA-203 / ADR-0026 决策 3）。

涵盖：实时报告与就绪度汇总、样本分页/检索、坏行与全量泄漏冲突查询、
显式逐条消息校验、不可变 vNNN 快照、sources.lock 清理、两阶段锁释放重建
（退出 dual flock 后才调用 runner.execute，杜绝同进程 flock 自死锁），以及
基于 PromptIndex.match_all + Union-Find 的全局 R2 自动去重。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import (
    audit,
    eval_report,
    importer,
    jobs,
    lifecycle,
    locks,
    profile,
    runner,
    workspace,
)
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_PARSE,
    EXIT_QUALITY_GATE,
    EXIT_RUNTIME,
    EXIT_SOURCE,
    FtwError,
)

logger = logging.getLogger("ftflow.data_workbench")

VALID_SPLITS = ("raw", "train", "valid", "test")
VALID_ROLES = frozenset({"system", "user", "assistant"})
VALID_SOURCE_TAGS = frozenset({"playground", "manual", "trace"})
MAX_APPEND_MESSAGES = 64
MAX_MESSAGE_CONTENT_CHARS = 8192
RAW_REL_PATH = f"{importer.SOURCE_DIR}/{importer.TARGET}"
LOCK_REL_PATH = f"{importer.SOURCE_DIR}/{importer.LOCK_FILE}"
IMPORT_REPORT_REL_PATH = f"{importer.SOURCE_DIR}/{importer.REPORT}"
REJECTS_REL_PATH = f"{importer.SOURCE_DIR}/rejects.jsonl"
LEAKAGE_REL_PATH = "reports/leakage.json"
DATA_QUALITY_REL_PATH = "reports/data_quality.json"
EVALUATION_REL_PATH = "reports/evaluation.json"
EVAL_JUDGE_REL_PATH = eval_report.EVAL_JUDGE_REL_PATH
DEFAULT_SAMPLE_LIMIT = 20
MAX_SAMPLE_LIMIT = 100
DEFAULT_REJECT_LIMIT = 50
MAX_REJECT_LIMIT = 200
DEFAULT_OVERLAP_LIMIT = 200
MAX_OVERLAP_LIMIT = 1000
REJECT_RAW_PREVIEW_CHARS = 200
FILE_MODE = 0o644


@dataclass(frozen=True)
class SampleEdit:
    """单行在线编辑载荷（row_index 为 1-based 非空行号）。"""

    row_index: int
    messages: list[dict[str, str]]
    actor: str = "web"
    rebuild: bool = True


@dataclass(frozen=True)
class SampleAppend:
    """追加单条对话样本载荷（默认用于 Playground 反馈回流）。"""

    messages: list[dict[str, str]]
    actor: str = "web"
    rebuild: bool = False
    source_tag: str = "playground"


@dataclass(frozen=True)
class MutationOptions:
    """批量删除与全局自动去重选项。"""

    confirm: bool = False
    actor: str = "web"
    rebuild: bool = True


@dataclass(frozen=True)
class _Phase1Commit:
    new_rows: list[dict[str, Any]]
    audit_record: dict[str, Any]


@dataclass(frozen=True)
class _Phase1Result:
    snapshot: str | None
    rows: int
    readiness: dict[str, Any]
    audit_ref: str
    profile_warning: str | None = None


def _project_path(root: Path, name: str) -> Path:
    workspace.validate_project_name(name)
    project_dir = root / "projects" / name
    lifecycle.assert_no_symlink_chain(project_dir, root)
    manifest = project_dir / importer.PROJECT_YAML
    lifecycle.assert_no_symlink_chain(manifest, root)
    if not project_dir.is_dir() or not manifest.is_file():
        raise FtwError(f"工程不存在：{name}", code=EXIT_CONFIG)
    return project_dir


def _ensure_idle(root: Path, name: str) -> None:
    active = jobs.active_project_jobs(root, name)
    if active:
        ids = ", ".join(job.id for job in active[:5])
        raise FtwError(
            f"工程 {name} 存在活跃任务（{ids}），暂不能修改数据",
            code=EXIT_CONCURRENT,
            hint="请等待当前任务结束或先停止任务（R1/R6）",
        )


def _ensure_can_append(root: Path, name: str, *, allow_serve: bool) -> None:
    """追加守卫：不重建时放行 serve.http，仍拦截训练/构建/评测/导出等活跃任务。"""
    if not allow_serve:
        _ensure_idle(root, name)
        return
    blocking = [
        job for job in jobs.active_project_jobs(root, name) if job.kind != runner.KIND_SERVE
    ]
    if blocking:
        ids = ", ".join(job.id for job in blocking[:5])
        raise FtwError(
            f"工程 {name} 存在活跃任务（{ids}），暂不能追加样本",
            code=EXIT_CONCURRENT,
            hint="请等待当前任务结束或先停止任务（R1/R6）",
        )


def _require_confirm(confirm: bool, action: str) -> None:
    if not confirm:
        raise FtwError(
            f"{action}命中 R4 审批红线，需要显式确认",
            code=EXIT_APPROVAL,
            hint="请传入 confirm=true 后再执行",
        )


def _validate_int_param(
    value: Any, *, field: str, minimum: int, maximum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FtwError(f"{field} 必须是整数", code=EXIT_PARSE)
    if value < minimum:
        raise FtwError(f"{field} 必须 >= {minimum}：{value}", code=EXIT_PARSE)
    if maximum is not None and value > maximum:
        raise FtwError(f"{field} 必须在 {minimum}..{maximum} 之间：{value}", code=EXIT_PARSE)
    return value


def _validate_edit_messages(messages: Any) -> list[dict[str, str]]:
    """显式逐条校验对话消息（绝不依赖松散的 importer.normalize）。"""
    if not isinstance(messages, list) or not messages:
        raise FtwError("messages 必须是非空数组", code=EXIT_PARSE)
    cleaned: list[dict[str, str]] = []
    roles: set[str] = set()
    for idx, entry in enumerate(messages, 1):
        if not isinstance(entry, dict):
            raise FtwError(f"messages[{idx}] 必须是对象", code=EXIT_PARSE)
        role = entry.get("role")
        if not isinstance(role, str) or role not in VALID_ROLES:
            raise FtwError(
                f"messages[{idx}].role 非法：{role!r}（仅允许 system / user / assistant）",
                code=EXIT_PARSE,
            )
        content = entry.get("content")
        if not isinstance(content, str) or not content.strip():
            raise FtwError(f"messages[{idx}].content 必须是非空字符串", code=EXIT_PARSE)
        if "\x00" in content:
            raise FtwError(f"messages[{idx}].content 不能包含空字节", code=EXIT_PARSE)
        roles.add(role)
        cleaned.append({"role": role, "content": content})
    if "user" not in roles or "assistant" not in roles:
        raise FtwError("messages 至少需要包含一条 user 和一条 assistant 消息", code=EXIT_PARSE)
    return cleaned


def _atomic_write_bytes(path: Path, content: bytes, boundary: Path) -> None:
    lifecycle.assert_no_symlink_chain(path, boundary)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, FILE_MODE)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, text: str, boundary: Path) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"), boundary)


def _read_optional_json(path: Path, boundary: Path) -> Any:
    lifecycle.assert_no_symlink_chain(path, boundary)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_jsonl_strict(path: Path, boundary: Path) -> list[dict[str, Any]]:
    lifecycle.assert_no_symlink_chain(path, boundary)
    if not path.is_file():
        raise FtwError(f"缺少数据源：{RAW_REL_PATH}", code=EXIT_SOURCE)
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise FtwError(
                        f"{path.name}:{line_no} JSON 解析失败：{exc.msg}", code=EXIT_PARSE
                    ) from exc
                if not isinstance(parsed, dict):
                    raise FtwError(f"{path.name}:{line_no} 每行必须是 JSON 对象", code=EXIT_PARSE)
                rows.append(parsed)
    except UnicodeDecodeError as exc:
        raise FtwError(f"{path.name} UTF-8 解码失败：{exc}", code=EXIT_PARSE) from exc
    return rows


def _read_jsonl_lenient(path: Path, boundary: Path) -> list[tuple[int, dict[str, Any]]]:
    lifecycle.assert_no_symlink_chain(path, boundary)
    if not path.is_file():
        return []
    rows: list[tuple[int, dict[str, Any]]] = []
    idx = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                idx += 1
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    rows.append((idx, parsed))
    except OSError:
        return []
    return rows


def _snapshot_raw_safe(project_dir: Path, root: Path) -> str | None:
    source_dir = project_dir / importer.SOURCE_DIR
    raw_path = source_dir / importer.TARGET
    lifecycle.assert_no_symlink_chain(source_dir, root)
    lifecycle.assert_no_symlink_chain(raw_path, root)
    if not raw_path.is_file() or raw_path.stat().st_size == 0:
        return None
    highest = 0
    for entry in source_dir.glob(f"{importer.SNAPSHOT_PREFIX}*"):
        suffix = entry.name[len(importer.SNAPSHOT_PREFIX) :]
        if suffix.isascii() and suffix.isdigit():
            lifecycle.assert_no_symlink_chain(entry, root)
            if entry.is_dir():
                highest = max(highest, int(suffix))
    folder = source_dir / f"{importer.SNAPSHOT_PREFIX}{highest + 1:03d}"
    snapshot_file = folder / importer.TARGET
    lifecycle.assert_no_symlink_chain(folder, root)
    lifecycle.assert_no_symlink_chain(snapshot_file, root)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw_path, snapshot_file, follow_symlinks=False)
    return f"{importer.SOURCE_DIR}/{folder.name}/{importer.TARGET}"


def _update_sources_lock(
    project_dir: Path,
    root: Path,
    snapshot: str | None,
    digest: str,
    row_count: int,
) -> None:
    lock_path = project_dir / LOCK_REL_PATH
    lifecycle.assert_no_symlink_chain(lock_path, root)
    raw_path = project_dir / RAW_REL_PATH
    origin = RAW_REL_PATH
    kept: list[dict[str, Any]] = []
    for old in importer.read_sources_lock(project_dir):
        if old.get("id") != "raw":
            kept.append(old)
            continue
        if old.get("kind") == "collected":
            kept.append(old)
            continue
        if isinstance(old.get("origin"), str) and old["origin"]:
            origin = old["origin"]
        if snapshot:
            moved = dict(old)
            moved["id"] = f"raw_{Path(snapshot).parent.name}"
            moved["path"] = snapshot
            kept.append(moved)
    # 新 raw 条目显式剥离过期的 sheet 与 mapping，防重新导入旧源误判 duplicate。
    fresh_entry: dict[str, Any] = {
        "id": "raw",
        "type": "local",
        "path": RAW_REL_PATH,
        "origin": origin,
        "format": "jsonl",
        "size": raw_path.stat().st_size,
        "sha256": digest,
        "rows": row_count,
        "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    kept.append(fresh_entry)
    payload = {
        "version": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sources": kept,
    }
    text = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
    _atomic_write_text(lock_path, text, root)


def _check_profile_paths(project_dir: Path, root: Path) -> None:
    lifecycle.assert_no_symlink_chain(project_dir / "reports", root)
    lifecycle.assert_no_symlink_chain(project_dir / profile.PROFILE_PATH, root)
    lifecycle.assert_no_symlink_chain(project_dir / profile.GENERATION_PATH, root)


def _precheck_phase1_paths(root: Path, project_dir: Path, name: str) -> Path:
    raw_path = project_dir / RAW_REL_PATH
    lifecycle.assert_no_symlink_chain(project_dir / importer.SOURCE_DIR, root)
    lifecycle.assert_no_symlink_chain(raw_path, root)
    lifecycle.assert_no_symlink_chain(project_dir / LOCK_REL_PATH, root)
    lifecycle.assert_no_symlink_chain(root / "agent" / "audit" / f"{name}.jsonl", root)
    _check_profile_paths(project_dir, root)
    return raw_path


def _refresh_profile_soft(project_dir: Path, name: str) -> str | None:
    try:
        profile.generate_profile(project_dir)
    except Exception as exc:  # noqa: BLE001 - 画像失败不回滚已提交变更，避免重试双删
        logger.warning("数据工作台刷新画像失败（%s）：%s", name, exc)
        return f"数据画像刷新失败：{exc}"
    return None


def _check_validated_symlinks(project_dir: Path, boundary: Path) -> None:
    validated_dir = project_dir / audit.VALIDATED_DIR
    lifecycle.assert_no_symlink_chain(validated_dir, boundary)
    for split_name in audit.SPLITS:
        lifecycle.assert_no_symlink_chain(validated_dir / f"{split_name}.jsonl", boundary)


def _commit_phase1(
    root: Path, project_dir: Path, name: str, commit: _Phase1Commit
) -> _Phase1Result:
    raw_path = _precheck_phase1_paths(root, project_dir, name)
    snapshot = _snapshot_raw_safe(project_dir, root)
    serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in commit.new_rows)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    _atomic_write_text(raw_path, serialized, root)
    _update_sources_lock(project_dir, root, snapshot, digest, len(commit.new_rows))
    profile_warning = _refresh_profile_soft(project_dir, name)
    record: dict[str, Any] = {
        **commit.audit_record,
        "snapshot": snapshot,
        "rows": len(commit.new_rows),
        "sha256": digest,
    }
    if profile_warning is not None:
        record["profile_warning"] = profile_warning
    audit_ref = lifecycle.append_project_audit(root, name, record)
    readiness = importer.assess_readiness(len(commit.new_rows))
    return _Phase1Result(
        snapshot=snapshot,
        rows=len(commit.new_rows),
        readiness=readiness,
        audit_ref=audit_ref,
        profile_warning=profile_warning,
    )


def _write_leakage_report(project_dir: Path, root: Path, report: dict[str, Any]) -> None:
    leakage_path = project_dir / LEAKAGE_REL_PATH
    lifecycle.assert_no_symlink_chain(project_dir / "reports", root)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    _atomic_write_text(leakage_path, text, root)


def _rebuild_error(code: int, message: str, hint: str | None = None) -> dict[str, Any]:
    return {
        "rebuilt": False,
        "rebuild_error": {
            "code": code,
            "message": message,
            "hint": hint or "数据已保存并留存快照，请稍后手动重试「构建数据」",
        },
        "leakage": None,
    }


def _run_phase2_rebuild(
    root: Path, project_dir: Path, name: str, row_count: int
) -> dict[str, Any]:
    """阶段 2（调用前必须已释放 dual flock）：重跑 build_data.py 并原子写 leakage.json。"""
    if row_count < importer.READINESS_MIN_ROWS:
        return {"rebuilt": False, "rebuild_error": None, "leakage": None}
    if not (project_dir / "build_data.py").is_file():
        return _rebuild_error(
            EXIT_CONFIG, "缺少 build_data.py，已跳过重建", "先运行 ftflow regenerate"
        )
    try:
        kind, command, argv = runner.describe_build(project_dir, use_container=False)
        job = runner.execute(root, project_dir, name, kind, command, argv)
    except FtwError as exc:
        return _rebuild_error(exc.code, exc.message, exc.hint)
    if job.exit_code != 0:
        code = int(job.exit_code) if job.exit_code is not None else EXIT_RUNTIME
        return _rebuild_error(
            code,
            f"数据构建失败（job {job.id}，退出码 {code}）",
            "请查看任务日志修复后手动重试「构建数据」",
        )
    try:
        _check_validated_symlinks(project_dir, root)
        leakage = audit.audit_overlaps(project_dir, require_splits=True)
        _write_leakage_report(project_dir, root, leakage)
    except FtwError as exc:
        return _rebuild_error(exc.code, exc.message, exc.hint)
    except (OSError, UnicodeDecodeError) as exc:
        return _rebuild_error(EXIT_PARSE, f"泄漏审计读取失败：{exc}")
    return {"rebuilt": True, "rebuild_error": None, "leakage": leakage}


def _no_rebuild() -> dict[str, Any]:
    return {"rebuilt": False, "rebuild_error": None, "leakage": None}


def _count_build_rejects(project_dir: Path) -> int:
    rejects_path = project_dir / REJECTS_REL_PATH
    lifecycle.assert_no_symlink_chain(rejects_path, project_dir)
    if not rejects_path.is_file():
        return 0
    return importer.count_effective_rows(rejects_path, stop_at=sys.maxsize)


def _import_rejected_count(import_report: Any) -> int:
    if not isinstance(import_report, dict):
        return 0
    value = import_report.get("rejected", 0)
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def read_workbench_reports(project_dir: Path) -> dict[str, Any]:
    """聚合工作台只读报告；readiness 始终按实时 raw.jsonl 行数计算。"""
    import_report = _read_optional_json(project_dir / IMPORT_REPORT_REL_PATH, project_dir)
    raw_path = project_dir / RAW_REL_PATH
    lifecycle.assert_no_symlink_chain(raw_path, project_dir)
    live_rows = (
        importer.count_effective_rows(raw_path, stop_at=sys.maxsize) if raw_path.is_file() else 0
    )
    import_rej = _import_rejected_count(import_report)
    build_rej = _count_build_rejects(project_dir)
    evaluation = _read_optional_json(project_dir / EVALUATION_REL_PATH, project_dir)
    evaluation_summary = (
        eval_report.build_evaluation_summary(evaluation) if isinstance(evaluation, dict) else None
    )
    evaluation_judge = _read_optional_json(project_dir / EVAL_JUDGE_REL_PATH, project_dir)
    return {
        "leakage": _read_optional_json(project_dir / LEAKAGE_REL_PATH, project_dir),
        "evaluation": evaluation,
        "evaluation_summary": evaluation_summary,
        "evaluation_judge": evaluation_judge,
        "profile": _read_optional_json(project_dir / profile.PROFILE_PATH, project_dir),
        "import_report": import_report,
        "data_quality": _read_optional_json(project_dir / DATA_QUALITY_REL_PATH, project_dir),
        "rejects_count": import_rej + build_rej,
        "readiness": importer.assess_readiness(live_rows),
    }


def list_samples(
    project_dir: Path,
    *,
    offset: int = 0,
    limit: int = DEFAULT_SAMPLE_LIMIT,
    query: str = "",
    split: str = "raw",
) -> dict[str, Any]:
    """分页检索 raw 或 validated 分片样本（casefold 子串匹配，validated 标只读）。"""
    if split not in VALID_SPLITS:
        raise FtwError(
            f"不支持的分片：{split}（可选：{' / '.join(VALID_SPLITS)}）", code=EXIT_PARSE
        )
    safe_offset = _validate_int_param(offset, field="offset", minimum=0)
    safe_limit = _validate_int_param(limit, field="limit", minimum=1, maximum=MAX_SAMPLE_LIMIT)
    readonly = split != "raw"
    target = (
        project_dir / RAW_REL_PATH
        if split == "raw"
        else project_dir / audit.VALIDATED_DIR / f"{split}.jsonl"
    )
    rows = _read_jsonl_lenient(target, project_dir)
    needle = query.casefold()
    items: list[dict[str, Any]] = []
    matched = 0
    for row_index, row in rows:
        if needle and needle not in json.dumps(row, ensure_ascii=False).casefold():
            continue
        if safe_offset <= matched < safe_offset + safe_limit:
            messages = row.get("messages")
            items.append(
                {
                    "row_index": row_index,
                    "messages": messages if isinstance(messages, list) else [],
                    "prompt": audit.prompt_of(row),
                    "row": row,
                }
            )
        matched += 1
    return {
        "split": split,
        "readonly": readonly,
        "total": matched,
        "offset": safe_offset,
        "limit": safe_limit,
        "query": query,
        "items": items,
    }


def _read_build_rejects(project_dir: Path, safe_limit: int) -> tuple[int, list[dict[str, Any]]]:
    rejects_path = project_dir / REJECTS_REL_PATH
    lifecycle.assert_no_symlink_chain(rejects_path, project_dir)
    if not rejects_path.is_file():
        return 0, []
    build_count = 0
    build_items: list[dict[str, Any]] = []
    with rejects_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            build_count += 1
            if len(build_items) >= safe_limit:
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                build_items.append(
                    {
                        "line": line_no,
                        "reason": "JSON 解析失败",
                        "raw": text[:REJECT_RAW_PREVIEW_CHARS],
                    }
                )
                continue
            if isinstance(parsed, dict):
                build_items.append(parsed)
            else:
                build_items.append(
                    {
                        "line": line_no,
                        "reason": "坏行记录不是 JSON 对象",
                        "raw": text[:REJECT_RAW_PREVIEW_CHARS],
                    }
                )
    return build_count, build_items


def list_rejects(
    project_dir: Path, *, limit: int = DEFAULT_REJECT_LIMIT
) -> dict[str, Any]:
    """汇总导入阶段坏行预览与构建阶段 rejects.jsonl 记录。"""
    safe_limit = _validate_int_param(limit, field="limit", minimum=1, maximum=MAX_REJECT_LIMIT)
    import_report = _read_optional_json(project_dir / IMPORT_REPORT_REL_PATH, project_dir)
    import_count = _import_rejected_count(import_report)
    raw_samples = (
        import_report.get("rejected_samples") if isinstance(import_report, dict) else None
    )
    import_samples = list(raw_samples[:safe_limit]) if isinstance(raw_samples, list) else []
    build_count, build_items = _read_build_rejects(project_dir, safe_limit)
    return {
        "import_rejected_count": import_count,
        "import_rejected_samples": import_samples,
        "build_rejects_count": build_count,
        "build_rejects": build_items,
    }


def list_overlap_conflicts(
    project_dir: Path, *, limit: int = DEFAULT_OVERLAP_LIMIT
) -> dict[str, Any]:
    """返回无 MAX_OVERLAPS=50 截断的泄漏冲突列表，并反查 raw.jsonl 行号。

    索引约定：`raw_rows` 与样本 API（`list_samples` / `edit` / `delete`）均为 1-based；
    `overlaps[].row` 与 `overlaps[].test_row` 继承 `audit.py` 口径，保持 0-based。
    """
    safe_limit = _validate_int_param(limit, field="limit", minimum=1, maximum=MAX_OVERLAP_LIMIT)
    _check_validated_symlinks(project_dir, project_dir)
    splits = {
        name: [
            row
            for _, row in _read_jsonl_lenient(
                project_dir / audit.VALIDATED_DIR / f"{name}.jsonl", project_dir
            )
        ]
        for name in audit.SPLITS
    }
    raw_by_norm: dict[str, list[int]] = {}
    for row_index, row in _read_jsonl_lenient(project_dir / RAW_REL_PATH, project_dir):
        norm = audit.build_prompt(row).norm
        if norm:
            raw_by_norm.setdefault(norm, []).append(row_index)
    all_overlaps = audit.find_all_overlaps(splits)
    enriched: list[dict[str, Any]] = []
    for item in all_overlaps[:safe_limit]:
        left_norm = audit.build_prompt(splits[item["split"]][item["row"]]).norm
        right_norm = audit.build_prompt(splits[item["other_split"]][item["test_row"]]).norm
        raw_rows = sorted(
            {*(raw_by_norm.get(left_norm) or ()), *(raw_by_norm.get(right_norm) or ())}
        )
        enriched.append({**item, "raw_rows": raw_rows})
    return {
        "total": len(all_overlaps),
        "truncated": len(all_overlaps) > safe_limit,
        "overlaps": enriched,
    }


def edit_sample_row(root: Path, name: str, edit: SampleEdit) -> dict[str, Any]:
    """编辑 raw.jsonl 单行对话消息：显式校验 → 快照 → 原子写 → 释放双锁 → 阶段 2 重建。"""
    row_index = _validate_int_param(edit.row_index, field="row_index", minimum=1)
    cleaned_messages = _validate_edit_messages(edit.messages)
    project_dir = _project_path(root, name)
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        _ensure_idle(root, name)
        rows = _read_jsonl_strict(project_dir / RAW_REL_PATH, root)
        if row_index > len(rows):
            raise FtwError(f"row_index 超出范围（1..{len(rows)}）：{row_index}", code=EXIT_PARSE)
        new_rows = list(rows)
        new_rows[row_index - 1] = {**rows[row_index - 1], "messages": cleaned_messages}
        commit = _Phase1Commit(
            new_rows=new_rows,
            audit_record={"action": "data.edit_row", "actor": edit.actor, "row_index": row_index},
        )
        phase1 = _commit_phase1(root, project_dir, name, commit)
    phase2 = (
        _run_phase2_rebuild(root, project_dir, name, phase1.rows)
        if edit.rebuild
        else _no_rebuild()
    )
    return {
        "ok": True,
        "snapshot": phase1.snapshot,
        "rows": phase1.rows,
        "readiness": phase1.readiness,
        "profile_warning": phase1.profile_warning,
        **phase2,
        "audit_ref": phase1.audit_ref,
    }


def _validate_append_messages(messages: Any) -> list[dict[str, str]]:
    cleaned = _validate_edit_messages(messages)
    if len(cleaned) > MAX_APPEND_MESSAGES:
        raise FtwError(f"messages 最多允许 {MAX_APPEND_MESSAGES} 条消息", code=EXIT_PARSE)
    for idx, entry in enumerate(cleaned, 1):
        if len(entry["content"]) > MAX_MESSAGE_CONTENT_CHARS:
            raise FtwError(
                f"messages[{idx}].content 超过上限（{MAX_MESSAGE_CONTENT_CHARS} 字符）",
                code=EXIT_PARSE,
            )
    return cleaned


def append_sample(root: Path, name: str, sample: SampleAppend) -> dict[str, Any]:
    """追加单条对话样本至 raw.jsonl：校验 → 快照 → 原子写与审计 → 释放双锁 → 可选重建。"""
    if not isinstance(sample.source_tag, str) or sample.source_tag not in VALID_SOURCE_TAGS:
        allowed = " / ".join(sorted(VALID_SOURCE_TAGS))
        raise FtwError(
            f"不支持的 source_tag：{sample.source_tag!r}（仅允许 {allowed}）",
            code=EXIT_PARSE,
        )
    cleaned_messages = _validate_append_messages(sample.messages)
    project_dir = _project_path(root, name)
    # rebuild=False 取共享工程锁以与 live serve.http 共存，edit:<name> 仍串行化追加写入。
    proj_lock = (
        runner.project_lock(name)
        if sample.rebuild
        else f"{locks.SHARED_PREFIX}{runner.project_lock(name)}"
    )
    with locks.acquire(root, (proj_lock, f"edit:{name}")):
        _ensure_can_append(root, name, allow_serve=not sample.rebuild)
        # 读 raw.jsonl 前先校验整条软链链，阻断悬空软链与越界读取。
        raw_path = _precheck_phase1_paths(root, project_dir, name)
        rows = _read_jsonl_strict(raw_path, root) if raw_path.exists() else []
        new_rows = [*rows, {"messages": cleaned_messages}]
        row_index = len(new_rows)
        commit = _Phase1Commit(
            new_rows=new_rows,
            audit_record={
                "action": "data.append_sample",
                "actor": sample.actor,
                "source_tag": sample.source_tag,
                "row_index": row_index,
            },
        )
        phase1 = _commit_phase1(root, project_dir, name, commit)
    phase2 = (
        _run_phase2_rebuild(root, project_dir, name, phase1.rows)
        if sample.rebuild
        else _no_rebuild()
    )
    return {
        "ok": True,
        "row_index": row_index,
        "rows": phase1.rows,
        "snapshot": phase1.snapshot,
        "readiness": phase1.readiness,
        "profile_warning": phase1.profile_warning,
        "source_tag": sample.source_tag,
        **phase2,
        "audit_ref": phase1.audit_ref,
    }


def _validate_delete_indices(row_indices: Sequence[int]) -> list[int]:
    if isinstance(row_indices, (str, bytes)) or not isinstance(row_indices, Sequence):
        raise FtwError("row_indices 必须是整数数组", code=EXIT_PARSE)
    if not row_indices:
        raise FtwError("至少需要指定一条待删除行", code=EXIT_PARSE)
    return sorted(
        {_validate_int_param(idx, field="row_indices", minimum=1) for idx in row_indices}
    )


def delete_sample_rows(
    root: Path,
    name: str,
    row_indices: Sequence[int],
    *,
    options: MutationOptions | None = None,
) -> dict[str, Any]:
    """批量删除 raw.jsonl 指定行（R4 confirm 门 + 禁删空 + 拒 bool + 两阶段解锁）。"""
    opts = options or MutationOptions()
    targets = _validate_delete_indices(row_indices)
    project_dir = _project_path(root, name)
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        _ensure_idle(root, name)
        _require_confirm(opts.confirm, "批量删除样本")
        rows = _read_jsonl_strict(project_dir / RAW_REL_PATH, root)
        if targets[-1] > len(rows):
            raise FtwError(
                f"row_indices 超出范围（1..{len(rows)}）：{targets[-1]}", code=EXIT_PARSE
            )
        if len(targets) >= len(rows):
            raise FtwError("不能删除全部样本，至少保留 1 条数据", code=EXIT_PARSE)
        target_set = set(targets)
        new_rows = [row for idx, row in enumerate(rows, 1) if idx not in target_set]
        commit = _Phase1Commit(
            new_rows=new_rows,
            audit_record={
                "action": "data.delete_rows",
                "actor": opts.actor,
                "deleted_rows": targets,
                "removed_count": len(targets),
            },
        )
        phase1 = _commit_phase1(root, project_dir, name, commit)
    phase2 = (
        _run_phase2_rebuild(root, project_dir, name, phase1.rows)
        if opts.rebuild
        else _no_rebuild()
    )
    return {
        "ok": True,
        "removed_count": len(targets),
        "deleted_rows": targets,
        "snapshot": phase1.snapshot,
        "rows": phase1.rows,
        "readiness": phase1.readiness,
        "profile_warning": phase1.profile_warning,
        **phase2,
        "audit_ref": phase1.audit_ref,
    }


def _priority_norms(project_dir: Path, root: Path, split: str) -> set[str]:
    path = project_dir / audit.VALIDATED_DIR / f"{split}.jsonl"
    norms: set[str] = set()
    for _, row in _read_jsonl_lenient(path, root):
        norm = audit.build_prompt(row).norm
        if norm:
            norms.add(norm)
    return norms


def _uf_find(parent: list[int], node: int) -> int:
    root_node = node
    while parent[root_node] != root_node:
        root_node = parent[root_node]
    while parent[node] != root_node:
        nxt = parent[node]
        parent[node] = root_node
        node = nxt
    return root_node


def _uf_union(parent: list[int], left: int, right: int) -> None:
    ra, rb = _uf_find(parent, left), _uf_find(parent, right)
    if ra == rb:
        return
    if ra < rb:
        parent[rb] = ra
    else:
        parent[ra] = rb


def _dedupe_rank(
    norm: str, test_norms: set[str], valid_norms: set[str], idx: int
) -> tuple[int, int]:
    if norm in test_norms:
        return (0, idx)
    if norm in valid_norms:
        return (1, idx)
    return (2, idx)


def _cluster_dedupe_plan(
    rows: list[dict[str, Any]], test_norms: set[str], valid_norms: set[str]
) -> tuple[list[int], int]:
    """用 PromptIndex.match_all + Union-Find 全局聚类；保留 test > valid > 最早行。"""
    prompts = [audit.build_prompt(row) for row in rows]
    index = audit.PromptIndex(prompts)
    parent = list(range(len(rows)))
    for i, prompt in enumerate(prompts):
        if not prompt.norm:
            continue
        for j in index.match_all(prompt, exclude_index=i):
            _uf_union(parent, i, j)
    groups: dict[int, list[int]] = {}
    kept: list[int] = []
    for i, prompt in enumerate(prompts):
        if not prompt.norm:
            kept.append(i)
            continue
        groups.setdefault(_uf_find(parent, i), []).append(i)
    cluster_count = 0
    for members in groups.values():
        if len(members) > 1:
            cluster_count += 1
        kept.append(
            min(
                members,
                key=lambda idx: _dedupe_rank(prompts[idx].norm, test_norms, valid_norms, idx),
            )
        )
    return sorted(kept), cluster_count


def _no_op_dedupe_result(
    root: Path, name: str, actor: str, row_count: int
) -> dict[str, Any]:
    audit_ref = lifecycle.append_project_audit(
        root,
        name,
        {"action": "data.auto_dedupe", "actor": actor, "removed_count": 0, "cluster_count": 0},
    )
    return {
        "ok": True,
        "removed_count": 0,
        "cluster_count": 0,
        "kept_rows": list(range(1, row_count + 1)),
        "snapshot": None,
        "rows": row_count,
        "readiness": importer.assess_readiness(row_count),
        "profile_warning": None,
        **_no_rebuild(),
        "audit_ref": audit_ref,
    }


def _dedupe_phase1(
    root: Path, project_dir: Path, name: str, opts: MutationOptions
) -> tuple[_Phase1Result | None, int, int, list[int], int]:
    _ensure_idle(root, name)
    _require_confirm(opts.confirm, "全局自动去重")
    _check_validated_symlinks(project_dir, root)
    rows = _read_jsonl_strict(project_dir / RAW_REL_PATH, root)
    test_norms = _priority_norms(project_dir, root, "test")
    valid_norms = _priority_norms(project_dir, root, "valid")
    kept_indices, cluster_count = _cluster_dedupe_plan(rows, test_norms, valid_norms)
    removed_count = len(rows) - len(kept_indices)
    if removed_count == 0:
        return None, 0, 0, list(range(1, len(rows) + 1)), len(rows)
    if len(kept_indices) < importer.READINESS_MIN_ROWS:
        raise FtwError(
            f"去重后仅剩 {len(kept_indices)} 条样本（少于最小切分要求 "
            f"{importer.READINESS_MIN_ROWS} 条），已拒绝覆盖原数据",
            code=EXIT_QUALITY_GATE,
            hint="请先补充样本或手动保留至少 3 条有效数据",
        )
    kept_rows = [idx + 1 for idx in kept_indices]
    commit = _Phase1Commit(
        new_rows=[rows[idx] for idx in kept_indices],
        audit_record={
            "action": "data.auto_dedupe",
            "actor": opts.actor,
            "removed_count": removed_count,
            "cluster_count": cluster_count,
            "kept_rows": kept_rows,
        },
    )
    phase1 = _commit_phase1(root, project_dir, name, commit)
    return phase1, removed_count, cluster_count, kept_rows, phase1.rows


def _snapshot_test_split(
    project_dir: Path, root: Path
) -> tuple[bytes, audit.PromptIndex] | None:
    test_path = project_dir / audit.VALIDATED_DIR / "test.jsonl"
    lifecycle.assert_no_symlink_chain(test_path, root)
    if not test_path.is_file():
        return None
    raw_bytes = test_path.read_bytes()
    prompts: list[audit.Prompt] = []
    for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            prompts.append(audit.build_prompt(parsed))
    return raw_bytes, audit.PromptIndex(prompts)


def _restore_test_split(project_dir: Path, root: Path, raw_bytes: bytes) -> None:
    test_path = project_dir / audit.VALIDATED_DIR / "test.jsonl"
    lifecycle.assert_no_symlink_chain(test_path, root)
    if not test_path.is_file() or test_path.read_bytes() != raw_bytes:
        _atomic_write_bytes(test_path, raw_bytes, root)


def _filter_split_against_test(
    path: Path, root: Path, test_index: audit.PromptIndex
) -> int:
    lifecycle.assert_no_symlink_chain(path, root)
    if not path.is_file():
        return 0
    kept_lines: list[bytes] = []
    removed = 0
    for raw_line in path.read_bytes().splitlines():
        text = raw_line.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            kept_lines.append(raw_line + b"\n")
            continue
        if isinstance(parsed, dict) and test_index.match(audit.build_prompt(parsed)) is not None:
            removed += 1
            continue
        kept_lines.append(raw_line + b"\n")
    if removed > 0:
        _atomic_write_bytes(path, b"".join(kept_lines), root)
    return removed


def _refresh_data_quality_counts(project_dir: Path, root: Path) -> None:
    report_path = project_dir / DATA_QUALITY_REL_PATH
    report = _read_optional_json(report_path, root)
    if not isinstance(report, dict):
        return
    splits: dict[str, int] = {}
    hashes: dict[str, str] = {}
    for split_name in audit.SPLITS:
        path = project_dir / audit.VALIDATED_DIR / f"{split_name}.jsonl"
        lifecycle.assert_no_symlink_chain(path, root)
        if not path.is_file():
            splits[split_name] = 0
            hashes[split_name] = hashlib.sha256(b"").hexdigest()[:16]
            continue
        data = path.read_bytes()
        splits[split_name] = sum(1 for line in data.splitlines() if line.strip())
        hashes[split_name] = hashlib.sha256(data).hexdigest()[:16]
    report["splits"] = splits
    report["hashes"] = hashes
    report["kept_rows"] = sum(splits.values())
    _atomic_write_text(report_path, json.dumps(report, ensure_ascii=False, indent=2), root)


def _reconcile_dedupe_with_frozen_test(
    project_dir: Path,
    root: Path,
    test_index: audit.PromptIndex,
    phase2: dict[str, Any],
) -> dict[str, Any]:
    if not phase2.get("rebuilt"):
        return phase2
    try:
        _check_validated_symlinks(project_dir, root)
        for split_name in ("train", "valid"):
            split_path = project_dir / audit.VALIDATED_DIR / f"{split_name}.jsonl"
            _filter_split_against_test(split_path, root, test_index)
        _refresh_data_quality_counts(project_dir, root)
        leakage = audit.audit_overlaps(project_dir, require_splits=True)
        _write_leakage_report(project_dir, root, leakage)
    except FtwError as exc:
        return _rebuild_error(exc.code, exc.message, exc.hint)
    except (OSError, UnicodeDecodeError) as exc:
        return _rebuild_error(EXIT_PARSE, f"泄漏审计读取失败：{exc}")
    return {"rebuilt": True, "rebuild_error": None, "leakage": leakage}


def auto_dedupe_project(
    root: Path,
    name: str,
    *,
    options: MutationOptions | None = None,
) -> dict[str, Any]:
    """全局 R2 聚类自动去重：优先保留 test > valid > 最早 raw 行，绝不改 test.jsonl。"""
    opts = options or MutationOptions()
    project_dir = _project_path(root, name)
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        phase1, removed_count, cluster_count, kept_rows, row_count = _dedupe_phase1(
            root, project_dir, name, opts
        )
        if phase1 is None:
            return _no_op_dedupe_result(root, name, opts.actor, row_count)
        test_snapshot = _snapshot_test_split(project_dir, root) if opts.rebuild else None
    if opts.rebuild:
        try:
            phase2 = _run_phase2_rebuild(root, project_dir, name, phase1.rows)
        finally:
            if test_snapshot is not None:
                _restore_test_split(project_dir, root, test_snapshot[0])
        if test_snapshot is not None:
            phase2 = _reconcile_dedupe_with_frozen_test(
                project_dir, root, test_snapshot[1], phase2
            )
    else:
        phase2 = _no_rebuild()
    return {
        "ok": True,
        "removed_count": removed_count,
        "cluster_count": cluster_count,
        "kept_rows": kept_rows,
        "snapshot": phase1.snapshot,
        "rows": phase1.rows,
        "readiness": phase1.readiness,
        "profile_warning": phase1.profile_warning,
        **phase2,
        "audit_ref": phase1.audit_ref,
    }
