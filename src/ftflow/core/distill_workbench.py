"""两阶段合成数据/蒸馏工作台领域核心（REQ-ECO-001 / ADR-0029）。

严守分层边界（不依赖 runtime/api/supervisor/agent/deploy/cli）：
markdown 报告渲染与数据集打包由路由层编排蒸馏执行面完成。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, field_validator

from ftflow.core import jobs, lifecycle, locks, paths, runner, settings, workspace
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_PARSE,
    EXIT_TEACHER,
    FtwError,
)

SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
VERSION_PARAM_RE = re.compile(r"^(?:v)?[0-9]{1,6}$")
VERSION_DIR_RE = re.compile(r"^v([0-9]+)$")
TRACE_FILE_RE = re.compile(r"^v([0-9]+)\.jsonl$")
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)

MAX_SEED_COUNT = 5000
MAX_SEED_ITEM_BYTES = 16_384
MAX_SEEDS_FILE_BYTES = 4_194_304
SEED_GEN_TIMEOUT_S = 60
SEED_GEN_MIN_TIMEOUT_S = 1
SEED_GEN_MAX_TIMEOUT_S = 300
SEED_GEN_MIN_COUNT = 1
SEED_GEN_MAX_COUNT = 100
SEED_GEN_MAX_RESPONSE_BYTES = 1_048_576
SEED_GEN_STREAM_CHUNK_BYTES = 16_384
SEED_GEN_MAX_OUTPUT_TOKENS = 8192
SEED_GEN_BASE_PROMPT_TOKENS = 200
SEED_GEN_TOKENS_PER_ITEM = 120
SEED_GEN_WARN_COUNT = 50
SEED_GEN_ERROR_TAIL_CHARS = 200
MAX_TRACES_FILE_BYTES = 64 * 1024 * 1024
MAX_SAMPLE_CONTENT_BYTES = 262_144
MAX_SAMPLE_REASONING_BYTES = 262_144
DEFAULT_SAMPLE_LIMIT = 50
MAX_SAMPLE_LIMIT = 200
MIN_AUDIT_SPLIT_ROWS = 3
SMALL_SPLIT_WARNING = "有效样本数 < 3，已跳过 train/valid/test R2 重叠审计"

SEEDS_REL_PATH = "distill/tasks/seeds.jsonl"
SEED_SNAPSHOTS_DIR = "distill/tasks/snapshots"
TRACES_REL_DIR = "distill/traces"
REPORT_REL_PATH = "reports/distill.json"
PROCESSED_REL_DIR = "datasets/processed"
VALID_STATUSES = frozenset({"", "ok", "failed"})
VALID_SOURCES = frozenset({"", "raw", "summary", "none"})
VALID_VERDICTS = frozenset({"", "pass", "fail", "skip"})
LOCAL_PROVIDERS = frozenset({"vllm", "ollama"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
FILE_MODE = 0o644

HTTP_TRANSPORT: Any = None

SAMPLE_ROW_FIELDS = (
    "id",
    "input",
    "content",
    "reasoning_content",
    "verdict",
    "judge",
    "error",
    "status",
    "trace_source",
    "cost",
    "currency",
    "tokens_in",
    "tokens_out",
    "truncated",
    "cache_hit",
    "teacher_model",
    "provider",
    "duration_ms",
    "evidence",
    "edited_from",
    "edited_at",
    "audit_ref",
)


@dataclass(frozen=True)
class SeedGenOptions:
    """阶段 1 候选种子生成参数对象。"""

    goal: str
    count: int = 10
    style: str = ""
    append: bool = False
    confirm: bool = False
    timeout_s: int = SEED_GEN_TIMEOUT_S
    actor: str = "web"


@dataclass(frozen=True)
class SampleQueryOptions:
    """阶段 2 样本列表筛选与分页参数对象。"""

    status: str = ""
    source: str = ""
    verdict: str = ""
    offset: int = 0
    limit: int = DEFAULT_SAMPLE_LIMIT


class SampleEditPatch(BaseModel):
    """单条样本不可变修订补丁（禁多余字段，严控 UTF-8 字节上限）。"""

    model_config = ConfigDict(extra="forbid")

    content: str | None = None
    reasoning_content: str | None = None
    verdict: Literal["pass", "fail", "skip"] | None = None

    @field_validator("content")
    @classmethod
    def _check_content(cls, value: str | None) -> str | None:
        return _validate_sample_text(value, "content", MAX_SAMPLE_CONTENT_BYTES)

    @field_validator("reasoning_content")
    @classmethod
    def _check_reasoning(cls, value: str | None) -> str | None:
        return _validate_sample_text(value, "reasoning_content", MAX_SAMPLE_REASONING_BYTES)


class SampleNotFoundError(FtwError):
    """样本或 trace 文件不存在（API 边界映射为 HTTP 404，退出码保持 EXIT_CONFIG）。"""


@dataclass(frozen=True)
class _SeedCommitContext:
    root: Path
    project_dir: Path
    name: str
    slot_cfg: settings.LlmSlotSettings


@dataclass(frozen=True)
class _HttpPostSpec:
    url: str
    headers: dict[str, str]
    body: dict[str, Any]
    timeout_s: int
    trust_env: bool
    extra_scrub: tuple[str, ...]


def _validate_sample_text(value: str | None, field: str, max_bytes: int) -> str | None:
    if value is None:
        return None
    if "\x00" in value:
        raise ValueError(f"{field} 不能包含空字节")
    if len(value.encode("utf-8")) > max_bytes:
        raise ValueError(f"{field} 超过字节上限 {max_bytes}")
    return value


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def validate_sample_id(sample_id: str) -> str:
    """严格校验 sample_id（显式拦截 '.'/'..'），须在进入幂等作用域前调用。"""
    if (
        not sample_id
        or sample_id in {".", ".."}
        or ".." in sample_id
        or not SAMPLE_ID_RE.fullmatch(sample_id)
    ):
        raise FtwError(
            "sample_id 不合法",
            code=EXIT_PARSE,
            hint="仅允许 1..128 位字母、数字、._:- 且不能为 . 或包含 ..",
        )
    return sample_id


def ensure_idle(root: Path, name: str) -> None:
    """空闲互斥守卫：须在双锁 (project_lock, edit:{name}) 内执行（EXIT_CONCURRENT=17）。"""
    active = jobs.active_project_jobs(root, name)
    if active:
        ids = ", ".join(job.id for job in active[:5])
        raise FtwError(
            f"工程 {name} 存在活跃任务（{ids}），暂不能修改蒸馏数据",
            code=EXIT_CONCURRENT,
            hint="请等待当前任务结束或先停止任务（R1/R6）",
        )


def _project_path(root: Path, name: str) -> Path:
    workspace.validate_project_name(name)
    project_dir = root / "projects" / name
    paths.assert_no_symlink_chain(project_dir, root)
    manifest = project_dir / "project.yaml"
    paths.assert_no_symlink_chain(manifest, root)
    if not project_dir.is_dir() or not manifest.is_file():
        raise FtwError(f"工程不存在：{name}", code=EXIT_CONFIG)
    return project_dir


def _scrub_value(value: Any, extra: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return settings.scrub_secrets(value, extra)
    if isinstance(value, dict):
        return {key: _scrub_value(item, extra) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_value(item, extra) for item in value]
    return value


def _atomic_write_text(path: Path, text: str, boundary: Path) -> None:
    paths.assert_no_symlink_chain(path, boundary)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, FILE_MODE)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _check_seed_paths(root: Path, project_dir: Path, name: str) -> tuple[Path, Path]:
    distill_dir = project_dir / "distill"
    tasks_dir = distill_dir / "tasks"
    seeds_path = project_dir / SEEDS_REL_PATH
    snapshots_dir = project_dir / SEED_SNAPSHOTS_DIR
    for target in (
        distill_dir,
        tasks_dir,
        seeds_path,
        snapshots_dir,
        root / "agent" / "audit" / f"{name}.jsonl",
    ):
        paths.assert_no_symlink_chain(target, root)
    return seeds_path, snapshots_dir


def _read_jsonl_rows(
    path: Path, root: Path, *, max_bytes: int | None = None
) -> list[dict[str, Any]]:
    paths.assert_no_symlink_chain(path, root)
    if not path.is_file():
        return []
    if max_bytes is not None and path.stat().st_size > max_bytes:
        raise FtwError(f"文件超过大小上限（{max_bytes} 字节）：{path.name}", code=EXIT_PARSE)
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = raw.strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise FtwError(f"{path.name} 第 {line_no} 行不是合法 JSON", code=EXIT_PARSE) from exc
        if not isinstance(parsed, dict):
            raise FtwError(f"{path.name} 第 {line_no} 行必须是 JSON 对象", code=EXIT_PARSE)
        rows.append(parsed)
    return rows


def _next_seed_id(used_ids: set[str], start_idx: int) -> str:
    idx = start_idx
    while True:
        candidate = f"seed-{idx:03d}"
        if candidate not in used_ids:
            return candidate
        idx += 1


def _explicit_seed_id(item: dict[str, Any]) -> str | None:
    raw_id = item.get("id")
    if isinstance(raw_id, str) and raw_id.strip() and "\x00" not in raw_id:
        return raw_id.strip()
    return None


def _reserve_explicit_seed_ids(seeds: list[Any]) -> set[str]:
    used_ids: set[str] = set()
    for idx, item in enumerate(seeds, 1):
        if not isinstance(item, dict):
            raise FtwError(f"seeds[{idx}] 必须是对象", code=EXIT_PARSE)
        explicit_id = _explicit_seed_id(item)
        if explicit_id is None:
            continue
        if explicit_id in used_ids:
            raise FtwError(f"seeds[{idx}].id 重复：{explicit_id}", code=EXIT_CONFIG)
        used_ids.add(explicit_id)
    return used_ids


def _valid_seed_id(item: dict[str, Any]) -> str | None:
    explicit_id = _explicit_seed_id(item)
    if explicit_id is None:
        return None
    try:
        return validate_sample_id(explicit_id)
    except FtwError:
        return None


def _clean_seed_row(item: dict[str, Any], idx: int, used_ids: set[str]) -> dict[str, Any]:
    raw_input = item.get("input")
    if not isinstance(raw_input, str) or not raw_input.strip() or "\x00" in raw_input:
        raise FtwError(f"seeds[{idx}].input 必须是非空字符串且无空字节", code=EXIT_PARSE)
    row = dict(item)
    row["input"] = raw_input.strip()
    explicit_id = _explicit_seed_id(row)
    if explicit_id is not None:
        row["id"] = validate_sample_id(explicit_id)
    else:
        assigned = _next_seed_id(used_ids, idx)
        row["id"] = assigned
        used_ids.add(assigned)
    return row


def _dedupe_generated_ids(
    existing: list[dict[str, Any]], generated: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """为生成的种子去重：非法或冲突 ID 重分配新 ID，其余合法唯一 ID 原样保留。"""
    existing_ids = {eid for row in existing if (eid := _explicit_seed_id(row)) is not None}
    reserved_ids = set(existing_ids)
    for row in generated:
        if (eid := _valid_seed_id(row)) is not None:
            reserved_ids.add(eid)
    seen_ids = set(existing_ids)
    result: list[dict[str, Any]] = []
    for idx, row in enumerate(generated, len(existing) + 1):
        item = dict(row)
        current_id = _valid_seed_id(item)
        if current_id is None or current_id in seen_ids:
            new_id = _next_seed_id(reserved_ids, idx)
            item["id"] = new_id
            reserved_ids.add(new_id)
            seen_ids.add(new_id)
        else:
            item["id"] = current_id
            seen_ids.add(current_id)
        result.append(item)
    return result


def _validate_and_serialize_seeds(seeds: Any) -> tuple[list[dict[str, Any]], str, str]:
    if not isinstance(seeds, list):
        raise FtwError("seeds 必须是数组", code=EXIT_PARSE)
    if len(seeds) > MAX_SEED_COUNT:
        raise FtwError(f"种子数量不能超过 {MAX_SEED_COUNT}", code=EXIT_PARSE)
    used_ids = _reserve_explicit_seed_ids(seeds)
    cleaned: list[dict[str, Any]] = []
    lines: list[str] = []
    total_bytes = 0
    for idx, item in enumerate(seeds, 1):
        row = _clean_seed_row(item, idx, used_ids)
        line = json.dumps(row, ensure_ascii=False)
        item_bytes = len(line.encode("utf-8"))
        if item_bytes > MAX_SEED_ITEM_BYTES:
            raise FtwError(f"seeds[{idx}] 超过单条字节上限 {MAX_SEED_ITEM_BYTES}", code=EXIT_PARSE)
        total_bytes += item_bytes + 1
        if total_bytes > MAX_SEEDS_FILE_BYTES:
            raise FtwError(f"种子文件超过大小上限 {MAX_SEEDS_FILE_BYTES}", code=EXIT_PARSE)
        cleaned.append(row)
        lines.append(line + "\n")
    serialized = "".join(lines)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return cleaned, serialized, digest


def _snapshot_seeds(seeds_path: Path, snapshots_dir: Path, root: Path) -> str | None:
    paths.assert_no_symlink_chain(seeds_path, root)
    paths.assert_no_symlink_chain(snapshots_dir, root)
    if not seeds_path.is_file() or seeds_path.stat().st_size == 0:
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    seq = 1
    while True:
        snap_path = snapshots_dir / f"{stamp}-{seq:03d}.jsonl"
        paths.assert_no_symlink_chain(snap_path, root)
        if not snap_path.exists():
            break
        seq += 1
    _atomic_write_text(snap_path, seeds_path.read_text(encoding="utf-8"), root)
    return f"{SEED_SNAPSHOTS_DIR}/{snap_path.name}"


def _list_seed_snapshots(snapshots_dir: Path, root: Path) -> list[str]:
    paths.assert_no_symlink_chain(snapshots_dir, root)
    if not snapshots_dir.is_dir():
        return []
    items: list[str] = []
    for entry in sorted(snapshots_dir.glob("*.jsonl")):
        paths.assert_no_symlink_chain(entry, root)
        if entry.is_file():
            items.append(f"{SEED_SNAPSHOTS_DIR}/{entry.name}")
    return items


def load_seeds(root: Path, name: str) -> dict[str, Any]:
    """读取种子列表与快照清单（校验符号链接链并脱敏）。"""
    project_dir = _project_path(root, name)
    seeds_path, snapshots_dir = _check_seed_paths(root, project_dir, name)
    rows = _read_jsonl_rows(seeds_path, root, max_bytes=MAX_SEEDS_FILE_BYTES)
    extra = settings.secret_values_for_scrub(root)
    return {
        "seeds": _scrub_value(rows, extra),
        "count": len(rows),
        "path": SEEDS_REL_PATH,
        "snapshots": _list_seed_snapshots(snapshots_dir, root),
    }


def save_seeds(root: Path, name: str, seeds: list[dict[str, Any]]) -> dict[str, Any]:
    """保存种子列表：双锁 + 空闲检查 + 旧版快照 + 原子写 + 审计。"""
    cleaned, serialized, digest = _validate_and_serialize_seeds(seeds)
    project_dir = _project_path(root, name)
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        ensure_idle(root, name)
        seeds_path, snapshots_dir = _check_seed_paths(root, project_dir, name)
        snapshot = _snapshot_seeds(seeds_path, snapshots_dir, root)
        _atomic_write_text(seeds_path, serialized, root)
        audit_ref = lifecycle.append_project_audit(
            root,
            name,
            {
                "action": "distill.save_seeds",
                "actor": "web",
                "count": len(cleaned),
                "snapshot": snapshot,
                "sha256": digest,
            },
        )
    return {
        "ok": True,
        "count": len(cleaned),
        "path": SEEDS_REL_PATH,
        "snapshot": snapshot,
        "sha256": digest,
        "audit_ref": audit_ref,
    }


def _validate_seed_gen_opts(opts: SeedGenOptions) -> str:
    goal = opts.goal.strip()
    if not goal or "\x00" in goal:
        raise FtwError("goal 不能为空且不能包含空字节", code=EXIT_PARSE)
    if isinstance(opts.count, bool) or not (SEED_GEN_MIN_COUNT <= opts.count <= SEED_GEN_MAX_COUNT):
        raise FtwError(
            f"count 必须在 {SEED_GEN_MIN_COUNT}..{SEED_GEN_MAX_COUNT} 之间", code=EXIT_PARSE
        )
    if isinstance(opts.timeout_s, bool) or not (
        SEED_GEN_MIN_TIMEOUT_S <= opts.timeout_s <= SEED_GEN_MAX_TIMEOUT_S
    ):
        raise FtwError(
            f"timeout_s 必须在 {SEED_GEN_MIN_TIMEOUT_S}..{SEED_GEN_MAX_TIMEOUT_S} 之间",
            code=EXIT_PARSE,
        )
    return goal


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in LOOPBACK_HOSTS


def _should_trust_env(provider: str, base_url: str) -> bool:
    """仅回环 ollama/vllm 关闭 trust_env，避免代理拦截本机流量。"""
    return not (provider.strip().lower() in LOCAL_PROVIDERS and _is_loopback_url(base_url))


def plan_seed_generation(root: Path, name: str, opts: SeedGenOptions) -> dict[str, Any]:
    """零联网预估阶段 1 种子生成配置、token 与告警。"""
    goal = _validate_seed_gen_opts(opts)
    _project_path(root, name)
    slot_cfg, api_key = settings.resolve_slot(root, "distill_teacher")
    clean_key = api_key.strip()
    provider = slot_cfg.provider.strip()
    base_url = settings.validate_url(slot_cfg.base_url, "distill_teacher.base_url")
    model = slot_cfg.model.strip()
    configured = bool(provider and base_url and model)
    warnings: list[str] = []
    if not configured:
        warnings.append("尚未配置 distill_teacher 槽位（provider / base_url / model）")
    elif provider.lower() not in LOCAL_PROVIDERS and not clean_key:
        warnings.append("未配置教师 API Key，调用云端接口可能失败")
    if opts.count > SEED_GEN_WARN_COUNT:
        warnings.append("单次生成条数较多，耗时与费用可能增加")
    est_in = SEED_GEN_BASE_PROMPT_TOKENS + len(goal) + len(opts.style.strip())
    return {
        "configured": configured,
        "provider": provider,
        "base_url": base_url,
        "model": model,
        "has_api_key": bool(clean_key),
        "count": opts.count,
        "timeout_s": opts.timeout_s,
        "append": opts.append,
        "estimated_tokens_in": est_in,
        "estimated_tokens_out": opts.count * SEED_GEN_TOKENS_PER_ITEM,
        "requires_confirm": True,
        "warnings": warnings,
    }


def _build_seed_gen_request(
    slot_cfg: settings.LlmSlotSettings, api_key: str, opts: SeedGenOptions, goal: str
) -> tuple[str, dict[str, str], dict[str, Any]]:
    base = settings.validate_url(slot_cfg.base_url, "distill_teacher.base_url").rstrip("/")
    system_prompt = (
        "你是高质量微调训练数据策划助手。请严格只输出一个 JSON 数组，"
        '元素形如 {"id":"seed-001","input":"用户问题"}，不要输出额外说明。'
    )
    style_note = f"\n风格要求：{opts.style.strip()}" if opts.style.strip() else ""
    user_prompt = f"业务目标：{goal}\n请生成 {opts.count} 条多样化的用户提问种子。{style_note}"
    clean_key = api_key.strip()
    if slot_cfg.provider.strip().lower() == settings.ANTHROPIC_PROVIDER:
        headers = {
            "anthropic-version": settings.ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        if clean_key:
            headers["x-api-key"] = clean_key
        body: dict[str, Any] = {
            "model": slot_cfg.model.strip(),
            "max_tokens": SEED_GEN_MAX_OUTPUT_TOKENS,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        return f"{base}/v1/messages", headers, body
    headers = {"Content-Type": "application/json"}
    if clean_key:
        headers["Authorization"] = f"Bearer {clean_key}"
    body = {
        "model": slot_cfg.model.strip(),
        "max_tokens": SEED_GEN_MAX_OUTPUT_TOKENS,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    return f"{base}/chat/completions", headers, body


def _check_content_length(resp: httpx.Response, limit: int) -> None:
    raw_len = resp.headers.get("content-length")
    if not raw_len:
        return
    try:
        content_length = int(raw_len.strip())
    except ValueError:
        return
    if content_length > limit:
        raise FtwError(f"教师响应体超过大小上限（{limit} 字节）", code=EXIT_TEACHER)


def _read_bounded_bytes(resp: httpx.Response, limit: int) -> bytes:
    _check_content_length(resp, limit)
    buf = bytearray()
    for chunk in resp.iter_bytes(chunk_size=SEED_GEN_STREAM_CHUNK_BYTES):
        buf.extend(chunk)
        if len(buf) > limit:
            raise FtwError(f"教师响应体超过大小上限（{limit} 字节）", code=EXIT_TEACHER)
    return bytes(buf)


def _post_seed_gen(spec: _HttpPostSpec) -> bytes:
    try:
        with httpx.Client(
            timeout=spec.timeout_s,
            follow_redirects=False,
            trust_env=spec.trust_env,
            transport=HTTP_TRANSPORT,
        ) as client:
            with client.stream("POST", spec.url, headers=spec.headers, json=spec.body) as resp:
                if 300 <= resp.status_code < 400:
                    raise FtwError(f"禁止重定向：HTTP {resp.status_code}", code=EXIT_TEACHER)
                raw = _read_bounded_bytes(resp, SEED_GEN_MAX_RESPONSE_BYTES)
                if resp.status_code >= 400:
                    tail = settings.scrub_secrets(
                        raw.decode("utf-8", errors="replace"), spec.extra_scrub
                    )[:SEED_GEN_ERROR_TAIL_CHARS]
                    raise FtwError(
                        f"教师调用失败：HTTP {resp.status_code}: {tail}", code=EXIT_TEACHER
                    )
                return raw
    except FtwError:
        raise
    except httpx.HTTPError as exc:
        detail = settings.scrub_secrets(str(exc) or type(exc).__name__, spec.extra_scrub)
        raise FtwError(
            f"教师请求异常：{detail[:SEED_GEN_ERROR_TAIL_CHARS]}", code=EXIT_TEACHER
        ) from exc


def _extract_assistant_text(provider: str, payload: Any, extra_scrub: tuple[str, ...]) -> str:
    if not isinstance(payload, dict):
        raise FtwError("教师响应不是 JSON 对象", code=EXIT_TEACHER)
    if provider.strip().lower() == settings.ANTHROPIC_PROVIDER:
        blocks = payload.get("content")
        if not isinstance(blocks, list):
            raise FtwError("Anthropic 响应缺少 content 数组", code=EXIT_TEACHER)
        text = "".join(
            str(b.get("text") or "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )
    else:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise FtwError("OpenAI 响应缺少 choices[0]", code=EXIT_TEACHER)
        message = choices[0].get("message")
        text = str(message.get("content") or "") if isinstance(message, dict) else ""
    if not text.strip():
        raise FtwError("教师未返回可用内容", code=EXIT_TEACHER)
    return settings.scrub_secrets(text.strip(), extra_scrub)


def _parse_generated_seeds(text: str, count: int) -> list[dict[str, Any]]:
    fenced = CODE_FENCE_RE.match(text.strip())
    body = fenced.group(1).strip() if fenced else text.strip()
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise FtwError("教师返回的种子内容不是合法 JSON 数组", code=EXIT_TEACHER) from exc
    if not isinstance(parsed, list) or not parsed:
        raise FtwError("教师返回的种子列表为空或不是数组", code=EXIT_TEACHER)
    sliced = parsed[:count]
    for idx, item in enumerate(sliced, 1):
        if not isinstance(item, dict):
            raise FtwError(f"seeds[{idx}] 必须是对象", code=EXIT_PARSE)
    deduped = _dedupe_generated_ids([], sliced)
    cleaned, _, _ = _validate_and_serialize_seeds(deduped)
    return cleaned


def _commit_generated_seeds(
    ctx: _SeedCommitContext,
    generated: list[dict[str, Any]],
    opts: SeedGenOptions,
) -> dict[str, Any]:
    seeds_path, snapshots_dir = _check_seed_paths(ctx.root, ctx.project_dir, ctx.name)
    existing = (
        _read_jsonl_rows(seeds_path, ctx.root, max_bytes=MAX_SEEDS_FILE_BYTES)
        if opts.append
        else []
    )
    deduped = _dedupe_generated_ids(existing, generated)
    merged_input = [*existing, *deduped]
    cleaned, serialized, digest = _validate_and_serialize_seeds(merged_input)
    added_seeds = cleaned[len(existing) :]
    snapshot = _snapshot_seeds(seeds_path, snapshots_dir, ctx.root)
    _atomic_write_text(seeds_path, serialized, ctx.root)
    audit_ref = lifecycle.append_project_audit(
        ctx.root,
        ctx.name,
        {
            "action": "distill.generate_seeds",
            "actor": opts.actor,
            "provider": ctx.slot_cfg.provider.strip(),
            "model": ctx.slot_cfg.model.strip(),
            "requested": opts.count,
            "generated": len(added_seeds),
            "total": len(cleaned),
            "append": opts.append,
            "confirmed": True,
            "snapshot": snapshot,
            "sha256": digest,
        },
    )
    return {
        "ok": True,
        "generated": len(added_seeds),
        "count": len(cleaned),
        "added_seeds": added_seeds,
        "seeds": cleaned,
        "snapshot": snapshot,
        "path": SEEDS_REL_PATH,
        "audit_ref": audit_ref,
    }


def generate_seeds(root: Path, name: str, opts: SeedGenOptions) -> dict[str, Any]:
    """调用教师 LLM 生成候选种子：双锁 + 空闲检查 + R4 确认 + 防重定向/限流 + 快照审计。"""
    goal = _validate_seed_gen_opts(opts)
    project_dir = _project_path(root, name)
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        ensure_idle(root, name)
        if not opts.confirm:
            raise FtwError(
                "生成候选种子会调用教师模型（R4），需要显式确认",
                code=EXIT_APPROVAL,
                hint="请先 dry_run=true 预估，再传 confirm=true 执行",
            )
        slot_cfg, api_key = settings.resolve_slot(root, "distill_teacher")
        if not (slot_cfg.provider.strip() and slot_cfg.base_url.strip() and slot_cfg.model.strip()):
            raise FtwError(
                "尚未配置 distill_teacher 槽位",
                code=EXIT_CONFIG,
                hint="请先在设置中配置 provider / base_url / model",
            )
        url, headers, body = _build_seed_gen_request(slot_cfg, api_key, opts, goal)
        extra_scrub = tuple(v for v in (api_key, *settings.secret_values_for_scrub(root)) if v)
        spec = _HttpPostSpec(
            url=url,
            headers=headers,
            body=body,
            timeout_s=opts.timeout_s,
            trust_env=_should_trust_env(slot_cfg.provider, slot_cfg.base_url),
            extra_scrub=extra_scrub,
        )
        raw = _post_seed_gen(spec)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FtwError("教师响应体不是合法 UTF-8 JSON", code=EXIT_TEACHER) from exc
        text = _extract_assistant_text(slot_cfg.provider, payload, extra_scrub)
        generated = _parse_generated_seeds(text, opts.count)
        ctx = _SeedCommitContext(root=root, project_dir=project_dir, name=name, slot_cfg=slot_cfg)
        return _commit_generated_seeds(ctx, generated, opts)


def read_distill_report(root: Path, name: str) -> dict[str, Any]:
    """读取并脱敏 reports/distill.json（不重复实现 markdown 渲染）。"""
    project_dir = _project_path(root, name)
    paths.assert_no_symlink_chain(project_dir / "reports", root)
    report_path = project_dir / REPORT_REL_PATH
    paths.assert_no_symlink_chain(report_path, root)
    if not report_path.is_file():
        return {"present": False, "report": None}
    try:
        parsed = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FtwError("蒸馏报告损坏或不可读", code=EXIT_PARSE) from exc
    if not isinstance(parsed, dict):
        raise FtwError("蒸馏报告必须是 JSON 对象", code=EXIT_PARSE)
    extra = settings.secret_values_for_scrub(root)
    return {"present": True, "report": _scrub_value(parsed, extra)}


def _trace_files(project_dir: Path, root: Path) -> list[Path]:
    traces_dir = project_dir / TRACES_REL_DIR
    paths.assert_no_symlink_chain(traces_dir, root)
    if not traces_dir.is_dir():
        return []
    entries: list[tuple[int, Path]] = []
    for entry in traces_dir.glob("v*.jsonl"):
        paths.assert_no_symlink_chain(entry, root)
        match = TRACE_FILE_RE.fullmatch(entry.name)
        if match and entry.is_file():
            entries.append((int(match.group(1)), entry))
    entries.sort(key=lambda pair: pair[0])
    return [pair[1] for pair in entries]


def _next_trace_path(project_dir: Path, root: Path) -> Path:
    files = _trace_files(project_dir, root)
    highest = 0
    for entry in files:
        match = TRACE_FILE_RE.fullmatch(entry.name)
        if match:
            highest = max(highest, int(match.group(1)))
    target = project_dir / TRACES_REL_DIR / f"v{highest + 1:03d}.jsonl"
    paths.assert_no_symlink_chain(target, root)
    return target


def _format_sample_row(row: dict[str, Any]) -> dict[str, Any]:
    item = {field: row.get(field) for field in SAMPLE_ROW_FIELDS}
    judge = row.get("judge")
    item["judge_cost"] = (
        row.get("judge_cost")
        if "judge_cost" in row
        else (judge.get("cost") if isinstance(judge, dict) else None)
    )
    item["judge_currency"] = (
        row.get("judge_currency")
        if "judge_currency" in row
        else (judge.get("currency") if isinstance(judge, dict) else None)
    )
    return item


def _validate_sample_query(opts: SampleQueryOptions) -> None:
    if opts.status not in VALID_STATUSES:
        raise FtwError(f"非法 status 过滤值：{opts.status}", code=EXIT_PARSE)
    if opts.source not in VALID_SOURCES:
        raise FtwError(f"非法 source 过滤值：{opts.source}", code=EXIT_PARSE)
    if opts.verdict not in VALID_VERDICTS:
        raise FtwError(f"非法 verdict 过滤值：{opts.verdict}", code=EXIT_PARSE)
    if isinstance(opts.offset, bool) or opts.offset < 0:
        raise FtwError("offset 必须 >= 0", code=EXIT_PARSE)
    if isinstance(opts.limit, bool) or not (1 <= opts.limit <= MAX_SAMPLE_LIMIT):
        raise FtwError(f"limit 必须在 1..{MAX_SAMPLE_LIMIT} 之间", code=EXIT_PARSE)


def list_samples(root: Path, name: str, opts: SampleQueryOptions) -> dict[str, Any]:
    """读取最新 distill/traces/vNNN.jsonl，按状态/来源/判定过滤并分页。"""
    _validate_sample_query(opts)
    project_dir = _project_path(root, name)
    files = _trace_files(project_dir, root)
    if not files:
        return {
            "trace_file": None,
            "trace_files": [],
            "total": 0,
            "offset": opts.offset,
            "limit": opts.limit,
            "samples": [],
        }
    latest = files[-1]
    rows = _read_jsonl_rows(latest, root, max_bytes=MAX_TRACES_FILE_BYTES)
    filtered = [
        row
        for row in rows
        if (not opts.status or str(row.get("status") or "") == opts.status)
        and (not opts.source or str(row.get("trace_source") or "none") == opts.source)
        and (not opts.verdict or str(row.get("verdict") or "") == opts.verdict)
    ]
    page = filtered[opts.offset : opts.offset + opts.limit]
    extra = settings.secret_values_for_scrub(root)
    return {
        "trace_file": latest.name,
        "trace_files": [p.name for p in files],
        "total": len(filtered),
        "offset": opts.offset,
        "limit": opts.limit,
        "samples": _scrub_value([_format_sample_row(row) for row in page], extra),
    }


def _replace_sample_rows(
    rows: list[dict[str, Any]],
    clean_id: str,
    updates: dict[str, Any],
    meta: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    updated_row: dict[str, Any] | None = None
    new_rows: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("id") or "") == clean_id:
            merged = {**row, **updates, **meta}
            updated_row = merged
            new_rows.append(merged)
        else:
            new_rows.append(row)
    if updated_row is None:
        raise SampleNotFoundError(f"样本不存在：{clean_id}", code=EXIT_CONFIG)
    return new_rows, updated_row


def _commit_trace_version(
    root: Path,
    project_dir: Path,
    name: str,
    rows: list[dict[str, Any]],
    audit_fields: dict[str, Any],
) -> tuple[str, str]:
    next_path = _next_trace_path(project_dir, root)
    serialized = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    _atomic_write_text(next_path, serialized, root)
    record = {**audit_fields, "actor": "web", "trace_file": next_path.name, "sha256": digest}
    audit_ref = lifecycle.append_project_audit(root, name, record)
    return next_path.name, audit_ref


def _commit_edited_trace(
    root: Path,
    project_dir: Path,
    name: str,
    rows: list[dict[str, Any]],
    audit_fields: dict[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    next_path = _next_trace_path(project_dir, root)
    pre_serialized = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    payload_sha256 = hashlib.sha256(pre_serialized.encode("utf-8")).hexdigest()
    record = {
        **audit_fields,
        "actor": "web",
        "trace_file": next_path.name,
        "payload_sha256": payload_sha256,
    }
    audit_ref = lifecycle.append_project_audit(root, name, record)
    clean_id = str(audit_fields["sample_id"])
    final_rows: list[dict[str, Any]] = []
    final_updated: dict[str, Any] = {}
    for row in rows:
        if str(row.get("id") or "") == clean_id:
            stamped = {**row, "audit_ref": audit_ref}
            final_updated = stamped
            final_rows.append(stamped)
        else:
            final_rows.append(row)
    serialized = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_rows)
    _atomic_write_text(next_path, serialized, root)
    return next_path.name, audit_ref, final_updated


def edit_sample(root: Path, name: str, sample_id: str, patch: SampleEditPatch) -> dict[str, Any]:
    """不可变修订样本：生成新 vNNN+1.jsonl（不覆盖旧版）并追加审计。"""
    clean_id = validate_sample_id(sample_id)
    updates = patch.model_dump(exclude_none=True)
    if not updates:
        raise FtwError(
            "至少需要提供一个待修订字段（content / reasoning_content / verdict）",
            code=EXIT_PARSE,
        )
    project_dir = _project_path(root, name)
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        ensure_idle(root, name)
        paths.assert_no_symlink_chain(root / "agent" / "audit" / f"{name}.jsonl", root)
        files = _trace_files(project_dir, root)
        if not files:
            raise SampleNotFoundError("没有可编辑的 trace", code=EXIT_CONFIG)
        latest = files[-1]
        meta = {"edited_from": latest.name, "edited_at": _now_iso()}
        new_rows, _ = _replace_sample_rows(
            _read_jsonl_rows(latest, root, max_bytes=MAX_TRACES_FILE_BYTES),
            clean_id,
            updates,
            meta,
        )
        audit_fields = {
            "action": "distill.edit_sample",
            "sample_id": clean_id,
            "edited_from": latest.name,
            "fields": sorted(updates.keys()),
        }
        trace_name, audit_ref, updated_row = _commit_edited_trace(
            root, project_dir, name, new_rows, audit_fields
        )
    extra = settings.secret_values_for_scrub(root)
    return {
        "ok": True,
        "sample_id": clean_id,
        "edited_from": latest.name,
        "trace_file": trace_name,
        "sample": _scrub_value(_format_sample_row(updated_row), extra),
        "audit_ref": audit_ref,
    }


def delete_sample(root: Path, name: str, sample_id: str) -> dict[str, Any]:
    """不可变剔除样本：生成新 vNNN+1.jsonl（不覆盖旧版）并追加审计。"""
    clean_id = validate_sample_id(sample_id)
    project_dir = _project_path(root, name)
    with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):
        ensure_idle(root, name)
        paths.assert_no_symlink_chain(root / "agent" / "audit" / f"{name}.jsonl", root)
        files = _trace_files(project_dir, root)
        if not files:
            raise SampleNotFoundError("没有可删除的 trace", code=EXIT_CONFIG)
        latest = files[-1]
        rows = _read_jsonl_rows(latest, root, max_bytes=MAX_TRACES_FILE_BYTES)
        kept = [row for row in rows if str(row.get("id") or "") != clean_id]
        removed = len(rows) - len(kept)
        if removed == 0:
            raise SampleNotFoundError(f"样本不存在：{clean_id}", code=EXIT_CONFIG)
        audit_fields = {
            "action": "distill.delete_sample",
            "sample_id": clean_id,
            "edited_from": latest.name,
            "removed_count": removed,
            "remaining": len(kept),
        }
        trace_name, audit_ref = _commit_trace_version(root, project_dir, name, kept, audit_fields)
    return {
        "ok": True,
        "sample_id": clean_id,
        "edited_from": latest.name,
        "trace_file": trace_name,
        "removed": removed,
        "remaining": len(kept),
        "audit_ref": audit_ref,
    }


def next_processed_version(root: Path, project_dir: Path) -> str:
    """扫描 datasets/processed/ 取下一个未占用的 vNNN（起始 v001）。"""
    paths.assert_no_symlink_chain(project_dir / "datasets", root)
    processed_dir = project_dir / PROCESSED_REL_DIR
    paths.assert_no_symlink_chain(processed_dir, root)
    if not processed_dir.is_dir():
        return "v001"
    highest = 0
    for entry in processed_dir.iterdir():
        paths.assert_no_symlink_chain(entry, root)
        match = VERSION_DIR_RE.fullmatch(entry.name)
        if match:
            highest = max(highest, int(match.group(1)))
    return f"v{highest + 1:03d}"
