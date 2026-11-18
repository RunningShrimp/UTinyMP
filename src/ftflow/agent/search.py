"""数据集搜索：只读元数据、四维评分与候选勾选（02-data §3）。

边界（AGENTS §3.5、§2.6 R3、§6.7 #7）：
- 搜索是**只读动作**：只拉元数据，不落任何数据文件——数据落地一律走
  `collect.collect_sources` 的既有通路，精确保持两段式（提案/勾选 → 确认 → 收集）。
- 候选清单落 workspace 的 `agent/search/`（不进生成工程）；勾选后写工程的
  `datasets/source/collect.yaml`（沿用现有收集清单格式），阈值审批仍由 collect 拦。

来源三层（02-data §3）：
- local：查询串即路径，体积本地可算（构造 collect.SourceSpec(type=local)）；
- workspace：扫描各工程的 `datasets/source/manifest.yaml` + `sources.lock` +
  `reports/profile.json`（行数、许可现成）；
- modelscope：经 `collect._collect_modelscope` 同款 CLI 通路检索。元数据
  license/行数拿不到时候选标 `unknown` 并 `requires_confirm=true`——开放问题 #6
  的裁决是「unknown 强确认，不过滤」（ADR-0018 附带裁决）。
- HuggingFace：只留接口位，未验证（目标机连不上 huggingface.co）；下载通路
  以 ModelScope 镜像优先，本模块不发起任何 HF 请求。

评分四维加权（02-data §3）：任务匹配度（关键词重合）> 许可证 > 规模 > 质量信号；
deny 清单直接排除（并计数），unknown 保留但要求确认。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.agent.collect import (
    INPUT_MANIFEST,
    SIZE_LIMIT_BYTES,
    SOURCE_DIR,
    SourceSpec,
    estimate_size,
)
from ftflow.core.errors import EXIT_CONFIG, EXIT_SOURCE, FtwError
from ftflow.core.profile import PROFILE_PATH
from ftflow.core.workspace import agent_audit_path, workspace_root

SEARCH_DIR = "search"
SEARCH_API_VERSION = "ftflow.dev/v1"
SEARCH_KIND = "CandidateList"
SEARCH_SOURCES = ("local", "workspace", "modelscope")
DEFAULT_SOURCE = "modelscope"
DEFAULT_LIMIT = 20
MODELSCOPE_BINARY = "modelscope"
MODELSCOPE_TIMEOUT_S = 60
SEARCH_ID_PATTERN = re.compile(r"^candidates-\d{8}-\d{6}-[0-9a-f]{4}$")
# HuggingFace 通路现状（02-data §3）：只留接口位，未验证，不发起请求。
HF_NOTE = (
    "HuggingFace 检索未接入（目标机连不上 huggingface.co，通路未验证）；"
    "下载以 ModelScope 镜像优先"
)

# 许可证清单：unknown 强确认不过滤（#6）；deny 直接排除并计数。
LICENSE_UNKNOWN = "unknown"
LICENSE_ALLOW = frozenset({
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0",
    "cc-by-sa-4.0", "cdla-permissive-1.0", "cc0-1.0", "wtfpl", "opl-1.0",
})
LICENSE_DENY = frozenset({
    "cc-by-nc-1.0", "cc-by-nc-2.0", "cc-by-nc-3.0", "cc-by-nc-4.0",
    "cc-by-nc-sa-4.0", "cc-by-nc-nd-4.0", "research-only", "non-commercial",
    "gpl-3.0", "agpl-3.0", "lgpl-3.0", "proprietary",
})

# 四维权重（02-data §3）：任务匹配 > 许可证 > 规模 > 质量信号。
WEIGHT_TASK = 0.4
WEIGHT_LICENSE = 0.25
WEIGHT_SCALE = 0.2
WEIGHT_QUALITY = 0.15
# 规模分的基准量级：目标 1 万行，一个数量级内的行数给满分。
SCALE_TARGET_ROWS = 10000
SCALE_BAND_ROWS = 100


def candidate_dir(root: Path) -> Path:
    """候选清单落点：workspace 级 agent/search/（09 §4 data.search 无 project 参数）。"""
    return workspace_root(root) / "agent" / SEARCH_DIR


def _now() -> str:
    """ISO8601 本地时间：与提案/收集报告同一时间口径。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _search_id() -> str:
    """清单 id：candidates-<时间戳>-<hex4>，同秒多搜不撞名。"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"candidates-{stamp}-{uuid.uuid4().hex[:4]}"


def _sanitize_collect_id(raw: str, prefix: str) -> str:
    """候选 id → 收集清单合法 id（SOURCE_ID_PATTERN）：小写、非法字符折下划线。"""
    slug = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")
    if not slug or not slug[0].isalpha():
        slug = f"{prefix}{slug}"
    return slug[:40]


# --- 评分（四维加权，全部确定性纯函数） -----------------------------------------


def _query_tokens(query: str) -> set[str]:
    return {token for token in re.split(r"[\s,，、/\\_.-]+", query.lower()) if len(token) >= 2}


def _score_task(query_tokens: set[str], candidate: dict[str, Any]) -> float:
    """任务匹配度：query 关键词在 id/name/description 里的重合比例。"""
    if not query_tokens:
        return 0.5
    text = " ".join(
        str(candidate.get(key) or "") for key in ("id", "name", "description")
    ).lower()
    hits = sum(1 for token in query_tokens if token in text)
    return round(hits / len(query_tokens), 3)


def _score_license(license_name: str, license_allow: list[str] | None) -> tuple[float, bool]:
    """许可证分与确认标记：unknown 0.5 + 强确认；deny 0；显式 allow 外低分保留。"""
    name = (license_name or LICENSE_UNKNOWN).strip().lower()
    if not name or name == LICENSE_UNKNOWN:
        return 0.5, True  # 开放问题 #6：unknown 强确认，不过滤（ADR-0018）
    if name in LICENSE_DENY:
        return 0.0, False
    if license_allow and name not in {item.strip().lower() for item in license_allow}:
        return 0.3, False
    if name in LICENSE_ALLOW:
        return 1.0, False
    return 0.6, False


def _score_scale(candidate: dict[str, Any]) -> float:
    """规模分：行数落在目标量级给满分，离一个数量级内递减；完全未知 0.4（保留）。"""
    rows = candidate.get("rows")
    if isinstance(rows, int) and rows > 0:
        if SCALE_BAND_ROWS <= rows <= SCALE_TARGET_ROWS * 10:
            return 1.0
        distance = abs(math.log10(rows / SCALE_TARGET_ROWS))
        return max(0.1, round(1.0 - distance * 0.3, 3))
    if isinstance(candidate.get("est_bytes"), int) and candidate["est_bytes"] > 0:
        return 0.7  # 行数未知但体积已知：有规模信号
    return 0.4


def _score_quality(candidate: dict[str, Any]) -> float:
    """质量信号：下载量对数增益 + 最近更新加分；都没有 0.5。"""
    downloads = candidate.get("downloads")
    score = 0.5
    if isinstance(downloads, int) and downloads > 0:
        score = min(1.0, 0.5 + math.log10(downloads + 1) / 10)
    if candidate.get("updated_at"):
        score = min(1.0, score + 0.1)
    return round(score, 3)


def score_candidate(
    query_tokens: set[str],
    candidate: dict[str, Any],
    *,
    license_allow: list[str] | None = None,
) -> tuple[dict[str, Any], float, bool]:
    """给一张候选卡打分：返回 (带分的卡, 总分, requires_confirm)。"""
    license_score, requires_confirm = _score_license(
        str(candidate.get("license") or ""), license_allow
    )
    scores = {
        "task": _score_task(query_tokens, candidate),
        "license": license_score,
        "scale": _score_scale(candidate),
        "quality": _score_quality(candidate),
    }
    total = round(
        WEIGHT_TASK * scores["task"]
        + WEIGHT_LICENSE * scores["license"]
        + WEIGHT_SCALE * scores["scale"]
        + WEIGHT_QUALITY * scores["quality"],
        3,
    )
    card = dict(candidate)
    card["scores"] = scores
    card["score"] = total
    card["requires_confirm"] = requires_confirm
    return card, total, requires_confirm


# --- 来源层 ①：local（查询串即路径） -------------------------------------------


def search_local(root: Path, query: str) -> list[dict[str, Any]]:
    """本地路径候选：查询串当路径（~ 展开），存在才算候选，不存在就空表（不猜）。"""
    path = Path(query).expanduser()
    if not path.exists():
        return []
    absolute = path.resolve()
    # 工程外来源必须显式标记：不标记就在收集阶段被 collect 的信任边界拒绝。
    external = not absolute.is_relative_to(root.resolve())
    spec = SourceSpec(
        id="probe", type="local", origin=str(absolute), path=str(absolute), external=external
    )
    size = estimate_size(spec, root)
    digest = hashlib.sha256(str(absolute).encode("utf-8")).hexdigest()[:8]
    return [
        {
            "id": f"local-{_sanitize_collect_id(absolute.name, 'p')}-{digest}",
            "name": absolute.name,
            "source": "local",
            "collect_type": "local",
            "collect_id": f"local_{_sanitize_collect_id(absolute.name, 'p')}_{digest}",
            "path": str(absolute),
            "external": external,
            "license": LICENSE_UNKNOWN,
            "est_bytes": size,
            "rows": None,
            "evidence": str(absolute),
            "description": "本地路径候选：体积本地可算，许可与行数未知（需人工确认）",
        }
    ]


# --- 来源层 ②：workspace 已有 -------------------------------------------------


def _workspace_rows(project_dir: Path) -> int | None:
    """工程画像里的行数；画像不在或解析不了返回 None（不猜）。"""
    path = project_dir / PROFILE_PATH
    if not path.is_file():
        return None
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(payload, dict) and isinstance(payload.get("rows"), int):
        return payload["rows"]
    return None


def search_workspace(root: Path) -> list[dict[str, Any]]:
    """workspace 已有来源：扫各工程的 manifest.yaml + 画像（行数/许可现成）。"""
    workspace = workspace_root(root).resolve()
    projects_root = workspace / "projects"
    candidates: list[dict[str, Any]] = []
    if not projects_root.is_dir():
        return candidates
    for project_yaml in sorted(projects_root.glob("*/project.yaml")):
        project_dir = project_yaml.parent
        manifest = project_dir / SOURCE_DIR / "manifest.yaml"
        if not manifest.is_file():
            continue
        try:
            payload = yaml.safe_load(manifest.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(payload, dict):
            continue
        rows = _workspace_rows(project_dir)
        for entry in payload.get("sources") or []:
            if not isinstance(entry, dict):
                continue
            source_id = str(entry.get("id") or "")
            if not source_id:
                continue
            source_path = (project_dir / str(entry.get("path") or "")).resolve()
            candidates.append(
                {
                    "id": f"ws-{project_dir.name}-{source_id}",
                    "name": f"{project_dir.name}/{source_id}",
                    "source": "workspace",
                    "collect_type": "local",
                    "collect_id": f"ws_{_sanitize_collect_id(project_dir.name, 'p')}"
                    f"_{_sanitize_collect_id(source_id, 's')}",
                    "path": str(source_path),
                    "external": not source_path.is_relative_to(workspace),
                    "license": str(entry.get("license") or LICENSE_UNKNOWN),
                    "est_bytes": (
                        entry["bytes"] if isinstance(entry.get("bytes"), int) else None
                    ),
                    "rows": rows,
                    "evidence": manifest.relative_to(workspace_root(root)).as_posix(),
                    "description": "workspace 已有来源：许可与行数来自既有登记与画像",
                }
            )
    return candidates


# --- 来源层 ③：ModelScope 检索（CLI 通路，与 collect._collect_modelscope 同款） --


def _modelscope_cli_search(query: str, limit: int) -> list[dict[str, Any]]:
    """ModelScope CLI 检索：没装 CLI 或检索失败显式报错，解析不出结果按空表。

    注意：`modelscope search` 的输出格式**未在目标机验证**（collect 只验证过
    `modelscope download`）；本函数按「每行首个 token 是数据集 id」解析，解析
    不到就给空表，绝不编造候选。
    """
    binary = shutil.which(MODELSCOPE_BINARY)
    if binary is None:
        raise FtwError(
            "本机没有 modelscope 命令，检索不了 ModelScope 数据集",
            code=EXIT_SOURCE,
            hint="pip install modelscope 后重试，或改用 local/workspace 来源",
        )
    try:
        result = subprocess.run(
            [binary, "search", "--dataset", query],
            capture_output=True,
            text=True,
            check=False,
            timeout=MODELSCOPE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise FtwError(
            "ModelScope 检索超时", code=EXIT_SOURCE, hint="网络不通或 CLI 卡住，稍后重试"
        ) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[-200:]
        raise FtwError(
            "ModelScope 检索失败", code=EXIT_SOURCE, hint=detail or "看 modelscope search 输出"
        )
    token_pattern = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*(/[A-Za-z0-9][A-Za-z0-9_.\-]*)?$")
    ids: list[str] = []
    for line in result.stdout.splitlines():
        token = line.strip().split()[0] if line.strip() else ""
        if token and token_pattern.match(token) and token not in ids:
            ids.append(token)
        if len(ids) >= limit:
            break
    return [_modelscope_candidate(dataset_id) for dataset_id in ids]


def _modelscope_candidate(dataset_id: str) -> dict[str, Any]:
    """ModelScope 候选卡：元数据拿不到就标 unknown + 强确认（开放问题 #6）。"""
    slug = _sanitize_collect_id(dataset_id.replace("/", "_"), "ds")
    return {
        "id": f"ms-{slug}",
        "name": dataset_id,
        "source": "modelscope",
        "collect_type": "modelscope",
        "collect_id": slug,
        "dataset_id": dataset_id,
        "license": LICENSE_UNKNOWN,
        "est_bytes": None,
        "rows": None,
        "downloads": None,
        "evidence": f"{MODELSCOPE_BINARY} search --dataset {dataset_id}（输出格式未验证）",
        "description": "ModelScope 候选：license/行数元数据未知，勾选即视为已确认（#6 强确认）",
    }


# --- 汇总入口与清单落盘 ---------------------------------------------------------


def search(
    root: Path,
    *,
    query: str,
    source: str = DEFAULT_SOURCE,
    limit: int = DEFAULT_LIMIT,
    license_allow: list[str] | None = None,
    modelscope_resolver: Any = None,
) -> dict[str, Any]:
    """按来源层搜候选、打分排序并落 `agent/search/<search_id>.yaml`。

    只读元数据：除清单文件（agent/search/）外不写任何文件，`datasets/` 一个
    字节都不动。modelscope_resolver 是测试注入点（替代 CLI 子进程）。
    """
    if source not in SEARCH_SOURCES:
        raise FtwError(
            f"搜索来源不支持：{source}",
            code=EXIT_CONFIG,
            hint=f"支持：{'、'.join(SEARCH_SOURCES)}",
        )
    raw: list[dict[str, Any]]
    if source == "local":
        raw = search_local(root, query)
    elif source == "workspace":
        raw = search_workspace(root)
    elif modelscope_resolver is not None:
        raw = list(modelscope_resolver(query, limit))
    else:
        raw = _modelscope_cli_search(query, limit)
    query_tokens = _query_tokens(query)
    scored: list[dict[str, Any]] = []
    excluded_deny: list[str] = []
    for candidate in raw:
        card, _total, _confirm = score_candidate(
            query_tokens, candidate, license_allow=license_allow
        )
        name = (str(candidate.get("license") or "")).strip().lower()
        if name and name != LICENSE_UNKNOWN and name in LICENSE_DENY:
            excluded_deny.append(str(card["id"]))  # deny 清单：直接排除并计数
            continue
        scored.append(card)
    scored.sort(key=lambda card: (-card["score"], str(card["id"])))
    scored = scored[:limit]
    search_id = _search_id()
    payload = {
        "apiVersion": SEARCH_API_VERSION,
        "kind": SEARCH_KIND,
        "search_id": search_id,
        "generated_at": _now(),
        "query": query,
        "source": source,
        "license_allow": list(license_allow or []),
        "weights": {
            "task": WEIGHT_TASK,
            "license": WEIGHT_LICENSE,
            "scale": WEIGHT_SCALE,
            "quality": WEIGHT_QUALITY,
        },
        "notes": [HF_NOTE] if source == "modelscope" else [],
        "excluded_deny": excluded_deny,
        "candidates": scored,
    }
    path = candidate_dir(root) / f"{search_id}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return payload


def load_candidates(root: Path, search_id: str) -> tuple[Path, dict[str, Any]]:
    """按 search_id 读候选清单；只认本模块生成的 id 形状，防路径拼接。"""
    if not SEARCH_ID_PATTERN.fullmatch(search_id):
        raise FtwError(
            f"search_id 不合法：{search_id}",
            code=EXIT_CONFIG,
            hint="search_id 形如 candidates-YYYYMMDD-HHMMSS-hex4",
        )
    path = candidate_dir(root) / f"{search_id}.yaml"
    if not path.is_file():
        raise FtwError(
            f"候选清单不存在：{search_id}",
            code=EXIT_CONFIG,
            hint=f"先跑 data.search（清单落 {candidate_dir(root).name}/）",
        )
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"候选清单无法解析：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
        raise FtwError("候选清单顶层要有 candidates 列表", code=EXIT_CONFIG)
    return path, payload


def _mark_external_for_project(card: dict[str, Any], project_dir: Path) -> dict[str, Any]:
    """按目标工程再判一次工程外：search 只知道 workspace，勾选才知道落到哪个工程。

    local 候选路径落在工程外就必须打 external=True，否则 collect 的信任边界会拒；
    已标记过的保持原样，工程内的不误标（避免平白多一道审批）。
    """
    if str(card.get("collect_type") or "local") != "local":
        return card
    raw = str(card.get("path") or "")
    if not raw:
        return card
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    if candidate.resolve().is_relative_to(project_dir.resolve()):
        return card
    adjusted = dict(card)
    adjusted["external"] = True
    return adjusted


def _collect_entry(card: dict[str, Any]) -> dict[str, Any]:
    """候选卡 → collect.yaml 条目（现有收集清单格式，license 从卡片带入）。"""
    entry: dict[str, Any] = {
        "id": str(card.get("collect_id") or card["id"]),
        "type": str(card.get("collect_type") or "local"),
        "license": str(card.get("license") or LICENSE_UNKNOWN),
        "paid": bool(card.get("paid", False)),
    }
    if entry["type"] == "local":
        entry["path"] = str(card.get("path") or "")
        # 工程外来源显式标记，collect 据此放行路径并强制审批门。
        entry["external"] = bool(card.get("external", False))
    else:
        entry["dataset_id"] = str(card.get("dataset_id") or "")
    return entry


def select_candidates(
    root: Path, project_dir: Path, search_id: str, candidate_ids: list[str]
) -> dict[str, Any]:
    """按勾选生成 `datasets/source/collect.yaml`（沿用现有收集清单格式）。

    license 从候选卡带入；体积/付费字段齐全——阈值审批仍由 collect.collect_sources
    的既有逻辑拦（>2GB / 付费 / 体积未知 → 码 6），本函数只给 advisory 标记。
    """
    _path, payload = load_candidates(root, search_id)
    cards = {str(card.get("id")): card for card in payload["candidates"] if isinstance(card, dict)}
    missing = [cid for cid in candidate_ids if cid not in cards]
    if missing:
        raise FtwError(
            f"勾选的候选不在清单里：{'、'.join(missing)}",
            code=EXIT_CONFIG,
            hint=f"从 {search_id} 的候选里选（清单共 {len(cards)} 条）",
        )
    selected = {cid: _mark_external_for_project(cards[cid], project_dir) for cid in candidate_ids}
    entries = [_collect_entry(selected[cid]) for cid in candidate_ids]
    manifest_path = project_dir / SOURCE_DIR / INPUT_MANIFEST
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "updated_at": _now(),
                "search_id": search_id,
                "sources": entries,
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    sizes = [card.get("est_bytes") for cid in candidate_ids for card in [cards[cid]]]
    total = sum(size for size in sizes if isinstance(size, int))
    unknown = any(not isinstance(size, int) for size in sizes)
    paid = any(bool(cards[cid].get("paid")) for cid in candidate_ids)
    external = any(bool(selected[cid].get("external")) for cid in candidate_ids)
    over = total > SIZE_LIMIT_BYTES
    reasons: list[str] = []
    if external:
        reasons.append("含工程外来源（需审批）")
    if paid:
        reasons.append("含付费来源")
    if unknown:
        reasons.append("存在体积未知的来源")
    if over:
        reasons.append(f"合计约 {total} 字节，超过 2 GB")
    _append_select_audit(project_dir, search_id, [str(entry["id"]) for entry in entries])
    return {
        "collect_ref": f"{SOURCE_DIR}/{INPUT_MANIFEST}",
        "total_est_bytes": total if (sizes and not unknown) else None,
        "requires_approval": bool(reasons),
        "reason": "；".join(reasons) if reasons else None,
    }


def _append_select_audit(project_dir: Path, search_id: str, collected_ids: list[str]) -> None:
    """勾选留审计（02-data §5：可逆写自动 + 审计；只写 workspace 与清单，不落数据）。"""
    record = {
        "ts": _now(),
        "action": "select",
        "actor": "human",
        "search_id": search_id,
        "sources": collected_ids,
    }
    path = agent_audit_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
