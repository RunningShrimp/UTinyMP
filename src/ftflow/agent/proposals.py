"""数据 Agent 提案：schema 判断、清洗策略与划分参数。

边界（AGENTS §3.5、PRD US-AGENT-001/002）：
- 只写 `proposals/`，不写 `datasets/`，不执行任何清洗步骤，不联网，不调 LLM。
- 规则模式（`mode: rule`）是无 LLM key 时的确定性路径：结论全部来自
  `reports/profile.json`，每条都带证据路径；没有证据就不下结论。

证据约定：`<源文件相对路径>:<行号>`，嵌套字段再加 `#<字段路径>`
（如 `datasets/source/raw.jsonl:1#messages[].content`）。

划分提案（kind=SplitProposal，ADR-0018）：steps 只含 split 步骤参数
（strategy/ratios/key_field/seed），apply 时就地替换现有管线的 split 步骤。
"""

from __future__ import annotations

import difflib
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.profile import PROFILE_PATH
from ftflow.core.spec import Project, load_project
from ftflow.core.workspace import agent_home

SCHEMA_PROPOSAL = "schema-v1.yaml"
CLEANING_PROPOSAL = "cleaning-v1.yaml"
CLEANING_DIFF = "cleaning-v1.diff"
SPLIT_PROPOSAL = "split-v1.yaml"
SPLIT_DIFF = "split-v1.diff"
PIPELINE_PATH = "pipelines/data_pipeline.yaml"
API_VERSION = "ftflow.dev/v1"
PIPELINE_API_VERSION = "ftflow/v1"
MODE = "rule"
# 删除类步骤：会少行，所以必须走审批（AGENTS §2.6 R4）。
DELETING_STEPS = frozenset({"dedupe", "quality_filter"})
# 去重参数只写 build_data.py 真正认的：它按整行 sha256 精确去重，不吃阈值。
# 编造一个 runtime 不支持的 threshold 会让提案看起来比实际更精细（AGENTS §3.5 #5）。
DEDUPE_PARAMS = {"method": "exact"}
# 划分策略与默认比例：与 build_data.py 模板（ADR-0018）同口径，两处一起改。
SPLIT_STRATEGIES = ("random", "stratified", "temporal", "by_source")
DEFAULT_RATIOS = {"train": 0.9, "valid": 0.05, "test": 0.05}
DEFAULT_SEED = 42
# ratios 浮点容差：和为 1 才算合法（与模板 RATIO_EPS 同值）。
RATIO_EPS = 1e-6
CONFIDENCE_BASE = 0.9
CONFIDENCE_MAX = 0.95
CONFIDENCE_MIN = 0.1


def proposal_dir(project_dir: Path) -> Path:
    """提案目录：<workspace>/agent/<project>/proposals/，不写进生成工程。"""
    return agent_home(project_dir) / "proposals" / project_dir.name


def _now() -> str:
    """ISO8601 本地时间：带时区偏移，评审时能对上时间线。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _proposal_id(body: dict[str, Any]) -> str:
    """提案 id：内容 sha256 的前 16 位。数据不变则 id 不变，便于 diff 与回滚。"""
    blob = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _load_profile(project_dir: Path) -> dict[str, Any]:
    """读画像。画像是提案的唯一输入：缺了就报错，不猜。"""
    path = project_dir / PROFILE_PATH
    if not path.is_file():
        raise FtwError(
            f"缺少画像：{PROFILE_PATH}",
            code=EXIT_CONFIG,
            hint="先运行 ftflow data profile <name>",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FtwError(f"{PROFILE_PATH} 无法解析：{exc.msg}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict):
        raise FtwError(f"{PROFILE_PATH} 顶层必须是对象", code=EXIT_CONFIG)
    return payload


def _load_project(project_dir: Path) -> Project:
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        raise FtwError(
            f"工程校验失败：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先运行 ftflow validate <name>",
        )
    return project


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def _evidence(source: str, name: str, first_line: Any) -> str:
    """证据路径：源文件相对路径 + 行号；嵌套字段再带上字段路径。"""
    line = f":{first_line}" if isinstance(first_line, int) else ""
    nested = "[]" in name or "." in name
    return f"{source}{line}" + (f"#{name}" if nested else "")


def _confidence(field: dict[str, Any]) -> float:
    """置信度：规则打分。类型统一且全覆盖才给高分，异常越多分越低。"""
    score = CONFIDENCE_BASE
    if field.get("type") == "mixed":
        score -= 0.3
    if int(field.get("missing", 0)) > 0:
        score -= 0.1
    if int(field.get("distinct", 0)) <= 1:
        score -= 0.2
    if field.get("type") == "array":
        score -= 0.05
    return round(max(CONFIDENCE_MIN, min(CONFIDENCE_MAX, score)), 2)


def _schema_field(field: dict[str, Any], source: str) -> dict[str, Any]:
    """一个字段的 schema 判断：类型、置信度、证据、样例与待确认点。"""
    name = str(field.get("name", ""))
    return {
        "name": name,
        "type": str(field.get("type", "unknown")),
        "confidence": _confidence(field),
        "evidence": _evidence(source, name, field.get("first_line")),
        "samples": list(field.get("samples") or []),
        "open_questions": list(field.get("open_questions") or []),
    }


def schema_proposal(project_dir: Path) -> dict[str, Any]:
    """按画像产出 schema 提案；写 `proposals/schema-v1.yaml`。

    无 LLM key 也产出，文件里固定标 `mode: rule`（PRD US-AGENT-001）。
    """
    profile = _load_profile(project_dir)
    source = str(profile.get("source", ""))
    fields = [_schema_field(field, source) for field in profile.get("fields") or []]
    body = {
        "apiVersion": API_VERSION,
        "kind": "DataSchemaProposal",
        "mode": MODE,
        "source": source,
        "evidence": [{"path": PROFILE_PATH, "note": "字段类型、长度与 token 分布来自本次画像"}],
        "fields": fields,
    }
    payload = {
        "apiVersion": body["apiVersion"],
        "kind": body["kind"],
        "proposal_id": _proposal_id(body),
        "mode": MODE,
        "generated_at": _now(),
        "source": source,
        "evidence": body["evidence"],
        "fields": fields,
    }
    _write_yaml(proposal_dir(project_dir) / SCHEMA_PROPOSAL, payload)
    return payload


def _insert_index(steps: list[dict[str, Any]]) -> int:
    """补步骤的位置：插在 split 之前（划分前必须先洗干净）。"""
    for index, step in enumerate(steps):
        if step["id"] == "split":
            return index
    return len(steps)


def _candidate_steps(project: Project, quality: dict[str, Any]) -> list[dict[str, Any]]:
    """候选管线：以 Spec 的现有步骤为底，按画像证据改参数或补步骤。"""
    duplicates = int(quality.get("duplicate_rows", 0))
    short_rows = int(quality.get("short_rows", 0))
    long_rows = int(quality.get("long_rows", 0))
    filtered = short_rows + long_rows
    steps: list[dict[str, Any]] = []
    for step in project.data.pipeline:
        params = dict(step.params or {})
        impact = 0
        if step.id == "dedupe":
            impact = duplicates
        elif step.id == "quality_filter":
            impact = filtered
        steps.append({"id": step.id, "params": params, "impact": impact})
    ids = {step["id"] for step in steps}
    if duplicates > 0 and "dedupe" not in ids:
        steps.insert(
            _insert_index(steps),
            {
                "id": "dedupe",
                "params": dict(DEDUPE_PARAMS),
                "impact": duplicates,
            },
        )
    if filtered > 0 and "quality_filter" not in ids:
        filter_params: dict[str, Any] = {"min_chars": int(quality.get("min_chars", 4))}
        raw_max = quality.get("max_chars")
        if raw_max is not None and not isinstance(raw_max, bool) and int(raw_max) > 0:
            filter_params["max_chars"] = int(raw_max)
        steps.insert(
            _insert_index(steps),
            {
                "id": "quality_filter",
                "params": filter_params,
                "impact": filtered,
            },
        )
    return steps


def _proposal_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """步骤转提案格式：删除类步骤标要审批，并给影响行数估算。"""
    return [
        {
            "id": step["id"],
            "params": step["params"],
            "expected_impact": {"rows": step["impact"]},
            "requires_approval": step["id"] in DELETING_STEPS,
        }
        for step in steps
    ]


def _pipeline_payload(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """提案落到 pipelines/data_pipeline.yaml 后的样子（与生成器同格式）。"""
    return {
        "apiVersion": PIPELINE_API_VERSION,
        "kind": "DataPipeline",
        "steps": [{"id": step["id"], "with": step["params"]} for step in steps],
    }


def _write_diff(
    project_dir: Path, steps: list[dict[str, Any]], *, filename: str = CLEANING_DIFF
) -> None:
    """写相对现有管线的 unified diff；文件名用工程相对路径，patch 可直接读。"""
    current_path = project_dir / PIPELINE_PATH
    exists = current_path.is_file()
    current = current_path.read_text(encoding="utf-8") if exists else ""
    proposed = yaml.safe_dump(_pipeline_payload(steps), allow_unicode=True, sort_keys=False)
    lines = difflib.unified_diff(
        current.splitlines(keepends=True),
        proposed.splitlines(keepends=True),
        fromfile=PIPELINE_PATH if exists else "/dev/null",
        tofile=PIPELINE_PATH,
    )
    body = "".join(lines)
    if not body:
        body = f"# 提案与 {PIPELINE_PATH} 一致：没有需要改的步骤。\n"
    path = proposal_dir(project_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def cleaning_proposal(project_dir: Path) -> dict[str, Any]:
    """按画像产出清洗策略提案与 diff；写 `proposals/cleaning-v1.yaml` 与 `.diff`。

    只写提案，不执行、不改 `datasets/`（PRD US-AGENT-002）。
    """
    profile = _load_profile(project_dir)
    project = _load_project(project_dir)
    quality = profile.get("quality") or {}
    candidate = _candidate_steps(project, quality)
    steps = _proposal_steps(candidate)
    body = {
        "apiVersion": API_VERSION,
        "kind": "CleaningProposal",
        "mode": MODE,
        "source": str(profile.get("source", "")),
        "requires_approval": any(step["requires_approval"] for step in steps),
        "evidence": [
            {
                "path": PROFILE_PATH,
                "note": "重复行、过短行与过长行来自本次画像；影响行数按此估算",
            }
        ],
        "steps": steps,
    }
    payload = {
        "apiVersion": body["apiVersion"],
        "kind": body["kind"],
        "proposal_id": _proposal_id(body),
        "mode": MODE,
        "generated_at": _now(),
        "source": body["source"],
        "requires_approval": body["requires_approval"],
        "evidence": body["evidence"],
        "steps": steps,
    }
    _write_yaml(proposal_dir(project_dir) / CLEANING_PROPOSAL, payload)
    _write_diff(project_dir, candidate)
    return payload


# --- 划分提案（02-data §4 / ADR-0018）：steps 只含 split 步骤参数 -------------


def _checked_split(
    strategy: str, ratios: dict[str, float] | None, key_field: str | None, seed: int
) -> dict[str, Any]:
    """提案参数校验：与 build_data 模板同口径，非法就报配置错误（AGENTS §3.5 #2）。"""
    if strategy not in SPLIT_STRATEGIES:
        raise FtwError(
            f"划分策略不支持：{strategy}",
            code=EXIT_CONFIG,
            hint=f"支持：{'、'.join(SPLIT_STRATEGIES)}",
        )
    if strategy != "random" and not key_field:
        raise FtwError(
            f"strategy={strategy} 需要 key_field",
            code=EXIT_CONFIG,
            hint="分层/时间/来源键：给画像里已有的字段名（点号路径最多 3 层）",
        )
    params: dict[str, Any] = {"strategy": strategy, "seed": seed}
    if ratios:
        values = {name: float(ratios.get(name, 0.0)) for name in ("train", "valid", "test")}
        if min(values.values()) < 0 or abs(sum(values.values()) - 1.0) > RATIO_EPS:
            raise FtwError(
                "ratios 非法：train/valid/test 都要 >=0 且加起来等于 1",
                code=EXIT_CONFIG,
            )
        params["ratios"] = values
    if key_field:
        params["key_field"] = key_field
    return params


def profile_payload_source(project_dir: Path) -> str:
    """画像里的源文件路径；画像不在就退工程源默认路径（只作展示）。"""
    profile_path = project_dir / PROFILE_PATH
    if profile_path.is_file():
        try:
            payload = json.loads(profile_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and payload.get("source"):
            return str(payload["source"])
    return "datasets/source/raw.jsonl"


def _split_candidate(project_dir: Path, params: dict[str, Any]) -> list[dict[str, Any]]:
    """完整新管线（供 diff 与校验）：现有 Spec 管线换掉 split 步骤，其余保留。"""
    project = _load_project(project_dir)
    steps: list[dict[str, Any]] = []
    for step in project.data.pipeline:
        if step.id == "split":
            steps.append({"id": step.id, "params": dict(params), "impact": 0})
        else:
            steps.append({"id": step.id, "params": dict(step.params or {}), "impact": 0})
    if not any(step["id"] == "split" for step in steps):
        raise FtwError(
            "现有管线缺少 split 步骤，无法就地替换划分参数",
            code=EXIT_CONFIG,
            hint=f"先在 {PIPELINE_PATH} / project.yaml 里补 split 步骤",
        )
    return steps


def split_row_total(project_dir: Path) -> int | None:
    """预览用的总行数：画像有就抄画像，没有就数源文件的非空行；都拿不到返回 None。"""
    profile_path = project_dir / PROFILE_PATH
    if profile_path.is_file():
        try:
            payload = json.loads(profile_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("rows"), int):
            return payload["rows"]
    source = project_dir / "datasets" / "source" / "raw.jsonl"
    if not source.is_file():
        return None
    return sum(1 for line in source.read_text(encoding="utf-8").splitlines() if line.strip())


def split_preview_counts(project_dir: Path, ratios: dict[str, float]) -> dict[str, int]:
    """划分预览计数：与 build_data.split_sizes 同口径（每段至少 1 行）；估算值。"""
    total = split_row_total(project_dir) or 0
    if total < 3:
        return {"train": total, "valid": 0, "test": 0}
    valid = float(ratios.get("valid", 0.0))
    test = float(ratios.get("test", 0.0))
    n_valid = max(1, int(total * valid))
    n_test = max(1, int(total * test))
    n_train = total - n_valid - n_test
    if n_train < 1:
        n_train, n_valid, n_test = total - 2, 1, 1
    return {"train": n_train, "valid": n_valid, "test": n_test}


def split_proposal(
    project_dir: Path,
    *,
    strategy: str = "random",
    ratios: dict[str, float] | None = None,
    key_field: str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """产出划分提案：`proposals/split-v1.yaml`（kind=SplitProposal）+ diff。

    steps 只含 split 步骤参数（ADR-0018）：apply 时按 kind 语义就地替换现有管线的
    split 步骤，其余步骤不动。划分执行会改 Spec 并重建数据版本，所以固定
    requires_approval=True（AGENTS §2.6 R4 / 02-data §5）。
    """
    params = _checked_split(strategy, ratios, key_field, seed)
    candidate = _split_candidate(project_dir, params)  # 全管线，供 diff 与存在性校验
    steps = [
        {
            "id": "split",
            "params": dict(params),
            "expected_impact": {"rows": 0},
            "requires_approval": True,
        }
    ]
    body = {
        "apiVersion": API_VERSION,
        "kind": "SplitProposal",
        "mode": MODE,
        "source": str(profile_payload_source(project_dir)),
        "requires_approval": True,
        "evidence": [
            {
                "path": PIPELINE_PATH,
                "note": "现有 split 参数来自当前管线；新参数写入后 build_key 变、产出新版本",
            }
        ],
        "steps": steps,
    }
    payload = {
        "apiVersion": body["apiVersion"],
        "kind": body["kind"],
        "proposal_id": _proposal_id(body),
        "mode": MODE,
        "generated_at": _now(),
        "source": body["source"],
        "requires_approval": body["requires_approval"],
        "evidence": body["evidence"],
        "steps": steps,
    }
    _write_yaml(proposal_dir(project_dir) / SPLIT_PROPOSAL, payload)
    _write_diff(project_dir, candidate, filename=SPLIT_DIFF)
    return payload
