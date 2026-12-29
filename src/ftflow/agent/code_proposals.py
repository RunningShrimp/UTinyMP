"""对话式改码提案：路由、diff、预检与落盘（ADR-0017 / 04-codegen §3）。

与数据提案（agent/proposals.py）平级，同契约：提案落
`agent/proposals/<name>/code-v1-<id>.diff` + 同名 `.yaml` 元数据（内容寻址 id），
都在 workspace 的 `agent/`，不进生成工程（ADR-0004）。

边界（AGENTS §3.5、§2.6 R3）：
- 只产提案与预检，落盘一律经 `core/edits.apply_edit`（R3：agent 不自己写盘）；
- 规则模式（mode=rule）不编造代码：file_edit 诉求没有外部 diff 内容时产出
  awaiting_edit 提案（contents=当前内容），等人在卡片上编辑后再确认；
  外层 agent 的 diff 经 `propose_code_change(new_contents=...)` 提交（开放
  问题 #13 裁决：LLM 在外层，平台只校验与落盘）；
- 预检（临时副本上 verify_project）不过的提案不入确认队列（REQ-EDIT-002）；
- spec_field 诉求（可映射到 Canonical Spec 字段）不产代码提案，走
  `apply_spec_field`：改 project.yaml → 再生成（手改保护）→ verify → 审计
  （§3.2 执行逻辑只存在一处，不直改生成物）。
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import edits
from ftflow.core.edits import FTFLOW_NEW_SUFFIX, EditSource
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.generator import render_files
from ftflow.core.paths import PROJECT_NAME_PATTERN, assert_no_symlink_chain
from ftflow.core.spec import Project, load_project, validate_mapping
from ftflow.core.verify import copytree_ignore, split_notes, verify_project
from ftflow.core.workspace import workspace_root

PROPOSAL_API_VERSION = "ftflow.dev/v1"
PROPOSAL_KIND = "CodeChangeProposal"
PROPOSAL_ID_PATTERN = re.compile(r"^code-v1-[0-9a-f]{16}$")
# 提案状态：queued=预检过可确认；preflight_failed=预检不过不入队列（REQ-EDIT-002）；
# awaiting_edit=规则模式给不出代码，contents=当前内容，等人编辑后再确认。
STATUS_QUEUED = "queued"
STATUS_PREFLIGHT_FAILED = "preflight_failed"
STATUS_AWAITING_EDIT = "awaiting_edit"

# agent 提议白名单（04-codegen §3）：不在此列的诉求路由 spec_field 或被拒。
# G2/G4 verify 兜底；project.yaml、train/recipe.yaml、pipelines/data_pipeline.yaml
# 不进白名单直改——命中的诉求一律 spec_field。
ALLOWED_FILES: frozenset[str] = frozenset({
    "eval.py",
    "build_data.py",
    "serve/app.py",
    "train/train.py",
    "requirements.txt",
    "README.md",
    "launch.sh",
})
ALLOWED_PREFIXES: tuple[str, ...] = ("distill/prompts/", "distill/tasks/")


def is_allowed(file: str) -> bool:
    """相对路径是否在提议白名单内。"""
    text = Path(file).as_posix()
    return text in ALLOWED_FILES or any(text.startswith(prefix) for prefix in ALLOWED_PREFIXES)


# --- 路由（确定性规则表，宁缺毋滥） --------------------------------------------
#
# spec_field：改/调/设/换 + SPEC_PARAM_MAP 字段词 + 值 → 改 project.yaml 再生成；
# 其余代码类诉求 → file_edit（点名白名单文件或代码词）。两者都不命中时
# matched=False，由调用方回落既有 off_topic。

_CLAUSE_SPLIT = re.compile(r"[，,。；;！!？\n]+")
_VERB = re.compile(r"改成|改为|调成|调到|设为|设成|换成|改|调|设|换")
_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:[eE]-?\d+)?")
# 模型名 token：常见基座/教师厂商前缀 + 规格，含数字避免命中裸词。
_MODEL_TOKEN = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:qwen|deepseek|glm|gpt|claude|mistral|llama|kimi|moonshot)"
    r"[A-Za-z0-9._\-]*"
)
# （字段词组, Spec JSON Pointer, 值类型）——字段词与 SPEC_PARAM_MAP 对齐。
# 教师条目排在基座之前：「教师模型」含「模型」，先匹配更具体的词（顺序即优先级）。
_FIELD_WORDS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("教师模型", "教师"), "/distill/teacher/model", "model"),
    (("基座", "模型", "base model"), "/model/id", "model"),
    (("epochs", "epoch", "轮数"), "/training/hyperparameters/epochs", "int"),
    (("lr", "学习率"), "/training/hyperparameters/lr", "float"),
    (("batch_size", "batch size", "批大小"), "/training/hyperparameters/batch_size", "int"),
    (("grad_accum", "梯度累积", "累积步数"), "/training/hyperparameters/grad_accum", "int"),
    (("cutoff_len", "cutoff", "截断长度"), "/training/backend_options/cutoff_len", "int"),
)
# 代码词 → 目标文件（白名单内）；显式文件名路径单独匹配。
_FILE_WORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("eval.py", "指标", "per-class", "per_class", "评测脚本"), "eval.py"),
    (("build_data.py", "清洗脚本"), "build_data.py"),
    (("serve/app.py", "推理服务"), "serve/app.py"),
    (("train.py", "训练脚本"), "train/train.py"),
    (("requirements.txt",), "requirements.txt"),
    (("launch.sh", "启动脚本"), "launch.sh"),
    (("readme.md",), "README.md"),
    (("提示词", "prompts/"), "distill/prompts/default.yaml"),
    (("种子任务", "seeds.jsonl"), "distill/tasks/seeds.jsonl"),
)
_FILE_TOKEN = re.compile(r"[\w\-]+(?:/[\w\-]+)*\.(?:py|sh|txt|md|yaml|yml|jsonl)")


@dataclass(frozen=True)
class EditRoute:
    """一次指令的路由结论（04-codegen §3）。"""

    route: str  # "spec_field" | "file_edit"
    matched: bool = False
    pointer: str | None = None
    value: Any = None
    patch: dict[str, Any] | None = None
    file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "matched": self.matched,
            "pointer": self.pointer,
            "value": self.value,
            "file": self.file,
        }


def _pointer_patch(pointer: str, value: Any) -> dict[str, Any]:
    """Spec JSON Pointer → patch_spec 风格的嵌套 dict（段级 update 用）。"""
    parts = [part for part in pointer.split("/") if part]
    patch: dict[str, Any] = {}
    node = patch
    for part in parts[:-1]:
        node[part] = {}
        node = node[part]
    node[parts[-1]] = value
    return patch


def _field_value(clause: str, kind: str) -> Any:
    if kind == "model":
        matched = _MODEL_TOKEN.search(clause)
        return matched.group(0) if matched else None
    matched = _NUMBER.search(clause)
    if not matched:
        return None
    number = float(matched.group(0))
    return number if kind == "float" else int(number)


def route_intent(instruction: str) -> EditRoute:
    """自然语言诉求 → 改码路由（确定性规则表，ADR-0017 §6）。

    spec_field 优先（参数替换类诉求，#14 裁决：evaluation.metrics 不在表里，
    仍走 file_edit）；未命中回落 file_edit(matched=False)。
    """
    text = instruction.strip()
    for clause in _CLAUSE_SPLIT.split(text):
        clause_lower = clause.lower()
        if not _VERB.search(clause):
            continue
        for words, pointer, kind in _FIELD_WORDS:
            if not any(word in clause_lower for word in words):
                continue
            value = _field_value(clause, kind)
            if value is None:
                continue
            return EditRoute(
                route="spec_field",
                matched=True,
                pointer=pointer,
                value=value,
                patch=_pointer_patch(pointer, value),
            )
    for clause in _CLAUSE_SPLIT.split(text):
        clause_lower = clause.lower()
        for words, file in _FILE_WORDS:
            if any(word in clause_lower for word in words):
                return EditRoute(route="file_edit", matched=True, file=file)
        for token in _FILE_TOKEN.findall(clause):
            if is_allowed(token):
                return EditRoute(route="file_edit", matched=True, file=token)
    return EditRoute(route="file_edit", matched=False)


# --- 提案 ----------------------------------------------------------------------


def _validate_project_slug(project: str) -> None:
    if not PROJECT_NAME_PATTERN.fullmatch(project):
        raise FtwError(
            f"工程名不合法：{project}",
            code=EXIT_CONFIG,
            hint="工程名只能用小写字母、数字和连字符（2-39 位，字母开头）",
        )


def proposal_dir(root: Path, project: str) -> Path:
    """提案落点：<workspace>/agent/proposals/<name>/（与数据提案同一根）。"""
    _validate_project_slug(project)
    return root / "agent" / "proposals" / project


def _proposal_id(body: Mapping[str, Any]) -> str:
    blob = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return f"code-v1-{hashlib.sha256(blob.encode('utf-8')).hexdigest()[:16]}"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _require_project_dir(root: Path, project: str) -> Path:
    _validate_project_slug(project)
    project_dir = root / "projects" / project
    assert_no_symlink_chain(project_dir, root)
    manifest = project_dir / "project.yaml"
    assert_no_symlink_chain(manifest, root)
    if not manifest.is_file():
        raise FtwError(
            f"工程不存在或没有 project.yaml：{project}",
            code=EXIT_CONFIG,
            hint="先完成工程生成（ftflow new 或会话 staging 链）",
        )
    return project_dir


def _preflight(project_dir: Path, contents: Mapping[str, str]) -> dict[str, Any]:
    """临时副本上预检（04-codegen §3）：跳过大产物目录后写入提案再跑完整 verify。"""
    with tempfile.TemporaryDirectory(prefix="ftflow-preflight-") as tmp:
        copy = Path(tmp) / "project"
        shutil.copytree(project_dir, copy, ignore=copytree_ignore(project_dir))
        for relative, content in contents.items():
            destination = copy / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        issues = verify_project(copy)
        errors, _notes = split_notes(issues)
        return {
            "verify_ok": not errors,
            "issues": [
                {"check": issue.check, "message": issue.message, "level": issue.level}
                for issue in issues
            ],
        }


def propose_code_change(
    root: Path,
    project: str,
    instruction: str,
    *,
    files: list[str] | None = None,
    base_rev: str | None = None,
    new_contents: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """产出代码修改提案 + 预检；预检不过不入确认队列（REQ-EDIT-002）。

    new_contents 是外部 diff 提交点（开放问题 #13）：外层 agent（LLM 模式）算好
    逐文件完整新内容交进来，规则模式不编造代码。白名单/禁改清单在这里先拦一道，
    落盘入口（edits.apply_edit）还有第二道（REQ-EDIT-004 双保险）。
    """
    project_dir = _require_project_dir(root, project)
    route = route_intent(instruction)
    targets = list(files) if files else ([route.file] if route.file else [])
    if not targets:
        if route.route == "spec_field":
            raise FtwError(
                f"该诉求映射到 Spec 字段 {route.pointer}：走 spec_field（apply_spec_field），"
                "不产代码提案",
                code=EXIT_CONFIG,
                hint="对话里改参数直接说「把 <字段> 改成 <值>」即可",
            )
        raise FtwError(
            "定位不到目标文件：传 files 或在 instruction 里点名白名单文件",
            code=EXIT_CONFIG,
            hint="白名单：" + "、".join(sorted(ALLOWED_FILES))
            + "、distill/prompts/*、distill/tasks/*",
        )
    normalized: list[str] = []
    for target in targets:
        relative = edits.check_target(target)  # 禁改清单 + 路径穿越（复用 core 口径）
        if not is_allowed(relative):
            raise FtwError(
                f"文件不在 agent 提议白名单：{relative}",
                code=EXIT_CONFIG,
                hint="project.yaml/recipe/pipeline 的诉求走 spec_field；"
                "白名单：" + "、".join(sorted(ALLOWED_FILES)),
            )
        if relative not in normalized:
            normalized.append(relative)
    awaiting = new_contents is None and route.route == "file_edit"
    if new_contents is not None:
        missing = [relative for relative in normalized if relative not in new_contents]
        if missing:
            raise FtwError(
                f"new_contents 缺少目标文件的内容：{'、'.join(missing)}",
                code=EXIT_CONFIG,
                hint="外部 diff 提交要给每个目标文件的完整新内容",
            )
        contents = {relative: str(new_contents[relative]) for relative in normalized}
    else:
        if route.route == "spec_field":
            raise FtwError(
                f"该诉求映射到 Spec 字段 {route.pointer}：走 spec_field（apply_spec_field）",
                code=EXIT_CONFIG,
            )
        # 规则模式不编造代码（ADR-0017 §6）：contents=当前内容，预检等价于现状。
        contents = {}
        for relative in normalized:
            path = assert_no_symlink_chain(project_dir / relative, project_dir)
            contents[relative] = (
                path.read_text(encoding="utf-8") if path.is_file() else ""
            )
    preflight = _preflight(project_dir, contents)
    file_rows = [
        {
            "path": relative,
            "action": "create" if not (project_dir / relative).is_file() else "modify",
        }
        for relative in normalized
    ]
    body = {
        "apiVersion": PROPOSAL_API_VERSION,
        "kind": PROPOSAL_KIND,
        "mode": "external" if new_contents is not None else "rule",
        "instruction": instruction,
        "files": file_rows,
        "contents": contents,
        "base_rev": base_rev,
    }
    proposal_id = _proposal_id(body)
    status = (
        STATUS_QUEUED
        if preflight["verify_ok"]
        else STATUS_PREFLIGHT_FAILED
    )
    if status == STATUS_QUEUED and awaiting:
        status = STATUS_AWAITING_EDIT
    payload = {
        **body,
        "proposal_id": proposal_id,
        "generated_at": _now(),
        "status": status,
        "requires_confirmation": preflight["verify_ok"] and not awaiting,
        "preflight": preflight,
    }
    diff_body = _unified_diff(project_dir, normalized, contents, awaiting)
    diff_path = proposal_dir(root, project) / f"{proposal_id}.diff"
    diff_path.parent.mkdir(parents=True, exist_ok=True)
    diff_path.write_text(diff_body, encoding="utf-8")
    yaml_path = diff_path.with_suffix(".yaml")
    yaml_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    diff_ref = diff_path.relative_to(workspace_root(root)).as_posix()
    return {
        "proposal_id": proposal_id,
        "files": file_rows,
        "diff_ref": diff_ref,
        "preflight": preflight,
        "queued": preflight["verify_ok"],
        "awaiting_edit": awaiting,
        "status": status,
        "path": yaml_path.relative_to(workspace_root(root)).as_posix(),
    }


def _unified_diff(
    project_dir: Path, files: list[str], contents: Mapping[str, str], awaiting: bool
) -> str:
    lines: list[str] = []
    for relative in files:
        current_path = project_dir / relative
        exists = current_path.is_file()
        current = current_path.read_text(encoding="utf-8") if exists else ""
        proposed = contents[relative]
        if awaiting and proposed == current:
            lines.append(
                f"# {relative}：规则模式未生成代码（ADR-0017 §6）。"
                "请在确认卡片上编辑本提案补充改动后再落盘。\n"
            )
            continue
        diff = difflib.unified_diff(
            current.splitlines(keepends=True),
            proposed.splitlines(keepends=True),
            fromfile=relative if exists else "/dev/null",
            tofile=relative,
        )
        lines.extend(diff)
    return "".join(lines) or "# 提案与现状一致：没有需要改的文件。\n"


def load_proposal(root: Path, project: str, proposal_id: str) -> dict[str, Any]:
    """读提案元数据；id 形状不对或文件缺失都显式报错（防路径穿越）。"""
    if not PROPOSAL_ID_PATTERN.fullmatch(proposal_id):
        raise FtwError(
            f"proposal_id 不合法：{proposal_id}",
            code=EXIT_CONFIG,
            hint="id 形如 code-v1-<16 位 hex>（propose 的返回值）",
        )
    path = proposal_dir(root, project) / f"{proposal_id}.yaml"
    if not path.is_file():
        raise FtwError(
            f"提案不存在：{proposal_id}", code=EXIT_CONFIG, hint="先 code.propose 生成提案"
        )
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"提案无法解析：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(payload, dict) or payload.get("kind") != PROPOSAL_KIND:
        raise FtwError(
            f"不是代码修改提案（kind 应为 {PROPOSAL_KIND}）：{proposal_id}", code=EXIT_CONFIG
        )
    return payload


# --- spec_field 执行 ------------------------------------------------------------


def _deep_merge(base: dict[str, Any], patch: Mapping[str, Any]) -> None:
    """递归合并：patch 覆盖 base；dict 下钻，列表/标量整体替换（tools 同口径）。"""
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def apply_spec_field(
    root: Path,
    project: str,
    patch: Mapping[str, Any],
    *,
    actor: str = "planner",
    source: str | EditSource = EditSource.AGENT,
) -> dict[str, Any]:
    """spec_field 路由的执行（04-codegen §7 最后一行）：改 project.yaml →
    plan_regeneration 语义 → clean 文件覆盖 → verify → 审计。

    手改保护（REQ-EDIT-001）：磁盘内容已手改（generated_modified/diverged）的
    生成物不覆盖，写 `<file>.ftflow-new` 进 pending 清单；落盘走
    `edits.apply_regeneration`（一批一验一提交，含 project.yaml 本身）。
    """
    project_dir = _require_project_dir(root, project)
    if not isinstance(patch, Mapping) or not patch:
        raise FtwError("spec_field 需要 非空 patch（如 {'training': {...}}）", code=EXIT_CONFIG)
    old_project, errors = load_project(project_dir / "project.yaml")
    if errors:
        raise FtwError(
            f"工程 Spec 校验不过：{errors[0]}", code=EXIT_CONFIG, hint="先 ftflow validate <name>"
        )
    raw = yaml.safe_load((project_dir / "project.yaml").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise FtwError("project.yaml 顶层必须是映射", code=EXIT_CONFIG)
    _deep_merge(raw, patch)
    spec_errors = validate_mapping(raw)
    if spec_errors:
        raise FtwError(
            f"改动落不进 Spec：{spec_errors[0].message}",
            code=EXIT_CONFIG,
            hint=f"位置 {spec_errors[0].loc}",
        )
    new_project = Project.model_validate(raw)
    rendered = render_files(new_project)
    classify = edits.classify_files(project_dir, old_project)
    overwrite: dict[str, str] = {
        "project.yaml": yaml.safe_dump(raw, allow_unicode=True, sort_keys=False)
    }
    pending: list[str] = []
    for relative, fresh in rendered.items():
        path = project_dir / relative
        current = path.read_text(encoding="utf-8") if path.is_file() else None
        if current == fresh:
            continue
        if classify.get(relative) in edits.HAND_EDITED_STATES:
            new_path = project_dir / f"{relative}{FTFLOW_NEW_SUFFIX}"
            new_path.parent.mkdir(parents=True, exist_ok=True)
            new_path.write_text(fresh, encoding="utf-8")
            pending.append(relative)
            continue
        overwrite[relative] = fresh
    result = edits.apply_regeneration(
        root,
        project,
        overwrite,
        source=source,
        actor=actor,
        reason="spec_field（对话改参数）",
    )
    return {**result, "pending": sorted(pending), "spec": dict(patch)}


# --- 落盘（code.apply 的核心） --------------------------------------------------


def apply_proposal(
    root: Path,
    project: str,
    proposal_id: str,
    *,
    actor: str = "human",
    source: str | EditSource = EditSource.AGENT,
) -> dict[str, Any]:
    """提案落盘（code.apply 核心，09 §4 签名 {applied, verify, rolled_back}）。

    经 edits.apply_regeneration(action="apply", update_baseline=False) 实现单锁、
    单验、单提交与原子回滚（REQ-EDIT-003）：多文件任一处 verify 失败整批回滚，
    不留半改 git commit。预检不过（preflight_failed）的提案拒绝落盘（REQ-EDIT-002）。
    """
    payload = load_proposal(root, project, proposal_id)
    if payload.get("status") == STATUS_PREFLIGHT_FAILED:
        raise FtwError(
            f"提案 {proposal_id} 预检未过，不能落盘",
            code=EXIT_CONFIG,
            hint="看提案 yaml 的 preflight.issues；修好内容后重新 propose",
        )
    contents = payload.get("contents")
    if not isinstance(contents, Mapping) or not all(
        isinstance(value, str) for value in contents.values()
    ):
        raise FtwError(
            f"提案 {proposal_id} 的 contents 形状不对（应为 文件→内容 映射）",
            code=EXIT_CONFIG,
            hint="重新 propose 生成提案",
        )
    project_dir = _require_project_dir(root, project)
    normalized_contents: dict[str, str] = {}
    pre_states: dict[str, str | None] = {}
    for raw_relative in sorted(contents):
        # propose 时校验过 is_allowed，但提案文件在 agent/ 下、确认前可能被改过：
        # 落盘前必须按当前内容复检一遍（TOCTOU），不能信提案元数据。
        relative = edits.check_target(raw_relative)
        if not is_allowed(relative):
            raise FtwError(
                f"提案 {proposal_id} 含不允许改的文件：{relative}",
                code=EXIT_CONFIG,
                hint="重新 propose，或把改动放到允许的工程文件上",
            )
        safe_path = edits.resolve_inside(project_dir, relative)
        pre_states[relative] = (
            safe_path.read_text(encoding="utf-8") if safe_path.is_file() else None
        )
        normalized_contents[relative] = str(contents[raw_relative])
    result = edits.apply_regeneration(
        root,
        project,
        normalized_contents,
        source=source,
        actor=actor,
        reason=f"code.apply（{proposal_id}）",
        edit_id=proposal_id,
        action="apply",
        update_baseline=False,
    )
    if result["verify_passed"] is None:
        raise FtwError(
            f"提案 {proposal_id} 的内容与现状一致，没有可落盘的改动",
            code=EXIT_CONFIG,
            hint="重新生成提案（附具体改动），不要批准空提案",
        )
    verify_ok = bool(result["verify_passed"])
    if not verify_ok:
        edits.revert_edits(
            root,
            project,
            pre_states,
            actor=actor,
            reason=f"code.apply 整体回滚（{proposal_id} verify 未过，REQ-EDIT-003）",
        )
        return {"applied": [], "verify": {"ok": False}, "rolled_back": True}
    applied = [
        {
            "path": relative,
            "action": "modify" if pre_states[relative] is not None else "create",
        }
        for relative in result["written"]
    ]
    return {"applied": applied, "verify": {"ok": True}, "rolled_back": False}
