"""改动登记与文件状态（ADR-0017 / 04-codegen §2）。

统一模型：
- 基线 `<workspace>/agent/edits/<name>/baseline.json`：文件 → 生成/再生成当时的
  sha256。没有它，「手改过的内容」在 Spec 再变之后就无从重建，三方对比也没有 base。
- 文件状态 `FileState` 五分类：`classify_files` 纯计算（磁盘 hash vs 基线 vs
  `render_files` 重渲染），不写盘。
- 统一落盘入口 `apply_edit`：agent/gui/ide 三种来源都走这一条路径（R3：agent
  不自己写盘）。流程＝写前 `vcs.save()` 留底 → 写入 → `verify_project` → 成功
  `vcs.commit_files` + 审计行；失败回滚该文件（内存留底单文件写回，不用
  restore_from_tag——那会恢复整棵工作树，卷入本次改动之外的状态）。
- 审计行 `agent/edits/<name>.jsonl`，verify 报告 `agent/edits/<name>/verify/<edit_id>.json`；
  都在 workspace 的 `agent/`，不入生成工程（ADR-0004）。

多文件再生成（spec_field、drift resolve）不逐文件走 `apply_edit`：中间态可能
verify 不过、N 次 G5 成本不可接受——`apply_regeneration` 一批一验一提交，
逐文件审计行共享同一 edit_id（ADR-0017 §4）。

并发（00-overview 开放问题 #16 裁决：复用 locks）：per-project flock，资源
`edit:<name>`，同工程并发落盘第二方退 17。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from ftflow.core import locks, vcs, workspace
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.generator import render_files
from ftflow.core.spec import Project, load_project
from ftflow.core.verify import Issue, split_notes, verify_project
from ftflow.core.workspace import PROJECT_NAME_PATTERN, agent_home


class EditSource(StrEnum):
    """改动来源三分类（04-codegen §2）。

    ide 是拉取式感知（record_external_changes），不做文件系统 watch——单人场景
    watch 是过度设计；三种来源都收敛到 apply_edit 一条落盘路径（R3）。
    """

    AGENT = "agent"
    GUI = "gui"
    IDE = "ide"


EDIT_SOURCES: frozenset[str] = frozenset(item.value for item in EditSource)

# 再生成 CLI 写的暂存 diff 后缀：是平台产物不是用户文件，分类与外部登记都跳过。
FTFLOW_NEW_SUFFIX = ".ftflow-new"

# 禁改清单（04-codegen §3 / ADR-0017）：落盘入口硬拦，退明确错误码。
# ftflow.lock 归生成器独占；datasets/processed+validated 是不可变版本；
# experiments/artifacts/reports 是运行产物。前缀按相对工程根的 posix 路径匹配。
FORBIDDEN_FILES: tuple[str, ...] = (
    "ftflow.lock",
    ".git/",
    "datasets/processed/",
    "datasets/validated/",
    "experiments/",
    "artifacts/",
    "reports/",
)


class FileState(StrEnum):
    """文件状态五分类（04-codegen §2）。"""

    GENERATED_CLEAN = "generated_clean"
    GENERATED_MODIFIED = "generated_modified"
    SPEC_AHEAD = "spec_ahead"
    DIVERGED = "diverged"
    USER_ADDED = "user_added"


# 手改过的状态：再生成与 spec_field 都不得直接覆盖（REQ-EDIT-001）。
HAND_EDITED_STATES: frozenset[FileState] = frozenset(
    {FileState.GENERATED_MODIFIED, FileState.DIVERGED}
)


@dataclass(frozen=True)
class EditResult:
    """一次落盘的回执：applied=False 时 verify_passed 为 None（未验证）。"""

    edit_id: str
    file: str
    applied: bool
    verify_passed: bool | None
    rolled_back: bool
    commit: str
    verify_report: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "edit_id": self.edit_id,
            "file": self.file,
            "applied": self.applied,
            "verify_passed": self.verify_passed,
            "rolled_back": self.rolled_back,
            "commit": self.commit,
            "verify_report": self.verify_report,
        }


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256_text(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def is_forbidden(file: str) -> bool:
    """相对路径是否命中禁改清单（精确名或目录前缀，大小写不敏感）。

    APFS 默认大小写不敏感：`Datasets/Processed/x` 与清单里的
    `datasets/processed/` 是同一个目录，只做逐字比对会被绕过。
    """
    text = Path(file).as_posix().casefold()
    return any(
        text == item.casefold() or text.startswith(item.casefold())
        for item in FORBIDDEN_FILES
    )


def _normalize_relative(file: str) -> str:
    """文件路径必须相对工程根且不得越界（AGENTS §2.4 #4）。"""
    text = file.strip()
    if not text:
        raise FtwError("文件路径不能为空", code=EXIT_CONFIG)
    candidate = Path(text)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise FtwError(
            f"文件路径必须相对工程根且不得越界：{file}",
            code=EXIT_CONFIG,
            hint="路径穿越按信任边界规则直接拒绝",
        )
    return candidate.as_posix()


def resolve_inside(project_dir: Path, file: str) -> Path:
    """把工程内相对路径解析成可安全读写的绝对路径（AGENTS §2.4 #4）。

    词法校验拦不住符号链接：工程里放一个 `notes -> ~/.ssh/id_rsa` 的链，
    `write_text` 会跟着写出去。这里逐段拒绝符号链接，并用 resolve 后再做
    一次工程根归属校验；返回解析后的路径，调用方直接读写它。
    """
    relative = _normalize_relative(file)
    if project_dir.is_symlink():
        raise FtwError(
            f"工程目录是符号链接，拒绝写入：{project_dir}",
            code=EXIT_CONFIG,
            hint="工程目录必须是真实目录",
        )
    base = project_dir.resolve()
    current = base
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            raise FtwError(
                f"文件路径含符号链接，拒绝访问：{file}",
                code=EXIT_CONFIG,
                hint="工程内路径不得经过符号链接（防止读写工程外文件）",
            )
    target = (base / relative).resolve()
    if target != base and not target.is_relative_to(base):
        raise FtwError(
            f"文件路径解析后越出工程根：{file}",
            code=EXIT_CONFIG,
            hint="符号链接或路径拼接解析后必须仍在工程目录内",
        )
    return target


def _validate_source(source: str | EditSource) -> str:
    value = source.value if isinstance(source, EditSource) else str(source)
    if value not in EDIT_SOURCES:
        raise FtwError(
            f"改动来源不合法：{value}",
            code=EXIT_CONFIG,
            hint=f"EditSource 只收：{'、'.join(sorted(EDIT_SOURCES))}",
        )
    return value


def edits_home(project_dir: Path) -> Path:
    """单工程的改动登记目录：<workspace>/agent/edits/<name>/（ADR-0004：不进生成工程）。"""
    return agent_home(project_dir) / "edits" / project_dir.name


def baseline_path(project_dir: Path) -> Path:
    return edits_home(project_dir) / "baseline.json"


def audit_path(project_dir: Path) -> Path:
    """改动审计行：<workspace>/agent/edits/<name>.jsonl，只增不删。"""
    return agent_home(project_dir) / "edits" / f"{project_dir.name}.jsonl"


# --- 基线 ----------------------------------------------------------------------


def _read_baseline(project_dir: Path) -> dict[str, Any]:
    path = baseline_path(project_dir)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def baseline_read(project_dir: Path) -> dict[str, str]:
    """基线映射（文件 → sha256）；基线缺失或损坏返回空表（分类按保守口径兜底）。"""
    files = _read_baseline(project_dir).get("files")
    if not isinstance(files, dict):
        return {}
    return {str(key): str(value) for key, value in files.items()}


def baseline_init(project_dir: Path) -> Path:
    """生成/再生成时记录基线：可渲染集内、磁盘在场的文件 → 当前 sha256。

    generator 调用点（generate_files / regenerate resolve）接线归下一批；
    本批提供函数与单测。Spec 校验不过直接报错——基线跟着 Spec 走，不猜。
    """
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        raise FtwError(
            f"工程 Spec 校验不过：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先 ftflow validate <name> 修好 Spec 再记基线",
        )
    entries: dict[str, str] = {}
    for relative in render_files(project):
        path = project_dir / relative
        if not path.is_file():
            continue
        entries[relative] = _sha256_text(path.read_text(encoding="utf-8"))
    path = baseline_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"generated_at": _now(), "files": entries}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    return path


def baseline_update(project_dir: Path, entries: Mapping[str, str]) -> None:
    """合并更新基线条目（apply_edit / apply_regeneration 成功后调用）。"""
    payload = _read_baseline(project_dir)
    files = payload.get("files")
    if not isinstance(files, dict):
        files = {}
    files.update(entries)
    payload["files"] = files
    payload.setdefault("generated_at", _now())
    path = baseline_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# --- 文件状态分类 --------------------------------------------------------------


def classify_files(project_dir: Path, project: Project) -> dict[str, FileState]:
    """磁盘上每个文件的状态（纯计算，不写盘）。

    口径：磁盘==渲染 → generated_clean（内容已收敛，无手改差异可保）；
    磁盘==基线≠渲染 → spec_ahead；两者都不同 → diverged；磁盘≠基线且渲染==基线
    → generated_modified。基线缺失时保守处理：磁盘≠渲染一律按手改（宁可误报，
    不静默覆盖，REQ-EDIT-001）。可渲染集之外的在场文件 → user_added（永不触碰）。
    """
    rendered = render_files(project)
    rendered_hash = {relative: _sha256_text(body) for relative, body in rendered.items()}
    baseline = baseline_read(project_dir)
    states: dict[str, FileState] = {}
    for path in sorted(project_dir.rglob("*")):
        if not path.is_file() or ".git" in path.parts:
            continue
        relative = path.relative_to(project_dir).as_posix()
        if relative.endswith(FTFLOW_NEW_SUFFIX):
            continue  # 再生成暂存 diff 是平台产物，不进分类
        if relative not in rendered_hash:
            states[relative] = FileState.USER_ADDED
            continue
        try:
            disk_hash = _sha256_text(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            states[relative] = FileState.GENERATED_MODIFIED  # 读不了按手改保守处理
            continue
        base_hash = baseline.get(relative)
        render_hash = rendered_hash[relative]
        if disk_hash == render_hash:
            states[relative] = FileState.GENERATED_CLEAN
        elif base_hash is None:
            states[relative] = FileState.GENERATED_MODIFIED
        elif disk_hash == base_hash:
            states[relative] = (
                FileState.SPEC_AHEAD if render_hash != base_hash else FileState.GENERATED_CLEAN
            )
        else:
            states[relative] = (
                FileState.DIVERGED if render_hash != base_hash else FileState.GENERATED_MODIFIED
            )
    return states


# --- 审计与报告 ----------------------------------------------------------------


def _append_audit(project_dir: Path, record: Mapping[str, Any]) -> None:
    path = audit_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")


def _write_verify_report(project_dir: Path, edit_id: str, issues: list[Issue]) -> str:
    """verify 报告落盘，返回相对 workspace 的路径（供审计行与对话引用）。"""
    errors, _notes = split_notes(issues)
    path = edits_home(project_dir) / "verify" / f"{edit_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "edit_id": edit_id,
                "verify_passed": not errors,
                "applied_at": _now(),
                "issues": [
                    {"check": issue.check, "message": issue.message, "level": issue.level}
                    for issue in issues
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return path.relative_to(workspace.workspace_root(project_dir)).as_posix()


def _next_edit_id(seed: str) -> str:
    """edit_id：内容 + 纳秒时间寻址，保证同内容多次编辑不撞报告文件名（只增不删）。"""
    nonce = f"{seed}\n{datetime.now().astimezone().isoformat()}"
    return f"edit-{hashlib.sha256(nonce.encode('utf-8')).hexdigest()[:12]}"


# --- 写入与回滚原语 ------------------------------------------------------------


def _write_file(project_dir: Path, file: str, content: str) -> None:
    path = resolve_inside(project_dir, file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if file.endswith(".sh"):
        path.chmod(0o755)  # 与 generate_files 同口径


def _revert_file(project_dir: Path, file: str, old: str | None) -> None:
    """回滚单文件到改动前内容；old=None 表示文件原本不存在（删除）。"""
    path = resolve_inside(project_dir, file)
    if old is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(old, encoding="utf-8")


def _read_current(project_dir: Path, file: str) -> str | None:
    path = resolve_inside(project_dir, file)
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise FtwError(
            f"读不到改动前的文件内容：{file}", code=EXIT_CONFIG, hint="非文本文件不能走 apply_edit"
        ) from exc


def _require_project_dir(root: Path, project_name: str) -> Path:
    if not PROJECT_NAME_PATTERN.fullmatch(project_name):
        raise FtwError(f"工程名非法：{project_name}", code=EXIT_CONFIG)
    project_dir = root / "projects" / project_name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(
            f"工程不存在或没有 project.yaml：{project_name}",
            hint="先 ftflow new 或经会话生成工程",
        )
    return project_dir


def check_target(file: str) -> str:
    relative = _normalize_relative(file)
    if is_forbidden(relative):
        raise FtwError(
            f"禁改文件：{relative}",
            code=EXIT_CONFIG,
            hint="FORBIDDEN_FILES（ADR-0017）：" + "、".join(FORBIDDEN_FILES),
        )
    return relative


# --- 统一落盘入口 --------------------------------------------------------------


def apply_edit(
    root: Path,
    project_name: str,
    file: str,
    new_content: str,
    *,
    source: str | EditSource,
    actor: str,
    edit_id: str | None = None,
) -> EditResult:
    """单文件落盘的唯一入口（R3：agent 不自己写盘）。

    禁改清单硬拦 → per-project flock（资源 edit:<name>，并发第二方退 17）→
    vcs.save 留底 → 写入 → verify_project → 成功 commit + 审计；失败回滚该文件
    + 审计 verify_passed=false。内容与现状一致时是 no-op，不写不验不提交。

    基线不随 apply_edit 刷新（ADR-0017 §1）：对话改码的内容同样视为手改
    （不再等于生成产物，回 generated_modified 受 spec_wins 确认保护）；基线只在
    生成/再生成（apply_regeneration / baseline_init）时刷新。
    """
    source_value = _validate_source(source)
    with locks.acquire(root, (f"edit:{project_name}",)):
        project_dir = _require_project_dir(root, project_name)
        relative = check_target(file)
        current = _read_current(project_dir, relative)
        edit_id_value = edit_id or _next_edit_id(f"{project_name}:{relative}:{new_content}")
        if current == new_content:
            return EditResult(
                edit_id=edit_id_value, file=relative, applied=False, verify_passed=None,
                rolled_back=False, commit="", verify_report=None,
            )
        # 写前留底：把现场（含其他未提交手改）先落一个提交，回滚才有 base。
        vcs.save(project_dir, "chore: apply_edit 前留底（ADR-0017）")
        written = False
        report: str | None = None
        try:
            _write_file(project_dir, relative, new_content)
            written = True
            issues = verify_project(project_dir)
            errors, _notes = split_notes(issues)
            report = _write_verify_report(project_dir, edit_id_value, issues)
        except BaseException as exc:
            # 写入后任何一步炸掉都不能把半成品留在盘上：先回滚，再记一条失败审计。
            # 审计本身失败也不能盖掉原始异常（否则调用方看到的是审计错误）。
            if written:
                with contextlib.suppress(OSError):
                    _revert_file(project_dir, relative, current)
            with contextlib.suppress(OSError):
                _append_audit(
                    project_dir,
                    {
                        "edit_id": edit_id_value,
                        "source": source_value,
                        "actor": actor,
                        "file": relative,
                        "diff_sha256": _sha256_text(new_content),
                        "verify_passed": False,
                        "applied_at": _now(),
                        "action": "apply",
                        "verify_report": report,
                        "commit": "",
                        "error": str(exc),
                    },
                )
            raise
        audit: dict[str, Any] = {
            "edit_id": edit_id_value,
            "source": source_value,
            "actor": actor,
            "file": relative,
            "diff_sha256": _sha256_text(new_content),
            "verify_passed": not errors,
            "applied_at": _now(),
            "action": "apply",
            "verify_report": report,
        }
        if not errors:
            commit = vcs.commit_files(
                project_dir, [relative], f"feat: edit {relative}（source={source_value}）"
            )
            audit["commit"] = commit
            _append_audit(project_dir, audit)
            return EditResult(
                edit_id=edit_id_value, file=relative, applied=True, verify_passed=True,
                rolled_back=False, commit=commit, verify_report=report,
            )
        _revert_file(project_dir, relative, current)
        audit["commit"] = ""
        _append_audit(project_dir, audit)
        return EditResult(
            edit_id=edit_id_value, file=relative, applied=False, verify_passed=False,
            rolled_back=True, commit="", verify_report=report,
        )


def apply_regeneration(
    root: Path,
    project_name: str,
    files: Mapping[str, str],
    *,
    source: str | EditSource,
    actor: str,
    reason: str,
    edit_id: str | None = None,
    lock_held: bool = False,
) -> dict[str, Any]:
    """多文件再生成落盘：一批一验一提交（ADR-0017 §4）。

    spec_field 与 drift resolve 共用：一个批次一次留底 → 一次写入 → 一次
    verify → 一次 commit，逐文件审计行共享同一 edit_id；verify 失败整批回滚。
    lock_held=True 表示调用方已持有同一把 edit:<name> 锁（generator.resolve_regeneration
    的全流程锁），此时跳过内层取锁：flock 对同进程第二个 fd 会直接拒绝（errno 35）。
    """
    source_value = _validate_source(source)
    normalized = {check_target(name): content for name, content in files.items()}
    guard: contextlib.AbstractContextManager[Any] = (
        contextlib.nullcontext()
        if lock_held
        else locks.acquire(root, (f"edit:{project_name}",))
    )
    with guard:
        project_dir = _require_project_dir(root, project_name)
        edit_id_value = edit_id or _next_edit_id(f"{project_name}:regen:{sorted(normalized)}")
        changed = {
            relative: content
            for relative, content in normalized.items()
            if _read_current(project_dir, relative) != content
        }
        base: dict[str, Any] = {
            "edit_id": edit_id_value,
            "source": source_value,
            "actor": actor,
            "reason": reason,
            "verify_report": None,
        }
        if not changed:
            return {
                **base,
                "written": [],
                "verify_passed": None,
                "commit": "",
                "rolled_back": False,
            }
        vcs.save(project_dir, "chore: apply_regeneration 前留底（ADR-0017）")
        # 写入前先留底每个文件的原内容（回滚依据；写入后再读就是新内容了）。
        pre_states = {
            relative: _read_current(project_dir, relative) for relative in changed
        }
        written: list[str] = []
        try:
            for relative, content in changed.items():
                _write_file(project_dir, relative, content)
                written.append(relative)
            issues = verify_project(project_dir)
            errors, _notes = split_notes(issues)
            report = _write_verify_report(project_dir, edit_id_value, issues)
        except BaseException as exc:
            for relative in written:
                with contextlib.suppress(OSError):
                    _revert_file(project_dir, relative, pre_states[relative])
            with contextlib.suppress(OSError):
                for relative, content in changed.items():
                    _append_audit(
                        project_dir,
                        {
                            **base,
                            "file": relative,
                            "diff_sha256": _sha256_text(content),
                            "verify_passed": False,
                            "commit": "",
                            "action": "regenerate",
                            "applied_at": _now(),
                            "error": str(exc),
                        },
                    )
            raise
        base["verify_report"] = report
        if not errors:
            commit = vcs.commit_files(
                project_dir, sorted(changed), f"feat: regenerate（{reason}）"
            )
            baseline_update(
                project_dir,
                {relative: _sha256_text(content) for relative, content in changed.items()},
            )
            for relative, content in changed.items():
                _append_audit(
                    project_dir,
                    {
                        **base,
                        "file": relative,
                        "diff_sha256": _sha256_text(content),
                        "verify_passed": True,
                        "commit": commit,
                        "action": "regenerate",
                        "applied_at": _now(),
                    },
                )
            return {
                **base,
                "written": sorted(changed),
                "verify_passed": True,
                "commit": commit,
                "rolled_back": False,
            }
        for relative, old in pre_states.items():
            _revert_file(project_dir, relative, old)
        for relative, content in changed.items():
            _append_audit(
                project_dir,
                {
                    **base,
                    "file": relative,
                    "diff_sha256": _sha256_text(content),
                    "verify_passed": False,
                    "commit": "",
                    "action": "regenerate",
                    "applied_at": _now(),
                },
            )
        return {
            **base,
            "written": [],
            "verify_passed": False,
            "commit": "",
            "rolled_back": True,
        }


def revert_edits(
    root: Path,
    project_name: str,
    entries: Mapping[str, str | None],
    *,
    actor: str,
    reason: str,
) -> list[str]:
    """把一批文件恢复到改动前内容（code.apply 整体回滚用）。

    不复跑 verify：恢复的是已验证过的历史状态；逐文件写审计行 action=revert
    （verify_passed=null，恢复动作本身没有新的可验证产物）。entries 值 None
    表示该文件在提案前不存在（删除）。
    """
    with locks.acquire(root, (f"edit:{project_name}",)):
        project_dir = _require_project_dir(root, project_name)
        edit_id_value = _next_edit_id(f"{project_name}:revert:{sorted(entries)}")
        restored: list[str] = []
        for name in sorted(entries):
            relative = check_target(name)
            old = entries[name]
            _revert_file(project_dir, relative, None if old is None else str(old))
            restored.append(relative)
            _append_audit(
                project_dir,
                {
                    "edit_id": edit_id_value,
                    "source": EditSource.AGENT.value,
                    "actor": actor,
                    "file": relative,
                    "diff_sha256": _sha256_text(old) if old is not None else "",
                    "verify_passed": None,
                    "applied_at": _now(),
                    "action": "revert",
                    "reason": reason,
                },
            )
        return restored


def record_external_changes(
    project_dir: Path, *, source: str | EditSource = EditSource.IDE, actor: str = "human"
) -> list[dict[str, Any]]:
    """拉取式感知外部改动（04-codegen §2）：pending_changes + 基线比对补登记。

    手改不做 verify（verify_passed=null：改动未经验证），只登记进审计，让
    改动日志反映全部来源；同一内容重复登记会去重（以既有审计行为准）。
    """
    source_value = _validate_source(source)
    baseline = baseline_read(project_dir)
    recorded: set[tuple[str, str]] = set()
    if audit_path(project_dir).is_file():
        for line in audit_path(project_dir).read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(row.get("action", "")).startswith("external"):
                recorded.add((str(row.get("file")), str(row.get("diff_sha256"))))
    records: list[dict[str, Any]] = []
    for item in vcs.pending_changes(project_dir):
        status, _, path_text = item.partition(" ")
        if " -> " in path_text:
            path_text = path_text.split(" -> ", 1)[1]  # 重命名只登记新路径
        path_text = path_text.strip()
        if not path_text or path_text.endswith(FTFLOW_NEW_SUFFIX):
            continue
        path = project_dir / path_text
        exists = path.is_file()
        if exists:
            digest = _sha256_bytes(path.read_bytes())
        else:
            digest = ""  # 删除：内容已不在场
        key = (path_text, digest)
        if key in recorded:
            continue
        recorded.add(key)
        action = (
            "external_deleted"
            if not exists
            else ("external_added" if status in {"??", "A"} else "external_modified")
        )
        record = {
            "edit_id": f"ext-{(digest or 'deleted')[:12]}",
            "source": source_value,
            "actor": actor,
            "file": path_text,
            "diff_sha256": digest,
            "verify_passed": None,
            "applied_at": _now(),
            "action": action,
            "baseline_sha256": baseline.get(path_text, ""),
        }
        _append_audit(project_dir, record)
        records.append(record)
    return records
