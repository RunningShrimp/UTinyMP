"""Spec ↔ 生成物漂移检测与处置（ADR-0017 / 04-codegen §5）。

方法：读磁盘上的 train/recipe.yaml / recipes/llamafactory_sft.yaml /
pipelines/data_pipeline.yaml / distill/teacher.yaml，逐 key 与
`render_files(spec)` 渲染结果比对，输出字段级漂移清单（Spec JSON Pointer +
生成物键 + 双方值）。缺失的生成物文件不算漂移（那是 verify G4 的错误，不在这里
重复报）。触发时机（打开代码页 / drift 查询 / 训练前预检）归接线批，本模块只提供
纯检测与两个 resolve 核心函数；路由层（API/CLI）下一批接。

resolve 两动作：
- `resolve_code_wins`：解析手改值回写 project.yaml 对应字段（mapped 直拷键 +
  recipe_method 逆变换 + pipeline steps + teacher 五字段）→ 按 Spec 再生成覆盖
  ——手改内容无损迁移进 Spec；迁移不了的键（如 teacher.timeout_s，Spec 无对应
  字段）如实列 unmigrated，不猜。
- `resolve_spec_wins`：按 Spec 再生成（手改丢弃）：涉及手改文件必须
  confirmed=True 否则退 6（丢弃手改属破坏性，R4 精神），丢弃清单进审计与返回值。

落盘走 `edits.apply_regeneration`（一批一验一提交，ADR-0017 §4）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import edits, ports, workspace
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONFIG, FtwError
from ftflow.core.generator import (
    PIPELINE_PATH,
    SPEC_PARAM_MAP,
    TEACHER_PATH,
    TRAIN_RECIPE_PATH,
    plan_regeneration,
    recipe_method,
    render_files,
)
from ftflow.core.spec import Project, load_project, validate_mapping

# teacher.yaml 里与 Spec 字段一一对应的键；timeout_s 是生成器常量
# （DEFAULT_TEACHER_TIMEOUT_S），Spec 没有对应字段，code_wins 迁移不了。
TEACHER_MAPPABLE_KEYS: tuple[str, ...] = ("provider", "model", "base_url", "api_key_env")

# recipe_method 的逆变换：finetuning_type(+quantization_bit) → Spec method。
# 生成配方与按 --method 覆盖共用 recipe_method，回写用这条逆映射，别写第二张表。
_METHOD_FROM_RECIPE: dict[tuple[str, int | None], str] = {
    ("full", None): "full",
    ("lora", None): "lora",
    ("lora", 4): "qlora",
}

# ADR-0026：增量检测的 10 个配方键（只检测不自动回写 Spec，避免互斥/耦合键产生矛盾）。
EXTENDED_RECIPE_KEYS: tuple[tuple[str, str], ...] = (
    ("/training/steps/0/lora/rank", "lora_rank"),
    ("/training/steps/0/lora/alpha", "lora_alpha"),
    ("/training/steps/0/lora/target_modules", "lora_target"),
    ("/training/steps/0/precision", "bf16"),
    ("/training/steps/0/precision", "fp16"),
    ("/training/efficiency/liger", "enable_liger_kernel"),
    ("/training/efficiency/flash_attn", "flash_attn"),
    ("/training/efficiency/packing", "packing"),
    ("/training/efficiency/packing", "neat_packing"),
    ("/training/efficiency/offload_optimizer", "optim"),
)
_DETECT_ONLY_KEYS: frozenset[str] = frozenset(key for _ptr, key in EXTENDED_RECIPE_KEYS)


@dataclass(frozen=True)
class DriftEntry:
    """一条字段级漂移：生成物文件 + Spec 指针 + 生成物键 + 双方值。

    双 recipe 同源键两处同报（#15 裁决：不收敛）——同一 pointer 会出两条
    entry，file 不同。
    """

    file: str
    pointer: str
    key: str
    spec_value: Any
    code_value: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "pointer": self.pointer,
            "key": self.key,
            "spec_value": self.spec_value,
            "code_value": self.code_value,
        }


@dataclass(frozen=True)
class DriftReport:
    drifts: tuple[DriftEntry, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.drifts)

    def to_dict(self) -> dict[str, Any]:
        return {"count": len(self.drifts), "drifts": [entry.to_dict() for entry in self.drifts]}


def _load_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None  # 读不了/解析不了不算漂移：损坏由 verify 报


def _load_spec(project_dir: Path) -> Project:
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        raise FtwError(
            f"工程 Spec 校验不过：{errors[0]}",
            code=EXIT_CONFIG,
            hint="先 ftflow validate <name>；Spec 不合法时漂移检测 fail-closed",
        )
    return project


# --- 检测 ----------------------------------------------------------------------


def detect_drift(project_dir: Path) -> DriftReport:
    """读磁盘生成物 ×2/pipeline/teacher，与当前 Spec 渲染逐 key 比对（只读）。"""
    project = _load_spec(project_dir)
    rendered = render_files(project)
    drifts: list[DriftEntry] = []
    drifts += _recipe_drift(project_dir, rendered, project)
    drifts += _pipeline_drift(project_dir, rendered)
    drifts += _teacher_drift(project_dir, rendered)
    return DriftReport(drifts=tuple(drifts))


def _values_differ(left: Any, right: Any) -> bool:
    return bool(left != right or isinstance(left, bool) != isinstance(right, bool))


def _recipe_drift(
    project_dir: Path, rendered: dict[str, str], project: Project
) -> list[DriftEntry]:
    drifts: list[DriftEntry] = []
    step = project.training.steps[0]
    finetuning_type, quantization_bit = recipe_method(step.method)
    derived = {
        "finetuning_type": finetuning_type,
        "quantization_bit": quantization_bit,
    }
    for relative in ports.active_recipe_relpaths(step.backend):
        disk = _load_yaml(project_dir / relative)
        fresh = _load_yaml_from_text(rendered.get(relative, ""))
        if not isinstance(disk, dict) or not isinstance(fresh, dict):
            continue  # 缺文件/坏文件归 verify 管
        for pointer, key in SPEC_PARAM_MAP.items():
            spec_value, code_value = fresh.get(key), disk.get(key)
            if _values_differ(spec_value, code_value):
                drifts.append(DriftEntry(relative, pointer, key, spec_value, code_value))
        for key, spec_value in derived.items():
            if key not in fresh and key not in disk:
                continue
            code_value = disk.get(key)
            if _values_differ(spec_value, code_value):
                drifts.append(
                    DriftEntry(relative, "/training/steps/0/method", key, spec_value, code_value)
                )
        for pointer, key in EXTENDED_RECIPE_KEYS:
            spec_value, code_value = fresh.get(key), disk.get(key)
            if _values_differ(spec_value, code_value):
                drifts.append(DriftEntry(relative, pointer, key, spec_value, code_value))
    return drifts


def _load_yaml_from_text(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return None


def _pipeline_drift(project_dir: Path, rendered: dict[str, str]) -> list[DriftEntry]:
    relative = PIPELINE_PATH
    disk = _load_yaml(project_dir / relative)
    fresh = _load_yaml_from_text(rendered.get(relative, ""))
    if not isinstance(disk, dict) or not isinstance(fresh, dict):
        return []
    disk_steps = disk.get("steps")
    fresh_steps = fresh.get("steps")
    if not isinstance(disk_steps, list) or not isinstance(fresh_steps, list):
        if disk_steps != fresh_steps:
            return [DriftEntry(relative, "/data/pipeline", "steps", fresh_steps, disk_steps)]
        return []
    drifts: list[DriftEntry] = []
    if len(disk_steps) != len(fresh_steps):
        drifts.append(
            DriftEntry(
                relative, "/data/pipeline", "steps.length",
                len(fresh_steps), len(disk_steps),
            )
        )
    for index, (fresh_step, disk_step) in enumerate(
        zip(fresh_steps, disk_steps, strict=False)
    ):
        fresh_step = fresh_step if isinstance(fresh_step, dict) else {}
        disk_step = disk_step if isinstance(disk_step, dict) else {}
        if fresh_step.get("id") != disk_step.get("id"):
            drifts.append(
                DriftEntry(relative, f"/data/pipeline/{index}/id", "id",
                           fresh_step.get("id"), disk_step.get("id"))
            )
        fresh_params = fresh_step.get("with") or {}
        disk_params = disk_step.get("with") or {}
        if not isinstance(fresh_params, dict):
            fresh_params = {}
        if not isinstance(disk_params, dict):
            disk_params = {}
        for key in sorted(set(fresh_params) | set(disk_params)):
            if fresh_params.get(key) != disk_params.get(key):
                drifts.append(
                    DriftEntry(
                        relative,
                        f"/data/pipeline/{index}/with/{key}",
                        f"steps[{index}].with.{key}",
                        fresh_params.get(key),
                        disk_params.get(key),
                    )
                )
    return drifts


def _teacher_drift(project_dir: Path, rendered: dict[str, str]) -> list[DriftEntry]:
    relative = TEACHER_PATH
    disk = _load_yaml(project_dir / relative)
    fresh = _load_yaml_from_text(rendered.get(relative, ""))
    if not isinstance(disk, dict) or not isinstance(fresh, dict):
        return []
    drifts: list[DriftEntry] = []
    for key in (*TEACHER_MAPPABLE_KEYS, "timeout_s"):
        spec_value = fresh.get(key)
        code_value = disk.get(key)
        if spec_value != code_value:
            drifts.append(
                DriftEntry(relative, f"/distill/teacher/{key}", key, spec_value, code_value)
            )
    fresh_params = fresh.get("params") or {}
    disk_params = disk.get("params") or {}
    if not isinstance(fresh_params, dict):
        fresh_params = {}
    if not isinstance(disk_params, dict):
        disk_params = {}
    for key in sorted(set(fresh_params) | set(disk_params)):
        if fresh_params.get(key) != disk_params.get(key):
            drifts.append(
                DriftEntry(
                    relative,
                    f"/distill/teacher/params/{key}",
                    f"params.{key}",
                    fresh_params.get(key),
                    disk_params.get(key),
                )
            )
    return drifts


# --- resolve：核心函数（路由层归下一批） ----------------------------------------


def _set_pointer(raw: dict[str, Any], pointer: str, value: Any) -> None:
    """在 raw 映射里按 JSON Pointer 设值（保留兄弟键；patch_spec 只深一层，不够用）。

    中间节点是 list（如 /training/steps/0/...）按下标穿过，不能被替换。
    """
    parts = [part for part in pointer.split("/") if part]
    node: Any = raw
    for part in parts[:-1]:
        if isinstance(node, list):
            node = node[int(part)]
            continue
        child = node.get(part)
        if not isinstance(child, (dict, list)):
            child = {}
            node[part] = child
        node = child
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def resolve_code_wins(project_dir: Path, *, actor: str = "human") -> dict[str, Any]:
    """手改值回写 Spec（code_wins）：解析漂移 → 改 project.yaml → 按新 Spec 再生成。

    手改内容无损迁移进 Spec 后文件回到 generated_clean；迁移不了的键列
    unmigrated（如 teacher.timeout_s），它们仍按 Spec 渲染覆盖（行为等同
    spec_wins，只在清单里如实点名）。Spec 迁移后校验不过 → fail-closed 退 2，
    不写半套。
    """
    report = detect_drift(project_dir)
    if not report.drifts:
        return {"patched": [], "unmigrated": [], "regenerated": [], "edit_id": None,
                "verify_passed": None, "commit": "", "rolled_back": False,
                "verify_report": None}
    raw = _load_raw_mapping(project_dir)
    patched: list[str] = []
    unmigrated: list[str] = []
    pipeline_migrated = False
    teacher_migrated = False
    seen_detect_only: set[tuple[str, str]] = set()
    for entry in report.drifts:
        if entry.pointer in SPEC_PARAM_MAP:
            if entry.code_value is None:
                unmigrated.append(
                    f"{entry.pointer}（手改删除了该键，无法无损迁移；走 spec_wins）"
                )
                continue
            if entry.pointer not in patched:
                _set_pointer(raw, entry.pointer, entry.code_value)
                patched.append(entry.pointer)
        elif entry.pointer.startswith("/data/pipeline"):
            pipeline_migrated = _migrate_pipeline(project_dir, raw) or pipeline_migrated
        elif entry.pointer.startswith("/distill/teacher"):
            if entry.key == "timeout_s":
                unmigrated.append(
                    "/distill/teacher/timeout_s（Spec 无对应字段，teacher.yaml 由生成器常量管）"
                )
                continue
            teacher_migrated = _migrate_teacher(project_dir, raw) or teacher_migrated
        elif entry.key in _DETECT_ONLY_KEYS:
            token = (entry.pointer, entry.key)
            if token not in seen_detect_only:
                seen_detect_only.add(token)
                unmigrated.append(
                    f"{entry.pointer}（{entry.key} 只检测不自动回写 Spec；"
                    "走 spec_wins 或 PUT /config）"
                )
        else:
            unmigrated.append(entry.pointer)
    if any(entry.pointer == "/training/steps/0/method" for entry in report.drifts):
        # method 从 train/recipe.yaml 的完整磁盘状态逆推（ft+qb 一起才定 method），
        # 不按单条漂移条目猜；逆推不出（如 ft=full 且 qb=4 的矛盾手改）就走 spec_wins。
        pair = _method_pair_from_disk(project_dir)
        method = _METHOD_FROM_RECIPE.get(pair) if pair is not None else None
        if method is None:
            unmigrated.append("/training/steps/0/method（配方手改状态无法逆推 method）")
        else:
            _set_pointer(raw, "/training/steps/0/method", method)
            patched.append("/training/steps/0/method")
    if pipeline_migrated and "/data/pipeline" not in patched:
        patched.append("/data/pipeline")
    if teacher_migrated and "/distill/teacher" not in patched:
        patched.append("/distill/teacher")
    errors = validate_mapping(raw)
    if errors:
        raise FtwError(
            f"手改值迁不进 Spec：{errors[0].message}",
            code=EXIT_CONFIG,
            hint=f"位置 {errors[0].loc}；人工改 project.yaml 或走 spec_wins",
        )
    files = {"project.yaml": yaml.safe_dump(raw, allow_unicode=True, sort_keys=False)}
    regenerated = ["project.yaml"]
    fresh = render_files(Project.model_validate(raw))
    for relative in sorted({entry.file for entry in report.drifts}):
        if relative in fresh:
            files[relative] = fresh[relative]
            regenerated.append(relative)
    result = edits.apply_regeneration(
        workspace.workspace_root(project_dir),
        project_dir.name,
        files,
        source=edits.EditSource.AGENT,
        actor=actor,
        reason="drift code_wins（手改迁移进 Spec）",
    )
    return {
        "patched": patched,
        "unmigrated": unmigrated,
        "regenerated": regenerated,
        **result,
    }


def _load_raw_mapping(project_dir: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load((project_dir / "project.yaml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FtwError(f"读取 project.yaml 失败：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(raw, dict):
        raise FtwError("project.yaml 顶层必须是映射", code=EXIT_CONFIG)
    return raw


def _method_pair_from_disk(project_dir: Path) -> tuple[str, int | None] | None:
    """train/recipe.yaml 磁盘状态 → (finetuning_type, quantization_bit)；读不出返回 None。"""
    disk = _load_yaml(project_dir / TRAIN_RECIPE_PATH)
    if not isinstance(disk, dict):
        return None
    finetuning_type = disk.get("finetuning_type")
    if finetuning_type not in ("full", "lora"):
        return None
    quantization_bit = disk.get("quantization_bit")
    return (
        str(finetuning_type),
        int(quantization_bit) if quantization_bit is not None else None,
    )


def _migrate_pipeline(project_dir: Path, raw: dict[str, Any]) -> bool:
    """磁盘 pipeline 手改 → Spec 的 data.pipeline（id+with → id+params 整体替换）。"""
    disk = _load_yaml(project_dir / PIPELINE_PATH)
    steps = disk.get("steps") if isinstance(disk, dict) else None
    if not isinstance(steps, list) or not steps:
        return False
    migrated: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict) or not step.get("id"):
            return False  # 结构对不上就不猜，留给 spec_wins
        params = step.get("with")
        migrated.append(
            {"id": str(step["id"]), "params": dict(params) if isinstance(params, dict) else {}}
        )
    raw.setdefault("data", {})["pipeline"] = migrated
    return True


def _migrate_teacher(project_dir: Path, raw: dict[str, Any]) -> bool:
    """磁盘 teacher.yaml 手改 → Spec 的 distill.teacher（五字段，timeout_s 不迁）。"""
    disk = _load_yaml(project_dir / TEACHER_PATH)
    if not isinstance(disk, dict) or not disk.get("provider") or not disk.get("model"):
        return False  # provider/model 是 Spec 必填，缺了就不猜
    teacher: dict[str, Any] = {}
    for key in TEACHER_MAPPABLE_KEYS:
        if disk.get(key) is not None:
            teacher[key] = disk[key]
    params = disk.get("params")
    teacher["params"] = dict(params) if isinstance(params, dict) else {}
    raw.setdefault("distill", {})["teacher"] = teacher
    return True


def resolve_spec_wins(
    project_dir: Path, *, actor: str = "human", confirmed: bool = False
) -> dict[str, Any]:
    """按 Spec 再生成（spec_wins）：手改丢弃。

    涉及手改文件（generated_modified/diverged）时必须 confirmed=True，否则退 6
    （丢弃手改属破坏性，R4 精神）；丢弃清单进返回值与审计 reason。
    """
    project = _load_spec(project_dir)
    plan = plan_regeneration(project_dir, project)
    if not plan.changed and not plan.added:
        return {"overwritten": [], "added": [], "dropped_edits": [], "edit_id": None,
                "verify_passed": None, "commit": "", "rolled_back": False,
                "verify_report": None}
    classify = edits.classify_files(project_dir, project)
    dropped = sorted(
        relative
        for relative in plan.changed
        if classify.get(relative) in edits.HAND_EDITED_STATES
    )
    if dropped and not confirmed:
        raise FtwError(
            f"spec_wins 将丢弃 {len(dropped)} 个手改文件：{'、'.join(dropped)}",
            code=EXIT_APPROVAL,
            hint="确认丢弃手改后带 confirmed=true 重试；要保留手改走 code_wins",
        )
    files: dict[str, str] = {
        relative: fresh for relative, (_current, fresh) in plan.changed.items()
    }
    files.update(plan.added)
    if dropped:
        reason = "drift spec_wins（按 Spec 再生成，丢弃手改：" + "、".join(dropped) + "）"
    else:
        reason = "drift spec_wins（按 Spec 再生成）"
    result = edits.apply_regeneration(
        workspace.workspace_root(project_dir),
        project_dir.name,
        files,
        source=edits.EditSource.AGENT,
        actor=actor,
        reason=reason,
    )
    return {
        "overwritten": sorted(set(files) - set(plan.added)),
        "added": sorted(plan.added),
        "dropped_edits": dropped,
        **result,
    }
