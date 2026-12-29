"""ftflow CLI 工程与数据域命令：
生命周期、校验/选型、生成物验收、数据/Agent、审计/体检/评测/导出/sweep。
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from ftflow.agent import apply as apply_module
from ftflow.agent.collect import INPUT_MANIFEST, SOURCE_DIR, collect_sources
from ftflow.agent.proposals import (
    CLEANING_DIFF,
    CLEANING_PROPOSAL,
    SCHEMA_PROPOSAL,
    cleaning_proposal,
    schema_proposal,
)
from ftflow.core import (
    audit,
    doctor,
    eval_report,
    export,
    generator,
    hardware,
    importer,
    model_export,
    models,
    registry,
    runner,
    selector,
    settings,
    sweep,
    vcs,
    workspace,
)
from ftflow.core.errors import (
    EXIT_CONFIG,
    EXIT_INTERNAL,
    EXIT_LEAK,
    EXIT_OK,
    EXIT_PREFLIGHT,
    EXIT_VERIFY,
    FtwError,
)
from ftflow.core.profile import GENERATION_PATH, PROFILE_PATH, generate_profile
from ftflow.core.spec import load_project
from ftflow.core.verify import CHECKS, split_notes, summarize, verify_project
from ftflow.core.workspace import (
    agent_audit_path,
    agent_home,
    init_workspace,
    list_project_status,
    list_projects,
    new_project,
    validate_project_file,
)

if TYPE_CHECKING:
    from .main import CliContext


def cmd_init(args: argparse.Namespace, ctx: CliContext) -> int:
    root = Path.cwd()
    name = args.name or root.name
    _, created = init_workspace(root, name, force=args.force)
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"workspace 已就绪：{root}",
        data={"root": str(root), "created": [str(p) for p in created]},
        lines=[f"workspace 已就绪：{root}", f"新建 {len(created)} 项；下一步：ftflow new <name>"],
    )
    return EXIT_OK


def cmd_new(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    model = args.model or "Qwen/Qwen2.5-0.5B-Instruct"
    target = new_project(root, args.name, args.goal, model)
    lines = [f"工程已生成：{target.relative_to(root)}"]
    if args.data:
        report = importer.run_import(target, Path(args.data).expanduser(), None)
        lines.append(f"已导入 {report['rows']} 行数据 → {report['target']}")
        if report["rejected"]:
            lines.append(f"拒绝 {report['rejected']} 行；明细见 datasets/source/import.json")
        lines.extend(_write_profile(target, args.name))
    lines.append(f"下一步：ftflow validate {args.name}")
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"工程已生成：{target.relative_to(root)}",
        data={"path": str(target)},
        lines=lines,
    )
    return EXIT_OK


def _write_profile(project_dir: Path, name: str) -> list[str]:
    """PRD §5 入口 A：导入数据后自动出画像与生成说明。

    画像失败不连累工程生成：提示手动补跑，不静默吞掉原因。
    """
    try:
        profile = generate_profile(project_dir)
    except FtwError as exc:
        return [f"画像未生成：{exc.message}（手动补跑：ftflow data profile {name}）"]
    fields = profile.get("fields") or []
    return [
        f"画像：{PROFILE_PATH}（{profile.get('rows', 0)} 行、{len(fields)} 个字段）",
        f"生成说明：{GENERATION_PATH}",
    ]


def _human_bytes(size: int) -> str:
    """字节数给人看：MiB 起步，别让人去数 0。"""
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size / (1024 * 1024):.1f} MiB"


def _commit_time(commit: dict[str, str] | None) -> str:
    """最近提交时间：截到分钟，表格里够用。"""
    if not commit:
        return "-"
    return commit["date"][:16].replace("T", " ")


def cmd_list(args: argparse.Namespace, ctx: CliContext) -> int:
    """工程状态表（US-MGR-004）：名称、阶段、最近 run、磁盘、git、最近提交。"""
    rows = list_project_status(ctx.project_root())
    if not rows:
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="还没有工程",
            data=rows,
            lines=["还没有工程；用 ftflow new <name> 生成一个"],
        )
        return EXIT_OK
    header = f"{'NAME':<20}{'STAGE':<10}{'LAST RUN':<24}{'DISK':>10}  {'GIT':<6}LAST COMMIT"
    lines = [header] + [
        f"{row['name']:<20}{row['stage']:<10}{row['last_run']:<24}"
        f"{_human_bytes(int(row['disk_bytes'])):>10}  {row['git']:<6}"
        f"{_commit_time(row['last_commit'])}"
        for row in rows
    ]
    ctx.emit(
        args.as_json, ok=True, code=EXIT_OK, message=f"{len(rows)} 个工程", data=rows, lines=lines
    )
    return EXIT_OK


def cmd_project(args: argparse.Namespace, ctx: CliContext) -> int:
    if args.project_command == "list":
        return cmd_list(args, ctx)
    if args.project_command == "show":
        return _cmd_project_show(args, ctx)
    if args.project_command == "archive":
        return _cmd_project_archive(args, ctx)
    if args.project_command == "unarchive":
        return _cmd_project_unarchive(args, ctx)
    if args.project_command == "restore":
        return _cmd_project_restore(args, ctx)
    raise FtwError(
        f"未知动作：{args.project_command}",
        hint="当前支持 list、show、archive、unarchive、restore",
    )


def _overview_lines(data: dict[str, Any]) -> list[str]:
    """工程概览渲染成人看的行。"""
    spec = data["spec"]
    lines = [f"工程：{data['name']}"]
    if not spec.get("valid"):
        lines.append(f"Spec 校验失败：{spec.get('error')}")
    else:
        lines.append(f"目标：{spec.get('goal') or '（没写目标）'}")
        lines.append(
            f"Spec：v{spec.get('version')} · {spec.get('task')}/{spec.get('method')}"
            f" · 后端 {spec.get('backend')} · 模型 {spec.get('model')}"
        )
        hyper = spec.get("hyperparameters") or {}
        if hyper:
            lines.append("超参：" + " ".join(f"{k}={v}" for k, v in sorted(hyper.items())))
    fingerprint = data["data"]
    if fingerprint.get("present"):
        lines.append(
            f"数据版本：{registry.TRAIN_FILE}"
            f"（{fingerprint.get('rows', 0)} 行，sha256 {str(fingerprint.get('sha256'))[:12]}）"
        )
    else:
        lines.append(f"数据版本：{registry.TRAIN_FILE}（还没有构建）")
    runs = data["runs"]
    lines.append(f"最近 {len(runs)} 个 run：")
    if runs:
        for run in runs:
            when = run.get("finished_at") or run.get("started_at") or "-"
            lines.append(f"  {run['id']}  {run['kind']}  {run['status']}  {when}")
    else:
        lines.append("  （没有跑过）")
    lock = data["lock"]
    if lock.get("present"):
        drift = lock.get("drift") or []
        lines.append("锁文件：" + ("未发现漂移" if not drift else "；".join(drift)))
        if lock.get("note"):
            lines.append(f"锁文件：{lock['note']}")
    else:
        lines.append(f"锁文件：{lock.get('note', '缺失')}")
    disk = data["disk"]
    if disk.get("available"):
        lines.append(f"可用磁盘：{disk['free_bytes'] / 1024**3:.1f} GiB")
        if disk.get("low"):
            lines.append(f"磁盘偏紧：{disk.get('suggestion')}")
    return lines


def _cmd_project_show(args: argparse.Namespace, ctx: CliContext) -> int:
    """工程概览：Spec 摘要、数据版本、最近 run、锁文件漂移与可用磁盘。"""
    root = ctx.project_root()
    data = workspace.project_overview(root, args.name)
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"工程 {args.name}",
        data=data,
        lines=_overview_lines(data),
    )
    return EXIT_OK


def _cmd_project_archive(args: argparse.Namespace, ctx: CliContext) -> int:
    """归档：先展示 diff，人确认后提交并打 tag，再写登记表（PRD US-MGR-005）。"""
    root = ctx.project_root()
    project_dir = ctx.project_dir(args.name)
    pending = vcs.pending_changes(project_dir)
    lines = [f"工程：{args.name}"]
    if pending:
        lines.append(f"待归档的未提交改动（{len(pending)} 项，确认后一并提交）：")
        lines.extend(f"  {item}" for item in pending)
        if not ctx.confirm("\n".join(lines) + "\n确认归档？输入 yes 继续：", yes=args.yes):
            message = "已取消归档，没有改动"
            ctx.emit(
                args.as_json,
                ok=True,
                code=EXIT_OK,
                message=message,
                data={"project": args.name, "status": "rejected"},
                lines=[message],
            )
            return EXIT_OK
        commit = vcs.save(project_dir, f"chore: 归档 {args.name} 前提交")
        if commit:
            lines.append(f"已提交 {commit}")
    else:
        lines.append("没有未提交改动，直接归档当前 HEAD")
    tag = vcs.archive(project_dir)
    fingerprint = registry.data_fingerprint(project_dir)
    registry.update_record(
        root,
        args.name,
        status=registry.STATUS_ARCHIVED,
        tag=tag,
        archived_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        data=fingerprint,
    )
    lines.append(f"已归档：{tag}")
    lines.append(f"数据版本：{_data_state(fingerprint)}")
    lines.append(f"登记表：{registry.REGISTRY_PATH}")
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"已归档：{tag}",
        data={"project": args.name, "tag": tag, "data": fingerprint},
        lines=lines,
    )
    return EXIT_OK


def _cmd_project_unarchive(args: argparse.Namespace, ctx: CliContext) -> int:
    """取消归档标记：登记表改回 active，git tag 保留（可再恢复）。"""
    root = ctx.project_root()
    ctx.project_dir(args.name)
    record = registry.get_record(root, args.name)
    if record is None:
        raise FtwError(
            f"没有归档记录：{args.name}",
            code=EXIT_CONFIG,
            hint="用 ftflow project archive <name> 归档一次",
        )
    registry.update_record(
        root,
        args.name,
        status=registry.STATUS_ACTIVE,
        unarchived_at=datetime.now().astimezone().isoformat(timespec="seconds"),
    )
    message = f"已取消归档：{args.name}（tag {record.get('tag', '?')} 保留，可再恢复）"
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=message,
        data={"project": args.name, "tag": record.get("tag")},
        lines=[message],
    )
    return EXIT_OK


def _data_state(fingerprint: dict[str, Any]) -> str:
    """数据状态一句话：有没有、几行。"""
    if not fingerprint.get("present"):
        return "无（这个工程还没跑过数据构建）"
    return f"{fingerprint.get('rows', 0)} 行，sha256 {str(fingerprint.get('sha256'))[:12]}"


def _check_data(expected: dict[str, Any], current: dict[str, Any], name: str) -> tuple[str, str]:
    """数据版本校验：缺数据或对不上都返回拉取命令，不猜数据还能不能用。"""
    if not expected.get("present"):
        return "归档时没有数据记录", ""
    if not current.get("present"):
        return "缺失", (
            f"ftflow agent data {name} --collect（按清单拉来源）"
            f"或 ftflow import {name} --source <文件>"
        )
    if expected.get("sha256") != current.get("sha256"):
        return "与归档时不一致", (
            f"ftflow agent data {name} --collect（按清单拉来源）"
            f"或 ftflow import {name} --source <文件>"
        )
    return "一致", ""


def _cmd_project_restore(args: argparse.Namespace, ctx: CliContext) -> int:
    """从归档 tag 恢复代码与配置；数据按登记表指纹校验，缺数据给拉取命令。"""
    root = ctx.project_root()
    project_dir = ctx.project_dir(args.name)
    if not vcs.is_repo(project_dir):
        raise FtwError(f"不是 git 仓库：{args.name}", hint="用 ftflow new 生成工程")
    if not vcs.tag_exists(project_dir, args.tag):
        available = ", ".join(vcs.list_tags(project_dir)) or "（没有归档 tag）"
        raise FtwError(
            f"找不到 tag：{args.tag}",
            code=EXIT_CONFIG,
            hint=f"可用的 tag：{available}",
        )
    changed = vcs.files_changed_since(project_dir, args.tag)
    lines = [f"工程：{args.name}", f"恢复到：{args.tag}"]
    if changed:
        lines.append(f"将被恢复的文件（{len(changed)} 个）：")
        lines.extend(f"  {item}" for item in changed)
    else:
        lines.append("与该 tag 一致，没有文件要改")
    if not ctx.confirm("\n".join(lines) + "\n确认恢复？输入 yes 继续：", yes=args.yes):
        message = "已取消恢复，没有改动"
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=message,
            data={"project": args.name, "status": "rejected"},
            lines=[message],
        )
        return EXIT_OK
    vcs.restore_from_tag(project_dir, args.tag)
    record = registry.get_record(root, args.name) or {}
    state, hint = _check_data(
        record.get("data") or {}, registry.data_fingerprint(project_dir), args.name
    )
    registry.update_record(
        root,
        args.name,
        status=registry.STATUS_ACTIVE,
        restored_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        restored_from=args.tag,
    )
    if changed:
        lines.append(f"已恢复 {args.tag} 的代码与配置（改动在工作树里，尚未提交）")
    else:
        lines.append(f"已恢复到 {args.tag} 的状态（与当前提交一致，没有待提交改动）")
    lines.append(f"数据版本：{state}")
    if hint:
        lines.append(f"补数据：{hint}")
    else:
        lines.append("下一步：ftflow save <name> 把恢复的改动提交")
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"已恢复到 {args.tag}",
        data={"project": args.name, "tag": args.tag, "data_state": state},
        lines=lines,
    )
    return EXIT_OK


def cmd_validate(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    names = args.names or [row["name"] for row in list_projects(root)]
    if not names:
        raise FtwError("没有可校验的工程", hint="先运行 ftflow new <name>")
    failures = 0
    select_warnings = 0
    lines: list[str] = []
    for name in names:
        path = root / "projects" / name / "project.yaml"
        if not path.is_file():
            raise FtwError(f"工程不存在：{name}", hint="用 ftflow list 查看已有工程")
        errors = validate_project_file(path)
        if errors:
            failures += 1
            lines.append(f"FAIL {name}")
            lines.extend(f"  {error}" for error in errors)
        else:
            lines.append(f"OK   {name}")
            check_lines = _selector_check_lines(root, name)
            select_warnings += sum(1 for item in check_lines if item.startswith("  SEL-WARN"))
            lines.extend(check_lines)
    code = EXIT_CONFIG if failures else EXIT_OK
    ctx.emit(
        args.as_json,
        ok=failures == 0,
        code=code,
        message=f"{failures} 个工程校验失败" if failures else "全部通过",
        data={"failed": failures, "select_warnings": select_warnings},
        lines=lines,
    )
    return code


# ---------------------------------------------------------------- 选型（11a）
#
# `ftflow select` 与 GET /projects/{name}/recommend 同一条写入路径：都调
# core.generator 的 project_recommendation / apply_recommendation（cli→core 直调，
# 不经 HTTP 层，09-contracts §5 同款分层约定）。推荐值 → Spec 字段的映射只有一份。


def _recommend_lines(name: str, target: str, payload: dict[str, Any]) -> list[str]:
    """推荐卡人读输出（03-selector §5 五段：主推荐/算式/备选/不支持/一键确认）。"""
    lines = [f"选型 {name}（目标 {target}）"]
    for choice in payload["choices"]:
        hyper = choice["hyperparams"]
        efficiency = hyper["efficiency"]
        rank_text = "全参" if hyper["rank"] is None else f"rank{hyper['rank']}/全线性层"
        lines.append(
            f"[主推荐] {choice['model']} · {choice['method']} · {choice['precision']} · "
            f"{rank_text} · lr {hyper['lr']:g} · cutoff {hyper['cutoff_len']} · "
            f"bs{hyper['bs']}×ga{hyper['grad_accum']}"
        )
        lines.append(
            f"  显存 ≈{choice['vram_est_gb']:g}GB（式：{choice['formula']}）"
            f"｜依据：{choice['basis']}"
        )
        flags = (
            f"liger {'✓' if efficiency['liger'] else '✗'} "
            f"fa2 {'✓' if efficiency['flash_attn'] else '✗'} "
            f"packing {'✓' if efficiency['packing'] else '✗'} "
            f"optim8bit {'✓' if efficiency['offload_optimizer'] else '✗'}"
        )
        lines.append(f"  开关：{flags}（efficient-training §2.3）")
        lines.extend(f"  {reason}" for reason in choice["reasons"])
    lines.extend(
        f"[备选{index}] {note['message']}"
        for index, note in enumerate(payload["alternatives"], start=1)
    )
    lines.extend(f"[警告] {note['message']}" for note in payload["warnings"])
    lines.extend(f"[不支持] {note['message']}" for note in payload["unsupported"])
    if payload["choices"] and not payload["applied"]:
        confirm = f"ftflow select {name} --apply"
        if target != "local":
            confirm += f" --target {target}"
        lines.append(f"[一键确认] {confirm}")
    diff = payload.get("spec_diff") or {}
    changes = diff.get("changes") or []
    if payload["applied"]:
        lines.append(f"[已写入] project.yaml {len(changes)} 处变更")
    lines.extend(f"  {change['loc']}: {change['old']} → {change['new']}" for change in changes)
    return lines


def cmd_select(args: argparse.Namespace, ctx: CliContext) -> int:
    """硬件感知选型：默认 dry-run 出推荐卡；--apply 写 Spec 并打印 diff。

    简报构造、推荐与写入都走 core.generator（api 同款路径），本函数只做参数
    解析、信封输出与落盘提示。卡片无论哪种模式都落 state/recommend/<name>.json
    （03-selector §5 冲突处理）。
    """
    root = ctx.project_root()
    project_dir = ctx.project_dir(args.name)
    # 工程不存在 / Spec 不过 / 远端不可达等由 FtwError 带码上抛，不在本命令改口径。
    target = generator.recommend_target(project_dir, args.target or None)
    profile = hardware.profile(target, root)
    recommendation = generator.project_recommendation(project_dir, profile)
    diff: dict[str, Any] | None = None
    if args.apply:
        if not recommendation.choices:
            raise FtwError(
                "没有可写入的主推荐（task 不受支持或候选都放不下）",
                hint="先看 dry-run 输出里的警告与不支持行",
            )
        diff = generator.apply_recommendation(project_dir, recommendation.choices[0], target)
    payload: dict[str, Any] = {
        "project": args.name,
        "target": target,
        "applied": bool(args.apply),
        **recommendation.model_dump(mode="json"),
        "spec_diff": diff,
    }
    card = generator.save_recommend_card(root, args.name, payload)
    lines = _recommend_lines(args.name, target, payload)
    lines.append(f"推荐卡：{card.relative_to(root)}")
    message = (
        f"已应用推荐（{len((diff or {}).get('changes') or [])} 处变更）"
        if args.apply
        else "推荐卡已生成（dry-run，未改 Spec）"
    )
    ctx.emit(args.as_json, ok=True, code=EXIT_OK, message=message, data=payload, lines=lines)
    return EXIT_OK


def _selector_check_lines(root: Path, name: str) -> list[str]:
    """REQ-SEL-006（YAML 直填体检）：对已填 Spec 跑选择器，已显式填的值与推荐
    不符就输出 SEL-WARN（含显存算式与三条出路），不改文件（AGENTS §3.6 不静默
    覆盖手改）。警告不影响 validate 的退出码；挂载点选在 `ftflow validate`：
    直填 YAML 的用户自然路径就是 validate，另有 `ftflow select --dry-run` 出建议。

    口径：体检只对「填了的字段」说话，且以用户自己的基座为唯一候选跑推荐
    （default_candidates 的全局择基座是 `ftflow select` 的事，validate 不劝换模型，
    只在用户组合放不下时借 R1 的算式与三条出路说话）。探测失败（远端连不上）
    降级为一条 SEL-NOTE，不连累退出码。
    """
    project_dir = root / "projects" / name
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return []  # Spec 没过已报 FAIL；体检只对合法 Spec 有意义
    prefix = "  "
    try:
        profile = hardware.profile(generator.recommend_target(project_dir, None), root)
    except FtwError as exc:
        return [f"{prefix}SEL-NOTE 选型体检未跑：{exc.message}"]
    candidate = next(
        (item for item in selector.DEFAULT_CANDIDATES if item.id == project.model.id), None
    )
    if candidate is None:
        return [
            f"{prefix}SEL-NOTE 选型体检跳过：{project.model.id} 不在候选白名单，"
            "显存算式不可复算"
        ]
    recommendation = selector.recommend(
        generator.selector_brief(project, project_dir), profile, candidates=(candidate,)
    )
    if not recommendation.choices:
        lines = [
            f"{prefix}SEL-{note.rule_id} {note.message}" for note in recommendation.warnings
        ]
        return lines or [f"{prefix}SEL-NOTE 选型体检：没有可行组合（见 ftflow select {name}）"]
    choice = recommendation.choices[0]
    hyper = choice.hyperparams
    try:
        raw = yaml.safe_load((project_dir / "project.yaml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return []
    if not isinstance(raw, dict):
        return []
    training_raw = raw.get("training")
    if not isinstance(training_raw, dict):
        return []
    steps_raw = training_raw.get("steps")
    step_raw = steps_raw[0] if isinstance(steps_raw, list) and steps_raw else {}
    if not isinstance(step_raw, dict):
        return []
    checks: list[tuple[str, object, object, str]] = []
    if "method" in step_raw:
        checks.append((
            "/training/steps/0/method", step_raw["method"], choice.method,
            "方法按显存可行性定（finetune-research §2.8；efficient-training §3.2）",
        ))
    if step_raw.get("precision") is not None:
        checks.append((
            "/training/steps/0/precision", step_raw["precision"], choice.precision,
            "精度按硬件 CC 定（finetune-research §5.3）",
        ))
    lora_raw = step_raw.get("lora")
    if hyper.rank is not None and isinstance(lora_raw, dict):
        if "rank" in lora_raw:
            checks.append((
                "/training/steps/0/lora/rank", lora_raw["rank"], hyper.rank,
                "rank/alpha 见 efficient-training §3.2",
            ))
        if "alpha" in lora_raw:
            checks.append((
                "/training/steps/0/lora/alpha", lora_raw["alpha"], hyper.alpha,
                "rank/alpha 见 efficient-training §3.2",
            ))
        if "target_modules" in lora_raw:
            checks.append((
                "/training/steps/0/lora/target_modules", lora_raw["target_modules"],
                "all_linear", "全线性层挂载追平全参（efficient-training §3.2）",
            ))
    efficiency_raw = training_raw.get("efficiency")
    if isinstance(efficiency_raw, dict):
        recommended = {
            "liger": hyper.efficiency.liger,
            "flash_attn": hyper.efficiency.flash_attn,
            "packing": hyper.efficiency.packing,
            "offload_optimizer": hyper.efficiency.offload_optimizer,
        }
        for key, value in recommended.items():
            if key in efficiency_raw and efficiency_raw[key] is not None:
                checks.append((
                    f"/training/efficiency/{key}", efficiency_raw[key], value,
                    "开关清单见 efficient-training §2.3",
                ))
    lines = [
        f"{prefix}SEL-WARN {loc}: 填了 {old!r}，推荐 {new!r}（{basis}）"
        for loc, old, new, basis in checks
        if old != new
    ]
    # 方法/显存硬伤时补 R1 算式与三条出路（REQ-SEL-006：warning 含算式与出路）。
    if "method" in step_raw and step_raw["method"] != choice.method:
        fallbacks = [
            note for note in recommendation.warnings if note.rule_id == "R1" and note.formula
        ]
        for note in fallbacks:
            lines.append(f"{prefix}SEL-WARN {note.message}（{note.basis}）")
        if not fallbacks and len(choice.reasons) > 2:
            lines.append(
                f"{prefix}SEL-WARN {choice.model} 在该目标机上的可行方法是 "
                f"{choice.method}：{choice.reasons[2]}"
            )
    return lines


def _spec_overview_plan(project: Any) -> dict[str, Any]:
    """直接从 Project Spec 构造步骤概览（不依赖已退役的 core.compiler）。"""
    steps: list[dict[str, Any]] = []
    previous: str | None = None
    for step in project.data.pipeline:
        step_id = f"data.{step.id}"
        steps.append(
            {
                "id": step_id,
                "kind": "data",
                "params": step.params or {},
                "depends_on": [previous] if previous else [],
            }
        )
        previous = step_id
    for index, training in enumerate(project.training.steps, start=1):
        step_id = f"train.{training.method}.{training.task}"
        if any(item["id"] == step_id for item in steps):
            step_id = f"{step_id}#{index}"
        steps.append(
            {
                "id": step_id,
                "kind": "train",
                "params": {
                    "task": training.task,
                    "method": training.method,
                    "backend": training.backend,
                    "model": project.model.id,
                },
                "depends_on": [previous] if previous else [],
            }
        )
        previous = step_id
    if project.evaluation.enabled:
        steps.append(
            {
                "id": "eval.compare",
                "kind": "eval",
                "params": {
                    "compare_with_base": project.evaluation.compare_with_base,
                    "metrics": list(project.evaluation.metrics),
                },
                "depends_on": [previous] if previous else [],
            }
        )
    return {"project": project.metadata.name, "steps": steps}


def cmd_show(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    path = root / "projects" / args.name / "project.yaml"
    if not path.is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    project, errors = load_project(path)
    if errors:
        raise FtwError(f"工程校验失败：{errors[0]}", hint="先运行 ftflow validate <name>")
    plan = _spec_overview_plan(project)
    steps: list[dict[str, Any]] = plan["steps"]
    if not args.plan:
        lines = [
            f"name:  {project.metadata.name}",
            f"goal:  {project.metadata.goal}",
            f"model: {project.model.id}",
            f"steps: {len(steps)}（ftflow show {args.name} --plan 看明细）",
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=f"工程 {args.name}",
            data=plan,
            lines=lines,
        )
        return EXIT_OK
    lines = [
        f"PLAN {project.metadata.name}  {len(steps)} 步",
        f"{'STEP':<26}{'KIND':<8}DEPENDS",
    ]
    lines += [
        f"{step['id']:<26}{step['kind']:<8}{','.join(step['depends_on']) or '-'}"
        for step in steps
    ]
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"{len(steps)} 步",
        data=plan,
        lines=lines,
    )
    return EXIT_OK


def cmd_verify(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    names = [args.name] if args.name else [row["name"] for row in list_projects(root)]
    if not names:
        raise FtwError("没有可验收的工程", hint="先运行 ftflow new <name>")
    lines: list[str] = []
    failed = 0
    for name in names:
        issues = verify_project(root / "projects" / name)
        errors, notes = split_notes(issues)
        if not args.standalone:
            errors = [issue for issue in errors if issue.check in {"SPEC", "G1", "G2", "G4"}]
        grouped = summarize(errors)
        status = "PASS" if not errors else "FAIL"
        failed += 0 if not errors else 1
        title = f"{status} {name}" + ("（standalone）" if args.standalone else "")
        lines.append(title)
        for check in CHECKS:
            if not args.standalone and check in {"G3", "G5"}:
                continue
            problems = grouped.get(check, [])
            lines.append(f"  {'OK  ' if not problems else 'FAIL'} {check}")
            lines.extend(f"       {problem}" for problem in problems)
        for note in notes:
            lines.append(f"  NOTE {note.check}")
            lines.append(f"       {note.message}")
    code = EXIT_VERIFY if failed else EXIT_OK
    ctx.emit(
        args.as_json,
        ok=failed == 0,
        code=code,
        message=f"{failed} 个工程未通过" if failed else "全部通过",
        data={"failed": failed, "standalone": bool(args.standalone)},
        lines=lines,
    )
    return code


def cmd_regenerate(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    target = root / "projects" / args.name
    path = target / "project.yaml"
    if not path.is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    accept_new: list[str] = list(getattr(args, "accept_new", None) or [])
    keep_mine: list[str] = list(getattr(args, "keep_mine", None) or [])
    if accept_new or keep_mine:
        overlap = sorted(set(accept_new) & set(keep_mine))
        if overlap:
            raise FtwError(
                f"同一文件不能同时 --accept-new 与 --keep-mine：{'、'.join(overlap)}",
                code=EXIT_CONFIG,
            )
        resolutions: dict[str, str] = {
            item: generator.REGEN_ACCEPT_NEW for item in accept_new
        }
        resolutions.update({item: generator.REGEN_KEEP_MINE for item in keep_mine})
        plan = generator.resolve_regeneration(
            root,
            args.name,
            resolutions,
            actor="human",
            confirmed=bool(getattr(args, "yes", False)),
            source="ide",
        )
        lines = [
            f"已裁决 {len(resolutions)} 项；剩余改动 {len(plan.changed)} 项，"
            f"已采纳（adopted）{len(plan.adopted)} 项"
        ]
        lines += [f"  {rel} -> {action}" for rel, action in resolutions.items()]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="再生成差异裁决完成",
            data={
                "added": sorted(plan.added),
                "changed": sorted(plan.changed),
                "unchanged": list(plan.unchanged),
                "adopted": list(plan.adopted),
                "resolutions": resolutions,
            },
            lines=lines,
        )
        return EXIT_OK
    project, errors = load_project(path)
    if errors:
        raise FtwError(f"工程校验失败：{errors[0]}", hint="先运行 ftflow validate <name>")
    plan = generator.stage_regeneration(target, project)
    lines = [
        f"新增 {len(plan.added)} 项，改动 {len(plan.changed)} 项，"
        f"未变 {len(plan.unchanged)} 项"
    ]
    lines += [f"  + {relative}" for relative in plan.added]
    lines += [f"  ~ {relative} → {relative}.ftflow-new" for relative in plan.changed]
    if plan.changed:
        lines.append("未覆盖原文件；对比后再决定是否合并（--accept-new / --keep-mine）：")
        lines += [f"  diff -u {relative} {relative}.ftflow-new" for relative in plan.changed]
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message="重新生成完成",
        data={
            "added": sorted(plan.added),
            "changed": sorted(plan.changed),
            "unchanged": list(plan.unchanged),
            "adopted": list(plan.adopted),
        },
        lines=lines,
    )
    return EXIT_OK


def cmd_save(args: argparse.Namespace, ctx: CliContext) -> int:
    target = ctx.project_dir(args.name)
    commit = vcs.save(target, args.message)
    message = f"已提交 {commit}" if commit else "没有改动"
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=message,
        data={"commit": commit, "project": args.name},
        lines=[message],
    )
    return EXIT_OK


def cmd_archive(args: argparse.Namespace, ctx: CliContext) -> int:
    """顶层 archive 与 `ftflow project archive` 是同一个入口（同一套口径）。"""
    return _cmd_project_archive(args, ctx)


def cmd_eval(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    # 评测前置审计：缺分片只说明「数据还没建好」，不算泄漏；真重叠才阻断。
    leakage = audit.audit_overlaps(project_dir, require_splits=False)
    ctx.write_json(project_dir / "reports" / "leakage.json", leakage)
    if not leakage["ok"]:
        overlaps = leakage.get("overlaps") or []
        if overlaps:
            lines = [
                f"评测集与训练集重叠 {len(overlaps)} 处，评测中止",
                "重叠明细见 reports/leakage.json；修数据后重跑",
            ]
            message = "评测集泄漏"
        else:
            reasons = leakage.get("reasons") or ["无法核查重叠"]
            lines = [*reasons, "先跑 ftflow run <name> 建数据，再评测"]
            message = "无法核查评测集重叠"
        # 退出码跟 audit 一致：解析失败 3，其余阻断 11（PRD §10.4）
        code = int(leakage.get("exit_code", EXIT_LEAK))
        ctx.emit(args.as_json, ok=False, code=code, message=message, data=leakage, lines=lines)
        return code

    kind, command, argv = runner.describe_eval(project_dir, args.adapter)
    if args.detach:
        # argv 要一起传：否则后台评测会丢掉 --adapter，评测成默认 adapter。
        job = ctx.start_detached(root, args.name, kind, command, argv=argv)
        lines = [
            f"job {job.id}  {job.status}",
            f"查看：ftflow status；日志：ftflow logs {job.id}",
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="评测已在后台启动",
            data=job.to_dict(),
            lines=lines,
        )
        return EXIT_OK
    job = runner.execute(root, project_dir, args.name, kind, command, argv)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [
        f"job {job.id}  {job.status}  exit={exit_code}",
        f"报告：reports/evaluation.json；日志：ftflow logs {job.id}",
    ]
    diagnosis = ctx.diagnosis_line(project_dir, job, exit_code)
    if diagnosis:
        lines.append(diagnosis)
    ctx.emit(
        args.as_json,
        ok=exit_code == 0,
        code=exit_code,
        message=f"评测 {job.status}",
        data=job.to_dict(),
        lines=lines,
    )
    return exit_code


def cmd_import(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    if not args.source:
        raise FtwError(
            "import 需要 --source",
            hint="数据用 --source <文件>",
        )
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    report = importer.run_import(project_dir, Path(args.source).expanduser(), args.format or None)
    lines = [
        report.get("message")
        or f"导入 {report['rows']} 行 → {report['target']}（{report['format']}）"
    ]
    if report.get("snapshot"):
        lines.append(f"旧数据已快照 → {report['snapshot']}")
    if report["rejected"]:
        lines.append(f"拒绝 {report['rejected']} 行；明细见 datasets/source/import.json")
    lines.append(f"下一步：ftflow run {args.name}")
    ctx.emit(args.as_json, ok=True, code=EXIT_OK, message="导入完成", data=report, lines=lines)
    return EXIT_OK


def cmd_export(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    target = Path(args.to).expanduser().resolve()
    result = export.export_project(project_dir, target)
    lines = [
        f"已导出：{result.target}",
        f"文件 {len(result.included)} 个；跳过 {len(result.skipped)} 个（数据、产物与缓存）",
        "下一步：在导出目录里 pip install -r requirements.txt && bash launch.sh --dry-run",
    ]
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"已导出：{result.target}",
        data=result.to_dict(),
        lines=lines,
    )
    return EXIT_OK


def cmd_model(args: argparse.Namespace, ctx: CliContext) -> int:
    if args.model_command == "export":
        return _cmd_model_export(args, ctx)
    raise FtwError(f"未知动作：{args.model_command}", hint="当前仅支持 ftflow model export")


def _cmd_model_export(args: argparse.Namespace, ctx: CliContext) -> int:
    """导出可用模型权重（merged / gguf / ollama，ADR-0023 §1）。"""
    root = ctx.project_root()
    out_dir = Path(args.out).expanduser() if args.out else None
    result = model_export.export_model(
        root,
        args.name,
        fmt=args.fmt,
        adapter=args.adapter,
        out_dir=out_dir,
        quant=args.quant,
        ollama_name=args.ollama_name,
        register=bool(args.register),
        dry_run=bool(args.dry_run),
    )
    if result.get("dry_run"):
        lines = [
            f"模型导出计划（dry-run，未写入）：{args.name}（{result['format']}）",
            f"adapter：{result['adapter']}",
            f"输出目录：{result['output_dir']}",
            "将执行的命令：",
            *[f"  $ {cmd}" for cmd in result.get("commands") or []],
        ]
        message = f"模型导出计划（dry-run）：{result['output_dir']}"
    else:
        lines = [
            f"模型已导出：{result['output_dir']}（{result['format']}）",
            f"adapter：{result['adapter']}",
            f"清单：{result['manifest_path']}",
        ]
        if result.get("modelfile"):
            lines.append(f"Modelfile：{result['modelfile']}")
            lines.append(f"Ollama 登记命令：{result['ollama_command']}")
        message = f"模型已导出：{result['output_dir']}"
    ctx.emit(args.as_json, ok=True, code=EXIT_OK, message=message, data=result, lines=lines)
    return EXIT_OK


def _doctor_lines(checks: list[doctor.DoctorCheck]) -> list[str]:
    lines = [f"{'STATUS':<8}{'SEV':<7}{'ID':<22}DETAIL"]
    for item in checks:
        status = "OK" if item.ok else "FAIL"
        lines.append(f"{status:<8}{item.severity:<7}{item.id:<22}{item.detail}")
        if not item.ok and item.fix_cmd:
            lines.append(f"  → 修复：{item.fix_cmd}")
    return lines


def _run_doctor_fix(
    args: argparse.Namespace,
    ctx: CliContext,
    root: Path,
    checks: list[doctor.DoctorCheck],
) -> int:
    target = str(args.target or "").strip()
    fix_plan = doctor.plan_fixes(root, checks)
    if fix_plan and not args.as_json:
        print(f"待执行修复计划（{len(fix_plan)} 项）：")
        for item in fix_plan:
            print(f"  - [{item['check_id']}] {item['description']}（{item['command']}）")
    result = doctor.apply_fixes(
        root,
        checks,
        options=doctor.FixOptions(yes=bool(args.yes), target=target),
    )
    applied = result.get("applied") or []
    lines = [f"doctor --fix 完成：执行 {len(applied)} 项修复"]
    for entry in applied:
        lines.append(
            f"  [{entry['check_id']}] {entry['action']} "
            f"{entry['target']} (exit={entry['exit_code']})"
        )
    lines.append(f"审计记录：{result['audit_path']}" if applied else "没有需要自动修复的白名单项")
    code = EXIT_OK if result.get("ok") else EXIT_PREFLIGHT
    ctx.emit(
        args.as_json,
        ok=bool(result.get("ok")),
        code=code,
        message=f"环境修复完成（{len(applied)} 项）",
        data={**result, "plan": fix_plan},
        lines=lines,
    )
    return code


def cmd_doctor(args: argparse.Namespace, ctx: CliContext) -> int:
    """环境体检与受 R4 审批保护的自举修复（ADR-0023 §3）。"""
    try:
        root = ctx.project_root()
    except FtwError:
        root = Path.cwd()
    target = str(args.target or "").strip()
    checks = doctor.run_checks(root, target=target)
    if not args.fix:
        has_error = any(not item.ok and item.severity == "error" for item in checks)
        code = EXIT_PREFLIGHT if has_error else EXIT_OK
        ctx.emit(
            args.as_json,
            ok=not has_error,
            code=code,
            message="环境体检发现阻塞项" if has_error else "环境体检通过",
            data={
                "ok": not has_error,
                "root": str(root),
                "target": target or None,
                "checks": [item.to_dict() for item in checks],
            },
            lines=_doctor_lines(checks),
        )
        return code
    return _run_doctor_fix(args, ctx, root, checks)


def cmd_sweep(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    if args.report:
        summary = sweep.load_summary(project_dir, args.report)
        rendered = sweep.render_report(summary)
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=f"sweep 报告：{args.report}",
            data=summary,
            lines=rendered.splitlines(),
        )
        return EXIT_OK
    if not args.models or not args.recipes:
        raise FtwError("sweep 需要 --models 与 --recipes", hint="例：--models A,B --recipes qlora")
    summary = sweep.run(root, project_dir, args.models, args.recipes, args.fail_fast)
    key = summary["key"]
    lines = [
        f"sweep {key}：{summary['succeeded']} 成功 / {summary['failed']} 失败",
        f"报告：experiments/sweeps/{key}/report.md",
        f"复看：ftflow sweep {args.name} --report {key}",
    ]
    if summary.get("preflight_failed"):
        lines.append(f"{summary['preflight_failed']} 组没过方法预检：训练环境缺依赖")
    # 全军覆没且都是预检没过，就是环境问题（PRD §10.4 的 10），不是运行失败。
    if summary["succeeded"]:
        code = EXIT_OK
    elif summary.get("preflight_failed"):
        code = runner.PREFLIGHT_EXIT
    else:
        code = EXIT_INTERNAL
    hint = None
    if code == runner.PREFLIGHT_EXIT:
        hint = "按报告里的失败原因补依赖，或换一个不带量化配方的组合"
    ctx.emit(
        args.as_json,
        ok=code == EXIT_OK,
        code=code,
        message="sweep 完成",
        hint=hint,
        data=summary,
        lines=lines,
    )
    return code


def cmd_audit(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    result = audit.audit_overlaps(project_dir)
    ctx.write_json(project_dir / "reports" / "leakage.json", result)
    checked = result["checked"]
    lines = [f"训练 {checked['train']} / 验证 {checked['valid']} / 测试 {checked['test']} 行"]
    if result["ok"]:
        lines.append(f"重叠 0 处（exact 或 8-gram Jaccard ≥ {result['threshold']}）")
    elif result.get("overlaps"):
        lines.append(
            f"重叠 {len(result['overlaps'])} 处（exact 或 8-gram Jaccard ≥ "
            f"{result['threshold']}）"
        )
    else:
        # 没核查成就不说「0 处」：说清缺什么，别给假安心。
        lines.extend(result.get("reasons") or ["无法核查重叠"])
    lines.append("明细：reports/leakage.json")
    # 退出码由审计结果决定：解析失败 3，其余阻断 11（PRD §10.4）
    code = int(result.get("exit_code", EXIT_LEAK if not result["ok"] else EXIT_OK))
    ctx.emit(
        args.as_json,
        ok=result["ok"],
        code=code,
        message=result.get("message", "无重叠" if result["ok"] else "发现重叠"),
        data=result,
        lines=lines,
    )
    return code


def cmd_report(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    body = eval_report.render_report(project_dir)
    target = project_dir / "reports" / "report.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    lines = [f"报告：{target.relative_to(root)}", f"{len(body.splitlines())} 行"]
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message="评测报告已生成",
        data={"path": str(target), "lines": len(body.splitlines())},
        lines=lines,
    )
    return EXIT_OK


def cmd_pull(args: argparse.Namespace, ctx: CliContext) -> int:
    """把模型下到工作区缓存：训练前解析模型快照时找的就是这里。"""
    if not args.model:
        raise FtwError(
            "当前只支持 --model",
            code=EXIT_CONFIG,
            hint="ftflow pull <name> --model",
        )
    project_dir = ctx.project_dir(args.name)
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        raise FtwError(f"工程 Spec 校验不过：{errors[0].message}", code=EXIT_CONFIG)
    root = ctx.project_root()
    cache_root = settings.effective_cache_root(root)
    result = models.pull(project.model.id, project.model.source, cache_root, root=root)
    size_mb = round(result["bytes"] / 1024 / 1024, 1)
    lines = [
        f"模型已就位：{result['path']}",
        f"{result['files']} 个文件、{size_mb} MiB；缓存根 {result['cache_dir']}",
        f"下一步：ftflow train {args.name}",
    ]
    if result["skipped"]:
        lines.insert(1, "缓存里已有（ModelScope 校验后跳过下载）")
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"模型已就位：{result['path']}",
        data=result,
        lines=lines,
    )
    return EXIT_OK


def cmd_data(args: argparse.Namespace, ctx: CliContext) -> int:
    if args.data_command == "profile":
        return _cmd_data_profile(args, ctx)
    raise FtwError(f"未知动作：{args.data_command}", hint="当前只支持 profile")


def _cmd_data_profile(args: argparse.Namespace, ctx: CliContext) -> int:
    """重新生成画像：数据后来变了就再跑一次，画像永远跟着源数据走。"""
    profile = generate_profile(ctx.project_dir(args.name))
    fields = profile.get("fields") or []
    lines = [
        f"画像已生成：{PROFILE_PATH}（{profile.get('rows', 0)} 行、{len(fields)} 个字段）",
        f"生成说明：{GENERATION_PATH}",
        f"下一步：ftflow agent data {args.name} --dry-run",
    ]
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"画像已生成：{PROFILE_PATH}",
        data={"profile": profile},
        lines=lines,
    )
    return EXIT_OK


def cmd_agent(args: argparse.Namespace, ctx: CliContext) -> int:
    if args.agent_command == "data":
        return _cmd_agent_data(args, ctx)
    if args.agent_command == "apply":
        return _cmd_agent_apply(args, ctx)
    raise FtwError(f"未知动作：{args.agent_command}", hint="当前只支持 data 与 apply")


def _cmd_agent_apply(args: argparse.Namespace, ctx: CliContext) -> int:
    """执行已批准的清洗提案：确认后改 Spec、跑构建、记审计（US-AGENT-004）。"""
    root = ctx.project_root()
    project_dir = ctx.project_dir(args.name)
    plan = apply_module.plan_apply(project_dir, args.proposal)
    result = apply_module.execute_apply(
        root, project_dir, plan, apply_module.ApplyOptions(yes=bool(args.yes))
    )
    audit_payload = result["audit"]
    if result["status"] == "rejected":
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="已拒绝执行，无数据变更",
            data=audit_payload,
            lines=[f"审计：{agent_audit_path(project_dir)}"],
        )
        return EXIT_OK
    exit_code = int(result["exit_code"])
    lines = [
        f"提案 {plan.proposal_path} 已落管线（id={plan.proposal_id}）",
        f"构建 job {result['job']['id']}：{result['job']['status']} exit={exit_code}",
        f"审计：{agent_audit_path(project_dir)}",
        f"快照：{audit_payload['snapshot']}（旧 Spec 与旧数据在里面，可回退）",
    ]
    ctx.emit(
        args.as_json,
        ok=exit_code == 0,
        code=exit_code,
        message="提案已执行" if exit_code == 0 else "构建失败",
        data=audit_payload,
        lines=lines,
    )
    return exit_code


def _cmd_agent_data(args: argparse.Namespace, ctx: CliContext) -> int:
    """Agent 数据动作：出提案（只读数据、只写 proposals/）或按清单收集来源。"""
    modes = [args.dry_run, args.plan, args.collect]
    if sum(1 for mode in modes if mode) > 1:
        raise FtwError(
            "--dry-run / --plan / --collect 只能选一个",
            hint="--dry-run 出 schema 提案；--plan 出清洗提案；--collect 收数据来源",
        )
    if not any(modes):
        raise FtwError(
            "agent data 需要 --dry-run / --plan / --collect",
            hint="--dry-run 出 schema 提案；--plan 出清洗提案；--collect 收数据来源",
        )
    if args.collect:
        return _cmd_agent_collect(args, ctx)
    project_dir = ctx.project_dir(args.name)
    if args.dry_run:
        payload = schema_proposal(project_dir)
        questions = sum(len(field.get("open_questions") or []) for field in payload["fields"])
        lines = [
            f"schema 提案：agent/proposals/{args.name}/{SCHEMA_PROPOSAL}（"
            f"mode: {payload['mode']}，"
            f"{len(payload['fields'])} 个字段）",
            f"待确认点 {questions} 条",
            f"下一步：ftflow agent data {args.name} --plan",
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=f"schema 提案已生成：agent/proposals/{args.name}/{SCHEMA_PROPOSAL}",
            data=payload,
            lines=lines,
        )
        return EXIT_OK

    payload = cleaning_proposal(project_dir)
    approval = "是" if payload["requires_approval"] else "否"
    steps = len(payload["steps"])
    diff_path = agent_home(project_dir) / "proposals" / project_dir.name / CLEANING_DIFF
    diff_text = diff_path.read_text(encoding="utf-8") if diff_path.is_file() else ""
    # 提案与现有管线一致时没有真正的 diff，只有一句说明；这时别让人去 patch。
    has_diff = diff_text.startswith("--- ")
    lines = [
        f"清洗提案：agent/proposals/{args.name}/{CLEANING_PROPOSAL}"
        f"（{steps} 步，requires_approval: {approval}）",
        f"diff：agent/proposals/{args.name}/{CLEANING_DIFF}"
        + ("" if has_diff else "（与现有管线一致，无差异可打）"),
        "提案未执行：先人工看 diff，再决定要不要落到 pipelines/data_pipeline.yaml",
    ]
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"清洗提案已生成：agent/proposals/{args.name}/{CLEANING_PROPOSAL}",
        data=payload,
        lines=lines,
    )
    return EXIT_OK


def _cmd_agent_collect(args: argparse.Namespace, ctx: CliContext) -> int:
    """按清单收集来源：体积超线或付费来源没 --approve 就退 6（US-AGENT-003）。"""
    project_dir = ctx.project_dir(args.name)
    manifest_path = project_dir / (args.sources or f"{SOURCE_DIR}/{INPUT_MANIFEST}")
    command = ["ftflow", "agent", "data", args.name, "--collect"]
    if args.approve:
        command.append("--approve")
    payload = collect_sources(
        project_dir, manifest_path, approve=args.approve, command=command
    )
    duplicates = payload["duplicates"]
    lines = [
        f"已收集 {len(payload['sources'])} 个来源 → {payload['manifest']}",
        f"跨来源重复率 {duplicates['duplicate_rate']:.2%}"
        f"（重复行 {duplicates['duplicate_rows']}/{duplicates['total_rows']}，未自动删除）",
    ]
    for source in payload["sources"]:
        lines.append(
            f"  - {source['id']}（{source['type']}）：{source['bytes']} 字节，"
            f"许可证 {source['license']}"
        )
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"已收集 {len(payload['sources'])} 个来源",
        data=payload,
        lines=lines,
    )
    return EXIT_OK
