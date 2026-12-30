"""ftflow CLI 工程工作流子命令（由 `_cmd_project.py` 拆出，严格无环）。

涵盖评测、导入/导出、模型导出、体检修复、sweep、泄漏审计、报告、拉取模型、
数据画像与 Agent 数据/提案/收集/执行命令。本模块不得反向 import `_cmd_project.py`。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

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
    importer,
    model_export,
    models,
    runner,
    settings,
    sweep,
)
from ftflow.core.errors import (
    EXIT_CONFIG,
    EXIT_INTERNAL,
    EXIT_LEAK,
    EXIT_OK,
    EXIT_PREFLIGHT,
    FtwError,
)
from ftflow.core.profile import GENERATION_PATH, PROFILE_PATH, generate_profile
from ftflow.core.spec import load_project
from ftflow.core.workspace import agent_audit_path, agent_home

if TYPE_CHECKING:
    from .main import CliContext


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
