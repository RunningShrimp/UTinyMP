"""ftflow CLI `distill` 与 `up` 一键闭环编排命令（由 `_cmd_ops.py` 拆出，严格无环）。

本模块不得反向 import `_cmd_ops.py`。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from ftflow.core import audit, generator, hardware, runner
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_INTERNAL,
    EXIT_LEAK,
    EXIT_OK,
    FtwError,
)
from ftflow.core.spec import load_project
from ftflow.core.workspace import validate_project_file
from ftflow.deploy import orchestrate

if TYPE_CHECKING:
    from .main import CliContext


def cmd_distill(args: argparse.Namespace, ctx: CliContext) -> int:
    """教师蒸馏：plan 估算、run 合成、status 看进度、report 渲染、build 打包。"""
    import dataclasses
    import logging
    import os

    from ftflow.runtime import distill

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    project_dir = ctx.project_dir(args.name)

    if args.distill_command == "plan":
        plan = distill.estimate(project_dir, args.tokens_per_sample)
        if plan.unpriced:
            unit_cur = "未核价"
        elif len(plan.teacher_costs_by_currency) == 1:
            unit_cur = next(iter(plan.teacher_costs_by_currency))
        elif plan.currency not in (distill.MIXED_CURRENCY, distill.UNPRICED_CURRENCY):
            unit_cur = plan.currency
        else:
            unit_cur = "未核价"
        plan_cost = distill.format_cost_display(
            plan.total_cost, plan.currency, plan.costs_by_currency
        )
        lines = [
            f"样本 {plan.samples} 条｜输入 ~{plan.tokens_in_per_sample} tok/条｜"
            f"输出 {plan.tokens_out_per_sample} tok/条",
            f"单价 {plan.price_in}/{plan.price_out} 每百万 token（{unit_cur}）｜"
            f"预估 {plan_cost}",
            f"单价来源：{plan.price_source}（核对于 {plan.price_verified_on or '未标注'}）",
        ]
        lines += [f"假设：{item}" for item in plan.assumptions]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=f"预估 {plan_cost}",
            data=dataclasses.asdict(plan),
            lines=lines,
        )
        return EXIT_OK

    if args.distill_command == "run":
        if args.fixture:
            os.environ[distill.FIXTURE_ENV] = args.fixture
        summary = distill.run(
            project_dir,
            limit=args.limit,
            concurrency=args.concurrency,
            approve=bool(args.approve),
        )
        summary_cost = distill.format_cost_display(
            summary["cost"], summary["currency"], summary.get("costs_by_currency")
        )
        lines = [
            f"样本 {summary['samples']}（成功 {summary['done']}、失败 {summary['failed']}、"
            f"缓存 {summary['cached']}）",
            f"花费 {summary_cost}｜"
            f"token 入 {summary['tokens_in']}/出 {summary['tokens_out']}",
            f"降级 {summary['degraded']}｜截断 {summary['truncated']}｜"
            f"通过率 {summary.get('pass_rate', 'n/a')}",
            f"trace：{summary.get('trace_file', 'n/a')}",
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="蒸馏完成",
            data=summary,
            lines=lines,
        )
        return EXIT_OK

    if args.distill_command == "status":
        state = distill.status(project_dir)
        state_cost = distill.format_cost_display(
            state["spend"], state["currency"], state.get("costs_by_currency")
        )
        lines = [
            f"done {state['done']}｜failed {state['failed']}｜cached {state['cached']}｜"
            f"花费 {state_cost}",
            f"token 入 {state['tokens_in']}/出 {state['tokens_out']}｜"
            f"trace {state['trace_file'] or '无'}",
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="蒸馏进度",
            data=state,
            lines=lines,
        )
        return EXIT_OK

    if args.distill_command == "report":
        text = distill.render_report(project_dir)
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="蒸馏报告",
            data={"report": text},
            lines=text.splitlines(),
        )
        return EXIT_OK

    result = distill.package_dataset(
        project_dir, args.version, to_training=args.to_training
    )
    lines = [
        f"{result['version']}：{result['rows']} 行 → {result['path']}",
        f"剔除 {result['excluded']} 条",
    ]
    training = result.get("training")
    if isinstance(training, dict):
        splits = training.get("splits") or {}
        lines.append(
            f"入训分片：{training.get('dir')} train/valid/test = "
            f"{splits.get('train')}/{splits.get('valid')}/{splits.get('test')}"
        )
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"已生成 {result['path']}",
        data=result,
        lines=lines,
    )
    return EXIT_OK


def _data_build_is_fresh(project_dir: Path, project: Any) -> bool:
    """检查 datasets/validated/dataset.yaml 是否已存在且与当前源数据 sha256 一致。"""
    meta_path = project_dir / "datasets" / "validated" / "dataset.yaml"
    if not meta_path.is_file():
        return False
    try:
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    if not isinstance(meta, dict):
        return False
    hashes = meta.get("hashes")
    if not isinstance(hashes, dict) or not hashes:
        return False
    source_rel = (
        project.data.sources[0].path
        if project.data.sources
        else "datasets/source/raw.jsonl"
    )
    source_path = project_dir / source_rel
    if not source_path.is_file():
        return False
    source_meta = meta.get("source")
    recorded_sha = source_meta.get("sha256") if isinstance(source_meta, dict) else None
    if isinstance(recorded_sha, str) and recorded_sha:
        digest = hashlib.sha256()
        with source_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != recorded_sha:
            return False
    return all(
        (project_dir / "datasets" / "validated" / f"{split}.jsonl").is_file()
        for split in ("train", "valid", "test")
    )


def _up_step_plan(
    project_dir: Path,
    project: Any,
    name: str,
    target_alias: str,
    run_eval: bool,
) -> list[dict[str, str]]:
    """构造 `ftflow up` 的确定性编排计划（只读，零副作用）。"""
    step0 = project.training.steps[0] if project.training.steps else None
    needs_select = step0 is not None and step0.precision is None
    data_fresh = _data_build_is_fresh(project_dir, project)
    select_cli = f"ftflow select {name} --apply" + (
        f" --target {target_alias}" if target_alias else ""
    )
    train_cli = (
        f"ftflow train {name} --target {target_alias}"
        if target_alias
        else f"ftflow train {name}"
    )
    step_precision = step0.precision if step0 else "-"
    return [
        {
            "step": "validate",
            "action": "run",
            "reason": "校验 project.yaml",
            "cli": f"ftflow validate {name}",
        },
        {
            "step": "select",
            "action": "run" if needs_select else "skip",
            "reason": (
                "Spec 尚未选型（precision 为空），自动应用硬件推荐"
                if needs_select
                else f"Spec 已有显式配置（precision={step_precision}），保留不覆盖"
            ),
            "cli": select_cli,
        },
        {
            "step": "data.build",
            "action": "skip" if data_fresh else "run",
            "reason": (
                "datasets/validated/dataset.yaml 已存在且与源数据一致，幂等跳过"
                if data_fresh
                else "数据分片未就绪或源数据已更新，执行构建"
            ),
            "cli": f"ftflow run {name}",
        },
        {
            "step": "audit",
            "action": "run",
            "reason": "R2 强制泄漏审计（require_splits=True）",
            "cli": f"ftflow audit {name}",
        },
        {
            "step": "train",
            "action": "run",
            "reason": f"向远端目标 {target_alias} 派发训练" if target_alias else "本机执行训练",
            "cli": train_cli,
        },
        {
            "step": "eval",
            "action": "run" if run_eval else "skip",
            "reason": "训练成功后执行基座 vs 微调评测" if run_eval else "未指定 --eval",
            "cli": f"ftflow eval {name}",
        },
    ]


def _confirm_remote_up(
    name: str,
    target_alias: str,
    *,
    yes: bool,
    as_json: bool,
    affirmations: frozenset[str],
) -> None:
    """远端 GPU 派发命中 R4 审批门：非交互或 --json 必须带 --yes，否则退码 6。"""
    if yes:
        return
    if as_json or not sys.stdin.isatty():
        raise FtwError(
            f"向远端目标 {target_alias} 派发训练命中 R4 审批门，需要确认",
            code=EXIT_APPROVAL,
            hint=f"确认成本后加 --yes 重跑：ftflow up {name} --target {target_alias} --yes",
        )
    sys.stderr.write(
        f"即将向远端目标 {target_alias} 派发工程 {name} 训练任务（R4 高成本动作）。"
        "输入 yes 继续："
    )
    sys.stderr.flush()
    answer = sys.stdin.readline().strip().lower()
    if answer not in affirmations:
        raise FtwError(
            f"已取消向远端目标 {target_alias} 派发训练",
            code=EXIT_APPROVAL,
            hint="如需继续请重新执行并输入 yes 或加 --yes",
        )


def _up_apply_select(
    root: Path, project_dir: Path, name: str, target_alias: str
) -> dict[str, Any]:
    chosen = generator.recommend_target(project_dir, target_alias or None)
    hw_profile = hardware.profile(chosen, root)
    recommendation = generator.project_recommendation(project_dir, hw_profile)
    if not recommendation.choices:
        raise FtwError(
            "没有可写入的主推荐（task 不受支持或候选都放不下）",
            code=EXIT_CONFIG,
            hint=f"先执行 ftflow select {name} 查看推荐警告",
        )
    diff = generator.apply_recommendation(project_dir, recommendation.choices[0], chosen)
    generator.save_recommend_card(
        root,
        name,
        {
            "project": name,
            "target": chosen,
            "applied": True,
            **recommendation.model_dump(mode="json"),
            "spec_diff": diff,
        },
    )
    return {
        "step": "select",
        "status": "ok",
        "target": chosen,
        "changes": len(diff.get("changes") or []),
    }


def cmd_up(args: argparse.Namespace, ctx: CliContext) -> int:
    """一键闭环编排：validate→select→data.build→audit→train（可选 --eval，ADR-0023）。"""
    root = ctx.project_root()
    project_dir = ctx.project_dir(args.name)
    target_alias = str(args.target or "").strip()
    val_errors = validate_project_file(project_dir / "project.yaml")
    if val_errors:
        raise FtwError(
            f"Spec 校验失败：{val_errors[0]}",
            code=EXIT_CONFIG,
            hint=f"先执行 ftflow validate {args.name}",
        )
    project, _ = load_project(project_dir / "project.yaml")
    plan = _up_step_plan(project_dir, project, args.name, target_alias, bool(args.run_eval))
    if args.dry_run:
        lines = [f"up 计划（dry-run，未执行）：{args.name}（目标 {target_alias or 'local'}）"]
        for item in plan:
            tag = "RUN " if item["action"] == "run" else "SKIP"
            lines.append(f"  [{tag}] {item['step']:<11} {item['reason']}")
            lines.append(f"         $ {item['cli']}")
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=f"up 计划已生成（dry-run，未执行）：{args.name}",
            data={
                "project": args.name,
                "dry_run": True,
                "target": target_alias or "local",
                "steps": plan,
            },
            lines=lines,
        )
        return EXIT_OK

    plan_by_step = {item["step"]: item for item in plan}
    executed: list[dict[str, Any]] = [{"step": "validate", "status": "ok"}]

    if plan_by_step["select"]["action"] == "run":
        executed.append(_up_apply_select(root, project_dir, args.name, target_alias))
    else:
        executed.append(
            {"step": "select", "status": "skipped", "reason": plan_by_step["select"]["reason"]}
        )

    if plan_by_step["data.build"]["action"] == "run":
        build_job = runner.run_build(root, project_dir, args.name)
        build_code = build_job.exit_code if build_job.exit_code is not None else EXIT_INTERNAL
        executed.append(
            {
                "step": "data.build",
                "status": build_job.status,
                "job_id": build_job.id,
                "exit_code": build_code,
            }
        )
        if build_code != EXIT_OK:
            ctx.emit(
                args.as_json,
                ok=False,
                code=build_code,
                message=f"up 在 data.build 失败（exit={build_code}）",
                data={"project": args.name, "dry_run": False, "steps": executed},
                lines=[f"data.build 失败（job {build_job.id}, exit={build_code}）"],
            )
            return build_code
    else:
        executed.append(
            {
                "step": "data.build",
                "status": "skipped",
                "reason": plan_by_step["data.build"]["reason"],
            }
        )

    leakage = audit.audit_overlaps(project_dir, require_splits=True)
    ctx.write_json(project_dir / "reports" / "leakage.json", leakage)
    if not leakage["ok"]:
        raise FtwError(
            str(leakage.get("message") or "无法核查评测集重叠"),
            code=int(leakage.get("exit_code", EXIT_LEAK)),
            hint="明细见 reports/leakage.json；修复数据分片重叠或缺失后重跑",
        )
    executed.append({"step": "audit", "status": "ok", "overlaps": 0})

    train_succeeded_locally = False
    if target_alias:
        _confirm_remote_up(
            args.name,
            target_alias,
            yes=bool(args.yes),
            as_json=bool(args.as_json),
            affirmations=ctx.confirm_affirmations,
        )
        deployed = orchestrate.deploy(root, args.name, target_alias)
        executed.append(
            {
                "step": "train",
                "status": "dispatched",
                "target": target_alias,
                "job_id": deployed.get("job_id"),
            }
        )
    else:
        train_job = runner.run_train(root, project_dir, args.name)
        train_code = train_job.exit_code if train_job.exit_code is not None else EXIT_INTERNAL
        executed.append(
            {
                "step": "train",
                "status": train_job.status,
                "job_id": train_job.id,
                "exit_code": train_code,
            }
        )
        if train_code != EXIT_OK:
            ctx.emit(
                args.as_json,
                ok=False,
                code=train_code,
                message=f"up 在 train 失败（exit={train_code}）",
                data={"project": args.name, "dry_run": False, "steps": executed},
                lines=[f"train 失败（job {train_job.id}, exit={train_code}）"],
            )
            return train_code
        train_succeeded_locally = True

    if args.run_eval:
        if train_succeeded_locally:
            eval_kind, eval_cmd, eval_argv = runner.describe_eval(project_dir)
            eval_job = runner.execute(root, project_dir, args.name, eval_kind, eval_cmd, eval_argv)
            eval_code = eval_job.exit_code if eval_job.exit_code is not None else EXIT_INTERNAL
            executed.append(
                {
                    "step": "eval",
                    "status": eval_job.status,
                    "job_id": eval_job.id,
                    "exit_code": eval_code,
                }
            )
            if eval_code != EXIT_OK:
                ctx.emit(
                    args.as_json,
                    ok=False,
                    code=eval_code,
                    message=f"up 在 eval 失败（exit={eval_code}）",
                    data={"project": args.name, "dry_run": False, "steps": executed},
                    lines=[f"eval 失败（job {eval_job.id}, exit={eval_code}）"],
                )
                return eval_code
        else:
            executed.append(
                {
                    "step": "eval",
                    "status": "skipped",
                    "reason": "远端训练后台运行中，回收产物后再运行 ftflow eval",
                }
            )

    lines = [f"up 完成：{args.name}（目标 {target_alias or 'local'}）"]
    for row in executed:
        suffix = f" ({row['job_id']})" if row.get("job_id") else ""
        lines.append(f"  {row['step']:<11} {row['status']}{suffix}")
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"up 完成：{args.name}",
        data={
            "project": args.name,
            "dry_run": False,
            "target": target_alias or "local",
            "steps": executed,
        },
        lines=lines,
    )
    return EXIT_OK
