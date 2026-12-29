"""ftflow CLI 运行与运维域命令：
run/train/retry/stop/status/daemon/logs/up/distill/target/deploy/image/serve/web。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from ftflow.adapters import container
from ftflow.core import (
    audit,
    generator,
    hardware,
    jobs,
    logs,
    runner,
    settings,
)
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_INTERNAL,
    EXIT_LEAK,
    EXIT_OK,
    FtwError,
)
from ftflow.core.generator import patch_lock
from ftflow.core.paths import assert_no_symlink_chain
from ftflow.core.spec import load_project, patch_spec
from ftflow.core.workspace import data_version, validate_project_file
from ftflow.deploy import dispatch, orchestrate, remote
from ftflow.supervisor import daemon as daemon_module
from ftflow.supervisor import service
from ftflow.supervisor.service import reap

from . import _desktop

if TYPE_CHECKING:
    from .main import CliContext

# 实时跟随的节奏：日志 0.5 秒读一次，状态表 2 秒刷一次。
FOLLOW_POLL_SECONDS = 0.5
WATCH_INTERVAL_SECONDS = 2.0

_SWEEP_LOG_RE = re.compile(
    r"^projects/([a-z][a-z0-9-]{1,38})/experiments/sweeps/[0-9a-f]{8}/exp-[0-9]{3,}/train\.log\Z"
)


def _preflight_lines(checks: list[runner.Check]) -> list[str]:
    """预检结果行：过了打勾，不过打叉并给下一步。"""
    lines = []
    for check in checks:
        lines.append(f"{'✓' if check.ok else '✗'} {check.code}  {check.message}")
        if not check.ok and check.hint:
            lines.append(f"    → {check.hint}")
    return lines


def cmd_train(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    options = runner.RunOptions(
        method=getattr(args, "method", None),
        allow_cpu=bool(getattr(args, "allow_cpu", False)),
    )
    target_alias = getattr(args, "target", "")
    if target_alias:
        return _cmd_train_remote(args, ctx, project_dir, options)
    kind, command, argv = runner.describe_train(project_dir)
    if getattr(args, "preflight", False):
        checks = runner.preflight(project_dir, options)
        failed = [check for check in checks if not check.ok]
        code = EXIT_OK if not failed else runner.PREFLIGHT_EXIT
        ctx.emit(
            args.as_json,
            ok=not failed,
            code=code,
            message="预检通过" if not failed else "预检未过",
            data={"checks": [asdict(check) for check in checks]},
            lines=_preflight_lines(checks),
        )
        return code
    if args.detach:
        job = ctx.start_detached(root, args.name, kind, command, argv=argv, options=options)
        lines = [
            f"job {job.id}  {job.status}",
            f"查看：ftflow status；日志：ftflow logs {job.id}",
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="训练已在后台启动",
            data=job.to_dict(),
            lines=lines,
        )
        return EXIT_OK
    job = runner.execute(root, project_dir, args.name, kind, command, argv, options=options)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [
        f"job {job.id}  {job.status}  exit={exit_code}",
        f"日志：{job.log_path}（ftflow logs {job.id}）",
    ]
    diagnosis = ctx.diagnosis_line(project_dir, job, exit_code)
    if diagnosis:
        lines.append(diagnosis)
    ctx.emit(
        args.as_json,
        ok=exit_code == 0,
        code=exit_code,
        message=f"训练 {job.status}",
        data=job.to_dict(),
        lines=lines,
    )
    return exit_code


def _cmd_train_remote(
    args: argparse.Namespace,
    ctx: CliContext,
    project_dir: Path,
    options: runner.RunOptions,
) -> int:
    """远端派发：同步工程、派任务、收产物（US-DEPLOY-003）。"""
    alias = getattr(args, "target", "")
    job = dispatch.dispatch_train(
        ctx.project_root(),
        project_dir,
        args.name,
        alias,
        method=options.method,
        detach=bool(args.detach),
    )
    if args.detach:
        lines = [
            f"job {job.id}  {job.status}",
            f"远端：{alias}",
            f"远端跑完后回收产物：ftflow target collect {alias} {job.id}",
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="已派到远端",
            data=job.to_dict(),
            lines=lines,
        )
        return EXIT_OK
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [
        f"job {job.id}  {job.status}  exit={exit_code}",
        f"远端：{alias}",
        f"日志：{job.log_path}（ftflow logs {job.id}）",
    ]
    ctx.emit(
        args.as_json,
        ok=exit_code == 0,
        code=exit_code,
        message=f"远端训练 {job.status}",
        data=job.to_dict(),
        lines=lines,
    )
    return exit_code


def cmd_retry(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    job = jobs.get_job(root, args.job_id)
    project_dir = root / "projects" / job.project
    job = runner.resume_job(root, project_dir, job.id)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [
        f"job {job.id}  {job.status}  exit={exit_code}",
        f"日志：{job.log_path}（ftflow logs {job.id}）",
    ]
    ctx.emit(
        args.as_json,
        ok=exit_code == 0,
        code=exit_code,
        message=f"任务 {job.status}",
        data=job.to_dict(),
        lines=lines,
    )
    return exit_code


def cmd_stop(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    job = jobs.get_job(root, args.job_id)
    if job.kind == runner.KIND_TRAIN_REMOTE:
        return _cmd_stop_remote(args, ctx, root, job)
    result = service.stop_job(root, args.job_id, args.grace)
    how = (
        "已强杀进程组"
        if result["forced"]
        else ("已发 SIGTERM 并等它退出" if result["signalled"] else "进程已不在")
    )
    lines = [f"任务 {result['job_id']} 已取消（pgid {result['pgid']}）：{how}"]
    if result["forced"]:
        lines.append("宽限期内没退出，已升级到 SIGKILL；checkpoint 可能不完整")
    ctx.emit(
        args.as_json, ok=True, code=EXIT_OK, message="任务已停止", data=result, lines=lines
    )
    return EXIT_OK


def _cmd_stop_remote(
    args: argparse.Namespace, ctx: CliContext, root: Path, job: jobs.Job
) -> int:
    """停远端任务：让 agent 停（SIGTERM→宽限→SIGKILL），产物尽量回收。"""
    project_dir = root / "projects" / job.project
    alias = dispatch.alias_of(project_dir, job)
    result = dispatch.stop_remote(root, alias, job.id)
    files = result.get("files") or []
    lines = [
        f"远端任务 {job.id} 已停止（目标 {alias}）",
        f"回收产物：{len(files)} 个文件",
    ]
    ctx.emit(
        args.as_json, ok=True, code=EXIT_OK, message="远端任务已停止", data=result, lines=lines
    )
    return EXIT_OK


def cmd_serve(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    kind, command, argv = runner.describe_serve(project_dir, args.port)
    if args.detach:
        job = ctx.start_detached(root, args.name, kind, command, argv=argv, port=args.port)
        lines = [
            f"job {job.id}  {job.status}",
            f"探活：curl -fsS http://{runner.SERVE_HOST}:{args.port}/health",
            "停止：ftflow status 查 pid 后 kill",
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="推理服务已在后台启动",
            data=job.to_dict(),
            lines=lines,
        )
        return EXIT_OK
    job = runner.execute(root, project_dir, args.name, kind, command, argv)
    code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    ctx.emit(
        args.as_json,
        ok=code == EXIT_OK,
        code=code,
        message=f"服务退出（{job.status}）",
        data=job.to_dict(),
        lines=[f"job {job.id}  {job.status}  exit={code}"],
    )
    return code


def _web_startup_lines(url: str, static: Path | None, token: str) -> list[str]:
    lines = [
        f"控制台：{url}",
        "控制面 API：/api/health /api/projects /api/settings /api/doctor",
    ]
    if static:
        lines.append(f"前端：{url}/（静态目录 {static}）")
    else:
        lines.append("前端未托管：web/ 跑 pnpm build 后自动生效，或用 pnpm dev")
    if not token:
        lines.append("未设 token：只绑本机，不要 --host 0.0.0.0")
    return lines


def _resolve_web_token(cli_token: str | None) -> str:
    """解析 Web 控制面令牌（CLI 优先，环境兜底），拒绝任何控制字符。"""
    raw_cli = cli_token or ""
    raw_env = os.environ.get("FTFLOW_WEB_TOKEN", "")
    # 仅剥离普通空格后再判空/校验，防止 .strip() 吞掉尾随 \r\n 等控制字符。
    raw_token = raw_cli if raw_cli.strip(" ") else raw_env
    if any(ord(ch) < 32 or ord(ch) == 0x7F for ch in raw_token):
        raise FtwError("访问令牌不得包含控制字符", code=EXIT_CONFIG)
    return raw_token.strip(" ")


def cmd_web(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    if not (root / "ftflow.yaml").is_file():
        raise FtwError("workspace 未初始化", hint="先 ftflow init")
    is_loopback = args.host in _desktop.LOOPBACK_HOSTS
    # CLI --token 优先；允许经 FTFLOW_WEB_TOKEN 传入，避免桌面壳把令牌暴露在 ps argv。
    token = _resolve_web_token(args.token)
    if not is_loopback and not token:
        raise FtwError(
            "非本机监听必须带 --token",
            hint="本机调试保持默认 127.0.0.1；对外暴露时加 --token 或设置 FTFLOW_WEB_TOKEN",
        )
    app_mode = bool(getattr(args, "app", False))
    open_browser = bool(getattr(args, "open", False))
    if (app_mode or open_browser) and not is_loopback:
        raise FtwError(
            "--app/--open 仅允许监听本机回环地址（127.0.0.1 / localhost / ::1）",
            code=EXIT_CONFIG,
            hint="去掉 --app/--open，或将 --host 改回 127.0.0.1",
        )
    from ftflow.api.app import create_app

    static = ctx.resolve_static(args.static)
    if app_mode or open_browser:
        url = _desktop.format_loopback_url(args.host, args.port)
    elif is_loopback and ":" in args.host:
        url = f"http://[{args.host}]:{args.port}"
    else:
        url = f"http://{args.host}:{args.port}"
    lines = _web_startup_lines(url, static, token)
    ctx.emit(args.as_json, ok=True, code=EXIT_OK, message="Web 控制台启动中", lines=lines)
    import uvicorn

    stop_event = threading.Event()
    if app_mode or open_browser:
        _desktop.start_ui_launcher(url, app_mode=app_mode, stop_event=stop_event)
    try:
        uvicorn.run(
            create_app(root, token or None, static),
            host=args.host,
            port=args.port,
            log_level="warning",
        )
    finally:
        # 退出时只停 UI 启动线程，绝不触碰任何在跑训练任务（R1）。
        stop_event.set()
    return EXIT_OK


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


def cmd_deploy(args: argparse.Namespace, ctx: CliContext) -> int:
    args.action = "deploy"
    return cmd_remote(args, ctx)


def cmd_remote(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    if args.action == "list":
        targets = remote.list_remotes(root)
        if not targets:
            ctx.emit(
                args.as_json,
                ok=True,
                code=EXIT_OK,
                message="还没有远程目标",
                data={},
                lines=["还没有远程目标；ftflow target add <alias> --host <host>"],
            )
            return EXIT_OK
        public_targets = {
            alias: {key: value for key, value in record.items() if key != "key"}
            for alias, record in targets.items()
        }
        rows = [
            f"{alias}  {self_['user']}@{self_['host']}:{self_['port']}"
            for alias, self_ in public_targets.items()
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=f"{len(rows)} 个远程目标",
            data=public_targets,
            lines=rows,
        )
        return EXIT_OK
    if not args.alias:
        raise FtwError(
            f"target {args.action} 需要别名",
            hint="ftflow target add lab --host 10.0.0.5",
        )
    if args.action == "add":
        record = remote.add_remote(
            root, args.alias, args.host, args.user, args.port, args.key or None
        )
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=f"远程目标已添加：{args.alias}",
            data=record,
            lines=[f"{args.alias}  {record['user']}@{record['host']}:{record['port']}"],
        )
        return EXIT_OK
    if args.action == "remove":
        remote.remove_remote(root, args.alias)
        ctx.emit(args.as_json, ok=True, code=EXIT_OK, message=f"已删除：{args.alias}")
        return EXIT_OK
    if args.action == "test":
        remote.ensure_host_key(root, args.alias, accept_new=bool(args.accept_new_host_key))
        result = remote.probe(root, args.alias, with_hardware=True)
        lines = [
            f"{result['alias']}  {result['host']}  {result['system']}",
            f"python：{result['python']}",
            f"GPU 工具：{result['gpu'] or '无'}；"
            f"agent 目录：{'存在' if result['agent_dir_exists'] else '不存在'}",
        ]
        ctx.emit(args.as_json, ok=True, code=EXIT_OK, message="探测完成", data=result, lines=lines)
        return EXIT_OK
    if args.action == "status":
        payload = remote.status(root, args.alias)
        if not payload.get("installed", True):
            lines = [f"{args.alias}：agent 未安装；ftflow target deploy {args.alias}"]
        elif payload.get("running"):
            lines = [
                f"{args.alias}：running  pid={payload['pid']}  "
                f"port={payload['port']}  version={payload.get('version') or '未知'}"
            ]
        else:
            lines = [f"{args.alias}：stopped（进程已退出）"]
        ctx.emit(
            args.as_json, ok=True, code=EXIT_OK, message="agent 状态", data=payload, lines=lines
        )
        return EXIT_OK
    if args.action == "deploy":
        remote.ensure_host_key(root, args.alias, accept_new=bool(args.accept_new_host_key))
        result = remote.deploy(
            root,
            args.alias,
            python=args.python or None,
            port=args.agent_port,
            force=args.force,
            unit=args.unit,
        )
        pre = result["preflight"]
        lines = [
            f"{args.alias}：{result['status']}（{result['action']}）",
            f"python：{result['python']}",
            f"agent：127.0.0.1:{result['port']}（控制面经 ssh 远端命令访问，不对外监听）",
            f"托管：{result.get('unit', 'nohup')}",
            f"环境：{pre['system']} {pre['arch']}  "
            f"磁盘 {pre['disk_kb'] // 1024} MiB  "
            f"容器 {pre['runtime'] or '无'}  GPU {pre['gpu'] or '无'}",
        ]
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=f"agent {result['status']}",
            data=result,
            lines=lines,
        )
        return EXIT_OK
    if args.action == "collect":
        if not args.job_id:
            raise FtwError(
                "collect 需要任务 id",
                hint=f"ftflow target collect {args.alias} <job-id>",
            )
        result = dispatch.collect(root, args.alias, args.job_id)
        files = result.get("files") or []
        fetched = sum(1 for row in files if row.get("status") == "ok")
        lines = [
            f"job {result['job_id']}  {result['status']}  exit={result['exit_code']}",
            f"回传产物：{fetched}/{len(files)} 个文件",
        ]
        for row in files:
            if row.get("status") != "ok":
                lines.append(f"  {row.get('status')}  {row.get('path')}")
        code = int(result.get("exit_code") or 0)
        if result["status"] == "running":
            code = EXIT_OK
        ctx.emit(
            args.as_json,
            ok=result["status"] not in {"failed", "lost"},
            code=code,
            message=f"远端任务 {result['status']}",
            data=result,
            lines=lines,
        )
        return code
    target = remote.get_remote(root, args.alias)
    commands = remote.install_plan(target, Path.cwd())
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message="agent 安装命令（未执行）",
        data={"commands": commands},
        lines=commands,
    )
    return EXIT_OK


def cmd_image(args: argparse.Namespace, ctx: CliContext) -> int:
    if args.action == "build":
        image = container.build_image()
        digest = container.image_digest(image)
        lines = [f"镜像已构建：{image}"]
        if digest:
            lines.append(f"digest：{digest}")
        else:
            lines.append("拿不到 digest：这个镜像没被钉住，跑起来可能不是同一份")
        name = getattr(args, "name", "")
        if name and digest:
            project_dir = ctx.project_dir(name)
            patch_spec(project_dir, {"runtime": {"image": image, "image_digest": digest}})
            patch_lock(project_dir, {"image": image, "image_digest": digest})
            lines.append(f"已把 digest 钉进 {name} 的 Spec（runtime.image_digest）")
        elif name:
            lines.append(f"没拿到 digest，{name} 的 Spec 没有改动")
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message=f"镜像已构建：{image}",
            data={"image": image, "digest": digest, "project": name or None},
            lines=lines,
        )
        return EXIT_OK
    raise FtwError(f"未知动作：{args.action}", hint="当前只支持 build")


def cmd_run(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    use_container = bool(getattr(args, "container", False))
    kind, command, argv = runner.describe_build(project_dir, use_container)
    notice = container.gpu_notice() if use_container else ""
    if args.detach:
        job = ctx.start_detached(root, args.name, kind, command)
        lines = [
            f"job {job.id}  {job.status}",
            f"查看：ftflow status；日志：ftflow logs {job.id}",
        ]
        if notice:
            lines.append(f"提示：{notice}")
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="已在后台启动",
            data=job.to_dict(),
            lines=lines,
        )
        return EXIT_OK

    job = runner.execute(root, project_dir, args.name, kind, command, argv)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [
        f"job {job.id}  {job.status}  exit={exit_code}",
        f"日志：{job.log_path}（ftflow logs {job.id}）",
    ]
    version = data_version(project_dir)
    if version:
        lines.append(f"数据版本：{version}（datasets/processed/{version}）")
    diagnosis = ctx.diagnosis_line(project_dir, job, exit_code)
    if diagnosis:
        lines.append(diagnosis)
    if notice:
        lines.append(f"提示：{notice}")
    ctx.emit(
        args.as_json,
        ok=exit_code == 0,
        code=exit_code,
        message=f"任务 {job.status}",
        data=job.to_dict(),
        lines=lines,
    )
    return exit_code


def _job_metrics(root: Path, job: jobs.Job) -> dict[str, Any]:
    """一个任务的进度指标（PRD US-RUN-002）。"""
    return runner.job_metrics(root, runner.MetricSource.of(job))


def _status_lines(
    rows: list[jobs.Job], reaped: int, metrics: dict[str, dict[str, Any]]
) -> list[str]:
    """任务表：一眼看清每个任务跑到哪了。"""
    lines: list[str] = []
    if reaped:
        lines.append(f"回收 {reaped} 个失联任务（进程已退出但未收尾）")
    lines.append(
        f"{'ID':<26}{'PROJECT':<18}{'KIND':<26}{'STATUS':<11}{'STEP':<8}"
        f"{'LOSS':<10}{'VRAM(MiB)':<10}EXIT"
    )
    if not rows:
        lines.append("还没有任务；用 ftflow run <name> 跑一次")
    for row in rows:
        item = metrics.get(row.id, {})
        loss = item.get("loss")
        step = item.get("steps")
        loss_text = f"{loss:.4f}" if isinstance(loss, (int, float)) else ""
        step_text = str(step) if isinstance(step, int) else ""
        peak = item.get("vram_mib")
        vram_text = str(peak) if isinstance(peak, int) else ""
        lines.append(
            f"{row.id:<26}{row.project:<18}{row.kind:<26}{row.status:<11}"
            f"{step_text:<8}{loss_text:<10}{vram_text:<10}"
            f"{'' if row.exit_code is None else row.exit_code}"
        )
    return lines


def _watch_status(args: argparse.Namespace, ctx: CliContext) -> int:
    """持续刷新任务表：终端里清屏重画，接到管道里就一行行追加。"""
    root = ctx.project_root()
    try:
        while True:
            reaped = reap(root)
            rows = jobs.list_jobs(root, args.limit)
            metrics = {row.id: _job_metrics(root, row) for row in rows}
            if sys.stdout.isatty():
                sys.stdout.write("\033[2J\033[H")
            for line in _status_lines(rows, len(reaped), metrics):
                sys.stdout.write(line + "\n")
            sys.stdout.flush()
            time.sleep(WATCH_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        return EXIT_OK


def _daemon_lines(payload: dict[str, Any]) -> list[str]:
    """托管任务渲染成人看的行：容器 ID 与心跳年龄。"""
    lines: list[str] = []
    for item in payload.get("managed") or []:
        cid = item.get("container_id") or item.get("container") or "—"
        age = item.get("heartbeat_age_s")
        beat = f"心跳 {age} 秒前" if isinstance(age, int) else "心跳未知"
        phase = item.get("phase") or "—"
        lines.append(
            f"  {item.get('job_id')}  {item.get('project')}  {item.get('kind')}"
            f"  容器 {cid}  {beat}（{phase}）"
        )
    return lines


def cmd_daemon(args: argparse.Namespace, ctx: CliContext) -> int:
    """常驻 supervisor：起、停、看（US-MGR-002）。"""
    root = ctx.project_root()
    if args.daemon_command == "start":
        payload = daemon_module.start(root)
        head = (
            f"supervisor 已在跑（PID {payload['pid']}）"
            if payload["status"] == "already_running"
            else f"supervisor 已启动（PID {payload['pid']}）"
        )
        lines = [head, f"托管任务：{payload['managed_count']}（在跑的容器没重启，只重新挂心跳）"]
        lines.extend(_daemon_lines(payload))
        ctx.emit(args.as_json, ok=True, code=EXIT_OK, message=head, data=payload, lines=lines)
        return EXIT_OK
    if args.daemon_command == "stop":
        payload = daemon_module.stop(root)
        head = f"supervisor 已停止（PID {payload['pid']}）；在跑的任务没动，它们是独立会话"
        ctx.emit(args.as_json, ok=True, code=EXIT_OK, message=head, data=payload, lines=[head])
        return EXIT_OK
    payload = daemon_module.status(root)
    if not payload["running"]:
        lines = [f"supervisor 没在跑：{payload.get('reason', '')}"]
    else:
        lines = [
            f"supervisor 运行中（PID {payload['pid']}，启动于 {payload.get('started_at')}）",
            f"托管任务：{payload['managed_count']}",
        ]
        lines.extend(_daemon_lines(payload))
    ctx.emit(args.as_json, ok=True, code=EXIT_OK, message=lines[0], data=payload, lines=lines)
    return EXIT_OK


def cmd_status(args: argparse.Namespace, ctx: CliContext) -> int:
    is_compact = bool(getattr(args, "compact", False))
    if args.watch and (args.as_json or is_compact):
        flag = "--compact" if is_compact else "--json"
        raise FtwError(
            f"{flag} 不能与 --watch 同用：监视是连续输出，没法装进一个信封",
            code=EXIT_CONFIG,
        )
    if args.watch:
        # 监视模式不看有没有任务：任务可能是刚开始跑的。
        return _watch_status(args, ctx)
    root = ctx.project_root()
    reaped = reap(root)
    rows = jobs.list_jobs(root, args.limit)
    if not rows:
        ctx.emit(
            args.as_json,
            ok=True,
            code=EXIT_OK,
            message="还没有任务",
            data=[],
            lines=["还没有任务；用 ftflow run <name> 跑一次"],
        )
        return EXIT_OK
    metrics = {row.id: _job_metrics(root, row) for row in rows}
    lines = _status_lines(rows, len(reaped), metrics)
    data = []
    for row in rows:
        payload = row.to_dict()
        payload["metrics"] = metrics.get(row.id, {})
        data.append(payload)
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=f"{len(rows)} 个任务",
        data=data,
        lines=lines,
    )
    return EXIT_OK


def _follow_log(root: Path, job: jobs.Job, path: Path) -> int:
    """跟日志：按字节增量读，任务终态后自己收尾；Ctrl-C 也算正常结束。"""
    extra_secrets = settings.secret_values_for_scrub(root)
    position = path.stat().st_size
    buffer = ""
    try:
        while True:
            text, position = logs.read_new(path, position)
            if text:
                buffer += text
                *complete, buffer = buffer.split("\n")
                for line in complete:
                    sys.stdout.write(settings.scrub_secrets(line, extra_secrets) + "\n")
                sys.stdout.flush()
                continue
            try:
                current = jobs.get_job(root, job.id)
            except FtwError:
                return EXIT_OK
            if current.status in jobs.TERMINAL_STATUSES:
                return EXIT_OK
            time.sleep(FOLLOW_POLL_SECONDS)
    except KeyboardInterrupt:
        return EXIT_OK


def _validated_cli_log_path(root: Path, job: jobs.Job) -> Path:
    raw_text = str(job.log_path or "")
    if not raw_text or Path(raw_text).is_absolute():
        raise FtwError(f"日志路径非法：{raw_text}", code=EXIT_CONFIG)
    if "\\" in raw_text or ".." in Path(raw_text).parts:
        raise FtwError(f"日志路径非法：{raw_text}", code=EXIT_CONFIG)
    sweep_match = _SWEEP_LOG_RE.fullmatch(raw_text)
    if sweep_match is not None:
        if sweep_match.group(1) != job.project:
            raise FtwError(f"日志路径越出工程范围：{raw_text}", code=EXIT_CONFIG)
        boundary = root / "projects"
    else:
        boundary = root / "state" / "logs"
    assert_no_symlink_chain(boundary, root)
    path = assert_no_symlink_chain(root / raw_text, boundary)
    if not path.is_relative_to(boundary.resolve()):
        raise FtwError(f"日志路径越出允许目录：{raw_text}", code=EXIT_CONFIG)
    return path


def cmd_logs(args: argparse.Namespace, ctx: CliContext) -> int:
    is_compact = bool(getattr(args, "compact", False))
    if args.follow and (args.as_json or is_compact):
        flag = "--compact" if is_compact else "--json"
        raise FtwError(
            f"{flag} 不能与 -f 同用：跟随是连续输出，没法装进一个信封",
            code=EXIT_CONFIG,
        )
    root = ctx.project_root()
    job = jobs.get_job(root, args.job_id)
    path = _validated_cli_log_path(root, job)
    if not path.is_file():
        raise FtwError(f"日志还没写：{job.log_path}", hint=f"任务状态 {job.status}")
    extra_secrets = settings.secret_values_for_scrub(root)
    tail = [
        settings.scrub_secrets(line, extra_secrets)
        for line in logs.tail_lines(path, args.lines)
    ]
    ctx.emit(
        args.as_json,
        ok=True,
        code=EXIT_OK,
        message=job.log_path,
        data={"job": job.to_dict(), "lines": tail},
        lines=tail,
    )
    if args.follow:
        return _follow_log(root, job, path)
    return EXIT_OK
