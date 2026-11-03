"""ftflow CLI：工程生命周期（init/new/list/validate/show/verify/regenerate）、
执行（run/train/status/logs/retry）与工程管理（save/archive/image）。

M0 只做骨架与校验；执行、蒸馏、远程等命令按模块 PRD 后续落地。
输出统一 {ok, code, message, hint, data}，便于 GUI 与脚本复用（见 PRD §10.4）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ftflow import __version__
from ftflow.adapters import container
from ftflow.core import audit, importer, jobs, report, runner, sweep, vcs
from ftflow.core.compiler import compile_plan
from ftflow.core.errors import FtwError
from ftflow.core.generator import plan_regeneration
from ftflow.core.spec import load_project
from ftflow.core.verify import CHECKS, summarize, verify_project
from ftflow.core.workspace import (
    init_workspace,
    list_projects,
    new_project,
    validate_project_file,
    workspace_root,
)
from ftflow.deploy import remote
from ftflow.supervisor.service import reap, start_detached

EXIT_OK = 0
EXIT_INTERNAL = 9
EXIT_CONFIG = 2
EXIT_LEAK = 11
EXIT_VERIFY = 12


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ftflow", description="Agent-native 微调工程平台（M0 骨架）"
    )
    parser.add_argument("--version", action="version", version=f"ftflow {__version__}")
    parser.add_argument("--json", action="store_true", dest="as_json", help="输出 JSON 信封")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="初始化 workspace")
    p_init.add_argument("--name", default=None, help="workspace 名，默认取目录名")

    p_new = sub.add_parser("new", help="从数据或目标生成工程骨架")
    p_new.add_argument("name", help="工程名，小写字母开头，可含数字与连字符")
    p_new.add_argument("--goal", default=None, help="一句话目标，写进 project.yaml")
    p_new.add_argument("--model", default=None, help="基座模型 id，默认 Qwen/Qwen2.5-0.5B-Instruct")

    sub.add_parser("list", help="列出 workspace 内的工程")

    p_val = sub.add_parser("validate", help="校验 project.yaml")
    p_val.add_argument("names", nargs="*", help="工程名；缺省校验全部")

    p_show = sub.add_parser("show", help="查看工程概览或编译后的执行计划")
    p_show.add_argument("name", help="工程名")
    p_show.add_argument("--plan", action="store_true", help="打印编译后的步骤 DAG 与缓存键")

    p_verify = sub.add_parser("verify", help="验收生成物契约 G1–G5（失败退出码 12）")
    p_verify.add_argument("name", nargs="?", help="工程名；缺省验收全部")
    p_verify.add_argument("--standalone", action="store_true", help="加上 G3/G5：拷走平台仍可运行")

    p_regen = sub.add_parser("regenerate", help="按当前 Spec 重新渲染；改动写 .ftflow-new，不覆盖")
    p_regen.add_argument("name", help="工程名")

    p_run = sub.add_parser("run", help="执行一次数据构建并记入 JobStore")
    p_run.add_argument("name", help="工程名")
    p_run.add_argument(
        "--detach", action="store_true", help="后台执行，立即返回；用 status/logs 查看"
    )
    p_run.add_argument("--container", action="store_true", help="用 podman 镜像执行（ADR-0002）")

    p_train = sub.add_parser("train", help="用 LLaMA-Factory 执行训练配方")
    p_train.add_argument("name", help="工程名")
    p_train.add_argument("--detach", action="store_true", help="后台执行，立即返回")

    p_save = sub.add_parser("save", help="提交工程内的文本改动")
    p_save.add_argument("name", help="工程名")
    p_save.add_argument("-m", "--message", default="chore: ftflow save", help="提交说明")

    p_archive = sub.add_parser("archive", help="给工程打归档 tag（要求工作树干净）")
    p_archive.add_argument("name", help="工程名")

    p_retry = sub.add_parser("retry", help="人工重试一个 failed 任务（原地回到 queued）")
    p_retry.add_argument("job_id", help="任务 id")

    p_eval = sub.add_parser("eval", help="评测基座与 adapter，写 reports/evaluation.json")
    p_eval.add_argument("name", help="工程名")
    p_eval.add_argument("--detach", action="store_true", help="后台执行，立即返回")

    p_serve = sub.add_parser("serve", help="起推理服务（/health 与 /v1/chat/completions）")
    p_serve.add_argument("name", help="工程名")
    p_serve.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    p_serve.add_argument("--detach", action="store_true", help="后台执行，立即返回")

    p_web = sub.add_parser("web", help="启动本地 Web 控制台（只读 API）")
    p_web.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机")
    p_web.add_argument("--port", type=int, default=8000, help="端口，默认 8000")
    p_web.add_argument("--token", default="", help="Bearer token；非本机监听时必须给")
    p_web.add_argument("--static", default="", help="前端 dist 目录；默认自动找仓库 web/dist")

    p_import = sub.add_parser("import", help="导入现有数据（jsonl/json/csv → datasets/source）")
    p_import.add_argument("name", help="工程名")
    p_import.add_argument("--source", required=True, help="数据文件路径")
    p_import.add_argument("--format", default="", choices=["", "jsonl", "json", "csv"])

    p_remote = sub.add_parser("remote", help="远程目标：SSH 探测与 agent 安装")
    p_remote.add_argument("action", choices=["add", "list", "probe", "remove", "plan"])
    p_remote.add_argument("alias", nargs="?", help="目标别名（list 时忽略）")
    p_remote.add_argument("--host", default="", help="主机名或 IP")
    p_remote.add_argument("--user", default="root", help="SSH 用户，默认 root")
    p_remote.add_argument("--port", type=int, default=22, help="SSH 端口，默认 22")
    p_remote.add_argument("--key", default="", help="私钥路径，默认走 ssh-agent")

    p_sweep = sub.add_parser("sweep", help="换模型/配方跑多组，失败不阻塞，出对比表")
    p_sweep.add_argument("name", help="工程名")
    p_sweep.add_argument("--models", default="", help="逗号分隔的模型 id 或本地路径")
    p_sweep.add_argument("--recipes", default="", help="recipes/ 下的配方名，逗号分隔")
    p_sweep.add_argument("--fail-fast", action="store_true", help="任一组合失败即停")
    p_sweep.add_argument("--report", default="", metavar="KEY", help="只打印已有 sweep 报告")

    p_audit = sub.add_parser("audit", help="训练集与评测集重叠审计，重叠时退出码 11")
    p_audit.add_argument("name", help="工程名")

    p_report = sub.add_parser("report", help="从 evaluation.json 生成 markdown 报告")
    p_report.add_argument("name", help="工程名")

    p_image = sub.add_parser("image", help="管理运行镜像")
    p_image.add_argument("action", choices=["build"], help="build：构建 ftflow-runtime 镜像")

    p_status = sub.add_parser("status", help="查看最近任务")
    p_status.add_argument("--limit", type=int, default=20, help="条数，默认 20")

    p_logs = sub.add_parser("logs", help="查看任务日志")
    p_logs.add_argument("job_id", help="任务 id")
    p_logs.add_argument("-n", "--lines", type=int, default=50, help="末尾行数，默认 50")
    return parser


def _emit(as_json: bool, *, ok: bool, code: int, message: str, hint: str | None = None,
          data: Any = None, lines: list[str] | None = None) -> None:
    if as_json:
        print(json.dumps({"ok": ok, "code": code, "message": message, "hint": hint, "data": data},
                         ensure_ascii=False))
        return
    if lines:
        print("\n".join(lines))
    else:
        print(message)
    if hint:
        print(f"提示：{hint}", file=sys.stderr)


def _cmd_init(args: argparse.Namespace) -> int:
    root = Path.cwd()
    name = args.name or root.name
    _, created = init_workspace(root, name)
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"workspace 已就绪：{root}",
          data={"root": str(root), "created": [str(p) for p in created]},
          lines=[f"workspace 已就绪：{root}", f"新建 {len(created)} 项；下一步：ftflow new <name>"])
    return EXIT_OK


def _project_root() -> Path:
    return workspace_root(Path.cwd())


def _cmd_new(args: argparse.Namespace) -> int:
    root = _project_root()
    model = args.model or "Qwen/Qwen2.5-0.5B-Instruct"
    target = new_project(root, args.name, args.goal, model)
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"工程已生成：{target.relative_to(root)}",
          data={"path": str(target)},
          lines=[f"工程已生成：{target.relative_to(root)}",
                 f"下一步：ftflow validate {args.name}"])
    return EXIT_OK


def _cmd_list(args: argparse.Namespace) -> int:
    rows = list_projects(_project_root())
    if not rows:
        _emit(args.as_json, ok=True, code=EXIT_OK, message="还没有工程", data=rows,
              lines=["还没有工程；用 ftflow new <name> 生成一个"])
        return EXIT_OK
    lines = [f"{'NAME':<24}{'VERSION':<10}STATUS"] + [
        f"{row['name']:<24}{row['version']:<10}{row['status']}" for row in rows
    ]
    _emit(
        args.as_json, ok=True, code=EXIT_OK, message=f"{len(rows)} 个工程", data=rows, lines=lines
    )
    return EXIT_OK


def _cmd_validate(args: argparse.Namespace) -> int:
    root = _project_root()
    names = args.names or [row["name"] for row in list_projects(root)]
    if not names:
        raise FtwError("没有可校验的工程", hint="先运行 ftflow new <name>")
    failures = 0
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
    code = EXIT_CONFIG if failures else EXIT_OK
    _emit(args.as_json, ok=failures == 0, code=code,
          message=f"{failures} 个工程校验失败" if failures else "全部通过",
          data={"failed": failures}, lines=lines)
    return code


def _cmd_show(args: argparse.Namespace) -> int:
    root = _project_root()
    path = root / "projects" / args.name / "project.yaml"
    if not path.is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    project, errors = load_project(path)
    if errors:
        raise FtwError(f"工程校验失败：{errors[0]}", hint="先运行 ftflow validate <name>")
    plan = compile_plan(project)
    if not args.plan:
        lines = [
            f"name:  {project.metadata.name}",
            f"goal:  {project.metadata.goal}",
            f"model: {project.model.id}",
            f"steps: {len(plan.steps)}（ftflow show {args.name} --plan 看明细）",
        ]
        _emit(args.as_json, ok=True, code=EXIT_OK, message=f"工程 {args.name}", data=plan.to_dict(),
              lines=lines)
        return EXIT_OK
    lines = [f"PLAN {project.metadata.name}  {len(plan.steps)} 步",
             f"{'STEP':<26}{'KIND':<8}{'CACHE':<18}DEPENDS"]
    lines += [f"{step.id:<26}{step.kind:<8}{step.cache_key:<18}{','.join(step.depends_on) or '-'}"
              for step in plan.steps]
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"{len(plan.steps)} 步", data=plan.to_dict(),
          lines=lines)
    return EXIT_OK


EXIT_VERIFY = 12


def _cmd_verify(args: argparse.Namespace) -> int:
    root = _project_root()
    names = [args.name] if args.name else [row["name"] for row in list_projects(root)]
    if not names:
        raise FtwError("没有可验收的工程", hint="先运行 ftflow new <name>")
    lines: list[str] = []
    failed = 0
    for name in names:
        issues = verify_project(root / "projects" / name)
        grouped = summarize(issues)
        if not args.standalone:
            issues = [issue for issue in issues if issue.check in {"SPEC", "G1", "G2", "G4"}]
        status = "PASS" if not issues else "FAIL"
        failed += 0 if not issues else 1
        title = f"{status} {name}" + ("（standalone）" if args.standalone else "")
        lines.append(title)
        for check in CHECKS:
            if not args.standalone and check in {"G3", "G5"}:
                continue
            problems = grouped.get(check, [])
            lines.append(f"  {'OK  ' if not problems else 'FAIL'} {check}")
            lines.extend(f"       {problem}" for problem in problems)
    code = EXIT_VERIFY if failed else EXIT_OK
    _emit(args.as_json, ok=failed == 0, code=code,
          message=f"{failed} 个工程未通过" if failed else "全部通过",
          data={"failed": failed, "standalone": bool(args.standalone)}, lines=lines)
    return code


def _cmd_regenerate(args: argparse.Namespace) -> int:
    root = _project_root()
    target = root / "projects" / args.name
    path = target / "project.yaml"
    if not path.is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    project, errors = load_project(path)
    if errors:
        raise FtwError(f"工程校验失败：{errors[0]}", hint="先运行 ftflow validate <name>")
    plan = plan_regeneration(target, project)
    for relative, body in plan.added.items():
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
        if relative.endswith(".sh"):
            dest.chmod(0o755)
    pending: list[str] = []
    for relative, (_, fresh) in plan.changed.items():
        dest = target / f"{relative}.ftflow-new"
        dest.write_text(fresh, encoding="utf-8")
        pending.append(str(dest.relative_to(root)))
    lines = [
        f"新增 {len(plan.added)} 项，改动 {len(plan.changed)} 项，"
        f"未变 {len(plan.unchanged)} 项"
    ]
    lines += [f"  + {relative}" for relative in plan.added]
    lines += [f"  ~ {relative} → {relative}.ftflow-new" for relative in plan.changed]
    if pending:
        lines.append("未覆盖原文件；对比后再决定是否合并：")
        lines += [f"  diff -u {relative} {relative}.ftflow-new" for relative in plan.changed]
    _emit(args.as_json, ok=True, code=EXIT_OK, message="重新生成完成",
          data={"added": sorted(plan.added), "changed": sorted(plan.changed),
                "unchanged": list(plan.unchanged)}, lines=lines)
    return EXIT_OK


def _cmd_train(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    kind, command, argv = runner.describe_train(project_dir)
    if args.detach:
        job = start_detached(root, args.name, kind, command)
        lines = [f"job {job.id}  {job.status}", f"查看：ftflow status；日志：ftflow logs {job.id}"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="训练已在后台启动",
              data=job.to_dict(), lines=lines)
        return EXIT_OK
    job = runner.execute(root, project_dir, args.name, kind, command, argv)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [f"job {job.id}  {job.status}  exit={exit_code}",
             f"日志：{job.log_path}（ftflow logs {job.id}）"]
    _emit(args.as_json, ok=exit_code == 0, code=exit_code, message=f"训练 {job.status}",
          data=job.to_dict(), lines=lines)
    return exit_code


def _project_dir(name: str) -> Path:
    target = _project_root() / "projects" / name
    if not (target / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{name}", hint="用 ftflow list 查看已有工程")
    return target


def _cmd_save(args: argparse.Namespace) -> int:
    target = _project_dir(args.name)
    commit = vcs.save(target, args.message)
    message = f"已提交 {commit}" if commit else "没有改动"
    _emit(args.as_json, ok=True, code=EXIT_OK, message=message,
          data={"commit": commit, "project": args.name}, lines=[message])
    return EXIT_OK


def _cmd_archive(args: argparse.Namespace) -> int:
    tag = vcs.archive(_project_dir(args.name))
    message = f"已归档：{tag}"
    _emit(args.as_json, ok=True, code=EXIT_OK, message=message,
          data={"tag": tag, "project": args.name}, lines=[message])
    return EXIT_OK


def _cmd_retry(args: argparse.Namespace) -> int:
    root = _project_root()
    job = jobs.get_job(root, args.job_id)
    project_dir = root / "projects" / job.project
    job = runner.resume_job(root, project_dir, job.id)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [f"job {job.id}  {job.status}  exit={exit_code}",
             f"日志：{job.log_path}（ftflow logs {job.id}）"]
    _emit(args.as_json, ok=exit_code == 0, code=exit_code, message=f"任务 {job.status}",
          data=job.to_dict(), lines=lines)
    return exit_code


def _cmd_eval(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    leakage = audit.audit_overlaps(project_dir)
    _write_json(project_dir / "reports" / "leakage.json", leakage)
    if not leakage["ok"]:
        lines = [f"评测集与训练集重叠 {len(leakage['overlaps'])} 处，评测中止",
                 "重叠明细见 reports/leakage.json；修数据后重跑"]
        _emit(args.as_json, ok=False, code=EXIT_LEAK, message="评测集泄漏", data=leakage,
              lines=lines)
        return EXIT_LEAK

    kind, command, argv = runner.describe_eval(project_dir)
    if args.detach:
        job = start_detached(root, args.name, kind, command)
        lines = [f"job {job.id}  {job.status}", f"查看：ftflow status；日志：ftflow logs {job.id}"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="评测已在后台启动",
              data=job.to_dict(), lines=lines)
        return EXIT_OK
    job = runner.execute(root, project_dir, args.name, kind, command, argv)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [f"job {job.id}  {job.status}  exit={exit_code}",
             f"报告：reports/evaluation.json；日志：ftflow logs {job.id}"]
    _emit(args.as_json, ok=exit_code == 0, code=exit_code, message=f"评测 {job.status}",
          data=job.to_dict(), lines=lines)
    return exit_code


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _cmd_serve(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    kind, command, argv = runner.describe_serve(project_dir, args.port)
    if args.detach:
        job = start_detached(root, args.name, kind, command)
        lines = [f"job {job.id}  {job.status}",
                 f"探活：curl -fsS http://{runner.SERVE_HOST}:{args.port}/health",
                 "停止：ftflow status 查 pid 后 kill"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="推理服务已在后台启动",
              data=job.to_dict(), lines=lines)
        return EXIT_OK
    job = runner.execute(root, project_dir, args.name, kind, command, argv)
    code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    _emit(args.as_json, ok=code == EXIT_OK, code=code, message=f"服务退出（{job.status}）",
          data=job.to_dict(), lines=[f"job {job.id}  {job.status}  exit={code}"])
    return code


def _resolve_static(value: str) -> Path | None:
    if value:
        path = Path(value).expanduser()
        if not path.is_dir():
            raise FtwError(f"前端目录不存在：{path}", hint="先在 web/ 跑 pnpm build")
        return path
    candidate = Path(__file__).resolve().parents[3] / "web" / "dist"
    return candidate if candidate.is_dir() else None


def _cmd_web(args: argparse.Namespace) -> int:
    root = _project_root()
    if not (root / "ftflow.yaml").is_file():
        raise FtwError("workspace 未初始化", hint="先 ftflow init")
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not args.token:
        raise FtwError(
            "非本机监听必须带 --token",
            hint="本机调试保持默认 127.0.0.1；对外暴露时加 --token",
        )
    from ftflow.api.app import create_app

    static = _resolve_static(args.static)
    url = f"http://{args.host}:{args.port}"
    lines = [f"控制台：{url}", "只读 API：/api/health /api/projects /api/projects/<name>/jobs"]
    if static:
        lines.append(f"前端：{url}/（静态目录 {static}）")
    else:
        lines.append("前端未托管：web/ 跑 pnpm build 后自动生效，或用 pnpm dev")
    if not args.token:
        lines.append("未设 token：只绑本机，不要 --host 0.0.0.0")
    _emit(args.as_json, ok=True, code=EXIT_OK, message="Web 控制台启动中", lines=lines)
    import uvicorn

    uvicorn.run(create_app(root, args.token or None, static), host=args.host, port=args.port,
                log_level="warning")
    return EXIT_OK


def _cmd_import(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    report = importer.run_import(project_dir, Path(args.source).expanduser(), args.format or None)
    lines = [f"导入 {report['rows']} 行 → {report['target']}（{report['format']}）"]
    if report["rejected"]:
        lines.append(f"拒绝 {report['rejected']} 行；明细见 datasets/source/import.json")
    lines.append(f"下一步：ftflow run {args.name}")
    _emit(args.as_json, ok=True, code=EXIT_OK, message="导入完成", data=report, lines=lines)
    return EXIT_OK


def _cmd_remote(args: argparse.Namespace) -> int:
    root = _project_root()
    if args.action == "list":
        targets = remote.list_remotes(root)
        if not targets:
            _emit(args.as_json, ok=True, code=EXIT_OK, message="还没有远程目标",
                  data={}, lines=["还没有远程目标；ftflow remote add <alias> --host <host>"])
            return EXIT_OK
        rows = [f"{alias}  {self_['user']}@{self_['host']}:{self_['port']}"
                for alias, self_ in targets.items()]
        _emit(args.as_json, ok=True, code=EXIT_OK, message=f"{len(rows)} 个远程目标",
              data=targets, lines=rows)
        return EXIT_OK
    if not args.alias:
        raise FtwError(
            f"remote {args.action} 需要别名",
            hint="ftflow remote add lab --host 10.0.0.5",
        )
    if args.action == "add":
        record = remote.add_remote(root, args.alias, args.host, args.user, args.port,
                                   args.key or None)
        _emit(args.as_json, ok=True, code=EXIT_OK, message=f"远程目标已添加：{args.alias}",
              data=record,
              lines=[f"{args.alias}  {record['user']}@{record['host']}:{record['port']}"])
        return EXIT_OK
    if args.action == "remove":
        remote.remove_remote(root, args.alias)
        _emit(args.as_json, ok=True, code=EXIT_OK, message=f"已删除：{args.alias}")
        return EXIT_OK
    if args.action == "probe":
        result = remote.probe(root, args.alias)
        lines = [f"{result['alias']}  {result['host']}  {result['system']}",
                 f"python：{result['python']}",
                 f"GPU 工具：{result['gpu'] or '无'}；"
                 f"agent：{'已装' if result['agent'] else '未装'}"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="探测完成",
              data=result, lines=lines)
        return EXIT_OK
    target = remote.get_remote(root, args.alias)
    commands = remote.install_plan(target, Path.cwd())
    _emit(args.as_json, ok=True, code=EXIT_OK, message="agent 安装命令（未执行）",
          data={"commands": commands}, lines=commands)
    return EXIT_OK


def _cmd_sweep(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    if args.report:
        summary = sweep.load_summary(project_dir, args.report)
        print(sweep.render_report(summary))
        return EXIT_OK
    if not args.models or not args.recipes:
        raise FtwError("sweep 需要 --models 与 --recipes", hint="例：--models A,B --recipes qlora")
    summary = sweep.run(root, project_dir, args.models, args.recipes, args.fail_fast)
    key = summary["key"]
    lines = [f"sweep {key}：{summary['succeeded']} 成功 / {summary['failed']} 失败",
             f"报告：experiments/sweeps/{key}/report.md",
             f"复看：ftflow sweep {args.name} --report {key}"]
    code = EXIT_OK if summary["succeeded"] else EXIT_INTERNAL
    _emit(args.as_json, ok=code == EXIT_OK, code=code, message="sweep 完成",
          data=summary, lines=lines)
    return code


def _cmd_audit(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    result = audit.audit_overlaps(project_dir)
    _write_json(project_dir / "reports" / "leakage.json", result)
    checked = result["checked"]
    lines = [f"训练 {checked['train']} / 验证 {checked['valid']} / 测试 {checked['test']} 行",
             f"重叠 {len(result['overlaps'])} 处（exact 或 8-gram Jaccard ≥ "
             f"{result['threshold']}）",
             "明细：reports/leakage.json"]
    code = EXIT_OK if result["ok"] else EXIT_LEAK
    _emit(args.as_json, ok=result["ok"], code=code,
          message="无重叠" if result["ok"] else "发现重叠", data=result, lines=lines)
    return code


def _cmd_report(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    body = report.render_report(project_dir)
    target = project_dir / "reports" / "report.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    lines = [f"报告：{target.relative_to(root)}", f"{len(body.splitlines())} 行"]
    _emit(args.as_json, ok=True, code=EXIT_OK, message="评测报告已生成",
          data={"path": str(target), "lines": len(body.splitlines())}, lines=lines)
    return EXIT_OK


def _cmd_image(args: argparse.Namespace) -> int:
    if args.action == "build":
        image = container.build_image()
        _emit(args.as_json, ok=True, code=EXIT_OK, message=f"镜像已构建：{image}",
              data={"image": image}, lines=[f"镜像已构建：{image}"])
        return EXIT_OK
    raise FtwError(f"未知动作：{args.action}", hint="当前只支持 build")


def _cmd_run(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    use_container = bool(getattr(args, "container", False))
    kind, command, argv = runner.describe_build(project_dir, use_container)
    if args.detach:
        job = start_detached(root, args.name, kind, command)
        lines = [
            f"job {job.id}  {job.status}",
            f"查看：ftflow status；日志：ftflow logs {job.id}",
        ]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="已在后台启动",
              data=job.to_dict(), lines=lines)
        return EXIT_OK

    job = runner.execute(root, project_dir, args.name, kind, command, argv)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [
        f"job {job.id}  {job.status}  exit={exit_code}",
        f"日志：{job.log_path}（ftflow logs {job.id}）",
    ]
    _emit(args.as_json, ok=exit_code == 0, code=exit_code, message=f"任务 {job.status}",
          data=job.to_dict(), lines=lines)
    return exit_code


def _cmd_status(args: argparse.Namespace) -> int:
    root = _project_root()
    reaped = reap(root)
    rows = jobs.list_jobs(root, args.limit)
    if not rows:
        _emit(args.as_json, ok=True, code=EXIT_OK, message="还没有任务", data=[],
              lines=["还没有任务；用 ftflow run <name> 跑一次"])
        return EXIT_OK
    lines = []
    if reaped:
        lines.append(f"回收 {len(reaped)} 个失联任务（进程已退出但未收尾）")
    lines.append(f"{'ID':<26}{'PROJECT':<18}{'KIND':<20}{'STATUS':<11}EXIT")
    lines += [
        f"{row.id:<26}{row.project:<18}{row.kind:<20}{row.status:<11}"
        f"{'' if row.exit_code is None else row.exit_code}"
        for row in rows
    ]
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"{len(rows)} 个任务",
          data=[row.to_dict() for row in rows], lines=lines)
    return EXIT_OK


def _cmd_logs(args: argparse.Namespace) -> int:
    root = _project_root()
    job = jobs.get_job(root, args.job_id)
    path = root / job.log_path
    if not path.is_file():
        raise FtwError(f"日志还没写：{job.log_path}", hint=f"任务状态 {job.status}")
    tail = path.read_text(encoding="utf-8").splitlines()[-args.lines:]
    _emit(args.as_json, ok=True, code=EXIT_OK, message=job.log_path,
          data={"job": job.to_dict(), "lines": tail}, lines=tail)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "init": _cmd_init,
        "new": _cmd_new,
        "list": _cmd_list,
        "validate": _cmd_validate,
        "show": _cmd_show,
        "verify": _cmd_verify,
        "regenerate": _cmd_regenerate,
        "run": _cmd_run,
        "status": _cmd_status,
        "logs": _cmd_logs,
        "image": _cmd_image,
        "train": _cmd_train,
        "eval": _cmd_eval,
        "serve": _cmd_serve,
        "sweep": _cmd_sweep,
        "remote": _cmd_remote,
        "import": _cmd_import,
        "web": _cmd_web,
        "audit": _cmd_audit,
        "report": _cmd_report,
        "save": _cmd_save,
        "archive": _cmd_archive,
        "retry": _cmd_retry,
    }
    try:
        return handlers[args.command](args)
    except FtwError as exc:
        _emit(args.as_json, ok=False, code=exc.code, message=exc.message, hint=exc.hint)
        return exc.code
    except Exception as exc:  # 未预期失败：打印后返回 9，避免半截输出
        _emit(args.as_json, ok=False, code=EXIT_INTERNAL, message=f"内部错误：{exc}")
        return EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())
