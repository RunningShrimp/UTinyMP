"""ftflow CLI 门面：装配 CliContext、子命令派发、共享输出/确认/静态目录与错误兜底。

具体命令实现拆在同包兄弟模块：
- `_parser.py`：argparse 子命令树
- `_cmd_project.py`：工程生命周期、校验/选型、生成物验收、数据/Agent、审计/体检/评测/导出/sweep
- `_cmd_ops.py`：run/train/retry/stop/status/daemon/logs/up/distill/target/deploy/image/serve/web
- `_cmd_chat.py`：会话 CRUD、send、审批与 REPL
- `_cmd_v2.py`：roi/rft/ingest/traces/autoresearch/upgrade/distill-v2/cloud（L1/L2）

本模块保持对外入口 `main()`、`build_parser()` 与测试依赖/monkeypatch 的既有符号。
"""

from __future__ import annotations

import argparse
import contextvars
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ftflow.core import doctor, fs, jobs, runner
from ftflow.core.errors import EXIT_CONFIG, EXIT_INTERNAL, EXIT_OK, FtwError
from ftflow.core.workspace import workspace_root
from ftflow.deploy import orchestrate, remote
from ftflow.supervisor import service
from ftflow.supervisor.service import start_detached as start_detached

from . import _cmd_chat, _cmd_ops, _cmd_project, _cmd_v2, _compact
from ._cmd_chat import CHAT_HELP_LINES as CHAT_HELP_LINES
from ._cmd_chat import CHAT_REPL_PREVIEW as CHAT_REPL_PREVIEW
from ._cmd_chat import _chat_decide as _chat_decide
from ._cmd_chat import _chat_runtime as _chat_runtime
from ._cmd_ops import FOLLOW_POLL_SECONDS as FOLLOW_POLL_SECONDS
from ._cmd_ops import WATCH_INTERVAL_SECONDS as WATCH_INTERVAL_SECONDS
from ._cmd_ops import _status_lines as _status_lines
from ._parser import CHAT_LIST_DEFAULT_LIMIT as CHAT_LIST_DEFAULT_LIMIT
from ._parser import build_parser as build_parser

# 内部异常原文只进日志（可能含本机绝对路径/sqlite 细节），用户侧只给固定文案。
# propagate=False 是必须的：任何子命令的 logging.basicConfig 都可能给 root 挂上
# StreamHandler，记录再往上冒就会把原文+traceback 打到 stderr；NullHandler 同时
# 挡住 root logger 没 handler 时的 logging.lastResort。两条路都堵死，stderr 只剩
# _emit 的固定文案与 hint。真正的详情由 _ensure_error_file_handler 写进工作区文件。
logger = logging.getLogger(__name__)
logger.propagate = False
logger.addHandler(logging.NullHandler())
CLI_ERROR_LOG = "state/logs/cli-errors.log"
_error_file_handler: logging.FileHandler | None = None
_error_file_target: str | None = None
_CONFIRM_AFFIRMATIONS = frozenset({"y", "yes", "是", "好"})
# 通过 ContextVar 传递 --compact 状态，保持 EmitFn 签名不变且避免并发或单测串扰。
_compact_mode: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ftflow_compact_mode", default=False
)


class EmitFn(Protocol):
    def __call__(
        self,
        as_json: bool,
        *,
        ok: bool,
        code: int,
        message: str,
        hint: str | None = None,
        data: Any = None,
        lines: list[str] | None = None,
    ) -> None: ...


class ConfirmFn(Protocol):
    def __call__(self, prompt: str, *, yes: bool = False) -> bool: ...


class StartDetachedFn(Protocol):
    def __call__(
        self,
        root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
        port: int | None = None,
        options: runner.RunOptions | None = None,
    ) -> jobs.Job: ...


@dataclass(frozen=True)
class CliContext:
    """注入子命令模块的运行时依赖，保证零循环依赖并兼容测试对 main 的 monkeypatch。"""

    emit: EmitFn
    project_root: Callable[[], Path]
    project_dir: Callable[[str], Path]
    write_json: Callable[[Path, Any], None]
    confirm: ConfirmFn
    resolve_static: Callable[[str], Path | None]
    start_detached: StartDetachedFn
    diagnosis_line: Callable[[Path, jobs.Job, int], str]
    confirm_affirmations: frozenset[str] = _CONFIRM_AFFIRMATIONS


def _confirm(prompt: str, *, yes: bool = False) -> bool:
    """人确认才动手；非交互环境未传 --yes 时直接抛 EXIT_CONFIG。"""
    if yes:
        sys.stdout.write("已用 --yes 批准执行\n")
        return True
    if not sys.stdin.isatty():
        raise FtwError(
            "非交互环境不能确认执行：加 --yes 显式批准",
            code=EXIT_CONFIG,
        )
    sys.stdout.write(prompt)
    sys.stdout.flush()
    return sys.stdin.readline().strip().lower() in _CONFIRM_AFFIRMATIONS


def _ensure_error_file_handler() -> None:
    """把未预期异常的详情落当前工作区文件；拿不到工作区就只留 NullHandler。

    工作区换了（测试里每个用例一个 workspace）就换绑文件 handler，不往旧文件写。
    全程不碰 root logger：加文件 handler 失败也绝不让 logger.exception 退回
    lastResort 打到 stderr。
    """
    global _error_file_handler, _error_file_target
    try:
        path = workspace_root(Path.cwd()) / CLI_ERROR_LOG
        target = str(path.resolve())
    except (FtwError, OSError):
        target = None
    if target == _error_file_target:
        return
    if _error_file_handler is not None:
        logger.removeHandler(_error_file_handler)
        _error_file_handler.close()
        _error_file_handler = None
        _error_file_target = None
    if target is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError:
        return
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    _error_file_handler = handler
    _error_file_target = target


def _emit(
    as_json: bool,
    *,
    ok: bool,
    code: int,
    message: str,
    hint: str | None = None,
    data: Any = None,
    lines: list[str] | None = None,
) -> None:
    if as_json:
        envelope = {"ok": ok, "code": code, "message": message, "hint": hint, "data": data}
        if _compact_mode.get():
            print(_compact.compact_json_dumps(_compact.compact_envelope(envelope)))
        else:
            print(json.dumps(envelope, ensure_ascii=False))
        return
    if lines:
        print("\n".join(lines))
    else:
        print(message)
    if hint:
        print(f"提示：{hint}", file=sys.stderr)


def _project_root() -> Path:
    return workspace_root(Path.cwd())


def _project_dir(name: str) -> Path:
    target = _project_root() / "projects" / name
    if not (target / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{name}", hint="用 ftflow list 查看已有工程")
    return target


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_static(value: str) -> Path | None:
    if value:
        path = Path(value).expanduser()
        if not path.is_dir():
            raise FtwError(f"前端目录不存在：{path}", hint="先在 web/ 跑 pnpm build")
        return path
    try:
        packaged = fs.package_asset_dir("web") / "dist"
        if packaged.is_dir():
            return packaged
    except FtwError:
        pass
    candidate = Path(__file__).resolve().parents[3] / "web" / "dist"
    return candidate if candidate.is_dir() else None


def _diagnosis_line(project_dir: Path, job: jobs.Job, exit_code: int) -> str:
    """失败任务补一行诊断：OOM、峰值显存、怎么调（PRD US-RUN-004）。"""
    if exit_code == EXIT_OK:
        return ""
    return runner.error_summary(project_dir, job) or ""


def _build_context() -> CliContext:
    return CliContext(
        emit=_emit,
        project_root=_project_root,
        project_dir=_project_dir,
        write_json=_write_json,
        confirm=_confirm,
        resolve_static=_resolve_static,
        start_detached=start_detached,
        diagnosis_line=_diagnosis_line,
        confirm_affirmations=_CONFIRM_AFFIRMATIONS,
    )


def _cmd_list(args: argparse.Namespace) -> int:
    return _cmd_project.cmd_list(args, _build_context())


def _cmd_distill(args: argparse.Namespace) -> int:
    return _cmd_ops.cmd_distill(args, _build_context())


def _build_handlers(ctx: CliContext) -> dict[str, Callable[[argparse.Namespace], int]]:
    return {
        "init": lambda args: _cmd_project.cmd_init(args, ctx),
        "new": lambda args: _cmd_project.cmd_new(args, ctx),
        "list": _cmd_list,
        "project": lambda args: _cmd_project.cmd_project(args, ctx),
        "validate": lambda args: _cmd_project.cmd_validate(args, ctx),
        "select": lambda args: _cmd_project.cmd_select(args, ctx),
        "show": lambda args: _cmd_project.cmd_show(args, ctx),
        "verify": lambda args: _cmd_project.cmd_verify(args, ctx),
        "regenerate": lambda args: _cmd_project.cmd_regenerate(args, ctx),
        "run": lambda args: _cmd_ops.cmd_run(args, ctx),
        "status": lambda args: _cmd_ops.cmd_status(args, ctx),
        "daemon": lambda args: _cmd_ops.cmd_daemon(args, ctx),
        "logs": lambda args: _cmd_ops.cmd_logs(args, ctx),
        "image": lambda args: _cmd_ops.cmd_image(args, ctx),
        "train": lambda args: _cmd_ops.cmd_train(args, ctx),
        "eval": lambda args: _cmd_project.cmd_eval(args, ctx),
        "serve": lambda args: _cmd_ops.cmd_serve(args, ctx),
        "sweep": lambda args: _cmd_project.cmd_sweep(args, ctx),
        "target": lambda args: _cmd_ops.cmd_remote(args, ctx),
        "deploy": lambda args: _cmd_ops.cmd_deploy(args, ctx),
        "import": lambda args: _cmd_project.cmd_import(args, ctx),
        "export": lambda args: _cmd_project.cmd_export(args, ctx),
        "model": lambda args: _cmd_project.cmd_model(args, ctx),
        "up": lambda args: _cmd_ops.cmd_up(args, ctx),
        "doctor": lambda args: _cmd_project.cmd_doctor(args, ctx),
        "distill": _cmd_distill,
        "web": lambda args: _cmd_ops.cmd_web(args, ctx),
        "audit": lambda args: _cmd_project.cmd_audit(args, ctx),
        "report": lambda args: _cmd_project.cmd_report(args, ctx),
        "data": lambda args: _cmd_project.cmd_data(args, ctx),
        "pull": lambda args: _cmd_project.cmd_pull(args, ctx),
        "agent": lambda args: _cmd_project.cmd_agent(args, ctx),
        "save": lambda args: _cmd_project.cmd_save(args, ctx),
        "archive": lambda args: _cmd_project.cmd_archive(args, ctx),
        "retry": lambda args: _cmd_ops.cmd_retry(args, ctx),
        "stop": lambda args: _cmd_ops.cmd_stop(args, ctx),
        "chat": lambda args: _cmd_chat.cmd_chat(args, ctx),
        "roi": lambda args: _cmd_v2.cmd_roi(args, ctx),
        "rft": lambda args: _cmd_v2.cmd_rft(args, ctx),
        "ingest": lambda args: _cmd_v2.cmd_ingest(args, ctx),
        "traces": lambda args: _cmd_v2.cmd_traces(args, ctx),
        "autoresearch": lambda args: _cmd_v2.cmd_autoresearch(args, ctx),
        "upgrade": lambda args: _cmd_v2.cmd_upgrade(args, ctx),
        "distill-v2": lambda args: _cmd_v2.cmd_distill_v2(args, ctx),
        "cloud": lambda args: _cmd_v2.cmd_cloud(args, ctx),
    }


def main(argv: list[str] | None = None) -> int:
    orchestrate.register_local_executor(service.start_detached)
    doctor.register_remote_checker(remote.doctor_remote_checker)
    args = build_parser().parse_args(argv)
    compact = bool(getattr(args, "compact", False))
    if compact:
        args.as_json = True
    token = _compact_mode.set(compact)
    try:
        handlers = _build_handlers(_build_context())
        return handlers[args.command](args)
    except FtwError as exc:
        _emit(args.as_json, ok=False, code=exc.code, message=exc.message, hint=exc.hint)
        return exc.code
    except Exception as exc:  # 未预期失败：原文只进文件日志，用户侧固定文案 + 可操作提示
        _ensure_error_file_handler()
        logger.exception("ftflow 命令未预期失败：%s", exc)
        _emit(
            args.as_json,
            ok=False,
            code=EXIT_INTERNAL,
            message="内部错误：命令执行失败，详情已写入服务端日志",
            hint="重试前先用 ftflow status 确认 workspace 与任务状态；必要时看服务端日志定位",
        )
        return EXIT_INTERNAL
    finally:
        _compact_mode.reset(token)


if __name__ == "__main__":
    sys.exit(main())
