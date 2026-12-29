"""ftflow CLI：工程生命周期（init/new/list/validate/show/verify/regenerate）、
执行（run/train/status/logs/retry）与工程管理（save/archive/image）；
validate 兼做 REQ-SEL-006 的选型体检，`ftflow select` 出硬件感知推荐卡（11a）。

M0 只做骨架与校验；执行、蒸馏、远程等命令按模块 PRD 后续落地。
输出统一 {ok, code, message, hint, data}，便于 GUI 与脚本复用（见 PRD §10.4）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ftflow import __version__
from ftflow.adapters import container
from ftflow.agent import apply as apply_module
from ftflow.agent import planner, tools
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
    chat,
    doctor,
    eval_report,
    export,
    fs,
    generator,
    hardware,
    importer,
    jobs,
    logs,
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
    EXIT_APPROVAL,
    EXIT_CONFIG,
    EXIT_CONVERSATION_NOT_FOUND,
    EXIT_INTERNAL,
    EXIT_LEAK,
    EXIT_PREFLIGHT,
    EXIT_VERIFY,
    FtwError,
)
from ftflow.core.generator import patch_lock
from ftflow.core.paths import assert_no_symlink_chain
from ftflow.core.profile import GENERATION_PATH, PROFILE_PATH, generate_profile
from ftflow.core.spec import load_project, patch_spec
from ftflow.core.verify import CHECKS, split_notes, summarize, verify_project
from ftflow.core.workspace import (
    agent_audit_path,
    agent_home,
    data_version,
    init_workspace,
    list_project_status,
    list_projects,
    new_project,
    validate_project_file,
    workspace_root,
)
from ftflow.deploy import dispatch, orchestrate, remote
from ftflow.supervisor import daemon as daemon_module
from ftflow.supervisor import service
from ftflow.supervisor.service import reap, start_detached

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

EXIT_OK = 0
# 实时跟随的节奏：日志 0.5 秒读一次，状态表 2 秒刷一次。
FOLLOW_POLL_SECONDS = 0.5
WATCH_INTERVAL_SECONDS = 2.0
# 会话域（09 §5）：chat list 默认条数与 REPL 进入时的最近会话预览条数。
CHAT_LIST_DEFAULT_LIMIT = 20
CHAT_REPL_PREVIEW = 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ftflow", description="Agent-native 微调工程生成与执行平台"
    )
    parser.add_argument("--version", action="version", version=f"ftflow {__version__}")
    parser.add_argument("--json", action="store_true", dest="as_json", help="输出 JSON 信封")
    sub = parser.add_subparsers(dest="command", required=True)

    # PRD §10.4：每个子命令都支持 --json，放在子命令前后都行。
    # default=SUPPRESS：子命令没给 --json 时不写这个属性，
    # 否则子解析器的默认值 False 会盖掉全局的 True（ftflow --json list 就废了）。
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        default=argparse.SUPPRESS,
        help="输出 JSON 信封",
    )


    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        """子命令注册：每个都带 --json（PRD §10.4：所有命令支持 --json）。"""
        return sub.add_parser(name, help=help_text, parents=[common])

    def dadd(name: str, help_text: str) -> argparse.ArgumentParser:
        """distill 的二级子命令，同样带 --json。"""
        return dsub.add_parser(name, help=help_text, parents=[common])

    p_init = add("init", "初始化 workspace")
    p_init.add_argument("--name", default=None, help="workspace 名，默认取目录名")
    p_init.add_argument("--force", action="store_true", help="workspace 已存在时重建清单")
    p_new = add("new", "从数据或目标生成工程骨架")
    p_new.add_argument("name", help="工程名，小写字母开头，可含数字与连字符")
    p_new.add_argument("--goal", default=None, help="一句话目标，写进 project.yaml")
    p_new.add_argument("--model", default=None, help="基座模型 id，默认 Qwen/Qwen2.5-0.5B-Instruct")
    p_new.add_argument("--data", default=None, help="数据文件，导入为 datasets/source/raw.jsonl")

    add("list", "列出 workspace 内的工程")

    # PRD US-MGR-004 的工程状态表：`project list` 是契约名，`ftflow list` 是同一个入口。
    p_project = add("project", "工程管理：状态表、归档与恢复")
    psub = p_project.add_subparsers(dest="project_command", required=True)
    psub.add_parser("list", help="列出工程与 git 状态", parents=[common])
    p_project_show = psub.add_parser(
        "show", help="看单个工程的 Spec、数据、run、锁文件与磁盘", parents=[common]
    )
    p_project_show.add_argument("name", help="工程名")
    p_project_archive = psub.add_parser(
        "archive", help="归档：看 diff、确认后打 tag 并登记", parents=[common]
    )
    p_project_archive.add_argument("name", help="工程名")
    p_project_archive.add_argument(
        "--yes", action="store_true", help="非交互环境显式批准（默认要人工确认）"
    )
    p_project_unarchive = psub.add_parser(
        "unarchive", help="取消归档标记（tag 保留）", parents=[common]
    )
    p_project_unarchive.add_argument("name", help="工程名")
    p_project_restore = psub.add_parser(
        "restore", help="从归档 tag 恢复代码与配置", parents=[common]
    )
    p_project_restore.add_argument("name", help="工程名")
    p_project_restore.add_argument("tag", help="归档 tag，如 archive/2026-11-04")
    p_project_restore.add_argument(
        "--yes", action="store_true", help="非交互环境显式批准（默认要人工确认）"
    )

    p_val = add("validate", "校验 project.yaml")
    p_val.add_argument("names", nargs="*", help="工程名；缺省校验全部")

    p_show = add("show", "查看工程概览或编译后的执行计划")
    p_show.add_argument("name", help="工程名")
    p_show.add_argument("--plan", action="store_true", help="打印编译后的步骤 DAG 与缓存键")

    p_select = add("select", "硬件感知选型：打印推荐卡；--apply 把主推荐写进 Spec")
    p_select.add_argument("name", help="工程名")
    p_select.add_argument(
        "--target", default="", help="目标机别名（默认取 Spec training.target，再退本机）"
    )
    p_select.add_argument(
        "--apply", action="store_true", help="把主推荐的 precision/lora/efficiency/超参写进 Spec"
    )

    p_verify = add("verify", "验收生成物契约 G1–G5（失败退出码 12）")
    p_verify.add_argument("name", nargs="?", help="工程名；缺省验收全部")
    p_verify.add_argument(
        "--standalone",
        action="store_true",
        help="加上 G3/G5：拷走平台仍可运行（会真跑一次 build_data.py）",
    )

    p_regen = add("regenerate", "按当前 Spec 重新渲染；改动写 .ftflow-new，不覆盖")
    p_regen.add_argument("name", help="工程名")
    p_regen.add_argument(
        "--accept-new",
        action="append",
        default=[],
        metavar="FILE",
        help="接受新渲染覆盖指定文件（可重复；丢弃手改须加 --yes）",
    )
    p_regen.add_argument(
        "--keep-mine",
        action="append",
        default=[],
        metavar="FILE",
        help="保留手改并将指定文件标为 adopted（可重复）",
    )
    p_regen.add_argument(
        "--yes",
        action="store_true",
        help="确认 --accept-new 丢弃手改（非交互审批确认）",
    )

    p_run = add("run", "执行一次数据构建并记入 JobStore")
    p_run.add_argument("name", help="工程名")
    p_run.add_argument(
        "--detach", action="store_true", help="后台执行，立即返回；用 status/logs 查看"
    )
    p_run.add_argument("--container", action="store_true", help="用 podman 镜像执行（ADR-0002）")

    p_train = add("train", "用 LLaMA-Factory 执行训练配方")
    p_train.add_argument("name", help="工程名")
    p_train.add_argument("--detach", action="store_true", help="后台执行，立即返回")
    p_train.add_argument(
        "--method",
        choices=["full", "lora", "qlora"],
        help="覆盖这次的微调方式（只改本次运行的配方副本，不动 Spec）",
    )
    p_train.add_argument(
        "--preflight", action="store_true", help="只做起跑前检查（方法/引擎/GPU），不起跑"
    )
    p_train.add_argument(
        "--allow-cpu", action="store_true", help="没有 GPU 时也允许起跑（只做 CPU 冒烟）"
    )
    p_train.add_argument(
        "--target", default="", help="派到远程目标（别名）：ftflow target list 查看"
    )

    p_save = add("save", "提交工程内的文本改动")
    p_save.add_argument("name", help="工程名")
    p_save.add_argument("-m", "--message", default="chore: ftflow save", help="提交说明")

    p_archive = add("archive", "给工程打归档 tag（与 project archive 同一个入口）")
    p_archive.add_argument("name", help="工程名")
    p_archive.add_argument(
        "--yes", action="store_true", help="非交互环境显式批准（默认要人工确认）"
    )

    p_retry = add("retry", "人工重试一个 failed 任务（原地回到 queued）")
    p_retry.add_argument("job_id", help="任务 id")

    p_stop = add("stop", "人工停止一个后台任务（SIGTERM→宽限→SIGKILL）")
    p_stop.add_argument("job_id", help="任务 id")
    p_stop.add_argument("--grace", type=int, default=10, help="SIGTERM 后等多少秒再强杀")

    p_eval = add("eval", "评测基座与 adapter，写 reports/evaluation.json")
    p_eval.add_argument("name", help="工程名")
    p_eval.add_argument("--detach", action="store_true", help="后台执行，立即返回")
    p_eval.add_argument("--adapter", default="", help="adapter 目录（相对工程根）")

    p_serve = add("serve", "起推理服务（/health 与 /v1/chat/completions）")
    p_serve.add_argument("name", help="工程名")
    p_serve.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    p_serve.add_argument("--detach", action="store_true", help="后台执行，立即返回")

    p_web = add("web", "启动本地 Web 控制台（读写控制面 API 与引导界面）")
    p_web.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机")
    p_web.add_argument("--port", type=int, default=8000, help="端口，默认 8000")
    p_web.add_argument("--token", default="", help="Bearer token；非本机监听时必须给")
    p_web.add_argument("--static", default="", help="前端 dist 目录；默认自动找仓库 web/dist")

    p_import = add("import", "导入数据")
    p_import.add_argument("name", help="工程名")
    p_import.add_argument("--source", default="", help="数据文件路径（jsonl/json/csv/xlsx）")
    p_import.add_argument("--format", default="", choices=["", "jsonl", "json", "csv", "xlsx"])

    p_export = add(
        "export",
        "导出可独立运行的工程代码骨架（不含数据集与模型权重；导出权重请用 ftflow model export）",
    )
    p_export.add_argument("name", help="工程名")
    p_export.add_argument("--to", required=True, help="导出目标目录")

    p_model = add("model", "模型资产：导出合并权重、GGUF 与 Ollama Modelfile")
    model_sub = p_model.add_subparsers(dest="model_command", required=True)
    p_model_export = model_sub.add_parser(
        "export",
        help="导出训练产出的可用模型权重（merged / gguf / ollama）",
        parents=[common],
    )
    p_model_export.add_argument("name", help="工程名")
    p_model_export.add_argument(
        "--format",
        dest="fmt",
        choices=list(model_export.EXPORT_FORMATS),
        default="merged",
        help="导出格式：merged / gguf / ollama（默认 merged）",
    )
    p_model_export.add_argument("--adapter", default="", help="adapter 目录（默认取最新 exp-NNN）")
    p_model_export.add_argument(
        "--out", default=None, help="输出目录（默认 artifacts/exports/exp-NNN-<format>/）"
    )
    p_model_export.add_argument(
        "--quant",
        choices=list(model_export.QUANT_OPTIONS),
        default="q4_k_m",
        help="gguf/ollama 量化档位（默认 q4_k_m）",
    )
    p_model_export.add_argument(
        "--ollama-name", default="", help="Ollama 模型名（仅 format=ollama 生效）"
    )
    p_model_export.add_argument(
        "--register",
        action="store_true",
        help="format=ollama 时同时调用本机 ollama create 登记模型",
    )
    p_model_export.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印导出计划与命令，不写入文件或启动子进程",
    )

    p_up = add("up", "一键编排：validate → select → data.build → audit → train（可选 --eval）")
    p_up.add_argument("name", help="工程名")
    p_up.add_argument("--target", default="", help="远端目标别名；缺省在本机执行")
    p_up.add_argument("--eval", dest="run_eval", action="store_true", help="训练成功后自动运行评测")
    p_up.add_argument(
        "--dry-run", action="store_true", help="零副作用：只打印每步 run/skip 计划与等价单步 CLI"
    )
    p_up.add_argument(
        "--yes", action="store_true", help="非交互环境确认远端高成本派发（R4 审批门）"
    )

    p_doctor = add("doctor", "环境体检与受 R4 审批保护的工作区自举修复")
    p_doctor.add_argument("--target", default="", help="附加检查指定远端目标（别名）")
    p_doctor.add_argument(
        "--fix", action="store_true", help="对白名单内工作区目录/权限问题执行修复（需 --yes）"
    )
    p_doctor.add_argument(
        "--yes", action="store_true", help="确认 --fix 变更计划（R4 审批门）"
    )

    p_distill = add("distill", "教师蒸馏：估算/合成/监控/报告/打包")
    dsub = p_distill.add_subparsers(dest="distill_command", required=True)
    d_plan = dadd("plan", "估算这批数据的成本（不发请求）")
    d_plan.add_argument("name", help="工程名")
    d_plan.add_argument("--tokens-per-sample", type=int, default=1200, help="每条输出 token 估算")
    d_run = dadd("run", "合成：写 traces 与成本报告")
    d_run.add_argument("name", help="工程名")
    d_run.add_argument("--limit", type=int, default=None, help="本次最多合成多少条")
    d_run.add_argument("--concurrency", type=int, default=None, help="并发数，默认取 Spec")
    d_run.add_argument("--fixture", default="", help="录制的教师响应 JSONL，无 key 时回放")
    d_run.add_argument(
        "--approve", action="store_true", help="显式批准无预算上限的付费云端蒸馏（R4）"
    )
    d_status = dadd("status", "查看进度：done/failed/cached/花费")
    d_status.add_argument("name", help="工程名")
    d_distill_report = dadd("report", "渲染蒸馏报告")
    d_distill_report.add_argument("name", help="工程名")
    d_build = dadd("build", "把通过的 traces 打成可训练数据集")
    d_build.add_argument("name", help="工程名")
    d_build.add_argument("--version", default="v001", help="数据集版本号，默认 v001")
    d_build.add_argument("--to-training", action="store_true",
                         help="同时写 datasets/validated，训练可直接读")

    p_remote = add("target", "远程目标：SSH 探测、agent 安装与产物回收")
    p_remote.add_argument("action",
                          choices=["add", "list", "test", "remove", "plan", "deploy", "status",
                                   "collect"])
    p_remote.add_argument("alias", nargs="?", help="目标别名（list 时忽略）")
    p_remote.add_argument("job_id", nargs="?", help="任务 id（collect 时用）")
    p_remote.add_argument("--host", default="", help="主机名或 IP")
    p_remote.add_argument(
        "--user",
        default=remote.DEFAULT_USER,
        help=f"SSH 用户，默认 {remote.DEFAULT_USER}",
    )
    p_remote.add_argument("--port", type=int, default=22, help="SSH 端口，默认 22")
    p_remote.add_argument("--key", default="", help="私钥路径，默认走 ssh-agent")
    p_remote.add_argument("--python", default="", help="远端 Python 3.11+ 路径；默认自动探测")
    p_remote.add_argument("--agent-port", type=int, default=0,
                          help="远端 agent 监听端口，0 表示由系统分配")
    p_remote.add_argument("--force", action="store_true", help="版本一致也重启 agent")
    p_remote.add_argument("--accept-new-host-key", action="store_true",
                           help="首次连接时确认并钉住主机指纹（确认后指纹变了就拒）")
    p_remote.add_argument("--unit", choices=["auto", "systemd", "nohup"], default="auto",
                          help="自启方式：auto 有 linger 用 systemd，否则 nohup")

    p_deploy = add("deploy", "远程目标安装 agent 并自启（target deploy 的等价命令）")
    p_deploy.add_argument("alias", help="目标别名")
    p_deploy.add_argument("--python", default="", help="远端 Python 3.11+ 路径；默认自动探测")
    p_deploy.add_argument("--agent-port", type=int, default=0,
                          help="远端 agent 监听端口，0 表示由系统分配")
    p_deploy.add_argument("--force", action="store_true", help="版本一致也重启 agent")
    p_deploy.add_argument("--accept-new-host-key", action="store_true",
                          help="首次连接时确认并钉住主机指纹")
    p_deploy.add_argument("--unit", choices=["auto", "systemd", "nohup"], default="auto",
                          help="自启方式：auto 有 linger 用 systemd，否则 nohup")

    p_sweep = add("sweep", "换模型/配方跑多组，失败不阻塞，出对比表")
    p_sweep.add_argument("name", help="工程名")
    p_sweep.add_argument("--models", default="", help="逗号分隔的模型 id 或本地路径")
    p_sweep.add_argument("--recipes", default="", help="recipes/ 下的配方名，逗号分隔")
    p_sweep.add_argument("--fail-fast", action="store_true", help="任一组合失败即停")
    p_sweep.add_argument("--report", default="", metavar="KEY", help="只打印已有 sweep 报告")

    p_audit = add("audit", "训练集与评测集重叠审计，重叠时退出码 11")
    p_audit.add_argument("name", help="工程名")

    p_pull = add("pull", "下载模型到工作区缓存")
    p_pull.add_argument("name", help="工程名")
    p_pull.add_argument(
        "--model", action="store_true", help="下载 Spec 里 model.id 指向的模型（US-DATA-006）"
    )

    p_data = add("data", "数据：画像")
    data_sub = p_data.add_subparsers(dest="data_command", required=True)
    p_data_profile = data_sub.add_parser(
        "profile", help="生成或刷新数据画像与生成说明", parents=[common]
    )
    p_data_profile.add_argument("name", help="工程名")

    p_agent = add("agent", "数据 Agent：出提案；apply 在人确认后执行")
    agent_sub = p_agent.add_subparsers(dest="agent_command", required=True)
    p_agent_data = agent_sub.add_parser(
        "data", help="按画像产出 schema 提案与清洗提案", parents=[common]
    )
    p_agent_data.add_argument("name", help="工程名")
    p_agent_data.add_argument("--dry-run", action="store_true", help="产出 schema 提案")
    p_agent_data.add_argument("--plan", action="store_true", help="产出清洗提案与 diff")
    p_agent_data.add_argument(
        "--collect", action="store_true", help="按清单收集数据来源（US-AGENT-003）"
    )
    p_agent_data.add_argument(
        "--sources", default="", help=f"收集清单路径，默认 {SOURCE_DIR}/{INPUT_MANIFEST}"
    )
    p_agent_data.add_argument(
        "--approve", action="store_true", help="批准 >2GB 或付费来源（不加就退 6）"
    )
    p_agent_apply = agent_sub.add_parser(
        "apply", help="执行已批准的清洗提案（要确认）", parents=[common]
    )
    p_agent_apply.add_argument("name", help="工程名")
    p_agent_apply.add_argument("proposal", help="提案文件，工程内相对路径")
    p_agent_apply.add_argument(
        "--yes", action="store_true", help="非交互环境显式批准（默认要人工确认）"
    )

    p_daemon = add("daemon", "常驻 supervisor：托管后台任务")
    daemon_sub = p_daemon.add_subparsers(dest="daemon_command", required=True)
    daemon_sub.add_parser("start", help="起 supervisor 并接管在跑的任务", parents=[common])
    daemon_sub.add_parser("stop", help="停 supervisor（不动在跑的任务）", parents=[common])
    daemon_sub.add_parser("status", help="看 supervisor 与托管任务", parents=[common])

    p_report = add("report", "从 evaluation.json 生成 markdown 报告")
    p_report.add_argument("name", help="工程名")

    p_image = add("image", "管理运行镜像")
    p_image.add_argument("action", choices=["build"], help="build：构建 ftflow-runtime 镜像")
    p_image.add_argument(
        "name",
        nargs="?",
        help="工程名；给了就把镜像 digest 钉进这个工程的 Spec（runtime.image_digest）",
    )

    p_status = add("status", "查看最近任务")
    p_status.add_argument("--limit", type=int, default=20, help="条数，默认 20")
    p_status.add_argument("--watch", action="store_true", help="持续刷新任务表，Ctrl-C 退出")

    p_logs = add("logs", "查看任务日志")
    p_logs.add_argument("job_id", help="任务 id")
    p_logs.add_argument("-n", "--lines", type=int, default=50, help="末尾行数，默认 50")
    p_logs.add_argument(
        "-f", "--follow", action="store_true", help="跟出新行；任务结束或 Ctrl-C 退出"
    )

    p_chat = add("chat", "会话：交互 REPL、非交互 send 与会话列表（T-M1-16）")
    p_chat.add_argument("--cid", default="", help="接管已有会话 id；缺省时首条输入新建会话")
    chat_sub = p_chat.add_subparsers(dest="chat_command")
    p_chat_send = chat_sub.add_parser(
        "send", help="非交互补发一条用户消息（--new 先建会话再发）", parents=[common]
    )
    p_chat_send.add_argument(
        "rest", nargs="*", metavar="CID|TEXT", help="<cid> <text>，或 --new <text>"
    )
    p_chat_send.add_argument(
        "--new",
        action="store_true",
        help="新建会话并把 text 作为首条诉求（POST /conversations + 首回合等价）",
    )
    p_chat_send.add_argument(
        "--title", default="", help="--new 时的会话标题，缺省取 text 前 40 字"
    )
    p_chat_list = chat_sub.add_parser("list", help="列出最近会话", parents=[common])
    p_chat_list.add_argument(
        "--limit", type=int, default=CHAT_LIST_DEFAULT_LIMIT,
        help=f"条数，默认 {CHAT_LIST_DEFAULT_LIMIT}",
    )
    return parser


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
    _, created = init_workspace(root, name, force=args.force)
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
    lines = [f"工程已生成：{target.relative_to(root)}"]
    if args.data:
        report = importer.run_import(target, Path(args.data).expanduser(), None)
        lines.append(f"已导入 {report['rows']} 行数据 → {report['target']}")
        if report["rejected"]:
            lines.append(f"拒绝 {report['rejected']} 行；明细见 datasets/source/import.json")
        lines.extend(_write_profile(target, args.name))
    lines.append(f"下一步：ftflow validate {args.name}")
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"工程已生成：{target.relative_to(root)}",
          data={"path": str(target)}, lines=lines)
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


def _cmd_list(args: argparse.Namespace) -> int:
    """工程状态表（US-MGR-004）：名称、阶段、最近 run、磁盘、git、最近提交。"""
    rows = list_project_status(_project_root())
    if not rows:
        _emit(args.as_json, ok=True, code=EXIT_OK, message="还没有工程", data=rows,
              lines=["还没有工程；用 ftflow new <name> 生成一个"])
        return EXIT_OK
    header = f"{'NAME':<20}{'STAGE':<10}{'LAST RUN':<24}{'DISK':>10}  {'GIT':<6}LAST COMMIT"
    lines = [header] + [
        f"{row['name']:<20}{row['stage']:<10}{row['last_run']:<24}"
        f"{_human_bytes(int(row['disk_bytes'])):>10}  {row['git']:<6}"
        f"{_commit_time(row['last_commit'])}"
        for row in rows
    ]
    _emit(
        args.as_json, ok=True, code=EXIT_OK, message=f"{len(rows)} 个工程", data=rows, lines=lines
    )
    return EXIT_OK


def _cmd_project(args: argparse.Namespace) -> int:
    if args.project_command == "list":
        return _cmd_list(args)
    if args.project_command == "show":
        return _cmd_project_show(args)
    if args.project_command == "archive":
        return _cmd_project_archive(args)
    if args.project_command == "unarchive":
        return _cmd_project_unarchive(args)
    if args.project_command == "restore":
        return _cmd_project_restore(args)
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


def _cmd_project_show(args: argparse.Namespace) -> int:
    """工程概览：Spec 摘要、数据版本、最近 run、锁文件漂移与可用磁盘。"""
    root = _project_root()
    data = workspace.project_overview(root, args.name)
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"工程 {args.name}",
          data=data, lines=_overview_lines(data))
    return EXIT_OK


def _cmd_project_archive(args: argparse.Namespace) -> int:
    """归档：先展示 diff，人确认后提交并打 tag，再写登记表（PRD US-MGR-005）。"""
    root = _project_root()
    project_dir = _project_dir(args.name)
    pending = vcs.pending_changes(project_dir)
    lines = [f"工程：{args.name}"]
    if pending:
        lines.append(f"待归档的未提交改动（{len(pending)} 项，确认后一并提交）：")
        lines.extend(f"  {item}" for item in pending)
        if not _confirm("\n".join(lines) + "\n确认归档？输入 yes 继续：", yes=args.yes):
            message = "已取消归档，没有改动"
            _emit(args.as_json, ok=True, code=EXIT_OK, message=message,
                  data={"project": args.name, "status": "rejected"}, lines=[message])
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"已归档：{tag}",
          data={"project": args.name, "tag": tag, "data": fingerprint}, lines=lines)
    return EXIT_OK


def _cmd_project_unarchive(args: argparse.Namespace) -> int:
    """取消归档标记：登记表改回 active，git tag 保留（可再恢复）。"""
    root = _project_root()
    _project_dir(args.name)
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message=message,
          data={"project": args.name, "tag": record.get("tag")}, lines=[message])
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


def _cmd_project_restore(args: argparse.Namespace) -> int:
    """从归档 tag 恢复代码与配置；数据按登记表指纹校验，缺数据给拉取命令。"""
    root = _project_root()
    project_dir = _project_dir(args.name)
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
    if not _confirm("\n".join(lines) + "\n确认恢复？输入 yes 继续：", yes=args.yes):
        message = "已取消恢复，没有改动"
        _emit(args.as_json, ok=True, code=EXIT_OK, message=message,
              data={"project": args.name, "status": "rejected"}, lines=[message])
        return EXIT_OK
    vcs.restore_from_tag(project_dir, args.tag)
    record = registry.get_record(root, args.name) or {}
    state, hint = _check_data(record.get("data") or {}, registry.data_fingerprint(project_dir),
                              args.name)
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"已恢复到 {args.tag}",
          data={"project": args.name, "tag": args.tag, "data_state": state}, lines=lines)
    return EXIT_OK


def _cmd_validate(args: argparse.Namespace) -> int:
    root = _project_root()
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
    _emit(args.as_json, ok=failures == 0, code=code,
          message=f"{failures} 个工程校验失败" if failures else "全部通过",
          data={"failed": failures, "select_warnings": select_warnings}, lines=lines)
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


def _cmd_select(args: argparse.Namespace) -> int:
    """硬件感知选型：默认 dry-run 出推荐卡；--apply 写 Spec 并打印 diff。

    简报构造、推荐与写入都走 core.generator（api 同款路径），本函数只做参数
    解析、信封输出与落盘提示。卡片无论哪种模式都落 state/recommend/<name>.json
    （03-selector §5 冲突处理）。
    """
    root = _project_root()
    project_dir = _project_dir(args.name)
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message=message, data=payload, lines=lines)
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


def _cmd_show(args: argparse.Namespace) -> int:
    root = _project_root()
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
        _emit(args.as_json, ok=True, code=EXIT_OK, message=f"工程 {args.name}", data=plan,
              lines=lines)
        return EXIT_OK
    lines = [f"PLAN {project.metadata.name}  {len(steps)} 步",
             f"{'STEP':<26}{'KIND':<8}DEPENDS"]
    lines += [f"{step['id']:<26}{step['kind']:<8}{','.join(step['depends_on']) or '-'}"
              for step in steps]
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"{len(steps)} 步", data=plan,
          lines=lines)
    return EXIT_OK


def _cmd_verify(args: argparse.Namespace) -> int:
    root = _project_root()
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
        _emit(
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
    _emit(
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


def _preflight_lines(checks: list[runner.Check]) -> list[str]:
    """预检结果行：过了打勾，不过打叉并给下一步。"""
    lines = []
    for check in checks:
        lines.append(f"{'✓' if check.ok else '✗'} {check.code}  {check.message}")
        if not check.ok and check.hint:
            lines.append(f"    → {check.hint}")
    return lines


def _cmd_train(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    options = runner.RunOptions(
        method=getattr(args, "method", None),
        allow_cpu=bool(getattr(args, "allow_cpu", False)),
    )
    target_alias = getattr(args, "target", "")
    if target_alias:
        return _cmd_train_remote(args, root, project_dir, target_alias, options)
    kind, command, argv = runner.describe_train(project_dir)
    if getattr(args, "preflight", False):
        checks = runner.preflight(project_dir, options)
        failed = [check for check in checks if not check.ok]
        code = EXIT_OK if not failed else runner.PREFLIGHT_EXIT
        _emit(
            args.as_json,
            ok=not failed,
            code=code,
            message="预检通过" if not failed else "预检未过",
            data={"checks": [asdict(check) for check in checks]},
            lines=_preflight_lines(checks),
        )
        return code
    if args.detach:
        job = start_detached(root, args.name, kind, command, argv=argv, options=options)
        lines = [f"job {job.id}  {job.status}", f"查看：ftflow status；日志：ftflow logs {job.id}"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="训练已在后台启动",
              data=job.to_dict(), lines=lines)
        return EXIT_OK
    job = runner.execute(root, project_dir, args.name, kind, command, argv, options=options)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [f"job {job.id}  {job.status}  exit={exit_code}",
             f"日志：{job.log_path}（ftflow logs {job.id}）"]
    diagnosis = _diagnosis_line(project_dir, job, exit_code)
    if diagnosis:
        lines.append(diagnosis)
    _emit(args.as_json, ok=exit_code == 0, code=exit_code, message=f"训练 {job.status}",
          data=job.to_dict(), lines=lines)
    return exit_code


def _cmd_train_remote(
    args: argparse.Namespace,
    root: Path,
    project_dir: Path,
    alias: str,
    options: runner.RunOptions,
) -> int:
    """远端派发：同步工程、派任务、收产物（US-DEPLOY-003）。"""
    job = dispatch.dispatch_train(
        root, project_dir, args.name, alias,
        method=options.method, detach=bool(args.detach),
    )
    if args.detach:
        lines = [f"job {job.id}  {job.status}", f"远端：{alias}",
                 f"远端跑完后回收产物：ftflow target collect {alias} {job.id}"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="已派到远端",
              data=job.to_dict(), lines=lines)
        return EXIT_OK
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [f"job {job.id}  {job.status}  exit={exit_code}", f"远端：{alias}",
             f"日志：{job.log_path}（ftflow logs {job.id}）"]
    _emit(args.as_json, ok=exit_code == 0, code=exit_code, message=f"远端训练 {job.status}",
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
    """顶层 archive 与 `ftflow project archive` 是同一个入口（同一套口径）。"""
    return _cmd_project_archive(args)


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


def _cmd_stop(args: argparse.Namespace) -> int:
    root = _project_root()
    job = jobs.get_job(root, args.job_id)
    if job.kind == runner.KIND_TRAIN_REMOTE:
        return _cmd_stop_remote(args, root, job)
    result = service.stop_job(root, args.job_id, args.grace)
    how = "已强杀进程组" if result["forced"] else (
        "已发 SIGTERM 并等它退出" if result["signalled"] else "进程已不在"
    )
    lines = [f"任务 {result['job_id']} 已取消（pgid {result['pgid']}）：{how}"]
    if result["forced"]:
        lines.append("宽限期内没退出，已升级到 SIGKILL；checkpoint 可能不完整")
    _emit(args.as_json, ok=True, code=EXIT_OK, message="任务已停止", data=result, lines=lines)
    return EXIT_OK


def _cmd_stop_remote(args: argparse.Namespace, root: Path, job: jobs.Job) -> int:
    """停远端任务：让 agent 停（SIGTERM→宽限→SIGKILL），产物尽量回收。"""
    project_dir = root / "projects" / job.project
    alias = dispatch.alias_of(project_dir, job)
    result = dispatch.stop_remote(root, alias, job.id)
    files = result.get("files") or []
    lines = [f"远端任务 {job.id} 已停止（目标 {alias}）",
             f"回收产物：{len(files)} 个文件"]
    _emit(args.as_json, ok=True, code=EXIT_OK, message="远端任务已停止",
          data=result, lines=lines)
    return EXIT_OK


def _cmd_eval(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    # 评测前置审计：缺分片只说明「数据还没建好」，不算泄漏；真重叠才阻断。
    leakage = audit.audit_overlaps(project_dir, require_splits=False)
    _write_json(project_dir / "reports" / "leakage.json", leakage)
    if not leakage["ok"]:
        overlaps = leakage.get("overlaps") or []
        if overlaps:
            lines = [f"评测集与训练集重叠 {len(overlaps)} 处，评测中止",
                     "重叠明细见 reports/leakage.json；修数据后重跑"]
            message = "评测集泄漏"
        else:
            reasons = leakage.get("reasons") or ["无法核查重叠"]
            lines = [*reasons, "先跑 ftflow run <name> 建数据，再评测"]
            message = "无法核查评测集重叠"
        # 退出码跟 audit 一致：解析失败 3，其余阻断 11（PRD §10.4）
        code = int(leakage.get("exit_code", EXIT_LEAK))
        _emit(args.as_json, ok=False, code=code, message=message, data=leakage,
              lines=lines)
        return code

    kind, command, argv = runner.describe_eval(project_dir, args.adapter)
    if args.detach:
        # argv 要一起传：否则后台评测会丢掉 --adapter，评测成默认 adapter。
        job = start_detached(root, args.name, kind, command, argv=argv)
        lines = [f"job {job.id}  {job.status}", f"查看：ftflow status；日志：ftflow logs {job.id}"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="评测已在后台启动",
              data=job.to_dict(), lines=lines)
        return EXIT_OK
    job = runner.execute(root, project_dir, args.name, kind, command, argv)
    exit_code = job.exit_code if job.exit_code is not None else EXIT_INTERNAL
    lines = [f"job {job.id}  {job.status}  exit={exit_code}",
             f"报告：reports/evaluation.json；日志：ftflow logs {job.id}"]
    diagnosis = _diagnosis_line(project_dir, job, exit_code)
    if diagnosis:
        lines.append(diagnosis)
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
        job = start_detached(root, args.name, kind, command, argv=argv, port=args.port)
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
    try:
        packaged = fs.package_asset_dir("web") / "dist"
        if packaged.is_dir():
            return packaged
    except FtwError:
        pass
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
    lines = [
        f"控制台：{url}",
        "控制面 API：/api/health /api/projects /api/settings /api/doctor",
    ]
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message="导入完成", data=report, lines=lines)
    return EXIT_OK


def _cmd_distill(args: argparse.Namespace) -> int:
    """教师蒸馏：plan 估算、run 合成、status 看进度、report 渲染、build 打包。"""
    import dataclasses
    import logging
    import os

    from ftflow.runtime import distill

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    project_dir = _project_dir(args.name)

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
        _emit(args.as_json, ok=True, code=EXIT_OK,
              message=f"预估 {plan_cost}",
              data=dataclasses.asdict(plan), lines=lines)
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
        _emit(args.as_json, ok=True, code=EXIT_OK, message="蒸馏完成",
              data=summary, lines=lines)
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
        _emit(args.as_json, ok=True, code=EXIT_OK, message="蒸馏进度",
              data=state, lines=lines)
        return EXIT_OK

    if args.distill_command == "report":
        text = distill.render_report(project_dir)
        _emit(args.as_json, ok=True, code=EXIT_OK, message="蒸馏报告",
              data={"report": text}, lines=text.splitlines())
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"已生成 {result['path']}",
          data=result, lines=lines)
    return EXIT_OK


def _cmd_export(args: argparse.Namespace) -> int:
    root = _project_root()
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"已导出：{result.target}",
          data=result.to_dict(), lines=lines)
    return EXIT_OK


def _cmd_model(args: argparse.Namespace) -> int:
    if args.model_command == "export":
        return _cmd_model_export(args)
    raise FtwError(f"未知动作：{args.model_command}", hint="当前仅支持 ftflow model export")


def _cmd_model_export(args: argparse.Namespace) -> int:
    """导出可用模型权重（merged / gguf / ollama，ADR-0023 §1）。"""
    root = _project_root()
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message=message, data=result, lines=lines)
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
    steps: list[dict[str, str]] = [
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
    return steps


def _confirm_remote_up(name: str, target_alias: str, *, yes: bool, as_json: bool) -> None:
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
    if answer not in _CONFIRM_AFFIRMATIONS:
        raise FtwError(
            f"已取消向远端目标 {target_alias} 派发训练",
            code=EXIT_APPROVAL,
            hint="如需继续请重新执行并输入 yes 或加 --yes",
        )


def _up_apply_select(root: Path, project_dir: Path, name: str, target_alias: str) -> dict[str, Any]:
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


def _cmd_up(args: argparse.Namespace) -> int:
    """一键闭环编排：validate→select→data.build→audit→train（可选 --eval，ADR-0023）。"""
    root = _project_root()
    project_dir = _project_dir(args.name)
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
        _emit(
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
            _emit(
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
    _write_json(project_dir / "reports" / "leakage.json", leakage)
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
            args.name, target_alias, yes=bool(args.yes), as_json=bool(args.as_json)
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
            _emit(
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
                _emit(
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
    _emit(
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


def _doctor_lines(checks: list[doctor.DoctorCheck]) -> list[str]:
    lines = [f"{'STATUS':<8}{'SEV':<7}{'ID':<22}DETAIL"]
    for item in checks:
        status = "OK" if item.ok else "FAIL"
        lines.append(f"{status:<8}{item.severity:<7}{item.id:<22}{item.detail}")
        if not item.ok and item.fix_cmd:
            lines.append(f"  → 修复：{item.fix_cmd}")
    return lines


def _run_doctor_fix(
    args: argparse.Namespace, root: Path, checks: list[doctor.DoctorCheck], target: str
) -> int:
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
    _emit(
        args.as_json,
        ok=bool(result.get("ok")),
        code=code,
        message=f"环境修复完成（{len(applied)} 项）",
        data={**result, "plan": fix_plan},
        lines=lines,
    )
    return code


def _cmd_doctor(args: argparse.Namespace) -> int:
    """环境体检与受 R4 审批保护的自举修复（ADR-0023 §3）。"""
    try:
        root = _project_root()
    except FtwError:
        root = Path.cwd()
    target = str(args.target or "").strip()
    checks = doctor.run_checks(root, target=target)
    if not args.fix:
        has_error = any(not item.ok and item.severity == "error" for item in checks)
        code = EXIT_PREFLIGHT if has_error else EXIT_OK
        _emit(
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
    return _run_doctor_fix(args, root, checks, target)


def _cmd_deploy(args: argparse.Namespace) -> int:
    args.action = "deploy"
    return _cmd_remote(args)


def _cmd_remote(args: argparse.Namespace) -> int:
    root = _project_root()
    if args.action == "list":
        targets = remote.list_remotes(root)
        if not targets:
            _emit(args.as_json, ok=True, code=EXIT_OK, message="还没有远程目标",
                  data={}, lines=["还没有远程目标；ftflow target add <alias> --host <host>"])
            return EXIT_OK
        public_targets = {
            alias: {key: value for key, value in record.items() if key != "key"}
            for alias, record in targets.items()
        }
        rows = [f"{alias}  {self_['user']}@{self_['host']}:{self_['port']}"
                for alias, self_ in public_targets.items()]
        _emit(args.as_json, ok=True, code=EXIT_OK, message=f"{len(rows)} 个远程目标",
              data=public_targets, lines=rows)
        return EXIT_OK
    if not args.alias:
        raise FtwError(
            f"target {args.action} 需要别名",
            hint="ftflow target add lab --host 10.0.0.5",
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
    if args.action == "test":
        remote.ensure_host_key(root, args.alias, accept_new=bool(args.accept_new_host_key))
        result = remote.probe(root, args.alias, with_hardware=True)
        lines = [f"{result['alias']}  {result['host']}  {result['system']}",
                 f"python：{result['python']}",
                 f"GPU 工具：{result['gpu'] or '无'}；"
                 f"agent 目录：{'存在' if result['agent_dir_exists'] else '不存在'}"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="探测完成",
              data=result, lines=lines)
        return EXIT_OK
    if args.action == "status":
        payload = remote.status(root, args.alias)
        if not payload.get("installed", True):
            lines = [f"{args.alias}：agent 未安装；ftflow target deploy {args.alias}"]
        elif payload.get("running"):
            lines = [f"{args.alias}：running  pid={payload['pid']}  "
                     f"port={payload['port']}  version={payload.get('version') or '未知'}"]
        else:
            lines = [f"{args.alias}：stopped（进程已退出）"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message="agent 状态",
              data=payload, lines=lines)
        return EXIT_OK
    if args.action == "deploy":
        remote.ensure_host_key(root, args.alias, accept_new=bool(args.accept_new_host_key))
        result = remote.deploy(root, args.alias, python=args.python or None,
                               port=args.agent_port, force=args.force, unit=args.unit)
        pre = result["preflight"]
        lines = [f"{args.alias}：{result['status']}（{result['action']}）",
                 f"python：{result['python']}",
                 f"agent：127.0.0.1:{result['port']}（控制面经 ssh 远端命令访问，不对外监听）",
                 f"托管：{result.get('unit', 'nohup')}",
                 f"环境：{pre['system']} {pre['arch']}  "
                 f"磁盘 {pre['disk_kb'] // 1024} MiB  "
                 f"容器 {pre['runtime'] or '无'}  GPU {pre['gpu'] or '无'}"]
        _emit(args.as_json, ok=True, code=EXIT_OK, message=f"agent {result['status']}",
              data=result, lines=lines)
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
        lines = [f"job {result['job_id']}  {result['status']}  exit={result['exit_code']}",
                 f"回传产物：{fetched}/{len(files)} 个文件"]
        for row in files:
            if row.get("status") != "ok":
                lines.append(f"  {row.get('status')}  {row.get('path')}")
        code = int(result.get("exit_code") or 0)
        if result["status"] == "running":
            code = EXIT_OK
        _emit(args.as_json, ok=result["status"] not in {"failed", "lost"}, code=code,
              message=f"远端任务 {result['status']}", data=result, lines=lines)
        return code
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
        rendered = sweep.render_report(summary)
        _emit(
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
    lines = [f"sweep {key}：{summary['succeeded']} 成功 / {summary['failed']} 失败",
             f"报告：experiments/sweeps/{key}/report.md",
             f"复看：ftflow sweep {args.name} --report {key}"]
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
    _emit(args.as_json, ok=code == EXIT_OK, code=code, message="sweep 完成",
          hint=hint, data=summary, lines=lines)
    return code


def _cmd_audit(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    result = audit.audit_overlaps(project_dir)
    _write_json(project_dir / "reports" / "leakage.json", result)
    checked = result["checked"]
    lines = [f"训练 {checked['train']} / 验证 {checked['valid']} / 测试 {checked['test']} 行"]
    if result["ok"]:
        lines.append(f"重叠 0 处（exact 或 8-gram Jaccard ≥ {result['threshold']}）")
    elif result.get("overlaps"):
        lines.append(f"重叠 {len(result['overlaps'])} 处（exact 或 8-gram Jaccard ≥ "
                     f"{result['threshold']}）")
    else:
        # 没核查成就不说「0 处」：说清缺什么，别给假安心。
        lines.extend(result.get("reasons") or ["无法核查重叠"])
    lines.append("明细：reports/leakage.json")
    # 退出码由审计结果决定：解析失败 3，其余阻断 11（PRD §10.4）
    code = int(result.get("exit_code", EXIT_LEAK if not result["ok"] else EXIT_OK))
    _emit(args.as_json, ok=result["ok"], code=code,
          message=result.get("message", "无重叠" if result["ok"] else "发现重叠"),
          data=result, lines=lines)
    return code


def _cmd_report(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    body = eval_report.render_report(project_dir)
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
        digest = container.image_digest(image)
        lines = [f"镜像已构建：{image}"]
        if digest:
            lines.append(f"digest：{digest}")
        else:
            lines.append("拿不到 digest：这个镜像没被钉住，跑起来可能不是同一份")
        name = getattr(args, "name", "")
        if name and digest:
            project_dir = _project_dir(name)
            patch_spec(project_dir, {"runtime": {"image": image, "image_digest": digest}})
            patch_lock(project_dir, {"image": image, "image_digest": digest})
            lines.append(f"已把 digest 钉进 {name} 的 Spec（runtime.image_digest）")
        elif name:
            lines.append(f"没拿到 digest，{name} 的 Spec 没有改动")
        _emit(args.as_json, ok=True, code=EXIT_OK, message=f"镜像已构建：{image}",
              data={"image": image, "digest": digest, "project": name or None}, lines=lines)
        return EXIT_OK
    raise FtwError(f"未知动作：{args.action}", hint="当前只支持 build")


def _cmd_pull(args: argparse.Namespace) -> int:
    """把模型下到工作区缓存：训练前解析模型快照时找的就是这里。"""
    if not args.model:
        raise FtwError(
            "当前只支持 --model",
            code=EXIT_CONFIG,
            hint="ftflow pull <name> --model",
        )
    project_dir = _project_dir(args.name)
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        raise FtwError(f"工程 Spec 校验不过：{errors[0].message}", code=EXIT_CONFIG)
    root = _project_root()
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"模型已就位：{result['path']}",
          data=result, lines=lines)
    return EXIT_OK


def _cmd_data(args: argparse.Namespace) -> int:
    if args.data_command == "profile":
        return _cmd_data_profile(args)
    raise FtwError(f"未知动作：{args.data_command}", hint="当前只支持 profile")


def _cmd_data_profile(args: argparse.Namespace) -> int:
    """重新生成画像：数据后来变了就再跑一次，画像永远跟着源数据走。"""
    profile = generate_profile(_project_dir(args.name))
    fields = profile.get("fields") or []
    lines = [
        f"画像已生成：{PROFILE_PATH}（{profile.get('rows', 0)} 行、{len(fields)} 个字段）",
        f"生成说明：{GENERATION_PATH}",
        f"下一步：ftflow agent data {args.name} --dry-run",
    ]
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"画像已生成：{PROFILE_PATH}",
          data={"profile": profile}, lines=lines)
    return EXIT_OK


def _cmd_agent(args: argparse.Namespace) -> int:
    if args.agent_command == "data":
        return _cmd_agent_data(args)
    if args.agent_command == "apply":
        return _cmd_agent_apply(args)
    raise FtwError(f"未知动作：{args.agent_command}", hint="当前只支持 data 与 apply")


def _cmd_agent_apply(args: argparse.Namespace) -> int:
    """执行已批准的清洗提案：确认后改 Spec、跑构建、记审计（US-AGENT-004）。"""
    root = _project_root()
    project_dir = _project_dir(args.name)
    plan = apply_module.plan_apply(project_dir, args.proposal)
    result = apply_module.execute_apply(
        root, project_dir, plan, apply_module.ApplyOptions(yes=bool(args.yes))
    )
    audit = result["audit"]
    if result["status"] == "rejected":
        _emit(args.as_json, ok=True, code=EXIT_OK, message="已拒绝执行，无数据变更",
              data=audit, lines=[f"审计：{agent_audit_path(project_dir)}"])
        return EXIT_OK
    exit_code = int(result["exit_code"])
    lines = [
        f"提案 {plan.proposal_path} 已落管线（id={plan.proposal_id}）",
        f"构建 job {result['job']['id']}：{result['job']['status']} exit={exit_code}",
        f"审计：{agent_audit_path(project_dir)}",
        f"快照：{audit['snapshot']}（旧 Spec 与旧数据在里面，可回退）",
    ]
    _emit(args.as_json, ok=exit_code == 0, code=exit_code,
          message="提案已执行" if exit_code == 0 else "构建失败", data=audit, lines=lines)
    return exit_code


def _cmd_agent_data(args: argparse.Namespace) -> int:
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
        return _cmd_agent_collect(args)
    project_dir = _project_dir(args.name)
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
        _emit(args.as_json, ok=True, code=EXIT_OK,
              message=f"schema 提案已生成：agent/proposals/{args.name}/{SCHEMA_PROPOSAL}",
              data=payload, lines=lines)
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
    _emit(args.as_json, ok=True, code=EXIT_OK,
          message=f"清洗提案已生成：agent/proposals/{args.name}/{CLEANING_PROPOSAL}",
          data=payload, lines=lines)
    return EXIT_OK


def _cmd_agent_collect(args: argparse.Namespace) -> int:
    """按清单收集来源：体积超线或付费来源没 --approve 就退 6（US-AGENT-003）。"""
    project_dir = _project_dir(args.name)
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
    _emit(args.as_json, ok=True, code=EXIT_OK,
          message=f"已收集 {len(payload['sources'])} 个来源", data=payload, lines=lines)
    return EXIT_OK


def _cmd_run(args: argparse.Namespace) -> int:
    root = _project_root()
    project_dir = root / "projects" / args.name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{args.name}", hint="用 ftflow list 查看已有工程")
    use_container = bool(getattr(args, "container", False))
    kind, command, argv = runner.describe_build(project_dir, use_container)
    notice = container.gpu_notice() if use_container else ""
    if args.detach:
        job = start_detached(root, args.name, kind, command)
        lines = [
            f"job {job.id}  {job.status}",
            f"查看：ftflow status；日志：ftflow logs {job.id}",
        ]
        if notice:
            lines.append(f"提示：{notice}")
        _emit(args.as_json, ok=True, code=EXIT_OK, message="已在后台启动",
              data=job.to_dict(), lines=lines)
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
    diagnosis = _diagnosis_line(project_dir, job, exit_code)
    if diagnosis:
        lines.append(diagnosis)
    if notice:
        lines.append(f"提示：{notice}")
    _emit(args.as_json, ok=exit_code == 0, code=exit_code, message=f"任务 {job.status}",
          data=job.to_dict(), lines=lines)
    return exit_code


def _diagnosis_line(project_dir: Path, job: jobs.Job, exit_code: int) -> str:
    """失败任务补一行诊断：OOM、峰值显存、怎么调（PRD US-RUN-004）。"""
    if exit_code == 0:
        return ""
    return runner.error_summary(project_dir, job) or ""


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


def _watch_status(args: argparse.Namespace) -> int:
    """持续刷新任务表：终端里清屏重画，接到管道里就一行行追加。"""
    root = _project_root()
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
        container = item.get("container_id") or item.get("container") or "—"
        age = item.get("heartbeat_age_s")
        beat = f"心跳 {age} 秒前" if isinstance(age, int) else "心跳未知"
        phase = item.get("phase") or "—"
        lines.append(
            f"  {item.get('job_id')}  {item.get('project')}  {item.get('kind')}"
            f"  容器 {container}  {beat}（{phase}）"
        )
    return lines


def _cmd_daemon(args: argparse.Namespace) -> int:
    """常驻 supervisor：起、停、看（US-MGR-002）。"""
    root = _project_root()
    if args.daemon_command == "start":
        payload = daemon_module.start(root)
        head = (
            f"supervisor 已在跑（PID {payload['pid']}）"
            if payload["status"] == "already_running"
            else f"supervisor 已启动（PID {payload['pid']}）"
        )
        lines = [head, f"托管任务：{payload['managed_count']}（在跑的容器没重启，只重新挂心跳）"]
        lines.extend(_daemon_lines(payload))
        _emit(args.as_json, ok=True, code=EXIT_OK, message=head, data=payload, lines=lines)
        return EXIT_OK
    if args.daemon_command == "stop":
        payload = daemon_module.stop(root)
        head = f"supervisor 已停止（PID {payload['pid']}）；在跑的任务没动，它们是独立会话"
        _emit(args.as_json, ok=True, code=EXIT_OK, message=head, data=payload, lines=[head])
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
    _emit(args.as_json, ok=True, code=EXIT_OK, message=lines[0], data=payload, lines=lines)
    return EXIT_OK


def _cmd_status(args: argparse.Namespace) -> int:
    if args.watch and args.as_json:
        raise FtwError(
            "--json 不能与 --watch 同用：监视是连续输出，没法装进一个信封",
            code=EXIT_CONFIG,
        )
    if args.watch:
        # 监视模式不看有没有任务：任务可能是刚开始跑的。
        return _watch_status(args)
    root = _project_root()
    reaped = reap(root)
    rows = jobs.list_jobs(root, args.limit)
    if not rows:
        _emit(args.as_json, ok=True, code=EXIT_OK, message="还没有任务", data=[],
              lines=["还没有任务；用 ftflow run <name> 跑一次"])
        return EXIT_OK
    metrics = {row.id: _job_metrics(root, row) for row in rows}
    lines = _status_lines(rows, len(reaped), metrics)
    data = []
    for row in rows:
        payload = row.to_dict()
        payload["metrics"] = metrics.get(row.id, {})
        data.append(payload)
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"{len(rows)} 个任务",
          data=data, lines=lines)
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


_SWEEP_LOG_RE = re.compile(
    r"^projects/([a-z][a-z0-9-]{1,38})/experiments/sweeps/[0-9a-f]{8}/exp-[0-9]{3,}/train\.log\Z"
)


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


def _cmd_logs(args: argparse.Namespace) -> int:
    if args.follow and args.as_json:
        raise FtwError(
            "--json 不能与 -f 同用：跟随是连续输出，没法装进一个信封",
            code=EXIT_CONFIG,
        )
    root = _project_root()
    job = jobs.get_job(root, args.job_id)
    path = _validated_cli_log_path(root, job)
    if not path.is_file():
        raise FtwError(f"日志还没写：{job.log_path}", hint=f"任务状态 {job.status}")
    extra_secrets = settings.secret_values_for_scrub(root)
    tail = [
        settings.scrub_secrets(line, extra_secrets)
        for line in logs.tail_lines(path, args.lines)
    ]
    _emit(args.as_json, ok=True, code=EXIT_OK, message=job.log_path,
          data={"job": job.to_dict(), "lines": tail}, lines=tail)
    if args.follow:
        return _follow_log(root, job, path)
    return EXIT_OK


# ---------------------------------------------------------------- 会话域（chat）
#
# ftflow chat（T-M1-16，REQ-M1-006）：REPL + send + list。
# 编排全部委托 core.chat 与 agent.planner 公共 API（ARCH-03 / EXT-09），
# 不经 HTTP 层、不直连 SQLite、不调用跨模块私有符号。

_CHAT_JOB_LISTENER_REGISTERED = False


def _register_chat_job_listener() -> None:
    """组合根装配（T-M1-12）：把 planner.on_job_terminal 注册为 Job 终态回调。"""
    global _CHAT_JOB_LISTENER_REGISTERED
    if _CHAT_JOB_LISTENER_REGISTERED:
        return
    chat.register_job_listener(planner.on_job_terminal)
    _CHAT_JOB_LISTENER_REGISTERED = True


def _terminal_refs_for_planner(_root: Path, job: jobs.Job) -> list[str]:
    """组合根传给 planner.backfill_job_terminal 的终态证据路径回调。"""
    return service.terminal_refs(job, job.status)


def _hardware_summary(alias: str) -> dict[str, Any] | None:
    try:
        cached = hardware.load_cached(alias)
    except Exception:
        return None
    if cached is None:
        return None
    return {
        "accelerator": cached.accelerator,
        "gpu_name": cached.gpu_name,
        "gpu_count": cached.gpu_count,
        "vram_total_mib": cached.vram_total_mib,
        "memory_gb": cached.memory_gb,
        "stale": cached.stale,
    }


def _list_targets_for_tools(ws_root: Path) -> list[dict[str, Any]]:
    """枚举远端目标（剥离私钥路径 key，并附带缓存硬件摘要）。"""
    rows: list[dict[str, Any]] = []
    for alias, record in sorted(remote.list_remotes(ws_root).items()):
        public = dict(record)
        public.pop("key", None)
        entry: dict[str, Any] = {"alias": alias, "kind": "remote", **public}
        hw = _hardware_summary(alias)
        if hw is not None:
            entry["hardware"] = hw
        rows.append(entry)
    return rows


def _remote_preflight_adapter(
    ws_root: Path, project: str, target: str
) -> list[dict[str, Any]]:
    """远端部署预检适配器：把 Check 对象序列化为字典列表。"""
    return [
        {"code": check.code, "ok": check.ok, "message": check.message, "hint": check.hint}
        for check in orchestrate.preflight_deploy(ws_root, project, target)
    ]


def _chat_runtime(root: Path) -> tuple[planner.ChatBackend, dict[str, Any]]:
    """chat 域组合根：真 Executors + 按环境构建 backend + 终态监听器 once-guard。"""
    orchestrate.register_local_executor(service.start_detached)
    executors = planner.Executors(
        root=root,
        start_detached=service.start_detached,
        stop_job=service.stop_job,
        dispatch_train=dispatch.dispatch_train,
        dispatch_stop=dispatch.stop_remote,
    )
    executors_map = dict(executors.as_mapping())
    executors_map.setdefault(tools.EXEC_LIST_TARGETS, _list_targets_for_tools)
    executors_map.setdefault(tools.EXEC_PREFLIGHT_REMOTE, _remote_preflight_adapter)
    executors_map.setdefault(tools.EXEC_RUNTIME_PLAN, dispatch.runtime_plan_for_target)
    chat.register_remote_deploy_preflight(_remote_preflight_adapter)
    _register_chat_job_listener()
    return planner.build_backend_for_workspace(root), executors_map


def _conversation_summary(conversation: chat.Conversation) -> dict[str, Any]:
    """会话摘要七字段（GET /api/conversations 同口径；brief 全文走详情）。"""
    return {
        "id": conversation.id,
        "title": conversation.title,
        "state": conversation.state,
        "stage": conversation.stage,
        "project": conversation.project,
        "job_id": conversation.job_id,
        "updated_at": conversation.updated_at,
    }


def _approval_summaries(root: Path, cid: str) -> dict[str, str]:
    """approval_id → 卡片摘要（摘要存在 approval 消息 content 里，approvals 行没有）。"""
    summaries: dict[str, str] = {}
    for message in chat.messages_after(root, cid, 0):
        content = message.get("content")
        if message.get("type") == chat.MessageType.APPROVAL.value and isinstance(content, dict):
            approval_id = content.get("approval_id")
            if approval_id:
                summaries[str(approval_id)] = str(content.get("summary") or "")
    return summaries


def _chat_state_lines(root: Path, cid: str) -> list[str]:
    """/state 输出：state/stage/project/job_id + pending 审批卡片（读取路径先做终态兜底）。"""
    conversation = chat.get_conversation(root, cid)
    planner.backfill_job_terminal(root, conversation, terminal_refs_fn=_terminal_refs_for_planner)
    conversation = chat.get_conversation(root, cid)  # 兜底可能推进了状态，重读
    pending = chat.list_approvals(root, cid, status="pending")
    summaries = _approval_summaries(root, cid)
    lines = [
        f"会话 {conversation.id}",
        f"state={conversation.state}  stage={conversation.stage}",
        f"project={conversation.project or '-'}  job_id={conversation.job_id or '-'}",
    ]
    if pending:
        lines.append(f"待审批卡片 {len(pending)} 张：")
        lines.extend(
            f"  {record.approval_id}  {record.kind.value}  {record.status}  "
            f"{summaries.get(record.approval_id, '')}"
            for record in pending
        )
    else:
        lines.append("待审批卡片：无")
    return lines


def _chat_turn(
    root: Path, cid: str, content: str,
    backend: planner.ChatBackend, executors_map: dict[str, Any],
) -> tuple[int, list[str]]:
    """发一条用户消息并同步跑一回合；返回 (user seq, 本轮新增 assistant 文本)。"""
    conversation = chat.get_conversation(root, cid)
    planner.backfill_job_terminal(root, conversation, terminal_refs_fn=_terminal_refs_for_planner)
    conversation = chat.get_conversation(root, cid)
    chat.ensure_message_open(conversation)
    before = chat.messages_after(root, cid, 0)
    since_seq = int(before[-1]["seq"]) if before else 0
    planner.run_planner_turn(
        root, cid, content, backend=backend, executors=executors_map, reraise_ftw=True
    )
    replies = [
        str(message["content"].get("text") or "")
        for message in chat.messages_after(root, cid, since_seq)
        if message.get("role") == chat.MessageRole.ASSISTANT.value
        and message.get("type") == chat.MessageType.TEXT.value
    ]
    conversation = chat.get_conversation(root, cid)
    if conversation.state == chat.ConversationState.STAGING.value:
        pending = chat.list_approvals(root, cid, status="pending")
        if pending:
            record = pending[-1]
            replies.append(
                f"待批准起训卡 {record.approval_id}（REPL：/approve {record.approval_id} approve）"
            )
    return planner.user_message_seq(root, cid, content), replies


def _chat_decide(
    root: Path, cid: str, aid: str, decision: str, note: str | None,
    executors_map: dict[str, Any],
) -> list[str]:
    """审批决策（decided_by=cli；简报编译未过抛非零退出码 FtwError，与 API 422 一致）。"""
    chat.get_conversation(root, cid)  # 会话不存在 → 码 30
    record = chat.get_approval(root, cid, aid)
    if record is None:
        raise FtwError(
            f"审批不存在：{aid}",
            code=EXIT_CONVERSATION_NOT_FOUND,
            hint="核对卡片 id，或用 /state 看当前待审批卡片",
        )
    if (
        decision == "approve"
        and record.status == "pending"
        and record.kind == chat.ApprovalKind.BRIEF
    ):
        errors = planner.brief_compile_errors(root, cid, record)
        if errors:
            detail = "；".join(f"{error['loc']}: {error['message']}" for error in errors)
            raise FtwError(
                f"简报编译未过（422 语义），卡片保持 pending、状态不变：{detail}",
                code=EXIT_CONFIG,
                hint="补齐简报必填字段后重新审批",
            )
    decided = chat.decide_approval(
        root, cid, aid, decision, note=note, decided_by="cli"
    )
    planner.run_decision_consequences(root, cid, record, decision, executors=executors_map)
    conversation = chat.get_conversation(root, cid)  # 链/兜底可能推进状态，重读
    return [f"审批 {aid} → {decided.status}", f"会话状态：{conversation.state}"]


def _chat_require_cid(cid: str) -> bool:
    """REPL 内建命令的会话前置：没有会话就提示继续，不把人踢出 REPL。"""
    if cid:
        return True
    print("当前还没有会话：先发一条诉求新建，或退出后用 ftflow chat --cid <cid> 接管")
    return False


def _cmd_chat_send(args: argparse.Namespace) -> int:
    """非交互补发消息（09 §5）：--new 先建会话再发首条；退出码 0/30/31/其他按 FtwError。"""
    root = _project_root()
    rest = list(args.rest)
    if args.new:
        if len(rest) != 1:
            raise FtwError(
                "send --new 需要〈text〉一个参数",
                hint='ftflow chat send --new "你的训练诉求"',
            )
        text = rest[0]
        conversation, _ = chat.create(root, args.title, text)  # POST /conversations 等价
        cid = conversation.id
        created = True
    else:
        if len(rest) != 2:
            raise FtwError(
                "send 需要〈cid〉〈text〉两个参数",
                hint='ftflow chat send <cid> "<text>"；新建会话用 ftflow chat send --new "<text>"',
            )
        cid, text = rest
        created = False
    backend, executors_map = _chat_runtime(root)
    chat.get_conversation(root, cid)  # 不存在 → 码 30，先于回合
    seq, replies = _chat_turn(root, cid, text, backend, executors_map)
    conversation = chat.get_conversation(root, cid)
    lines = []
    if created:
        lines.append(f"已创建会话 {cid}")
    lines.extend(replies)
    lines.append(f"会话 {cid}：state={conversation.state}")
    _emit(
        args.as_json, ok=True, code=EXIT_OK,
        message=f"消息已送达会话 {cid}" if not created else f"已创建会话 {cid} 并送达首条消息",
        data={"conversation_id": cid, "seq": seq, "state": conversation.state,
              "replies": replies},
        lines=lines,
    )
    return EXIT_OK


def _cmd_chat_list(args: argparse.Namespace) -> int:
    """会话列表（GET /api/conversations 数据源口径：同表同排序，直读 core.chat）。"""
    rows = chat.list_conversations(_project_root(), limit=max(1, int(args.limit)))
    summaries = [_conversation_summary(row) for row in rows]
    if not rows:
        _emit(args.as_json, ok=True, code=EXIT_OK, message="还没有会话", data=[],
              lines=["还没有会话；ftflow chat 输入诉求新建，或 ftflow chat send --new"])
        return EXIT_OK
    lines = [f"{'ID':<26}{'STATE':<12}{'STAGE':<9}TITLE"]
    lines.extend(
        f"{row['id']:<26}{row['state']:<12}{row['stage']:<9}{row['title']}"
        for row in summaries
    )
    _emit(args.as_json, ok=True, code=EXIT_OK, message=f"{len(rows)} 个会话",
          data=summaries, lines=lines)
    return EXIT_OK


CHAT_HELP_LINES = (
    "内建命令：/state 看状态与待审批卡片；/approve <aid> [note] 批准；",
    "/reject <aid> [note] 拒绝；/stop 停止在跑训练；/quit 退出。",
    "其余文本都作为用户消息发送；空行跳过。",
)


def _cmd_chat_repl(args: argparse.Namespace) -> int:
    """交互式 REPL（01-conversation §5）：逐行读 stdin，内建命令 + 普通消息。"""
    if args.as_json:
        raise FtwError(
            "--json 不能与交互 REPL 同用：REPL 是连续输出，没法装进一个信封",
            code=EXIT_CONFIG,
        )
    root = _project_root()
    backend, executors_map = _chat_runtime(root)
    cid = str(args.cid or "")
    if cid:
        chat.get_conversation(root, cid)  # 不存在 → 码 30
    lines = [f"ftflow chat（{cid or '未选会话'}）", *CHAT_HELP_LINES]
    recent = chat.list_conversations(root, limit=CHAT_REPL_PREVIEW)
    if recent:
        lines.append(f"最近 {len(recent)} 条会话（id / title / state）：")
        lines.extend(
            f"  {row.id}  {row.title}  {row.state}" for row in recent
        )
    else:
        lines.append("还没有会话：直接输入你的训练诉求即可新建。")
    print("\n".join(lines))
    while True:
        try:
            raw = input("chat> ")
        except (EOFError, KeyboardInterrupt):
            return EXIT_OK
        text = raw.strip()
        if not text:
            continue
        if text == "/quit":
            return EXIT_OK
        if text == "/state":
            if not _chat_require_cid(cid):
                continue
            print("\n".join(_chat_state_lines(root, cid)))
            continue
        if text.startswith("/approve") or text.startswith("/reject"):
            if not _chat_require_cid(cid):
                continue
            parts = text.split(maxsplit=2)
            if len(parts) < 2:
                print("用法：/approve <aid> [note]（/state 看卡片 id）")
                continue
            decision = "approve" if parts[0] == "/approve" else "reject"
            note = parts[2] if len(parts) > 2 else None
            try:
                print("\n".join(_chat_decide(root, cid, parts[1], decision, note, executors_map)))
            except FtwError as exc:
                # 已决（32）/不存在（30）等：打印信封语义后 REPL 继续。
                print(f"错误 {exc.code}：{exc.message}")
                if exc.hint:
                    print(f"提示：{exc.hint}")
            continue
        if text == "/stop":
            if not _chat_require_cid(cid):
                continue
            conversation = chat.get_conversation(root, cid)
            if conversation.state != chat.ConversationState.RUNNING.value:
                print(f"会话不在 running（当前 {conversation.state}），无需停止")
                continue
            # planner 停止入口（08 §1 第 7 轮）：出停止卡片（L3），/approve 后执行。
            _, replies = _chat_turn(root, cid, "停止训练", backend, executors_map)
            print("\n".join(replies))
            continue
        # 普通消息：无会话时首条输入新建会话（POST /conversations 等价）再跑回合。
        if not cid:
            conversation, _ = chat.create(root, "", text)
            cid = conversation.id
            print(f"已创建会话 {cid}")
        try:
            _, replies = _chat_turn(root, cid, text, backend, executors_map)
        except FtwError as exc:
            print(f"错误 {exc.code}：{exc.message}")
            if exc.hint:
                print(f"提示：{exc.hint}")
            continue
        for reply in replies:
            print(reply)
        conversation = chat.get_conversation(root, cid)
        print(f"[{conversation.state} · {conversation.stage}]")


def _cmd_chat(args: argparse.Namespace) -> int:
    if args.chat_command == "send":
        return _cmd_chat_send(args)
    if args.chat_command == "list":
        return _cmd_chat_list(args)
    return _cmd_chat_repl(args)


def main(argv: list[str] | None = None) -> int:
    orchestrate.register_local_executor(service.start_detached)
    doctor.register_remote_checker(remote.doctor_remote_checker)
    args = build_parser().parse_args(argv)
    handlers = {
        "init": _cmd_init,
        "new": _cmd_new,
        "list": _cmd_list,
        "project": _cmd_project,
        "validate": _cmd_validate,
        "select": _cmd_select,
        "show": _cmd_show,
        "verify": _cmd_verify,
        "regenerate": _cmd_regenerate,
        "run": _cmd_run,
        "status": _cmd_status,
        "daemon": _cmd_daemon,
        "logs": _cmd_logs,
        "image": _cmd_image,
        "train": _cmd_train,
        "eval": _cmd_eval,
        "serve": _cmd_serve,
        "sweep": _cmd_sweep,
        "target": _cmd_remote,
        "deploy": _cmd_deploy,
        "import": _cmd_import,
        "export": _cmd_export,
        "model": _cmd_model,
        "up": _cmd_up,
        "doctor": _cmd_doctor,
        "distill": _cmd_distill,
        "web": _cmd_web,
        "audit": _cmd_audit,
        "report": _cmd_report,
        "data": _cmd_data,
        "pull": _cmd_pull,
        "agent": _cmd_agent,
        "save": _cmd_save,
        "archive": _cmd_archive,
        "retry": _cmd_retry,
        "stop": _cmd_stop,
        "chat": _cmd_chat,
    }
    try:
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


if __name__ == "__main__":
    sys.exit(main())
