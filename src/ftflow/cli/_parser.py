"""ftflow CLI argparse 构建器：按领域拆分 subparser 注册，保持选项与顺序单一真源。"""

from __future__ import annotations

import argparse
from typing import Any

from ftflow import __version__
from ftflow.agent.collect import INPUT_MANIFEST, SOURCE_DIR
from ftflow.core import autoresearch, distill_v2, doc_ingest, model_export, trace_import
from ftflow.deploy import cloud_providers, remote

# 会话域（09 §5）：chat list 默认条数。
CHAT_LIST_DEFAULT_LIMIT = 20

_SubParsers = Any


def _add(
    sub: _SubParsers, common: argparse.ArgumentParser, name: str, help_text: str
) -> argparse.ArgumentParser:
    """子命令注册：每个都带 --json（PRD §10.4：所有命令支持 --json）。"""
    return sub.add_parser(name, help=help_text, parents=[common])


def _add_workspace_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_init = _add(sub, common, "init", "初始化 workspace")
    p_init.add_argument("--name", default=None, help="workspace 名，默认取目录名")
    p_init.add_argument("--force", action="store_true", help="workspace 已存在时重建清单")

    p_new = _add(sub, common, "new", "从数据或目标生成工程骨架")
    p_new.add_argument("name", help="工程名，小写字母开头，可含数字与连字符")
    p_new.add_argument("--goal", default=None, help="一句话目标，写进 project.yaml")
    p_new.add_argument("--model", default=None, help="基座模型 id，默认 Qwen/Qwen2.5-0.5B-Instruct")
    p_new.add_argument("--data", default=None, help="数据文件，导入为 datasets/source/raw.jsonl")

    _add(sub, common, "list", "列出 workspace 内的工程")

    # PRD US-MGR-004 的工程状态表：`project list` 是契约名，`ftflow list` 是同一个入口。
    p_project = _add(sub, common, "project", "工程管理：状态表、归档与恢复")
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


def _add_spec_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_val = _add(sub, common, "validate", "校验 project.yaml")
    p_val.add_argument("names", nargs="*", help="工程名；缺省校验全部")

    p_show = _add(sub, common, "show", "查看工程概览或编译后的执行计划")
    p_show.add_argument("name", help="工程名")
    p_show.add_argument("--plan", action="store_true", help="打印编译后的步骤 DAG 与缓存键")

    p_select = _add(sub, common, "select", "硬件感知选型：打印推荐卡；--apply 把主推荐写进 Spec")
    p_select.add_argument("name", help="工程名")
    p_select.add_argument(
        "--target", default="", help="目标机别名（默认取 Spec training.target，再退本机）"
    )
    p_select.add_argument(
        "--apply", action="store_true", help="把主推荐的 precision/lora/efficiency/超参写进 Spec"
    )

    p_verify = _add(sub, common, "verify", "验收生成物契约 G1–G5（失败退出码 12）")
    p_verify.add_argument("name", nargs="?", help="工程名；缺省验收全部")
    p_verify.add_argument(
        "--standalone",
        action="store_true",
        help="加上 G3/G5：拷走平台仍可运行（会真跑一次 build_data.py）",
    )

    p_regen = _add(sub, common, "regenerate", "按当前 Spec 重新渲染；改动写 .ftflow-new，不覆盖")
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


def _add_run_train_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_run = _add(sub, common, "run", "执行一次数据构建并记入 JobStore")
    p_run.add_argument("name", help="工程名")
    p_run.add_argument(
        "--detach", action="store_true", help="后台执行，立即返回；用 status/logs 查看"
    )
    p_run.add_argument("--container", action="store_true", help="用 podman 镜像执行（ADR-0002）")

    p_train = _add(sub, common, "train", "用 LLaMA-Factory 执行训练配方")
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

    p_save = _add(sub, common, "save", "提交工程内的文本改动")
    p_save.add_argument("name", help="工程名")
    p_save.add_argument("-m", "--message", default="chore: ftflow save", help="提交说明")

    p_archive = _add(sub, common, "archive", "给工程打归档 tag（与 project archive 同一个入口）")
    p_archive.add_argument("name", help="工程名")
    p_archive.add_argument(
        "--yes", action="store_true", help="非交互环境显式批准（默认要人工确认）"
    )

    p_retry = _add(sub, common, "retry", "人工重试一个 failed 任务（原地回到 queued）")
    p_retry.add_argument("job_id", help="任务 id")

    p_stop = _add(sub, common, "stop", "人工停止一个后台任务（SIGTERM→宽限→SIGKILL）")
    p_stop.add_argument("job_id", help="任务 id")
    p_stop.add_argument("--grace", type=int, default=10, help="SIGTERM 后等多少秒再强杀")


def _add_eval_serve_web_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_eval = _add(sub, common, "eval", "评测基座与 adapter，写 reports/evaluation.json")
    p_eval.add_argument("name", help="工程名")
    p_eval.add_argument("--detach", action="store_true", help="后台执行，立即返回")
    p_eval.add_argument("--adapter", default="", help="adapter 目录（相对工程根）")

    p_serve = _add(sub, common, "serve", "起推理服务（/health 与 /v1/chat/completions）")
    p_serve.add_argument("name", help="工程名")
    p_serve.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    p_serve.add_argument("--detach", action="store_true", help="后台执行，立即返回")

    p_web = _add(sub, common, "web", "启动本地 Web 控制台（读写控制面 API 与引导界面）")
    p_web.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机")
    p_web.add_argument("--port", type=int, default=8000, help="端口，默认 8000")
    p_web.add_argument("--token", default="", help="Bearer token；非本机监听时必须给")
    p_web.add_argument("--static", default="", help="前端 dist 目录；默认自动找仓库 web/dist")
    p_web.add_argument(
        "--open",
        action="store_true",
        help="服务就绪后自动在默认浏览器打开控制台",
    )
    p_web.add_argument(
        "--app",
        action="store_true",
        help="以独立应用窗口（Edge/Chrome --app）启动控制台，未找到时回退默认浏览器",
    )


def _add_artifact_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_import = _add(sub, common, "import", "导入数据")
    p_import.add_argument("name", help="工程名")
    p_import.add_argument("--source", default="", help="数据文件路径（jsonl/json/csv/xlsx）")
    p_import.add_argument("--format", default="", choices=["", "jsonl", "json", "csv", "xlsx"])

    p_export = _add(
        sub,
        common,
        "export",
        "导出可独立运行的工程代码骨架（不含数据集与模型权重；导出权重请用 ftflow model export）",
    )
    p_export.add_argument("name", help="工程名")
    p_export.add_argument("--to", required=True, help="导出目标目录")

    p_model = _add(sub, common, "model", "模型资产：导出合并权重、GGUF 与 Ollama Modelfile")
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


def _add_orchestration_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_up = _add(
        sub,
        common,
        "up",
        "一键编排：validate → select → data.build → audit → train（可选 --eval）",
    )
    p_up.add_argument("name", help="工程名")
    p_up.add_argument("--target", default="", help="远端目标别名；缺省在本机执行")
    p_up.add_argument("--eval", dest="run_eval", action="store_true", help="训练成功后自动运行评测")
    p_up.add_argument(
        "--dry-run", action="store_true", help="零副作用：只打印每步 run/skip 计划与等价单步 CLI"
    )
    p_up.add_argument(
        "--yes", action="store_true", help="非交互环境确认远端高成本派发（R4 审批门）"
    )

    p_doctor = _add(sub, common, "doctor", "环境体检与受 R4 审批保护的工作区自举修复")
    p_doctor.add_argument("--target", default="", help="附加检查指定远端目标（别名）")
    p_doctor.add_argument(
        "--fix", action="store_true", help="对白名单内工作区目录/权限问题执行修复（需 --yes）"
    )
    p_doctor.add_argument(
        "--yes", action="store_true", help="确认 --fix 变更计划（R4 审批门）"
    )


def _add_distill_parser(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_distill = _add(sub, common, "distill", "教师蒸馏：估算/合成/监控/报告/打包")
    dsub = p_distill.add_subparsers(dest="distill_command", required=True)

    d_plan = _add(dsub, common, "plan", "估算这批数据的成本（不发请求）")
    d_plan.add_argument("name", help="工程名")
    d_plan.add_argument("--tokens-per-sample", type=int, default=1200, help="每条输出 token 估算")

    d_run = _add(dsub, common, "run", "合成：写 traces 与成本报告")
    d_run.add_argument("name", help="工程名")
    d_run.add_argument("--limit", type=int, default=None, help="本次最多合成多少条")
    d_run.add_argument("--concurrency", type=int, default=None, help="并发数，默认取 Spec")
    d_run.add_argument("--fixture", default="", help="录制的教师响应 JSONL，无 key 时回放")
    d_run.add_argument(
        "--approve", action="store_true", help="显式批准无预算上限的付费云端蒸馏（R4）"
    )

    d_status = _add(dsub, common, "status", "查看进度：done/failed/cached/花费")
    d_status.add_argument("name", help="工程名")

    d_report = _add(dsub, common, "report", "渲染蒸馏报告")
    d_report.add_argument("name", help="工程名")

    d_build = _add(dsub, common, "build", "把通过的 traces 打成可训练数据集")
    d_build.add_argument("name", help="工程名")
    d_build.add_argument("--version", default="v001", help="数据集版本号，默认 v001")
    d_build.add_argument(
        "--to-training", action="store_true", help="同时写 datasets/validated，训练可直接读"
    )


def _add_remote_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_remote = _add(sub, common, "target", "远程目标：SSH 探测、agent 安装与产物回收")
    p_remote.add_argument(
        "action",
        choices=["add", "list", "test", "remove", "plan", "deploy", "status", "collect"],
    )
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
    p_remote.add_argument(
        "--agent-port", type=int, default=0, help="远端 agent 监听端口，0 表示由系统分配"
    )
    p_remote.add_argument("--force", action="store_true", help="版本一致也重启 agent")
    p_remote.add_argument(
        "--accept-new-host-key",
        action="store_true",
        help="首次连接时确认并钉住主机指纹（确认后指纹变了就拒）",
    )
    p_remote.add_argument(
        "--unit",
        choices=["auto", "systemd", "nohup"],
        default="auto",
        help="自启方式：auto 有 linger 用 systemd，否则 nohup",
    )

    p_deploy = _add(sub, common, "deploy", "远程目标安装 agent 并自启（target deploy 的等价命令）")
    p_deploy.add_argument("alias", help="目标别名")
    p_deploy.add_argument("--python", default="", help="远端 Python 3.11+ 路径；默认自动探测")
    p_deploy.add_argument(
        "--agent-port", type=int, default=0, help="远端 agent 监听端口，0 表示由系统分配"
    )
    p_deploy.add_argument("--force", action="store_true", help="版本一致也重启 agent")
    p_deploy.add_argument(
        "--accept-new-host-key", action="store_true", help="首次连接时确认并钉住主机指纹"
    )
    p_deploy.add_argument(
        "--unit",
        choices=["auto", "systemd", "nohup"],
        default="auto",
        help="自启方式：auto 有 linger 用 systemd，否则 nohup",
    )


def _add_data_and_sweep_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_sweep = _add(sub, common, "sweep", "换模型/配方跑多组，失败不阻塞，出对比表")
    p_sweep.add_argument("name", help="工程名")
    p_sweep.add_argument("--models", default="", help="逗号分隔的模型 id 或本地路径")
    p_sweep.add_argument("--recipes", default="", help="recipes/ 下的配方名，逗号分隔")
    p_sweep.add_argument("--fail-fast", action="store_true", help="任一组合失败即停")
    p_sweep.add_argument("--report", default="", metavar="KEY", help="只打印已有 sweep 报告")

    p_audit = _add(sub, common, "audit", "训练集与评测集重叠审计，重叠时退出码 11")
    p_audit.add_argument("name", help="工程名")

    p_pull = _add(sub, common, "pull", "下载模型到工作区缓存")
    p_pull.add_argument("name", help="工程名")
    p_pull.add_argument(
        "--model", action="store_true", help="下载 Spec 里 model.id 指向的模型（US-DATA-006）"
    )

    p_data = _add(sub, common, "data", "数据：画像")
    data_sub = p_data.add_subparsers(dest="data_command", required=True)
    p_data_profile = data_sub.add_parser(
        "profile", help="生成或刷新数据画像与生成说明", parents=[common]
    )
    p_data_profile.add_argument("name", help="工程名")

    p_agent = _add(sub, common, "agent", "数据 Agent：出提案；apply 在人确认后执行")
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


def _add_runtime_ops_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_daemon = _add(sub, common, "daemon", "常驻 supervisor：托管后台任务")
    daemon_sub = p_daemon.add_subparsers(dest="daemon_command", required=True)
    daemon_sub.add_parser("start", help="起 supervisor 并接管在跑的任务", parents=[common])
    daemon_sub.add_parser("stop", help="停 supervisor（不动在跑的任务）", parents=[common])
    daemon_sub.add_parser("status", help="看 supervisor 与托管任务", parents=[common])

    p_report = _add(sub, common, "report", "从 evaluation.json 生成 markdown 报告")
    p_report.add_argument("name", help="工程名")

    p_image = _add(sub, common, "image", "管理运行镜像")
    p_image.add_argument("action", choices=["build"], help="build：构建 ftflow-runtime 镜像")
    p_image.add_argument(
        "name",
        nargs="?",
        help="工程名；给了就把镜像 digest 钉进这个工程的 Spec（runtime.image_digest）",
    )

    p_status = _add(sub, common, "status", "查看最近任务")
    p_status.add_argument("--limit", type=int, default=20, help="条数，默认 20")
    p_status.add_argument("--watch", action="store_true", help="持续刷新任务表，Ctrl-C 退出")

    p_logs = _add(sub, common, "logs", "查看任务日志")
    p_logs.add_argument("job_id", help="任务 id")
    p_logs.add_argument("-n", "--lines", type=int, default=50, help="末尾行数，默认 50")
    p_logs.add_argument(
        "-f", "--follow", action="store_true", help="跟出新行；任务结束或 Ctrl-C 退出"
    )


def _add_chat_parser(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_chat = _add(sub, common, "chat", "会话：交互 REPL、非交互 send 与会话列表（T-M1-16）")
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
        "--limit",
        type=int,
        default=CHAT_LIST_DEFAULT_LIMIT,
        help=f"条数，默认 {CHAT_LIST_DEFAULT_LIMIT}",
    )


def _add_roi_and_rft_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_roi = _add(sub, common, "roi", "L1 微调 ROI 测算（Decimal 精确核算）")
    p_roi.add_argument("--monthly-requests", type=int, required=True, help="月度请求总量")
    p_roi.add_argument("--avg-input-tokens", type=int, required=True, help="平均输入 token 数")
    p_roi.add_argument("--avg-output-tokens", type=int, required=True, help="平均输出 token 数")
    p_roi.add_argument("--currency", choices=["CNY", "USD"], default="CNY", help="结算币种")
    p_roi.add_argument("--api-preset", choices=["default", "frontier", "fast"], default="default")
    p_roi.add_argument("--api-input-per-1m", default=None, help="自定义输入单价（每百万 token）")
    p_roi.add_argument("--api-output-per-1m", default=None, help="自定义输出单价（每百万 token）")
    p_roi.add_argument(
        "--deploy-mode", choices=["local_ollama", "cloud_gpu"], default="local_ollama"
    )
    p_roi.add_argument("--monthly-infra-cost", default=None, help="自定义月度自建固定成本")
    p_roi.add_argument("--one-time-train-cost", default="0", help="一次性训练成本（默认 0）")
    p_roi.add_argument(
        "--task-type",
        choices=[
            "dynamic_knowledge_qa",
            "distill_small_model",
            "structured_tool_use",
            "domain_style_ocr",
            "other",
        ],
        default="distill_small_model",
    )

    p_rft = _add(sub, common, "rft", "L1 RFT 评分器预设列表与离线试跑")
    rsub = p_rft.add_subparsers(dest="rft_command", required=True)
    _add(rsub, common, "presets", "列出内置评分器预设")
    r_test = _add(rsub, common, "test", "离线批量试跑评分器（硬禁 python_sandbox）")
    r_test.add_argument("--preset", default="", help="内置预设名（与 --spec 二选一）")
    r_test.add_argument("--spec", default="", help="GraderSpec JSON 文件路径（<=2 MiB）")
    r_test.add_argument("--samples", required=True, help="GraderSample 数组 JSON 路径（<=2 MiB）")


def _add_ingest_and_traces_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_ingest = _add(sub, common, "ingest", "文档摄取：引擎探测、切块预览与蒸馏种子写入")
    isub = p_ingest.add_subparsers(dest="ingest_command", required=True)
    _add(isub, common, "engines", "探测本机可用文档解析引擎")
    i_doc = _add(isub, common, "doc", "解析文档并防泄漏切块（默认干跑预览，--write 写种子）")
    i_doc.add_argument("name", help="工程名")
    i_doc.add_argument("--file", required=True, help="本地文档路径（<=20 MiB，拒软链）")
    i_doc.add_argument("--engine", choices=sorted(doc_ingest.ALLOWED_DOC_ENGINES), default="auto")
    i_doc.add_argument("--max-chunk-chars", type=int, default=doc_ingest.DEFAULT_MAX_CHARS)
    i_doc.add_argument("--overlap-chars", type=int, default=doc_ingest.DEFAULT_OVERLAP_CHARS)
    i_doc.add_argument("--instruction-prefix", default="", help="--write 时附加的指令前缀")
    i_doc.add_argument("--write", action="store_true", help="备份后写入 distill/tasks/seeds.jsonl")

    p_traces = _add(sub, common, "traces", "生产 Trace：脱敏预览解析与 R2 防泄漏导入")
    tsub = p_traces.add_subparsers(dest="traces_command", required=True)
    t_parse = _add(tsub, common, "parse", "零写入预览解析与 PII 检测")
    t_parse.add_argument("name", help="工程名")
    t_parse.add_argument("--file", required=True, help="Trace 文件路径（<=20 MiB，拒软链）")
    t_parse.add_argument("--format", choices=sorted(trace_import.SUPPORTED_FORMATS), default="auto")
    t_parse.add_argument(
        "--strip-system-prompt", choices=sorted(trace_import.STRIP_MODES), default="repeated"
    )
    t_parse.add_argument("--pii-mode", choices=sorted(trace_import.PII_MODES), default="redact")
    t_parse.add_argument(
        "--max-rows", type=int, default=None, help="解析条数上限（超限 fail-closed）"
    )

    t_imp = _add(tsub, common, "import", "过滤 R2 test.jsonl 重叠并留快照导入 raw.jsonl")
    t_imp.add_argument("name", help="工程名")
    t_imp.add_argument("--file", required=True, help="Trace 文件路径（<=20 MiB，拒软链）")
    t_imp.add_argument("--format", choices=sorted(trace_import.SUPPORTED_FORMATS), default="auto")
    t_imp.add_argument(
        "--strip-system-prompt", choices=sorted(trace_import.STRIP_MODES), default="repeated"
    )
    t_imp.add_argument("--pii-mode", choices=sorted(trace_import.PII_MODES), default="redact")
    t_imp.add_argument("--rebuild", action="store_true", help="导入后立即重建训练切分")


def _add_autoresearch_and_upgrade_parsers(
    sub: _SubParsers, common: argparse.ArgumentParser
) -> None:
    p_ar = _add(sub, common, "autoresearch", "L1 Safe-AutoResearch 计划预演与会话查询")
    asub = p_ar.add_subparsers(dest="autoresearch_command", required=True)
    a_plan = _add(asub, common, "plan", "只读预演预算硬顶、轮次计划与失败聚类")
    a_plan.add_argument("name", help="工程名")
    a_plan.add_argument("--budget-cap", type=float, required=True, help="最大预算上限")
    a_plan.add_argument("--currency", choices=["CNY", "USD"], default="CNY")
    a_plan.add_argument("--max-rounds", type=int, default=5, help="最大实验轮次（1..20）")
    a_plan.add_argument("--cost-per-round", type=float, default=None, help="单轮估算成本")
    a_plan.add_argument("--max-no-improve", type=int, default=3, help="连续无提升早停阈值")
    a_plan.add_argument(
        "--metric",
        choices=["eval_loss", "char_f1", "grpo_reward", "judge_win_rate"],
        default="char_f1",
    )
    a_plan.add_argument("--target-value", type=float, default=0.85, help="目标指标值")
    a_plan.add_argument("--min-delta", type=float, default=0.01, help="最小有效改善幅度")
    a_plan.add_argument("--no-failure-synth", action="store_true", help="禁用失败驱动样本合成")

    a_status = _add(asub, common, "status", "查看工程 AutoResearch 会话账本")
    a_status.add_argument("name", help="工程名")
    a_status.add_argument("--run-id", default="", help="指定会话 ID（ar-...）")
    a_status.add_argument("--limit", type=int, default=autoresearch.DEFAULT_LIST_LIMIT)

    p_upg = _add(sub, common, "upgrade", "基座换代回归：只读规划与三方对比报告")
    usub = p_upg.add_subparsers(dest="upgrade_command", required=True)
    u_plan = _add(usub, common, "plan", "只读生成换代规划与冻结 test.jsonl 哈希")
    u_plan.add_argument("name", help="工程名")
    u_plan.add_argument("--new-model", required=True, help="新基座模型 ID 或本地路径")
    u_plan.add_argument("--source", choices=["modelscope", "hf", "local"], default="modelscope")
    u_plan.add_argument("--dataset-version", default=None, help="数据集版本（可选）")
    u_plan.add_argument("--target", default="local", help="目标别名（默认 local）")

    u_cmp = _add(usub, common, "compare", "三方回归对比（默认存不可变报告，--no-save 干跑）")
    u_cmp.add_argument("name", help="工程名")
    u_cmp.add_argument("--old-eval", required=True, help="旧微调 EvalSnapshot JSON（<=2 MiB）")
    u_cmp.add_argument("--new-base-eval", required=True, help="新基座 EvalSnapshot JSON（<=2 MiB）")
    u_cmp.add_argument("--new-ft-eval", default="", help="新微调 EvalSnapshot JSON（可选）")
    u_cmp.add_argument(
        "--metric", choices=["char_f1", "loss", "ppl", "pass_rate"], default="char_f1"
    )
    u_cmp.add_argument("--min-gain", type=float, default=0.0)
    u_cmp.add_argument("--max-regression-rate", type=float, default=0.05)
    u_cmp.add_argument("--expected-test-sha256", default=None, help="期望冻结 test.jsonl SHA-256")
    u_cmp.add_argument("--no-save", action="store_true", help="仅打印判决，不写报告文件")


def _add_distill_v2_parser(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_dv2 = _add(sub, common, "distill-v2", "L1 Distill 2.0：OPD/SDFT 干跑规划与 RULER 评分")
    dsub = p_dv2.add_subparsers(dest="distill_v2_command", required=True)
    d_plan = _add(dsub, common, "plan", "只读生成 OPD 或 SDFT 干跑规划（零网络请求）")
    d_plan.add_argument("name", help="工程名")
    d_plan.add_argument("--mode", choices=["opd", "sdft"], required=True)
    d_plan.add_argument("--teacher", default="", help="教师模型 ID（OPD 必填）")
    d_plan.add_argument("--teacher-endpoint", default="", help="自托管教师端点 URL（OPD 必填）")
    d_plan.add_argument("--student", default="", help="学生/基座模型 ID（默认取 Spec）")
    d_plan.add_argument("--sample-count", type=int, default=1000)
    d_plan.add_argument("--max-seq-len", type=int, default=distill_v2.DEFAULT_SEQ_LEN)
    d_plan.add_argument(
        "--kl-direction", choices=["reverse_kl", "forward_kl", "jsd"], default="reverse_kl"
    )
    d_plan.add_argument("--top-k-logprobs", type=int, default=distill_v2.DEFAULT_TOP_K_LOGPROBS)
    d_plan.add_argument("--temperature", type=float, default=distill_v2.DEFAULT_TEMPERATURE)
    d_plan.add_argument("--replay-ratio", type=float, default=distill_v2.DEFAULT_REPLAY_RATIO)
    d_plan.add_argument("--ema-decay", type=float, default=distill_v2.DEFAULT_EMA_DECAY)
    d_plan.add_argument("--kl-weight", type=float, default=distill_v2.DEFAULT_KL_WEIGHT)

    d_ruler = _add(dsub, common, "ruler", "离线 RULER 组内相对评分（确定性，禁沙箱）")
    d_ruler.add_argument("--prompt", required=True, help="原始提示词")
    d_ruler.add_argument("--candidates", required=True, help="候选回答数组 JSON（<=2 MiB）")
    d_ruler.add_argument(
        "--criterion", action="append", default=[], help="评分标准（可重复，至少 1 条）"
    )
    d_ruler.add_argument("--reference", default=None, help="参考答案（可选）")
    d_ruler.add_argument("--length-penalty", type=float, default=distill_v2.DEFAULT_LENGTH_PENALTY)


def _add_cloud_parser(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    p_cloud = _add(sub, common, "cloud", "L1 云 GPU FinOps（仅列表、报价与预算预估，禁开机）")
    csub = p_cloud.add_subparsers(dest="cloud_command", required=True)
    _add(csub, common, "providers", "列出支持的云 GPU 供应商与配置状态")
    c_offers = _add(csub, common, "offers", "查询供应商实时报价")
    c_offers.add_argument("--provider", required=True, help="供应商名（runpod/autodl/vastai）")
    c_offers.add_argument("--gpu", default="", help="按 GPU 名称关键字过滤")
    c_offers.add_argument("--min-vram-gb", type=float, default=None)
    c_offers.add_argument(
        "--min-reliability", type=float, default=cloud_providers.DEFAULT_MIN_RELIABILITY
    )
    c_offers.add_argument("--max-price-per-hour", default=None, help="每小时最高单价")

    c_plan = _add(csub, common, "plan", "干跑估算云卡运行费用与自动关机策略")
    c_plan.add_argument("--provider", required=True, help="供应商名（runpod/autodl/vastai）")
    c_plan.add_argument("--offer-id", required=True, help="市场报价 offer_id")
    c_plan.add_argument("--gpu", default="", help="GPU 型号名称")
    c_plan.add_argument("--price-per-hour", required=True, help="小时单价（Decimal）")
    c_plan.add_argument("--currency", choices=["USD", "CNY"], required=True)
    c_plan.add_argument("--runtime-minutes", type=int, default=120, help="运行时长分钟（15..1440）")
    c_plan.add_argument("--disk-gb", type=int, default=50)
    c_plan.add_argument("--network-volume-gb", type=int, default=0)
    c_plan.add_argument("--idle-minutes", type=int, default=15, help="空闲自动停机宽限分钟")


def _add_v2_parsers(sub: _SubParsers, common: argparse.ArgumentParser) -> None:
    """注册 v2.0 / M4-A / M5 八组 Coding Agent CLI 命令（全继承 --json/--compact）。"""
    _add_roi_and_rft_parsers(sub, common)
    _add_ingest_and_traces_parsers(sub, common)
    _add_autoresearch_and_upgrade_parsers(sub, common)
    _add_distill_v2_parser(sub, common)
    _add_cloud_parser(sub, common)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ftflow", description="Agent-native 微调工程生成与执行平台"
    )
    parser.add_argument("--version", action="version", version=f"ftflow {__version__}")
    parser.add_argument("--json", action="store_true", dest="as_json", help="输出 JSON 信封")
    parser.add_argument(
        "--compact",
        action="store_true",
        dest="compact",
        help="压缩 JSON 输出至 ≤4 KB（供 Coding Agent 低 token 消费）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # PRD §10.4：每个子命令都支持 --json，放在子命令前后都行。
    # default=SUPPRESS：子命令没给 --json/--compact 时不写对应属性，
    # 否则子解析器的默认值 False 会盖掉全局的 True（ftflow --json list 就废了）。
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        default=argparse.SUPPRESS,
        help="输出 JSON 信封",
    )
    common.add_argument(
        "--compact",
        action="store_true",
        dest="compact",
        default=argparse.SUPPRESS,
        help="压缩 JSON 输出至 ≤4 KB（供 Coding Agent 低 token 消费）",
    )

    _add_workspace_parsers(sub, common)
    _add_spec_parsers(sub, common)
    _add_run_train_parsers(sub, common)
    _add_eval_serve_web_parsers(sub, common)
    _add_artifact_parsers(sub, common)
    _add_orchestration_parsers(sub, common)
    _add_distill_parser(sub, common)
    _add_remote_parsers(sub, common)
    _add_data_and_sweep_parsers(sub, common)
    _add_runtime_ops_parsers(sub, common)
    _add_chat_parser(sub, common)
    _add_v2_parsers(sub, common)
    return parser
