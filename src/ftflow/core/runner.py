"""执行生成工程的数据构建或训练，并把结果记进 JobStore。

host 模式直接跑生成物；容器模式走 Podman/Docker（ADR-0002/0033）；训练只经引擎 CLI。
每次运行落一个 experiments/exp-<NNN>/ 运行目录：命令凭证、运行摘要、状态（AGENTS §6.7 #5）。
失败任务只能人工 `ftflow retry` 回到 queued（AGENTS §3.4）。

并发口径（AGENTS R6、PRD 退出码 17）：同工程同一时刻只允许一个任务，
GPU 类任务还要独占 GPU 锁；锁用 flock，进程被 kill 由内核释放。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from ftflow.core import generator, jobs, locks, models, ports, vram
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_INTERNAL, EXIT_PREFLIGHT, FtwError
from ftflow.core.paths import assert_no_symlink_chain, workspace_root
from ftflow.core.spec import load_project


def _engine() -> Any:
    return ports.get_engine_adapter()


def _container() -> Any:
    return ports.get_container_runtime()


KIND_BUILD = "data.build"
KIND_BUILD_CONTAINER = "data.build.container"
KIND_TRAIN = f"train.{_engine().KIND}"
KIND_TRAIN_CONTAINER = f"train.{_engine().KIND}.container"
# 远端派发的训练：跑在目标机上，本机不持有进程（deploy/dispatch.py）。
KIND_TRAIN_REMOTE = "train.remote"
# sweep 的每个组合也算一次训练：占 GPU 锁、引擎与超时口径都跟训练一样。
KIND_SWEEP = f"train.sweep.{_engine().KIND}"
KIND_EVAL = "eval.compare"
KIND_SERVE = "serve.http"
KIND_DISTILL = "distill.run"
KIND_MODEL_PULL = "model.pull"
SERVE_HOST = "127.0.0.1"
SERVE_PORT = 8000
EVAL_PYTHON_ENV = "FTFLOW_PYTHON"
TRAIN_VENV_PYTHON = Path(".cache") / "train-venv" / "bin" / "python"

INTERNAL_EXIT = EXIT_INTERNAL
RESUME_EXIT = 7
# 环境预检不过（PRD §10.4 的 10）：方法在这个环境里跑不起来就别起跑。
PREFLIGHT_EXIT = EXIT_PREFLIGHT
# 前台流式执行时内存仅保留日志尾部用于失败诊断，防止大日志撑爆内存。
STREAM_TAIL_MAX_CHARS = 65536
GIT_TIMEOUT = 10
# 容器名前缀：容器名带任务 id，daemon status 才能把托管任务对到容器 ID。
CONTAINER_PREFIX = "ftflow-"
CONTAINER_TIMEOUT_S = 10

# 超时按任务类型给：训练时长由配方决定，不能用固定墙钟上限把它 SIGKILL
# （AGENTS R1 不杀训练；一次真实训练常常跑几小时）。
# 便宜的任务给上限，免得卡死的进程一直占着工程锁与 GPU 锁。
TIMEOUT_BY_KIND: dict[str, int | None] = {
    KIND_BUILD: 3600,
    KIND_BUILD_CONTAINER: 3600,
    KIND_EVAL: 7200,
    KIND_SERVE: None,
    KIND_TRAIN: None,
    KIND_TRAIN_CONTAINER: None,
    KIND_MODEL_PULL: models.DOWNLOAD_TIMEOUT_S,
}
DEFAULT_TIMEOUT = 3600

# output_dir 与续训指针是每次运行自己决定的，不算超参。
IGNORED_RECIPE_KEYS = frozenset({"output_dir", "resume_from_checkpoint"})

# 折线的点数上限：前端画的是趋势，太密的点只是拖慢响应。
SERIES_MAX_POINTS = 200

# 只用于兼容还没传结构化 port 的老调用方（CLI 的 --detach 分支）。
PORT_COMMAND_RE = re.compile(r"--port\s+(\d+)")


@dataclass(frozen=True)
class RuntimeSettings:
    """工程的运行设置：mode / engine / image / gpu 与重启策略（Spec 的 runtime 段）。"""

    mode: str = "host"
    engine: Literal["podman", "docker"] = "podman"
    mode_explicit: bool = False
    image: str = field(default_factory=lambda: str(_container().IMAGE))
    image_digest: str | None = None
    gpu: str = "all"
    model_source: str = "modelscope"
    restart_max: int = 3
    restart_backoff_s: tuple[int, ...] = (10, 30, 60)

    def image_ref(self) -> str:
        """镜像引用：有 digest 用 digest 形式，保证跑的就是校验过的那个镜像。"""
        return f"{self.image}@{self.image_digest}" if self.image_digest else self.image

    def backoff_at(self, attempt: int) -> int:
        """第 attempt 次重启（从 0 起）前的退避秒数。"""
        if not self.restart_backoff_s:
            return 0
        return self.restart_backoff_s[min(attempt, len(self.restart_backoff_s) - 1)]


@dataclass(frozen=True)
class RunContext:
    """一次运行落地的目录与命令。"""

    run_dir: Path
    exp_id: str
    kind: str
    argv: list[str]
    recipe: Path | None
    adapter_dir: str


@dataclass(frozen=True)
class ResumePlan:
    """重试怎么跑：命令、原因与要记进审计的细节。"""

    argv: list[str]
    reason: str
    detail: dict[str, Any]


@dataclass(frozen=True)
class Check:
    """一项预检结果：过没过、为什么、怎么办。"""

    code: str
    ok: bool
    message: str
    hint: str = ""


@dataclass(frozen=True)
class RunOptions:
    """本次运行的选项：微调方式覆盖、是否允许没有 GPU、是否跑在远端、任务 id。"""

    method: str | None = None
    allow_cpu: bool = False
    # 远端训练不在本机跑：本机的引擎与 GPU 跟它无关，预检与模型快照都只对本地起跑有意义。
    remote: bool = False
    job_id: str | None = None


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def runtime_settings(project_dir: Path) -> RuntimeSettings:
    """读工程的 runtime 段（mode/engine/image/gpu/重启策略）。

    模板生成的工程没写 runtime 段，按 host 冒烟路径走：本机只有 CPU/MPS，
    容器要容器运行时（AGENTS §5.3 只承诺本机冒烟）。
    显式写 runtime.mode: container 才走容器（AGENTS R11）。
    """
    project, errors = load_project(project_dir / "project.yaml")
    runtime = project.runtime
    mode_explicit = "mode" in runtime.model_fields_set
    # 只有显式写了 runtime.mode 才按它走；模板工程没写 runtime 段，
    # 本机只有 CPU/MPS，容器要容器运行时（AGENTS §5.3 只承诺本机冒烟）。
    mode = runtime.mode if mode_explicit else "host"
    return RuntimeSettings(
        mode=mode,
        engine=runtime.engine,
        mode_explicit=mode_explicit,
        image=runtime.image or _container().IMAGE,
        image_digest=runtime.image_digest,
        gpu=runtime.gpu,
        model_source=project.model.source,
        restart_max=runtime.restart.max,
        restart_backoff_s=tuple(runtime.restart.backoff_s),
    )


def timeout_for_kind(kind: str) -> int | None:
    """按任务类型取超时上限；None 表示不限时（训练与常驻服务）。"""
    if kind in TIMEOUT_BY_KIND:
        return TIMEOUT_BY_KIND[kind]
    if kind.startswith("train."):
        return TIMEOUT_BY_KIND[KIND_TRAIN]
    if kind.startswith("eval."):
        return TIMEOUT_BY_KIND[KIND_EVAL]
    return DEFAULT_TIMEOUT


KIND_MODEL_EXPORT = "model.export"


def is_gpu_kind(kind: str) -> bool:
    """GPU 类任务：训练、评测、导出与任何容器任务（AGENTS R6）。"""
    if kind.endswith(".container"):
        return True
    return kind.startswith(("train.", "eval.", "export.", "model.export"))


def project_lock(project: str) -> str:
    """同工程锁的名字：同一个工程同时只允许一个任务（PRD 退出码 17）。"""
    return f"project-{project}"


def _gpu_locks(gpu: str) -> list[str]:
    """把 gpu 配置转为锁资源列表：none/空不加锁，all 独占，索引加 shared:gpu-all 与各卡独占。"""
    cleaned = gpu.strip()
    if not cleaned or cleaned == "none":
        return []
    if cleaned == "all":
        return ["gpu-all"]
    parts = [part.strip() for part in cleaned.split(",") if part.strip()]
    if not parts:
        return []
    indices = sorted(
        set(parts),
        key=lambda item: (0, int(item)) if item.isascii() and item.isdigit() else (1, item),
    )
    return ["shared:gpu-all", *(f"gpu-{idx}" for idx in indices)]


def lock_resources(kind: str, project: str, gpu: str) -> tuple[str, ...]:
    """任务要拿的锁：同工程锁 + GPU 锁（GPU 类任务才拿；Linux+CUDA 下 serve 同受 R6 保护）。

    顺序固定（先工程后 GPU），避免两个任务互相等锁。
    """
    resources = [project_lock(project)]
    if kind == KIND_MODEL_EXPORT:
        if platform.system() != "Darwin" and _engine().has_gpu() is not False:
            resources.extend(_gpu_locks(gpu))
    elif is_gpu_kind(kind):
        resources.extend(_gpu_locks(gpu))
    elif kind == KIND_SERVE and platform.system() != "Darwin" and _engine().has_gpu() is True:
        resources.extend(_gpu_locks(gpu))
    return tuple(resources)


def describe_build(project_dir: Path, use_container: bool) -> tuple[str, str, list[str]]:
    """返回 (kind, 展示用命令, argv)。"""
    if not (project_dir / "build_data.py").is_file():
        raise FtwError(
            f"工程缺少 build_data.py：{project_dir.name}", hint="先 ftflow regenerate 或 ftflow new"
        )
    if not use_container:
        return KIND_BUILD, f"{sys.executable} build_data.py", [sys.executable, "build_data.py"]
    settings = runtime_settings(project_dir)
    runtime = _container()
    engine = runtime.detect_engine(settings.engine)
    if not runtime.image_exists(settings.image_ref(), engine=engine):
        raise FtwError(
            f"运行镜像不存在：{settings.image_ref()}", hint="先运行 ftflow image build"
        )
    argv = runtime.build_command(project_dir, settings.image_ref(), settings.gpu, engine=engine)
    return KIND_BUILD_CONTAINER, " ".join(argv), argv


def _optional_workspace_root(project_dir: Path) -> Path | None:
    try:
        return workspace_root(project_dir)
    except FtwError:
        return None


def _runtime_hub_env(project_dir: Path) -> tuple[dict[str, str], tuple[str, ...]]:
    return ws_settings.merged_hub_env(_optional_workspace_root(project_dir))


def container_options(
    project_dir: Path,
    settings: RuntimeSettings,
    job_id: str | None = None,
    *,
    engine: Literal["podman", "docker"] | None = None,
) -> Any:
    """容器训练选项：模型来源、工作区缓存、容器名、机密变量名、非机密 env 与引擎。"""
    runtime = _container()
    ws_root = _optional_workspace_root(project_dir)
    forward_env: tuple[str, ...] = ()
    extra_env: tuple[tuple[str, str], ...] = ()
    if ws_root is not None:
        secret_env, extra_env = ws_settings.hub_env_values(ws_root)
        forward_env = tuple(sorted(secret_env.keys()))
    resolved_engine = engine
    if resolved_engine is None and settings.mode == "container":
        resolved_engine = runtime.detect_engine(settings.engine)
    return runtime.ContainerTrainOptions(
        model_source=settings.model_source,
        cache_dir=models.platform_cache(project_dir),
        name=container_name(job_id) if job_id else None,
        forward_env=forward_env,
        extra_env=extra_env,
        engine=resolved_engine,
    )


def describe_train(project_dir: Path) -> tuple[str, str, list[str]]:
    """训练命令：runtime.mode=container 走容器，host 直接调引擎 CLI（AGENTS R11）。"""
    settings = runtime_settings(project_dir)
    adapter = _engine()
    if settings.mode == "container":
        runtime = _container()
        engine = runtime.detect_engine(settings.engine)
        recipe = adapter.recipe_path(project_dir)
        argv = runtime.train_command(
            project_dir,
            recipe,
            settings.image_ref(),
            settings.gpu,
            options=container_options(project_dir, settings, engine=engine),
        )
        return KIND_TRAIN_CONTAINER, " ".join(argv), argv
    argv = adapter.train_argv(project_dir)
    return KIND_TRAIN, " ".join(argv), argv


def describe_distill(
    project_dir: Path,
    *,
    limit: int | None = None,
    concurrency: int | None = None,
    approve: bool = False,
) -> tuple[str, str, list[str]]:
    """蒸馏跑批：独立 worker 里起 `python -m ftflow.runtime.distill_cli`。"""
    argv = [sys.executable, "-m", "ftflow.runtime.distill_cli", str(project_dir)]
    if limit:
        argv += ["--limit", str(limit)]
    if concurrency:
        argv += ["--concurrency", str(concurrency)]
    if approve:
        argv.append("--approve")
    return KIND_DISTILL, " ".join(argv), argv


@dataclass(frozen=True)
class ModelPullOptions:
    """模型拉取任务参数对象（保持 describe_model_pull 参数 <= 5）。"""

    model_id: str
    source: str
    revision: str | None = None


def describe_model_pull(
    root: Path, project_dir: Path, opts: ModelPullOptions
) -> tuple[str, str, list[str]]:
    """双源模型拉取：独立 worker 里起 `python -m ftflow.runtime.model_pull_cli`。"""
    if opts.source not in {"modelscope", "hf"}:
        raise FtwError(
            f"不支持从 {opts.source} 拉取模型",
            code=EXIT_CONFIG,
            hint="仅支持 modelscope 或 hf 来源",
        )
    models.validate_strict_hub_id(opts.model_id)
    if opts.revision is not None:
        models.validate_revision(opts.revision)
    argv = [
        sys.executable,
        "-m",
        "ftflow.runtime.model_pull_cli",
        str(root),
        project_dir.name,
        "--model-id",
        opts.model_id,
        "--source",
        opts.source,
    ]
    if opts.revision is not None:
        argv += ["--revision", opts.revision]
    return KIND_MODEL_PULL, " ".join(argv), argv


def eval_python(project_dir: Path) -> str:
    """评测/服务解释器：FTFLOW_PYTHON 优先，其次探测 .cache/train-venv/bin/python。"""
    override = os.environ.get(EVAL_PYTHON_ENV)
    if override:
        return override
    for base in (project_dir, *project_dir.parents):
        candidate = base / TRAIN_VENV_PYTHON
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return sys.executable


_eval_python = eval_python


MIN_EVAL_NEW_TOKENS = 16
MAX_EVAL_NEW_TOKENS = 2048


def describe_eval(
    project_dir: Path, adapter: str = "", *, max_new_tokens: int | None = None
) -> tuple[str, str, list[str]]:
    """评测脚本是生成物；优先 FTFLOW_PYTHON，其次探测工作区 .cache/train-venv/bin/python。

    adapter 是工程内的相对路径；不传就自动解析最新一次训练的
    artifacts/adapters/exp-NNN（newest_adapter），解析不到保持 eval.py 默认。
    max_new_tokens 为 None 时保持既有 argv，不额外追加参数。
    """
    script = project_dir / "eval.py"
    if not script.is_file():
        raise FtwError(f"工程缺少 eval.py：{project_dir.name}", hint="先 ftflow regenerate")
    if max_new_tokens is not None and (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or not MIN_EVAL_NEW_TOKENS <= max_new_tokens <= MAX_EVAL_NEW_TOKENS
    ):
        raise FtwError(
            f"max_new_tokens 必须在 {MIN_EVAL_NEW_TOKENS}..{MAX_EVAL_NEW_TOKENS} 之间："
            f"{max_new_tokens}",
            code=2,
        )
    python = _eval_python(project_dir)
    resolved = adapter or newest_adapter(project_dir)
    argv = [python, "eval.py"]
    if resolved:
        argv += ["--adapter", resolved]
    if max_new_tokens is not None:
        argv += ["--max-new-tokens", str(max_new_tokens)]
    return KIND_EVAL, " ".join(argv), argv


def serve_argv(project_dir: Path, port: int) -> list[str]:
    """推理服务的 argv；端口是显式参数，不藏在命令串里。"""
    python = _eval_python(project_dir)
    return [python, "serve/app.py", "--port", str(port)]


def describe_serve(project_dir: Path, port: int = SERVE_PORT) -> tuple[str, str, list[str]]:
    """推理服务是生成物，前台常驻；端口由调用方给。"""
    script = project_dir / "serve" / "app.py"
    if not script.is_file():
        raise FtwError(f"工程缺少 serve/app.py：{project_dir.name}", hint="先 ftflow regenerate")
    if not 1 <= port <= 65535:
        raise FtwError(f"端口非法：{port}", hint="端口范围 1–65535")
    argv = serve_argv(project_dir, port)
    return KIND_SERVE, " ".join(argv), argv


def container_name(job_id: str) -> str:
    """容器名与任务 id 一一对应：daemon status 靠它把任务对到容器。"""
    return f"{CONTAINER_PREFIX}{job_id}"


def _ps_container_ids(binary: str) -> dict[str, str]:
    """查询单一容器引擎在跑的容器：容器名 → 容器 ID；失败或超时返回空表。"""
    try:
        completed = subprocess.run(
            [binary, "ps", "--format", "{{.ID}} {{.Names}}"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=CONTAINER_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if completed.returncode != 0:
        return {}
    table: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2:
            table[parts[1]] = parts[0]
    return table


def running_container_ids() -> dict[str, str]:
    """查询 podman 与 docker 在跑的容器：容器名 → 容器 ID；不可用就跳过（不猜）。"""
    table: dict[str, str] = {}
    runtime = _container()
    for engine in runtime.ENGINE_ORDER:
        try:
            binary = runtime.runtime_binary(engine)
        except FtwError:
            continue
        for name, cid in _ps_container_ids(binary).items():
            table.setdefault(name, cid)
    return table


def describe_for_kind(project_dir: Path, kind: str) -> tuple[str, str, list[str]]:
    """重跑/重试时按 Job 里记录的 kind 重建命令，不信旧 argv。"""
    if kind == KIND_BUILD:
        return describe_build(project_dir, False)
    if kind == KIND_BUILD_CONTAINER:
        return describe_build(project_dir, True)
    if kind in (KIND_TRAIN, KIND_TRAIN_CONTAINER):
        return describe_train(project_dir)
    if kind == KIND_EVAL:
        return describe_eval(project_dir)
    if kind == KIND_SERVE:
        return describe_serve(project_dir)
    if kind == KIND_DISTILL:
        return describe_distill(project_dir, approve=False)
    if kind == KIND_MODEL_PULL:
        if project_dir.parent.name != "projects":
            raise FtwError(
                f"无法从工程目录推导工作区根：{project_dir}",
                code=EXIT_CONFIG,
                hint="请确保工程位于 <workspace>/projects/<name>",
            )
        ws_root = project_dir.parent.parent
        project, errors = load_project(project_dir / "project.yaml")
        if errors:
            detail = "；".join(f"{error.loc}: {error.message}" for error in errors[:3])
            raise FtwError(f"工程 Spec 校验不过：{detail}", code=EXIT_CONFIG)
        opts = ModelPullOptions(model_id=project.model.id, source=project.model.source)
        return describe_model_pull(ws_root, project_dir, opts)
    if kind == KIND_TRAIN_REMOTE:
        raise FtwError(
            "远端任务不能在本机重试",
            hint="重新派发：ftflow train <name> --target <alias>（或 target collect 收产物）",
        )
    raise FtwError(f"未知任务类型：{kind}", hint="看 ftflow status 里该任务的 KIND")


def _exp_number(name: str) -> int | None:
    if not name.startswith("exp-"):
        return None
    suffix = name[4:]
    return int(suffix) if suffix.isascii() and suffix.isdigit() else None


def allocate_run_dir(project_dir: Path) -> Path:
    """分配 experiments/exp-<NNN>：扫已有目录取最大号 +1，编号不复用。

    调用方必须已持有该工程的锁，否则并发运行会拿到同一个编号。
    """
    base = project_dir / "experiments"
    base.mkdir(parents=True, exist_ok=True)
    highest = 0
    for entry in base.iterdir():
        number = _exp_number(entry.name)
        if number is not None:
            highest = max(highest, number)
    run_dir = base / f"exp-{highest + 1:03d}"
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError as exc:
        raise FtwError(f"运行目录已存在：{run_dir.name}", hint="并发运行撞号，重试一次") from exc
    return run_dir


def adapter_dir(run_dir: Path) -> str:
    """adapter 输出目录（相对工程根）：artifacts/adapters/exp-NNN。"""
    return f"artifacts/adapters/{run_dir.name}"


def newest_adapter(project_dir: Path) -> str:
    """最新一次训练的 adapter（相对工程根）：复用 list_adapters 过滤无配置与软链逃逸目录。"""
    adapters = list_adapters(project_dir)
    return str(adapters[0]["path"]) if adapters else ""


def list_adapters(project_dir: Path) -> list[dict[str, Any]]:
    """按编号降序枚举有效 adapter 目录，校验普通 adapter_config.json 与无符号链接逃逸。"""
    base = project_dir / "artifacts" / "adapters"
    try:
        assert_no_symlink_chain(project_dir / "artifacts", project_dir)
        assert_no_symlink_chain(base, project_dir)
    except FtwError:
        return []
    if not base.is_dir():
        return []
    found: list[tuple[int, dict[str, Any]]] = []
    for entry in base.iterdir():
        number = _exp_number(entry.name)
        if number is None:
            continue
        cfg = entry / "adapter_config.json"
        try:
            assert_no_symlink_chain(entry, project_dir)
            assert_no_symlink_chain(cfg, project_dir)
        except FtwError:
            continue
        if not entry.is_dir() or not cfg.is_file():
            continue
        created_at = datetime.fromtimestamp(cfg.stat().st_mtime, UTC).isoformat(timespec="seconds")
        found.append(
            (
                number,
                {
                    "name": entry.name,
                    "exp_id": entry.name,
                    "path": f"artifacts/adapters/{entry.name}",
                    "has_config": True,
                    "created_at": created_at,
                },
            )
        )
    found.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in found]


def _apply_model_snapshot(
    project_dir: Path, recipe: dict[str, Any], *, in_container: bool = False
) -> None:
    """把 Spec 里的模型 id 解析成本地快照，解析到了就写进配方副本。

    先找平台 pull 出来的缓存（<workspace>/cache），再找工具自己的缓存。
    容器模式只挂载平台缓存到 /cache：命中平台缓存时改成容器内路径，
    不在平台缓存里或不在工作区内时保留原 id，不把宿主路径写进容器配方。
    """
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return
    cache_dir = models.platform_cache(project_dir)
    snapshot = models.resolve_snapshot(project.model.id, project.model.source, cache_dir)
    if snapshot is None:
        return
    if not in_container:
        recipe["model_name_or_path"] = str(snapshot)
        return
    if cache_dir is None:
        return
    try:
        relative = snapshot.resolve().relative_to(cache_dir.resolve())
    except ValueError:
        return
    recipe["model_name_or_path"] = f"{_container().CACHE_DIR}/{relative.as_posix()}"


def _apply_method(recipe: dict[str, Any], method: str) -> None:
    """按 --method 覆盖副本里的微调方式；只改这次运行，Spec 不动。"""
    finetuning_type, quantization_bit = generator.recipe_method(method)
    recipe["finetuning_type"] = finetuning_type
    if quantization_bit is None:
        recipe.pop("quantization_bit", None)
    else:
        recipe["quantization_bit"] = quantization_bit


def write_run_recipe(
    project_dir: Path,
    run_dir: Path,
    options: RunOptions | None = None,
    *,
    in_container: bool = False,
) -> Path:
    """把工程配方复制进运行目录，output_dir 指向本次实验的 adapter 目录。

    引擎读的是副本：第二次训练不会覆盖第一次的 adapter（AGENTS §6.7 #3）。
    副本里还落两件事：模型 id 解析成本地快照、--method 覆盖微调方式。
    """
    opts = options or RunOptions()
    adapter = _engine()
    source = adapter.recipe_path(project_dir)
    if not source.is_file():
        raise FtwError(f"缺少训练配方：{adapter.RECIPE_PATH}", hint="先 ftflow regenerate")
    recipe = _read_recipe(source)
    if not recipe:
        raise FtwError(f"训练配方不是映射：{source.name}", hint="检查 recipes/ 下的 yaml")
    recipe["output_dir"] = adapter_dir(run_dir)
    # 远端训练不写本机快照路径：那个路径远端没有，远端按模型 id 自己解析。
    if not opts.remote:
        _apply_model_snapshot(project_dir, recipe, in_container=in_container)
    if opts.method:
        _apply_method(recipe, opts.method)
    target = run_dir / "recipe.yaml"
    target.write_text(yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return target


def _read_recipe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return loaded if isinstance(loaded, dict) else {}


def _train_argv(
    project_dir: Path,
    recipe: Path,
    settings: RuntimeSettings,
    options: RunOptions | None = None,
) -> list[str]:
    """训练命令：容器模式走容器，host 模式直接调引擎 CLI。"""
    opts = options or RunOptions()
    if settings.mode == "container":
        runtime = _container()
        engine = runtime.detect_engine(settings.engine)
        return runtime.train_command(
            project_dir,
            recipe,
            settings.image_ref(),
            settings.gpu,
            options=container_options(project_dir, settings, opts.job_id, engine=engine),
        )
    return _engine().train_argv(project_dir, recipe)


def _effective_method(project_dir: Path, override: str | None) -> str | None:
    """这次运行真正用的微调方式：--method 覆盖优先，否则看工程配方本身。

    引擎读的是配方副本，不是 Spec——手改过配方时，Spec 里的方式已经不准了，
    拿它去预检会误拦（Spec 说 qlora、配方里已改成 lora）。
    """
    adapter = _engine()
    if override:
        finetuning_type, quantization_bit = generator.recipe_method(override)
        recipe: dict[str, Any] = {"finetuning_type": finetuning_type}
        if quantization_bit is not None:
            recipe["quantization_bit"] = quantization_bit
        return adapter.method_of_recipe(recipe)
    return adapter.method_of_recipe(_read_recipe(adapter.recipe_path(project_dir)))


def _method_check(project_dir: Path, options: RunOptions) -> Check:
    """方法预检：这个微调方式在当前环境里跑不起来就提前说清楚。

    别等引擎跑到一半才炸——qlora 缺 bitsandbytes 这类问题，几分钟起步的
    训练跑到量化那步才报错，白等（PRD US-RUN-004 预检）。
    """
    adapter = _engine()
    method = _effective_method(project_dir, options.method)
    if not method:
        return Check("METHOD", True, "认不出微调方式，跳过方法预检")
    problem = adapter.method_problem(method)
    if not problem:
        return Check("METHOD", True, f"微调方式 {method} 在当前环境里可用")
    return Check(
        "METHOD",
        False,
        problem,
        hint=(
            f"装 {adapter.QLORA_PACKAGE}（CUDA 轮子），"
            f"或改用 lora：ftflow train {project_dir.name} --method lora"
        ),
    )


def _engine_check(project_dir: Path) -> Check:
    """引擎检查：版本要与工程钉的一致，对不上就拒并给安装命令。"""
    adapter = _engine()
    name, locked = generator.locked_engine(project_dir)
    status, message = adapter.version_status(name, locked)
    if status == "mismatch":
        return Check("ENGINE_MISMATCH", False, message, adapter.install_command(locked))
    if status == "missing":
        return Check(
            "NO_ENGINE",
            False,
            message,
            f"在训练环境安装 {adapter.KIND}，或设置 {adapter.ENV_BINARY} 指向可执行文件",
        )
    return Check("ENGINE", True, message)


def _gpu_check(options: RunOptions) -> Check:
    """没有加速器就别起跑：CPU 冒烟要显式 --allow-cpu（PRD §10.4 退出码 10）。"""
    available = _engine().has_gpu()
    if available is None:
        return Check("NO_GPU", True, "查不到加速器信息，跳过 GPU 检查")
    if available:
        return Check("NO_GPU", True, "有可用加速器")
    if options.allow_cpu:
        return Check("NO_GPU", True, "没有加速器，按 --allow-cpu 只做 CPU 冒烟")
    return Check(
        "NO_GPU",
        False,
        "没有可用 GPU（CUDA 与 Apple MPS 都不可用）",
        "换到有卡的机器，或加 --allow-cpu 只做 CPU 冒烟",
    )


def preflight(project_dir: Path, options: RunOptions | None = None) -> list[Check]:
    """起跑前预检：方法、引擎、GPU 三项（PRD US-RUN-004）。

    顺序按「便宜且致命」排：先看方法与引擎，再看硬件。
    """
    opts = options or RunOptions()
    return [
        _method_check(project_dir, opts),
        _engine_check(project_dir),
        _gpu_check(opts),
    ]


def _require_preflight(project_dir: Path, options: RunOptions) -> None:
    """预检不过就别起跑：环境不够时早失败比跑一半炸好。"""
    failed = [check for check in preflight(project_dir, options) if not check.ok]
    if not failed:
        return
    first = failed[0]
    raise FtwError(f"{first.code}：{first.message}", code=PREFLIGHT_EXIT, hint=first.hint)


def prepare_run(
    project_dir: Path,
    kind: str,
    argv: list[str] | None,
    settings: RuntimeSettings,
    options: RunOptions | None = None,
) -> RunContext:
    """准备本次运行的目录、配方与命令（调用方须已持有工程锁）。"""
    opts = options or RunOptions()
    # 预检要在分配运行目录之前：拦下来就不留空目录。
    # 远端训练不在本机跑，本机预检（引擎/GPU）与它无关，跳过。
    if kind.startswith("train.") and not opts.remote:
        _require_preflight(project_dir, opts)
    run_dir = allocate_run_dir(project_dir)
    recipe: Path | None = None
    final_argv = list(argv or [])
    if kind.startswith("train."):
        recipe = write_run_recipe(
            project_dir, run_dir, opts, in_container=settings.mode == "container"
        )
        if not opts.remote:
            final_argv = _train_argv(project_dir, recipe, settings, opts)
    return RunContext(
        run_dir=run_dir,
        exp_id=run_dir.name,
        kind=kind,
        argv=final_argv,
        recipe=recipe,
        adapter_dir=adapter_dir(run_dir),
    )


def _git_output(project_dir: Path, args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _git_state(project_dir: Path) -> dict[str, Any]:
    """工程的 git HEAD 与是否干净；不是 git 仓库就如实记 None。"""
    head = _git_output(project_dir, ["rev-parse", "HEAD"])
    status = _git_output(project_dir, ["status", "--porcelain"])
    return {"head": head, "dirty": None if status is None else bool(status.strip())}


def _engine_info(kind: str) -> dict[str, Any]:
    """引擎名与版本：训练用引擎适配器，其余是工程内的生成脚本。"""
    if kind.startswith("train."):
        adapter = _engine()
        return {"name": adapter.KIND, "version": adapter.version()}
    return {"name": "python", "version": platform.python_version()}


def _spec_hyperparameters(project_dir: Path) -> dict[str, Any]:
    """Spec 里的超参快照（续训时用它比对配置有没有被改过）。"""
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return {}
    return dict(project.training.hyperparameters)


def _dataset_reference(project_dir: Path) -> dict[str, Any]:
    """数据版本引用：源文件的路径/大小/时间戳，加上数据构建报告里的分片哈希。

    数据构建之前还没有报告，所以源文件信息是主要的版本凭据。
    """
    sources: dict[str, Any] = {}
    project, errors = load_project(project_dir / "project.yaml")
    if not errors:
        for source in project.data.sources:
            entry: dict[str, Any] = {"path": source.path}
            path = project_dir / source.path
            if path.is_file():
                stat = path.stat()
                entry["size"] = stat.st_size
                entry["mtime"] = datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(
                    timespec="seconds"
                )
            sources[source.id] = entry
    reference: dict[str, Any] = {"sources": sources}
    report = project_dir / "reports" / "data_quality.json"
    if report.is_file():
        try:
            payload = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        hashes = payload.get("hashes") if isinstance(payload, dict) else None
        version = payload.get("version") if isinstance(payload, dict) else None
        reference["report"] = "reports/data_quality.json"
        reference["hashes"] = hashes if isinstance(hashes, dict) else {}
        # 数据版本：这次实验指回确切的那一版数据（AGENTS §2.5 #3）。
        reference["version"] = version
    return reference


def _is_local_model_path(project_dir: Path, path: str) -> bool:
    """判定配方模型路径在本机是否存在；容器 /cache/... 按工作区缓存校验并防穿越。"""
    if not path:
        return False
    cache_prefix = f"{_container().CACHE_DIR}/"
    if path.startswith(cache_prefix):
        cache_dir = models.platform_cache(project_dir)
        if cache_dir is None:
            return False
        rel = path[len(cache_prefix) :]
        if not rel or Path(rel).is_absolute():
            return False
        cache_root = cache_dir.resolve()
        candidate = (cache_root / rel).resolve()
        return candidate.is_relative_to(cache_root) and candidate.is_dir()
    return Path(path).is_dir()


def _model_reference(project_dir: Path, recipe: dict[str, Any] | None) -> dict[str, Any]:
    """这次训练用的模型：Spec 写的 id 与来源，加上配方副本里实际用的路径。

    path 是引擎真拿到的那个（解析到快照就是快照路径，没解析到还是 id）；
    local 说明这份权重是不是已经在本机。
    """
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return {}
    path = str((recipe or {}).get("model_name_or_path") or "")
    return {
        "id": project.model.id,
        "source": project.model.source,
        "path": path,
        "local": _is_local_model_path(project_dir, path),
    }


def command_credentials(
    project_dir: Path, argv: list[str], kind: str, *, recipe: Path | None = None
) -> dict[str, Any]:
    """命令凭证：完整命令 + 引擎版本 + git hash + 超参快照 + 数据版本（AGENTS §2.5 #3）。

    有了它，事后能逐字复现这次运行。
    """
    recipe_data = _read_recipe(recipe) if recipe else {}
    return {
        "kind": kind,
        "argv": list(argv),
        "command": " ".join(argv),
        "engine": _engine_info(kind),
        "git": _git_state(project_dir),
        "hyperparameters": _spec_hyperparameters(project_dir),
        "recipe": recipe_data,
        "model": _model_reference(project_dir, recipe_data) if kind.startswith("train.") else {},
        "dataset": _dataset_reference(project_dir),
        "created_at": timestamp(),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_run_state(run_dir: Path, job_id: str, status: str, phase: str) -> None:
    _write_json(
        run_dir / "status.json",
        {"job_id": job_id, "status": status, "phase": phase, "updated_at": timestamp()},
    )


def _secret_values_for_project(project_dir: Path) -> tuple[str, ...]:
    ws_root = _optional_workspace_root(project_dir)
    return ws_settings.secret_values_for_scrub(ws_root) if ws_root is not None else ()


def _scrub_obj(value: Any, secret_values: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return ws_settings.scrub_secrets(value, secret_values)
    if isinstance(value, list):
        return [_scrub_obj(item, secret_values) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_obj(item, secret_values) for item in value)
    if isinstance(value, dict):
        return {key: _scrub_obj(item, secret_values) for key, item in value.items()}
    return value


def write_credentials(
    project_dir: Path,
    run: RunContext,
    job_id: str,
    log_relative: str,
    attempt: int,
    *,
    secret_values: tuple[str, ...] | None = None,
) -> None:
    """写命令凭证：cmd.json 是最新一次，cmd-attempt-N.json 是不可变快照。"""
    secrets = _secret_values_for_project(project_dir) if secret_values is None else secret_values
    payload = command_credentials(project_dir, run.argv, run.kind, recipe=run.recipe)
    payload["job_id"] = job_id
    payload["log_path"] = log_relative
    payload["run_dir"] = run.exp_id
    payload["adapter_dir"] = run.adapter_dir
    clean_payload: dict[str, Any] = _scrub_obj(payload, secrets)
    _write_json(run.run_dir / "cmd.json", clean_payload)
    _write_json(run.run_dir / f"cmd-attempt-{attempt}.json", clean_payload)


def write_summary(
    run: RunContext,
    job_id: str,
    log_relative: str,
    exit_code: int,
    duration_s: float,
) -> None:
    """运行摘要：状态、退出码、耗时与产物路径（AGENTS §6.7 #5 的五件套之一）。"""
    _write_json(
        run.run_dir / "summary.json",
        {
            "job_id": job_id,
            "kind": run.kind,
            "status": "succeeded" if exit_code == 0 else "failed",
            "exit_code": exit_code,
            "duration_s": round(duration_s, 3),
            "log_path": log_relative,
            "run_dir": run.exp_id,
            "adapter_dir": run.adapter_dir,
            "finished_at": timestamp(),
        },
    )


def _oom_suggestions(project_dir: Path) -> list[str]:
    """OOM 之后怎么调：按 Spec 的超参给具体数值（PRD US-RUN-004）。"""
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return []
    hyper = project.training.hyperparameters
    options = project.training.backend_options
    batch = _int_or(hyper.get("batch_size"), 1)
    cutoff = _int_or(options.get("cutoff_len"), 1024)
    suggestions = []
    if batch > 1:
        suggestions.append(f"batch_size {batch} → {batch // 2}")
    else:
        suggestions.append("batch_size 已是 1，改 cutoff_len 或换更小的基座")
    suggestions.append(f"cutoff_len {cutoff} → {max(256, cutoff // 2)}")
    return suggestions


def _int_or(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# error.json 只留日志尾部堆栈，避免把整份训练日志塞进诊断文件（AGENTS §2.5 #4）。
ERROR_LOG_TAIL_CHARS = 4000


def _error_input_summary(run_dir: Path) -> dict[str, Any]:
    """失败输入摘要：从命令凭证 cmd.json 取 argv/配方哈希/数据版本（§2.5 #4）。

    凭证由 write_credentials 落盘，这里只引用不重算：诊断时现场可能已被改动。
    """
    try:
        payload = json.loads((run_dir / "cmd.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    recipe_value = payload.get("recipe")
    recipe: dict[str, Any] = recipe_value if isinstance(recipe_value, dict) else {}
    dataset_value = payload.get("dataset")
    dataset: dict[str, Any] = dataset_value if isinstance(dataset_value, dict) else {}
    argv_value = payload.get("argv")
    argv: list[Any] = list(argv_value) if isinstance(argv_value, list) else []
    recipe_hash = (
        hashlib.sha256(
            json.dumps(recipe, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if recipe
        else None
    )
    return {
        "available": bool(payload),
        "kind": payload.get("kind"),
        "argv": argv,
        "command": payload.get("command"),
        "engine": payload.get("engine"),
        "git": payload.get("git"),
        "hyperparameters": payload.get("hyperparameters"),
        "model": payload.get("model"),
        "recipe_sha256": recipe_hash,
        "dataset_version": dataset.get("version"),
    }


def _error_log_tail(output: str, limit: int = ERROR_LOG_TAIL_CHARS) -> str:
    """截断后的日志尾部：堆栈通常在末尾，只留最后一段进 error.json。"""
    text = output.strip()
    if len(text) <= limit:
        return text
    return f"…（前 {len(text) - limit} 字符已截断）\n" + text[-limit:]


def write_error_report(
    project_dir: Path,
    run_dir: Path,
    output: str,
    exit_code: int,
    *,
    secret_values: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """失败诊断：写 run 目录的 error.json（code、输入摘要、日志尾部堆栈、
    峰值显存、调参建议、最近 checkpoint）。

    PRD US-RUN-004：OOM 失败要说得清为什么、峰值多少、怎么调；最近 checkpoint
    要留着，好从断点接着跑。input_summary/log_tail 是只增字段，旧报告仍可读。
    非工作区目录（单测/离线场景）安全回退仅正则脱敏。
    """
    secrets = _secret_values_for_project(project_dir) if secret_values is None else secret_values
    clean_output = ws_settings.scrub_secrets(output, secrets)
    reason = _engine().diagnose(clean_output)
    peak = vram.read_peak(run_dir / vram.FILE_NAME)
    checkpoint = _latest_checkpoint(project_dir, run_dir)
    raw_suggestions = _oom_suggestions(project_dir) if reason["code"] == "OOM" else []
    payload: dict[str, Any] = _scrub_obj(
        {
            "code": reason["code"],
            "message": str(reason["message"]),
            "exit_code": exit_code,
            "peak_vram_mib": peak,
            "suggestions": [str(s) for s in raw_suggestions],
            "latest_checkpoint": relative_path(checkpoint, project_dir) if checkpoint else None,
            "input_summary": _error_input_summary(run_dir),
            "log_tail": _error_log_tail(clean_output),
            "created_at": timestamp(),
        },
        secrets,
    )
    _write_json(run_dir / "error.json", payload)
    return payload


def error_summary(project_dir: Path, job: jobs.Job) -> str | None:
    """失败任务的一句话诊断；没有 error.json 就返回 None。"""
    if not job.run_dir:
        return None
    path = project_dir / job.run_dir / "error.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    parts = [f"诊断：{payload.get('code') or 'UNKNOWN'}"]
    peak = payload.get("peak_vram_mib")
    if isinstance(peak, int):
        parts.append(f"峰值显存 {peak} MiB")
    suggestions = payload.get("suggestions") or []
    if suggestions:
        parts.append("建议 " + "、".join(str(item) for item in suggestions))
    checkpoint = payload.get("latest_checkpoint")
    if checkpoint:
        parts.append(f"最近 checkpoint {checkpoint}")
    return "；".join(parts)


def elapsed_seconds(started_at: str | None) -> float:
    """这个任务已跑多少秒；没开始或时间戳坏了按 0 算。"""
    if not started_at:
        return 0.0
    try:
        started = datetime.fromisoformat(started_at)
    except ValueError:
        return 0.0
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return max(0.0, (datetime.now(UTC) - started).total_seconds())


def _spec_epochs(project_dir: Path) -> int:
    """Spec 里的训练轮数：ETA 要它算总进度；读不到按 1 轮算。"""
    project, errors = load_project(project_dir / "project.yaml")
    if errors:
        return 1
    try:
        return max(1, int(project.training.hyperparameters.get("epochs", 1)))
    except (TypeError, ValueError):
        return 1


@dataclass(frozen=True)
class MetricSource:
    """算一个任务的进度要的几样东西（入参超过 5 个就用对象，AGENTS §4 #2）。"""

    log_path: str
    status: str
    started_at: str | None
    project: str
    run_dir: str = ""

    @classmethod
    def of(cls, job: jobs.Job) -> MetricSource:
        """从任务记录建一份。"""
        return cls(job.log_path, job.status, job.started_at, job.project, job.run_dir or "")


def job_metrics(root: Path, source: MetricSource) -> dict[str, Any]:
    """一个任务的进度：阶段、步数、loss、lr、显存与 ETA（PRD US-RUN-002）。

    引擎日志给指标，任务状态给阶段，采样文件给显存；都没有就只给阶段，不猜。
    """
    metrics: dict[str, Any] = {"phase": source.status}
    path = root / source.log_path if source.log_path else None
    if path is not None and path.is_file():
        metrics.update(_engine().parse_metrics(path))
    peak = vram.read_peak(root / "projects" / source.project / source.run_dir / vram.FILE_NAME)
    if peak is not None:
        metrics["vram_mib"] = peak
    epoch = metrics.get("epoch")
    if not isinstance(epoch, (int, float)):
        return metrics
    elapsed = elapsed_seconds(source.started_at)
    total = _spec_epochs(root / "projects" / source.project)
    done = float(metrics.get("epoch_index") or 0) + float(epoch)
    progress = min(1.0, done / total)
    eta = elapsed * (1 - progress) / progress if progress > 0 else None
    metrics["elapsed_s"] = round(elapsed, 1)
    metrics["eta_s"] = round(eta, 1) if eta is not None else None
    return metrics


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _sample_points(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [point for _, point in _sample_indices(items, SERIES_MAX_POINTS)]


def _extract_metric_series(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """从 parse_metric_rows 抽出有限数值曲线；eval_loss 的 x 对齐已见训练步数。"""
    loss_pts: list[dict[str, Any]] = []
    eval_pts: list[dict[str, Any]] = []
    lr_pts: list[dict[str, Any]] = []
    grad_pts: list[dict[str, Any]] = []
    epoch_pts: list[dict[str, Any]] = []
    train_step = 0
    eval_index = 0
    for row in rows:
        if "loss" in row:
            train_step += 1
            if (loss_val := _finite_float(row.get("loss"))) is not None:
                loss_pts.append({"x": train_step, "y": loss_val})
            if (lr_val := _finite_float(row.get("learning_rate"))) is not None:
                lr_pts.append({"x": train_step, "y": lr_val})
            if (grad_val := _finite_float(row.get("grad_norm"))) is not None:
                grad_pts.append({"x": train_step, "y": grad_val})
            if (epoch_val := _finite_float(row.get("epoch"))) is not None:
                epoch_pts.append({"x": train_step, "y": epoch_val})
        if "eval_loss" in row:
            eval_index += 1
            if (eval_val := _finite_float(row.get("eval_loss"))) is not None:
                aligned_x = train_step if train_step > 0 else eval_index
                eval_pts.append(
                    {"x": aligned_x, "y": eval_val, "epoch": _finite_float(row.get("epoch"))}
                )
    return {
        "loss": _sample_points(loss_pts),
        "eval_loss": _sample_points(eval_pts),
        "lr": _sample_points(lr_pts),
        "grad_norm": _sample_points(grad_pts),
        "epoch": _sample_points(epoch_pts),
    }


def job_series(root: Path, source: MetricSource) -> dict[str, Any]:
    """任务的指标序列：loss/eval_loss/lr/grad_norm/epoch 与显存折线（PRD US-UI-004）。

    驱动源为 parse_metric_rows（parse_metric_series 保持纯训练点契约）；
    x 是步数（训练/评估）或秒（显存），非有限值剔除以防 JSON 序列化报错。
    """
    rows: list[dict[str, Any]] = []
    if source.log_path and not Path(source.log_path).is_absolute():
        try:
            safe_log = assert_no_symlink_chain(root / source.log_path, root)
        except FtwError:
            safe_log = None
        if safe_log is not None:
            rows = _engine().parse_metric_rows(safe_log)
    extracted = _extract_metric_series(rows)
    return {
        "loss": extracted["loss"],
        "vram": _vram_series(root, source),
        "eval_loss": extracted["eval_loss"],
        "lr": extracted["lr"],
        "grad_norm": extracted["grad_norm"],
        "epoch": extracted["epoch"],
    }


def _safe_vram_run_dir(root: Path, source: MetricSource) -> Path | None:
    if not source.project or not source.run_dir or Path(source.run_dir).is_absolute():
        return None
    projects_root = root / "projects"
    proj_dir = projects_root / source.project
    try:
        resolved_proj = assert_no_symlink_chain(proj_dir, root)
        if not resolved_proj.is_relative_to(projects_root.resolve()):
            return None
        resolved_run = assert_no_symlink_chain(proj_dir / source.run_dir, proj_dir)
        assert_no_symlink_chain(resolved_run / vram.SAMPLES_FILE, resolved_run)
    except FtwError:
        return None
    return resolved_run


def _vram_series(root: Path, source: MetricSource) -> list[dict[str, Any]]:
    """显存折线：采样文件里的每个有限数值点（拒绝对 bool/NaN/Inf 与软链越界）。"""
    run_dir = _safe_vram_run_dir(root, source)
    if run_dir is None:
        return []
    points = vram.read_series(run_dir)
    series: list[dict[str, Any]] = []
    for _, point in _sample_indices(points, SERIES_MAX_POINTS):
        seconds = _finite_float(point.get("t"))
        mib = _finite_float(point.get("mib"))
        if seconds is not None and mib is not None:
            series.append({"x": seconds, "y": mib})
    return series


def _sample_indices(items: list[Any], limit: int) -> list[tuple[int, Any]]:
    """等距抽样并保留原序号；点比上限少就全给。"""
    if not items:
        return []
    if len(items) <= limit:
        return list(enumerate(items))
    stride = len(items) / limit
    picked: list[tuple[int, Any]] = []
    for index in range(limit):
        position = int(index * stride)
        picked.append((position, items[position]))
    return picked


def port_from_argv(argv: list[str]) -> int | None:
    """从结构化 argv 里取服务端口；不再从展示字符串里正则抠（AGENTS §4 #8）。"""
    for index, item in enumerate(argv):
        if item == "--port" and index + 1 < len(argv):
            try:
                return int(argv[index + 1])
            except ValueError:
                return None
    return None


def port_from_command(command: str) -> int | None:
    """从展示用命令里兜底取端口：只给还没传结构化 port 的调用方用。

    正则只是兼容老调用方（CLI 的 --detach 分支只传了命令串）；
    落库与执行都用结构化的 job.port。
    """
    match = PORT_COMMAND_RE.search(command)
    return int(match.group(1)) if match else None


def _append_tail(buffer: deque[str], chars: int, chunk: str) -> int:
    """往内存环形尾部缓冲追加文本，总字符数控制在 STREAM_TAIL_MAX_CHARS 内。"""
    buffer.append(chunk)
    chars += len(chunk)
    while chars > STREAM_TAIL_MAX_CHARS and len(buffer) > 1:
        chars -= len(buffer.popleft())
    return chars


@dataclass(frozen=True)
class StreamOptions:
    """流式执行子进程选项：继承锁 fd、追加写、头信息、合并 env 与待脱敏机密值。"""

    fds: tuple[int, ...] = ()
    append: bool = False
    header: str = ""
    env: Mapping[str, str] | None = None
    secrets: tuple[str, ...] = ()


def _kill_process_group(
    proc: subprocess.Popen[str], sig: signal.Signals = signal.SIGKILL
) -> None:
    """向子进程所在的整个进程组发信号，组已消失或无权限时回退 proc.kill()。"""
    try:
        os.killpg(proc.pid, sig)
        return
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


def _drain_stream(
    proc: subprocess.Popen[str],
    log_file: Any,
    timeout: int | None,
    secrets: tuple[str, ...],
) -> tuple[str, int]:
    tail_chunks: deque[str] = deque()
    tail_chars = 0
    timed_out = threading.Event()
    timer: threading.Timer | None = None
    if timeout is not None:

        def _kill_expired() -> None:
            timed_out.set()
            _kill_process_group(proc, signal.SIGKILL)

        timer = threading.Timer(timeout, _kill_expired)
        timer.daemon = True
        timer.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = ws_settings.scrub_secrets(line, secrets)
            log_file.write(clean)
            log_file.flush()
            tail_chars = _append_tail(tail_chunks, tail_chars, clean)
        returncode = proc.wait()
    except BaseException:
        _kill_process_group(proc, signal.SIGKILL)
        try:
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass
        raise
    finally:
        if timer is not None:
            timer.cancel()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
    if timed_out.is_set():
        note = f"\n超时 {timeout}s，任务被终止\n"
        log_file.write(note)
        log_file.flush()
        tail_chunks.append(note)
        return "".join(tail_chunks), INTERNAL_EXIT
    return "".join(tail_chunks), returncode


def _stream_to_log(
    argv: list[str],
    cwd: Path,
    kind: str,
    log_path: Path,
    *,
    options: StreamOptions | None = None,
) -> tuple[str, int]:
    """Popen 实时把 stdout/stderr 脱敏流式写进 log_path，内存仅留尾部供诊断。"""
    opts = options or StreamOptions()
    timeout = timeout_for_kind(kind)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if opts.append else "w"
    merged_env = os.environ.copy()
    if opts.env:
        merged_env.update(opts.env)
    with log_path.open(mode, encoding="utf-8") as log_file:
        if opts.header:
            log_file.write(ws_settings.scrub_secrets(opts.header, opts.secrets))
            log_file.flush()
        try:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                pass_fds=opts.fds,
                env=merged_env,
                start_new_session=True,
            )
        except OSError as exc:
            message = ws_settings.scrub_secrets(f"启动失败：{exc}\n", opts.secrets)
            log_file.write(message)
            log_file.flush()
            return message, INTERNAL_EXIT
        return _drain_stream(proc, log_file, timeout, opts.secrets)


def reject_concurrent(root: Path, project: str, *, exclude: str | None = None) -> None:
    """同工程已有 run 在跑就拒绝（PRD 退出码 17）。

    lost 也算在跑：远端任务可能还活着，不该再起一个（PRD「不重复启动」）。
    """
    running = jobs.running_job(root, project)
    if running is None or (exclude is not None and running.id == exclude):
        return
    note = "（远端失联，远端任务可能还在跑）" if running.status == "lost" else ""
    raise FtwError(
        f"同工程已有 run 在跑：{running.id}（{running.kind}）{note}",
        code=locks.CONCURRENT_EXIT,
        hint="先 stop 该任务或等它结束",
    )


def relative_path(path: Path, base: Path) -> str:
    """相对工程根的路径；跨盘/跨根时退回绝对路径。"""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _abort_running_job(
    root: Path, job_id: str, run: RunContext | None, exc: BaseException
) -> None:
    """mark_running 后若遇异常/中断，收尾为 failed，绝不留下永久 running 僵尸任务。"""
    scrub_vals = ws_settings.secret_values_for_scrub(root)
    reason = ws_settings.scrub_secrets(f"执行异常中断：{type(exc).__name__}: {exc}", scrub_vals)
    if run is not None:
        try:
            write_run_state(run.run_dir, job_id, "failed", "aborted")
        except OSError:
            pass
    try:
        current = jobs.get_job(root, job_id)
        if current.status not in jobs.TERMINAL_STATUSES:
            jobs.mark_finished(root, job_id, INTERNAL_EXIT, reason=reason[:200])
    except (FtwError, OSError):
        pass


def execute(
    root: Path,
    project_dir: Path,
    name: str,
    kind: str,
    command: str,
    argv: list[str],
    options: RunOptions | None = None,
) -> jobs.Job:
    """跑一次子进程，收输出、落日志、透传退出码。

    顺序：先拿锁（拒绝同工程并发），再分配运行目录与命令凭证，最后执行。
    """
    settings = runtime_settings(project_dir)
    resources = lock_resources(kind, name, settings.gpu)
    with locks.acquire(root, resources) as held:
        reject_concurrent(root, name)
        job_id = jobs.next_id()
        log_relative = f"state/logs/{job_id}.log"
        run_opts = replace(options or RunOptions(), job_id=job_id)
        run = prepare_run(project_dir, kind, argv, settings, options=run_opts)
        scrub_vals = ws_settings.secret_values_for_scrub(root)
        safe_command = ws_settings.scrub_secrets(" ".join(run.argv) or command, scrub_vals)
        safe_argv = [ws_settings.scrub_secrets(item, scrub_vals) for item in run.argv]
        jobs.create_job(
            root,
            job_id,
            name,
            kind,
            safe_command,
            log_relative,
            argv=safe_argv,
            port=port_from_argv(run.argv),
            run_dir=relative_path(run.run_dir, project_dir),
        )
        write_credentials(
            project_dir, run, job_id, log_relative, attempt=1, secret_values=scrub_vals
        )
        write_run_state(run.run_dir, job_id, "running", "running")
        jobs.mark_running(root, job_id)
        try:
            started = time.monotonic()
            child_env, secret_values = _runtime_hub_env(project_dir)
            with vram.sampler(run.run_dir):
                output, exit_code = _stream_to_log(
                    run.argv,
                    project_dir,
                    kind,
                    root / log_relative,
                    options=StreamOptions(fds=held.fds(), env=child_env, secrets=secret_values),
                )
            write_summary(run, job_id, log_relative, exit_code, time.monotonic() - started)
            if exit_code != 0:
                write_error_report(
                    project_dir, run.run_dir, output, exit_code, secret_values=secret_values
                )
            write_run_state(run.run_dir, job_id, "done", "finished")
            jobs.mark_finished(root, job_id, exit_code)
        except BaseException as exc:
            _abort_running_job(root, job_id, run, exc)
            raise
    return jobs.get_job(root, job_id)


def _is_train(kind: str) -> bool:
    """是不是训练任务（只有训练有配方与 checkpoint）。"""
    return kind.startswith("train.")


def _hyperparameter_diff(previous: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """配方里变了哪些键（output_dir 与续训指针不算超参）。"""
    keys = set(previous) | set(current)
    return sorted(
        key
        for key in keys
        if key not in IGNORED_RECIPE_KEYS and previous.get(key) != current.get(key)
    )


def _step_number(name: str) -> int | None:
    suffix = name.split("-")[-1]
    return int(suffix) if suffix.isdigit() else None


def _latest_checkpoint(project_dir: Path, run_dir: Path | None) -> Path | None:
    """最近可恢复的 checkpoint：checkpoint-<step> 里步数最大的那个。"""
    bases: list[Path] = []
    if run_dir is not None:
        bases.append(run_dir)
        bases.append(run_dir / "adapter")
        bases.append(project_dir / "artifacts" / "adapters" / run_dir.name)
    best: tuple[int, Path] | None = None
    for base in bases:
        for entry in sorted(base.glob("checkpoint-*")):
            if entry.is_symlink() or not entry.is_dir():
                continue
            number = _step_number(entry.name)
            if number is None:
                continue
            if best is None or number > best[0]:
                best = (number, entry)
    return best[1] if best else None


def _apply_resume(project_dir: Path, run_dir: Path, checkpoint: Path) -> None:
    """把续训起点写进本次运行的配方：只加 resume_from_checkpoint，不改超参。"""
    recipe_path = run_dir / "recipe.yaml"
    recipe = _read_recipe(recipe_path) or _read_recipe(_engine().recipe_path(project_dir))
    recipe["resume_from_checkpoint"] = relative_path(checkpoint, project_dir)
    recipe_path.write_text(
        yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def _previous_credentials(run_dir: Path | None) -> dict[str, Any]:
    if run_dir is None:
        return {}
    path = run_dir / "cmd.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _model_unchanged(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    """当前配方里的模型，还是记录时那一份吗。

    配方副本里的 model_name_or_path 往往是解析出来的本地快照路径，工程配方里
    还是模型 id：id 没变就不算改了配置，否则 retry 永远被拒（模型解析上线后必现）。
    真换了模型 id 则仍算改配置，照旧拒绝续训。
    """
    recorded = previous.get("model")
    if not isinstance(recorded, dict):
        return False
    value = str(current.get("model_name_or_path") or "")
    return value in {str(recorded.get("id") or ""), str(recorded.get("path") or "")}


def _resume_plan(project_dir: Path, job: jobs.Job) -> ResumePlan:
    """决定重试怎么跑：配置是否兼容、从哪个 checkpoint 续。

    超参变了就拒绝（退出码 7）：断点与配置不兼容时继续跑会得到不可复现的结果，
    AGENTS R9 要求先 merge 旧 adapter 再新训。
    """
    run_dir = project_dir / job.run_dir if job.run_dir else None
    if job.kind == KIND_SWEEP:
        raise FtwError(
            "sweep 的组合不单独重试",
            code=RESUME_EXIT,
            hint="重跑同一条 sweep 命令即可：已成功的组合会跳过，只补没跑完的",
        )
    if job.kind == KIND_TRAIN_REMOTE:
        # 远端任务的进程在目标机上：在本机重跑等于偷偷把训练搬回本机。
        raise FtwError(
            "远端任务不能在本机重试",
            code=RESUME_EXIT,
            hint="重新派发：ftflow train <name> --target <alias>；"
                 "或 ftflow target collect 收产物",
        )
    previous = _previous_credentials(run_dir)
    recorded = previous.get("recipe")
    recorded = recorded if isinstance(recorded, dict) else {}
    # 只有训练才有配方可比；数据构建/评测没有超参，不做配置兼容性判断。
    current = _read_recipe(_engine().recipe_path(project_dir)) if _is_train(job.kind) else {}
    # 没有基线（老任务没有 cmd.json）就无从比对，不拿「没记录」当「配置变了」。
    differing = _hyperparameter_diff(recorded, current) if recorded else []
    if "model_name_or_path" in differing and _model_unchanged(previous, current):
        differing.remove("model_name_or_path")
    if differing:
        raise FtwError(
            f"断点与配置不兼容：{', '.join(differing)}",
            code=RESUME_EXIT,
            hint="先 merge 旧 adapter 再新训（AGENTS R9），不要在旧 checkpoint 上改超参",
        )
    argv = list(job.argv) if job.argv else list(describe_for_kind(project_dir, job.kind)[2])
    checkpoint = _latest_checkpoint(project_dir, run_dir)
    if checkpoint is not None and run_dir is not None:
        _apply_resume(project_dir, run_dir, checkpoint)
    detail = {
        "resumed_from": relative_path(checkpoint, project_dir) if checkpoint else None,
        "config_diff": differing,
    }
    reason = "人工重试"
    if checkpoint is not None:
        reason += f"：从 {checkpoint.name} 续训"
    else:
        reason += "：没有可恢复的 checkpoint，重新开始"
    return ResumePlan(argv=argv, reason=reason, detail=detail)


def resume_job(root: Path, project_dir: Path, job_id: str) -> jobs.Job:
    """人工重试：failed → queued → running，日志追加，不新建任务。

    先查配置是否兼容（AGENTS R8）：超参变了就拒绝，退出码 7；
    兼容则从最近可恢复 checkpoint 继续，不改超参、不手动加载权重。
    """
    job = jobs.get_job(root, job_id)
    if job.status != "failed":
        raise FtwError(f"只有 failed 可以重试：当前 {job.status}", hint="用 ftflow status 查看")
    settings = runtime_settings(project_dir)
    resources = lock_resources(job.kind, job.project, settings.gpu)
    with locks.acquire(root, resources) as held:
        reject_concurrent(root, job.project, exclude=job_id)
        plan = _resume_plan(project_dir, job)
        jobs.retry(root, job_id, reason=plan.reason, detail=plan.detail)
        retried = jobs.get_job(root, job_id)
        run = run_context(project_dir, retried)
        if run is not None:
            scrub_vals = ws_settings.secret_values_for_scrub(root)
            write_credentials(
                project_dir,
                run,
                job_id,
                job.log_path,
                attempt=retried.attempts + 1,
                secret_values=scrub_vals,
            )
            write_run_state(run.run_dir, job_id, "running", "running")
        jobs.mark_running(root, job_id)
        try:
            started = time.monotonic()
            child_env, secret_values = _runtime_hub_env(project_dir)
            sampler = vram.sampler(run.run_dir) if run is not None else nullcontext()
            with sampler:
                output, exit_code = _stream_to_log(
                    plan.argv,
                    project_dir,
                    job.kind,
                    root / job.log_path,
                    options=StreamOptions(
                        fds=held.fds(),
                        append=True,
                        header=f"\n[retry] {' '.join(plan.argv)}\n",
                        env=child_env,
                        secrets=secret_values,
                    ),
                )
            if run is not None:
                write_summary(run, job.id, job.log_path, exit_code, time.monotonic() - started)
                if exit_code != 0:
                    write_error_report(
                        project_dir, run.run_dir, output, exit_code, secret_values=secret_values
                    )
                write_run_state(run.run_dir, job.id, "done", "finished")
            jobs.mark_finished(root, job_id, exit_code)
        except BaseException as exc:
            _abort_running_job(root, job_id, run, exc)
            raise
    return jobs.get_job(root, job_id)


def run_context(project_dir: Path, job: jobs.Job) -> RunContext | None:
    """从任务记录还原运行目录（重试与 detached 收尾时用）。"""
    if not job.run_dir:
        return None
    run_dir = project_dir / job.run_dir
    if not run_dir.is_dir():
        return None
    recipe = run_dir / "recipe.yaml"
    return RunContext(
        run_dir=run_dir,
        exp_id=run_dir.name,
        kind=job.kind,
        argv=list(job.argv or []),
        recipe=recipe if recipe.is_file() else None,
        adapter_dir=adapter_dir(run_dir),
    )


def run_build(root: Path, project_dir: Path, name: str, use_container: bool = False) -> jobs.Job:
    kind, command, argv = describe_build(project_dir, use_container)
    return execute(root, project_dir, name, kind, command, argv)


def run_train(
    root: Path,
    project_dir: Path,
    name: str,
    options: RunOptions | None = None,
) -> jobs.Job:
    kind, command, argv = describe_train(project_dir)
    return execute(root, project_dir, name, kind, command, argv, options=options)
