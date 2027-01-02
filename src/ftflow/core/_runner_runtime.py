"""runner 的运行时配置、锁资源、命令构造与运行目录/配方/checkpoint 工具。

本模块不依赖 `_runner_metrics` 或 `runner`，只经 `core.ports` 访问引擎与容器适配器。
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from ftflow.core import generator, locks, models, platform_ops, ports
from ftflow.core import settings as ws_settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_INTERNAL, EXIT_PREFLIGHT, FtwError
from ftflow.core.paths import assert_no_symlink_chain, workspace_root
from ftflow.core.spec import load_project


def _engine() -> Any:
    return ports.get_engine_adapter()


def _engine_for_project(project_dir: Path) -> Any:
    """按 project.yaml 首步 backend 选择引擎适配器；未声明或等于默认值时回退 _engine()。"""
    backend = ports.project_backend_from_yaml(project_dir)
    if not backend or backend == ports.default_engine_name():
        return _engine()
    return ports.get_engine_adapter(backend)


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
KIND_MODEL_EXPORT = "model.export"
SERVE_HOST = "127.0.0.1"
SERVE_PORT = 8000
EVAL_PYTHON_ENV = "FTFLOW_PYTHON"
TRAIN_VENV_PYTHON = Path(".cache") / "train-venv" / "bin" / "python"

INTERNAL_EXIT = EXIT_INTERNAL
RESUME_EXIT = 7
# 环境预检不过（PRD §10.4 的 10）：方法在这个环境里跑不起来就别起跑。
PREFLIGHT_EXIT = EXIT_PREFLIGHT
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

MIN_EVAL_NEW_TOKENS = 16
MAX_EVAL_NEW_TOKENS = 2048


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


@dataclass(frozen=True)
class ModelPullOptions:
    """模型拉取任务参数对象（保持 describe_model_pull 参数 <= 5）。"""

    model_id: str
    source: str
    revision: str | None = None


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def relative_path(path: Path, base: Path) -> str:
    """相对工程根的路径；跨盘/跨根时退回绝对路径。"""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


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

    serve.http 持 shared:project-<name> 与独占 serve-<name>：阻止第二台 serve 与独占任务，
    但允许不触发重建的样本回流（rebuild=False）并发追加 raw.jsonl。
    顺序固定（先工程后 GPU），避免两个任务互相等锁。
    """
    if kind == KIND_SERVE:
        resources = [f"{locks.SHARED_PREFIX}{project_lock(project)}", f"serve-{project}"]
        if platform.system() != "Darwin" and _engine().has_gpu() is True:
            resources.extend(_gpu_locks(gpu))
        return tuple(resources)
    resources = [project_lock(project)]
    if kind == KIND_MODEL_EXPORT:
        if platform.system() != "Darwin" and _engine().has_gpu() is not False:
            resources.extend(_gpu_locks(gpu))
    elif is_gpu_kind(kind):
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
    # data.build 仅做 CPU 数据处理，传 GPU 参数会导致无卡 Docker 宿主触发 CDI 报错（exit 125）。
    argv = runtime.build_command(project_dir, settings.image_ref(), "", engine=engine)
    return KIND_BUILD_CONTAINER, " ".join(argv), argv


def _optional_workspace_root(project_dir: Path) -> Path | None:
    try:
        return workspace_root(project_dir)
    except FtwError:
        return None


def _runtime_hub_env(project_dir: Path) -> tuple[dict[str, str], tuple[str, ...]]:
    return ws_settings.merged_hub_env(_optional_workspace_root(project_dir))


def container_name(job_id: str) -> str:
    """容器名与任务 id 一一对应：daemon status 靠它把任务对到容器。"""
    return f"{CONTAINER_PREFIX}{job_id}"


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
    adapter = _engine_for_project(project_dir)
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
    """评测/服务解释器：FTFLOW_PYTHON 优先，其次探测 .cache/train-venv。"""
    override = os.environ.get(EVAL_PYTHON_ENV)
    if override:
        return override
    for base in (project_dir, *project_dir.parents):
        candidate = platform_ops.venv_executable(base / ".cache" / "train-venv", "python")
        if candidate.is_file() and (sys.platform == "win32" or os.access(candidate, os.X_OK)):
            return str(candidate)
    return sys.executable


_eval_python = eval_python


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
    adapter = _engine_for_project(project_dir)
    source = adapter.recipe_path(project_dir)
    assert_no_symlink_chain(source, project_dir)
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
    prepare_fn = getattr(adapter, "prepare_run_recipe", None)
    if callable(prepare_fn):
        recipe = prepare_fn(recipe, project_dir=project_dir, run_dir=run_dir)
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
    return _engine_for_project(project_dir).train_argv(project_dir, recipe)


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
