"""部署编排：六项预检聚合 + 幂等派发（05-ops §2，REQ-OPS-005；ADR-0020）。

预检只聚合既有函数、不重写判定：Spec 校验走 `spec.load_project`，引擎两项走
`runner.preflight`，远端硬件/镜像/模型走 `remote` 的既有探测。任一项不过返回
Check 列表，由调用方按本模块的错误码常量落退出码（API/CLI 映射归接线批）。

派发复用两条既有执行体：本机 `supervisor.service.start_detached`（同工程并发
由它内部的 `reject_concurrent` 退 17 兜底，这里不重做）、远端
`dispatch.dispatch_train(detach=True)`。幂等用 `jobs.idempotency_*` 现有表，
scope=`deploy:{name}:{target}`，同键重放回同一 job（REQ-OPS-005）。

执行体注入与 planner.Executors 同口径（T-M1-12）：本模块不要求组合根先接线，
给了 executors 就用注入值，没给用模块默认——测试以假执行体替身。
"""

from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import yaml

from ftflow.core import jobs, locks, runner, runtime_plan
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.spec import load_project
from ftflow.deploy import dispatch, remote

# 错误码语义在 orchestrate 一处定义（AGENTS §3.2 公共契约一处）：预检不过 10；
# 远端镜像 digest 不符 18（跑的就是校验过的那个镜像）；同工程并发 17。
PREFLIGHT_EXIT = runner.PREFLIGHT_EXIT
IMAGE_EXIT = remote.EXIT_REMOTE_VERIFY
CONCURRENT_EXIT = locks.CONCURRENT_EXIT

LOCAL_TARGET = "local"
# 检查码 → 退出码：默认预检 10；IMAGE_DIGEST 是镜像身份校验，按 PRD 单独给 18。
EXIT_BY_CHECK: dict[str, int] = {"IMAGE_DIGEST": IMAGE_EXIT}
DATASET_META = "datasets/validated/dataset.yaml"
MODEL_REGISTRIES = {"modelscope": "https://modelscope.cn", "hf": "https://huggingface.co"}
PROBE_TIMEOUT_S = 10


# ---------------------------------------------------------------------------
# 执行体注入（planner.Executors 同口径：属性形状一致，组合根可传同一对象）
# ---------------------------------------------------------------------------


@runtime_checkable
class StartDetached(Protocol):
    """supervisor.service.start_detached 的形状（本机起 detached Job）。"""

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


@runtime_checkable
class DispatchTrain(Protocol):
    """deploy.dispatch.dispatch_train 的形状（远端派发）。"""

    def __call__(
        self,
        root: Path,
        project_dir: Path,
        name: str,
        alias: str,
        *,
        method: str | None = None,
        detach: bool = False,
    ) -> jobs.Job: ...


class PreflightFailedError(FtwError):
    """部署预检未过：携带字段级 checks 列表，调用方（如 API 422）无需重跑预检。"""

    def __init__(
        self,
        message: str,
        *,
        code: int,
        hint: str | None = None,
        checks: list[dict[str, Any]],
    ) -> None:
        super().__init__(message, code=code, hint=hint)
        self.checks = checks


_LOCAL_EXECUTOR: StartDetached | None = None


def register_local_executor(fn: StartDetached | None) -> None:
    """注册默认本地执行回调（组合根优先传 executors，未传时走此处回调）。"""
    global _LOCAL_EXECUTOR
    _LOCAL_EXECUTOR = fn


def _resolve(executors: Any, attribute: str, fallback: Callable[[], Any]) -> Any:
    """取执行体：注入对象有该属性就用它（None 表示未接线，显式失败），否则调默认回调。"""
    if executors is not None:
        value = getattr(executors, attribute, None)
        if value is not None:
            return value
        if hasattr(executors, attribute):
            raise FtwError(
                f"执行器未注入：{attribute}",
                code=EXIT_CONFIG,
                hint="组合根构造 planner.Executors 后传入（T-M1-12 口径）",
            )
    return fallback()


def _local_executor() -> StartDetached:
    """本地派发回退：只走组合根注册的回调，deploy 绝不反向 import supervisor。"""
    if _LOCAL_EXECUTOR is None:
        raise FtwError(
            "本地执行器未注册：deploy 支撑层不反向依赖 supervisor",
            code=EXIT_CONFIG,
            hint="经组合根调用 orchestrate.register_local_executor 或通过 executors 注入",
        )
    return _LOCAL_EXECUTOR


def _remote_executor() -> DispatchTrain:
    return dispatch.dispatch_train


# ---------------------------------------------------------------------------
# 六项预检（05-ops §2）
# ---------------------------------------------------------------------------


def normalize_target(target: str) -> str:
    """空串与 `local` 都算本机；其余原样作为远端别名。"""
    value = (target or "").strip()
    return "" if value.lower() == LOCAL_TARGET else value


def _check_spec(project_dir: Path) -> runner.Check:
    path = project_dir / "project.yaml"
    if not path.is_file():
        return runner.Check("SPEC", False, f"工程不存在：{project_dir.name}", "先 ftflow new")
    _project, errors = load_project(path)
    if errors:
        first = errors[0]
        return runner.Check("SPEC", False, f"{first.loc}: {first.message}", "先修 Spec 再部署")
    return runner.Check("SPEC", True, "Spec 校验通过")


def _check_dataset(project_dir: Path) -> runner.Check:
    """数据版本就绪：validated 里有 dataset.yaml，且带分片指纹。"""
    path = project_dir / DATASET_META
    if not path.is_file():
        return runner.Check(
            "DATA_VERSION",
            False,
            f"数据版本未就绪：{DATASET_META} 不存在",
            f"先跑数据构建（ftflow run {project_dir.name}）产出 validated 版本",
        )
    try:
        meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return runner.Check("DATA_VERSION", False, f"{DATASET_META} 读不了：{exc}")
    hashes = meta.get("hashes") if isinstance(meta, dict) else None
    if not isinstance(hashes, dict) or not hashes:
        return runner.Check(
            "DATA_VERSION",
            False,
            f"{DATASET_META} 没有分片指纹（hashes）",
            "重新构建数据版本，指纹由 build_data 写入",
        )
    return runner.Check("DATA_VERSION", True, f"数据版本就绪（{len(hashes)} 个分片指纹）")


def _runner_preflight_checks(project_dir: Path) -> list[runner.Check]:
    """runner.preflight 的签名复用：METHOD/ENGINE 两项 + 本机 GPU 一项。"""
    return runner.preflight(project_dir, runner.RunOptions(allow_cpu=False))


def _check_hardware_local(check: runner.Check) -> runner.Check:
    """本机硬件 = runner 的 NO_GPU 检查，换成统一检查码 HARDWARE。"""
    return runner.Check("HARDWARE", check.ok, check.message, check.hint)


@dataclass(frozen=True)
class _RemotePlanState:
    root: Path
    alias: str
    project_dir: Path
    settings: runner.RuntimeSettings
    env: runtime_plan.TargetEnvironment | None
    plan: runtime_plan.ExecutionPlan | None
    error: FtwError | None = None


def _probe_remote_plan(
    root: Path, alias: str, project_dir: Path, settings: runner.RuntimeSettings
) -> _RemotePlanState:
    env: runtime_plan.TargetEnvironment | None = None
    try:
        env = remote.probe_environment(root, alias)
        opts = dispatch.plan_options_for_project(project_dir)
        plan = runtime_plan.decide_execution_plan(env, opts)
    except FtwError as exc:
        return _RemotePlanState(root, alias, project_dir, settings, env, None, exc)
    return _RemotePlanState(root, alias, project_dir, settings, env, plan, None)


def _accelerator_summary(env: runtime_plan.TargetEnvironment) -> str:
    if env.accelerator == "cuda":
        label = env.gpu_name or "cuda"
        return f"{label} (CUDA {env.cuda_max_version})" if env.cuda_max_version else label
    return env.accelerator or "cpu"


def _check_hardware_with_plan(state: _RemotePlanState) -> runner.Check:
    if state.error is not None:
        return runner.Check("HARDWARE", False, state.error.message, state.error.hint or "")
    assert state.env is not None and state.plan is not None
    desc = _accelerator_summary(state.env)
    if state.plan.mode == "managed_venv":
        return runner.Check(
            "HARDWARE", True, f"托管隔离 venv 模式（{desc}）；跳过容器探卡"
        )
    if state.env.accelerator == "cpu" and state.settings.gpu != "none":
        return runner.Check(
            "HARDWARE",
            False,
            f"远端没探到加速器（nvidia-smi）：{state.alias}",
            "确认目标机驱动与 nvidia-smi；训练机要有卡",
        )
    if state.plan.mode == "container":
        engine = state.plan.engine or "podman"
        image = state.plan.image or state.settings.image
        try:
            target = remote.get_remote(state.root, state.alias)
            device_args = remote.gpu_plan(target, image, state.settings.gpu, engine=engine)
        except FtwError as exc:
            return runner.Check("HARDWARE", False, exc.message, exc.hint or "")
        return runner.Check(
            "HARDWARE",
            True,
            f"远端加速器：{desc}；容器引擎 {engine}；容器 GPU 参数 {' '.join(device_args) or '无'}",
        )
    return runner.Check("HARDWARE", True, f"远端加速器：{desc}（宿主模式）")


def _check_image_with_plan(state: _RemotePlanState) -> runner.Check:
    if state.error is not None:
        return runner.Check("IMAGE_DIGEST", True, "因环境探测/选型失败，跳过镜像校验（n/a）")
    assert state.plan is not None
    if state.plan.mode == "managed_venv":
        return runner.Check("IMAGE_DIGEST", True, "托管隔离 venv 模式不经镜像（n/a）")
    if state.plan.mode != "container":
        return runner.Check("IMAGE_DIGEST", True, "宿主模式不经镜像（n/a）")
    engine = state.plan.engine or "podman"
    image = state.plan.image or state.settings.image
    try:
        target = remote.get_remote(state.root, state.alias)
        digest = remote.ensure_remote_image(
            target,
            image,
            state.settings.image_digest or "",
            engine=engine,
            build_args=state.plan.build_args,
        )
    except FtwError as exc:
        return runner.Check("IMAGE_DIGEST", False, exc.message, exc.hint or "")
    return runner.Check(
        "IMAGE_DIGEST",
        True,
        f"远端镜像就绪：{image}" + (f"@{digest}" if digest else ""),
    )


def _model_probe_script(python: str, url: str) -> str:
    """远端模型源可达性探测：远端自己的 python 发一个 GET（HEAD 语义）。

    url 只来自模块常量 MODEL_REGISTRIES；https + 主机校验后用 http.client
    字面量直连（Mimosa SSRF 判据），并跟随至多 2 次重定向（urlopen 语义保持）。
    scheme 已校验为 https：连接必须用 HTTPSConnection——HTTPConnection 对
    TLS 端口发明文会被负载均衡回 400，探测永远误报不可达（2026-11-17 GUI
    远端派发实测抓出：远端容器能拉模型，预检却总报 MODEL_REACHABLE 400）。
    """
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise FtwError(
            f"模型源仅支持 https：{url}", code=EXIT_CONFIG, hint="MODEL_REGISTRIES 常量错误"
        )
    host = parsed.hostname
    port = parsed.port or 443
    path = parsed.path or "/"
    code = (
        "import http.client\n"
        "from urllib.parse import urlparse\n"
        f"host, port, path = {host!r}, {port}, {path!r}\n"
        "for _ in range(3):\n"
        "    connection = http.client.HTTPSConnection(host, port, timeout=5)\n"
        "    connection.request('GET', path)\n"
        "    response = connection.getresponse()\n"
        "    location = response.getheader('location')\n"
        "    if response.status in (301, 302, 303, 307, 308) and location:\n"
        "        connection.close()\n"
        "        redirect = urlparse(location)\n"
        "        host = redirect.hostname or host\n"
        "        port = redirect.port or 443\n"
        "        path = redirect.path or '/'\n"
        "        continue\n"
        "    print(response.status)\n"
        "    break\n"
    )
    return f"{shlex.quote(python)} -c {shlex.quote(code)}"


def _check_model_reachable(root: Path, alias: str, project_dir: Path) -> runner.Check:
    """远端模型可达：缓存目录在（先建，dispatch 派发前也要它），模型源网络通。"""
    settings = runner.runtime_settings(project_dir)
    url = MODEL_REGISTRIES.get(settings.model_source)
    if url is None:
        return runner.Check(
            "MODEL_REACHABLE", True, f"模型源 {settings.model_source} 无探测口径，跳过（n/a）"
        )
    try:
        target = remote.get_remote(root, alias)
        cache = remote.ensure_remote_cache(target)
        completed = remote.run_ssh(
            root,
            alias,
            _model_probe_script(str(target.get("python") or "python3"), url),
            timeout=PROBE_TIMEOUT_S,
        )
    except FtwError as exc:
        return runner.Check("MODEL_REACHABLE", False, exc.message, exc.hint or "")
    if completed.returncode != 0 or not completed.stdout.strip().startswith("200"):
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        return runner.Check(
            "MODEL_REACHABLE",
            False,
            f"远端连不上模型源 {url}：{detail[-1] if detail else '无输出'}",
            "确认远端出网；或换模型源后同步更新 Spec 的 model.source",
        )
    return runner.Check("MODEL_REACHABLE", True, f"模型源可达（{url}）；缓存目录 {cache}")


def _container_engine_checks() -> list[runner.Check]:
    """容器模式由镜像提供引擎与依赖，跳过宿主 METHOD/ENGINE 预检。"""
    return [
        runner.Check(
            "METHOD",
            True,
            "容器模式：引擎与依赖由镜像提供，宿主方法预检不适用（n/a）",
        ),
        runner.Check(
            "ENGINE",
            True,
            "容器模式：llamafactory 在镜像里（IMAGE_DIGEST 校验镜像就绪）",
        ),
    ]


def _managed_venv_engine_checks(plan: runtime_plan.ExecutionPlan) -> list[runner.Check]:
    """托管隔离 venv 模式由远端受管 venv 提供引擎与依赖，跳过本机预检。"""
    target_py = plan.python_executable or runtime_plan.MANAGED_VENV_RELATIVE_PYTHON
    action = "首次派发将自动引导" if plan.needs_venv_bootstrap else "复用已有远端环境"
    return [
        runner.Check(
            "METHOD",
            True,
            "托管隔离 venv 模式：引擎与依赖由远端受管 venv 提供（n/a）",
        ),
        runner.Check(
            "ENGINE",
            True,
            f"托管隔离 venv 模式：{action}（{target_py}）",
        ),
    ]


def _remote_method_check(
    project_dir: Path, state: _RemotePlanState, desc: str
) -> runner.Check:
    """基于远端探测快照校验微调方式，不触碰本机解释器。"""
    assert state.env is not None
    spec_path = project_dir / "project.yaml"
    if not spec_path.is_file():
        return runner.Check("METHOD", True, "Spec 未就绪，跳过远端方法预检（n/a）")
    project, errors = load_project(spec_path)
    if errors:
        return runner.Check("METHOD", True, "Spec 未通过校验，跳过远端方法预检（n/a）")
    method = project.training.steps[0].method
    if method == "qlora" and state.env.accelerator != "cuda":
        return runner.Check(
            "METHOD",
            False,
            f"远端 {state.alias} 为 {desc} 环境，不支持 qlora（需 NVIDIA CUDA）",
            "改为 lora，或换用 CUDA 训练机",
        )
    return runner.Check("METHOD", True, f"远端宿主模式（{desc}）：微调方式 {method}")


def _remote_torch_cuda_check(state: _RemotePlanState) -> runner.Check | None:
    assert state.env is not None
    env = state.env
    if env.accelerator != "cuda" or state.settings.gpu == "none":
        return None
    torch_cuda = runtime_plan.parse_cuda_version(env.torch_cuda_version)
    cuda_max = runtime_plan.parse_cuda_version(env.cuda_max_version)
    if (
        torch_cuda is not None
        and torch_cuda >= runtime_plan.MIN_CUDA_VERSION
        and cuda_max is not None
        and torch_cuda <= cuda_max
    ):
        return None
    return runner.Check(
        "ENGINE",
        False,
        f"远端 {state.alias} 宿主 PyTorch CUDA ({env.torch_cuda_version or '无'}) "
        f"与驱动 CUDA ({env.cuda_max_version or '未知'}) 不兼容",
        "安装匹配驱动的 CUDA PyTorch，或改用 runtime.mode=auto/container",
    )


def _remote_host_engine_check(state: _RemotePlanState) -> runner.Check:
    assert state.env is not None
    env = state.env
    if not env.engine_cli_present:
        return runner.Check(
            "ENGINE",
            False,
            f"远端 {state.alias} 宿主环境未检测到 llamafactory-cli",
            "在远端宿主安装训练引擎，或改用 runtime.mode=auto/container",
        )
    if not env.python_executable:
        return runner.Check(
            "ENGINE",
            False,
            f"远端 {state.alias} 宿主环境未检测到可用 Python 解释器",
            "确认远端 PATH 中有 python3，或改用 runtime.mode=auto/container",
        )
    if not env.torch_version:
        return runner.Check(
            "ENGINE",
            False,
            f"远端 {state.alias} 宿主环境未检测到 PyTorch",
            "在远端宿主安装 PyTorch，或改用 runtime.mode=auto/container",
        )
    cuda_error = _remote_torch_cuda_check(state)
    if cuda_error is not None:
        return cuda_error
    return runner.Check(
        "ENGINE",
        True,
        f"远端宿主引擎就绪（{env.python_executable}，torch {env.torch_version}）",
    )


def _remote_engine_checks(
    settings: runner.RuntimeSettings,
    project_dir: Path,
    state: _RemotePlanState,
) -> list[runner.Check]:
    if settings.mode == "container" or (
        state.plan is not None and state.plan.mode == "container"
    ):
        return _container_engine_checks()
    if state.plan is not None and state.plan.mode == "managed_venv":
        return _managed_venv_engine_checks(state.plan)
    if state.error is not None or state.env is None:
        return [
            runner.Check("METHOD", True, "远端环境探测失败，跳过远端方法预检（n/a）"),
            runner.Check("ENGINE", True, "远端环境探测失败，跳过远端引擎预检（n/a）"),
        ]
    desc = _accelerator_summary(state.env)
    return [_remote_method_check(project_dir, state, desc), _remote_host_engine_check(state)]


def _append_remote_checks(
    checks: list[runner.Check],
    state: _RemotePlanState,
    root: Path,
    alias: str,
    project_dir: Path,
) -> None:
    checks.append(_check_hardware_with_plan(state))
    checks.append(_check_image_with_plan(state))
    if state.error is not None:
        checks.append(
            runner.Check("MODEL_REACHABLE", True, "因环境探测/选型失败，跳过模型源探测（n/a）")
        )
    else:
        checks.append(_check_model_reachable(root, alias, project_dir))


def preflight_deploy(root: Path, name: str, target: str) -> list[runner.Check]:
    """六项预检聚合：①Spec ②数据版本 ③引擎 ④硬件 ⑤镜像 digest ⑥模型可达。"""
    alias = normalize_target(target)
    project_dir = root / "projects" / name
    checks: list[runner.Check] = [_check_spec(project_dir), _check_dataset(project_dir)]
    settings = runner.runtime_settings(project_dir)
    if alias:
        state = _probe_remote_plan(root, alias, project_dir, settings)
        checks.extend(_remote_engine_checks(settings, project_dir, state))
        _append_remote_checks(checks, state, root, alias, project_dir)
        return checks
    base = _runner_preflight_checks(project_dir)
    if settings.mode == "container":
        checks.extend(_container_engine_checks())
    else:
        checks.extend(base[:2])
    checks.append(_check_hardware_local(base[2]))
    checks.append(runner.Check("IMAGE_DIGEST", True, "本机路径不校验镜像（n/a）"))
    checks.append(runner.Check("MODEL_REACHABLE", True, "本机路径不探测模型源（n/a）"))
    return checks


def failed_exit_code(checks: list[runner.Check]) -> int:
    """预检失败对应的退出码：看第一条失败项（镜像 18，其余预检 10）。"""
    for check in checks:
        if not check.ok:
            return EXIT_BY_CHECK.get(check.code, PREFLIGHT_EXIT)
    return PREFLIGHT_EXIT


# ---------------------------------------------------------------------------
# 幂等派发（REQ-OPS-005）
# ---------------------------------------------------------------------------


def deploy_scope(name: str, target: str) -> str:
    """幂等 scope：同工程同目标一个键空间。"""
    return f"deploy:{name}:{normalize_target(target) or LOCAL_TARGET}"


def deploy(
    root: Path,
    name: str,
    target: str,
    *,
    executors: Any | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """预检 → 幂等 → 派发：返回 {job_id, argv, preflight, replayed, target}。

    同键重放直接回已绑定的 job（不再跑预检、不再派第二个训练，REQ-OPS-005）；
    同工程并发由执行体内部的 reject_concurrent 退 17 兜底。
    """
    alias = normalize_target(target)
    project_dir = root / "projects" / name
    if not (project_dir / "project.yaml").is_file():
        raise FtwError(f"工程不存在：{name}", hint="用 ftflow list 查看已有工程")
    scope = deploy_scope(name, target)
    fingerprint = jobs.request_fingerprint({"name": name, "target": alias or LOCAL_TARGET})
    if idempotency_key:
        bound, job_id = jobs.idempotency_lookup(
            root, scope, idempotency_key, fingerprint=fingerprint
        )
        if bound and job_id is not None:
            return _replay_payload(root, job_id, alias or LOCAL_TARGET)
    checks = preflight_deploy(root, name, target)
    failed = [check for check in checks if not check.ok]
    if failed:
        raise PreflightFailedError(
            f"{failed[0].code}：{failed[0].message}",
            code=failed_exit_code(checks),
            hint=failed[0].hint,
            checks=[asdict(check) for check in checks],
        )
    if idempotency_key and not jobs.idempotency_claim(
        root, scope, idempotency_key, fingerprint=fingerprint
    ):
        bound, job_id = jobs.idempotency_lookup(
            root, scope, idempotency_key, fingerprint=fingerprint
        )
        if bound and job_id is not None:
            return _replay_payload(root, job_id, alias or LOCAL_TARGET)
        raise FtwError(
            "同一幂等键的部署正在处理",
            code=CONCURRENT_EXIT,
            hint="稍后重试，或换一个 Idempotency-Key",
        )
    try:
        job = _dispatch(root, name, project_dir, alias, executors)
    except BaseException:
        if idempotency_key:
            jobs.idempotency_release(root, scope, idempotency_key)
        raise
    if idempotency_key:
        jobs.idempotency_bind(root, scope, idempotency_key, job.id)
    return {
        "job_id": job.id,
        "argv": list(job.argv or []),
        "preflight": [asdict(check) for check in checks],
        "replayed": False,
        "target": alias or LOCAL_TARGET,
    }


def _dispatch(
    root: Path, name: str, project_dir: Path, alias: str, executors: Any | None
) -> Any:
    """按目标派发：本机 start_detached，远端 dispatch_train(detach=True)。"""
    if alias:
        dispatcher = _resolve(executors, "dispatch_train", _remote_executor)
        return dispatcher(root, project_dir, name, alias, detach=True)
    starter = _resolve(executors, "start_detached", _local_executor)
    kind, command, _argv = runner.describe_train(project_dir)
    return starter(root, name, kind, command, options=runner.RunOptions())


def _replay_payload(root: Path, job_id: str, target: str) -> dict[str, Any]:
    """同键重放：回同一 job；预检与派发都不再跑（重放必须无副作用）。"""
    job = jobs.get_job(root, job_id)
    return {
        "job_id": job.id,
        "argv": list(job.argv or []),
        "preflight": [],
        "replayed": True,
        "target": target,
    }
