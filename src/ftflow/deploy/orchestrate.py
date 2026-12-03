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
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import yaml

from ftflow.core import jobs, locks, runner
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


def _check_hardware_remote(root: Path, alias: str, project_dir: Path) -> runner.Check:
    """远端硬件 = probe（连通 + 加速器）+ 容器模式下的 gpu_plan 探测。"""
    try:
        target = remote.get_remote(root, alias)
        info = remote.probe(root, alias)
    except FtwError as exc:
        return runner.Check("HARDWARE", False, exc.message, exc.hint or "")
    if not info.get("gpu"):
        return runner.Check(
            "HARDWARE",
            False,
            f"远端没探到加速器（nvidia-smi）：{alias}",
            "确认目标机驱动与 nvidia-smi；训练机要有卡",
        )
    message = f"远端加速器：{info['gpu']}"
    settings = runner.runtime_settings(project_dir)
    if settings.mode == "container":
        try:
            device_args = remote.gpu_plan(target, settings.image, settings.gpu)
        except FtwError as exc:
            return runner.Check("HARDWARE", False, exc.message, exc.hint or "")
        message += f"；容器 GPU 参数 {' '.join(device_args) or '无'}"
    return runner.Check("HARDWARE", True, message)


def _check_image(root: Path, alias: str, project_dir: Path) -> runner.Check:
    """远端镜像 digest（容器模式才有）；不符按 PRD 退 18。"""
    settings = runner.runtime_settings(project_dir)
    if settings.mode != "container":
        return runner.Check("IMAGE_DIGEST", True, "宿主模式不经镜像（n/a）")
    try:
        target = remote.get_remote(root, alias)
        digest = remote.ensure_remote_image(target, settings.image, settings.image_digest or "")
    except FtwError as exc:
        return runner.Check("IMAGE_DIGEST", False, exc.message, exc.hint or "")
    return runner.Check(
        "IMAGE_DIGEST",
        True,
        f"远端镜像就绪：{settings.image}" + (f"@{digest}" if digest else ""),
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


def preflight_deploy(root: Path, name: str, target: str) -> list[runner.Check]:
    """六项预检聚合：①Spec ②数据版本 ③引擎 ④硬件 ⑤镜像 digest ⑥模型可达。

    本机目标：⑤⑥ 标 n/a；远端目标：④ 走 probe+gpu_plan、⑤⑥ 走远端探测。
    任一不过时整体 ok=false，调用方按 EXIT_BY_CHECK/默认 PREFLIGHT_EXIT 落退出码。
    """
    alias = normalize_target(target)
    project_dir = root / "projects" / name
    checks: list[runner.Check] = [_check_spec(project_dir), _check_dataset(project_dir)]
    # ③ METHOD/ENGINE 两项：宿主模式在控制机查（引擎在宿主跑）；远端容器模式
    #   引擎在远端镜像里、硬件在远端探，完全不跑控制机 _runner_preflight_checks。
    settings = runner.runtime_settings(project_dir)
    base: list[runner.Check] | None = None
    if not (settings.mode == "container" and alias):
        base = _runner_preflight_checks(project_dir)
    if settings.mode == "container":
        checks.extend(_container_engine_checks())
    else:
        assert base is not None
        checks.extend(base[:2])
    if alias:
        checks.append(_check_hardware_remote(root, alias, project_dir))
        checks.append(_check_image(root, alias, project_dir))
        checks.append(_check_model_reachable(root, alias, project_dir))
    else:
        assert base is not None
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
