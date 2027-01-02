"""控制面端口契约与懒加载默认适配器注册表（零反向依赖，无引擎名字面量）。"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml

from ftflow.core import paths
from ftflow.core.errors import EXIT_CONFIG, FtwError

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class StandaloneTrainSpec:
    """独立生成工程（G1–G6）所需的引擎命令、配方路径与钉死依赖声明。"""

    engine_name: str
    engine_package: str
    engine_version: str
    binary: str
    env_vars: tuple[str, ...]
    train_subcmd: tuple[str, ...]
    recipe_relpath: str
    train_requirements: tuple[str, ...]
    engine_label: str


@runtime_checkable
class EngineAdapter(Protocol):
    """训练引擎适配器契约（覆盖 doctor/model_export/overview/runner/sweep 所需接口）。"""

    KIND: str
    RECIPE_PATH: str
    BINARY: str
    ENV_BINARY: str
    QLORA_PACKAGE: str

    def binary(self) -> str: ...
    def engine_present(self) -> bool: ...
    def version(self) -> str | None: ...
    def version_status(self, engine_name: str, locked_version: str | None) -> tuple[str, str]: ...
    def install_command(self, locked_version: str) -> str: ...
    def recipe_path(self, project_dir: Path) -> Path: ...
    def train_argv(self, project_dir: Path, recipe: Path | None = None) -> list[str]: ...
    def export_command(self, recipe_path: Path) -> list[str]: ...
    def render_export_recipe(
        self,
        *,
        model_path: str,
        adapter_path: str,
        export_dir: str,
        template: str = ...,
    ) -> dict[str, Any]: ...
    def method_of_recipe(self, recipe: dict[str, Any]) -> str | None: ...
    def method_problem(self, method: str) -> str | None: ...
    def has_gpu(self) -> bool | None: ...
    def diagnose(self, output: str) -> dict[str, Any]: ...
    def parse_metrics(self, log_path: Path) -> dict[str, Any]: ...
    def parse_metric_rows(self, log_path: Path) -> list[dict[str, Any]]: ...
    def parse_metrics_text(self, text: str) -> dict[str, Any]: ...


@runtime_checkable
class ContainerRuntime(Protocol):
    """容器运行时契约（覆盖 runner 所需接口）。"""

    IMAGE: str
    CACHE_DIR: str
    ENGINE_ORDER: tuple[str, ...]
    ContainerTrainOptions: type[Any]

    def detect_engine(self, preferred: Any = None) -> Any: ...
    def runtime_binary(self, engine: Any = None) -> str: ...
    def image_exists(self, image: str = ..., *, engine: Any = None) -> bool: ...
    def build_command(
        self,
        project_dir: Path,
        image: str = ...,
        gpu: str = ...,
        *,
        engine: Any = None,
    ) -> list[str]: ...
    def train_command(
        self,
        project_dir: Path,
        recipe_path: Path,
        image: str = ...,
        gpu: str = ...,
        *,
        options: Any = None,
    ) -> list[str]: ...


_LOCK = threading.RLock()
_engine_adapters: dict[str, Any] = {}
_default_engine_name: str | None = None
_container_runtime: Any | None = None
_default_wirer: Callable[[], None] | None = None
_wiring = False


def set_default_wirer(fn: Callable[[], None]) -> None:
    """注册首次访问端口时执行的默认适配器装配回调（避免包初始化阶段循环导入）。"""
    global _default_wirer
    with _LOCK:
        _default_wirer = fn


def _invoke_default_wirer() -> None:
    global _wiring
    if _default_wirer is None or _wiring:
        return
    _wiring = True
    try:
        _default_wirer()
    finally:
        _wiring = False


def register_engine_adapter(
    adapter: Any,
    *,
    name: str | None = None,
    default: bool = False,
) -> None:
    """注册训练引擎适配器；未显式指定默认项时，首个注册项成为默认后端。"""
    if adapter is None:
        raise FtwError("训练引擎适配器不能为空", code=EXIT_CONFIG)
    fallback = getattr(adapter, "KIND", "") or ""
    key = (name or str(fallback)).strip()
    if not key:
        raise FtwError(
            "训练引擎适配器名称不能为空",
            code=EXIT_CONFIG,
            hint="请通过 name 参数或适配器的 KIND 属性提供非空名称",
        )
    global _default_engine_name
    with _LOCK:
        _engine_adapters[key] = adapter
        if default or _default_engine_name is None:
            _default_engine_name = key


def get_engine_adapter(backend: str | None = None) -> Any:
    """按名称获取训练引擎适配器；未传名称时返回默认适配器，空表懒触发装配回调。"""
    with _LOCK:
        if not _engine_adapters:
            _invoke_default_wirer()
        if backend is None or not backend.strip():
            if not _engine_adapters or _default_engine_name is None:
                raise FtwError(
                    "未注册训练引擎适配器",
                    code=EXIT_CONFIG,
                    hint="请确认 ftflow 包已完成初始化或显式调用 register_engine_adapter()",
                )
            return _engine_adapters[_default_engine_name]
        key = backend.strip()
        adapter = _engine_adapters.get(key)
        if adapter is None:
            raise FtwError(
                f"未注册训练引擎适配器：{backend}",
                code=EXIT_CONFIG,
                hint=f"已注册：{', '.join(sorted(_engine_adapters))}",
            )
        return adapter


def default_engine_name() -> str | None:
    """返回默认训练引擎适配器名称；注册表为空时懒触发默认装配回调。"""
    with _LOCK:
        if not _engine_adapters:
            _invoke_default_wirer()
        return _default_engine_name


def list_engine_adapters() -> dict[str, Any]:
    """返回已注册训练引擎适配器的浅拷贝；注册表为空时懒触发默认装配回调。"""
    with _LOCK:
        if not _engine_adapters:
            _invoke_default_wirer()
        return dict(_engine_adapters)


def _adapter_rejection(adapter: Any, dimensions: dict[str, str]) -> list[str]:
    """动态查询适配器可选的能力声明方法，收集逐维与组合拒因。"""
    reasons: list[str] = []
    cap_fn = getattr(adapter, "capability_problem", None)
    if callable(cap_fn):
        for dim, val in dimensions.items():
            reason = cap_fn(dim, val)
            if reason:
                reasons.append(str(reason))
    combo_fn = getattr(adapter, "combination_problem", None)
    if callable(combo_fn):
        combo_reason = combo_fn(dict(dimensions))
        if combo_reason:
            reasons.append(str(combo_reason))
    return reasons


def _selection_order(
    adapters: dict[str, Any],
    default_name: str | None,
    preferred_key: str | None,
) -> list[str]:
    """按 preferred -> default -> 字典序其余键 生成去重候选顺序。"""
    order: list[str] = []
    for candidate in (preferred_key, default_name):
        if candidate and candidate in adapters and candidate not in order:
            order.append(candidate)
    for key in sorted(adapters):
        if key not in order:
            order.append(key)
    return order


def select_engine_adapter(
    *,
    task: str,
    method: str,
    accelerator: str,
    modality: str = "text",
    preferred: str | None = None,
) -> tuple[str, list[str]]:
    """按能力声明选择首个兼容的训练引擎；全部被拒时汇总全部适配器拒因并抛出。"""
    with _LOCK:
        if not _engine_adapters:
            _invoke_default_wirer()
        adapters = dict(_engine_adapters)
        default_name = _default_engine_name
    if not adapters:
        raise FtwError(
            "未注册训练引擎适配器",
            code=EXIT_CONFIG,
            hint="请确认 ftflow 包已完成初始化或显式调用 register_engine_adapter()",
        )
    dimensions = {
        "task": task,
        "method": method,
        "accelerator": accelerator,
        "modality": modality,
    }
    preferred_key = preferred.strip() if preferred and preferred.strip() else None
    rejections: dict[str, str] = {}
    if preferred_key and preferred_key not in adapters:
        rejections[preferred_key] = "未注册该引擎适配器"
    for kind in _selection_order(adapters, default_name, preferred_key):
        reasons = _adapter_rejection(adapters[kind], dimensions)
        if not reasons:
            summary = (
                f"已按能力声明选择引擎 {kind}"
                f"（task={task}, method={method}, accelerator={accelerator}, modality={modality}）"
            )
            return kind, [summary]
        rejections[kind] = "；".join(reasons)
    details = "；".join(f"{name}: {reason}" for name, reason in rejections.items())
    raise FtwError(
        f"没有匹配的训练引擎适配器"
        f"（task={task}, method={method}, accelerator={accelerator}, modality={modality}）："
        f"{details}",
        code=EXIT_CONFIG,
        hint="请调整 task/method/accelerator/modality 或注册支持该组合的引擎适配器",
    )


def register_container_runtime(runtime: Any) -> None:
    """注册默认容器运行时适配器。"""
    if runtime is None:
        raise FtwError("容器运行时适配器不能为空", code=EXIT_CONFIG)
    global _container_runtime
    with _LOCK:
        _container_runtime = runtime


def get_container_runtime() -> Any:
    """获取当前容器运行时适配器；未注册时懒触发默认装配回调。"""
    with _LOCK:
        if _container_runtime is None:
            _invoke_default_wirer()
        if _container_runtime is None:
            raise FtwError(
                "未注册容器运行时适配器",
                code=EXIT_CONFIG,
                hint="请确认 ftflow 包已完成初始化或显式调用 register_container_runtime()",
            )
        return _container_runtime


def reset_ports(*, clear_wirer: bool = False) -> None:
    """清空已注册适配器（供测试隔离使用）。"""
    global _default_engine_name, _container_runtime, _default_wirer
    with _LOCK:
        _engine_adapters.clear()
        _default_engine_name = None
        _container_runtime = None
        if clear_wirer:
            _default_wirer = None


def is_safe_recipe_relpath(rel: object) -> bool:
    """校验配方相对路径不含越界（..）、前导斜杠、反斜杠、盘符或控制字符。"""
    if not isinstance(rel, str):
        return False
    cleaned = rel.strip()
    if not cleaned or cleaned != rel:
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return False
    if cleaned.startswith(("/", "\\")) or "\\" in cleaned or _WIN_DRIVE_RE.match(cleaned):
        return False
    return all(part and part not in {".", ".."} for part in cleaned.split("/"))


def project_backend_from_yaml(project_dir: Path) -> str | None:
    """只读读取 project.yaml 首步 backend；缺失、软链或异常均返回 None。"""
    spec_path = project_dir / "project.yaml"
    if spec_path.is_symlink() or not spec_path.is_file():
        return None
    try:
        paths.assert_no_symlink_chain(spec_path, project_dir)
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    except (FtwError, OSError, yaml.YAMLError):
        return None
    training = raw.get("training") if isinstance(raw, dict) else None
    steps = training.get("steps") if isinstance(training, dict) else None
    first = steps[0] if isinstance(steps, list) and steps and isinstance(steps[0], dict) else {}
    backend = first.get("backend")
    if not isinstance(backend, str):
        return None
    cleaned = backend.strip()
    return cleaned or None


def recipe_relpath_for_backend(
    backend: str | None, *, fallback: str = paths.RECIPE_PATH
) -> str:
    """按 backend 解析活动配方相对路径；未知后端或非法路径回退 fallback。"""
    if not isinstance(backend, str) or not backend.strip():
        return fallback
    try:
        adapter = get_engine_adapter(backend)
    except FtwError:
        return fallback
    rel = getattr(adapter, "RECIPE_PATH", fallback)
    return rel if is_safe_recipe_relpath(rel) else fallback


def active_recipe_relpaths(
    backend: str | None, *, fallback: str = paths.RECIPE_PATH
) -> tuple[str, ...]:
    """返回当前 backend 生效的配方相对路径集合（train/recipe.yaml + 引擎配方，去重）。"""
    return tuple(
        dict.fromkeys(
            (paths.TRAIN_RECIPE_PATH, recipe_relpath_for_backend(backend, fallback=fallback))
        )
    )
