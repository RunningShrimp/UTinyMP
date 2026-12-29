"""控制面端口契约与懒加载默认适配器注册表（零反向依赖，无引擎名字面量）。"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ftflow.core.errors import EXIT_CONFIG, FtwError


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
_engine_adapter: Any | None = None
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


def register_engine_adapter(adapter: Any) -> None:
    """注册默认训练引擎适配器。"""
    if adapter is None:
        raise FtwError("训练引擎适配器不能为空", code=EXIT_CONFIG)
    global _engine_adapter
    with _LOCK:
        _engine_adapter = adapter


def get_engine_adapter() -> Any:
    """获取当前训练引擎适配器；未注册时懒触发默认装配回调。"""
    with _LOCK:
        if _engine_adapter is None:
            _invoke_default_wirer()
        if _engine_adapter is None:
            raise FtwError(
                "未注册训练引擎适配器",
                code=EXIT_CONFIG,
                hint="请确认 ftflow 包已完成初始化或显式调用 register_engine_adapter()",
            )
        return _engine_adapter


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
    global _engine_adapter, _container_runtime, _default_wirer
    with _LOCK:
        _engine_adapter = None
        _container_runtime = None
        if clear_wirer:
            _default_wirer = None
