"""ftflow：Agent-native 微调工程生成与执行平台。"""

__version__ = "0.1.0"


def _wire_default_adapters() -> None:
    """懒加载并注册默认训练引擎与容器运行时适配器（避免包初始化循环导入）。"""
    from ftflow.adapters import container, llamafactory, mlx, unsloth_trl
    from ftflow.core import ports

    ports.register_engine_adapter(llamafactory, default=True)
    ports.register_engine_adapter(unsloth_trl)
    ports.register_engine_adapter(mlx)
    ports.register_container_runtime(container)


def _register_default_wirer() -> None:
    from ftflow.core import ports

    ports.set_default_wirer(_wire_default_adapters)


_register_default_wirer()

