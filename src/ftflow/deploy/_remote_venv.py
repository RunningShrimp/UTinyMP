"""远端托管隔离 venv 校验与原子引导（含 EXIT/INT/TERM backup-restore trap）。"""

from __future__ import annotations

import shlex
from typing import Any

from ftflow.adapters import container
from ftflow.core import runtime_plan
from ftflow.core.errors import FtwError
from ftflow.deploy._remote_probe import (
    DEFAULT_PROBE_HOOKS,
    IMAGE_BUILD_TIMEOUT,
    ProbeHooks,
    _parse_optional_disk_gb,
    _resolve_home,
    _ssh_hooks,
)
from ftflow.deploy._remote_ssh import (
    EXIT_ENV_PRECHECK,
    _raise_if_ssh_255,
    _remote_call,
    ssh_argv,
)

MIN_MANAGED_VENV_DISK_GB = 10
# 纯文本训练阶段省略 torchvision/torchaudio/torchdata，待 M5 VLM 接入时按需补齐（ADR-0033 D4）。
MANAGED_VENV_PACKAGES: tuple[str, ...] = (
    "llamafactory==0.9.5",
    "bitsandbytes==0.51.0",
    "modelscope==1.40.2",
    "liger-kernel==0.8.6",
)


def _resolve_managed_venv_python(
    target: dict[str, Any],
    plan: runtime_plan.ExecutionPlan,
    *,
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> str:
    py_path = plan.python_executable or runtime_plan.MANAGED_VENV_RELATIVE_PYTHON
    if py_path.startswith("/"):
        return py_path
    return f"{_resolve_home(target, hooks)}/{py_path}"


def _verify_existing_venv(
    target: dict[str, Any],
    python_path: str,
    *,
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> str:
    quoted = shlex.quote(python_path)
    argv = ssh_argv(
        target, f"test -f {quoted} && test -x {quoted}", known_hosts_fn=hooks.known_hosts_path
    )
    completed = hooks.run(argv)
    if completed.returncode != 0:
        _raise_if_ssh_255("校验远端托管 venv 失败", completed)
        raise FtwError(
            f"远端受管 Python 不可执行：{python_path}",
            code=EXIT_ENV_PRECHECK,
            hint="重新探测运行环境或删除损坏的 ~/.ftflow/venv 后重试",
        )
    return python_path


def _check_managed_venv_disk(
    target: dict[str, Any],
    disk_free_gb: int | None,
    *,
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> None:
    if disk_free_gb is None:
        raw = _remote_call(
            target,
            'df -Pk "$HOME" 2>/dev/null | awk \'NR==2{print $4}\'',
            hooks=_ssh_hooks(hooks),
        ).stdout.strip()
        probed = _parse_optional_disk_gb(raw)
        if probed is None:
            raise FtwError(
                f"无法探测远端 $HOME 可用磁盘空间：{raw[:40]!r}",
                code=EXIT_ENV_PRECHECK,
                hint="确认远端 df -Pk 可用且空间 >= 10 GiB",
            )
        free_gb = probed
    else:
        free_gb = disk_free_gb
    if free_gb < MIN_MANAGED_VENV_DISK_GB:
        raise FtwError(
            f"远端磁盘不足：{free_gb} GiB 可用，"
            f"引导托管隔离 venv 至少需要 {MIN_MANAGED_VENV_DISK_GB} GiB",
            code=EXIT_ENV_PRECHECK,
            hint="清理远端 $HOME 空间或更换目标机",
        )


def _managed_venv_torch_args(plan: runtime_plan.ExecutionPlan) -> list[str]:
    if plan.cuda_wheel is None:
        return ["torch"]
    validated = container.validate_build_args(
        {
            "TORCH_VERSION": plan.cuda_wheel.torch_version,
            "TORCH_INDEX_URL": plan.cuda_wheel.torch_index_url,
        }
    )
    torch_spec = f"torch=={validated['TORCH_VERSION']}"
    index_url = validated["TORCH_INDEX_URL"]
    if index_url:
        return ["--index-url", index_url, torch_spec]
    return [torch_spec]


def ensure_remote_managed_venv(
    target: dict[str, Any],
    plan: runtime_plan.ExecutionPlan,
    *,
    disk_free_gb: int | None = None,
    hooks: ProbeHooks = DEFAULT_PROBE_HOOKS,
) -> str:
    """复用已有远端受管 Python，或在磁盘校验通过后引导隔离 ~/.ftflow/venv。"""
    if not plan.needs_venv_bootstrap:
        py_path = _resolve_managed_venv_python(target, plan, hooks=hooks)
        return _verify_existing_venv(target, py_path, hooks=hooks)
    _check_managed_venv_disk(target, disk_free_gb, hooks=hooks)
    torch_args = _managed_venv_torch_args(plan)
    packages = (
        (torch_args[-1], *MANAGED_VENV_PACKAGES)
        if plan.cuda_wheel is not None
        else MANAGED_VENV_PACKAGES
    )
    python_bin = shlex.quote(str(target.get("python") or "python3"))
    stage_pip = '"$stage/bin/pip"'
    torch_cmd = f"{stage_pip} install --no-cache-dir " + " ".join(
        shlex.quote(tok) for tok in torch_args
    )
    pkgs_cmd = f"{stage_pip} install --no-cache-dir " + " ".join(
        shlex.quote(pkg) for pkg in packages
    )
    bootstrap_cmd = (
        'mkdir -p "$HOME/.ftflow" && '
        'stage="$HOME/.ftflow/venv.staging.$$" && '
        'target="$HOME/.ftflow/venv" && '
        'backup="$HOME/.ftflow/venv.backup.$$" && '
        'had_backup=0 && '
        'trap \'rc=$?; '
        'if [ "$had_backup" = "1" ] && [ ! -e "$target" ] && [ ! -L "$target" ] '
        '&& { [ -e "$backup" ] || [ -L "$backup" ]; }; then '
        'mv "$backup" "$target" || true; fi; '
        'rm -rf "$stage"; exit $rc\' EXIT && '
        'trap \'exit 130\' INT && trap \'exit 143\' TERM && '
        'rm -rf "$stage" "$backup" && '
        f'{python_bin} -m venv "$stage" && '
        f"{torch_cmd} && "
        f"{pkgs_cmd} && "
        'touch "$stage/.ftflow-venv-ready" && '
        'if [ -e "$target" ] || [ -L "$target" ]; then '
        'had_backup=1 && mv "$target" "$backup"; fi && '
        'if mv "$stage" "$target"; then '
        'if [ "$had_backup" -eq 1 ]; then rm -rf "$backup"; fi; '
        'else rc=$?; '
        'if [ "$had_backup" -eq 1 ]; then mv "$backup" "$target"; fi; '
        'exit "$rc"; fi && '
        'trap - EXIT INT TERM'
    )
    argv = ssh_argv(target, bootstrap_cmd, known_hosts_fn=hooks.known_hosts_path)
    completed = hooks.run(argv, timeout=IMAGE_BUILD_TIMEOUT)
    if completed.returncode != 0:
        _raise_if_ssh_255("远端引导托管隔离 venv 失败", completed)
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        msg = detail[-1] if detail else f"exit={completed.returncode}"
        raise FtwError(
            f"远端引导托管隔离 venv 失败：{msg}",
            code=EXIT_ENV_PRECHECK,
            hint="检查远端网络、pip 源与 python3-venv 模块",
        )
    return f"{_resolve_home(target, hooks)}/{runtime_plan.MANAGED_VENV_RELATIVE_PYTHON}"
