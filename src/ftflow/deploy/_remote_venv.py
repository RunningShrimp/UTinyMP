"""远端托管隔离 venv 校验与原子引导（含 EXIT/INT/TERM backup-restore trap）。"""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ftflow.adapters import container
from ftflow.core import fs, locks, paths, platform_ops, runtime_plan
from ftflow.core.errors import EXIT_CONFIG, FtwError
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
REMOTE_PIP_INDEX_ENV_VAR = "FTFLOW_REMOTE_PIP_INDEX_URL"
_PIP_INDEX_FORBIDDEN_CHARS = frozenset(";&|$`'\"<>()")
_CUDA_TORCH_VERIFY_CODE = (
    "import re, torch; "
    "assert getattr(getattr(torch, 'version', None), 'cuda', None), 'missing cuda torch'; "
    "m = re.match(r'(\\d+)\\.(\\d+)', str(getattr(torch, '__version__', ''))); "
    "assert m and (2, 6) <= (int(m.group(1)), int(m.group(2))) < (3, 0), "
    "'incompatible torch version'"
)
_VENV_SWAP_HEADER = (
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
)
_VENV_SWAP_FOOTER = (
    ' && touch "$stage/.ftflow-venv-ready" && '
    'if [ -e "$target" ] || [ -L "$target" ]; then '
    'had_backup=1 && mv "$target" "$backup"; fi && '
    'if mv "$stage" "$target"; then '
    'if [ "$had_backup" -eq 1 ]; then rm -rf "$backup"; fi; '
    'else rc=$?; '
    'if [ "$had_backup" -eq 1 ]; then mv "$backup" "$target"; fi; '
    'exit "$rc"; fi && '
    'trap - EXIT INT TERM'
)
# 纯文本训练阶段省略 torchvision/torchaudio/torchdata，待 M5 VLM 接入时按需补齐（ADR-0033 D4）。
MANAGED_VENV_PACKAGES: tuple[str, ...] = (
    "llamafactory==0.9.5",
    "bitsandbytes==0.51.0",
    "modelscope==1.40.2",
    "liger-kernel==0.8.6",
)


def _validated_pip_index_url() -> str | None:
    """校验可选的 FTFLOW_REMOTE_PIP_INDEX_URL：仅允许安全无元字符与无凭据的 https:// 地址。"""
    raw_env = os.environ.get(REMOTE_PIP_INDEX_ENV_VAR, "")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_env):
        raise FtwError(
            f"{REMOTE_PIP_INDEX_ENV_VAR} 包含非法控制字符",
            code=EXIT_CONFIG,
            hint="仅允许不含空白与特殊字符的 https:// 镜像地址",
        )
    raw = raw_env.strip()
    if not raw:
        return None
    if any(ch.isspace() or ch in _PIP_INDEX_FORBIDDEN_CHARS for ch in raw):
        raise FtwError(
            f"{REMOTE_PIP_INDEX_ENV_VAR} 包含非法空白或 shell 元字符",
            code=EXIT_CONFIG,
            hint="仅允许不含空白与特殊字符的 https:// 镜像地址",
        )
    parsed = urlsplit(raw)
    if parsed.username is not None or parsed.password is not None:
        raise FtwError(
            f"{REMOTE_PIP_INDEX_ENV_VAR} 不允许包含用户名或密码凭据",
            code=EXIT_CONFIG,
            hint="请移除 URL 中的 user:pass@ 凭据信息",
        )
    if parsed.scheme != "https" or not parsed.netloc:
        raise FtwError(
            f"{REMOTE_PIP_INDEX_ENV_VAR} 必须为合法的 https:// URL",
            code=EXIT_CONFIG,
            hint="示例：https://pypi.tuna.tsinghua.edu.cn/simple",
        )
    return raw


@contextmanager
def _remotes_lock(root: Path) -> Iterator[None]:
    """阻塞式跨平台排他锁（序列化不同 alias 并发写 remotes.json，避免误触发退出码 17）。"""
    lock_file = paths.assert_no_symlink_chain(locks.lock_path(root, "remotes"), root)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        platform_ops.lock_fd(fd, shared=False, blocking=True)
        yield
    finally:
        os.close(fd)


def record_managed_venv_python(root: Path, alias: str, python_path: str) -> None:
    """将引导完成的远端受管 Python 路径回写 state/remotes.json（顶层 alias 键，原子 0600）。"""
    clean_path = python_path.strip()
    if not clean_path:
        return
    remotes_path = paths.assert_no_symlink_chain(root / "state" / "remotes.json", root)
    if not remotes_path.is_file():
        return
    with _remotes_lock(root):
        remotes_path = paths.assert_no_symlink_chain(root / "state" / "remotes.json", root)
        if not remotes_path.is_file():
            return
        try:
            data = json.loads(remotes_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return
        if not isinstance(data, dict):
            return
        entry = data.get(alias)
        if not isinstance(entry, dict) or entry.get("managed_venv_python") == clean_path:
            return
        entry["managed_venv_python"] = clean_path
        fs.atomic_write_json(remotes_path, data, mode=0o600)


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


_AWK_REP = (
    "function rep(s,o,n, r,i,l){"
    'l=length(o); if(l==0) return s; r=""; '
    "while((i=index(s,o))>0){r=r substr(s,1,i-1) n; s=substr(s,i+l)} "
    "return r s} "
)
_AWK_QUOTE_PROG = (
    _AWK_REP
    + 'BEGIN{sq=sprintf("%c",39); esc=sq sprintf("%c",92) sq sq; '
    'printf "%s", rep(ENVIRON["FTFLOW_V"],sq,esc)}'
)
_AWK_LINE2_PROG = (
    _AWK_REP
    + 'BEGIN{printf "%s", rep(rep(ENVIRON["FTFLOW_L2"],'
    'ENVIRON["FTFLOW_STAGE"],ENVIRON["FTFLOW_TARGET"]),'
    'ENVIRON["FTFLOW_STAGE_Q"],ENVIRON["FTFLOW_TARGET_Q"])}'
)
_AWK_ACTIVATE_PROG = (
    _AWK_REP
    + 'BEGIN{s=ENVIRON["FTFLOW_STAGE"]; t=ENVIRON["FTFLOW_TARGET"]; '
    'sq=ENVIRON["FTFLOW_STAGE_Q"]; tq=ENVIRON["FTFLOW_TARGET_Q"]; '
    'sn=ENVIRON["FTFLOW_STAGE_NAME"]; tn=ENVIRON["FTFLOW_TARGET_NAME"]} '
    "{print rep(rep(rep($0,s,t),sq,tq),sn,tn)}"
)
_AWK_VERIFY_ACTIVATE_PROG = (
    'BEGIN{s=ENVIRON["FTFLOW_STAGE"]; sq=ENVIRON["FTFLOW_STAGE_Q"]; '
    'sn=ENVIRON["FTFLOW_STAGE_NAME"]} '
    "index($0,s)>0 || index($0,sq)>0 || index($0,sn)>0 {found=1; exit} "
    "END{exit !found}"
)
_MAGIC_CHECK = 'magic="$(dd if="$f" bs=1 count=2 2>/dev/null | od -An -tx1 | tr -d \' \\t\\r\\n\')"'
_PARSE_SHEBANG = (
    'after_bang="${l1#\\#!}"; '
    'ws="${after_bang%%[! \t]*}"; '
    'trimmed="${after_bang#"$ws"}"'
)
# 非 root 下对 0555/0444 只读脚本重定位时，仅在副本上临时 u+w，写毕还原 u-w。
_RELOC_PREP_COPY = (
    'was_ro=0; if [ ! -w "$f" ]; then was_ro=1; fi; '
    'cp -p "$f" "$f.reloc" || exit 1; '
    'if [ "$was_ro" = "1" ]; then chmod u+w "$f.reloc" || exit 1; fi; '
)
_RELOC_FINISH_MOVE = (
    'if [ "$was_ro" = "1" ]; then chmod u-w "$f.reloc" || exit 1; fi; '
    'mv -f "$f.reloc" "$f" || exit 1; '
)


def _reloc_header_script() -> str:
    return (
        "command -v dd >/dev/null 2>&1 && command -v od >/dev/null 2>&1 "
        "|| { printf 'missing dd/od for venv relocation\\n' >&2; exit 1; } && "
        f'stage_q="$(FTFLOW_V="$stage" awk {shlex.quote(_AWK_QUOTE_PROG)})" && '
        f'target_q="$(FTFLOW_V="$target" awk {shlex.quote(_AWK_QUOTE_PROG)})" && '
        'stage_prompt="(${stage##*/})" && target_prompt="(${target##*/})"'
    )


def _reloc_shebang_script() -> str:
    return (
        'for f in "$stage/bin/"*; do '
        '[ -f "$f" ] && [ ! -L "$f" ] || continue; '
        f"{_MAGIC_CHECK}; "
        '[ "$magic" = "2321" ] || continue; '
        'IFS= read -r l1 < "$f" || [ -n "$l1" ] || continue; '
        f"{_PARSE_SHEBANG}; "
        'reloc=0; '
        'case "$trimmed" in '
        '"$stage/"*) '
        f"{_RELOC_PREP_COPY}"
        'printf \'#!%s%s%s\\n\' "$ws" "$target" "${trimmed#"$stage"}" > "$f.reloc" || exit 1; '
        'tail -n +2 "$f" >> "$f.reloc" || exit 1; '
        'reloc=1;; '
        '"/bin/sh"|"/bin/sh "*|"/bin/sh\t"*) '
        'l2="$(sed -n \'2{p;q;}\' "$f")" || exit 1; '
        'case "$l2" in '
        '"\'\'\'exec\' "*"$stage/"*|"\'\'\'exec\' "*"$stage_q/"*) '
        'nl2="$(FTFLOW_L2="$l2" FTFLOW_STAGE="$stage/" FTFLOW_TARGET="$target/" '
        'FTFLOW_STAGE_Q="$stage_q/" FTFLOW_TARGET_Q="$target_q/" '
        f'awk {shlex.quote(_AWK_LINE2_PROG)})" || exit 1; '
        f"{_RELOC_PREP_COPY}"
        'printf \'%s\\n%s\\n\' "$l1" "$nl2" > "$f.reloc" || exit 1; '
        'tail -n +3 "$f" >> "$f.reloc" || exit 1; '
        'reloc=1;; '
        'esac;; '
        'esac; '
        f'if [ "$reloc" = "1" ]; then {_RELOC_FINISH_MOVE}fi; '
        'done'
    )


def _reloc_activate_script() -> str:
    return (
        'for af in activate activate.csh activate.fish Activate.ps1; do '
        'f="$stage/bin/$af"; '
        '[ -f "$f" ] && [ ! -L "$f" ] || continue; '
        f"{_RELOC_PREP_COPY}"
        'FTFLOW_STAGE="$stage" FTFLOW_TARGET="$target" '
        'FTFLOW_STAGE_Q="$stage_q" FTFLOW_TARGET_Q="$target_q" '
        'FTFLOW_STAGE_NAME="$stage_prompt" FTFLOW_TARGET_NAME="$target_prompt" '
        f'awk {shlex.quote(_AWK_ACTIVATE_PROG)} "$f" > "$f.reloc" || exit 1; '
        f"{_RELOC_FINISH_MOVE}"
        'done'
    )


def _reloc_verify_script() -> str:
    return (
        'for f in "$stage/bin/"*; do '
        '[ -f "$f" ] && [ ! -L "$f" ] || continue; '
        f"{_MAGIC_CHECK}; "
        '[ "$magic" = "2321" ] || continue; '
        'IFS= read -r l1 < "$f" || [ -n "$l1" ] || continue; '
        f"{_PARSE_SHEBANG}; "
        'case "$trimmed" in '
        '"$stage/"*) printf \'unrelocated shebang in %s\\n\' "$f" >&2; exit 1;; '
        '"/bin/sh"|"/bin/sh "*|"/bin/sh\t"*) '
        'l2="$(sed -n \'2{p;q;}\' "$f")" || exit 1; '
        'case "$l2" in '
        '*"$stage/"*|*"$stage_q/"*) '
        'printf \'unrelocated sh wrapper in %s\\n\' "$f" >&2; exit 1;; '
        'esac;; '
        'esac; '
        'done && '
        'for af in activate activate.csh activate.fish Activate.ps1; do '
        'f="$stage/bin/$af"; '
        '[ -f "$f" ] && [ ! -L "$f" ] || continue; '
        'rc=0; '
        'FTFLOW_STAGE="$stage" FTFLOW_STAGE_Q="$stage_q" FTFLOW_STAGE_NAME="$stage_prompt" '
        f'awk {shlex.quote(_AWK_VERIFY_ACTIVATE_PROG)} "$f" || rc=$?; '
        'case "$rc" in '
        '0) printf \'unrelocated activate script in %s\\n\' "$f" >&2; exit 1;; '
        '1) ;; *) exit "$rc";; '
        'esac; '
        'done'
    )


def _relocation_script() -> str:
    """将 staging 路径改写为 target 路径（POSIX sh，跳过符号链接与二进制，改后 fail-closed）。"""
    return " && ".join(
        (
            _reloc_header_script(),
            _reloc_shebang_script(),
            _reloc_activate_script(),
            _reloc_verify_script(),
        )
    )


def _build_bootstrap_cmd(
    python_bin: str,
    torch_args: list[str],
    packages: tuple[str, ...],
    *,
    reuse_system_torch: bool = False,
    pip_index_url: str | None = None,
) -> str:
    stage_pip = '"$stage/bin/pip"'
    pip_flags = "--no-cache-dir --progress-bar off"
    index_suffix = f" -i {shlex.quote(pip_index_url)}" if pip_index_url else ""
    pkgs_cmd = f"{stage_pip} install {pip_flags}{index_suffix} " + " ".join(
        shlex.quote(pkg) for pkg in packages
    )
    if reuse_system_torch:
        venv_cmd = f'{python_bin} -m venv --system-site-packages "$stage"'
        cuda_verify = f'"$stage/bin/python" -c {shlex.quote(_CUDA_TORCH_VERIFY_CODE)}'
        install_steps = f"{pkgs_cmd} && {cuda_verify}"
    else:
        venv_cmd = f'{python_bin} -m venv "$stage"'
        torch_index = index_suffix if "--index-url" not in torch_args else ""
        torch_cmd = f"{stage_pip} install {pip_flags}{torch_index} " + " ".join(
            shlex.quote(tok) for tok in torch_args
        )
        install_steps = f"{torch_cmd} && {pkgs_cmd}"
    return (
        f"{_VENV_SWAP_HEADER}{venv_cmd} && {install_steps} && "
        f"{_relocation_script()}{_VENV_SWAP_FOOTER}"
    )


def _disable_control_master(argv: list[str]) -> list[str]:
    """在长耗时 SSH 调用首位禁用复用并开启保活（OpenSSH 同名 -o 先到先赢），防 NAT 断连。"""
    if not argv or os.path.basename(argv[0]) != "ssh":
        return argv
    return [
        argv[0],
        "-o", "ControlMaster=no",
        "-o", "ControlPath=none",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=10",
        "-o", "TCPKeepAlive=yes",
        *argv[1:],
    ]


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
    pip_index_url = _validated_pip_index_url()
    _check_managed_venv_disk(target, disk_free_gb, hooks=hooks)
    if plan.reuse_system_torch:
        torch_args: list[str] = []
        packages: tuple[str, ...] = MANAGED_VENV_PACKAGES
    else:
        torch_args = _managed_venv_torch_args(plan)
        packages = (
            (torch_args[-1], *MANAGED_VENV_PACKAGES)
            if plan.cuda_wheel is not None
            else MANAGED_VENV_PACKAGES
        )
    python_bin = shlex.quote(str(target.get("python") or "python3"))
    bootstrap_cmd = _build_bootstrap_cmd(
        python_bin,
        torch_args,
        packages,
        reuse_system_torch=plan.reuse_system_torch,
        pip_index_url=pip_index_url,
    )
    argv = _disable_control_master(
        ssh_argv(target, bootstrap_cmd, known_hosts_fn=hooks.known_hosts_path)
    )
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
