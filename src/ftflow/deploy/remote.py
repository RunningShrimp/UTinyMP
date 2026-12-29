"""远程目标：登记表、SSH 通道 facade、agent 部署/升级/回滚、任务派发与体检装配。

不做容器模拟：远端就是一台能 ssh 的机器（本机开 Remote Login 也算）。
所有命令走 ssh 的 BatchMode，绝不交互式要密码；失败即报错，不自动重试。

底层实现拆分在四个无环同级模块（本模块保留全部公开导出与 monkeypatch 目标）：
- `_remote_ssh.py`：SSH/SCP 转义与 argv、主机指纹钉死、密钥对、懒加载 PTY 引导
- `_remote_probe.py`：环境/硬件探测、镜像与容器参数、同步与产物拉回、最小包与单元渲染
- `_remote_venv.py`：远端托管隔离 venv 校验与原子引导（EXIT/INT/TERM backup-restore trap）
- `_remote_rpc.py`：HTTP-over-SSH agent RPC、健康探针、查询串校验与启停/切换/回滚原语
"""

from __future__ import annotations

import json
import shlex
import subprocess
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ftflow
from ftflow.adapters import container
from ftflow.core import doctor, fs, hardware, runtime_plan
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_FINGERPRINT,
    FtwError,
)
from ftflow.deploy import _remote_probe as _probe
from ftflow.deploy import _remote_rpc as _rpc
from ftflow.deploy import _remote_ssh as _ssh
from ftflow.deploy import _remote_venv as _venv
from ftflow.deploy._remote_probe import (
    AGENT_LAUNCHER,
    AGENT_ROOT,
    ENV_PROBE_FIELD_COUNT,
    ENV_PROBE_SCRIPT,
    ENV_PROBE_TIMEOUT,
    GPU_LIBS,
    IMAGE_BUILD_TIMEOUT,
    IMAGE_TAG_RE,
    INSTALL_TIMEOUT,
    JOB_ID_RE,
    LINGER_PROBE,
    MIN_DISK_KB,
    PREFLIGHT_SCRIPT,
    PROBE_SCRIPT,
    PYTHON_DETECT_SCRIPT,
    REMOTE_BUILD_DIR,
    REMOTE_BUILD_DIR_SFTP,
    REMOTE_RUNS_DIR,
    REMOTE_RUNS_DIR_SFTP,
    START_TIMEOUT,
    SYNC_PATHS,
    SYSTEMD_PROBE,
    UNIT_NAME,
    UNIT_PATH,
    RemoteContainerOptions,
    _parse_env_probe,
    _parse_probe_output,
    _probe_hardware,
    launcher_script,
    local_build,
    remote_cache_path,
    remote_run_dir,
    remote_run_dir_sftp,
    remove_part,
    systemd_unit,
)
from ftflow.deploy._remote_probe import _package_dir as _package_dir
from ftflow.deploy._remote_probe import _stage_minimal_package as _stage_minimal_package
from ftflow.deploy._remote_rpc import (
    AGENT_HTTP_TIMEOUT,
    AGENT_TIMEOUT,
    AGENT_TOKEN_PATH,
    POLL_INTERVAL_S,
    DeployOptions,
    RunningJobsError,
    _parse_json,
    _parse_positive_pid,
    _RollbackContext,
)
from ftflow.deploy._remote_rpc import _build_agent_call_script as _build_agent_call_script
from ftflow.deploy._remote_rpc import _resolve_deploy_options as _resolve_deploy_options
from ftflow.deploy._remote_ssh import _OTP_PROMPT_RE as _OTP_PROMPT_RE
from ftflow.deploy._remote_ssh import _PASSWORD_PROMPT_RE as _PASSWORD_PROMPT_RE
from ftflow.deploy._remote_ssh import _PTY_TRAMPOLINE as _PTY_TRAMPOLINE
from ftflow.deploy._remote_ssh import (
    AGENT_DIR,
    AGENT_DIR_SFTP,
    CONNECT_TIMEOUT,
    DEFAULT_PORT,
    DEFAULT_USER,
    EXIT_ENV_PRECHECK,
    EXIT_REMOTE_UNREACHABLE,
    EXIT_REMOTE_VERIFY,
    HOST_KEY_CONFIRM_PREFIX,
    HOST_KEY_MARKERS,
    HOST_KEY_MISMATCH_PREFIX,
    HOST_KEY_VERIFY_FAIL_PREFIX,
    MAX_PORT,
    MIN_PORT,
    PROBE_TIMEOUT,
    PTY_OUTPUT_CAP_BYTES,
    PTY_POLL_INTERVAL_S,
    PTY_READ_BYTES,
    PTY_TERM_WAIT_S,
    SSH_CONTROL_PATH,
    SSH_CONTROL_PERSIST,
    SSH_OPTIONS,
    RemoteNotFound,
    _failure_code,
    _failure_hint,
    _failure_message,
    _host_key_line,
    _is_plain_int,
    _validate_pubkey,
    _validate_remote_fields,
    fingerprint_of,
    parse_ssh_command,
)
from ftflow.deploy._remote_ssh import _derive_pubkey_file as _derive_pubkey_file
from ftflow.deploy._remote_ssh import _drain_pty_session as _drain_pty_session
from ftflow.deploy._remote_ssh import _generate_keypair_files as _generate_keypair_files
from ftflow.deploy._remote_ssh import _known_hosts_path as _known_hosts_path
from ftflow.deploy._remote_ssh import _quote_remote_path as _quote_remote_path
from ftflow.deploy._remote_ssh import _run as _run
from ftflow.deploy._remote_ssh import _scrub_secret as _scrub_secret
from ftflow.deploy._remote_ssh import _spawn_pty_ssh as _spawn_pty_ssh
from ftflow.deploy._remote_ssh import _terminate_process_group as _terminate_process_group
from ftflow.deploy._remote_venv import MANAGED_VENV_PACKAGES, MIN_MANAGED_VENV_DISK_GB
from ftflow.deploy.remote_agent import LOG_TAIL_LIMIT

STATE_DIR = "state"
REMOTES_FILE = "remotes.json"

__all__ = [
    "AGENT_DIR", "AGENT_DIR_SFTP", "AGENT_HTTP_TIMEOUT", "AGENT_LAUNCHER", "AGENT_ROOT",
    "AGENT_TIMEOUT", "AGENT_TOKEN_PATH", "CONNECT_TIMEOUT", "DEFAULT_PORT", "DEFAULT_USER",
    "DeployOptions", "ENV_PROBE_FIELD_COUNT", "ENV_PROBE_SCRIPT", "ENV_PROBE_TIMEOUT",
    "EXIT_APPROVAL", "EXIT_CONCURRENT", "EXIT_CONFIG", "EXIT_ENV_PRECHECK", "EXIT_FINGERPRINT",
    "EXIT_REMOTE_UNREACHABLE", "EXIT_REMOTE_VERIFY", "GPU_LIBS", "HOST_KEY_CONFIRM_PREFIX",
    "HOST_KEY_MARKERS", "HOST_KEY_MISMATCH_PREFIX", "HOST_KEY_VERIFY_FAIL_PREFIX",
    "IMAGE_BUILD_TIMEOUT", "IMAGE_TAG_RE", "INSTALL_TIMEOUT", "JOB_ID_RE", "LINGER_PROBE",
    "MANAGED_VENV_PACKAGES", "MAX_PORT", "MIN_DISK_KB", "MIN_MANAGED_VENV_DISK_GB", "MIN_PORT",
    "POLL_INTERVAL_S", "PREFLIGHT_SCRIPT", "PROBE_SCRIPT", "PROBE_TIMEOUT",
    "PTY_OUTPUT_CAP_BYTES", "PTY_POLL_INTERVAL_S", "PTY_READ_BYTES", "PTY_TERM_WAIT_S",
    "PYTHON_DETECT_SCRIPT", "REMOTES_FILE", "REMOTE_BUILD_DIR", "REMOTE_BUILD_DIR_SFTP",
    "REMOTE_RUNS_DIR", "REMOTE_RUNS_DIR_SFTP", "RemoteContainerOptions", "RemoteNotFound",
    "RunningJobsError", "SSH_CONTROL_PATH", "SSH_CONTROL_PERSIST", "SSH_OPTIONS",
    "START_TIMEOUT", "STATE_DIR", "SYNC_PATHS", "SYSTEMD_PROBE", "UNIT_NAME", "UNIT_PATH",
    "add_remote", "agent_call", "bootstrap_public_key", "build_container_train_argv",
    "build_remote_image", "capture_host_key", "container_train_argv", "deploy", "dispatch_job",
    "doctor_remote_checker", "ensure_host_key", "ensure_remote_cache", "ensure_remote_image",
    "ensure_remote_managed_venv", "fetch_artifacts", "fingerprint_of", "get_remote", "gpu_plan",
    "install_plan", "job_log", "job_manifest", "job_status", "job_telemetry", "launcher_script",
    "list_remotes", "local_build", "parse_ssh_command", "probe", "probe_environment",
    "remote_cache_path", "remote_cdi_spec_dir", "remote_gpu_devices", "remote_gpu_libs",
    "remote_home", "remote_image_digest", "remote_run_dir", "remote_run_dir_sftp",
    "remote_system", "remove_part", "remove_remote", "run_ssh", "scp_argv", "scp_from_argv",
    "ssh_argv", "status", "stop_remote_job", "sync_project", "systemd_unit",
]


def _ssh_hooks() -> _ssh.SshHooks:
    """实时读取本模块命名空间，确保 monkeypatch 生效且无循环依赖。"""
    return _ssh.SshHooks(
        run=_run,
        known_hosts_path=_known_hosts_path,
        derive_pubkey=_derive_pubkey_file,
    )


def _probe_hooks() -> _probe.ProbeHooks:
    """实时读取本模块命名空间，确保 _run/known_hosts/remote_home/digest patch 均生效。"""
    return _probe.ProbeHooks(
        run=_run,
        known_hosts_path=_known_hosts_path,
        remote_home=remote_home,
        image_digest=remote_image_digest,
    )


# ---------------------------------------------------------------------------
# SSH / host-key / PTY facade wrappers
# ---------------------------------------------------------------------------


def _pin_host_key_line(host: str, port: int, host_key_line: str) -> None:
    _ssh._pin_host_key_line(host, port, host_key_line, known_hosts_fn=_known_hosts_path)


def _ssh_options(accept_new: bool = False, *, known_hosts: Path | None = None) -> list[str]:
    return _ssh._ssh_options(accept_new, known_hosts=known_hosts, known_hosts_fn=_known_hosts_path)


def ssh_argv(
    target: dict[str, Any],
    remote_command: str,
    *,
    accept_new: bool = False,
    known_hosts: Path | None = None,
) -> list[str]:
    return _ssh.ssh_argv(
        target,
        remote_command,
        accept_new=accept_new,
        known_hosts=known_hosts,
        known_hosts_fn=_known_hosts_path,
    )


def scp_argv(target: dict[str, Any], source: Path, destination: str) -> list[str]:
    return _ssh.scp_argv(target, source, destination, known_hosts_fn=_known_hosts_path)


def scp_from_argv(target: dict[str, Any], remote_source: str, local_destination: Path) -> list[str]:
    return _ssh.scp_from_argv(
        target, remote_source, local_destination, known_hosts_fn=_known_hosts_path
    )


def _remote_call(
    target: dict[str, Any], command: str, timeout: int = PROBE_TIMEOUT
) -> subprocess.CompletedProcess[str]:
    return _ssh._remote_call(target, command, timeout=timeout, hooks=_ssh_hooks())


def _capture_host_key_entry(target: dict[str, Any]) -> tuple[str, str]:
    return _ssh._capture_host_key_entry(target, hooks=_ssh_hooks())


def capture_host_key(target: dict[str, Any]) -> str:
    return _ssh.capture_host_key(target, hooks=_ssh_hooks())


def _ensure_platform_keypair() -> tuple[Path, Path]:
    return _ssh._ensure_platform_keypair(derive_pubkey=_derive_pubkey_file)


def _bootstrap_ssh_argv(target: dict[str, Any], remote_cmd: str) -> list[str]:
    return _ssh._bootstrap_ssh_argv(target, remote_cmd, known_hosts_fn=_known_hosts_path)


def _inject_pubkey_via_pty(
    target: dict[str, Any], pubkey: str, password: str, *, timeout: int = PROBE_TIMEOUT
) -> None:
    _ssh._inject_pubkey_via_pty(
        target, pubkey, password, timeout=timeout, known_hosts_fn=_known_hosts_path
    )


def _verify_pubkey_login(target: dict[str, Any], priv_path: Path, password: str) -> None:
    _ssh._verify_pubkey_login(target, priv_path, password, hooks=_ssh_hooks())


# ---------------------------------------------------------------------------
# Probe / container / sync / artifact / venv / RPC facade wrappers
# ---------------------------------------------------------------------------


def install_plan(target: dict[str, Any], source_dir: Path) -> list[str]:
    return _probe.install_plan(target, source_dir, known_hosts_fn=_known_hosts_path)


def remote_system(target: dict[str, Any]) -> str:
    return _probe.remote_system(target, hooks=_probe_hooks())


def remote_home(target: dict[str, Any]) -> str:
    return _probe.remote_home(target, hooks=_probe_hooks())


def remote_image_digest(target: dict[str, Any], image: str, *, engine: str = "podman") -> str:
    return _probe.remote_image_digest(target, image, engine=engine, hooks=_probe_hooks())


def build_remote_image(
    target: dict[str, Any],
    image: str,
    *,
    engine: str = "podman",
    build_args: Mapping[str, str] | None = None,
) -> str:
    return _probe.build_remote_image(
        target, image, engine=engine, build_args=build_args, hooks=_probe_hooks()
    )


def ensure_remote_image(
    target: dict[str, Any],
    image: str,
    pinned_digest: str = "",
    *,
    engine: str = "podman",
    build_args: Mapping[str, str] | None = None,
) -> str:
    """远端要有这个镜像，且 digest 对得上 Spec 钉的那个（缺失则在目标机按引擎构建）。"""
    selected = container.validate_engine(engine)
    validated_args = container.validate_build_args(build_args)
    digest = remote_image_digest(target, image, engine=selected)
    if not digest:
        digest = build_remote_image(
            target, image, engine=selected, build_args=validated_args
        )
    if pinned_digest and digest != pinned_digest:
        raise FtwError(
            f"远端镜像 digest 不符：{image} 钉的是 {pinned_digest}，远端是 {digest}",
            code=EXIT_REMOTE_VERIFY,
            hint="在远端重建镜像并更新 Spec 的 runtime.image_digest",
        )
    return digest


def remote_gpu_devices(target: dict[str, Any], gpu: str) -> list[str]:
    return _probe.remote_gpu_devices(target, gpu, hooks=_probe_hooks())


def remote_gpu_libs(target: dict[str, Any]) -> list[str]:
    return _probe.remote_gpu_libs(target, hooks=_probe_hooks())


def _gpu_probe(
    target: dict[str, Any], image: str, device_args: list[str], *, engine: str = "podman"
) -> str:
    return _probe._gpu_probe(target, image, device_args, engine=engine, hooks=_probe_hooks())


def remote_cdi_spec_dir(target: dict[str, Any]) -> str:
    return _probe.remote_cdi_spec_dir(target, hooks=_probe_hooks())


def gpu_plan(
    target: dict[str, Any], image: str, gpu: str, *, engine: str = "podman"
) -> list[str]:
    return _probe.gpu_plan(target, image, gpu, engine=engine, hooks=_probe_hooks())


def ensure_remote_cache(target: dict[str, Any]) -> str:
    return _probe.ensure_remote_cache(target, hooks=_probe_hooks())


def build_container_train_argv(
    target: dict[str, Any],
    job_id: str,
    recipe_relative: str,
    options: RemoteContainerOptions,
) -> list[str]:
    return _probe.build_container_train_argv(
        target, job_id, recipe_relative, options, hooks=_probe_hooks()
    )


def container_train_argv(
    target: dict[str, Any],
    job_id: str,
    recipe_relative: str,
    image: str,
    extra_args: list[str],
) -> list[str]:
    """向后兼容的 5 参数远端容器训练命令封装（默认 Podman）。"""
    return build_container_train_argv(
        target,
        job_id,
        recipe_relative,
        RemoteContainerOptions(image=image, extra_args=extra_args, engine="podman"),
    )


def _resolve_managed_venv_python(
    target: dict[str, Any], plan: runtime_plan.ExecutionPlan
) -> str:
    return _venv._resolve_managed_venv_python(target, plan, hooks=_probe_hooks())


def _verify_existing_venv(target: dict[str, Any], python_path: str) -> str:
    return _venv._verify_existing_venv(target, python_path, hooks=_probe_hooks())


def _check_managed_venv_disk(target: dict[str, Any], disk_free_gb: int | None) -> None:
    _venv._check_managed_venv_disk(target, disk_free_gb, hooks=_probe_hooks())


def ensure_remote_managed_venv(
    target: dict[str, Any],
    plan: runtime_plan.ExecutionPlan,
    *,
    disk_free_gb: int | None = None,
) -> str:
    return _venv.ensure_remote_managed_venv(
        target, plan, disk_free_gb=disk_free_gb, hooks=_probe_hooks()
    )


def sync_project(
    target: dict[str, Any], project_dir: Path, job_id: str, extra: tuple[str, ...] = ()
) -> list[str]:
    return _probe.sync_project(target, project_dir, job_id, extra=extra, hooks=_probe_hooks())


def _fetch_one_artifact(
    target: dict[str, Any], remote_src: str, local: Path, expected: str
) -> tuple[str, str]:
    return _probe._fetch_one_artifact(
        target, remote_src, local, expected, hooks=_probe_hooks()
    )


def fetch_artifacts(
    target: dict[str, Any], job_id: str, project_dir: Path, files: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    return _probe.fetch_artifacts(target, job_id, project_dir, files, hooks=_probe_hooks())


def _health_ok(target: dict[str, Any], python_path: str, port: int) -> bool:
    return _rpc._health_ok(target, python_path, port, hooks=_ssh_hooks())


def agent_call(
    target: dict[str, Any],
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: int = AGENT_TIMEOUT,
) -> dict[str, Any]:
    """经 ssh 调远端 agent 的 HTTP 接口。

    agent 只绑 127.0.0.1，控制面不开隧道：一条远端命令把请求打过去。
    远端不一定有 curl，用它自己的 python + urllib。
    """
    req = _rpc.AgentRequest(method=method, path=path, payload=payload, timeout=timeout)
    return _rpc.send_agent_request(target, req, hooks=_ssh_hooks())


def _unit_mode(
    target: dict[str, Any], requested: str, current: dict[str, Any] | None = None
) -> str:
    return _rpc._unit_mode(target, requested, current, hooks=_ssh_hooks())


def _check_preflight_disk(target: dict[str, Any]) -> dict[str, Any]:
    return _rpc._check_preflight_disk(target, hooks=_ssh_hooks())


def _free_port(target: dict[str, Any], python_path: str) -> int:
    return _rpc._free_port(target, python_path, hooks=_ssh_hooks())


def _install_unit(target: dict[str, Any], python_path: str, port: int) -> None:
    _rpc._install_unit(target, python_path, port, hooks=_ssh_hooks())


def _resolve_python(target: dict[str, Any], requested: str | None) -> str:
    return _rpc._resolve_python(target, requested, hooks=_ssh_hooks())


def _cleanup_staging(target: dict[str, Any]) -> None:
    _rpc._cleanup_staging(target, hooks=_ssh_hooks())


def _wait_stopped(target: dict[str, Any], attempts: int = 20) -> None:
    _rpc._wait_stopped(target, attempts=attempts, hooks=_ssh_hooks())


def _backup_and_swap_agent(target: dict[str, Any], mode: str) -> None:
    _rpc._backup_and_swap_agent(target, mode, hooks=_ssh_hooks())


def _start_agent(target: dict[str, Any], python_path: str, mode: str, port: int) -> str:
    return _rpc._start_agent(target, python_path, mode, port, hooks=_ssh_hooks())


def _stop_new_agent(target: dict[str, Any], rb: _RollbackContext) -> bool:
    return _rpc._stop_new_agent(target, rb, hooks=_ssh_hooks())


def _restore_agent_files(target: dict[str, Any], rb: _RollbackContext) -> bool:
    return _rpc._restore_agent_files(target, rb, hooks=_ssh_hooks())


def _restart_previous_agent(target: dict[str, Any], previous: dict[str, Any]) -> bool:
    return _rpc._restart_previous_agent(target, previous, hooks=_ssh_hooks())


# ---------------------------------------------------------------------------
# 目标登记表（state/remotes.json）与主机指纹/免密引导编排
# ---------------------------------------------------------------------------


def _path(root: Path) -> Path:
    return root / STATE_DIR / REMOTES_FILE


def _read(root: Path) -> dict[str, dict[str, Any]]:
    path = _path(root)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        # 损坏的登记文件裸抛 JSONDecodeError 会在 API 层变成无定位的 500；
        # 这里折算成 FtwError，告诉人文件在哪、怎么修。
        raise FtwError(
            f"目标登记文件损坏：{STATE_DIR}/{REMOTES_FILE} 不是合法 JSON",
            code=EXIT_CONFIG,
            hint=(f"备份后修复或删除 {STATE_DIR}/{REMOTES_FILE}（内容形如 "
                  "{alias: {host, user, port, key}}），再重新登记目标"),
        ) from exc
    if not isinstance(data, dict):
        raise FtwError(
            f"目标登记文件损坏：{STATE_DIR}/{REMOTES_FILE} 顶层必须是对象",
            code=EXIT_CONFIG,
            hint=f"备份后修复或删除 {STATE_DIR}/{REMOTES_FILE}，再重新登记目标",
        )
    return data


def _write(root: Path, data: dict[str, dict[str, Any]]) -> None:
    """写远程目标登记文件：原子替换且权限收紧到 0600（AGENTS §2.1 #1）。"""
    fs.atomic_write_json(_path(root), data, mode=0o600)


def _save_fingerprint(root: Path, alias: str, fingerprint: str) -> None:
    """把确认过的指纹写进目标登记（PRD：指纹写进目标记录）。"""
    data = _read(root)
    record = dict(data[alias])
    record["fingerprint"] = fingerprint
    record["fingerprint_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    data[alias] = record
    _write(root, data)


def ensure_host_key(root: Path, alias: str, accept_new: bool = False) -> str:
    """首次连接要确认主机指纹；确认后钉住，之后指纹变了就拒（退出码 18）。

    未确认前绝不写入 ~/.ftflow/known_hosts；accept_new=True 时写入（换机时覆盖旧行）
    并更新 remotes.json。
    """
    record = get_remote(root, alias)
    host = str(record["host"])
    port = int(record["port"])
    recorded = str(record.get("fingerprint") or "")
    line = _host_key_line(host, port, _known_hosts_path())
    if recorded and line and not accept_new:
        actual = fingerprint_of(line)
        if not actual:
            # 公钥行读不懂就说读不懂，别报「指纹变了」把人引到错误的排查方向。
            raise FtwError(
                f"known_hosts 里 {alias} 的公钥行看不懂",
                code=EXIT_REMOTE_VERIFY,
                hint="删掉 ~/.ftflow/known_hosts 里这台机器的行，重新确认指纹",
            )
        if actual != recorded:
            raise FtwError(
                f"{HOST_KEY_MISMATCH_PREFIX}：{alias} 记录 {recorded}，现在是 {actual}",
                code=EXIT_REMOTE_VERIFY,
                hint="确认是同一台机器后重试；确认是换机器了，用 --accept-new-host-key 重录",
            )
        return recorded
    actual, captured_line = _capture_host_key_entry(record)
    if not actual or not captured_line:
        raise FtwError(
            f"拿不到 {alias} 的主机公钥",
            code=EXIT_REMOTE_VERIFY,
            hint="确认远端 sshd 在跑，或清掉旧的 known_hosts 记录再试",
        )
    if recorded:
        if actual != recorded:
            if not accept_new:
                raise FtwError(
                    f"{HOST_KEY_MISMATCH_PREFIX}：{alias} 记录 {recorded}，现在是 {actual}",
                    code=EXIT_REMOTE_VERIFY,
                    hint="确认是换机器了，用 --accept-new-host-key 重录指纹",
                )
            _pin_host_key_line(host, port, captured_line)
            _save_fingerprint(root, alias, actual)
            return actual
        # 登记里的指纹就是平台自己的信任锚：known_hosts 被清过时补写已确认的公钥行。
        if line != captured_line:
            _pin_host_key_line(host, port, captured_line)
        return recorded
    if not accept_new:
        raise FtwError(
            f"{HOST_KEY_CONFIRM_PREFIX}：{alias} = {actual}",
            code=EXIT_REMOTE_VERIFY,
            hint="核对无误后加 --accept-new-host-key 重试；确认后指纹钉住，之后变了就拒",
        )
    _pin_host_key_line(host, port, captured_line)
    _save_fingerprint(root, alias, actual)
    return actual


def add_remote(
    root: Path,
    alias: str,
    host: str,
    user: str = DEFAULT_USER,
    port: int = DEFAULT_PORT,
    key: str | None = None,
) -> dict[str, Any]:
    if not host:
        raise FtwError("host 不能为空", hint="ftflow target add <alias> --host <host>")
    if not _is_plain_int(port) or not MIN_PORT <= port <= MAX_PORT:
        raise FtwError(f"端口非法：{port}", code=EXIT_CONFIG, hint="端口范围 1–65535")
    _validate_remote_fields(host, user, key or None)
    data = _read(root)
    if alias in data:
        raise FtwError(f"远程目标已存在：{alias}", hint="先 ftflow target remove，或换个别名")
    record = {"host": host, "user": user, "port": port,
              "key": str(Path(key).expanduser()) if key else None,
              "added_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    data[alias] = record
    _write(root, data)
    return record


def list_remotes(root: Path) -> dict[str, dict[str, Any]]:
    return _read(root)


def get_remote(root: Path, alias: str) -> dict[str, Any]:
    data = _read(root)
    if alias not in data:
        raise RemoteNotFound(alias)
    return data[alias]


def remove_remote(root: Path, alias: str) -> None:
    data = _read(root)
    if alias not in data:
        raise RemoteNotFound(alias)
    del data[alias]
    _write(root, data)


def run_ssh(
    root: Path, alias: str, script: str, *, timeout: int = PROBE_TIMEOUT
) -> subprocess.CompletedProcess[str]:
    """公共 SSH 执行入口：供跨模块（orchestrate / hardware）复用统一 ssh 通道。"""
    target = get_remote(root, alias)
    return _run(ssh_argv(target, script), timeout=timeout)


def bootstrap_public_key(
    root: Path, alias: str, password: str, *, accept_new_host_key: bool = False
) -> dict[str, Any]:
    """一次性密码引导：先钉指纹、生成平台密钥、PTY 注入、验证免密通过后再落盘 key。"""
    try:
        if not password or "\r" in password or "\n" in password or "\x00" in password:
            raise FtwError("密码不能为空且不能包含换行或空字符", code=EXIT_CONFIG)
        fingerprint = ensure_host_key(root, alias, accept_new=accept_new_host_key)
        priv_path, pub_path = _ensure_platform_keypair()
        raw_pub = pub_path.read_text(encoding="utf-8")
        pubkey = raw_pub[:-1] if raw_pub.endswith("\n") else raw_pub
        _validate_pubkey(pubkey)
        target = get_remote(root, alias)
        _inject_pubkey_via_pty(target, pubkey, password)
        _verify_pubkey_login(target, priv_path, password)
        data = _read(root)
        record = dict(data[alias])
        record["key"] = str(priv_path)
        data[alias] = record
        _write(root, data)
        return {"alias": alias, "bootstrapped": True, "fingerprint": fingerprint}
    finally:
        # Python str 不可变，无法原地覆写内存；退出作用域前主动解除引用。
        del password


def probe(root: Path, alias: str, *, with_hardware: bool = False) -> dict[str, Any]:
    """一次 ssh 往返拿到内核、Python、GPU 工具、容器引擎、磁盘与 agent 目录是否存在。"""
    target = get_remote(root, alias)
    completed = _run(ssh_argv(target, PROBE_SCRIPT))
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "").strip().splitlines()
        detail = message[-1] if message else f"exit={completed.returncode}"
        code = _failure_code(detail)
        raise FtwError(
            _failure_message(str(target["host"]), detail, code),
            code=code,
            hint=_failure_hint(code),
        )
    parsed = _parse_probe_output(completed.stdout)
    hw_summary = _probe_hardware(root, alias) if with_hardware else None
    return {
        "alias": alias,
        "host": target["host"],
        **parsed,
        "hardware": hw_summary,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def probe_environment(root: Path, alias: str) -> runtime_plan.TargetEnvironment:
    """单次 SSH 往返采集远端目标完整运行环境快照，供动态运行规划使用。"""
    target = get_remote(root, alias)
    completed = _run(ssh_argv(target, ENV_PROBE_SCRIPT), timeout=ENV_PROBE_TIMEOUT)
    if completed.returncode != 0:
        raw = (completed.stderr or "").strip() or (completed.stdout or "").strip()
        lines = raw.splitlines()
        detail = lines[-1] if lines else f"exit={completed.returncode}"
        code = _failure_code(raw)
        raise FtwError(
            _failure_message(str(target["host"]), detail, code),
            code=code,
            hint=_failure_hint(code),
        )
    return _parse_env_probe(completed.stdout)


# ---------------------------------------------------------------------------
# M5：agent 部署、原子切换、回滚与状态探活
# ---------------------------------------------------------------------------


def _stage_and_verify_agent(target: dict[str, Any], python_path: str) -> None:
    _remote_call(
        target,
        f'rm -rf "{AGENT_ROOT}/src.new" && mkdir -p "{AGENT_ROOT}/src.new" "{AGENT_ROOT}/bin"',
        timeout=START_TIMEOUT,
    )
    package = _package_dir(Path.cwd())
    with tempfile.TemporaryDirectory(prefix="ftflow-agent-stage-") as tmp_dir:
        staged = _stage_minimal_package(Path(tmp_dir), package)
        completed = _run(
            scp_argv(target, staged, f"{AGENT_DIR_SFTP}/src.new/"), timeout=INSTALL_TIMEOUT
        )
    if completed.returncode != 0:
        _cleanup_staging(target)
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        code = _failure_code(detail[-1] if detail else "scp 失败")
        raise FtwError(
            f"拷贝 agent 失败：{detail[-1] if detail else 'scp 失败'}",
            code=code,
            hint=_failure_hint(code),
        )
    script = launcher_script(python_path)
    version_cmd = (
        f'PYTHONPATH="{AGENT_ROOT}/src.new" {shlex.quote(python_path)} '
        f'-m ftflow.deploy.remote_agent --state "{AGENT_ROOT}" --version'
    )
    try:
        _remote_call(
            target,
            f"printf '%s' {shlex.quote(script)} > \"{AGENT_LAUNCHER}.new\" "
            f'&& chmod 700 "{AGENT_LAUNCHER}.new"',
            timeout=START_TIMEOUT,
        )
        handshake = _parse_json(_remote_call(target, version_cmd).stdout, "版本握手")
    except FtwError:
        _cleanup_staging(target)
        raise
    if handshake.get("version") != ftflow.__version__:
        _cleanup_staging(target)
        raise FtwError(
            f"agent 版本不匹配：远端 {handshake.get('version')}，控制面 {ftflow.__version__}",
            code=EXIT_REMOTE_VERIFY,
            hint="用同版本的 ftflow 重新 deploy；不要跨版本混用协议",
        )


def _stop_agent(target: dict[str, Any], current: dict[str, Any]) -> None:
    if not current.get("running"):
        return
    if current.get("unit") == "systemd":
        _remote_call(
            target, f"systemctl --user stop {UNIT_NAME} 2>/dev/null || true", timeout=START_TIMEOUT
        )
    else:
        pid = _parse_positive_pid(current.get("pid"))
        if pid is None:
            raise FtwError(
                f"agent pid 非法：{current.get('pid')!r}",
                code=EXIT_REMOTE_VERIFY,
                hint="检查远端 ~/.ftflow/agent/agent.json 中的 pid 字段",
            )
        _remote_call(target, f"kill {pid} 2>/dev/null || true", timeout=START_TIMEOUT)
    _wait_stopped(target)


def _rollback_deploy(target: dict[str, Any], rb: _RollbackContext) -> bool:
    stopped_ok = _stop_new_agent(target, rb)
    restored_ok = _restore_agent_files(target, rb)
    restarted_ok = _restart_previous_agent(target, rb.previous)
    return stopped_ok and restored_ok and restarted_ok


def _swap_and_start_with_rollback(
    target: dict[str, Any], python_path: str, port: int, rb: _RollbackContext
) -> tuple[dict[str, Any], str]:
    try:
        rb.swapped = True
        _backup_and_swap_agent(target, rb.mode)
        if rb.mode == "systemd":
            rb.unit_written = True
        pid = _start_agent(target, python_path, rb.mode, port)
        rb.new_pid = pid
        if not (pid.isascii() and pid.isdigit() and int(pid) > 0):
            raise FtwError(
                "agent 启动失败：没有拿到 pid",
                code=EXIT_REMOTE_UNREACHABLE,
                hint=f"看远端 {AGENT_ROOT}/agent.log 或 systemctl --user status {UNIT_NAME}",
            )
        return _wait_ready(target, python_path), pid
    except FtwError as exc:
        rolled_back = _rollback_deploy(target, rb)
        suffix = "（已回滚至旧版本）" if rolled_back else "（回滚命令部分失败，请检查远端）"
        raise FtwError(f"{exc.message}{suffix}", code=exc.code, hint=exc.hint) from exc


def _is_unchanged_deploy(current: dict[str, Any], mode: str, opts: DeployOptions) -> bool:
    # 代码指纹也要对上：版本号在开发周期里一直不变，只比版本号发现不了漂移。
    return bool(
        current["running"]
        and current["version"] == ftflow.__version__
        and not opts.force
        and (current.get("unit") or "nohup") == mode
        and current.get("build") == local_build()
    )


def deploy(
    root: Path,
    alias: str,
    options: DeployOptions | None = None,
    **legacy_kwargs: Any,
) -> dict[str, Any]:
    """装 agent 并自启；先暂存校验再原子切换，启动失败自动回滚。"""
    opts = _resolve_deploy_options(options, legacy_kwargs)
    ensure_host_key(root, alias, accept_new=False)
    target = get_remote(root, alias)
    preflight = _check_preflight_disk(target)
    python_path = _resolve_python(target, opts.python)
    # fail-closed：status() 抛 13/18 时绝不盲目覆盖部署。
    current = status(root, alias)
    mode = _unit_mode(target, opts.unit, current)
    current_unit = current.get("unit") or "nohup"
    if _is_unchanged_deploy(current, mode, opts):
        _save_deploy(
            root, alias,
            _DeployState(python_path, current["port"], "ready", current_unit,
                         str(current.get("build") or local_build())),
        )
        return {
            "alias": alias, "status": "ready", "action": "unchanged",
            "unit": current_unit, "python": python_path,
            "port": current["port"], "preflight": preflight,
        }
    running_jobs = int(current.get("running_jobs") or 0)
    if running_jobs > 0 and not opts.confirm_with_running_jobs:
        raise RunningJobsError(alias, running_jobs)
    port = _free_port(target, python_path) if mode == "systemd" and opts.port == 0 else opts.port
    _stage_and_verify_agent(target, python_path)
    _stop_agent(target, current)
    rb = _RollbackContext(mode=mode, previous=current)
    ready, pid = _swap_and_start_with_rollback(target, python_path, port, rb)
    _save_deploy(
        root, alias,
        _DeployState(python_path, int(ready["port"]), "ready", mode,
                     str(ready.get("build") or local_build())),
    )
    return {
        "alias": alias, "status": "ready", "action": "started", "pid": int(pid),
        "unit": mode, "python": python_path, "port": int(ready["port"]), "preflight": preflight,
    }


@dataclass(frozen=True)
class _DeployState:
    python_path: str
    agent_port: int
    state: str
    unit: str = "nohup"
    build: str = ""


def _save_deploy(root: Path, alias: str, info: _DeployState) -> None:
    """`port` 是 SSH 端口，`agent_port` 才是 agent 监听端口：两者不能互相覆盖。"""
    data = _read(root)
    record = dict(data[alias])
    record.update({
        "python": info.python_path,
        "agent_port": info.agent_port,
        "unit": info.unit,
        "version": ftflow.__version__,
        "build": info.build or local_build(),
        "status": info.state,
        "deployed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    data[alias] = record
    _write(root, data)


def _wait_ready(target: dict[str, Any], python_path: str, attempts: int = 40) -> dict[str, Any]:
    """轮询 --status，再打一次 /health；两个都过才算 ready。"""
    last: dict[str, Any] = {}
    for _ in range(attempts):
        completed = _run(ssh_argv(target, f"{AGENT_LAUNCHER} --status"))
        if completed.returncode == 0:
            try:
                last = json.loads(completed.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                last = {}
            if last.get("running") and last.get("port"):
                if _health_ok(target, python_path, int(last["port"])):
                    return last
        time.sleep(0.25)
    raise FtwError("agent 没有就绪", code=EXIT_REMOTE_UNREACHABLE,
                   hint=f"看远端 agent.log；最后一次状态：{json.dumps(last, ensure_ascii=False)}")


def _attach_status_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """在 status() 三条返回路径统一补齐 local_build / drift / running_jobs。"""
    current_build = local_build()
    running = bool(payload.get("running"))
    payload["local_build"] = current_build
    payload["drift"] = bool(running and payload.get("build") != current_build)
    payload["running_jobs"] = int(payload.get("running_jobs") or 0) if running else 0
    return payload


def _clean_systemctl_state(active: subprocess.CompletedProcess[str]) -> str:
    """清洗 systemctl --user is-active 输出，过滤 setlocale/LC_ALL 噪声。"""
    out = (active.stdout or "").strip()
    if out:
        return out
    lines = [
        line.strip()
        for line in (active.stderr or "").splitlines()
        if line.strip()
        and "setlocale:" not in line
        and "LC_ALL: cannot change locale" not in line
    ]
    return lines[-1] if lines else "inactive"


def status(root: Path, alias: str) -> dict[str, Any]:
    """远端 agent 的运行状态；连不上时按 PRD 退 13，不假装「没在跑」。"""
    ensure_host_key(root, alias, accept_new=False)
    target = get_remote(root, alias)
    # 单元归谁管要问 systemd 本人：登记里可能压根没写 unit，
    # 照登记判断会把 systemd 管的 agent 误当成 nohup 杀掉再降级。
    active = _run(ssh_argv(target, f"systemctl --user is-active {UNIT_NAME}"))
    raw_state = (active.stdout or "").strip()
    systemd_managed = raw_state == "active"
    if target.get("unit") == "systemd" and not systemd_managed:
        return _attach_status_fields(
            {
                "alias": alias, "running": False, "installed": True, "pid": 0,
                "port": target.get("agent_port", 0), "version": target.get("version"),
                "unit": "systemd", "state": _clean_systemctl_state(active),
            }
        )
    completed = _run(ssh_argv(target, f"{AGENT_LAUNCHER} --status"))
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"exit={completed.returncode}"
        if completed.returncode == 127 or "No such file" in message or "not found" in message:
            return _attach_status_fields(
                {
                    "alias": alias, "running": False, "installed": False, "pid": 0,
                    "port": 0, "version": None,
                }
            )
        code = _failure_code(message)
        raise FtwError(f"查询 agent 状态失败：{message}", code=code, hint=_failure_hint(code))
    payload = _parse_json(completed.stdout, "状态查询")
    payload["alias"] = alias
    payload["unit"] = "systemd" if systemd_managed else "nohup"
    payload["state"] = (
        raw_state if systemd_managed else ("running" if payload.get("running") else "stopped")
    )
    return _attach_status_fields(payload)


# ---------------------------------------------------------------------------
# 任务派发与控制
# ---------------------------------------------------------------------------


def dispatch_job(target: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """派一个任务给远端 agent；进程在远端起，平台不持有它。"""
    return agent_call(target, "POST", "/jobs", spec)


def job_status(target: dict[str, Any], job_id: str) -> dict[str, Any]:
    return agent_call(target, "GET", f"/jobs/{job_id}")


def job_log(target: dict[str, Any], job_id: str, tail: int = 200_000) -> str:
    return str(agent_call(target, "GET", f"/jobs/{job_id}/log?tail={tail}").get("log") or "")


def job_telemetry(
    target: dict[str, Any],
    job_id: str,
    *,
    log_offset: int = 0,
    vram_offset: int = 0,
    max_bytes: int = LOG_TAIL_LIMIT,
) -> dict[str, Any]:
    """按字节偏移增量拉取远端任务状态、日志与显存采样。"""
    if not JOB_ID_RE.fullmatch(job_id) or job_id in {".", ".."}:
        raise FtwError(
            f"任务 id 非法：{job_id}",
            code=EXIT_CONFIG,
            hint="任务 id 由平台生成，不接受外部拼接",
        )
    if (
        not _is_plain_int(log_offset)
        or not _is_plain_int(vram_offset)
        or log_offset < 0
        or vram_offset < 0
    ):
        raise FtwError(
            "遥测偏移量必须为非负整数",
            code=EXIT_CONFIG,
            hint="log_offset 与 vram_offset 必须 >= 0",
        )
    if not _is_plain_int(max_bytes):
        raise FtwError(
            "max_bytes 必须为整数",
            code=EXIT_CONFIG,
            hint="max_bytes 必须为整数",
        )
    clamped_max = max(1, min(max_bytes, LOG_TAIL_LIMIT))
    path = (
        f"/jobs/{job_id}/telemetry"
        f"?log_offset={log_offset}&vram_offset={vram_offset}&max_bytes={clamped_max}"
    )
    return agent_call(target, "GET", path)


def job_manifest(target: dict[str, Any], job_id: str) -> list[dict[str, Any]]:
    files = agent_call(target, "GET", f"/jobs/{job_id}/manifest").get("files")
    return list(files) if isinstance(files, list) else []


def stop_remote_job(target: dict[str, Any], job_id: str) -> dict[str, Any]:
    return agent_call(target, "POST", f"/jobs/{job_id}/stop")


# ---------------------------------------------------------------------------
# core.hardware 与 core.doctor 回调注册
# ---------------------------------------------------------------------------


def _hardware_remote_runner(root: Path, alias: str, script: str) -> str:
    """供 core.hardware 使用的远端探测执行器：经公共 run_ssh 通道执行。"""
    completed = run_ssh(root, alias, script)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"exit={completed.returncode}"
        raise FtwError(
            f"远端硬件探测失败：{alias}：{message}",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="先 ftflow target test <alias> 确认连通",
        )
    return completed.stdout


def _doctor_host_key_check(root: Path, alias: str) -> tuple[doctor.DoctorCheck, bool]:
    try:
        fingerprint = ensure_host_key(root, alias, accept_new=False)
    except RemoteNotFound:
        return (
            doctor.DoctorCheck(
                "remote_target",
                False,
                "error",
                f"远程目标未登记：{alias}",
                fix_cmd=f"ftflow target add {alias} --host <host>",
            ),
            False,
        )
    except FtwError as exc:
        check_id = "remote_host_key" if exc.code == EXIT_FINGERPRINT else "remote_ssh"
        fix = (
            f"ftflow target test {alias} --accept-new-host-key"
            if exc.code == EXIT_FINGERPRINT
            else f"ftflow target test {alias}"
        )
        return doctor.DoctorCheck(check_id, False, "error", exc.message, fix_cmd=fix), False
    return (
        doctor.DoctorCheck(
            "remote_host_key",
            True,
            "info",
            f"远端 {alias} 主机指纹已钉住（{fingerprint or 'ok'}）",
        ),
        True,
    )


def _doctor_probe_checks(root: Path, alias: str) -> tuple[list[doctor.DoctorCheck], bool]:
    try:
        info = probe(root, alias)
    except FtwError as exc:
        return (
            [
                doctor.DoctorCheck(
                    "remote_ssh",
                    False,
                    "error",
                    exc.message,
                    fix_cmd=f"ftflow target test {alias}",
                )
            ],
            False,
        )
    ssh_check = doctor.DoctorCheck(
        "remote_ssh",
        True,
        "info",
        f"SSH 连通：{info['host']}（{info['system']}，{info['python']}）",
    )
    if info.get("gpu"):
        gpu_check = doctor.DoctorCheck(
            "remote_gpu", True, "info", f"远端 GPU 工具可用：{info['gpu']}"
        )
    else:
        gpu_check = doctor.DoctorCheck(
            "remote_gpu",
            False,
            "warn",
            f"远端 {alias} 未检测到 nvidia-smi",
            fix_cmd="检查远端机 NVIDIA 驱动",
        )
    return [ssh_check, gpu_check], True


def _doctor_agent_check(root: Path, alias: str) -> doctor.DoctorCheck:
    fix = f"ftflow target deploy {alias}"
    try:
        st = status(root, alias)
    except FtwError as exc:
        return doctor.DoctorCheck("remote_agent", False, "warn", exc.message, fix_cmd=fix)
    if not st.get("installed", True):
        return doctor.DoctorCheck(
            "remote_agent", False, "warn", f"远端 {alias} 尚未安装 agent", fix_cmd=fix
        )
    if st.get("running"):
        ver = st.get("version") or "未知"
        detail = f"远端 agent 运行中（pid={st.get('pid')}, port={st.get('port')}, version={ver}）"
        return doctor.DoctorCheck("remote_agent", True, "info", detail)
    return doctor.DoctorCheck(
        "remote_agent", False, "warn", f"远端 {alias} agent 未运行", fix_cmd=fix
    )


def doctor_remote_checker(root: Path, alias: str) -> list[doctor.DoctorCheck]:
    """供 core.doctor 使用的远端体检回调：连通、主机指纹、GPU 与 agent 版本。"""
    host_check, ok = _doctor_host_key_check(root, alias)
    if not ok:
        return [host_check]
    probe_checks, ok = _doctor_probe_checks(root, alias)
    checks = [host_check, *probe_checks]
    if not ok:
        return checks
    checks.append(_doctor_agent_check(root, alias))
    return checks


hardware.register_remote_runner(_hardware_remote_runner)
