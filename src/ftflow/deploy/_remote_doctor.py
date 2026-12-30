"""远端任务 RPC/遥测、硬件探测执行器与 doctor 体检检查（从 remote.py 拆分）。

零反向依赖 remote.py、零 supervisor/agent 导入；通过冻结 RemoteDoctorHooks 接收
动态回调，保证 remote.py 上的 monkeypatch 在每次调用时即时生效。
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftflow.core import doctor
from ftflow.core.errors import EXIT_CONFIG, EXIT_FINGERPRINT, FtwError
from ftflow.deploy._remote_probe import JOB_ID_RE
from ftflow.deploy._remote_ssh import EXIT_REMOTE_UNREACHABLE, RemoteNotFound, _is_plain_int
from ftflow.deploy.remote_agent import LOG_TAIL_LIMIT


@dataclass(frozen=True)
class RemoteDoctorHooks:
    """由 remote.py 动态装配的回调集合，支持 monkeypatch 透传且零循环依赖。"""

    run_ssh: Callable[[Path, str, str], subprocess.CompletedProcess[str]]
    ensure_host_key: Callable[..., str]
    probe: Callable[[Path, str], dict[str, Any]]
    status: Callable[[Path, str], dict[str, Any]]
    agent_call: Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class RemoteStatusHooks:
    """status/_wait_ready 动态回调集合，确保 remote.py 上的 monkeypatch 即时生效。"""

    ensure_host_key: Callable[..., str]
    get_remote: Callable[[Path, str], dict[str, Any]]
    run: Callable[[list[str]], subprocess.CompletedProcess[str]]
    ssh_argv: Callable[[dict[str, Any], str], list[str]]
    attach_status_fields: Callable[[dict[str, Any]], dict[str, Any]]
    clean_systemctl_state: Callable[[subprocess.CompletedProcess[str]], str]
    failure_code: Callable[[str], int]
    failure_hint: Callable[[int], str]
    parse_json: Callable[[str, str], dict[str, Any]]
    health_ok: Callable[[dict[str, Any], str, int], bool]
    unit_name: str
    agent_launcher: str


def _attach_status_fields(
    payload: dict[str, Any], *, local_build_fn: Callable[[], str]
) -> dict[str, Any]:
    """在 status() 三条返回路径统一补齐 local_build / drift / running_jobs。"""
    current_build = local_build_fn()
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


def dispatch_job(
    target: dict[str, Any],
    spec: dict[str, Any],
    *,
    agent_call_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """派一个任务给远端 agent；进程在远端起，平台不持有它。"""
    return agent_call_fn(target, "POST", "/jobs", spec)


def job_status(
    target: dict[str, Any],
    job_id: str,
    *,
    agent_call_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    return agent_call_fn(target, "GET", f"/jobs/{job_id}")


def job_log(
    target: dict[str, Any],
    job_id: str,
    tail: int = 200_000,
    *,
    agent_call_fn: Callable[..., dict[str, Any]],
) -> str:
    return str(agent_call_fn(target, "GET", f"/jobs/{job_id}/log?tail={tail}").get("log") or "")


def job_telemetry(
    target: dict[str, Any],
    job_id: str,
    *,
    log_offset: int = 0,
    vram_offset: int = 0,
    max_bytes: int = LOG_TAIL_LIMIT,
    agent_call_fn: Callable[..., dict[str, Any]],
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
    return agent_call_fn(target, "GET", path)


def job_manifest(
    target: dict[str, Any],
    job_id: str,
    *,
    agent_call_fn: Callable[..., dict[str, Any]],
) -> list[dict[str, Any]]:
    files = agent_call_fn(target, "GET", f"/jobs/{job_id}/manifest").get("files")
    return list(files) if isinstance(files, list) else []


def stop_remote_job(
    target: dict[str, Any],
    job_id: str,
    *,
    agent_call_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    return agent_call_fn(target, "POST", f"/jobs/{job_id}/stop")


def _hardware_remote_runner(
    root: Path, alias: str, script: str, *, hooks: RemoteDoctorHooks
) -> str:
    """供 core.hardware 使用的远端探测执行器：经公共 run_ssh 通道执行。"""
    completed = hooks.run_ssh(root, alias, script)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"exit={completed.returncode}"
        raise FtwError(
            f"远端硬件探测失败：{alias}：{message}",
            code=EXIT_REMOTE_UNREACHABLE,
            hint="先 ftflow target test <alias> 确认连通",
        )
    return completed.stdout


def _doctor_host_key_check(
    root: Path, alias: str, *, hooks: RemoteDoctorHooks
) -> tuple[doctor.DoctorCheck, bool]:
    try:
        fingerprint = hooks.ensure_host_key(root, alias, accept_new=False)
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


def _doctor_probe_checks(
    root: Path, alias: str, *, hooks: RemoteDoctorHooks
) -> tuple[list[doctor.DoctorCheck], bool]:
    try:
        info = hooks.probe(root, alias)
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


def _doctor_agent_check(
    root: Path, alias: str, *, hooks: RemoteDoctorHooks
) -> doctor.DoctorCheck:
    fix = f"ftflow target deploy {alias}"
    try:
        st = hooks.status(root, alias)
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


def doctor_remote_checker(
    root: Path, alias: str, *, hooks: RemoteDoctorHooks
) -> list[doctor.DoctorCheck]:
    """供 core.doctor 使用的远端体检回调：连通、主机指纹、GPU 与 agent 版本。"""
    host_check, ok = _doctor_host_key_check(root, alias, hooks=hooks)
    if not ok:
        return [host_check]
    probe_checks, ok = _doctor_probe_checks(root, alias, hooks=hooks)
    checks = [host_check, *probe_checks]
    if not ok:
        return checks
    checks.append(_doctor_agent_check(root, alias, hooks=hooks))
    return checks


def remote_wait_ready(
    target: dict[str, Any],
    python_path: str,
    attempts: int = 40,
    *,
    hooks: RemoteStatusHooks,
) -> dict[str, Any]:
    """轮询 --status，再打一次 /health；两个都过才算 ready。"""
    last: dict[str, Any] = {}
    for _ in range(attempts):
        completed = hooks.run(hooks.ssh_argv(target, f"{hooks.agent_launcher} --status"))
        if completed.returncode == 0:
            try:
                last = json.loads(completed.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                last = {}
            if last.get("running") and last.get("port"):
                if hooks.health_ok(target, python_path, int(last["port"])):
                    return last
        time.sleep(0.25)
    raise FtwError(
        "agent 没有就绪",
        code=EXIT_REMOTE_UNREACHABLE,
        hint=f"看远端 agent.log；最后一次状态：{json.dumps(last, ensure_ascii=False)}",
    )


def remote_status(
    root: Path, alias: str, *, hooks: RemoteStatusHooks
) -> dict[str, Any]:
    """远端 agent 的运行状态；连不上时按 PRD 退 13，不假装「没在跑」。"""
    hooks.ensure_host_key(root, alias, accept_new=False)
    target = hooks.get_remote(root, alias)
    # 单元归谁管要问 systemd 本人：登记里可能压根没写 unit，
    # 照登记判断会把 systemd 管的 agent 误当成 nohup 杀掉再降级。
    active = hooks.run(hooks.ssh_argv(target, f"systemctl --user is-active {hooks.unit_name}"))
    raw_state = (active.stdout or "").strip()
    systemd_managed = raw_state == "active"
    if target.get("unit") == "systemd" and not systemd_managed:
        return hooks.attach_status_fields(
            {
                "alias": alias, "running": False, "installed": True, "pid": 0,
                "port": target.get("agent_port", 0), "version": target.get("version"),
                "unit": "systemd", "state": hooks.clean_systemctl_state(active),
            }
        )
    completed = hooks.run(hooks.ssh_argv(target, f"{hooks.agent_launcher} --status"))
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"exit={completed.returncode}"
        if completed.returncode == 127 or "No such file" in message or "not found" in message:
            return hooks.attach_status_fields(
                {
                    "alias": alias, "running": False, "installed": False, "pid": 0,
                    "port": 0, "version": None,
                }
            )
        code = hooks.failure_code(message)
        raise FtwError(f"查询 agent 状态失败：{message}", code=code, hint=hooks.failure_hint(code))
    payload = hooks.parse_json(completed.stdout, "状态查询")
    payload["alias"] = alias
    payload["unit"] = "systemd" if systemd_managed else "nohup"
    payload["state"] = (
        raw_state if systemd_managed else ("running" if payload.get("running") else "stopped")
    )
    return hooks.attach_status_fields(payload)
