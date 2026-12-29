"""REQ-UX-004 环境体检只读性与 doctor --fix 审批门 / R1/R7 保护单测（ADR-0023 §3）。"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from ftflow.core import doctor, jobs, models, settings
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONCURRENT, FtwError
from ftflow.core.paths import WORKSPACE_CACHE_DIR
from ftflow.core.workspace import init_workspace


def _snapshot_tree(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


def _make_workspace_missing_dirs(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    shutil.rmtree(root / "state")
    shutil.rmtree(root / WORKSPACE_CACHE_DIR)
    assert not (root / WORKSPACE_CACHE_DIR).exists()
    assert not (root / "agent" / "audit").exists()
    return root


def test_req_ux_004_run_checks_is_strictly_readonly(tmp_path: Path) -> None:
    """REQ-UX-004：L1 只读体检绝不创建任何缺失目录或文件，覆盖全部核心维度。"""
    root = _make_workspace_missing_dirs(tmp_path)
    before = _snapshot_tree(root)

    checks = doctor.run_checks(root)

    assert _snapshot_tree(root) == before
    by_id = {check.id: check for check in checks}
    expected_ids = {
        "python_version",
        "tool_uv",
        "tool_git",
        "workspace_ready",
        "container_runtime",
        "hardware_accelerator",
        "train_engine",
        "model_cache",
    }
    assert expected_ids.issubset(by_id.keys())
    assert by_id["workspace_ready"].ok is False
    assert by_id["workspace_ready"].auto_fixable is True
    assert not (root / "state").exists()
    assert not (root / WORKSPACE_CACHE_DIR).exists()


def test_req_ux_004_remote_target_checker_callback_and_unregistered_error(tmp_path: Path) -> None:
    """远端目标检查走回调注册表，不反向 import deploy；未注册时返回 error 项。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    doctor.register_remote_checker(None)

    unregistered = doctor.run_checks(root, target="gpu1")
    remote_item = next(item for item in unregistered if item.id == "remote_target")
    assert remote_item.ok is False
    assert remote_item.severity == "error"

    try:
        doctor.register_remote_checker(
            lambda ws, alias: [
                doctor.DoctorCheck(
                    id="remote_target",
                    ok=True,
                    severity="info",
                    detail=f"{alias} ok at {ws.name}",
                )
            ]
        )
        registered = doctor.run_checks(root, target="gpu1")
        remote_ok = next(item for item in registered if item.id == "remote_target")
        assert remote_ok.ok is True
        assert "gpu1" in remote_ok.detail
    finally:
        doctor.register_remote_checker(None)

    # 显式 remote_check_fn 也可直接注入
    direct = doctor.run_checks(
        root,
        target="gpu2",
        remote_check_fn=lambda _ws, alias: [
            doctor.DoctorCheck(id="remote_ssh", ok=True, severity="info", detail=alias)
        ],
    )
    assert any(item.id == "remote_ssh" and item.ok for item in direct)


def test_req_ux_004_apply_fixes_blocks_when_job_running_exits_17(tmp_path: Path) -> None:
    """REQ-UX-004（R1/R7）：存在 running 任务时 apply_fixes(..., yes=True) 退码 17 且零改动。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    # 故意缺 cache/ 和 agent/audit/ 使其存在可修复项
    shutil.rmtree(root / WORKSPACE_CACHE_DIR)
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.sft", "train", f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)

    checks = doctor.run_checks(root)
    assert any(c.id == "workspace_ready" and not c.ok for c in checks)
    before = _snapshot_tree(root)

    with pytest.raises(FtwError) as caught:
        doctor.apply_fixes(root, checks, options=doctor.FixOptions(yes=True))

    assert caught.value.code == EXIT_CONCURRENT
    assert _snapshot_tree(root) == before
    assert not (root / WORKSPACE_CACHE_DIR).exists()
    assert not (root / "agent" / "audit" / "doctor.jsonl").exists()


def test_req_ux_004_apply_fixes_requires_yes_approval_exits_6(tmp_path: Path) -> None:
    """REQ-UX-004（R4）：未传 yes=True 时拒绝执行修复并退码 6，保持零改动。"""
    root = _make_workspace_missing_dirs(tmp_path)
    checks = doctor.run_checks(root)
    before = _snapshot_tree(root)

    with pytest.raises(FtwError) as caught:
        doctor.apply_fixes(root, checks, options=doctor.FixOptions(yes=False))

    assert caught.value.code == EXIT_APPROVAL
    assert _snapshot_tree(root) == before
    assert not (root / "state").exists()
    assert not (root / "agent" / "audit" / "doctor.jsonl").exists()


def test_req_ux_004_apply_fixes_repairs_dirs_writes_audit_and_turns_green(tmp_path: Path) -> None:
    """REQ-UX-004：yes=True 补建缺失目录并修权限，写 doctor.jsonl 审计，复查项转绿。"""
    root = _make_workspace_missing_dirs(tmp_path)
    # 顺便测试目录权限修复：把 projects/ 设为只读
    projects_dir = root / "projects"
    os.chmod(projects_dir, 0o555)
    try:
        checks = doctor.run_checks(root)
        before_ws = next(c for c in checks if c.id == "workspace_ready")
        assert before_ws.ok is False

        result = doctor.apply_fixes(
            root, checks, options=doctor.FixOptions(yes=True, actor="rs")
        )

        assert result["ok"] is True
        assert (root / "state").is_dir()
        assert (root / WORKSPACE_CACHE_DIR).is_dir()
        assert (root / "agent" / "audit").is_dir()
        assert os.access(projects_dir, os.W_OK | os.X_OK)

        audit_file = root / "agent" / "audit" / "doctor.jsonl"
        assert audit_file.is_file()
        records = [
            json.loads(line)
            for line in audit_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(records) >= 3
        for rec in records:
            assert rec["actor"] == "rs"
            assert rec["approved_by"] == "rs:--yes"
            assert rec["check_id"] in doctor.AUTO_FIX_CHECK_IDS
            assert rec["action"] in {"mkdir", "chmod"}
            assert rec["exit_code"] == 0
            assert rec["at"]

        after_ws = next(item for item in result["after"] if item["id"] == "workspace_ready")
        assert after_ws["ok"] is True
    finally:
        if projects_dir.exists():
            os.chmod(projects_dir, 0o755)


def test_plan_fixes_enforces_strict_whitelist(tmp_path: Path) -> None:
    """plan_fixes 仅接受白名单内检查项，绝不触碰系统 Python / 驱动 / 远端项。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    synthetic_non_whitelist = [
        doctor.DoctorCheck("python_version", False, "error", "old python", auto_fixable=True),
        doctor.DoctorCheck("hardware_accelerator", False, "error", "no cuda", auto_fixable=True),
        doctor.DoctorCheck("remote_target", False, "error", "bad key", auto_fixable=True),
        doctor.DoctorCheck("train_engine", False, "warn", "missing", auto_fixable=True),
    ]
    assert doctor.plan_fixes(root, synthetic_non_whitelist) == []


def test_model_cache_not_autofixable_outside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非工作区目录缺少 model_cache 时标记不可自动修复并提示 ftflow init。"""
    empty = tmp_path / "not-a-ws"
    empty.mkdir()
    monkeypatch.setattr(
        doctor.shutil,
        "which",
        lambda name: "/usr/bin/modelscope" if name == "modelscope" else None,
    )
    monkeypatch.delenv(models.MODELSCOPE_CACHE_ENV, raising=False)
    checks = doctor.run_checks(empty)
    cache_check = next(c for c in checks if c.id == "model_cache")
    assert cache_check.ok is False
    assert cache_check.auto_fixable is False
    assert cache_check.fix_cmd == "ftflow init"
    assert WORKSPACE_CACHE_DIR == "cache"


def test_active_jobs_catches_running_beyond_200_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-ONB-004：移除 200 行扫描截断，第 201+ 行 running/lost 仍触发退出码 17。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    shutil.rmtree(root / WORKSPACE_CACHE_DIR)

    # 库不存在时 active_jobs / active_project_jobs 零副作用返回空表
    assert not jobs.store_path(root).exists()
    assert jobs.active_jobs(root) == []
    assert jobs.active_project_jobs(root, "demo") == []
    assert not jobs.store_path(root).exists()

    running_id = "job-000-running"
    jobs.create_job(root, running_id, "demo", "train.sft", "train", f"state/logs/{running_id}.log")
    jobs.mark_running(root, running_id)
    for idx in range(205):
        jid = f"job-{idx + 1:04d}-done"
        jobs.create_job(root, jid, "other", "train.sft", "train", f"state/logs/{jid}.log")
        jobs.mark_running(root, jid)
        jobs.mark_finished(root, jid, 0)

    queued_id = "job-000-queued"
    jobs.create_job(root, queued_id, "demo", "data.build", "data", f"state/logs/{queued_id}.log")
    assert [job.id for job in jobs.active_jobs(root)] == [running_id]
    assert {job.id for job in jobs.active_project_jobs(root, "demo")} == {running_id, queued_id}

    checks = doctor.run_checks(root)
    with pytest.raises(FtwError) as caught:
        doctor.apply_fixes(root, checks, options=doctor.FixOptions(yes=True))
    assert caught.value.code == EXIT_CONCURRENT

    # _running_jobs 直接委托 jobs.active_jobs，不再维护 _DEFAULT_LIST_JOBS 测试钩子
    assert not hasattr(doctor, "_DEFAULT_LIST_JOBS")
    assert [job.id for job in doctor._running_jobs(root)] == [running_id]
    monkeypatch.setattr(jobs, "active_jobs", lambda _ws: [])
    assert doctor._running_jobs(root) == []


def test_in_workspace_and_external_cache_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-ONB-004：工作区内自定义 cache_root 纳入计划与修复；外部 cache_root 只读不越界。"""
    monkeypatch.setattr(
        doctor.shutil,
        "which",
        lambda name: "/usr/bin/modelscope" if name == "modelscope" else None,
    )
    monkeypatch.delenv(models.MODELSCOPE_CACHE_ENV, raising=False)

    # 1) 工作区内自定义子目录
    ws_in = tmp_path / "ws-in"
    init_workspace(ws_in, "ws-in")
    shutil.rmtree(ws_in / WORKSPACE_CACHE_DIR)
    settings.update_settings(ws_in, settings.SettingsPatch(cache_root="models-cache"))

    checks_in = doctor.run_checks(ws_in)
    ws_check_in = next(c for c in checks_in if c.id == "workspace_ready")
    cache_check_in = next(c for c in checks_in if c.id == "model_cache")
    assert ws_check_in.ok is False
    assert "models-cache/" in ws_check_in.detail
    assert "cache/" not in ws_check_in.detail.replace("models-cache/", "")
    assert cache_check_in.ok is False
    assert cache_check_in.auto_fixable is True

    plan_in = doctor.plan_fixes(ws_in, checks_in)
    assert [item["relative"] for item in plan_in] == ["models-cache", "agent/audit"]
    result_in = doctor.apply_fixes(ws_in, checks_in, options=doctor.FixOptions(yes=True))
    assert result_in["ok"] is True
    assert (ws_in / "models-cache").is_dir()
    assert not (ws_in / WORKSPACE_CACHE_DIR).exists()
    after_by_id = {item["id"]: item for item in result_in["after"]}
    assert after_by_id["workspace_ready"]["ok"] is True
    assert after_by_id["model_cache"]["ok"] is True

    # 2) 工作区外自定义路径（只读探测、不报默认 cache/ 缺失、auto_fixable=False）
    ws_ext = tmp_path / "ws-ext"
    ext_cache = tmp_path / "external-cache"
    init_workspace(ws_ext, "ws-ext")
    shutil.rmtree(ws_ext / WORKSPACE_CACHE_DIR)
    (ws_ext / "agent" / "audit").mkdir(parents=True, exist_ok=True)
    settings.update_settings(ws_ext, settings.SettingsPatch(cache_root=str(ext_cache)))
    before_ext = _snapshot_tree(tmp_path)

    checks_ext = doctor.run_checks(ws_ext)
    assert _snapshot_tree(tmp_path) == before_ext
    ws_check_ext = next(c for c in checks_ext if c.id == "workspace_ready")
    cache_check_ext = next(c for c in checks_ext if c.id == "model_cache")
    assert ws_check_ext.ok is True
    assert cache_check_ext.ok is False
    assert cache_check_ext.auto_fixable is False
    assert not ext_cache.exists()
    synthetic_ext = [
        doctor.DoctorCheck("model_cache", False, "warn", "forced", auto_fixable=True)
    ]
    assert doctor.plan_fixes(ws_ext, synthetic_ext) == []

    ext_cache.mkdir()
    ok_ext = next(c for c in doctor.run_checks(ws_ext) if c.id == "model_cache")
    assert ok_ext.ok is True


def test_apply_fixes_forwards_remote_check_fn_to_after(tmp_path: Path) -> None:
    """REQ-ONB-004：apply_fixes 修复后复查透传 opts.remote_check_fn，且不改全局注册表。"""
    root = _make_workspace_missing_dirs(tmp_path)
    doctor.register_remote_checker(None)
    calls: list[tuple[Path, str]] = []

    def _remote_fn(ws: Path, alias: str) -> list[doctor.DoctorCheck]:
        calls.append((ws, alias))
        return [
            doctor.DoctorCheck("remote_ssh", True, "info", f"{alias} checked"),
        ]

    checks = doctor.run_checks(root, target="gpu9", remote_check_fn=_remote_fn)
    calls.clear()

    result = doctor.apply_fixes(
        root,
        checks,
        options=doctor.FixOptions(
            yes=True,
            actor="web",
            approved_by="web:confirmed",
            target="gpu9",
            remote_check_fn=_remote_fn,
        ),
    )

    assert calls == [(root, "gpu9")]
    assert doctor._REMOTE_CHECKER is None
    assert any(item["id"] == "remote_ssh" and item["ok"] for item in result["after"])


def test_symlink_cache_root_escaping_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """工作区内名称的符号链接指向工作区外（含悬空目标）时按外部只读处理且不可自动修复。"""
    monkeypatch.setattr(
        doctor.shutil,
        "which",
        lambda name: "/usr/bin/modelscope" if name == "modelscope" else None,
    )
    monkeypatch.delenv(models.MODELSCOPE_CACHE_ENV, raising=False)

    # 1) 指向已存在外部目录的符号链接
    ws_real = tmp_path / "ws-sym-real"
    ext_real = tmp_path / "ext-real"
    ext_real.mkdir()
    init_workspace(ws_real, "ws-sym-real")
    shutil.rmtree(ws_real / WORKSPACE_CACHE_DIR)
    (ws_real / "agent" / "audit").mkdir(parents=True, exist_ok=True)
    (ws_real / "linked-cache").symlink_to(ext_real)
    settings.update_settings(ws_real, settings.SettingsPatch(cache_root="linked-cache"))

    checks_ok = doctor.run_checks(ws_real)
    assert next(c for c in checks_ok if c.id == "workspace_ready").ok is True
    assert next(c for c in checks_ok if c.id == "model_cache").ok is True

    os.chmod(ext_real, 0o555)
    try:
        with monkeypatch.context() as ro_mp:
            if os.access(ext_real, os.W_OK):
                # root / CAP_DAC_OVERRIDE（如 act 容器）会忽略 0o555，仅在此时收窄探测
                orig_writable = doctor._is_writable_dir
                ext_resolved = ext_real.resolve()
                ro_mp.setattr(
                    doctor,
                    "_is_writable_dir",
                    lambda path: (
                        False if path.resolve() == ext_resolved else orig_writable(path)
                    ),
                )
            checks_ro = doctor.run_checks(ws_real)
            cache_ro = next(c for c in checks_ro if c.id == "model_cache")
            assert cache_ro.ok is False
            assert cache_ro.auto_fixable is False
            synthetic = [
                doctor.DoctorCheck("model_cache", False, "warn", "forced", auto_fixable=True)
            ]
            assert doctor.plan_fixes(ws_real, synthetic) == []
    finally:
        os.chmod(ext_real, 0o755)

    # 2) 悬空指向工作区外不存在路径的符号链接
    ws_dangling = tmp_path / "ws-sym-dangling"
    ext_missing = tmp_path / "ext-missing"
    init_workspace(ws_dangling, "ws-sym-dangling")
    shutil.rmtree(ws_dangling / WORKSPACE_CACHE_DIR)
    (ws_dangling / "agent" / "audit").mkdir(parents=True, exist_ok=True)
    (ws_dangling / "dangling-cache").symlink_to(ext_missing)
    settings.update_settings(ws_dangling, settings.SettingsPatch(cache_root="dangling-cache"))
    before = _snapshot_tree(tmp_path)

    checks_dangling = doctor.run_checks(ws_dangling)
    assert _snapshot_tree(tmp_path) == before
    assert next(c for c in checks_dangling if c.id == "workspace_ready").ok is True
    cache_dangling = next(c for c in checks_dangling if c.id == "model_cache")
    assert cache_dangling.ok is False
    assert cache_dangling.auto_fixable is False
    assert not ext_missing.exists()
    synthetic_d = [doctor.DoctorCheck("model_cache", False, "warn", "forced", auto_fixable=True)]
    assert doctor.plan_fixes(ws_dangling, synthetic_d) == []


def test_corrupt_and_symlinked_settings_json(tmp_path: Path) -> None:
    """state/settings.json 损坏或为符号链接时 run_checks 不崩且 plan_fixes 不修复 model_cache。"""
    synthetic = [doctor.DoctorCheck("model_cache", False, "warn", "forced", auto_fixable=True)]

    # 1) 损坏 JSON
    ws_corrupt = tmp_path / "ws-corrupt"
    init_workspace(ws_corrupt, "ws-corrupt")
    (ws_corrupt / "agent" / "audit").mkdir(parents=True, exist_ok=True)
    (ws_corrupt / "state" / "settings.json").write_text("{not valid json", encoding="utf-8")

    checks_corrupt = doctor.run_checks(ws_corrupt)
    assert next(c for c in checks_corrupt if c.id == "workspace_ready").ok is True
    cache_corrupt = next(c for c in checks_corrupt if c.id == "model_cache")
    assert cache_corrupt.ok is False
    assert cache_corrupt.severity == "error"
    assert cache_corrupt.auto_fixable is False
    assert doctor.plan_fixes(ws_corrupt, synthetic) == []

    # 2) 符号链接 settings.json
    ws_sym = tmp_path / "ws-sym-settings"
    init_workspace(ws_sym, "ws-sym-settings")
    (ws_sym / "agent" / "audit").mkdir(parents=True, exist_ok=True)
    other = tmp_path / "other.json"
    other.write_text('{"cache_root": "custom"}', encoding="utf-8")
    (ws_sym / "state" / "settings.json").symlink_to(other)

    checks_sym = doctor.run_checks(ws_sym)
    assert next(c for c in checks_sym if c.id == "workspace_ready").ok is True
    cache_sym = next(c for c in checks_sym if c.id == "model_cache")
    assert cache_sym.ok is False
    assert cache_sym.severity == "error"
    assert cache_sym.auto_fixable is False
    assert doctor.plan_fixes(ws_sym, synthetic) == []


def test_doctor_mps_copy_reflects_budget_not_1b_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """doctor.py MPS 提示更新为 memory_gb×0.6 预算口径，不再声称仅适合 ≤1B 冒烟。"""
    from ftflow.core import hardware

    mps_profile = hardware.HardwareProfile(
        target="local", accelerator="mps", memory_gb=24, disk_free_gb=100, arch="arm64"
    )
    monkeypatch.setattr(hardware, "collect_local", lambda: mps_profile)
    check = doctor._check_hardware()
    assert check.ok is True
    assert "≤1B" not in check.detail
    assert "14.4 GB" in check.detail
    assert "不支持 QLoRA" in check.detail


def test_doctor_container_runtime_dual_engine_states() -> None:
    """Podman 与 Docker 均为一等支持运行时，区分就绪/仅安装未启动/未安装与混合态。"""
    from ftflow.core import runtime_plan

    docker_ok = doctor._check_container_runtime(
        runtime_plan.TargetEnvironment(docker_available=True, docker_working=True)
    )
    assert docker_ok.ok is True
    assert docker_ok.severity == "info"
    assert "docker" in docker_ok.detail
    assert "平台默认容器运行时为 podman" not in docker_ok.detail
    assert "Podman/Docker" in docker_ok.detail

    docker_down = doctor._check_container_runtime(
        runtime_plan.TargetEnvironment(docker_available=True, docker_working=False)
    )
    assert docker_down.ok is False
    assert docker_down.severity == "warn"
    assert "守护进程不可用" in docker_down.detail

    neither = doctor._check_container_runtime(runtime_plan.TargetEnvironment())
    assert neither.ok is False
    assert neither.severity == "warn"

    mixed = doctor._check_container_runtime(
        runtime_plan.TargetEnvironment(
            podman_available=True,
            podman_working=False,
            docker_available=True,
            docker_working=True,
        )
    )
    assert mixed.ok is True
    assert mixed.severity == "info"
    assert "docker" in mixed.detail
    assert "podman" in mixed.detail


def test_doctor_run_checks_collects_env_once_and_includes_runtime_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_checks 仅调用一次 collect_local_environment，并输出 runtime_plan 体检项。"""
    from ftflow.core import runtime_plan

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    calls = 0
    fake_env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        accelerator="cuda",
        cuda_max_version="12.4",
        docker_available=True,
        docker_working=True,
    )

    def _fake_collect() -> runtime_plan.TargetEnvironment:
        nonlocal calls
        calls += 1
        return fake_env

    monkeypatch.setattr(runtime_plan, "collect_local_environment", _fake_collect)
    checks = doctor.run_checks(root)
    assert calls == 1
    by_id = {check.id: check for check in checks}
    assert by_id["container_runtime"].ok is True
    plan_check = by_id["runtime_plan"]
    assert plan_check.ok is True
    assert plan_check.severity == "info"
    assert "mode=container" in plan_check.detail
    assert "engine=docker" in plan_check.detail
    assert "cu124" in plan_check.detail
    assert "sdpa" in plan_check.detail


def test_doctor_runtime_plan_reports_cuda_too_old(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUDA < 11.8 时 runtime_plan 返回 ok=False 与修复提示（含退出码 10）。"""
    from ftflow.core import runtime_plan

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    old_cuda_env = runtime_plan.TargetEnvironment(
        os_name="Linux",
        accelerator="cuda",
        cuda_max_version="11.7",
        docker_available=True,
        docker_working=True,
    )
    monkeypatch.setattr(runtime_plan, "collect_local_environment", lambda: old_cuda_env)
    checks = doctor.run_checks(root)
    plan_check = next(check for check in checks if check.id == "runtime_plan")
    assert plan_check.ok is False
    assert plan_check.severity == "error"
    assert "10" in plan_check.detail
    assert "11.8" in plan_check.fix_cmd


def test_apply_fixes_acquires_doctor_fix_lock(tmp_path: Path) -> None:
    """apply_fixes 实际执行修复前须持有 doctor-fix 锁，锁冲突退码 17 且不落审计。"""
    from ftflow.core import locks

    root = _make_workspace_missing_dirs(tmp_path)
    checks = doctor.run_checks(root)
    with locks.acquire(root, (doctor.DOCTOR_FIX_LOCK,)):
        with pytest.raises(FtwError) as caught:
            doctor.apply_fixes(root, checks, options=doctor.FixOptions(yes=True))
    assert caught.value.code == EXIT_CONCURRENT
    assert not (root / "agent" / "audit" / "doctor.jsonl").exists()

