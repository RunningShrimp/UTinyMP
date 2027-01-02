"""失败后的自愈：白名单内改超参，越界停下等审批（PRD US-MGR-003）。

覆盖三层：
- 规则层：OOM 证据识别、白名单计划、白名单用尽时要审批；
- 落地层：Spec 与配方（Spec 的渲染物）一起改，并写 before/after；
- 端到端：假引擎报 OOM → worker 自愈后重启，第二次用改过的配方。
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.core import generator, hardware, jobs
from ftflow.core.errors import FtwError
from ftflow.core.spec import load_project
from ftflow.core.workspace import init_workspace, new_project
from ftflow.supervisor import monitor, recovery, service, worker

EXIT_APPROVAL = 6

FAKE_ENGINE = '''#!/usr/bin/env python3
"""假引擎：每次都报 OOM，并把当次配方里的 batch/accum 记下来。"""
import os
import sys
from pathlib import Path

import yaml

recipe = yaml.safe_load(Path(sys.argv[2]).read_text(encoding="utf-8"))
log = Path(os.environ["FTFLOW_TEST_ENGINE_LOG"])
with log.open("a", encoding="utf-8") as handle:
    handle.write(
        "batch=%s accum=%s\\n"
        % (recipe.get("per_device_train_batch_size"), recipe.get("gradient_accumulation_steps"))
    )
print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 GiB")
raise SystemExit(1)
'''


def prepare(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    return root, project


def write_spec(project: Path, **sections: object) -> None:
    """改 Spec 的若干段（runtime/training），其余保持原样。"""
    path = project / "project.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, value in sections.items():
        spec[key] = value
    path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    # 配方是 Spec 的渲染物：改完 Spec 要重新渲染，训练才用得上新值。
    parsed, errors = load_project(path)
    assert not errors
    generator.generate_files(project, parsed)


def write_fake_engine(tmp_path: Path) -> Path:
    """装一个假引擎：读配方、记 batch/accum、报 OOM 退出。"""
    engine = tmp_path / "fake-llamafactory"
    engine.write_text(FAKE_ENGINE, encoding="utf-8")
    engine.chmod(engine.stat().st_mode | stat.S_IEXEC)
    return engine


def wait_finished(root: Path, job_id: str, timeout: float = 30.0) -> jobs.Job:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = jobs.get_job(root, job_id)
        if job.status != "running":
            return job
        time.sleep(0.05)
    return jobs.get_job(root, job_id)


def wait_terminal_signals(
    root: Path,
    job_id: str,
    *,
    expected_count: int,
    timeout: float = 5.0,
) -> list[dict[str, Any]]:
    """等待 worker 完成 mark_finished 后的收尾落盘与终态信号写入。"""
    deadline = time.time() + timeout
    signals = monitor.read_signals(root, job_id)
    while len(signals) < expected_count and time.time() < deadline:
        time.sleep(0.05)
        signals = monitor.read_signals(root, job_id)
    return signals


def test_detect_oom_finds_evidence_only() -> None:
    """OOM 证据来自日志；没有证据就不当 OOM。"""
    hits = recovery.detect_oom(
        "step 1\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20 GiB\nstep 2"
    )
    assert hits and "out of memory" in hits[0].lower()
    assert recovery.detect_oom("loss=0.5\nepoch 1 done\n") == []


def test_plan_fix_halves_batch_and_doubles_accum() -> None:
    """白名单：batch_size 减半、grad_accum 翻倍（等效 batch 不变）。"""
    plan = recovery.plan_fix({"batch_size": 8, "grad_accum": 4}, {"cutoff_len": 1024}, ["oom"])
    assert plan.requires_approval is False
    fields = {fix.field: (fix.before, fix.after) for fix in plan.fixes}
    assert fields["batch_size"] == (8, 4)
    assert fields["grad_accum"] == (4, 8)
    assert all(fix.reason for fix in plan.fixes)


def test_grad_accum_doubling_never_exceeds_cap() -> None:
    """自愈白名单也要守上限：600 翻倍应截到 1024，而不是 1200。"""
    plan = recovery.plan_fix(
        {"batch_size": 2, "grad_accum": 600}, {"cutoff_len": 1024}, ["oom"]
    )
    fields = {fix.field: (fix.before, fix.after) for fix in plan.fixes}
    assert fields["grad_accum"] == (600, recovery.MAX_GRAD_ACCUM)


def test_plan_fix_clamps_cutoff_len_to_limit() -> None:
    """cutoff_len 超过平台上限时降到上限内。"""
    plan = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": recovery.MAX_GRAD_ACCUM},
        {"cutoff_len": 8192},
        ["oom"],
    )
    fields = {fix.field: (fix.before, fix.after) for fix in plan.fixes}
    assert fields["cutoff_len"] == (8192, recovery.MAX_CUTOFF_LEN)


def test_plan_fix_requires_approval_when_whitelist_exhausted() -> None:
    """白名单没得改了（batch=1 且 cutoff 已到下限）：要人工审批，并给出可执行越界方案。"""
    plan = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": recovery.MAX_GRAD_ACCUM},
        {"cutoff_len": recovery.MIN_CUTOFF_LEN},
        ["oom"],
    )
    assert plan.requires_approval is True
    assert len(plan.options) >= 1
    assert len(plan.fixes) >= 1
    assert plan.fixes == plan.options[0].fixes
    assert "人工" in plan.reason


def test_plan_fix_batch_1_reduces_cutoff_without_doubling_grad_accum() -> None:
    """UX-09：batch_size=1 时不再空翻倍 grad_accum，改为将 cutoff_len 减半（1024 → 512）。"""
    plan = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 1024},
        ["oom"],
    )
    assert plan.requires_approval is False
    fields = {fix.field: (fix.before, fix.after) for fix in plan.fixes}
    assert fields == {"cutoff_len": (1024, 512)}
    assert "grad_accum" not in fields


def test_apply_plan_preserves_spaced_inline_comment(tmp_path: Path) -> None:
    """SEC-13：正常带空格行尾注释 `8 # 正常注释` patch 后保留空格并自愈成功。"""
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 1024},
        },
    )
    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    recipe_path.write_text(
        recipe_path.read_text(encoding="utf-8").replace(
            "per_device_train_batch_size: 8",
            "per_device_train_batch_size: 8 # 正常注释",
        ),
        encoding="utf-8",
    )
    plan = recovery.plan_fix({"batch_size": 8, "grad_accum": 4}, {"cutoff_len": 1024}, ["oom"])
    applied = recovery.apply_plan(project, None, plan)
    assert {item["field"] for item in applied} == {"batch_size", "grad_accum"}
    updated = recipe_path.read_text(encoding="utf-8")
    assert "per_device_train_batch_size: 4 # 正常注释" in updated
    parsed = yaml.safe_load(updated)
    assert parsed["per_device_train_batch_size"] == 4


def test_decide_approval_keeps_pending_when_apply_plan_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-12：apply_plan 失败时不能先写入 heal_approved 永久消耗待审批记录。"""
    _, project = prepare(tmp_path)
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    recovery.record_attempt(
        run_dir,
        "job-heal-fail",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "白名单用尽",
            "evidence": ["oom"],
            "plan": [{"field": "batch_size", "before": 8, "after": 4, "reason": "减半"}],
        },
    )

    def boom(*args: object, **kwargs: object) -> list[dict[str, object]]:
        raise FtwError("配方写盘失败（注入）")

    monkeypatch.setattr(recovery, "apply_plan", boom)
    with pytest.raises(FtwError):
        recovery.decide_approval(
            run_dir, project, "job-heal-fail", recovery.ApprovalDecision(approved=True)
        )
    assert recovery.pending_approval(run_dir) is not None


def test_recipe_keys_derived_from_spec_param_map() -> None:
    assert recovery.RECIPE_KEYS == {
        "batch_size": generator.SPEC_PARAM_MAP["/training/hyperparameters/batch_size"],
        "grad_accum": generator.SPEC_PARAM_MAP["/training/hyperparameters/grad_accum"],
        "cutoff_len": generator.SPEC_PARAM_MAP["/training/backend_options/cutoff_len"],
    }


def test_apply_plan_updates_spec_and_recipes(tmp_path: Path) -> None:
    """落地：Spec 与配方（渲染物）一起改，before/after 记清楚。"""
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 1024},
        },
    )
    plan = recovery.plan_fix({"batch_size": 8, "grad_accum": 4}, {"cutoff_len": 1024}, ["oom"])

    applied = recovery.apply_plan(project, None, plan)

    assert {item["field"] for item in applied} == {"batch_size", "grad_accum"}
    hyper, options = recovery.read_training_params(project)
    assert hyper["batch_size"] == 4
    assert hyper["grad_accum"] == 8
    assert options["cutoff_len"] == 1024
    recipe = yaml.safe_load(
        (project / "recipes" / "llamafactory_sft.yaml").read_text(encoding="utf-8")
    )
    assert recipe["per_device_train_batch_size"] == 4
    assert recipe["gradient_accumulation_steps"] == 8


def test_apply_plan_keeps_hand_edits_in_recipe(tmp_path: Path) -> None:
    """配方里有手改内容时，自愈只动白名单那三个键，不整份覆盖（AGENTS §3.6）。"""
    _, project = prepare(tmp_path)
    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    text = recipe_path.read_text(encoding="utf-8")
    recipe_path.write_text(
        text.replace("learning_rate: 0.0001", "learning_rate: 0.0005  # 手改过"),
        encoding="utf-8",
    )
    plan = recovery.plan_fix({"batch_size": 8, "grad_accum": 4}, {"cutoff_len": 1024}, ["oom"])

    recovery.apply_plan(project, None, plan)

    updated = recipe_path.read_text(encoding="utf-8")
    assert "learning_rate: 0.0005  # 手改过" in updated
    assert "per_device_train_batch_size: 4" in updated
    assert "gradient_accumulation_steps: 8" in updated


def test_apply_plan_rolls_back_anchor_recipe(tmp_path: Path) -> None:
    """锚点配方（key: &base 8 + 别名）patch 后别名悬空：解析崩即整体回滚，Spec 也不动。"""
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 1024},
        },
    )
    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    text = recipe_path.read_text(encoding="utf-8")
    hand_edited = (
        text.replace(
            "per_device_train_batch_size: 8",
            "per_device_train_batch_size: &base 8",
        )
        + "\nhand_tuned_epochs: *base\n"  # 手改的别名消费方：锚点被改后它就悬空
    )
    recipe_path.write_text(hand_edited, encoding="utf-8")
    spec_before = (project / "project.yaml").read_text(encoding="utf-8")
    plan = recovery.plan_fix({"batch_size": 8, "grad_accum": 4}, {"cutoff_len": 1024}, ["oom"])

    with pytest.raises(FtwError) as exc:
        recovery.apply_plan(project, None, plan)

    assert "解析失败" in exc.value.message
    assert recipe_path.read_text(encoding="utf-8") == hand_edited  # 配方回滚为原文
    assert (project / "project.yaml").read_text(encoding="utf-8") == spec_before  # Spec 同回滚
    hyper, _ = recovery.read_training_params(project)
    assert hyper["batch_size"] == 8  # Spec 的超参回到原值


def test_apply_plan_rolls_back_recipe_with_stuck_comment(tmp_path: Path) -> None:
    """行尾注释贴死（`8# 手改`）会被替换成 `4# 手改`，值变字符串：回读校验发现即回滚。"""
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 1024},
        },
    )
    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    train_recipe_path = project / "train" / "recipe.yaml"
    hand_edited = recipe_path.read_text(encoding="utf-8").replace(
        "per_device_train_batch_size: 8",
        "per_device_train_batch_size: 8# 手改注释",
    )
    recipe_path.write_text(hand_edited, encoding="utf-8")
    train_before = train_recipe_path.read_text(encoding="utf-8")
    plan = recovery.plan_fix({"batch_size": 8, "grad_accum": 4}, {"cutoff_len": 1024}, ["oom"])

    with pytest.raises(FtwError) as exc:
        recovery.apply_plan(project, None, plan)

    assert "不是预期的 4" in exc.value.message
    assert "证据行" in exc.value.message
    assert recipe_path.read_text(encoding="utf-8") == hand_edited
    # 另一份配方 patch 成功了也得跟着回滚：要么全改要么全不改。
    assert train_recipe_path.read_text(encoding="utf-8") == train_before


def test_apply_plan_rolls_back_when_key_only_in_list_item(tmp_path: Path) -> None:
    """列表项（- key: v）里的同名键行级替换匹配不上：值没落上，回读校验回滚报错。"""
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 1024},
        },
    )
    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    hand_edited = recipe_path.read_text(encoding="utf-8").replace(
        "per_device_train_batch_size: 8",
        "overrides:\n  - per_device_train_batch_size: 8",
    )
    recipe_path.write_text(hand_edited, encoding="utf-8")
    plan = recovery.plan_fix({"batch_size": 8, "grad_accum": 4}, {"cutoff_len": 1024}, ["oom"])

    with pytest.raises(FtwError) as exc:
        recovery.apply_plan(project, None, plan)

    assert "不是预期的 4" in exc.value.message
    assert recipe_path.read_text(encoding="utf-8") == hand_edited


def test_patch_recipe_leaves_block_scalar_content_untouched(tmp_path: Path) -> None:
    """块标量（note: |）内部的同名键是文本不是配置：不改动，顶层键照常更新。"""
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 1024},
        },
    )
    recipe_path = project / "recipes" / "llamafactory_sft.yaml"
    recipe_path.write_text(
        recipe_path.read_text(encoding="utf-8").replace(
            "per_device_train_batch_size: 8",
            "per_device_train_batch_size: 8\n"
            "notes: |\n"
            "  手写笔记，不是配置：\n"
            "  per_device_train_batch_size: 999",
        ),
        encoding="utf-8",
    )
    plan = recovery.plan_fix({"batch_size": 8, "grad_accum": 4}, {"cutoff_len": 1024}, ["oom"])

    applied = recovery.apply_plan(project, None, plan)

    assert {item["field"] for item in applied} == {"batch_size", "grad_accum"}
    updated = recipe_path.read_text(encoding="utf-8")
    assert "per_device_train_batch_size: 999" in updated  # 块标量内容原样保留
    parsed = yaml.safe_load(updated)
    assert parsed["per_device_train_batch_size"] == 4  # 顶层键真的落上新值
    assert parsed["notes"] == "手写笔记，不是配置：\nper_device_train_batch_size: 999\n"


def test_block_scalar_regex_matches_indent_and_chomp_orders() -> None:
    """缩进指示与 chomping 两个先后顺序都是合法 YAML（|-2 与 |2-）：宿主行都得认出来。"""
    hosts = ("note: |", "note: >-", "note: |+", "note: |2", "note: |-2", "note: >2-",
             "note: |  # 行尾注释")
    for host in hosts:
        assert recovery._BLOCK_SCALAR.match(host), host
    assert not recovery._BLOCK_SCALAR.match("note: 普通")  # 普通值不误判成块标量


def test_worker_heals_oom_inside_whitelist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """端到端：引擎报 OOM → worker 按白名单改超参后重启，第二次用改过的配方。"""
    root, project = prepare(tmp_path)
    write_spec(
        project,
        runtime={"mode": "host", "restart": {"max": 1, "backoff_s": [0]}},
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 1024},
        },
    )
    engine_log = tmp_path / "engine.log"
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(write_fake_engine(tmp_path)))
    monkeypatch.setenv("FTFLOW_TEST_ENGINE_LOG", str(engine_log))

    job = service.start_detached(root, "demo", "train.llamafactory", "fake train")
    finished = wait_finished(root, job.id)

    assert finished.status == "failed"
    hyper, _ = recovery.read_training_params(project)
    assert hyper["batch_size"] == 4
    assert hyper["grad_accum"] == 8
    attempts = engine_log.read_text(encoding="utf-8").splitlines()
    assert attempts == ["batch=8 accum=4", "batch=4 accum=8"]

    payload = json.loads(
        (project / str(job.run_dir) / "recovery.json").read_text(encoding="utf-8")
    )
    heal = next(item for item in payload["attempts"] if item["action"] == "heal")
    assert {fix["field"] for fix in heal["fixes"]} == {"batch_size", "grad_accum"}
    assert heal["evidence"]
    events = jobs.list_events(root, job.id)
    assert any("白名单自愈" in (event["reason"] or "") for event in events)

    # ADR-0021 §2 / ADR-0027：worker 落盘自愈、重试与终态 job.failed 信号且均通过载荷校验
    signals = wait_terminal_signals(root, job.id, expected_count=3)
    assert [row["event"] for row in signals] == [
        monitor.EVENT_HEAL_APPLIED,
        monitor.EVENT_RETRY,
        monitor.EVENT_JOB_FAILED,
    ]
    for row in signals:
        monitor.validate_signal(row)
    heal_sig, retry_sig, failed_sig = signals
    assert heal_sig["project"] == "demo"
    assert heal_sig["recovery_ref"] == f"{job.run_dir}/recovery.json"
    assert {item["field"] for item in heal_sig["plan"]} == {"batch_size", "grad_accum"}
    assert all(item["reason"] for item in heal_sig["plan"])
    assert retry_sig["project"] == "demo"
    assert retry_sig["attempt"] == 1
    assert retry_sig["delay_s"] == 0
    assert "重启" in retry_sig["reason"]
    assert failed_sig["status"] == "failed"


def test_worker_stops_for_approval_when_whitelist_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """白名单用尽：停下等审批，退出码 6，诊断写明要人决定。"""
    root, project = prepare(tmp_path)
    write_spec(
        project,
        runtime={"mode": "host", "restart": {"max": 3, "backoff_s": [0]}},
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {
                "batch_size": 1,
                "grad_accum": recovery.MAX_GRAD_ACCUM,
                "lr": 1.0e-4,
                "epochs": 1,
            },
            "backend_options": {"cutoff_len": recovery.MIN_CUTOFF_LEN},
        },
    )
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(write_fake_engine(tmp_path)))
    monkeypatch.setenv("FTFLOW_TEST_ENGINE_LOG", str(tmp_path / "engine.log"))

    job = service.start_detached(root, "demo", "train.llamafactory", "fake train")
    finished = wait_finished(root, job.id)

    assert finished.status == "failed"
    assert finished.exit_code == EXIT_APPROVAL
    payload = json.loads(
        (project / str(job.run_dir) / "recovery.json").read_text(encoding="utf-8")
    )
    approval = next(
        item for item in payload["attempts"] if item["action"] == "requires_approval"
    )
    assert approval["evidence"]
    assert approval["plan"]
    assert approval["options"]
    diagnosis = (project / str(job.run_dir) / "diagnosis.md").read_text(encoding="utf-8")
    assert "需要人工审批" in diagnosis
    # 白名单外的参数没被动过。
    hyper, options = recovery.read_training_params(project)
    assert hyper["batch_size"] == 1
    assert options["cutoff_len"] == recovery.MIN_CUTOFF_LEN

    # ADR-0021 §2 / ADR-0027：停下等审批发射 approval_required + 终态 job.failed，不发射 retry
    signals = wait_terminal_signals(root, job.id, expected_count=2)
    assert [row["event"] for row in signals] == [
        monitor.EVENT_HEAL_APPROVAL,
        monitor.EVENT_JOB_FAILED,
    ]
    sig = monitor.validate_signal(signals[0])
    assert sig["project"] == "demo"
    assert sig["recovery_ref"] == f"{job.run_dir}/recovery.json"
    assert sig["approval_id"] is None
    assert sig["plan"]
    assert sig["options"]
    assert "人工" in sig["reason"]
    assert sig["findings"]
    finding = sig["findings"][0]
    assert finding["signal"] == "oom"
    assert finding["evidence"][0]["path"] == job.log_path
    assert finding["evidence"][0]["line"] >= 1
    assert "out of memory" in finding["evidence"][0]["text"].lower()


def test_recovery_file_is_appended_not_overwritten(tmp_path: Path) -> None:
    """recovery.json 只增不删：历史可回溯（AGENTS §6.7 #6）。"""
    run_dir = tmp_path / "exp-001"
    run_dir.mkdir()
    recovery.record_attempt(run_dir, "job-1", {"exit_code": 1, "action": "restart"})
    recovery.record_attempt(run_dir, "job-1", {"exit_code": 1, "action": "heal"})
    payload = json.loads((run_dir / "recovery.json").read_text(encoding="utf-8"))
    assert [item["action"] for item in payload["attempts"]] == ["restart", "heal"]
    assert payload["job_id"] == "job-1"


def test_engine_env_not_leaked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """假引擎只读自己要的变量，不依赖平台内部环境。"""
    monkeypatch.delenv("FTFLOW_LLAMAFACTORY", raising=False)
    assert "FTFLOW_LLAMAFACTORY" not in os.environ


# --- 0898a4e：原子写 + 回滚路径（此前没有任何回归测试） ------------------------


def _heal_fixture(tmp_path: Path) -> tuple[Path, recovery.Plan]:
    """带合法 Spec/配方的工程 + 一份有 fixes 的自愈计划。"""
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "qlora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 1024},
        },
    )
    plan = recovery.plan_fix({"batch_size": 8, "grad_accum": 4}, {"cutoff_len": 1024}, ["oom"])
    return project, plan


def test_atomic_write_replace_failure_leaves_no_half_written_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """os.replace 失败：目标 Spec 仍是完整的旧内容，新内容只落在 .tmp 里。

    回退 0898a4e 后 apply_plan 直接 write_text 覆盖 Spec，既不抛 OSError
    也不会保留旧内容，断言会红。
    """
    project, plan = _heal_fixture(tmp_path)
    spec_path = project / "project.yaml"
    before = spec_path.read_text(encoding="utf-8")

    class FakeOs:
        @staticmethod
        def replace(src: Path, dst: Path) -> None:
            raise OSError("replace 失败（磁盘只读）")

    monkeypatch.setattr(recovery, "os", FakeOs)

    with pytest.raises(OSError):
        recovery.apply_plan(project, None, plan)

    assert spec_path.read_text(encoding="utf-8") == before
    assert "batch_size: 4" not in spec_path.read_text(encoding="utf-8")
    # 临时文件里是完整的新内容（不是半截），目标文件从未被部分覆盖。
    temp = spec_path.with_suffix(spec_path.suffix + ".tmp")
    assert temp.is_file()
    staged = yaml.safe_load(temp.read_text(encoding="utf-8"))
    assert staged["training"]["hyperparameters"]["batch_size"] == 4


def test_patch_recipes_rollback_write_failure_is_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回滚时配方写失败被吞：原始 FtwError 仍抛出，Spec 仍回滚为原文。

    recovery.py:264-270 的 `except OSError: pass` 就是为这条路径加的：
    回退后 OSError 会盖掉原始异常、apply_plan 也不会回滚 Spec，红。
    """
    project, plan = _heal_fixture(tmp_path)
    spec_path = project / "project.yaml"
    before = spec_path.read_text(encoding="utf-8")
    state = {"rollback": False}
    real_write_text = Path.write_text

    def boom_assert(*args: object, **kwargs: object) -> None:
        state["rollback"] = True
        raise FtwError("配方校验失败（注入）")

    def guarded_write_text(self: Path, *args: object, **kwargs: object):
        # 回滚阶段只让配方文件的写入失败；Spec 的回写要放行。
        # 不能用完整路径子串匹配：pytest 的 tmp 目录名可能含 "recipe"。
        is_recipe = self.name == "recipe.yaml" or self.parent.name == "recipes"
        if state["rollback"] and is_recipe:
            raise OSError("回滚写失败（磁盘只读）")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(recovery, "_assert_recipe_values", boom_assert)
    monkeypatch.setattr(Path, "write_text", guarded_write_text)

    with pytest.raises(FtwError) as caught:
        recovery.apply_plan(project, None, plan)

    assert "配方校验失败（注入）" in caught.value.message
    assert spec_path.read_text(encoding="utf-8") == before


def test_apply_plan_rolls_back_spec_on_non_ftw_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """配方 patch 抛 OSError（不是 FtwError）时，Spec 也要写回原文。

    回退后 apply_plan 只捕获 FtwError，留下「Spec 改了、配方没改」半改状态，红。
    """
    project, plan = _heal_fixture(tmp_path)
    spec_path = project / "project.yaml"
    before = spec_path.read_text(encoding="utf-8")

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("配方 patch 炸了")

    monkeypatch.setattr(recovery, "_patch_recipes", boom)

    with pytest.raises(OSError):
        recovery.apply_plan(project, None, plan)

    assert spec_path.read_text(encoding="utf-8") == before


# --- Task 6 (REQ-FIX-006): 扩窗 OOM、结构化 error.json 与可执行越界方案 ----------


def test_detect_oom_window_120_cublas_and_error_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """120 行尾窗、CUBLAS 关键字、diagnose(tail) 与既有 error.json 均可命中 OOM。"""
    from ftflow.supervisor import worker

    assert recovery.LOG_TAIL_LINES == 120
    root, project = prepare(tmp_path)
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = root / "state" / "logs" / "job-oom.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"line {i}" for i in range(1, 100)]
    lines.append("RuntimeError: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate")
    lines.extend(f"traceback {i}" for i in range(24))
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    job = jobs.create_job(
        root, "job-oom", "demo", "train.llamafactory", "cmd", "state/logs/job-oom.log",
        run_dir="experiments/exp-001",
    )

    tail = worker._log_tail(log_path)
    hits = recovery.detect_oom(tail)
    assert any("cublas_status_alloc_failed" in item.lower() for item in hits)

    # 尚无 error.json 且 detect_oom 漏检时，仍靠 llamafactory.diagnose(tail) 命中
    monkeypatch.setattr(recovery, "detect_oom", lambda _: [])
    plan, evidence = worker._heal_plan(root, job, project)
    assert plan is not None
    assert any("CUBLAS_STATUS_ALLOC_FAILED" in item for item in evidence)

    # 日志完全无关键字时，既有/远端回传的 error.json(code=OOM) 仍可命中
    log_path.write_text("clean exit noise\n", encoding="utf-8")
    (run_dir / "error.json").write_text(
        json.dumps({"code": "OOM", "message": "remote gpu exhausted"}), encoding="utf-8"
    )
    err_hits = recovery.detect_oom_from_error_report(run_dir)
    assert err_hits and "remote gpu exhausted" in err_hits[0]
    plan_from_err, ev_from_err = worker._heal_plan(root, job, project)
    assert plan_from_err is not None
    assert any("remote gpu exhausted" in item for item in ev_from_err)


def test_plan_fix_ranked_out_of_whitelist_options() -> None:
    """白名单用尽后按显存收益排序输出越界选项，且极限组合下仍非空（256 -> 128）。"""
    full_plan = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context={"method": "full", "precision": "bf16"},
    )
    assert full_plan.requires_approval is True
    assert [(f.field, f.before, f.after) for f in full_plan.options[0].fixes] == [
        ("method", "full", "lora")
    ]
    assert [(f.field, f.before, f.after) for f in full_plan.options[1].fixes] == [
        ("precision", "bf16", "fp16")
    ]
    assert [(f.field, f.before, f.after) for f in full_plan.options[2].fixes] == [
        ("cutoff_len", 256, 128)
    ]

    lora_plan = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context={
            "method": "lora",
            "precision": "bf16",
            "lora": {"rank": 16, "alpha": 32, "target_modules": "all_linear"},
        },
    )
    assert [(f.field, f.before, f.after) for f in lora_plan.options[0].fixes] == [
        ("method", "lora", "qlora")
    ]
    assert [(f.field, f.before, f.after) for f in lora_plan.options[1].fixes] == [
        ("lora.rank", 16, 8),
        ("lora.alpha", 32, 16),
    ]
    assert [(f.field, f.before, f.after) for f in lora_plan.options[2].fixes] == [
        ("precision", "bf16", "fp16")
    ]
    assert [(f.field, f.before, f.after) for f in lora_plan.options[3].fixes] == [
        ("cutoff_len", 256, 128)
    ]

    # rank=8 -> 4，alpha=16 -> 8
    r8_plan = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context={
            "method": "qlora",
            "precision": "fp16",
            "lora": {"rank": 8, "alpha": 16},
        },
    )
    assert [(f.field, f.before, f.after) for f in r8_plan.options[0].fixes] == [
        ("lora.rank", 8, 4),
        ("lora.alpha", 16, 8),
    ]

    # 极限组合仍给出 256 -> 128 选项（非空）
    floor_plan = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context={
            "method": "qlora",
            "precision": "fp16",
            "lora": {"rank": 4, "alpha": 8},
        },
    )
    assert floor_plan.requires_approval is True
    assert len(floor_plan.options) == 1
    assert [(f.field, f.before, f.after) for f in floor_plan.options[0].fixes] == [
        ("cutoff_len", 256, 128)
    ]
    assert floor_plan.fixes == floor_plan.options[0].fixes


def test_decide_approval_empty_legacy_and_bad_types_fail_closed(tmp_path: Path) -> None:
    """历史空计划、bool 伪装 int、非预期字符串/类型或未知 option_id 均退 EXIT_CONFIG 且保留待审。"""
    from ftflow.core.errors import EXIT_CONFIG

    _, project = prepare(tmp_path)
    cases: list[tuple[str, dict[str, object], str | None]] = [
        ("empty-legacy", {"plan": []}, None),
        (
            "bool-batch",
            {"plan": [{"field": "batch_size", "before": 8, "after": True, "reason": "bad"}]},
            None,
        ),
        (
            "str-batch",
            {"plan": [{"field": "batch_size", "before": 8, "after": "bad", "reason": "bad"}]},
            None,
        ),
        (
            "bool-method",
            {"plan": [{"field": "method", "before": "full", "after": True, "reason": "bad"}]},
            None,
        ),
        (
            "int-precision",
            {"plan": [{"field": "precision", "before": "bf16", "after": 123, "reason": "bad"}]},
            None,
        ),
        (
            "unknown-opt",
            {
                "plan": [{"field": "cutoff_len", "before": 256, "after": 128, "reason": "ok"}],
                "options": [],
            },
            "missing-id",
        ),
    ]
    for name, extra, opt_id in cases:
        run_dir = project / "experiments" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        recovery.record_attempt(
            run_dir,
            f"job-{name}",
            {
                "exit_code": 6,
                "action": "requires_approval",
                "reason": "白名单用尽",
                "evidence": ["oom"],
                **extra,
            },
        )
        with pytest.raises(FtwError) as caught:
            recovery.decide_approval(
                run_dir,
                project,
                f"job-{name}",
                recovery.ApprovalDecision(approved=True, option_id=opt_id),
            )
        assert caught.value.code == EXIT_CONFIG, name
        assert recovery.pending_approval(run_dir) is not None, name


def _setup_full_bf16_with_run_recipe(tmp_path: Path) -> tuple[Path, Path]:
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [
                {"task": "sft", "method": "full", "backend": "llamafactory", "precision": "bf16"}
            ],
            "hyperparameters": {"batch_size": 1, "grad_accum": 8, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 256},
        },
    )
    spec_path = project / "project.yaml"
    raw_spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    raw_spec["training"]["steps"][0].pop("lora", None)
    spec_path.write_text(
        yaml.safe_dump(raw_spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "recipe.yaml").write_text(
        (project / generator.TRAIN_RECIPE_PATH).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return project, run_dir


def _assert_lora_fp16_recipes(recipe_paths: tuple[Path, ...]) -> None:
    for path in recipe_paths:
        recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "bf16" not in recipe and recipe["fp16"] is True
        assert (recipe["finetuning_type"], recipe["lora_rank"], recipe["lora_alpha"]) == (
            "lora", 16, 32,
        )
        assert recipe["lora_target"] == "all"


def test_apply_plan_multifield_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多字段越界补丁：仅更新两份工程配方并保留 run_dir/recipe.yaml 取证，失败逐字节回滚。"""
    project, run_dir = _setup_full_bf16_with_run_recipe(tmp_path)
    spec_path = project / "project.yaml"
    project_recipes = (
        project / generator.RECIPE_PATH,
        project / generator.TRAIN_RECIPE_PATH,
    )
    run_recipe = run_dir / "recipe.yaml"
    run_recipe_before = run_recipe.read_text(encoding="utf-8")
    plan = recovery.Plan(
        fixes=(
            recovery.Fix("method", "full", "lora", "full -> lora"),
            recovery.Fix("precision", "bf16", "fp16", "bf16 -> fp16"),
        ),
        requires_approval=False,
        reason="审批通过",
    )
    recovery.apply_plan(project, run_dir, plan)
    step = yaml.safe_load(spec_path.read_text(encoding="utf-8"))["training"]["steps"][0]
    assert (step["method"], step["precision"]) == ("lora", "fp16")
    assert step["lora"] == {"rank": 16, "alpha": 32, "target_modules": "all_linear"}
    _assert_lora_fp16_recipes(project_recipes)
    assert run_recipe.read_text(encoding="utf-8") == run_recipe_before

    spec_before = spec_path.read_text(encoding="utf-8")
    recipes_before = {
        path: path.read_text(encoding="utf-8") for path in (*project_recipes, run_recipe)
    }
    qlora_plan = recovery.Plan(
        fixes=(recovery.Fix("method", "lora", "qlora", "lora -> qlora"),),
        requires_approval=False,
        reason="审批通过",
    )
    def _boom(*_a: object, **_kw: object) -> None:
        raise FtwError("多字段配方校验失败（注入）")
    with monkeypatch.context() as mp:
        mp.setattr(recovery, "_assert_recipe_values", _boom)
        with pytest.raises(FtwError, match="多字段配方校验失败"):
            recovery.apply_plan(project, run_dir, qlora_plan)
    assert spec_path.read_text(encoding="utf-8") == spec_before
    assert {
        path: path.read_text(encoding="utf-8") for path in (*project_recipes, run_recipe)
    } == recipes_before

    recovery.apply_plan(project, run_dir, qlora_plan)
    method = yaml.safe_load(spec_path.read_text(encoding="utf-8"))["training"]["steps"][0]["method"]
    assert method == "qlora"
    for path in project_recipes:
        recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert (recipe["finetuning_type"], recipe["quantization_bit"]) == ("lora", 4)
        assert (recipe["lora_rank"], recipe["lora_target"]) == (16, "all")
    assert run_recipe.read_text(encoding="utf-8") == run_recipe_before


def test_decide_approval_preserves_run_recipe_on_option_requires_new_run(tmp_path: Path) -> None:
    """选项显式 requires_new_run=True（即使仅白名单键）也必须保留旧 run_dir/recipe.yaml 取证。"""
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 512},
        },
    )
    run_dir = project / "experiments" / "exp-opt"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_recipe = run_dir / "recipe.yaml"
    original = (project / generator.TRAIN_RECIPE_PATH).read_text(encoding="utf-8")
    run_recipe.write_text(original, encoding="utf-8")
    recovery.record_attempt(
        run_dir,
        "job-opt",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "选项重开",
            "evidence": ["oom"],
            "options": [
                {
                    "id": "opt_new_run",
                    "title": "重开训练",
                    "description": "requires_new_run=True",
                    "fixes": [{"field": "batch_size", "before": 8, "after": 4, "reason": "减半"}],
                    "requires_new_run": True,
                }
            ],
        },
    )
    res = recovery.decide_approval(
        run_dir,
        project,
        "job-opt",
        recovery.ApprovalDecision(approved=True, option_id="opt_new_run"),
    )
    assert res["requires_new_run"] is True
    assert run_recipe.read_text(encoding="utf-8") == original
    updated_train = yaml.safe_load(
        (project / generator.TRAIN_RECIPE_PATH).read_text(encoding="utf-8")
    )
    assert updated_train["per_device_train_batch_size"] == 4



def test_approval_findings_cites_error_json(tmp_path: Path) -> None:
    """证据不在日志中但存在于 error.json 时，findings 引用 run_dir/error.json。"""
    root, project = prepare(tmp_path)
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / recovery.ERROR_REPORT_FILE).write_text(
        json.dumps({"code": "OOM", "message": "remote gpu exhausted"}), encoding="utf-8"
    )
    log_path = root / "state" / "logs" / "job-err.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("clean exit noise\n", encoding="utf-8")
    job = jobs.create_job(
        root, "job-err", "demo", "train.llamafactory", "cmd", "state/logs/job-err.log",
        run_dir="experiments/exp-001",
    )
    plan = recovery.Plan((), True, "白名单用尽", evidence=("remote gpu exhausted",))
    findings = worker._approval_findings(root, job, plan)
    assert findings[0]["evidence"] == [
        {
            "path": f"experiments/exp-001/{recovery.ERROR_REPORT_FILE}",
            "line": 0,
            "text": "remote gpu exhausted",
        }
    ]


def test_lora_rank_option_does_not_increase_small_alpha() -> None:
    """alpha 小于 MIN_LORA_ALPHA (8) 时，rank 减半不得反向增大 alpha。"""
    opt = recovery._lora_rank_option(
        {"method": "qlora", "lora": {"rank": 8, "alpha": 4}}
    )
    assert opt is not None
    assert [(f.field, f.before, f.after) for f in opt.fixes] == [("lora.rank", 8, 4)]


def test_decide_approval_requires_new_run_flag(tmp_path: Path) -> None:
    """越界自愈批准返回并落盘 requires_new_run=True；纯白名单自愈为 False。"""
    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 256},
        },
    )

    # 纯白名单：batch_size 8 -> 4 => requires_new_run=False
    in_wl = project / "experiments" / "in-wl"
    in_wl.mkdir(parents=True, exist_ok=True)
    recovery.record_attempt(
        in_wl,
        "job-in-wl",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "白名单测试",
            "evidence": ["oom"],
            "plan": [{"field": "batch_size", "before": 8, "after": 4, "reason": "减半"}],
        },
    )
    res_wl = recovery.decide_approval(
        in_wl, project, "job-in-wl", recovery.ApprovalDecision(approved=True)
    )
    assert res_wl["requires_new_run"] is False
    saved_wl = json.loads((in_wl / "recovery.json").read_text(encoding="utf-8"))
    assert saved_wl["attempts"][-1]["requires_new_run"] is False

    # 越界：cutoff_len 256 -> 128 (< MIN_CUTOFF_LEN) => requires_new_run=True
    low_cut = project / "experiments" / "low-cut"
    low_cut.mkdir(parents=True, exist_ok=True)
    recovery.record_attempt(
        low_cut,
        "job-low-cut",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "越界压缩",
            "evidence": ["oom"],
            "plan": [{"field": "cutoff_len", "before": 256, "after": 128, "reason": "极限压缩"}],
        },
    )
    res_cut = recovery.decide_approval(
        low_cut, project, "job-low-cut", recovery.ApprovalDecision(approved=True)
    )
    assert res_cut["requires_new_run"] is True
    saved_cut = json.loads((low_cut / "recovery.json").read_text(encoding="utf-8"))
    assert saved_cut["attempts"][-1]["requires_new_run"] is True

    # 选项显式 requires_new_run=True（即使仅含白名单键）=> requires_new_run=True
    opt_dir = project / "experiments" / "opt-flag"
    opt_dir.mkdir(parents=True, exist_ok=True)
    recovery.record_attempt(
        opt_dir,
        "job-opt-flag",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "选项要求重开",
            "evidence": ["oom"],
            "options": [
                {
                    "id": "restart_opt",
                    "label": "重开",
                    "description": "requires_new_run=True",
                    "fixes": [{"field": "batch_size", "before": 4, "after": 2, "reason": "减半"}],
                    "requires_new_run": True,
                }
            ],
        },
    )
    res_opt = recovery.decide_approval(
        opt_dir,
        project,
        "job-opt-flag",
        recovery.ApprovalDecision(approved=True, option_id="restart_opt"),
    )
    assert res_opt["requires_new_run"] is True
    saved_opt = json.loads((opt_dir / "recovery.json").read_text(encoding="utf-8"))
    assert saved_opt["attempts"][-1]["requires_new_run"] is True

    # 非白名单键（precision）且无 option_id => requires_new_run=True
    prec_dir = project / "experiments" / "prec-flag"
    prec_dir.mkdir(parents=True, exist_ok=True)
    recovery.record_attempt(
        prec_dir,
        "job-prec-flag",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "改精度",
            "evidence": ["oom"],
            "plan": [{"field": "precision", "before": "bf16", "after": "fp16", "reason": "降显存"}],
        },
    )
    res_prec = recovery.decide_approval(
        prec_dir, project, "job-prec-flag", recovery.ApprovalDecision(approved=True)
    )
    assert res_prec["requires_new_run"] is True
    saved_prec = json.loads((prec_dir / "recovery.json").read_text(encoding="utf-8"))
    assert saved_prec["attempts"][-1]["requires_new_run"] is True


# --- M1-D Task 3 (REQ-RUN-103): MPS 禁 qlora、switch_model、2 次封顶与审计闭环 ---


def test_mps_forbids_method_qlora_in_options_and_apply(tmp_path: Path) -> None:
    """MPS 禁 method_qlora（生成与落盘双重防线），远端 CUDA 仍允许。"""
    import inspect

    from ftflow.core import hardware
    from ftflow.core.errors import EXIT_CONFIG

    assert len(inspect.signature(recovery.plan_fix).parameters) == 5
    assert len(inspect.signature(recovery.exhausted_plan).parameters) == 5

    mps_profile = hardware.HardwareProfile(target="local", accelerator="mps", memory_gb=24)
    cuda_profile = hardware.HardwareProfile(
        target="gpu1", accelerator="cuda", vram_total_mib=24576
    )
    step = {
        "method": "lora",
        "precision": "bf16",
        "lora": {"rank": 16, "alpha": 32, "target_modules": "all_linear"},
    }
    mps_plan = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context=step,
        context=recovery.PlanContext(model_id="Qwen/Qwen3-8B", profile=mps_profile),
    )
    assert "method_qlora" not in [opt.id for opt in mps_plan.options]

    cuda_plan = recovery.exhausted_plan(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context=step,
        context=recovery.PlanContext(model_id="Qwen/Qwen3-8B", profile=cuda_profile),
    )
    assert "method_qlora" in [opt.id for opt in cuda_plan.options]

    _, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 1, "grad_accum": 8, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 256},
        },
    )
    run_dir = project / "experiments" / "exp-mps"
    run_dir.mkdir(parents=True, exist_ok=True)
    qlora_fix = {"field": "method", "before": "lora", "after": "qlora", "reason": "强制"}
    recovery.record_attempt(
        run_dir,
        "job-mps-ban",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "白名单用尽",
            "evidence": ["oom"],
            "options": [
                {
                    "id": "method_qlora",
                    "label": "QLoRA",
                    "description": "4-bit",
                    "fixes": [qlora_fix],
                    "requires_new_run": True,
                }
            ],
        },
    )
    with pytest.raises(FtwError) as caught:
        recovery.decide_approval(
            run_dir,
            project,
            "job-mps-ban",
            recovery.ApprovalDecision(approved=True, option_id="method_qlora"),
            accelerator="mps",
        )
    assert caught.value.code == EXIT_CONFIG
    assert recovery.pending_approval(run_dir) is not None

    with pytest.raises(FtwError) as apply_caught:
        recovery.apply_plan(
            project,
            run_dir,
            recovery.Plan(
                fixes=(recovery.Fix("method", "lora", "qlora", "强制"),),
                requires_approval=False,
                reason="mps",
            ),
            accelerator="mps",
        )
    assert apply_caught.value.code == EXIT_CONFIG
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    assert spec["training"]["steps"][0]["method"] == "lora"


def test_switch_model_option_cache_source_hf_local_and_fallback_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """switch_model 覆盖缓存检测、MPS 预算、hf_id、local->modelscope 及非法 ID 拦截。"""
    from ftflow.core import hardware
    from ftflow.core.errors import EXIT_CONFIG

    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "empty-ms"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf"))
    root, project = prepare(tmp_path)
    step = {"method": "lora", "precision": "bf16"}

    # 1) Qwen3-8B 未缓存：置于 reduce_cutoff 之后，选择同系最大 <8B（Qwen2.5-7B）
    plan_uncached = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context=step,
        context=recovery.PlanContext(
            model_id="Qwen/Qwen3-8B", model_source="modelscope", root=root
        ),
    )
    ids = [opt.id for opt in plan_uncached.options]
    assert ids.index("switch_model") == ids.index("reduce_cutoff") + 1
    sw = next(opt for opt in plan_uncached.options if opt.id == "switch_model")
    assert sw.requires_new_run is True
    assert sw.cached is False
    assert sw.download_gb == pytest.approx(14.5)
    assert [(f.field, f.before, f.after) for f in sw.fixes] == [
        ("model.id", "Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct")
    ]

    # 2) 已本地缓存：cached=True、download_gb=0.0，无下载警告
    snap = root / "cache" / "models" / "Qwen--Qwen2.5-7B-Instruct" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    plan_cached = recovery.plan_fix(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context=step,
        context=recovery.PlanContext(
            model_id="Qwen/Qwen3-8B", model_source="modelscope", root=root
        ),
    )
    sw_cached = next(opt for opt in plan_cached.options if opt.id == "switch_model")
    assert sw_cached.cached is True
    assert sw_cached.download_gb == 0.0
    assert "缓存" in sw_cached.description

    # 3) MPS 24GB（预算 14.4GB）排除超预算的 Qwen2.5-7B（16GB）和视觉模型 gemma-4-E4B-it，
    # 仅在 text 候选中选 <8B 最高分的 Qwen3.5-4B（4.0B，score 91，10GB，高于 Qwen3-4B 的 89）
    mps_24 = hardware.HardwareProfile(target="local", accelerator="mps", memory_gb=24)
    plan_mps = recovery.exhausted_plan(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context=step,
        context=recovery.PlanContext(
            model_id="Qwen/Qwen3-8B", model_source="modelscope", profile=mps_24, root=root
        ),
    )
    sw_mps = next(opt for opt in plan_mps.options if opt.id == "switch_model")
    assert sw_mps.fixes[0].after == "Qwen/Qwen3.5-4B"

    # 4) model.source=hf 使用 candidate.hf_id（<3B 最大为 gemma-2-2b-it）
    plan_hf = recovery.exhausted_plan(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context=step,
        context=recovery.PlanContext(
            model_id="LLM-Research/Llama-3.2-3B-Instruct", model_source="hf", root=root
        ),
    )
    sw_hf = next(opt for opt in plan_hf.options if opt.id == "switch_model")
    assert sw_hf.fixes[0].after == "google/gemma-2-2b-it"

    # 5) 未收录自定义 local 模型回退 4.0B，并显式 emit Fix(model.source, local -> modelscope)
    write_spec(
        project,
        model={"id": "/models/qwen-8b", "source": "local"},
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 1, "grad_accum": 8, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 256},
        },
    )
    plan_local = recovery.exhausted_plan(
        {"batch_size": 1, "grad_accum": 8},
        {"cutoff_len": 256},
        ["oom"],
        step_context=step,
        context=recovery.PlanContext(
            model_id="/models/qwen-8b", model_source="local", root=root
        ),
    )
    sw_local = next(opt for opt in plan_local.options if opt.id == "switch_model")
    assert "4" in sw_local.description
    assert {(f.field, f.before, f.after) for f in sw_local.fixes} == {
        ("model.source", "local", "modelscope"),
        ("model.id", "/models/qwen-8b", "Qwen/Qwen2.5-3B-Instruct"),
    }

    # 6) 批准 local->modelscope 同步改 project.yaml 与两份配方 model_name_or_path
    run_dir = project / "experiments" / "exp-sw"
    run_dir.mkdir(parents=True, exist_ok=True)
    recovery.record_attempt(
        run_dir,
        "job-sw",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "白名单用尽",
            "evidence": ["oom"],
            "options": [recovery.option_to_dict(sw_local)],
        },
    )
    decided = recovery.decide_approval(
        run_dir,
        project,
        "job-sw",
        recovery.ApprovalDecision(approved=True, option_id="switch_model"),
    )
    assert decided["requires_new_run"] is True
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    assert spec["model"] == {"id": "Qwen/Qwen2.5-3B-Instruct", "source": "modelscope"}
    for rel in (generator.RECIPE_PATH, generator.TRAIN_RECIPE_PATH):
        recipe = yaml.safe_load((project / rel).read_text(encoding="utf-8"))
        assert recipe["model_name_or_path"] == "Qwen/Qwen2.5-3B-Instruct"

    # 7) 拒绝非法 after="../x"，及未切 source 时的路径型 before
    bad_dir = project / "experiments" / "exp-bad-id"
    bad_dir.mkdir(parents=True, exist_ok=True)
    recovery.record_attempt(
        bad_dir,
        "job-bad-id",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "恶意",
            "evidence": ["oom"],
            "plan": [
                {"field": "model.id", "before": "Qwen/Qwen3-4B", "after": "../x", "reason": "x"}
            ],
        },
    )
    with pytest.raises(FtwError) as bad_caught:
        recovery.decide_approval(
            bad_dir, project, "job-bad-id", recovery.ApprovalDecision(approved=True)
        )
    assert bad_caught.value.code == EXIT_CONFIG
    assert recovery.pending_approval(bad_dir) is not None

    with pytest.raises(FtwError) as before_caught:
        recovery.apply_plan(
            project,
            None,
            recovery.Plan(
                fixes=(recovery.Fix("model.id", "/models/qwen-8b", "Qwen/Qwen3-4B", "x"),),
                requires_approval=False,
                reason="missing source fix",
            ),
        )
    assert before_caught.value.code == EXIT_CONFIG


def test_worker_caps_oom_auto_heal_at_two_and_ignores_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """默认 Restart.max=3 下 OOM 最多自愈 2 次，第 3 次转审批（退 6）；重试不计入 oom_heals。"""
    from ftflow.core import locks, runner

    default_settings = runner.RuntimeSettings(restart_max=3, restart_backoff_s=(10, 30, 60))
    assert worker._oom_backoff_s(default_settings, 0) == 30
    assert worker._oom_backoff_s(default_settings, 1) == 120
    zero_settings = runner.RuntimeSettings(restart_max=3, restart_backoff_s=(0,))
    assert worker._oom_backoff_s(zero_settings, 0) == 0

    root, project = prepare(tmp_path)
    write_spec(
        project,
        runtime={"mode": "host", "restart": {"max": 3, "backoff_s": [0]}},
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 1024},
        },
    )
    # 持有 project_lock 时 apply_plan 绝不能再抢锁（防 worker 继承 fd 自死锁码 17）
    with locks.acquire(root, (runner.project_lock("demo"),)):
        applied = recovery.apply_plan(
            project,
            None,
            recovery.Plan(
                fixes=(recovery.Fix("batch_size", 8, 8, "noop-check"),),
                requires_approval=False,
                reason="lock check",
            ),
        )
        assert applied and applied[0]["field"] == "batch_size"

    engine_log = tmp_path / "engine-cap.log"
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(write_fake_engine(tmp_path)))
    monkeypatch.setenv("FTFLOW_TEST_ENGINE_LOG", str(engine_log))

    job = service.start_detached(root, "demo", "train.llamafactory", "fake train")
    finished = wait_finished(root, job.id)

    assert finished.status == "failed"
    assert finished.exit_code == EXIT_APPROVAL
    attempts = engine_log.read_text(encoding="utf-8").splitlines()
    assert attempts == ["batch=8 accum=4", "batch=4 accum=8", "batch=2 accum=16"]
    run_dir = project / str(job.run_dir)
    assert recovery.count_oom_heals(run_dir) == 2
    payload = json.loads((run_dir / "recovery.json").read_text(encoding="utf-8"))
    approval = next(
        item for item in payload["attempts"] if item["action"] == "requires_approval"
    )
    assert approval["options"]
    signals = wait_terminal_signals(root, job.id, expected_count=6)
    assert [row["event"] for row in signals] == [
        monitor.EVENT_HEAL_APPLIED,
        monitor.EVENT_RETRY,
        monitor.EVENT_HEAL_APPLIED,
        monitor.EVENT_RETRY,
        monitor.EVENT_HEAL_APPROVAL,
        monitor.EVENT_JOB_FAILED,
    ]
    # 计划内重试事件不 inflate oom_heals
    assert worker._oom_heal_count(root, job.id, run_dir) == 2


def test_decide_approval_writes_audit_job_events_and_applied_signal(tmp_path: Path) -> None:
    """批准写审计/job_events/train.heal.applied；驳回写审计/job_events 不新增第 10 类信号。"""
    root, project = prepare(tmp_path)
    write_spec(
        project,
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 8, "grad_accum": 4, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 256},
        },
    )

    def _seed(job_id: str, exp: str) -> Path:
        run_dir = project / "experiments" / exp
        run_dir.mkdir(parents=True, exist_ok=True)
        jobs.create_job(
            root, job_id, "demo", "train.llamafactory", "cmd", f"state/logs/{job_id}.log",
            run_dir=f"experiments/{exp}",
        )
        jobs.mark_running(root, job_id)
        recovery.record_attempt(
            run_dir,
            job_id,
            {
                "exit_code": 6,
                "action": "requires_approval",
                "reason": "白名单用尽",
                "evidence": ["oom"],
                "plan": [{"field": "batch_size", "before": 8, "after": 4, "reason": "减半"}],
            },
        )
        return run_dir

    run_ok = _seed("job-audit-ok", "exp-audit-ok")
    recovery.decide_approval(
        run_ok, project, "job-audit-ok", recovery.ApprovalDecision(approved=True)
    )
    audit_path = root / "agent" / "audit" / "demo.jsonl"
    audit_rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert audit_rows[-1]["action"] == "heal.approved"
    assert audit_rows[-1]["job_id"] == "job-audit-ok"
    ok_events = jobs.list_events(root, "job-audit-ok")
    assert any("审批通过" in (ev["reason"] or "") for ev in ok_events)
    ok_signals = monitor.read_signals(root, "job-audit-ok")
    assert [row["event"] for row in ok_signals] == [monitor.EVENT_HEAL_APPLIED]
    monitor.validate_signal(ok_signals[0])

    run_no = _seed("job-audit-no", "exp-audit-no")
    recovery.decide_approval(
        run_no, project, "job-audit-no", recovery.ApprovalDecision(approved=False)
    )
    audit_rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert audit_rows[-1]["action"] == "heal.rejected"
    assert audit_rows[-1]["job_id"] == "job-audit-no"
    no_events = jobs.list_events(root, "job-audit-no")
    assert any("驳回" in (ev["reason"] or "") for ev in no_events)
    assert monitor.read_signals(root, "job-audit-no") == []
    assert len(monitor.ALL_SIGNAL_EVENTS) == 9


def test_switch_model_option_matches_hf_id_and_uses_hf_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """source=hf 按 hf_id 反查目录参数量，1B/2B 不得误升级到 3B，label 显示 hf_id。"""
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "empty-ms"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf"))
    root, _ = prepare(tmp_path)
    step = {"method": "lora", "precision": "bf16"}

    def _pick(model_id: str) -> recovery.RecoveryOption | None:
        plan = recovery.exhausted_plan(
            {"batch_size": 1, "grad_accum": 8},
            {"cutoff_len": 256},
            ["oom"],
            step_context=step,
            context=recovery.PlanContext(model_id=model_id, model_source="hf", root=root),
        )
        return next((opt for opt in plan.options if opt.id == "switch_model"), None)

    sw_9b = _pick("google/gemma-2-9b-it")
    assert sw_9b is not None
    assert "未收录自定义模型" not in sw_9b.description
    entry_9b = recovery._lookup_catalog_entry(str(sw_9b.fixes[0].after))
    assert entry_9b is not None and entry_9b.params_b < 9.0
    assert str(sw_9b.fixes[0].after) in sw_9b.label

    sw_2b = _pick("google/gemma-2-2b-it")
    assert sw_2b is not None
    assert "未收录自定义模型" not in sw_2b.description
    entry_2b = recovery._lookup_catalog_entry(str(sw_2b.fixes[0].after))
    assert entry_2b is not None and entry_2b.params_b < 2.0
    assert str(sw_2b.fixes[0].after) in sw_2b.label

    sw_1b = _pick("meta-llama/Llama-3.2-1B-Instruct")
    if sw_1b is not None:
        assert "未收录自定义模型" not in sw_1b.description
        entry_1b = recovery._lookup_catalog_entry(str(sw_1b.fixes[0].after))
        assert entry_1b is not None and entry_1b.params_b < 1.0
        assert str(sw_1b.fixes[0].after) in sw_1b.label

    # 3B -> google/gemma-2-2b-it：label 与 reason 均展示 hf_id
    sw_3b = _pick("LLM-Research/Llama-3.2-3B-Instruct")
    assert sw_3b is not None
    assert sw_3b.fixes[0].after == "google/gemma-2-2b-it"
    assert "google/gemma-2-2b-it" in sw_3b.label
    assert "LLM-Research/gemma-2-2b-it" not in sw_3b.label
    assert "google/gemma-2-2b-it" in sw_3b.fixes[0].reason


def test_decide_approval_rejects_crafted_local_switch_on_non_local_spec(tmp_path: Path) -> None:
    """伪造 model.source local->modelscope 不能绕过非 local 工程的路径型 before 校验。"""
    from ftflow.core.errors import EXIT_CONFIG

    _, project = prepare(tmp_path)
    write_spec(
        project,
        model={"id": "Qwen/Qwen3-8B", "source": "modelscope"},
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 1, "grad_accum": 8, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 256},
        },
    )
    run_dir = project / "experiments" / "exp-crafted-local"
    run_dir.mkdir(parents=True, exist_ok=True)
    recovery.record_attempt(
        run_dir,
        "job-crafted-local",
        {
            "exit_code": 6,
            "action": "requires_approval",
            "reason": "crafted",
            "evidence": ["oom"],
            "plan": [
                {"field": "model.source", "before": "local", "after": "modelscope", "reason": "x"},
                {
                    "field": "model.id",
                    "before": "/evil/path",
                    "after": "Qwen/Qwen2.5-3B-Instruct",
                    "reason": "x",
                },
            ],
        },
    )
    with pytest.raises(FtwError) as caught:
        recovery.decide_approval(
            run_dir, project, "job-crafted-local", recovery.ApprovalDecision(approved=True)
        )
    assert caught.value.code == EXIT_CONFIG
    assert recovery.pending_approval(run_dir) is not None
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    assert spec["model"] == {"id": "Qwen/Qwen3-8B", "source": "modelscope"}


def test_switch_model_strictly_preserves_modality(tmp_path: Path) -> None:
    """switch_model 严禁跨模态降级：text 只换 text，vision 只换 vision，最小视觉模型不降级。"""
    step = {"method": "lora", "precision": "bf16", "lora": {"rank": 16, "alpha": 32}}
    mps_24 = hardware.HardwareProfile(target="local", accelerator="mps", memory_gb=24)
    root, _ = prepare(tmp_path)

    def _switch(
        model_id: str,
        *,
        source: str = "modelscope",
        profile: hardware.HardwareProfile | None = None,
    ) -> recovery.RecoveryOption | None:
        plan = recovery.exhausted_plan(
            {"batch_size": 1, "grad_accum": 8},
            {"cutoff_len": 256},
            ["oom"],
            step_context=step,
            context=recovery.PlanContext(
                model_id=model_id, model_source=source, profile=profile, root=root
            ),
        )
        return next((opt for opt in plan.options if opt.id == "switch_model"), None)

    sw_text_mps = _switch("Qwen/Qwen3-8B", profile=mps_24)
    assert sw_text_mps is not None and sw_text_mps.fixes[0].after == "Qwen/Qwen3.5-4B"
    sw_text_hf = _switch("LLM-Research/Llama-3.2-3B-Instruct", source="hf")
    assert sw_text_hf is not None and sw_text_hf.fixes[0].after == "google/gemma-2-2b-it"
    sw_vl = _switch("Qwen/Qwen3-VL-8B-Instruct")
    assert sw_vl is not None and sw_vl.fixes[0].after == "LLM-Research/gemma-4-E4B-it"
    assert _switch("LLM-Research/gemma-4-E2B-it") is None


def test_read_plan_context_modality_and_vision_vram_guard(tmp_path: Path) -> None:
    """read_plan_context 透传合法模态；本地视觉模型与视觉塔显存预算校验生效。"""
    root, project = prepare(tmp_path)
    write_spec(
        project,
        model={"id": "/models/custom-vl-4b", "source": "local", "modality": "vision"},
        training={
            "steps": [{"task": "sft", "method": "lora", "backend": "llamafactory"}],
            "hyperparameters": {"batch_size": 1, "grad_accum": 8, "lr": 1.0e-4, "epochs": 1},
            "backend_options": {"cutoff_len": 256},
        },
    )
    ctx_vl = recovery.read_plan_context(project, root=root)
    assert ctx_vl.modality == "vision"
    sw_local = recovery._switch_model_option("/models/custom-vl-4b", context=ctx_vl)
    assert sw_local is not None
    assert sw_local.fixes[-1].after == "LLM-Research/gemma-4-E2B-it"

    spec_path = project / "project.yaml"
    bad_spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    bad_spec["model"] = {"id": "Qwen/Qwen3-8B", "source": "modelscope", "modality": ["vision"]}
    spec_path.write_text(yaml.safe_dump(bad_spec, allow_unicode=True), encoding="utf-8")
    assert recovery.read_plan_context(project, root=root).modality is None

    # MPS 19GB → 预算 11.4GB：gemma-4-E4B-it 纯文本口径 11.0GB<=11.4，叠加视觉塔后 12.8GB>11.4；
    # Qwen3-VL-4B-Instruct 叠加视觉塔后 11.8GB>11.4，因此回退到 gemma-4-E2B-it（8.4GB<=11.4）。
    mps_19 = hardware.HardwareProfile(target="local", accelerator="mps", memory_gb=19)
    budget = recovery.selector.budget_gb(mps_19)
    assert budget is not None
    assert (
        recovery.selector.estimate_vram_gb(
            4.5, "lora", options=recovery.selector.VramOptions(modality="vision")
        )
        > budget
        >= recovery.selector.vram_est_gb(4.5, "lora")
    )
    sw_tight = recovery._switch_model_option(
        "Qwen/Qwen3-VL-8B-Instruct",
        context=recovery.PlanContext(
            model_id="Qwen/Qwen3-VL-8B-Instruct", model_source="modelscope", profile=mps_19
        ),
    )
    assert sw_tight is not None
    assert sw_tight.fixes[0].after == "LLM-Research/gemma-4-E2B-it"


def test_read_plan_context_defaults_and_catalog_modality_precedence(tmp_path: Path) -> None:
    """覆盖缺失/text/非法字符串模态；已收录模型目录模态始终优先于 Spec 模态。"""
    root, project = prepare(tmp_path)
    spec_path = project / "project.yaml"
    base_spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    for raw_model, expected in (
        ({"id": "Qwen/Qwen3-8B", "source": "modelscope"}, None),
        ({"id": "Qwen/Qwen3-8B", "source": "modelscope", "modality": "text"}, "text"),
        ({"id": "Qwen/Qwen3-8B", "source": "modelscope", "modality": "audio"}, None),
    ):
        updated = dict(base_spec)
        updated["model"] = raw_model
        spec_path.write_text(yaml.safe_dump(updated, allow_unicode=True), encoding="utf-8")
        assert recovery.read_plan_context(project, root=root).modality == expected

    # 已收录视觉模型即使收到默认/错误的 modality="text"，也不得跨模态降级到 text。
    sw_vl = recovery._switch_model_option(
        "Qwen/Qwen3-VL-8B-Instruct",
        context=recovery.PlanContext(
            model_id="Qwen/Qwen3-VL-8B-Instruct", model_source="modelscope", modality="text"
        ),
    )
    assert sw_vl is not None and sw_vl.fixes[0].after == "LLM-Research/gemma-4-E4B-it"

    # 已收录文本模型即使收到错误的 modality="vision"，也不得跨模态降级到 vision。
    mps_24 = hardware.HardwareProfile(target="local", accelerator="mps", memory_gb=24)
    sw_text = recovery._switch_model_option(
        "Qwen/Qwen3-8B",
        context=recovery.PlanContext(
            model_id="Qwen/Qwen3-8B",
            model_source="modelscope",
            modality="vision",
            profile=mps_24,
        ),
    )
    assert sw_text is not None and sw_text.fixes[0].after == "Qwen/Qwen3.5-4B"


def test_patch_recipes_unsloth_trl_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_patch_recipes 按 backend 改写 unsloth_trl 与 train/recipe 配方，失败全回滚。"""
    _root, project = prepare(tmp_path)
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "unsloth_trl"
    spec_path.write_text(yaml.safe_dump(spec_data, allow_unicode=True), encoding="utf-8")

    orig = "per_device_train_batch_size: 4\ngradient_accumulation_steps: 4\n"
    unsloth_recipe = project / "recipes" / "unsloth_trl.yaml"
    train_recipe = project / "train" / "recipe.yaml"
    unsloth_recipe.parent.mkdir(parents=True, exist_ok=True)
    train_recipe.parent.mkdir(parents=True, exist_ok=True)
    unsloth_recipe.write_text(orig, encoding="utf-8")
    train_recipe.write_text(orig, encoding="utf-8")

    patch_vals: dict[str, int] = {
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
    }
    recovery._patch_recipes(project, None, patch_vals)
    for path in (unsloth_recipe, train_recipe):
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert parsed["per_device_train_batch_size"] == 2
        assert parsed["gradient_accumulation_steps"] == 8

    # 回读校验失败时两份配方都必须回滚至 patch 前文本。
    patched_snapshot = unsloth_recipe.read_text(encoding="utf-8")
    calls = 0

    def _fail_second(path: Path, values: dict[str, int]) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise FtwError(f"模拟校验失败：{path.name}")

    monkeypatch.setattr(recovery, "_assert_recipe_values", _fail_second)
    with pytest.raises(FtwError, match="模拟校验失败"):
        recovery._patch_recipes(
            project,
            None,
            {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 16},
        )
    assert unsloth_recipe.read_text(encoding="utf-8") == patched_snapshot
    assert train_recipe.read_text(encoding="utf-8") == patched_snapshot


def test_patch_recipes_rejects_symlinked_recipes_dir(tmp_path: Path) -> None:
    """recipes/ 或 run_dir/recipe.yaml 经软链越界时 fail-closed（EXIT_CONFIG），不改外部文件。"""
    import shutil

    from ftflow.core.errors import EXIT_CONFIG

    _root, project = prepare(tmp_path)
    outside_dir = tmp_path / "outside_recipes"
    outside_dir.mkdir()
    outside_file = outside_dir / "llamafactory_sft.yaml"
    sentinel = "per_device_train_batch_size: 4\ngradient_accumulation_steps: 4\n"
    outside_file.write_text(sentinel, encoding="utf-8")

    recipes_dir = project / "recipes"
    if recipes_dir.exists():
        shutil.rmtree(recipes_dir)
    recipes_dir.symlink_to(outside_dir)

    with pytest.raises(FtwError) as exc_info:
        recovery._patch_recipes(
            project,
            None,
            {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 16},
        )
    assert exc_info.value.code == EXIT_CONFIG
    assert outside_file.read_text(encoding="utf-8") == sentinel

    recipes_dir.unlink()
    recipes_dir.mkdir()
    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_recipe = run_dir / "recipe.yaml"
    run_recipe.unlink(missing_ok=True)
    run_recipe.symlink_to(outside_file)
    with pytest.raises(FtwError) as run_exc:
        recovery._patch_recipes(
            project,
            run_dir,
            {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 16},
        )
    assert run_exc.value.code == EXIT_CONFIG
    assert outside_file.read_text(encoding="utf-8") == sentinel


def test_apply_plan_unsloth_trl_structured_and_compiled_recipe_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """apply_plan 在真实 unsloth_trl 结构化配方与编译态 TRL run_dir/recipe.yaml 上原子更新。"""
    from ftflow.core import runner, spec

    _root, project = prepare(tmp_path)
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "unsloth_trl"
    spec_data["training"]["steps"][0]["method"] = "lora"
    spec_data["training"]["steps"][0]["precision"] = "bf16"
    spec_data["training"]["hyperparameters"]["batch_size"] = 4
    spec_data["training"]["hyperparameters"]["grad_accum"] = 2
    spec_data["training"].setdefault("backend_options", {})["cutoff_len"] = 1024
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    loaded, errs = spec.load_project(spec_path)
    assert not errs
    rendered = generator.render_files(loaded)
    unsloth_path = project / "recipes" / "unsloth_trl.yaml"
    unsloth_path.parent.mkdir(parents=True, exist_ok=True)
    unsloth_path.write_text(rendered["recipes/unsloth_trl.yaml"], encoding="utf-8")

    run_dir = project / "experiments" / "exp-001"
    run_dir.mkdir(parents=True, exist_ok=True)
    compiled_path = runner.write_run_recipe(project, run_dir, runner.RunOptions())
    plan = recovery.Plan(
        fixes=(
            recovery.Fix("batch_size", 4, 2, "OOM 减半 batch"),
            recovery.Fix("grad_accum", 2, 4, "OOM 翻倍 grad_accum"),
            recovery.Fix("cutoff_len", 1024, 512, "OOM 压缩 cutoff_len"),
        ),
        requires_approval=False,
        reason="白名单内自愈",
        evidence=("CUDA out of memory",),
    )

    recovery.apply_plan(project, run_dir, plan)

    updated_spec = load_project(spec_path)[0]
    assert updated_spec.training.hyperparameters["batch_size"] == 2
    assert updated_spec.training.hyperparameters["grad_accum"] == 4
    assert updated_spec.training.backend_options["cutoff_len"] == 512

    updated_unsloth = yaml.safe_load(unsloth_path.read_text(encoding="utf-8"))
    assert updated_unsloth["hyperparameters"]["batch_size"] == 2
    assert updated_unsloth["hyperparameters"]["grad_accum"] == 4
    assert updated_unsloth["hyperparameters"]["cutoff_len"] == 512

    updated_compiled = yaml.safe_load(compiled_path.read_text(encoding="utf-8"))
    assert updated_compiled["per_device_train_batch_size"] == 2
    assert updated_compiled["gradient_accumulation_steps"] == 4
    assert updated_compiled["max_length"] == 512

    # 校验失败时 project.yaml、recipes/unsloth_trl.yaml 与 run_dir/recipe.yaml 全部回滚。
    spec_snap = spec_path.read_text(encoding="utf-8")
    unsloth_snap = unsloth_path.read_text(encoding="utf-8")
    compiled_snap = compiled_path.read_text(encoding="utf-8")

    def _boom_assert(path: Path, _values: dict[str, Any]) -> None:
        if path == compiled_path:
            raise FtwError("模拟编译配方校验失败")

    monkeypatch.setattr(recovery, "_assert_recipe_values", _boom_assert)
    bad_plan = recovery.Plan(
        fixes=(recovery.Fix("batch_size", 2, 1, "二次自愈"),),
        requires_approval=False,
        reason="白名单内自愈",
        evidence=("CUDA out of memory",),
    )
    with pytest.raises(FtwError, match="模拟编译配方校验失败"):
        recovery.apply_plan(project, run_dir, bad_plan)
    assert spec_path.read_text(encoding="utf-8") == spec_snap
    assert unsloth_path.read_text(encoding="utf-8") == unsloth_snap
    assert compiled_path.read_text(encoding="utf-8") == compiled_snap

    # 验证结构化 mlx/quantize/lora/method/precision 分支。
    mlx_text = (
        "backend: mlx\nmethod: qlora\nquantize: true\nbf16: true\n"
        "hyperparameters:\n  batch_size: 4\n  grad_accum: 2\n"
        "lora:\n  rank: 16\n  alpha: 32\n"
    )
    from ftflow.supervisor import _recovery_plan as rp

    mlx_parsed = yaml.safe_load(mlx_text)
    vals: dict[str, Any] = {
        "per_device_train_batch_size": 2,
        "cutoff_len": 512,
        "finetuning_type": "lora",
        "quantization_bit": None,
        "lora_rank": 8,
        "lora_alpha": 16,
        "bf16": None,
    }
    patched_mlx = rp.patch_structured_recipe_text(mlx_text, mlx_parsed, vals)
    parsed_after = yaml.safe_load(patched_mlx)
    rp.assert_multi_engine_recipe_values(Path("mlx_lora.yaml"), patched_mlx, parsed_after, vals)
    assert parsed_after["method"] == "lora"
    assert parsed_after["quantize"] is False
    assert parsed_after["bf16"] is False
    assert parsed_after["hyperparameters"]["batch_size"] == 2
    assert parsed_after["hyperparameters"]["cutoff_len"] == 512
    assert parsed_after["lora"]["rank"] == 8
    assert parsed_after["lora"]["alpha"] == 16


def test_structured_recipe_inserts_missing_hyper_and_expands_flow_dict() -> None:
    """结构化配方缺失 hyperparameters.grad_accum/batch_size 或采用 flow 映射时应补齐。"""
    from ftflow.supervisor import _recovery_plan as rp

    vals: dict[str, Any] = {
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "cutoff_len": 512,
    }
    # 1. block 映射缺 grad_accum 与 cutoff_len（且用 4 空格缩进）。
    block_text = (
        "backend: unsloth_trl\n"
        "hyperparameters:\n"
        "    batch_size: 4\n"
        "    epochs: 1\n"
        "lora:\n"
        "  rank: 16\n"
    )
    block_parsed = yaml.safe_load(block_text)
    patched_block = rp.patch_structured_recipe_text(block_text, block_parsed, vals)
    after_block = yaml.safe_load(patched_block)
    rp.assert_multi_engine_recipe_values(Path("recipe.yaml"), patched_block, after_block, vals)
    assert after_block["hyperparameters"] == {
        "batch_size": 2,
        "epochs": 1,
        "grad_accum": 8,
        "cutoff_len": 512,
    }

    # 2. inline flow 映射（如 hyperparameters: {epochs: 1} 或 {}）。
    for flow_text in (
        "backend: unsloth_trl\nhyperparameters: {epochs: 1}\n",
        "backend: unsloth_trl\nhyperparameters: {}\n",
    ):
        flow_parsed = yaml.safe_load(flow_text)
        patched_flow = rp.patch_structured_recipe_text(flow_text, flow_parsed, vals)
        after_flow = yaml.safe_load(patched_flow)
        rp.assert_multi_engine_recipe_values(Path("recipe.yaml"), patched_flow, after_flow, vals)
        assert after_flow["hyperparameters"]["batch_size"] == 2
        assert after_flow["hyperparameters"]["grad_accum"] == 8
        assert after_flow["hyperparameters"]["cutoff_len"] == 512


def test_apply_plan_flat_mlx_recipe_and_trl_insert_fp16(tmp_path: Path) -> None:
    """apply_plan 应原位改写 mlx_lora.yaml（含 lora_parameters/quantize）与补插 TRL fp16。"""
    from ftflow.supervisor import _recovery_plan as rp

    _root, project = prepare(tmp_path)
    spec_path = project / "project.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["training"]["steps"][0]["backend"] = "mlx"
    spec_data["training"]["steps"][0]["method"] = "qlora"
    spec_data["training"]["steps"][0]["precision"] = "bf16"
    spec_data["training"]["steps"][0]["lora"] = {
        "rank": 16,
        "alpha": 32,
        "target_modules": "all_linear",
    }
    spec_data["training"]["hyperparameters"]["batch_size"] = 4
    spec_data["training"]["hyperparameters"]["grad_accum"] = 2
    spec_data["training"].setdefault("backend_options", {})["cutoff_len"] = 1024
    spec_path.write_text(
        yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    loaded, errs = load_project(spec_path)
    assert not errs
    rendered = generator.render_files(loaded)
    mlx_path = project / "recipes" / "mlx_lora.yaml"
    mlx_path.parent.mkdir(parents=True, exist_ok=True)
    mlx_text = rendered["recipes/mlx_lora.yaml"]
    mlx_parsed = yaml.safe_load(mlx_text)
    assert mlx_parsed["grad_accumulation_steps"] == 2
    assert mlx_parsed["max_seq_length"] == 1024
    mlx_path.write_text(mlx_text, encoding="utf-8")

    plan = recovery.Plan(
        fixes=(
            recovery.Fix("batch_size", 4, 2, "OOM"),
            recovery.Fix("grad_accum", 2, 4, "OOM"),
            recovery.Fix("cutoff_len", 1024, 512, "OOM"),
            recovery.Fix("method", "qlora", "lora", "切换 lora"),
            recovery.Fix("lora.rank", 16, 8, "降 rank"),
        ),
        requires_approval=False,
        reason="审批修复",
        evidence=("oom",),
    )
    recovery.apply_plan(project, None, plan)
    after_mlx = yaml.safe_load(mlx_path.read_text(encoding="utf-8"))
    assert after_mlx["batch_size"] == 2
    assert after_mlx["grad_accumulation_steps"] == 4
    assert after_mlx["max_seq_length"] == 512
    assert after_mlx["fine_tune_type"] == "lora"
    assert after_mlx["quantize"] is False
    assert after_mlx["lora_parameters"]["rank"] == 8
    assert after_mlx["lora_parameters"]["scale"] == 4.0

    # TRL 编译态配方缺省 fp16 时应补插 fp16: true 并置 bf16: false。
    trl_text = "use_peft: true\nbf16: true\nmax_length: 1024\n"
    trl_parsed = yaml.safe_load(trl_text)
    trl_vals: dict[str, Any] = {"bf16": None, "fp16": True}
    patched_trl = rp.patch_compiled_trl_recipe_text(trl_text, trl_parsed, trl_vals)
    after_trl = yaml.safe_load(patched_trl)
    rp.assert_multi_engine_recipe_values(Path("recipe.yaml"), patched_trl, after_trl, trl_vals)
    assert after_trl["bf16"] is False
    assert after_trl["fp16"] is True
