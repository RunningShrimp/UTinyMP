"""monitor 评估器与诊断规则表的测试（REQ-OPS-001/002；05-ops §3/§3.3）。"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ftflow.core import errors, jobs
from ftflow.core.workspace import new_project
from ftflow.supervisor import monitor
from ftflow.supervisor.monitor import rules

# ---------------------------------------------------------------------------
# 夹具：一个 running 任务 + 可控指标日志
# ---------------------------------------------------------------------------


def _make_running_job(workspace: Path, job_id: str = "job-mon-1") -> jobs.Job:
    log_path = f"state/logs/{job_id}.log"
    abs_log = workspace / log_path
    abs_log.parent.mkdir(parents=True, exist_ok=True)
    abs_log.write_text("", encoding="utf-8")
    job = jobs.create_job(
        workspace, job_id, "demo", "train", "cmd", log_path,
        run_dir="experiments/exp-001",
    )
    jobs.mark_running(workspace, job_id)
    return job


def _write_metrics(workspace: Path, job_id: str, rows: list[dict]) -> None:
    path = workspace / f"state/logs/{job_id}.log"
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(str(row) + "\n")


def _signals(workspace: Path, job_id: str) -> list[dict]:
    path = monitor.signals_path(workspace, job_id)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---------------------------------------------------------------------------
# rules：纯函数（05 §3.3 七行各一正一反）
# ---------------------------------------------------------------------------


def test_rules_loss_swing_detects_oscillation() -> None:
    points = [{"loss": v} for v in (2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0)]
    alerts = rules.evaluate(points)
    assert any(alert.rule_id == "R-LOSS-SWING" for alert in alerts)


def test_rules_loss_swing_ignores_smooth_decline() -> None:
    points = [{"loss": 3.0 - i * 0.2} for i in range(9)]
    assert not any(alert.rule_id == "R-LOSS-SWING" for alert in rules.evaluate(points))


def test_rules_overfit_needs_two_consecutive_rises_and_falling_train() -> None:
    evals = [{"eval_loss": v, "loss": 1.0 - i * 0.05}
             for i, v in enumerate((1.0, 0.9, 0.95, 1.05))]
    alerts = rules.evaluate(evals)
    assert any(alert.rule_id == "R-OVERFIT" for alert in alerts)
    # train 也在涨：不算过拟合（更像欠拟合/数据问题）
    rising_train = [{"eval_loss": v, "loss": 0.5 + i * 0.05}
                    for i, v in enumerate((1.0, 0.9, 0.95, 1.05))]
    assert not any(alert.rule_id == "R-OVERFIT" for alert in rules.evaluate(rising_train))


def test_rules_nan_loss_is_error() -> None:
    points = [{"loss": 1.0}] * 4 + [{"loss": float("nan")}]
    alerts = rules.evaluate(points)
    nan = [a for a in alerts if a.rule_id == "R-NAN-LOSS"]
    assert len(nan) == 1 and nan[0].severity == "error"


def test_rules_grad_explosion_needs_baseline() -> None:
    points = [{"grad_norm": 0.5}] * 6 + [{"grad_norm": 9.0}, {"grad_norm": 8.0},
                                         {"grad_norm": 7.0}]
    alerts = rules.evaluate(points)
    assert any(alert.rule_id == "R-GRAD-NORM" for alert in alerts)
    # 全程都大（无基线可超）：不报爆炸
    flat_big = [{"grad_norm": 9.0}] * 9
    assert not any(alert.rule_id == "R-GRAD-NORM" for alert in rules.evaluate(flat_big))


def test_rules_eval_flat_suggests_data_stage() -> None:
    points = [{"eval_loss": 1.0 + i * 0.001} for i in range(6)]
    alerts = rules.evaluate(points)
    flat = [a for a in alerts if a.rule_id == "R-EVAL-FLAT"]
    assert len(flat) == 1 and "数据" in flat[0].suggestion


def test_rules_vram_premark_needs_both_values() -> None:
    alerts = rules.evaluate([], vram_peak_mib=9500.0, vram_total_mib=10000.0)
    assert any(alert.rule_id == "R-VRAM-PRE" for alert in alerts)
    # 缺总量（MPS/缓存无）：恒「缺」不误报
    assert not any(
        alert.rule_id == "R-VRAM-PRE" for alert in rules.evaluate([], vram_peak_mib=9500.0)
    )


def test_rules_tokens_drop_skips_when_missing() -> None:
    # #18：tokens_per_s 无解析口径 → 恒「缺」，不误报
    assert not any(alert.rule_id == "R-TPS-DROP" for alert in rules.evaluate([]))
    values = [100.0, 100.0, 100.0, 40.0]
    points = [{"tokens_per_s": v} for v in values]
    alerts = rules.evaluate(points)
    assert any(alert.rule_id == "R-TPS-DROP" for alert in alerts)


# ---------------------------------------------------------------------------
# append_signal：抑制窗口与 seq 单调
# ---------------------------------------------------------------------------


def test_append_signal_suppresses_same_dedup_key_within_window(tmp_path: Path) -> None:
    moment = datetime(2026, 11, 15, 10, 0, 0, tzinfo=UTC)
    assert monitor.append_signal(
        tmp_path, "job-1", monitor.EVENT_ALERT,
        {"signal": "loss_swing", "dedup_key": "loss_swing"},
        dedup_key="loss_swing", now=moment,
    )
    # 5 分钟后同键：抑制（窗口 600s）
    assert not monitor.append_signal(
        tmp_path, "job-1", monitor.EVENT_ALERT,
        {"signal": "loss_swing", "dedup_key": "loss_swing"},
        dedup_key="loss_swing", now=moment + timedelta(seconds=300),
    )
    # 20 分钟后同键：窗口外，写第二行
    assert monitor.append_signal(
        tmp_path, "job-1", monitor.EVENT_ALERT,
        {"signal": "loss_swing", "dedup_key": "loss_swing"},
        dedup_key="loss_swing", now=moment + timedelta(seconds=1200),
    )
    rows = monitor._read_rows(monitor.signals_path(tmp_path, "job-1"))
    assert [row["seq"] for row in rows] == [1, 2]


def test_append_signal_dedup_key_scoped_per_event(tmp_path: Path) -> None:
    moment = datetime(2026, 11, 15, 10, 0, 0, tzinfo=UTC)
    assert monitor.append_signal(
        tmp_path, "job-1", monitor.EVENT_ALERT,
        {"signal": "loss_swing", "dedup_key": "loss_swing"},
        dedup_key="loss_swing", now=moment,
    )
    # 同 dedup_key 不同事件：不互相抑制
    assert monitor.append_signal(
        tmp_path, "job-1", monitor.EVENT_RETRY,
        {"attempt": 1, "delay_s": 10, "reason": "瞬时故障重试", "dedup_key": "loss_swing"},
        dedup_key="loss_swing", now=moment,
    )


# ---------------------------------------------------------------------------
# evaluate_job / poll：端到端（REQ-OPS-001：只产信号，绝不碰进程）
# ---------------------------------------------------------------------------


def test_evaluate_job_writes_alert_and_epoch_milestone(workspace: Path) -> None:
    job = _make_running_job(workspace)
    rows = [
        {"loss": 2.0, "epoch": 0.4},
        {"loss": 1.0, "epoch": 1.2},
    ]
    _write_metrics(workspace, job.id, rows)
    written = monitor.evaluate_job(workspace, job, epochs=2.0)
    signals = _signals(workspace, job.id)
    assert written, "至少写下一批信号"
    # epoch 跨过 1：epoch_done 一条；60% 跨过 50% 档：progress 一条
    events = [row["event"] for row in signals]
    assert monitor.EVENT_MILESTONE_EPOCH in events
    assert monitor.EVENT_MILESTONE_PROGRESS in events
    # 再跑一轮：同游标不重复播报（幂等）
    monitor.evaluate_job(workspace, job, epochs=2.0)
    events_second = [row["event"] for row in _signals(workspace, job.id)]
    assert events_second.count(monitor.EVENT_MILESTONE_EPOCH) == 1


def test_poll_emits_terminal_once_and_drops_from_tracked(workspace: Path) -> None:
    job = _make_running_job(workspace)
    first = monitor.poll(workspace)
    assert first["evaluated"] >= 1
    assert monitor._load_tracked(workspace) == [job.id]
    jobs.mark_finished(workspace, job.id, 0)
    second = monitor.poll(workspace)
    assert second["terminals"] == 1
    rows = _signals(workspace, job.id)
    assert rows[-1]["event"] == monitor.EVENT_JOB_FINISHED
    # 第三轮：已出跟踪清单，不重复补发
    third = monitor.poll(workspace)
    assert third["terminals"] == 0


def test_poll_never_signals_processes(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-OPS-001：监控检出告警也绝不发信号/杀进程（R1）。"""
    job = _make_running_job(workspace)
    _write_metrics(workspace, job.id, [{"loss": 2.0}, {"loss": 1.0},
                                       {"loss": 2.0}, {"loss": 1.0},
                                       {"loss": 2.0}, {"loss": 1.0},
                                       {"loss": 2.0}, {"loss": 1.0},
                                       {"loss": 2.0}])
    kill_calls: list[tuple] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: kill_calls.append((pid, sig)))
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("monitor 调用了 subprocess")),
    )
    monitor.poll(workspace)
    assert kill_calls == []
    signals = _signals(workspace, job.id)
    assert all(row["event"] != monitor.EVENT_HEAL_APPLIED for row in signals)


def test_evaluate_job_detects_overfit_and_spec_progress_milestones_end_to_end(
    workspace: Path,
) -> None:
    """PERF-04 端到端回归：eval_loss 触发 R-OVERFIT，真实 project.yaml(epochs=4) 触发 25/50/75%。"""
    project_dir = new_project(workspace, "demo", "客服问答", None)
    spec_path = project_dir / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["training"]["hyperparameters"]["epochs"] = 4
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    job = _make_running_job(workspace, "job-mon-e2e")
    _write_metrics(
        workspace,
        job.id,
        [
            {"loss": 2.0, "epoch": 0.5},
            {"eval_loss": 1.0, "epoch": 1.0},
            {"loss": 1.4, "epoch": 1.5},
            {"eval_loss": 1.1, "epoch": 2.0},
            {"loss": 0.9, "epoch": 2.5},
            {"eval_loss": 1.3, "epoch": 3.0},
        ],
    )
    written = monitor.evaluate_job(workspace, job)
    assert written
    signals = _signals(workspace, job.id)
    alert_signals = [
        row["signal"] for row in signals if row["event"] == monitor.EVENT_ALERT
    ]
    assert "eval_rising" in alert_signals
    pcts = [
        row["pct"] for row in signals if row["event"] == monitor.EVENT_MILESTONE_PROGRESS
    ]
    assert pcts == [25, 50, 75]
    assert set(monitor.JOB_TERMINAL_EVENTS) == {
        monitor.EVENT_JOB_FINISHED,
        monitor.EVENT_JOB_FAILED,
        monitor.EVENT_JOB_LOST,
    }


# ---------------------------------------------------------------------------
# ADR-0021：21 个退出码契约 + 9 类扁平事件载荷校验
# ---------------------------------------------------------------------------


def test_adr0021_exit_codes_and_backward_compatible_aliases() -> None:
    """REQ-M1-009：core.errors 暴露全部 21 个具名退出码、向后兼容别名与 URN。"""
    expected = {
        "EXIT_OK": 0,
        "EXIT_CONFIG": 2,
        "EXIT_PARSE": 3,
        "EXIT_SOURCE": 4,
        "EXIT_QUALITY_GATE": 5,
        "EXIT_APPROVAL": 6,
        "EXIT_RECOVERY": 7,
        "EXIT_EXPORT": 8,
        "EXIT_RUNTIME": 9,
        "EXIT_PREFLIGHT": 10,
        "EXIT_LEAK": 11,
        "EXIT_VERIFY": 12,
        "EXIT_REMOTE_UNREACHABLE": 13,
        "EXIT_BUDGET": 14,
        "EXIT_TEACHER": 15,
        "EXIT_CONTAINER": 16,
        "EXIT_CONCURRENT": 17,
        "EXIT_FINGERPRINT": 18,
        "EXIT_CONVERSATION_NOT_FOUND": 30,
        "EXIT_INVALID_STATE": 31,
        "EXIT_APPROVAL_DECIDED": 32,
    }
    for name, code in expected.items():
        assert getattr(errors, name) == code
    assert len(errors.ALL_EXIT_CODES) == 21
    assert set(errors.ALL_EXIT_CODES) == set(expected.values())
    assert errors.EXIT_INTERNAL == errors.EXIT_RUNTIME == 9
    assert errors.EXIT_NO_RUNTIME == errors.EXIT_CONTAINER == 16
    assert errors.EXIT_REMOTE_VERIFY == errors.EXIT_FINGERPRINT == 18
    assert errors.ERROR_SERVICE_UNAVAILABLE == "urn:ftflow:error:service-unavailable"


def test_all_nine_exec_signals_persist_and_validate_flat_envelope(workspace: Path) -> None:
    """REQ-OPS-001 / ADR-0021 §2：全部 9 类执行事件真实落盘且通过扁平载荷校验。"""
    # 1-3: epoch_done / progress / alert.metric（含 R-OVERFIT 结构化 evidence 列表）
    job_ok = _make_running_job(workspace, "job-all-ok")
    _write_metrics(
        workspace,
        job_ok.id,
        [
            {"loss": 2.0, "epoch": 0.5},
            {"eval_loss": 1.0, "epoch": 1.0},
            {"loss": 1.4, "epoch": 1.5},
            {"eval_loss": 1.1, "epoch": 2.0},
            {"loss": 0.9, "epoch": 2.5},
            {"eval_loss": 1.3, "epoch": 3.0},
        ],
    )
    monitor.evaluate_job(workspace, job_ok, epochs=4.0)
    ok_rows = _signals(workspace, job_ok.id)
    epoch_row = next(r for r in ok_rows if r["event"] == monitor.EVENT_MILESTONE_EPOCH)
    assert epoch_row["project"] == "demo"
    assert epoch_row["epoch"] == 3
    assert epoch_row["epoch_float"] == 3.0
    assert epoch_row["total_epochs"] == 4.0
    assert epoch_row["loss"] == 0.9
    assert epoch_row["eval_loss"] == 1.3

    progress_rows = [r for r in ok_rows if r["event"] == monitor.EVENT_MILESTONE_PROGRESS]
    assert [r["pct"] for r in progress_rows] == [25, 50, 75]
    assert all(r["project"] == "demo" for r in progress_rows)

    alert_row = next(r for r in ok_rows if r["event"] == monitor.EVENT_ALERT)
    assert alert_row["project"] == "demo"
    assert alert_row["rule_id"] == "R-OVERFIT"
    assert alert_row["signal"] == "eval_rising"
    assert alert_row["severity"] == "warn"
    assert alert_row["message"]
    assert alert_row["suggestion"]
    assert alert_row["dedup_key"] == "eval_rising"
    assert isinstance(alert_row["evidence"], list) and alert_row["evidence"]
    ev0 = alert_row["evidence"][0]
    assert ev0["path"] == job_ok.log_path
    assert ev0["line"] == 6
    assert "eval_last3=" in ev0["text"]

    # 4-6: heal.applied / heal.approval_required / retry.scheduled 直接落盘校验
    assert monitor.append_signal(
        workspace,
        job_ok.id,
        monitor.EVENT_HEAL_APPLIED,
        {
            "plan": [{"field": "batch_size", "before": 8, "after": 4, "reason": "减半"}],
            "recovery_ref": "experiments/exp-001/recovery.json",
        },
        project="demo",
    )
    assert monitor.append_signal(
        workspace,
        job_ok.id,
        monitor.EVENT_HEAL_APPROVAL,
        {
            "reason": "白名单已用尽",
            "plan": [],
            "findings": [
                {
                    "id": "F-001",
                    "signal": "oom",
                    "severity": "error",
                    "evidence": [
                        {"path": job_ok.log_path, "line": 6, "text": "CUDA out of memory"}
                    ],
                    "conclusion": "白名单用尽",
                    "action_taken": [],
                    "suggestion": "改模型或精度",
                    "at": "2026-12-03T00:00:00+00:00",
                }
            ],
            "recovery_ref": "experiments/exp-001/recovery.json",
            "approval_id": None,
        },
        project="demo",
    )
    assert monitor.append_signal(
        workspace,
        job_ok.id,
        monitor.EVENT_RETRY,
        {"attempt": 1, "delay_s": 10, "reason": "第 1/3 次重启（退出码 9）"},
        project="demo",
    )

    # 7-9: job.finished / job.failed / job.lost 经 poll 补发
    job_fail = _make_running_job(workspace, "job-all-fail")
    job_lost = _make_running_job(workspace, "job-all-lost")
    monitor.poll(workspace)
    jobs.mark_finished(workspace, job_ok.id, 0)
    jobs.mark_finished(workspace, job_fail.id, 9)
    jobs.mark_lost(workspace, job_lost.id, "60s 无心跳")
    result = monitor.poll(workspace)
    assert result["terminals"] == 3

    all_rows = (
        _signals(workspace, job_ok.id)
        + _signals(workspace, job_fail.id)
        + _signals(workspace, job_lost.id)
    )
    seen_events = {row["event"] for row in all_rows}
    assert seen_events == set(monitor.ALL_SIGNAL_EVENTS)
    for row in all_rows:
        validated = monitor.validate_signal(row)
        assert {"seq", "event", "at", "job_id", "project"} <= set(validated.keys())
        assert validated["project"] == "demo"

    fin = next(
        r for r in _signals(workspace, job_ok.id) if r["event"] == monitor.EVENT_JOB_FINISHED
    )
    assert fin["status"] == "succeeded" and fin["exit_code"] == 0
    assert fin["summary_ref"] == "experiments/exp-001/summary.json"

    fail = next(
        r for r in _signals(workspace, job_fail.id) if r["event"] == monitor.EVENT_JOB_FAILED
    )
    assert fail["status"] == "failed" and fail["exit_code"] == 9
    assert fail["error_ref"] == "experiments/exp-001/error.json"

    lost = next(
        r for r in _signals(workspace, job_lost.id) if r["event"] == monitor.EVENT_JOB_LOST
    )
    assert lost["status"] == "lost" and lost["reason"]


def test_nan_loss_and_vram_alert_emit_valid_json_evidence_list(workspace: Path) -> None:
    """NaN loss 与 VRAM 预警的 evidence 转为合法 JSON 列表，不向 JSONL 写入裸 NaN。"""
    job = _make_running_job(workspace, "job-nan-vram")
    _write_metrics(workspace, job.id, [{"loss": 1.0}] * 4 + [{"loss": "nan"}])
    vram_file = workspace / "projects" / "demo" / "experiments" / "exp-001" / "vram.json"
    vram_file.parent.mkdir(parents=True, exist_ok=True)
    vram_file.write_text(json.dumps({"peak_mib": 9500}), encoding="utf-8")

    monitor.evaluate_job(workspace, job, vram_total_mib=10000.0)
    raw_lines = monitor.signals_path(workspace, job.id).read_text(encoding="utf-8").splitlines()
    # 严格 RFC 8259 解析：拒绝裸 NaN/Infinity 常量
    rows = [
        json.loads(
            line,
            parse_constant=lambda const: (_ for _ in ()).throw(
                AssertionError(f"JSONL 含非标准常量：{const}")
            ),
        )
        for line in raw_lines
    ]
    by_rule = {r["rule_id"]: r for r in rows if r["event"] == monitor.EVENT_ALERT}
    assert set(by_rule) >= {"R-NAN-LOSS", "R-VRAM-PRE"}
    assert by_rule["R-NAN-LOSS"]["evidence"][0]["path"] == job.log_path
    assert "nan" in by_rule["R-NAN-LOSS"]["evidence"][0]["text"]
    assert by_rule["R-VRAM-PRE"]["evidence"][0]["path"].endswith("vram.json")
    assert by_rule["R-VRAM-PRE"]["evidence"][0]["line"] == 1
    for row in rows:
        monitor.validate_signal(row)
    # rules.RuleAlert.evidence 仍保持 dict 向后兼容
    direct = rules.evaluate([{"loss": 1.0}] * 4 + [{"loss": float("nan")}])
    assert isinstance(direct[0].evidence, dict)


def test_append_signal_rejects_unknown_event_and_invalid_payload(tmp_path: Path) -> None:
    """ADR-0021 §2：未知事件名与非法字段在写盘前被拒绝，不留脏行。"""
    with pytest.raises(ValueError, match="未知执行域事件"):
        monitor.append_signal(tmp_path, "job-bad", "train.unknown", {})

    with pytest.raises(ValidationError):
        monitor.append_signal(tmp_path, "job-bad", monitor.EVENT_MILESTONE_PROGRESS, {"pct": 40})

    with pytest.raises(ValidationError):
        monitor.append_signal(
            tmp_path,
            "job-bad",
            monitor.EVENT_ALERT,
            {"signal": "loss_swing", "severity": "fatal"},
        )

    with pytest.raises(ValidationError):
        monitor.append_signal(
            tmp_path,
            "job-bad",
            monitor.EVENT_ALERT,
            {"signal": "loss_swing", "evidence": {"window": [1.0]}},
        )

    with pytest.raises(ValidationError):
        monitor.append_signal(
            tmp_path,
            "job-bad",
            monitor.EVENT_JOB_FINISHED,
            {"status": "succeeded", "exit_code": 1},
        )

    with pytest.raises(ValidationError):
        monitor.append_signal(
            tmp_path,
            "job-bad",
            monitor.EVENT_RETRY,
            {"attempt": 0, "delay_s": -1, "reason": "bad"},
        )

    assert not monitor.signals_path(tmp_path, "job-bad").exists()


def test_poll_reads_bounded_64kib_tail_window_and_giant_single_line(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """150 KiB 日志仅解析 64 KiB 尾窗并报尾窗相对行号；超长单行不丢空。"""
    from ftflow.adapters import llamafactory
    from ftflow.core import logs

    job = _make_running_job(workspace, "job-tail-150k")
    log_path = workspace / job.log_path
    filler = ("junk log line padding " * 5) + "\n"
    filler_count = (150 * 1024) // len(filler)
    late_lines = "".join(
        f"{row}\n"
        for row in [
            {"loss": 1.0, "epoch": 0.1},
            {"loss": 0.9, "epoch": 0.2},
            {"loss": 0.8, "epoch": 0.3},
            {"loss": 0.7, "epoch": 0.4},
            {"loss": "nan", "epoch": 0.5},
        ]
    )
    log_path.write_text(filler * filler_count + late_lines, encoding="utf-8")
    total_lines = filler_count + 5

    tail_text, truncated = logs.read_tail_text(log_path)
    assert truncated is True
    assert len(tail_text.encode("utf-8")) <= logs.TAIL_BYTES

    def _forbid_full_read(*args: object, **kwargs: object) -> list[dict]:
        raise AssertionError("monitor 不得全量调用 parse_metric_rows")

    monkeypatch.setattr(llamafactory, "parse_metric_rows", _forbid_full_read)
    written = monitor.evaluate_job(workspace, job)
    nan_alerts = [row for row in written if row.get("rule_id") == "R-NAN-LOSS"]
    assert nan_alerts
    ev = nan_alerts[0]["evidence"][0]
    assert ev["path"] == job.log_path
    assert 1 <= ev["line"] < total_lines
    assert ev["line"] <= len(tail_text.splitlines())

    giant = tmp_path / "giant.log"
    giant.write_text("X" * (logs.TAIL_BYTES + 2048), encoding="utf-8")
    giant_tail, giant_truncated = logs.read_tail_text(giant)
    assert giant_truncated is True
    assert len(giant_tail) == logs.TAIL_BYTES
    assert giant_tail.endswith("XXXX")


def test_poll_uses_active_jobs_beyond_200_history(workspace: Path) -> None:
    """存在 205 条较新的终态任务时，poll() 仍能评估更早的 running 任务。"""
    old_running = _make_running_job(workspace, "job-000-old-running")
    _write_metrics(workspace, old_running.id, [{"loss": 1.0}] * 4 + [{"loss": "nan"}])
    for idx in range(205):
        jid = f"job-hist-{idx:03d}"
        jobs.create_job(workspace, jid, "demo", "train", "cmd", f"state/logs/{jid}.log")
        jobs.mark_running(workspace, jid)
        jobs.mark_finished(workspace, jid, 0)

    result = monitor.poll(workspace)
    assert result["evaluated"] == 1
    assert any(r.get("rule_id") == "R-NAN-LOSS" for r in _signals(workspace, old_running.id))


def test_emit_terminal_signal_deduplicates_under_concurrent_leaf_lock(workspace: Path) -> None:
    """叶子 flock 下并发写终态信号与 poll 仅落一条终态帧且 seq 唯一单调。"""
    from concurrent.futures import ThreadPoolExecutor

    job = _make_running_job(workspace, "job-conc-term")
    monitor.poll(workspace)
    jobs.mark_finished(workspace, job.id, 0)
    assert monitor.append_terminal_signal_once(
        workspace,
        job.id,
        monitor.EVENT_JOB_FINISHED,
        {"status": "succeeded", "exit_code": 0, "summary_ref": "experiments/exp-001/summary.json"},
        monitor.SignalMeta(project="demo"),
    ) is True
    assert monitor.append_terminal_signal_once(
        workspace,
        job.id,
        monitor.EVENT_JOB_FAILED,
        {"status": "failed", "exit_code": 9, "error_ref": "experiments/exp-001/error.json"},
        monitor.SignalMeta(project="demo"),
    ) is False

    job2 = _make_running_job(workspace, "job-conc-race")
    monitor.poll(workspace)
    jobs.mark_finished(workspace, job2.id, 0)

    def _emit_term(idx: int) -> bool:
        return monitor.append_terminal_signal_once(
            workspace,
            job2.id,
            monitor.EVENT_JOB_FINISHED,
            {"status": "succeeded", "exit_code": 0, "summary_ref": f"s-{idx}"},
            monitor.SignalMeta(project="demo"),
        )

    def _emit_prog(idx: int) -> bool:
        return monitor.append_signal(
            workspace,
            job2.id,
            monitor.EVENT_MILESTONE_EPOCH,
            {"epoch": idx, "epoch_float": float(idx)},
            project="demo",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_emit_term, i) for i in range(6)]
        futures.extend(pool.submit(_emit_prog, i + 1) for i in range(6))
        futures.append(pool.submit(monitor.poll, workspace))
        results = [f.result() for f in futures]

    assert results[:6].count(True) <= 1
    rows = _signals(workspace, job2.id)
    term_rows = [r for r in rows if r["event"] in monitor.JOB_TERMINAL_EVENTS]
    assert len(term_rows) == 1
    seqs = [r["seq"] for r in rows]
    assert seqs == list(range(1, len(rows) + 1))


def test_vram_pair_uses_remote_alias_and_never_falls_back_to_local(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远端任务读 remote.json alias 显存缓存；缺失/损坏/非法时返回 (peak, None)，绝不读 local。"""
    from ftflow.core.hardware import HardwareProfile
    from ftflow.supervisor.monitor import evaluator

    calls: list[str] = []

    def _fake_load_cached(alias: str) -> HardwareProfile | None:
        calls.append(alias)
        if alias == "gpu198":
            return HardwareProfile(accelerator="cuda", arch="x86_64", vram_total_mib=24576)
        if alias == "local":
            return HardwareProfile(accelerator="cuda", arch="arm64", vram_total_mib=8192)
        return None

    monkeypatch.setattr(evaluator, "load_cached", _fake_load_cached)

    # 非远端任务使用 "local"
    local_job = _make_remote_vram_fixture(workspace, "job-vram-local", "train", "exp-local")
    assert evaluator._vram_pair(workspace, local_job) == (9500, 8192)
    assert calls == ["local"]

    # 远端合法 alias 使用 "gpu198"
    calls.clear()
    remote_ok = _make_remote_vram_fixture(
        workspace, "job-vram-ok", "train.remote", "exp-ok", remote_content='{"alias": "gpu198"}'
    )
    assert evaluator._vram_pair(workspace, remote_ok) == (9500, 24576)
    assert calls == ["gpu198"]

    # 远端缺失/损坏/非法 alias 均返回 (peak, None)，绝不回退 "local"
    bad_cases = [
        ("job-vram-missing", None),
        ("job-vram-badjson", "{broken"),
        ("job-vram-list", '["gpu198"]'),
        ("job-vram-empty", '{"alias": ""}'),
        ("job-vram-dot", '{"alias": "."}'),
        ("job-vram-dotdot", '{"alias": ".."}'),
        ("job-vram-dash", '{"alias": "-foo"}'),
        ("job-vram-trav", '{"alias": "a..b"}'),
        ("job-vram-slash", '{"alias": "a/b"}'),
    ]
    for jid, content in bad_cases:
        calls.clear()
        bad_job = _make_remote_vram_fixture(
            workspace, jid, "train.remote", f"exp-{jid}", remote_content=content
        )
        assert evaluator._vram_pair(workspace, bad_job) == (9500, None), jid
        assert calls == [], jid

    # vram_total_mib=0 返回 None
    calls.clear()

    def _fake_load_zero(alias: str) -> HardwareProfile | None:
        calls.append(alias)
        return HardwareProfile(accelerator="cuda", arch="x86_64", vram_total_mib=0)

    monkeypatch.setattr(evaluator, "load_cached", _fake_load_zero)
    assert evaluator._vram_pair(workspace, remote_ok) == (9500, None)
    assert calls == ["gpu198"]
    monkeypatch.setattr(evaluator, "load_cached", _fake_load_cached)

    # 远端无 run_dir
    calls.clear()
    no_run = jobs.Job(**{**remote_ok.__dict__, "run_dir": None})
    assert evaluator._vram_pair(workspace, no_run) == (None, None)
    assert calls == []

    # 远端 symlink remote.json 拒绝
    calls.clear()
    outside = tmp_path / "ext_remote.json"
    outside.write_text('{"alias": "gpu198"}', encoding="utf-8")
    sym_job = _make_remote_vram_fixture(workspace, "job-vram-sym", "train.remote", "exp-sym")
    sym_file = workspace / "projects" / "demo" / str(sym_job.run_dir) / "remote.json"
    sym_file.symlink_to(outside)
    assert evaluator._vram_pair(workspace, sym_job) == (9500, None)
    assert calls == []


def _make_remote_vram_fixture(
    workspace: Path,
    job_id: str,
    kind: str,
    exp_name: str,
    *,
    remote_content: str | None = None,
) -> jobs.Job:
    run_rel = f"experiments/{exp_name}"
    run_abs = workspace / "projects" / "demo" / run_rel
    run_abs.mkdir(parents=True, exist_ok=True)
    (run_abs / "vram.json").write_text(json.dumps({"peak_mib": 9500}), encoding="utf-8")
    if remote_content is not None:
        (run_abs / "remote.json").write_text(remote_content, encoding="utf-8")
    return jobs.create_job(
        workspace, job_id, "demo", kind, "cmd", f"state/logs/{job_id}.log", run_dir=run_rel
    )
