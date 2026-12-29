"""训练进度指标：从引擎日志读出步数、loss、lr 与 ETA（PRD US-RUN-002）。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ftflow.adapters import llamafactory
from ftflow.cli.main import main
from ftflow.core import runner
from ftflow.core.workspace import init_workspace, new_project

METRIC_LINES = (
    "{'loss': '1.664', 'grad_norm': '10.81', 'learning_rate': '5e-05', 'epoch': '0.4324'}\n"
    "{'loss': '1.200', 'grad_norm': '9.10', 'learning_rate': '4e-05', 'epoch': '0.6000'}\n"
)


def fake_training_engine(tmp_path: Path) -> Path:
    """假的 llamafactory-cli：打两行引擎指标后退出。"""
    path = tmp_path / "llamafactory-cli"
    path.write_text(
        "#!/bin/sh\n"
        f"echo \"{METRIC_LINES.splitlines()[0]}\"\n"
        f"echo \"{METRIC_LINES.splitlines()[1]}\"\n"
        "exit 0\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def write_log(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "job.log"
    path.write_text(body, encoding="utf-8")
    return path


def test_parse_metrics_reads_loss_and_lr(tmp_path: Path) -> None:
    """引擎每个 step 一行指标：解析出步数、loss 与 lr。"""
    log = write_log(tmp_path, METRIC_LINES)

    metrics = llamafactory.parse_metrics(log)

    assert metrics["steps"] == 2
    assert metrics["loss"] == pytest.approx(1.2)
    assert metrics["learning_rate"] == pytest.approx(4e-05)
    assert metrics["epoch"] == pytest.approx(0.6)
    assert metrics["grad_norm"] == pytest.approx(9.1)


def test_parse_metrics_skips_the_final_summary(tmp_path: Path) -> None:
    """收尾那行汇总里没有 loss，不该被当成一步。"""
    log = write_log(
        tmp_path,
        METRIC_LINES
        + "{'train_runtime': '3.04', 'train_loss': '1.864', 'epoch': '0.6000'}\n",
    )

    assert llamafactory.parse_metrics(log)["steps"] == 2


def test_parse_metrics_collects_eval_loss_without_counting_a_step(tmp_path: Path) -> None:
    """eval 行只贡献 eval_loss 与最新 epoch，不算训练步。"""
    log = write_log(
        tmp_path,
        METRIC_LINES + "{'eval_loss': '0.9', 'epoch': '1.0', 'eval_runtime': '1.2'}\n",
    )

    metrics = llamafactory.parse_metrics(log)

    assert metrics["steps"] == 2
    assert metrics["loss"] == pytest.approx(1.2)
    assert metrics["eval_loss"] == pytest.approx(0.9)
    assert metrics["epoch"] == pytest.approx(1.0)


def test_parse_metric_series_ignores_eval_rows(tmp_path: Path) -> None:
    """折线只给训练步，eval 行不占点。"""
    log = write_log(
        tmp_path,
        METRIC_LINES + "{'eval_loss': '0.9', 'epoch': '1.0'}\n",
    )

    points = llamafactory.parse_metric_series(log)

    assert len(points) == 2
    assert all("eval_loss" not in point for point in points)


def test_parse_metrics_collects_tokens_per_s(tmp_path: Path) -> None:
    """带步速的训练行把 tokens_per_s 收进来；缺了不补。"""
    log = write_log(tmp_path, "{'loss': '1.0', 'epoch': '0.1', 'tokens_per_s': '1234.5'}\n")

    metrics = llamafactory.parse_metrics(log)

    assert metrics["tokens_per_s"] == pytest.approx(1234.5)


def test_parse_metrics_counts_epoch_wrap(tmp_path: Path) -> None:
    """epoch 分数回绕就是进了下一轮，进位数要算对。"""
    log = write_log(
        tmp_path,
        "{'loss': '1.0', 'epoch': '0.9'}\n"
        "{'loss': '0.8', 'epoch': '0.1'}\n"
        "{'loss': '0.5', 'epoch': '0.3'}\n",
    )

    metrics = llamafactory.parse_metrics(log)

    assert metrics["epoch_index"] == 1
    assert metrics["epoch"] == pytest.approx(0.3)


def test_parse_metrics_keeps_the_error_line(tmp_path: Path) -> None:
    """失败时要说清最后那句报错。"""
    log = write_log(
        tmp_path,
        "Traceback (most recent call last):\n  File \"x\", line 1\nValueError: bad input\n",
    )

    assert "ValueError" in llamafactory.parse_metrics(log)["error"]


def test_parse_metrics_without_log_is_empty(tmp_path: Path) -> None:
    assert llamafactory.parse_metrics(tmp_path / "missing.log") == {}


def test_job_metrics_reports_phase_and_eta(tmp_path: Path) -> None:
    """阶段来自任务状态，ETA 按已跑的 epoch 比例推。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    new_project(root, "demo", "客服售后", None)
    log = root / "state" / "logs" / "job-1.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(METRIC_LINES, encoding="utf-8")

    metrics = runner.job_metrics(
        root,
        runner.MetricSource(
            log_path="state/logs/job-1.log",
            status="running",
            started_at="2026-11-05T00:00:00+00:00",
            project="demo",
        ),
    )

    assert metrics["phase"] == "running"
    assert metrics["steps"] == 2
    assert metrics["loss"] == pytest.approx(1.2)
    assert metrics["eta_s"] is not None
    assert metrics["elapsed_s"] > 0


def test_job_metrics_without_log_only_has_phase(tmp_path: Path) -> None:
    """没有日志就只给阶段，不猜指标。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")

    metrics = runner.job_metrics(
        root,
        runner.MetricSource(log_path="", status="queued", started_at=None, project="demo"),
    )

    assert metrics == {"phase": "queued"}


def test_status_json_carries_metrics(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """ftflow status --json 的每个任务带 metrics。"""
    assert main(["new", "demo"]) == 0
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_training_engine(tmp_path)))
    assert main(["train", "demo"]) == 0
    capsys.readouterr()

    assert main(["--json", "status"]) == 0

    payload = json.loads(capsys.readouterr().out)
    row = next(item for item in payload["data"] if item["kind"].startswith("train"))
    assert row["metrics"]["steps"] == 2
    assert row["metrics"]["loss"] == pytest.approx(1.2)
    assert row["metrics"]["phase"] == "succeeded"


def test_status_table_shows_loss(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """人看的表里也能一眼看到 loss 与步数。"""
    assert main(["new", "demo"]) == 0
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_training_engine(tmp_path)))
    assert main(["train", "demo"]) == 0

    capsys.readouterr()
    assert main(["status"]) == 0

    out = capsys.readouterr().out
    assert "LOSS" in out
    assert "1.2000" in out


def test_api_job_payload_carries_metrics(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """API 的 job 载荷与 CLI 同一套口径。"""
    from fastapi.testclient import TestClient

    from ftflow.api.app import create_app

    assert main(["new", "demo"]) == 0
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_training_engine(tmp_path)))
    assert main(["train", "demo"]) == 0

    client = TestClient(create_app(workspace))
    response = client.get("/api/projects/demo/jobs")
    assert response.status_code == 200
    rows = response.json()["jobs"]
    train_rows = [row for row in rows if str(row.get("kind", "")).startswith("train")]
    assert train_rows
    assert train_rows[0]["metrics"]["loss"] == pytest.approx(1.2)


def test_metric_series_has_one_point_per_step(tmp_path: Path) -> None:
    """折线序列：每个 logging step 一点，x 是步号。"""
    log = write_log(tmp_path, METRIC_LINES)

    points = llamafactory.parse_metric_series(log)

    assert [point["loss"] for point in points] == [pytest.approx(1.664), pytest.approx(1.2)]


def test_job_series_returns_loss_points(tmp_path: Path) -> None:
    """任务序列：loss 折线按步号给点；没有日志就缺，不补 0。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    new_project(root, "demo", "客服售后", None)
    log = root / "state" / "logs" / "job-1.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(METRIC_LINES, encoding="utf-8")

    series = runner.job_series(
        root,
        runner.MetricSource(
            log_path="state/logs/job-1.log",
            status="succeeded",
            started_at=None,
            project="demo",
        ),
    )

    assert series["loss"] == [
        {"x": 1, "y": pytest.approx(1.664)},
        {"x": 2, "y": pytest.approx(1.2)},
    ]
    assert series["vram"] == []


def test_job_series_samples_dense_points(tmp_path: Path) -> None:
    """点太多就等距抽样：折线看趋势，别把响应撑爆。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    log = root / "state" / "logs" / "job-1.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "".join(f"{{'loss': '{index / 10:.3f}'}}\n" for index in range(1000)),
        encoding="utf-8",
    )

    series = runner.job_series(
        root,
        runner.MetricSource(
            log_path="state/logs/job-1.log",
            status="running",
            started_at=None,
            project="demo",
        ),
    )

    assert len(series["loss"]) == runner.SERIES_MAX_POINTS
    assert series["loss"][0]["x"] == 1


def test_api_job_detail_carries_the_series(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """任务详情带折线序列；列表接口不带（那么多点会撑爆响应）。"""
    from fastapi.testclient import TestClient

    from ftflow.api.app import create_app

    assert main(["new", "demo"]) == 0
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_training_engine(tmp_path)))
    assert main(["train", "demo"]) == 0

    client = TestClient(create_app(workspace))
    rows = client.get("/api/projects/demo/jobs").json()["jobs"]
    train_row = next(row for row in rows if str(row.get("kind", "")).startswith("train"))

    detail = client.get(f"/api/projects/demo/jobs/{train_row['id']}")
    assert detail.status_code == 200
    series = detail.json()["series"]
    assert [point["y"] for point in series["loss"]] == [
        pytest.approx(1.664),
        pytest.approx(1.2),
    ]
    assert "series" not in rows[0]


def test_web_chart_self_check_passes() -> None:
    """前端折线几何等工具函数的 Vitest 单测要绿（pnpm 没有就跳过）。"""
    import errno

    repo_root = Path(__file__).resolve().parents[1]
    pnpm = shutil.which("pnpm")
    if pnpm is None:
        pytest.skip("没有 pnpm，跳过前端单测")
    args = ["-C", "web", "exec", "vitest", "run", "src/lib/helpers.test.ts"]
    try:
        result = subprocess.run(
            [pnpm, *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        if exc.errno != errno.ENOEXEC:
            raise
        # nvm/npm 部分版本的 pnpm 垫片刻意省略 shebang，须由 sh 解释执行（禁 shell=True）。
        result = subprocess.run(
            ["sh", pnpm, *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 0, result.stdout + result.stderr


def test_job_series_returns_eval_loss_lr_grad_norm_epoch_and_skips_nan(tmp_path: Path) -> None:
    """job_series 基于 parse_metric_rows 返回扩展序列、对齐 eval_loss 并剔除 NaN/Inf。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    log = root / "state" / "logs" / "job-ext.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "{'eval_loss': '2.0', 'epoch': '0.0'}\n"
        "{'loss': '1.6', 'grad_norm': '4.0', 'learning_rate': '5e-5', 'epoch': '0.25'}\n"
        "{'loss': '1.2', 'grad_norm': '2.5', 'learning_rate': '4e-5', 'epoch': '0.50'}\n"
        "{'eval_loss': '1.1', 'epoch': '0.50'}\n"
        "{'loss': 'nan', 'grad_norm': 'inf', 'learning_rate': '3e-5', 'epoch': '0.75'}\n"
        "{'eval_loss': 'inf', 'epoch': '0.75'}\n"
        "{'loss': '0.9', 'grad_norm': '1.5', 'learning_rate': '2e-5', 'epoch': '1.00'}\n"
        "{'eval_loss': '0.8', 'epoch': '1.00'}\n",
        encoding="utf-8",
    )

    series = runner.job_series(
        root,
        runner.MetricSource(
            log_path="state/logs/job-ext.log",
            status="running",
            started_at=None,
            project="demo",
        ),
    )

    assert [p["x"] for p in series["loss"]] == [1, 2, 4]
    assert [p["y"] for p in series["loss"]] == [
        pytest.approx(1.6),
        pytest.approx(1.2),
        pytest.approx(0.9),
    ]
    assert series["eval_loss"] == [
        {"x": 1, "y": pytest.approx(2.0), "epoch": pytest.approx(0.0)},
        {"x": 2, "y": pytest.approx(1.1), "epoch": pytest.approx(0.5)},
        {"x": 4, "y": pytest.approx(0.8), "epoch": pytest.approx(1.0)},
    ]
    assert series["lr"] == [
        {"x": 1, "y": pytest.approx(5e-5)},
        {"x": 2, "y": pytest.approx(4e-5)},
        {"x": 3, "y": pytest.approx(3e-5)},
        {"x": 4, "y": pytest.approx(2e-5)},
    ]
    assert series["grad_norm"] == [
        {"x": 1, "y": pytest.approx(4.0)},
        {"x": 2, "y": pytest.approx(2.5)},
        {"x": 4, "y": pytest.approx(1.5)},
    ]
    assert series["epoch"] == [
        {"x": 1, "y": pytest.approx(0.25)},
        {"x": 2, "y": pytest.approx(0.50)},
        {"x": 3, "y": pytest.approx(0.75)},
        {"x": 4, "y": pytest.approx(1.00)},
    ]
    # 锁定向后兼容契约：parse_metric_series 仍是纯训练点（不含 eval_loss）。
    train_only = llamafactory.parse_metric_series(log)
    assert len(train_only) == 4
    assert all("eval_loss" not in item for item in train_only)


def test_job_series_rejects_bad_vram_values_and_symlinks(tmp_path: Path) -> None:
    """_vram_series 拒绝对 bool/NaN/Inf；job_series 拒绝软链与越界路径。"""
    from ftflow.core import vram

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    proj = new_project(root, "demo", "客服", None)
    run_dir = proj / "experiments" / "exp-001"
    run_dir.mkdir(parents=True)
    (run_dir / vram.SAMPLES_FILE).write_text(
        '{"t": true, "mib": 100}\n'
        '{"t": 1, "mib": false}\n'
        '{"t": NaN, "mib": 200}\n'
        '{"t": 2, "mib": Infinity}\n'
        '{"t": 3, "mib": 512}\n',
        encoding="utf-8",
    )
    outside = tmp_path / "secret.log"
    outside.write_text("{'loss': '1.0', 'epoch': '0.1'}\n", encoding="utf-8")
    link_log = root / "state" / "logs" / "evil.log"
    link_log.parent.mkdir(parents=True, exist_ok=True)
    link_log.symlink_to(outside)

    series = runner.job_series(
        root,
        runner.MetricSource(
            log_path="state/logs/evil.log",
            status="running",
            started_at=None,
            project="demo",
            run_dir="experiments/exp-001",
        ),
    )
    assert series["loss"] == []
    assert series["vram"] == [{"x": 3.0, "y": 512.0}]

    link_samples = proj / "experiments" / "exp-002"
    link_samples.mkdir(parents=True)
    (link_samples / vram.SAMPLES_FILE).symlink_to(run_dir / vram.SAMPLES_FILE)
    sym_series = runner.job_series(
        root,
        runner.MetricSource(
            log_path="../secret.log",
            status="running",
            started_at=None,
            project="demo",
            run_dir="experiments/exp-002",
        ),
    )
    assert sym_series["loss"] == []
    assert sym_series["vram"] == []


def test_job_metrics_fast_guards_symlinks_and_scrubs_error(tmp_path: Path) -> None:
    """job_metrics_fast 拒绝软链 run_dir/summary/vram/log 并对 metrics['error'] 脱敏。"""
    from ftflow.api.common import job_metrics_fast
    from ftflow.core import jobs, settings, vram

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    proj = new_project(root, "demo", "客服", None)
    secret_tok = "sk-secret-token-1234567890"
    settings.update_settings(
        root,
        settings.SettingsPatch(distill_teacher=settings.LlmSlotPatch(api_key=secret_tok)),
    )

    log_path = root / "state" / "logs" / "job-err.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"RuntimeError: leaked {root}/x key={secret_tok}\n", encoding="utf-8")
    job = jobs.create_job(root, "job-err", "demo", "train.sft", "cmd", "state/logs/job-err.log")
    metrics = job_metrics_fast(root, "demo", job, total_epochs=2)
    assert "error" in metrics
    assert str(root) not in metrics["error"]
    assert secret_tok not in metrics["error"]

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "summary.json").write_text('{"duration_s": 42}', encoding="utf-8")
    (outside_dir / vram.FILE_NAME).write_text('{"peak_mib": 9999}', encoding="utf-8")
    (outside_dir / "bad.log").write_text("{'loss': '0.5', 'epoch': '0.5'}\n", encoding="utf-8")
    (proj / "experiments" / "exp-link").mkdir(parents=True)
    (proj / "experiments" / "exp-link" / "summary.json").symlink_to(outside_dir / "summary.json")
    (proj / "experiments" / "exp-link" / vram.FILE_NAME).symlink_to(outside_dir / vram.FILE_NAME)
    (root / "state" / "logs" / "sym.log").symlink_to(outside_dir / "bad.log")
    sym_job = jobs.create_job(
        root,
        "job-sym",
        "demo",
        "train.sft",
        "cmd",
        "state/logs/sym.log",
        run_dir="experiments/exp-link",
    )
    jobs.mark_running(root, sym_job.id)
    jobs.mark_finished(root, sym_job.id, 0)
    finished = jobs.get_job(root, sym_job.id)
    sym_metrics = job_metrics_fast(root, "demo", finished, total_epochs=2)
    assert "elapsed_s" not in sym_metrics
    assert "vram_mib" not in sym_metrics
    assert "loss" not in sym_metrics


