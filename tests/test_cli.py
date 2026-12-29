"""CLI 冒烟：init / new / list / validate 与退出码。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from ftflow.cli.main import main
from ftflow.core import jobs


def test_init_creates_skeleton(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert (tmp_path / "ftflow.yaml").is_file()
    for rel in ("projects", "cache", "state", "targets"):
        assert (tmp_path / rel).is_dir()


def test_init_refuses_existing_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PRD US-WS-001：已有 workspace 时再次 init 拒绝，退出码 2，提示 --force。"""
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["init"]) == 2
    assert main(["init", "--force"]) == 0


def test_new_then_validate_ok(workspace: Path) -> None:
    assert main(["new", "demo"]) == 0
    project = workspace / "projects" / "demo"
    assert (project / "project.yaml").is_file()
    assert (project / ".git").exists()
    assert (project / "datasets" / "source").is_dir()
    assert main(["validate", "demo"]) == 0


def test_new_twice_refuses(workspace: Path) -> None:
    assert main(["new", "demo"]) == 0
    assert main(["new", "demo"]) == 2


def test_list_json(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    capsys.readouterr()
    assert main(["--json", "list"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"][0]["name"] == "demo"


def test_validate_reports_broken_yaml(workspace: Path) -> None:
    assert main(["new", "demo"]) == 0
    path = workspace / "projects" / "demo" / "project.yaml"
    path.write_text("apiVersion: ftflow/v1\nkind: TrainingProject\n", encoding="utf-8")
    assert main(["validate", "demo"]) == 2


def test_commands_outside_workspace_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["list"]) == 2


def test_show_plan_lists_steps(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    capsys.readouterr()
    assert main(["--json", "show", "demo", "--plan"]) == 0
    payload = json.loads(capsys.readouterr().out)
    steps = payload["data"]["steps"]
    assert steps[0]["id"] == "data.inspect"
    assert steps[-1]["kind"] == "eval"
    assert steps[-1]["depends_on"] == ["train.qlora.sft"]


def test_verify_reports_pass(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    capsys.readouterr()
    assert main(["verify", "demo", "--standalone"]) == 0
    out = capsys.readouterr().out
    assert "PASS demo" in out
    assert "G5" in out


def test_verify_returns_12_when_contract_broken(workspace: Path) -> None:
    assert main(["new", "demo"]) == 0
    script = workspace / "projects" / "demo" / "build_data.py"
    script.write_text(script.read_text(encoding="utf-8") + "\nimport ftflow\n", encoding="utf-8")
    assert main(["verify", "demo"]) == 12


def test_regenerate_does_not_overwrite(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    readme = workspace / "projects" / "demo" / "README.md"
    readme.write_text("# 手改\n", encoding="utf-8")
    assert main(["regenerate", "demo"]) == 0
    capsys.readouterr()
    assert readme.read_text(encoding="utf-8") == "# 手改\n"
    assert (readme.parent / "README.md.ftflow-new").is_file()


def test_run_status_logs(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    raw = workspace / "projects" / "demo" / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"question": f"订单 {1000 + index} 到哪了？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(20)
    ]
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    capsys.readouterr()
    assert main(["--json", "run", "demo"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["status"] == "succeeded"
    job_id = payload["data"]["id"]
    assert main(["status"]) == 0
    assert "succeeded" in capsys.readouterr().out
    assert main(["logs", job_id]) == 0
    assert "数据构建完成" in capsys.readouterr().out


def test_run_detach_then_status(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    raw = workspace / "projects" / "demo" / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"question": f"订单 {1000 + index} 到哪了？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(20)
    ]
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    capsys.readouterr()
    assert main(["--json", "run", "demo", "--detach"]) == 0
    job_id = json.loads(capsys.readouterr().out)["data"]["id"]

    status = "running"
    deadline = time.time() + 15
    while status == "running" and time.time() < deadline:
        time.sleep(0.1)
        assert main(["--json", "status"]) == 0
        rows = json.loads(capsys.readouterr().out)["data"]
        status = next(row["status"] for row in rows if row["id"] == job_id)
    assert status == "succeeded"
    assert main(["logs", job_id]) == 0
    assert "数据构建完成" in capsys.readouterr().out


def test_train_uses_engine_cli(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["new", "demo"]) == 0
    binary = workspace / "fake-llamafactory"
    binary.write_text('#!/bin/sh\necho "fake-train $@"\n', encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(binary))
    capsys.readouterr()
    assert main(["--json", "train", "demo"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["kind"] == "train.llamafactory"
    assert payload["data"]["status"] == "succeeded"


def test_save_and_archive(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    (workspace / "projects" / "demo" / "README.md").write_text("# 改过\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["save", "demo", "-m", "docs: 改 README"]) == 0
    assert "已提交" in capsys.readouterr().out
    assert main(["archive", "demo"]) == 0
    assert "已归档" in capsys.readouterr().out


def test_retry_failed_job(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", "demo"]) == 0
    raw = workspace / "projects" / "demo" / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("{bad json}\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["--json", "run", "demo"]) == 3
    job_id = json.loads(capsys.readouterr().out)["data"]["id"]

    rows = [
        {"question": f"订单 {1000 + index} 到哪了？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(20)
    ]
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    assert main(["retry", job_id]) == 0
    assert "succeeded" in capsys.readouterr().out


def test_eval_runs_generated_script(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["new", "demo"]) == 0
    # 评测前先构建数据：泄漏审计在缺 train/valid/test 时 fail-closed（R2）
    raw = workspace / "projects" / "demo" / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"question": f"订单 {1000 + index} 到哪了？", "answer": f"订单 {1000 + index} 已发货。"}
        for index in range(20)
    ]
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    assert main(["run", "demo"]) == 0
    fake = workspace / "fake-python"
    fake.write_text(
        "#!/bin/sh\nmkdir -p reports\necho '{\"ok\": true}' > reports/evaluation.json\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("FTFLOW_PYTHON", str(fake))
    capsys.readouterr()
    assert main(["--json", "eval", "demo"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["kind"] == "eval.compare"
    assert (workspace / "projects" / "demo" / "reports" / "evaluation.json").is_file()


def test_logs_follow_prints_new_lines_until_terminal(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """US-MGR-002：`ftflow logs <id> -f` 要跟出新行，任务终态后自己结束。"""
    assert main(["new", "demo"]) == 0
    job_id = "job-follow"
    log_relative = f"state/logs/{job_id}.log"
    jobs.create_job(workspace, job_id, "demo", "data.build", "python build_data.py", log_relative)
    jobs.mark_running(workspace, job_id)
    log_path = workspace / log_relative
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("第一行\n", encoding="utf-8")

    def fake_sleep(seconds: float) -> None:
        """假装等了一会儿：这段时间日志多了一行，任务也跑完了。"""
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write("第二行\n")
        jobs.mark_finished(workspace, job_id, 0)

    monkeypatch.setattr(time, "sleep", fake_sleep)
    assert main(["logs", job_id, "-f"]) == 0
    out = capsys.readouterr().out
    assert "第一行" in out
    assert "第二行" in out


def test_status_watch_refreshes_until_interrupt(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`ftflow status --watch` 反复刷新任务表，Ctrl-C 当正常结束。"""
    assert main(["new", "demo"]) == 0
    ticks = {"n": 0}

    def fake_sleep(seconds: float) -> None:
        ticks["n"] += 1
        if ticks["n"] >= 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", fake_sleep)
    assert main(["status", "--watch"]) == 0
    assert capsys.readouterr().out.count("STATUS") >= 2


def test_json_envelope_conflicts_with_streaming(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """连续输出装不进一个 JSON 信封：--json 与 -f/--watch 同用要退 2。"""
    assert main(["new", "demo"]) == 0
    assert main(["--json", "logs", "job-x", "-f"]) == 2
    assert "不能与" in capsys.readouterr().out
    assert main(["--json", "status", "--watch"]) == 2
    assert "不能与" in capsys.readouterr().out


def test_target_add_list_remove(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """远程目标登记走 PRD 的 `target` 子命令，增删查一次走完。"""
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["target", "add", "lab", "--host", "10.0.0.5", "--user", "rs"]) == 0
    assert main(["target", "list"]) == 0
    assert main(["target", "remove", "lab"]) == 0
    assert main(["target", "list"]) == 0


def test_unexpected_exception_is_scrubbed_from_user_output(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """兜底未预期异常：原文进日志，用户侧只给固定文案 + hint + 退出码 9。

    回退 Fix-5-1 后异常原文（含本机绝对路径）会回到用户可见输出，
    `secret not in out` 与固定文案断言都会红。
    """
    from ftflow.cli import main as cli

    secret = f"SECRET-{workspace.resolve()}/state/jobs.db"
    logged: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def boom(args: object) -> int:
        raise RuntimeError(f"内部炸了：{secret}")

    monkeypatch.setattr(cli, "_cmd_list", boom)
    monkeypatch.setattr(
        cli.logger, "exception", lambda *a, **kw: logged.append((a, kw))
    )

    capsys.readouterr()
    assert main(["--json", "list"]) == 9
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["code"] == 9
    assert payload["message"] == "内部错误：命令执行失败，详情已写入服务端日志"
    assert "ftflow status" in (payload["hint"] or "")
    assert secret not in out
    assert "内部炸了" not in out
    assert str(workspace.resolve()) not in out
    # 原文只进 logging，用户侧看不到。
    assert logged and secret in str(logged[0][0])

    # 文本模式同样脱敏；hint 走 stderr，不在 stdout 里泄露路径。
    assert main(["list"]) == 9
    captured = capsys.readouterr()
    assert "内部错误：命令执行失败" in captured.out
    assert secret not in captured.out + captured.err
    assert "提示：" in captured.err


def test_target_add_default_user_matches_api_and_gui() -> None:
    """CLI 与 API 的默认 SSH 用户统一对齐 remote.DEFAULT_USER，不再硬编码个人用户名。"""
    from ftflow.api.app import TargetAddRequest
    from ftflow.cli.main import build_parser
    from ftflow.deploy import remote

    args = build_parser().parse_args(["target", "add", "lab", "--host", "10.0.0.5"])
    assert args.user == remote.DEFAULT_USER
    assert TargetAddRequest.model_fields["user"].default == remote.DEFAULT_USER


def test_regenerate_accept_new_and_keep_mine(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """UX-14：regenerate 支持 --accept-new（需 --yes 确认丢弃手改）与 --keep-mine。"""
    assert main(["new", "demo"]) == 0
    project = workspace / "projects" / "demo"
    readme = project / "README.md"
    recipe = project / "train" / "recipe.yaml"
    original_readme = readme.read_text(encoding="utf-8")
    readme.write_text("# 手改 README\n", encoding="utf-8")
    recipe.write_text(
        recipe.read_text(encoding="utf-8").replace("num_train_epochs: 1", "num_train_epochs: 9"),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(["regenerate", "demo"]) == 0
    assert (project / "README.md.ftflow-new").is_file()
    # 未带 --yes 丢弃手改 → 退码 6（EXIT_APPROVAL）
    assert main(["regenerate", "demo", "--accept-new", "README.md"]) == 6
    assert readme.read_text(encoding="utf-8") == "# 手改 README\n"
    # 带 --yes 覆盖并清掉 .ftflow-new
    assert main(["regenerate", "demo", "--accept-new", "README.md", "--yes"]) == 0
    assert readme.read_text(encoding="utf-8") == original_readme
    assert not (project / "README.md.ftflow-new").exists()
    # --keep-mine 标 adopted，保留手改
    capsys.readouterr()
    assert main(["--json", "regenerate", "demo", "--keep-mine", "train/recipe.yaml"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "train/recipe.yaml" in payload["data"]["adopted"]
    assert "num_train_epochs: 9" in recipe.read_text(encoding="utf-8")


def test_remote_list_json_strips_private_key(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ftflow.deploy import remote

    key_file = workspace / "id_ed25519"
    key_file.write_text("dummy", encoding="utf-8")
    remote.add_remote(workspace, "lab", "10.0.0.5", "ubuntu", 2222, str(key_file))
    capsys.readouterr()
    assert main(["--json", "target", "list"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert "key" not in payload["data"]["lab"]
    assert payload["data"]["lab"]["host"] == "10.0.0.5"
    assert payload["data"]["lab"]["port"] == 2222


def test_train_and_serve_detach_forward_argv_and_port(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ftflow.cli import main as cli_main
    from ftflow.core import runner

    assert main(["new", "demo"]) == 0
    calls: list[dict[str, object]] = []

    def fake_start(
        root: Path,
        name: str,
        kind: str,
        command: str,
        *,
        argv: list[str] | None = None,
        port: int | None = None,
        options: object | None = None,
    ) -> jobs.Job:
        calls.append({"kind": kind, "argv": argv, "port": port, "options": options})
        jid = jobs.next_id()
        return jobs.create_job(root, jid, name, kind, command, f"state/logs/{jid}.log", argv=argv)

    monkeypatch.setattr(cli_main, "start_detached", fake_start)
    monkeypatch.setattr(
        runner, "describe_train", lambda proj: ("train.llamafactory", "lf train", ["lf", "train"])
    )
    monkeypatch.setattr(
        runner, "describe_serve", lambda proj, port: ("serve", f"serve :{port}", ["sv", str(port)])
    )
    capsys.readouterr()
    assert main(["train", "demo", "--detach"]) == 0
    assert main(["serve", "demo", "--detach", "--port", "9123"]) == 0
    assert calls[0]["argv"] == ["lf", "train"]
    assert calls[1]["argv"] == ["sv", "9123"]
    assert calls[1]["port"] == 9123


def test_sweep_report_honors_json_flag(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["new", "demo"]) == 0
    sw_dir = workspace / "projects" / "demo" / "experiments" / "sweeps" / "deadbeef"
    sw_dir.mkdir(parents=True)
    summary = {
        "key": "deadbeef",
        "models": ["m1"],
        "recipes": ["lora"],
        "combos": [],
        "succeeded": 1,
        "failed": 0,
        "finished_at": "2026-12-26T10:00:00+00:00",
    }
    (sw_dir / "sweep.json").write_text(json.dumps(summary), encoding="utf-8")
    capsys.readouterr()
    assert main(["--json", "sweep", "demo", "--report", "deadbeef"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"]["key"] == "deadbeef"
    assert payload["data"]["succeeded"] == 1


def test_cli_logs_enforces_symlink_confinement_and_scrubs_secrets(
    workspace: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ftflow.core import settings

    secret = "sk-cli-log-secret-998877"
    settings.update_settings(
        workspace, settings.SettingsPatch(chat_llm=settings.LlmSlotPatch(api_key=secret))
    )
    outside = tmp_path_factory.mktemp("outside-cli-log") / "secret.log"
    outside.write_text("TOP SECRET", encoding="utf-8")

    # 1) 绝对路径 / 越界 / 软链均拒绝
    jobs.create_job(workspace, "job-abs", "demo", "train", "cmd", str(outside))
    assert main(["logs", "job-abs"]) != 0
    jobs.create_job(workspace, "job-out", "demo", "train", "cmd", "state/secrets.json")
    assert main(["logs", "job-out"]) != 0
    sym_rel = "state/logs/job-sym.log"
    (workspace / sym_rel).parent.mkdir(parents=True, exist_ok=True)
    (workspace / sym_rel).symlink_to(outside)
    jobs.create_job(workspace, "job-sym", "demo", "train", "cmd", sym_rel)
    assert main(["logs", "job-sym"]) != 0

    # 2) tail 与 -f 跟随均脱敏密钥
    rel = "state/logs/job-scrub.log"
    log_path = workspace / rel
    log_path.write_text(f"start token={secret}\n", encoding="utf-8")
    jobs.create_job(workspace, "job-scrub", "demo", "train", "cmd", rel)
    jobs.mark_running(workspace, "job-scrub")
    capsys.readouterr()
    assert main(["--json", "logs", "job-scrub"]) == 0
    tail_out = capsys.readouterr().out
    assert secret not in tail_out

    def fake_sleep(_seconds: float) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"follow token={secret}\n")
        jobs.mark_finished(workspace, "job-scrub", 0)

    monkeypatch.setattr(time, "sleep", fake_sleep)
    assert main(["logs", "job-scrub", "-f"]) == 0
    follow_out = capsys.readouterr().out
    assert secret not in follow_out
    assert "follow token=" in follow_out


def test_cli_logs_allows_valid_sweep_log_and_rejects_cross_project_or_symlink(
    workspace: Path,
    tmp_path_factory: pytest.TempPathFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ftflow.core import settings

    assert main(["new", "demo"]) == 0
    assert main(["new", "other"]) == 0
    secret = "sk-sweep-cli-secret-445566"
    settings.update_settings(
        workspace, settings.SettingsPatch(chat_llm=settings.LlmSlotPatch(api_key=secret))
    )

    ok_rel = "projects/demo/experiments/sweeps/0123abcd/exp-001/train.log"
    ok_path = workspace / ok_rel
    ok_path.parent.mkdir(parents=True, exist_ok=True)
    ok_path.write_text(f"sweep ok token={secret}\n", encoding="utf-8")
    jobs.create_job(workspace, "job-sw-ok", "demo", "sweep", "cmd", ok_rel)
    capsys.readouterr()
    assert main(["--json", "logs", "job-sw-ok"]) == 0
    out = capsys.readouterr().out
    assert "sweep ok token=" in out
    assert secret not in out

    other_rel = "projects/other/experiments/sweeps/0123abcd/exp-001/train.log"
    other_path = workspace / other_rel
    other_path.parent.mkdir(parents=True, exist_ok=True)
    other_path.write_text("OTHER SWEEP", encoding="utf-8")
    jobs.create_job(workspace, "job-sw-cross", "demo", "sweep", "cmd", other_rel)
    assert main(["logs", "job-sw-cross"]) != 0

    outside = tmp_path_factory.mktemp("outside-sweep-cli") / "leak.log"
    outside.write_text("OUTSIDE SWEEP", encoding="utf-8")
    sym_rel = "projects/demo/experiments/sweeps/0123abcd/exp-002/train.log"
    sym_path = workspace / sym_rel
    sym_path.parent.mkdir(parents=True, exist_ok=True)
    sym_path.symlink_to(outside)
    jobs.create_job(workspace, "job-sw-sym", "demo", "sweep", "cmd", sym_rel)
    assert main(["logs", "job-sw-sym"]) != 0


def test_cli_retired_from_local_confirm_and_resolve_static(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from ftflow.cli import main as cli_main
    from ftflow.core import fs
    from ftflow.core.errors import EXIT_CONFIG, FtwError

    # --from retired
    with pytest.raises(SystemExit) as exc:
        cli_main.build_parser().parse_args(["import", "demo", "--from", "train.py"])
    assert exc.value.code == 2

    # _confirm matches EXIT_CONFIG on non-interactive stdin without --yes
    monkeypatch.setattr(cli_main.sys, "stdin", io.StringIO(""))
    with pytest.raises(FtwError) as confirm_exc:
        cli_main._confirm("确认？", yes=False)
    assert confirm_exc.value.code == EXIT_CONFIG
    assert cli_main._confirm("确认？", yes=True) is True

    # _resolve_static prefers packaged web/dist and catches FtwError safely
    pkg_web = tmp_path / "pkg-web"
    (pkg_web / "dist").mkdir(parents=True)
    monkeypatch.setattr(fs, "package_asset_dir", lambda kind: pkg_web)
    assert cli_main._resolve_static("") == pkg_web / "dist"

    def _missing_asset(kind: str) -> Path:
        raise FtwError("missing", code=EXIT_CONFIG)

    monkeypatch.setattr(fs, "package_asset_dir", _missing_asset)
    resolved = cli_main._resolve_static("")
    assert resolved is None or resolved.name == "dist"
