"""ADR-0023 CLI 接线单测：`ftflow model export`、`ftflow up`、`ftflow doctor` 与 `export` 文案。"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ftflow.adapters import llamafactory
from ftflow.cli.main import build_parser, main
from ftflow.core import doctor, hardware, jobs
from ftflow.core.errors import EXIT_APPROVAL, EXIT_CONCURRENT, EXIT_CONFIG, EXIT_LEAK
from ftflow.core.paths import WORKSPACE_CACHE_DIR
from ftflow.deploy import orchestrate, remote

CARD_12G = hardware.HardwareProfile(
    target="local",
    accelerator="cuda",
    gpu_name="NVIDIA GeForce RTX 4070 Ti",
    vram_total_mib=12282,
    compute_capability=8.9,
    bf16_supported=True,
    collected_at="2026-12-03T00:00:00+00:00",
)


def _snapshot_tree(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


def _seed_project_with_adapter(workspace: Path) -> Path:
    assert main(["new", "demo", "--goal", "客服问答"]) == 0
    project = workspace / "projects" / "demo"
    adapter_dir = project / "artifacts" / "adapters" / "exp-001"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16}), encoding="utf-8"
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter")
    return project


def _write_fake_export_engine(tmp_path: Path) -> Path:
    py_script = tmp_path / "fake_lf_export.py"
    py_script.write_text(
        "import pathlib, sys, yaml\n"
        "assert sys.argv[1] == 'export', sys.argv\n"
        "recipe = yaml.safe_load(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))\n"
        "out = pathlib.Path(recipe['export_dir'])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'model.safetensors').write_bytes(b'merged-bytes')\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "fake-lf-export"
    wrapper.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(py_script))} \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


def _write_fake_llama_cpp(tmp_path: Path) -> Path:
    tools_dir = tmp_path / "llama_cpp"
    tools_dir.mkdir(parents=True, exist_ok=True)
    (tools_dir / "convert_hf_to_gguf.py").write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--outfile') + 1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_bytes(b'GGUF-F16')\n",
        encoding="utf-8",
    )
    q_impl = tools_dir / "q_impl.py"
    q_impl.write_text(
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[2]).write_bytes(b'GGUF-QUANT')\n",
        encoding="utf-8",
    )
    quant = tools_dir / "llama-quantize"
    quant.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(q_impl))} \"$@\"\n",
        encoding="utf-8",
    )
    quant.chmod(0o755)
    return tools_dir


def _write_clean_raw(project: Path) -> None:
    raw = project / "datasets" / "source" / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "question": f"独立客服问题编号 {1000 + idx} 应该怎么处理？",
            "answer": f"请按照流程 {1000 + idx} 在系统内提交处理工单。",
        }
        for idx in range(20)
    ]
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


# ------------------------------------------------------------------ export 文案与 model export


def test_export_help_clarifies_skeleton_vs_model_export() -> None:
    """ADR-0023 §1：`ftflow export` 帮助文案明确区隔工程代码骨架与模型权重导出。"""
    help_text = build_parser().format_help()
    assert "ftflow model export" in help_text
    assert "工程代码骨架" in help_text


def test_req_ux_003_cli_model_export_dry_run_merged_ollama_and_git_guard(
    workspace: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-UX-003：`ftflow model export` 覆盖 dry-run、merged、ollama 与未忽略 git 路径拦截。"""
    project = _seed_project_with_adapter(workspace)
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)
    capsys.readouterr()

    # 1) --dry-run 零副作用
    before = _snapshot_tree(workspace)
    assert main(["--json", "model", "export", "demo", "--dry-run"]) == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["ok"] is True
    assert dry_payload["data"]["dry_run"] is True
    assert dry_payload["data"]["format"] == "merged"
    assert _snapshot_tree(workspace) == before

    # 2) --format merged 正常合并产出 manifest
    engine = _write_fake_export_engine(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
    assert main(["--json", "model", "export", "demo", "--format", "merged"]) == 0
    merged = json.loads(capsys.readouterr().out)
    assert merged["ok"] is True
    assert Path(merged["data"]["manifest_path"]).is_file()

    # 3) --format ollama 产出 GGUF + Modelfile
    tools_dir = _write_fake_llama_cpp(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools_dir))
    assert (
        main(
            [
                "--json",
                "model",
                "export",
                "demo",
                "--format",
                "ollama",
                "--ollama-name",
                "demo-cs:v1",
            ]
        )
        == 0
    )
    ollama = json.loads(capsys.readouterr().out)
    assert ollama["ok"] is True
    assert Path(ollama["data"]["modelfile"]).is_file()
    assert ollama["data"]["ollama_command"] == "ollama create demo-cs:v1 -f Modelfile"

    # 4) --out 落入未忽略 git 路径 → 退码 2 且零写入
    ext_repo = tmp_path / "ext_repo"
    ext_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=ext_repo, check=True)
    forbidden_out = ext_repo / "weights"
    assert (
        main(["--json", "model", "export", "demo", "--out", str(forbidden_out)]) == EXIT_CONFIG
    )
    err = json.loads(capsys.readouterr().out)
    assert err["ok"] is False
    assert err["code"] == EXIT_CONFIG
    assert not forbidden_out.exists()
    assert not (project / "weights_in_repo").exists()


# ------------------------------------------------------------------ ftflow up


def test_req_ux_004_cli_up_dry_run_is_zero_side_effects(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """REQ-UX-004：`ftflow up --dry-run` 严格零副作用并输出每步 run/skip 计划与等价 CLI。"""
    assert main(["new", "demo", "--goal", "客服问答"]) == 0
    capsys.readouterr()
    before = _snapshot_tree(workspace)

    assert main(["--json", "up", "demo", "--eval", "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"]["dry_run"] is True
    steps = {item["step"]: item for item in payload["data"]["steps"]}
    assert steps["validate"]["action"] == "run"
    assert steps["select"]["action"] == "run"
    assert steps["data.build"]["action"] == "run"
    assert steps["audit"]["action"] == "run"
    assert steps["train"]["action"] == "run"
    assert steps["eval"]["action"] == "run"
    assert all(item["cli"].startswith("ftflow ") for item in steps.values())
    assert _snapshot_tree(workspace) == before


def test_req_ux_004_cli_up_orchestrates_and_skips_idempotently(
    workspace: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-UX-004：`ftflow up` 按序执行全链路，第二次重跑自动跳过已选型与已构建数据。"""
    assert main(["new", "demo", "--goal", "客服问答"]) == 0
    project = workspace / "projects" / "demo"
    _write_clean_raw(project)

    monkeypatch.setattr(hardware, "profile", lambda *a, **kw: CARD_12G)
    fake_train = tmp_path / "fake-lf"
    fake_train.write_text('#!/bin/sh\necho "fake-train $@"\n', encoding="utf-8")
    fake_train.chmod(0o755)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(fake_train))

    fake_eval_py = tmp_path / "fake-eval-py"
    fake_eval_py.write_text(
        "#!/bin/sh\nmkdir -p reports\necho '{\"ok\": true}' > reports/evaluation.json\n",
        encoding="utf-8",
    )
    fake_eval_py.chmod(0o755)
    monkeypatch.setenv("FTFLOW_PYTHON", str(fake_eval_py))
    capsys.readouterr()

    # 首次 up：完整跑 validate → select → data.build → audit → train → eval
    assert main(["--json", "up", "demo", "--eval"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["ok"] is True
    first_steps = {item["step"]: item["status"] for item in first["data"]["steps"]}
    assert first_steps["validate"] == "ok"
    assert first_steps["select"] == "ok"
    assert first_steps["data.build"] == "succeeded"
    assert first_steps["audit"] == "ok"
    assert first_steps["train"] == "succeeded"
    assert first_steps["eval"] == "succeeded"
    assert (project / "reports" / "evaluation.json").is_file()

    # 第二次 --dry-run：select 与 data.build 应均为 skip
    assert main(["--json", "up", "demo", "--dry-run"]) == 0
    second_plan = json.loads(capsys.readouterr().out)
    plan_steps = {item["step"]: item["action"] for item in second_plan["data"]["steps"]}
    assert plan_steps["select"] == "skip"
    assert plan_steps["data.build"] == "skip"
    assert plan_steps["audit"] == "run"


def test_req_ux_004_cli_up_remote_requires_yes_and_overlap_blocks(
    workspace: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ftflow up` 远端派发无 --yes 退码 6（R4），数据重叠在 audit 阶段退码 11（R2）。"""
    assert main(["new", "demo", "--goal", "客服问答"]) == 0
    project = workspace / "projects" / "demo"
    _write_clean_raw(project)
    assert main(["run", "demo"]) == 0
    monkeypatch.setattr(hardware, "profile", lambda *a, **kw: CARD_12G)
    capsys.readouterr()

    # 远端派发未加 --yes → 退出码 6（EXIT_APPROVAL）
    assert main(["--json", "up", "demo", "--target", "gpu1"]) == EXIT_APPROVAL
    denied = json.loads(capsys.readouterr().out)
    assert denied["code"] == EXIT_APPROVAL

    # 远端派发加 --yes → 走 orchestrate.deploy
    seen: list[tuple[str, str]] = []

    def _fake_deploy(root: Path, name: str, target: str, **kwargs: Any) -> dict[str, Any]:
        seen.append((name, target))
        return {"job_id": "job-rem-up", "target": target, "replayed": False}

    monkeypatch.setattr(orchestrate, "deploy", _fake_deploy)
    assert main(["--json", "up", "demo", "--target", "gpu1", "--yes"]) == 0
    ok_remote = json.loads(capsys.readouterr().out)
    assert ok_remote["ok"] is True
    assert seen == [("demo", "gpu1")]

    # 注入 train/test 重叠 → R2 fail-closed 退码 11
    validated = project / "datasets" / "validated"
    dup_line = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "重复的测试问题"},
                {"role": "assistant", "content": "好"},
            ]
        },
        ensure_ascii=False,
    )
    (validated / "train.jsonl").write_text(dup_line + "\n", encoding="utf-8")
    (validated / "test.jsonl").write_text(dup_line + "\n", encoding="utf-8")
    assert main(["--json", "up", "demo", "--target", "gpu1", "--yes"]) == EXIT_LEAK


# ------------------------------------------------------------------ ftflow doctor


def test_req_ux_004_cli_doctor_readonly_remote_and_fix_gates(
    workspace: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-UX-004：`ftflow doctor` 只读体检、远端检查回调、`--fix` R1(17) 与 R4(6) 门禁。"""
    # 1) 只读体检：不创建缺失目录
    shutil.rmtree(workspace / WORKSPACE_CACHE_DIR)
    assert not (workspace / WORKSPACE_CACHE_DIR).exists()
    before = _snapshot_tree(workspace)
    capsys.readouterr()
    assert main(["--json", "doctor"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    ids = {item["id"] for item in report["data"]["checks"]}
    assert {"python_version", "tool_uv", "tool_git", "workspace_ready"} <= ids
    assert _snapshot_tree(workspace) == before

    # 2) --target 走组合根注册的远端检查器
    monkeypatch.setattr(
        remote, "ensure_host_key", lambda root, alias, accept_new=False: "SHA256:pin"
    )
    monkeypatch.setattr(
        remote,
        "probe",
        lambda root, alias: {
            "alias": alias,
            "host": "10.0.0.8",
            "system": "Linux",
            "python": "Python 3.12.4",
            "gpu": "/usr/bin/nvidia-smi",
            "agent_dir_exists": True,
        },
    )
    monkeypatch.setattr(
        remote,
        "status",
        lambda root, alias: {
            "alias": alias,
            "installed": True,
            "running": True,
            "pid": 123,
            "port": 55100,
            "version": "0.1.0",
        },
    )
    try:
        assert main(["--json", "doctor", "--target", "gpu1"]) == 0
        rem_report = json.loads(capsys.readouterr().out)
        rem_ids = {item["id"]: item["ok"] for item in rem_report["data"]["checks"]}
        assert rem_ids["remote_host_key"] is True
        assert rem_ids["remote_ssh"] is True
        assert rem_ids["remote_gpu"] is True
        assert rem_ids["remote_agent"] is True

        # 3) --fix 无 --yes → 退码 6（R4），零改动
        assert main(["--json", "doctor", "--fix"]) == EXIT_APPROVAL
        denied = json.loads(capsys.readouterr().out)
        assert denied["code"] == EXIT_APPROVAL
        assert not (workspace / WORKSPACE_CACHE_DIR).exists()

        # 4) 在跑任务时 --fix --yes → 退码 17（R1/R7），零改动
        job_id = jobs.next_id()
        jobs.create_job(
            workspace,
            job_id,
            "demo",
            "train.llamafactory",
            "train",
            f"state/logs/{job_id}.log",
        )
        jobs.mark_running(workspace, job_id)
        assert main(["--json", "doctor", "--fix", "--yes"]) == EXIT_CONCURRENT
        blocked = json.loads(capsys.readouterr().out)
        assert blocked["code"] == EXIT_CONCURRENT
        assert not (workspace / WORKSPACE_CACHE_DIR).exists()

        # 5) 结束任务后 --fix --yes → 退码 0，补建目录并写审计，复查变绿
        jobs.mark_finished(workspace, job_id, 0)
        shutil.rmtree(workspace / "state")
        assert main(["--json", "doctor", "--fix", "--yes"]) == 0
        fixed = json.loads(capsys.readouterr().out)
        assert fixed["ok"] is True
        assert (workspace / WORKSPACE_CACHE_DIR).is_dir()
        assert (workspace / "state").is_dir()
        assert (workspace / "agent" / "audit" / "doctor.jsonl").is_file()
        after_ws = next(
            item for item in fixed["data"]["after"] if item["id"] == "workspace_ready"
        )
        assert after_ws["ok"] is True
    finally:
        # 清理远程回调避免污染同进程其他测试
        doctor.register_remote_checker(None)
