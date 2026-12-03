"""REQ-UX-003 模型权重导出与 R5/R12 守卫单测（ADR-0023 §1）。"""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.adapters import llamafactory
from ftflow.core import jobs, locks, model_export
from ftflow.core.errors import EXIT_CONFIG, EXIT_PREFLIGHT, FtwError
from ftflow.core.export import EXIT_EXPORT
from ftflow.core.workspace import init_workspace, new_project


def _make_project(tmp_path: Path, *, with_adapter: bool = True) -> tuple[Path, Path]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服问答", None)
    if with_adapter:
        adapter_dir = project / "artifacts" / "adapters" / "exp-001"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 16}), encoding="utf-8"
        )
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter-bytes")
    return root, project


def _write_fake_engine(tmp_path: Path, *, fail: bool = False) -> Path:
    """写一个模拟 llamafactory-cli export 的可执行脚本，按配方写出模拟权重。"""
    py_script = tmp_path / "fake_lf_impl.py"
    if fail:
        py_script.write_text(
            "import sys\nprint('merge boom', file=sys.stderr)\nsys.exit(3)\n",
            encoding="utf-8",
        )
    else:
        py_script.write_text(
            "import pathlib, sys, yaml\n"
            "assert sys.argv[1] == 'export', sys.argv\n"
            "recipe = yaml.safe_load(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))\n"
            "out = pathlib.Path(recipe['export_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'model.safetensors').write_bytes(b'merged-safetensors-payload')\n"
            "(out / 'config.json').write_text('{\"model_type\": \"qwen2\"}', encoding='utf-8')\n",
            encoding="utf-8",
        )
    wrapper = tmp_path / "fake-lf-cli"
    wrapper.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(py_script))} \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


def _write_fake_llama_cpp(tmp_path: Path) -> Path:
    """在独立目录写模拟 convert_hf_to_gguf.py 与 llama-quantize。"""
    tools_dir = tmp_path / "llama_cpp"
    tools_dir.mkdir(parents=True, exist_ok=True)
    convert = tools_dir / "convert_hf_to_gguf.py"
    convert.write_text(
        "import pathlib, sys\n"
        "outfile = pathlib.Path(sys.argv[sys.argv.index('--outfile') + 1])\n"
        "outfile.parent.mkdir(parents=True, exist_ok=True)\n"
        "outfile.write_bytes(b'GGUF-F16-PAYLOAD')\n",
        encoding="utf-8",
    )
    quantize_impl = tools_dir / "quantize_impl.py"
    quantize_impl.write_text(
        "import pathlib, sys\n"
        "src, dst, qtype = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]\n"
        "assert src.is_file(), src\n"
        "dst.write_bytes(f'GGUF-{qtype}-PAYLOAD'.encode())\n",
        encoding="utf-8",
    )
    quantize = tools_dir / "llama-quantize"
    quantize.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(quantize_impl))} \"$@\"\n",
        encoding="utf-8",
    )
    quantize.chmod(0o755)
    return tools_dir


def test_adapter_render_export_recipe_and_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """适配器应生成标准合并配方字典并拼出固定版本 CLI export 命令。"""
    recipe = llamafactory.render_export_recipe(
        model_path="/models/qwen",
        adapter_path="/proj/artifacts/adapters/exp-001",
        export_dir="/proj/artifacts/exports/exp-001-merged",
    )
    assert recipe == {
        "model_name_or_path": "/models/qwen",
        "adapter_name_or_path": "/proj/artifacts/adapters/exp-001",
        "template": "qwen",
        "finetuning_type": "lora",
        "export_dir": "/proj/artifacts/exports/exp-001-merged",
        "export_size": 2,
        "export_device": "auto",
        "export_legacy_format": False,
    }
    engine = _write_fake_engine(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
    recipe_path = tmp_path / "export_recipe.yaml"
    assert llamafactory.export_command(recipe_path) == [str(engine), "export", str(recipe_path)]


def test_req_ux_003_dry_run_has_zero_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-UX-003：--dry-run 返回完整计划，不创建目录、不起进程、不写 JobStore。"""
    root, project = _make_project(tmp_path)
    monkeypatch.delenv("FTFLOW_LLAMAFACTORY", raising=False)
    expected_out = project / "artifacts" / "exports" / "exp-001-merged"
    assert not expected_out.exists()
    assert not jobs.store_path(root).exists()

    plan = model_export.export_model(root, "demo", fmt="merged", dry_run=True)

    assert plan["ok"] is True
    assert plan["dry_run"] is True
    assert plan["format"] == "merged"
    assert plan["adapter"] == "artifacts/adapters/exp-001"
    assert Path(plan["output_dir"]) == expected_out.resolve()
    assert Path(plan["manifest_path"]) == (expected_out / model_export.MANIFEST_NAME).resolve()
    assert len(plan["commands"]) == 1
    assert "export" in plan["commands"][0]
    assert not expected_out.exists()
    assert not jobs.store_path(root).exists()


def test_req_ux_003_merged_produces_manifest_with_sha256_and_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-UX-003：--format merged 执行合并，优先本地快照并产出带 sha256 的清单与 Job。"""
    root, project = _make_project(tmp_path)
    engine = _write_fake_engine(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    # 造一份本地 ModelScope 快照，验证 models.resolve_snapshot 优先命中
    snapshot = root / "cache" / "models" / "Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "master"
    snapshot.mkdir(parents=True)

    result = model_export.export_model(root, "demo", fmt="merged")

    assert result["ok"] is True
    assert result["dry_run"] is False
    out_dir = Path(result["output_dir"])
    assert out_dir == (project / "artifacts" / "exports" / "exp-001-merged").resolve()
    assert (out_dir / "cmd.json").is_file()
    recipe = yaml.safe_load((out_dir / "export_recipe.yaml").read_text(encoding="utf-8"))
    assert recipe["model_name_or_path"] == str(snapshot)

    manifest_path = Path(result["manifest_path"])
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["base_model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert manifest["adapter"] == "artifacts/adapters/exp-001"
    assert manifest["format"] == "merged"
    assert manifest["quant"] is None
    assert manifest["created_at"]
    files_by_path = {entry["path"]: entry for entry in manifest["files"]}
    assert "model.safetensors" in files_by_path
    expected_sha = hashlib.sha256(b"merged-safetensors-payload").hexdigest()
    assert files_by_path["model.safetensors"]["sha256"] == expected_sha
    assert files_by_path["model.safetensors"]["size"] == len(b"merged-safetensors-payload")

    job = jobs.get_job(root, result["job_id"])
    assert job.kind == "model.export"
    assert job.status == "succeeded"
    assert job.exit_code == 0


def test_req_ux_003_ollama_generates_valid_modelfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-UX-003：--format ollama 完成 GGUF 转换量化并生成有效 Modelfile。"""
    root, _project = _make_project(tmp_path)
    engine = _write_fake_engine(tmp_path)
    tools_dir = _write_fake_llama_cpp(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools_dir))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    result = model_export.export_model(
        root,
        "demo",
        fmt="ollama",
        quant="q4_k_m",
        ollama_name="cs-bot:v1",
        register=False,
    )

    assert result["ok"] is True
    out_dir = Path(result["output_dir"])
    assert (out_dir / "model-q4_k_m.gguf").is_file()
    modelfile_path = Path(result["modelfile"])
    assert modelfile_path.is_file()
    content = modelfile_path.read_text(encoding="utf-8")
    assert "FROM ./model-q4_k_m.gguf" in content
    assert "TEMPLATE" in content
    assert 'PARAMETER stop "<|im_end|>"' in content
    assert result["ollama_command"] == "ollama create cs-bot:v1 -f Modelfile"
    assert result["registered"] is False

    # 验证带 system prompt 的渲染辅助
    custom = model_export.render_ollama_modelfile("model-q8_0.gguf", system="你是售后专家")
    assert "FROM ./model-q8_0.gguf" in custom
    assert 'SYSTEM """你是售后专家"""' in custom


def test_req_ux_003_out_in_unignored_git_repo_exits_2_with_zero_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-UX-003（R5/R12）：--out 落入未忽略 git 路径退码 2 且绝不写入任何文件。"""
    root, project = _make_project(tmp_path)
    engine = _write_fake_engine(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))

    # 1) 工程仓库内未忽略路径（即使 dry_run 也早拒绝）
    unignored_in_project = project / "weights_out"
    with pytest.raises(FtwError) as caught_dry:
        model_export.export_model(root, "demo", out_dir=unignored_in_project, dry_run=True)
    assert caught_dry.value.code == EXIT_CONFIG
    assert not unignored_in_project.exists()

    # 2) 外部独立 git 仓库内未忽略路径
    external_repo = tmp_path / "ext_repo"
    external_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=external_repo, check=True)
    target = external_repo / "exported_model"
    with pytest.raises(FtwError) as caught:
        model_export.export_model(root, "demo", out_dir=target)
    assert caught.value.code == EXIT_CONFIG
    assert not target.exists()

    # 3) 仓库外非 git 目录则放行（先 dry_run 验证护栏通过）
    outside_dir = tmp_path / "plain_outside" / "exp-001"
    plan = model_export.export_model(root, "demo", out_dir=outside_dir, dry_run=True)
    assert plan["ok"] is True


def test_req_ux_003_non_empty_destination_exits_8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-UX-003（§2.3 #1）：目标目录非空时拒绝覆盖并退码 8。"""
    root, project = _make_project(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(_write_fake_engine(tmp_path)))
    existing = project / "artifacts" / "exports" / "exp-001-merged"
    existing.mkdir(parents=True, exist_ok=True)
    sentinel = existing / "keep.bin"
    sentinel.write_bytes(b"precious")

    with pytest.raises(FtwError) as caught:
        model_export.export_model(root, "demo", fmt="merged")
    assert caught.value.code == EXIT_EXPORT
    assert sentinel.read_bytes() == b"precious"


def test_req_ux_003_missing_adapter_and_traversal_exit_2(tmp_path: Path) -> None:
    """缺少 adapter 或路径穿越时退码 2。"""
    root, project = _make_project(tmp_path, with_adapter=False)
    with pytest.raises(FtwError) as caught_missing:
        model_export.export_model(root, "demo", fmt="merged")
    assert caught_missing.value.code == EXIT_CONFIG

    with pytest.raises(FtwError) as caught_traversal:
        model_export.resolve_adapter(project, "../../etc")
    assert caught_traversal.value.code == EXIT_CONFIG


def test_req_ux_003_missing_gguf_tools_exits_10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缺少 llama.cpp 工具时退码 10（EXIT_PREFLIGHT）且不留半成品目录。"""
    root, project = _make_project(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(_write_fake_engine(tmp_path)))
    monkeypatch.delenv("FTFLOW_LLAMA_CPP_DIR", raising=False)
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)
    monkeypatch.setattr(model_export.shutil, "which", lambda _name: None)

    out_dir = project / "artifacts" / "exports" / "exp-001-gguf"
    with pytest.raises(FtwError) as caught:
        model_export.export_model(root, "demo", fmt="gguf", quant="q4_k_m")
    assert caught.value.code == EXIT_PREFLIGHT
    assert "FTFLOW_LLAMA_CPP_DIR" in (caught.value.hint or "")
    assert not out_dir.exists()


def test_req_ux_003_concurrent_running_train_exits_17(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-UX-003（R6）：存在在跑训练任务或工程锁被占时退码 17。"""
    root, _project = _make_project(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(_write_fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    # 1) JobStore 存在 running 任务 → runner.reject_concurrent 退码 17
    job_id = jobs.next_id()
    jobs.create_job(root, job_id, "demo", "train.sft", "train", f"state/logs/{job_id}.log")
    jobs.mark_running(root, job_id)
    with pytest.raises(FtwError) as caught_job:
        model_export.export_model(root, "demo", fmt="merged")
    assert caught_job.value.code == locks.CONCURRENT_EXIT

    # 2) 结束任务后由外部持有 flock 工程锁 → locks.acquire 同样退码 17
    jobs.mark_finished(root, job_id, 0)
    with locks.acquire(root, ("project-demo",)):
        with pytest.raises(FtwError) as caught_lock:
            model_export.export_model(root, "demo", fmt="merged")
    assert caught_lock.value.code == locks.CONCURRENT_EXIT


def test_export_failure_marks_job_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """引擎合并子进程退出非零时，JobStore 标记为 failed 并抛 EXIT_EXPORT。"""
    root, _project = _make_project(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(_write_fake_engine(tmp_path, fail=True)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    with pytest.raises(FtwError) as caught:
        model_export.export_model(root, "demo", fmt="merged")
    assert caught.value.code == EXIT_EXPORT

    listed: list[Any] = jobs.list_jobs(root, limit=5)
    assert listed and listed[0].kind == "model.export"
    assert listed[0].status == "failed"


def test_ollama_register_requires_cli_and_invokes_create_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """register=True 时缺 ollama CLI 退码 10；存在时执行 ollama create。"""
    root, _project = _make_project(tmp_path)
    engine = _write_fake_engine(tmp_path)
    tools_dir = _write_fake_llama_cpp(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools_dir))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    # 1) 缺 ollama CLI → EXIT_PREFLIGHT (10)
    monkeypatch.setattr(model_export.shutil, "which", lambda _name: None)
    with pytest.raises(FtwError) as caught:
        model_export.export_model(
            root, "demo", fmt="ollama", quant="f16", ollama_name="demo-f16", register=True
        )
    assert caught.value.code == EXIT_PREFLIGHT

    # 2) 提供模拟 ollama CLI → 执行登记并记下被调参数
    marker = tmp_path / "ollama_args.txt"
    fake_ollama = tmp_path / "ollama"
    fake_ollama.write_text(
        f"#!/bin/sh\necho \"$@\" > {shlex.quote(str(marker))}\n",
        encoding="utf-8",
    )
    fake_ollama.chmod(0o755)
    monkeypatch.setattr(
        model_export.shutil,
        "which",
        lambda name: str(fake_ollama) if name == "ollama" else None,
    )
    result = model_export.export_model(
        root, "demo", fmt="ollama", quant="f16", ollama_name="demo-f16", register=True
    )
    assert result["ok"] is True
    assert result["registered"] is True
    assert marker.read_text(encoding="utf-8").strip() == "create demo-f16 -f Modelfile"
