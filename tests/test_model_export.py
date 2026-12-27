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

    out_dir = project / "artifacts" / "exports" / "exp-001-gguf-q4_k_m"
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


def test_five_family_templates_match_deepseek_before_qwen_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """五系列模板自动匹配（DeepSeek 优先于 Qwen）、未知回退警告与 backend_options 覆写。"""
    ds = model_export.match_export_template("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    assert ds.recipe_template == "deepseekr1"
    assert "<｜end▁of▁sentence｜>" in ds.stop_tokens
    assert ds.warning is False

    llama = model_export.match_export_template("meta-llama/Llama-3.1-8B-Instruct")
    assert llama.recipe_template == "llama3"
    assert "<|eot_id|>" in llama.stop_tokens

    gemma = model_export.match_export_template("google/gemma-2-2b-it")
    assert gemma.recipe_template == "gemma"
    assert "<end_of_turn>" in gemma.stop_tokens

    glm = model_export.match_export_template("THUDM/glm-4-9b-chat")
    assert glm.recipe_template == "glm4"
    assert "<|endoftext|>" in glm.stop_tokens

    qwen = model_export.match_export_template("Qwen/Qwen2.5-7B-Instruct")
    assert qwen.recipe_template == "qwen"
    assert "<|im_end|>" in qwen.stop_tokens

    unknown = model_export.match_export_template("unknown/custom-model")
    assert unknown.recipe_template == "qwen"
    assert unknown.warning is True

    # 空 model_id/template_name 保持 ChatML 默认（向后兼容）
    default_mf = model_export.render_ollama_modelfile("model-q4_k_m.gguf")
    assert "<|im_end|>" in default_mf

    # 指定 model_id 渲染对应架构 stop token
    ds_mf = model_export.render_ollama_modelfile(
        "model-q4_k_m.gguf", model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    )
    assert "<｜end▁of▁sentence｜>" in ds_mf

    # backend_options.template 优先于自动匹配
    root, project = _make_project(tmp_path)
    spec_path = project / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["model"]["id"] = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    spec["training"]["backend_options"] = {"template": "llama3"}
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    monkeypatch.delenv("FTFLOW_LLAMAFACTORY", raising=False)
    plan = model_export.export_model(root, "demo", fmt="ollama", dry_run=True)
    assert plan["template"] == "llama3"


def test_export_dir_naming_includes_quant_for_gguf_and_ollama(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """merged 保持 exp-001-merged；gguf/ollama 带量化后缀防止 q4_k_m 与 q8_0 撞车。"""
    root, project = _make_project(tmp_path)
    monkeypatch.delenv("FTFLOW_LLAMAFACTORY", raising=False)

    merged = model_export.export_model(root, "demo", fmt="merged", dry_run=True)
    q4 = model_export.export_model(root, "demo", fmt="gguf", quant="q4_k_m", dry_run=True)
    q8 = model_export.export_model(root, "demo", fmt="gguf", quant="q8_0", dry_run=True)
    ol = model_export.export_model(root, "demo", fmt="ollama", quant="q8_0", dry_run=True)

    assert Path(merged["output_dir"]) == (project / "artifacts/exports/exp-001-merged").resolve()
    assert Path(q4["output_dir"]) == (project / "artifacts/exports/exp-001-gguf-q4_k_m").resolve()
    assert Path(q8["output_dir"]) == (project / "artifacts/exports/exp-001-gguf-q8_0").resolve()
    assert Path(ol["output_dir"]) == (project / "artifacts/exports/exp-001-ollama-q8_0").resolve()


def test_gguf_quant_auto_cleans_f16_and_manifest_has_no_stale_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """q4_k_m/q8_0 成功后自动删除 model-f16.gguf 且不留过期哈希；f16 保留。"""
    root, _project = _make_project(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(_write_fake_engine(tmp_path)))
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(_write_fake_llama_cpp(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    for quant in ("q4_k_m", "q8_0"):
        res = model_export.export_model(root, "demo", fmt="gguf", quant=quant)
        out_dir = Path(res["output_dir"])
        assert not (out_dir / "model-f16.gguf").exists()
        final_file = out_dir / f"model-{quant}.gguf"
        assert final_file.is_file()
        manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
        assert manifest["cleaned_intermediate"] == ["model-f16.gguf"]
        paths_map = {item["path"]: item for item in manifest["files"]}
        assert "model-f16.gguf" not in paths_map
        expected_sha = hashlib.sha256(final_file.read_bytes()).hexdigest()
        assert paths_map[f"model-{quant}.gguf"]["sha256"] == expected_sha

    res_f16 = model_export.export_model(root, "demo", fmt="gguf", quant="f16")
    out_f16 = Path(res_f16["output_dir"])
    assert (out_f16 / "model-f16.gguf").is_file()
    manifest_f16 = json.loads(Path(res_f16["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest_f16["cleaned_intermediate"] == []
    assert any(item["path"] == "model-f16.gguf" for item in manifest_f16["files"])


def test_run_export_with_held_lock_streams_stdout_no_relock_no_retry_no_orphan_exp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """后台导出复用已持锁与已建 Job（无孤儿 exp-NNN、单写 stdout、禁误重试与 OOM 自愈）。"""
    from ftflow.runtime import model_export_cli
    from ftflow.supervisor import service, worker

    root, project = _make_project(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(_write_fake_engine(tmp_path)))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    # 1) 外部持有 project_lock 且预建 running job（run_dir=None）
    job_id = jobs.next_id()
    log_rel = f"state/logs/{job_id}.log"
    jobs.create_job(root, job_id, "demo", "model.export", "export", log_rel, run_dir=None)
    jobs.mark_running(root, job_id)
    with locks.acquire(root, ("project-demo",)):
        rc = model_export_cli.main(
            [str(root), "demo", "--job-id", job_id, "--format", "merged"]
        )
    assert rc == 0
    captured = capsys.readouterr()
    assert "export" in captured.out
    assert not (root / log_rel).exists()
    assert len(jobs.list_jobs(root, limit=10)) == 1
    assert not list((project / "experiments").glob("exp-*"))

    # 2) EXIT_RUNTIME / 未预期异常映射为非重试 EXIT_EXPORT (8)
    def _boom_runtime(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise FtwError("runtime boom", code=9)

    monkeypatch.setattr(model_export, "run_export_with_held_lock", _boom_runtime)
    cli_args = [str(root), "demo", "--job-id", job_id, "--format", "merged"]
    assert model_export_cli.main(cli_args) == EXIT_EXPORT

    def _boom_exc(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(model_export, "run_export_with_held_lock", _boom_exc)
    assert model_export_cli.main(cli_args) == EXIT_EXPORT

    # 3) service.start_detached(kind="model.export") 跳过 prepare_run，run_dir=None，无孤儿 exp-NNN
    class _DummyChild:
        pid = 12345

    monkeypatch.setattr(service, "_spawn_worker", lambda *_a, **_kw: _DummyChild())
    monkeypatch.setattr(service, "_child_pgid", lambda _c: 12345)
    jobs.mark_finished(root, job_id, 0)
    started = service.start_detached(
        root,
        "demo",
        model_export.KIND_MODEL_EXPORT,
        "ftflow model export demo",
        argv=[sys.executable, "-m", "ftflow.runtime.model_export_cli", str(root), "demo"],
    )
    assert started.run_dir is None
    assert "--job-id" in (started.argv or [])
    assert not list((project / "experiments").glob("exp-*"))

    # 4) worker._run_with_restart 对 model.export 跳过 _heal_plan 与自动重启
    heal_calls = 0

    def _spy_heal(*_a: Any, **_kw: Any) -> tuple[None, None]:
        nonlocal heal_calls
        heal_calls += 1
        return None, None

    child_calls = 0

    def _fail_child(*_a: Any, **_kw: Any) -> int:
        nonlocal child_calls
        child_calls += 1
        return 9

    monkeypatch.setattr(worker, "_heal_plan", _spy_heal)
    monkeypatch.setattr(worker, "_run_child", _fail_child)
    import io

    buf = io.StringIO()
    hb = worker._Heartbeat(root, started.id, 1, 1)
    exit_code, restarts = worker._run_with_restart(root, started, ["false"], buf, hb)
    assert exit_code == 9
    assert restarts == 0
    assert child_calls == 1
    assert heal_calls == 0


def test_resolve_adapter_requires_adapter_config_and_no_symlink(tmp_path: Path) -> None:
    """resolve_adapter 必须拒绝缺 adapter_config.json、软链、NUL、反斜杠与越界路径。"""
    root, project = _make_project(tmp_path, with_adapter=False)
    bare = project / "artifacts" / "adapters" / "exp-002"
    bare.mkdir(parents=True)
    with pytest.raises(FtwError) as missing_cfg:
        model_export.resolve_adapter(project, "exp-002")
    assert missing_cfg.value.code == EXIT_CONFIG

    outside = tmp_path / "ext_adapter"
    outside.mkdir()
    (outside / "adapter_config.json").write_text("{}", encoding="utf-8")
    (project / "artifacts" / "adapters" / "exp-003").symlink_to(outside)
    with pytest.raises(FtwError) as symlink_err:
        model_export.resolve_adapter(project, "exp-003")
    assert symlink_err.value.code == EXIT_CONFIG

    for bad in ("bad\x00name", "a\\b", "/abs/path"):
        with pytest.raises(FtwError) as bad_err:
            model_export.resolve_adapter(project, bad)
        assert bad_err.value.code == EXIT_CONFIG


def test_darwin_mps_export_lock_omits_gpu_lock_without_changing_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Darwin MPS 下仅 model.export 省略 gpu 锁；train.*/eval.*/export.*/容器保持不变。"""
    from ftflow.core import runner

    _root, project = _make_project(tmp_path)
    monkeypatch.setattr(runner.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: True)

    assert runner.lock_resources("model.export", "demo", "all") == ("project-demo",)
    assert model_export._export_lock_names(project, "demo") == ("project-demo",)
    assert runner.lock_resources("train.sft", "demo", "all") == ("project-demo", "gpu-all")
    assert runner.lock_resources("eval.compare", "demo", "all") == ("project-demo", "gpu-all")
    assert runner.lock_resources("export.package", "demo", "all") == ("project-demo", "gpu-all")
    assert runner.lock_resources("model.export.container", "demo", "all") == (
        "project-demo",
        "gpu-all",
    )
    monkeypatch.setattr(runner.platform, "system", lambda: "Linux")
    assert runner.lock_resources("model.export", "demo", "all") == ("project-demo", "gpu-all")


def test_gguf_quantize_failure_preserves_intermediate_f16_and_skips_symlink_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """量化失败时须保留 model-f16.gguf 以便排障，且清理逻辑拒绝删除符号链接。"""
    root, _project = _make_project(tmp_path)
    tools_dir = _write_fake_llama_cpp(tmp_path)
    (tools_dir / "quantize_impl.py").write_text(
        "import sys\nprint('quantize boom', file=sys.stderr)\nsys.exit(5)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(_write_fake_engine(tmp_path)))
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools_dir))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)

    with pytest.raises(FtwError) as caught:
        model_export.export_model(root, "demo", fmt="gguf", quant="q4_k_m")
    assert caught.value.code == EXIT_EXPORT
    out_dir = _project / "artifacts" / "exports" / "exp-001-gguf-q4_k_m"
    assert (out_dir / "model-f16.gguf").is_file()
    assert not (out_dir / "model-q4_k_m.gguf").exists()

    # 若 model-f16.gguf 被替换成符号链接，_cleanup_intermediate_f16 必须跳过 unlink
    outside = tmp_path / "external-f16.gguf"
    outside.write_bytes(b"keep-me")
    sym_dir = tmp_path / "sym-export"
    sym_dir.mkdir()
    (sym_dir / "model-q4_k_m.gguf").write_bytes(b"quantized")
    sym_f16 = sym_dir / "model-f16.gguf"
    sym_f16.symlink_to(outside)
    plan = model_export._build_plan(
        root, "demo", model_export.ExportOptions(fmt="gguf", quant="q4_k_m", out_dir=tmp_path / "p")
    )
    sym_plan = model_export.replace(plan, destination=sym_dir)
    assert model_export._cleanup_intermediate_f16(sym_plan) == []
    assert sym_f16.is_symlink()
    assert outside.read_bytes() == b"keep-me"


def test_describe_model_export_uses_equals_form_for_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """describe_model_export 在 argv 与 CLI 字符串中使用 --adapter=<val> 防止前导 '-' 误解析。"""
    root, _project = _make_project(tmp_path)
    monkeypatch.delenv("FTFLOW_LLAMAFACTORY", raising=False)
    opts = model_export.ExportOptions(fmt="merged", adapter="exp-001", dry_run=True)
    _kind, command, argv, _preview = model_export.describe_model_export(root, "demo", options=opts)
    assert "--adapter=exp-001" in argv
    assert "--adapter=exp-001" in command
