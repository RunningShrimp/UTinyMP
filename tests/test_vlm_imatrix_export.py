"""VLM mmproj 双文件 GGUF 导出、imatrix 校准与头校验单测（ADR-0035 / REQ-ADV-003）。"""

from __future__ import annotations

import json
import os
import shlex
import struct
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.adapters import llamafactory
from ftflow.core import jobs, llama_cpp, model_export, models, ports, spec
from ftflow.core.errors import EXIT_CONFIG, EXIT_PREFLIGHT, FtwError
from ftflow.core.export import EXIT_EXPORT
from ftflow.core.workspace import init_workspace, new_project


def _gguf_bytes(version: int = 3, *, total_size: int = 128, magic: bytes = b"GGUF") -> bytes:
    header = magic + struct.pack("<I", version)
    if total_size <= len(header):
        return header[:total_size]
    return header + (b"\x00" * (total_size - len(header)))


def _make_project(
    tmp_path: Path,
    *,
    modality: str = "text",
    valid_records: list[dict[str, Any]] | None = None,
    test_records: list[dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "图文微调", None)
    if modality != "text":
        spec_path = project / "project.yaml"
        data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        data["model"]["modality"] = modality
        spec_path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    adapter_dir = project / "artifacts" / "adapters" / "exp-001"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16}), encoding="utf-8"
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter")
    val_dir = project / "datasets" / "validated"
    val_dir.mkdir(parents=True, exist_ok=True)
    if valid_records is not None:
        (val_dir / "valid.jsonl").write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in valid_records) + "\n",
            encoding="utf-8",
        )
    if test_records is not None:
        (val_dir / "test.jsonl").write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in test_records) + "\n",
            encoding="utf-8",
        )
    return root, project


def _write_exec_script(target: Path, impl_path: Path, body: str) -> None:
    impl_path.write_text(body, encoding="utf-8")
    target.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(impl_path))} \"$@\"\n",
        encoding="utf-8",
    )
    target.chmod(0o755)


def _write_fake_engine(tmp_path: Path) -> Path:
    body = (
        "import pathlib, sys, yaml\n"
        "assert sys.argv[1] == 'export', sys.argv\n"
        "recipe = yaml.safe_load(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))\n"
        "out = pathlib.Path(recipe['export_dir'])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'model.safetensors').write_bytes(b'merged-weights')\n"
        "(out / 'config.json').write_text('{\"model_type\": \"qwen2_vl\"}', encoding='utf-8')\n"
    )
    wrapper = tmp_path / "fake-engine-cli"
    _write_exec_script(wrapper, tmp_path / "fake_engine_impl.py", body)
    return wrapper


def _write_fake_llama_tools(
    tmp_path: Path,
    *,
    include_imatrix: bool = True,
    bad_main_gguf: bool = False,
    bad_mmproj_gguf: bool = False,
    skip_mmproj_output: bool = False,
) -> Path:
    tools = tmp_path / "llama_cpp"
    tools.mkdir(parents=True, exist_ok=True)
    main_bytes = b"CORRUPT" if bad_main_gguf else _gguf_bytes(3, total_size=128)
    mmproj_bytes = b"BADMM" if bad_mmproj_gguf else _gguf_bytes(2, total_size=96)
    convert_body = (
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--outfile') + 1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "if '--mmproj' in args:\n"
        f"    if {skip_mmproj_output!r}:\n"
        "        sys.exit(0)\n"
        f"    out.write_bytes({mmproj_bytes!r})\n"
        "else:\n"
        f"    out.write_bytes({_gguf_bytes(3, total_size=128)!r})\n"
    )
    (tools / llama_cpp.CONVERT_SCRIPT).write_text(convert_body, encoding="utf-8")

    quant_body = (
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "src, dst, qtype = pathlib.Path(args[0]), pathlib.Path(args[1]), args[2]\n"
        "assert src.is_file(), src\n"
        "if '--imatrix' in args:\n"
        "    imx = pathlib.Path(args[args.index('--imatrix') + 1])\n"
        "    assert imx.is_file(), imx\n"
        "    (dst.parent / 'quant_seen.json').write_text("
        "        json.dumps({'qtype': qtype, 'imatrix': str(imx)}), encoding='utf-8')\n"
        f"dst.write_bytes({main_bytes!r})\n"
    )
    _write_exec_script(tools / llama_cpp.QUANTIZE_BINARY, tools / "quant_impl.py", quant_body)

    if include_imatrix:
        imx_body = (
            "import pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "model = pathlib.Path(args[args.index('-m') + 1])\n"
            "cal = pathlib.Path(args[args.index('-f') + 1])\n"
            "out = pathlib.Path(args[args.index('-o') + 1])\n"
            "assert model.is_file(), model\n"
            "assert cal.is_file(), cal\n"
            "out.write_bytes(b'IMATRIX-' + cal.read_bytes())\n"
        )
        _write_exec_script(tools / llama_cpp.IMATRIX_BINARY, tools / "imx_impl.py", imx_body)
    return tools


def _create_running_job(root: Path, project_name: str) -> str:
    job_id = jobs.next_id()
    jobs.create_job(
        root,
        job_id,
        project_name,
        model_export.KIND_MODEL_EXPORT,
        "fake-export",
        f"state/logs/{job_id}.log",
    )
    jobs.mark_running(root, job_id)
    return job_id


def test_llama_cpp_new_binary_constants() -> None:
    assert llama_cpp.IMATRIX_BINARY == "llama-imatrix"
    assert llama_cpp.MTMD_CLI_BINARY == "llama-mtmd-cli"
    assert llama_cpp.LLAMA_CLI_BINARY == "llama-cli"
    assert model_export.IMATRIX_BINARY == "llama-imatrix"


def test_is_vision_model_modality_and_config_detection(tmp_path: Path) -> None:
    root, project_dir = _make_project(tmp_path, modality="vision")
    vision_project, errs = spec.load_project(project_dir / "project.yaml")
    assert not errs
    assert model_export.is_vision_model(vision_project, None) is True

    text_root, text_dir = _make_project(tmp_path / "t", modality="text")
    _ = root, text_root
    text_project, errs = spec.load_project(text_dir / "project.yaml")
    assert not errs
    assert model_export.is_vision_model(text_project, None) is False

    cfg_vc = tmp_path / "m_vc"
    cfg_vc.mkdir()
    (cfg_vc / "config.json").write_text(json.dumps({"vision_config": {}}), encoding="utf-8")
    assert model_export.is_vision_model(text_project, cfg_vc) is True

    cfg_vis = tmp_path / "m_vis"
    cfg_vis.mkdir()
    (cfg_vis / "config.json").write_text(json.dumps({"visual": {"layers": 1}}), encoding="utf-8")
    assert model_export.is_vision_model(text_project, cfg_vis) is True

    cfg_null = tmp_path / "m_null"
    cfg_null.mkdir()
    (cfg_null / "config.json").write_text(json.dumps({"vision_config": None}), encoding="utf-8")
    assert model_export.is_vision_model(text_project, cfg_null) is False

    cfg_txt = tmp_path / "m_txt"
    cfg_txt.mkdir()
    (cfg_txt / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    assert model_export.is_vision_model(text_project, cfg_txt) is False

    # 软链 config.json 必须被安全拒读
    cfg_sym = tmp_path / "m_sym"
    cfg_sym.mkdir()
    (cfg_sym / "config.json").symlink_to(cfg_vc / "config.json")
    assert model_export.is_vision_model(text_project, cfg_sym) is False


def test_build_imatrix_calibration_uses_only_valid_jsonl(tmp_path: Path) -> None:
    _root, project = _make_project(
        tmp_path,
        valid_records=[
            {
                "messages": [
                    {"role": "user", "content": "第一行\n换行合并"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "SECRET_IMG"}},
                            {"type": "text", "text": "图文回复"},
                        ],
                    },
                ]
            },
            {"messages": [{"role": "user", "content": "第三条应被 max_lines 截断"}]},
        ],
        test_records=[
            {"messages": [{"role": "user", "content": "TEST_SPLIT_MUST_NOT_APPEAR"}]},
        ],
    )
    dest = tmp_path / "calibration.txt"
    count = model_export.build_imatrix_calibration_file(project, dest, max_lines=2)
    assert count == 2
    content = dest.read_text(encoding="utf-8")
    assert content == "第一行 换行合并\n图文回复\n"
    assert "TEST_SPLIT_MUST_NOT_APPEAR" not in content
    assert "SECRET_IMG" not in content


def test_build_imatrix_calibration_rejects_missing_empty_and_symlink(tmp_path: Path) -> None:
    _root, missing_proj = _make_project(tmp_path / "missing")
    with pytest.raises(FtwError) as err_missing:
        model_export.build_imatrix_calibration_file(missing_proj, tmp_path / "c1.txt")
    assert err_missing.value.code == EXIT_EXPORT

    _root, empty_proj = _make_project(
        tmp_path / "empty",
        valid_records=[{"messages": [{"role": "user", "content": "   "}]}, {"other": "no msg"}],
    )
    with pytest.raises(FtwError) as err_empty:
        model_export.build_imatrix_calibration_file(empty_proj, tmp_path / "c2.txt")
    assert err_empty.value.code == EXIT_EXPORT

    _root, sym_proj = _make_project(tmp_path / "sym")
    outside = tmp_path / "outside_valid.jsonl"
    outside.write_text(
        json.dumps({"messages": [{"role": "user", "content": "evil"}]}) + "\n",
        encoding="utf-8",
    )
    (sym_proj / "datasets" / "validated" / "valid.jsonl").symlink_to(outside)
    with pytest.raises(FtwError) as err_sym:
        model_export.build_imatrix_calibration_file(sym_proj, tmp_path / "c3.txt")
    assert err_sym.value.code == EXIT_EXPORT

    _root, ok_proj = _make_project(
        tmp_path / "dest_sym",
        valid_records=[{"messages": [{"role": "user", "content": "合法校准"}]}],
    )
    sym_dest = tmp_path / "cal_link.txt"
    sym_dest.symlink_to(outside)
    with pytest.raises(FtwError) as err_dest_sym:
        model_export.build_imatrix_calibration_file(ok_proj, sym_dest)
    assert err_dest_sym.value.code == EXIT_EXPORT

    with pytest.raises(FtwError) as err_max:
        model_export.build_imatrix_calibration_file(ok_proj, tmp_path / "c4.txt", max_lines=0)
    assert err_max.value.code == EXIT_CONFIG


def test_verify_gguf_artifact_valid_and_failure_cases(tmp_path: Path) -> None:
    g_v2 = tmp_path / "model-v2.gguf"
    g_v2.write_bytes(_gguf_bytes(2, total_size=64))
    res_v2 = model_export.verify_gguf_artifact(g_v2)
    assert res_v2["ok"] is True
    assert res_v2["gguf"]["version"] == 2
    assert res_v2["mmproj"] is None

    g_v3 = tmp_path / "model-v3.gguf"
    g_v3.write_bytes(_gguf_bytes(3, total_size=128))
    mm = tmp_path / model_export.MMPROJ_F16_NAME
    mm.write_bytes(_gguf_bytes(3, total_size=96))
    res_v3 = model_export.verify_gguf_artifact(g_v3, mmproj_path=mm)
    assert res_v3["ok"] is True
    assert res_v3["gguf"]["version"] == 3
    assert res_v3["mmproj"]["path"] == model_export.MMPROJ_F16_NAME

    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(_gguf_bytes(3, total_size=128, magic=b"NOPE"))
    with pytest.raises(FtwError) as e_magic:
        model_export.verify_gguf_artifact(bad_magic)
    assert e_magic.value.code == EXIT_EXPORT

    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(_gguf_bytes(99, total_size=128))
    with pytest.raises(FtwError) as e_ver:
        model_export.verify_gguf_artifact(bad_ver)
    assert e_ver.value.code == EXIT_EXPORT

    short = tmp_path / "short.gguf"
    short.write_bytes(_gguf_bytes(3, total_size=63))
    with pytest.raises(FtwError) as e_short:
        model_export.verify_gguf_artifact(short)
    assert e_short.value.code == EXIT_EXPORT

    sym = tmp_path / "sym.gguf"
    sym.symlink_to(g_v3)
    with pytest.raises(FtwError) as e_sym:
        model_export.verify_gguf_artifact(sym)
    assert e_sym.value.code == EXIT_EXPORT

    a_dir = tmp_path / "dir.gguf"
    a_dir.mkdir()
    with pytest.raises(FtwError) as e_dir:
        model_export.verify_gguf_artifact(a_dir)
    assert e_dir.value.code == EXIT_EXPORT

    with pytest.raises(FtwError) as e_mm:
        model_export.verify_gguf_artifact(g_v3, mmproj_path=bad_magic)
    assert e_mm.value.code == EXIT_EXPORT

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "fifo.gguf"
        os.mkfifo(fifo)
        with pytest.raises(FtwError) as e_fifo:
            model_export.verify_gguf_artifact(fifo)
        assert e_fifo.value.code == EXIT_EXPORT


def test_engine_helper_falls_back_for_zero_arg_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    monkeypatch.setattr(ports, "get_engine_adapter", lambda: sentinel)
    assert model_export._engine("unsloth_trl") is sentinel


def test_dry_run_preview_mmproj_and_imatrix_without_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project = _make_project(
        tmp_path,
        modality="vision",
        valid_records=[{"messages": [{"role": "user", "content": "校准句子"}]}],
    )
    tools = _write_fake_llama_tools(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools))
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: None)

    opts = model_export.ExportOptions(fmt="gguf", quant="q4_k_m", use_imatrix=True, dry_run=True)
    _kind, _cmd, _argv, preview = model_export.describe_model_export(root, "demo", options=opts)
    cmds = preview["commands"]
    assert any("--mmproj" in c and model_export.MMPROJ_F16_NAME in c for c in cmds)
    assert any("llama-imatrix" in c and "-f" in c and "-o" in c for c in cmds)
    assert any("--imatrix" in c and model_export.IMATRIX_DATA_NAME in c for c in cmds)
    assert not (project / "artifacts" / "exports" / "exp-001-gguf-q4_k_m").exists()

    # 干跑缺少 valid.jsonl 必须抛 EXIT_EXPORT 且不创建目录
    (project / "datasets" / "validated" / "valid.jsonl").unlink()
    with pytest.raises(FtwError) as err:
        model_export.describe_model_export(root, "demo", options=opts)
    assert err.value.code == EXIT_EXPORT


def test_end_to_end_vlm_imatrix_export_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project = _make_project(
        tmp_path,
        modality="vision",
        valid_records=[{"messages": [{"role": "user", "content": "验证校准文本"}]}],
        test_records=[{"messages": [{"role": "user", "content": "LEAK_TEST_TOKEN"}]}],
    )
    engine = _write_fake_engine(tmp_path)
    tools = _write_fake_llama_tools(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: None)

    job_id = _create_running_job(root, "demo")
    opts = model_export.ExportOptions(
        fmt="gguf",
        quant="q4_k_m",
        use_imatrix=True,
        verify_smoke=True,
    )
    result = model_export.run_export_with_held_lock(root, "demo", job_id, opts)
    out_dir = Path(result["output_dir"])
    manifest = result["manifest"]
    assert manifest["mmproj_file"] == model_export.MMPROJ_F16_NAME
    assert manifest["imatrix_used"] is True
    assert manifest["gguf_verification"]["ok"] is True
    assert manifest["gguf_verification"]["mmproj"]["path"] == model_export.MMPROJ_F16_NAME
    assert (out_dir / model_export.MMPROJ_F16_NAME).is_file()
    cal_text = (out_dir / model_export.IMATRIX_CALIBRATION_NAME).read_text(encoding="utf-8")
    assert "验证校准文本" in cal_text
    assert "LEAK_TEST_TOKEN" not in cal_text
    assert (out_dir / model_export.IMATRIX_DATA_NAME).is_file()
    assert not (out_dir / model_export.INTERMEDIATE_F16_NAME).exists()
    seen = json.loads((out_dir / "quant_seen.json").read_text(encoding="utf-8"))
    assert seen["qtype"] == "Q4_K_M"
    assert seen["imatrix"].endswith(model_export.IMATRIX_DATA_NAME)
    _ = project


def test_missing_imatrix_binary_fails_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _project = _make_project(
        tmp_path,
        valid_records=[{"messages": [{"role": "user", "content": "hi"}]}],
    )
    engine = _write_fake_engine(tmp_path)
    tools = _write_fake_llama_tools(tmp_path, include_imatrix=False)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools))
    monkeypatch.setattr(model_export.shutil, "which", lambda _n: None)

    job_id = _create_running_job(root, "demo")
    opts = model_export.ExportOptions(fmt="gguf", quant="q4_k_m", use_imatrix=True)
    with pytest.raises(FtwError) as err:
        model_export.run_export_with_held_lock(root, "demo", job_id, opts)
    assert err.value.code == EXIT_PREFLIGHT


def test_verify_smoke_fail_closed_on_corrupted_gguf_or_mmproj(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for case, kwargs in (
        ("bad_main", {"bad_main_gguf": True}),
        ("bad_mmproj", {"bad_mmproj_gguf": True}),
        ("missing_mmproj", {"skip_mmproj_output": True}),
    ):
        case_dir = tmp_path / case
        root, project = _make_project(case_dir, modality="vision")
        engine = _write_fake_engine(case_dir)
        tools = _write_fake_llama_tools(case_dir, **kwargs)
        monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
        monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools))
        monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)
        monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: None)

        job_id = _create_running_job(root, "demo")
        opts = model_export.ExportOptions(fmt="ollama", quant="q4_k_m", verify_smoke=True)
        with pytest.raises(FtwError) as err:
            model_export.run_export_with_held_lock(root, "demo", job_id, opts)
        assert err.value.code == EXIT_EXPORT
        out_dir = project / "artifacts" / "exports" / "exp-001-ollama-q4_k_m"
        assert (out_dir / model_export.INTERMEDIATE_F16_NAME).is_file()
        assert not (out_dir / model_export.MANIFEST_NAME).exists()
        assert not (out_dir / model_export.MODELFILE_NAME).exists()


def test_f16_and_merged_and_override_keep_backward_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _project = _make_project(tmp_path, modality="vision")
    tools = _write_fake_llama_tools(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools))
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: None)

    # quant=f16 跳过 imatrix；export_mmproj=False 显式覆盖 vision 模态
    opts_f16 = model_export.ExportOptions(
        fmt="gguf", quant="f16", use_imatrix=True, export_mmproj=False, dry_run=True
    )
    _, _, _, prev_f16 = model_export.describe_model_export(root, "demo", options=opts_f16)
    assert not any("--mmproj" in c for c in prev_f16["commands"])
    assert not any("llama-imatrix" in c for c in prev_f16["commands"])

    # fmt=merged 跳过 mmproj 与 imatrix
    opts_merged = model_export.ExportOptions(
        fmt="merged", use_imatrix=True, export_mmproj=True, dry_run=True
    )
    _, _, _, prev_merged = model_export.describe_model_export(root, "demo", options=opts_merged)
    assert len(prev_merged["commands"]) == 1


def test_export_command_sees_written_recipe_and_cmd_json_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix Round 1 #1：export_command 调用前 export_recipe.yaml 已落盘且 cmd.json 一致。"""
    root, project = _make_project(tmp_path)
    fake_cli = tmp_path / "fake-recipe-aware-cli"
    _write_exec_script(
        fake_cli,
        tmp_path / "fake_recipe_impl.py",
        "import pathlib, sys\n"
        "assert '--from-recipe' in sys.argv, sys.argv\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'model.safetensors').write_bytes(b'ok-weights')\n",
    )
    seen: dict[str, Any] = {"calls": 0}

    class _RecipeReadingAdapter:
        KIND = "recipe-reader"
        BINARY = str(fake_cli)

        def binary(self) -> str:
            return str(fake_cli)

        def version(self) -> str:
            return "1.0.0"

        def render_export_recipe(
            self,
            *,
            model_path: str,
            adapter_path: str,
            export_dir: str,
            template: str = "qwen",
        ) -> dict[str, Any]:
            return {
                "model_name_or_path": model_path,
                "adapter_name_or_path": adapter_path,
                "export_dir": export_dir,
                "template": template,
            }

        def export_command(self, recipe_path: Path) -> list[str]:
            seen["calls"] += 1
            assert recipe_path.is_file(), f"recipe missing: {recipe_path}"
            data = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
            assert data["export_dir"]
            seen["export_dir"] = data["export_dir"]
            return [str(fake_cli), "--from-recipe", "--out", data["export_dir"]]

    monkeypatch.setattr(model_export, "_engine", lambda _backend=None: _RecipeReadingAdapter())
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: None)

    result = model_export.export_model(root, "demo", fmt="merged")
    assert seen["calls"] == 1
    out_dir = project / "artifacts" / "exports" / "exp-001-merged"
    assert Path(result["output_dir"]) == out_dir.resolve()
    cmd_json = json.loads((out_dir / model_export.CMD_NAME).read_text(encoding="utf-8"))
    assert cmd_json["argv_steps"] == [[str(fake_cli), "--from-recipe", "--out", seen["export_dir"]]]
    assert "--from-recipe" in cmd_json["commands"][0]


def test_describe_model_export_rejects_unsupported_background_options(
    tmp_path: Path,
) -> None:
    """Fix Round 1 #2：非干跑传三项新选项时 fail-closed 退 EXIT_CONFIG。"""
    root, _project = _make_project(tmp_path)
    for bad_opts in (
        model_export.ExportOptions(fmt="gguf", use_imatrix=True, dry_run=False),
        model_export.ExportOptions(fmt="gguf", export_mmproj=True, dry_run=False),
        model_export.ExportOptions(fmt="gguf", export_mmproj=False, dry_run=False),
        model_export.ExportOptions(fmt="gguf", verify_smoke=True, dry_run=False),
    ):
        with pytest.raises(FtwError) as err:
            model_export.describe_model_export(root, "demo", options=bad_opts)
        assert err.value.code == EXIT_CONFIG
        assert "model_export_cli" in err.value.message


def test_text_modality_with_vision_config_snapshot_auto_enables_mmproj(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix Round 1 #3c：modality='text' 且快照 config.json 含 vision_config 自动开启 --mmproj。"""
    root, _project = _make_project(tmp_path, modality="text")
    snap = tmp_path / "hf_vlm_snapshot"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps({"vision_config": {"depth": 4}}), encoding="utf-8")
    tools = _write_fake_llama_tools(tmp_path)
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools))
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: snap)

    opts = model_export.ExportOptions(fmt="gguf", quant="q4_k_m", dry_run=True)
    _kind, _cmd, _argv, preview = model_export.describe_model_export(root, "demo", options=opts)
    assert any("--mmproj" in c and model_export.MMPROJ_F16_NAME in c for c in preview["commands"])


def test_missing_mmproj_rejects_manifest_even_when_verify_smoke_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix Round 1 #3：verify_smoke=False 且 mmproj 缺失时写 manifest 前仍拒退 EXIT_EXPORT。"""
    root, project = _make_project(tmp_path, modality="vision")
    engine = _write_fake_engine(tmp_path)
    tools = _write_fake_llama_tools(tmp_path, skip_mmproj_output=True)
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(engine))
    monkeypatch.setenv("FTFLOW_LLAMA_CPP_DIR", str(tools))
    monkeypatch.setattr(llamafactory, "has_gpu", lambda: False)
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: None)

    job_id = _create_running_job(root, "demo")
    opts = model_export.ExportOptions(fmt="gguf", quant="q4_k_m", verify_smoke=False)
    with pytest.raises(FtwError) as err:
        model_export.run_export_with_held_lock(root, "demo", job_id, opts)
    assert err.value.code == EXIT_EXPORT
    out_dir = project / "artifacts" / "exports" / "exp-001-gguf-q4_k_m"
    assert not (out_dir / model_export.MANIFEST_NAME).exists()
