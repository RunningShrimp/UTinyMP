"""模板/特殊 token 预检与导出反量化/合并校验单测。"""

from __future__ import annotations

import json
import math
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.core import model_export, models, runner, template_guard
from ftflow.core.errors import FtwError
from ftflow.core.export import EXIT_EXPORT
from ftflow.core.workspace import init_workspace, new_project


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _make_project(tmp_path: Path, *, with_adapter: bool = True) -> tuple[Path, Path]:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服问答", None)
    if with_adapter:
        adapter_dir = project / "artifacts" / "adapters" / "exp-001"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        _write_json(adapter_dir / "adapter_config.json", {"peft_type": "LORA", "r": 16})
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter")
    return root, project


def _make_snapshot(root: Path, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct") -> Path:
    slug = model_id.replace("/", "--")
    snapshot = root / "cache" / "models" / slug / "snapshots" / "master"
    snapshot.mkdir(parents=True, exist_ok=True)
    return snapshot


def _write_fake_export_cli(tmp_path: Path, *, copy_tokenizer: bool = True) -> Path:
    py_script = tmp_path / "fake_export_impl.py"
    copy_stmt = (
        "(out / 'tokenizer_config.json').write_text('{}', encoding='utf-8')\n"
        if copy_tokenizer
        else ""
    )
    py_script.write_text(
        "import pathlib, sys, yaml\n"
        "recipe = yaml.safe_load(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))\n"
        "out = pathlib.Path(recipe['export_dir'])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'model.safetensors').write_bytes(b'merged-weights-payload')\n"
        "(out / 'config.json').write_text('{\"model_type\": \"qwen2\"}', encoding='utf-8')\n"
        f"{copy_stmt}",
        encoding="utf-8",
    )
    wrapper = tmp_path / "fake-export-cli"
    wrapper.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(py_script))} \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


def test_eos_equals_pad_detected_for_id_string_and_dict_forms(tmp_path: Path) -> None:
    """EOS_EQUALS_PAD 必须覆盖数值 id、字符串及 AddedToken dict，且忽略 bool。"""
    by_id = tmp_path / "by_id"
    _write_json(by_id / "config.json", {"eos_token_id": 151645, "pad_token_id": 151645})
    _write_json(by_id / "tokenizer_config.json", {"chat_template": "ok"})
    audit_id = template_guard.inspect_tokenizer_dir(by_id)
    assert not audit_id.ok
    assert [f.code for f in audit_id.findings] == ["EOS_EQUALS_PAD"]
    assert audit_id.findings[0].severity == "error"

    by_str = tmp_path / "by_str"
    _write_json(
        by_str / "tokenizer_config.json",
        {"eos_token": "<|im_end|>", "pad_token": "<|im_end|>", "chat_template": "ok"},
    )
    audit_str = template_guard.inspect_tokenizer_dir(by_str)
    assert not audit_str.ok
    assert any(f.code == "EOS_EQUALS_PAD" for f in audit_str.findings)

    by_dict = tmp_path / "by_dict"
    _write_json(
        by_dict / "tokenizer_config.json",
        {
            "eos_token": {"content": "<|im_end|>"},
            "pad_token": "<|im_end|>",
            "chat_template": "ok",
        },
    )
    audit_dict = template_guard.inspect_tokenizer_dir(by_dict)
    assert not audit_dict.ok
    assert any(f.code == "EOS_EQUALS_PAD" for f in audit_dict.findings)

    distinct = tmp_path / "distinct"
    _write_json(distinct / "config.json", {"eos_token_id": True, "pad_token_id": True})
    _write_json(
        distinct / "tokenizer_config.json",
        {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "chat_template": "ok"},
    )
    audit_ok = template_guard.inspect_tokenizer_dir(distinct)
    assert audit_ok.ok
    assert audit_ok.findings == []


def test_missing_chat_template_variants(tmp_path: Path) -> None:
    """缺失、None、纯空白与空列表触发警告；非空串或含 template 的 dict 列表放行。"""
    for idx, payload in enumerate(
        [
            {},
            {"chat_template": None},
            {"chat_template": "   \n"},
            {"chat_template": []},
            {"chat_template": [{"name": "default"}]},
        ]
    ):
        case_dir = tmp_path / f"missing_{idx}"
        _write_json(case_dir / "tokenizer_config.json", payload)
        audit = template_guard.inspect_tokenizer_dir(case_dir)
        assert audit.ok
        assert [f.code for f in audit.findings] == ["MISSING_CHAT_TEMPLATE"]
        assert audit.findings[0].severity == "warning"

    list_dir = tmp_path / "list_ok"
    _write_json(
        list_dir / "tokenizer_config.json",
        {"chat_template": [{"name": "default", "template": "{{ messages }}"}]},
    )
    assert template_guard.inspect_tokenizer_dir(list_dir).findings == []

    only_cfg = tmp_path / "only_cfg"
    _write_json(only_cfg / "config.json", {"eos_token_id": 2, "pad_token_id": 0})
    assert template_guard.inspect_tokenizer_dir(only_cfg).findings == []


def test_think_tag_mismatch_both_directions(tmp_path: Path) -> None:
    """模板与样本的思考标记必须成对出现，单边出现均给出 THINK_TAG_MISMATCH 警告。"""
    with_think = tmp_path / "with_think"
    _write_json(
        with_think / "tokenizer_config.json",
        {"chat_template": "{% if enable_thinking %}<think>{% endif %}"},
    )
    audit_a = template_guard.inspect_tokenizer_dir(with_think, sample_texts=["普通问答"])
    assert audit_a.ok
    assert [f.code for f in audit_a.findings] == ["THINK_TAG_MISMATCH"]

    assert (
        template_guard.inspect_tokenizer_dir(
            with_think, sample_texts=["<think>推理</think>答案"]
        ).findings
        == []
    )
    assert template_guard.inspect_tokenizer_dir(with_think, sample_texts=()).findings == []

    plain = tmp_path / "plain"
    _write_json(plain / "tokenizer_config.json", {"chat_template": "{{ messages }}"})
    audit_b = template_guard.inspect_tokenizer_dir(
        plain, sample_texts=["<think>推理过程</think>最终答案"]
    )
    assert audit_b.ok
    assert [f.code for f in audit_b.findings] == ["THINK_TAG_MISMATCH"]

    enable_only = tmp_path / "enable_only"
    _write_json(
        enable_only / "tokenizer_config.json",
        {"chat_template": "{% if enable_thinking %}...{% endif %}"},
    )
    audit_c = template_guard.inspect_tokenizer_dir(enable_only, sample_texts=["纯文本"])
    assert [f.code for f in audit_c.findings] == ["THINK_TAG_MISMATCH"]


def test_tool_call_embed_risk_respects_lora_freeze_embed(tmp_path: Path) -> None:
    """lora_freeze_embed=True 且含工具调用标签时报 TOOL_CALL_EMBED_RISK，False 时不报。"""
    model_dir = tmp_path / "model"
    _write_json(model_dir / "tokenizer_config.json", {"chat_template": "{{ messages }}"})

    for tag in ("<tool_call>", "</tool_call>"):
        risky = template_guard.inspect_tokenizer_dir(
            model_dir, sample_texts=[f"调用 {tag}"], lora_freeze_embed=True
        )
        assert risky.ok
        assert [f.code for f in risky.findings] == ["TOOL_CALL_EMBED_RISK"]
        assert "peft#4130" in risky.findings[0].message

    safe = template_guard.inspect_tokenizer_dir(
        model_dir, sample_texts=["<tool_call>{}</tool_call>"], lora_freeze_embed=False
    )
    assert safe.findings == []


def test_safe_json_rejects_symlink_oversized_and_corrupt(tmp_path: Path) -> None:
    """软链、超 2 MiB、损坏或缺失的配置文件应安全跳过而不报错。"""
    outside = _write_json(
        tmp_path / "outside.json",
        {"eos_token": "<|im_end|>", "pad_token": "<|im_end|>"},
    )
    sym_dir = tmp_path / "sym"
    sym_dir.mkdir()
    (sym_dir / "tokenizer_config.json").symlink_to(outside)
    assert template_guard._read_safe_json(sym_dir, "tokenizer_config.json") is None
    audit_sym = template_guard.inspect_tokenizer_dir(sym_dir)
    assert audit_sym.ok and audit_sym.findings == []

    big_dir = tmp_path / "big"
    big_dir.mkdir()
    oversized = big_dir / "tokenizer_config.json"
    oversized.write_bytes(b" " * (template_guard.MAX_CONFIG_BYTES + 1))
    assert template_guard._read_safe_json(big_dir, "tokenizer_config.json") is None
    audit_big = template_guard.inspect_tokenizer_dir(big_dir)
    assert audit_big.ok and audit_big.findings == []

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "tokenizer_config.json").write_text("{not-json", encoding="utf-8")
    assert template_guard.inspect_tokenizer_dir(bad_dir).findings == []
    assert template_guard.inspect_tokenizer_dir(tmp_path / "missing").findings == []


def test_detect_zero_embedding_tokens() -> None:
    """返回有限范数 <= eps 的排序 token 键，跳过非有限值与 bool。"""
    norms = {
        "</tool_call>": 0.0,
        "<tool_call>": 1e-13,
        "<|im_end|>": 0.42,
        "nan_tok": math.nan,
        "inf_tok": math.inf,
        "ninf_tok": -math.inf,
        "bool_tok": False,
        "boundary": template_guard.DEFAULT_ZERO_EMBED_EPS,
    }
    assert template_guard.detect_zero_embedding_tokens(norms) == [
        "</tool_call>",
        "<tool_call>",
        "boundary",
    ]
    assert template_guard.detect_zero_embedding_tokens(norms, eps=0.5) == [
        "</tool_call>",
        "<tool_call>",
        "<|im_end|>",
        "boundary",
    ]


def test_audit_project_template_missing_snapshot_and_preflight_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """无本地快照时放行；存在 EOS_EQUALS_PAD 时阻断 runner._require_preflight 退 10。"""
    root, project = _make_project(tmp_path, with_adapter=False)
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: None)
    audit_none = template_guard.audit_project_template(project)
    assert audit_none.ok and audit_none.findings == []

    snapshot = _make_snapshot(root)
    _write_json(snapshot / "config.json", {"eos_token_id": 151645, "pad_token_id": 151645})
    _write_json(snapshot / "tokenizer_config.json", {"chat_template": "{{ messages }}"})
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: snapshot)

    check = runner.template_check(project)
    assert check.code == "TEMPLATE_PREFLIGHT"
    assert check.ok is False

    monkeypatch.setattr(runner, "_method_check", lambda *_a: runner.Check("METHOD", True, "ok"))
    monkeypatch.setattr(runner, "_engine_check", lambda *_a: runner.Check("ENGINE", True, "ok"))
    monkeypatch.setattr(runner, "_gpu_check", lambda *_a: runner.Check("NO_GPU", True, "ok"))
    with pytest.raises(FtwError) as caught:
        runner._require_preflight(project, runner.RunOptions())
    assert caught.value.code == runner.PREFLIGHT_EXIT
    assert "TEMPLATE_PREFLIGHT" in caught.value.message


def test_audit_project_template_modules_to_save_clears_tool_call_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LoRA 配置了 modules_to_save=embed_tokens 时不报 TOOL_CALL_EMBED_RISK。"""
    root, project = _make_project(tmp_path, with_adapter=False)
    snapshot = _make_snapshot(root)
    _write_json(snapshot / "tokenizer_config.json", {"chat_template": "{{ messages }}"})
    train_jsonl = project / "datasets" / "validated" / "train.jsonl"
    train_jsonl.parent.mkdir(parents=True, exist_ok=True)
    train_jsonl.write_text(
        json.dumps({"text": "使用 <tool_call>{}</tool_call>"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: snapshot)

    warn_check = runner.template_check(project)
    assert warn_check.ok is True
    assert "TOOL_CALL_EMBED_RISK" in warn_check.message

    spec_path = project / "project.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec["training"]["backend_options"] = {"modules_to_save": ["embed_tokens", "lm_head"]}
    spec_path.write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    clear_check = runner.template_check(project)
    assert clear_check.ok is True
    assert "提醒" not in clear_check.message


@pytest.mark.parametrize(
    "bad_recipe",
    [
        {"quantization_bit": 4},
        {"quantization_bit": 8},
        {"load_in_4bit": True},
        {"load_in_8bit": True},
        {"load_in_4bit": 1},
        {"load_in_8bit": 2},
        {"load_in_4bit": "true"},
        {"load_in_4bit": "TRUE"},
        {"load_in_4bit": " 1 "},
        {"load_in_8bit": "Yes"},
        {"quantization_method": "bnb"},
        {"quantization_type": "nf4"},
        {"bnb_4bit_quant_type": "nf4"},
    ],
)
def test_assert_dequantized_export_recipe_blocks_quantized(bad_recipe: dict[str, Any]) -> None:
    """任何量化态字段为真值/非空时都应以 EXIT_EXPORT 阻断合并导出。"""
    with pytest.raises(FtwError) as caught:
        model_export._assert_dequantized_export_recipe(bad_recipe)
    assert caught.value.code == EXIT_EXPORT


def test_assert_dequantized_export_recipe_allows_clean_fp16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """未量化 FP16/BF16 配方及显式关闭项放行；_write_export_inputs 落盘前必拦截量化配方。"""
    model_export._assert_dequantized_export_recipe(
        {
            "model_name_or_path": "/models/base",
            "export_device": "auto",
            "quantization_bit": None,
            "quantization_method": "",
            "load_in_4bit": False,
            "load_in_8bit": False,
        }
    )
    model_export._assert_dequantized_export_recipe(
        {"load_in_4bit": 0, "load_in_8bit": "false", "quantization_bit": False}
    )
    model_export._assert_dequantized_export_recipe(
        {"load_in_4bit": "no", "load_in_8bit": "0"}
    )

    root, _project = _make_project(tmp_path)
    plan = model_export._build_plan(root, "demo", model_export.ExportOptions(fmt="merged"))
    artifacts = model_export._ExportArtifacts(
        job_id="j1",
        log_relative="state/logs/j1.log",
        display_commands=[],
        all_steps=[],
        git_commit=None,
        created_at="2026-12-29T00:00:00+00:00",
    )

    class _QuantAdapter:
        KIND = "fake"

        def render_export_recipe(self, **_kw: Any) -> dict[str, Any]:
            return {"model_name_or_path": "/models/base", "quantization_bit": 4}

        def version(self) -> str:
            return "0.0.0"

    monkeypatch.setattr(model_export, "_engine", lambda: _QuantAdapter())
    with pytest.raises(FtwError) as caught:
        model_export._write_export_inputs(plan, artifacts)
    assert caught.value.code == EXIT_EXPORT
    assert not plan.destination.exists()
    assert not plan.merged_dir.exists()
    assert not plan.recipe_path.exists()


def test_verify_merged_export_checks_weights_tokenizer_parity_and_strict(tmp_path: Path) -> None:
    """verify_merged_export 全面检测权重、tokenizer 缺失、parity 失败与 strict 阻断。"""
    empty_dir = tmp_path / "empty_merged"
    empty_dir.mkdir()
    (empty_dir / "model.safetensors").write_bytes(b"")
    res_empty = model_export.verify_merged_export(empty_dir)
    assert res_empty["ok"] is False
    assert res_empty["weights_ok"] is False
    assert res_empty["tokenizer_checked"] is False
    assert res_empty["tokenizer_ok"] is True

    with pytest.raises(FtwError) as strict_err:
        model_export.verify_merged_export(empty_dir, strict=True)
    assert strict_err.value.code == EXIT_EXPORT

    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "model.safetensors").write_bytes(b"weights")
    base = tmp_path / "base"
    base.mkdir()
    (base / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (base / "vocab.json").write_text("{}", encoding="utf-8")
    (merged / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    missing_tok = model_export.verify_merged_export(merged, base_snapshot=base)
    assert missing_tok["ok"] is False
    assert missing_tok["weights_ok"] is True
    assert missing_tok["tokenizer_checked"] is True
    assert missing_tok["tokenizer_ok"] is False
    assert missing_tok["missing_tokenizer_files"] == ["vocab.json"]

    (merged / "vocab.json").write_text("{}", encoding="utf-8")
    fail_parity = model_export.verify_merged_export(
        merged,
        base_snapshot=base,
        parity_fn=lambda _d: {"ok": False, "max_diff": 0.9},
    )
    assert fail_parity["ok"] is False
    assert fail_parity["parity"] == {"ok": False, "max_diff": 0.9}

    def _boom(_d: Path) -> dict[str, Any]:
        raise RuntimeError("parity crash")

    err_parity = model_export.verify_merged_export(merged, base_snapshot=base, parity_fn=_boom)
    assert err_parity["ok"] is False
    assert err_parity["parity"] == {"ok": False, "error": "parity crash"}
    with pytest.raises(FtwError) as strict_parity:
        model_export.verify_merged_export(
            merged, base_snapshot=base, parity_fn=_boom, strict=True
        )
    assert strict_parity.value.code == EXIT_EXPORT

    ok_report = model_export.verify_merged_export(
        merged,
        base_snapshot=base,
        parity_fn=lambda _d: {"ok": True, "max_diff": 1e-4},
        strict=True,
    )
    assert ok_report["ok"] is True
    assert ok_report["weight_files"] == ["model.safetensors"]
    assert ok_report["missing_tokenizer_files"] == []
    assert ok_report["parity"] == {"ok": True, "max_diff": 1e-4}


def test_hf_hub_blob_symlinks_allowed_and_escaping_symlinks_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF Hub 相对 blobs 软链必须正常体检与核验；逃逸 blobs 或任意软链必须拒绝。"""
    root, project = _make_project(tmp_path, with_adapter=False)
    repo_dir = root / "cache" / "hf" / "hub" / "models--org--demo"
    blobs = repo_dir / "blobs"
    snap = repo_dir / "snapshots" / "rev1"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)

    _write_json(blobs / "cfg_blob", {"eos_token_id": 151645, "pad_token_id": 151645})
    _write_json(blobs / "tok_blob", {"chat_template": "{{ messages }}"})
    (snap / "config.json").symlink_to("../../blobs/cfg_blob")
    (snap / "tokenizer_config.json").symlink_to("../../blobs/tok_blob")

    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: snap)
    audit = template_guard.audit_project_template(project)
    assert not audit.ok
    assert any(f.code == "EOS_EQUALS_PAD" for f in audit.findings)

    merged = tmp_path / "merged_hf"
    merged.mkdir()
    (merged / "model.safetensors").write_bytes(b"weights")
    missing_res = model_export.verify_merged_export(merged, base_snapshot=snap)
    assert missing_res["tokenizer_checked"] is True
    assert missing_res["tokenizer_ok"] is False
    assert missing_res["missing_tokenizer_files"] == ["tokenizer_config.json"]

    (merged / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    ok_res = model_export.verify_merged_export(merged, base_snapshot=snap)
    assert ok_res["ok"] is True
    assert ok_res["tokenizer_checked"] is True
    assert ok_res["missing_tokenizer_files"] == []

    # 逃逸出 blobs/ 的软链与绝对路径软链均应拒绝；若无可核验文件则 tokenizer_checked=False
    outside = _write_json(
        tmp_path / "outside_tok.json",
        {"eos_token": "<|im_end|>", "pad_token": "<|im_end|>"},
    )
    esc_snap = repo_dir / "snapshots" / "rev_esc"
    esc_snap.mkdir(parents=True)
    (esc_snap / "tokenizer_config.json").symlink_to(outside)
    assert template_guard.resolve_snapshot_file(esc_snap, "tokenizer_config.json") is None
    unverified = model_export.verify_merged_export(merged, base_snapshot=esc_snap)
    assert unverified["tokenizer_checked"] is False
    assert unverified["tokenizer_ok"] is True
    assert unverified["missing_tokenizer_files"] == []

    rel_esc_snap = repo_dir / "snapshots" / "rev_rel_esc"
    rel_esc_snap.mkdir(parents=True)
    (rel_esc_snap / "tokenizer_config.json").symlink_to("../../../../outside_tok.json")
    assert template_guard.resolve_snapshot_file(rel_esc_snap, "tokenizer_config.json") is None

    (blobs / "link_out").symlink_to(outside)
    chain_snap = repo_dir / "snapshots" / "rev_chain"
    chain_snap.mkdir(parents=True)
    (chain_snap / "tokenizer_config.json").symlink_to("../../blobs/link_out")
    assert template_guard.resolve_snapshot_file(chain_snap, "tokenizer_config.json") is None


def test_list_eos_token_id_uses_first_element_and_deep_jsonl_is_iterative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eos_token_id 列表仅取首元素避免误拦；深层 JSONL 迭代提取不触发 RecursionError。"""
    no_false_pos = tmp_path / "list_diff"
    _write_json(
        no_false_pos / "config.json", {"eos_token_id": [151645, 151643], "pad_token_id": 151643}
    )
    _write_json(no_false_pos / "tokenizer_config.json", {"chat_template": "ok"})
    assert template_guard.inspect_tokenizer_dir(no_false_pos).ok

    hit_first = tmp_path / "list_same"
    _write_json(
        hit_first / "config.json", {"eos_token_id": [151645, 151643], "pad_token_id": 151645}
    )
    _write_json(hit_first / "tokenizer_config.json", {"chat_template": "ok"})
    assert not template_guard.inspect_tokenizer_dir(hit_first).ok

    empty_list = tmp_path / "list_empty"
    _write_json(empty_list / "config.json", {"eos_token_id": [], "pad_token_id": 0})
    assert template_guard.inspect_tokenizer_dir(empty_list).ok

    nested: Any = "<tool_call>{}</tool_call>"
    for _ in range(1200):
        nested = [nested]
    collected: list[str] = []
    template_guard._collect_strings(nested, collected)
    assert collected == ["<tool_call>{}</tool_call>"]

    # symlinked project.yaml 被 audit_project_template 安全跳过
    root, project = _make_project(tmp_path, with_adapter=False)
    ext_spec = tmp_path / "ext_project.yaml"
    ext_spec.write_text((project / "project.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (project / "project.yaml").unlink()
    (project / "project.yaml").symlink_to(ext_spec)
    audit_sym = template_guard.audit_project_template(project)
    assert audit_sym.ok and audit_sym.findings == []
    assert root.exists()


def test_parity_non_bool_truthy_fails_closed_and_runner_lists_all_warning_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """parity_fn 返回非 bool 真值必须 fail-closed；runner.template_check 列出全部警告码。"""
    merged = tmp_path / "merged_parity"
    merged.mkdir()
    (merged / "model.safetensors").write_bytes(b"weights")
    for fake_ok in ("false", 1, "yes"):
        res = model_export.verify_merged_export(merged, parity_fn=lambda _d, v=fake_ok: {"ok": v})
        assert res["ok"] is False
        with pytest.raises(FtwError) as caught:
            model_export.verify_merged_export(
                merged, parity_fn=lambda _d, v=fake_ok: {"ok": v}, strict=True
            )
        assert caught.value.code == EXIT_EXPORT

    root, project = _make_project(tmp_path, with_adapter=False)
    snapshot = _make_snapshot(root)
    _write_json(snapshot / "tokenizer_config.json", {})
    train_jsonl = project / "datasets" / "validated" / "train.jsonl"
    train_jsonl.parent.mkdir(parents=True, exist_ok=True)
    train_jsonl.write_text(
        json.dumps({"text": "<think>x</think><tool_call>{}</tool_call>"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(models, "resolve_snapshot", lambda *_a, **_kw: snapshot)
    check = runner.template_check(project)
    assert check.ok is True
    for code in ("MISSING_CHAT_TEMPLATE", "THINK_TAG_MISMATCH", "TOOL_CALL_EMBED_RISK"):
        assert code in check.message


def test_export_model_writes_verification_into_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """export_model 成功后应将 verify_merged_export 结果写入 export_manifest.json。"""
    root, _project = _make_project(tmp_path)
    snapshot = _make_snapshot(root)
    _write_json(snapshot / "tokenizer_config.json", {"chat_template": "{{ messages }}"})
    monkeypatch.setenv("FTFLOW_LLAMAFACTORY", str(_write_fake_export_cli(tmp_path)))

    result = model_export.export_model(root, "demo", fmt="merged")
    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    verification = manifest["verification"]
    assert verification["ok"] is True
    assert verification["weights_ok"] is True
    assert verification["weight_files"] == ["model.safetensors"]
    assert verification["tokenizer_checked"] is True
    assert verification["tokenizer_ok"] is True
    assert verification["missing_tokenizer_files"] == []
    assert result["manifest"]["verification"] == verification
