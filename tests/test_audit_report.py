"""评测集重叠审计与 markdown 报告。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ftflow.cli.main import main
from ftflow.core import audit
from ftflow.core import eval_report as report
from ftflow.core.errors import EXIT_CONFIG, EXIT_LEAK, EXIT_OK, EXIT_PARSE, FtwError
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def write_rows(project: Path, name: str, prompts: list[str]) -> None:
    path = project / "datasets" / "validated" / f"{name}.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": prompt},
                      {"role": "assistant", "content": "答：" + prompt}]}
        for prompt in prompts
    ]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_all(project: Path, train: list[str], valid: list[str], test: list[str]) -> None:
    write_rows(project, "train", train)
    write_rows(project, "valid", valid)
    write_rows(project, "test", test)


def test_exact_overlap_detected(tmp_path: Path) -> None:
    project = make(tmp_path)
    write_rows(project, "train", ["退款怎么处理"])
    write_rows(project, "valid", ["发货要多久"])
    write_rows(project, "test", ["退款怎么处理"])
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["overlaps"][0]["kind"] == "exact"
    assert result["overlaps"][0]["split"] == "train"


def test_near_duplicate_detected(tmp_path: Path) -> None:
    project = make(tmp_path)
    base = "订单显示已发货但三天没到，请帮我查一下物流并给出预计送达时间"
    write_rows(project, "train", [base])
    write_rows(project, "valid", ["发货要多久"])
    write_rows(project, "test", [base + "，谢谢"])
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["overlaps"][0]["kind"] == "near"


def test_clean_splits_pass(tmp_path: Path) -> None:
    project = make(tmp_path)
    write_all(project, ["退款怎么处理"], ["发货要多久"], ["发票可以重开吗"])
    assert audit.audit_overlaps(project)["ok"] is True


def test_missing_split_fails_closed(tmp_path: Path) -> None:
    """R2：查不到数据就不能说「没有重叠」。"""
    project = make(tmp_path)
    write_rows(project, "test", ["发票可以重开吗"])
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert "train" in result["missing_splits"]
    assert "valid" in result["missing_splits"]
    assert any("缺少训练集" in reason for reason in result["reasons"])
    assert result["exit_code"] == 11


def test_empty_split_fails_closed(tmp_path: Path) -> None:
    project = make(tmp_path)
    write_all(project, ["退款怎么处理"], [], ["发票可以重开吗"])
    (project / "datasets" / "validated" / "valid.jsonl").write_text("", encoding="utf-8")
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert "valid" in result["empty_splits"]
    assert result["exit_code"] == 11


def test_lenient_mode_records_gaps_without_blocking(tmp_path: Path) -> None:
    """require_splits=False：缺分片只记原因，不阻断（给「数据还没建好」的调用方用）。"""
    project = make(tmp_path)
    write_rows(project, "test", ["发票可以重开吗"])
    result = audit.audit_overlaps(project, require_splits=False)
    assert result["ok"] is True
    assert result["missing_splits"] == ["train", "valid"]
    assert any("缺少训练集" in reason for reason in result["reasons"])
    assert "未核查" in result["message"]


def test_malformed_line_does_not_crash(tmp_path: Path) -> None:
    """坏行要折算成数据解析错误（退出码 3），不能让审计抛异常变成 9。"""
    project = make(tmp_path)
    write_rows(project, "valid", ["发货要多久"])
    write_rows(project, "test", ["发票可以重开吗"])
    (project / "datasets" / "validated" / "train.jsonl").write_text(
        '{"messages": []}\n{坏行}\n', encoding="utf-8"
    )
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["parse_errors"][0]["split"] == "train"
    assert result["parse_errors"][0]["line"] == 2
    assert result["exit_code"] == 3


def test_punctuation_only_difference_is_flagged(tmp_path: Path) -> None:
    project = make(tmp_path)
    write_rows(project, "train", ["What's the weather like in Beijing today, please?"])
    write_rows(project, "valid", ["发货要多久"])
    write_rows(project, "test", ["whats the weather like in beijing today please"])
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["overlaps"][0]["kind"] == "near"


def test_short_identical_prompt_is_flagged(tmp_path: Path) -> None:
    """短文本不足一个 shingle，也要能判重，不能整段跳过。"""
    project = make(tmp_path)
    write_rows(project, "train", ["Yes."])
    write_rows(project, "valid", ["发货要多久"])
    write_rows(project, "test", ["yes"])
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["overlaps"][0]["kind"] == "near"


def test_train_valid_overlap_is_detected(tmp_path: Path) -> None:
    """train 与 valid 之间的重叠也要检出（即使 test 完全干净）。"""
    project = make(tmp_path)
    write_all(project, ["退款怎么处理"], ["退款怎么处理"], ["发票可以重开吗"])
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["exit_code"] == 11
    overlap = result["overlaps"][0]
    assert overlap["split"] == "train"
    assert overlap["other_split"] == "valid"
    assert overlap["row"] == 0
    assert overlap["test_row"] == 0
    assert overlap["kind"] == "exact"


def test_nfkc_and_zero_width_bypass_is_detected(tmp_path: Path) -> None:
    """全角字符与零宽字符绕过必须被 NFKC + 零宽剥离抓到（SEC-06）。"""
    project = make(tmp_path)
    write_all(
        project,
        ["退款\u200b怎么\ufeff处理", "Ｗｈａｔ＇ｓ　ｔｈｅ　ｓｔａｔｕｓ"],
        ["发货要多久"],
        ["退款怎么处理", "what's the status"],
    )
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert len(result["overlaps"]) == 2
    assert all(item["kind"] == "exact" for item in result["overlaps"])


def test_unextractable_prompt_fails_closed(tmp_path: Path) -> None:
    """非空分片中存在无法提取非空 prompt 的行必须 fail-closed（exit_code=11）。"""
    project = make(tmp_path)
    write_rows(project, "valid", ["发货要多久"])
    write_rows(project, "test", ["发票可以重开吗"])
    (project / "datasets" / "validated" / "train.jsonl").write_text(
        json.dumps({"unknown_field": "没有可提取的 prompt"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["parse_errors"] == []
    assert result["exit_code"] == 11
    assert any("无法提取非空 prompt" in reason for reason in result["reasons"])


def test_sharegpt_and_alpaca_formats_are_extracted(tmp_path: Path) -> None:
    """ShareGPT conversations / Alpaca instruction+input / 中文字段均可正确提取并比对。"""
    assert (
        audit.prompt_of(
            {
                "conversations": [
                    {"from": "human", "value": "第一轮问题"},
                    {"from": "gpt", "value": "回答"},
                    {"from": "user", "value": "第二轮追问"},
                ]
            }
        )
        == "第一轮问题\n第二轮追问"
    )
    assert (
        audit.prompt_of({"instruction": "翻译成英文", "input": "订单已发货", "output": "shipped"})
        == "翻译成英文\n订单已发货"
    )
    assert (
        audit.prompt_of({"问题": "怎么开具电子发票", "答案": "在订单详情页申请"})
        == "怎么开具电子发票"
    )

    project = make(tmp_path)
    (project / "datasets" / "validated" / "train.jsonl").write_text(
        json.dumps(
            {
                "conversations": [
                    {"from": "human", "value": "请帮我查询物流进度"},
                    {"from": "gpt", "value": "好的"},
                ]
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    write_rows(project, "valid", ["发货要多久"])
    (project / "datasets" / "validated" / "test.jsonl").write_text(
        json.dumps({"instruction": "请帮我查询物流进度", "output": "已发出"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    result = audit.audit_overlaps(project)
    assert result["ok"] is False
    assert result["overlaps"][0]["kind"] == "exact"


def test_audit_cli_blocks_with_11(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    project = tmp_path / "projects" / "demo"
    write_rows(project, "train", ["退款怎么处理"])
    write_rows(project, "test", ["退款怎么处理"])
    assert main(["audit", "demo"]) == 11
    assert "重叠" in capsys.readouterr().out
    assert (project / "reports" / "leakage.json").is_file()


def test_audit_cli_fails_closed_without_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """没有数据时审计必须失败：退出码 11，明细写明缺什么。"""
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    project = tmp_path / "projects" / "demo"
    assert main(["audit", "demo"]) == 11
    leakage = json.loads((project / "reports" / "leakage.json").read_text(encoding="utf-8"))
    assert leakage["ok"] is False
    assert leakage["missing_splits"] == ["train", "valid", "test"]
    assert any("缺少训练集" in reason for reason in leakage["reasons"])


def build_evaluation(project: Path) -> None:
    payload = {
        "model": "demo", "device": "cpu", "rows": 2,
        "created_at": "2026-11-03T00:00:00+00:00",
        "base": {
            "loss": 3.5, "ppl": 33.1, "char_f1": 0.2,
            "samples": [
                {"prompt": "退款怎么处理", "gold": "走售后", "answer": "解释一下", "f1": 0.1},
                {"prompt": "发票重开", "gold": "可以", "answer": "可以", "f1": 1.0},
            ],
        },
        "finetuned": {
            "loss": 1.4, "ppl": 4.3, "char_f1": 0.6,
            "samples": [
                {"prompt": "退款怎么处理", "gold": "走售后", "answer": "走售后流程", "f1": 0.5},
                {"prompt": "发票重开", "gold": "可以", "answer": "可以", "f1": 1.0},
            ],
        },
    }
    path = project / "reports" / "evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_report_has_sections_and_budget(tmp_path: Path) -> None:
    project = make(tmp_path)
    build_evaluation(project)
    body = report.render_report(project)
    assert "# 评测报告" in body
    assert "## 结论" in body and "## 指标" in body
    assert "走售后流程" in body
    assert len(body.splitlines()) <= 60


def test_report_marks_missing_metrics_as_na(tmp_path: Path) -> None:
    """没测过的指标写 n/a，不能拿 0.0000 冒充。"""
    project = make(tmp_path)
    path = project / "reports" / "evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"rows": 1, "base": {"samples": []}}, ensure_ascii=False),
        encoding="utf-8",
    )
    body = report.render_report(project)
    assert "n/a" in body
    assert "0.0000" not in body


def test_report_without_adapter_has_no_tuned_row(tmp_path: Path) -> None:
    """没有微调结果时不要拿基座输出冒充微调输出。"""
    project = make(tmp_path)
    path = project / "reports" / "evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "rows": 1,
                "base": {
                    "loss": 3.5, "ppl": 33.1, "char_f1": 0.2,
                    "samples": [
                        {"prompt": "退款怎么处理", "gold": "走售后",
                         "answer": "基座答", "f1": 0.1},
                    ],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    body = report.render_report(project)
    assert "| 微调 |" not in body
    assert "基座样例" in body
    assert "基座答" in body


def test_report_never_exceeds_line_budget(tmp_path: Path) -> None:
    """样例再多也要压进 60 行（AGENTS §1.2 门禁）。"""
    project = make(tmp_path)
    path = project / "reports" / "evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = [
        {"prompt": f"问题 {index} " + "很长" * 50, "gold": "答" * 50,
         "answer": "回" * 50, "f1": index / 100}
        for index in range(50)
    ]
    payload = {
        "rows": 50,
        "base": {"loss": 3.5, "ppl": 33.1, "char_f1": 0.2, "samples": samples},
        "finetuned": {"loss": 1.4, "ppl": 4.3, "char_f1": 0.6, "samples": samples},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    body = report.render_report(project)
    assert len(body.splitlines()) <= 60


def test_report_cli_writes_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo"]) == 0
    project = tmp_path / "projects" / "demo"
    build_evaluation(project)
    assert main(["report", "demo"]) == 0
    text = (project / "reports" / "report.md").read_text(encoding="utf-8")
    assert "评测报告" in text


def test_report_missing_evaluation_is_config_error(tmp_path: Path) -> None:
    project = make(tmp_path)
    with pytest.raises(FtwError) as caught:
        report.render_report(project)
    assert "evaluation.json" in caught.value.message


def test_match_all_no_exact_short_circuit_and_find_all_overlaps_gt_50(tmp_path: Path) -> None:
    """match_all 必须返回全部精确 + 近重复索引且不短路；find_all_overlaps 不截断于 50。"""
    base = "订单显示已发货但三天没到，请帮我查一下物流并给出预计送达时间"
    rows = [
        {"messages": [{"role": "user", "content": base}]},
        {"messages": [{"role": "user", "content": base + "，谢谢"}]},
        {"messages": [{"role": "user", "content": base}]},
        {"messages": [{"role": "user", "content": "完全无关的发票开具问题说明"}]},
        {"messages": [{"role": "user", "content": "???"}]},
        {"messages": [{"role": "user", "content": "???"}]},
        {"messages": [{"role": "user", "content": "Yes."}]},
        {"messages": [{"role": "user", "content": "yes"}]},
    ]
    prompts = [audit.build_prompt(row) for row in rows]
    index = audit.PromptIndex(prompts)
    # 索引 0 同时有近重复 1 和精确重复 2，match_all 不能命中 exact 就提前返回。
    assert index.match_all(prompts[0], exclude_index=0) == [1, 2]
    assert index.match_all(prompts[0]) == [0, 1, 2]
    assert index.match_all(prompts[4], exclude_index=4) == [5]
    assert index.match_all(prompts[6], exclude_index=6) == [7]
    assert index.match_all(prompts[3], exclude_index=3) == []

    project = make(tmp_path)
    shared = [f"关于编号 {i:03d} 的商品退货退款流程怎么办理" for i in range(60)]
    write_all(project, shared, ["发货大概需要多久时间"], shared)
    capped = audit.audit_overlaps(project)
    assert capped["ok"] is False
    assert len(capped["overlaps"]) == audit.MAX_OVERLAPS == 50

    splits = {
        "train": [
            {"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": "a"}]}
            for p in shared
        ],
        "valid": [
            {
                "messages": [
                    {"role": "user", "content": "发货大概需要多久时间"},
                    {"role": "assistant", "content": "b"},
                ]
            }
        ],
        "test": [
            {"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": "c"}]}
            for p in shared
        ],
    }
    full = audit.find_all_overlaps(splits)
    assert len(full) == 60


def test_short_cjk_bigram_fallback_detects_near_dups_only(tmp_path: Path) -> None:
    """短中文文本（<8 字）退回 2-gram Jaccard >= 0.75，并避免误伤低重叠问句。"""
    project = make(tmp_path)
    write_all(project, ["什么是LoRA"], ["发货要多久"], ["什么是LoRA模型"])
    res1 = audit.audit_overlaps(project)
    assert res1["ok"] is False
    assert res1["exit_code"] == EXIT_LEAK
    assert res1["overlaps"][0]["kind"] == "near"

    write_all(project, ["如何退款"], ["发货要多久"], ["如何退款啊"])
    res2 = audit.audit_overlaps(project)
    assert res2["ok"] is False
    assert res2["overlaps"][0]["kind"] == "near"

    write_all(project, ["如何退款", "什么是LoRA"], ["发货要多久"], ["如何退货", "什么是QLoRA"])
    res3 = audit.audit_overlaps(project)
    assert res3["ok"] is True
    assert res3["exit_code"] == EXIT_OK


def test_assistant_answer_exact_overlap_detected_across_formats(tmp_path: Path) -> None:
    """长 assistant 回答（>=24 字符）跨分片完全一致时必须标为 answer_exact。"""
    project = make(tmp_path)
    long_ans = "请在订单详情页面点击申请售后并上传开箱照片完成审核流程"
    assert len(long_ans) >= audit.ANSWER_MIN_CHARS
    (project / "datasets" / "validated" / "train.jsonl").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "商品破损怎么索赔"},
                    {"role": "assistant", "content": long_ans},
                ]
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    write_rows(project, "valid", ["发货大概需要多久"])
    (project / "datasets" / "validated" / "test.jsonl").write_text(
        json.dumps(
            {
                "conversations": [
                    {"from": "human", "value": "包裹损坏如何申请理赔"},
                    {"from": "gpt", "value": long_ans},
                ]
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    res = audit.audit_overlaps(project)
    assert res["ok"] is False
    assert res["exit_code"] == EXIT_LEAK
    assert res["overlaps"][0]["kind"] == "answer_exact"

    # 短回答（<24 字符）即使完全相同也不误报。
    short_ans = "好的，马上处理"
    (project / "datasets" / "validated" / "train.jsonl").write_text(
        json.dumps({"instruction": "帮我取消订单", "output": short_ans}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (project / "datasets" / "validated" / "test.jsonl").write_text(
        json.dumps({"prompt": "修改收货地址", "response": short_ans}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    res_short = audit.audit_overlaps(project)
    assert res_short["ok"] is True
    assert res_short["exit_code"] == EXIT_OK

    # Alpaca output vs 中文字段 回答
    (project / "datasets" / "validated" / "train.jsonl").write_text(
        json.dumps({"instruction": "如何开发票", "output": long_ans}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (project / "datasets" / "validated" / "test.jsonl").write_text(
        json.dumps({"问题": "电子发票在哪下载", "回答": long_ans}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    res_mix = audit.audit_overlaps(project)
    assert res_mix["ok"] is False
    assert res_mix["overlaps"][0]["kind"] == "answer_exact"


def test_audit_rejects_symlinked_split(tmp_path: Path) -> None:
    """datasets/validated/*.jsonl 符号链接必须被拒绝。"""
    project = make(tmp_path)
    write_all(project, ["退款怎么处理"], ["发货要多久"], ["发票可以重开吗"])
    outside = tmp_path / "outside.jsonl"
    outside.write_text(
        json.dumps({"messages": [{"role": "user", "content": "外部数据"}]}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    train_path = project / "datasets" / "validated" / "train.jsonl"
    train_path.unlink()
    train_path.symlink_to(outside)
    with pytest.raises(FtwError) as err:
        audit.audit_overlaps(project)
    assert err.value.code == EXIT_CONFIG


def test_prefix_filter_catches_boilerplate_shingle_counterexample(tmp_path: Path) -> None:
    """Reviewer 反例：>512 行共享 9 个 8-gram + 1 个罕见失配 8-gram（J=9/11）必须检出。"""
    base = "abcdefghijklmnop"  # 16 字符 -> 9 个共享 8-gram
    boilerplate = [
        {"messages": [{"role": "user", "content": f"{base}zz{i:04d}"}]} for i in range(520)
    ]
    unrelated_idx = len(boilerplate)
    target_idx = unrelated_idx + 1
    test_rows = [
        *boilerplate,
        {"messages": [{"role": "user", "content": "12345678jklmnopx"}]},
        {"messages": [{"role": "user", "content": f"{base}y"}]},
    ]
    train_row = {"messages": [{"role": "user", "content": f"{base}x"}]}
    project = make(tmp_path)
    (project / "datasets" / "validated" / "train.jsonl").write_text(
        json.dumps(train_row, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_rows(project, "valid", ["发货要多久"])
    (project / "datasets" / "validated" / "test.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in test_rows),
        encoding="utf-8",
    )
    index = audit.PromptIndex([audit.build_prompt(r) for r in test_rows])
    candidates = index._candidates(audit.build_prompt(train_row))
    assert {unrelated_idx, target_idx}.issubset(candidates)
    res = audit.audit_overlaps(project)
    assert res["ok"] is False
    assert res["exit_code"] == EXIT_LEAK
    assert res["overlaps"][0]["test_row"] == target_idx
    assert res["overlaps"][0]["kind"] == "near"
    assert audit._exit_code([], [], [{"line": 1, "message": "err"}]) == EXIT_PARSE


def test_prefix_filter_catches_cjk_bigram_boilerplate_counterexample(tmp_path: Path) -> None:
    """短中文反例：>512 行共享 5 个 2-gram + 1 个罕见失配 2-gram（J=5/6>=0.75）必须检出。"""
    base = "什么是微调技"  # 6 字 -> 5 个共享 2-gram
    boilerplate = [
        {"messages": [{"role": "user", "content": f"{base}款{i:03d}"}]} for i in range(520)
    ]
    target_idx = len(boilerplate) + 1
    test_rows = [
        *boilerplate,
        {"messages": [{"role": "user", "content": "一二三四五技啊"}]},
        {"messages": [{"role": "user", "content": base}]},
    ]
    train_row = {"messages": [{"role": "user", "content": f"{base}啊"}]}
    project = make(tmp_path)
    (project / "datasets" / "validated" / "train.jsonl").write_text(
        json.dumps(train_row, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_rows(project, "valid", ["发货要多久"])
    (project / "datasets" / "validated" / "test.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in test_rows),
        encoding="utf-8",
    )
    res = audit.audit_overlaps(project)
    assert res["ok"] is False
    assert res["exit_code"] == EXIT_LEAK
    assert res["overlaps"][0]["test_row"] == target_idx
    assert res["overlaps"][0]["kind"] == "near"


def test_prefix_filter_isolates_punctuation_variants() -> None:
    """多变体隔离：一个标点变体里的罕见 shingle 不能掩盖另一变体的近重复命中。"""
    shared = "abcdefghij klmnopqrs "
    boilerplate = [
        {"messages": [{"role": "user", "content": f"{shared}z{i:04d}"}]} for i in range(520)
    ]
    # v0（删标点）与 unrelated 共享罕见 shingle "fghijklm"；v1（标点换空格）与 target J=14/16。
    unrelated = {"messages": [{"role": "user", "content": "00000000fghijklm"}]}
    target = {"messages": [{"role": "user", "content": f"{shared}y"}]}
    target_idx = len(boilerplate) + 1
    test_rows = [*boilerplate, unrelated, target]
    left = audit.build_prompt(
        {"messages": [{"role": "user", "content": "abcdefghij,klmnopqrs,x"}]}
    )
    index = audit.PromptIndex([audit.build_prompt(r) for r in test_rows])
    assert target_idx in index._candidates(left)
    found = index.match(left)
    assert found is not None
    assert found[0] == target_idx
    assert found[1] == "near"
