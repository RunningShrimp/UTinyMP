"""数据工作台核心单测（REQ-DATA-202, REQ-DATA-203 / ADR-0026 决策 3）。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.core import audit, data_workbench, importer, jobs, locks, profile, runner
from ftflow.core.errors import (
    EXIT_APPROVAL,
    EXIT_CONCURRENT,
    EXIT_CONFIG,
    EXIT_PARSE,
    EXIT_QUALITY_GATE,
    FtwError,
)
from ftflow.core.workspace import init_workspace, new_project


def _chat_row(
    user: str, assistant: str = "好的，已为您记录。", system: str | None = None
) -> dict[str, Any]:
    msgs: list[dict[str, str]] = []
    if system is not None:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    msgs.append({"role": "assistant", "content": assistant})
    return {"messages": msgs}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _setup_project(tmp_path: Path, rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    project_dir = new_project(tmp_path, "demo", "客服售后", None)
    _write_jsonl(project_dir / "datasets" / "source" / "raw.jsonl", rows)
    return tmp_path, project_dir


def test_edit_validation_rejects_empty_non_str_and_invalid_role_and_bool_delete(
    tmp_path: Path,
) -> None:
    """显式逐条校验拒绝空内容、空白、非字符串、非法角色、空字节、布尔行号与越界删除。"""
    root, _ = _setup_project(
        tmp_path,
        [_chat_row("问题一"), _chat_row("问题二"), _chat_row("问题三")],
    )
    bad_payloads: list[Any] = [
        [],
        "not-a-list",
        ["not-a-dict"],
        [{"role": "user", "content": ""}, {"role": "assistant", "content": "答"}],
        [{"role": "user", "content": "   "}, {"role": "assistant", "content": "答"}],
        [{"role": "user", "content": 123}, {"role": "assistant", "content": "答"}],
        [{"role": "tool", "content": "结果"}, {"role": "user", "content": "问"},
         {"role": "assistant", "content": "答"}],
        [{"role": "user", "content": "只有提问"}],
        [{"role": "assistant", "content": "只有回答"}],
        [{"role": "user", "content": "bad\x00byte"}, {"role": "assistant", "content": "答"}],
    ]
    for messages in bad_payloads:
        with pytest.raises(FtwError) as caught:
            data_workbench.edit_sample_row(
                root, "demo", data_workbench.SampleEdit(row_index=1, messages=messages)
            )
        assert caught.value.code == EXIT_PARSE, messages

    ok_msgs = [{"role": "user", "content": "问"}, {"role": "assistant", "content": "答"}]
    with pytest.raises(FtwError) as caught_bool_edit:
        data_workbench.edit_sample_row(
            root,
            "demo",
            data_workbench.SampleEdit(
                row_index=True,  # type: ignore[arg-type]
                messages=ok_msgs,
            ),
        )
    assert caught_bool_edit.value.code == EXIT_PARSE

    with pytest.raises(FtwError) as caught_oob_edit:
        data_workbench.edit_sample_row(
            root,
            "demo",
            data_workbench.SampleEdit(row_index=9, messages=ok_msgs),
        )
    assert caught_oob_edit.value.code == EXIT_PARSE

    for bad_indices in ([True], [0], [99], [], [1, 2, 3]):
        with pytest.raises(FtwError) as caught_del:
            data_workbench.delete_sample_rows(
                root,
                "demo",
                bad_indices,
                options=data_workbench.MutationOptions(confirm=True, rebuild=False),
            )
        assert caught_del.value.code == EXIT_PARSE, bad_indices


def test_two_phase_unlock_leakage_write_and_phase2_failure_keeps_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """阶段 2 调 runner.execute 前必须释放工程锁；失败保留快照与画像并剥离过期 sheet/mapping。"""
    rows = [_chat_row(f"这是第 {i} 个独立的客服咨询问题，请问如何办理") for i in range(6)]
    root, project_dir = _setup_project(tmp_path, rows)
    # 预埋带过期 sheet / mapping 的 sources.lock
    importer.write_sources_lock(
        project_dir,
        [
            {
                "id": "raw",
                "type": "local",
                "path": "datasets/source/raw.jsonl",
                "origin": "legacy.xlsx",
                "format": "xlsx",
                "sheet": "Sheet1",
                "mapping": {"prompt": "问", "response": "答"},
                "sha256": "deadbeef",
                "rows": 6,
            }
        ],
    )

    real_execute = runner.execute
    lock_free_observed: list[bool] = []

    def spy_execute(
        exec_root: Path,
        proj_dir: Path,
        name: str,
        kind: str,
        command: str,
        argv: list[str],
        options: runner.RunOptions | None = None,
    ) -> jobs.Job:
        # 若外层未释放 project-<name>，这里会因非重入 flock 立即抛 EXIT_CONCURRENT。
        with locks.acquire(exec_root, (runner.project_lock(name),)):
            lock_free_observed.append(True)
        return real_execute(exec_root, proj_dir, name, kind, command, argv, options=options)

    monkeypatch.setattr(runner, "execute", spy_execute)
    res_ok = data_workbench.edit_sample_row(
        root,
        "demo",
        data_workbench.SampleEdit(
            row_index=1,
            messages=[
                {"role": "user", "content": "已更新的第 1 个客服咨询问题，请帮我查询订单"},
                {"role": "assistant", "content": "已为您查询到最新订单状态。"},
            ],
            rebuild=True,
        ),
    )
    assert res_ok["ok"] is True
    assert lock_free_observed == [True]
    assert res_ok["snapshot"] == "datasets/source/v001/raw.jsonl"
    assert (project_dir / "datasets" / "source" / "v001" / "raw.jsonl").is_file()
    assert res_ok["rebuilt"] is True
    assert res_ok["rebuild_error"] is None
    assert (project_dir / "reports" / "leakage.json").is_file()
    persisted_leakage = json.loads(
        (project_dir / "reports" / "leakage.json").read_text(encoding="utf-8")
    )
    assert persisted_leakage["ok"] is res_ok["leakage"]["ok"]

    lock_entries = importer.read_sources_lock(project_dir)
    active_raw = next(item for item in lock_entries if item["id"] == "raw")
    archived = next(item for item in lock_entries if item["id"] == "raw_v001")
    assert "sheet" not in active_raw
    assert "mapping" not in active_raw
    assert active_raw["origin"] == "legacy.xlsx"
    assert archived["sheet"] == "Sheet1"
    assert archived["mapping"] == {"prompt": "问", "response": "答"}

    def failing_execute(*_args: Any, **_kwargs: Any) -> jobs.Job:
        raise FtwError("资源被占用：project-demo", code=EXIT_CONCURRENT)

    monkeypatch.setattr(runner, "execute", failing_execute)
    res_fail = data_workbench.delete_sample_rows(
        root,
        "demo",
        [6],
        options=data_workbench.MutationOptions(confirm=True, rebuild=True),
    )
    assert res_fail["ok"] is True
    assert res_fail["snapshot"] == "datasets/source/v002/raw.jsonl"
    assert (project_dir / "datasets" / "source" / "v002" / "raw.jsonl").is_file()
    assert res_fail["rows"] == 5
    assert res_fail["rebuilt"] is False
    assert res_fail["leakage"] is None
    assert res_fail["rebuild_error"]["code"] == EXIT_CONCURRENT
    profile_data = json.loads(
        (project_dir / "reports" / "profile.json").read_text(encoding="utf-8")
    )
    assert profile_data["rows"] == 5


def test_global_dedupe_union_find_with_exact_and_near_prefers_test_and_handles_corrupt_validated(
    tmp_path: Path,
) -> None:
    """精确+近重复链并查集聚为单簇；保留 test > valid > 最早行；容忍损坏行且不改 test。"""
    p_base = "订单显示已经发货但是三天没有收到包裹，请帮我查询具体物流进度"
    p_bridge = "订单显示已经发货但是三天没有收到包裹，请帮我查询具体物流进度，谢谢"
    p_tail = "订单显示已经发货但是三天没有收到包裹，请帮我查询具体物流进度，谢谢啦"
    v_early = "收货地址填错了怎么在线修改并联系快递改派"
    v_keep = "收货地址填错了怎么在线修改并联系快递改派？"
    raw_rows = [
        _chat_row(p_base, "答案0"),         # 1: 簇1（普通）
        _chat_row(p_base, "答案1"),         # 2: 簇1（与 1 exact 重复）
        _chat_row(p_bridge, "答案2"),       # 3: 簇1（near 桥接，命中 test.jsonl -> 必保留）
        _chat_row(p_tail, "答案3"),         # 4: 簇1（仅经 3 桥接）
        _chat_row(v_early, "答案4"),        # 5: 簇2（普通）
        _chat_row(v_keep, "答案5"),         # 6: 簇2（命中 valid.jsonl -> 必保留）
        _chat_row("电子发票抬头填错了能不能重新开具"),  # 7: 独立
        {
            "messages": [
                {"role": "user", "content": ""},
                {"role": "assistant", "content": "空提问"},
            ]
        },  # 8: 空 prompt 原样保留
    ]
    root, project_dir = _setup_project(tmp_path, raw_rows)
    validated = project_dir / "datasets" / "validated"
    test_path = validated / "test.jsonl"
    _write_jsonl(test_path, [_chat_row(p_bridge, "测试标准答案")])
    test_sha_before = hashlib.sha256(test_path.read_bytes()).hexdigest()
    valid_line = json.dumps(_chat_row(v_keep, "验证答案"), ensure_ascii=False)
    (validated / "valid.jsonl").write_text(f"{{corrupt json line\n{valid_line}\n", encoding="utf-8")

    with pytest.raises(FtwError) as caught_r4:
        data_workbench.auto_dedupe_project(
            root, "demo", options=data_workbench.MutationOptions(confirm=False, rebuild=False)
        )
    assert caught_r4.value.code == EXIT_APPROVAL

    result = data_workbench.auto_dedupe_project(
        root, "demo", options=data_workbench.MutationOptions(confirm=True, rebuild=False)
    )
    assert result["ok"] is True
    assert result["cluster_count"] == 2
    assert result["removed_count"] == 4
    assert result["kept_rows"] == [3, 6, 7, 8]
    assert result["rows"] == 4
    assert result["snapshot"] == "datasets/source/v001/raw.jsonl"
    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == test_sha_before

    kept_lines = [
        json.loads(line)
        for line in (project_dir / "datasets" / "source" / "raw.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert kept_lines[0]["messages"][1]["content"] == "答案2"
    assert kept_lines[1]["messages"][1]["content"] == "答案5"

    # 守卫：去重后若少于 3 条则拒绝覆盖原数据。
    root2, proj2 = _setup_project(
        tmp_path / "shrink",
        [_chat_row(p_base), _chat_row(p_base), _chat_row("完全不同的另一个问题")],
    )
    raw2_before = (proj2 / "datasets" / "source" / "raw.jsonl").read_text(encoding="utf-8")
    with pytest.raises(FtwError) as caught_shrink:
        data_workbench.auto_dedupe_project(
            root2, "demo", options=data_workbench.MutationOptions(confirm=True, rebuild=False)
        )
    assert caught_shrink.value.code == EXIT_QUALITY_GATE
    assert (proj2 / "datasets" / "source" / "raw.jsonl").read_text(encoding="utf-8") == raw2_before


def test_list_samples_casefold_substring_and_absent_validated_split(tmp_path: Path) -> None:
    """检索使用 casefold 子串（非正则），validated 分片缺失时返回空列表且标只读。"""
    _, project_dir = _setup_project(
        tmp_path,
        [
            _chat_row("Refund (API)? [v2] status"),
            _chat_row("订单发货咨询"),
            _chat_row("发票开具流程"),
        ],
    )
    hit = data_workbench.list_samples(project_dir, query="(api)? [v2]", split="raw")
    assert hit["readonly"] is False
    assert hit["total"] == 1
    assert hit["items"][0]["row_index"] == 1

    absent = data_workbench.list_samples(project_dir, split="test")
    assert absent["readonly"] is True
    assert absent["total"] == 0
    assert absent["items"] == []


def test_symlink_chains_rejected_across_workbench_paths(tmp_path: Path) -> None:
    """raw.jsonl、validated/test.jsonl、reports/leakage.json、v001 快照出现符号链接必须拒绝。"""
    root, project_dir = _setup_project(
        tmp_path, [_chat_row("问题A"), _chat_row("问题B"), _chat_row("问题C")]
    )
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"messages": []}\n', encoding="utf-8")
    edit_msgs = [{"role": "user", "content": "新问"}, {"role": "assistant", "content": "新答"}]

    # 1. 快照目录符号链接
    snap_dir = project_dir / "datasets" / "source" / "v001"
    snap_dir.symlink_to(tmp_path)
    with pytest.raises(FtwError) as exc_snap:
        data_workbench.edit_sample_row(
            root,
            "demo",
            data_workbench.SampleEdit(row_index=1, messages=edit_msgs, rebuild=False),
        )
    assert exc_snap.value.code == EXIT_CONFIG
    snap_dir.unlink()

    # 2. validated/test.jsonl 符号链接
    test_link = project_dir / "datasets" / "validated" / "test.jsonl"
    test_link.parent.mkdir(parents=True, exist_ok=True)
    test_link.symlink_to(outside)
    with pytest.raises(FtwError) as exc_val:
        data_workbench.list_overlap_conflicts(project_dir)
    assert exc_val.value.code == EXIT_CONFIG
    test_link.unlink()

    # 3. reports/leakage.json 符号链接
    leak_link = project_dir / "reports" / "leakage.json"
    leak_link.parent.mkdir(parents=True, exist_ok=True)
    leak_link.symlink_to(outside)
    with pytest.raises(FtwError) as exc_leak:
        data_workbench.read_workbench_reports(project_dir)
    assert exc_leak.value.code == EXIT_CONFIG
    leak_link.unlink()

    # 4. sources.lock 符号链接：必须前置拒绝，raw.jsonl 不变且不创建 vNNN 快照。
    raw_path = project_dir / "datasets" / "source" / "raw.jsonl"
    raw_before = raw_path.read_bytes()
    lock_link = project_dir / "datasets" / "source" / "sources.lock"
    lock_link.symlink_to(outside)
    with pytest.raises(FtwError) as exc_lock:
        data_workbench.edit_sample_row(
            root,
            "demo",
            data_workbench.SampleEdit(row_index=1, messages=edit_msgs, rebuild=False),
        )
    assert exc_lock.value.code == EXIT_CONFIG
    assert raw_path.read_bytes() == raw_before
    assert not list((project_dir / "datasets" / "source").glob("v*"))
    assert yaml.safe_load(outside.read_text(encoding="utf-8")) is not None
    lock_link.unlink()

    # 5. agent/audit/<name>.jsonl 符号链接：必须前置拒绝，raw.jsonl 不变且不创建 vNNN 快照。
    audit_link = root / "agent" / "audit" / "demo.jsonl"
    audit_link.parent.mkdir(parents=True, exist_ok=True)
    audit_link.symlink_to(outside)
    with pytest.raises(FtwError) as exc_audit:
        data_workbench.delete_sample_rows(
            root,
            "demo",
            [3],
            options=data_workbench.MutationOptions(confirm=True, rebuild=False),
        )
    assert exc_audit.value.code == EXIT_CONFIG
    assert raw_path.read_bytes() == raw_before
    assert not list((project_dir / "datasets" / "source").glob("v*"))
    audit_link.unlink()


def test_profile_failure_is_non_fatal_and_unicode_errors_map_to_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """profile 生成失败不回滚已提交变更并返回 profile_warning；非 UTF-8 报错退 EXIT_PARSE。"""
    root, project_dir = _setup_project(
        tmp_path, [_chat_row("问题一"), _chat_row("问题二"), _chat_row("问题三")]
    )

    def boom_profile(_project_dir: Path) -> dict[str, Any]:
        raise RuntimeError("mock profile write failure")

    monkeypatch.setattr(profile, "generate_profile", boom_profile)
    deleted = data_workbench.delete_sample_rows(
        root,
        "demo",
        [3],
        options=data_workbench.MutationOptions(confirm=True, rebuild=False),
    )
    assert deleted["ok"] is True
    assert deleted["rows"] == 2
    assert deleted["snapshot"] == "datasets/source/v001/raw.jsonl"
    assert (project_dir / "datasets" / "source" / "v001" / "raw.jsonl").is_file()
    assert "mock profile write failure" in str(deleted["profile_warning"])
    audit_path = root / "agent" / "audit" / "demo.jsonl"
    audit_entry = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert "mock profile write failure" in audit_entry["profile_warning"]

    # 阶段 2 audit_overlaps 遇到 UnicodeDecodeError 时安全降级返回 rebuilt=False / leakage=None。
    def ok_execute(*_args: Any, **_kwargs: Any) -> jobs.Job:
        return jobs.Job(
            id="job-ok",
            project="demo",
            kind="data.build",
            command="build",
            status="succeeded",
            exit_code=0,
            log_path="state/logs/job-ok.log",
            created_at="2026-12-26T00:00:00+00:00",
            started_at="2026-12-26T00:00:00+00:00",
            finished_at="2026-12-26T00:00:01+00:00",
        )

    def bad_utf8_audit(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(runner, "execute", ok_execute)
    monkeypatch.setattr(audit, "audit_overlaps", bad_utf8_audit)
    phase2 = data_workbench._run_phase2_rebuild(root, project_dir, "demo", 3)
    assert phase2["rebuilt"] is False
    assert phase2["leakage"] is None
    assert phase2["rebuild_error"]["code"] == EXIT_PARSE

    # raw.jsonl 非 UTF-8 时 _read_jsonl_strict 抛出 EXIT_PARSE。
    (project_dir / "datasets" / "source" / "raw.jsonl").write_bytes(b"\xff\xfe\x80")
    ok_msgs = [{"role": "user", "content": "问"}, {"role": "assistant", "content": "答"}]
    with pytest.raises(FtwError) as caught_utf8:
        data_workbench.edit_sample_row(
            root,
            "demo",
            data_workbench.SampleEdit(row_index=1, messages=ok_msgs, rebuild=False),
        )
    assert caught_utf8.value.code == EXIT_PARSE


def test_auto_dedupe_rebuild_preserves_test_jsonl_and_clears_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2：auto_dedupe_project(rebuild=True) 必须逐字节保留 test.jsonl 并剔除 train/valid 重叠。"""
    test_prompt = "商品出现质量问题怎么申请七天无理由退货退款？"
    raw_rows = [
        _chat_row(test_prompt, "旧回答"),
        _chat_row(test_prompt, "测试集对应回答"),
        *[
            _chat_row(f"独立的客服售后咨询编号 {100 + i}，请说明办理流程与时效要求")
            for i in range(10)
        ],
    ]
    root, project_dir = _setup_project(tmp_path, raw_rows)
    test_path = project_dir / "datasets" / "validated" / "test.jsonl"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    # 故意保留非 sort_keys 格式与额外空白，验证逐字节恢复而非重序列化。
    frozen_bytes = (
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": test_prompt},
                    {"role": "assistant", "content": "冻结测试标准答案"},
                ]
            },
            ensure_ascii=False,
        )
        + "  \n"
    ).encode("utf-8")
    test_path.write_bytes(frozen_bytes)
    sha_before = hashlib.sha256(frozen_bytes).hexdigest()

    result = data_workbench.auto_dedupe_project(
        root, "demo", options=data_workbench.MutationOptions(confirm=True, rebuild=True)
    )
    assert result["ok"] is True
    assert result["rebuilt"] is True
    assert result["removed_count"] == 1
    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == sha_before
    assert result["leakage"]["ok"] is True
    assert result["leakage"]["overlaps"] == []

    leakage_disk = json.loads(
        (project_dir / "reports" / "leakage.json").read_text(encoding="utf-8")
    )
    assert leakage_disk["ok"] is True

    dq = json.loads((project_dir / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    for split_name in ("train", "valid", "test"):
        data = (project_dir / "datasets" / "validated" / f"{split_name}.jsonl").read_bytes()
        assert dq["splits"][split_name] == sum(1 for ln in data.splitlines() if ln.strip())
        assert dq["hashes"][split_name] == hashlib.sha256(data).hexdigest()[:16]

    # 即使阶段 2 重建中途改写了 test.jsonl 后失败，finally 也必须逐字节恢复。
    raw2_rows = [_chat_row(test_prompt, "重复1"), *raw_rows]
    _write_jsonl(project_dir / "datasets" / "source" / "raw.jsonl", raw2_rows)

    def mutating_fail_rebuild(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        test_path.write_bytes(b'{"tampered": true}\n')
        return {"rebuilt": False, "rebuild_error": {"code": 9, "message": "boom"}, "leakage": None}

    monkeypatch.setattr(data_workbench, "_run_phase2_rebuild", mutating_fail_rebuild)
    res_fail = data_workbench.auto_dedupe_project(
        root, "demo", options=data_workbench.MutationOptions(confirm=True, rebuild=True)
    )
    assert res_fail["rebuilt"] is False
    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == sha_before

