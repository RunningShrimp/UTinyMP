"""US-AGENT-004：审批与执行分离——确认后才动数据，事后留审计。

对应 PRD US-AGENT-004：
- 打印动作与影响，要求交互确认（或 --yes）；
- 用户拒绝 → 无数据变更，退出码 0，记审计；
- 执行完成 → experiments/agent/audit.jsonl 有提案 id、批准时间、命令、产物哈希。
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import yaml

from ftflow.agent import apply as apply_module
from ftflow.cli.main import main
from ftflow.core import jobs
from ftflow.core.errors import FtwError

PROPOSAL = "cleaning-v1.yaml"


class FakeTTY(io.StringIO):
    """假终端：能回答 isatty，模拟交互确认。"""

    def isatty(self) -> bool:
        return True


def _audit(demo: Path) -> list[dict]:
    path = demo.parent.parent / "agent" / "audit" / f"{demo.name}.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _spec_steps(demo: Path) -> list[str]:
    spec = yaml.safe_load((demo / "project.yaml").read_text(encoding="utf-8"))
    return [str(step["id"]) for step in spec["data"]["pipeline"]]


def test_apply_updates_spec_rebuilds_and_records_audit(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """批准后：Spec 与管线文件同步、构建真的跑了、审计留全字段。"""
    assert main(["agent", "data", "demo", "--plan"]) == 0
    capsys.readouterr()
    assert main(["agent", "apply", "demo", PROPOSAL, "--yes"]) == 0
    capsys.readouterr()

    steps = _spec_steps(demo)
    assert "quality_filter" in steps
    pipeline = yaml.safe_load(
        (demo / "pipelines" / "data_pipeline.yaml").read_text(encoding="utf-8")
    )
    assert [str(step["id"]) for step in pipeline["steps"]] == steps
    assert (demo / "datasets" / "validated" / "train.jsonl").is_file()

    records = _audit(demo)
    assert len(records) == 1
    record = records[0]
    assert record["action"] == "approved"
    assert record["approved_at"]
    assert record["proposal_id"]
    assert record["command"]
    assert record["artifacts"]
    assert all(item["sha256"] for item in record["artifacts"])


def test_reject_keeps_everything_and_records_audit(demo: Path, workspace: Path) -> None:
    """用户拒绝 → 一个字节都不改，但照样记审计（AGENTS §3.5 #3）。"""
    assert main(["agent", "data", "demo", "--plan"]) == 0
    spec_before = (demo / "project.yaml").read_text(encoding="utf-8")
    pipeline_before = (demo / "pipelines" / "data_pipeline.yaml").read_text(encoding="utf-8")
    plan = apply_module.plan_apply(demo, PROPOSAL)
    result = apply_module.execute_apply(
        workspace,
        demo,
        plan,
        apply_module.ApplyOptions(stream_in=FakeTTY("n\n"), stream_out=io.StringIO()),
    )
    assert result["status"] == "rejected"
    assert (demo / "project.yaml").read_text(encoding="utf-8") == spec_before
    pipeline_path = demo / "pipelines" / "data_pipeline.yaml"
    assert pipeline_path.read_text(encoding="utf-8") == pipeline_before
    records = _audit(demo)
    assert len(records) == 1
    assert records[0]["action"] == "rejected"
    assert records[0]["approved_at"] is None


def test_apply_needs_confirmation_in_non_interactive(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """非交互环境没有确认就退 2，且不动数据。"""
    assert main(["agent", "data", "demo", "--plan"]) == 0
    spec_before = (demo / "project.yaml").read_text(encoding="utf-8")
    capsys.readouterr()
    assert main(["agent", "apply", "demo", PROPOSAL]) == 2
    assert "确认" in capsys.readouterr().out
    assert (demo / "project.yaml").read_text(encoding="utf-8") == spec_before
    assert _audit(demo) == []


def test_apply_snapshots_old_spec_and_dataset(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """覆盖前留底：旧 Spec 与旧数据集都在快照里（AGENTS §2.3）。"""
    assert main(["agent", "data", "demo", "--plan"]) == 0
    assert main(["run", "demo"]) == 0
    capsys.readouterr()
    assert main(["agent", "apply", "demo", PROPOSAL, "--yes"]) == 0
    capsys.readouterr()
    snapshot = Path(_audit(demo)[0]["snapshot"])
    assert (snapshot / "project.yaml").is_file()
    assert (snapshot / "datasets" / "validated" / "train.jsonl").is_file()


def test_snapshot_same_proposal_twice_keeps_both(demo: Path) -> None:
    """同一提案重复 apply 不覆盖旧快照：两个快照目录都在、内容各自完整（AGENTS §6.7 #6）。"""
    assert main(["agent", "data", "demo", "--plan"]) == 0
    plan = apply_module.plan_apply(demo, PROPOSAL)
    first = Path(apply_module._snapshot(demo, plan))
    second = Path(apply_module._snapshot(demo, plan))
    assert first != second
    assert first.name == plan.proposal_id
    assert second.name.startswith(f"{plan.proposal_id}-")
    assert (first / "project.yaml").is_file()
    assert (second / "project.yaml").is_file()


def test_execute_apply_fails_before_writing_when_concurrent(demo: Path, workspace: Path) -> None:
    """有 run 在跑时，apply 在动 Spec 之前就失败：project.yaml 一个字节都不变（退出码 17）。"""
    assert main(["agent", "data", "demo", "--plan"]) == 0
    job_id = jobs.next_id()
    jobs.create_job(workspace, job_id, "demo", "data.build", "x", "state/logs/x.log")
    jobs.mark_running(workspace, job_id)
    spec_before = (demo / "project.yaml").read_bytes()
    plan = apply_module.plan_apply(demo, PROPOSAL)
    with pytest.raises(FtwError) as caught:
        apply_module.execute_apply(
            workspace,
            demo,
            plan,
            apply_module.ApplyOptions(yes=True, stream_out=io.StringIO()),
        )
    assert caught.value.code == 17
    assert (demo / "project.yaml").read_bytes() == spec_before


def test_apply_unknown_proposal_fails(demo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """提案不存在 → 退 2，不猜也不替人编。"""
    capsys.readouterr()
    assert main(["agent", "apply", "demo", "nope.yaml", "--yes"]) == 2


def test_apply_rejects_step_outside_spec(
    demo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """提案里的步骤不在 Spec 白名单 → 退 2，落不进管线。"""
    proposal = demo / PROPOSAL
    proposal.parent.mkdir(parents=True, exist_ok=True)
    proposal.write_text(
        yaml.safe_dump(
            {
                "apiVersion": "ftflow.dev/v1",
                "kind": "CleaningProposal",
                "proposal_id": "0" * 16,
                "mode": "rule",
                "requires_approval": True,
                "steps": [{"id": "not_a_step", "params": {}}],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(["agent", "apply", "demo", PROPOSAL, "--yes"]) == 2
    assert _audit(demo) == []


# --- SplitProposal 全链（ADR-0018 / REQ-DATA-102~105） --------------------------


def _last_record(demo: Path) -> dict:
    return _audit(demo)[-1]


def test_split_proposal_full_chain_applies_and_audits(
    demo: Path, workspace: Path
) -> None:
    """SplitProposal：提案→确认→构建→自动审计 0 重叠通过（REQ-DATA-102）。"""
    from ftflow.agent import proposals

    assert main(["run", "demo"]) == 0  # 先有一版基线数据
    proposals.split_proposal(
        demo, strategy="random", ratios={"train": 0.8, "valid": 0.1, "test": 0.1}
    )
    plan = apply_module.plan_apply(demo, proposals.SPLIT_PROPOSAL)
    # 其余步骤保留：SplitProposal 只换 split（ADR-0018）
    assert [step["id"] for step in plan.steps] == ["inspect", "normalize", "dedupe", "split"]
    result = apply_module.execute_apply(
        workspace,
        demo,
        plan,
        apply_module.ApplyOptions(yes=True, stream_out=io.StringIO()),
    )
    assert result["status"] == "applied"
    assert result["exit_code"] == 0
    record = _last_record(demo)
    assert record["leakage"] is not None
    assert record["leakage"]["ok"] is True
    assert record["leakage"]["overlaps"] == 0
    leakage_report = json.loads((demo / "reports" / "leakage.json").read_text(encoding="utf-8"))
    assert leakage_report["ok"] is True
    meta = yaml.safe_load(
        (demo / "datasets" / "processed" / "v002" / "dataset.yaml").read_text(encoding="utf-8")
    )
    assert meta["split"]["strategy"] == "random"
    assert meta["split"]["ratios"] == {"train": 0.8, "valid": 0.1, "test": 0.1}
    assert (demo / "datasets" / "validated" / "test.jsonl").is_file()


def test_overlap_injection_fails_closed_with_code_11(
    workspace: Path, tmp_path: Path
) -> None:
    """重叠注入：同 prompt 落进 train/test → 退 11、标 failed、样例与建议入审计、快照可回退。"""
    from ftflow.agent import proposals
    from ftflow.cli.main import main as cli_main

    rows = [
        {"question": "怎么退货？", "answer": f"这是第 {index} 号答案，流程略有差异。"}
        for index in range(12)
    ]
    raw = workspace / "dup.jsonl"
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    assert cli_main(["new", "dup", "--goal", "重叠注入", "--data", str(raw)]) == 0
    dup = workspace / "projects" / "dup"
    assert cli_main(["run", "dup"]) == 0  # 基线版本（random 切分，无重叠）
    spec_before = (dup / "project.yaml").read_text(encoding="utf-8")
    pipeline_before = (dup / "pipelines" / "data_pipeline.yaml").read_text(encoding="utf-8")
    train_before = (dup / "datasets" / "validated" / "train.jsonl").read_text(encoding="utf-8")
    proposals.split_proposal(
        dup,
        strategy="stratified",
        key_field="topic",
        ratios={"train": 0.8, "valid": 0.1, "test": 0.1},
    )
    plan = apply_module.plan_apply(dup, proposals.SPLIT_PROPOSAL)
    result = apply_module.execute_apply(
        workspace, dup, plan, apply_module.ApplyOptions(yes=True, stream_out=io.StringIO())
    )
    # 同 prompt（答案不同）经 stratified 单组分段后必然跨段 → 审计必须拦下
    assert result["status"] == "failed"
    assert result["exit_code"] == 11
    # SEC-12：泄漏审计失败后自动从快照恢复 project.yaml、管线与 datasets/validated/
    assert (dup / "project.yaml").read_text(encoding="utf-8") == spec_before
    assert (dup / "pipelines" / "data_pipeline.yaml").read_text(encoding="utf-8") == pipeline_before
    train_after = (dup / "datasets" / "validated" / "train.jsonl").read_text(encoding="utf-8")
    assert train_after == train_before
    record = _last_record(dup)
    assert record["exit_code"] == 11
    assert record["leakage"]["ok"] is False
    assert record["leakage"]["overlaps"] >= 1
    assert record["leakage"]["samples"]  # 样例（prompt 截断）回填
    assert record["leakage"]["suggestions"]  # 去重/换 seed/调 ratios 建议入审计行
    # 快照可回退：旧 Spec 与旧 validated（基线版本）都在快照里，仍可读
    snapshot = Path(record["snapshot"])
    assert (snapshot / "project.yaml").is_file()
    old_validated = snapshot / "datasets" / "validated" / "test.jsonl"
    assert old_validated.is_file()
    baseline_prompts = [
        json.loads(line)["messages"][0]["content"]
        for line in old_validated.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert baseline_prompts  # 旧版本数据完整可读


def test_same_params_rerun_hits_build_cache(demo: Path, workspace: Path) -> None:
    """REQ-DATA-105：同源同 split 参数重跑 apply → 命中构建键缓存，版本与哈希不变。"""
    from ftflow.agent import proposals

    assert main(["run", "demo"]) == 0
    proposals.split_proposal(
        demo, strategy="random", ratios={"train": 0.9, "valid": 0.05, "test": 0.05}
    )
    first = apply_module.execute_apply(
        workspace,
        demo,
        apply_module.plan_apply(demo, proposals.SPLIT_PROPOSAL),
        apply_module.ApplyOptions(yes=True, stream_out=io.StringIO()),
    )
    assert first["exit_code"] == 0
    meta_path = demo / "datasets" / "processed" / "v002" / "dataset.yaml"
    first_meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    # 第二次执行（不同幂等键=两次独立确认）：构建键相同 → 缓存命中，v002 哈希不变
    second = apply_module.execute_apply(
        workspace,
        demo,
        apply_module.plan_apply(demo, proposals.SPLIT_PROPOSAL),
        apply_module.ApplyOptions(yes=True, stream_out=io.StringIO()),
    )
    assert second["exit_code"] == 0
    second_meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    assert second_meta["build_key"] == first_meta["build_key"]
    assert second_meta["hashes"] == first_meta["hashes"]
    versions = sorted(path.name for path in (demo / "datasets" / "processed").iterdir())
    assert versions == ["v001", "v002"]  # 没有产生 v003


def test_split_proposal_needs_confirmation(demo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """SplitProposal 与清洗提案同一确认流：非交互不确认退 2、不动数据。"""
    from ftflow.agent import proposals

    proposals.split_proposal(demo, strategy="random")
    spec_before = (demo / "project.yaml").read_text(encoding="utf-8")
    capsys.readouterr()
    assert main(["agent", "apply", "demo", proposals.SPLIT_PROPOSAL]) == 2
    assert (demo / "project.yaml").read_text(encoding="utf-8") == spec_before
    assert _audit(demo) == []


def test_snapshot_returns_workspace_relative_path_and_restore_rejects_symlink(
    demo: Path, workspace: Path, tmp_path: Path
) -> None:
    assert main(["agent", "data", "demo", "--plan"]) == 0
    plan = apply_module.plan_apply(demo, PROPOSAL)
    snap_ref = apply_module._snapshot(demo, plan)
    assert not Path(snap_ref).is_absolute()
    assert snap_ref.startswith("agent/snapshots/demo/")
    snap_dir = workspace / snap_ref
    assert (snap_dir / "project.yaml").is_file()

    # _restore_from_snapshot 在 rmtree 前拒绝符号链接 datasets/validated
    outside = tmp_path / "external_validated"
    outside.mkdir()
    keep = outside / "keep.txt"
    keep.write_text("KEEP", encoding="utf-8")
    validated = demo / "datasets" / "validated"
    if validated.exists():
        import shutil

        shutil.rmtree(validated)
    validated.symlink_to(outside, target_is_directory=True)

    with pytest.raises(FtwError) as caught:
        apply_module._restore_from_snapshot(demo, snap_dir)
    assert caught.value.code == 2
    assert keep.read_text(encoding="utf-8") == "KEEP"

