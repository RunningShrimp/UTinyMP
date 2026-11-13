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
