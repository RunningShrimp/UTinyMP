"""Playground 反馈回流单测与 API 契约测试（POST /api/projects/{name}/data/samples）。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ftflow.api.app import create_app
from ftflow.core import data_workbench, importer, jobs, locks, runner
from ftflow.core.errors import EXIT_CONCURRENT, EXIT_CONFIG, EXIT_PARSE, FtwError
from ftflow.core.workspace import init_workspace, new_project


def _client(root: Path) -> TestClient:
    return TestClient(create_app(root))


def _chat_messages(
    user: str, assistant: str = "好的，已为您记录。", system: str | None = None
) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if system is not None:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    msgs.append({"role": "assistant", "content": assistant})
    return msgs


def _setup_project(tmp_path: Path, rows: list[dict[str, Any]] | None = None) -> tuple[Path, Path]:
    init_workspace(tmp_path, "ws")
    project_dir = new_project(tmp_path, "demo", "客服售后", None)
    if rows is not None:
        raw_path = project_dir / "datasets" / "source" / "raw.jsonl"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    return tmp_path, project_dir


def _audit_lines(root: Path, name: str) -> list[dict[str, Any]]:
    path = root / "agent" / "audit" / f"{name}.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _start_job(root: Path, job_id: str, kind: str) -> jobs.Job:
    job = jobs.create_job(root, job_id, "demo", kind, kind, f"state/logs/{job_id}.log")
    jobs.mark_running(root, job.id)
    return job


def test_append_missing_and_existing_raw_creates_snapshot_audit_and_preserves_test(
    tmp_path: Path,
) -> None:
    """raw.jsonl 缺失时首条可追加（无快照），再次追加生成不可变快照、写审计且不碰 test.jsonl。"""
    root, project_dir = _setup_project(tmp_path, rows=None)
    raw_path = project_dir / "datasets" / "source" / "raw.jsonl"
    assert not raw_path.exists()

    test_path = project_dir / "datasets" / "validated" / "test.jsonl"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_test = (
        json.dumps({"messages": _chat_messages("冻结评测问题", "标准答案")}, ensure_ascii=False)
        + "  \n"
    ).encode("utf-8")
    test_path.write_bytes(frozen_test)
    test_sha = hashlib.sha256(frozen_test).hexdigest()

    first_msgs = _chat_messages("如何申请退款？", "请在订单详情页点击退款。", system="你是客服助手")
    first = data_workbench.append_sample(
        root,
        "demo",
        data_workbench.SampleAppend(messages=first_msgs, source_tag="playground"),
    )
    assert first["ok"] is True
    assert first["row_index"] == 1
    assert first["rows"] == 1
    assert first["snapshot"] is None
    assert first["rebuilt"] is False
    assert first["rebuild_error"] is None
    assert first["leakage"] is None
    assert first["source_tag"] == "playground"
    assert first["readiness"]["rows"] == 1
    assert first["audit_ref"] == "agent/audit/demo.jsonl"
    assert json.loads(raw_path.read_text(encoding="utf-8").strip()) == {"messages": first_msgs}

    first_audit = _audit_lines(root, "demo")[-1]
    assert first_audit["action"] == "data.append_sample"
    assert first_audit["source_tag"] == "playground"
    assert first_audit["row_index"] == 1
    assert first_audit["snapshot"] is None

    second_msgs = _chat_messages("电子发票怎么开？", "请在个人中心-我的发票申请。")
    second = data_workbench.append_sample(
        root,
        "demo",
        data_workbench.SampleAppend(messages=second_msgs, actor="api", source_tag="trace"),
    )
    assert second["ok"] is True
    assert second["row_index"] == 2
    assert second["rows"] == 2
    assert second["snapshot"] == "datasets/source/v001/raw.jsonl"
    assert second["source_tag"] == "trace"

    snap_file = project_dir / "datasets" / "source" / "v001" / "raw.jsonl"
    assert snap_file.is_file()
    assert json.loads(snap_file.read_text(encoding="utf-8").strip()) == {"messages": first_msgs}

    raw_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    assert raw_rows == [{"messages": first_msgs}, {"messages": second_msgs}]

    second_audit = _audit_lines(root, "demo")[-1]
    assert second_audit["action"] == "data.append_sample"
    assert second_audit["actor"] == "api"
    assert second_audit["source_tag"] == "trace"
    assert second_audit["row_index"] == 2
    assert second_audit["snapshot"] == "datasets/source/v001/raw.jsonl"

    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == test_sha
    lock_entries = importer.read_sources_lock(project_dir)
    assert any(item["id"] == "raw" and item["rows"] == 2 for item in lock_entries)


def test_append_concurrency_serve_allowed_only_without_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """serve 活跃时允许 rebuild=False、拒 rebuild=True；train.run 活跃时均退 17/409。"""
    rows = [
        {"messages": _chat_messages(f"独立的客服咨询问题编号 {i:02d}，请问办理步骤")}
        for i in range(6)
    ]
    root, project_dir = _setup_project(tmp_path, rows)
    client = _client(root)
    url = "/api/projects/demo/data/samples"

    serve_job = _start_job(root, "job-serve-1", runner.KIND_SERVE)

    # rebuild=False 在 serve.http 活跃时放行。
    allowed = client.post(
        url,
        headers={"Idempotency-Key": "pg-serve-ok"},
        json={"messages": _chat_messages("Playground 追问", "已收到反馈。"), "rebuild": False},
    )
    assert allowed.status_code == 201
    assert allowed.json()["row_index"] == 7
    assert allowed.json()["rows"] == 7
    assert allowed.json()["rebuilt"] is False

    # rebuild=True 在 serve.http 活跃时必须拦截（409 / EXIT_CONCURRENT）。
    blocked_rebuild = client.post(
        url,
        headers={"Idempotency-Key": "pg-serve-rebuild"},
        json={"messages": _chat_messages("试图重建", "应被拒。"), "rebuild": True},
    )
    assert blocked_rebuild.status_code == 409
    assert blocked_rebuild.json()["code"] == EXIT_CONCURRENT

    # 切到 train.run 活跃时，即使 rebuild=False 也必须拦截（409 / EXIT_CONCURRENT）并释放幂等键。
    jobs.mark_finished(root, serve_job.id, 0)
    train_job = _start_job(root, "job-train-1", "train.run")

    blocked_train = client.post(
        url,
        headers={"Idempotency-Key": "pg-train-block"},
        json={"messages": _chat_messages("训练中追加", "应被拒。"), "rebuild": False},
    )
    assert blocked_train.status_code == 409
    assert blocked_train.json()["code"] == EXIT_CONCURRENT

    # 结束后复用同一键 + rebuild=True 应先释放 dual flock 再成功重建。
    jobs.mark_finished(root, train_job.id, 0)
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
        with locks.acquire(exec_root, (runner.project_lock(name), f"edit:{name}")):
            lock_free_observed.append(True)
        return real_execute(exec_root, proj_dir, name, kind, command, argv, options=options)

    monkeypatch.setattr(runner, "execute", spy_execute)
    rebuilt = client.post(
        url,
        headers={"Idempotency-Key": "pg-train-block"},
        json={"messages": _chat_messages("空闲后追加并重建", "完成重建。"), "rebuild": True},
    )
    assert rebuilt.status_code == 201
    rebuilt_body = rebuilt.json()
    assert rebuilt_body["row_index"] == 8
    assert rebuilt_body["rows"] == 8
    assert rebuilt_body["rebuilt"] is True
    assert rebuilt_body["rebuild_error"] is None
    assert rebuilt_body["leakage"] is not None
    assert lock_free_observed == [True]
    assert (project_dir / "reports" / "leakage.json").is_file()


def test_append_validation_rejections_and_symlink_guard(tmp_path: Path) -> None:
    """拒绝缺 user/assistant、非法 role/tag、空白/空字节、超限、extra 与悬空软链。"""
    root, project_dir = _setup_project(tmp_path, rows=[])
    client = _client(root)
    url = "/api/projects/demo/data/samples"

    # 核心层校验
    core_bad_cases: list[data_workbench.SampleAppend] = [
        data_workbench.SampleAppend(
            messages=[{"role": "user", "content": "只有提问"}],
        ),
        data_workbench.SampleAppend(
            messages=[{"role": "assistant", "content": "只有回答"}],
        ),
        data_workbench.SampleAppend(
            messages=[
                {"role": "tool", "content": "非法角色"},
                {"role": "user", "content": "问"},
                {"role": "assistant", "content": "答"},
            ],
        ),
        data_workbench.SampleAppend(
            messages=[
                {"role": "user", "content": "   "},
                {"role": "assistant", "content": "答"},
            ],
        ),
        data_workbench.SampleAppend(
            messages=[
                {"role": "user", "content": "bad\x00byte"},
                {"role": "assistant", "content": "答"},
            ],
        ),
        data_workbench.SampleAppend(
            messages=_chat_messages("问", "答"),
            source_tag="unknown",
        ),
        data_workbench.SampleAppend(
            messages=_chat_messages("问", "答"),
            source_tag=["unhashable"],  # type: ignore[arg-type]
        ),
        data_workbench.SampleAppend(
            messages=[{"role": "user", "content": f"q{i}"} for i in range(64)]
            + [{"role": "assistant", "content": "a"}],
        ),
    ]
    for sample in core_bad_cases:
        with pytest.raises(FtwError) as caught:
            data_workbench.append_sample(root, "demo", sample)
        assert caught.value.code == EXIT_PARSE, sample

    # HTTP 层校验（缺键 400、不存在工程 404、各非法载荷 422）
    assert client.post(url, json={"messages": _chat_messages("问", "答")}).status_code == 400
    assert (
        client.post(
            "/api/projects/nope/data/samples",
            headers={"Idempotency-Key": "pg-nope"},
            json={"messages": _chat_messages("问", "答")},
        ).status_code
        == 404
    )

    http_bad_payloads: list[dict[str, Any]] = [
        {"messages": [{"role": "user", "content": "缺 assistant"}]},
        {"messages": [{"role": "assistant", "content": "缺 user"}]},
        {
            "messages": [
                {"role": "tool", "content": "bad"},
                {"role": "user", "content": "问"},
                {"role": "assistant", "content": "答"},
            ]
        },
        {"messages": [{"role": "user", "content": "   "}, {"role": "assistant", "content": "答"}]},
        {"messages": []},
        {
            "messages": [
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
                for i in range(65)
            ]
        },
        {"messages": _chat_messages("问", "答"), "source_tag": "invalid"},
        {"messages": _chat_messages("问", "答"), "extra_field": 1},
        {
            "messages": [
                {"role": "user", "content": "问", "extra": "nope"},
                {"role": "assistant", "content": "答"},
            ]
        },
    ]
    for idx, body in enumerate(http_bad_payloads):
        resp = client.post(url, headers={"Idempotency-Key": f"pg-bad-{idx}"}, json=body)
        assert resp.status_code == 422, body

    # 业务 422 后释放幂等键，复用同一键可成功提交。
    retry_ok = client.post(
        url,
        headers={"Idempotency-Key": "pg-bad-0"},
        json={"messages": _chat_messages("修复后提问", "修复后回答")},
    )
    assert retry_ok.status_code == 201
    assert retry_ok.json()["row_index"] == 1

    # 悬空软链 raw.jsonl 必须在读取前被拒绝（EXIT_CONFIG）。
    raw_path = project_dir / "datasets" / "source" / "raw.jsonl"
    raw_path.unlink()
    raw_path.symlink_to(tmp_path / "missing-target.jsonl")
    with pytest.raises(FtwError) as caught_sym:
        data_workbench.append_sample(
            root,
            "demo",
            data_workbench.SampleAppend(messages=_chat_messages("软链测试", "应被拒")),
        )
    assert caught_sym.value.code == EXIT_CONFIG


def test_append_api_idempotency_replay_returns_cached_without_duplicate_row(
    tmp_path: Path,
) -> None:
    """POST /data/samples 同 Idempotency-Key 重放返回 200 + replayed=True 且不追加重复行。"""
    root, project_dir = _setup_project(tmp_path, rows=[{"messages": _chat_messages("初始", "答")}])
    client = _client(root)
    url = "/api/projects/demo/data/samples"
    payload = {
        "messages": _chat_messages("回流样本问题", "回流样本优质回答", system="你是客服助手"),
        "rebuild": False,
        "source_tag": "manual",
    }
    headers = {"Idempotency-Key": "pg-replay-1"}

    first = client.post(url, headers=headers, json=payload)
    assert first.status_code == 201
    body = first.json()
    assert body["ok"] is True
    assert body["row_index"] == 2
    assert body["rows"] == 2
    assert body["snapshot"] == "datasets/source/v001/raw.jsonl"
    assert body["rebuilt"] is False
    assert body["rebuild_error"] is None
    assert body["leakage"] is None
    assert body["profile_warning"] is None
    assert body["source_tag"] == "manual"
    assert body["audit_ref"] == "agent/audit/demo.jsonl"
    assert body["replayed"] is False
    assert str(root) not in json.dumps(body, ensure_ascii=False)

    replay = client.post(url, headers=headers, json=payload)
    assert replay.status_code == 200
    replayed = replay.json()
    assert replayed["replayed"] is True
    assert replayed["row_index"] == body["row_index"]
    assert replayed["rows"] == body["rows"]
    assert replayed["snapshot"] == body["snapshot"]
    assert replayed["audit_ref"] == body["audit_ref"]

    raw_path = project_dir / "datasets" / "source" / "raw.jsonl"
    raw_lines = [line for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_lines) == 2
    assert len(_audit_lines(root, "demo")) == 1


def test_real_os_flock_matrix_with_live_serve_and_exclusive_train(tmp_path: Path) -> None:
    """真实 OS flock 矩阵：live serve 放行 rebuild=False，拦截 rebuild=True 与第二台 serve。"""
    root, _ = _setup_project(tmp_path, rows=[{"messages": _chat_messages("初始", "答")}])
    serve_locks = runner.lock_resources(runner.KIND_SERVE, "demo", "none")
    assert f"{locks.SHARED_PREFIX}{runner.project_lock('demo')}" in serve_locks
    assert "serve-demo" in serve_locks

    with locks.acquire(root, serve_locks):
        res = data_workbench.append_sample(
            root,
            "demo",
            data_workbench.SampleAppend(
                messages=_chat_messages("live serve 回流", "已写入"),
                rebuild=False,
            ),
        )
        assert res["ok"] is True
        assert res["row_index"] == 2

        with pytest.raises(FtwError) as caught_rebuild:
            data_workbench.append_sample(
                root,
                "demo",
                data_workbench.SampleAppend(
                    messages=_chat_messages("试图重建", "应被拒"),
                    rebuild=True,
                ),
            )
        assert caught_rebuild.value.code == EXIT_CONCURRENT

        with pytest.raises(FtwError) as caught_second_serve:
            with locks.acquire(root, serve_locks):
                pytest.fail("第二台 serve.http 不应拿到 serve-demo 锁")
        assert caught_second_serve.value.code == EXIT_CONCURRENT

    with locks.acquire(root, (runner.project_lock("demo"),)):
        with pytest.raises(FtwError) as caught_train:
            data_workbench.append_sample(
                root,
                "demo",
                data_workbench.SampleAppend(
                    messages=_chat_messages("独占锁中追加", "应被拒"),
                    rebuild=False,
                ),
            )
        assert caught_train.value.code == EXIT_CONCURRENT


def test_append_content_length_boundary_and_idempotency_purge(tmp_path: Path) -> None:
    """content 超 8192 字符退 EXIT_PARSE/422；清理工程时精确删除 data:append:{name}。"""
    root, _ = _setup_project(tmp_path, rows=[])
    client = _client(root)
    url = "/api/projects/demo/data/samples"
    max_len = data_workbench.MAX_MESSAGE_CONTENT_CHARS
    oversize_msgs = _chat_messages("x" * (max_len + 1), "答")

    with pytest.raises(FtwError) as caught:
        sample_bad = data_workbench.SampleAppend(messages=oversize_msgs)
        data_workbench.append_sample(root, "demo", sample_bad)
    assert caught.value.code == EXIT_PARSE

    too_long = client.post(
        url, headers={"Idempotency-Key": "pg-too-long"}, json={"messages": oversize_msgs}
    )
    assert too_long.status_code == 422

    exact = client.post(
        url,
        headers={"Idempotency-Key": "pg-exact"},
        json={"messages": _chat_messages("y" * max_len, "答")},
    )
    assert exact.status_code == 201
    assert exact.json()["row_index"] == 1
    assert exact.json()["replayed"] is False

    # 验证 clear_project_idempotency 精确清理 data:append:demo，不误伤其他工程。
    assert jobs.idempotency_claim(root, "data:append:demo-other", "keep-key")
    cleared = jobs.clear_project_idempotency(root, "demo")
    assert cleared >= 1
    found_demo, _ = jobs.idempotency_lookup(root, "data:append:demo", "pg-exact")
    found_other, _ = jobs.idempotency_lookup(root, "data:append:demo-other", "keep-key")
    assert found_demo is False
    assert found_other is True
