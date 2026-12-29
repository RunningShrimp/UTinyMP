"""数据集搜索（02-data §3）：只读元数据、四维评分、勾选生成 collect.yaml。

验收面：
- workspace 来源发现：manifest.yaml + 画像（行数/许可现成）都能翻成候选卡；
- 评分四维加权与排序、unknown license → requires_confirm（#6 强确认不过滤）、
  deny 清单排除并计数；
- data.select → datasets/source/collect.yaml 沿用现有收集清单格式（license 带入），
  collect.load_manifest 能读；
- search 不落任何数据文件：跑完 search 后 datasets/ 一个字节都没变。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.agent import collect, search
from ftflow.agent.tools import run_tool
from ftflow.core.errors import FtwError

CID = "conv-20261113-100000-abcd"


def _source_dir(tmp_path: Path, name: str, rows: list[str]) -> Path:
    directory = tmp_path / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data.jsonl").write_text("".join(rows), encoding="utf-8")
    return directory


def _collect_local(project: Path, source: Path, source_id: str, license_name: str) -> None:
    """直接走 collect 的清单通路登记一个本地来源（manifest/sources.lock 落盘）。"""
    manifest = project / "datasets" / "source" / collect.INPUT_MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        yaml.safe_dump(
            {
                "sources": [
                    {"id": source_id, "type": "local", "path": str(source), "license": license_name}
                ]
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    collect.collect_sources(project, manifest)


# --- workspace 来源发现 --------------------------------------------------------


def test_workspace_search_finds_collected_sources(demo: Path, tmp_path: Path) -> None:
    """扫各工程的 manifest + 画像：许可、行数、体积都进候选卡。"""
    source = _source_dir(
        demo, "ws_src", ['{"messages": [{"role": "user", "content": "工单"}]}\n']
    )
    _collect_local(demo, source, "tickets", "MIT")

    result = run_tool(
        "data.search",
        {"query": "工单", "source": "workspace", "limit": 10},
        executors={"root": demo.parent.parent},
    )
    assert result["search_id"].startswith("candidates-")
    cards = [card for card in result["candidates"] if card["id"] == "ws-demo-tickets"]
    assert len(cards) == 1
    card = cards[0]
    assert card["license"] == "MIT"
    assert isinstance(card["rows"], int) and card["rows"] > 0  # 画像行数进卡
    assert isinstance(card["est_bytes"], int) and card["est_bytes"] > 0


def test_search_writes_candidates_yaml_and_keeps_datasets_untouched(
    demo: Path, tmp_path: Path
) -> None:
    """search 只落 agent/search/ 清单：datasets/ 目录树前后逐字节一致。"""
    source = _source_dir(
        demo, "ws_src2", ['{"messages": [{"role": "user", "content": "a"}]}\n']
    )
    _collect_local(demo, source, "alpha", "Apache-2.0")
    root = demo.parent.parent

    def datasets_snapshot() -> dict[str, bytes]:
        base = demo / "datasets"
        return {
            path.relative_to(demo).as_posix(): path.read_bytes()
            for path in sorted(base.rglob("*"))
            if path.is_file()
        }

    before = datasets_snapshot()
    result = run_tool(
        "data.search",
        {"query": "alpha", "source": "workspace"},
        executors={"root": root},
    )
    assert datasets_snapshot() == before  # 只读元数据：不落任何数据文件
    listing = yaml.safe_load(
        (root / "agent" / "search" / f"{result['search_id']}.yaml").read_text(encoding="utf-8")
    )
    assert listing["kind"] == "CandidateList"
    assert any(card["id"] == "ws-demo-alpha" for card in listing["candidates"])


def test_local_search_resolves_path_and_size(workspace: Path, tmp_path: Path) -> None:
    """local 层：查询串即路径，体积本地可算；不存在的路径给空表不猜。"""
    data = tmp_path / "upload.jsonl"
    data.write_text('{"question": "q", "answer": "a"}\n', encoding="utf-8")
    result = run_tool(
        "data.search",
        {"query": str(data), "source": "local"},
        executors={"root": workspace},
    )
    assert len(result["candidates"]) == 1
    assert result["candidates"][0]["est_bytes"] == data.stat().st_size
    missing = run_tool(
        "data.search",
        {"query": str(tmp_path / "nope.jsonl"), "source": "local"},
        executors={"root": workspace},
    )
    assert missing["candidates"] == []


# --- 评分与许可证口径（#6 强确认 / deny 排除） ----------------------------------


def test_scoring_weights_and_ordering() -> None:
    """四维加权：任务匹配与许可证高的候选排在前面，总分=加权值。"""
    tokens = search._query_tokens("工单 分类")
    good, score_good, _ = search.score_candidate(
        tokens,
        {
            "id": "a",
            "name": "工单分类数据集",
            "license": "MIT",
            "rows": 10000,
            "downloads": 5000,
            "updated_at": "2026-11-01",
        },
    )
    bad, score_bad, _ = search.score_candidate(
        tokens,
        {"id": "b", "name": "weather", "license": "MIT", "rows": None},
    )
    assert score_good > score_bad
    assert good["scores"]["task"] == 1.0
    assert good["scores"]["license"] == 1.0
    assert good["scores"]["scale"] == 1.0
    assert good["score"] == round(
        search.WEIGHT_TASK * 1.0
        + search.WEIGHT_LICENSE * 1.0
        + search.WEIGHT_SCALE * 1.0
        + search.WEIGHT_QUALITY * good["scores"]["quality"],
        3,
    )
    assert bad["scores"]["task"] == 0.0


def test_unknown_license_requires_confirm_not_filtered(workspace: Path) -> None:
    """开放问题 #6：unknown → requires_confirm=True，候选保留不过滤。"""
    resolver = lambda query, _limit: [  # noqa: E731  测试注入的假 ModelScope 检索
        {
            "id": "ms-x",
            "name": "org/tickets",
            "source": "modelscope",
            "collect_type": "modelscope",
            "collect_id": "org_tickets",
            "dataset_id": "org/tickets",
            "license": "unknown",
            "est_bytes": None,
            "rows": None,
        }
    ]
    result = search.search(
        workspace,
        query="tickets",
        source="modelscope",
        limit=5,
        modelscope_resolver=resolver,
    )
    card = result["candidates"][0]
    assert card["requires_confirm"] is True
    assert card["license"] == "unknown"


def test_deny_license_excluded_and_counted(workspace: Path) -> None:
    """deny 清单直接排除并计数；显式 allow 清单外的已知许可低分保留。"""
    resolver = lambda query, _limit: [  # noqa: E731
        {
            "id": "ms-nc",
            "name": "org/nc",
            "source": "modelscope",
            "collect_type": "modelscope",
            "collect_id": "org_nc",
            "dataset_id": "org/nc",
            "license": "CC-BY-NC-4.0",
            "est_bytes": None,
            "rows": None,
        },
        {
            "id": "ms-ok",
            "name": "org/ok",
            "source": "modelscope",
            "collect_type": "modelscope",
            "collect_id": "org_ok",
            "dataset_id": "org/ok",
            "license": "CC-BY-4.0",
            "est_bytes": None,
            "rows": None,
        },
    ]
    result = search.search(
        workspace,
        query="data",
        source="modelscope",
        limit=5,
        license_allow=["mit", "cc-by-4.0"],
        modelscope_resolver=resolver,
    )
    ids = [card["id"] for card in result["candidates"]]
    assert "ms-nc" not in ids
    assert result["excluded_deny"] == ["ms-nc"]
    assert "ms-ok" in ids


def test_huggingface_layer_is_interface_only(workspace: Path) -> None:
    """modelscope 检索的清单仍附带 HuggingFace 提示，且不再误标为未接入。"""
    result = search.search(
        workspace,
        query="x",
        source="modelscope",
        limit=1,
        modelscope_resolver=lambda q, _limit: [],
    )
    assert any("HuggingFace" in note for note in result["notes"])
    assert all("未接入" not in note for note in result["notes"])


# --- 勾选 → collect.yaml（现有收集清单格式） ------------------------------------


def test_select_generates_collect_manifest_with_license(demo: Path, tmp_path: Path) -> None:
    """勾选后写 datasets/source/collect.yaml：license 从卡片带入，load_manifest 可读。"""
    source = _source_dir(demo, "ws_src3", ['{"messages": [{"role": "user", "content": "b"}]}\n']
    )
    _collect_local(demo, source, "beta", "MIT")
    root = demo.parent.parent
    found = run_tool(
        "data.search",
        {"query": "beta", "source": "workspace"},
        executors={"root": root},
    )
    result = run_tool(
        "data.select",
        {"search_id": found["search_id"], "candidate_ids": ["ws-demo-beta"], "project": "demo"},
        executors={"root": root},
    )
    assert result["requires_approval"] is False
    assert result["total_est_bytes"] and result["total_est_bytes"] > 0

    manifest_path = demo / "datasets" / "source" / collect.INPUT_MANIFEST
    specs = collect.load_manifest(manifest_path)  # 现有清单格式：collect 直接能读
    assert len(specs) == 1
    assert specs[0].license == "MIT"
    assert specs[0].type == "local"
    # 勾选留审计（02-data §5：可逆写自动 + 审计）
    audit_lines = (
        (root / "agent" / "audit" / "demo.jsonl").read_text(encoding="utf-8").splitlines()
    )
    actions = [json.loads(line)["action"] for line in audit_lines if line.strip()]
    assert "select" in actions


def test_select_unknown_size_flags_approval(workspace: Path) -> None:
    """体积未知的候选：advisory 标 requires_approval + 理由（真拦截在 collect）。"""
    found = search.search(
        workspace,
        query="x",
        source="modelscope",
        limit=5,
        modelscope_resolver=lambda q, _limit: [
            {
                "id": "ms-y",
                "name": "org/y",
                "source": "modelscope",
                "collect_type": "modelscope",
                "collect_id": "org_y",
                "dataset_id": "org/y",
                "license": "unknown",
                "est_bytes": None,
                "rows": None,
            }
        ],
    )
    # select 需要真实工程：造一个最小工程目录（有 datasets/source 即可写清单）
    project = workspace / "projects" / "solo"
    (project / "datasets" / "source").mkdir(parents=True)
    (project / "project.yaml").write_text("metadata: {name: solo}\n", encoding="utf-8")
    outcome = search.select_candidates(workspace, project, found["search_id"], ["ms-y"])
    assert outcome["requires_approval"] is True
    assert "体积未知" in str(outcome["reason"])
    assert outcome["total_est_bytes"] is None


def test_select_rejects_unknown_candidate(workspace: Path) -> None:
    """勾选清单里没有的候选 → 报配置错误，不静默生成清单。"""
    found = search.search(workspace, query="x", source="workspace", limit=5)
    project = workspace / "projects" / "solo2"
    (project / "datasets" / "source").mkdir(parents=True)
    with pytest.raises(FtwError) as caught:
        search.select_candidates(workspace, project, found["search_id"], ["not-in-list"])
    assert caught.value.code == 2
    assert "不在清单" in caught.value.message


# --- M2-B Task 3：hf 检索、归一化 LICENSE_DENY 与 list SPDX 往返 -----------------


def test_search_hf_uses_adapter_and_excludes_normalized_and_list_deny(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    import httpx

    from ftflow.agent import dataset_hub
    from ftflow.core import model_pull

    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    monkeypatch.setattr(model_pull.socket, "getaddrinfo", lambda *_a, **_kw: addr)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"id": "org/list-deny", "cardData": {"license": ["mit", "cc-by-nc-4.0"]}},
                {"id": "org/norm-deny", "cardData": {"license": "CC BY-NC 4.0"}},
                {"id": "org/gpl-deny", "cardData": {"license": "gplv3"}},
                {"id": "org/comp-deny", "cardData": {"license": "(Apache-2.0 OR GPL-3.0)"}},
                {"id": "org/ok", "cardData": {"license": "MIT"}},
            ],
        )

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(handler)
    try:
        result = search.search(workspace, query="org", source="hf", limit=10)
    finally:
        dataset_hub.HTTP_TRANSPORT = None
    assert "hf" in search.SEARCH_SOURCES
    assert "huggingface" not in search.SEARCH_SOURCES
    ids = [card["id"] for card in result["candidates"]]
    assert ids == ["hf-org_ok"]
    assert set(result["excluded_deny"]) == {
        "hf-org_list_deny",
        "hf-org_norm_deny",
        "hf-org_gpl_deny",
        "hf-org_comp_deny",
    }
    assert result["notes"] == []

    with pytest.raises(FtwError) as err:
        search.search(workspace, query="x", source="huggingface")
    assert err.value.code == 2


def test_score_candidate_handles_raw_list_license_without_str_coercion() -> None:
    tokens = search._query_tokens("qa")
    card_ok, _, confirm_ok = search.score_candidate(
        tokens, {"id": "a", "name": "qa", "license": ["MIT", "Apache-2.0"]}
    )
    assert card_ok["scores"]["license"] == 1.0
    assert confirm_ok is False

    card_deny, _, _ = search.score_candidate(
        tokens, {"id": "b", "name": "qa", "license": ["mit", "cc-by-nc-4.0"]}
    )
    assert card_deny["scores"]["license"] == 0.0

    card_partial, _, _ = search.score_candidate(
        tokens,
        {"id": "c", "name": "qa", "license": ["mit", "apache-2.0"]},
        license_allow=["mit"],
    )
    assert card_partial["scores"]["license"] == 0.3


def test_collect_entry_formats_list_license_and_preserves_deny_roundtrip() -> None:
    entry = search._collect_entry(
        {
            "id": "ms-x",
            "collect_id": "x",
            "collect_type": "modelscope",
            "dataset_id": "org/x",
            "license": ["mit", "cc-by-nc-4.0"],
        }
    )
    assert entry["license"] == "mit, cc-by-nc-4.0"
    assert "[" not in entry["license"]
    denied, matches = search.is_denied_license(entry["license"])
    assert denied is True
    assert "cc-by-nc-4.0" in matches

    empty_entry = search._collect_entry(
        {"id": "ms-e", "collect_id": "e", "collect_type": "modelscope", "license": []}
    )
    assert empty_entry["license"] == search.LICENSE_UNKNOWN


def test_data_search_params_accepts_hf_and_rejects_huggingface() -> None:
    from pydantic import ValidationError

    from ftflow.agent.tools import DataSearchParams

    parsed = DataSearchParams(query="qa", source="hf")
    assert parsed.source == "hf"
    with pytest.raises(ValidationError):
        DataSearchParams(query="qa", source="huggingface")  # type: ignore[arg-type]


def test_search_reexports_dataset_hub_license_symbols() -> None:
    from ftflow.agent import dataset_hub

    assert search.LICENSE_UNKNOWN == dataset_hub.LICENSE_UNKNOWN
    assert search.LICENSE_ALLOW is dataset_hub.LICENSE_ALLOW
    assert search.LICENSE_DENY is dataset_hub.LICENSE_DENY
    assert search.normalize_license is dataset_hub.normalize_license
    assert search.is_denied_license is dataset_hub.is_denied_license


@pytest.mark.parametrize(
    ("raw_license", "license_allow", "expected_score"),
    [
        ("MIT AND unknown", None, 1.0),
        (["unknown", "mit"], None, 1.0),
        (["unknown", "custom-lic"], None, 0.6),
        (["unknown", "mit"], ["apache-2.0"], 0.3),
    ],
)
def test_score_license_preserves_confirm_when_unknown_cooccurs(
    raw_license: Any, license_allow: list[str] | None, expected_score: float
) -> None:
    score, requires_confirm = search._score_license(raw_license, license_allow)
    assert score == expected_score
    assert requires_confirm is True


def test_score_license_still_denies_when_unknown_cooccurs_with_deny() -> None:
    score, requires_confirm = search._score_license(["unknown", "cc-by-nc-4.0"], None)
    assert score == 0.0
    assert requires_confirm is False


def test_search_workspace_formats_list_and_empty_license(demo: Path) -> None:
    source = _source_dir(
        demo, "ws_list_lic", ['{"messages": [{"role": "user", "content": "x"}]}\n']
    )
    _collect_local(demo, source, "combo", "MIT")
    manifest = demo / "datasets" / "source" / "manifest.yaml"
    payload = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    payload["sources"][0]["license"] = ["MIT", "Apache-2.0"]
    payload["sources"].append(
        {"id": "empty_lic", "path": payload["sources"][0]["path"], "license": [], "bytes": 10}
    )
    manifest.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), "utf-8")
    cards = {card["id"]: card for card in search.search_workspace(demo.parent.parent)}
    assert cards["ws-demo-combo"]["license"] == "MIT, Apache-2.0"
    assert cards["ws-demo-empty_lic"]["license"] == "unknown"
