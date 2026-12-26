"""Task 3 内置教程示例测试：逐字节校验、origin 透传、失败回滚与独立校验。"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import pytest
import yaml

from ftflow.cli.main import main as cli_main
from ftflow.core import importer, tutorial, verify, workspace

EXPECTED_SHA256 = "468a83ea16b7f70970f19fb6bb14eaec8d1c5f48514357700e92b8afc107fe61"


def test_tutorial_asset_byte_equal_duplicate_origin_and_fail_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    example_path = repo_root / "examples" / "tutorial" / "raw.jsonl"
    asset_path = repo_root / "src" / "ftflow" / "core" / "assets" / "tutorial" / "raw.jsonl"

    example_bytes = example_path.read_bytes()
    asset_bytes = asset_path.read_bytes()
    assert asset_bytes == example_bytes
    assert hashlib.sha256(asset_bytes).hexdigest() == EXPECTED_SHA256

    root = tmp_path / "ws"
    workspace.init_workspace(root, "ws")

    result = tutorial.create_tutorial_project(root)
    slug = result["name"]
    assert slug == "tutorial-cs"
    assert result["display_name"] == "客服问答示例"
    assert result["origin"] == "builtin://tutorial/raw.jsonl"
    assert result["import"]["source"] == "builtin://tutorial/raw.jsonl"

    proj_dir = root / "projects" / slug
    assert (proj_dir / "reports" / "profile.json").is_file()
    lock_payload = yaml.safe_load(
        (proj_dir / "datasets" / "source" / "sources.lock").read_text(encoding="utf-8")
    )
    assert lock_payload["sources"][0]["origin"] == "builtin://tutorial/raw.jsonl"

    # 重复导入同样不泄露临时路径或 site-packages 路径。
    with tempfile.TemporaryDirectory() as tmp:
        dup_src = Path(tmp) / "raw.jsonl"
        dup_src.write_bytes(asset_bytes)
        dup_report = importer.run_import(
            proj_dir,
            dup_src,
            fmt="jsonl",
            options=importer.ImportOptions(origin="builtin://tutorial/raw.jsonl"),
        )
    assert dup_report["status"] == "duplicate"
    assert dup_report["source"] == "builtin://tutorial/raw.jsonl"

    # 第二次创建自动递增 slug。
    second = tutorial.create_tutorial_project(root)
    assert second["name"] == "tutorial-cs-2"

    # 独立生成物契约校验：G1–G6 全过且 verify --standalone 退出码 0。
    assert verify.verify_project(proj_dir) == []
    monkeypatch.chdir(root)
    assert cli_main(["verify", slug, "--standalone"]) == 0

    # 注入画像失败：projects/<slug>/ 与 agent/edits/<slug>/ 均须清理干净。
    def boom_profile(project_dir: Path) -> dict[str, object]:
        raise RuntimeError("injected profile error")

    monkeypatch.setattr(tutorial.profile, "generate_profile", boom_profile)
    with pytest.raises(RuntimeError, match="injected profile error"):
        tutorial.create_tutorial_project(root)
    assert not (root / "projects" / "tutorial-cs-3").exists()
    assert not (root / "agent" / "edits" / "tutorial-cs-3").exists()


def test_tutorial_rejects_symlinked_agent_ancestor(tmp_path: Path) -> None:
    import shutil

    from ftflow.core.errors import EXIT_CONFIG, FtwError

    root = tmp_path / "ws"
    workspace.init_workspace(root, "ws")
    external = tmp_path / "external-agent"
    external.mkdir()
    marker = external / "keep.txt"
    marker.write_text("safe", encoding="utf-8")

    shutil.rmtree(root / "agent")
    (root / "agent").symlink_to(external)

    with pytest.raises(FtwError) as exc:
        tutorial.create_tutorial_project(root)
    assert exc.value.code == EXIT_CONFIG
    assert marker.read_text(encoding="utf-8") == "safe"
    assert not (root / "projects" / "tutorial-cs").exists()
