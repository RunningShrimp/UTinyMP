"""Workspace 与工程生成：名字校验、路径穿越拦截、init 拒绝重入、无半成品工程。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import ftflow
from ftflow.cli.main import main
from ftflow.core import jobs, paths, workspace
from ftflow.core.errors import FtwError
from ftflow.core.spec import Metadata
from ftflow.core.workspace import init_workspace, new_project, validate_project_name

VALID_NAMES = ("demo", "a1", "a-b", "customer-service", "x" * 39)
INVALID_NAMES = ("", "D", "Demo", "1demo", "d", "x" * 40, "de mo", "demo!", "../x", "demo/x", "..")


def git(project: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=project, capture_output=True, text=True, check=True
    )
    return completed.stdout


def spec_accepts(name: str) -> bool:
    """Canonical Spec 是否接受这个名字（Metadata.name 的规则）。"""
    try:
        Metadata(name=name)
    except ValidationError:
        return False
    return True


def validator_accepts(name: str) -> bool:
    try:
        validate_project_name(name)
    except FtwError:
        return False
    return True


def test_project_name_rule_matches_spec() -> None:
    """本地名字规则必须与 Canonical Spec 的 Metadata.name 一致（防止两处规则漂移）。"""
    for name in VALID_NAMES + INVALID_NAMES:
        assert validator_accepts(name) is spec_accepts(name), name


def test_new_project_rejects_path_traversal(tmp_path: Path) -> None:
    """穿越名字必须被拒，且 workspace 外不留下任何东西。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    with pytest.raises(FtwError) as caught:
        new_project(root, "../../escaped", "越权目标", None)
    assert caught.value.code == 2
    assert not (tmp_path / "escaped").exists()
    assert not (root.parent / "escaped").exists()
    assert not list(root.rglob("escaped"))


def test_new_project_rejects_dotdot(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    with pytest.raises(FtwError) as caught:
        new_project(root, "..", "越权目标", None)
    assert caught.value.code == 2
    assert list((root / "projects").iterdir()) == []


def test_new_project_rejects_invalid_name(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    with pytest.raises(FtwError) as caught:
        new_project(root, "Demo", "大写名", None)
    assert caught.value.code == 2
    assert not (root / "projects" / "Demo").exists()


def test_new_project_refuses_existing(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    new_project(root, "demo", "客服售后", None)
    with pytest.raises(FtwError) as caught:
        new_project(root, "demo", "客服售后", None)
    assert "已存在" in caught.value.message


def test_new_project_leaves_no_half_built_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """生成中途失败要清干净：正式路径不存在，也不留临时目录。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("模板渲染失败")

    monkeypatch.setattr(workspace, "generate_files", boom)
    with pytest.raises(RuntimeError):
        new_project(root, "demo", "客服售后", None)
    assert not (root / "projects" / "demo").exists()
    assert not [p for p in (root / "projects").iterdir() if p.name.startswith(".tmp-")]


def test_new_project_has_first_commit(tmp_path: Path) -> None:
    """R12：生成即 git init 并有首个 commit，且只含文本文件。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    assert (project / ".git").is_dir()
    listed = git(project, "show", "--name-only", "--pretty=format:", "HEAD").split()
    assert "project.yaml" in listed
    assert ".gitignore" in listed
    assert "README.md" in listed
    assert "serve/app.py" in listed
    assert "pipelines/data_pipeline.yaml" in listed
    assert not [name for name in listed if name.startswith(("datasets/", "artifacts/"))]


def test_generated_scripts_resolve_exp_adapter(tmp_path: Path) -> None:
    """serve/eval 生成物要能自己解析 artifacts/adapters/exp-NNN（per-exp 布局，§6.7 #3）。

    adapter 落在 exp-NNN 子目录后，写死父目录的生成物在独立运行（G2/G5）时会
    拿父目录去加载，报「找不到 adapter_config.json」。这里只断言解析逻辑存在
    且语法合法（compile 不触发 import，torch 不在本机测试环境装）。
    """
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    for name in ("serve/app.py", "eval.py"):
        source = (project / name).read_text(encoding="utf-8")
        assert "def newest_adapter(" in source, name
        compile(source, name, "exec")


def test_init_refuses_existing_workspace(tmp_path: Path) -> None:
    """PRD US-WS-001：已有 workspace 再 init 要拒绝并提示 --force。"""
    init_workspace(tmp_path, "ws")
    with pytest.raises(FtwError) as caught:
        init_workspace(tmp_path, "ws")
    assert caught.value.code == 2
    assert caught.value.hint is not None and "--force" in caught.value.hint


def test_init_force_refreshes_without_deleting_projects(tmp_path: Path) -> None:
    init_workspace(tmp_path, "ws")
    project = new_project(tmp_path, "demo", "客服售后", None)
    _, created = init_workspace(tmp_path, "ws", force=True)
    assert (tmp_path / "ftflow.yaml").is_file()
    assert project.is_dir()
    assert created


def test_init_creates_prd_directories(tmp_path: Path) -> None:
    init_workspace(tmp_path, "ws")
    for rel in ("projects", "cache", "registry"):
        assert (tmp_path / rel).is_dir()


def test_list_projects_skips_temp_dirs(tmp_path: Path) -> None:
    init_workspace(tmp_path, "ws")
    new_project(tmp_path, "demo", "客服售后", None)
    (tmp_path / "projects" / ".tmp-demo-999").mkdir()
    names = [row["name"] for row in workspace.list_projects(tmp_path)]
    assert names == ["demo"]


def test_git_failure_reason_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git 不可用时不阻断生成，但要把失败原因写进提示文件。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    real_run = subprocess.run

    def fake_run(cmd: object, *args: object, **kwargs: object) -> object:
        if isinstance(cmd, list) and cmd and cmd[0] == "git":
            raise OSError("No such file or directory: 'git'")
        return real_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(workspace.subprocess, "run", fake_run)
    project = new_project(root, "demo", "客服售后", None)
    note = project / "GIT-SETUP-FAILED.txt"
    assert note.is_file()
    body = note.read_text(encoding="utf-8")
    assert "失败" in body
    assert "git" in body


def test_pre_commit_install_failure_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """钩子装不上不阻断生成，但要把原因写进提示文件。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    monkeypatch.setattr(workspace, "TEMPLATE_PRE_COMMIT", tmp_path / "missing-hook")

    project = new_project(root, "demo", "客服售后", None)

    note = project / "GIT-SETUP-FAILED.txt"
    assert note.is_file()
    assert "pre-commit" in note.read_text(encoding="utf-8")


def test_project_stage_follows_real_artifacts(tmp_path: Path) -> None:
    """阶段按目录里实际有什么推：骨架 → 数据 → 训练 → 评测；Spec 坏了是 invalid。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    assert workspace.project_stage(project, valid=True) == workspace.STAGE_EMPTY
    (project / "datasets" / "source" / "raw.jsonl").write_text("{}\n", encoding="utf-8")
    assert workspace.project_stage(project, valid=True) == workspace.STAGE_DATA
    (project / "artifacts" / "adapters" / "exp-001").mkdir(parents=True)
    assert workspace.project_stage(project, valid=True) == workspace.STAGE_TRAINED
    (project / "reports" / "evaluation.json").write_text("{}", encoding="utf-8")
    assert workspace.project_stage(project, valid=True) == workspace.STAGE_EVALUATED
    assert workspace.project_stage(project, valid=False) == workspace.STAGE_INVALID


def test_project_health_reports_git_and_disk(tmp_path: Path) -> None:
    """健康摘要：git 干不干净、占多少、最近提交是谁。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    project = new_project(root, "demo", "客服售后", None)
    health = workspace.project_health(project)
    assert health["git"] == "clean"
    assert health["disk_bytes"] > 0
    assert health["last_commit"] and health["last_commit"]["hash"]
    (project / "README.md").write_text("改过了\n", encoding="utf-8")
    assert workspace.project_health(project)["git"] == "dirty"


def test_project_status_rows_include_last_run(tmp_path: Path) -> None:
    """最近 run 状态要真的从任务库里取。"""
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    new_project(root, "demo", "客服售后", None)
    jobs.create_job(root, "job-1", "demo", "data.build", "python build_data.py", "state/logs/1.log")
    jobs.mark_running(root, "job-1")
    rows = workspace.list_project_status(root)
    assert rows[0]["name"] == "demo"
    assert rows[0]["last_run"] == "data.build running"


def test_project_list_cli_shows_stage_and_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """US-MGR-004：`ftflow project list` 要能看到阶段与 git 状态（M2 出口判据）。"""
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert main(["new", "demo", "--goal", "客服售后"]) == 0
    capsys.readouterr()
    assert main(["project", "list"]) == 0
    out = capsys.readouterr().out
    assert "STAGE" in out
    assert "demo" in out
    assert "clean" in out


def test_new_project_generated_by_auto_method_and_paths_reexports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ARCH-04/05 + UX-05 + PERF-13：generated_by、auto_method、paths 重导出与跳过 .git。"""
    assert workspace.PROJECT_NAME_PATTERN is paths.PROJECT_NAME_PATTERN
    assert workspace.TEMP_PROJECT_PREFIX == paths.TEMP_PROJECT_PREFIX
    assert workspace.workspace_root is paths.workspace_root
    assert workspace.agent_home is paths.agent_home

    root = tmp_path / "ws"
    init_workspace(root, "ws")
    monkeypatch.setattr(workspace.platform, "system", lambda: "Darwin")
    project = new_project(
        root,
        "mac-demo",
        "本机冒烟",
        None,
        options=workspace.NewProjectOptions(auto_method=True),
    )
    spec = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8"))
    assert spec["metadata"]["generated_by"] == f"ftflow-{ftflow.__version__}"
    assert spec["training"]["steps"][0]["method"] == "lora"

    # project_disk_bytes 跳过 .git 内部膨胀文件
    before_bytes = workspace.project_disk_bytes(project)
    (project / ".git" / "huge-pack.tmp").write_bytes(b"0" * 100_000)
    assert workspace.project_disk_bytes(project) == before_bytes
