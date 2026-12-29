"""数据收集：按清单拉齐来源，登记来源清单与审批门。

对应 US-AGENT-003：
- 本地 / HTTP / ModelScope 三类来源落进 `datasets/source/<id>/`，写 sources.lock 与来源清单。
- 跨来源重叠只报重复率，不自动删除。
- 单次拉取 > 2 GB 或付费来源没 `--approve` 就退 6；来源不可达退 4。
"""

from __future__ import annotations

import io
import json
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
import yaml

from ftflow.agent import collect
from ftflow.cli.main import main
from ftflow.core.errors import FtwError

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_SOURCE = 4
EXIT_APPROVAL = 6


class _FakeHttpResponse:
    """假 HTTP 响应流：用于测试流式下载与 HEAD 长度探测，不触真实网络。"""

    def __init__(self, body: bytes, *, content_length: int | None = None) -> None:
        self._stream = io.BytesIO(body)
        length = len(body) if content_length is None else content_length
        self.headers = {"Content-Length": str(length)}

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def _patch_http(monkeypatch: pytest.MonkeyPatch, routes: dict[str, bytes]) -> None:
    """用内存字节流替换 collect._open_url（仅在 _validate_http_source 放行后触发）。"""

    def _fake_open(
        request_or_url: str | urllib.request.Request, *, timeout: int = collect.HTTP_TIMEOUT_S
    ) -> _FakeHttpResponse:
        url = (
            request_or_url.full_url
            if isinstance(request_or_url, urllib.request.Request)
            else str(request_or_url)
        )
        return _FakeHttpResponse(routes[url])

    monkeypatch.setattr(
        collect.socket,
        "getaddrinfo",
        lambda host, port, type=0: [(2, 1, 6, "", ("93.184.216.34", 0))],
    )
    monkeypatch.setattr(collect, "_open_url", _fake_open)


def _write_manifest(project_dir: Path, sources: list[dict]) -> Path:
    """把收集清单写到工程默认位置。"""
    path = project_dir / "datasets" / "source" / collect.INPUT_MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"sources": sources}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _source_dir(project_dir: Path, name: str, rows: list[str]) -> str:
    """造一个工程内的本地来源目录，返回工程内相对路径。

    Fix-1 之后工程外本地来源一律拒绝（EXIT_CONFIG），旧用例里
    `str(tmp_path / ...)` 的绝对路径不再合法：来源必须放进工程内。
    """
    directory = project_dir / "datasets" / "seed" / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data.jsonl").write_text("".join(rows), encoding="utf-8")
    return f"datasets/seed/{name}"


def test_collect_local_sources_registers_manifest_and_lock(demo: Path, tmp_path: Path) -> None:
    """本地来源落进 datasets/source/<id>/，来源清单与 sources.lock 都带许可证。"""
    first = _source_dir(demo, "src_a", ['{"messages": [{"role": "user", "content": "a"}]}\n'])
    second = _source_dir(demo, "src_b", ['{"messages": [{"role": "user", "content": "a"}]}\n'])
    _write_manifest(
        demo,
        [
            {"id": "alpha", "type": "local", "path": first, "license": "MIT"},
            {"id": "beta", "type": "local", "path": second, "license": "Apache-2.0"},
        ],
    )

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK

    assert (demo / "datasets" / "source" / "alpha" / "data.jsonl").is_file()
    assert (demo / "datasets" / "source" / "beta" / "data.jsonl").is_file()

    manifest = yaml.safe_load(
        (demo / "datasets" / "source" / collect.OUTPUT_MANIFEST).read_text(encoding="utf-8")
    )
    licenses = {item["id"]: item["license"] for item in manifest["sources"]}
    assert licenses == {"alpha": "MIT", "beta": "Apache-2.0"}

    lock = yaml.safe_load(
        (demo / "datasets" / "source" / "sources.lock").read_text(encoding="utf-8")
    )
    entries = {item["id"]: item for item in lock["sources"]}
    assert {"alpha", "beta"} <= set(entries)
    assert all(entries[key]["kind"] == "collected" for key in ("alpha", "beta"))


def test_collect_reports_cross_source_duplicate_rate_without_deleting(
    demo: Path, tmp_path: Path
) -> None:
    """两个来源内容重叠：报重复率，一个字节都不能删（US-AGENT-003）。"""
    shared = '{"messages": [{"role": "user", "content": "same"}]}\n'
    first = _source_dir(demo, "dup_a", [shared, shared.replace("same", "x")])
    second = _source_dir(demo, "dup_b", [shared])
    _write_manifest(
        demo,
        [
            {"id": "alpha", "type": "local", "path": first},
            {"id": "beta", "type": "local", "path": second},
        ],
    )

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK

    report = json.loads((demo / "reports" / "collect.json").read_text(encoding="utf-8"))
    duplicates = report["duplicates"]
    assert duplicates["total_rows"] == 3
    assert duplicates["duplicate_rows"] == 2
    assert duplicates["duplicate_rate"] > 0
    assert duplicates["deleted"] is False
    # 重复行还在原地：只报不删。
    assert len((demo / "datasets" / "source" / "alpha" / "data.jsonl").read_text()) > 0


def test_collect_large_source_requires_approve(
    demo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """单次拉取超上限：没 --approve 就退 6，且一个文件都不能落地。"""
    monkeypatch.setattr(collect, "SIZE_LIMIT_BYTES", 10)
    source = _source_dir(demo, "big", ["x" * 100])
    _write_manifest(demo, [{"id": "big", "type": "local", "path": source}])

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_APPROVAL
    assert not (demo / "datasets" / "source" / "big").exists()


def test_collect_approve_allows_large_source(
    demo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """加了 --approve 才继续：收完登记来源并留审批审计。"""
    monkeypatch.setattr(collect, "SIZE_LIMIT_BYTES", 10)
    source = _source_dir(demo, "big", ["x" * 100])
    _write_manifest(demo, [{"id": "big", "type": "local", "path": source}])

    assert main(["agent", "data", "demo", "--collect", "--approve"]) == EXIT_OK
    assert (demo / "datasets" / "source" / "big" / "data.jsonl").is_file()

    audit = [
        json.loads(line)
        for line in (demo.parent.parent / "agent" / "audit" / f"{demo.name}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    record = next(item for item in audit if item["action"] == "collect")
    assert record["approved"] is True
    assert record["approved_at"]
    assert record["sources"][0]["id"] == "big"


def test_collect_paid_source_requires_approve(demo: Path, tmp_path: Path) -> None:
    """付费来源没 --approve 就退 6。"""
    source = _source_dir(demo, "paid_src", ['{"a": 1}\n'])
    _write_manifest(
        demo,
        [{"id": "paid_src", "type": "local", "path": source, "paid": True}],
    )

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_APPROVAL
    assert not (demo / "datasets" / "source" / "paid_src").exists()


def test_collect_unreachable_source_exits_4(demo: Path, tmp_path: Path) -> None:
    """来源不可达退 4，不留半成品目录。"""
    _write_manifest(
        demo,
        [{"id": "gone", "type": "local", "path": "datasets/seed/not-here"}],
    )

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_SOURCE
    assert not (demo / "datasets" / "source" / "gone").exists()


def test_collect_http_source_downloads_to_source_dir(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 来源：经 _open_url 流式下载落盘，sha256 对得上即通过。"""
    url = "https://example.com/remote.jsonl"
    body = b'{"messages": [{"role": "user", "content": "hi"}]}\n'
    _patch_http(monkeypatch, {url: body})
    _write_manifest(
        demo,
        [{"id": "web", "type": "http", "url": url, "license": "CC-BY-4.0"}],
    )

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK
    saved = demo / "datasets" / "source" / "web" / "remote.jsonl"
    assert saved.is_file()
    assert saved.read_bytes() == body


def test_collect_http_source_with_wrong_sha256_exits_4(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """清单里的 sha256 与下载内容不符：删半成品并退 4。"""
    url = "https://example.com/remote.jsonl"
    _patch_http(monkeypatch, {url: b"{}\n"})
    _write_manifest(
        demo,
        [{"id": "web", "type": "http", "url": url, "sha256": "0" * 64}],
    )

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_SOURCE
    assert not (demo / "datasets" / "source" / "web" / "remote.jsonl").exists()


def test_collect_http_rejects_file_scheme(demo: Path, tmp_path: Path) -> None:
    """SEC-02：file:// 协议一律拒绝（EXIT_CONFIG），不能绕过本地路径守卫。"""
    payload = tmp_path / "secret.jsonl"
    payload.write_text('{"a": 1}\n', encoding="utf-8")
    manifest = _write_manifest(
        demo,
        [{"id": "file_bypass", "type": "http", "url": payload.as_uri()}],
    )
    with pytest.raises(FtwError) as caught:
        collect.collect_sources(demo, manifest)
    assert caught.value.code == EXIT_CONFIG
    assert not (demo / "datasets" / "source" / "file_bypass").exists()


def test_collect_http_rejects_redirect_to_loopback(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC-02：302 跳转到 127.0.0.1 被 _SafeRedirectHandler 拦截，退 EXIT_CONFIG。"""

    class _RedirectToLoopback(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            headers = Message()
            headers["Location"] = "http://127.0.0.1/internal-secret.jsonl"
            return self.parent.error("http", req, io.BytesIO(b""), 302, "Found", headers)

    def _open_with_redirect(
        request_or_url: str | urllib.request.Request, *, timeout: int = collect.HTTP_TIMEOUT_S
    ) -> Any:
        opener = urllib.request.build_opener(_RedirectToLoopback(), collect._SafeRedirectHandler())
        return opener.open(request_or_url, timeout=timeout)

    monkeypatch.setattr(
        collect.socket,
        "getaddrinfo",
        lambda host, port, type=0: [(2, 1, 6, "", ("93.184.216.34", 0))],
    )
    monkeypatch.setattr(collect, "_open_url", _open_with_redirect)
    manifest = _write_manifest(
        demo,
        [{"id": "redir", "type": "http", "url": "https://example.com/start.jsonl"}],
    )
    with pytest.raises(FtwError) as caught:
        collect.collect_sources(demo, manifest)
    assert caught.value.code == EXIT_CONFIG
    assert not (demo / "datasets" / "source" / "redir" / "start.jsonl").exists()

    spec = collect.SourceSpec(
        id="redir",
        type="http",
        origin="https://example.com/start.jsonl",
        url="https://example.com/start.jsonl",
    )
    with pytest.raises(FtwError) as download_caught:
        collect._collect_http(spec, demo / "datasets" / "source" / "redir", 1024)
    assert download_caught.value.code == EXIT_CONFIG
    assert not (demo / "datasets" / "source" / "redir" / "start.jsonl").exists()


def test_collect_http_rejects_dns_resolving_to_private_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SEC-02：域名 DNS 解析到回环/私网 IP 时拒绝（防 DNS 重绑定/内网穿透）。"""
    monkeypatch.setattr(
        collect.socket,
        "getaddrinfo",
        lambda host, port, type=0: [(2, 1, 6, "", ("127.0.0.1", 0))],
    )
    with pytest.raises(FtwError) as caught:
        collect._validate_http_source("https://rebind.example/data.jsonl")
    assert caught.value.code == EXIT_CONFIG


def test_collect_local_dir_rejects_symlink_to_outside(demo: Path, tmp_path: Path) -> None:
    """SEC-02：本地目录内含指向工程外的符号链接时直接拒绝，不跟随拷贝。"""
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret\n", encoding="utf-8")
    folder = demo / "datasets" / "seed" / "mixed"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ok.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    (folder / "leak.jsonl").symlink_to(outside)

    manifest = _write_manifest(
        demo,
        [{"id": "mixed", "type": "local", "path": "datasets/seed/mixed"}],
    )
    with pytest.raises(FtwError) as caught:
        collect.collect_sources(demo, manifest)
    assert caught.value.code == EXIT_CONFIG
    assert not (demo / "datasets" / "source" / "mixed").exists()


def test_collect_modelscope_without_cli_exits_4(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ModelScope 体积估不出，按高成本动作处理：没 --approve 先退 6。"""
    monkeypatch.setattr(collect.shutil, "which", lambda name: None)
    _write_manifest(
        demo,
        [{"id": "ms", "type": "modelscope", "dataset_id": "owner/name"}],
    )

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_APPROVAL
    assert main(["agent", "data", "demo", "--collect", "--approve"]) == EXIT_SOURCE


def test_collect_missing_manifest_exits_2(demo: Path) -> None:
    """清单不存在：退 2 并指出默认位置。"""
    assert main(["agent", "data", "demo", "--collect"]) == EXIT_CONFIG


def test_collect_does_not_block_later_import(demo: Path, tmp_path: Path) -> None:
    """收集来的来源不算「已导入」：同一份文件之后照样能 import。"""
    row = (
        '{"messages": [{"role": "user", "content": "z"},'
        ' {"role": "assistant", "content": "ok"}]}\n'
    )
    source = _source_dir(demo, "again", [row])
    _write_manifest(demo, [{"id": "again", "type": "local", "path": source}])
    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK

    collected = demo / "datasets" / "source" / "again" / "data.jsonl"
    assert main(["import", "demo", "--source", str(collected)]) == EXIT_OK
    assert (demo / "datasets" / "source" / "raw.jsonl").is_file()


def test_collect_resolves_relative_path_against_project_root(demo: Path) -> None:
    """清单里的相对路径相对工程根解析，和 Spec 的路径口径一致。"""
    seed = demo / "datasets" / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    (seed / "s.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    _write_manifest(demo, [{"id": "inside", "type": "local", "path": "datasets/seed"}])

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK
    assert (demo / "datasets" / "source" / "inside" / "s.jsonl").is_file()


def test_agent_data_modes_are_mutually_exclusive(demo: Path) -> None:
    """三个模式只能选一个，别让人以为两个都跑了。"""
    assert main(["agent", "data", "demo", "--dry-run", "--collect"]) == EXIT_CONFIG


# --- 下载缓存（ADR-0018 附带裁决 #8）：只加速下载，工程内仍是完整拷贝 ------------


def _audit_records(demo: Path) -> list[dict]:
    path = demo.parent.parent / "agent" / "audit" / f"{demo.name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_collect_http_cache_hit_copies_and_records_audit(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """第二次收集命中缓存：不再走下载通路，整份拷进工程，审计行记 cache_hit。"""
    url = "https://example.com/cached.jsonl"
    _patch_http(monkeypatch, {url: b'{"messages": [{"role": "user", "content": "cache"}]}\n'})
    _write_manifest(
        demo,
        [{"id": "web", "type": "http", "url": url, "license": "CC-BY-4.0"}],
    )
    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK
    first_bytes = (demo / "datasets" / "source" / "web" / "cached.jsonl").read_bytes()

    def _boom(spec: collect.SourceSpec, target: Path, limit: int) -> None:
        raise AssertionError("缓存命中时不应再走下载通路")

    monkeypatch.setattr(collect, "_collect_http", _boom)
    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK
    assert (demo / "datasets" / "source" / "web" / "cached.jsonl").read_bytes() == first_bytes
    assert _audit_records(demo)[-1]["cache_hit"] == ["web"]
    # 缓存目录在 workspace/cache/datasets/ 下（WORKSPACE_DIRS 已有 cache/）
    cache_dirs = list((demo.parent.parent / "cache" / "datasets").iterdir())
    assert len(cache_dirs) == 1


def test_collect_corrupted_cache_is_re_downloaded(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缓存文件被改：sha256 校验不过 → 按未命中处理重新下载。"""
    url = "https://example.com/fix.jsonl"
    _patch_http(monkeypatch, {url: b'{"messages": [{"role": "user", "content": "v1"}]}\n'})
    _write_manifest(
        demo,
        [{"id": "web", "type": "http", "url": url, "license": "MIT"}],
    )
    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK
    cache_dir = next((demo.parent.parent / "cache" / "datasets").iterdir())
    cached = next(path for path in cache_dir.iterdir() if path.name != "cache.json")
    cached.write_text("tampered\n", encoding="utf-8")
    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK  # 损坏缓存不挡路
    assert _audit_records(demo)[-1]["cache_hit"] == []
    rewritten = (demo / "datasets" / "source" / "web" / "fix.jsonl").read_text(encoding="utf-8")
    assert rewritten.startswith('{"messages"')


def test_collect_sources_max_bytes_only_tightens(demo: Path, tmp_path: Path) -> None:
    """max_bytes 只许收紧阈值：放宽到 10 GB 不生效，仍是 2 GB 红线。"""
    source = demo / "datasets" / "seed" / "tiny.jsonl"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text('{"messages": [{"role": "user", "content": "tiny"}]}\n', encoding="utf-8")
    manifest = _write_manifest(
        demo,
        [{"id": "tiny", "type": "local", "path": "datasets/seed/tiny.jsonl", "license": "MIT"}],
    )
    # 收紧到 1 字节：非空来源要审批
    with pytest.raises(FtwError) as caught:
        collect.collect_sources(demo, manifest, max_bytes=1)
    assert caught.value.code == EXIT_APPROVAL
    # 试图放宽：min(10GB, 2GB) 仍是 2 GB，正常来源照常收集
    payload = collect.collect_sources(demo, manifest, max_bytes=10 * 1024**3)
    assert payload["sources"][0]["id"] == "tiny"
    assert payload["cache_hits"] == []  # 本地来源不缓存


# --- Fix-1：本地来源路径必须在工程内，且估体积与落盘走同一入口 -----------------


def _bad_local_path(demo: Path, tmp_path: Path, kind: str) -> str:
    """造一个工程外的本地来源，按 kind 给出五种越界写法。"""
    outside = tmp_path / "outside"
    outside.mkdir(exist_ok=True)
    (outside / "data.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    link = demo / "datasets" / "seed" / "link"
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.is_symlink():
        link.symlink_to(outside, target_is_directory=True)
    return {
        "dotdot": "../outside/data.jsonl",
        "home": "~/data.jsonl",
        "outside_absolute": str(outside / "data.jsonl"),
        "symlink_relative": "datasets/seed/link",
        "symlink_absolute": str(link),
    }[kind]


@pytest.mark.parametrize(
    "kind",
    ["dotdot", "home", "outside_absolute", "symlink_relative", "symlink_absolute"],
)
def test_collect_rejects_out_of_project_local_path(
    demo: Path, tmp_path: Path, kind: str
) -> None:
    """.. / ~ / 工程外绝对路径 / 工程内符号链接指向外部 → 一律 EXIT_CONFIG。

    三个入口（estimate_size、_collect_local、collect_sources）都要拒，
    且 datasets/source/<id>/ 一个字节都不能落。回退 Fix-1 后这些路径
    会被直接读进工程，测试立刻红。
    """
    path = _bad_local_path(demo, tmp_path, kind)
    spec = collect.SourceSpec(id="bad", type="local", origin=path, path=path)
    manifest = _write_manifest(demo, [{"id": "bad", "type": "local", "path": path}])
    target = demo / collect.SOURCE_DIR / "bad"

    with pytest.raises(FtwError) as hint_caught:
        collect.estimate_size(spec, demo)
    assert hint_caught.value.code == EXIT_CONFIG
    if kind in ("home", "outside_absolute"):
        assert hint_caught.value.hint == collect.LOCAL_PATH_HINT

    for call in (
        lambda: collect._collect_local(spec, target, demo),
        lambda: collect.collect_sources(demo, manifest),
    ):
        with pytest.raises(FtwError) as caught:
            call()
        assert caught.value.code == EXIT_CONFIG
        assert not target.exists()


def test_collect_estimate_and_copy_share_local_source(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """estimate_size 与 _collect_local 都走 _local_source 这一个校验入口。

    回退 Fix-1 后没有 _local_source（两边各写各的解析），这里会红。
    """
    path = _source_dir(demo, "shared", ['{"a": 1}\n'])
    spec = collect.SourceSpec(id="shared", type="local", origin=path, path=path)
    calls: list[tuple[Path, str]] = []
    real = collect._local_source

    def spy(base: Path, source_spec: collect.SourceSpec) -> Path:
        calls.append((base, source_spec.path))
        return real(base, source_spec)

    monkeypatch.setattr(collect, "_local_source", spy)
    collect.estimate_size(spec, demo)
    collect._collect_local(spec, demo / collect.SOURCE_DIR / "shared", demo)

    assert len(calls) == 2
    assert all(base == demo and rel == path for base, rel in calls)


def test_collect_accepts_relative_path_inside_project(demo: Path) -> None:
    """工程内相对路径照常收集（回归保护：别把合法用例一并拒了）。"""
    path = _source_dir(demo, "rel_ok", ['{"a": 1}\n'])
    spec = collect.SourceSpec(id="rel_ok", type="local", origin=path, path=path)
    assert collect.estimate_size(spec, demo) and collect.estimate_size(spec, demo) > 0
    manifest = _write_manifest(demo, [{"id": "rel_ok", "type": "local", "path": path}])

    payload = collect.collect_sources(demo, manifest)

    assert payload["sources"][0]["id"] == "rel_ok"
    assert (demo / collect.SOURCE_DIR / "rel_ok" / "data.jsonl").is_file()


def test_collect_accepts_absolute_path_inside_project(demo: Path) -> None:
    """工程内的绝对路径仍可用：转成工程内相对路径后走同一套校验。"""
    seed = demo / "datasets" / "seed" / "abs_ok"
    seed.mkdir(parents=True, exist_ok=True)
    (seed / "s.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    _write_manifest(demo, [{"id": "abs_ok", "type": "local", "path": str(seed)}])

    assert main(["agent", "data", "demo", "--collect"]) == EXIT_OK
    assert (demo / collect.SOURCE_DIR / "abs_ok" / "s.jsonl").is_file()


# --- M2-B Task 4：hf 来源、LICENSE_DENY、缓存防穿越与 ModelScope 加固 ------------


def test_collect_imports_license_guard_from_dataset_hub_not_search() -> None:
    """collect 必须直接从 dataset_hub 导入 is_denied_license，严禁反向依赖 search。"""
    import ast

    source = Path(collect.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
    assert not any(name == "ftflow.agent.search" or name.endswith(".search") for name in imports)
    assert any("dataset_hub" in name for name in imports)


@pytest.mark.parametrize(
    "license_value",
    [
        "CC BY-NC 4.0",
        "gplv3",
        "mit, cc-by-nc-4.0",
        "MIT AND GPL-3.0",
        ["mit", "cc-by-nc-4.0"],
    ],
)
def test_collect_denies_normalized_and_composite_licenses_before_writing(
    demo: Path, license_value: Any
) -> None:
    """LICENSE_DENY 变体、复合 SPDX 与列表型许可均在预检与收集时退 2 且零落盘。"""
    source = _source_dir(demo, "denied_lic", ['{"messages": [{"role": "user", "content": "a"}]}\n'])
    manifest = _write_manifest(
        demo,
        [{"id": "denied_src", "type": "local", "path": source, "license": license_value}],
    )
    specs = collect.load_manifest(manifest)

    with pytest.raises(FtwError) as plan_err:
        collect.plan_collect(specs, demo)
    assert plan_err.value.code == EXIT_CONFIG

    with pytest.raises(FtwError) as collect_err:
        collect.collect_sources(demo, manifest, approve=True)
    assert collect_err.value.code == EXIT_CONFIG
    assert not (demo / collect.SOURCE_DIR / "denied_src").exists()


@pytest.mark.parametrize("kind", ["hf", "modelscope"])
@pytest.mark.parametrize("bad_id", ["../bad", "a?b", "a/b/c"])
def test_spec_from_entry_rejects_invalid_hub_id(kind: str, bad_id: str) -> None:
    """hf/modelscope 的 dataset_id 必须通过 validate_strict_hub_id。"""
    with pytest.raises(FtwError) as caught:
        collect._spec_from_entry({"id": "bad_hub", "type": kind, "dataset_id": bad_id})
    assert caught.value.code == EXIT_CONFIG


def test_spec_from_entry_accepts_hf_and_modelscope_owner_name() -> None:
    """hf 与 modelscope 均接受 owner/name；hf 缺 dataset_id 报 EXIT_CONFIG。"""
    hf_spec = collect._spec_from_entry({"id": "hf_ok", "type": "hf", "dataset_id": "owner/name"})
    ms_spec = collect._spec_from_entry(
        {"id": "ms_ok", "type": "modelscope", "dataset_id": "owner/name"}
    )
    assert hf_spec.type == "hf" and hf_spec.origin == "owner/name"
    assert ms_spec.type == "modelscope" and ms_spec.origin == "owner/name"
    assert "hf" in collect.SOURCE_TYPES
    with pytest.raises(FtwError) as missing:
        collect._spec_from_entry({"id": "hf_miss", "type": "hf"})
    assert missing.value.code == EXIT_CONFIG


def test_read_cache_rejects_symlinked_index_json(tmp_path: Path) -> None:
    """cache.json 本身是符号链接时，读取前即拦截、清理缓存并返回 None。"""
    import hashlib

    cache_dir = tmp_path / "cache_entry"
    cache_dir.mkdir()
    content = b'{"ok": true}\n'
    (cache_dir / "a.jsonl").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"files": {"a.jsonl": digest}}), encoding="utf-8")
    (cache_dir / collect.CACHE_INDEX).symlink_to(outside)

    assert collect._read_cache(cache_dir) is None
    assert not cache_dir.exists()


@pytest.mark.parametrize(
    "bad_rel",
    [
        "/etc/passwd",
        "/abs.jsonl",
        "../escape.jsonl",
        "sub\\evil.jsonl",
        "",
        "C:foo.jsonl",
        "a\x00b",
    ],
)
def test_read_cache_rejects_unsafe_relative_paths_before_join(
    tmp_path: Path, bad_rel: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cache.json 内含绝对路径、前导斜杠、..、反斜杠、空串、盘符或 NUL 时拒读并清缓存。"""
    import hashlib

    escape = tmp_path / "escape.jsonl"
    content = b'{"escape": true}\n'
    escape.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    cache_dir = tmp_path / "cache_entry"
    cache_dir.mkdir()
    rel = str(escape) if bad_rel == "/abs.jsonl" else bad_rel
    (cache_dir / collect.CACHE_INDEX).write_text(
        json.dumps({"files": {rel: digest}}), encoding="utf-8"
    )
    hashed_paths: list[Path] = []
    real_sha = collect._sha256_file

    def _spy_sha(path: Path) -> str:
        hashed_paths.append(path)
        return real_sha(path)

    monkeypatch.setattr(collect, "_sha256_file", _spy_sha)
    assert collect._read_cache(cache_dir) is None
    assert not cache_dir.exists()
    assert hashed_paths == []


def test_read_cache_rejects_symlinked_cached_file(tmp_path: Path) -> None:
    """缓存目录内的条目为符号链接时拒读、清缓存并返回 None。"""
    import hashlib

    outside = tmp_path / "secret.jsonl"
    content = b'{"secret": true}\n'
    outside.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    cache_dir = tmp_path / "cache_entry"
    cache_dir.mkdir()
    (cache_dir / "leak.jsonl").symlink_to(outside)
    (cache_dir / collect.CACHE_INDEX).write_text(
        json.dumps({"files": {"leak.jsonl": digest}}), encoding="utf-8"
    )

    assert collect._read_cache(cache_dir) is None
    assert not cache_dir.exists()


def test_collect_modelscope_timeout_env_scrub_and_size_limit(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_collect_modelscope 校验签名、超时转 4、注入 hub env、脱敏错误、超限删目录退 6。"""
    import subprocess

    from ftflow.core import settings

    root = demo.parent.parent
    token = "ms_secret_token_12345678"
    settings.update_settings(
        root,
        settings.SettingsPatch(hub=settings.HubPatch(modelscope_token=token)),
    )
    spec = collect.SourceSpec(
        id="ms_item", type="modelscope", origin="owner/name", dataset_id="owner/name"
    )
    target = demo / collect.SOURCE_DIR / "ms_item"
    monkeypatch.setattr(collect.shutil, "which", lambda name: "/usr/bin/modelscope")

    captured: dict[str, Any] = {}

    def _timeout_run(*args: Any, **kwargs: Any) -> Any:
        captured["kwargs"] = kwargs
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs["timeout"])

    monkeypatch.setattr(collect.subprocess, "run", _timeout_run)
    with pytest.raises(FtwError) as timeout_err:
        collect._collect_modelscope(spec, target, limit=1024, root=root)
    assert timeout_err.value.code == EXIT_SOURCE
    assert captured["kwargs"]["timeout"] == collect.MODELSCOPE_TIMEOUT_S
    assert captured["kwargs"]["env"][settings.MODELSCOPE_TOKEN_ENV] == token
    assert not target.exists()

    def _fail_run(*args: Any, **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(
            args=args[0], returncode=1, stdout="", stderr=f"auth failed with Bearer {token}"
        )

    monkeypatch.setattr(collect.subprocess, "run", _fail_run)
    with pytest.raises(FtwError) as fail_err:
        collect._collect_modelscope(spec, target, limit=1024, root=root)
    assert fail_err.value.code == EXIT_SOURCE
    assert token not in (fail_err.value.hint or "")
    assert not target.exists()

    def _big_run(cmd: list[str], **kwargs: Any) -> Any:
        dest = Path(cmd[cmd.index("--local_dir") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "big.jsonl").write_bytes(b"x" * 200)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(collect.subprocess, "run", _big_run)
    with pytest.raises(FtwError) as size_err:
        collect._collect_modelscope(spec, target, limit=50, root=root)
    assert size_err.value.code == EXIT_APPROVAL
    assert not target.exists()


def test_collect_one_rejects_unknown_source_type(demo: Path) -> None:
    """_collect_one 显式 elif 分发，未知类型抛 EXIT_CONFIG 而非静默落入 ModelScope。"""
    spec = collect.SourceSpec(id="weird", type="ftp", origin="ftp://example.com/a")
    with pytest.raises(FtwError) as caught:
        collect._collect_one(demo, spec)
    assert caught.value.code == EXIT_CONFIG


def test_collect_hf_source_via_mock_transport_and_cache(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hf 来源经 dataset_hub.HTTP_TRANSPORT 下载落盘并写入可命中缓存。"""
    import httpx

    from ftflow.agent import dataset_hub

    body = (
        b'{"messages": [{"role": "user", "content": "hi"}, '
        b'{"role": "assistant", "content": "yo"}]}\n'
    )
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "/api/datasets/owner/demo-ds" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "id": "owner/demo-ds",
                    "sha": "abc123",
                    "cardData": {"license": "mit"},
                    "siblings": [{"rfilename": "train.jsonl", "size": len(body)}],
                },
            )
        if "/resolve/abc123/train.jsonl" in request.url.path:
            return httpx.Response(200, content=body)
        return httpx.Response(404)

    monkeypatch.setattr(dataset_hub, "HTTP_TRANSPORT", httpx.MockTransport(_handler))
    manifest = _write_manifest(
        demo,
        [{"id": "hf_demo", "type": "hf", "dataset_id": "owner/demo-ds", "license": "MIT"}],
    )

    payload = collect.collect_sources(demo, manifest, approve=True)
    saved = demo / collect.SOURCE_DIR / "hf_demo" / "train.jsonl"
    assert saved.is_file()
    assert saved.read_bytes() == body
    assert payload["cache_hits"] == []

    calls.clear()
    second = collect.collect_sources(demo, manifest, approve=True)
    assert second["cache_hits"] == ["hf_demo"]
    assert calls == []


def test_write_cache_skips_symlinked_cache_paths_without_writing_through(tmp_path: Path) -> None:
    """cache_dir/父目录/index/条目为软链时跳过回填，不跟随且不修改外部目标。"""
    target = tmp_path / "target"
    target.mkdir()
    (target / "data.jsonl").write_text('{"a": 1}\n', encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()
    cache_link = tmp_path / "cache_link"
    cache_link.symlink_to(outside, target_is_directory=True)
    collect._write_cache(cache_link, target)
    assert cache_link.is_symlink()
    assert list(outside.iterdir()) == []

    parent_link = tmp_path / "parent_link"
    parent_link.symlink_to(outside, target_is_directory=True)
    collect._write_cache(parent_link / "nested", target)
    assert parent_link.is_symlink()
    assert list(outside.iterdir()) == []

    victim = outside / "victim.jsonl"
    victim.write_text("KEEP", encoding="utf-8")
    real_cache = tmp_path / "real_cache"
    real_cache.mkdir()
    (real_cache / "data.jsonl").symlink_to(victim)
    collect._write_cache(real_cache, target)
    assert victim.read_text(encoding="utf-8") == "KEEP"
    assert not (real_cache / collect.CACHE_INDEX).exists()

    victim_index = outside / "victim.json"
    victim_index.write_text("KEEP_INDEX", encoding="utf-8")
    idx_cache = tmp_path / "idx_cache"
    idx_cache.mkdir()
    (idx_cache / collect.CACHE_INDEX).symlink_to(victim_index)
    collect._write_cache(idx_cache, target)
    assert victim_index.read_text(encoding="utf-8") == "KEEP_INDEX"
    assert not (idx_cache / "data.jsonl").exists()


def test_file_entries_and_write_cache_reject_symlinks_in_target(
    demo: Path, tmp_path: Path
) -> None:
    """target 本身或内部含软链时，_file_entries 与 _write_cache 拒读并清理 target。"""
    outside = tmp_path / "secret.jsonl"
    outside.write_text('{"secret": true}\n', encoding="utf-8")
    target = demo / collect.SOURCE_DIR / "sym_src"
    target.mkdir(parents=True)
    (target / "leak.jsonl").symlink_to(outside)

    with pytest.raises(FtwError) as entry_err:
        collect._file_entries(target, demo)
    assert entry_err.value.code == EXIT_CONFIG

    cache_dir = tmp_path / "cache_entry"
    with pytest.raises(FtwError) as write_err:
        collect._write_cache(cache_dir, target)
    assert write_err.value.code == EXIT_CONFIG
    assert not target.exists()
    assert not cache_dir.exists()

    dangling = demo / collect.SOURCE_DIR / "dangling"
    dangling.symlink_to(tmp_path / "missing.jsonl")
    with pytest.raises(FtwError) as dangling_err:
        collect._file_entries(dangling, demo)
    assert dangling_err.value.code == EXIT_CONFIG


def test_collect_hf_rejects_symlink_in_target_and_denied_upstream_license(
    demo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hf 下载产物含软链或上游许可命中 LICENSE_DENY 时清理 target、不写缓存并抛 EXIT_CONFIG。"""
    from ftflow.agent import dataset_hub

    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"secret": 1}\n', encoding="utf-8")

    class _SymlinkHfAdapter:
        def download(self, dataset_id: str, dest: Path, options: Any) -> dict[str, Any]:
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "evil.jsonl").symlink_to(outside)
            return {"license": "MIT"}

    monkeypatch.setattr(dataset_hub, "get_adapter", lambda sid: _SymlinkHfAdapter())
    sym_spec = collect.SourceSpec(
        id="hf_sym", type="hf", origin="owner/sym", dataset_id="owner/sym", license="MIT"
    )
    sym_target = demo / collect.SOURCE_DIR / "hf_sym"
    with pytest.raises(FtwError) as sym_err:
        collect._collect_one(demo, sym_spec)
    assert sym_err.value.code == EXIT_CONFIG
    assert not sym_target.exists()
    cache_dir = collect._cache_dir(demo, sym_spec)
    assert cache_dir is not None and not cache_dir.exists()

    class _DeniedLicHfAdapter:
        def download(self, dataset_id: str, dest: Path, options: Any) -> dict[str, Any]:
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "train.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
            return {"license": "CC BY-NC 4.0"}

    monkeypatch.setattr(dataset_hub, "get_adapter", lambda sid: _DeniedLicHfAdapter())
    lic_spec = collect.SourceSpec(
        id="hf_lic", type="hf", origin="owner/nc", dataset_id="owner/nc", license="MIT"
    )
    lic_target = demo / collect.SOURCE_DIR / "hf_lic"
    with pytest.raises(FtwError) as lic_err:
        collect._collect_one(demo, lic_spec)
    assert lic_err.value.code == EXIT_CONFIG
    assert not lic_target.exists()
    lic_cache = collect._cache_dir(demo, lic_spec)
    assert lic_cache is not None and not lic_cache.exists()


def test_collect_modelscope_clears_stale_target_and_wraps_oserror(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_collect_modelscope 下载前清空旧文件，subprocess OSError 清理目录并抛 EXIT_SOURCE。"""
    import subprocess

    spec = collect.SourceSpec(
        id="ms_clean", type="modelscope", origin="owner/name", dataset_id="owner/name"
    )
    target = demo / collect.SOURCE_DIR / "ms_clean"
    target.mkdir(parents=True)
    stale = target / "stale.jsonl"
    stale.write_text("old", encoding="utf-8")
    monkeypatch.setattr(collect.shutil, "which", lambda name: "/usr/bin/modelscope")

    def _ok_run(cmd: list[str], **kwargs: Any) -> Any:
        dest = Path(cmd[cmd.index("--local_dir") + 1])
        assert not (dest / "stale.jsonl").exists()
        (dest / "fresh.jsonl").write_text('{"ok": true}\n', encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(collect.subprocess, "run", _ok_run)
    collect._collect_modelscope(spec, target, limit=1024, root=demo.parent.parent)
    assert not stale.exists()
    assert (target / "fresh.jsonl").is_file()

    def _oserror_run(*args: Any, **kwargs: Any) -> Any:
        raise OSError("exec format error")

    monkeypatch.setattr(collect.subprocess, "run", _oserror_run)
    with pytest.raises(FtwError) as os_err:
        collect._collect_modelscope(spec, target, limit=1024, root=demo.parent.parent)
    assert os_err.value.code == EXIT_SOURCE
    assert not target.exists()


@pytest.mark.parametrize("kind", ["hf", "modelscope"])
def test_spec_from_entry_rejects_non_string_dataset_id(kind: str) -> None:
    """hf/modelscope 的 dataset_id 为整数等非字符串类型时必须拒绝（EXIT_CONFIG）。"""
    with pytest.raises(FtwError) as caught:
        collect._spec_from_entry({"id": "bad_type", "type": kind, "dataset_id": 123})
    assert caught.value.code == EXIT_CONFIG


@pytest.mark.parametrize("with_datasets_subdir", [False, True])
def test_cache_rejects_symlinked_workspace_cache_ancestor(
    tmp_path: Path, with_datasets_subdir: bool
) -> None:
    """<workspace>/cache 为指向外部目录的软链时，读写均跳过且不创建/读取/删除外部文件。"""
    import hashlib

    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    key = "abcdef0123456789"
    cache_dir = workspace / "cache" / "datasets" / key
    outside_entry = outside / "datasets" / key
    existing_data = b'{"cached": true}\n'
    if with_datasets_subdir:
        outside_entry.mkdir(parents=True)
        (outside_entry / "data.jsonl").write_bytes(existing_data)
        digest = hashlib.sha256(existing_data).hexdigest()
        (outside_entry / collect.CACHE_INDEX).write_text(
            json.dumps({"files": {"data.jsonl": digest}}), encoding="utf-8"
        )
    (workspace / "cache").symlink_to(outside, target_is_directory=True)
    target = tmp_path / "target"
    target.mkdir()
    (target / "fresh.jsonl").write_text('{"new": 1}\n', encoding="utf-8")

    collect._write_cache(cache_dir, target, boundary=workspace)
    assert collect._read_cache(cache_dir, boundary=workspace) is None
    if with_datasets_subdir:
        assert not (outside_entry / "fresh.jsonl").exists()
        assert (outside_entry / "data.jsonl").read_bytes() == existing_data
        (outside_entry / collect.CACHE_INDEX).write_text("{corrupt", encoding="utf-8")
        assert collect._read_cache(cache_dir, boundary=workspace) is None
        assert (outside_entry / "data.jsonl").read_bytes() == existing_data
        assert (outside_entry / collect.CACHE_INDEX).read_text(encoding="utf-8") == "{corrupt"
    else:
        assert list(outside.iterdir()) == []


def test_collect_hf_clears_stale_target_before_download(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_collect_hf 调用 adapter.download 前清空旧 target，防止遗留过期文件。"""
    from ftflow.agent import dataset_hub

    spec = collect.SourceSpec(
        id="hf_clean", type="hf", origin="owner/clean", dataset_id="owner/clean", license="MIT"
    )
    target = demo / collect.SOURCE_DIR / "hf_clean"
    target.mkdir(parents=True)
    stale = target / "stale.jsonl"
    stale.write_text("old", encoding="utf-8")

    class _CleanHfAdapter:
        def download(self, dataset_id: str, dest: Path, options: Any) -> dict[str, Any]:
            assert not (dest / "stale.jsonl").exists()
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "fresh.jsonl").write_text('{"ok": true}\n', encoding="utf-8")
            return {"license": "MIT"}

    monkeypatch.setattr(dataset_hub, "get_adapter", lambda sid: _CleanHfAdapter())
    collect._collect_hf(spec, target, 1024, demo)
    assert not stale.exists()
    assert (target / "fresh.jsonl").is_file()


def test_collect_http_dns_failure_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """DNS 解析 OSError 必须 fail-closed 抛 EXIT_SOURCE，不得放行未知主机。"""

    def _dns_fail(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("temporary failure in name resolution")

    monkeypatch.setattr(collect.socket, "getaddrinfo", _dns_fail)
    with pytest.raises(FtwError) as caught:
        collect._validate_http_source("https://unresolvable.example/data.jsonl")
    assert caught.value.code == EXIT_SOURCE


def test_collect_http_rejects_symlink_destination(
    demo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_collect_http 拒绝向符号链接目录或符号链接文件写入下载内容。"""
    url = "https://example.com/remote.jsonl"
    _patch_http(monkeypatch, {url: b'{"ok": true}\n'})
    spec = collect.SourceSpec(id="sym_http", type="http", origin=url, url=url)

    outside = tmp_path / "outside.jsonl"
    outside.write_text("KEEP", encoding="utf-8")
    target = demo / collect.SOURCE_DIR / "sym_http"
    target.mkdir(parents=True)
    (target / "remote.jsonl").symlink_to(outside)
    with pytest.raises(FtwError) as file_err:
        collect._collect_http(spec, target, 1024)
    assert file_err.value.code == EXIT_CONFIG
    assert outside.read_text(encoding="utf-8") == "KEEP"

    sym_dir = demo / collect.SOURCE_DIR / "sym_dir"
    sym_dir.symlink_to(tmp_path)
    with pytest.raises(FtwError) as dir_err:
        collect._collect_http(spec, sym_dir, 1024)
    assert dir_err.value.code == EXIT_CONFIG


def test_collect_approve_permits_download_above_size_limit(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """approve=True 时允许突破 2 GiB 默认阈值下载，且未审批时仍退 6。"""
    monkeypatch.setattr(collect, "SIZE_LIMIT_BYTES", 10)
    url = "https://example.com/large.jsonl"
    body = b'{"msg": "01234567890123456789"}\n'
    _patch_http(monkeypatch, {url: body})
    manifest = _write_manifest(
        demo,
        [{"id": "big_http", "type": "http", "url": url, "license": "MIT"}],
    )
    with pytest.raises(FtwError) as denied:
        collect.collect_sources(demo, manifest, approve=False)
    assert denied.value.code == EXIT_APPROVAL

    payload = collect.collect_sources(demo, manifest, approve=True)
    assert payload["approval_required"] is True
    assert payload["approved"] is True
    saved = demo / collect.SOURCE_DIR / "big_http" / "large.jsonl"
    assert saved.read_bytes() == body

    # 显式传入更高的 max_bytes 时，超过该上限仍拦（用新 URL 避开前一步下载缓存）
    url2 = "https://example.com/too-large.jsonl"
    _patch_http(monkeypatch, {url2: body})
    manifest2 = _write_manifest(
        demo,
        [{"id": "too_big_http", "type": "http", "url": url2, "license": "MIT"}],
    )
    with pytest.raises(FtwError) as cap_err:
        collect.collect_sources(demo, manifest2, approve=True, max_bytes=15)
    assert cap_err.value.code == EXIT_APPROVAL

    # approve=True 未传 max_bytes 时使用有限上限 APPROVED_SIZE_LIMIT_BYTES（50 GiB），而非无限
    assert collect.APPROVED_SIZE_LIMIT_BYTES == 50 * 1024 * 1024 * 1024
    assert (
        collect._download_limit(True, None, collect.SIZE_LIMIT_BYTES)
        == collect.APPROVED_SIZE_LIMIT_BYTES
    )
    assert (
        collect._download_limit(True, 60 * 1024**3, collect.SIZE_LIMIT_BYTES) == 60 * 1024**3
    )
    with pytest.raises(FtwError) as absurd_err:
        collect._download_limit(
            True, collect.MAX_APPROVED_BYTES + 1, collect.SIZE_LIMIT_BYTES
        )
    assert absurd_err.value.code == EXIT_CONFIG

    monkeypatch.setattr(collect, "APPROVED_SIZE_LIMIT_BYTES", 15)
    url3 = "https://example.com/over-approved-cap.jsonl"
    _patch_http(monkeypatch, {url3: body})
    manifest3 = _write_manifest(
        demo,
        [{"id": "over_cap_http", "type": "http", "url": url3, "license": "MIT"}],
    )
    with pytest.raises(FtwError) as over_cap_err:
        collect.collect_sources(demo, manifest3, approve=True)
    assert over_cap_err.value.code == EXIT_APPROVAL

