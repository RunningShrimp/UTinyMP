"""core/model_pull.py 离线单测：双源流式原子拉取、安全重定向、SSRF 与校验。"""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest

from ftflow.core import model_pull, models, settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_SOURCE, FtwError
from ftflow.core.workspace import init_workspace

HF_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MS_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PUBLIC_ADDRINFO = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
HF_SECRET = "hf_secret_1234567890abcdef"


@pytest.fixture(autouse=True)
def _offline_dns_and_transport(monkeypatch: pytest.MonkeyPatch) -> Any:
    """所有用例零外网：默认 DNS 解析到公网测试 IP，结束还原 HTTP_TRANSPORT。"""
    monkeypatch.setattr(model_pull.socket, "getaddrinfo", lambda *_a, **_kw: PUBLIC_ADDRINFO)
    yield
    model_pull.HTTP_TRANSPORT = None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    return ws


def _hf_handler(
    *,
    revision: str = "abc123def",
    config_bytes: bytes = b'{"model_type": "qwen2"}',
    weight_bytes: bytes = b"weights-data-0123456789",
    weight_sha: str | None = None,
    include_config: bool = True,
    seen_urls: list[str] | None = None,
) -> Any:
    siblings: list[dict[str, Any]] = []
    if include_config:
        siblings.append(
            {
                "rfilename": "config.json",
                "size": len(config_bytes),
                "lfs": {"sha256": _sha256(config_bytes), "size": len(config_bytes)},
            }
        )
    if weight_bytes is not None:
        siblings.append(
            {
                "rfilename": "model.bin",
                "size": len(weight_bytes),
                "lfs": {
                    "sha256": weight_sha if weight_sha is not None else _sha256(weight_bytes),
                    "size": len(weight_bytes),
                },
            }
        )

    def handler(request: httpx.Request) -> httpx.Response:
        if seen_urls is not None:
            seen_urls.append(str(request.url))
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(200, json={"sha": revision, "siblings": siblings})
        if request.url.path.endswith("/config.json"):
            return httpx.Response(200, content=config_bytes)
        if request.url.path.endswith("/model.bin"):
            return httpx.Response(200, content=weight_bytes)
        return httpx.Response(404, text="not found")

    return handler


def test_pull_hf_happy_path_and_progress(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    cfg = b'{"model_type": "qwen2"}'
    weights = b"x" * 70000
    events: list[model_pull.PullProgress] = []
    seen_urls: list[str] = []
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(
        _hf_handler(config_bytes=cfg, weight_bytes=weights, seen_urls=seen_urls)
    )

    result = model_pull.pull_model(
        model_pull.PullRequest(HF_MODEL, "hf", cache_root, on_progress=events.append)
    )

    snap = (
        cache_root
        / "hf"
        / "hub"
        / "models--Qwen--Qwen2.5-0.5B-Instruct"
        / "snapshots"
        / "abc123def"
    )
    assert Path(result["path"]) == snap
    assert (snap / "config.json").read_bytes() == cfg
    assert (snap / "model.bin").read_bytes() == weights
    assert result["files"] == 2
    assert result["bytes"] == len(cfg) + len(weights)
    assert events and events[-1].percent == 100.0
    assert events[-1].files_done == 2
    assert not list(cache_root.glob(".staging-*"))
    assert any("Qwen/Qwen2.5-0.5B-Instruct" in u for u in seen_urls)
    assert not any("%2F" in u or "%2f" in u for u in seen_urls)


def test_pull_modelscope_happy_path_and_progress(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    cfg = b'{"arch": "qwen"}'
    weights = b"ms-weights" * 20
    events: list[model_pull.PullProgress] = []
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path.endswith("/repo/files"):
            return httpx.Response(
                200,
                json={
                    "Code": 200,
                    "Data": {
                        "LatestRevision": "v1.0.0",
                        "Files": [
                            {"Path": "sub", "Type": "tree"},
                            {
                                "Path": "config.json",
                                "Type": "blob",
                                "Size": len(cfg),
                                "Sha256": _sha256(cfg),
                            },
                            {
                                "Path": "model.bin",
                                "Type": "blob",
                                "Size": len(weights),
                                "Sha256": _sha256(weights),
                            },
                        ],
                    },
                },
            )
        if request.url.path.endswith("/repo"):
            fp = request.url.params.get("FilePath")
            if fp == "config.json":
                return httpx.Response(200, content=cfg)
            if fp == "model.bin":
                return httpx.Response(200, content=weights)
        return httpx.Response(404)

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(handler)
    result = model_pull.pull_model(
        model_pull.PullRequest(MS_MODEL, "modelscope", cache_root, on_progress=events.append)
    )

    snap = cache_root / "models" / "Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "v1.0.0"
    assert Path(result["path"]) == snap
    assert (snap / "config.json").read_bytes() == cfg
    assert (snap / "model.bin").read_bytes() == weights
    assert events and events[-1].percent == 100.0
    assert not list(cache_root.glob(".staging-*"))
    assert any("Qwen/Qwen2.5-0.5B-Instruct" in u for u in seen_urls)
    assert not any("%2F" in u or "%2f" in u for u in seen_urls)


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        ".",
        "..",
        "org/..",
        "../model",
        "org/name?x=1",
        "org/name#frag",
        "org/name%2fevil",
        "org/name@main",
        "org:name",
        "/org/name",
        "org/name/",
        "org//name",
        "a/b/c",
        "org\\name",
        "~org/name",
        "org/name space",
        "org/name\n",
        "-org/name",
        ".org/name",
    ],
)
def test_validate_strict_hub_id_rejects_invalid(bad_id: str) -> None:
    with pytest.raises(FtwError) as caught:
        model_pull.validate_strict_hub_id(bad_id)
    assert caught.value.code == EXIT_CONFIG


def test_validate_strict_hub_id_accepts_valid() -> None:
    assert model_pull.validate_strict_hub_id("Qwen/Qwen2.5-0.5B-Instruct") == (
        "Qwen/Qwen2.5-0.5B-Instruct"
    )
    assert model_pull.validate_strict_hub_id("single-model.v1") == "single-model.v1"
    quoted = model_pull.quote_hub_id("Org_1/Model-2.5")
    assert quoted == "Org_1/Model-2.5"
    assert "%2F" not in quoted and "%2f" not in quoted


@pytest.mark.parametrize("bad_rev", ["", ".", "..", "a/b", "rev?x=1", "rev\n", "x" * 129])
def test_validate_revision_rejects_user_and_upstream_invalid(
    tmp_path: Path, bad_rev: str
) -> None:
    with pytest.raises(FtwError) as caught:
        model_pull.validate_revision(bad_rev)
    assert caught.value.code == EXIT_CONFIG

    with pytest.raises(FtwError) as user_err:
        model_pull.pull_model(
            model_pull.PullRequest(HF_MODEL, "hf", tmp_path / "cache", revision=bad_rev)
        )
    assert user_err.value.code == EXIT_CONFIG

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler(revision=bad_rev))
    with pytest.raises(FtwError) as upstream_err:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", tmp_path / "cache"))
    assert upstream_err.value.code == EXIT_CONFIG
    assert not (tmp_path / "cache" / "hf").exists()


def test_bare_modelscope_domain_normalized_to_https(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(modelscope_domain="mirror.example.cn"))
    )
    assert model_pull.normalize_mirror_url("mirror.example.cn", "modelscope_domain") == (
        "https://mirror.example.cn"
    )
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path.endswith("/repo/files"):
            return httpx.Response(
                200,
                json={
                    "Data": {
                        "LatestRevision": "main",
                        "Files": [{"Path": "config.json", "Type": "blob", "Size": 2}],
                    }
                },
            )
        return httpx.Response(200, content=b"{}")

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(handler)
    model_pull.pull_model(
        model_pull.PullRequest(MS_MODEL, "modelscope", ws / "cache", root=ws)
    )
    assert seen and all(u.startswith("https://mirror.example.cn/") for u in seen)


def test_cross_origin_redirect_strips_authorization(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(hf_token=HF_SECRET))
    )
    seen_headers: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append((str(request.url), request.headers.get("authorization")))
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(
                200,
                json={"sha": "main", "siblings": [{"rfilename": "config.json", "size": 2}]},
            )
        if request.url.host == "huggingface.co":
            return httpx.Response(
                302, headers={"Location": "https://cdn.example.com/objects/config.json"}
            )
        return httpx.Response(200, content=b"{}")

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(handler)
    model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", ws / "cache", root=ws))

    cdn_calls = [item for item in seen_headers if "cdn.example.com" in item[0]]
    hf_calls = [item for item in seen_headers if "huggingface.co" in item[0]]
    assert hf_calls and hf_calls[0][1] == f"Bearer {HF_SECRET}"
    assert cdn_calls and cdn_calls[0][1] is None


def test_mirror_port_mismatch_not_exempt_and_strips_auth(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws,
        settings.SettingsPatch(
            hub=settings.HubPatch(hf_mirror="http://127.0.0.1:8080", hf_token=HF_SECRET)
        ),
    )
    assert model_pull.normalize_origin("http://127.0.0.1:8080") != model_pull.normalize_origin(
        "http://127.0.0.1:9999"
    )
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(
                200,
                json={"sha": "main", "siblings": [{"rfilename": "config.json", "size": 2}]},
            )
        if request.url.port == 8080:
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:9999/file"})
        return httpx.Response(200, content=b"{}")

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(handler)
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", ws / "cache", root=ws))
    assert caught.value.code == EXIT_SOURCE
    assert not any(":9999" in u for u in seen)


@pytest.mark.parametrize(
    ("target_url", "resolved_ip"),
    [
        ("http://127.0.0.1/x", None),
        ("http://10.0.0.5/x", None),
        ("http://169.254.169.254/latest/meta-data", None),
        ("http://[::1]/x", None),
        ("http://[::ffff:127.0.0.1]/x", None),
        ("http://0.0.0.0/x", None),
        ("https://evil.example/x", "127.0.0.1"),
        ("https://evil6.example/x", "::ffff:10.0.0.1"),
    ],
)
def test_redirect_to_private_or_loopback_ip_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_url: str,
    resolved_ip: str | None,
) -> None:
    if resolved_ip is not None:
        family = socket.AF_INET6 if ":" in resolved_ip else socket.AF_INET
        monkeypatch.setattr(
            model_pull.socket,
            "getaddrinfo",
            lambda host, *_a, **_kw: (
                [(family, socket.SOCK_STREAM, 6, "", (resolved_ip, 443))]
                if "evil" in str(host)
                else PUBLIC_ADDRINFO
            ),
        )
    hit_target = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal hit_target
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(
                200,
                json={"sha": "main", "siblings": [{"rfilename": "config.json", "size": 2}]},
            )
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"Location": target_url})
        hit_target = True
        return httpx.Response(200, content=b"{}")

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(handler)
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", tmp_path / "cache"))
    assert caught.value.code == EXIT_SOURCE
    assert hit_target is False


def test_env_only_loopback_endpoint_not_exempted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _make_workspace(tmp_path)
    monkeypatch.setenv(settings.HF_ENDPOINT_ENV, "http://127.0.0.1:8080")
    monkeypatch.setenv(settings.MODELSCOPE_ENDPOINT_ENV, "http://127.0.0.1:8080")
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler())

    for source in ("hf", "modelscope"):
        with pytest.raises(FtwError) as caught:
            model_pull.pull_model(
                model_pull.PullRequest(HF_MODEL, source, ws / "cache", root=ws)
            )
        assert caught.value.code == EXIT_SOURCE


def test_explicit_settings_mirror_origin_allowed(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(hf_mirror="http://127.0.0.1:8080"))
    )
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler())
    result = model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", ws / "cache", root=ws))
    assert (Path(result["path"]) / "config.json").is_file()


def test_redirect_exceeding_max_hops_rejected(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(
                200,
                json={"sha": "main", "siblings": [{"rfilename": "config.json", "size": 2}]},
            )
        hop = int(request.url.params.get("hop", "0"))
        target = f"https://huggingface.co/loop?hop={hop + 1}"
        return httpx.Response(302, headers={"Location": target})

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(handler)
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", tmp_path / "cache"))
    assert caught.value.code == EXIT_SOURCE


@pytest.mark.parametrize(
    "bad_rel",
    ["", "../evil", "/etc/passwd", "a\\b", "a\x00b", "~/x", "C:foo", "C:/foo"],
)
def test_path_traversal_and_symlink_target_rejected(tmp_path: Path, bad_rel: str) -> None:
    with pytest.raises(FtwError):
        model_pull.validate_rel_file_path(bad_rel)

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_cache = tmp_path / "link-cache"
    link_cache.symlink_to(real_dir)
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler())
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", link_cache))
    assert caught.value.code == EXIT_CONFIG


def test_sha256_mismatch_cleans_staging_and_preserves_old_snapshot(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    snap = (
        cache_root
        / "hf"
        / "hub"
        / "models--Qwen--Qwen2.5-0.5B-Instruct"
        / "snapshots"
        / "abc123def"
    )
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"old": true}', encoding="utf-8")

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler(weight_sha="0" * 64))
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", cache_root))
    assert caught.value.code == EXIT_SOURCE
    assert json.loads((snap / "config.json").read_text(encoding="utf-8")) == {"old": True}
    assert not list(cache_root.glob(".staging-*"))


def test_missing_config_json_rejected_before_download(tmp_path: Path) -> None:
    seen: list[str] = []
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(
        _hf_handler(include_config=False, seen_urls=seen)
    )
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", tmp_path / "cache"))
    assert caught.value.code == EXIT_SOURCE
    assert len(seen) == 1


def test_insufficient_disk_space_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        model_pull.shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(1000, 999, 1024),
    )
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler())
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", tmp_path / "cache"))
    assert caught.value.code == EXIT_SOURCE


def test_error_scrubs_secrets(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(hf_token=HF_SECRET))
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"unauthorized Bearer {HF_SECRET}")

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(handler)
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", ws / "cache", root=ws))
    assert caught.value.code == EXIT_SOURCE
    assert HF_SECRET not in caught.value.message
    assert HF_SECRET not in (caught.value.hint or "")


def test_on_progress_exception_does_not_fail_download(tmp_path: Path) -> None:
    def broken(_progress: model_pull.PullProgress) -> None:
        raise RuntimeError("observer failed")

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler())
    result = model_pull.pull_model(
        model_pull.PullRequest(HF_MODEL, "hf", tmp_path / "cache", on_progress=broken)
    )
    assert (Path(result["path"]) / "config.json").is_file()


def test_models_pull_and_validators_reexported(tmp_path: Path) -> None:
    assert models.validate_strict_hub_id("Qwen/Qwen2.5-0.5B-Instruct") == HF_MODEL
    assert models.validate_revision("main") == "main"
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler())
    result = models.pull(HF_MODEL, "hf", tmp_path / "cache")
    assert result["source"] == "hf"
    assert (Path(result["path"]) / "config.json").is_file()


class _CountingStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.yielded = 0

    def __iter__(self) -> Any:
        for chunk in self._chunks:
            self.yielded += 1
            yield chunk


class _ErrorReadStream(httpx.SyncByteStream):
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def __iter__(self) -> Any:
        if False:
            yield b""
        raise self._exc


def test_download_overshoot_aborts_and_cleans_staging(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    snap = (
        cache_root
        / "hf"
        / "hub"
        / "models--Qwen--Qwen2.5-0.5B-Instruct"
        / "snapshots"
        / "abc123def"
    )
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"old": true}', encoding="utf-8")
    chunk_size = model_pull.CHUNK_BYTES
    stream = _CountingStream([b"a" * chunk_size, b"b" * chunk_size, b"c" * chunk_size])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(
                200,
                json={
                    "sha": "abc123def",
                    "siblings": [
                        {"rfilename": "config.json", "size": 2},
                        {"rfilename": "model.bin", "size": chunk_size + 10},
                    ],
                },
            )
        if request.url.path.endswith("/config.json"):
            return httpx.Response(200, content=b"{}")
        return httpx.Response(200, stream=stream)

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(handler)
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", cache_root))
    assert caught.value.code == EXIT_SOURCE
    assert stream.yielded == 2
    assert json.loads((snap / "config.json").read_text(encoding="utf-8")) == {"old": True}
    assert not list(cache_root.glob(".staging-*"))


@pytest.mark.parametrize(
    ("mirror", "expected_trust_env"),
    [
        ("http://127.0.0.1:8080", False),
        ("http://localhost:8080", False),
        ("http://[::1]:8080", False),
        ("https://mirror.example.cn", True),
    ],
)
def test_loopback_mirror_disables_trust_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mirror: str,
    expected_trust_env: bool,
) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(hf_mirror=mirror))
    )
    seen_trust_env: list[Any] = []
    real_client = httpx.Client

    def spy_client(**kwargs: Any) -> httpx.Client:
        seen_trust_env.append(kwargs.get("trust_env"))
        return real_client(**kwargs)

    monkeypatch.setattr(model_pull.httpx, "Client", spy_client)
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler())
    model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", ws / "cache", root=ws))
    assert seen_trust_env == [expected_trust_env]


def test_manifest_size_limit_and_error_read_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert model_pull.MAX_MANIFEST_BYTES == 16 * 1024 * 1024
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(hf_token=HF_SECRET))
    )
    chunk_size = model_pull.CHUNK_BYTES
    monkeypatch.setattr(model_pull, "MAX_MANIFEST_BYTES", chunk_size)
    oversized = _CountingStream([b"x" * chunk_size, b"y" * chunk_size, b"z" * chunk_size])
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(
        lambda _req: httpx.Response(200, stream=oversized)
    )
    with pytest.raises(FtwError) as cap_err:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", ws / "cache", root=ws))
    assert cap_err.value.code == EXIT_SOURCE
    assert oversized.yielded == 2

    monkeypatch.setattr(model_pull, "MAX_MANIFEST_BYTES", 16 * 1024 * 1024)

    def err_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(
                200,
                json={"sha": "main", "siblings": [{"rfilename": "config.json", "size": 2}]},
            )
        return httpx.Response(
            500, stream=_ErrorReadStream(httpx.ReadError(f"boom {HF_SECRET}"))
        )

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(err_handler)
    with pytest.raises(FtwError) as read_err:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", ws / "cache", root=ws))
    assert read_err.value.code == EXIT_SOURCE
    assert HF_SECRET not in read_err.value.message
    assert HF_SECRET not in (read_err.value.hint or "")


@pytest.mark.parametrize("bad_rev", [123, True, False, ["main"]])
def test_manifest_rejects_non_string_revision(tmp_path: Path, bad_rev: Any) -> None:
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(
        lambda _req: httpx.Response(
            200, json={"sha": bad_rev, "siblings": [{"rfilename": "config.json"}]}
        )
    )
    with pytest.raises(FtwError) as hf_err:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", tmp_path / "hf-cache"))
    assert hf_err.value.code == EXIT_CONFIG

    for key in ("LatestRevision", "Revision"):
        model_pull.HTTP_TRANSPORT = httpx.MockTransport(
            lambda _req, k=key: httpx.Response(
                200, json={"Data": {k: bad_rev, "Files": [{"Path": "config.json"}]}}
            )
        )
        with pytest.raises(FtwError) as ms_err:
            model_pull.pull_model(
                model_pull.PullRequest(MS_MODEL, "modelscope", tmp_path / "ms-cache")
            )
        assert ms_err.value.code == EXIT_CONFIG


def test_manifest_rejects_duplicate_rel_path(tmp_path: Path) -> None:
    model_pull.HTTP_TRANSPORT = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={
                "sha": "main",
                "siblings": [{"rfilename": "config.json"}, {"rfilename": "config.json"}],
            },
        )
    )
    with pytest.raises(FtwError) as hf_err:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", tmp_path / "hf-cache"))
    assert hf_err.value.code == EXIT_SOURCE

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={
                "Data": {
                    "LatestRevision": "main",
                    "Files": [
                        {"Path": "config.json", "Type": "blob"},
                        {"Name": "config.json", "Type": "blob"},
                    ],
                }
            },
        )
    )
    with pytest.raises(FtwError) as ms_err:
        model_pull.pull_model(
            model_pull.PullRequest(MS_MODEL, "modelscope", tmp_path / "ms-cache")
        )
    assert ms_err.value.code == EXIT_SOURCE


def test_normalize_origin_rejects_port_zero() -> None:
    with pytest.raises(FtwError) as caught:
        model_pull.normalize_origin("http://example.com:0/x")
    assert caught.value.code == EXIT_CONFIG


def test_on_progress_exception_scrubs_secrets(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(hf_token=HF_SECRET))
    )

    def broken(_progress: model_pull.PullProgress) -> None:
        raise RuntimeError(f"observer failed with {HF_SECRET}")

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(_hf_handler())
    with caplog.at_level("WARNING", logger=model_pull.LOGGER.name):
        result = model_pull.pull_model(
            model_pull.PullRequest(HF_MODEL, "hf", ws / "cache", root=ws, on_progress=broken)
        )
    assert (Path(result["path"]) / "config.json").is_file()
    assert "observer failed" in caplog.text
    assert HF_SECRET not in caplog.text


def test_download_http_500_bounds_error_detail_read(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(hf_token=HF_SECRET))
    )
    assert model_pull.MAX_ERROR_BYTES == 1024
    first_chunk = f"server error {HF_SECRET} ".encode().ljust(512, b"a")
    huge_stream = _CountingStream([first_chunk, *(b"b" * 512 for _ in range(9))])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(
                200,
                json={"sha": "main", "siblings": [{"rfilename": "config.json", "size": 2}]},
            )
        return httpx.Response(500, stream=huge_stream)

    model_pull.HTTP_TRANSPORT = httpx.MockTransport(handler)
    with pytest.raises(FtwError) as caught:
        model_pull.pull_model(model_pull.PullRequest(HF_MODEL, "hf", ws / "cache", root=ws))
    assert caught.value.code == EXIT_SOURCE
    assert huge_stream.yielded == 2
    hint = caught.value.hint or ""
    assert "server error" in hint
    assert len(hint) <= model_pull.MAX_ERROR_DETAIL
    assert HF_SECRET not in hint
