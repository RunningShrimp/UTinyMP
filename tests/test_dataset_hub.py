"""dataset_hub.py 离线单测：协议注册表、无环 DAG、归一化 LICENSE_DENY 与双源适配器。"""

from __future__ import annotations

import ast
import gzip
import io
import json
import socket
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
import openpyxl
import pytest

from ftflow.agent import dataset_hub
from ftflow.core import model_pull, settings
from ftflow.core.errors import EXIT_CONFIG, EXIT_SOURCE, FtwError
from ftflow.core.workspace import init_workspace

PUBLIC_ADDRINFO = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
HF_SECRET = "hf_super_secret_token_987654"
MS_SECRET = "ms_super_secret_token_123456"


@pytest.fixture(autouse=True)
def _offline_dns_and_transport(monkeypatch: pytest.MonkeyPatch) -> Any:
    """所有用例零外网：DNS 固定到公网测试 IP，结束复位 HTTP_TRANSPORT。"""
    monkeypatch.setattr(model_pull.socket, "getaddrinfo", lambda *_a, **_kw: PUBLIC_ADDRINFO)
    yield
    dataset_hub.HTTP_TRANSPORT = None


def _make_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    init_workspace(ws, "ws")
    return ws


def _xlsx_bytes(rows: list[list[Any]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


# --- DAG 与注册表 ---------------------------------------------------------------


def test_dataset_hub_has_no_search_or_collect_imports() -> None:
    """严格无环 DAG：dataset_hub.py 不得导入 search.py 或 collect.py。"""
    src = Path(dataset_hub.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"search", "collect", "ftflow.agent.search", "ftflow.agent.collect"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported.add(mod)
            for alias in node.names:
                imported.add(f"{mod}.{alias.name}" if mod else alias.name)
    assert not (imported & forbidden), f"forbidden imports found: {imported & forbidden}"


def test_list_adapters_and_planned_slots(tmp_path: Path) -> None:
    adapters = dataset_hub.list_adapters()
    ids = [item["id"] for item in adapters]
    assert ids == ["modelscope", "hf", "opendatalab", "kaggle"]
    by_id = {item["id"]: item for item in adapters}
    assert by_id["modelscope"]["available"] is True
    assert by_id["hf"]["available"] is True
    assert by_id["opendatalab"]["available"] is False
    assert by_id["opendatalab"]["requires_token"] is True
    assert by_id["kaggle"]["available"] is False
    assert by_id["kaggle"]["requires_token"] is True

    for slot_id in ("opendatalab", "kaggle"):
        slot = dataset_hub.get_adapter(slot_id)
        with pytest.raises(FtwError) as err1:
            slot.search("q", dataset_hub.HubSearchOptions())
        assert err1.value.code == EXIT_CONFIG
        with pytest.raises(FtwError) as err2:
            slot.preview("org/ds", dataset_hub.HubPreviewOptions())
        assert err2.value.code == EXIT_CONFIG
        with pytest.raises(FtwError) as err3:
            slot.download("org/ds", tmp_path / slot_id, dataset_hub.HubDownloadOptions())
        assert err3.value.code == EXIT_CONFIG

    with pytest.raises(FtwError) as unknown_err:
        dataset_hub.get_adapter("huggingface")
    assert unknown_err.value.code == EXIT_CONFIG


# --- 归一化与复合 SPDX LICENSE_DENY --------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected_match"),
    [
        ("CC BY-NC 4.0", "cc-by-nc-4.0"),
        ("cc_by_nc_sa_4.0", "cc-by-nc-sa-4.0"),
        ("gplv3", "gpl-3.0"),
        ("AGPLv3", "agpl-3.0"),
        ("AGPL-3.0-only", "agpl-3.0"),
        ("lgplv3", "lgpl-3.0"),
        ("non commercial", "non-commercial"),
        ("research only", "research-only"),
        ("proprietary", "proprietary"),
        (["mit", "cc-by-nc-4.0"], "cc-by-nc-4.0"),
        ("MIT AND CC-BY-NC-4.0", "cc-by-nc-4.0"),
        ("(Apache-2.0 OR GPL-3.0)", "gpl-3.0"),
        ("mit, cc-by-nc-4.0", "cc-by-nc-4.0"),
        ("mit; agplv3", "agpl-3.0"),
        ("license:cc-by-nc-4.0", "cc-by-nc-4.0"),
    ],
)
def test_is_denied_license_matrix_denied(raw: Any, expected_match: str) -> None:
    denied, matches = dataset_hub.is_denied_license(raw)
    assert denied is True
    assert expected_match in matches


@pytest.mark.parametrize(
    "raw",
    ["MIT", "Apache-2.0", "CC-BY-4.0", "unknown", "", None, ["MIT", "Apache-2.0"]],
)
def test_is_denied_license_matrix_allowed_or_unknown(raw: Any) -> None:
    denied, matches = dataset_hub.is_denied_license(raw)
    assert denied is False
    assert matches == []


def test_normalize_license_composite_tokens() -> None:
    assert dataset_hub.normalize_license("(Apache-2.0 OR GPL-3.0)") == ["apache-2.0", "gpl-3.0"]
    assert dataset_hub.normalize_license(["MIT", "CC BY-NC 4.0"]) == ["mit", "cc-by-nc-4.0"]
    assert dataset_hub.normalize_license("mit; agplv3") == ["mit", "agpl-3.0"]


# --- 安全校验：hub ID、revision、origin/SSRF、trust_env、脱敏、大小上限 ---------


@pytest.mark.parametrize(
    "bad_id",
    ["../evil", "a/b/c", "a/b?x=1", "a/b#frag", "a/b%2f", "org@host/ds", "org:80/ds", "", "."],
)
def test_strict_hub_id_rejected_before_http(bad_id: str, tmp_path: Path) -> None:
    called = False

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(handler)
    for source in ("hf", "modelscope"):
        adapter = dataset_hub.get_adapter(source)
        with pytest.raises(FtwError) as err:
            adapter.preview(bad_id, dataset_hub.HubPreviewOptions())
        assert err.value.code == EXIT_CONFIG
        with pytest.raises(FtwError) as err2:
            adapter.download(bad_id, tmp_path / source, dataset_hub.HubDownloadOptions())
        assert err2.value.code == EXIT_CONFIG
    assert called is False


def test_invalid_user_and_upstream_revision_rejected(tmp_path: Path) -> None:
    called = False

    def no_call(_req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(no_call)
    hf = dataset_hub.get_adapter("hf")
    with pytest.raises(FtwError) as err:
        hf.download("org/ds", tmp_path / "u", dataset_hub.HubDownloadOptions(revision="../bad"))
    assert err.value.code == EXIT_CONFIG
    assert called is False

    seen_urls: list[str] = []

    def bad_upstream_rev(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        if req.url.path.startswith("/api/datasets/"):
            return httpx.Response(
                200, json={"sha": "../escape", "siblings": [{"rfilename": "a.jsonl"}]}
            )
        if req.url.path.startswith("/api/v1/datasets/"):
            return httpx.Response(
                200,
                json={
                    "Code": 200,
                    "Data": {"LatestRevision": "a/b", "Files": [{"Path": "a.jsonl"}]},
                },
            )
        return httpx.Response(404)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(bad_upstream_rev)
    with pytest.raises(FtwError) as hf_err:
        hf.download("org/ds", tmp_path / "hf", dataset_hub.HubDownloadOptions())
    assert hf_err.value.code == EXIT_CONFIG
    assert not any("resolve" in u for u in seen_urls)

    ms = dataset_hub.get_adapter("modelscope")
    with pytest.raises(FtwError) as ms_err:
        ms.download("org/ds", tmp_path / "ms", dataset_hub.HubDownloadOptions())
    assert ms_err.value.code == EXIT_CONFIG
    assert not any("FilePath=" in u for u in seen_urls)


def test_bare_modelscope_domain_prepends_https(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(modelscope_domain="ms.mirror.example"))
    )
    seen_urls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(200, json={"Code": 200, "Data": {"Datasets": []}})

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(handler)
    ms = dataset_hub.get_adapter("modelscope")
    assert ms.search("qa", dataset_hub.HubSearchOptions(root=ws)) == []
    assert seen_urls and seen_urls[0].startswith("https://ms.mirror.example/api/v1/datasets")


def test_cross_origin_redirect_strips_auth_and_port_mismatch_ssrf_blocked(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws,
        settings.SettingsPatch(
            hub=settings.HubPatch(hf_mirror="http://127.0.0.1:8080", hf_token=HF_SECRET)
        ),
    )

    seen_auth: dict[str, str | None] = {}

    def redirect_cdn(req: httpx.Request) -> httpx.Response:
        seen_auth[str(req.url)] = req.headers.get("authorization")
        if req.url.host == "127.0.0.1" and req.url.port == 8080:
            if req.url.path.startswith("/api/datasets/"):
                return httpx.Response(
                    200,
                    json={"sha": "rev1", "siblings": [{"rfilename": "data.jsonl"}]},
                )
            return httpx.Response(302, headers={"Location": "https://cdn.example.org/data.jsonl"})
        return httpx.Response(200, content=b'{"q":"1","a":"2"}\n')

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(redirect_cdn)
    hf = dataset_hub.get_adapter("hf")
    res = hf.download("org/ds", tmp_path / "dl", dataset_hub.HubDownloadOptions(root=ws))
    assert res["bytes"] == len(b'{"q":"1","a":"2"}\n')
    api_url = "http://127.0.0.1:8080/api/datasets/org/ds?blobs=true"
    assert seen_auth[api_url] == f"Bearer {HF_SECRET}"
    assert seen_auth["https://cdn.example.org/data.jsonl"] is None

    def redirect_other_port(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/api/datasets/"):
            return httpx.Response(
                200, json={"sha": "rev1", "siblings": [{"rfilename": "data.jsonl"}]}
            )
        return httpx.Response(302, headers={"Location": "http://127.0.0.1:9999/data.jsonl"})

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(redirect_other_port)
    dest = tmp_path / "dl2"
    with pytest.raises(FtwError) as err:
        hf.download("org/ds", dest, dataset_hub.HubDownloadOptions(root=ws))
    assert err.value.code == EXIT_SOURCE
    assert "私网或回环" in err.value.message


def test_env_only_loopback_endpoint_is_not_exempt_from_ssrf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _make_workspace(tmp_path)
    monkeypatch.setenv(settings.HF_ENDPOINT_ENV, "http://127.0.0.1:8080")
    monkeypatch.setenv(settings.MODELSCOPE_ENDPOINT_ENV, "http://127.0.0.1:8081")
    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(lambda _r: httpx.Response(200, json=[]))

    for source in ("hf", "modelscope"):
        with pytest.raises(FtwError) as err:
            dataset_hub.get_adapter(source).search("x", dataset_hub.HubSearchOptions(root=ws))
        assert err.value.code == EXIT_SOURCE
        assert "私网或回环" in err.value.message


def test_loopback_mirror_disables_trust_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws, settings.SettingsPatch(hub=settings.HubPatch(hf_mirror="http://127.0.0.1:8080"))
    )
    captured_trust_env: list[bool] = []
    real_init = httpx.Client.__init__

    def spy_init(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        captured_trust_env.append(bool(kwargs.get("trust_env", True)))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", spy_init)
    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(lambda _r: httpx.Response(200, json=[]))
    dataset_hub.get_adapter("hf").search("x", dataset_hub.HubSearchOptions(root=ws))
    assert captured_trust_env == [False]


def test_oversized_json_and_preview_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dataset_hub, "MAX_JSON_BYTES", 64)
    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(
        lambda _r: httpx.Response(200, content=b"{" + b"a" * 200 + b"}")
    )
    with pytest.raises(FtwError) as err:
        dataset_hub.get_adapter("hf").search("q", dataset_hub.HubSearchOptions())
    assert err.value.code == EXIT_SOURCE
    assert "大小上限" in err.value.message

    monkeypatch.setattr(dataset_hub, "MAX_JSON_BYTES", 4 * 1024 * 1024)
    monkeypatch.setattr(dataset_hub, "MAX_PREVIEW_BYTES", 64)

    def big_json_preview(req: httpx.Request) -> httpx.Response:
        if req.url.host == "datasets-server.huggingface.co":
            return httpx.Response(404, text="missing")
        if req.url.path.startswith("/api/datasets/"):
            return httpx.Response(
                200, json={"sha": "main", "siblings": [{"rfilename": "data.json"}]}
            )
        return httpx.Response(200, content=b'[{"a":"' + b"x" * 200 + b'"}]')

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(big_json_preview)
    with pytest.raises(FtwError) as perr:
        dataset_hub.get_adapter("hf").preview("org/ds", dataset_hub.HubPreviewOptions())
    assert perr.value.code == EXIT_SOURCE
    assert "大小上限" in perr.value.message


def test_secret_scrubbing_on_http_error(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(
        ws,
        settings.SettingsPatch(
            hub=settings.HubPatch(hf_token=HF_SECRET, modelscope_token=MS_SECRET)
        ),
    )

    def failing_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"boom bearer {HF_SECRET} {MS_SECRET}", request=req)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(failing_handler)
    with pytest.raises(FtwError) as err:
        dataset_hub.get_adapter("hf").search("qa", dataset_hub.HubSearchOptions(root=ws))
    assert HF_SECRET not in err.value.message
    assert HF_SECRET not in (err.value.hint or "")

    def status_err(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"bad token {MS_SECRET}")

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(status_err)
    with pytest.raises(FtwError) as err2:
        dataset_hub.get_adapter("modelscope").search("qa", dataset_hub.HubSearchOptions(root=ws))
    assert MS_SECRET not in err2.value.message
    assert MS_SECRET not in (err2.value.hint or "")


def test_symlink_dest_and_partial_download_cleanup(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)
    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(lambda _r: httpx.Response(200, json={}))
    with pytest.raises(FtwError) as err:
        dataset_hub.get_adapter("hf").download(
            "org/ds", link_dir, dataset_hub.HubDownloadOptions()
        )
    assert err.value.code == EXIT_CONFIG

    def overflow_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/api/datasets/"):
            return httpx.Response(
                200, json={"sha": "rev1", "siblings": [{"rfilename": "a.jsonl"}]}
            )
        return httpx.Response(200, content=b'{"a":1}\n' * 50)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(overflow_handler)
    dest = tmp_path / "partial"
    with pytest.raises(FtwError) as oerr:
        dataset_hub.get_adapter("hf").download(
            "org/ds", dest, dataset_hub.HubDownloadOptions(max_bytes=20)
        )
    assert oerr.value.code == EXIT_SOURCE
    assert not any(p.is_file() for p in dest.rglob("*"))


# --- HuggingFace 适配器 ---------------------------------------------------------


def test_hf_search_preserves_list_license_and_quotes_id() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(str(req.url))
        return httpx.Response(
            200,
            json=[
                {
                    "id": "acme/multi",
                    "downloads": 1200,
                    "lastModified": "2026-12-01T00:00:00Z",
                    "cardData": {"license": ["mit", "cc-by-nc-4.0"]},
                },
                {
                    "id": "acme/tagged",
                    "tags": ["task_categories:text-generation", "license:Apache-2.0"],
                },
            ],
        )

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(handler)
    cards = dataset_hub.get_adapter("hf").search("acme", dataset_hub.HubSearchOptions(limit=10))
    assert seen[0].startswith("https://huggingface.co/api/datasets?")
    assert "search=acme" in seen[0] and "limit=10" in seen[0]
    assert cards[0]["license"] == ["mit", "cc-by-nc-4.0"]
    assert cards[0]["collect_type"] == "hf"
    assert cards[1]["license"] == "Apache-2.0"
    assert cards[0]["evidence"] == "https://huggingface.co/datasets/acme/multi"


def test_hf_preview_datasets_server_and_raw_fallback(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    settings.update_settings(ws, settings.SettingsPatch(hub=settings.HubPatch(hf_token=HF_SECRET)))
    ds_server_auth: list[str | None] = []

    def ds_server_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "datasets-server.huggingface.co":
            ds_server_auth.append(req.headers.get("authorization"))
        if req.url.path == "/splits":
            return httpx.Response(
                200,
                json={
                    "splits": [
                        {"dataset": "acme/ds", "config": "default", "split": "validation"},
                        {"dataset": "acme/ds", "config": "default", "split": "train"},
                    ]
                },
            )
        if req.url.path == "/first-rows":
            params = parse_qs(req.url.query.decode())
            assert params["split"] == ["train"]
            rows = [{"row_idx": i, "row": {"q": f"q{i}", "a": f"a{i}"}} for i in range(25)]
            return httpx.Response(
                200,
                json={"features": [{"name": "q"}, {"name": "a"}], "rows": rows, "truncated": False},
            )
        if req.url.path == "/api/datasets/acme/ds":
            return httpx.Response(
                200, json={"sha": "abc123", "cardData": {"license": "CC BY-NC 4.0"}}
            )
        return httpx.Response(404)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(ds_server_handler)
    preview = dataset_hub.get_adapter("hf").preview(
        "acme/ds", dataset_hub.HubPreviewOptions(limit=20, root=ws)
    )
    assert preview["row_count"] == 20
    assert len(preview["rows"]) == 20
    assert preview["columns"] == ["q", "a"]
    assert preview["split"] == "train"
    assert preview["truncated"] is True
    assert preview["license_denied"] is True
    assert "cc-by-nc-4.0" in preview["license_denied_matches"]
    assert ds_server_auth == [None, None]

    # datasets-server 503 → 回退原始文件有界流式读取
    def fallback_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "datasets-server.huggingface.co":
            return httpx.Response(503, text="unavailable")
        if req.url.path == "/api/datasets/acme/raw":
            return httpx.Response(
                200,
                json={
                    "sha": "rev42",
                    "cardData": {"license": "MIT"},
                    "siblings": [{"rfilename": "data/train.jsonl"}],
                },
            )
        if req.url.path == "/acme/raw/resolve/rev42/data/train.jsonl":
            body = "".join(json.dumps({"q": f"q{i}", "a": f"a{i}"}) + "\n" for i in range(30))
            return httpx.Response(200, content=body.encode("utf-8"))
        return httpx.Response(404)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(fallback_handler)
    fb = dataset_hub.get_adapter("hf").preview("acme/raw", dataset_hub.HubPreviewOptions(limit=20))
    assert fb["row_count"] == 20
    assert fb["revision"] == "rev42"
    assert fb["license"] == "MIT"
    assert fb["license_denied"] is False
    assert fb["truncated"] is True


def test_hf_download_raw_formats(tmp_path: Path) -> None:
    jsonl_body = b'{"q":"1","a":"2"}\n{"q":"3","a":"4"}\n'
    gz_body = gzip.compress(jsonl_body)
    csv_body = b"q,a\n1,2\n3,4\n"
    xlsx_body = _xlsx_bytes([["q", "a"], ["1", "2"]])

    cases = [
        ("train.jsonl", jsonl_body, "jsonl"),
        ("train.csv", csv_body, "csv"),
        ("train.jsonl.gz", gz_body, "jsonl.gz"),
        ("train.xlsx", xlsx_body, "xlsx"),
    ]
    for filename, payload, expected_fmt in cases:
        def handler(
            req: httpx.Request, fname: str = filename, data: bytes = payload
        ) -> httpx.Response:
            if req.url.path.startswith("/api/datasets/"):
                return httpx.Response(
                    200, json={"sha": "rev1", "siblings": [{"rfilename": fname}]}
                )
            if req.url.path.endswith(f"/{fname}"):
                return httpx.Response(200, content=data)
            return httpx.Response(404)

        dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(handler)
        dest = tmp_path / expected_fmt.replace(".", "_")
        result = dataset_hub.get_adapter("hf").download(
            "acme/raw", dest, dataset_hub.HubDownloadOptions()
        )
        assert result["mode"] == "raw"
        assert result["format"] == expected_fmt
        assert (dest / filename).read_bytes() == payload


def test_hf_download_parquet_only_pagination_and_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_lengths: list[str] = []

    def paged_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/api/datasets/"):
            return httpx.Response(
                200, json={"sha": "p1", "siblings": [{"rfilename": "data/train-00000.parquet"}]}
            )
        if req.url.path == "/splits":
            return httpx.Response(
                200,
                json={"splits": [{"dataset": "acme/pq", "config": "default", "split": "train"}]},
            )
        if req.url.path == "/rows":
            q = parse_qs(req.url.query.decode())
            seen_lengths.append(q["length"][0])
            offset = int(q["offset"][0])
            count = 100 if offset == 0 else 20
            rows = [{"row_idx": offset + i, "row": {"i": offset + i}} for i in range(count)]
            return httpx.Response(
                200, json={"rows": rows, "num_rows_total": 120, "truncated": offset >= 100}
            )
        return httpx.Response(404)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(paged_handler)
    dest = tmp_path / "pq_ok"
    res = dataset_hub.get_adapter("hf").download(
        "acme/pq", dest, dataset_hub.HubDownloadOptions()
    )
    assert res["mode"] == "parquet_rows"
    assert res["format"] == "jsonl"
    assert res["rows"] == 120
    assert res["truncated"] is True
    assert seen_lengths == ["100", "100"]
    out_file = dest / res["primary_file"]
    assert len(out_file.read_text(encoding="utf-8").splitlines()) == 120

    # MAX_PARQUET_ROWS 上限截断
    monkeypatch.setattr(dataset_hub, "MAX_PARQUET_ROWS", 150)
    dest_cap = tmp_path / "pq_cap"
    def infinite_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/api/datasets/"):
            return httpx.Response(
                200, json={"sha": "p1", "siblings": [{"rfilename": "train.parquet"}]}
            )
        if req.url.path == "/splits":
            return httpx.Response(
                200,
                json={"splits": [{"dataset": "acme/pq", "config": "default", "split": "train"}]},
            )
        if req.url.path == "/rows":
            q = parse_qs(req.url.query.decode())
            offset = int(q["offset"][0])
            rows = [{"row_idx": offset + i, "row": {"i": offset + i}} for i in range(100)]
            return httpx.Response(
                200, json={"rows": rows, "num_rows_total": 1000, "truncated": False}
            )
        return httpx.Response(404)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(infinite_handler)
    cap_res = dataset_hub.get_adapter("hf").download(
        "acme/pq", dest_cap, dataset_hub.HubDownloadOptions()
    )
    assert cap_res["rows"] == 150
    assert cap_res["truncated"] is True

    # max_bytes 溢出 → 清理部分文件
    monkeypatch.setattr(dataset_hub, "MAX_PARQUET_ROWS", 50_000)
    dest_bytes = tmp_path / "pq_bytes"
    with pytest.raises(FtwError) as berr:
        dataset_hub.get_adapter("hf").download(
            "acme/pq", dest_bytes, dataset_hub.HubDownloadOptions(max_bytes=50)
        )
    assert berr.value.code == EXIT_SOURCE
    assert not any(p.is_file() for p in dest_bytes.rglob("*"))

    # HTTP 429 明确限流报错不挂起
    def rate_limit_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/api/datasets/"):
            return httpx.Response(
                200, json={"sha": "p1", "siblings": [{"rfilename": "train.parquet"}]}
            )
        if req.url.path == "/splits":
            return httpx.Response(
                200,
                json={"splits": [{"dataset": "acme/pq", "config": "default", "split": "train"}]},
            )
        return httpx.Response(429, text="Too Many Requests")

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(rate_limit_handler)
    with pytest.raises(FtwError) as rl_err:
        dataset_hub.get_adapter("hf").download(
            "acme/pq", tmp_path / "pq_429", dataset_hub.HubDownloadOptions()
        )
    assert rl_err.value.code == EXIT_SOURCE
    assert "429" in rl_err.value.message

    # 空 splits
    def empty_splits_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/api/datasets/"):
            return httpx.Response(
                200, json={"sha": "p1", "siblings": [{"rfilename": "train.parquet"}]}
            )
        if req.url.path == "/splits":
            return httpx.Response(200, json={"splits": []})
        return httpx.Response(404)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(empty_splits_handler)
    with pytest.raises(FtwError) as emp_err:
        dataset_hub.get_adapter("hf").download(
            "acme/pq", tmp_path / "pq_empty", dataset_hub.HubDownloadOptions()
        )
    assert emp_err.value.code == EXIT_SOURCE


# --- ModelScope 适配器 ----------------------------------------------------------


def test_modelscope_search_preview_and_download(tmp_path: Path) -> None:
    jsonl_body = "".join(
        json.dumps({"prompt": f"p{i}", "resp": f"r{i}"}) + "\n" for i in range(25)
    ).encode("utf-8")

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/datasets":
            return httpx.Response(
                200,
                json={
                    "Code": 200,
                    "Data": {
                        "Datasets": [
                            {
                                "Path": "qwen",
                                "Name": "tickets",
                                "License": "Apache-2.0",
                                "RowCount": 500,
                                "FileSize": 2048,
                                "Downloads": 88,
                                "LastUpdatedTime": "2026-12-01",
                                "ChineseName": "工单问答",
                            }
                        ]
                    },
                },
            )
        if req.url.path == "/api/v1/datasets/qwen/tickets/repo/files":
            return httpx.Response(
                200,
                json={
                    "Code": 200,
                    "Data": {
                        "LatestRevision": "master",
                        "License": "Apache-2.0",
                        "Files": [
                            {"Type": "tree", "Path": "data"},
                            {"Type": "blob", "Path": "data/train.jsonl", "Size": len(jsonl_body)},
                        ],
                    },
                },
            )
        if req.url.path == "/api/v1/datasets/qwen/tickets/repo":
            return httpx.Response(200, content=jsonl_body)
        return httpx.Response(404)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(handler)
    ms = dataset_hub.get_adapter("modelscope")
    cards = ms.search("工单", dataset_hub.HubSearchOptions(limit=5))
    assert len(cards) == 1
    assert cards[0]["dataset_id"] == "qwen/tickets"
    assert cards[0]["license"] == "Apache-2.0"
    assert cards[0]["rows"] == 500
    assert cards[0]["est_bytes"] == 2048

    preview = ms.preview("qwen/tickets", dataset_hub.HubPreviewOptions(limit=20))
    assert preview["row_count"] == 20
    assert preview["truncated"] is True
    assert preview["license"] == "Apache-2.0"
    assert preview["columns"] == ["prompt", "resp"]

    dest = tmp_path / "ms_dl"
    dl = ms.download("qwen/tickets", dest, dataset_hub.HubDownloadOptions())
    assert dl["mode"] == "raw"
    assert dl["revision"] == "master"
    assert (dest / "data/train.jsonl").read_bytes() == jsonl_body


def test_modelscope_rejects_traversal_in_repo_files(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/repo/files"):
            return httpx.Response(
                200,
                json={
                    "Code": 200,
                    "Data": {"LatestRevision": "master", "Files": [{"Path": "../secret.jsonl"}]},
                },
            )
        return httpx.Response(404)

    dataset_hub.HTTP_TRANSPORT = httpx.MockTransport(handler)
    with pytest.raises(FtwError) as err:
        dataset_hub.get_adapter("modelscope").download(
            "qwen/evil", tmp_path / "ms_evil", dataset_hub.HubDownloadOptions()
        )
    assert err.value.code == EXIT_SOURCE
