"""评测命令：生成物缺失报错、解释器由 FTFLOW_PYTHON 决定；生成物的输入校验。"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ftflow.core import runner
from ftflow.core.errors import FtwError
from ftflow.core.workspace import init_workspace, new_project


def make(tmp_path: Path) -> Path:
    init_workspace(tmp_path, "ws")
    return new_project(tmp_path, "demo", "客服售后", None)


def test_eval_script_is_generated(tmp_path: Path) -> None:
    project = make(tmp_path)
    assert (project / "eval.py").is_file()


def test_describe_eval_uses_env_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    kind, command, argv = runner.describe_eval(project)
    assert kind == "eval.compare"
    assert argv == ["/fake/python", "eval.py"]
    assert command == "/fake/python eval.py"


def test_describe_eval_resolves_newest_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """训练把 adapter 写进 artifacts/adapters/exp-NNN；不显式给时要解析最新那份。"""
    project = make(tmp_path)
    base = project / "artifacts" / "adapters"
    (base / "exp-001").mkdir(parents=True)
    (base / "exp-001" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (base / "exp-002").mkdir(parents=True)
    (base / "exp-002" / "adapter_config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    _, _, argv = runner.describe_eval(project)
    assert argv == ["/fake/python", "eval.py", "--adapter", "artifacts/adapters/exp-002"]


def test_describe_eval_skips_exp_dir_without_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """没有 adapter_config.json 的 exp 目录不算 adapter，不猜。"""
    project = make(tmp_path)
    base = project / "artifacts" / "adapters"
    (base / "exp-001").mkdir(parents=True)
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    _, _, argv = runner.describe_eval(project)
    assert argv == ["/fake/python", "eval.py"]


def test_describe_eval_explicit_adapter_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """显式给的 adapter 路径优先，不做自动解析。"""
    project = make(tmp_path)
    base = project / "artifacts" / "adapters"
    (base / "exp-001").mkdir(parents=True)
    (base / "exp-001" / "adapter_config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    _, _, argv = runner.describe_eval(project, "experiments/sweeps/k/exp-001/adapter")
    assert argv == ["/fake/python", "eval.py", "--adapter", "experiments/sweeps/k/exp-001/adapter"]


def test_missing_eval_script_is_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make(tmp_path)
    (project / "eval.py").unlink()
    monkeypatch.delenv("FTFLOW_PYTHON", raising=False)
    with pytest.raises(FtwError) as caught:
        runner.describe_eval(project)
    assert caught.value.code == 2


def test_describe_for_kind_routes_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    kind, _, _ = runner.describe_for_kind(project, "eval.compare")
    assert kind == "eval.compare"


def test_describe_serve_builds_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    kind, command, argv = runner.describe_serve(project, 8123)
    assert kind == "serve.http"
    assert argv == ["/fake/python", "serve/app.py", "--port", "8123"]
    assert command.endswith("--port 8123")


def test_serve_rejects_bad_port(tmp_path: Path) -> None:
    project = make(tmp_path)
    with pytest.raises(FtwError) as caught:
        runner.describe_serve(project, 70000)
    assert caught.value.code == 2


def test_eval_script_accepts_adapter_option(tmp_path: Path) -> None:
    """sweep 的 adapter 在 experiments/sweeps/<key>/exp-NNN/，评测要能指过去。"""
    project = make(tmp_path)
    body = (project / "eval.py").read_text(encoding="utf-8")
    assert '"--adapter"' in body
    assert 'DEFAULT_ADAPTER = "artifacts/adapters"' in body


def _stub_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """生成物依赖 torch/transformers/peft；测试只关心请求校验，装桩即可。"""
    torch = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> bool:
            return False

    torch.no_grad = _NoGrad  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(
        OutOfMemoryError=RuntimeError, is_available=lambda: False
    )  # type: ignore[attr-defined]
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    peft = types.ModuleType("peft")
    peft.PeftModel = type("PeftModel", (), {})  # type: ignore[attr-defined]
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = type("AutoModelForCausalLM", (), {})  # type: ignore[attr-defined]
    transformers.AutoTokenizer = type("AutoTokenizer", (), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def serve_client(project: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    _stub_modules(monkeypatch)
    path = project / "serve" / "app.py"
    spec = importlib.util.spec_from_file_location("ftflow_generated_serve_app", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # 先登记进 sys.modules：FastAPI 解析注解时按模块名找 Pydantic 模型
    monkeypatch.setitem(sys.modules, "ftflow_generated_serve_app", module)
    spec.loader.exec_module(module)
    return TestClient(module.app)


def test_serve_rejects_invalid_chat_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非法输入要回 4xx，不能进模型再抛 500（AGENTS §2.4 #1）。"""
    project = make(tmp_path)
    client = serve_client(project, monkeypatch)
    ok = {"messages": [{"role": "user", "content": "你好"}]}
    assert client.post("/v1/chat/completions", json={**ok, "max_tokens": -5}).status_code == 422
    assert client.post(
        "/v1/chat/completions", json={**ok, "max_tokens": 1000000000}
    ).status_code == 422
    assert client.post(
        "/v1/chat/completions", json={**ok, "temperature": 1e9}
    ).status_code == 422
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 422
    bad_role = {"messages": [{"role": "wizard", "content": "你好"}]}
    assert client.post("/v1/chat/completions", json=bad_role).status_code == 422
    empty = {"messages": [{"role": "user", "content": ""}]}
    assert client.post("/v1/chat/completions", json=empty).status_code == 422


def test_serve_rejects_oversized_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    client = serve_client(project, monkeypatch)
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": "字" * 70000}],
    }
    assert client.post("/v1/chat/completions", json=payload).status_code == 413


def test_serve_health_is_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make(tmp_path)
    client = serve_client(project, monkeypatch)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def _load_generated_module(
    path: Path, module_name: str, monkeypatch: pytest.MonkeyPatch
) -> Any:
    _stub_modules(monkeypatch)
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def test_eval_and_serve_resolve_model_path_and_recipe_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eval.py 与 serve/app.py 均支持本地/MODELSCOPE_CACHE 路径解析及 train/recipe.yaml 优先。"""
    project = make(tmp_path)
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_mod", monkeypatch)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_mod", monkeypatch
    )

    # 1. train/recipe.yaml 优先，不存在时回退 recipes/llamafactory_sft.yaml
    assert eval_mod.resolve_recipe() == project / "train" / "recipe.yaml"
    assert serve_mod.resolve_recipe() == project / "train" / "recipe.yaml"
    (project / "train" / "recipe.yaml").unlink()
    assert eval_mod.resolve_recipe() == project / "recipes" / "llamafactory_sft.yaml"
    assert serve_mod.resolve_recipe() == project / "recipes" / "llamafactory_sft.yaml"

    # 2. _resolve_model_path：本地路径直返、MODELSCOPE_CACHE 命中、未命中回退原 id
    local_dir = tmp_path / "local-model"
    local_dir.mkdir()
    ms_cache = tmp_path / "ms-cache"
    cached_model = ms_cache / "hub" / "models" / "Qwen" / "Qwen2.5-0.5B-Instruct"
    cached_model.mkdir(parents=True)
    (cached_model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MODELSCOPE_CACHE", str(ms_cache))

    for mod in (eval_mod, serve_mod):
        assert mod._resolve_model_path(str(local_dir)) == str(local_dir)
        assert mod._resolve_model_path("Qwen/Qwen2.5-0.5B-Instruct") == str(cached_model)
        assert mod._resolve_model_path("Org/Not-Cached") == "Org/Not-Cached"

    # 3. 设备选择顺序：cuda > mps > cpu
    for file_path in (project / "eval.py", project / "serve" / "app.py"):
        code = file_path.read_text(encoding="utf-8")
        assert "torch.cuda.is_available()" in code
        assert "torch.backends.mps.is_available()" in code
