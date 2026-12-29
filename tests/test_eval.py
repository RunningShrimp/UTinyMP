"""评测命令：生成物缺失报错、解释器由 FTFLOW_PYTHON 决定；生成物的输入校验。"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import sys
import time
import types
from dataclasses import dataclass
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


class _FakeTensor:
    def __init__(self, data: list[Any]) -> None:
        self.data = data
        self.shape = (
            (len(data), len(data[0])) if data and isinstance(data[0], list) else (len(data),)
        )

    def __getitem__(self, item: Any) -> Any:
        result = self.data[item]
        return _FakeTensor(result) if isinstance(result, list) else result


class _FakeTokenizer:
    eos_token_id = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
    ) -> list[int]:
        assert tokenize and add_generation_prompt and not return_dict
        return [1, 2, 3]

    def decode(self, tokens: Any, *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens
        values = tokens.data if isinstance(tokens, _FakeTensor) else list(tokens)
        return "base-reply" if 100 in values else "finetuned-reply"


class _FakePeftModel:
    def __init__(self) -> None:
        self.adapter_disabled = False
        self.disable_enter_count = 0
        self.disable_exit_count = 0
        self.seen_disabled_states: list[bool] = []

    def disable_adapter(self) -> Any:
        model = self

        class _DisableCtx:
            def __enter__(self) -> None:
                model.disable_enter_count += 1
                model.adapter_disabled = True

            def __exit__(self, *args: object) -> bool:
                model.adapter_disabled = False
                model.disable_exit_count += 1
                return False

        return _DisableCtx()

    def generate(self, *, input_ids: Any, **kwargs: Any) -> _FakeTensor:
        self.seen_disabled_states.append(self.adapter_disabled)
        prompt = list(input_ids.data[0])
        suffix = [100] if self.adapter_disabled else [200]
        return _FakeTensor([prompt + suffix])


def test_serve_dual_path_use_adapter_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-UX-002：单进程通过 use_adapter=False 真实调用 disable_adapter() 切换基座推理。"""
    project = make(tmp_path)
    code = (project / "serve" / "app.py").read_text(encoding="utf-8")
    assert "use_adapter" in code
    assert "disable_adapter" in code
    assert "--idle-timeout" in code

    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_dual", monkeypatch
    )
    serve_mod.torch.tensor = lambda data, device=None: _FakeTensor(data)
    fake_model = _FakePeftModel()
    serve_mod.STATE.update(
        model=fake_model,
        tokenizer=_FakeTokenizer(),
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        adapter=True,
        adapter_path="artifacts/adapters/exp-001",
        device="cpu",
        idle_timeout_s=900,
    )
    client = TestClient(serve_mod.app)
    payload = {"messages": [{"role": "user", "content": "怎么退货"}]}

    # 默认 use_adapter=True：走微调 adapter
    tuned = client.post("/v1/chat/completions", json=payload)
    assert tuned.status_code == 200
    assert tuned.json()["mode"] == "finetuned"
    assert tuned.json()["choices"][0]["message"]["content"] == "finetuned-reply"
    assert fake_model.disable_enter_count == 0

    # 显式 use_adapter=False：进入 with model.disable_adapter() 走基座前向
    base = client.post("/v1/chat/completions", json={**payload, "use_adapter": False})
    assert base.status_code == 200
    assert base.json()["mode"] == "base"
    assert base.json()["choices"][0]["message"]["content"] == "base-reply"
    assert fake_model.disable_enter_count == 1
    assert fake_model.disable_exit_count == 1
    assert fake_model.adapter_disabled is False
    assert fake_model.seen_disabled_states == [False, True]

    # 未加载 adapter 时无论 use_adapter 取值均返回 mode='base' 且不调 disable_adapter
    serve_mod.STATE["adapter"] = False
    base_only = client.post("/v1/chat/completions", json={**payload, "use_adapter": False})
    assert base_only.status_code == 200
    assert base_only.json()["mode"] == "base"
    assert fake_model.disable_enter_count == 1


def test_serve_idle_timeout_health_and_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-UX-002：/health 暴露 idle_timeout_s，推理刷新活跃时间，空闲超时发 SIGTERM。"""
    project = make(tmp_path)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_idle", monkeypatch
    )
    serve_mod.torch.tensor = lambda data, device=None: _FakeTensor(data)
    serve_mod.STATE.update(
        model=_FakePeftModel(),
        tokenizer=_FakeTokenizer(),
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        adapter=False,
        adapter_path=None,
        device="cpu",
        idle_timeout_s=900,
    )
    client = TestClient(serve_mod.app)

    # /health 暴露 idle_timeout_s 且不刷新活跃时间戳
    stale = time.monotonic() - 120.0
    serve_mod.STATE["last_request_at"] = stale
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["idle_timeout_s"] == 900
    assert serve_mod.STATE["last_request_at"] == stale

    # /v1/chat/completions 刷新 last_request_at
    resp = client.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "你好"}]}
    )
    assert resp.status_code == 200
    assert serve_mod.STATE["last_request_at"] > stale

    # timeout=0 禁用 watchdog
    assert serve_mod.start_idle_watchdog(0) is None

    # 超时后优雅触发 os.kill(os.getpid(), signal.SIGTERM)
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: signals.append((pid, int(sig))))
    serve_mod.STATE["last_request_at"] = time.monotonic() - 10.0
    thread = serve_mod.start_idle_watchdog(1, poll_interval=0.01)
    assert thread is not None
    thread.join(timeout=2.0)
    assert signals == [(os.getpid(), int(signal.SIGTERM))]

    # 负数 --idle-timeout 返回配置错误退出码 2
    monkeypatch.setattr(sys, "argv", ["app.py", "--idle-timeout", "-5"])
    assert serve_mod.main() == serve_mod.EXIT_CONFIG


class _RecordingModel:
    def __init__(self, label: str = "base") -> None:
        self.label = label
        self.to_calls: list[str] = []

    def to(self, device: str) -> _RecordingModel:
        self.to_calls.append(device)
        return self


@dataclass(frozen=True)
class _StubConfig:
    cuda: bool
    mps: bool
    bf16_supported: bool = False
    has_bnb: bool = False


def _install_precision_classes(mod: Any, recorded: dict[str, Any]) -> None:
    class _FakeTokenizerCls:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> _FakeTokenizer:
            return _FakeTokenizer()

    class _FakeModelCls:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> _RecordingModel:
            recorded["from_pretrained_kwargs"] = dict(kwargs)
            return recorded["base"]

    class _FakePeftCls:
        @staticmethod
        def from_pretrained(base: Any, adapter_path: str) -> _RecordingModel:
            recorded["peft_calls"].append(adapter_path)
            return recorded["peft"]

    mod.AutoTokenizer = _FakeTokenizerCls
    mod.AutoModelForCausalLM = _FakeModelCls
    mod.PeftModel = _FakePeftCls


def _configure_precision_stubs(
    monkeypatch: pytest.MonkeyPatch, mod: Any, cfg: _StubConfig
) -> dict[str, Any]:
    recorded: dict[str, Any] = {
        "from_pretrained_kwargs": None,
        "base": _RecordingModel("base"),
        "peft": _RecordingModel("peft"),
        "peft_calls": [],
        "bnb_kwargs": None,
    }
    mod.torch.float32 = "torch.float32"
    mod.torch.float16 = "torch.float16"
    mod.torch.bfloat16 = "torch.bfloat16"
    mod.torch.cuda = types.SimpleNamespace(
        OutOfMemoryError=RuntimeError,
        is_available=lambda: cfg.cuda,
        is_bf16_supported=lambda: cfg.bf16_supported,
    )
    mod.torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: cfg.mps)
    )
    _install_precision_classes(mod, recorded)

    class _FakeBnbConfig:
        def __init__(self, **kwargs: Any) -> None:
            recorded["bnb_kwargs"] = dict(kwargs)

    monkeypatch.setattr(
        sys.modules["transformers"], "BitsAndBytesConfig", _FakeBnbConfig, raising=False
    )
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: (
            object() if name == "bitsandbytes" and cfg.has_bnb else (
                None if name == "bitsandbytes" else real_find_spec(name, package)
            )
        ),
    )
    return recorded


def _write_recipe(project: Path, payload: dict[str, Any]) -> Path:
    import yaml

    path = project / "train" / "recipe.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


def _invoke_mod_load(
    mod: Any, kind: str, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if kind == "serve":
        mod.load(project / "train" / "recipe.yaml")
        return
    monkeypatch.setattr(
        mod,
        "evaluate",
        lambda model, tokenizer, rows, device: {"rows": 1, "loss": 1.0, "ppl": 2.7, "char_f1": 0.5},
    )
    monkeypatch.setattr(sys, "argv", ["eval.py"])
    assert mod.main() == 0


def _prepare_eval_project(tmp_path: Path) -> tuple[Path, Path]:
    project = make(tmp_path)
    test_file = project / "datasets" / "validated" / "test.jsonl"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text(
        '{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}]}\n',
        encoding="utf-8",
    )
    adapter_dir = project / "artifacts" / "adapters" / "exp-001"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    return project, adapter_dir


def _assert_non_quant_device(rec: dict[str, Any], kind: str, device: str) -> None:
    if kind == "eval":
        assert rec["base"].to_calls == [device]
    else:
        assert rec["base"].to_calls == []
    assert rec["peft"].to_calls == [device]


def _assert_cuda_4bit_cases(
    project: Path,
    adapter_dir: Path,
    pair: tuple[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    kind, mod = pair
    for quant_value in (4, "4"):
        _write_recipe(
            project,
            {"model_name_or_path": "Org/Name", "quantization_bit": quant_value, "bf16": True},
        )
        rec = _configure_precision_stubs(
            monkeypatch, mod, _StubConfig(cuda=True, mps=False, bf16_supported=True, has_bnb=True)
        )
        _invoke_mod_load(mod, kind, project, monkeypatch)
        kw = rec["from_pretrained_kwargs"]
        assert kw["dtype"] == "torch.bfloat16"
        assert kw["quantization_config"] is not None
        assert kw["device_map"] == {"": 0}
        assert rec["bnb_kwargs"]["load_in_4bit"] is True
        assert rec["bnb_kwargs"]["bnb_4bit_compute_dtype"] == "torch.bfloat16"
        assert rec["peft_calls"] == [str(adapter_dir)]
        assert rec["base"].to_calls == [] and rec["peft"].to_calls == []

    _write_recipe(project, {"model_name_or_path": "Org/Name", "quantization_bit": 4, "fp16": True})
    rec = _configure_precision_stubs(
        monkeypatch, mod, _StubConfig(cuda=True, mps=False, bf16_supported=False, has_bnb=False)
    )
    capsys.readouterr()
    _invoke_mod_load(mod, kind, project, monkeypatch)
    assert "bitsandbytes" in capsys.readouterr().err
    kw = rec["from_pretrained_kwargs"]
    assert kw["dtype"] == "torch.float16"
    assert "quantization_config" not in kw and "device_map" not in kw
    _assert_non_quant_device(rec, kind, "cuda")


def _assert_non_quant_matrix(
    project: Path,
    pair: tuple[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kind, mod = pair
    _write_recipe(project, {"model_name_or_path": "Org/Name"})
    for supported, expected in ((True, "torch.bfloat16"), (False, "torch.float16")):
        rec = _configure_precision_stubs(
            monkeypatch,
            mod,
            _StubConfig(cuda=True, mps=False, bf16_supported=supported, has_bnb=False),
        )
        _invoke_mod_load(mod, kind, project, monkeypatch)
        assert rec["from_pretrained_kwargs"]["dtype"] == expected
        _assert_non_quant_device(rec, kind, "cuda")

    for r_extra, expected in (
        ({"bf16": True}, "torch.bfloat16"),
        ({"fp16": True}, "torch.float16"),
        ({}, "torch.float16"),
    ):
        _write_recipe(
            project, {"model_name_or_path": "Org/Name", "quantization_bit": 4, **r_extra}
        )
        rec = _configure_precision_stubs(
            monkeypatch, mod, _StubConfig(cuda=False, mps=True, bf16_supported=True, has_bnb=True)
        )
        _invoke_mod_load(mod, kind, project, monkeypatch)
        kw = rec["from_pretrained_kwargs"]
        assert kw["dtype"] == expected and "quantization_config" not in kw
        _assert_non_quant_device(rec, kind, "mps")

    _write_recipe(project, {"model_name_or_path": "Org/Name", "quantization_bit": 4, "bf16": True})
    rec = _configure_precision_stubs(
        monkeypatch, mod, _StubConfig(cuda=False, mps=False, bf16_supported=True, has_bnb=True)
    )
    _invoke_mod_load(mod, kind, project, monkeypatch)
    kw = rec["from_pretrained_kwargs"]
    assert kw["dtype"] == "torch.float32" and "quantization_config" not in kw
    _assert_non_quant_device(rec, kind, "cpu")


def _assert_eval_serve_static_checks(project: Path) -> None:
    from ftflow.core.verify import ABSOLUTE_PATH

    for script in (project / "eval.py", project / "serve" / "app.py"):
        code = script.read_text(encoding="utf-8")
        assert "import accelerate" not in code and "torch_dtype=" not in code
        for lineno, line in enumerate(code.splitlines(), 1):
            assert not ABSOLUTE_PATH.search(line), f"{script.name}:{lineno} matches G3: {line}"


def test_eval_and_serve_workspace_cache_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-FIX-002：静态检查（G3/无 accelerate）与两趟 config.json 优先缓存解析。"""
    project, _ = _prepare_eval_project(tmp_path)
    _assert_eval_serve_static_checks(project)
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_cache", monkeypatch)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_cache", monkeypatch
    )

    ws_snap_a = tmp_path / "cache" / "models" / "Org--Name" / "snapshots" / "rev-a"
    ws_snap_b = tmp_path / "cache" / "models" / "Org--Name" / "snapshots" / "rev-b"
    ws_snap_a.mkdir(parents=True)
    ws_snap_b.mkdir(parents=True)
    (ws_snap_a / "config.json").write_text("{}", encoding="utf-8")
    os.utime(ws_snap_a, (1000.0, 1000.0))
    os.utime(ws_snap_b, (2000.0, 2000.0))

    ws_incomplete = tmp_path / "cache" / "models" / "Partial--Model" / "snapshots" / "rev-0"
    ws_incomplete.mkdir(parents=True)
    ms_cache = tmp_path / "ms-cache"
    later_complete = ms_cache / "models" / "Partial--Model" / "snapshots" / "rev-1"
    later_complete.mkdir(parents=True)
    (later_complete / "config.json").write_text("{}", encoding="utf-8")
    ws_only_incomplete = tmp_path / "cache" / "models" / "NoCfg--Model" / "snapshots" / "rev-0"
    ws_only_incomplete.mkdir(parents=True)

    home_cache = tmp_path / "fake-home" / ".cache" / "modelscope"
    monkeypatch.setenv("MODELSCOPE_CACHE", str(ms_cache))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "fake-home")
    for root in (ms_cache, home_cache):
        other = root / "models" / "Org--Name" / "snapshots" / "other"
        other.mkdir(parents=True)
        (other / "config.json").write_text("{}", encoding="utf-8")

    for mod in (eval_mod, serve_mod):
        assert mod._resolve_model_path("Org/Name") == str(ws_snap_a)
        assert mod._resolve_model_path("Partial/Model") == str(later_complete)
        assert mod._resolve_model_path("NoCfg/Model") == str(ws_only_incomplete)
        for idx, sub in enumerate((("hub", "models"), ("hub",), ("models",), ())):
            model_id = f"Direct/Model{idx}"
            target = ms_cache.joinpath(*sub, model_id)
            target.mkdir(parents=True, exist_ok=True)
            (target / "config.json").write_text("{}", encoding="utf-8")
            assert mod._resolve_model_path(model_id) == str(target)


def test_eval_and_serve_precision_and_4bit_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """REQ-FIX-002：eval/serve 自动精度与 CUDA 4-bit（含字符串 '4'）及非量化 .to() 断言。"""
    project, adapter_dir = _prepare_eval_project(tmp_path)
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_prec", monkeypatch)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_prec", monkeypatch
    )
    for pair in (("eval", eval_mod), ("serve", serve_mod)):
        _assert_cuda_4bit_cases(project, adapter_dir, pair, monkeypatch, capsys)
        _assert_non_quant_matrix(project, pair, monkeypatch)


def test_eval_skips_empty_adapter_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eval.py 遇到不含 adapter_config.json 的空 adapter 目录时跳过 PeftModel 加载。"""
    project, adapter_dir = _prepare_eval_project(tmp_path)
    (adapter_dir / "adapter_config.json").unlink()
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_empty", monkeypatch)
    _write_recipe(project, {"model_name_or_path": "Org/Name"})
    _configure_precision_stubs(
        monkeypatch, eval_mod, _StubConfig(cuda=False, mps=False, bf16_supported=False)
    )
    peft_called: list[str] = []

    class _FailIfCalledPeft:
        @staticmethod
        def from_pretrained(base: Any, path: str) -> Any:
            peft_called.append(path)
            raise AssertionError("should not load empty adapter dir")

    eval_mod.PeftModel = _FailIfCalledPeft
    _invoke_mod_load(eval_mod, "eval", project, monkeypatch)
    assert peft_called == []


def test_eval_template_multiturn_and_max_new_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-EVAL-101：eval.py 默认 256 token、多轮锚定末条 assistant、记录 turns 与参数校验。"""
    import ast
    import json

    project = make(tmp_path)
    code = (project / "eval.py").read_text(encoding="utf-8")
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(
                alias.name != "ftflow" and not alias.name.startswith("ftflow.")
                for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "ftflow" and not node.module.startswith("ftflow.")
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_m1e", monkeypatch)
    assert eval_mod.MAX_NEW_TOKENS == 256

    row = {
        "messages": [
            {"role": "system", "content": "你是客服"},
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "第一答"},
            {"role": "user", "content": "第二问"},
            {"role": "assistant", "content": "最终答"},
        ]
    }
    msgs, last_user, gold = eval_mod.split_conversation(row)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert last_user == "第二问" and gold == "最终答"
    assert eval_mod.split_messages(row) == ("第二问", "最终答")

    trailing_user = {
        "messages": [
            {"role": "user", "content": "问1"},
            {"role": "assistant", "content": "答1"},
            {"role": "user", "content": "尾部未答问题"},
        ]
    }
    t_msgs, t_user, t_gold = eval_mod.split_conversation(trailing_user)
    assert [m["role"] for m in t_msgs] == ["user"]
    assert t_user == "问1" and t_gold == "答1"

    multi_user_mid_sys = {
        "messages": [
            {"role": "user", "content": "补充1"},
            {"role": "system", "content": "中途指令"},
            {"role": "user", "content": "补充2"},
            {"role": "assistant", "content": "综合答"},
        ]
    }
    c_msgs, c_user, c_gold = eval_mod.split_conversation(multi_user_mid_sys)
    assert [m["role"] for m in c_msgs] == ["user", "system", "user"]
    assert c_user == "补充2" and c_gold == "综合答"

    assert eval_mod.split_conversation({"messages": [{"role": "user", "content": "x"}]}) == (
        [],
        "",
        "",
    )
    assert eval_mod.split_conversation({"messages": [{"role": "assistant", "content": "a"}]}) == (
        [],
        "",
        "",
    )
    assert eval_mod.split_conversation(
        {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "  "}]}
    ) == ([], "", "")

    captured_prompts: list[list[dict[str, str]]] = []
    captured_max_tokens: list[int] = []

    class _MultiTurnTokenizer:
        eos_token_id = 0

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
            return_dict: bool,
        ) -> list[int]:
            captured_prompts.append(list(messages))
            return [1, 2, 3]

        def __call__(self, text: str, *, add_special_tokens: bool) -> Any:
            return types.SimpleNamespace(input_ids=[10, 11])

        def decode(self, tokens: Any, *, skip_special_tokens: bool) -> str:
            return "最终答"

    class _MultiTurnModel:
        def __call__(self, *, input_ids: Any, labels: Any) -> Any:
            return types.SimpleNamespace(loss=0.5)

        def generate(self, *, input_ids: Any, max_new_tokens: int, **kwargs: Any) -> _FakeTensor:
            captured_max_tokens.append(max_new_tokens)
            return _FakeTensor([[1, 2, 3, 10, 11]])

    eval_mod.torch.tensor = lambda data, device=None: _FakeTensor(data)
    report = eval_mod.evaluate(
        _MultiTurnModel(), _MultiTurnTokenizer(), [row], "cpu", max_new_tokens=512
    )
    assert captured_max_tokens == [512]
    assert len(captured_prompts) == 2
    assert captured_prompts[0] == msgs and captured_prompts[1] == msgs
    assert len(report["samples"]) == 1
    sample = report["samples"][0]
    assert set(sample.keys()) == {"prompt", "gold", "answer", "f1", "turns"}
    assert "loss" not in sample
    assert sample["turns"] == 2

    for bad_val in ("4", "2049"):
        monkeypatch.setattr(sys, "argv", ["eval.py", "--max-new-tokens", bad_val])
        with pytest.raises(SystemExit) as caught:
            eval_mod.parse_args()
        assert caught.value.code == eval_mod.EXIT_CONFIG

    monkeypatch.setattr(sys, "argv", ["eval.py", "--max-new-tokens", "512"])
    assert eval_mod.parse_args().max_new_tokens == 512

    # 验证 main() 将 max_new_tokens 写入报告根字段
    _write_recipe(project, {"model_name_or_path": "Org/Name"})
    test_file = project / "datasets" / "validated" / "test.jsonl"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    _configure_precision_stubs(
        monkeypatch, eval_mod, _StubConfig(cuda=False, mps=False, bf16_supported=False)
    )
    seen_kw: list[int] = []

    def _stub_eval(model: Any, tokenizer: Any, rows: Any, device: str, **kw: Any) -> dict[str, Any]:
        seen_kw.append(int(kw["max_new_tokens"]))
        return {"rows": 1, "loss": 1.0, "ppl": 2.7, "char_f1": 0.5, "samples": []}

    monkeypatch.setattr(eval_mod, "evaluate", _stub_eval)
    monkeypatch.setattr(sys, "argv", ["eval.py", "--max-new-tokens", "512"])
    assert eval_mod.main() == 0
    assert seen_kw == [512]
    saved = json.loads((project / "reports" / "evaluation.json").read_text(encoding="utf-8"))
    assert saved["max_new_tokens"] == 512


def test_describe_eval_compat_and_max_new_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """max_new_tokens=None 保持原 argv；指定时追加 --max-new-tokens 并校验边界。"""
    project = make(tmp_path)
    monkeypatch.setenv("FTFLOW_PYTHON", "/fake/python")
    _, _, argv_default = runner.describe_eval(project)
    assert argv_default == ["/fake/python", "eval.py"]

    _, _, argv_custom = runner.describe_eval(project, max_new_tokens=512)
    assert argv_custom == ["/fake/python", "eval.py", "--max-new-tokens", "512"]

    for bad in (4, 4096, True):
        with pytest.raises(FtwError) as caught:
            runner.describe_eval(project, max_new_tokens=bad)  # type: ignore[arg-type]
        assert caught.value.code == 2


def test_list_adapters_filters_config_and_rejects_symlink(tmp_path: Path) -> None:
    """list_adapters 按编号降序返回含普通 adapter_config.json 且无符号链接逃逸的目录。"""
    project = make(tmp_path)
    base = project / "artifacts" / "adapters"
    (base / "exp-001").mkdir(parents=True)
    (base / "exp-001" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (base / "exp-002").mkdir(parents=True)  # 无 adapter_config.json
    outside = tmp_path / "outside-adapter"
    outside.mkdir()
    (outside / "adapter_config.json").write_text("{}", encoding="utf-8")
    (base / "exp-003").symlink_to(outside)  # 逃逸符号链接
    (base / "exp-004").mkdir(parents=True)
    (base / "exp-004" / "adapter_config.json").symlink_to(outside / "adapter_config.json")
    (base / "exp-010").mkdir(parents=True)
    (base / "exp-010" / "adapter_config.json").write_text("{}", encoding="utf-8")

    items = runner.list_adapters(project)
    assert [item["exp_id"] for item in items] == ["exp-010", "exp-001"]
    assert [item["path"] for item in items] == [
        "artifacts/adapters/exp-010",
        "artifacts/adapters/exp-001",
    ]
    assert all(item["has_config"] is True and item["created_at"] for item in items)

    # 父目录为符号链接时安全返回空列表
    linked_project = new_project(tmp_path, "linked", "测试", None)
    linked_adapters = linked_project / "artifacts" / "adapters"
    if linked_adapters.is_dir():
        linked_adapters.rmdir()
    linked_adapters.parent.mkdir(parents=True, exist_ok=True)
    linked_adapters.symlink_to(outside)
    assert runner.list_adapters(linked_project) == []


def test_eval_template_newest_adapter_skips_escaping_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eval.py 的 newest_adapter 跳过越出工程根的软链目录与软链配置。"""
    project, valid_adapter = _prepare_eval_project(tmp_path)
    outside = tmp_path / "outside-exp"
    outside.mkdir()
    (outside / "adapter_config.json").write_text("{}", encoding="utf-8")
    base = project / "artifacts" / "adapters"
    (base / "exp-003").symlink_to(outside)
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_sym_dir", monkeypatch)
    assert eval_mod.newest_adapter(base) == valid_adapter.resolve()

    # 仅存在越界软链时返回 None，且 main() 不得加载越界 adapter
    (valid_adapter / "adapter_config.json").unlink()
    assert eval_mod.newest_adapter(base) is None
    _write_recipe(project, {"model_name_or_path": "Org/Name"})
    _configure_precision_stubs(
        monkeypatch, eval_mod, _StubConfig(cuda=False, mps=False, bf16_supported=False)
    )

    class _FailPeft:
        @staticmethod
        def from_pretrained(base_model: Any, path: str) -> Any:
            raise AssertionError(f"must not load escaping symlink: {path}")

    eval_mod.PeftModel = _FailPeft
    _invoke_mod_load(eval_mod, "eval", project, monkeypatch)


def test_eval_template_skips_symlinked_adapter_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eval.py 跳过内部目录中指向工程外的 adapter_config.json 软链。"""
    project, valid_adapter = _prepare_eval_project(tmp_path)
    outside_cfg = tmp_path / "outside_adapter_config.json"
    outside_cfg.write_text("{}", encoding="utf-8")
    base = project / "artifacts" / "adapters"
    (base / "exp-002").mkdir(parents=True)
    (base / "exp-002" / "adapter_config.json").symlink_to(outside_cfg)
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_sym_cfg", monkeypatch)
    assert eval_mod.newest_adapter(base) == valid_adapter.resolve()

    _write_recipe(project, {"model_name_or_path": "Org/Name"})
    _configure_precision_stubs(
        monkeypatch, eval_mod, _StubConfig(cuda=False, mps=False, bf16_supported=False)
    )

    class _FailPeft:
        @staticmethod
        def from_pretrained(base_model: Any, path: str) -> Any:
            raise AssertionError(f"must not load symlinked config: {path}")

    eval_mod.PeftModel = _FailPeft
    monkeypatch.setattr(
        eval_mod,
        "evaluate",
        lambda model, tokenizer, rows, device: {"rows": 1, "loss": 1.0, "ppl": 2.7, "char_f1": 0.5},
    )
    monkeypatch.setattr(sys, "argv", ["eval.py", "--adapter", "artifacts/adapters/exp-002"])
    assert eval_mod.main() == 0


def _prepare_stream_serve_mod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module_name: str
) -> tuple[Any, list[dict[str, Any]], list[bool]]:
    import queue as std_queue

    project = make(tmp_path)
    serve_mod = _load_generated_module(project / "serve" / "app.py", module_name, monkeypatch)
    serve_mod.torch.tensor = lambda data, device=None: _FakeTensor(data)
    streamer_calls: list[dict[str, Any]] = []
    lock_at_start: list[bool] = []

    class _FakeStreamer:
        def __init__(self, tokenizer: Any, **kwargs: Any) -> None:
            streamer_calls.append(dict(kwargs))
            self._queue: std_queue.Queue[Any] = std_queue.Queue()

        def put(self, value: Any) -> None:
            self._queue.put(value)

        def end(self) -> None:
            self._queue.put(None)

        def __iter__(self) -> Any:
            return self

        def __next__(self) -> str:
            item = self._queue.get(timeout=0.5)
            if item is None:
                raise StopIteration
            return str(item)

    monkeypatch.setattr(
        sys.modules["transformers"], "TextIteratorStreamer", _FakeStreamer, raising=False
    )

    class _StreamingModel(_FakePeftModel):
        def __init__(self) -> None:
            super().__init__()
            self.fail_with: Exception | None = None

        def generate(self, *, input_ids: Any, streamer: Any = None, **kwargs: Any) -> _FakeTensor:
            lock_at_start.append(serve_mod.INFER_LOCK.locked())
            self.seen_disabled_states.append(self.adapter_disabled)
            if self.fail_with is not None:
                raise self.fail_with
            if streamer is not None:
                prefix = "base-" if self.adapter_disabled else "tuned-"
                streamer.put(prefix)
                streamer.put("chunk")
                streamer.end()
            suffix = [100] if self.adapter_disabled else [200]
            return _FakeTensor([list(input_ids.data[0]) + suffix])

    serve_mod.STATE.update(
        model=_StreamingModel(),
        tokenizer=_FakeTokenizer(),
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        adapter=True,
        adapter_path="artifacts/adapters/exp-001",
        device="cpu",
        idle_timeout_s=900,
    )
    return serve_mod, streamer_calls, lock_at_start


def _parse_sse_lines(raw_text: str) -> list[str]:
    return [line[5:].strip() for line in raw_text.splitlines() if line.startswith("data:")]


def test_serve_streaming_sse_and_non_stream_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-EVAL-102：serve/app.py 支持 stream SSE、预加 INFER_LOCK、超时与异常收流。"""
    import asyncio
    import inspect
    import json
    import queue as std_queue
    import threading

    serve_mod, streamer_calls, lock_at_start = _prepare_stream_serve_mod(
        tmp_path, monkeypatch, "ftflow_gen_serve_stream"
    )
    assert inspect.signature(serve_mod.chat_completions).return_annotation is Any or (
        str(inspect.signature(serve_mod.chat_completions).return_annotation) == "Any"
    )
    client = TestClient(serve_mod.app)
    payload = {"messages": [{"role": "user", "content": "怎么退货"}]}

    # 1. stream=False 保持旧版 JSON 字段完全兼容
    legacy = client.post("/v1/chat/completions", json=payload)
    assert legacy.status_code == 200
    assert set(legacy.json().keys()) == {"model", "mode", "choices", "usage"}
    assert legacy.json()["mode"] == "finetuned"

    # 2. stream=True 返回 OpenAI SSE chunks + finish_reason="stop" + [DONE]
    touch_calls = 0
    real_touch = serve_mod.touch_activity

    def _counting_touch() -> None:
        nonlocal touch_calls
        touch_calls += 1
        real_touch()

    monkeypatch.setattr(serve_mod, "touch_activity", _counting_touch)
    real_start = threading.Thread.start
    thread_start_locks: list[bool] = []

    def _recording_start(self: threading.Thread) -> None:
        if self.name == "ftflow-serve-stream":
            thread_start_locks.append(serve_mod.INFER_LOCK.locked())
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", _recording_start)
    stream_resp = client.post("/v1/chat/completions", json={**payload, "stream": True})
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]
    assert stream_resp.headers.get("cache-control") == "no-cache"
    assert stream_resp.headers.get("x-accel-buffering") == "no"
    events = _parse_sse_lines(stream_resp.text)
    assert events[-1] == "[DONE]"
    parsed = [json.loads(item) for item in events[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in parsed) == "tuned-chunk"
    assert all(c["object"] == "chat.completion.chunk" and c["mode"] == "finetuned" for c in parsed)
    assert parsed[-1]["choices"][0]["finish_reason"] == "stop"
    assert streamer_calls[-1]["timeout"] == serve_mod.STREAM_TOKEN_TIMEOUT_SECONDS
    assert streamer_calls[-1]["skip_prompt"] is True
    assert streamer_calls[-1]["skip_special_tokens"] is True
    assert thread_start_locks == [True]
    assert lock_at_start[-1] is True
    assert touch_calls >= 4
    assert not serve_mod.INFER_LOCK.locked()

    # 3. use_adapter=False 在流式下同样切换 base 模式
    base_stream = client.post(
        "/v1/chat/completions", json={**payload, "stream": True, "use_adapter": False}
    )
    base_parsed = [json.loads(item) for item in _parse_sse_lines(base_stream.text)[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in base_parsed) == "base-chunk"
    assert all(c["mode"] == "base" for c in base_parsed)
    assert not serve_mod.INFER_LOCK.locked()

    # 4. GeneratorExit（客户端中途断连）后 worker 仍能收尾并释放 INFER_LOCK
    async def _disconnect_mid_stream() -> None:
        resp = serve_mod._stream_chat_response(
            serve_mod.STATE["model"],
            serve_mod.STATE["tokenizer"],
            [1, 2, 3],
            serve_mod.ChatRequest(messages=[{"role": "user", "content": "hi"}], stream=True),
        )
        first = await resp.body_iterator.__anext__()
        assert "tuned-" in first
        await resp.body_iterator.aclose()

    asyncio.run(_disconnect_mid_stream())
    assert serve_mod.INFER_LOCK.acquire(timeout=2.0)
    serve_mod.INFER_LOCK.release()

    # 5. generation 异常：发 error SSE + [DONE] 且释放 INFER_LOCK
    serve_mod.STATE["model"].fail_with = RuntimeError("cuda boom")
    err_resp = client.post("/v1/chat/completions", json={**payload, "stream": True})
    err_events = _parse_sse_lines(err_resp.text)
    assert err_events[-1] == "[DONE]"
    assert "error" in json.loads(err_events[0])
    assert "cuda boom" in json.loads(err_events[0])["error"]["message"]
    assert not serve_mod.INFER_LOCK.locked()
    serve_mod.STATE["model"].fail_with = None

    # 6. queue.Empty 超时：发 error SSE + [DONE] 且释放 INFER_LOCK
    class _TimeoutStreamer:
        def __init__(self, tokenizer: Any, **kwargs: Any) -> None:
            streamer_calls.append(dict(kwargs))

        def end(self) -> None:
            return None

        def __iter__(self) -> Any:
            return self

        def __next__(self) -> str:
            raise std_queue.Empty()

    monkeypatch.setattr(
        sys.modules["transformers"], "TextIteratorStreamer", _TimeoutStreamer, raising=False
    )
    timeout_resp = client.post("/v1/chat/completions", json={**payload, "stream": True})
    timeout_events = _parse_sse_lines(timeout_resp.text)
    assert timeout_events[-1] == "[DONE]"
    assert "error" in json.loads(timeout_events[0])
    assert not serve_mod.INFER_LOCK.locked()

    # 7. TextIteratorStreamer ImportError -> 501 且不持有 INFER_LOCK
    with monkeypatch.context() as mp:
        mp.delattr(sys.modules["transformers"], "TextIteratorStreamer")
        missing_streamer = client.post("/v1/chat/completions", json={**payload, "stream": True})
    assert missing_streamer.status_code == 501
    assert not serve_mod.INFER_LOCK.locked()

    # 8. thread.start() 抛异常时立即释放 INFER_LOCK
    def _boom_start(self: threading.Thread) -> None:
        raise RuntimeError("cannot spawn thread")

    monkeypatch.setattr(threading.Thread, "start", _boom_start)
    with pytest.raises(RuntimeError, match="cannot spawn thread"):
        serve_mod._stream_chat_response(
            serve_mod.STATE["model"],
            serve_mod.STATE["tokenizer"],
            [1, 2, 3],
            serve_mod.ChatRequest(messages=[{"role": "user", "content": "hi"}], stream=True),
        )
    assert not serve_mod.INFER_LOCK.locked()


def test_eval_and_serve_hf_and_custom_cache_root_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-ECO-002：支持 HF_HUB_CACHE/HF_HOME/ws hf/hub 与 settings.json cache_root 安全优先级。"""
    project, _ = _prepare_eval_project(tmp_path)
    _assert_eval_serve_static_checks(project)
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_hf", monkeypatch)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_hf", monkeypatch
    )

    custom_cache = tmp_path / "custom-cache"
    ws_cache = tmp_path / "cache"
    ms_cache = tmp_path / "ms-cache"
    hf_hub_cache = tmp_path / "hf-hub-cache"
    hf_home = tmp_path / "hf-home"
    fake_home = tmp_path / "fake-home"
    monkeypatch.setenv("MODELSCOPE_CACHE", str(ms_cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(hf_hub_cache))
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "settings.json").write_text(
        json.dumps({"cache_root": str(custom_cache)}), encoding="utf-8"
    )

    custom_hf = custom_cache / "hf" / "hub" / "models--Org--Prio" / "snapshots" / "c1"
    ws_hf = ws_cache / "hf" / "hub" / "models--Org--Prio" / "snapshots" / "w1"
    hub_hf = hf_hub_cache / "models--Org--Prio" / "snapshots" / "h1"
    home_hf = hf_home / "hub" / "models--Org--Prio" / "snapshots" / "e1"
    default_hf = (
        fake_home / ".cache" / "huggingface" / "hub" / "models--Org--Prio" / "snapshots" / "d1"
    )
    for snap in (custom_hf, ws_hf, hub_hf, home_hf, default_hf):
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_text("{}", encoding="utf-8")

    # HF_HUB_CACHE / HF_HOME / default home 独立命中
    hub_only = hf_hub_cache / "models--Org--HubOnly" / "snapshots" / "r1"
    home_only = hf_home / "hub" / "models--Org--HomeOnly" / "snapshots" / "r2"
    default_only = (
        fake_home
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Org--DefaultOnly"
        / "snapshots"
        / "r3"
    )
    for snap in (hub_only, home_only, default_only):
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_text("{}", encoding="utf-8")

    for mod in (eval_mod, serve_mod):
        assert mod._resolve_model_path("Org/Prio") == str(custom_hf)
        assert mod._resolve_model_path("Org/HubOnly") == str(hub_only)
        assert mod._resolve_model_path("Org/HomeOnly") == str(home_only)
        assert mod._resolve_model_path("Org/DefaultOnly") == str(default_only)

    # 移除 custom_hf 后回退到 ws_hf，再移除回退到 HF_HUB_CACHE
    (custom_hf / "config.json").unlink()
    for mod in (eval_mod, serve_mod):
        assert mod._resolve_model_path("Org/Prio") == str(ws_hf)
    (ws_hf / "config.json").unlink()
    for mod in (eval_mod, serve_mod):
        assert mod._resolve_model_path("Org/Prio") == str(hub_hf)


def test_eval_and_serve_read_workspace_cache_root_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_read_workspace_cache_root 拒绝 ~/../escape、越界相对路径与 ws/state/settings 软链。"""
    project, _ = _prepare_eval_project(tmp_path)
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_safe", monkeypatch)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_safe", monkeypatch
    )

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    settings_file = state_dir / "settings.json"

    for bad_val in ("~/../escape", "../outside", "sub/../../outside"):
        settings_file.write_text(json.dumps({"cache_root": bad_val}), encoding="utf-8")
        for mod in (eval_mod, serve_mod):
            assert mod._read_workspace_cache_root(tmp_path) is None

    settings_file.write_text(json.dumps({"cache_root": "custom-rel"}), encoding="utf-8")
    for mod in (eval_mod, serve_mod):
        assert mod._read_workspace_cache_root(tmp_path) == (tmp_path / "custom-rel").resolve()

    # settings.json symlink
    real_settings = tmp_path / "real-settings.json"
    real_settings.write_text(json.dumps({"cache_root": "custom-rel"}), encoding="utf-8")
    settings_file.unlink()
    settings_file.symlink_to(real_settings)
    for mod in (eval_mod, serve_mod):
        assert mod._read_workspace_cache_root(tmp_path) is None

    # state symlink
    ws_state_link = tmp_path / "ws-state-link"
    ws_state_link.mkdir()
    real_state = tmp_path / "real-state"
    real_state.mkdir()
    (real_state / "settings.json").write_text(
        json.dumps({"cache_root": "custom-rel"}), encoding="utf-8"
    )
    (ws_state_link / "state").symlink_to(real_state)
    for mod in (eval_mod, serve_mod):
        assert mod._read_workspace_cache_root(ws_state_link) is None

    # ws_dir symlink
    ws_real = tmp_path / "ws-real"
    (ws_real / "state").mkdir(parents=True)
    (ws_real / "state" / "settings.json").write_text(
        json.dumps({"cache_root": "custom-rel"}), encoding="utf-8"
    )
    ws_link = tmp_path / "ws-link"
    ws_link.symlink_to(ws_real)
    for mod in (eval_mod, serve_mod):
        assert mod._read_workspace_cache_root(ws_link) is None


def test_eval_and_serve_direct_subdir_traversal_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """direct subdir 缓存查找拒绝 ..、前导 /、盘符、反斜杠与越界软链，且保持零 ABSOLUTE_PATH。"""
    project, _ = _prepare_eval_project(tmp_path)
    _assert_eval_serve_static_checks(project)
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_trav", monkeypatch)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_trav", monkeypatch
    )

    ms_cache = tmp_path / "ms-cache"
    outside_model = tmp_path / "outside-model"
    outside_model.mkdir(parents=True)
    (outside_model / "config.json").write_text("{}", encoding="utf-8")
    inside_escape = ms_cache / "escape"
    inside_escape.mkdir(parents=True)
    (inside_escape / "config.json").write_text("{}", encoding="utf-8")
    sym_parent = ms_cache / "models" / "Org"
    sym_parent.mkdir(parents=True)
    (sym_parent / "SymEscape").symlink_to(outside_model)
    valid = sym_parent / "Valid"
    valid.mkdir()
    (valid / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MODELSCOPE_CACHE", str(ms_cache))

    bad_ids = (
        "",
        ".",
        "../outside-model",
        "hub/../escape",
        str(outside_model),
        "C:/foo",
        "a\\b",
        "Org/SymEscape",
    )
    for mod in (eval_mod, serve_mod):
        for bad_id in bad_ids:
            slug = bad_id.replace("/", "--")
            assert mod._find_model_in_root(ms_cache, bad_id, slug, require_config=True) is None
        assert mod._resolve_model_path("hub/../escape") == "hub/../escape"
        assert mod._resolve_model_path("Org/SymEscape") == "Org/SymEscape"
        assert mod._resolve_model_path("Org/Valid") == str(valid)


def test_eval_and_serve_handle_cyclic_symlinks_without_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """循环符号链接在 cache_root、settings 与候选路径上均安全回退，不抛 RuntimeError。"""
    project, _ = _prepare_eval_project(tmp_path)
    _assert_eval_serve_static_checks(project)
    eval_mod = _load_generated_module(project / "eval.py", "ftflow_gen_eval_loop", monkeypatch)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_loop", monkeypatch
    )
    loop_a, loop_b = tmp_path / "loop-a", tmp_path / "loop-b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "settings.json").write_text(json.dumps({"cache_root": "loop-a"}), encoding="utf-8")
    ms_cache = tmp_path / "ms-cache"
    org_dir = ms_cache / "models" / "Org"
    org_dir.mkdir(parents=True)
    cand_a, cand_b = org_dir / "LoopA", org_dir / "LoopB"
    cand_a.symlink_to(cand_b)
    cand_b.symlink_to(cand_a)

    monkeypatch.setenv("MODELSCOPE_CACHE", str(loop_a))
    for mod in (eval_mod, serve_mod):
        assert mod._read_workspace_cache_root(tmp_path) is None
        items: list[tuple[Path, str]] = []
        mod._append_unique(items, set(), loop_a, "ms")
        assert items == [(loop_a, "ms")]
        assert mod._find_model_in_root(loop_a, "Org/Name", "Org--Name", require_config=True) is None
        assert mod._resolve_model_path("Org/Name") == "Org/Name"
        assert (
            mod._safe_direct_candidate(ms_cache, ms_cache.resolve(), ("models",), "Org/LoopA")
            is None
        )
        assert (
            mod._find_model_in_root(ms_cache, "Org/LoopA", "Org--LoopA", require_config=True)
            is None
        )

    monkeypatch.setenv("MODELSCOPE_CACHE", str(ms_cache))
    for mod in (eval_mod, serve_mod):
        assert mod._resolve_model_path("Org/LoopA") == "Org/LoopA"


def test_serve_newest_adapter_rejects_symlinks_and_chunked_body_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """serve/app.py：newest_adapter 拒绝软链逃逸；中间件拦超大 chunked 请求体。"""
    project, adapter_dir = _prepare_eval_project(tmp_path)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_sec", monkeypatch
    )

    outside_adapter = tmp_path / "outside-adapter"
    outside_adapter.mkdir()
    outside_cfg = outside_adapter / "adapter_config.json"
    outside_cfg.write_text("{}", encoding="utf-8")

    # exp-002 是指向工程外的软链目录 -> 必须跳过，返回安全的 exp-001
    adapters_base = project / "artifacts" / "adapters"
    exp2_link = adapters_base / "exp-002"
    exp2_link.symlink_to(outside_adapter)
    assert serve_mod.newest_adapter(adapters_base) == adapter_dir.resolve()
    exp2_link.unlink()

    # exp-003 的 adapter_config.json 是软链 -> 必须跳过
    exp3 = adapters_base / "exp-003"
    exp3.mkdir()
    (exp3 / "adapter_config.json").symlink_to(outside_cfg)
    assert serve_mod.newest_adapter(adapters_base) == adapter_dir.resolve()

    # adapters base 本身是软链 -> 返回 None
    base_link = tmp_path / "adapters-link"
    base_link.symlink_to(adapters_base)
    assert serve_mod.newest_adapter(base_link) is None

    # chunked 传输（无 Content-Length）超过 MAX_BODY_BYTES 返回 413
    client = TestClient(serve_mod.app)

    def oversized_chunks() -> Any:
        chunk = b"x" * 16384
        for _ in range(5):
            yield chunk

    resp_big = client.post(
        "/v1/chat/completions",
        content=oversized_chunks(),
        headers={"Content-Type": "application/json"},
    )
    assert resp_big.status_code == 413

    # 小体积 chunked 请求正常放行到路由校验（不会因中间件吞掉 body 而误报错）
    serve_mod.torch.tensor = lambda data, device=None: _FakeTensor(data)
    serve_mod.STATE.update(
        model=_FakePeftModel(),
        tokenizer=_FakeTokenizer(),
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        adapter=False,
        adapter_path=None,
        device="cpu",
    )
    small_payload = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")

    def small_chunks() -> Any:
        yield small_payload[:10]
        yield small_payload[10:]

    resp_ok = client.post(
        "/v1/chat/completions",
        content=small_chunks(),
        headers={"Content-Type": "application/json"},
    )
    assert resp_ok.status_code == 200


def test_serve_body_limit_middleware_returns_on_disconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BodySizeLimitMiddleware 在读体途中收到 http.disconnect（含已收部分分片）必须直接返回。"""
    import asyncio

    project, _ = _prepare_eval_project(tmp_path)
    serve_mod = _load_generated_module(
        project / "serve" / "app.py", "ftflow_gen_serve_disc", monkeypatch
    )
    for messages in (
        [{"type": "http.disconnect"}],
        [
            {"type": "http.request", "body": b'{"messages":', "more_body": True},
            {"type": "http.disconnect"},
        ],
    ):
        called = False
        stream = iter(messages)

        async def _downstream(_scope: Any, _receive: Any, _send: Any) -> None:
            nonlocal called
            called = True

        async def _receive(it: Any = stream) -> dict[str, Any]:
            return dict(next(it))

        async def _send(_msg: dict[str, Any]) -> None:
            raise AssertionError("disconnect path must not send response")

        middleware = serve_mod.BodySizeLimitMiddleware(_downstream)
        asyncio.run(middleware({"type": "http", "headers": []}, _receive, _send))
        assert called is False
