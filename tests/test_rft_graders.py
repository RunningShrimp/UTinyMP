"""W4-3 声明式 RFT 评分器 DSL 与只读/试算 API 单测。"""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ftflow.api.app import create_app
from ftflow.core import rft_graders
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.workspace import init_workspace


def _make_client(tmp_path: Path) -> TestClient:
    root = tmp_path / "ws"
    init_workspace(root, "ws")
    app = create_app(root, token="grader-secret")
    client = TestClient(app)
    client.headers.update({"Authorization": "Bearer grader-secret"})
    return client


def _single_rule_spec(
    kind: rft_graders.RuleKind,
    params: dict[str, Any],
    *,
    pass_threshold: float = 0.7,
) -> rft_graders.GraderSpec:
    return rft_graders.GraderSpec(
        name="unit_grader",
        pass_threshold=pass_threshold,
        rules=[rft_graders.GraderRule(id="r1", kind=kind, params=params)],
    )


def test_no_shell_true_or_control_plane_exec_ast() -> None:
    """确认 rft_graders.py 零 shell=True 且控制面模块 AST 中无直接 eval/exec 调用。"""
    source_path = (
        Path(__file__).resolve().parents[1] / "src" / "ftflow" / "core" / "rft_graders.py"
    )
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "shell":
            assert not (isinstance(node.value, ast.Constant) and node.value.value is True)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"eval", "exec"}


def test_exact_match_options_and_precedence() -> None:
    spec = _single_rule_spec(
        "exact_match",
        {
            "expected": "fallback",
            "strip": True,
            "case_sensitive": False,
            "extract_final_line": True,
        },
    )
    sample = rft_graders.GraderSample(
        response="推理步骤 1\n推理步骤 2\n  ANSWER_OK  \n",
        expected="answer_ok",
    )
    res = rft_graders.evaluate_grader(spec, sample)
    assert res.score == 1.0
    assert res.passed is True

    # sample.expected 为 None 时回退到 params["expected"]
    res_fallback = rft_graders.evaluate_grader(
        spec, rft_graders.GraderSample(response="x\nFALLBACK")
    )
    assert res_fallback.score == 1.0

    # case_sensitive=True 区分大小写
    strict_spec = _single_rule_spec(
        "exact_match", {"strip": False, "case_sensitive": True, "extract_final_line": False}
    )
    assert (
        rft_graders.evaluate_grader(
            strict_spec, rft_graders.GraderSample(response="Yes", expected="yes")
        ).score
        == 0.0
    )
    assert (
        rft_graders.evaluate_grader(
            strict_spec, rft_graders.GraderSample(response=" Yes ", expected="Yes")
        ).score
        == 0.0
    )

    # 缺少 expected 抛 EXIT_CONFIG
    missing_spec = _single_rule_spec("exact_match", {})
    with pytest.raises(FtwError) as exc_info:
        rft_graders.evaluate_grader(missing_spec, rft_graders.GraderSample(response="hi"))
    assert exc_info.value.code == EXIT_CONFIG


def test_regex_matching_and_invalid_pattern() -> None:
    must_spec = _single_rule_spec(
        "regex", {"pattern": r"answer:\s*\d+", "must_match": True, "flags_ignorecase": True}
    )
    assert (
        rft_graders.evaluate_grader(
            must_spec, rft_graders.GraderSample(response="ANSWER: 42")
        ).score
        == 1.0
    )
    assert (
        rft_graders.evaluate_grader(must_spec, rft_graders.GraderSample(response="no digits")).score
        == 0.0
    )

    forbid_spec = _single_rule_spec("regex", {"pattern": r"error", "must_match": False})
    assert (
        rft_graders.evaluate_grader(
            forbid_spec, rft_graders.GraderSample(response="all good")
        ).score
        == 1.0
    )
    assert (
        rft_graders.evaluate_grader(forbid_spec, rft_graders.GraderSample(response="error!")).score
        == 0.0
    )

    for bad_pattern in ("[unclosed", "", "a" * 513):
        bad_spec = _single_rule_spec("regex", {"pattern": bad_pattern})
        with pytest.raises(FtwError) as exc_info:
            rft_graders.evaluate_grader(bad_spec, rft_graders.GraderSample(response="x"))
        assert exc_info.value.code == EXIT_CONFIG


def test_json_schema_fenced_extraction_and_bool_strictness() -> None:
    params: dict[str, Any] = {
        "extract_fence": True,
        "required": ["count", "ratio", "ok", "tags", "meta"],
        "properties": {
            "count": {"type": "integer", "minimum": 1, "maximum": 10},
            "ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "ok": {"type": "boolean"},
            "label": {"type": "string", "enum": ["a", "b"]},
            "tags": {"type": "array"},
            "meta": {"type": "object"},
        },
    }
    spec = _single_rule_spec("json_schema", params)
    fenced = (
        '说明文字\n```json\n'
        '{"count": 3, "ratio": 0.5, "ok": true, "label": "a", "tags": [1], "meta": {}}\n```'
    )
    assert (
        rft_graders.evaluate_grader(spec, rft_graders.GraderSample(response=fenced)).score == 1.0
    )

    # 关闭 extract_fence 时拒绝 markdown 代码块
    no_fence_spec = _single_rule_spec("json_schema", {**params, "extract_fence": False})
    assert (
        rft_graders.evaluate_grader(no_fence_spec, rft_graders.GraderSample(response=fenced)).score
        == 0.0
    )

    # 严格区分 bool 与 integer / number
    bool_as_int = '{"count": true, "ratio": 0.5, "ok": true, "tags": [], "meta": {}}'
    res_int = rft_graders.evaluate_grader(spec, rft_graders.GraderSample(response=bool_as_int))
    assert res_int.score == 0.0
    assert "integer" in res_int.outcomes[0].reason

    bool_as_num = '{"count": 2, "ratio": false, "ok": true, "tags": [], "meta": {}}'
    res_num = rft_graders.evaluate_grader(spec, rft_graders.GraderSample(response=bool_as_num))
    assert res_num.score == 0.0
    assert "number" in res_num.outcomes[0].reason

    # enum 严格区分 bool 与 int
    enum_spec = _single_rule_spec("json_schema", {"properties": {"v": {"enum": [1, 2]}}})
    assert (
        rft_graders.evaluate_grader(
            enum_spec, rft_graders.GraderSample(response='{"v": true}')
        ).score
        == 0.0
    )

    # 拒绝超出 minimum/maximum 与非法 JSON 常量 NaN
    assert (
        rft_graders.evaluate_grader(
            spec,
            rft_graders.GraderSample(
                response='{"count": 11, "ratio": 0.5, "ok": true, "tags": [], "meta": {}}'
            ),
        ).score
        == 0.0
    )
    assert (
        rft_graders.evaluate_grader(
            spec,
            rft_graders.GraderSample(
                response='{"count": 2, "ratio": NaN, "ok": true, "tags": [], "meta": {}}'
            ),
        ).score
        == 0.0
    )

    # 拒绝非法顶层数组与非法 schema 类型
    assert (
        rft_graders.evaluate_grader(spec, rft_graders.GraderSample(response="[1, 2]")).score == 0.0
    )
    with pytest.raises(FtwError) as exc_info:
        rft_graders.evaluate_grader(
            _single_rule_spec("json_schema", {"properties": {"x": {"type": "null"}}}),
            rft_graders.GraderSample(response='{"x": null}'),
        )
    assert exc_info.value.code == EXIT_CONFIG


def test_python_sandbox_fail_closed_and_isolated_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FTFLOW_HOST_SECRET", "top-secret-value-123")
    ok_code = (
        "import json, os, sys\n"
        "data = json.load(sys.stdin)\n"
        "leaked = os.environ.get('FTFLOW_HOST_SECRET') is not None\n"
        "score = 0.0 if leaked else (1.0 if data['response'] == data['expected'] else 0.25)\n"
        "print(json.dumps({'score': score, 'reason': 'leaked' if leaked else 'checked'}))\n"
    )
    spec = _single_rule_spec("python_sandbox", {"code": ok_code, "timeout_s": 2.0})
    sample = rft_graders.GraderSample(prompt="q", response="42", expected="42", metadata={"k": 1})

    # 默认 fail-closed
    with pytest.raises(FtwError) as exc_info:
        rft_graders.evaluate_grader(spec, sample)
    assert exc_info.value.code == EXIT_CONFIG

    # 显式开启后正常计分且宿主密钥环境变量不可见
    res = rft_graders.evaluate_grader(spec, sample, allow_python_sandbox=True)
    assert res.score == 1.0
    assert res.passed is True
    assert res.outcomes[0].reason == "checked"

    # 语法错误与运行时异常
    for bad_code in ("def broken(:\n  pass", "raise RuntimeError('boom')"):
        bad_spec = _single_rule_spec("python_sandbox", {"code": bad_code, "timeout_s": 1.0})
        bad_res = rft_graders.evaluate_grader(bad_spec, sample, allow_python_sandbox=True)
        assert bad_res.score == 0.0
        assert bad_res.passed is False
        assert "退出码" in bad_res.outcomes[0].reason


def test_python_sandbox_timeout_overflow_and_invalid_outputs() -> None:
    sample = rft_graders.GraderSample(response="hi")

    # 死循环超时必须被可靠杀掉（timeout_s 会被钳制到 >= 1.0）
    loop_spec = _single_rule_spec(
        "python_sandbox", {"code": "while True:\n    pass\n", "timeout_s": 0.1}
    )
    t0 = time.monotonic()
    loop_res = rft_graders.evaluate_grader(loop_spec, sample, allow_python_sandbox=True)
    elapsed = time.monotonic() - t0
    assert loop_res.score == 0.0
    assert "超时" in loop_res.outcomes[0].reason
    assert elapsed < 4.0

    # 超出 64 KiB stdout 上限必须拒绝
    flood_code = "import sys\nsys.stdout.write('x' * 70000)\n"
    flood_spec = _single_rule_spec("python_sandbox", {"code": flood_code, "timeout_s": 2.0})
    flood_res = rft_graders.evaluate_grader(flood_spec, sample, allow_python_sandbox=True)
    assert flood_res.score == 0.0
    assert "65536" in flood_res.outcomes[0].reason

    # 恰好 65536 字节合法 JSON 应可通过（动态拼接保持 code <= 4096 字符）
    exact_code = (
        "import sys\n"
        "prefix = '{\"score\": 1.0, \"reason\": \"'\n"
        "suffix = '\"}'\n"
        "pad = 'a' * (65536 - len(prefix) - len(suffix))\n"
        "sys.stdout.write(prefix + pad + suffix)\n"
    )
    exact_spec = _single_rule_spec("python_sandbox", {"code": exact_code, "timeout_s": 2.0})
    exact_res = rft_graders.evaluate_grader(exact_spec, sample, allow_python_sandbox=True)
    assert exact_res.score == 1.0

    # 非法 JSON、bool 分数、NaN 与越界分数
    for output in (
        "not json",
        json.dumps({"score": True}),
        '{"score": NaN}',
        json.dumps({"score": 1.5}),
        json.dumps({"score": -0.1}),
        json.dumps({"score": 0.5, "reason": 123}),
    ):
        bad_out_spec = _single_rule_spec(
            "python_sandbox", {"code": f"print({output!r})", "timeout_s": 2.0}
        )
        bad_out_res = rft_graders.evaluate_grader(bad_out_spec, sample, allow_python_sandbox=True)
        assert bad_out_res.score == 0.0
        assert bad_out_res.passed is False

    # 超长代码拒退
    with pytest.raises(FtwError) as exc_info:
        rft_graders.evaluate_grader(
            _single_rule_spec("python_sandbox", {"code": "#" * 4097}),
            sample,
            allow_python_sandbox=True,
        )
    assert exc_info.value.code == EXIT_CONFIG


def test_rubric_judge_dry_run_and_callback() -> None:
    spec = _single_rule_spec(
        "rubric_judge", {"criteria": ["准确性", "简洁性"], "scale_max": 5}, pass_threshold=0.7
    )
    sample = rft_graders.GraderSample(
        prompt="什么是 LoRA?", response="低秩适配", expected="低秩微调"
    )

    # dry-run 模式
    dry = rft_graders.evaluate_grader(spec, sample)
    assert dry.dry_run is True
    assert dry.score == 0.0
    assert dry.passed is False
    assert dry.warnings
    assert dry.outcomes[0].rendered_prompt is not None
    assert "准确性" in dry.outcomes[0].rendered_prompt
    assert "低秩适配" in dry.outcomes[0].rendered_prompt

    # 注入回调函数（返回元组并归一化）
    res_tuple = rft_graders.evaluate_grader(spec, sample, judge_fn=lambda _p, _s, _r: (4, "良好"))
    assert res_tuple.dry_run is False
    assert math.isclose(res_tuple.score, 0.8)
    assert res_tuple.passed is True
    assert res_tuple.outcomes[0].reason == "良好"

    # 注入回调返回 bool 或越界值 -> 0 分
    for bad_score in (True, -1, 6, math.nan):
        res_bad = rft_graders.evaluate_grader(
            spec, sample, judge_fn=lambda _p, _s, _r, v=bad_score: v
        )
        assert res_bad.score == 0.0

    # 参数校验
    for bad_params in (
        {"criteria": [], "scale_max": 5},
        {"criteria": ["   "], "scale_max": 5},
        {"criteria": ["ok"] * 11, "scale_max": 5},
        {"criteria": ["ok"], "scale_max": 1},
        {"criteria": ["ok"], "scale_max": 11},
        {"criteria": ["ok"], "scale_max": True},
    ):
        with pytest.raises(FtwError) as exc_info:
            rft_graders.evaluate_grader(_single_rule_spec("rubric_judge", bad_params), sample)
        assert exc_info.value.code == EXIT_CONFIG


def test_weighted_average_duplicate_ids_batch_and_presets() -> None:
    spec = rft_graders.GraderSpec(
        name="weighted",
        pass_threshold=0.75,
        rules=[
            rft_graders.GraderRule(
                id="r_match", kind="exact_match", weight=3.0, params={"expected": "ok"}
            ),
            rft_graders.GraderRule(
                id="r_regex", kind="regex", weight=1.0, params={"pattern": r"special"}
            ),
        ],
    )
    res = rft_graders.evaluate_grader(spec, rft_graders.GraderSample(response="ok"))
    assert math.isclose(res.score, 0.75)
    assert res.passed is True

    # 批量评分聚合
    report = rft_graders.evaluate_batch(
        spec,
        [
            rft_graders.GraderSample(response="ok"),
            rft_graders.GraderSample(response="nope"),
        ],
    )
    assert report.total == 2
    assert report.passed_count == 1
    assert math.isclose(report.pass_rate, 0.5)
    assert math.isclose(report.mean_score, 0.375)

    # 重复 rule id 拒退
    dup_spec = rft_graders.GraderSpec(
        name="dup",
        rules=[
            rft_graders.GraderRule(id="same", kind="exact_match", params={"expected": "a"}),
            rft_graders.GraderRule(id="same", kind="regex", params={"pattern": "a"}),
        ],
    )
    with pytest.raises(FtwError) as exc_info:
        rft_graders.evaluate_grader(dup_spec, rft_graders.GraderSample(response="a"))
    assert exc_info.value.code == EXIT_CONFIG

    # 空批量 / 超批量拒退
    for bad_batch in ([], [rft_graders.GraderSample(response="a")] * 51):
        with pytest.raises(FtwError) as exc_info:
            rft_graders.evaluate_batch(spec, bad_batch)
        assert exc_info.value.code == EXIT_CONFIG

    # 4 套内置预设且返回深拷贝
    presets = rft_graders.list_presets()
    names = {item["name"] for item in presets}
    assert names == {
        "json_api_output",
        "math_final_answer",
        "tool_call_format",
        "strict_classification",
    }
    p_json = rft_graders.get_preset("json_api_output")
    assert (
        rft_graders.evaluate_grader(
            p_json,
            rft_graders.GraderSample(response='```json\n{"status": "ok", "data": {"id": 1}}\n```'),
        ).passed
        is True
    )
    p_math = rft_graders.get_preset("math_final_answer")
    assert (
        rft_graders.evaluate_grader(
            p_math,
            rft_graders.GraderSample(response="计算完成\n答案：42\n42", expected="42"),
        ).passed
        is True
    )
    p_tool = rft_graders.get_preset("tool_call_format")
    assert (
        rft_graders.evaluate_grader(
            p_tool,
            rft_graders.GraderSample(response='{"name": "search", "arguments": {"q": "ai"}}'),
        ).passed
        is True
    )
    p_cls = rft_graders.get_preset("strict_classification")
    assert (
        rft_graders.evaluate_grader(
            p_cls, rft_graders.GraderSample(response=" Positive ", expected="positive")
        ).passed
        is True
    )
    with pytest.raises(FtwError) as exc_info:
        rft_graders.get_preset("missing_preset")
    assert exc_info.value.code == EXIT_CONFIG

    # Strict 模型拒绝 extra 字段
    with pytest.raises(ValidationError):
        rft_graders.GraderSample(response="ok", unknown=1)  # type: ignore[call-arg]


def test_rft_grader_api_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 预设只读端点
    resp_presets = client.get("/api/rft/graders/presets")
    assert resp_presets.status_code == 200
    presets = resp_presets.json()["presets"]
    assert len(presets) == 4
    preset_by_name = {item["name"]: item for item in presets}
    assert set(preset_by_name.keys()) == {
        "json_api_output",
        "math_final_answer",
        "tool_call_format",
        "strict_classification",
    }

    # 试算成功 -> 200
    resp_ok = client.post(
        "/api/rft/graders/test",
        json={
            "spec": preset_by_name["strict_classification"],
            "samples": [
                {"response": "spam", "expected": "spam"},
                {"response": "ham", "expected": "spam"},
            ],
        },
    )
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["total"] == 2
    assert body["passed_count"] == 1
    assert math.isclose(body["pass_rate"], 0.5)

    # python_sandbox 未显式开启 -> Problem Details（EXIT_CONFIG 按统一表映射 422）
    resp_denied = client.post(
        "/api/rft/graders/test",
        json={
            "spec": {
                "name": "sandbox_test",
                "rules": [
                    {
                        "id": "py",
                        "kind": "python_sandbox",
                        "params": {"code": "print('{\"score\": 1.0}')"},
                    }
                ],
            },
            "samples": [{"response": "hi"}],
        },
    )
    assert resp_denied.status_code == 422
    assert resp_denied.json()["code"] == EXIT_CONFIG

    # 重复 rule id / 非法正则 -> 422 Problem Details
    resp_dup = client.post(
        "/api/rft/graders/test",
        json={
            "spec": {
                "name": "dup_api",
                "rules": [
                    {"id": "dup", "kind": "regex", "params": {"pattern": "a"}},
                    {"id": "dup", "kind": "regex", "params": {"pattern": "b"}},
                ],
            },
            "samples": [{"response": "ab"}],
        },
    )
    assert resp_dup.status_code == 422
    assert resp_dup.json()["code"] == EXIT_CONFIG

    # 畸形 JSON -> 422 / extra 字段 -> 422 / 未授权 -> 401
    resp_extra = client.post(
        "/api/rft/graders/test",
        json={
            "spec": preset_by_name["strict_classification"],
            "samples": [{"response": "spam", "expected": "spam"}],
            "extra_field": True,
        },
    )
    assert resp_extra.status_code == 422

    unauth_client = TestClient(client.app)
    assert unauth_client.get("/api/rft/graders/presets").status_code == 401

    # HTTP 请求体自授 allow_python_sandbox=True 必须被明确拒绝（422 / EXIT_CONFIG）
    resp_self_grant = client.post(
        "/api/rft/graders/test",
        json={
            "spec": {
                "name": "sandbox_grant",
                "rules": [
                    {
                        "id": "py",
                        "kind": "python_sandbox",
                        "params": {"code": "print('{\"score\": 1.0}')"},
                    }
                ],
            },
            "samples": [{"response": "hi"}],
            "allow_python_sandbox": True,
        },
    )
    assert resp_self_grant.status_code == 422
    assert resp_self_grant.json()["code"] == EXIT_CONFIG

    # 即使规则中不含 python_sandbox，HTTP allow_python_sandbox=True 也必须拒退
    resp_grant_only = client.post(
        "/api/rft/graders/test",
        json={
            "spec": preset_by_name["strict_classification"],
            "samples": [{"response": "ok", "expected": "ok"}],
            "allow_python_sandbox": True,
        },
    )
    assert resp_grant_only.status_code == 422
    assert resp_grant_only.json()["code"] == EXIT_CONFIG

    # HTTP samples > 20 拒退 422
    resp_too_many = client.post(
        "/api/rft/graders/test",
        json={
            "spec": preset_by_name["strict_classification"],
            "samples": [{"response": "ok", "expected": "ok"}] * 21,
        },
    )
    assert resp_too_many.status_code == 422

    # 畸形深嵌套 JSON 与超大整数经 HTTP 不抛 500
    resp_deep = client.post(
        "/api/rft/graders/test",
        json={
            "spec": {"name": "deep_j", "rules": [{"id": "j", "kind": "json_schema", "params": {}}]},
            "samples": [{"response": "[" * 5000 + "]" * 5000}],
        },
    )
    assert resp_deep.status_code == 200
    assert resp_deep.json()["mean_score"] == 0.0

    resp_huge = client.post(
        "/api/rft/graders/test",
        json={
            "spec": {
                "name": "huge_j",
                "rules": [
                    {
                        "id": "j",
                        "kind": "json_schema",
                        "params": {"properties": {"n": {"type": "number"}}},
                    }
                ],
            },
            "samples": [{"response": '{"n": ' + "1" + "0" * 400 + "}"}],
        },
    )
    assert resp_huge.status_code == 200
    assert resp_huge.json()["mean_score"] == 0.0


def test_json_safety_depth_huge_int_and_overflow_float() -> None:
    """深嵌套、10**400 超大整数与 1e309 溢出浮点数均不得触发 500 或放行。"""
    huge_int = 10**400
    assert rft_graders._is_json_number(huge_int) is False

    # 无 type 约束的 json_schema 也必须拒绝 1e309（溢出为 inf）
    bare_schema = _single_rule_spec("json_schema", {})
    assert (
        rft_graders.evaluate_grader(
            bare_schema, rft_graders.GraderSample(response='{"x": 1e309}')
        ).score
        == 0.0
    )
    assert (
        rft_graders.evaluate_grader(
            bare_schema, rft_graders.GraderSample(response='{"x": -1e309}')
        ).score
        == 0.0
    )

    # 极深嵌套与超 MAX_JSON_DEPTH(64) 的嵌套均安全返回 0 分
    for depth in (100, 5000):
        nested = "[" * depth + "]" * depth
        res = rft_graders.evaluate_grader(bare_schema, rft_graders.GraderSample(response=nested))
        assert res.score == 0.0
        assert res.passed is False

    # 10**400 在 response、schema minimum 与 sandbox score 中均安全拦截
    num_spec = _single_rule_spec("json_schema", {"properties": {"n": {"type": "number"}}})
    res_huge = rft_graders.evaluate_grader(
        num_spec, rft_graders.GraderSample(response='{"n": ' + str(huge_int) + "}")
    )
    assert res_huge.score == 0.0

    with pytest.raises(FtwError) as exc_info:
        rft_graders.evaluate_grader(
            _single_rule_spec("json_schema", {"properties": {"n": {"minimum": huge_int}}}),
            rft_graders.GraderSample(response='{"n": 1}'),
        )
    assert exc_info.value.code == EXIT_CONFIG

    py_huge = _single_rule_spec(
        "python_sandbox",
        {"code": f"print('{{\"score\": {huge_int}}}')", "timeout_s": 2.0},
    )
    res_py_huge = rft_graders.evaluate_grader(
        py_huge, rft_graders.GraderSample(response="x"), allow_python_sandbox=True
    )
    assert res_py_huge.score == 0.0


def test_regex_redos_isolation_and_large_sandbox_stdin() -> None:
    """ReDoS 正则在隔离子进程 0.5s 超时终止（fail-closed）；>64 KiB stdin 无死锁。"""
    evil_spec = _single_rule_spec("regex", {"pattern": r"(a+)+$", "must_match": True})
    sample = rft_graders.GraderSample(response="a" * 35 + "!")
    t0 = time.monotonic()
    res = rft_graders.evaluate_grader(evil_spec, sample)
    elapsed = time.monotonic() - t0
    assert res.score == 0.0
    assert res.passed is False
    assert "超时" in res.outcomes[0].reason
    assert elapsed < 2.0

    # must_match=False 遇到超时也必须 fail-closed 返回 0 分
    forbid_evil = _single_rule_spec("regex", {"pattern": r"(a+)+$", "must_match": False})
    res_forbid = rft_graders.evaluate_grader(forbid_evil, sample)
    assert res_forbid.score == 0.0
    assert res_forbid.passed is False

    # >64 KiB stdin 经 TemporaryFile 传入 python_sandbox 无管道死锁
    large_sample = rft_graders.GraderSample(
        prompt="题" * 20000,
        response="答" * 20000,
        expected="参" * 10000,
    )
    echo_len_code = (
        "import json, sys\n"
        "data = json.load(sys.stdin)\n"
        "ok = len(data['prompt']) == 20000 and len(data['response']) == 20000\n"
        "print(json.dumps({'score': 1.0 if ok else 0.0, 'reason': 'utf8-large-ok'}))\n"
    )
    large_spec = _single_rule_spec("python_sandbox", {"code": echo_len_code, "timeout_s": 2.0})
    res_large = rft_graders.evaluate_grader(large_spec, large_sample, allow_python_sandbox=True)
    assert res_large.score == 1.0
    assert res_large.outcomes[0].reason == "utf8-large-ok"
