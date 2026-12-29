"""声明式 RFT 评分器 DSL：纯函数求值、隔离子进程沙箱与内置预设。

核心约束：
- 控制面进程内绝不使用 eval/exec 执行用户代码；python_sandbox 仅在显式开启时
  通过隔离的 `-I -S` 子进程与最小净化环境变量运行。
- rubric_judge 未注入 judge_fn 时仅执行 dry-run 并返回渲染后的 rubric prompt，
  绝不静默发起外部付费 API 请求。
- JSON Schema 校验严格区分 bool 与 integer/number，且不依赖第三方校验库。
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Literal

from pydantic import Field

from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.spec import Strict

NAME_PATTERN = r"^[a-z][a-z0-9_-]{0,63}$"
MAX_RULES = 20
MAX_TEXT_LEN = 32768
MAX_REGEX_LEN = 512
REGEX_TIMEOUT_S = 0.5
MAX_JSON_DEPTH = 64
MAX_SANDBOX_CODE_LEN = 4096
MIN_SANDBOX_TIMEOUT_S = 1.0
MAX_SANDBOX_TIMEOUT_S = 5.0
DEFAULT_SANDBOX_TIMEOUT_S = 2.0
MAX_SANDBOX_OUTPUT_BYTES = 65536
MAX_SANDBOX_STDERR_BYTES = 4096
MAX_SANDBOX_MEMORY_BYTES = 256 * 1024 * 1024
MAX_BATCH_SAMPLES = 50
MAX_RUBRIC_CRITERIA = 10
MIN_RUBRIC_SCALE = 2
MAX_RUBRIC_SCALE = 10
DEFAULT_RUBRIC_SCALE = 5
DEFAULT_PASS_THRESHOLD = 0.7
MAX_REASON_LEN = 500
_READ_CHUNK_BYTES = 4096

ALLOWED_JSON_TYPES = frozenset({"string", "integer", "number", "boolean", "array", "object"})
# -I 会忽略 PYTHONIOENCODING，实际隔离与 UTF-8 强制由 argv 的 -I -S -X utf8 保证；
# 此处保留最小环境变量声明以表达意图并兼容非 -I 调试场景。
_SANDBOX_ENV: dict[str, str] = {
    "PYTHONIOENCODING": "utf-8",
    "PYTHONDONTWRITEBYTECODE": "1",
}
_JSON_FENCE_RE = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*(.*?)```", re.DOTALL)

# 仅在隔离子进程中运行正则匹配，防止灾难性回溯阻塞控制面线程池。
_REGEX_HARNESS = (
    "import json, re, sys\n"
    "try:\n"
    "    import resource\n"
    "    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))\n"
    "except (ImportError, OSError, ValueError):\n"
    "    pass\n"
    "_data = json.load(sys.stdin)\n"
    "_flags = re.IGNORECASE if _data['ignorecase'] else 0\n"
    "_found = re.search(_data['pattern'], _data['text'], _flags) is not None\n"
    "sys.stdout.write('1' if _found else '0')\n"
)

# 仅在隔离子进程中运行：先设 CPU/内存上限（平台不支持时忽略），再执行用户脚本。
_SANDBOX_HARNESS = (
    "import math, sys\n"
    "try:\n"
    "    import resource\n"
    "except ImportError:\n"
    "    resource = None\n"
    "if resource is not None:\n"
    "    try:\n"
    "        _cpu = max(1, int(math.ceil(float(sys.argv[2]))) + 1)\n"
    "        resource.setrlimit(resource.RLIMIT_CPU, (_cpu, _cpu))\n"
    "    except (OSError, ValueError):\n"
    "        pass\n"
    "    try:\n"
    "        _mem = int(sys.argv[3])\n"
    "        resource.setrlimit(resource.RLIMIT_AS, (_mem, _mem))\n"
    "    except (OSError, ValueError):\n"
    "        pass\n"
    "_script = sys.argv[1]\n"
    "sys.argv = [_script]\n"
    'with open(_script, "r", encoding="utf-8") as _fh:\n'
    "    _src = _fh.read()\n"
    'exec(compile(_src, _script, "exec"), {"__name__": "__main__"})\n'
)

RuleKind = Literal["exact_match", "regex", "json_schema", "python_sandbox", "rubric_judge"]


class GraderRule(Strict):
    """单条 RFT 评分规则定义。"""

    id: str = Field(pattern=NAME_PATTERN)
    kind: RuleKind
    weight: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    description: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


class GraderSpec(Strict):
    """完整 RFT 评分器规范（包含通过阈值与加权规则列表）。"""

    name: str = Field(pattern=NAME_PATTERN)
    description: str = ""
    pass_threshold: float = Field(
        default=DEFAULT_PASS_THRESHOLD, ge=0.0, le=1.0, allow_inf_nan=False
    )
    rules: list[GraderRule] = Field(min_length=1, max_length=MAX_RULES)


class GraderSample(Strict):
    """单条待评分样本。"""

    prompt: str = Field(default="", max_length=MAX_TEXT_LEN)
    response: str = Field(max_length=MAX_TEXT_LEN)
    expected: str | None = Field(default=None, max_length=MAX_TEXT_LEN)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RuleOutcome(Strict):
    """单条规则的求值结果。"""

    rule_id: str
    kind: RuleKind
    weight: float = Field(gt=0.0, allow_inf_nan=False)
    score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    passed: bool
    reason: str = ""
    dry_run: bool = False
    rendered_prompt: str | None = None
    warnings: list[str] = Field(default_factory=list)


class GraderResult(Strict):
    """单条样本的聚合评分结果。"""

    grader_name: str
    score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    pass_threshold: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    passed: bool
    outcomes: list[RuleOutcome]
    dry_run: bool = False
    warnings: list[str] = Field(default_factory=list)


class BatchGraderReport(Strict):
    """批量样本评分汇总报告。"""

    grader_name: str
    pass_threshold: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    total: int = Field(ge=0)
    passed_count: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    mean_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    dry_run: bool = False
    results: list[GraderResult]


# judge_fn(rendered_prompt, sample, rule) -> 原始分 [0, scale_max] 或 (原始分, 理由)。
JudgeFn = Callable[[str, GraderSample, GraderRule], float | tuple[float, str]]


@dataclass(frozen=True)
class _EvalContext:
    """内部求值上下文（打包参数保持求值函数参数 <= 5）。"""

    allow_python_sandbox: bool = False
    judge_fn: JudgeFn | None = None
    pass_threshold: float = DEFAULT_PASS_THRESHOLD


def _clamp_unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def _is_json_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"不允许非标准 JSON 常量：{token}")


def _validate_json_finite(value: Any, max_depth: int = MAX_JSON_DEPTH) -> None:
    """迭代校验 JSON 树不含非有限浮点数（如 1e309 溢出为 inf）且未超过深度上限。"""
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"JSON 嵌套深度超过上限 {max_depth}")
        if isinstance(current, float) and not math.isfinite(current):
            raise ValueError("JSON 含非有限浮点数（Infinity/NaN）")
        if isinstance(current, dict):
            next_depth = depth + 1
            for item in current.values():
                stack.append((item, next_depth))
        elif isinstance(current, list):
            next_depth = depth + 1
            for item in current:
                stack.append((item, next_depth))


def _parse_strict_json(raw: str) -> Any:
    """严格解析 JSON：拒绝 NaN/Infinity、溢出浮点（1e309）与过深嵌套。"""
    parsed = json.loads(raw, parse_constant=_reject_json_constant)
    _validate_json_finite(parsed)
    return parsed


def _require_bool_param(rule: GraderRule, key: str, default: bool) -> bool:
    value = rule.params.get(key, default)
    if not isinstance(value, bool):
        raise FtwError(f"规则 {rule.id} 的参数 {key} 必须为布尔值", code=EXIT_CONFIG)
    return value


def _rule_passed(score: float, threshold: float) -> bool:
    # 即使整体通过阈值为 0，单条得分为 0 的规则也应标为未通过，避免误导排查。
    return score >= threshold if threshold > 0.0 else score > 0.0


def _ensure_unique_rule_ids(rules: list[GraderRule]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for rule in rules:
        if rule.id in seen and rule.id not in duplicates:
            duplicates.append(rule.id)
        seen.add(rule.id)
    if duplicates:
        joined = ", ".join(duplicates)
        raise FtwError(f"规则 ID 存在重复：{joined}", code=EXIT_CONFIG)


def _normalize_text(text: str, *, strip: bool, case_sensitive: bool, final_line: bool) -> str:
    value = text
    if final_line:
        lines = value.splitlines()
        if strip:
            non_empty = [line.strip() for line in lines if line.strip()]
            value = non_empty[-1] if non_empty else ""
        else:
            value = lines[-1] if lines else ""
    elif strip:
        value = value.strip()
    return value if case_sensitive else value.casefold()


def _eval_exact_match(rule: GraderRule, sample: GraderSample, _ctx: _EvalContext) -> RuleOutcome:
    expected = sample.expected if sample.expected is not None else rule.params.get("expected")
    if not isinstance(expected, str):
        raise FtwError(
            f"exact_match 规则 {rule.id} 缺少 expected 期望字符串",
            code=EXIT_CONFIG,
        )
    strip = _require_bool_param(rule, "strip", True)
    case_sensitive = _require_bool_param(rule, "case_sensitive", False)
    final_line = _require_bool_param(rule, "extract_final_line", False)
    actual_norm = _normalize_text(
        sample.response, strip=strip, case_sensitive=case_sensitive, final_line=final_line
    )
    expected_norm = _normalize_text(
        expected, strip=strip, case_sensitive=case_sensitive, final_line=False
    )
    matched = actual_norm == expected_norm
    reason = "精确匹配成功" if matched else "输出与期望值不匹配"
    return RuleOutcome(
        rule_id=rule.id,
        kind=rule.kind,
        weight=rule.weight,
        score=1.0 if matched else 0.0,
        passed=matched,
        reason=reason,
    )


def _run_regex_process(pattern: str, text: str, ignorecase: bool) -> _SandboxRun:
    try:
        payload_bytes = json.dumps(
            {"pattern": pattern, "text": text, "ignorecase": ignorecase},
            ensure_ascii=False,
        ).encode("utf-8")
    except UnicodeEncodeError as exc:
        return _SandboxRun(
            returncode=1,
            stdout=b"",
            stderr=f"样本含非法 Unicode 代理字符：{exc}".encode("utf-8", errors="replace"),
        )
    argv = [sys.executable, "-I", "-S", "-X", "utf8", "-c", _REGEX_HARNESS]
    with tempfile.TemporaryDirectory(prefix="ftflow-re-") as tmp_dir:
        return _spawn_isolated(argv, tmp_dir, payload_bytes, REGEX_TIMEOUT_S)


def _parse_regex_run(run: _SandboxRun, must_match: bool) -> tuple[float, bool, str]:
    if run.timed_out:
        reason = (
            f"regex 规则执行超时（>{REGEX_TIMEOUT_S:.1f}s），"
            "已终止子进程（疑似 ReDoS 回溯）"
        )
        return 0.0, False, reason
    if run.returncode != 0 or run.stdout not in (b"0", b"1"):
        err = run.stderr.decode("utf-8", errors="replace").strip()
        tail = err.splitlines()[-1] if err else "子进程异常"
        return 0.0, False, f"regex 子进程失败：{tail}"[:MAX_REASON_LEN]
    found = run.stdout == b"1"
    passed = found if must_match else not found
    if must_match:
        reason = "正则命中" if passed else "未命中必需正则模式"
    else:
        reason = "未命中禁止正则模式" if passed else "命中禁止正则模式"
    return 1.0 if passed else 0.0, passed, reason


def _eval_regex(rule: GraderRule, sample: GraderSample, _ctx: _EvalContext) -> RuleOutcome:
    pattern = rule.params.get("pattern")
    if not isinstance(pattern, str) or not pattern or len(pattern) > MAX_REGEX_LEN:
        raise FtwError(
            f"regex 规则 {rule.id} 的 pattern 必须为 1..{MAX_REGEX_LEN} 字符的字符串",
            code=EXIT_CONFIG,
        )
    must_match = _require_bool_param(rule, "must_match", True)
    ignorecase = _require_bool_param(rule, "flags_ignorecase", False)
    flags = re.IGNORECASE if ignorecase else 0
    try:
        re.compile(pattern, flags)
    except re.error as exc:
        raise FtwError(f"regex 规则 {rule.id} 正则非法：{exc}", code=EXIT_CONFIG) from exc
    run = _run_regex_process(pattern, sample.response, ignorecase)
    score, passed, reason = _parse_regex_run(run, must_match)
    return RuleOutcome(
        rule_id=rule.id,
        kind=rule.kind,
        weight=rule.weight,
        score=score,
        passed=passed,
        reason=reason,
    )


def _extract_json_text(response: str, extract_fence: bool) -> str:
    if extract_fence:
        for regex in (_JSON_FENCE_RE, _ANY_FENCE_RE):
            match = regex.search(response)
            if match is not None:
                return match.group(1).strip()
    return response.strip()


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(_json_equal(left[k], right[k]) for k in left)
    return bool(left == right)


def _validate_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        # Python 中 bool 是 int 子类，JSON Schema 严格要求区分两者。
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return _is_json_number(value)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return False


def _validate_property_schema(rule_id: str, prop: str, schema: Any) -> None:
    if not isinstance(schema, dict):
        raise FtwError(
            f"json_schema 规则 {rule_id} 属性 {prop} schema 必须为对象",
            code=EXIT_CONFIG,
        )
    if "type" in schema:
        expected_type = schema["type"]
        if not isinstance(expected_type, str) or expected_type not in ALLOWED_JSON_TYPES:
            raise FtwError(
                f"json_schema 规则 {rule_id} 属性 {prop} type 非法：{expected_type}",
                code=EXIT_CONFIG,
            )
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise FtwError(f"json_schema 规则 {rule_id} 属性 {prop} enum 必须为列表", code=EXIT_CONFIG)
    for bound in ("minimum", "maximum"):
        if bound in schema and not _is_json_number(schema[bound]):
            raise FtwError(
                f"json_schema 规则 {rule_id} 属性 {prop} {bound} 必须为有限数值",
                code=EXIT_CONFIG,
            )


def _validate_schema_params(rule: GraderRule) -> tuple[list[str], dict[str, dict[str, Any]]]:
    required = rule.params.get("required", [])
    if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
        raise FtwError(f"json_schema 规则 {rule.id} required 必须为字符串列表", code=EXIT_CONFIG)
    properties = rule.params.get("properties", {})
    if not isinstance(properties, dict):
        raise FtwError(f"json_schema 规则 {rule.id} properties 必须为对象", code=EXIT_CONFIG)
    for prop, schema in properties.items():
        if not isinstance(prop, str):
            raise FtwError(
                f"json_schema 规则 {rule.id} properties 键必须为字符串",
                code=EXIT_CONFIG,
            )
        _validate_property_schema(rule.id, prop, schema)
    return required, properties


def _validate_json_value(path: str, value: Any, schema: dict[str, Any], errors: list[str]) -> None:
    expected_type = schema.get("type")
    if expected_type is not None and not _validate_json_type(value, expected_type):
        errors.append(f"{path} 类型应为 {expected_type}")
        return
    if "enum" in schema and not any(_json_equal(value, item) for item in schema["enum"]):
        errors.append(f"{path} 不在允许枚举值内")
    if "minimum" in schema:
        if not _is_json_number(value) or value < schema["minimum"]:
            errors.append(f"{path} 小于最小值 {schema['minimum']}")
    if "maximum" in schema:
        if not _is_json_number(value) or value > schema["maximum"]:
            errors.append(f"{path} 大于最大值 {schema['maximum']}")


def _eval_json_schema(rule: GraderRule, sample: GraderSample, _ctx: _EvalContext) -> RuleOutcome:
    extract_fence = _require_bool_param(rule, "extract_fence", True)
    required, properties = _validate_schema_params(rule)
    raw = _extract_json_text(sample.response, extract_fence)
    try:
        parsed = _parse_strict_json(raw)
    except (UnicodeDecodeError, ValueError, RecursionError, json.JSONDecodeError) as exc:
        return RuleOutcome(
            rule_id=rule.id,
            kind=rule.kind,
            weight=rule.weight,
            score=0.0,
            passed=False,
            reason=f"JSON 解析失败：{exc}"[:MAX_REASON_LEN],
        )
    if (required or properties) and not isinstance(parsed, dict):
        return RuleOutcome(
            rule_id=rule.id,
            kind=rule.kind,
            weight=rule.weight,
            score=0.0,
            passed=False,
            reason="顶层 JSON 必须是对象",
        )
    errors: list[str] = []
    if isinstance(parsed, dict):
        for key in required:
            if key not in parsed:
                errors.append(f"缺少必填字段 {key}")
        for prop, schema in properties.items():
            if prop in parsed:
                _validate_json_value(prop, parsed[prop], schema, errors)
    passed = not errors
    reason = "JSON Schema 校验通过" if passed else "；".join(errors)[:MAX_REASON_LEN]
    return RuleOutcome(
        rule_id=rule.id,
        kind=rule.kind,
        weight=rule.weight,
        score=1.0 if passed else 0.0,
        passed=passed,
        reason=reason,
    )


def _drain_capped(
    stream: IO[bytes] | None, limit: int, out: bytearray, overflow: list[bool]
) -> None:
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            remaining = limit - len(out)
            if remaining > 0:
                out.extend(chunk[:remaining])
            if len(chunk) > remaining:
                overflow[0] = True
                break
    finally:
        stream.close()


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


def _validate_sandbox_params(rule: GraderRule) -> tuple[str, float]:
    code = rule.params.get("code")
    if not isinstance(code, str) or not code.strip() or len(code) > MAX_SANDBOX_CODE_LEN:
        raise FtwError(
            f"python_sandbox 规则 {rule.id} 的 code 必须为 1..{MAX_SANDBOX_CODE_LEN} 字符",
            code=EXIT_CONFIG,
        )
    raw_timeout = rule.params.get("timeout_s", DEFAULT_SANDBOX_TIMEOUT_S)
    if not _is_json_number(raw_timeout):
        raise FtwError(
            f"python_sandbox 规则 {rule.id} 的 timeout_s 必须为有限数值",
            code=EXIT_CONFIG,
        )
    timeout_s = max(MIN_SANDBOX_TIMEOUT_S, min(MAX_SANDBOX_TIMEOUT_S, float(raw_timeout)))
    return code, timeout_s


@dataclass(frozen=True)
class _SandboxRun:
    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    stdout_overflow: bool = False


def _spawn_isolated(
    argv: list[str], cwd: str, payload_bytes: bytes, timeout_s: float
) -> _SandboxRun:
    # 使用 TemporaryFile 供 stdin 读取，避免 >64 KiB 样本导致管道阻塞。
    with tempfile.TemporaryFile() as stdin_file:
        stdin_file.write(payload_bytes)
        stdin_file.seek(0)
        proc = subprocess.Popen(
            argv,
            stdin=stdin_file,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=dict(_SANDBOX_ENV),
            start_new_session=(os.name != "nt"),
        )
        return _collect_sandbox_io(proc, timeout_s)


def _run_sandbox_process(code: str, payload_bytes: bytes, timeout_s: float) -> _SandboxRun:
    with tempfile.TemporaryDirectory(prefix="ftflow-rft-") as tmp_dir:
        script_path = Path(tmp_dir) / "grader.py"
        script_path.write_text(code, encoding="utf-8")
        # -I 会忽略 PYTHONIOENCODING，因此显式传 -X utf8 固定标准流编码。
        argv = [
            sys.executable,
            "-I",
            "-S",
            "-X",
            "utf8",
            "-c",
            _SANDBOX_HARNESS,
            str(script_path),
            str(timeout_s),
            str(MAX_SANDBOX_MEMORY_BYTES),
        ]
        return _spawn_isolated(argv, tmp_dir, payload_bytes, timeout_s)


def _collect_sandbox_io(proc: subprocess.Popen[bytes], timeout_s: float) -> _SandboxRun:
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_overflow = [False]
    stderr_overflow = [False]
    t_out = threading.Thread(
        target=_drain_capped,
        args=(proc.stdout, MAX_SANDBOX_OUTPUT_BYTES, stdout_buf, stdout_overflow),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_capped,
        args=(proc.stderr, MAX_SANDBOX_STDERR_BYTES, stderr_buf, stderr_overflow),
        daemon=True,
    )
    t_out.start()
    t_err.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc)
    t_out.join(timeout=1.0)
    t_err.join(timeout=1.0)
    return _SandboxRun(
        returncode=None if timed_out else proc.returncode,
        stdout=bytes(stdout_buf),
        stderr=bytes(stderr_buf),
        timed_out=timed_out,
        stdout_overflow=stdout_overflow[0],
    )


def _parse_sandbox_run(run: _SandboxRun, timeout_s: float) -> tuple[float, str]:
    if run.timed_out:
        return 0.0, f"python_sandbox 执行超时（>{timeout_s:.1f}s），已终止子进程"
    if run.stdout_overflow:
        return 0.0, f"python_sandbox stdout 超过 {MAX_SANDBOX_OUTPUT_BYTES} 字节上限"
    if run.returncode != 0:
        err = run.stderr.decode("utf-8", errors="replace").strip()
        tail = err.splitlines()[-1] if err else "无错误输出"
        return 0.0, f"python_sandbox 退出码 {run.returncode}：{tail}"[:MAX_REASON_LEN]
    try:
        parsed = _parse_strict_json(run.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError, json.JSONDecodeError) as exc:
        return 0.0, f"python_sandbox stdout 不是合法 JSON：{exc}"[:MAX_REASON_LEN]
    if not isinstance(parsed, dict) or "score" not in parsed:
        return 0.0, "python_sandbox 输出 JSON 必须为包含 score 字段的对象"
    raw_score = parsed["score"]
    if not _is_json_number(raw_score) or not 0.0 <= float(raw_score) <= 1.0:
        return 0.0, "python_sandbox 输出 score 必须为 0.0..1.0 的有限非布尔数值"
    reason = parsed.get("reason", "")
    if reason is None:
        reason = ""
    if not isinstance(reason, str):
        return 0.0, "python_sandbox 输出 reason 必须为字符串"
    return float(raw_score), (reason or "python_sandbox 评分完成")[:MAX_REASON_LEN]


def _eval_python_sandbox(rule: GraderRule, sample: GraderSample, ctx: _EvalContext) -> RuleOutcome:
    if not ctx.allow_python_sandbox:
        raise FtwError(
            "python_sandbox 规则需要显式开启 allow_python_sandbox=True",
            code=EXIT_CONFIG,
        )
    code, timeout_s = _validate_sandbox_params(rule)
    payload = {
        "prompt": sample.prompt,
        "response": sample.response,
        "expected": sample.expected,
        "metadata": sample.metadata,
    }
    try:
        payload_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise FtwError(
            f"python_sandbox 样本无法序列化为严格 JSON：{exc}",
            code=EXIT_CONFIG,
        ) from exc
    run = _run_sandbox_process(code, payload_bytes, timeout_s)
    score, reason = _parse_sandbox_run(run, timeout_s)
    return RuleOutcome(
        rule_id=rule.id,
        kind=rule.kind,
        weight=rule.weight,
        score=score,
        passed=_rule_passed(score, ctx.pass_threshold),
        reason=reason,
    )


def _validate_rubric_params(rule: GraderRule) -> tuple[list[str], int]:
    criteria = rule.params.get("criteria")
    if (
        not isinstance(criteria, list)
        or not 1 <= len(criteria) <= MAX_RUBRIC_CRITERIA
        or not all(isinstance(item, str) and item.strip() for item in criteria)
    ):
        raise FtwError(
            f"rubric_judge 规则 {rule.id} 的 criteria 必须为 1..{MAX_RUBRIC_CRITERIA} 条非空字符串",
            code=EXIT_CONFIG,
        )
    scale_max = rule.params.get("scale_max", DEFAULT_RUBRIC_SCALE)
    if (
        not isinstance(scale_max, int)
        or isinstance(scale_max, bool)
        or not MIN_RUBRIC_SCALE <= scale_max <= MAX_RUBRIC_SCALE
    ):
        raise FtwError(
            f"rubric_judge 规则 {rule.id} 的 scale_max 必须为 "
            f"{MIN_RUBRIC_SCALE}..{MAX_RUBRIC_SCALE} 整数",
            code=EXIT_CONFIG,
        )
    return [item.strip() for item in criteria], scale_max


def _render_rubric_prompt(sample: GraderSample, criteria: list[str], scale_max: int) -> str:
    criteria_lines = "\n".join(f"{idx}. {item}" for idx, item in enumerate(criteria, start=1))
    expected_block = f"\n【参考答案】\n{sample.expected}\n" if sample.expected is not None else ""
    return (
        f"请依据下列评分准则，按 0 到 {scale_max} 的分值对模型回答打分：\n"
        f"{criteria_lines}\n\n"
        f"【题目】\n{sample.prompt}\n"
        f"{expected_block}"
        f"\n【模型回答】\n{sample.response}\n\n"
        f'请仅输出 JSON：{{"score": <0..{scale_max}>, "reason": "<简短理由>"}}'
    )


def _eval_rubric_judge(rule: GraderRule, sample: GraderSample, ctx: _EvalContext) -> RuleOutcome:
    criteria, scale_max = _validate_rubric_params(rule)
    rendered = _render_rubric_prompt(sample, criteria, scale_max)
    if ctx.judge_fn is None:
        warning = "rubric_judge 未注入 judge_fn：已执行 dry-run，未发起外部付费 API 请求"
        return RuleOutcome(
            rule_id=rule.id,
            kind=rule.kind,
            weight=rule.weight,
            score=0.0,
            passed=False,
            reason=warning,
            dry_run=True,
            rendered_prompt=rendered,
            warnings=[warning],
        )
    raw_out = ctx.judge_fn(rendered, sample, rule)
    if isinstance(raw_out, tuple) and len(raw_out) == 2:
        raw_score, raw_reason = raw_out
    else:
        raw_score, raw_reason = raw_out, ""
    if not _is_json_number(raw_score) or not 0.0 <= float(raw_score) <= float(scale_max):
        return RuleOutcome(
            rule_id=rule.id,
            kind=rule.kind,
            weight=rule.weight,
            score=0.0,
            passed=False,
            reason=f"judge_fn 返回分数非法，应为 0..{scale_max} 之间的有限非布尔数值",
            rendered_prompt=rendered,
        )
    normalized = _clamp_unit(float(raw_score) / float(scale_max))
    reason = str(raw_reason)[:MAX_REASON_LEN] if raw_reason else f"评分 {raw_score}/{scale_max}"
    return RuleOutcome(
        rule_id=rule.id,
        kind=rule.kind,
        weight=rule.weight,
        score=normalized,
        passed=_rule_passed(normalized, ctx.pass_threshold),
        reason=reason,
        rendered_prompt=rendered,
    )


_EVALUATORS: dict[RuleKind, Callable[[GraderRule, GraderSample, _EvalContext], RuleOutcome]] = {
    "exact_match": _eval_exact_match,
    "regex": _eval_regex,
    "json_schema": _eval_json_schema,
    "python_sandbox": _eval_python_sandbox,
    "rubric_judge": _eval_rubric_judge,
}


GRADER_PRESETS: dict[str, GraderSpec] = {
    "json_api_output": GraderSpec(
        name="json_api_output",
        description="校验 API JSON 输出结构（含 status 枚举与 data 对象）并排除拒答套话",
        pass_threshold=0.8,
        rules=[
            GraderRule(
                id="valid_json",
                kind="json_schema",
                weight=2.0,
                description="提取并校验顶层 status/data 字段",
                params={
                    "extract_fence": True,
                    "required": ["status", "data"],
                    "properties": {
                        "status": {"type": "string", "enum": ["ok", "error"]},
                        "data": {"type": "object"},
                    },
                },
            ),
            GraderRule(
                id="no_refusal",
                kind="regex",
                weight=1.0,
                description="拒绝包含道歉或拒答模板的输出",
                params={
                    "pattern": r"(sorry|i apologize|无法回答)",
                    "must_match": False,
                    "flags_ignorecase": True,
                },
            ),
        ],
    ),
    "math_final_answer": GraderSpec(
        name="math_final_answer",
        description="抽取末行最终数学答案精确比对，并校验答案标记格式",
        pass_threshold=1.0,
        rules=[
            GraderRule(
                id="final_line_match",
                kind="exact_match",
                weight=2.0,
                description="末行规范化精确匹配期望答案",
                params={"strip": True, "case_sensitive": False, "extract_final_line": True},
            ),
            GraderRule(
                id="answer_marker",
                kind="regex",
                weight=1.0,
                description="输出需包含明确的答案标识",
                params={
                    "pattern": r"(答案|answer|final)\s*[:：=]?\s*-?\d+",
                    "must_match": True,
                    "flags_ignorecase": True,
                },
            ),
        ],
    ),
    "tool_call_format": GraderSpec(
        name="tool_call_format",
        description="校验工具调用 JSON 含 name/arguments，并禁止泄露栈回溯",
        pass_threshold=0.8,
        rules=[
            GraderRule(
                id="tool_json",
                kind="json_schema",
                weight=2.0,
                description="工具调用须为含 name 字符串与 arguments 对象的 JSON",
                params={
                    "extract_fence": True,
                    "required": ["name", "arguments"],
                    "properties": {
                        "name": {"type": "string"},
                        "arguments": {"type": "object"},
                    },
                },
            ),
            GraderRule(
                id="no_traceback",
                kind="regex",
                weight=1.0,
                description="禁止输出 Python Traceback",
                params={
                    "pattern": r"Traceback \(most recent call last\)",
                    "must_match": False,
                    "flags_ignorecase": False,
                },
            ),
        ],
    ),
    "strict_classification": GraderSpec(
        name="strict_classification",
        description="分类标签严格精确匹配（忽略首尾空白与大小写）",
        pass_threshold=1.0,
        rules=[
            GraderRule(
                id="label_exact",
                kind="exact_match",
                weight=1.0,
                description="输出须严格等于期望分类标签",
                params={"strip": True, "case_sensitive": False, "extract_final_line": False},
            ),
        ],
    ),
}


def list_presets() -> list[dict[str, Any]]:
    """返回全部内置评分器预设的 JSON 可序列化副本列表。"""
    return [preset.model_dump(mode="json") for preset in GRADER_PRESETS.values()]


def get_preset(name: str) -> GraderSpec:
    """按名称获取内置评分器预设深拷贝；不存在时抛 EXIT_CONFIG。"""
    preset = GRADER_PRESETS.get(name)
    if preset is None:
        raise FtwError(f"未知 grader 预设：{name}", code=EXIT_CONFIG)
    return preset.model_copy(deep=True)


def evaluate_grader(
    spec: GraderSpec,
    sample: GraderSample,
    *,
    allow_python_sandbox: bool = False,
    judge_fn: JudgeFn | None = None,
) -> GraderResult:
    """按权重执行单样本全部规则求值并判定是否达标。"""
    _ensure_unique_rule_ids(spec.rules)
    ctx = _EvalContext(
        allow_python_sandbox=allow_python_sandbox,
        judge_fn=judge_fn,
        pass_threshold=spec.pass_threshold,
    )
    outcomes = [_EVALUATORS[rule.kind](rule, sample, ctx) for rule in spec.rules]
    total_weight = sum(item.weight for item in outcomes)
    weighted = sum(item.score * item.weight for item in outcomes) / total_weight
    score = _clamp_unit(weighted)
    warnings = [msg for item in outcomes for msg in item.warnings]
    return GraderResult(
        grader_name=spec.name,
        score=score,
        pass_threshold=spec.pass_threshold,
        passed=score >= spec.pass_threshold,
        outcomes=outcomes,
        dry_run=any(item.dry_run for item in outcomes),
        warnings=warnings,
    )


def evaluate_batch(
    spec: GraderSpec,
    samples: list[GraderSample],
    *,
    allow_python_sandbox: bool = False,
    judge_fn: JudgeFn | None = None,
) -> BatchGraderReport:
    """批量执行样本评分（限制 1..50 条）并汇总均值与通过率。"""
    _ensure_unique_rule_ids(spec.rules)
    if not 1 <= len(samples) <= MAX_BATCH_SAMPLES:
        raise FtwError(
            f"samples 数量必须在 1..{MAX_BATCH_SAMPLES} 之间（当前 {len(samples)}）",
            code=EXIT_CONFIG,
        )
    results = [
        evaluate_grader(
            spec,
            sample,
            allow_python_sandbox=allow_python_sandbox,
            judge_fn=judge_fn,
        )
        for sample in samples
    ]
    total = len(results)
    passed_count = sum(1 for item in results if item.passed)
    return BatchGraderReport(
        grader_name=spec.name,
        pass_threshold=spec.pass_threshold,
        total=total,
        passed_count=passed_count,
        pass_rate=_clamp_unit(passed_count / total),
        mean_score=_clamp_unit(sum(item.score for item in results) / total),
        dry_run=any(item.dry_run for item in results),
        results=results,
    )
