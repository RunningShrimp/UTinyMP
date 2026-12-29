"""编码智能体技能文档（skills/ftflow/SKILL.md）契约校验测试。

校验 frontmatter 合规、L1/L2/L3 与 R1–R6/G1–G6 护栏完整、全部引用命令（含全局选项后
子命令、二级子命令及 `-`/`--` flags）与真实 CLI parser 一致，以及退出码速查表与
core.errors.ALL_EXIT_CODES 精确 1:1 对齐。
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from ftflow.cli._parser import build_parser
from ftflow.core import errors

SKILL_PATH = Path(__file__).resolve().parents[1] / "skills" / "ftflow" / "SKILL.md"
FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)\Z", re.DOTALL)
FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_-]*)\r?\n(.*?)```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`\r\n]+)`")
EXIT_ROW_RE = re.compile(
    r"^\|\s*`?(\d+)`?\s*\|\s*`?(EXIT_[A-Z0-9_]+)`?\s*\|",
    re.MULTILINE,
)
INVOCATION_SPAN_RE = re.compile(r"(?:^|[\s;|&(/])ftflow\s+([^;\n`]+)")
SHELL_LANGS = frozenset({"", "sh", "bash", "shell", "zsh"})
WORD_GUARDRAIL_TOKENS = (
    "L1",
    "L2",
    "L3",
    "R1",
    "R2",
    "R3",
    "R4",
    "R6",
    "G1",
    "G2",
    "G3",
    "G4",
    "G5",
    "G6",
)
CLI_FLAG_TOKENS = ("--json",)


@dataclass(frozen=True)
class CommandInvocation:
    """从文档提取的单条 `ftflow` 命令引用。"""

    command: str
    second: str
    flags: tuple[str, ...]


def _load_skill() -> tuple[dict[str, object], str]:
    """读取 SKILL.md 并拆分 YAML frontmatter 与正文。"""
    assert SKILL_PATH.is_file(), f"缺少技能文档：{SKILL_PATH}"
    text = SKILL_PATH.read_text(encoding="utf-8")
    match = FRONTMATTER_RE.match(text)
    assert match is not None, "SKILL.md 缺少合法 YAML frontmatter 分隔符 ---"
    meta = yaml.safe_load(match.group(1))
    assert isinstance(meta, dict), "SKILL.md frontmatter 顶层必须是 YAML 映射"
    return meta, match.group(2)


def _parser_flags(parser: argparse.ArgumentParser) -> set[str]:
    """提取单个 argparse 解析器上声明的全部选项名。"""
    flags: set[str] = set()
    for action in parser._actions:
        flags.update(action.option_strings)
    return flags


def _top_level_subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """提取顶层子命令名到子解析器的映射。"""
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return dict(sub.choices)


def _nested_subparsers(subparser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """若子命令拥有二级 subparser，返回二级命令映射；否则返回空字典。"""
    for action in subparser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _second_level_choices(subparser: argparse.ArgumentParser) -> set[str]:
    """提取二级子命令或首个带 choices 枚举的位置参数合法取值。"""
    nested = _nested_subparsers(subparser)
    if nested:
        return set(nested.keys())
    for action in subparser._actions:
        if not action.option_strings and action.choices is not None:
            return {str(choice) for choice in action.choices}
    return set()


def _is_placeholder(token: str) -> bool:
    """判断 token 是否为文档占位符或可选参数片段（如 <subcommand>、[<name>]、[--cid）。"""
    return (
        (token.startswith("<") and token.endswith(">"))
        or (token.startswith("[") and token.endswith("]"))
        or token.startswith("[-")
    )


def _extract_flags(tokens: list[str]) -> tuple[str, ...]:
    """提取命令片段内的全部短/长选项名，展开 `[--a|--b]` 与 `--opt=val`。"""
    flags: list[str] = []
    for raw in tokens:
        cleaned = raw.strip("[](),")
        if not cleaned.startswith("-") or cleaned in {"-", "--"}:
            continue
        for part in cleaned.split("|"):
            name = part.strip("[](),").split("=", 1)[0]
            if name.startswith("-") and name not in {"-", "--"}:
                flags.append(name)
    return tuple(flags)


def _collect_command_snippets(body: str) -> list[str]:
    """提取 shell 代码块中的有效命令行与正文中的行内代码片段。"""
    snippets: list[str] = []
    for lang, content in FENCED_BLOCK_RE.findall(body):
        if lang.lower() not in SHELL_LANGS:
            continue
        for line in content.splitlines():
            code = line.split("#", 1)[0].strip()
            if code:
                snippets.append(code)
    without_fences = FENCED_BLOCK_RE.sub("", body)
    snippets.extend(INLINE_CODE_RE.findall(without_fences))
    return snippets


def _parse_segment_invocation(segment: str, global_flags: set[str]) -> CommandInvocation | None:
    """解析 `ftflow` 之后的命令片段；跳过前导全局选项并保留后续位置/选项 token。"""
    tokens = segment.split()
    idx = 0
    while idx < len(tokens) and tokens[idx] in global_flags:
        idx += 1
    if idx >= len(tokens):
        return None
    command = tokens[idx]
    if command.startswith("-") or _is_placeholder(command):
        return None
    rest = tokens[idx + 1 :]
    second = rest[0] if rest else ""
    return CommandInvocation(command=command, second=second, flags=_extract_flags(rest))


def _extract_invocations(snippets: list[str], global_flags: set[str]) -> list[CommandInvocation]:
    """从全部命令片段提取结构化的 `CommandInvocation` 列表。"""
    found: list[CommandInvocation] = []
    for snippet in snippets:
        for part in re.split(r"\s*(?:&&|\|\|)\s*", snippet):
            for match in INVOCATION_SPAN_RE.finditer(part):
                parsed = _parse_segment_invocation(match.group(1), global_flags)
                if parsed is not None:
                    found.append(parsed)
    return found


def _validate_invocations(
    invocations: list[CommandInvocation], parser: argparse.ArgumentParser
) -> tuple[list[str], list[str], list[str]]:
    """对照 build_parser() 校验顶层命令、二级命令与全部选项名。"""
    global_flags = _parser_flags(parser)
    subparsers = _top_level_subparsers(parser)
    unknown_top: list[str] = []
    unknown_second: list[str] = []
    unknown_flags: list[str] = []
    for inv in invocations:
        sub = subparsers.get(inv.command)
        if sub is None:
            unknown_top.append(inv.command)
            continue
        target_parser = sub
        valid_second = _second_level_choices(sub)
        if valid_second and inv.second and not inv.second.startswith("-"):
            if not _is_placeholder(inv.second):
                if inv.second not in valid_second:
                    unknown_second.append(f"{inv.command} {inv.second}")
                else:
                    target_parser = _nested_subparsers(sub).get(inv.second, sub)
        allowed_flags = global_flags | _parser_flags(target_parser)
        for flag in inv.flags:
            if flag not in allowed_flags:
                unknown_flags.append(f"{inv.command} {flag}")
    return unknown_top, unknown_second, unknown_flags


def test_skill_frontmatter_valid() -> None:
    """SKILL.md 须具备合法 agentskills.io YAML frontmatter。"""
    meta, body = _load_skill()
    assert meta.get("name") == "ftflow"
    description = meta.get("description")
    assert isinstance(description, str) and description.strip()
    assert len(description) <= 1024
    assert body.strip()


def test_skill_contains_required_guardrails() -> None:
    """正文须以词边界匹配完整包含 L1–L3、R1/R2/R3/R4/R6、G1–G6 与 --json 规则。"""
    _, body = _load_skill()
    missing_words = [
        token for token in WORD_GUARDRAIL_TOKENS if not re.search(rf"\b{re.escape(token)}\b", body)
    ]
    missing_flags = [
        token
        for token in CLI_FLAG_TOKENS
        if not re.search(rf"(?<![\w-]){re.escape(token)}(?![\w-])", body)
    ]
    assert not (missing_words + missing_flags), (
        f"SKILL.md 缺少关键护栏标识：{missing_words + missing_flags}"
    )


def test_skill_commands_match_cli_parser() -> None:
    """SKILL.md 中全部 `ftflow` 命令引用（顶层、二级与选项）必须存在于 build_parser()。"""
    _, body = _load_skill()
    parser = build_parser()
    invocations = _extract_invocations(_collect_command_snippets(body), _parser_flags(parser))

    assert len({inv.command for inv in invocations}) >= 20, "提取到的命令过少，请检查正则或文档"
    unknown_top, unknown_second, unknown_flags = _validate_invocations(invocations, parser)

    assert not unknown_top, f"SKILL.md 引用了不存在的顶层子命令：{sorted(set(unknown_top))}"
    assert not unknown_second, f"SKILL.md 引用了不存在的二级子命令：{sorted(set(unknown_second))}"
    assert not unknown_flags, f"SKILL.md 引用了不存在的 CLI 选项：{sorted(set(unknown_flags))}"


def test_invocation_validator_catches_global_flag_and_bad_options() -> None:
    """回归校验：`ftflow --json target bogus` 与未知选项必须被检出。"""
    parser = build_parser()
    invocations = _extract_invocations(
        ["ftflow --json target bogus", "ftflow logs job-1 --tail 50 --json"],
        _parser_flags(parser),
    )
    unknown_top, unknown_second, unknown_flags = _validate_invocations(invocations, parser)
    assert not unknown_top
    assert unknown_second == ["target bogus"]
    assert unknown_flags == ["logs --tail"]


def test_skill_exit_code_table_matches_core_errors() -> None:
    """退出码速查表必须与 core.errors.ALL_EXIT_CODES 精确 1:1 对齐。"""
    _, body = _load_skill()
    rows = [(int(code), name) for code, name in EXIT_ROW_RE.findall(body)]
    codes = [code for code, _ in rows]

    assert len(codes) == len(set(codes)), f"退出码表存在重复项：{codes}"
    assert set(codes) == set(errors.ALL_EXIT_CODES), (
        f"退出码表与 ALL_EXIT_CODES 不一致："
        f"缺 {sorted(set(errors.ALL_EXIT_CODES) - set(codes))}，"
        f"多 {sorted(set(codes) - set(errors.ALL_EXIT_CODES))}"
    )
    mismatched = [
        (code, name)
        for code, name in rows
        if not hasattr(errors, name) or getattr(errors, name) != code
    ]
    assert not mismatched, f"退出码常量名与数值不匹配：{mismatched}"
