"""ChatBackend Protocol + rule/llm 双实现（REQ-M1-003，T-M1-09）。

对照基准：docs/design/agent-workflow/08-m1-scope.md §2/§3 与
docs/adr/0016-planner-llm-provider.md 三条件分界。
所有 LLM 路径用注入 stub caller，不打真实网络（门禁约束）。
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from ftflow.agent.planner import (
    ACTION_CONFIRM_BRIEF,
    ACTION_DEPLOY,
    ACTION_ESCALATE,
    ACTION_EVAL,
    ACTION_EXPORT,
    ACTION_LOGS,
    ACTION_PLAYGROUND,
    ACTION_REOPEN,
    ACTION_SPEC_FIELD,
    ACTION_STATUS,
    ACTION_STOP,
    ACTION_TARGETS,
    BRIEF_KEY,
    DEFAULT_CONSTRAINT,
    DEFAULT_NON_GOAL,
    DEFAULT_NOVICE_ACCEPTANCE,
    INTENT_ACTION,
    INTENT_CONFIRM,
    INTENT_EDIT,
    INTENT_OFF_TOPIC,
    INTENT_PROVIDE_INFO,
    INTENT_REVISE,
    LLM_INTENTS,
    LLM_SYSTEM_PROMPT,
    SLOT_ACCEPTANCE,
    SLOT_BASE_MODEL,
    SLOT_CONSTRAINT,
    SLOT_DATA_PATH,
    SLOT_DATA_STRATEGY,
    SLOT_KEYS,
    SLOT_NON_GOAL,
    SLOT_TARGET,
    ChatBackend,
    ChatBackendError,
    ChatState,
    LlmChatBackend,
    RuleChatBackend,
    build_backend,
)
from ftflow.core.errors import EXIT_CONFIG

REQUIRED_THREE: dict[str, Any] = {
    SLOT_DATA_PATH: "~/data/qa_200.jsonl",
    SLOT_ACCEPTANCE: "loss < 2.0",
    SLOT_BASE_MODEL: "Qwen2.5-0.5B",
}
ALL_FIVE: dict[str, Any] = {
    **REQUIRED_THREE,
    SLOT_CONSTRAINT: "本机跑 1 小时内",
    SLOT_NON_GOAL: ["多语言"],
}
ASK_HISTORY: list[dict[str, Any]] = [{"role": "user", "content": "用客服问答数据微调个小模型"}]


def _llm_config() -> dict[str, Any]:
    return {
        "provider": "openai",
        "model": "test-model",
        "base_url": "http://127.0.0.1:9/v1",
        "api_key_env": None,
    }


def _failing_caller(prompt: str) -> str:
    raise RuntimeError("连接失败")


# --- 规则后端：澄清剧本 --------------------------------------------------------


def test_req_m1_003_rule_backend_clarify_no_key() -> None:
    """无配置 → 工厂返回 rule 后端；空槽位首轮出澄清问句（≤3 问，问数据位置）。"""
    backend = build_backend(None, None)
    assert backend.name == "rule"
    assert isinstance(backend, ChatBackend)
    turn = backend.turn(ChatState.DRAFTING, {}, [], "帮我微调一个自己的模型")
    assert turn.intent == INTENT_OFF_TOPIC
    assert turn.next_state == ChatState.CLARIFYING
    assert "数据文件在哪" in turn.reply
    assert turn.reply.count("？") <= 3
    assert turn.actions == ()


def test_req_m1_003_rule_slot_data_path() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.CLARIFYING, {}, [], "数据在 ~/Desktop/service_qa_200.jsonl")
    assert turn.intent == INTENT_PROVIDE_INFO
    assert turn.slot_updates[SLOT_DATA_PATH] == "~/Desktop/service_qa_200.jsonl"


def test_req_m1_003_rule_slot_base_model() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.CLARIFYING, {}, [], "基座用 Qwen2.5-0.5B")
    assert turn.slot_updates[SLOT_BASE_MODEL] == "Qwen2.5-0.5B"


def test_req_m1_003_rule_slot_acceptance() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.CLARIFYING, {}, [], "验收判据：loss < 2.0")
    assert turn.slot_updates[SLOT_ACCEPTANCE] == "loss < 2.0"
    turn2 = backend.turn(ChatState.CLARIFYING, {}, [], "exact-match>=0.6 就行")
    assert turn2.slot_updates[SLOT_ACCEPTANCE] == "exact-match >= 0.6"


def test_req_m1_003_rule_slot_constraint() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.CLARIFYING, {}, [], "本机跑，1 小时内")
    constraint = turn.slot_updates[SLOT_CONSTRAINT]
    assert "本机跑" in constraint
    assert "1 小时内" in constraint


def test_req_m1_003_rule_slot_non_goal() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.CLARIFYING, {}, [], "不做多语言，不改基座")
    assert turn.slot_updates[SLOT_NON_GOAL] == ["多语言", "改基座"]


def test_req_m1_003_rule_slot_model_keeps_org_prefix() -> None:
    """组织前缀的模型 id 要完整保留——截成裸 id 解析不到快照、HF 拉 401。"""
    backend = RuleChatBackend()
    turn = backend.turn(
        ChatState.CLARIFYING, {}, [], "用 raw.jsonl 微调 Qwen/Qwen2.5-0.5B-Instruct"
    )
    assert turn.slot_updates[SLOT_BASE_MODEL] == "Qwen/Qwen2.5-0.5B-Instruct"


def test_status_questions_map_to_status_action() -> None:
    """「训练完了吗/结果如何/好了吗」归 status——running/done 态最高频问句
    （chat-e2e UX 缺口 1：当 off-topic 会把人推向转人工）。泛化的「怎么样」
    不收：会吞掉合法的 off-topic（「今天天气怎么样」）。"""
    backend = RuleChatBackend()
    for text in ("训练完了吗", "结果如何", "结果怎么样", "好了吗"):
        turn = backend.turn(ChatState.CLARIFYING, {}, [], text)
        assert ACTION_STATUS in turn.actions, text
    assert backend.turn(ChatState.CLARIFYING, {}, [], "今天天气怎么样").intent == "off_topic"


def test_constraint_strips_self_prefix() -> None:
    """「约束：本机冒烟」提取值剥掉自引用前缀——简报行渲染时还要再加一次
    「约束：」（chat-e2e UX 缺口 2：不剥就出现「约束：约束：本机冒烟」）。"""
    backend = RuleChatBackend()
    turn = backend.turn(
        ChatState.CLARIFYING, {}, [],
        "用 raw.jsonl 微调 Qwen2.5-0.5B-Instruct，验收 loss<2.0，"
        "约束：本机冒烟，非目标：多语言",
    )
    assert turn.slot_updates[SLOT_CONSTRAINT] == "本机冒烟"
    assert "约束：约束" not in turn.reply


def test_req_m1_003_rule_slot_non_goal_named_prefix() -> None:
    """「非目标：X」要能识别——澄清问题自己引导这种说法（真机实测抓出）。

    2026-11-17 真机对话实测：首条诉求带「非目标：多语言」、追问轮答
    「非目标：多语言」，两轮都不被识别，澄清循环死锁在非目标槽位。
    """
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.CLARIFYING, {}, [], "非目标：多语言")
    assert turn.slot_updates[SLOT_NON_GOAL] == ["多语言"]
    # 同子句更具体的否定词优先：剥「不做」得「翻译」，不整句收录。
    mixed = backend.turn(ChatState.CLARIFYING, {}, [], "非目标：不做翻译")
    assert mixed.slot_updates[SLOT_NON_GOAL] == ["翻译"]


# --- 跳过语义（08 §0 R6：只对约束/非目标生效，落显式默认并复述） ----------------


def test_req_m1_003_rule_skip_defaults_and_restates() -> None:
    backend = RuleChatBackend()
    first = backend.turn(ChatState.CLARIFYING, dict(REQUIRED_THREE), ASK_HISTORY, "跳过")
    assert first.slot_updates[SLOT_CONSTRAINT] == DEFAULT_CONSTRAINT
    assert DEFAULT_CONSTRAINT in first.reply  # 复述确认
    assert "非目标" in first.reply  # 还差非目标，未到 briefing
    merged = {**REQUIRED_THREE, SLOT_CONSTRAINT: DEFAULT_CONSTRAINT}
    second = backend.turn(ChatState.CLARIFYING, merged, ASK_HISTORY, "跳过")
    assert second.slot_updates[SLOT_NON_GOAL] == DEFAULT_NON_GOAL
    assert DEFAULT_NON_GOAL[0] in second.reply  # 复述确认
    assert second.next_state == ChatState.BRIEFING
    assert ACTION_CONFIRM_BRIEF in second.actions


def test_req_m1_003_rule_skip_targeted_slot() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.CLARIFYING, dict(REQUIRED_THREE), ASK_HISTORY, "约束跳过")
    assert turn.slot_updates[SLOT_CONSTRAINT] == DEFAULT_CONSTRAINT
    merged = {**REQUIRED_THREE, SLOT_CONSTRAINT: DEFAULT_CONSTRAINT}
    turn2 = backend.turn(ChatState.CLARIFYING, merged, ASK_HISTORY, "非目标：跳过")
    assert turn2.slot_updates[SLOT_NON_GOAL] == DEFAULT_NON_GOAL


def test_req_m1_003_rule_skip_rejected_on_required_slot() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.DRAFTING, {}, [], "跳过")
    assert turn.intent == INTENT_PROVIDE_INFO
    assert SLOT_DATA_PATH not in turn.slot_updates
    assert "不能跳过" in turn.reply
    assert "数据文件在哪" in turn.reply
    assert turn.next_state == ChatState.CLARIFYING


# --- 简报合成 ------------------------------------------------------------------


def test_req_m1_003_rule_all_slots_direct_to_briefing() -> None:
    backend = RuleChatBackend()
    text = (
        "数据在 ~/data/qa_200.jsonl，基座 Qwen2.5-0.5B，验收 loss<2.0，"
        "本机跑 1 小时内，不做多语言"
    )
    turn = backend.turn(ChatState.CLARIFYING, {}, ASK_HISTORY, text)
    assert turn.next_state == ChatState.BRIEFING
    assert turn.actions == (ACTION_CONFIRM_BRIEF,)
    assert "请确认" in turn.reply
    brief = turn.slot_updates[BRIEF_KEY]
    assert brief["background"] == "用客服问答数据微调个小模型"
    assert "~/data/qa_200.jsonl" in brief["goal"]
    assert "Qwen2.5-0.5B" in brief["goal"]
    assert brief["non_goals"] == ["多语言"]
    item = brief["acceptance"][0]
    assert item["criterion"] == "eval loss < 2.0"
    # 证据位置与产物对齐：指标值在评测报告，summary.json 只有任务级字段。
    assert item["how_to_verify"] == (
        "评测 loss 末值 < 2.0（ftflow eval 后看 reports/evaluation.json）"
    )
    # 08 §2 边界：drafting 一次给全五项也直达 briefing。
    drafting = backend.turn(ChatState.DRAFTING, {}, ASK_HISTORY, text)
    assert drafting.next_state == ChatState.BRIEFING


def test_req_m1_003_rule_acceptance_unparsed_degrades() -> None:
    backend = RuleChatBackend()
    extracted = backend.turn(ChatState.CLARIFYING, {}, [], "验收：效果要好")
    assert extracted.slot_updates[SLOT_ACCEPTANCE] == "效果要好"
    slots = {**ALL_FIVE, SLOT_ACCEPTANCE: "效果要好"}
    turn = backend.turn(ChatState.CLARIFYING, slots, ASK_HISTORY, "验收：效果要好")
    item = turn.slot_updates[BRIEF_KEY]["acceptance"][0]
    assert item["criterion"] == "训练成功完成"
    assert "阈值未解析" in item["how_to_verify"]  # 显式标注
    assert "效果要好" in item["how_to_verify"]  # 引用原文
    assert "exit_code" in item["how_to_verify"]  # summary.json 只能判任务成败，不含指标


def test_req_m1_003_rule_conflict_keeps_new_and_notes_old() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(
        ChatState.CLARIFYING, dict(REQUIRED_THREE), ASK_HISTORY, "改成 loss < 1.5"
    )
    assert turn.slot_updates[SLOT_ACCEPTANCE] == "loss < 1.5"
    assert "以新值为准" in turn.reply
    assert "loss < 2.0" in turn.reply  # 旧值留痕


# --- 意图分流：off_topic / confirm / 动作词 / revise ----------------------------


def test_req_m1_003_rule_off_topic_escalates_after_two() -> None:
    backend = RuleChatBackend()
    first = backend.turn(ChatState.CLARIFYING, {}, [], "今天天气怎么样")
    assert first.intent == INTENT_OFF_TOPIC
    assert first.actions == ()
    history = [
        {"role": "user", "content": "今天天气怎么样"},
        {"role": "assistant", "content": first.reply, "intent": INTENT_OFF_TOPIC},
    ]
    second = backend.turn(ChatState.CLARIFYING, {}, history, "今天天气怎么样")
    assert second.intent == INTENT_OFF_TOPIC
    assert second.actions == (ACTION_ESCALATE,)


def test_req_m1_003_rule_confirm_in_briefing() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.BRIEFING, dict(ALL_FIVE), ASK_HISTORY, "确认，可以")
    assert turn.intent == INTENT_CONFIRM
    assert turn.actions == (ACTION_CONFIRM_BRIEF,)
    assert turn.next_state is None
    assert BRIEF_KEY not in turn.slot_updates


def test_req_m1_003_rule_action_words() -> None:
    backend = RuleChatBackend()
    stop = backend.turn(ChatState.RUNNING, {}, [], "停下")
    assert stop.intent == INTENT_ACTION
    assert ACTION_STOP in stop.actions
    deploy = backend.turn(ChatState.CLARIFYING, {}, [], "开始部署吧")
    assert deploy.actions == (ACTION_DEPLOY,)
    inspect = backend.turn(ChatState.RUNNING, {}, [], "看下日志和状态")
    assert ACTION_LOGS in inspect.actions
    assert ACTION_STATUS in inspect.actions


def test_req_m1_003_rule_revise_reopens_clarify() -> None:
    backend = RuleChatBackend()
    turn = backend.turn(ChatState.BRIEFING, dict(ALL_FIVE), ASK_HISTORY, "不对，基座换一个")
    assert turn.intent == INTENT_REVISE
    assert turn.next_state == ChatState.CLARIFYING
    assert "要改哪一项" in turn.reply


# --- LlmChatBackend：三条件分界（ADR-0016） -------------------------------------


def test_req_m1_003_llm_fallback_on_error() -> None:
    rule = RuleChatBackend()
    backend = LlmChatBackend(
        provider="openai", model="test-model", fallback=rule, caller=_failing_caller
    )
    user_input = "数据在 ~/d/qa.jsonl"
    turn = backend.turn(ChatState.CLARIFYING, {}, [], user_input)
    fallback_turn = rule.turn(ChatState.CLARIFYING, {}, [], user_input)
    assert "已降级 rule" in turn.reply
    assert turn.intent == fallback_turn.intent
    assert turn.slot_updates == fallback_turn.slot_updates
    assert turn.next_state == fallback_turn.next_state
    assert turn.actions == fallback_turn.actions


def test_req_m1_003_llm_invalid_schema_degrades() -> None:
    rule = RuleChatBackend()
    not_json = LlmChatBackend(
        provider="p", model="m", fallback=rule, caller=lambda prompt: "好的，我来帮你训练！"
    )
    assert "已降级 rule" in not_json.turn(ChatState.CLARIFYING, {}, [], "你好").reply
    bad_intent = LlmChatBackend(
        provider="p",
        model="m",
        fallback=rule,
        caller=lambda prompt: '{"intent": "execute_all", "slot_updates": {}, "reply": "好"}',
    )
    assert "已降级 rule" in bad_intent.turn(ChatState.CLARIFYING, {}, [], "你好").reply
    unknown_slot = LlmChatBackend(
        provider="p",
        model="m",
        fallback=rule,
        caller=lambda prompt: '{"intent": "provide_info", '
        '"slot_updates": {"hacking": "x"}, "reply": "好"}',
    )
    degraded = unknown_slot.turn(ChatState.CLARIFYING, {}, [], "你好")
    assert "已降级 rule" in degraded.reply
    assert "hacking" not in degraded.slot_updates


def test_req_m1_003_llm_success_uses_llm_understanding() -> None:
    payload = (
        '{"intent": "provide_info", "slot_updates": {"base_model": "Qwen2.5-0.5B"}, '
        '"reply": "已识别基座 Qwen2.5-0.5B"}'
    )
    backend = LlmChatBackend(
        provider="p", model="m", fallback=RuleChatBackend(), caller=lambda prompt: payload
    )
    turn = backend.turn(ChatState.CLARIFYING, {}, [], "就微调 Qwen2.5-0.5B 吧")
    assert turn.intent == INTENT_PROVIDE_INFO
    assert turn.slot_updates[SLOT_BASE_MODEL] == "Qwen2.5-0.5B"
    assert "已识别基座" in turn.reply
    assert "还差" in turn.reply  # 缺口提示由确定性代码补
    assert "已降级" not in turn.reply


# --- 工厂函数：三条件分界 --------------------------------------------------------


def test_req_m1_003_factory_unconfigured_returns_rule() -> None:
    assert build_backend(None).name == "rule"
    assert build_backend({}).name == "rule"
    assert build_backend({"provider": "p"}).name == "rule"  # 缺 model 同样视为未配置
    assert build_backend(_llm_config(), "rule").name == "rule"  # 显式 rule 强制


def test_req_m1_003_factory_configured_returns_llm() -> None:
    backend = build_backend(_llm_config())
    assert backend.name == "llm"
    assert isinstance(backend, LlmChatBackend)


def test_req_m1_003_llm_backend_unconfigured_error() -> None:
    with pytest.raises(ChatBackendError) as explicit:
        build_backend(None, "llm")
    assert "distill.teacher" in (explicit.value.hint or "")
    assert explicit.value.code == EXIT_CONFIG
    with pytest.raises(ChatBackendError):
        build_backend({"provider": "p"}, "llm")  # provider 有但 model 缺，同样报错
    with pytest.raises(ChatBackendError):
        LlmChatBackend(provider="", model="m")  # 直接构造空 provider 也拦


def test_build_backend_from_env_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_backend_from_env：仅在 FTFLOW_LLM_MODEL 显式配置时启用 LLM，否则回退 rule。"""
    from ftflow.agent.planner import build_backend_from_env

    for var in (
        "FTFLOW_LLM_MODEL",
        "FTFLOW_LLM_BASE_URL",
        "FTFLOW_LLM_API_KEY",
        "FTFLOW_LLM_PROVIDER",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    assert build_backend_from_env().name == "rule"

    # 仅设置 OPENAI_BASE_URL 不得劫持默认规则模式
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    assert build_backend_from_env().name == "rule"

    # 显式设了 FTFLOW_LLM_MODEL + OPENAI_BASE_URL → 启用 LLM
    monkeypatch.setenv("FTFLOW_LLM_MODEL", "qwen-test")
    llm = build_backend_from_env()
    assert llm.name == "llm" and isinstance(llm, LlmChatBackend)

    # FTFLOW_LLM_BASE_URL + FTFLOW_LLM_API_KEY 优先生效
    monkeypatch.setenv("FTFLOW_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("FTFLOW_LLM_API_KEY", "sk-test")
    llm2 = build_backend_from_env()
    assert llm2.name == "llm" and isinstance(llm2, LlmChatBackend)


def test_anthropic_messages_payload_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Anthropic 协议：走 /v1/messages、x-api-key、anthropic-version 与顶层 system。"""
    import httpx

    from ftflow.agent.planner import LlmBackendConfig, LlmEndpoint

    captured: dict[str, Any] = {}
    secret = "sk-ant-test-key-123456"

    seen_streams: list[dict[str, Any]] = []
    real_client = httpx.Client

    def fake_handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "text",
                        "text": (
                            '{"intent":"provide_info",'
                            '"slot_updates":{"base_model":"Qwen2.5-0.5B"},'
                            '"reply":"已收到"}'
                        ),
                    }
                ]
            },
        )

    class _MockClient(real_client):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(fake_handler)
            super().__init__(*args, **kwargs)

        def stream(self, method: str, url: Any, **kwargs: Any) -> Any:
            seen_streams.append(dict(kwargs))
            return super().stream(method, url, **kwargs)

    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    monkeypatch.setattr(httpx, "Client", _MockClient)
    endpoint = LlmEndpoint(
        provider="anthropic",
        model="claude-test",
        base_url="https://anthropic.invalid",
        secret_getter=lambda: secret,
    )
    assert secret not in repr(endpoint)
    backend = LlmChatBackend.from_config(LlmBackendConfig(endpoint=endpoint))
    turn = backend.turn(ChatState.CLARIFYING, {}, [], "用 Qwen2.5-0.5B")
    assert turn.slot_updates[SLOT_BASE_MODEL] == "Qwen2.5-0.5B"
    assert captured["url"] == "https://anthropic.invalid/v1/messages"
    assert captured["headers"]["x-api-key"] == secret
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert seen_streams[0]["follow_redirects"] is False
    assert "system" in captured["json"]
    assert captured["json"]["messages"][0]["role"] == "user"
    assert all(msg["role"] != "system" for msg in captured["json"]["messages"])


def test_llm_turn_scrubs_secret_in_fallback_error() -> None:
    secret = "sk-err-secret-99887766"

    def boom(_prompt: str) -> str:
        raise RuntimeError(f"401 bad key {secret} Bearer {secret}")

    from ftflow.agent.planner import LlmBackendConfig, LlmEndpoint

    endpoint = LlmEndpoint(
        provider="openai",
        model="m",
        base_url="https://x.invalid/v1",
        secret_getter=lambda: secret,
    )
    backend = LlmChatBackend.from_config(LlmBackendConfig(endpoint=endpoint, caller=boom))
    turn = backend.turn(ChatState.CLARIFYING, {}, [], "你好")
    assert "已降级 rule" in turn.reply
    assert secret not in turn.reply


# --- M2-C Task 3：无数据分流 / 新手默认验收 / 扩模型词表 / LLM 全意图 / 守卫 ------


def test_m2c_no_data_triage_and_outside_slot_keys() -> None:
    assert SLOT_DATA_STRATEGY not in SLOT_KEYS
    assert SLOT_TARGET not in SLOT_KEYS
    backend = RuleChatBackend()
    for text, expected in (
        ("没有数据", "synth"),
        ("暂无数据，帮我想想", "synth"),
        ("想造数据微调", "synth"),
        ("需要合成数据", "synth"),
        ("用蒸馏数据训练", "synth"),
        ("没有数据，搜公开数据集", "search"),
        ("帮我找公开数据", "search"),
        ("公开数据集推荐", "search"),
        ("没有数据，我想上传数据", "upload"),
        ("支持拖拽上传吗", "upload"),
    ):
        turn = backend.turn(ChatState.CLARIFYING, {}, ASK_HISTORY, text)
        assert turn.intent == INTENT_PROVIDE_INFO, text
        assert turn.slot_updates[SLOT_DATA_STRATEGY] == expected, text
        assert SLOT_DATA_PATH not in turn.slot_updates


def test_m2c_novice_default_acceptance_autofill() -> None:
    backend = RuleChatBackend()
    # 缺基座不自动填默认验收
    no_model = backend.turn(
        ChatState.CLARIFYING, {}, ASK_HISTORY, "数据在 ~/data/qa.jsonl"
    )
    assert SLOT_ACCEPTANCE not in no_model.slot_updates
    # 有目标 + 数据 + 基座，无显式验收 → 自动填新手默认验收
    filled = backend.turn(
        ChatState.CLARIFYING, {}, ASK_HISTORY, "数据在 ~/data/qa.jsonl，基座 Qwen2.5-0.5B"
    )
    assert filled.slot_updates[SLOT_ACCEPTANCE] == DEFAULT_NOVICE_ACCEPTANCE
    # 有目标 + 无数据策略 + auto → 也自动填新手默认验收
    auto_synth = backend.turn(
        ChatState.CLARIFYING, {}, ASK_HISTORY, "我没有数据，基座用 auto"
    )
    assert auto_synth.slot_updates[SLOT_DATA_STRATEGY] == "synth"
    assert auto_synth.slot_updates[SLOT_BASE_MODEL] == "auto"
    assert auto_synth.slot_updates[SLOT_ACCEPTANCE] == DEFAULT_NOVICE_ACCEPTANCE
    # 已有显式指标或关键词时绝不覆盖
    explicit = backend.turn(
        ChatState.CLARIFYING, {}, ASK_HISTORY, "数据在 ~/data/qa.jsonl，基座 Qwen2.5-0.5B，loss<1.8"
    )
    assert explicit.slot_updates[SLOT_ACCEPTANCE] == "loss < 1.8"


def test_m2c_expanded_model_token_and_auto() -> None:
    backend = RuleChatBackend()
    for text, expected in (
        ("用 DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1-Distill-Qwen-7B"),
        (
            "微调 deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        ),
        ("用 gemma-2-2b-it", "gemma-2-2b-it"),
        ("用 ZhipuAI/GLM-4-9B-0414", "ZhipuAI/GLM-4-9B-0414"),
        ("用 chatglm3-6b", "chatglm3-6b"),
        ("用 yi-1.5-9b", "yi-1.5-9b"),
        ("用 phi-3-mini-4k-instruct", "phi-3-mini-4k-instruct"),
        ("用 baichuan2-7b", "baichuan2-7b"),
        ("用 internlm2-7b", "internlm2-7b"),
        ("用 minicpm-2b", "minicpm-2b"),
        ("基座 auto", "auto"),
        ("自动选型", "auto"),
        ("自动推荐一个模型", "auto"),
    ):
        turn = backend.turn(ChatState.CLARIFYING, {}, ASK_HISTORY, text)
        assert turn.slot_updates.get(SLOT_BASE_MODEL) == expected, text
    for text in ("开启 auto_heal 试试", "non-auto 模式", "auto-select 策略", "auto-heal 开关"):
        not_model = backend.turn(ChatState.CLARIFYING, {}, ASK_HISTORY, text)
        assert SLOT_BASE_MODEL not in not_model.slot_updates, text


def test_m2c_llm_schema_and_edit_priority() -> None:
    assert INTENT_EDIT in LLM_INTENTS
    assert "edit_code" in LLM_SYSTEM_PROMPT
    assert "actions" in LLM_SYSTEM_PROMPT
    called = False

    def should_not_run(_prompt: str) -> str:
        nonlocal called
        called = True
        return '{"intent": "revise", "slot_updates": {}, "reply": "不应该走到这里"}'

    backend = LlmChatBackend(
        provider="p", model="m", fallback=RuleChatBackend(), caller=should_not_run
    )
    turn = backend.turn(ChatState.BRIEFING, dict(ALL_FIVE), ASK_HISTORY, "把 epochs 改成 5")
    assert not called
    assert turn.intent == INTENT_EDIT
    assert ACTION_SPEC_FIELD in turn.actions


def test_m2c_llm_resolve_all_intents_and_no_confirm_loop() -> None:
    def make_llm(payload: str) -> LlmChatBackend:
        return LlmChatBackend(
            provider="p", model="m", fallback=RuleChatBackend(), caller=lambda _p: payload
        )

    # BRIEFING + confirm 无变更 → 不出 BRIEF_KEY（破死循环）
    confirm = make_llm('{"intent": "confirm", "slot_updates": {}, "reply": "确认收到"}').turn(
        ChatState.BRIEFING, dict(ALL_FIVE), ASK_HISTORY, "确认"
    )
    assert confirm.intent == INTENT_CONFIRM
    assert confirm.actions == (ACTION_CONFIRM_BRIEF,)
    assert BRIEF_KEY not in confirm.slot_updates
    assert confirm.next_state is None

    # BRIEFING + revise 无变更 → 回 CLARIFYING，不出 BRIEF_KEY
    revise = make_llm('{"intent": "revise", "slot_updates": {}, "reply": "好的，改哪项？"}').turn(
        ChatState.BRIEFING, dict(ALL_FIVE), ASK_HISTORY, "不对，我想改一下"
    )
    assert revise.intent == INTENT_REVISE
    assert revise.next_state == ChatState.CLARIFYING
    assert BRIEF_KEY not in revise.slot_updates

    # BRIEFING + off_topic 两轮 → 不出 BRIEF_KEY，第二轮 escalate
    off_llm = make_llm('{"intent": "off_topic", "slot_updates": {}, "reply": "不太相关"}')
    first = off_llm.turn(ChatState.BRIEFING, dict(ALL_FIVE), ASK_HISTORY, "今天吃什么")
    assert first.intent == INTENT_OFF_TOPIC
    assert first.actions == ()
    assert BRIEF_KEY not in first.slot_updates
    hist2 = [
        *ASK_HISTORY,
        {"role": "assistant", "content": first.reply, "intent": INTENT_OFF_TOPIC},
    ]
    second = off_llm.turn(ChatState.BRIEFING, dict(ALL_FIVE), hist2, "明天呢")
    assert second.actions == (ACTION_ESCALATE,)
    assert BRIEF_KEY not in second.slot_updates

    # action → _detect_actions + allowlist，过滤未知动作
    act = make_llm(
        '{"intent": "action", "slot_updates": {}, "actions": ["logs", "rm_rf"], "reply": "好的"}'
    ).turn(ChatState.DONE, dict(ALL_FIVE), ASK_HISTORY, "开始评测")
    assert act.intent == INTENT_ACTION
    assert ACTION_EVAL in act.actions
    assert ACTION_LOGS in act.actions
    assert ACTION_DEPLOY not in act.actions
    assert "rm_rf" not in act.actions
    assert BRIEF_KEY not in act.slot_updates

    # edit_code 未命中正则表时安全回话，不出 BRIEF_KEY
    unrouted = make_llm(
        '{"intent": "edit_code", "slot_updates": {}, "reply": "请指明要改的文件与内容"}'
    ).turn(ChatState.CLARIFYING, dict(ALL_FIVE), ASK_HISTORY, "帮我调得更稳一点")
    assert unrouted.intent == INTENT_EDIT
    assert BRIEF_KEY not in unrouted.slot_updates

    # 非可编辑态（STAGING/RUNNING/DONE）永不出 BRIEF_KEY
    for locked in (ChatState.STAGING, ChatState.RUNNING, ChatState.DONE):
        payload = (
            '{"intent": "provide_info", '
            '"slot_updates": {"acceptance": "loss < 1.0"}, "reply": "收到"}'
        )
        out = make_llm(payload).turn(locked, dict(ALL_FIVE), ASK_HISTORY, "改成 loss < 1.0")
        assert BRIEF_KEY not in out.slot_updates, locked
        assert "简报已就绪" not in out.reply, locked


def test_m2c_rule_non_editable_states_emitter_guard() -> None:
    backend = RuleChatBackend()
    done_turn = backend.turn(ChatState.DONE, dict(ALL_FIVE), ASK_HISTORY, "改成 loss < 1.5")
    assert BRIEF_KEY not in done_turn.slot_updates
    assert done_turn.slot_updates == {}
    assert "简报已就绪" not in done_turn.reply
    assert "开始新回合" in done_turn.reply

    for locked in (ChatState.STAGING, ChatState.RUNNING, ChatState.APPROVED, ChatState.CANCELLED):
        turn = backend.turn(locked, dict(ALL_FIVE), ASK_HISTORY, "改成 loss < 1.5")
        assert BRIEF_KEY not in turn.slot_updates, locked
        assert turn.slot_updates == {}, locked
        assert "简报已就绪" not in turn.reply, locked

    failed_turn = backend.turn(
        ChatState.FAILED, dict(ALL_FIVE), ASK_HISTORY, "数据在 raw.jsonl，重试"
    )
    assert BRIEF_KEY not in failed_turn.slot_updates
    assert failed_turn.slot_updates == {}
    assert "简报已就绪" not in failed_turn.reply
    assert failed_turn.next_state == ChatState.CLARIFYING
    assert "reopen" not in failed_turn.reply.lower()
    assert "开始新回合" not in failed_turn.reply
    assert "重新训练" not in failed_turn.reply


def test_m2c_action_words_precedence_and_non_goal_guard() -> None:
    backend = RuleChatBackend()
    eval_turn = backend.turn(ChatState.DONE, dict(ALL_FIVE), ASK_HISTORY, "开始评测")
    assert eval_turn.actions == (ACTION_EVAL,)
    export_turn = backend.turn(ChatState.DONE, dict(ALL_FIVE), ASK_HISTORY, "开始导出")
    assert export_turn.actions == (ACTION_EXPORT,)
    gguf_turn = backend.turn(ChatState.DONE, dict(ALL_FIVE), ASK_HISTORY, "导出 GGUF")
    assert gguf_turn.actions == (ACTION_EXPORT,)
    play_turn = backend.turn(ChatState.DONE, dict(ALL_FIVE), ASK_HISTORY, "开始试聊")
    assert play_turn.actions == (ACTION_PLAYGROUND,)
    reopen_turn = backend.turn(ChatState.DONE, dict(ALL_FIVE), ASK_HISTORY, "开始新回合")
    assert reopen_turn.actions == (ACTION_REOPEN,)
    target_turn = backend.turn(ChatState.CLARIFYING, {}, ASK_HISTORY, "查看目标云卡")
    assert target_turn.actions == (ACTION_TARGETS,)
    deploy_turn = backend.turn(ChatState.CLARIFYING, {}, ASK_HISTORY, "开始部署吧")
    assert deploy_turn.actions == (ACTION_DEPLOY,)
    # 「非目标：跳过」绝不可误触发 ACTION_TARGETS
    from ftflow.agent.planner import _detect_actions

    assert ACTION_TARGETS not in _detect_actions("非目标：跳过")
    assert ACTION_TARGETS in _detect_actions("切换目标为 gpu198")


def test_m2c_no_duplicate_data_branch_card_on_followup(tmp_path: Any) -> None:
    from ftflow.agent.planner import handle_user_message
    from ftflow.core import chat
    from ftflow.core.workspace import init_workspace

    init_workspace(tmp_path, "ws")
    backend = RuleChatBackend()
    # 单元级：synth 已在 slots 中时，补齐/跳过进入 briefing 不得再把 data_strategy 写入 slot_updates
    seeded = {
        SLOT_DATA_STRATEGY: "synth",
        SLOT_BASE_MODEL: "auto",
        SLOT_ACCEPTANCE: DEFAULT_NOVICE_ACCEPTANCE,
        SLOT_CONSTRAINT: DEFAULT_CONSTRAINT,
    }
    complete_turn = backend.turn(ChatState.CLARIFYING, seeded, ASK_HISTORY, "跳过")
    assert complete_turn.next_state == ChatState.BRIEFING
    assert SLOT_DATA_STRATEGY not in complete_turn.slot_updates
    assert "synth" in complete_turn.slot_updates[BRIEF_KEY]["goal"]

    # 端到端：首轮发 1 张 data_branch 卡，后续改槽位与「跳过」均不重复发卡
    conv, _ = chat.create(tmp_path, "no-dup-card", "我想微调客服")
    cid = conv.id
    executors = {"root": tmp_path}
    for text in ("没有数据，想造数据，基座 auto", "约束：本机 1 小时", "跳过"):
        handle_user_message(tmp_path, cid, text, backend=backend, executors=executors)
    data_cards = [
        card for msg in chat.messages_after(tmp_path, cid, 0)
        if msg["role"] == "assistant" and msg["type"] == "text"
        for card in (msg["content"].get("cards") or [])
        if card["kind"] == "data_branch"
    ]
    assert len(data_cards) == 1


def test_wave1_confirm_guard_rejects_questions_uncertainty_and_negation() -> None:
    backend = RuleChatBackend()
    for text in (
        "可以吗？",
        "确认?",
        "这样确认对不对",
        "能否确认一下",
        "是否可以批准",
        "怎么确认呢",
        "确认什么",
        "这样好不好",
        "这样行么",
        "这样 ok 吗",
        "不确定，先看看",
        "不确认",
        "不同意",
        "暂不批准",
    ):
        turn = backend.turn(ChatState.BRIEFING, dict(ALL_FIVE), ASK_HISTORY, text)
        assert ACTION_CONFIRM_BRIEF not in turn.actions, text
        assert turn.intent != INTENT_CONFIRM, text

    for text in ("确认", "批准", "确认简报", "确认，可以", "ok"):
        turn = backend.turn(ChatState.BRIEFING, dict(ALL_FIVE), ASK_HISTORY, text)
        assert turn.intent == INTENT_CONFIRM, text
        assert ACTION_CONFIRM_BRIEF in turn.actions, text

    llm = LlmChatBackend(
        provider="p",
        model="m",
        fallback=backend,
        caller=lambda _p: '{"intent": "confirm", "slot_updates": {}, "reply": "确定吗？"}',
    )
    llm_q = llm.turn(ChatState.BRIEFING, dict(ALL_FIVE), ASK_HISTORY, "这样确认可以吗？")
    assert ACTION_CONFIRM_BRIEF not in llm_q.actions


def test_wave1_edit_intent_blocked_in_non_editable_states() -> None:
    from ftflow.agent import planner

    rule = RuleChatBackend()
    called = False

    def _edit_llm(_prompt: str) -> str:
        nonlocal called
        called = True
        return '{"intent": "edit_code", "slot_updates": {}, "reply": "should be blocked"}'

    llm = LlmChatBackend(provider="p", model="m", fallback=rule, caller=_edit_llm)
    assert ChatState.STAGING not in planner._CODE_EDIT_BLOCKED_STATES
    for text in ("把 epochs 改成 5", "给 eval.py 加指标"):
        staging_rule = rule.turn(ChatState.STAGING, dict(ALL_FIVE), ASK_HISTORY, text)
        assert staging_rule.intent == INTENT_EDIT
        assert staging_rule.actions
        staging_llm = llm.turn(ChatState.STAGING, dict(ALL_FIVE), ASK_HISTORY, text)
        assert staging_llm.intent == INTENT_EDIT
        assert staging_llm.actions
    unrouted_staging = llm.turn(ChatState.STAGING, dict(ALL_FIVE), ASK_HISTORY, "帮我调得更稳一点")
    assert unrouted_staging.intent == INTENT_EDIT
    assert BRIEF_KEY not in unrouted_staging.slot_updates

    for locked in planner._CODE_EDIT_BLOCKED_STATES:
        for text in ("把 epochs 改成 5", "给 eval.py 加指标"):
            rule_turn = rule.turn(locked, dict(ALL_FIVE), ASK_HISTORY, text)
            assert rule_turn.intent != INTENT_EDIT, (locked, text)
            assert rule_turn.actions == (), (locked, text)
            llm_turn = llm.turn(locked, dict(ALL_FIVE), ASK_HISTORY, text)
            assert llm_turn.actions == (), (locked, text)
            assert llm_turn.slot_updates == {}, (locked, text)
            assert llm_turn.reply == rule_turn.reply, (locked, text)
    assert called
    assert not hasattr(planner, "_parse_llm_payload")


def test_wave1_http_complete_omits_empty_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from ftflow.agent.planner import LlmEndpoint, _http_complete

    monkeypatch.delenv("EMPTY_TEST_OPENAI_KEY", raising=False)
    captured_headers: dict[str, str] = {}

    real_client = httpx.Client

    def _fake_handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"intent":"off_topic","reply":"hi"}'}}]},
        )

    class _MockClient(real_client):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(_fake_handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _MockClient)
    endpoint = LlmEndpoint(
        provider="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1",
        api_key_env="EMPTY_TEST_OPENAI_KEY",
    )
    _http_complete(endpoint, "hello")
    assert "authorization" not in {k.lower() for k in captured_headers}


def test_http_complete_blocks_ssrf_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    """planner._http_complete 必须在发请求前拦截元数据地址、非本地回环与 DNS 重绑定。"""
    import socket

    from ftflow.agent.planner import LlmEndpoint, _http_complete
    from ftflow.core.errors import EXIT_CONFIG, FtwError

    for provider, bad_url in (
        ("ollama", "http://169.254.169.254/latest/meta-data"),
        ("openai", "http://127.0.0.1:11434/v1"),
    ):
        endpoint = LlmEndpoint(provider=provider, model="m", base_url=bad_url)
        with pytest.raises(FtwError) as caught:
            _http_complete(endpoint, "hello")
        assert caught.value.code == EXIT_CONFIG

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))],
    )
    rebind = LlmEndpoint(provider="openai", model="m", base_url="https://rebind.invalid/v1")
    with pytest.raises(FtwError) as caught_dns:
        _http_complete(rebind, "hello")
    assert caught_dns.value.code == EXIT_CONFIG

