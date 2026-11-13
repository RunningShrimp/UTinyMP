REQ: REQ-M1-003

# ADR-0016 对话 planner 的 LLM provider

- 状态：已接受（2026-11-12）
- 决策者：rs + AI 审查
- 影响范围：`agent/planner.py`（新建，ChatBackend Protocol 与双实现）、`api/cli` 组合根（backend 构造注入）、`tests/test_chat_backends.py`（新建）、模块 11；远期涉 `agent/code_proposals.py`（11c 接入点）
- 相关：ADR-0014（planner 载体与注入口径）、06-product D4（双模式 rule 先行，2026-11-12 对话框确认）、`runtime/distill.py` 的教师配置（`DistillSpec.teacher`）、AGENTS §3.5（Agent 边界）、§5.1 极简阶梯

## 背景

对话 planner 要做自然语言理解（槽位抽取、澄清提问）。产品决策 D4 已确认「双模式，rule 先行」：无 API key 必须能走通全流程，有 key 则 LLM 增强。需要定两件事：模式抽象的接口形状，以及 LLM 的 provider 配置从哪来。平台已有教师模型配置（`DistillSpec.teacher`：OpenAI 兼容 base_url + api_key_env + 成本闸门），是现成的 LLM 接入通路。

被否方案：planner 写死 rule 分支（后续接 LLM 要改编排主体，违反 §3.2 #2 执行逻辑一处）；独立 `chat.provider` 配置段（与教师配置重复维护两套 base_url/key/预算，首版无第二 provider 需求）；LLM 驱动一切（D4 已否，强依赖 key 与成本、确定性差）；纯规则不接 LLM（「与 agent 交互」的智能感不足，D4 已否）。

## 决策

- **`ChatBackend` Protocol**（core 定义形状、agent 实现，跨模块边界 Pydantic）：签名以 `docs/design/agent-workflow/08-m1-scope.md` §3 为准——`turn(state, slots, history, user_input) -> Turn`，`Turn = {intent, slot_updates, reply, next_state, actions}`。实现两个：`RuleChatBackend`（无状态纯函数：槽位规则表 + 意图表，零依赖零成本）与 `LlmBackend`（可插拔）。
- **provider 复用 `DistillSpec.teacher` 口径**：不另设 `chat.provider` 段；base_url/api_key_env/模型名/超时从教师配置读取，预算走既有成本闸门（R4 付费口径）。教师未配置时即视为「LLM 未启用」。
- **三条件行为分界**（M1 验收逐条覆盖）：
  1. 未配置 provider 段 → 不构造 `LlmBackend`，直接用 `RuleChatBackend`——不报错（D4：无 key 全流程可用）；
  2. provider 已配置但调用失败/超时/返回不合 schema → `LlmBackend` 内部降级 `fallback.turn(...)`，reply 标注「已降级 rule」；
  3. 用户/命令显式指定 `--backend llm` 而 provider 缺失 → 返回明确错误码（不 panic），提示配置位置。
- **边界不变**：工具执行不在 backend 内（backend 只产出意图与参数建议，确定性代码调工具，R3）；LLM 提示词约束「只做理解与规划，禁止承诺执行；输出严格 JSON；结论引用输入原文」。
- **M1 不新增第三方依赖**：LLM 调用用已有 httpx；`code.propose` 的 LLM 接入（CodeChangeProposer）留待 11c，走同一 provider 口径（00-overview 开放问题 #13 一并关闭）。

## 后果

- 无 key 环境 M1 全流程可用，冒烟与 CI 不依赖外部 API；有 key 时同一编排代码路径获得更好的槽位理解，切换不改编排。
- 教师配置被两个域共享（蒸馏 + 对话），预算消耗合并统计——蒸馏成本闸门的口径需在 11b+ 覆盖对话场景（列入 11b backlog）。
- LLM 输出不合法 schema 降级为 rule 是常态路径而非异常路径，用户可感知（reply 标注）；不做自动重试（LLM 失败重试的收益低于确定性降级，符合 §3.5 #5 诊断纪律的保守取向）。
- 后续接更强模型只改 `LlmBackend` 内部实现与提示词，Protocol 与编排不动。
