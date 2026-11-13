REQ: G-CHAT-002, G-CHAT-003

# ADR-0015 Spec 扩展：task.brief 段

- 状态：已接受（2026-11-12）
- 决策者：rs + AI 审查
- 影响范围：`core/spec.py`（Project 模型与 validate_mapping）、`core/generator.py`、三入口 schema（GUI `api.ts` 类型同步）、`tests/test_spec_task_brief.py`（新建，含 schema 快照断言）、模块 11
- 相关：ADR-0014（会话域）、AGENTS §3.2 #1/#4（统一 DSL 与 schema 变更）、`Project` 现为 `extra="forbid"`

## 背景

任务简报（背景/目标/非目标/验收判据）是对话工作流的第一个确认产物（06-product D2「每段一停」的第一道关口），确认后必须进入 Canonical Spec 成为三入口同读的事实源（AGENTS §3.2 #1）。`Project` 模型为 `extra="forbid"`，不扩 schema 就写不进去；同时既有字段 `metadata.goal`、`model.id` 已承担展示与训练入口职责，不能出现两处口径漂移。

被否方案：升 DSL 大版本强制迁移（扩展是纯增量，无需迁移函数，成本不成比例）；只存 chat.db 不进 Spec（违反三入口同读，GUI/配置文件看不到简报）；只写 `metadata.goal`（丢非目标与验收判据，验收无从执行）。

## 决策

- **新增可选段 `task.brief`**（形状见 00-overview §4.5 / 09-contracts §3 brief payload）：`background: str`、`goal: str`、`non_goals: [str]`、`acceptance: [{criterion, how_to_verify}]`。全部字段缺省合法——旧 YAML 不含 `task` 段照常加载（向后兼容，AGENTS §3.2 #4：不需要迁移函数， DSL 小版本 +1 并同步 schema 快照）。
- **双写保持兼容**：简报确认落盘时，`goal` 同步写入 `metadata.goal`（既有展示/摘要口径不变）、基座模型写 `model.id`（既有训练入口不变）；`/task/brief` 是验收判据与非目标的唯一存放处。
- **校验**：`validate_mapping` 对 `task.brief` 做字段级校验，错误按 JSON Pointer 返回（如 `/task/brief/goal: 目标必填`，G-CHAT-002 逐字验收）；简报审批（kind=brief）通过以 `spec.validate` 0 错误为前置。
- **GUI 呈现**：按 06-product D5，简报在对话卡片与 GUI 表单均可读可改，保存走同一 `patch_spec` 路径。

## 后果

- 旧 YAML 零影响；新工程缺 `task` 段时相关验收判据为空集，对话流会在澄清阶段补齐（REQ-M1-004）。
- `Project.model_json_schema()` 输出变化：`tests/test_spec_task_brief.py` 内首次建立 schema 快照断言，后续 Spec 变更须与快照对照（变更走 ADR）。
- `metadata.goal` 与 `task.brief.goal` 语义重复是有意为之（兼容别名），写冲突时以 `task.brief.goal` 为准并在 `patch_spec` 中同步两者；11b 数据阶段与 11a 选型器复用简报字段（`non_goals`/`acceptance` 直接被 plan 与选型规则消费）。
- 后续扩展（`precision`/`lora`/`efficiency`/`target`，11a）沿用同款「可选段 + 小版本 + 快照」模式，另立 ADR 增补，不在本 ADR 范围。
