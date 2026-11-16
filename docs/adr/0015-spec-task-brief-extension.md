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

- **新增可选段 `task.brief`**（形状见 00-overview §4.5 / 09-contracts §3 brief payload）：`background: str`、`goal: str`、`non_goals: [str]`、`acceptance: [{criterion, how_to_verify}]`。全部字段缺省合法——旧 YAML 不含 `task` 段照常加载（向后兼容，AGENTS §3.2 #4：不需要迁移函数；~~DSL 小版本 +1~~ → apiVersion 恒为 `ftflow/v1`，扩展只走可选段 + schema 快照，不升版本（2026-11-15，原因：`core/spec.py` 的 apiVersion 为 `Literal["ftflow/v1"]`，全仓无 DSL 版本字段与迁移函数））。
- **双写保持兼容**：简报确认落盘时，`goal` 同步写入 `metadata.goal`（既有展示/摘要口径不变）、基座模型写 `model.id`（既有训练入口不变）；`/task/brief` 是验收判据与非目标的唯一存放处。
- **校验**：`validate_mapping` 对 `task.brief` 做字段级校验，错误按 JSON Pointer 返回（如 `/task/brief/goal: 目标必填`，G-CHAT-002 逐字验收）；简报审批（kind=brief）通过以 `spec.validate` 0 错误为前置。
- **GUI 呈现**：按 06-product D5，简报在对话卡片与 GUI 表单均可读可改，保存走同一 `patch_spec` 路径。

## 后果

- 旧 YAML 零影响；新工程缺 `task` 段时相关验收判据为空集，对话流会在澄清阶段补齐（REQ-M1-004）。
- `Project.model_json_schema()` 输出变化：`tests/test_spec_task_brief.py` 内首次建立 schema 快照断言，后续 Spec 变更须与快照对照（变更走 ADR）。
- `metadata.goal` 与 `task.brief.goal` 语义重复是有意为之（兼容别名），写冲突时以 `task.brief.goal` 为准并在 `patch_spec` 中同步两者；11b 数据阶段与 11a 选型器复用简报字段（`non_goals`/`acceptance` 直接被 plan 与选型规则消费）。
- 后续扩展（`precision`/`lora`/`efficiency`/`target`，11a）沿用同款 ~~「可选段 + 小版本 + 快照」~~ → 「可选段 + 快照，apiVersion 恒为 `ftflow/v1`、不升版本」（2026-11-15，原因同上）模式，另立 ADR 增补，不在本 ADR 范围。

## 增补（2026-11-13）：11a Spec 扩展

REQ: REQ-SEL-001~005（03-selector §7）

11a 选型器需要把推荐结果写回 Spec（03-selector §4「三入口一致性」），按本 ADR 开头钉下的 ~~「可选段 + 小版本 + 快照」~~ → 「可选段 + 快照，apiVersion 恒为 `ftflow/v1`、不升版本」（2026-11-15，原因：`core/spec.py` 无 DSL 版本字段与迁移函数）模式增补五组字段，全部缺省合法，旧 YAML 零影响，不需要迁移函数；`tests/golden/project_schema.json` 快照随本变更重新生成。

- **`TrainingStep.precision: Literal["bf16","fp16"] | None = None`**：选型器 R3 的写入目标（CC≥8.0 → bf16，老卡 → fp16）；None = 未选型，生成器暂不消费。
- **`TrainingStep.lora: LoraSpec{rank=16, alpha=32, target_modules: "all_linear"|"attention"} = 缺省`**：修正「LoRA 配方未设 rank/target_modules、引擎落默认 8」与调研 rank=16 的冲突（03-selector §1）；`ge=1` 是边界下限；target_modules 枚举只收平台承诺的两档，其余引擎参数走 `backend_options`。
- **`TrainingSpec.efficiency: EfficiencySpec{liger/flash_attn/packing/offload_optimizer: bool | None = None}`**：R4 效率开关的写入目标；None = 由选择器默认决定，显式值覆盖推荐（YAML 直填不静默覆盖的前提是字段存在）。
- **`TrainingSpec.target: str | None = None`**：选型依据的目标机 alias，把「选型与执行目标绑定」（03-selector §4）；None = 本机。
- **不变式**：方法与后端的最终判定不进 core——selector 只产需求向量，adapter 能力表（`ADAPTER_CAPABILITIES`，随本变更落在 `adapters/llamafactory.py`）在组合根判定（AGENTS §3.3 #2）。

被否方案：把 precision/lora 塞进 `hyperparameters` 自由 dict（丢类型与 schema 校验，GUI 表单拿不到默认值）；`efficiency` 放 `TrainingStep`（开关是整段训练的，多段时与 steps 粒度不一致——本版单段，但字段随段走会让将来多段迁移变成破坏性变更）。
