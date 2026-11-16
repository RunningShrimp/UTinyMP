# 对话式训练工作流 · 产品设计总览

> 日期：2026-11-12｜状态：**已评审收口**（两轮只读评审 21 项 findings 已修复；冻结契约评审 PASS，见 `docs/spec/modules/11-chat.md`；~~未实现~~ → M1 已落地（11e，2026-11-13），11a/b/c 已落地、11d 进行中（2026-11-15））
> 由 5 个并行设计 agent 分头产出（每份均先探查代码库再设计，引用真实文件路径），本文为综合稿与一致性裁决。
> 上游：`AGENTS.md`（§3.1 分层、§3.2 统一 DSL、§3.4 接口与事件、§3.5 Agent 边界、§3.6 生成物契约、§2.6 红线）、`docs/spec/prd-v0.2.md`（v0.2.3 基线，57 故事/11 模块）、`docs/guide/finetune-research.md` 与 `efficient-training-research.md`（选择规则的依据）。

## 1 产品目标

**一句话**：用户在对话框描述训练任务背景、诉求与目标，平台 agent 走完「澄清 → 数据 → 选型 → 生成 → 部署监控修复」五段，每段用户可介入（对话确认 / GUI / 配置文件三入口殊途同归到 Canonical Spec）。

**非目标**（沿用 PRD §2.2 并新增）：
- 不做多用户/多租户会话（单人 + AI 审查模式）；
- planner 首版走 rule 模式（无 LLM key 也能出结论），LLM 模式是增强不是依赖；
- 不改变既有红线：Agent 不直接执行（R3）、不杀在跑训练（R1）、GPU 独占（R6）、评测集只读 + 泄漏审计（R2）。

## 2 用户旅程与文档地图

| 步骤 | 用户做什么 | 平台做什么 | 设计稿 |
| --- | --- | --- | --- |
| 1 澄清 | 对话框输入背景/诉求/目标 | planner 多轮澄清 → 任务简报（背景/目标/非目标/GWT 验收）→ 用户确认 → 编译进 Spec | [01-conversation.md](01-conversation.md) |
| 2 数据 | 确认计划、勾选数据集候选 | 任务拆解出计划 → 搜索候选数据集（本地/workspace/ModelScope）→ 划分 train/eval/test → 自动泄漏审计 | [02-data.md](02-data.md) |
| 3 选型 | 对话确认推荐 / GUI 表单 / YAML 直填 | 按硬件画像 + 简报推荐「基座/方法/精度/超参/效率开关」，每条带显存算式与依据 | [03-selector.md](03-selector.md) |
| 4 生成 | 确认 diff / GUI 查看 / 本地 IDE 手改 | 生成训练工程；对话式改码（diff 确认）；手改保护、Spec↔代码漂移检测 | [04-codegen.md](04-codegen.md) |
| 5 执行 | 对话确认目标机、看进度、批审批 | 部署预检 → 派发 → 监控（规则表诊断）→ 白名单自愈/审批修复 → 结果回填对话 | [05-ops.md](05-ops.md) |

产品层（非技术）设计：[06-product.md](06-product.md)——定位、五段体验叙事、交互原则、产品决策记录（D1–D5，均已确认）与术语表；阅读顺序建议先 06 再 00。D5（GUI 全量呈现）：所有对话产物与配置在 GUI 可读可改，各阶段稿 GUI 段已按此对齐。

实施层（2026-11-12 增）：[07-architecture.md](07-architecture.md)（技术架构总稿：组件图/目录树增量/三域关系/调用链/技术决策/ADR 要点）、[08-m1-scope.md](08-m1-scope.md)（M1 最小对话闭环技术方案：用户剧本/rule planner/ChatBackend/复用接线）、[09-contracts.md](09-contracts.md)（接口与数据契约：chat.db DDL/消息 schema/工具签名/API 示例/SSE 帧/错误码/状态迁移表）、[10-plan-m1.md](10-plan-m1.md)（M1 任务拆解：21 条任务/批次/门禁/出口判据/backlog）。

## 3 新增模块清单（复用 vs 新建）

五份设计稿的共同结论：**执行与状态机全部复用，新增集中在「编排层与感知层」**，不新建平行层，全部落在既有分层内（web → api → core；agent/supervisor → core）。

| 新建 | 层 | 职责 | 阶段 |
| --- | --- | --- | --- |
| `src/ftflow/core/chat.py` | core | 会话 Repository + 状态机（`state/chat.db`，SQLite WAL） | 1 |
| `src/ftflow/core/hardware.py` | core | `HardwareProfile` 硬件画像（本地/远端采集 + 缓存 + 过期检测） | 3 |
| `src/ftflow/core/selector.py` | core | 选型规则引擎（纯函数，输出带 rule_id + 算式） | 3 |
| `src/ftflow/core/edits.py` | core | 改动登记、`FileState` 分类、统一落盘入口 `apply_edit`（verify 不过即回滚） | 4 |
| `src/ftflow/core/drift.py` | core | Spec ↔ 生成物漂移检测（`code_wins`/`spec_wins`） | 4 |
| `src/ftflow/agent/planner.py` | agent | 任务拆解/计划产物 + 对话编排（编排逻辑唯一处，§3.2） | 1、2 |
| `src/ftflow/agent/tools.py` | agent | 结构化工具注册表（参数一律 Pydantic schema，§3.5 #2） | 1 |
| `src/ftflow/agent/search.py` | agent | 数据集搜索（只读元数据，不落数据） | 2 |
| `src/ftflow/agent/code_proposals.py` | agent | 对话式改码提案（diff + 预检） | 4 |
| `src/ftflow/supervisor/monitor.py` | supervisor | 周期性监控评估器（读日志/资源采样 → 规则表） | 5 |
| `src/ftflow/supervisor/monitor/rules.py` | supervisor | 诊断信号规则表（只产 findings/告警，不改参数） | 5 |
| `src/ftflow/deploy/orchestrate.py` | deploy | 部署编排（六项预检聚合 + 幂等派发） | 5 |
| `web/src/components/ChatView.tsx` | web | 对话视图（消息流 + 审批卡片 + 输入框，纯展示） | 1 |
| `web/src/lib/chat.ts` | web | SSE 会话客户端 | 1 |
| `ProjectCodePage`（GUI 只读 + diff 视图） | web | 文件树带 FileState 徽标；v1 不做内嵌编辑器（见 04 §6） | 4 |

**既有实现直接复用（五份报告盘点汇总）**：Canonical Spec 读写（`core/spec.py` 的 `patch_spec`/`validate_mapping`）、Job 状态机与幂等（`core/jobs.py`）、数据提案/执行/审计（`agent/proposals.py`、`apply.py`、`core/audit.py`）、收集（`agent/collect.py`，含审批阈值与 ModelScope 通路）、画像（`core/profile.py`）、SSE 模式（`api/app.py` 的 `_stream_log`）、白名单自愈（`supervisor/recovery.py`，已实现 batch/accum/cutoff 三参）、远端派发补收（`deploy/dispatch.py`、`remote.py`）、工程 git（`core/vcs.py`）、verify（`core/verify.py`）、再生成 diff（`generator.plan_regeneration`）。

## 4 跨阶段一致性裁决

五份设计稿独立产出，以下裁决保证互相咬合（冲突处以本节为准）。

### 4.1 会话状态存储（裁决 01 vs 02 的分歧）

**双轨并存**：`state/chat.db`（SQLite WAL，~~三表~~ → 四表 `conversations/messages/approvals/chat_events`，2026-11-13，ADR-0014/chat_events）只存**会话流**（消息 seq 游标、审批状态、会话状态机）；各阶段产物仍是**文件即事实源**（`agent/<name>/plans/plan-vNNN.yaml`、`search/candidates-*.yaml`、`proposals/`、`reports/`），chat.db 的消息 `refs` 只存路径/ID 引用。理由：消息需要游标做 SSE 断线补发（文件做不到），产物需要可 grep、可回退、与既有提案契约一致（§3.5 #4 不写隐藏状态）。

### 4.2 工具注册表（统一清单，`agent/tools.py` 注册）

| 工具 | 档位 | 复用/新建 | 阶段 |
| --- | --- | --- | --- |
| `task.analyze` | L1 只读 | profile + jobs 摘要 → 缺口清单 | 1 |
| `plan.create` / `plan.revise` | L2 | `agent/planner.py` → `plans/plan-vNNN.yaml` + diff | 2 |
| `plan.confirm` | L2 + 审计 | 确认后 active plan 生效 | 2 |
| `data.search` | L1 | `agent/search.py`（只读元数据） | 2 |
| `data.select` | L2 | 生成 `collect.yaml`（沿用现有收集清单格式） | 2 |
| `data.collect` | L2；>2GB/付费/体积未知 → R4 | `agent/collect.py`（现有审批阈值不变） | 2 |
| `data.profile` | L1 | `core/profile.py` | 2 |
| `data.split.propose` | L2 | `proposals.split_proposal`（新增） | 2 |
| `data.apply` | L3 交互确认 | `agent/apply.py`（快照+审计+构建+自动审计） | 2 |
| `audit.run` | L1 | `core/audit.py` | 2 |
| `selector.recommend` | L1 | `core/selector.py`（纯函数）；01 稿中的 `train.select` 统一改名为此 | 3 |
| `spec.validate` | L1 | `core/spec.validate_mapping` | 1/3/4 |
| `spec.draft` | L2 | Spec diff 草稿落提案目录 | 1/3 |
| `code.propose` | L2 | `agent/code_proposals.py`（diff + 预检 verify） | 4 |
| `code.apply` | L3 确认卡片 | `core/edits.apply_edit`（verify 不过即回滚） | 4 |
| `job.status` / `job.logs` | L1 | `core/jobs.py` / `core/logs.py` | 5 |
| `train.deploy` | L3 | `runner.describe_train` + `supervisor.service.start_detached` / `deploy/dispatch` | 5 |
| `train.diagnose` | L1 + L2 自愈 | `supervisor/recovery.py`（白名单三参） | 5 |
| `train.stop` | L3（R1 唯一杀进程出口） | `supervisor.service.stop_job` | 5 |

### 4.3 API 路由（新增，全部按 §3.4：写操作 Idempotency-Key、错误 RFC 9457、列表 cursor 分页）

| 域 | 路由 | 阶段 |
| --- | --- | --- |
| 会话 | `GET/POST /api/conversations`、`GET /{cid}`、`POST /{cid}/messages`、`POST /{cid}/approvals/{aid}`、`GET /{cid}/events`（SSE） | 1 |
| 计划/数据 | `POST/GET /projects/{name}/plans`、`POST .../plans/{id}/confirm`、`POST /datasets/searches`、`GET .../searches/{id}`、`POST .../searches/{id}/selections`、`POST /datasets/collect`（需审批回 409+原因）、`POST /datasets/splits`、`GET /datasets/versions`、`POST /audits` | 2 |
| 选型 | `GET /projects/{name}/recommend`（只读，供 GUI 默认值与 `ftflow select <name>` 缺省 dry-run）、`POST /projects/{name}/recommend/apply`（写推荐值，需 `Idempotency-Key`） | 3 |
| 代码 | `GET /projects/{name}/files`（树+FileState）、`GET /projects/{name}/files/{path}`（只读）、`POST /projects/{name}/regenerate/resolve`、`GET /projects/{name}/drift`、`POST /projects/{name}/drift/resolve` | 4 |
| 部署监控 | `POST /projects/{name}/deploy`、`GET /projects/{name}/jobs/{job_id}/events`（SSE）、`POST .../jobs/{job_id}/heal/decision` —— **均未实现 / 11d 接线批**（2026-11-15 复核：`api/app.py` 44 条路由无此三条；`10-plan-m1.md` §5 的 11d backlog 第 2/5/6 条） | 5 |

### 4.4 事件清单（`<domain>.<subject>.<action>`，载荷只放值类型与 ID）

- 会话：`chat.state.changed`、`chat.message.appended`、`chat.approval.requested`、`chat.stage.entered`
- 计划：`plan.task.created|confirmed|revised`
- 数据：`data.search.started|completed`、`data.candidate.selected`、`data.collect.approval_required|completed`、`data.split.proposed|applied|rejected`、`audit.leakage.passed|failed`
- 执行：`train.milestone.epoch_done|progress`、`train.alert.metric`、`train.heal.applied|approval_required`、`train.retry.scheduled`、`job.finished|failed|lost`

### 4.5 Spec 变更清单（全部向后兼容：旧 YAML 缺省合法；~~统一升 DSL 小版本~~ → apiVersion 恒为 `ftflow/v1`，扩展只走可选段 + schema 快照，不升版本（2026-11-15，原因：`core/spec.py` 的 apiVersion 为 `Literal["ftflow/v1"]`，全仓无 DSL 版本字段与迁移函数）；ADR-0015）

| 变更 | 内容 | 阶段 |
| --- | --- | --- |
| 新增 `task.brief` | `{background, goal, non_goals, acceptance[{criterion, how_to_verify}]}` | 1 |
| `TrainingStep` 新增 | `precision: bf16|fp16|None`、`lora: {rank=16, alpha=32, target_modules: all_linear|attention}`、`TrainingSpec.target: str|None` | 3 |
| `TrainingSpec` 新增 | `efficiency: {liger, flash_attn, packing, offload_optimizer: bool|None}`（None=选择器默认） | 3 |
| `data.pipeline` split 步骤扩展 | `strategy: random|stratified|temporal|by_source` + `key_field` + `ratios`（生成物契约变更，走 ADR-0018 + 契约测试；`strategy: random` 与现行为逐字节等价） | 2 |

### 4.6 权限矩阵（写权限三档汇总，§3.5 #3 / R4）

| 档位 | 动作 |
| --- | --- |
| **L1 只读自动** | 理解输入、`task.analyze`、`data.search`（只拉元数据）、`data.profile`、`audit.run`、`selector.recommend`、`spec.validate`、`job.status/logs`、`train.diagnose` 的评估部分、漂移检测 |
| **L2 可逆写自动 + 审计** | 会话草稿、`plan.create/revise/confirm`、`data.select`、≤2GB 非付费 `data.collect`、`data.split.propose`、`spec.draft`、`code.propose`、**`project.create`（08 R1 裁决：M1 由简报审批覆盖，工程可删可回退）**；白名单自愈（batch/accum/cutoff，自动+recovery.json 审计） |
| **L3 按 R4 审批** | `data.apply`（改 Spec+重建数据版本）、>2GB/付费收集、`code.apply`（落盘生成物）、`selector` 推荐落 Spec（对话确认后）、`train.deploy`、`train.stop`、白名单外修复、删数据版本、换目标机重派 |

## 5 端到端时序（简化合并图）

```mermaid
sequenceDiagram
    participant U as 用户(对话/GUI/CLI)
    participant P as agent/planner
    participant T as 工具层(core/agent/deploy)
    participant J as Job 状态机

    U->>P: 输入背景/诉求/目标
    P->>P: task.analyze → 澄清问题(一次≤3个)
    U->>P: 补充信息 → 简报确认(approval)
    P->>T: plan.create → data.search → 候选卡片
    U->>P: 确认计划、勾选数据集
    T->>T: data.collect(≤2GB自动/>2GB审批) → data.profile → split 提案确认
    T->>T: data.apply → 构建 vNNN → 自动 audit(重叠=0 才过, R2)
    P->>U: selector.recommend 推荐卡片(显存算式+依据)
    U->>P: 确认选型(或 GUI/YAML 改选)
    P->>T: code.generate / code.propose(diff+预检) → 确认落盘 → verify
    U->>P: 确认目标机
    T->>J: preflight 六项 → deploy(幂等) → running
    loop 监控(monitor 5s)
        T->>T: 规则表评估 → 里程碑/告警事件(对话节流≤8条)
    end
    alt OOM(白名单内)
        T->>T: 自动 batch减半/accum翻倍 → 下轮重跑(R7)
    else 白名单外/连续失败
        T->>U: 审批卡片(R4) / findings(证据路径)
    end
    J-->>U: train_report(关键数字+证据+下一步按钮)
```

## 6 里程碑拆分建议（新增模块 11，建议排 v0.3；归属版本待用户确认后回写 PRD 与 modules 索引）

| 期 | 内容 | 依赖 | 验收 |
| --- | --- | --- | --- |
| **11a 选择器与硬件（建议 M9）** | `hardware.py` + `selector.py` + Spec 字段（§4.5 前三项）+ adapter 能力表落成数据 + `GET /recommend` + CLI `select <name>`（缺省 dry-run，`--apply` 才写 Spec）+ GUI 表单默认值 | 无（独立可交付，GUI/YAML 立即受益） | 03 稿 GWT（REQ-SEL-001~006） |
| **11b 数据阶段（建议 M10）** | `planner.py` 计划产物 + `search.py` + `split_proposal` + apply 构建后自动审计 + API 接线 | 无（复用现有 proposals/collect/audit） | 02 稿 GWT（REQ-DATA-101~105、REQ-TASK-001） |
| **11c 修改回路（建议 M11）** | `edits.py` + `drift.py` + `code_proposals.py` + regenerate resolve + `ProjectCodePage`（D5：配置表单全量读写、代码只读/diff、确认卡片支持「编辑后确认」；白名单文件受控编辑器排 v1.5） | 11a（SPEC_PARAM_MAP 同源） | 04 稿 GWT（REQ-EDIT-001~006） |
| **11d 部署监控修复（建议 M12）** | `orchestrate.py` + `monitor.py` + `rules.py` + 事件流 SSE + 对话回填格式；远端资源指标 P2 | 11a（target 绑定）、11b（数据就绪预检） | 05 稿 GWT（REQ-OPS-001~006） |
| **11e 对话壳（建议 M13）** | `chat.py` + 编排接线 + `tools.py` 注册表 + `ChatView` + CLI `chat` + 审批卡片 | 11a–d 的工具（空壳可提前：会话 + `task.analyze` + 澄清先行） | 01 稿 GWT（G-CHAT-001~006） |

验收判据编号对照：01 稿原文 G-CHAT-xxx；02 稿 REQ-TASK/DATA-xxx；03 稿原稿未编号，本文指定 REQ-SEL-001~006（按原稿 GWT 顺序）；04 稿 REQ-EDIT-xxx；05 稿原稿未编号，本文指定 REQ-OPS-001~006。模块 spec 拆分（`docs/spec/modules/11-*.md`）在评审通过后做。

## 7 ADR 清单（已定稿，按 §6.0）

> 2026-11-14 状态：ADR-0014~0020 均已接受；ADR-0019/0020 为设计先行，源码落点随 11d 实现（见各自文件状态行）。原「待写清单」口径作废。

| ADR | 决策 | 触发原因 |
| --- | --- | --- |
| ADR-0014 | 会话域：`state/chat.db`（SQLite）状态机 + SSE 推流选型 | 新公共契约（会话状态、事件名） |
| ADR-0015 | Spec 扩展：`task.brief` / `lora` / `efficiency` / `precision` / `target`，~~DSL 小版本 + 迁移说明~~ → apiVersion 恒为 `ftflow/v1`，扩展只走可选段 + 快照，不升版本（2026-11-15，原因见 §4.5） | §3.2 #4 schema 变更 |
| ADR-0016 | planner 的 LLM provider：复用 `DistillSpec.teacher` vs 独立 `chat.provider`；rule 模式先行 | 新依赖边界（§3.5 #2） |
| ADR-0017 | 生成物修改回路：edits 基线 `baseline.json`、`FileState`、`keep_mine/adopted`、禁改清单 | 修订 §3.6 生成物契约 |
| ADR-0018 | `build_data` split strategy 扩展 + 迁移 | 生成物契约变更 |
| ADR-0019 | 监控事件流 `state/signals/` 与远端指标采集（agent 惰性采样，不加线程） | 远端 agent 接口扩展 |
| ADR-0020 | 远端自愈后的配方漂移口径（collect 回收冲突） | 05 稿开放问题 4 升格 |

## 8 开放问题汇总（合并五稿，标归属；均为设计已识别、实现前须决策）

| # | 问题 | 归属 | 建议决策时点 |
| --- | --- | --- | --- |
| 1 | planner LLM provider 与无 key 纯规则模式 | 01 | ADR-0016 |
| 2 | chat 域里程碑归属（v0.2 补段 vs v0.3）；chat.db 是否并入 jobs.db（建议独立） | 01 | 版本规划 |
| 3 | GPU 训练独占期间其他会话能否推进非 GPU 阶段（建议能，需明确锁语义） | 01 | 11e 设计 |
| 4 | 流式 token 输出（建议首版逐条消息） | 01 | 11e |
| 5 | 会话 cancelled 时已起 Job 是否连带 stop（建议不自动 stop，R1 相关） | 01 | 11e |
| 6 | ModelScope datasets 元数据（license/行数）覆盖率；缺失时候选标 unknown 强确认还是过滤 | 02 | 11b |
| 7 | split 的 `key_field` 嵌套深度（建议与画像 MAX_DEPTH=3 对齐） | 02 | 11b |
| 8 | workspace 级数据集缓存与工程自包含（G3/G5）关系 | 02 | 11b |
| 9 | LLM 模式 planner/search 评分引入时机（需先定付费审批口径） | 02 | 11b+ |
| 10 | 目标机读不到 nvidia-smi 时 CC 降级口径（未知+警告 vs fail-closed） | 03 | 11a |
| 11 | Liger 支持列表 × LF 0.9.5 兼容矩阵的维护机制 | 03 | 11a |
| 12 | 显存公式用历史 vram.json 实测回填校准（先静态，攒 10 次实测） | 03 | 11a+ |
| 13 | `CodeChangeProposer` LLM 接入点（建议外层 agent 经 API 提交 diff，平台只校验落盘） | 04 | ADR-0016 |
| 14 | `evaluation.metrics` 参数化进模板（减少 file_edit 频次） | 04 | 11c |
| 15 | 双 recipe（train/recipe.yaml 与 recipes/ 同源两份）是否收敛（涉 §3.6，需 ADR） | 04 | 11c |
| 16 | `apply_edit` 并发 per-project flock | 04 | 11c |
| 17 | 远端 agent 指标采样：惰性采样 vs 长驻线程（建议惰性） | 05 | ADR-0019 |
| 18 | tokens_per_s 解析依赖 LF 0.9.5 日志字段实测（未确认前规则表该行降级） | 05 | 11d 首次冒烟 |
| 19 | 诊断重试（30s/120s）与 worker 重启退避（10/30/60s）的适用边界写进 gates.md | 05 | 11d |
| 20 | 审批记录是否独立 approvals 表（v0.2 infra PostgreSQL 时一并定） | 05 | infra 里程碑 |

## 9 评审通过后的下一步

1. 按 [10-plan-m1.md](10-plan-m1.md) 批次 0 执行：定稿 ADR-0014~0016 → 拆模块 spec 11-chat → 契约冻结评审（0017~0020 随 11c/11d 再定）。
2. M1 批次 1~6 按 plan 开工（每批次有出口判据与门禁要求）；实现期开始前需用户明确放行（~~当前保持零代码改动~~ → 11e 已于 2026-11-13 验收；11a/b/c 已落地，11d 进行中 2026-11-15）。

## 10 实施文档综合裁决（2026-11-12，07~10 稿之间冲突以本节为准）

| # | 裁决 | 内容 | 出处 |
| --- | --- | --- | --- |
| 1 | chat.db 四表 | `conversations/messages/approvals` 之外增加 `chat_events`（状态迁移审计行，兼作 SSE 事件日志）；SSE 游标统一为 `chat_events.seq`，`messages.seq` 仅为消息序号 | 07 §9 #1、09 修订 #2 |
| 2 | ChatBackend 签名 | 以 08 §3 的 `turn(state, slots, history, user_input) -> Turn` 为准；07 §5 决策 3 的抽象原则不变 | 08 §3、07 §5 |
| 3 | planner 载体 | 目标态 = API 进程内 per-conversation 串行（asyncio.Lock）；**M1 = 请求内同步执行**（08 R4），砍掉队列与崩溃窗口 | 07 §9 #2、08 R4 |
| 4 | `/task/brief` 进 M1 | 08 原 R2 曾提议延后，综合裁决**保留 M1**：T-M1-06 落 schema（ADR-0015），同时写 `metadata.goal`/`model.id` 保持旧字段兼容；G-CHAT-002/003 逐字验收 | 08 R2'、10 T-M1-06 |
| 5 | G-CHAT-004 / G-CHAT-005 范围 | G-CHAT-004（data.apply 审计）移 11b 验收；G-CHAT-005 M1 只覆盖「失败有结论消息 + refs + 白名单外 diff 为空」，150s 自动重试时限延后至 11d | 08 R3/R5、10 §4 |
| 6 | 工具注册表总数 | ~~22 个命名工具~~ → **20 个已注册 + 2 个后续**（2026-11-15 实测 `agent/tools.py` 的 20 个 `TOOL_*`；09 §4 仍为唯一清单）；~~M1 实现 9 个~~ → 8 个（`spec.draft` 未注册，草稿走 `planner.draft_spec_mapping()`） | 09 §0 #1、§4 |
| 7 | train.diagnose M1 只读 | 汇总 error.json/recovery.json 出 findings；白名单自愈由 worker 既有逻辑发生，planner 重试回路延后 11d | 08 R3 |
