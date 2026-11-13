REQ: REQ-M1-001, REQ-M1-002

# ADR-0014 会话域存储与 SSE 推流

- 状态：已接受（2026-11-12）
- 决策者：rs + AI 审查
- 影响范围：`core/chat.py`（新建）、`core/workspace.py`（state/ 下初始化 chat.db）、`api/app.py`（会话路由与 SSE）、`web/src/lib/chat.ts`（新建）、模块 11、AGENTS §1.1（新增退出码 30/31/32）
- 相关：ADR-0004（Agent 在平台侧 workspace 写提案/审计）、AGENTS §3.4（Job 状态机与接口规范）、`core/jobs.py`（SQLite 范式来源）

## 背景

对话式训练工作流需要一个会话域：多轮消息、审批卡片、状态机迁移、断线重连补发。两个既有事实约束做法：一是平台已有 `core/jobs.py` 的 SQLite 状态机（WAL、条件 UPDATE、`job_events` 审计），二是各阶段产物（计划/提案/快照）按 ADR-0004 是 workspace `agent/` 下的文件即事实源——会话层不能另立一套隐藏状态（AGENTS §3.5 #4）。

被否方案与理由：并入 `jobs.db`（消息高频追加与任务状态迁移写模式不同，分库故障域隔离；schema 演化耦合）；PostgreSQL（单机场景引入服务进程，v0.2 infra 里程碑再评）；WebSocket（无双向需求，pyproject 无 ws 依赖，违背 §5.1 极简阶梯）；文件存会话流（消息需要单调游标做断线补发，文件做不到）。

## 决策

- **独立库**：`<workspace>/state/chat.db`，SQLite WAL（`busy_timeout=5000`），写入口唯一（`core/chat.py`），范式照抄 `core/jobs.py`（`isolation_level=None` + `BEGIN IMMEDIATE` + 条件 UPDATE 看 rowcount）。
- **四表**：`conversations`、`messages`、`approvals`、`chat_events`——完整 DDL 以 `docs/design/agent-workflow/09-contracts.md` §1 为唯一出处（含 `UNIQUE (conversation_id, seq)` 与索引）。`chat_events` 一处两用：状态迁移审计行（对齐 `job_events` 口径）+ SSE 事件日志。
- **双轨存储**（与 00-overview §4.1 裁决一致）：chat.db 只存会话流（消息、审批、状态），各阶段产物仍是 `agent/` 下文件即事实源，chat.db 的 `refs_json` 只存路径/ID 引用；删 chat.db 只重置会话域，产物不受影响。
- **SSE 推流**（复用 `api/app.py` 的 `_stream_log`/`_sse` 模式）：帧格式扩展为 `event:`/`id:`/`data:` 三行（既有日志流帧不变）；**SSE 游标 = `chat_events.seq`**（`messages.seq` 仅为消息序号，两者是独立计数器）；断线重连带 `Last-Event-ID` 按 seq 补发后转增量；先落库后推流，SSE 只是库的投影。
- **planner 载体**：API 进程内每会话串行，不新建独立进程/服务。M1 取请求内同步执行（08-m1-scope R4，工具均秒回）；asyncio.Lock 排队为后续目标态。planner 不 import supervisor——执行器（`start_detached`/`stop_job`/`dispatch`）经 api/cli 组合根注入（REQ-M1-008 口径）。
- **新退出码**：30（会话不存在）、31（状态不允许该动作）、32（审批已决策/过期），配三个专用 URN，完整映射见 09-contracts §7；同一提交回写 AGENTS §1.1。

## 后果

- 会话状态全在库：API 进程重启不丢 seq 与状态；planner 崩溃后 `ChatManager.resume` 按 messages 重放，L3 动作停在 `approvals.status=pending` 等用户再决策，不会重复执行。
- chat.db 体量可控（单会话约 200KB，消息只存摘要 + refs，全文在文件）；终态会话 90 天归档为只读 jsonl，`conversations` 行保留作 lineage。
- 事件先落库后推流：断线不丢帧，GUI 重连退避重连即可恢复。
- 局限：单机单文件库，多实例部署需迁移（顺延 v0.2 infra 决策，开放问题 #20 届时一并定审批表归属）。
- fitness check 增强：`core/chat.py` 不得 import fastapi/sqlalchemy；agent 层不 import supervisor 的 grep 约束随 T-M1-12 并入 `scripts/fitness_check.sh`。
