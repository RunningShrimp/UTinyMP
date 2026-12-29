# 阶段 1 · 对话式编排与会话架构（设计稿 · 待评审）

> 日期 2026-11-12｜上游：[00-overview.md](00-overview.md)（一致性裁决以总览为准）｜遵循 AGENTS §3.5 Agent 边界、§3.2 三入口同 Spec、§3.4 Job 状态机与接口规范
> 验收编号：G-CHAT-001~006（见 §7）

## 1 现状盘点：复用 vs 新建

| 已有（直接复用） | 位置 | 本设计中的角色 |
| --- | --- | --- |
| `Project` Canonical Spec（`metadata.goal`、`data`、`training.steps[{task,method,backend}]`、`runtime.auto_fix.whitelist`） | `src/ftflow/core/spec.py` | 简报编译的目标；`patch_spec`/`validate_mapping`/`load_project` 为唯一读写口 |
| Job 状态机与幂等（`STATUSES` 六态、`idempotency_lookup/claim/bind/release`、`job_events` 审计） | `src/ftflow/core/jobs.py` | 会话触发的执行一律落到这套机制，不另起状态机 |
| 数据 Agent（proposals 只写提案、`DELETING_STEPS` 走审批、apply 先快照后审计） | `src/ftflow/agent/proposals.py`、`apply.py` | 数据阶段直接挂接，planner 不重写这套边界 |
| 起任务入口（`describe_train/describe_build/describe_distill` + `start_detached`） | `src/ftflow/core/runner.py`、`src/ftflow/supervisor/service.py` | `train.deploy` 工具的执行路径（与 `POST /api/projects/{name}/runs` 同源） |
| SSE 流模式（`_stream_log`：补历史→增量→ping→终态收流） | `src/ftflow/api/app.py` | 会话事件流的实现模板 |
| 前端骨架（单页 `App.tsx`、`lib/api.ts`、`MetricChart.tsx`） | `web/src/` | 新增 Chat 视图的挂载点 |
| workspace 目录契约（`WORKSPACE_DIRS` 已含 `agent`） | `src/ftflow/core/workspace.py` | 会话持久化新增 `state/chat.db` |

注意：远端常驻 agent 已迁至 `src/ftflow/deploy/remote_agent.py`（原 `src/ftflow/agent/service.py` 已移除），与本设计的对话 planner 无关；新增模块命名仍避开 "service"。

新建：`src/ftflow/core/chat.py`（会话 Repository + 状态机）、`src/ftflow/agent/planner.py`（编排）、`src/ftflow/agent/tools.py`（结构化工具注册表）、API 五条路由、CLI `chat` 子命令、`web/src/components/ChatView.tsx`。

## 2 会话域模型

### 2.1 状态机（会话层，独立于 Job 层）

```mermaid
stateDiagram-v2
    [*] --> drafting: 创建会话+首条输入
    drafting --> clarifying: task.analyze 出缺口
    drafting --> briefing: 一次给全五项(08 §2 边界)
    clarifying --> briefing: 必填项齐
    clarifying --> cancelled: 用户放弃
    briefing --> approved: 简报卡片 approved
    briefing --> clarifying: rejected/改需求
    approved --> staging: project.create 等 R4 审批通过
    staging --> running: train.deploy 起 Job(挂 job_id)
    staging --> briefing: 阶段产物被拒
    running --> done: Job succeeded
    running --> failed: Job failed 且诊断结论已回话
    running --> cancelled: 用户 stop
    failed --> clarifying: 用户补充输入
```

规则：只有 `ChatManager`（`core/chat.py`）能迁移会话状态，每次迁移追加 `chat_events` 审计行（对齐 §3.4 #2 模式）。会话的 `running` 态**不拥有进程**——进程归 Job 状态机（§3.5 #1），会话只挂 `job_id` 外键。

### 2.2 关联与持久化

会话 ↔ Spec ↔ Job：一条会话至多产出一个 Project（`conversations.project`）与多个 Job（`conversations.job_id` 挂训练主 Job，其余 Job 通过 messages 里的 `tool_result` 引用）。已有工程可被新会话接管（`project` 非空的会话跳过 create 阶段）。

持久化：`<workspace>/state/chat.db`（SQLite WAL，**独立于** `jobs.db`，写入口唯一，范式照抄 `core/jobs.py` 的条件 UPDATE + rowcount）。三张表：

- `conversations(id, title, state, stage, project, job_id, brief_json, created_at, updated_at)`
- `messages(id, conversation_id, seq, role, type, content_json, refs_json, created_at)`，`seq` 会话内自增，是断线补发的消息序号（SSE 游标为 `chat_events.seq`，见 09 稿）
- `approvals(id, conversation_id, kind, payload_json, status, created_at, decided_at)`，status ∈ pending/approved/rejected

断线恢复：所有状态在库，SSE 重连带 `Last-Event-ID=<seq>` 补发缺口后继续增量；planner 正在跑的工具调用幂等（写操作 Idempotency-Key 贯穿到 `jobs.idempotency_*`）。多会话并行：会话间天然隔离，同一会话内 planner 串行处理（按会话排队）；GPU 类动作最终落到 `core/locks.py` 的 flock（R6 已有），会话层不另设锁。会话并发上限待定（开放问题 #3）。

## 3 对话编排

### 3.1 planner 职责边界（映射写权限三档，§3.5 #3）

- **L1 只读自动**：理解输入、调 `task.analyze`、读 profile/Job 状态与日志、出 `selector.recommend` 候选、生成澄清问题。全部无需确认。
- **L2 可逆写自动 + 审计**：写会话内草稿（简报、Spec diff 草稿，落 `agent/proposals/<name>/`，复用数据 Agent 既有边界——只写提案目录，不碰 `projects/` 与 `datasets/`）。
- **L3 按 R4 审批**：`project.create`（写 projects/）、`data.apply`（复用 `agent/apply.py` 的审批+快照+审计链路）、`train.deploy`、`train.stop`、批量蒸馏。审批卡片批准后才执行，且执行只经确定性 Runtime。

planner 不做自由 shell（§3.5 #2：参数有 schema 的结构化工具），诊断遵守 §3.5 #5：自动重试 ≤2 次（退避 30s/120s），自愈只动 `runtime.auto_fix` 白名单（batch_size/grad_accum/cutoff_len），结论必须引用日志/指标路径。

### 3.2 消息协议

`messages.content_json` 统一形状：`{seq, role, type, content, refs, ts}`。role ∈ user/assistant/tool_call/tool_result/system/approval；type ∈ text/tool_call/tool_result/approval/stage/error/train_report（完整 schema 以 09 稿 §2 为准）。工具对成对出现：`tool_call{name, params, call_id}` → `tool_result{call_id, summary, refs}`，完整载荷落盘（如 `reports/profile.json`），消息里只带摘要 + 证据路径 `refs`（对齐 §6.7 #7：每条结论带证据路径）。审批卡片：`{approval_id, kind, summary, diff_ref, expires_at}`，用户决策走 `POST .../approvals/{aid}`。

### 3.3 简报编译进 Canonical Spec

新增 Spec 段（见总览 §4.5，ADR-0015）：

```yaml
task:
  brief:
    background: str          # 背景
    goal: str                # 目标（与 metadata.goal 同源，metadata.goal 为展示别名）
    non_goals: [str]         # 非目标
    acceptance:              # 验收判据，GWT 式
      - criterion: str
        how_to_verify: str   # 复现命令或指标阈值
```

简报确认（approval kind=`brief`）是 `drafting→approved` 的唯一通道；确认后 planner 调 `validate_mapping` 校验，错误按字段级 `SpecError.loc`（JSON Pointer）回话内渲染。三入口同读 `/task/brief`（§3.2 #1）。

### 3.4 澄清策略：缺什么问什么

必填清单驱动，不闲聊：① 数据位置与形态 ② 验收判据 ③ 基座模型 ④ 约束（显存/预算/时限）⑤ 非目标。planner 对每项判定「已有/缺失/冲突」，一次最多问 3 个、按优先级排序；用户输入信息直接回填简报草稿并复述确认。连续两轮无法闭合的缺口停下转人工（对齐 §6.6 #3）。

## 4 Agent 工具清单

注册于 `src/ftflow/agent/tools.py`，参数一律 Pydantic schema；统一清单见总览 §4.2（本稿原 `train.select` 已统一为 `selector.recommend`）。

| 工具 | 参数概要 | 档位 | 复用点 |
| --- | --- | --- | --- |
| `task.analyze` | `conversation_id, user_input` | L1 | 读 `reports/profile.json`、现有 projects 摘要，产出缺口清单 |
| `data.profile` | `project, source_path` | L1 | `core/profile.py generate_profile` |
| `data.propose` | `project, proposal_kind` | L2 | `agent/proposals.py`（只写提案目录） |
| `data.apply` | `proposal_id, yes: bool` | **L3** | `agent/apply.py`（快照+审计已有） |
| `selector.recommend` | `task, method_prefs, hardware` | L1 | 能力声明选择器，出候选与原因 |
| `spec.draft` | `brief, patch` | L2 | 产出 Spec diff 草稿到提案目录 |
| `spec.validate` | `spec_mapping` | L1 | `core/spec.validate_mapping` |
| `code.generate` | `project_name, spec` | L3 | `core/generator.py`（重生成出 diff 不覆盖，G 契约） |
| `train.deploy` | `project, container, idempotency_key` | **L3** | `runner.describe_train` + `supervisor.service.start_detached` |
| `job.status` / `job.logs` | `job_id` | L1 | `core/jobs.py` |
| `train.diagnose` | `job_id, error` | L1+L2 | §3.5 #5 重试与白名单自愈 |
| `train.stop` | `job_id` | **L3** | `supervisor.service.stop_job` |

工具结果回填对话：`tool_result` 消息的 `summary` 进 assistant 叙述，`refs` 指向落盘文件；执行类工具（deploy/apply）返回 `job_id`，后续 Job 状态迁移由 supervisor 事件驱动新消息（`stage` 类型），不需要 planner 轮询。

## 5 三入口接入

**API**（`src/ftflow/api/app.py` 新增，清单见总览 §4.3）：会话五条路由——`GET/POST /api/conversations`、`GET /{cid}`、`POST /{cid}/messages`（202，异步交给 planner；同键重放）、`POST /{cid}/approvals/{aid}`（body `{decision: approve|reject}`）、`GET /{cid}/events`（SSE：`chat.state.changed`、`chat.message.appended`、`chat.approval.requested`、`chat.stage.entered`，帧格式复用 `_sse`）。

**推流选型：SSE。** 理由：① `app.py` 已有成熟 SSE 模式（`StreamingResponse` + ping 心跳 + 终态收流），前端 `lib/api.ts` 已有 `streamJobLogs` 消费端；② 用户输入是低频动作，普通 POST + Idempotency-Key 已覆盖可靠性，不需要 WebSocket 双向通道；③ §5.1 极简阶梯：不引新依赖。WebSocket 标待定，仅在远程多端写场景出现时再评。

**GUI**（`web/src/`）：新增 `components/ChatView.tsx`（消息流 + 审批卡片 + 输入框，纯展示与交互，业务判定在 api/core，§4 #11）与 `lib/chat.ts`（SSE 客户端，扩展 `api.ts`）；`App.tsx` 单页加一个会话视图切换，不引路由库。按 06 稿 D5（GUI 全量呈现）：简报卡片支持「在 GUI 表单中直接编辑简报字段再确认」，与对话内修改等效、同走审批与审计。

**CLI**：`ftflow chat`（交互式 REPL：逐行读 stdin，`/approve <id>`、`/state` 内建命令）+ `ftflow chat send <cid> "<text>"`（非交互，供脚本）。CLI 与 API 同调 `core/chat.py`，不依赖 FastAPI（分层 cli → core）。所有输出沿用 `{ok, code, message, hint, data}` 信封与 `--json`（字段以 09 稿 §7 为准）。

**共用点**：编排逻辑只在 `agent/planner.py` 一处（§3.2 #2）；三入口都是它的薄壳。

## 6 端到端时序图

```mermaid
sequenceDiagram
    participant U as 用户(GUI/CLI)
    participant API as api/app.py
    participant P as agent/planner.py
    participant C as core/chat.py
    participant T as 工具层(proposals/generator/runner)
    participant J as Job状态机(jobs.py)

    U->>API: POST /conversations {input}
    API->>C: create + append(user)
    API->>P: 派发(202)
    P->>T: task.analyze(L1)
    P->>C: append(assistant 澄清问题), state=clarifying
    C-->>API: SSE chat.message.appended
    U->>API: POST .../messages {回答}×N
    P->>C: 简报草稿 + approval(brief), state=briefing
    C-->>API: SSE chat.approval.requested
    U->>API: POST .../approvals/{aid} approve
    P->>T: code.generate→project.create(L3, 已批)
    P->>T: spec.draft→validate→写 /task/brief
    P->>T: data.propose(L2)→data.apply(L3 批准, apply.py 快照+审计)
    P->>T: selector.recommend→train.deploy(L3 批准)
    T->>J: idempotency_claim→start_detached, state=running
    J-->>P: Job 事件(succeeded/failed)
    alt failed
        P->>T: train.diagnose(重试≤2, 白名单自愈)
        P->>C: append(诊断结论, refs=日志路径)
    end
    P->>C: state=done/failed
    C-->>API: SSE chat.state.changed→终态收流
```

## 7 验收判据（GWT）

1. **G-CHAT-001** Given 新 workspace 空会话，When 用户发送一条训练诉求，Then 3 秒内 `state=clarifying` 且新增 ≥1 条 assistant 消息，每条含数据位置或验收判据的缺口问题（可观察：`GET /conversations/{cid}` 返回值）。
2. **G-CHAT-002** Given 会话在 briefing 且简报缺 goal，When 请求确认，Then 返回 422 Problem Details（`urn:ftflow:error:validation`，loc 指 `/task/brief/goal`）且状态不变。
3. **G-CHAT-003** Given brief 审批通过，When 编译落盘，Then `project.yaml` 含 `/task/brief` 且 `validate_mapping` 错误数 0。
4. **G-CHAT-004** Given data.apply 提案未决策，When 前后各采样 `datasets/` 哈希，Then 两值相等且 `agent/audit/<name>.jsonl` 无新增行；批准执行后审计新增一条含提案 id 与产物 sha256。
5. **G-CHAT-005** Given train.deploy 已起 Job 且 failed，Then ≤150s（30s+120s 两次重试上限）内会话收到 `train.diagnose` 结论消息且 `refs` 含日志路径，白名单外参数 diff 为空。
6. **G-CHAT-006** Given SSE 断开 30 秒后带 `Last-Event-ID` 重连，Then 缺失事件按 seq 补发且无重复，随后恢复增量。

## 8 开放问题（并入总览 §8）

总览 #1（LLM provider，ADR-0016）、#2（里程碑归属/chat.db 独立性）、#3（GPU 独占期间会话推进）、#4（token 级流式）、#5（cancelled 与 Job 解耦）。
