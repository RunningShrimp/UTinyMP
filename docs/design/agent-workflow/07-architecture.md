# 对话式训练工作流 · 技术架构设计总稿（07）

> 日期 2026-11-12｜状态：设计稿 · 待评审（未实现）｜上游：`AGENTS.md`、[00-overview.md](00-overview.md)（§3/§4 冲突处以本稿为准，见 §9）、阶段稿 01–05、产品决策 D1–D5（06 稿 §5）。

## 1 组件图与分层核对

```mermaid
flowchart TB
    classDef exist fill:#eeeeee,stroke:#999,color:#333
    classDef new fill:#ffe9a8,stroke:#b8860b,color:#000

    subgraph W["web/ 只经 HTTP"]
        ChatView["ChatView.tsx"]:::new
        CodePage["ProjectCodePage.tsx / EditConfirmCard.tsx"]:::new
        ApiTS["lib/api.ts"]:::exist
        ChatTS["lib/chat.ts"]:::new
    end
    subgraph A["api/ 控制面入口"]
        AppPy["app.py create_app/_stream_log/_sse"]:::exist
        ConvRt["conversations 路由组"]:::new
        PlanRt["plans/datasets/recommend/files/drift 路由组"]:::new
        DepRt["deploy/jobs events/heal 路由组"]:::new
    end
    subgraph G["agent/ 编排与理解（不持有进程）"]
        Planner["planner.py"]:::new
        Tools["tools.py"]:::new
        Search["search.py"]:::new
        CodeProp["code_proposals.py"]:::new
        Prop["proposals.py"]:::exist
        Apply["apply.py"]:::exist
        Collect["collect.py"]:::exist
    end
    subgraph S["supervisor/ 后台守护"]
        Daemon["daemon.py"]:::exist
        Svc["service.py"]:::exist
        Worker["worker.py"]:::exist
        Rec["recovery.py"]:::exist
        Mon["monitor.py"]:::new
        Rules["monitor/rules.py"]:::new
    end
    subgraph D["deploy/ SSH 通道"]
        Orch["orchestrate.py"]:::new
        Dispatch["dispatch.py"]:::exist
        Remote["remote.py"]:::exist
    end
    subgraph C["core/ 领域核心（无框架 import）"]
        Spec["spec.py"]:::exist
        Jobs["jobs.py"]:::exist
        Locks["locks.py"]:::exist
        Runner["runner.py"]:::exist
        Audit["audit/profile/vcs/verify/logs.py"]:::exist
        Chat["chat.py"]:::new
        HW["hardware.py"]:::new
        Sel["selector.py"]:::new
        Edits["edits.py"]:::new
        Drift["drift.py"]:::new
    end

    ChatView --> ApiTS
    CodePage --> ApiTS
    ChatTS --> ChatView
    ApiTS --> ConvRt & PlanRt & DepRt
    ConvRt --> Planner
    ConvRt --> Chat
    Planner --> Tools
    Tools --> Chat & Jobs & Runner & Spec & Audit
    Tools --> Prop & Apply & Collect & Search & CodeProp
    PlanRt --> Sel & HW & Edits & Drift
    DepRt --> Orch
    Orch --> Runner & Remote & Dispatch
    Daemon --> Svc & Mon
    Mon --> Rules
    Rules --> Audit
    Dispatch --> Remote & Jobs & Locks
    Svc --> Runner & Jobs & Locks
```

分层核对（对照 §3.1）：

- 依赖方向只朝内：web→api→core；agent/supervisor→core；deploy→core；api→agent/deploy 仅在 `create_app` 组合根内发生。新增模块未引入任何新跨层边。
- core 无框架 import：`core/jobs.py` 仅 stdlib（sqlite3）；新增 `chat.py`/`edits.py`/`drift.py`/`selector.py`/`hardware.py` 只用 pydantic + stdlib；`grep -rn "fastapi\|sqlalchemy" src/ftflow/core/` 保持为空（fitness check 现有判据）。
- 依赖门禁（零棘轮）：原 `deploy/remote.py → ftflow.agent.service.build_hash` 跨层引用已随远端 agent 迁至 `deploy/remote_agent.py`（同层引用 `ftflow.deploy.remote_agent.build_hash`）而清零；原 `core/overview.py` 亦已并入 `core/workspace.py`，`scripts/fitness_check.sh` 现行强制零棘轮。
- 命名避让：远端常驻 agent 现位于 `deploy/remote_agent.py`（原 `agent/service.py` 已移除），本设计新建模块避开 "service"（01 稿已约定）。

## 2 目录树增量（叠加在 AGENTS §3.1 树上）

```text
src/ftflow/
  core/
    chat.py           # 会话 Repository+状态机，state/chat.db（SQLite WAL 四表）｜11e
    hardware.py       # HardwareProfile 采集/缓存/24h 过期检测｜11a
    selector.py       # 选型规则引擎纯函数（rule_id+显存算式）｜11a
    edits.py          # 改动登记/FileState 分类/apply_edit 唯一落盘口｜11c
    drift.py          # Spec↔生成物漂移检测（code_wins/spec_wins）｜11c
  agent/
    planner.py        # 编排逻辑唯一处：任务拆解+对话推进｜11e 空壳先行，计划产物 11b
    tools.py          # 结构化工具注册表（参数一律 Pydantic schema）｜11e
    search.py         # 数据集候选搜索（只读元数据，不落数据）｜11b
    code_proposals.py # 对话式改码提案（diff+verify 预检）｜11c
  supervisor/
    monitor.py        # 周期评估器，挂 daemon 5s 主循环｜11d
    monitor/rules.py  # 诊断信号规则表（只产 findings，不改参数）｜11d
  deploy/
    orchestrate.py    # 六项预检聚合 preflight_deploy + 幂等派发｜11d
web/src/
  components/ChatView.tsx         # 消息流+审批卡片+输入框，纯展示｜11e
  components/ProjectCodePage.tsx  # 文件树带 FileState 徽标+diff 只读｜11c
  components/EditConfirmCard.tsx  # 确认/编辑后确认/拒绝卡片｜11c
  lib/chat.ts                     # SSE 会话客户端（复用 api.ts 信封解析）｜11e
```

复用清单（不重建）：`core/jobs.py` 幂等与状态机、`core/spec.py` 的 `patch_spec/validate_mapping/load_project`、`core/locks.py` flock、`supervisor/recovery.py`（`detect_oom/plan_fix/apply_plan` 白名单三参）、`deploy/dispatch.py` 的 `dispatch_train/collect`、`deploy/remote.py` 的 `ensure_host_key/probe/gpu_plan/ensure_remote_image/ensure_remote_cache/sync_project`、`core/logs.py` 字节游标、`core/vcs.py`、`core/verify.py`、`agent/apply.py` 快照审计链。

## 3 三域关系：Conversation / Project / Job

```mermaid
flowchart LR
    CV["Conversation<br/>chat.db 四表<br/>state: drafting→…→done"]
    PJ["Project<br/>projects/<name>/<br/>独立 git，STAGE_* 推进"]
    JB["Job 1..n<br/>jobs.db STATUSES 六态<br/>queued→running→终态"]
    CV -->|0..1 project 字段| PJ
    CV -->|挂 1..n job_id<br/>权威引用在 messages.refs| JB
    PJ -->|jobs.project 列（权威）| JB
```

- **会话不拥有进程**：`running` 态只挂 `job_id` 外键；进程归 Job 状态机与 worker/远端 agent（§3.5 #1）。会话 cancelled 不连带 stop Job（开放问题 #5 裁决：不自动 stop，`train.stop` 是唯一人工出口）。
- **至多一个工程、多个 Job**：`conversations.project` 非空后跳过 create 阶段；训练主 Job 冗余存 `conversations.job_id` 仅为展示游标，权威关系是 `messages.refs_json` 里的 tool_result 引用（对 01 稿 §2.2 的澄清）。
- **工程被新会话接管**：接管只写会话行，不改 Project 任何状态；两会话同挂一工程时，GPU 动作由 `service.start_detached` 内的 `runner.reject_concurrent`（退 17）兜底，非 GPU 阶段（澄清/提案/选型）可并行推进（开放问题 #3 裁决）。

## 4 两条关键调用链

### 4.1 一条用户消息的完整生命周期

```mermaid
sequenceDiagram
    participant U as 用户
    participant API as api/app.py
    participant C as core/chat.py
    participant P as agent/planner.py
    participant T as 工具层
    U->>API: POST /api/conversations/{cid}/messages（Idempotency-Key）
    API->>C: append(user) seq 自增（写入口唯一）
    API-->>U: 202（同键重放返回原消息）
    API->>P: 派发（同会话 asyncio.Lock 串行）
    P->>P: ChatBackend.next_turn(rule 先行)
    P->>T: tool_call（tools.py 校验 Pydantic schema）
    T-->>P: tool_result（摘要+refs 证据路径）
    P->>C: append(tool_call/tool_result/assistant) + 状态迁移
    C->>C: chat_events 追加审计行
    Note over C: chat.db WAL 落库即事实源
    C-->>API: GET /{cid}/events 按轮询读新 seq（_sse 帧格式）
    API-->>U: SSE chat.message.appended
    Note over U,API: 断线重连带 Last-Event-ID=<seq>：先补缺口再增量（对齐 _stream_log 的补历史→增量→ping→终态收流）
```

可靠性三条：POST 幂等键防重复入队；planner 每步落库后才推 SSE（先持久后广播）；事件游标是 `chat_events.seq`（09 稿修订 #2，`messages.seq` 仅是消息序号）。

### 4.2 train.deploy：审批通过 → start_detached / dispatch

```mermaid
sequenceDiagram
    participant U as 用户(审批卡片)
    participant P as planner
    participant O as deploy/orchestrate.py
    participant J as core/jobs.py
    participant S as supervisor/service.py
    participant D as deploy/dispatch.py
    U->>P: approvals approve（L3，R4 已批）
    P->>O: preflight_deploy 六项预检（Spec/数据/引擎/硬件/镜像/模型可达，退 10）
    P->>J: idempotency_claim(scope=deploy:{name}:{target}, key)
    alt 本机
        P->>S: runner.describe_train → start_detached
        S->>J: create_job(queued)
        S->>S: locks.acquire(flock) → reject_concurrent(退 17)
        S->>J: mark_running（queued→running 迁移点）
        S->>S: write_credentials 五件套 → _spawn_worker
    else 远端
        P->>D: dispatch_train(detach=True)
        D->>D: _require_ready（版本+代码指纹，退 18）→ ensure_remote_image/gpu_plan/ensure_remote_cache
        D->>J: create_job(queued) → mark_running（迁移点）
        D->>D: sync_project → dispatch_job（失败 mark_finished 如实标失败）
    end
    P->>J: idempotency_bind(key, job_id)
    Note over J: 终态由 worker 收尾 / daemon.reap / dispatch.collect 落（lost→真实终态）
```

幂等与并发：`deploy:{name}:{target}` 作用域复用 `jobs.idempotency_lookup/claim/bind/release`（与 `app.py::start_run` 的 `run:{name}:{kind}` 同范式）；重复点击回放同一 job（REQ-OPS-005）；`running_job` 把 lost 算在跑，不重复启动（REQ-OPS-003）。

## 5 技术决策表

| # | 决策 | 理由 | 被否方案 |
| --- | --- | --- | --- |
| 1 | `state/chat.db` 独立 SQLite WAL，写入口唯一，范式照抄 `core/jobs.py`（条件 UPDATE+rowcount、`BEGIN IMMEDIATE`、`busy_timeout=5000`） | 消息高频追加与任务状态迁移写模式不同，分库故障域隔离；stdlib sqlite3 零依赖 | 并入 jobs.db：写锁竞争且 schema 演化耦合；Postgres：单机场景引入服务进程，顺延 v0.2 infra（开放问题 #20 届时定审批表归属） |
| 2 | SSE（`StreamingResponse`，复用 `_stream_log` 模式与 `_sse` 帧格式；心跳同款） | app.py 已有成熟模式，`web/src/lib/api.ts` 的 `streamJobLogs` 已有消费端；单向推送足够；不引新依赖 | WebSocket：双向通道无人用且 pyproject 无 ws 库，标待定；前端轮询：断线补发与心跳语义要重造 |
| 3 | planner 双模式抽象：`ChatBackend` Protocol，`RuleBackend` 零依赖先行，`LlmBackend` 可插拔（provider 复用 `DistillSpec.teacher` 口径，ADR-0016）；**接口签名以 08 稿 §3 为准**（M1 落地形态） | D4 已确认 rule 先行；接口先立，LLM 引入不动编排 | 直接写死 rule 分支：后续接 LLM 要改编排主体，违反 §3.2 #2 执行逻辑一处 |

`ChatBackend` Protocol（core 定义形状、agent 实现，跨模块边界 Pydantic；M1 签名见 [08-m1-scope.md](08-m1-scope.md) §3）：

```python
class ChatBackend(Protocol):
    name: str  # "rule" | "llm"
    def turn(self, state, slots, history, user_input) -> Turn: ...
        # Turn ∈ {澄清(≤3问), 工具调用序列, 请求审批, 报告结论}
```

| # | 决策 | 理由 | 被否方案 |
| --- | --- | --- | --- |
| 4 | 不新增第三方依赖（对照 `pyproject.toml`：fastapi/httpx/pydantic/pyyaml/uvicorn 已覆盖全部需要） | chat.py 用 stdlib sqlite3（同 jobs.py）；SSE 用 fastapi 现成 StreamingResponse；硬件采集 subprocess 调 nvidia-smi（同 `core/vram.py` 模式）；LLM 用已有 httpx | 引 websocket/redis/celery 等：均无对应需求 |
| 5 | GUI v1 不引路由库、不引编辑器库 | `App.tsx` 单页加视图切换够用；Monaco/CodeMirror 按 R4 属新依赖需审批 | Monaco/CodeMirror 进 v1：排 v1.5 白名单受控编辑器（04 稿 §6，D5 已确认此分期） |

## 6 非功能设计

**性能预算**：澄清响应 ≤3s（G-CHAT-001）分解——messages 落库 <50ms（本地 WAL 写）、`task.analyze` 读 profile/jobs <500ms、`RuleBackend.turn` <100ms。SSE 单 workspace 目标 8 个并发活动会话、流连接上限以常量 `MAX_CHAT_STREAMS=32` 封顶（超限 503+Retry-After，对齐 §2.4 边界校验）。chat.db 体量：单会话典型 200 条 × ~1KB（消息只存摘要+refs，全文在文件）≈ 200KB；100 会话 ≈ 20MB，WAL 另计一个量级，无压力。清理：终态会话（done/failed/cancelled）满 90 天归档为 `state/chat-archive/<cid>.jsonl`（只读导出），`conversations` 行保留作 lineage；归档由 daemon 低频顺手执行。

**并发与锁**：同一会话 planner 串行（目标态：API 进程内 per-conversation `asyncio.Lock`；**M1 取请求内同步执行**，08 稿修订 R4——工具均秒回，砍掉队列与崩溃窗口，形态对 UI 无差别），跨会话并行；写库一律经 chat.py 单写口。GPU 动作最终落 `core/locks.py` 的 flock（`state/locks/`）：本地经 `start_detached` 已在锁内且 fd 传给 worker（R6 既有）；远端只拿工程锁（`dispatch_train` 现状）。`edits.apply_edit` 并发用 `locks.lock_path` 加 `edit:{name}` 资源锁（开放问题 #16 裁决：复用既有 flock，不新写锁机制）。

**失败恢复**：planner 崩溃后会话恢复到一致状态靠两点——工具幂等 + 状态全在库。写类工具的 Idempotency-Key 贯穿到 `jobs.idempotency_*`（claim→执行→bind/release），崩溃重试不会起第二个 Job；`ChatManager.resume(root, cid)` 按 messages 重放重建上下文，未闭合的 `tool_call` 标 error 并提示续跑；L3 动作停在 `approvals.status=pending`，重启后不重执行、等用户再决策。会话层不新增进程管理：API 进程重启丢的只是内存队列，库里的 seq 与状态不丢。

**可观测**：`chat_events` 表按迁移追加审计行（范式同 `job_events`，actor=system/human）；correlation id 统一为 `{conversation_id}:{seq}`（延伸到 tool_call 的 `call_id`），日志可 grep 串起一次请求；执行类工具返回的 job 在 `job_events.detail` 里带 conversation_id，双向可查；诊断结论一律 findings.json + 证据路径（05 稿格式）。

## 7 ADR 定稿要点（正式文件另行落盘 `docs/adr/`）

| ADR | 决策 | 理由 | 替代方案（未采用） | 影响范围 |
| --- | --- | --- | --- | --- |
| 0014 | 会话域：独立 `state/chat.db`（SQLite WAL，conversations/messages/approvals/chat_events 四表）+ SSE 推流 | 消息要 seq 游标做断线补发（文件做不到）；产物文件即事实源（§3.5 #4） | 并入 jobs.db / Postgres / WebSocket | core/chat.py、api 会话路由、web/lib/chat.ts |
| 0015 | Spec 扩展 `task.brief`/`lora`/`efficiency`/`precision`/`target`，~~DSL 小版本~~ → apiVersion 恒为 `ftflow/v1`，扩展只走可选段 + 快照，不升版本（2026-11-15，原因：`core/spec.py` 无 DSL 版本字段与迁移函数）+ 旧 YAML 缺省合法 + schema 快照 | §3.2 #4：向后兼容扩展不需要迁移函数 | 升大版本强制迁移 | core/spec.py、generator、三入口 schema |
| 0016 | `ChatBackend` Protocol，rule 先行；LLM provider 复用 `DistillSpec.teacher` 口径，不另设 `chat.provider` | 无 key 可全流程（D4）；教师配置已有 base_url/api_key_env/预算字段可复用 | 独立 chat.provider 段 / LLM 驱动 | agent/planner.py、runtime/distill 的 provider 代码 |
| 0017 | 生成物修改回路：`agent/edits/<name>/baseline.json` 基线、`FileState` 五分类、`keep_mine→adopted`、`FORBIDDEN_FILES` 禁改清单、lock 归生成器独占 | 没有 baseline 三方对比无 base；禁改清单守住不可变产物（§6.7 #2） | 文件系统 watch / 自动三方合并 | core/edits.py、core/drift.py、regenerate resolve、ProjectCodePage |
| 0018 | `build_data` split 扩展 `strategy/key_field/ratios`，`strategy: random` 与现行为逐字节等价，版本化走 dataset.yaml 既有字段 | 生成物契约变更必须走 §3.2 #4 + 契约测试 | 新写独立切分器 | templates/project/build_data.py.tpl、proposals.split_proposal、apply |

## 8 Agent 边界复核表

| 条款 | 本架构如何满足 |
| --- | --- |
| R1 不杀在跑训练 | 会话 `running` 态不拥有进程；`monitor/rules.py` 只产 findings 与告警事件，不发信号、不改 pid（REQ-OPS-001）；`daemon.reap` 只收尸「进程已消失」的任务；唯一杀出口是 L3 审批后的 `service.stop_job`（人工显式） |
| R3 不拼 shell、不经 Job Manager 起训练 | planner 只调 `tools.py` 注册表（参数一律 Pydantic schema，非法输入 4xx）；执行只经 `runner.describe_*` + `start_detached` / `dispatch_train` / `apply.execute_apply`；`shell=True` 仍只命中 runtime（fitness check 判据不变） |
| R7 改动只对下次启动生效 | `recovery.apply_plan` 只改 Spec 与配方并回读校验；heal 审批通过的新动作只产生重派/重试；前后 `cmd.json` 对比可验（REQ-OPS-006） |
| R11 正式训练只经 supervisor / 远端 agent 起容器 | `train.deploy` 仅 `orchestrate → start_detached / dispatch_train(detach=True)` 两路；容器 GPU 经 `remote.gpu_plan`（CDI）；无第三条起跑路径 |
| §3.5 #1 不直接执行 | planner 进程（API 进程内任务）不持有任何训练进程，进程树里只有 Job 的 worker |
| §3.5 #2 结构化工具 | 工具清单见总览 §4.2（~~09 稿补 `code.generate` 后共 22 个命名工具~~ → 20 个已注册 + 2 个后续，2026-11-15，实测 `agent/tools.py` 的 20 个 `TOOL_*`；同 00-overview §10 #6 与 09 §4），每个有 schema 与档位；无自由 shell 工具 |
| §3.5 #3 写三档 | L1/L2/L3 矩阵（总览 §4.6）逐工具落档；L3 全部先出审批卡片（approvals 表），批准即留审计 |
| §3.5 #4 可回滚不写隐藏状态 | 计划/提案/编辑/快照全是 workspace `agent/` 下文件 + jsonl 审计；chat.db 只存流与引用，事实源仍是文件 |
| §3.5 #5 诊断纪律 | `train.diagnose` 自动重试 ≤2（30s/120s）；自愈白名单 batch/accum/cutoff（`recovery.py` 边界 1/1024/4096，越界退 6 等审批）；findings 必须引用日志行号/status.json 路径 |

## 9 对总览的修订（00-overview §3/§4 冲突以本稿为准）

1. **§4.1 三表 → 四表**：`state/chat.db` 增加第四张表 `chat_events`（会话状态迁移审计行，范式照 `core/jobs.py` 的 `job_events`；亦即 SSE 事件日志，见 09 稿修订 #2）。
2. **§4.3 planner 载体**：`POST /{cid}/messages` 的处理定为 **API 进程内每会话串行**（目标态 `asyncio.Lock` 排队；**M1 取请求内同步执行**，08 稿 R4），不新建独立 planner 进程/服务——§5.1 极简阶梯第 4 步；UI 感知无差别（状态全在库，SSE 照推）。
3. **§3 表的细化**：`supervisor/monitor/rules.py` 是 `monitor.py` 的子模块（非平级文件）；web 侧补 `EditConfirmCard.tsx`（04 稿 §6 要求的「编辑后确认」卡片载体）。
4. **01 稿 `conversations.job_id` 语义澄清**：它是主训练 Job 的展示游标，不是权威关系；权威引用在 `messages.refs_json`（§3 本稿）。
5. **开放问题 #3/#5/#16 本稿裁决**：非 GPU 阶段跨会话可并行推进（GPU 动作统一落 `core/locks.py`）；会话 cancelled 不连带 stop Job；`apply_edit` 并发复用 `locks.lock_path` 的 flock（`edit:{name}`）。
6. **§6 里程碑顺序**（随 06 稿 D3 调整）：11e 对话空壳提前与 11a 并行（最小闭环：对话壳+task.analyze+澄清），其后 11b 数据、11c 改码、11d 部署监控；M1 具体任务见 [10-plan-m1.md](10-plan-m1.md)。
