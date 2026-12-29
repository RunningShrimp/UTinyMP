# ftflow 技术架构 v1.0

| 项 | 取值 |
| --- | --- |
| 状态 | 设计基线，M1 起按此实现；变更走 ADR |
| 对应产品 | [prd-v1.0.md](../spec/prd-v1.0.md)（现行）；[prd-v0.2.md](../spec/prd-v0.2.md)（历史基线） + [模块索引](../spec/modules/README.md) |
| 覆盖范围 | v0.1 全部里程碑 M0–M7；M8（Unsloth）、M9（在线蒸馏）只标扩展点 |
| 基线日期 | 2026-12-28（对齐 Wave 1 现状与 ADR-0033） |
| 图 | C4 上下文 / 容器 / 组件 + UML 类图 / ER / 时序 / 状态机 |

PRD 说明「做什么」，本文说明「怎么做、为什么」。两者冲突时以 PRD 为准，并回改本文。

---

## 1 设计目标

质量属性按优先级排序，冲突时上位覆盖下位：

| 序 | 属性 | 具体判据 | 架构落点 |
| --- | --- | --- | --- |
| 1 | 可复现 | 同 Spec、同数据版本、同 seed，两次指标差 < 1%（NFR-02） | Spec 快照 + 命令凭证 + 数据指纹 |
| 2 | 可追踪 | 任一产物能反查到 run → step → 输入哈希（NFR-09） | lineage 表 + 内容寻址缓存 |
| 3 | 可移植 | 生成物离开平台仍能跑（NFR-01，G1–G6） | 生成物零平台依赖、零内嵌 agent |
| 4 | 可离线 | 除模型下载外不依赖公网（NFR-03） | 本地 SQLite（`jobs.db`/`chat.db`） / 本地缓存；MLflow file store 规划中（未落地） |
| 5 | 性能 | inspect 10 万行 < 10 s；build 1 GB < 5 min（NFR-07） | DuckDB + 流式（DuckDB 规划中，未落地） |
| 6 | 开发速度 | 单人可维护 | 模块化单体，不拆服务 |

## 2 架构决策

| ID | 决策 | 备选 | 选择 | 理由 | 代价 |
| --- | --- | --- | --- | --- | --- |
| D1 | 部署形态 | 微服务 / 单体 | **模块化单体** + 子进程 | 单人维护；调试链路短；M1 前不需要横向扩展 | 单进程故障面大，靠 supervisor 隔离执行 |
| D2 | 事实来源 | YAML 直读 / 编译产物 | **Canonical Spec 唯一真源**，三入口编译到同一份 | 避免 GUI/YAML/SDK 三套语义漂移 | 每次加字段要动 Spec + schema + 前端类型 |
| D3 | 与训练引擎的耦合 | import 库 / 调 CLI | **固定版本 CLI 子进程** | 引擎内部实现不稳定（LLaMA-Factory 官方标实验性）；升级只换镜像 | 无法直接拿引擎内部对象 |
| D4 | 训练执行边界 | 宿主直跑 / 容器 | **容器为正式训练边界**，宿主只跑冒烟 | 环境可复现；与「生成物可迁移」一致 | macOS 容器无 MPS，冒烟走 host |
| D5 | 状态写入 | 各处直接写库 / 单一入口 | **JobStore 是唯一写入口**，状态机校验迁移 | 避免出现「库说 failed、进程还在跑」 | 所有执行路径都要经过 JobManager |
| D6 | 事件通道 | MQ / 表 + SSE | **事件表 + SSE**（本机单用户） | 零额外服务；断线重连可补发 | 高并发下要换消息总线（v0.2 再说） |
| D7 | 元数据存储 | 直接 PostgreSQL / SQLite | **SQLite 默认，Repository 隔离**；服务化再换 PG | 本地零运维；已落地 `state/jobs.db` 与 `state/chat.db`（PG 规划中，未落地） | 多用户并发写要迁移 |
| D8 | 实验记录 | 自研表 / MLflow | **MLflow file store（规划中，未落地）** | 复用成熟实现；离线可用；当前以 `experiments/exp-NNN/*.json` 为准 | 依赖 MLflow 的目录结构 |
| D9 | 生成物版本 | submodule / 独立仓库 | **每工程独立 git 仓库** | 工程可单独交付；平台不做 submodule 管理 | 跨工程复用靠 recipe，不靠 git |
| D10 | 远端执行 | 远程 shell 拼命令 / 常驻 agent | **远端 `ftflow-agent` 常驻**，控制面只发 Spec | 断线可续；权限收敛；命令不拼串 | 多一套安装与升级 |
| D11 | Agent 归属 | 生成工程内嵌 agent / 平台侧 Agent Plane | **Agent 只在平台控制面**；提案、审计、快照写 workspace 的 `agent/`；生成工程只运行与训练 | 生成物可脱离平台独立跑；Agent 改动出 diff | 已有工程不再自带对话入口 |

上表每条在冻结时转 ADR（见 §16）。

## 3 上下文视图（C4-L1）

```mermaid
flowchart LR
  ENG["算法 / 应用工程师"] -->|CLI 或浏览器| PLAT["ftflow 平台<br/>生成 · 执行 · 托管 · 蒸馏"]
  PLAT -->|读写| WS["Workspace<br/>projects/ cache/ state/"]
  PLAT -->|Podman| GPU["训练机<br/>Linux + NVIDIA"]
  PLAT -->|SSH| REMOTE["远端服务器<br/>训练运行时"]
  PLAT -->|HTTPS| TEACHER["教师 API<br/>OpenAI 兼容"]
  PLAT -->|HTTPS| HUB["模型源<br/>ModelScope / HF"]
  PLAT -->|本地文件（规划中）| MLF["MLflow<br/>file store（未落地）"]
```

| 外部系统 | 交互 | 失败时的降级 |
| --- | --- | --- |
| 训练机（Podman / Docker） | 起容器、挂载工程与缓存、收日志（无嵌套容器云卡走托管隔离 venv，ADR-0033） | 预检失败退出码 10/16；不静默退回宿主直跑 |
| 远端服务器（SSH） | 安装/升级 `ftflow-agent`、派发 Spec、回传事件与增量遥测（ADR-0032） | 目标标 `unreachable`（退出码 13），任务保留可重派 |
| 教师 API | 批量合成思考数据、Judge | 重试 3 次后标失败（退出码 15），不阻塞其它样本 |
| 模型源 | 拉基座模型（ModelScope / HF 双源） | 给镜像地址；不生成半成品 |
| MLflow（规划中，未落地） | 指标与 run 记录 | 写本地文件失败即告警，不阻断训练 |

## 4 容器视图（C4-L2）

```mermaid
flowchart TB
  subgraph U["用户侧"]
    CLI["ftflow CLI"]
    WEB["ftflow web<br/>React 19 + Vite"]
  end

  subgraph P["控制面进程（单进程）"]
    API["api/<br/>FastAPI + 鉴权"]
    CORE["core/<br/>Spec · Compiler · Jobs · Lineage"]
    AG["agent/<br/>规划与提案（LangGraph + MCP 规划中，未落地）"]
    SUP["supervisor/<br/>daemon · 心跳 · 重启"]
  end

  subgraph E["本机执行"]
    RW["runtime/<br/>数据 / 评测 / 导出 Worker"]
    CTR["训练容器<br/>Podman / Docker + CUDA"]
  end

  subgraph R["远端执行"]
    RAG["ftflow-agent<br/>systemd --user"]
    RRT["runtime/<br/>同一份包"]
    RCTR["训练容器 / 托管隔离 venv"]
  end

  subgraph S["存储"]
    FS["文件系统<br/>workspace/ · 内容寻址 cache/（LRU 规划中）"]
    DB[("SQLite<br/>state/jobs.db + state/chat.db")]
    ML["MLflow<br/>file store（规划中，未落地）"]
  end

  EXT["教师 API · 模型源"]

  CLI --> CORE
  WEB --> API --> CORE
  CORE --> AG
  CORE --> DB
  CORE --> FS
  CORE --> SUP
  SUP --> RW
  SUP --> CTR
  RW --> FS
  RW --> ML
  SUP -.->|SSH 长连接| RAG
  RAG --> RRT --> RCTR
  RRT --> FS
  AG --> EXT
```

| 单元 | 形态 | 职责 | 不做什么 |
| --- | --- | --- | --- |
| `cli/` | 进程 | 参数解析、调 core、输出 JSON/表 | 不写业务规则 |
| `api/` | 进程内 | HTTP 协议转换、鉴权、组合根 | 不直连 DB（经 core 仓储） |
| `core/` | 进程内 | Spec、编译、Job、血缘、审批 | 不 import 框架、引擎、UI |
| `agent/` | 进程内 | 规划、诊断、生成提案 | 不执行、不持有进程 |
| `supervisor/` | 常驻 daemon | 起容器、心跳、重启、回收 | 不解释业务语义 |
| `runtime/` | 子进程 | 数据步、评测、导出、蒸馏调用 | 不改跑着的任务配置 |
| `adapters/` | 库 | 引擎命令生成、日志解析、能力声明 | 不 import 引擎内部 |
| `deploy/` | 库 | SSH 通道、目标登记、agent 安装升级 | 不持有训练进程 |

## 5 组件视图（C4-L3）

### 5.1 core 组件

```mermaid
flowchart LR
  subgraph CORE["core/"]
    SPEC["spec/<br/>Pydantic 模型<br/>validate_mapping"]
    COMP["compiler/<br/>Spec → Plan(DAG)"]
    PLAN["planner/<br/>选模型 · 选配方 · 生成建议"]
    JOBS["jobs/<br/>状态机 · 调度 · 并发锁"]
    DS["datasets/<br/>登记 · 指纹 · 版本"]
    LIN["lineage/<br/>run → step → 产物"]
    APPR["approvals/<br/>审批门"]
    REG["registry/<br/>模型与 adapter"]
  end

  CLI["cli/"] --> SPEC
  API["api/"] --> SPEC
  SPEC --> COMP --> JOBS
  PLAN --> COMP
  JOBS --> DS
  JOBS --> LIN
  JOBS --> APPR
  JOBS --> REG
  LIN --> FS[("cache/ · artifacts/")]
```

| 组件 | 已落地 | 关键函数 / 类型 | 依赖 |
| --- | --- | --- | --- |
| `spec/` | ✅ M0 | `Project`、`validate_mapping(raw) -> list[SpecError]`、`load_project(path)` | pydantic |
| `compiler/` | M1 | `compile(project) -> Plan`（步骤 DAG、依赖、缓存键） | spec |
| `planner/` | M1 | `plan(profile, goal) -> Proposal`（模型、配方、理由） | spec、datasets |
| `jobs/` | M2 | `create/transition/watch`、`JobState`、并发锁 | spec、lineage |
| `datasets/` | M1 | `register`、`resolve(version)`、`fingerprint` | 无 |
| `lineage/` | M2 | `record_step`、`trace(artifact)` | 无 |
| `approvals/` | M2 | `request`、`decide`、`list_pending` | 无 |
| `registry/` | M2 | 模型/adapter 能力声明与版本 | adapters |

### 5.2 端口（Protocol）

core 只依赖接口，规划中的实现放 `src/ftflow/infra/`（**规划中，未落地**）、`runtime/`、`adapters/`：

| 端口 | 方法（语义） | 实现（实际路径） |
| --- | --- | --- |
| `SpecLoader` | `load(path) -> Project`、`validate(raw) -> list[SpecError]` | `src/ftflow/core/spec.py` |
| `Compiler` | `compile(project) -> Plan` | `src/ftflow/core/compiler.py` |
| `JobStore` | `create`、`transition(id, to)`、`get`、`list(run)` | `src/ftflow/core/jobs.py`（SQLite `state/jobs.db`） |
| `EventBus` | `publish(event)`、`subscribe(run) -> Iterator` | `src/ftflow/core/jobs.py` 的 `job_events` 表；SSE 已实现：`/api/conversations/{cid}/events`、`/api/projects/{name}/jobs/{job_id}/events`、`/api/projects/{name}/jobs/{job_id}/logs` |
| `ArtifactStore` | `put(bytes) -> hash`、`get(hash) -> Path`、`stat(hash)` | **规划中（未落地）**（目标路径 `src/ftflow/infra/`） |
| `DatasetStore` | `register`、`resolve`、`fingerprint` | `src/ftflow/core/importer.py` 的 `sources.lock` |
| `TargetStore` | `add`、`fingerprint`、`status` | `src/ftflow/deploy/remote.py` |
| `BackendAdapter` | `probe()`、`plan(spec) -> Cmd`、`parse_log(line) -> Metric` | `src/ftflow/adapters/*` |
| `Executor` | `start(job, cmd) -> Handle`、`stop`、`logs` | `src/ftflow/core/runner.py`、`src/ftflow/supervisor/` |
| `ApprovalGate` | `require(action, payload) -> Approval` | 已按场景实现：会话审批（`src/ftflow/core/chat.py` 的 `approvals` 表与 `/api/conversations/{cid}/approvals/{aid}`，已决/并发冲突抛 `EXIT_APPROVAL_DECIDED=32`，从不抛 `EXIT_APPROVAL=6`）、体检修复（`core/doctor.py` + `/api/doctor/fix`）、生命周期确认（`core/lifecycle.py`）与蒸馏预算审批（`runtime/distill.py`）均抛 `FtwError(code=6)`（另 `agent/tools.py`、`agent/collect.py`、`core/generator.py`、`core/drift.py` 与 `api/routes_data.py` 亦在需审批时抛 `code=6`）；自愈暂停由 `supervisor/worker.py` 返回 `EXIT_APPROVAL=6`（决策经 `/heal/decision`） |

约束：接口只出现值对象与 ID，不传 DB 连接、文件句柄、框架对象（AGENTS §3.4）。

### 5.3 模块依赖

| 从 \ 到 | cli | api | core | agent | supervisor | runtime | adapters | infra | deploy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cli | — | — | ✅ | ✅ | — | — | — | — | — |
| api | — | — | ✅ | ✅ | ✅ | — | — | 组合根 | — |
| core | — | — | — | — | — | — | — | ❌ | — |
| agent | — | — | ✅ | — | — | — | — | — | — |
| supervisor | — | — | ✅ | — | — | ✅ | — | 组合根 | — |
| runtime | — | — | ✅ | — | — | — | ✅ | 组合根 | — |
| adapters | — | — | ✅ | — | — | — | — | — | — |
| deploy | — | — | — | — | — | — | — | ✅ | — |

规则：不允许反向 import；`core` 不 import `infra`（`src/ftflow/infra/` 规划中，未落地）；组合根（`src/ftflow/api/app.py`、`src/ftflow/cli/main.py`）是唯一装配点。现行 `scripts/fitness_check.sh` 为零棘轮门禁：原历史遗留（`core → adapters` 及原 `core/overview.py`，现已并入 `core/workspace.py`；原 `deploy/remote.py → ftflow.agent.service`，已迁为 `deploy/remote_agent.py`）均已清零；禁止任何 `core → api/supervisor/runtime/agent/deploy/cli/adapters`、`deploy → supervisor/agent` 依赖及 `core/` 非 `spec.py` 引擎字面量。

## 6 领域模型

### 6.1 类图（UML）

```mermaid
classDiagram
  class Workspace {
    +Path root
    +Config config
    +list_projects() list
  }
  class Project {
    +str name
    +Path path
    +Spec spec
    +str git_head
  }
  class Run {
    +str id
    +int index
    +RunState state
    +str spec_hash
    +str data_hash
  }
  class Job {
    +str id
    +JobKind kind
    +JobState state
    +int attempts
    +datetime started_at
  }
  class Step {
    +str id
    +StepState state
    +str inputs_hash
    +str outputs_hash
  }
  class Dataset {
    +str id
    +str name
  }
  class DatasetVersion {
    +str id
    +int version
    +str hash
    +int rows
  }
  class Artifact {
    +str id
    +str kind
    +str sha256
    +int bytes
  }
  class Experiment {
    +str id
    +str mlflow_run_id
  }
  class Teacher {
    +str provider
    +str model
    +Budget budget
  }
  class Approval {
    +str id
    +str action
    +ApprovalState state
  }
  class Target {
    +str name
    +str host
    +str fingerprint
    +str agent_version
  }

  Workspace "1" --> "*" Project
  Project "1" --> "*" Run
  Run "1" --> "*" Job
  Job "1" --> "*" Step
  Project "1" --> "*" Dataset
  Dataset "1" --> "*" DatasetVersion
  Run "1" --> "*" Artifact
  Run "1" --> "0..1" Experiment
  Project "1" --> "0..1" Teacher
  Project "1" --> "*" Approval
  Run "0..1" --> "1" Target
```

### 6.2 ER 图

```mermaid
erDiagram
  PROJECT ||--o{ RUN : has
  PROJECT ||--o{ DATASET : owns
  PROJECT ||--o{ APPROVAL : requires
  RUN ||--o{ JOB : spawns
  RUN ||--o{ ARTIFACT : produces
  RUN ||--o| EXPERIMENT : logs
  JOB ||--o{ STEP : contains
  DATASET ||--o{ DATASET_VERSION : versions
  RUN }o--o| TARGET : on

  PROJECT {
    text id PK
    text name
    text path
    text spec_hash
  }
  RUN {
    text id PK
    text project_id FK
    int idx
    text state
    text data_hash
  }
  JOB {
    text id PK
    text run_id FK
    text kind
    text state
    int attempts
  }
  STEP {
    text id PK
    text job_id FK
    text name
    text state
    text inputs_hash
  }
  DATASET_VERSION {
    text id PK
    text dataset_id FK
    int version
    text hash
    int rows
  }
  ARTIFACT {
    text id PK
    text run_id FK
    text kind
    text sha256
  }
```

### 6.3 对象职责

| 对象 | 生命周期 | 谁创建 | 边界 |
| --- | --- | --- | --- |
| Workspace | 长期 | `ftflow init` | 一个用户一份；有 `ftflow.yaml` |
| Project | 长期 | `new/plan/import` | 目录即边界；自己 git |
| Run | 一次执行 | `run/sweep/distill` | 训练落 `experiments/exp-<NNN>/`，sweep 落 `experiments/sweeps/<key>/exp-<NNN>/`，不可复用 |
| Job | 一次调度单位 | JobManager | 一个 run 可含数据/训练/评测多个 job |
| Step | 管线节点 | compiler | 可单独重跑，带缓存键 |
| DatasetVersion | 不可变 | 数据构建 | 旧版本只读 |
| Artifact | 不可变 | 训练/导出 | 内容寻址，带 sha256 |
| Approval | 一次性 | 审批门 | 决策留痕，不可改 |

## 7 运行时流程

### 7.1 生成一个工程（入口 A）

```mermaid
sequenceDiagram
  autonumber
  actor U as 工程师
  participant C as cli
  participant S as core.spec
  participant P as core.planner
  participant G as 生成器
  participant V as verify

  U->>C: ftflow new cs-bot --data raw.jsonl --goal "客服问答，中文"
  C->>S: 识别格式 + 合并默认 Spec
  S-->>C: Project（含来源、pipeline 默认步骤）
  C->>P: 画像 + 选模型/配方
  P-->>C: Proposal（理由写入 reports/generation.md）
  C->>G: 渲染 templates/project
  G-->>C: 目录 + project.yaml + launch.sh + 数据脚本
  C->>V: validate + git init + 首个 commit
  V-->>U: OK cs-bot（退出码 0）
```

失败分支：格式无法识别 → 退出码 3，列候选 schema 与置信度，不落半成品；已有同名 → 退出码 2。

### 7.2 数据管线（可单步、可缓存）

```mermaid
sequenceDiagram
  autonumber
  actor U as 工程师
  participant J as core.jobs
  participant K as cache
  participant W as runtime.data
  participant D as datasets
  participant R as reports

  U->>J: ftflow data build cs-bot
  J->>K: 计算步骤缓存键
  alt 全部命中
    K-->>J: 直接复用 dataset 版本
  else 有未命中
    J->>W: inspect → normalize → dedupe → quality_filter → split
    W->>D: 登记新版本（rows / hash / 参数）
    W->>R: data_quality.json
  end
  J-->>U: 版本号 + 质量报告（退出码 0 / 5）
```

规则：每个 step 独立可跑；缓存键 = `sha256(step 配置 + 输入版本哈希 + 工具版本)`；坏行率 > 5% 中止并退出码 5。

### 7.3 训练执行（本机容器 + 后台）

```mermaid
sequenceDiagram
  autonumber
  actor U as 工程师
  participant CLI as ftflow run
  participant JM as core.jobs
  participant SUP as supervisor
  participant CT as 训练容器
  participant AD as adapters
  participant ML as MLflow（规划中，未落地）

  U->>CLI: ftflow run cs-bot --detach
  CLI->>JM: 预检（GPU / 镜像 / 磁盘 / 端口 / 并发）
  JM->>SUP: 建 job，写 state/
  SUP->>CT: podman/docker run（镜像 digest 锁定）
  CT->>AD: 生成 CLI 参数并启动
  AD-->>ML: loss / lr / gpu 指标（现落 train.log 与 vram.json）
  SUP-->>JM: 心跳 + 日志 + 退出码
  JM->>JM: succeeded / failed（人工 retry 才回 queued）
  JM-->>U: run 状态 + 产物登记（退出码 0 / 9）
```

后台语义：`--detach` 后 supervisor 持有容器；关终端 60 s 仍 running（NFR-13）；重启最多 3 次，退避 10/30/60 s（NFR-14）；第 3 次失败即终态。

### 7.4 远程派发

```mermaid
sequenceDiagram
  autonumber
  participant C as 控制面（本机）
  participant T as 目标机
  participant A as ftflow-agent（127.0.0.1）
  participant R as runtime（远端进程）

  C->>T: SSH 连通性探测 + 预检（磁盘、容器、GPU）
  C->>T: scp 同步工程（代码、配方、数据版本）到 ~/.ftflow/runs/<job-id>/
  C->>A: ssh + 远端 python urllib：POST /jobs
  A->>R: 起任务（独立进程组），日志落 state/jobs/<id>.log
  loop 轮询
    C->>A: GET /jobs/<id> 与 GET /jobs/<id>/log
    A-->>C: 状态、日志尾巴
  end
  C->>A: GET /jobs/<id>/manifest
  A-->>C: 相对路径 + sha256 + 大小
  C->>T: scp 拉回产物并校验 sha256（已有不覆盖）
  C->>C: 写本地 JobStore（queued→running→succeeded/failed）
```

约束：控制面只发声明式 Spec，不拼 shell；远端只跑训练运行时，不装控制面；版本不匹配拒绝派发（退出码 18）。平台不持有远端进程（R1）：断线时远端继续跑，联系不上超过 60 秒本地标 `lost`（仍算在跑，不重复启动），重连后用 `ftflow target collect` 补收并落终态；detached 远端任务的字节/行边界增量日志与 VRAM 遥测已通过 `GET /jobs/{id}/telemetry` 实现（ADR-0032）。

### 7.5 离线蒸馏

```mermaid
sequenceDiagram
  autonumber
  participant D as distill 任务
  participant K as 缓存
  participant T as 教师 API
  participant Q as 质量闸门

  D->>K: 查 sample 键（prompt + 参数 + 模型版本）
  alt 未命中
    D->>T: chat.completions（并发 4，429 遵守 Retry-After）
    T-->>D: content + reasoning_content + usage
    D->>K: 写 traces + token 计数
  end
  D->>Q: 可执行验证 + Judge 抽样
  Q-->>D: 通过率 / 预算消耗
  D-->>D: 打包为 chat 数据集版本
```

约束：预算超限即停（退出码 14）；教师失败重试 3 次后标失败（退出码 15）；思考链分 `raw / summary / none` 三态，训练与推理的 thinking 开关必须一致。

## 8 状态机

### 8.1 Job 状态

```mermaid
stateDiagram-v2
  [*] --> queued
  queued --> running: dispatch
  running --> succeeded: exit 0
  running --> failed: exit != 0
  running --> cancelled: stop / sigterm
  running --> lost: remote unreachable (>60s)
  lost --> succeeded: collect exit 0
  lost --> failed: collect exit != 0
  lost --> cancelled: stop
  failed --> queued: 人工 retry（记审计）
  succeeded --> [*]
  cancelled --> [*]
```

规则：`failed` 不是自动重试入口；自动重试只发生在 supervisor 层（≤3 次），且不改 Spec。`lost` 在调度与并发锁语义下仍算「在跑」（不重复启动），重连回收拿到真实退出码后可落终态（`core/jobs.py`）。

### 8.2 Run 状态

```mermaid
stateDiagram-v2
  [*] --> created
  created --> running: 首个 job 启动
  running --> evaluating: 训练 job 成功
  evaluating --> done: 评测完成
  running --> failed: job 失败
  evaluating --> failed: 评测失败
  created --> cancelled: 未启动即取消
  running --> cancelled: 人工停止
  done --> [*]
  failed --> [*]
```

## 9 接口契约

### 9.1 CLI

CLI 是唯一执行面；GUI 与 SDK 都调同一 core。命令表见 PRD §10.4，本文只定约束：

- 所有命令支持 `--json`，输出 `{ok, code, message, hint, data}`；`code` 与进程退出码一致。
- 没有 `--json` 时输出人读表格，退出码不变。
- 任何写操作先算 diff，再落盘；`--dry-run` 输出将改动的文件列表。

### 9.2 HTTP API（v0.1 现行）

`ftflow web` 默认监听 `127.0.0.1:8000`；`--token <token>` 可选，非本机监听（如 `--host 0.0.0.0`）时强制校验 Bearer token。全部路由挂载在 `/api` 前缀下（无 `/v1`）：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 健康检查（含 `auth_required`） |
| GET / POST | `/api/projects` | 工程列表 / 新建（支持 `display_name`） |
| POST | `/api/projects/tutorial` | 一键创建内置教程示例工程 |
| GET / PATCH / DELETE | `/api/projects/{name}` | 工程详情 / 改 `display_name` / 移入回收站 |
| POST | `/api/projects/{name}/clone` | 复制工程配置（不含数据/权重/`.git`） |
| GET / POST | `/api/projects/{name}/disk` · `/api/projects/{name}/checkpoints/clean` | 磁盘占用 / 清理中间 checkpoint |
| GET / POST / DELETE | `/api/trash` · `/api/trash/{trash_id}/restore` · `/api/trash/{trash_id}` | 回收站列表 / 恢复 / 彻底清理 |
| GET / PUT / POST | `/api/settings` · `/api/settings/test` | 工作区设置脱敏视图 / 更新 / 连通性探测 |
| GET / POST | `/api/doctor` · `/api/doctor/fix` | 环境体检（含 `running_jobs_count`）/ 确认修复 |
| GET / POST / DELETE | `/api/targets` · `/api/targets/{alias}` | 远端 SSH 目标登记、列表与删除 |
| POST / GET | `/api/targets/{alias}/test` · `/status` · `/deploy` | 远端连通测试 / agent 状态 / 部署 |
| POST | `/api/projects/{name}/runs` | 创建训练任务 |
| GET | `/api/projects/{name}/jobs` · `/jobs/{job_id}` | 任务列表与详情 |
| GET | `/api/projects/{name}/jobs/{job_id}/events` · `/logs` | SSE 任务事件流 / 日志流 |
| POST | `/api/projects/{name}/jobs/{job_id}/stop` · `/heal/decision` | 停止 / 自愈审批决策 |
| GET / POST | `/api/projects/{name}/recommend` · `/recommend/apply` | 选型推荐与应用 |
| GET / POST | `/api/projects/{name}/files` · `/files/{path}` | 工程文件浏览与校验保存 |
| GET / POST | `/api/projects/{name}/drift` · `/drift/resolve` | 模板漂移检查与处理 |
| POST | `/api/projects/{name}/regenerate` · `/regenerate/resolve` | 重新生成与冲突处理 |
| POST / GET | `/api/projects/{name}/playground/start` · `/status` · `/compare` · `/stop` | 在线试聊服务启停、状态与基座/微调对比 |
| POST | `/api/projects/{name}/data/upload` · `/data/import` | 数据上传与导入 |
| POST / GET | `/api/projects/{name}/plans` · `/plans/{plan_id}` · `/plans/{plan_id}/confirm` | 数据方案生成、查询与确认 |
| POST / GET | `/api/projects/{name}/datasets/searches` · `/searches/{search_id}` · `/selections` | 公开数据集检索、详情与选择 |
| POST / GET | `/api/projects/{name}/datasets/collect` · `/splits` · `/versions` | 数据采集、切分与版本 |
| GET / POST | `/api/projects/{name}/reports` · `/audits` | 报告与重叠审计 |
| GET / POST | `/api/projects/{name}/distill` · `/distill/plan` · `/distill/run` · `/distill/traces` | 蒸馏状态、预算预估、合成与追踪 |
| POST | `/api/projects/{name}/eval` · `/deploy` | 评测 / 远端部署 |
| POST / GET | `/api/conversations` · `/conversations/{cid}` | 会话创建、列表与详情 |
| POST | `/api/conversations/{cid}/messages` | 发送消息 |
| POST | `/api/conversations/{cid}/approvals/{aid}` | 会话审批决策（留痕） |
| GET | `/api/conversations/{cid}/events` | SSE 会话事件流 |

### 9.3 事件

| 事件 | 触发 | 载荷（最小） |
| --- | --- | --- |
| `run.queued` | 建 run | run_id, spec_hash |
| `run.started` | 首个 job 启动 | run_id, target |
| `step.started` | 步骤开始 | run_id, step, inputs_hash |
| `step.finished` | 步骤结束 | step, status, outputs_hash, ms |
| `run.progress` | 训练阶段（限频 5 s） | step, epoch/step, loss |
| `run.succeeded` / `run.failed` | 终态 | run_id, exit_code |
| `run.cancelled` | 人工停止 | run_id, reason |
| `approval.requested` / `.decided` | 审批门 | approval_id, action |
| `artifact.added` | 产物落盘 | run_id, kind, sha256 |
| `deploy.started` / `.finished` | 远端安装 | target, agent_version |
| `distill.progress` | 合成批次 | done, total, usd |

事件按 `(run_id, seq)` 单调递增，落表后推 SSE；断线按 `cursor` 补发（NFR-17）。

### 9.4 错误模型

唯一事实源见 [ADR-0021](../adr/0021-unified-error-codes-and-exec-events.md) 与 `src/ftflow/core/errors.py`（全部 21 个退出码具名常量 `EXIT_*` 与 `ALL_EXIT_CODES`）。

HTTP 错误统一采用 Problem Details（RFC 9457）：必填 `type`、`title`、`status`、`detail`、`instance`，按需附 `hint`、`checks`、`errors`；**`code` 扩展字段规则**：凡由领域异常 `FtwError` 转换出的 Problem Details 响应一律附带整数扩展字段 `"code": exc.code`（与 CLI `--json` 信封 `code` 严格一致），纯 HTTP 协议错（如 401 未授权、404 路由不存在、Pydantic 422 请求体校验失败）省略 `code`，不伪造退出码。

领域特例仅保留三处（详见 ADR-0021 §1）：① `IdempotencyConflictError`（虽沿码 2）在 HTTP 边界固定映射 `409 + urn:ftflow:error:conflict`；② 码 10 在 `POST /api/projects/{name}/deploy` 返回 `422 + checks[]`，远端磁盘/环境预检不足返回 `507`；③ 码 18 的主机指纹错按前缀细分 `urn:ftflow:error:host-key-unconfirmed` 与 `urn:ftflow:error:host-key-mismatch`。

| 退出码 | 常量名 | 含义 | 统一 HTTP | Problem `type` URN | 备注 |
| --- | --- | --- | --- | --- | --- |
| 0 | `EXIT_OK` | 成功 | 200 / 201 / 202 | — | — |
| 2 | `EXIT_CONFIG` | 配置或 Spec 校验错误 | 422 | `urn:ftflow:error:validation` | `IdempotencyConflictError` 特例走 409 |
| 3 | `EXIT_PARSE` | 数据/审计解析失败 | 422 | `urn:ftflow:error:validation` | — |
| 4 | `EXIT_SOURCE` | 数据/模型来源不可达 | 502 | `urn:ftflow:error:upstream` | — |
| 5 | `EXIT_QUALITY_GATE` | 数据质量门未过 | ~~409~~ → 422（2026-12-03，ADR-0021） | `urn:ftflow:error:validation` | 统一收口 422 |
| 6 | `EXIT_APPROVAL` | 需要人工审批（R4） | ~~403~~ → 409（2026-12-03，ADR-0021） | `urn:ftflow:error:approval-required` | 有卡片时附 `approval_id` |
| 7 | `EXIT_RECOVERY` | 恢复/续训兼容性错误 | 409 | `urn:ftflow:error:conflict` | — |
| 8 | `EXIT_EXPORT` | 导出失败 | ~~500~~ → 409 / 422（2026-12-03，ADR-0021） | `urn:ftflow:error:conflict` | 目标目录非空等属客户端冲突 |
| 9 | `EXIT_RUNTIME`（别名 `EXIT_INTERNAL`） | 内部/运行失败（含 OOM） | 500 | `urn:ftflow:error:internal` | 仅限未预期故障或运行时崩溃 |
| 10 | `EXIT_PREFLIGHT` | 起跑/部署预检不过 | ~~412~~ → 422（远端空间不足 507，2026-12-03，ADR-0021） | `urn:ftflow:error:validation` | 附 `checks[]` 字段级清单 |
| 11 | `EXIT_LEAK` | 评测集泄漏/缺分片（R2） | 409 | `urn:ftflow:error:conflict` | fail-closed 阻断 |
| 12 | `EXIT_VERIFY` | 生成物契约 G1–G6 破坏 | 422 | `urn:ftflow:error:validation` | — |
| 13 | `EXIT_REMOTE_UNREACHABLE` | 远端主机不可达 | ~~504~~ → 502（2026-12-03，ADR-0021） | `urn:ftflow:error:upstream` | 统一收口 502 |
| 14 | `EXIT_BUDGET` | 蒸馏预算超限 | ~~402~~ → 422（2026-12-03，ADR-0021） | `urn:ftflow:error:validation` | 避免 402 非标语义 |
| 15 | `EXIT_TEACHER` | 教师 API 调用失败 | 502 | `urn:ftflow:error:upstream` | — |
| 16 | `EXIT_CONTAINER`（别名 `EXIT_NO_RUNTIME`） | 容器运行时不可用 | 503 | `urn:ftflow:error:service-unavailable` | 临时基础设施不可用 |
| 17 | `EXIT_CONCURRENT` | 同工程/GPU 并发冲突（R6） | 409 | `urn:ftflow:error:conflict` | 含 `lost` 未回收任务 |
| 18 | `EXIT_FINGERPRINT`（别名 `EXIT_REMOTE_VERIFY`） | 指纹/版本不符 | 502 | `urn:ftflow:error:upstream`（指纹细分专用 URN） | `unconfirmed` 可重试，`mismatch` 硬拒 |
| 30 | `EXIT_CONVERSATION_NOT_FOUND` | 会话或审批不存在 | 404 | `urn:ftflow:error:conversation-not-found` | 仅会话域 |
| 31 | `EXIT_INVALID_STATE` | 会话状态不允许该动作 | 409 | `urn:ftflow:error:invalid-state` | 仅会话域 |
| 32 | `EXIT_APPROVAL_DECIDED` | 审批已决策或已过期 | 409 | `urn:ftflow:error:approval-decided` | 仅会话域 |

## 10 存储

### 10.1 文件布局

```text
<workspace>/
  ftflow.yaml            # 执行目标、缓存上限、GPU 策略
  projects/<name>/       # 每个工程一个 git 仓库（见 §6.7 of AGENTS）
  cache/<kind>/<hash>/   # 内容寻址：数据集、中间产物、蒸馏 trace
  registry/              # 模型与 adapter 登记（json）
  runs/<run_id>/         # 规划中（未落地）：平台侧索引、spec 快照、事件游标
  state/                 # supervisor：pid、心跳、重启计数、容器 ID、jobs.db、chat.db
  targets/<name>/        # ssh 配置、主机指纹、agent 版本与状态
  images/                # 镜像引用与 digest
  mlruns/                # 规划中（未落地）：MLflow file store
  ftflow.db              # 规划中（未落地）：目标统一 SQLite 索引（现行已拆为 state/jobs.db 与 state/chat.db）
```

### 10.2 SQLite 表

**已落地（现行实现）**：

| 数据库 | 表 | 说明 |
| --- | --- | --- |
| `state/jobs.db`（`core/jobs.py`） | `jobs`、`job_events`、`idempotency`、`pipelines` | 任务状态机（含 `lost`）、事件流、幂等键与持久化流水线 |
| `state/chat.db`（`core/chat.py`） | `conversations`、`messages`、`approvals`、`chat_events` | 会话状态、消息、审批记录与 SSE 审计事件日志 |

**目标 Schema（11 张表 `ftflow.db`）— 规划中（未落地）**：

| 表 | 关键列 | 说明 |
| --- | --- | --- |
| `projects` | id, name, path, spec_hash | 工程索引（规划中，未落地） |
| `runs` | id, project_id, idx, state, data_hash | 每次执行（规划中，未落地） |
| `jobs` | id, run_id, kind, state, attempts | 目标统一表（现行见 `state/jobs.db`） |
| `steps` | id, job_id, name, state, inputs_hash | 管线节点（规划中，未落地） |
| `datasets` / `dataset_versions` | id, project_id, name / version, hash, rows | 不可变版本（现行以 `datasets/processed/vNNN/dataset.yaml` 与 `sources.lock` 为准） |
| `artifacts` | id, run_id, kind, sha256, bytes | 产物登记（规划中，未落地） |
| `experiments` | id, run_id, mlflow_run_id | MLflow 映射（规划中，未落地） |
| `approvals` | id, project_id, action, state, decided_at | 目标统一表（现行会话审批见 `state/chat.db`） |
| `targets` | id, name, host, fingerprint, agent_version | 远程目标（现行由 `deploy/remote.py` 文件登记） |
| `events` | id, run_id, seq, type, payload | 目标统一表（现行见 `job_events` / `chat_events`） |
| `cache_entries` | key, kind, path, bytes, last_hit_at | 缓存索引与 LRU 淘汰（规划中，未落地） |

事务边界：一次状态迁移 + 一条事件同事务写；跨表不写长事务。

### 10.3 缓存键与淘汰

- 键：`sha256(kind + step 配置 + 输入版本哈希 + 工具/镜像版本)`。
- 命中：直接用已登记路径，不重算；命中需 10 s 内返回（NFR-04）。
- 淘汰（**规划中，未落地**）：按 `last_hit_at` LRU，保留每个数据集最近 3 个版本；删除只删 cache 目录，不删工程内产物。

## 11 部署视图

```mermaid
flowchart LR
  subgraph DEV["本机 macOS · M4 24 GB"]
    W["ftflow web<br/>127.0.0.1:8000"]
    H["host 冒烟<br/>MPS · ≤1B"]
  end
  subgraph TRAIN["训练机 · Linux + NVIDIA"]
    S["supervisor + Podman"]
    C["训练容器<br/>镜像 digest 锁定"]
  end
  subgraph FAR["远端 · Linux"]
    A["ftflow-agent<br/>systemd --user"]
    RC["训练容器"]
  end

  W -->|Podman API| S
  S --> C
  W -->|SSH| A
  A --> RC
  W --> H
```

| 环境 | 跑什么 | 不跑什么 | 验证方式 |
| --- | --- | --- | --- |
| 本机 macOS | CLI、GUI、单测、数据步、≤1B MPS 冒烟 | 正式训练、显存结论 | `uv run pytest`；冒烟日志 |
| 训练机 | 容器训练、评测 | 控制面（除非同机） | 镜像 digest + 命令凭证 |
| 远端 | 训练运行时 + agent | GUI、数据库 | 部署指纹 + 事件回传 |

## 12 安全与信任边界

| 边界 | 威胁 | 控制 |
| --- | --- | --- |
| 浏览器 → API | 本机其他进程调用 | 只绑 `127.0.0.1`；Bearer token；CORS 关闭 |
| CLI → 远端 | 中间人 / 错误主机 | 平台自管 `~/.ftflow/known_hosts`：首次展示指纹要人工确认，确认后只认已钉指纹，变了退 18（ADR-0009）；不提供 `--insecure` |
| 教师 API | key 泄漏 | 只从 env / keyring 读；日志脱敏（`sk-`、Bearer） |
| 数据集 | 路径穿越 / 超大文件 | 路径白名单；单文件上限；流式读 |
| 容器 | 宿主逃逸 | rootless Podman；只挂载工程、缓存、模型目录；远端容器只挂远端运行目录，镜像在目标机上构建并核对 digest |
| Agent | 越权执行 | 只调结构化工具；写操作三档；审批门（R4） |
| 远端 agent | 越权执行 / 拉回任意文件 | 只绑 `127.0.0.1`、经 ssh 调；产物清单只认工作目录内的相对路径，越出即丢弃 |

## 13 可观测性

| 面 | 内容 | 落点 |
| --- | --- | --- |
| 日志 | 结构化 JSON：`ts`、`level`、`run_id`、`step`、`event`、`correlation_id` | `runs/<id>/logs/*.jsonl`（**规划中，未落地**；现行落 `state/jobs/<id>.log` / `experiments/exp-<NNN>/train.log`） |
| 事件 | §9.3 全部事件 | `job_events` / `chat_events` 表 + SSE（统一 `events` 表规划中，未落地） |
| 指标 | loss/lr/gpu/吞吐 | MLflow + `metrics.csv`（**均规划中，未落地**；现行解析引擎日志并采样 `vram.json`） |
| 血缘 | run → step → 输入哈希 → 产物 | `lineage` 表（**规划中，未落地**） |
| 命令凭证 | 完整命令 + 版本 + git head | `experiments/exp-<NNN>/cmd.json`（及不可变快照 `cmd-attempt-N.json`） |

## 14 性能与容量

| 项 | 目标 | 手段 |
| --- | --- | --- |
| 10 万行 / 1 GB inspect | < 10 s | DuckDB 直接扫文件，不载入内存（**DuckDB 规划中，未落地**） |
| 1 GB build | < 5 min | 流式管道 + 单遍多指标 |
| > 2 GB 输入 | 峰值内存 < 2 GB | 分块 + 溢写 |
| 0.5B 本地冒烟（macOS MPS） | 仅跑 LoRA（**禁 QLoRA / 无 bitsandbytes**），MPS 峰值按统一内存预算控制 | `cutoff_len` 受控；QLoRA 4-bit 仅 Linux + NVIDIA 验证（AGENTS §5.3 #6） |
| 事件延迟 | < 2 s | 落表即推 |
| 并发 | 同工程 1 个 run；GPU 串行 | 并发锁 + GPU 锁表（R6） |

容量估算：单 workspace 数百工程；单 run 事件 ~10³；缓存按 LRU 控制在上限内（默认 50 GB，**LRU 淘汰规划中，未落地**）。

## 15 里程碑映射

| 里程碑 | 新增组件（实际路径） | 出口判据 | 状态 |
| --- | --- | --- | --- |
| M0 | `src/ftflow/cli/`、`src/ftflow/core/{spec,workspace}.py` | `new` 出目录；validate 全绿 | 已达成 |
| M1 | `src/ftflow/core/{compiler,generator,export}.py`、`templates/project/build_data.py.tpl` | 导出工程在干净 venv 跑通 | 已达成（`ftflow export` + `verify --standalone` 实跑数据构建） |
| M2 | `src/ftflow/core/{jobs,runner,locks}.py`、`src/ftflow/supervisor/`、容器执行、`src/ftflow/adapters/llamafactory.py` | 0.5B 10 步；`--detach` 断终端不中断；重启 3 次生效 | 部分：本机 MPS 10 步与「重启 3 次」有测试与代码支撑，真实训练机未跑 |
| M3 | `templates/project/{eval.py.tpl,serve/app.py.tpl}`、`src/ftflow/core/{audit,report}.py` | 基座对比报告；`/health` 200 | 已达成（代码路径成立，真实模型前向待训练机复验） |
| M4 | `src/ftflow/core/{importer,sweep}.py`、`templates/project/train/` | 导入脚本可跑；2×1 对比报告 | 已达成（`import --from` 包装 + sweep 对比表） |
| M5 | `src/ftflow/deploy/{remote,dispatch}.py`、`ftflow-agent` | 远端装好 agent 并跑完一次训练 | 已达成（2026-11-17 复核；ADR-0032/0033 补齐）：目标登记、探测、agent 安装自启与原子升级、代码指纹升级、任务派发与产物回收、主机指纹钉死、断线心跳（last_contact/lost/collect）、Podman/Docker 双引擎容器派发与无嵌套容器托管隔离 venv、detached 远端实时增量遥测（`/jobs/{id}/telemetry`）、真实训练镜像（CPU+GPU）与真实远端机（gpu198）真训练全链路验通（GPU 容器训练 0.633 s/步） |
| M6 | `src/ftflow/runtime/distill.py`、`templates/project/distill/` | 20 条合成 + 入训冒烟；成本报告可查 | 已达成（2026-11-17 复核）：引擎、缓存续跑、质量闸门、打包已实现并有测试；真实教师 API 已验（MiniMax-M3.1-Flash 经 Anthropic 兼容网关：plan 真实定价 → run 2 样本 HTTP 200 / 通过率 1.0 / $0.0005 → status → build v002 落数据集；单价取自官方定价页并写入 teacher.yaml pricing 段） |
| M7 | `web/`、`src/ftflow/api/app.py` | 主路径全在页面点通，e2e 通过 | 已达成（2026-11-17 浏览器真机点验）：控制面读写 API（分页 + Problem Details + 令牌守卫）、写操作（构建/起训/审批，11d）、SSE 日志与对话视图均渲染真实数据；点验抓出并修复审批卡状态显示 bug（恢复历史会话把已批准卡渲染成「待决策」——详情接口补 approvals 状态表，前端据此渲染） |

## 16 未决与 ADR 候选

M1 开工前的三项已裁决并落 ADR；其余按表中时点冻结。

| ID | 待决 | 影响 | 状态 / 冻结时点 |
| --- | --- | --- | --- |
| [ADR-0001](../adr/0001-monolith-subprocess.md) | 模块化单体与子进程边界（D1） | 全局 | 已接受 2026-11-03 |
| [ADR-0002](../adr/0002-container-boundary.md) | 容器为训练边界 + GPU 用 CDI（D4 / Q1） | 执行 | 已接受 2026-11-03 |
| [ADR-0003](../adr/0003-artifact-contract.md) | 生成物契约 G1–G6 与 `verify --standalone`（D9 / §3.6） | 交付 | 已接受 2026-11-03（G6 见 ADR-0004） |
| [ADR-0004](../adr/0004-agent-platform-side.md) | Agent 在平台侧，生成工程只运行与训练 | 生成物 | 已接受 2026-11-04 |
| [ADR-0005](../adr/0005-remote-dispatch-protocol.md) | 远端派发协议：agent 起任务，平台只发指令与回收 | 远程 | 已接受 2026-11-05 |
| ADR-0006 | 事件表 + SSE（D6） | GUI 实时性 | 已被 ADR-0014/0019 落地覆盖 |
| ADR-0007 | 元数据 SQLite → PostgreSQL 的切换条件（D7） | 服务化 | 规划中（未落地） |
| ADR-0008 | MLflow file store 作为唯一实验记录（D8） | 评测/交付 | 规划中（未落地） |
| [ADR-0009](../adr/0009-host-key-pinning.md) | 主机指纹钉死：平台自管 known_hosts，首次连接人工确认 | 远程 | 已接受 2026-11-05 |
| [ADR-0010](../adr/0010-agent-code-fingerprint.md) | agent 代码指纹：版本号不变也发现代码漂移 | 远程 | 已接受 2026-11-06 |
| [ADR-0011](../adr/0011-remote-container-dispatch.md) | 远端容器派发：镜像在目标机上构建、digest 跨机钉死 | 远程 | 已接受 2026-11-06 |
| [ADR-0012](../adr/0012-gpu-device-bind-fallback.md) | CDI 用不了时退回显式设备绑定 | 远程 | 已接受 2026-11-06 |
| [ADR-0013](../adr/0013-train-image-and-cpu-remote-training.md) | 真实训练镜像与远端 CPU 训练 | 远程 | 已接受 2026-11-06 |
| [ADR-0014](../adr/0014-chat-session-store-and-sse.md) ~ [ADR-0023](../adr/0023-model-weight-export-and-env-doctor.md) | 会话存储/SSE、任务简报、planner LLM、编辑回路、数据切分、信号流、远端漂移、错误码、新手引导、权重导出与体检；索引见 [`docs/adr/`](../adr/) | 全局 | 已落地 |
| [ADR-0024](../adr/0024-m1a-runtime-and-ui-hardening.md) | M1-A 运行时与 UI 关键断点清零（架构硬化） | 全局 | 已落地 |
| [ADR-0025](../adr/0025-m1b-onboarding-settings-doctor-lifecycle.md) | M1-B 新手引导、设置中心、环境体检与项目生命周期底座 | 入门/运维 | 已落地 |
| [ADR-0026](../adr/0026-m1c-data-workbench-and-visual-selector.md) | M1-C 数据工作台、Excel 多 Sheet 导入与可视化选型配置 | 数据/选型 | 已落地 |
| [ADR-0027](../adr/0027-m1d-persistent-pipeline-and-recovery.md) | M1-D 持久化一键流水线、实时监控曲线与崩溃自愈闭环 | 运行/监控 | 已落地 |
| [ADR-0028](../adr/0028-m1e-eval-compare-and-export.md) | M1-E 评测对比与 LLM Judge、流式双路试聊及模型导出/独立工程验收 | 评测/导出 | 已落地 |
| [ADR-0029](../adr/0029-m2a-two-stage-distill-and-budget.md) | M2-A 两阶段 AI 合成数据/蒸馏工作台与币种、定价、Judge 预算修复 | 蒸馏 | 已落地 |
| [ADR-0030](../adr/0030-m2b-dual-source-hub-and-datasets.md) | M2-B 双源模型进度下载与可扩展公开数据集工作台 | 生态/数据 | 已落地 |
| [ADR-0031](../adr/0031-m2c-chat-assistant-and-cards.md) | M2-C 对话助手闭环、硬件选型/远端部署绑定、嵌入卡片与延迟深链 | 对话/UI | 已落地 |
| [ADR-0032](../adr/0032-m3a-cloud-targets-and-telemetry.md) | M3-A 自租云卡接入向导、一次性公钥引导、原子升级与 detached 实时遥测 | 远程/遥测 | 已落地 |
| [ADR-0033](../adr/0033-m3b-dynamic-runtime-engines.md) | M3-B 双容器引擎抽象、动态 CUDA 选型与无嵌套容器托管隔离 venv 执行方案 | 执行/容器 | 已落地 |
| Q1 | ~~Podman GPU 映射用 CDI 还是 `--device`~~ → CDI（ADR-0002） | 训练机兼容 | 已裁决 2026-11-03 |
| Q2 | 容器内写 MLflow 用挂载还是 sidecar | 指标落盘 | 规划中（随 ADR-0008） |
| Q3 | ~~远端 agent 升级的原子性~~ → 原子替换与回滚（ADR-0032） | 远程可用性 | 已落地 |
| Q4 | ~~GUI 实时日志用 SSE 还是 WebSocket~~ → SSE（ADR-0014/0019） | 前端实现 | 已落地 |
| Q5 | 缓存淘汰参数（默认 50 GB / 每数据集 3 版） | 磁盘水位 | 规划中（未落地） |
