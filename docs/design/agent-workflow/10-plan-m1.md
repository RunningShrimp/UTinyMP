# 10-plan-m1.md · M1 对话闭环任务拆解计划

> 日期：2026-11-12｜负责人：rs｜上游：`docs/design/agent-workflow/`（00~09 稿）、D3 已确认（06-product §5）｜状态：~~计划稿 · 待评审（未开工）~~ → 11e 已验收（2026-11-13）
> 范围 = 11e 对话壳最小闭环：对话描述 → 澄清/简报 → 生成 → 部署 → 监控回填。11a 选型器、11b 数据阶段、11c 修改回路、11d 监控增强见 §5 backlog。
> 引用映射：本计划「参考」行中的 architecture.md=[07-architecture.md](07-architecture.md)、00-overview §4/§6=[00-overview.md](00-overview.md)、01-conversation=[01-conversation.md](01-conversation.md)、08-m1-scope=[08-m1-scope.md](08-m1-scope.md)、09-contracts=[09-contracts.md](09-contracts.md)。
> REQ 编号：`G-CHAT-001~006` 沿用 01-conversation §7；本计划新增 `REQ-M1-001~009`（定义见 §0，全文唯一）。G-CHAT-004（data.apply 审计不变式）依赖数据工具，**移至 11b 验收**，M1 不覆盖。

## 0 REQ-M1 定义（本计划新增，供任务与出口判据引用）

| ID | 定义（判据均可观察） |
| --- | --- |
| REQ-M1-001 | 会话状态只经 `ChatManager` 迁移；非法迁移抛错且库不变；每次迁移追加一行审计 |
| REQ-M1-002 | `state/chat.db`（SQLite WAL）**四表** conversations/messages/approvals/chat_events；`messages.seq` 会话内自增；SSE 游标=`chat_events.seq`，支持按游标查询补发 |
| REQ-M1-003 | `ChatBackend` Protocol（签名见 08 §3）+ RuleChatBackend（无 LLM key 全流程可用，D4）+ LLMChatBackend 占位（分界口径：未配置 provider 段 → 不构造 LlmBackend 直接用 rule，不报错；已配置但调用失败 → 后端内降级 fallback 并标注；显式 `--backend llm` 而配置缺失 → 明确错误码，不 panic） |
| REQ-M1-004 | 澄清由必填五项驱动（数据位置与形态/验收判据/基座模型/约束/非目标；约束与非目标可「跳过」落显式默认，08 R6）；一次 ≤3 问；槽位回填先复述确认；连续两轮未闭合转人工 |
| REQ-M1-005 | 工具参数一律 Pydantic schema 校验，档位 L1/L2/L3 标注；L3 动作无 approved 审批记录不执行（`project.create` 除外——08 R1 归 L2）；仓库无新增 `shell=True` |
| REQ-M1-006 | CLI `ftflow chat`（REPL，`/approve`、`/state`）与 `chat send` 非交互；输出 `{ok,code,message,data}` 信封支持 `--json`；cli 不 import fastapi |
| REQ-M1-007 | ChatView 四件（消息流/简报卡片/审批卡片/输入框）纯展示，业务判定在 api/core；审批走 POST approvals；`tsc --noEmit` 0 error |
| REQ-M1-008 | train.deploy 经既有 `runner.describe_train` + `supervisor.service.start_detached` / `deploy/dispatch`（执行器经 api/cli 组合根注入，planner 不 import supervisor）；命令凭证落盘；Job 终态回填 train_report 消息（关键数字 + refs 证据路径） |
| REQ-M1-009 | 契约冻结：五条路由、四个 SSE 事件名、消息 `content_json` 形状、`task.brief` schema 入快照基线；变更走 ADR |

## 1 批次 0：前置（不写业务代码）

- **T-M1-01 定稿 ADR-0014 会话域**。新建 `docs/adr/0014-chat-session-store-and-sse.md`。依赖：无。REQ：REQ-M1-001/002。验收：首行 `REQ:`、状态「已接受」；决策写明 chat.db 独立于 jobs.db（开放问题 #2 关闭）、**四表**含 chat_events（07 稿修订 #1）、双轨存储裁决（00-overview §4.1）、SSE 游标=`chat_events.seq`（09 稿修订 #2）、SSE 而非 WebSocket 的理由（01-conversation §5）、planner 不直连 supervisor 的注入口径（REQ-M1-008）。参考：07 §6/§7、09 §1。档位 S。
- **T-M1-02 定稿 ADR-0015 Spec 扩展**。新建 `docs/adr/0015-spec-task-brief-extension.md`。依赖：T-M1-01。REQ：G-CHAT-003。验收：含 `task.brief` 四字段定义、~~DSL 小版本号~~ → apiVersion 恒为 `ftflow/v1`，扩展只走可选段 + 快照，不升版本（2026-11-15，原因：`core/spec.py` 的 apiVersion 为 `Literal["ftflow/v1"]`，全仓无 DSL 版本字段与迁移函数）、旧 YAML 缺省合法（无迁移函数）的说明、schema 快照更新计划；写明 M1 同时写 `metadata.goal`/`model.id` 保持旧字段兼容（08 R2'）。参考：00-overview §4.5、01-conversation §3.3、08 §0。档位 S。
- **T-M1-03 定稿 ADR-0016 planner LLM provider**。新建 `docs/adr/0016-planner-llm-provider.md`。依赖：无。REQ：REQ-M1-003。验收：决策取「rule 先行 + ChatBackend Protocol 双模式（签名以 08 §3 为准）」，**写明 provider 复用 `DistillSpec.teacher` 口径（不另设 chat.provider 段）**、未配置/调用失败/显式指定三条件的行为分界（08 §3）、llm 占位的错误码、M1 不引新依赖（§5.1 #5）、CodeChangeProposer 接入点留待 11c（开放问题 #13）。参考：06-product D4、00-overview §8 #1、08 §3。档位 S。
- **T-M1-04 拆模块 spec**。新建 `docs/spec/modules/11-chat.md`（只写目标/范围/接口/验收，§6.4），修改 `docs/spec/modules/README.md`（索引表加 11 行 + mermaid 图加节点）。依赖：T-M1-01~03。REQ：REQ-M1-009。验收：README 索引行指向 11-chat.md；11-chat.md 含 G-CHAT/REQ-M1 与批次映射表，并标注 M1=11e 提前、11a–d 后续。参考：00-overview §6、modules/README「怎么用」。档位 S。
- **T-M1-05 契约冻结点评审**。修改 `docs/design/agent-workflow/00-overview.md`（状态行改「已评审 2026-11-12」）+ `docs/spec/modules/11-chat.md` 增「冻结契约」小节，清单七项：①五条路由；②四个 SSE 事件名；③消息 `content_json` 形状（09 §2）；④审批 payload 六种 kind（09 §3）；⑤SSE 帧格式与 Last-Event-ID 补发语义（09 §6）；⑥**chat.db 四表 DDL（09 §1）**；⑦**会话域错误码 30/31/32 + 专用 URN（09 §7）**。评审由换上下文只读 agent 执行，输出 PASS/FAIL（§6.6 #2）。依赖：T-M1-04。REQ：REQ-M1-009。验收：00-overview 状态行更新；评审 PASS 记录落 11-chat.md。参考：09-contracts 全文。档位 S。

**批次 0 出口判据**：`ls docs/adr/001[456]-*.md` 三文件存在且状态已接受；`grep -c "11-chat" docs/spec/modules/README.md` ≥ 2；冻结契约清单在 11-chat.md 可读；评审结论 PASS。

## 2 M1 任务列表（批次 1~6，T-M1-06 起；批内按编号顺序执行，同批依赖均指向批内更早条目）

### 批次 1 契约与骨架

- **T-M1-06 Spec 扩展 task.brief**。修改 `src/ftflow/core/spec.py`（按 task 段归属）、`web/src/lib/api.ts` 前端类型同步、新增 `tests/test_spec_task_brief.py`（**内含 schema 快照断言：`Project.model_json_schema()` 输出与 ADR-0015 基线对照**，仓库现无快照机制，由本测试首次建立）。依赖：T-M1-02。REQ：G-CHAT-003。验收：①含 `/task/brief` 的 YAML `validate_mapping` 错误数 0（测试 `test_g_chat_003_brief_validate_zero_errors`）；②缺 brief 的旧 YAML 加载成功（迁移测试）；③schema 快照 diff 与 ADR-0015 一致。参考：00-overview §4.5、08 §0 R2'、09 §3 brief payload。档位 M。
- **T-M1-07 core/chat.py 契约骨架**。新建 `src/ftflow/core/chat.py`（`ConversationState` 枚举 + 合法迁移表 + 事件名常量 + 消息/审批 Pydantic 模型，载荷只放值类型与 ID；迁移表对齐 09 §8）、新增 `tests/test_chat_contract.py`。依赖：T-M1-05。REQ：REQ-M1-001。验收：非法迁移（如 drafting→running）被拒的单测通过（`test_req_m1_001_invalid_transition_rejected`）；`grep -rn "fastapi\|sqlalchemy" src/ftflow/core/chat.py` 为空。参考：01-conversation §2.1、09 §8。档位 S。

### 批次 2 会话域

- **T-M1-08 ChatManager 与 chat.db**。扩展 `src/ftflow/core/chat.py`（create/append/transition/approvals/按 chat_events.seq 游标查询；条件 UPDATE + rowcount 范式照抄 `core/jobs.py`；DDL 按 09 §1 四表）、修改 `src/ftflow/core/workspace.py`（state/ 初始化含 chat.db）、新增 `tests/test_chat_store.py`。依赖：T-M1-07。REQ：REQ-M1-001/002。验收：①合法路径迁移各 +1 审计行；②两线程并发 append 各 N 条 seq 无重复（WAL）；③`uv run pytest tests/test_chat_store.py -q` 退出码 0。参考：01-conversation §2.2、09 §1。档位 M。
- **T-M1-09 ChatBackend Protocol + rule/llm**。**新建** `src/ftflow/agent/planner.py`（Protocol、RuleChatBackend 剧本、LLMChatBackend 占位；签名照 08 §3）**+ 新增 `tests/test_chat_backends.py`**。依赖：T-M1-03、T-M1-07。REQ：REQ-M1-003。验收：无 key 环境下 RuleChatBackend 澄清剧本路径单测通过；三条件分界各一测——未配置 provider 不构造 LlmBackend（走 rule）、已配置但调用失败降级 fallback 且 reply 标注（`test_req_m1_003_llm_fallback_on_error`）、显式 `--backend llm` 配置缺失报明确错误码（`test_req_m1_003_llm_backend_unconfigured_error`）。参考：08 §2/§3、ADR-0016。档位 S。

### 批次 3 planner + 工具

- **T-M1-10 工具注册表 + L1 只读子集**。新建 `src/ftflow/agent/tools.py`（注册表 + Pydantic 参数 schema + 档位标注；schema 按 09 §4 M1 行），接线 `task.analyze`（读 `reports/profile.json` 与 projects 摘要）、`spec.validate`（`core/spec.validate_mapping`）、`job.status`/`job.logs`（`core/jobs.py`/`core/logs.py`）、`train.diagnose` 只读评估部分（复用 `supervisor/recovery.py` 的评估逻辑，不写参数）；新增 `tests/test_agent_tools_chat.py`。依赖：T-M1-09。REQ：REQ-M1-005。验收：①非法参数返回字段级错误；②档位单测：L3 工具无 approval 记录被注册表拒绝（`test_req_m1_005_l3_without_approval_rejected`）；③`grep -rn "shell=True" src/ftflow/` 命中集合与改前一致。参考：00-overview §4.2/§4.6、09 §4。档位 M。
- **T-M1-11 rule planner 编排（澄清/槽位/简报）**。扩展 `src/ftflow/agent/planner.py`：task.analyze→出缺口→一次 ≤3 问→回填复述→简报草稿（背景/目标/非目标/验收 GWT）→`approval(kind=brief)`；approved 后编译：`/task/brief` 落盘 + `metadata.goal`/`model.id` 同步写（08 R2'）、训练参数用默认值。新增 `tests/test_planner_clarify.py`。依赖：T-M1-08、T-M1-09、T-M1-10、T-M1-06。REQ：G-CHAT-001、REQ-M1-004。验收：①空会话一条诉求 → clarifying 且 ≥1 条 assistant 消息含数据位置或验收判据缺口（G-CHAT-001）；②问题数 ≤3 断言；③连续两轮未闭合 → 转人工消息且状态停留（`test_req_m1_004_two_rounds_open_escalate`）；④`spec.draft` 落盘 `agent/chat/<cid>/brief-v1.yaml` 且 conversations.brief_json 同步。参考：01-conversation §3.1/§3.4、08 §1/§2、09 §2 示例二。档位 L。
- **T-M1-12 L3 执行链（code.generate/train.deploy/train.stop）+ staging 自动链**。扩展 `src/ftflow/agent/tools.py` + `agent/planner.py`（approved→staging→running）；staging 自动链：`importer.run_import`→`generate_profile`→`audit.audit_overlaps`（只读）→`start_detached(KIND_BUILD)`（08 §1 第 4 轮）；**执行器注入落点在本任务**：api/cli 组合根传入 `supervisor.service.start_detached`/`stop_job` 与 `deploy/dispatch`，planner 不 import supervisor（REQ-M1-008 口径；T-M1-14 只做装配校验）；幂等键贯穿 `jobs.idempotency_*`。新增 `tests/test_planner_execute.py`（stub 执行器）。依赖：T-M1-10、T-M1-11。REQ：REQ-M1-005/008。验收：①stub 下 deploy 产出 `experiments/exp-NNN/cmd.json`（命令凭证）；②未批准的 deploy 调用被拒；③train.stop 只经注入的 stop_job。参考：08 §1/§4、07 §4.2、01-conversation §4/§6。档位 L。
- **T-M1-13 Job 终态回填 + 诊断编排**。修改 `src/ftflow/core/chat.py`（`append_job_stage(job_id, status, summary, refs)`，supervisor → core 合法方向）、`src/ftflow/supervisor/service.py`（终态迁移处调用，传值类型）；planner 侧 `train.diagnose` 只读（08 R3），结论消息 refs 指 `error.json`/`recovery.json`/日志路径。新增 `tests/test_chat_job_report.py`。依赖：T-M1-08、T-M1-12。REQ：REQ-M1-008、G-CHAT-005（部分）。验收：①succeeded → 新增 stage 消息含 refs 指向 `summary.json`/`vram.json` 且文件存在；②failed → diagnose 结论消息 refs 含日志路径、白名单外参数 diff 为空（G-CHAT-005 部分口径，150s 自动重试时限随 R3 延后）。参考：05-ops §5（回填格式最简版）、08 §0 R3。档位 M。

### 批次 4 API/SSE

- **T-M1-14 会话五条路由**。修改 `src/ftflow/api/app.py`：`GET/POST /api/conversations`、`GET /{cid}`、`POST /{cid}/messages`（M1 请求内同步执行后返回，08 R4；Idempotency-Key 同键重放）、`POST /{cid}/approvals/{aid}`（body `{decision}`）；错误 RFC 9457（会话域 30/31/32 按 09 §7）；组合根只做装配校验（注入落点在 T-M1-12）；新增 `tests/test_api_chat.py`。依赖：T-M1-11、T-M1-12、T-M1-13。REQ：G-CHAT-002、REQ-M1-005。验收：①同键重放返回同一响应；②briefing 缺 goal 确认 → 422 Problem Details（`urn:ftflow:error:validation`，loc=`/task/brief/goal`）且状态不变（`test_g_chat_002_missing_goal_422`）。参考：09 §5、01-conversation §5、AGENTS §3.4 #4。档位 M。
- **T-M1-15 SSE 事件流**。修改 `src/ftflow/api/app.py`：`GET /{cid}/events`，复用 `_stream_log` 模式（Last-Event-ID 补发→增量→ping→终态收流），帧格式带 `event:`/`id:` 头（09 修订 #3），游标=`chat_events.seq`，事件名用批次 0 冻结的四个；新增 `tests/test_api_chat_sse.py`。依赖：T-M1-14。REQ：G-CHAT-006、REQ-M1-002。验收：①连接收 3 帧 `chat.message.appended` 按 seq 递增；②带 `Last-Event-ID=<seq>` 重连只补缺口无重复；③终态后收流。参考：09 §6、01-conversation §5、00-overview §4.4。档位 M。

### 批次 5 CLI 与 GUI

- **T-M1-16 CLI ftflow chat**。修改 `src/ftflow/cli/main.py`（chat 子命令：REPL 逐行读 stdin、内建 `/approve <id>` `/state`；`chat send <cid> "<text>"` 非交互；`--json` 信封；会话域错误码 30/31/32 映射）；新增 `tests/test_cli_chat.py`。依赖：T-M1-08、T-M1-12。REQ：REQ-M1-006。验收：①`uv run ftflow chat send <cid> "..." --json` 退出码 0 且 data 含 seq；②`/approve` 后 approvals.status=approved；③`grep -rn "fastapi" src/ftflow/cli/` 为空。参考：01-conversation §5、09 §7。档位 M。
- **T-M1-17 web SSE 客户端**。新建 `web/src/lib/chat.ts`（EventSource 封装：Last-Event-ID 重连、四事件分发、`event:`/`id:` 解析），修改 `web/src/lib/api.ts`（POST conversations/messages/approvals 封装，参考既有 `streamJobLogs` 消费模式）。依赖：T-M1-15。REQ：REQ-M1-007。验收：`pnpm -C web build`（含 tsc --noEmit）退出码 0；无 `any` 逃逸。参考：01-conversation §5 GUI 段、09 §6。档位 S。
- **T-M1-18 ChatView 与挂载**。新建 `web/src/components/ChatView.tsx`（消息流/简报卡片/审批卡片/输入框，纯展示；简报卡片支持字段编辑后确认——D5 最小版），修改 `web/src/App.tsx`（会话视图切换，不引路由库）。依赖：T-M1-17。REQ：REQ-M1-007。验收：①build 退出码 0；②组件内无业务判定（code review：澄清/校验逻辑不在组件）；③审批卡片 approve/reject 调 POST approvals 且决策后禁用重复提交。参考：06-product §4 原则 7（D5）、AGENTS §4 #11。档位 M。

### 批次 6 端到端验收

- **T-M1-19 MPS 冒烟端到端**。不改业务代码（修 bug 随修随测）；产冒烟记录。流程：本机起 API → CLI/GUI 对话 → 简报确认 → 生成工程（Qwen2.5-0.5B，`.cache/modelscope`）→ host MPS 起训 10 步内停 → 终态回填 train_report。依赖：T-M1-13、T-M1-16、T-M1-18。REQ：G-CHAT-001/003、REQ-M1-008。验收：冒烟记录含消息 seq、`project.yaml` 含 `/task/brief` 与 `metadata.goal`、`summary.json` 路径三件证据；退出码 0。参考：AGENTS §5.3 #6、08 §6。档位 L。
- **T-M1-20 SSE 断线补发全链路 + 验收收口**。修改 `tests/test_api_chat_sse.py`（客户端断开 30s 重连场景）；新增验收四列表落 `docs/spec/modules/11-chat.md`。依赖：T-M1-15、T-M1-19。REQ：G-CHAT-006。验收：`uv run pytest tests/test_api_chat_sse.py -k last_event_id` 退出码 0；四列表每行有证据路径。参考：G-CHAT-006、09 §6 补发语义。档位 S。
- **T-M1-21 文档与事实表回写**。修改 `AGENTS.md` §1.1（测试总数、chat 相关事实与新增退出码 30/31/32）、根 `README.md`（`ftflow chat` 用法）、`docs/guide/gates.md`（chat 冒烟挂档说明）。依赖：T-M1-19、T-M1-20。REQ：REQ-M1-009。验收：README 三条命令可复制执行且退出码 0；AGENTS §1.1 与实测一致（§2.2 #4）。参考：AGENTS §7.5、09 §7。档位 S。

**批次出口判据**：批次 1——`uv run pytest tests/ -k "task_brief or chat_contract" && uv run ruff check . && uv run mypy` 全 0。批次 2——`uv run pytest tests/test_chat_store.py tests/test_chat_contract.py` 0，非法迁移被拒。批次 3——四个 planner/tools 测试文件退出码 0，`shell=True` 命中集合不变。批次 4——API+SSE 测试 0，且全量 `uv run pytest` 0、`bash scripts/fitness_check.sh` 0。批次 5——`pnpm -C web build` 0 且 `tests/test_cli_chat.py` 0。批次 6——冒烟记录 + 验收四列表齐 + AGENTS §1.1 已回写。

## 3 门禁与测试要求

- 每任务交付门槛（全部任务）：`uv run ruff check .`、`uv run mypy`、`uv run pytest`（573+ 基线之上不回退）、`bash scripts/fitness_check.sh`，退出码均 0；未跑的档在交付说明写「未验证」（§1.2）。
- 按改动范围另跑（对照 gates.md）：T-M1-06 改 core/spec → 运行冒烟档；T-M1-08 改 core/workspace（init 路径）→ 运行冒烟档；T-M1-12 改 api/cli 组合根 → Web 写操作档 + 运行冒烟档；T-M1-13 改 supervisor → daemon 档；T-M1-14/15 改 API/SSE → Web 写操作档；T-M1-16 改 CLI → 运行冒烟档；T-M1-17/18 改 `web/` → 前端构建；T-M1-19 → 训练冒烟档（MPS host）。
- 测试命名：`test_<req_id 小写>_<场景>`，同一 REQ 多场景加序号，如 `test_g_chat_002_missing_goal_422`、`test_req_m1_005_l3_without_approval_rejected`；测试名引用的 REQ-ID 与本计划 §0/任务行一致，验收记录可直接反查。
- fitness_check 预期：`core/chat.py` 不得 import fastapi/sqlalchemy，不得反向依赖 api/supervisor/runtime（现有两条 grep 天然覆盖）；`agent/planner.py` 不新增 `from ftflow.supervisor`（执行器经组合根注入，现状只有 api/app.py 与 cli/main.py 两个入口层先例）；若把 agent 层约束补进 `scripts/fitness_check.sh`，属脚本增强，同提交更新脚本与 §1.1。

## 4 M1 出口判据（验收四列）

G-CHAT-004 移 11b，不列此表；其余逐行预填取法，验收时填「结果」。

| REQ-ID | 判据 | 结果 | 证据（取法） |
| --- | --- | --- | --- |
| G-CHAT-001 | 空会话发一条诉求，3 秒内 state=clarifying 且 ≥1 条 assistant 消息含缺口问题 | PASS（2026-11-13，11e 验收） | `tests/test_planner_clarify.py::test_g_chat_001_*` + T-M1-19 冒烟记录 |
| G-CHAT-002 | briefing 缺 goal 确认返回 422 Problem Details，loc=`/task/brief/goal`，状态不变 | PASS（2026-11-13，11e 验收） | `tests/test_api_chat.py::test_g_chat_002_missing_goal_422` |
| G-CHAT-003 | brief 审批通过后 `project.yaml` 含 `/task/brief`（且 `metadata.goal`/`model.id` 同步落盘）且 validate_mapping 0 错误 | PASS（2026-11-13，11e 验收） | `tests/test_spec_task_brief.py` + 冒烟记录中 project.yaml 片段 |
| G-CHAT-005（部分） | deploy failed 后收到 diagnose 结论消息，refs 含日志/`error.json`/`recovery.json` 路径，白名单外 diff 为空（150s 自动重试时限随 08 R3 延后至 11d） | PASS（2026-11-13，11e 验收） | `tests/test_chat_job_report.py::test_terminal_failure_waits_for_diagnosis_then_fails`、`::test_terminal_failure_leaves_spec_untouched` |
| G-CHAT-006 | SSE 断开 30 秒带 Last-Event-ID 重连，缺口按 chat_events.seq 补发无重复后恢复增量 | PASS（2026-11-13，11e 验收） | `tests/test_api_chat_sse.py -k last_event_id` |
| REQ-M1-001 | 状态只经 ChatManager 迁移，非法迁移报错，每次迁移 +1 审计行 | PASS（2026-11-13，11e 验收） | `tests/test_chat_contract.py`、`tests/test_chat_store.py` |
| REQ-M1-002 | chat.db 四表、seq 自增、chat_events 游标补发查询 | PASS（2026-11-13，11e 验收） | `tests/test_chat_store.py` 并发与游标用例 |
| REQ-M1-003 | rule 后端无 key 全流程可用；llm 占位未配置报明确错误码 | PASS（2026-11-13，11e 验收） | `tests/test_chat_backends.py`、ADR-0016 |
| REQ-M1-004 | 五项驱动、一次 ≤3 问、回填复述、两轮未闭合转人工；约束/非目标可跳过落显式默认 | PASS（2026-11-13，11e 验收） | `tests/test_planner_clarify.py::test_req_m1_004_*` |
| REQ-M1-005 | 参数 schema 校验、档位标注、L3 无 approved 不执行、无新增 shell=True | PASS（2026-11-13，11e 验收） | `tests/test_agent_tools_chat.py` + `grep -rn "shell=True" src/ftflow/` 前后对比 |
| REQ-M1-006 | CLI REPL 与 send、信封 + --json、cli 无 fastapi | PASS（2026-11-13，11e 验收） | `tests/test_cli_chat.py` + grep 输出 |
| REQ-M1-007 | ChatView 四件纯展示，审批走 API，tsc 0 error | PASS（2026-11-13，11e 验收） | `pnpm -C web build` 输出 + code review 结论（前端组件单测缺口记入 11d backlog） |
| REQ-M1-008 | deploy 走注入执行器、cmd.json 落盘、终态回填含关键数字与 refs | PASS（2026-11-13，11e 验收） | `tests/test_planner_execute.py`、`tests/test_chat_job_report.py` + 冒烟 cmd.json |
| REQ-M1-009 | 路由/事件/帧格式/task.brief schema 入冻结基线，变更走 ADR | PASS（2026-11-13，11e 验收） | 11-chat.md 冻结契约小节 + schema 快照测试 |

## 5 后续 backlog（粗粒度，标题｜依赖｜阶段稿章节）

**11a 选型器与硬件**（03-selector.md；REQ-SEL-001~006）：
1. `core/hardware.py` 采集+缓存+过期｜无｜03 §2
2. Spec 扩展 `precision/lora/efficiency/target` + ADR-0015 增补｜ADR-0015｜03 §4、00 §4.5
3. `core/selector.py` 规则引擎（rule_id+算式）｜1、2｜03 §3
4. adapter 能力表落数据｜3｜03 §1、模块 05
5. `GET /projects/{name}/recommend` + `ftflow select <name>`（缺省 dry-run，`--apply` 才写 Spec）｜3｜03 §4｜**已落地**（2026-11-15：GET 路由见 `api/app.py:1233`；`select` 只注册 `name` / `--target` / `--apply`，见 `cli/main.py:164-171`）
6. GUI 表单默认值接线（D5）｜5｜03 §5
7. 未知硬件降级口径裁决（开放问题 #10）｜1｜03 §8
8. 显存公式用历史 vram.json 校准（#12）｜3、5｜03 §3

**11b 数据阶段**（02-data.md；REQ-DATA-101~105、REQ-TASK-001）：
1. `plans/plan-vNNN.yaml` 产物 + plan.create/revise/confirm｜M1 planner｜02 §2
2. `agent/search.py` 元数据搜索（license/行数 unknown 强确认，#6）｜无｜02 §3
3. `data.select` → collect.yaml｜2｜02 §5
4. split 提案 + strategy/key_field/ratios + ADR-0018｜1｜02 §4、00 §4.5
5. apply 构建后自动审计（重叠=0 才过，R2）｜4｜02 §5
6. 数据域 API 六条路由｜2~5｜00 §4.3、02 §6
7. G-CHAT-004 补验收（datasets/ 前后哈希相等 + 审计行）｜5｜01 §7
8. workspace 缓存与 G3/G5 裁决（#8）｜2｜02 §9

**11c 修改回路**（04-codegen.md；REQ-EDIT-001~006）：
1. ADR-0017 edits 基线 + FileState + 禁改清单｜M1、11a（SPEC_PARAM_MAP 同源）｜04 §2
2. `core/edits.py` apply_edit + verify 回滚 + per-project flock（#16 已裁决复用 locks）｜1｜04 §2
3. `core/drift.py` 漂移检测（code_wins/spec_wins）｜1｜04 §5
4. `agent/code_proposals.py` diff 提案 + 预检｜2｜04 §3
5. regenerate resolve API + ProjectCodePage（D5 v1：配置表单全量读写 + 只读/diff + 编辑后确认）｜3｜04 §6
6. 对话式改码（配置类走配置源头）｜4、11a｜04 §3
7. CodeChangeProposer LLM 接入点（#13，依 ADR-0016）｜1｜04 §9
8. 双 recipe 收敛 ADR（#15）｜1｜04 §9

**11d 部署监控增强**（05-ops.md；REQ-OPS-001~006）：
1. ADR-0019 `state/signals/` + 远端惰性采样（#17）｜无｜05 §3.1
2. `deploy/orchestrate.py` 六项预检聚合 + 幂等派发｜M1 train.deploy｜05 §2
3. `supervisor/monitor.py` 周期评估器｜1｜05 §3
4. `monitor/rules.py` 规则表（tokens_per_s 行待 LF 0.9.5 实测降级，#18）｜3｜05 §3.3
5. Job 事件 SSE + 对话回填节流（≤8 条）｜4｜05 §5
6. `heal/decision` API + 白名单外审批修复｜3｜05 §4
7. 远端资源指标（P2）+ ADR-0020 自愈漂移口径｜1、6｜05 §8
8. gates.md 补重试退避适用边界（#19）｜4｜05 §8

## 6 风险与依赖外部项

| # | 风险 | 缓解 |
| --- | --- | --- |
| 1 | GUI 与 API 并行开发的接口漂移 | 批次 0 T-M1-05 契约冻结（七项清单，含 DDL 与错误码）先于两线开工；web 类型从冻结小节对照；OpenAPI 快照测试顺延（以 11-chat.md 冻结小节替代，11b 时再补工具化快照）；T-M1-17 依赖 T-M1-15 已排先后 |
| 2 | MPS 冒烟环境（macOS 容器无 MPS） | 冒烟走 host（依据 AGENTS §5.3 #6、08 §6），≤1B 模型 10 步内停；正式训练不经宿主（R11）；不依赖 §1.3 的 GPU 卡空项，M1 不被训练机阻塞 |
| 3 | SSE 前端复用 `streamJobLogs` 的改造量 | 该函数假设「job 终态收流」，chat 会话有终态（done/failed/cancelled）语义可对齐；改造限定 `lib/chat.ts` 单文件，Last-Event-ID 帧格式在 T-M1-15 按 09 §6 定稿 |
| 4 | planner→supervisor 分层风险（agent 不在既有 import 白名单） | 执行器经 api/cli 组合根注入（REQ-M1-008），planner 只见注入的 handler；ADR-0014 写明该口径；§3 的 fitness check agent 层 grep 增强（并入 T-M1-12 交付）落地后可自动拦截 |
| 5 | supervisor 回调 ChatManager 引入耦合 | `append_job_stage` 只收值类型与 ID（§3.4 #3），supervisor→core 为既有合法方向，单测覆盖 |
| 6 | rule 模式槽位抽取误判 | 回填必复述确认（REQ-M1-004），用户在简报卡片纠偏；LLM 理解是 ADR-0016 增强路线，M1 不依赖 |
| 7 | 新增退出码与 AGENTS §1.1 清单不一致 | 沿用既有码表 + 新增 30/31/32（09 §7），同一提交回写 §1.1（T-M1-21） |

## 7 任务量核对

M1 共 21 条任务（批次 0 五条 + 实现批次一~六十六条），档位分布 S×10（T01–05/07/09/17/20/21）、M×8（T06/08/10/13/14/15/16/18）、L×3（T-M1-11/12/19），合计约 12~16 个工作日；全部 ID（T-M1-01~21、REQ-M1-001~009）全文唯一，无「尽量/适当」类模糊判据。
