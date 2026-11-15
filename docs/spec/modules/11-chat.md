# 模块 11 · 对话式训练工作流（Chat Workflow）

> 上游：`docs/design/agent-workflow/`（00–10 稿，设计事实源）、ADR-0014/0015/0016、AGENTS §3.4/§3.5
> 状态：M1 里程碑（11e 提前最小闭环）；11a–11d 见 10-plan §5 backlog
> 故事来源：01-conversation §7（G-CHAT-001~006）与 10-plan §0（REQ-M1-001~009），本文不重写判据原文，只做索引与冻结契约

## 目标

用户在对话框描述训练任务背景/诉求/目标，平台 agent 走完「澄清 → 数据 → 选型 → 生成 → 部署监控修复」，五段各一个确认关口，硬审批红线不变。M1 交付最小闭环：对话描述 → 澄清/简报确认 → 工程生成 → 部署起训 → 终态报告回填（详见 08-m1-scope）。

## 范围

| 里程碑 | 内容 | 上游依赖 |
| --- | --- | --- |
| M1（本模块首批） | 会话域（chat.py + chat.db 四表）、rule planner + ChatBackend 双模式、9 个 M1 工具、API 五条路由 + SSE、CLI `ftflow chat`、GUI ChatView | 无（复用既有生成/部署/托管能力） |
| 11a | 选型器与硬件感知（REQ-SEL-001~006） | M1 |
| 11b | 数据阶段：计划产物、搜索、切分、自动审计（REQ-TASK-001、REQ-DATA-101~105、G-CHAT-004） | M1 |
| 11c | 代码修改回路与漂移检测（REQ-EDIT-001~006） | M1、11a |
| 11d | 部署监控增强（REQ-OPS-001~006） | M1、11a、11b |

## 接口（实现以 09-contracts 为唯一出处）

- 新模块：`core/chat.py`、`agent/planner.py`、`agent/tools.py`（后续：`core/hardware|selector|edits|drift.py`、`agent/search.py`、`agent/code_proposals.py`、`supervisor/monitor.py`、`deploy/orchestrate.py`）
- API：`GET/POST /api/conversations`、`GET /{cid}`、`POST /{cid}/messages`、`POST /{cid}/approvals/{aid}`、`GET /{cid}/events`（SSE）；CLI：`ftflow chat` / `ftflow chat send`；GUI：`ChatView.tsx` + `lib/chat.ts`
- 分层口径：planner 不 import supervisor，执行器经 api/cli 组合根注入（ADR-0014）

## 冻结契约（T-M1-05，2026-11-12）

变更以下任意一项须走 ADR 并双端（API/GUI）同一提交同步：

1. **五条路由**：`GET/POST /api/conversations`、`GET /api/conversations/{cid}`、`POST /api/conversations/{cid}/messages`（202，Idempotency-Key 同键重放；M1 请求内同步执行）、`POST /api/conversations/{cid}/approvals/{aid}`（200；409 已决/422 校验失败）、`GET /api/conversations/{cid}/events`（SSE）。
2. **四个会话事件名**：`chat.state.changed`、`chat.message.appended`、`chat.approval.requested`、`chat.stage.entered`（执行域九事件随 11d 冻结）。
3. **消息 `content_json` 形状**：7 种 type（text/tool_call/tool_result/approval/stage/error/train_report），字段与约束见 09 §2。
4. **审批 payload**：6 种 kind（brief/collect/split/deploy/code/heal），见 09 §3。
5. **SSE 帧格式**：`event:` + `id:` + `data:` 三行；`id` = `chat_events.seq`；Last-Event-ID 补发语义见 09 §6；帧 id 与消息 seq 无对应关系。
6. **chat.db 四表 DDL**：conversations/messages/approvals/chat_events，见 09 §1（含 UNIQUE 约束与索引）。
7. **会话域错误码**：30（`urn:ftflow:error:conversation-not-found`）、31（`urn:ftflow:error:invalid-state`）、32（`urn:ftflow:error:approval-decided`），HTTP/CLI 映射见 09 §7。

## 验收

- M1 出口判据与验收四列表：本文件「M1 验收记录」（15 行：G-CHAT-001/002/003/004（11b 落定）/005部分/006 + REQ-M1-001~009），已落定，替代 10-plan §4 预填表
- 判据原文：G-CHAT-xxx 见 01-conversation §7；REQ-M1-xxx 见 10-plan §0
- 任务与批次映射：10-plan §1–§2（批次 0 前置五条 → 批次 1~6 共 16 条）
- 门禁：每任务跑 §1.2 已转真档；批次出口判据见 10-plan §2 各批次末

## 冻结契约评审记录（T-M1-05）

- 结论：**PASS（可冻结）**——2026-11-12，换上下文只读评审 agent 执行。
- 核对范围：冻结契约七项逐字对照 09-contracts（路由/事件名/7 种 type/6 种 kind/SSE 帧与补发语义/四表 DDL/错误码 30/31/32 + URN）全部 PASS；模块索引（README 表行 + mermaid 节点）、三份 ADR 首行 REQ: 与状态、ADR-0014 四表与 SSE 游标口径、ADR-0016 provider 口径与三条件分界，全部 PASS。
- 前置说明：设计稿评审两轮（技术一致性 FAIL 3 P1 / 计划可执行性 FAIL 4 P1）共 21 项 findings 已全部修复后才执行本冻结评审；本轮未发现需修复项。

## M1 验收记录（T-M1-20，2026-11-13 落定）

冒烟证据以 `docs/design/agent-workflow/smoke-m1.md` 为准（T-M1-19 产出）；判据原文照抄 10-plan §4，未改动口径。结果列「✓ 单测+代码路径」表示该条证据已在本机复现；「✓ 冒烟复现」表示 smoke-m1.md 已含端到端证据（2026-11-13 全链走通）。

| REQ-ID | 判据 | 结果 | 证据 |
| --- | --- | --- | --- |
| G-CHAT-001 | 空会话发一条诉求，3 秒内 state=clarifying 且 ≥1 条 assistant 消息含缺口问题 | ✓ 冒烟复现（2026-11-13） | `tests/test_planner_clarify.py::test_g_chat_001_first_request_clarifies`、`::test_g_chat_001_clarify_rounds_fill_required_slots`；端到端证据见 smoke-m1.md |
| G-CHAT-002 | briefing 缺 goal 确认返回 422 Problem Details，loc=`/task/brief/goal`，状态不变 | ✓ 单测+代码路径 | `tests/test_api_chat.py::test_g_chat_002_missing_goal_422` |
| G-CHAT-003 | brief 审批通过后 `project.yaml` 含 `/task/brief`（且 `metadata.goal`/`model.id` 同步落盘）且 validate_mapping 0 错误 | ✓ 冒烟复现（2026-11-13） | `tests/test_spec_task_brief.py`（含 schema 快照断言）；端到端 project.yaml 片段见 smoke-m1.md |
| G-CHAT-004 | data.apply 提案未决策时前后采样 `datasets/` 哈希相等且 `agent/audit/<name>.jsonl` 无新增行；批准执行后审计新增一条含提案 id 与产物 sha256（重叠注入 fail-closed 随场景 C 覆盖） | ✓（11b 落定） | `tests/test_api_data.py::test_g_chat_004_split_proposal_freezes_datasets_and_audit`、`::test_g_chat_004_confirmed_split_applies_and_audits`、`::test_g_chat_004_overlap_injection_fails_closed` |
| G-CHAT-005（部分） | deploy failed 后收到 diagnose 结论消息，refs 含日志/`error.json`/`recovery.json` 路径，白名单外 diff 为空（150s 自动重试时限随 08 R3 延后至 11d） | ✓ 单测+代码路径 | `tests/test_chat_job_report.py::test_terminal_failure_waits_for_diagnosis_then_fails`、`::test_terminal_failure_leaves_spec_untouched` |
| G-CHAT-006 | SSE 断开 30 秒带 Last-Event-ID 重连，缺口按 chat_events.seq 补发无重复后恢复增量 | ✓ 单测+代码路径 | `tests/test_api_chat_sse.py::test_stream_reconnect_last_event_id_backfills_gap_then_resumes_increment`、`::test_stream_resumes_after_last_event_id_without_duplicates`（30s 为用户行为口径，测试以游标语义等价覆盖） |
| REQ-M1-001 | 状态只经 ChatManager 迁移，非法迁移报错，每次迁移 +1 审计行 | ✓ 单测+代码路径 | `tests/test_chat_contract.py`、`tests/test_chat_store.py` |
| REQ-M1-002 | chat.db 四表、seq 自增、chat_events 游标补发查询 | ✓ 单测+代码路径 | `tests/test_chat_store.py` 并发与游标用例 |
| REQ-M1-003 | rule 后端无 key 全流程可用；llm 占位未配置报明确错误码 | ✓ 单测+代码路径 | `tests/test_chat_backends.py`、ADR-0016 |
| REQ-M1-004 | 五项驱动、一次 ≤3 问、回填复述、两轮未闭合转人工；约束/非目标可跳过落显式默认 | ✓ 单测+代码路径 | `tests/test_planner_clarify.py::test_req_m1_004_*`（6 例） |
| REQ-M1-005 | 参数 schema 校验、档位标注、L3 无 approved 不执行、无新增 shell=True | ✓ 单测+代码路径 | `tests/test_agent_tools_chat.py`（`test_req_m1_005_l3_without_approval_rejected` 等）；`grep -rn "shell=True" src/ftflow/` 无命中 |
| REQ-M1-006 | CLI REPL 与 send、信封 + --json、cli 无 fastapi | ✓ 单测+代码路径 | `tests/test_cli_chat.py::test_req_m1_006_*`；`grep -rn "fastapi" src/ftflow/cli/` 无命中 |
| REQ-M1-007 | ChatView 四件纯展示，审批走 API，tsc 0 error | ✓ 单测+代码路径 | `pnpm -C web build` 退出码 0 + code review 结论（组件内无业务判定；前端组件自动化测试缺口记入 11d backlog） |
| REQ-M1-008 | deploy 走注入执行器、cmd.json 落盘、终态回填含关键数字与 refs | ✓ 冒烟复现（2026-11-13） | `tests/test_planner_execute.py`、`tests/test_chat_job_report.py`；端到端 cmd.json 见 smoke-m1.md |
| REQ-M1-009 | 路由/事件/帧格式/task.brief schema 入冻结基线，变更走 ADR | ✓ 单测+代码路径 | 本文件「冻结契约（T-M1-05，2026-11-12）」节 + `tests/test_spec_task_brief.py` schema 快照 |

> 计数勘误：10-plan §4 与本文件旧文写「13 个 REQ」，按枚举实为 15 行（6 G-CHAT + 9 REQ-M1；G-CHAT-004 原移 11b，2026-11-13 随 11b 数据阶段落定入表），本表按 15 行落定。
