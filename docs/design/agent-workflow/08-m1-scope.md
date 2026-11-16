# 08 · M1 技术方案：最小对话闭环（11e 提前落地的首期切片）

> 日期 2026-11-12｜上游：00 §4 契约基线、01 会话设计、06 D3｜状态：技术方案（只写文档不改代码）
> 范围基线：D3 确认的「对话描述 → 生成 → 部署 → 监控报告」闭环；数据搜索（11b）、选型器（11a）、改码回路（11c）、监控规则表（11d）均不在 M1。
> 综合裁决标注：本稿原 R2 曾提议 `/task/brief` 延后，经与 10-plan-m1 对齐后**改为保留 M1**（T-M1-06 落 schema，同时写既有字段保持兼容），详见 §0 R2'。

## 0 对 01 稿的修订（M1 冲突处，以本稿为准）

| # | 01 稿原文 | M1 取值 | 理由 |
| --- | --- | --- | --- |
| R1 | §3.1 `project.create` 列为 L3 审批 | 简报 approved 后**自动执行**（L2 可逆写：工程目录可删、git 可回退） | M1 只保留 简报 / 起训 / 停止 三张卡片（D2 每段一停的最简形态） |
| R2' | §3.3 简报编译进 `/task/brief`（ADR-0015） | **保留 M1**：T-M1-06 落 `/task/brief` schema（ADR-0015，`Project` 加可选字段解决 `extra="forbid"`）；同时 goal → `metadata.goal`、基座 → `model.id` 同步写入，旧字段与展示层不断 | G-CHAT-002/003 按原文逐字验收；schema 向后兼容扩展成本低（ADR-0015 已在批次 0 定稿） |
| R3 | §4 `train.diagnose` 含自动重试（30s/120s）与白名单自愈 | M1 **只读**：汇总 `run_dir/error.json`（`runner.write_error_report` 产物）与 `run_dir/recovery.json`（`recovery.record_attempt` 产物）；白名单自愈已由 worker 既有逻辑自动发生，planner 重试回路延后 | 复用 recovery 报告即可给结论 |
| R4 | §5 `POST /{cid}/messages` 202 异步交给 planner | **请求内同步执行**：M1 工具均秒回（起训/构建本就是 `start_detached` 分离 Job）；Job 终态回填由会话 SSE 轮询完成，不新增后台 worker | 砍掉队列与崩溃窗口；异步队列形态为后续目标态（07 稿 §9 #2） |
| R5 | G-CHAT-004（data.apply 审计） | 延后（M1 无 data.apply；数据走 importer 只增不改） | G-CHAT-004 移 11b 验收 |
| R6 | §3.4 必填五项 | 数据位置 / 验收判据 / 基座模型**必答**；约束 / 非目标可「跳过」落显式默认值（问过 + 复述确认，仍算澄清闭合） | 验收判据缺了无法验收，约束可缺省 |

## 1 端到端用户剧本（M1 验收主线）

示例任务：「用我桌面的 200 条客服问答数据微调 Qwen2.5-0.5B，让它在评测集 loss < 2.0」

| 轮 | 用户 | agent 回复（要点） | 工具 | 状态迁移 |
| --- | --- | --- | --- | --- |
| 1 | 输入上句 | 「已识别：基座 Qwen2.5-0.5B、验收 eval loss<2.0。还差：① 数据文件确切路径 ② 约束（在哪台机跑/时限）③ 非目标」 | `task.analyze`（L1，槽位解析） | drafting→clarifying |
| 2 | 「数据在 ~/Desktop/service_qa_200.jsonl，本机跑，1 小时内」 | 「已记录路径与约束；非目标有什么？（可答：跳过）」 | — | clarifying |
| 3 | 「不做多语言，不改基座」 | 简报卡片：背景=首条原文、goal、非目标[多语言, 改基座]、验收=[{criterion: eval loss<2.0, how_to_verify: summary/eval 指标末值}]，请确认 | `spec.draft`（落 `agent/chat/<cid>/brief-v1.yaml` + conversations.brief_json） | clarifying→briefing |
| 4 | approve（GUI 卡片 / CLI `/approve`） | 「工程 qa-sft-001 生成中…」staging 摘要：工程生成、数据导入（行数 200）、画像结论 1 行、重叠审计 0 条 | 自动链：`new_project`→`run_import`→`generate_profile`→`audit_overlaps`→`start_detached(KIND_BUILD)`；Job succeeded 后出**起训卡片**（kind=deploy，本机 MPS + 默认超参） | briefing→approved→staging |
| 5 | approve 起训 | 「已起训 job-XXX，日志见 GUI 日志流」 | `train.deploy`：`describe_train`+`start_detached`（远端则 `dispatch_train(detach=True)`） | staging→running（挂 job_id） |
| 6 | — | train_report 最简版：耗时 / loss 末值 / 峰值显存 / 验收对照（<2.0 通过与否）+ 证据路径（summary.json、vram.json、日志） | Job 终态回填（SSE 轮询）+ `job.status` | running→done |
| 6' | （失败分支） | 「诊断：OOM；峰值 21032MiB；建议 batch_size 8→4…」refs=error.json/recovery.json/日志路径 | `train.diagnose`（只读） | running→failed |
| 7 | 「停下」（运行中） | 停止卡片→批准→「已取消」 | `train.stop`：`service.stop_job` / 远端 `dispatch.stop_remote` | running→cancelled |

## 2 rule 模式 planner 设计（风格照 `agent/proposals.py`：确定性规则、结论带证据、无 LLM 依赖）

**意图三类 → 规则表**（首条消息额外做全量槽位抽取）：

| 意图 | 匹配规则（关键词/模式） | 动作 |
| --- | --- | --- |
| provide_info | 命中任一槽位模式：路径（含 `/`、`~`、`.jsonl/.json/.csv`）；模型名（`qwen\|llama\|mistral` + 规格号）；验收（指标词 + 数字阈值）；约束（显存/时限/目标机/预算词）；非目标（「不做/不要/不涉及」） | 合并槽位 → 复述已填项 + 问下一缺口 |
| confirm / revise | `确认/可以/ok/批准` vs `改/不对/换`（briefing 态）或 `开始/部署/停/状态/日志/诊断`（动作词表） | 出卡片 / 更新槽位重出简报 / 触发对应工具 |
| off_topic | 以上全不中 | 复述当前缺口问题；连续 2 轮转人工提示（§6.6 #3） |

**澄清剧本**：一次 ≤3 问，按 数据位置→验收判据→基座→约束→非目标 优先级；每项给选项模板（如目标机：`local(本机 MPS) / <target 别名>`）；「跳过/不知道」对约束落默认「本机 MPS + Spec 默认超参」、对非目标落「无（由用户确认）」。

**简报合成**：slots → `{background: 首条原文, goal: 验收判据语句 + 基座 + 数据一句话, non_goals[], acceptance[{criterion, how_to_verify}]}`；`how_to_verify` rule 模式为固定模板「评测 loss 末值 < 阈值（ftflow eval 后看 reports/evaluation.json）」（2026-11-16 修正：~~experiments/exp-NNN/summary.json~~ summary.json 只有任务级字段，指标值在评测报告）；阈值解析失败则该项降级为「训练成功完成」并显式标注（证据为 summary.json 的 exit_code）。

**边界情况**：一次给全五项 → drafting 直达 briefing；改需求（任意态）→ 合并槽位重走缺口判定；说「跳过」→ 按 R6 落默认并复述；同一槽位前后冲突 → 以新值为准并列出旧值留痕。

## 3 ChatBackend Protocol

```python
class ChatState(StrEnum): drafting clarifying briefing approved staging running done failed cancelled

@dataclass(frozen=True)
class Turn:
    intent: str; slot_updates: dict[str, Any]
    reply: str; next_state: ChatState | None; actions: tuple[str, ...]  # confirm_brief/deploy/stop...

class ChatBackend(Protocol):
    name: str  # "rule" | "llm"
    def turn(self, state: ChatState, slots: dict, history: list[dict], user_input: str) -> Turn: ...
```

- **RuleBackend**：无状态纯函数集（槽位规则表 + 意图表），tool 执行仍由 planner 确定性代码做（工具不在 backend 内，R3）。
- **LlmBackend 占位**：构造参数 `(provider, model, api_key_env, timeout_s=20, fallback: ChatBackend)`；分界口径——**未配置 provider 段 → 不构造 LlmBackend，直接用 RuleBackend**（D4：无 key 全流程可用，不报错；诊断命令显式指定 `--backend llm` 而配置缺失时才报明确错误码）；**provider 已配置但调用失败/超时/返回不合 schema → 后端内降级 `fallback.turn(...)`** 并在 reply 标注「已降级 rule」。提示词骨架要点：①角色=只做理解与规划，禁止承诺执行；②输出严格 JSON（intent/slot_updates/reply，附 schema）；③槽位表定义与「跳过」语义；④结论必须引用输入原文，不编造路径。

## 4 复用接线清单（函数级）

| M1 工具 | 复用的现有函数 | 新写胶水 | 量 |
| --- | --- | --- | --- |
| task.analyze | `profile.PROFILE_PATH`、`workspace.list_projects`、`jobs.list_jobs` | 槽位规则表本体 | M |
| spec.draft | 照 `proposals._write_yaml` 落 `agent/chat/<cid>/brief-v1.yaml` | brief 组装 | S |
| spec.validate | `spec.validate_mapping`（校验工程草稿映射，`SpecError.loc` 回渲染） | — | S |
| code.generate | `workspace.new_project(root, name, goal, model)`（内部 `generate_files`+git init，重生成 `plan_regeneration` M1 不接） | 工程名生成 | S |
| train.deploy | `runner.describe_train` + `service.start_detached`（预检在 `prepare_run._require_preflight`）；远端 `dispatch.dispatch_train(detach=True)` | target 参数接线 | S |
| job.status / job.logs | `jobs.get_job` + `runner.job_metrics(MetricSource.of)`；`logs.tail_lines` + 既有 `/jobs/{id}/logs` SSE（`_stream_log`） | — | S |
| train.stop | `service.stop_job` / `dispatch.stop_remote` | — | S |
| train.diagnose | 读 `error.json` + `recovery.json` + `runner.error_summary` | findings 组装 | S |
| staging 自动链（非工具） | `importer.run_import` → `generate_profile` → `audit.audit_overlaps`（只读，R2 精神）→ `start_detached(KIND_BUILD)` | 链编排 + 失败中断 | M |
| 会话域 | 照 `core/jobs.py` 的条件 UPDATE+rowcount 范式写 `core/chat.py`（**四表** conversations/messages/approvals/chat_events，SQLite WAL；`state/` 已在 `WORKSPACE_DIRS`，init 时补建 chat.db） | 整个模块 | L |
| API/CLI/GUI | API 五条路由照 `app.py` Problem Details/Idempotency/`_sse` 模式；CLI 信封照现 `cli/main.py`；`ChatView.tsx`+`lib/chat.ts`（扩展 `streamJobLogs` 模式） | — | M/M/M |

## 5 M1 不做与占位策略

1. **选型占位**：简报基座直入 `model.id`，无显存校验。风险：大基座在目标机可能 OOM——由既有 `runner.preflight`（METHOD/GPU）+ worker 白名单自愈（batch/accum/cutoff）兜底 + 失败后 diagnose 报告；显存算式与推荐后补 11a。
2. **数据占位**：用户自备路径，`run_import`（jsonl/json/csv）+ 默认 split；无搜索/划分提案/collect（11b）。重叠审计只读跑一次，不过仅报告不阻断（发布门禁在导出时仍由 `ftflow audit` 把关）。
3. **监控占位**：无 monitor 规则表（11d）；对话只见 Job 终态 + 既有日志 SSE，消息节流天然满足（仅终态一条报告）。
4. `plan.*`、`selector.*`、`code.propose/apply`、token 级流式、多会话 GPU 锁语义（00 §8 #3）全部延后。

## 6 M1 验收路径

- **环境**：本机 macOS MPS + Qwen2.5-0.5B（`.cache/modelscope` 已有），≤1B 验链路（照 `docs/guide/local-training-smoke.md`，epochs=1）；正式训练训练机（gpu198）链路已验，M1 验收以 local 为准，remote 标注「复用已验通路、冒烟一次」。
- **CLI**：`uv run ftflow chat`（REPL，`/approve <id>` `/state` `/stop`）→ 按第 1 节剧本走 1–6 轮 → `ftflow status` 对照 job；`ftflow chat send <cid> "…"` 非交互补发消息。
- **GUI**：`pnpm -C web dev` → ChatView 同剧本；简报卡片可改字段再确认（D5 最小版）；日志页复用既有 SSE。
- **故障路径**：人为制造失败（如误删 recipe 后起训）→ 验 diagnose 消息 refs；运行中 stop → cancelled。
- **GWT 覆盖**：G-CHAT-001 / 002 / 006 **覆盖**；G-CHAT-003 **覆盖**（按 R2'：T-M1-06 后 `project.yaml` 含 `/task/brief` 且 `metadata.goal`/`model.id` 同步落盘）；G-CHAT-004 延后（R5，移 11b）；G-CHAT-005 **部分覆盖**（只验「failed 后有结论消息且 refs 含日志路径、白名单外 diff 为空」，150s 自动重试时限延后，见 R3）。

## 7 风险与降级

1. **SSE 断连**：游标=`chat_events.seq`（09 稿修订 #2，事件表即游标），重连带 `Last-Event-ID` 按 seq>cursor 补发后转增量（库为准不丢帧）；GUI 退避重连 1s/2s/5s，3 次失败出「手动刷新」按钮；心跳复用 15s ping。Job 终态回填幂等（job_id+status 去重），断连期间终态照落库，重连补收。
2. **planner 崩溃恢复**：同步执行（R4）把崩溃窗口压到「消息已落库、回复缺失」；`GET /{cid}` 检测尾条为 user 无 assistant 时重放一步 planner（槽位合并幂等、L1 只读可重跑；L2/L3 都在审批之后不受影响）。chat.db 写入口唯一（照 jobs 范式），损坏时 fail-closed 报错不静默重建。
3. **GUI 与 API 并行**：**冻结点 = M1 开工首提交**的 API 契约：五条路由 + 消息协议形状（`{seq, role, type, content, refs, ts}`）+ SSE 四类事件帧 + 审批 payload，落 OpenAPI 快照测试（§4 #10）；前端以快照 mock 并行开发，契约变更须双端同一提交。次级冻结点：staging 摘要与 train_report 的字段清单在 CLI 路径验收前定稿。
